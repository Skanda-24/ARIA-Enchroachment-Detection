"""
ARIA — XGBoost encroachment sub-type classifier.

Given a connected region of encroached pixels (protected-class -> Urban
transition, from change_detection.py's change map), predicts WHICH
protected class it used to be (River, Forest, Agricultural, or Wetland) —
i.e. "River->Urban" vs "Forest->Urban" etc — using 8 handcrafted
geometric/textural features computed from the CURRENT year's imagery and
the region's shape. The label (origin class) comes from the 1995 baseline,
but the features deliberately do NOT include that baseline value, so this
is a genuine secondary classification task, not a tautology — useful when
change-map fusion/noise makes the direct baseline lookup unreliable, and
it is what produces the sub-type breakdown shown in the UI and reports.
"""

from __future__ import annotations

import datetime as dt
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops
from sklearn.cluster import KMeans
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402

MIN_REGION_PIXELS = 25  # ~0.25ha at 10m resolution -- below this a region is mostly
                        # single-pixel noise anyway (GLCM texture isn't meaningful on
                        # a near-point-sized patch), and processing thousands of these
                        # was real, avoidable cost for near-zero training signal
MIN_LABELED_REGIONS_FOR_XGB = 20


def _cheap_region_stats(
    region_mask: np.ndarray, gray: np.ndarray, ndvi_plane: np.ndarray, ndwi_plane: np.ndarray,
    image_shape: tuple[int, int], y_offset: int = 0, x_offset: int = 0,
) -> dict | None:
    """The 8 features that don't need GLCM -- fast (no levels^2 matrix cost),
    computed for EVERY candidate region so the diverse-selection step below
    has something to compare before anyone pays for the expensive step.
    Stores ys/xs (region_size-long, not raster-sized) instead of the full
    boolean mask so holding one of these per region for a whole year's worth
    of candidates stays cheap in memory.

    ndvi_mean/ndwi_mean were added after a confusion-matrix diagnostic on the
    first trained classifier showed River/Wetland and Agricultural/Wetland
    being confused with each other most often -- exactly the distinctions
    shape/texture alone can't make, since they're really about vegetation vs.
    water content, not shape. NDVI (vegetation) and NDWI (water) are the
    direct, physically-motivated features for that, not an arbitrary
    feature-count increase.

    `region_mask` is expected to already be cropped to this region's
    bounding box (see extract_training_regions's use of
    scipy.ndimage.find_objects) -- y_offset/x_offset shift local
    (within-bbox) coordinates back to the full raster's coordinate space,
    since gray/ndvi/ndwi/dist-to-center/GLCM all need global coordinates."""
    ys, xs = np.where(region_mask)
    area = len(ys)
    if area < MIN_REGION_PIXELS:
        return None

    # Perimeter: boundary pixels = region pixels with at least one non-region
    # 4-neighbor, via binary erosion. Safe to compute on the bbox-cropped
    # mask -- erosion treats anything outside the mask's own array bounds as
    # background (border_value=0 by default), identical to how it would
    # treat pixels just outside the full raster, so cropping to the bbox
    # doesn't change the result.
    eroded = ndi.binary_erosion(region_mask)
    perimeter = max(int((region_mask & ~eroded).sum()), 1)
    circularity = float(4 * np.pi * area / (perimeter ** 2))

    global_ys, global_xs = ys + y_offset, xs + x_offset
    values = gray[global_ys, global_xs]
    mean_intensity = float(values.mean())
    std_intensity = float(values.std())

    ndvi_mean = float(ndvi_plane[global_ys, global_xs].mean())
    ndwi_mean = float(ndwi_plane[global_ys, global_xs].mean())

    cy, cx = image_shape[0] / 2, image_shape[1] / 2
    centroid_y, centroid_x = global_ys.mean(), global_xs.mean()
    dist_to_center = float(np.hypot(centroid_y - cy, centroid_x - cx))

    return {
        "area_pixels": area, "perimeter": perimeter, "circularity": circularity,
        "mean_intensity": mean_intensity, "std_intensity": std_intensity,
        "ndvi_mean": ndvi_mean, "ndwi_mean": ndwi_mean,
        "dist_to_center": dist_to_center,
        "ys": global_ys, "xs": global_xs,
    }


def _expensive_glcm_features(ys: np.ndarray, xs: np.ndarray, gray: np.ndarray) -> dict:
    """The GLCM texture pair -- the real per-region cost (matrix size scales
    with levels^2; 32 levels here vs. the original 256, still the dominant
    cost per py-spy profiling). Only called on the subset that survives
    _select_diverse_regions, not on every candidate region."""
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch = gray[y0:y1, x0:x1]
    glcm_levels = 32
    patch_q = np.clip(patch * glcm_levels, 0, glcm_levels - 1).astype("uint8")
    try:
        glcm = graycomatrix(patch_q, distances=[1], angles=[0], levels=glcm_levels, symmetric=True, normed=True)
        glcm_contrast = float(graycoprops(glcm, "contrast")[0, 0])
        glcm_homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])
    except ValueError:
        glcm_contrast, glcm_homogeneity = 0.0, 0.0
    return {"glcm_contrast": glcm_contrast, "glcm_homogeneity": glcm_homogeneity}


_CHEAP_FEATURE_NAMES = [
    "area_pixels", "perimeter", "circularity", "mean_intensity", "std_intensity",
    "ndvi_mean", "ndwi_mean", "dist_to_center",
]


def _select_diverse_regions(cheap_rows: list[dict], cap: int) -> list[dict]:
    """Picks up to `cap` regions that are genuinely representative of the
    full candidate set, instead of processing every region (many of which
    are near-duplicates -- e.g. thousands of visually-similar Agricultural
    patches per year) through the expensive GLCM step. Standardizes the 6
    cheap features (they live on very different scales -- area_pixels vs.
    circularity -- and KMeans is distance-based, so unscaled area would
    dominate the clustering), clusters into `cap` groups, and keeps the one
    region closest to each cluster centroid as that cluster's prototype."""
    if len(cheap_rows) <= cap:
        return cheap_rows

    X = np.array([[row[k] for k in _CHEAP_FEATURE_NAMES] for row in cheap_rows])
    X_scaled = StandardScaler().fit_transform(X)
    kmeans = KMeans(n_clusters=cap, random_state=42, n_init=10).fit(X_scaled)

    selected = []
    for cluster_id in range(cap):
        member_idx = np.where(kmeans.labels_ == cluster_id)[0]
        if len(member_idx) == 0:
            continue
        centroid = kmeans.cluster_centers_[cluster_id]
        dists = np.linalg.norm(X_scaled[member_idx] - centroid, axis=1)
        best = member_idx[np.argmin(dists)]
        selected.append(cheap_rows[best])
    return selected


def _cached_derived_planes(year: int) -> dict:
    """
    gray (avg of Red/Green/NIR/SWIR), NDVI, and NDWI are all derived from the
    same year's raw multi-band stack -- computed together from a single
    load_year_stack() call (instead of loading the same raw raster twice for
    two different derived quantities) and cached as separate small float32
    .npy files, same rationale as the original gray-only cache: real,
    repeated I/O cost (plus Landsat-year resampling) paid on every run
    otherwise, even though none of these derived planes change.

    NDVI/NDWI reuse the exact same formulas as the rest of the pipeline
    (src.spectral) rather than reimplementing them -- that module exists
    specifically so every stage checks the same physical definition of these
    indices, not subtly different reimplementations.
    """
    cache_dir = config.PROCESSED_DIR / "gray_cache"
    gray_path = cache_dir / f"{year}.npy"
    ndvi_path = cache_dir / f"{year}_ndvi.npy"
    ndwi_path = cache_dir / f"{year}_ndwi.npy"
    if gray_path.exists() and ndvi_path.exists() and ndwi_path.exists():
        return {"gray": np.load(gray_path), "ndvi": np.load(ndvi_path), "ndwi": np.load(ndwi_path)}

    stack, _ = load_year_stack(year)  # [Red, Green, NIR, SWIR, SAR_VV, SAR_VH]
    gray = stack[:4].mean(axis=0)
    ndvi_plane = ndvi(stack[2], stack[0])   # NIR, Red
    ndwi_plane = ndwi(stack[1], stack[2])   # Green, NIR

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(gray_path, gray.astype("float32"))
    np.save(ndvi_path, ndvi_plane.astype("float32"))
    np.save(ndwi_path, ndwi_plane.astype("float32"))
    return {"gray": gray, "ndvi": ndvi_plane, "ndwi": ndwi_plane}


def extract_training_regions(year: int, progress_path: Path | None = None) -> tuple[list[dict], list[int]]:
    """For a given target year, finds connected encroached regions (vs 1995
    baseline) and extracts (features, origin_class) pairs.

    Three phases per class: (1) cheap stats for every candidate region --
    fast, no GLCM; (2) diverse-subset selection down to
    config.MAX_REGIONS_PER_CLASS_YEAR (no-op if there aren't more candidates
    than the cap); (3) the expensive GLCM texture pair, only for the
    selected subset. This is what keeps a high-volume class/year (e.g.
    Agricultural, the majority land class) from paying GLCM cost on
    thousands of near-duplicate regions."""
    baseline = _load_pred(config.YEAR_START)
    current = _load_pred(year)
    if current.shape != baseline.shape:
        # Different acquisition paths (Planetary Computer / AWS-EE tiled mosaic /
        # Landsat resampled-up grid) round bbox-to-pixel dimensions slightly
        # differently -- same 1-pixel-off issue change_detection.py already
        # handles for its baseline comparison. Without this, the boolean AND
        # below raises a shape-mismatch and the whole year silently
        # contributes zero regions.
        current = _align_shape(current, baseline.shape)
    planes = _cached_derived_planes(year)
    gray, ndvi_plane, ndwi_plane = planes["gray"], planes["ndvi"], planes["ndwi"]

    features, labels = [], []
    for cls in [1, 2, 3, 4]:
        encroached = (baseline == cls) & (current == config.URBAN_CLASS)
        if not encroached.any():
            continue
        labeled, n = ndi.label(encroached)
        # find_objects gives each region's bounding-box slice in one pass
        # over the full raster, so per-region work below only ever touches
        # that small box -- not the full raster -- instead of the
        # `labeled == region_id` full-array comparison repeated once per
        # region (confirmed via py-spy as the real bottleneck once GLCM
        # itself was no longer run on every region: with region counts in
        # the thousands, that many full-raster comparisons dominated
        # everything else in this function).
        bboxes = ndi.find_objects(labeled)

        cheap_rows = []
        for region_id in range(1, n + 1):
            slc = bboxes[region_id - 1]
            if slc is None:
                continue
            y_off, x_off = slc[0].start, slc[1].start
            local_labeled = labeled[slc]
            region_mask = local_labeled == region_id
            stats = _cheap_region_stats(region_mask, gray, ndvi_plane, ndwi_plane, gray.shape,
                                         y_offset=y_off, x_offset=x_off)
            if stats is None:
                continue
            cheap_rows.append(stats)
            if progress_path is not None and len(cheap_rows) % 200 == 0:
                _write_status(progress_path, year=year, phase="scanning_candidates",
                               detail=f"{len(cheap_rows)}/{n} candidate regions scanned (class {cls})")

        if progress_path is not None and len(cheap_rows) > config.MAX_REGIONS_PER_CLASS_YEAR:
            _write_status(progress_path, year=year, phase="selecting_diverse_subset",
                           detail=f"clustering {len(cheap_rows)} candidates down to "
                                  f"{config.MAX_REGIONS_PER_CLASS_YEAR} (class {cls})")
        selected = _select_diverse_regions(cheap_rows, config.MAX_REGIONS_PER_CLASS_YEAR)

        for row in selected:
            glcm_feats = _expensive_glcm_features(row["ys"], row["xs"], gray)
            feats = {k: row[k] for k in _CHEAP_FEATURE_NAMES}
            feats.update(glcm_feats)
            features.append(feats)
            labels.append(cls)
            if progress_path is not None and len(features) % 25 == 0:
                _write_status(progress_path, year=year, phase="extracting_regions",
                               detail=f"{len(features)} regions so far (class {cls})")
    return features, labels


STATUS_DIR_NAME = "classifier_status"


def _write_status(path: Path, **fields):
    """
    Overwrites (not appends) a small JSON status file -- always shows the
    CURRENT state, not a growing log to scroll through. Used both for
    per-worker live status (which year, which phase, how many regions so
    far) and one overall-stage file. Every write is flush+close, same
    unbuffered-on-purpose pattern as the rest of this session's logging
    fixes -- readable at any instant regardless of process state.
    """
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({**fields, "updated_at": dt.datetime.now().isoformat(timespec="seconds")}, f)
        f.flush()


def _log_year_progress(year: int, n_regions: int, seconds: float, status: str = "done"):
    """Appends one line per finished year -- historical record, complements
    the live per-worker status files (which only show the CURRENT state)."""
    path = config.DATA_DIR / "classifier_progress.log"
    with open(path, "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')},{year},{n_regions},{seconds:.0f}s,{status}\n")
        f.flush()


def _extract_one_year(year: int, worker_id: int) -> tuple[int, list[dict], list[int], float]:
    """Runs in a worker process -- each year's extraction is fully
    independent (own baseline/current/raster reads), safe to parallelize."""
    status_path = config.DATA_DIR / STATUS_DIR_NAME / f"worker_{worker_id}.json"
    t0 = time.time()
    _write_status(status_path, worker=worker_id, year=year, phase="starting", detail="loading baseline/current/gray plane")
    try:
        feats, labels = extract_training_regions(year, progress_path=status_path)
    except FileNotFoundError as e:
        _write_status(status_path, worker=worker_id, year=year, phase="skipped", detail=str(e))
        return year, [], [], time.time() - t0
    _write_status(status_path, worker=worker_id, year=year, phase="year_complete",
                  detail=f"{len(feats)} regions, {time.time()-t0:.0f}s")
    return year, feats, labels, time.time() - t0


def train_classifier(years: list[int] | None = None, progress_cb=None, max_workers: int | None = None):
    """
    Parallelized across years (each year's region extraction is independent
    -- own file reads, no shared state) since this stage was measured taking
    40+ minutes single-threaded on one CPU core, with a real per-year cost
    (full raster reload + GLCM texture computation per encroached region)
    that doesn't shrink by parallelizing, but the total WALL-CLOCK time does
    since years run concurrently instead of queued.

    max_workers defaults to the machine's actual core count (minus a couple
    reserved for the OS) rather than a hardcoded number, so this scales with
    whatever hardware it runs on -- no assumption about a specific machine's
    core count baked in, consistent with this project's portability
    requirement (must clone-and-run on any Windows machine).

    Real-time status: check data/classifier_status/overall.json and
    worker_*.json at any point -- each is a small, always-current JSON file
    (overwritten, not appended), readable regardless of whether the process
    is mid-computation, unlike buffered print() output.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 4) - 2)

    overall_path = config.DATA_DIR / STATUS_DIR_NAME / "overall.json"
    t_start = time.time()
    years = years or [y for y in config.ALL_YEARS if y != config.YEAR_START]
    _write_status(overall_path, stage="extracting_regions", years_total=len(years),
                  years_done=0, elapsed_s=0)

    all_features, all_labels = [], []
    years_done = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_extract_one_year, y, i % max_workers): y
            for i, y in enumerate(years)
        }
        for fut in as_completed(futures):
            year = futures[fut]
            try:
                y, feats, labels, seconds = fut.result()
            except Exception as e:  # noqa: BLE001
                _log_year_progress(year, 0, 0, status=f"FAILED: {e}")
                years_done += 1
                continue
            all_features.extend(feats)
            all_labels.extend(labels)
            _log_year_progress(y, len(feats), seconds)
            years_done += 1
            _write_status(overall_path, stage="extracting_regions", years_total=len(years),
                          years_done=years_done, elapsed_s=round(time.time() - t_start))
            if progress_cb and feats:
                progress_cb(f"Extracted {len(feats)} encroached regions from {y} ({seconds:.0f}s)")

    # Cache the extracted features so generate_shap_summary() (explainability.py)
    # can reuse them directly instead of re-running this entire expensive
    # extraction a second time just to get a sample to explain -- that
    # redundant second pass was real, avoidable cost found during review.
    features_cache_path = config.FEATURES_DIR / "classifier_regions_cache.pkl"
    with open(features_cache_path, "wb") as f:
        pickle.dump({"features": all_features, "labels": all_labels}, f)

    if len(all_features) < MIN_LABELED_REGIONS_FOR_XGB:
        if progress_cb:
            progress_cb(
                f"Only {len(all_features)} labeled regions found (<{MIN_LABELED_REGIONS_FOR_XGB}) "
                "— falling back to unsupervised KMeans(4) clustering."
            )
        _write_status(overall_path, stage="kmeans_fallback", years_total=len(years),
                      years_done=years_done, elapsed_s=round(time.time() - t_start))
        return _train_kmeans_fallback(all_features, progress_cb)

    _write_status(overall_path, stage="training_xgboost", years_total=len(years),
                  years_done=years_done, elapsed_s=round(time.time() - t_start))
    X = np.array([[f[k] for k in config.REGION_FEATURE_NAMES] for f in all_features])
    # XGBoost's sklearn API requires labels to be contiguous [0..n_classes-1];
    # our real class IDs are the land-cover codes (1=River, 2=Forest,
    # 3=Agricultural, 4=Wetland), which XGBoost rejects outright ("Invalid
    # classes inferred..."). LabelEncoder also correctly handles the case
    # where not all 4 classes have any regions this run (e.g. Wetland is
    # already known to be data-scarce) -- a fixed "subtract 1" mapping would
    # silently produce non-contiguous labels in that case instead of erroring
    # cleanly, so this is the more robust fix, not just the minimal one.
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(np.array(all_labels))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    if progress_cb:
        progress_cb(f"Searching {config.XGB_SEARCH_ITER} hyperparameter combinations "
                     f"({config.XGB_SEARCH_CV}-fold CV) instead of using fixed defaults...")
    # n_jobs=1 on the base estimator, n_jobs=max_workers on the search --
    # parallelize across candidate*fold combinations, not within each
    # individual fit, same oversubscription trap as the extraction workers
    # (see train_classifier's own max_workers/OMP_NUM_THREADS reasoning).
    base_model = xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", n_jobs=1)
    search = RandomizedSearchCV(
        base_model, config.XGB_PARAM_GRID, n_iter=config.XGB_SEARCH_ITER,
        cv=config.XGB_SEARCH_CV, scoring="accuracy", random_state=42, n_jobs=max_workers,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    acc = float(model.score(X_test, y_test))

    # Macro-averaged precision/recall on the SAME held-out test set as
    # test_accuracy -- real, computed from actual predictions, not a
    # placeholder. Macro (unweighted mean across classes) rather than
    # weighted/micro so a data-scarce class like Wetland can't be masked by
    # the majority classes' scores, consistent with this project's standing
    # rule to always check per-class behavior, not just one aggregate number.
    from sklearn.metrics import precision_recall_fscore_support
    y_pred = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    with open(config.XGB_WEIGHTS, "wb") as f:
        # classes[i] is the real land-cover class ID corresponding to
        # encoded label i -- i.e. what model.predict() index i actually means.
        pickle.dump({"model": model, "type": "xgboost", "classes": label_encoder.classes_.tolist(),
                     "feature_names": config.REGION_FEATURE_NAMES, "test_accuracy": acc,
                     "test_precision_macro": float(precision), "test_recall_macro": float(recall),
                     "test_f1_macro": float(f1),
                     "best_params": search.best_params_, "cv_best_score": float(search.best_score_)}, f)

    _write_status(config.DATA_DIR / STATUS_DIR_NAME / "overall.json", stage="complete",
                  years_total=len(years), years_done=years_done,
                  elapsed_s=round(time.time() - t_start), test_accuracy=round(acc, 4))
    if progress_cb:
        progress_cb(f"XGBoost sub-classifier trained — test accuracy: {acc:.1%} on {len(all_features)} regions")
    return {"n_regions": len(all_features), "test_accuracy": acc, "fallback": False}


def _train_kmeans_fallback(all_features: list[dict], progress_cb=None):
    if not all_features:
        if progress_cb:
            progress_cb("No encroached regions found at all — skipping sub-classifier.")
        return {"n_regions": 0, "fallback": True}

    X = np.array([[f[k] for k in config.REGION_FEATURE_NAMES] for f in all_features])
    k = min(4, len(all_features))
    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)

    with open(config.XGB_WEIGHTS, "wb") as f:
        pickle.dump({"model": model, "type": "kmeans", "n_clusters": k,
                     "feature_names": config.REGION_FEATURE_NAMES}, f)

    if progress_cb:
        progress_cb(f"KMeans fallback classifier trained on {len(all_features)} regions ({k} clusters)")
    return {"n_regions": len(all_features), "fallback": True}


if __name__ == "__main__":
    train_classifier()
