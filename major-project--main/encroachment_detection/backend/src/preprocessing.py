"""
ARIA — preprocessing: builds the 6-channel [Red, Green, NIR, SWIR, SAR_VV,
SAR_VH] input stack for every year, generates the hybrid ground-truth mask
(spectral rules + government shapefile override), and extracts augmented
256x256 training patches.

Reads from data/raw/{landsat,sentinel1,sentinel2,lulc}/ (populated by
data_acquisition.py + government portal downloads). Writes to
data/processed/{patches,masks}/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt, zoom as nd_zoom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402


# ---------------------------------------------------------------------------
# Loading + resampling to the common working grid
# ---------------------------------------------------------------------------
def _read_tif(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        data = src.read()  # [bands, H, W]
        meta = {"transform": src.transform, "crs": src.crs,
                "bounds": src.bounds, "shape": (src.height, src.width)}
    return data, meta


def _resample_to_shape(arr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """arr: [bands, H, W] -> [bands, target_h, target_w] via bilinear-ish zoom."""
    _, h, w = arr.shape
    th, tw = target_shape
    if (h, w) == (th, tw):
        return arr
    zh, zw = th / h, tw / w
    out = np.stack([nd_zoom(arr[b], (zh, zw), order=1) for b in range(arr.shape[0])])
    return out


def load_year_stack(year: int) -> tuple[np.ndarray, dict]:
    """
    Returns (stack, meta) where stack is float32 [6, H, W] in [0,1]:
    [Red, Green, NIR, SWIR, SAR_VV, SAR_VH]. SAR channels are 0 for years
    without Sentinel-1 coverage (pre-2015 Landsat years).
    Everything is resampled onto the common config.COMMON_PIXEL_SIZE_M grid.
    """
    if year in config.LANDSAT_YEARS:
        path = config.LANDSAT_DIR / f"{year}.tif"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing Landsat composite for {year} — run data_acquisition.acquire_all() first: {path}"
            )
        optical, meta = _read_tif(path)  # [4, H, W] red,green,nir,swir @ ~30m

        # Upsample Landsat (native ~30m) onto the common ~10m grid so every
        # year shares the same physical pixel size (see config.PIXEL_HA note).
        scale = round(config.LANDSAT_NATIVE_PIXEL_HA ** 0.5 * 100 / config.COMMON_PIXEL_SIZE_M)
        target_shape = (optical.shape[1] * scale, optical.shape[2] * scale)
        optical = _resample_to_shape(optical, target_shape)

        sar = np.zeros((2, *optical.shape[1:]), dtype="float32")
        stack = np.concatenate([optical, sar], axis=0)
        meta["shape"] = optical.shape[1:]
        return stack.astype("float32"), meta

    else:
        opt_path = config.SENTINEL2_DIR / f"{year}_optical.tif"
        sar_path = config.SENTINEL1_DIR / f"{year}_sar.tif"
        if not opt_path.exists():
            raise FileNotFoundError(
                f"Missing Sentinel-2 composite for {year} — run data_acquisition.acquire_all() first: {opt_path}"
            )
        optical, meta = _read_tif(opt_path)  # [4, H, W] red,green,nir,swir @ 10m

        if sar_path.exists():
            sar, sar_meta = _read_tif(sar_path)  # [2, H, W] vv,vh @ 10m
            if sar.shape[1:] != optical.shape[1:]:
                sar = _resample_to_shape(sar, optical.shape[1:])
        else:
            sar = np.zeros((2, *optical.shape[1:]), dtype="float32")

        stack = np.concatenate([optical, sar], axis=0)
        return stack.astype("float32"), meta


# ---------------------------------------------------------------------------
# Hybrid ground-truth mask: spectral rules + government shapefile override
# ---------------------------------------------------------------------------
def wetland_rule_mask(stack: np.ndarray, water_reference_mask: np.ndarray | None = None) -> np.ndarray:
    """
    Deterministic Wetland rule, factored out of spectral_mask() so it can
    also be applied directly at INFERENCE time (see predict.predict_year),
    not just at training-label time.

    Why inference needs this too: a real diagnostic (this session) found
    that even after this exact rule fixed training labels to a realistic
    ~0.026% Wetland rate (matching the real government rate almost
    exactly), the trained U-Net still couldn't reproduce it -- Wetland
    pixels are too spatially sparse/thin (43% of patches contain >=1
    Wetland pixel, but each only a handful) for a per-pixel argmax to
    reliably win against every other class, regardless of loss weighting
    (tested 4x and 7x weight caps, confirmed via direct experiment, not
    assumption). Rather than accept near-zero Wetland recall, the same
    rule already trusted enough to BE the ground truth is applied again
    at prediction time -- a rule-based override, not a claim that the
    model learned this class.

    water_reference_mask: optional [H, W] bool array of real water
    locations to use for the proximity test, INSTEAD of this function's
    own NDWI-derived guess. Real diagnostic 2026-07-29: applying the rule
    at inference fixed Wetland's over-predicted QUANTITY (126 -> 36,659
    predicted pixels, right order of magnitude vs govt's 10,007) but not
    its LOCATION (govt-match only 0.0% -> 0.3%) -- the rule's own NDWI
    water-guess is noisier than real survey data (same lesson learned
    fixing River's validated/unconfirmed split, see
    change_detection.river_confidence_mask). Passing the real Bhuvan
    hydrology mask here (predict.predict_year does this) instead of
    relying on this function's own spectral water guess should locate
    genuine wetland-adjacent pixels more precisely -- training-label
    generation (spectral_mask, below) is NOT changed by this parameter
    (it never passes one), so this requires no relabeling or retraining.
    """
    red, green, nir, swir = stack[0], stack[1], stack[2], stack[3]
    water_idx = ndwi(green, nir)
    veg_idx = ndvi(nir, red)
    is_water = water_idx > config.NDWI_WATER_THRESHOLD
    proximity_reference = water_reference_mask if water_reference_mask is not None else is_water
    water_dist_px = distance_transform_edt(~proximity_reference)
    near_water = water_dist_px <= (config.WETLAND_PROXIMITY_M / config.COMMON_PIXEL_SIZE_M)
    return (~is_water) & near_water & (water_idx > 0) & (water_idx <= config.NDWI_WATER_THRESHOLD) & (veg_idx > 0.1) & (veg_idx < 0.35)


def spectral_mask(stack: np.ndarray) -> np.ndarray:
    """
    Cheap, explainable first-pass label using NDWI/NDVI thresholds
    (config.NDWI_WATER_THRESHOLD, config.NDVI_*). Returns uint8 [H, W]
    class ids. This is the "automatic" half of the hybrid strategy; the
    government shapefile pass (rasterize_lulc_override) then overrides
    it wherever official survey data exists.
    """
    red, green, nir, swir = stack[0], stack[1], stack[2], stack[3]
    water_idx = ndwi(green, nir)
    veg_idx = ndvi(nir, red)
    brightness = (red + green) / 2.0

    mask = np.zeros(red.shape, dtype="uint8")  # 0 = Background

    is_water = water_idx > config.NDWI_WATER_THRESHOLD
    is_forest = (~is_water) & (veg_idx > config.NDVI_FOREST_THRESHOLD)
    is_agri = (~is_water) & (~is_forest) & (veg_idx >= config.NDVI_AGRI_MIN) & (veg_idx < config.NDVI_AGRI_MAX)
    # Wetland heuristic: mildly wet (NDWI just under the water cutoff) AND
    # some green signal — i.e. saturated ground with vegetation, not open
    # water. Real bug fixed 2026-07-28 (see config.WETLAND_PROXIMITY_M's
    # comment for the full diagnostic): this signature alone is nearly
    # identical to ordinary irrigated cropland right after watering, which
    # caused ~200x over-labeling of Wetland in this tank-irrigated
    # landscape. Genuine wetland is a water-adjacent feature, so now also
    # requires real proximity to an actual open-water pixel. Shared with
    # predict.predict_year via wetland_rule_mask() above (single source
    # of truth for both training labels and inference-time override).
    is_wetland = wetland_rule_mask(stack)
    # Urban heuristic: bright, low vegetation, not water/wetland.
    is_urban = (~is_water) & (~is_wetland) & (veg_idx < config.NDVI_AGRI_MIN) & (brightness > np.nanpercentile(brightness, 60))

    mask[is_forest] = 2
    mask[is_agri] = 3
    mask[is_wetland] = 4
    mask[is_urban] = 5
    mask[is_water] = 1  # water last -> highest-confidence class wins ties
    return mask


def _filter_river_override(govt: np.ndarray, hit: np.ndarray, stack: np.ndarray | None) -> np.ndarray:
    """
    Real root-cause fix 2026-07-29 (config.RIVER_LABEL_PROXIMITY_M): a govt
    "Water/River" (class 1) hit is only trusted as a TRAINING LABEL if the
    pixel independently shows real water NDWI signature or is within tight
    proximity of real water -- otherwise it's excluded from `hit` and the
    caller falls back to whatever spectral_mask's own estimate says for
    that pixel (which, per the same diagnostic, is far more often correct
    for non-water floodplain than blindly trusting the broad govt class).
    Returns `hit` unchanged if stack isn't available (e.g. shapefile path,
    which has no direct band access) -- degrades to old behavior rather
    than crashing.
    """
    if stack is None:
        return hit
    river_hit = hit & (govt == 1)
    if not river_hit.any():
        return hit
    red, green, nir = stack[0], stack[1], stack[2]
    water_idx = ndwi(green, nir)
    is_water = water_idx > config.NDWI_WATER_THRESHOLD
    water_dist_px = distance_transform_edt(~is_water)
    near_water = water_dist_px <= (config.RIVER_LABEL_PROXIMITY_M / config.COMMON_PIXEL_SIZE_M)
    confirmed_river = river_hit & (is_water | near_water)
    rejected_river = river_hit & ~confirmed_river
    return hit & ~rejected_river


def _apply_raster_override(mask: np.ndarray, transform, crs, stack: np.ndarray | None = None) -> tuple[np.ndarray, float] | None:
    """
    Primary path: burn the real Bhuvan government LULC raster (see
    src/bhuvan_lulc.py — fetched directly from ISRO/NRSC's public WMS,
    already in ARIA's 6-class scheme) onto `mask`. Returns None if that
    raster doesn't exist yet, so the caller can fall back to vector
    shapefiles (data/raw/lulc/*.shp), which is the other supported source
    of government ground truth.
    """
    raster_path = config.LULC_DIR / "govt_lulc_raster.tif"
    if not raster_path.exists():
        return None

    from rasterio.warp import Resampling, reproject

    with rasterio.open(raster_path) as src:
        govt = np.zeros(mask.shape, dtype="uint8")
        reproject(
            source=rasterio.band(src, 1), destination=govt,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=transform, dst_crs=crs,
            resampling=Resampling.nearest,
        )

    hit = govt > 0
    hit = _filter_river_override(govt, hit, stack)
    mask[hit] = govt[hit]
    coverage = float(hit.mean())
    return mask, coverage


def rasterize_lulc_override(mask: np.ndarray, transform, crs, year: int,
                             stack: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """
    Burns official government LULC ground truth (data/raw/lulc/) onto
    `mask`, overriding the spectral estimate wherever government data
    exists. Returns (mask, coverage_fraction) so callers/tests can see how
    much of the mask actually came from government ground truth vs the
    spectral heuristic. Tries the real raster first (see
    _apply_raster_override), falls back to vector shapefiles if present.

    stack: optional [6, H, W] raw band array. When given (build_mask
    passes it), government "Water/River" hits are filtered through
    _filter_river_override -- see config.RIVER_LABEL_PROXIMITY_M.
    """
    raster_result = _apply_raster_override(mask, transform, crs, stack)
    if raster_result is not None:
        mask, coverage = raster_result
        print(f"[lulc {year}] government override coverage: {coverage:.1%} (raster: govt_lulc_raster.tif)")
        return mask, coverage

    import geopandas as gpd

    shp_files = sorted(config.LULC_DIR.glob("*.shp"))
    if not shp_files:
        return mask, 0.0

    class_field_candidates = ["class", "CLASS", "lulc_class", "LULC_CLASS", "land_use", "LAND_USE", "descriptio", "DESCRIPTIO"]
    # Map free-text government class labels to ARIA's 6-class scheme.
    label_map = {
        "water": 1, "river": 1, "waterbody": 1, "reservoir": 1,
        "forest": 2, "dense forest": 2, "open forest": 2, "scrub forest": 2,
        "agricultur": 3, "crop": 3, "cropland": 3, "kharif": 3, "rabi": 3, "plantation": 3,
        "wetland": 4, "marsh": 4, "swamp": 4,
        "built": 5, "urban": 5, "settlement": 5, "built-up": 5,
    }

    overridden = np.zeros(mask.shape, dtype=bool)
    for shp in shp_files:
        try:
            gdf = gpd.read_file(shp)
        except Exception as e:  # noqa: BLE001
            print(f"[lulc] could not read {shp.name}: {e}")
            continue
        if gdf.crs and str(gdf.crs) != str(crs):
            gdf = gdf.to_crs(crs)

        field = next((f for f in class_field_candidates if f in gdf.columns), None)
        if field is None:
            print(f"[lulc] {shp.name}: no recognizable class field, skipping")
            continue

        def to_class_id(val):
            s = str(val).lower()
            for key, cid in label_map.items():
                if key in s:
                    return cid
            return None

        gdf["_aria_class"] = gdf[field].apply(to_class_id)
        gdf = gdf[gdf["_aria_class"].notnull()]
        if gdf.empty:
            continue

        shapes = list(zip(gdf.geometry, gdf["_aria_class"]))
        burned = rasterize(
            shapes, out_shape=mask.shape, transform=transform,
            fill=0, dtype="uint8", all_touched=False,
        )
        hit = burned > 0
        hit = _filter_river_override(burned, hit, stack)
        mask[hit] = burned[hit]
        overridden |= hit

    coverage = float(overridden.mean())
    print(f"[lulc {year}] government override coverage: {coverage:.1%}")
    return mask, coverage


def build_mask(stack: np.ndarray, meta: dict, year: int) -> tuple[np.ndarray, float]:
    mask = spectral_mask(stack)
    h, w = mask.shape
    transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
    mask, coverage = rasterize_lulc_override(mask, transform, "EPSG:4326", year, stack=stack)
    return mask, coverage


# ---------------------------------------------------------------------------
# Patch extraction + augmentation
# ---------------------------------------------------------------------------
def extract_patches(stack: np.ndarray, mask: np.ndarray, stride: int,
                     augment: bool = True, min_nonbg_frac: float = 0.02):
    """
    Sliding-window patch extraction. Yields (patch[6,P,P], patch_mask[P,P], group_id)
    one at a time — this is a generator, not a list, because a full year's
    kept+augmented patches (~15k patches x 6x256x256 float32) would otherwise
    sit fully in memory at once (~14-24GB observed), which is what was
    happening here before and is why a single preprocess_year() call could
    balloon to that much RAM. Patches with <min_nonbg_frac non-background
    pixels are dropped. When augment=True, also yields 90/180/270 rotations
    and h/v flips of each kept patch (matches the documented augmentation
    strategy).

    `group_id` identifies which base (un-augmented) window a patch came
    from — every augmented copy of the same window shares its base's
    group_id. This matters downstream: a train/val split MUST keep all
    copies of a group on the same side, otherwise a rotated/flipped
    duplicate of a training patch can leak into validation and inflate
    the reported IoU. See train.py's PatchDataset for the split logic
    that relies on this.
    """
    P = config.PATCH_SIZE
    _, H, W = stack.shape
    group_id = 0

    for y0 in range(0, max(H - P, 0) + 1, stride):
        for x0 in range(0, max(W - P, 0) + 1, stride):
            p = stack[:, y0:y0 + P, x0:x0 + P]
            m = mask[y0:y0 + P, x0:x0 + P]
            if p.shape[1:] != (P, P):
                continue
            nonbg_frac = float((m != 0).mean())
            if nonbg_frac < min_nonbg_frac:
                continue

            yield (p, m, group_id)
            if augment:
                for k in (1, 2, 3):  # 90, 180, 270 degree rotations
                    yield (np.rot90(p, k, axes=(1, 2)).copy(), np.rot90(m, k).copy(), group_id)
                yield (p[:, ::-1, :].copy(), m[::-1, :].copy(), group_id)  # vertical flip
                yield (p[:, :, ::-1].copy(), m[:, ::-1].copy(), group_id)  # horizontal flip
            group_id += 1


def extract_wetland_centered_patches(stack: np.ndarray, mask: np.ndarray, group_id_start: int = 0):
    """
    Real strategy 2026-07-29 for Wetland's extreme sparsity (see
    wetland_rule_mask's docstring for the full diagnostic): the uniform
    sliding-window grid in extract_patches() places windows blind to where
    Wetland actually is, so it's often caught only as a tiny sliver in the
    corner of an otherwise-unrelated patch -- weak training signal. This
    instead cuts one additional patch CENTERED on each distinct,
    spatially-connected Wetland region (via connected-component labeling),
    so the model sees Wetland as a prominent, well-framed subject at least
    once per real region, not just incidentally at grid edges -- the same
    "positive-centered cropping" technique used for small/rare structures
    in medical image segmentation. Complements, does not replace, the
    uniform grid -- yields nothing if this year has no Wetland pixels.
    Regions smaller than config.MIN_WETLAND_REGION_PIXELS are skipped (real
    check found median region size is just 2px -- without this filter
    nearly every "region" is a noise speck, see MIN_WETLAND_REGION_PIXELS'
    comment for the real numbers).
    """
    from scipy.ndimage import center_of_mass, label

    P = config.PATCH_SIZE
    _, H, W = stack.shape
    wetland_mask = mask == 4
    if not wetland_mask.any():
        return

    labeled, n_regions = label(wetland_mask)
    if n_regions == 0:
        return
    sizes = np.bincount(labeled.ravel())[1:]
    keep_labels = [i + 1 for i, s in enumerate(sizes) if s >= config.MIN_WETLAND_REGION_PIXELS]
    if not keep_labels:
        return
    centroids = center_of_mass(wetland_mask, labeled, keep_labels)

    group_id = group_id_start
    for cy, cx in centroids:
        y0 = int(np.clip(cy - P // 2, 0, max(H - P, 0)))
        x0 = int(np.clip(cx - P // 2, 0, max(W - P, 0)))
        p = stack[:, y0:y0 + P, x0:x0 + P]
        m = mask[y0:y0 + P, x0:x0 + P]
        if p.shape[1:] != (P, P):
            continue
        yield (p, m, group_id)
        group_id += 1


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def preprocess_year(year: int, save: bool = True):
    stack, meta = load_year_stack(year)
    mask, coverage = build_mask(stack, meta, year)
    # Note: the full-resolution stack/mask are intentionally NOT cached to
    # disk here (they used to be, as stack_{year}.npy / mask_{year}.npy) --
    # nothing downstream ever reads those back (inference re-derives the
    # stack from the raw rasters via load_year_stack), so it was ~1GB/year
    # of pure waste, discovered when 30 years' worth started eating disk
    # space meant for the actual training patches.

    n_patches = 0
    if save:
        patch_dir = config.PATCHES_DIR / str(year)
        patch_dir.mkdir(parents=True, exist_ok=True)
        # Only the base (un-augmented) window is stored per group now --
        # storing all 6 augmented copies to disk (the original behavior)
        # meant ~13GB/year, ~400GB across 30 years, which doesn't fit on
        # this machine. Rotations/flips are instead applied on-the-fly at
        # train time (see train.py's PatchDataset.__getitem__), which is
        # standard practice and costs no disk. Written one at a time as the
        # generator yields them, rather than building the full patch list
        # in memory first (see extract_patches).
        gid = 0
        for p, m, _ in extract_patches(stack, mask, stride=config.TRAIN_STRIDE, augment=False):
            np.savez_compressed(patch_dir / f"g{gid:05d}_a0.npz", patch=p, mask=m)
            n_patches += 1
            gid += 1
        # Additional Wetland-centered patches (see extract_wetland_centered_patches'
        # docstring), continuing the same group_id sequence so filenames never collide.
        n_wetland_patches = 0
        for p, m, _ in extract_wetland_centered_patches(stack, mask, group_id_start=gid):
            np.savez_compressed(patch_dir / f"g{gid:05d}_a0.npz", patch=p, mask=m)
            n_patches += 1
            n_wetland_patches += 1
            gid += 1
        if n_wetland_patches:
            print(f"[preprocess {year}] +{n_wetland_patches} Wetland-centered patches")
    else:
        n_patches = sum(1 for _ in extract_patches(stack, mask, stride=config.TRAIN_STRIDE, augment=False))

    return stack, mask, coverage, n_patches


def preprocess_all(years: list[int] | None = None, progress_cb=None):
    years = years or config.ALL_YEARS
    summary = {}
    for year in years:
        if progress_cb:
            progress_cb(f"Preprocessing {year} (hybrid labeling + patch extraction)...")
        try:
            _, _, coverage, n_patches = preprocess_year(year)
            summary[year] = {"govt_coverage": coverage, "patches": n_patches}
            print(f"[preprocess {year}] {n_patches} patches, {coverage:.1%} government-labeled")
        except FileNotFoundError as e:
            print(f"[preprocess {year}] skipped: {e}")
    return summary


if __name__ == "__main__":
    preprocess_all(years=[2024, 2000])
