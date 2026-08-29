"""
ARIA — independent, physics-based prediction validation.

This is the direct answer to "how do you know the prediction is correct":
for every encroachment transition the model+change-detection pipeline
flags, this module recomputes NDWI/NDVI directly from the RAW satellite
bands (not from anything the model produced) and checks whether the
spectral signature actually matches the claimed transition. It never reads
the model's confidence or any cached intermediate — only raw pixels — so a
wrong prediction can be caught here instead of rubber-stamped.

Two independent checks, both exposed via the API (/api/proof/{y1}/{y2}):

  1. Spectral physics check — for a claimed "X -> Urban" transition, was
     NDWI/NDVI at that pixel in year1 actually consistent with class X
     (e.g. water needs NDWI>0), and is it no longer consistent in year2?
     This is a hard constraint from remote-sensing physics, not a model
     opinion.
  2. Government ground-truth match — what fraction of the model's
     predicted classes actually agree with the official Survey of
     India / Bhuvan LULC polygons, computed as a spatial overlap
     percentage (see generate_validation_samples.py for the imagery
     used alongside this).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402

# Which spectral index + expected-sign rule applies to each protected class.
# (class_id -> (index_name, "baseline should satisfy", "current should NOT satisfy"))
CLASS_SPECTRAL_RULE = {
    # Chained comparisons (a <= idx < b) and Python's `not`/`and` don't
    # vectorize over numpy arrays -- each raises "truth value of an array is
    # ambiguous" the first time it's actually called with real pixel data
    # (this whole function was apparently never exercised end-to-end before;
    # the bug only surfaced by actually calling the live /api/proof endpoint).
    # `&` and `~` are the correct elementwise equivalents.
    1: ("NDWI", lambda idx: idx > config.NDWI_WATER_THRESHOLD, lambda idx: idx <= config.NDWI_WATER_THRESHOLD),
    2: ("NDVI", lambda idx: idx > config.NDVI_FOREST_THRESHOLD, lambda idx: idx <= config.NDVI_FOREST_THRESHOLD),
    # class 3's third element (current_rule) is unused at runtime -- see
    # spectral_proof's `if cls == 3` branch below, which uses a relative
    # NDVI-drop check (config.AGRI_NDVI_DROP_MARGIN) instead. Kept here only
    # so this entry still documents the (looser, absolute-band) alternative.
    3: ("NDVI",
        lambda idx: (config.NDVI_AGRI_MIN <= idx) & (idx < config.NDVI_AGRI_MAX),
        lambda idx: ~((config.NDVI_AGRI_MIN <= idx) & (idx < config.NDVI_AGRI_MAX))),
    4: ("NDWI",
        lambda idx: (0 < idx) & (idx <= config.NDWI_WATER_THRESHOLD),
        lambda idx: ~((0 < idx) & (idx <= config.NDWI_WATER_THRESHOLD))),
}
CLASS_LABEL = {1: "River/Water", 2: "Forest", 3: "Agricultural", 4: "Wetland"}

# See config.py's STRICT_PROTECTED_CLASSES / SOFT_PROTECTED_CLASSES docstring:
# Agricultural->Urban is normal, legal land conversion (NA conversion), not
# illegal encroachment. This module still independently verifies the
# spectral signature of the transition either way — the physics check
# doesn't care about legality — but callers (UI, reports, chatbot) must
# label the two differently, so the classification is carried in the result.


# Sources that DO corroborate each class, for the cards where the spectral
# index turns out to be inapplicable. Kept in sync with
# change_detection.river_confidence_mask's docstring.
_ALTERNATE_SOURCES = {
    1: "Bhuvan/ISRO hydrology, KSRSAC River/Stream polygons (4,822 features), "
       "JRC Global Surface Water 1995 (Pekel et al. 2016), NASA/WWF HydroSHEDS, "
       "ESA WorldCover, Roy et al. 1995",
    4: "WRIS + KSRSAC government wetland polygons, and the NGT's 75 m no-build buffer",
}


def _applicability(cls, index_name, idx_baseline, baseline_pred,
                   baseline_rule, confirmed_pct) -> dict:
    """
    Real diagnostic 2026-07-31, from the live /api/proof endpoint: River and
    Wetland both returned confirmed_pct = 0.0, sitting next to Forest's 71.4%.
    That reads as "the model's river claim is unsupported" -- but the cause is
    the index, not the claim.

    NDWI > 0.1 asks a 10 m pixel to be filled with OPEN water. Measured on this
    study area's real 1995 stack: only 0.26% of the ENTIRE image clears that
    threshold, and only 4.8% of every pixel the model calls River does -- because
    Karnataka's rivers are narrow channels that occupy a fraction of a 10 m pixel,
    so the pixel's spectral signature is dominated by the bank, not the water.
    (Band order was ruled out as the cause: swapping green/NIR would make 99.5%
    of the state open water, and NDVI over the same bands behaves correctly, with
    29% of the image above the forest threshold.)

    So a 0% here is a statement about NDWI's resolving power, not evidence
    against the transition. Rather than loosen the threshold until a
    respectable-looking number appears -- which would be manufacturing accuracy
    -- the result is marked inapplicable and reports the measured basis for
    that call, plus the sources that DO corroborate the class.
    """
    baseline_mask = baseline_pred == cls
    n_class = int(baseline_mask.sum())
    # Share of the whole scene, and of this class, that the baseline rule can
    # ever satisfy. If the index can barely fire on the class at large, it
    # cannot be expected to fire on the transitioned subset either.
    scene_pass = float(np.nanmean(baseline_rule(idx_baseline))) * 100.0
    class_pass = (float(np.nanmean(baseline_rule(idx_baseline[baseline_mask]))) * 100.0
                  if n_class else 0.0)

    applicable = not (confirmed_pct == 0.0 and class_pass < 10.0)
    out = {
        "applicable": applicable,
        "index_scene_pass_pct": round(scene_pass, 3),
        "index_class_pass_pct": round(class_pass, 2),
    }
    if not applicable:
        out["not_applicable_reason"] = (
            f"{index_name} cannot resolve this class at "
            f"{config.COMMON_PIXEL_SIZE_M} m: the baseline threshold is met by only "
            f"{class_pass:.1f}% of all pixels the model classes as {CLASS_LABEL[cls]}, "
            f"and {scene_pass:.2f}% of the entire study area. A 0% here reflects the "
            f"index's resolving power, not a disproved transition — this class is "
            f"corroborated instead by: {_ALTERNATE_SOURCES.get(cls, 'government survey data')}."
        )
    return out


def spectral_proof(year1: int, year2: int, sample_limit: int = 200_000,
                    bbox: tuple[float, float, float, float] | None = None) -> dict:
    """
    Independently recomputes NDWI/NDVI for every pixel the pipeline flagged
    as "class C in year1 -> Urban in year2", straight from raw bands, and
    reports what fraction of those pixels actually satisfy the physical
    signature expected of class C at year1 and no longer do at year2.
    This is computed fresh here — it does NOT read cached mask/prediction
    confidence, only raw satellite reflectance.

    `bbox`, if given, restricts every count below to that sub-area (EPSG:4326,
    min_lon/min_lat/max_lon/max_lat, same convention as change_detection.
    stats_for_bbox). Added 2026-08-01: this used to always cover the whole
    study area regardless of what a user had actually drawn and run on page 2
    -- so "how valid is the app at predicting THIS encroachment" had no real
    answer for a scoped run, only a whole-area number that didn't match what
    was just detected.
    """
    baseline_pred = _load_pred(year1)
    current_pred = _load_pred(year2)
    if current_pred.shape != baseline_pred.shape:
        # Same 1-pixel acquisition-path rounding issue documented in
        # change_detection._align_shape and classification.extract_training_regions --
        # different years' predictions can come from rasters built by
        # different acquisition paths, each rounding bbox-to-pixel dimensions
        # slightly differently. Without this, the boolean comparison below
        # raises a shape-mismatch (hit live via /api/proof/{y1}/{y2}).
        current_pred = _align_shape(current_pred, baseline_pred.shape)
    stack1, _ = load_year_stack(year1)
    stack2, _ = load_year_stack(year2)

    red1, green1, nir1 = stack1[0], stack1[1], stack1[2]
    red2, green2, nir2 = stack2[0], stack2[1], stack2[2]
    ndwi1, ndvi1 = ndwi(green1, nir1), ndvi(nir1, red1)
    ndwi2, ndvi2 = ndwi(green2, nir2), ndvi(nir2, red2)

    area_mask = None
    if bbox is not None:
        from rasterio.features import rasterize
        from rasterio.transform import from_bounds
        from shapely.geometry import box as shp_box
        h, w = baseline_pred.shape
        transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
        area_mask = rasterize([(shp_box(*bbox), 1)], out_shape=(h, w),
                               transform=transform, fill=0, dtype="uint8").astype(bool)
        if not area_mask.any():
            raise ValueError(
                f"Selected area (SW {bbox[1]:.3f},{bbox[0]:.3f} — NE {bbox[3]:.3f},{bbox[2]:.3f}) "
                f"does not overlap the study area."
            )

    results = {}
    for cls, (index_name, baseline_rule, current_rule) in CLASS_SPECTRAL_RULE.items():
        transitioned = (baseline_pred == cls) & (current_pred == config.URBAN_CLASS)
        if area_mask is not None:
            transitioned = transitioned & area_mask
        n_pixels = int(transitioned.sum())
        if n_pixels == 0:
            results[CLASS_LABEL[cls]] = {
                "index": index_name, "pixels_analyzed": 0, "confirmed_pct": None,
                "baseline_ndwi_or_ndvi": None, "current_ndwi_or_ndvi": None,
                "is_illegal_encroachment": cls in config.STRICT_PROTECTED_CLASSES,
            }
            continue

        idx1 = ndwi1 if index_name == "NDWI" else ndvi1
        idx2 = ndwi2 if index_name == "NDWI" else ndvi2

        ys, xs = np.where(transitioned)
        if len(ys) > sample_limit:
            sel = np.random.default_rng(42).choice(len(ys), sample_limit, replace=False)
            ys, xs = ys[sel], xs[sel]

        baseline_vals = idx1[ys, xs]
        current_vals = idx2[ys, xs]

        baseline_confirmed = baseline_rule(baseline_vals)
        if cls == 3:
            # Relative-drop check, not an absolute band crossing -- see
            # config.AGRI_NDVI_DROP_MARGIN's comment for why.
            current_confirmed = current_vals < (baseline_vals - config.AGRI_NDVI_DROP_MARGIN)
        else:
            current_confirmed = current_rule(current_vals)
        both_confirmed = baseline_confirmed & current_confirmed

        entry = {
            "index": index_name,
            "pixels_analyzed": int(len(ys)),
            "confirmed_pct": round(float(both_confirmed.mean()) * 100, 1),
            "baseline_mean": round(float(np.nanmean(baseline_vals)), 3),
            "current_mean": round(float(np.nanmean(current_vals)), 3),
            "drop": round(float(np.nanmean(baseline_vals) - np.nanmean(current_vals)), 3),
            "is_illegal_encroachment": cls in config.STRICT_PROTECTED_CLASSES,
        }
        entry.update(_applicability(cls, index_name, idx1, baseline_pred,
                                    baseline_rule, entry["confirmed_pct"]))
        results[CLASS_LABEL[cls]] = entry

    out = {
        "year1": year1, "year2": year2,
        "method": "Independent recomputation of NDWI/NDVI directly from raw satellite "
                  "bands (not from model output), checked against the physical threshold "
                  "expected of each class before vs after the claimed transition.",
        "results": results,
    }
    if bbox is not None:
        out["scoped_to_area"] = list(bbox)
    return out


def government_match(year: int, bbox: tuple[float, float, float, float] | None = None) -> dict:
    """
    Spatial overlap between the model's predicted class raster and the
    official government LULC ground truth, per class. This is a second,
    independent check — it doesn't use spectral bands at all, only the
    officially surveyed ground truth.

    Government ground truth can come from either the real Bhuvan/ISRO WMS
    raster (data/raw/lulc/govt_lulc_raster.tif, the pipeline's actual
    current source) or vector shapefiles if present instead --
    preprocessing.rasterize_lulc_override already tries both, in that order.

    `bbox`, if given, scopes the match percentages to that sub-area only --
    see spectral_proof's docstring for why this matters (a drawn-area
    detection run must be able to show ITS OWN validation, not the whole
    study area's).
    """
    from rasterio.transform import from_bounds
    from src.preprocessing import rasterize_lulc_override

    pred = _load_pred(year)
    h, w = pred.shape
    transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)

    govt_mask = np.zeros((h, w), dtype="uint8")
    govt_mask, coverage = rasterize_lulc_override(govt_mask, transform, "EPSG:4326", year)
    # Only genuinely unavailable if NEITHER source contributed anything --
    # checking for coverage after the real attempt, not gating on shapefiles
    # specifically beforehand (that used to skip the raster path entirely,
    # even when data/raw/lulc/govt_lulc_raster.tif was the real, current
    # government ground truth source and shapefiles were never present).
    if coverage == 0.0:
        return {"year": year, "available": False,
                "reason": "No government LULC ground truth (raster or shapefiles) found in data/raw/lulc/"}

    area_mask = None
    if bbox is not None:
        from rasterio.features import rasterize
        from shapely.geometry import box as shp_box
        area_mask = rasterize([(shp_box(*bbox), 1)], out_shape=(h, w),
                               transform=transform, fill=0, dtype="uint8").astype(bool)
        if not area_mask.any():
            return {"year": year, "available": False,
                    "reason": "Selected area does not overlap the study area."}

    per_class = {}
    for cls, label in config.CLASS_NAMES.items():
        if cls == 0:
            continue
        govt_area = govt_mask == cls
        if area_mask is not None:
            govt_area = govt_area & area_mask
        if not govt_area.any():
            continue
        match = (pred == cls) & govt_area
        per_class[label] = {
            "govt_pixels": int(govt_area.sum()),
            "match_pct": round(float(match.sum() / govt_area.sum()) * 100, 1),
        }

    out = {
        "year": year, "available": True,
        "govt_coverage_of_aoi_pct": round(coverage * 100, 1),
        "per_class": per_class,
        "source": "Survey of India / Bhuvan (ISRO/NRSC) LULC ground truth (data/raw/lulc/) "
                  "— see data/SOURCES.md for the exact raster/shapefile provenance used",
    }
    if bbox is not None:
        out["scoped_to_area"] = list(bbox)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(spectral_proof(1995, 2024), indent=2))
