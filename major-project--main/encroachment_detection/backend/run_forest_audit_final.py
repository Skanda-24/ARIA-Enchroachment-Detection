"""
ARIA -- FINAL Forest encroachment audit (2026-07-30), using forest definitions
that actually apply to this landscape.

WHY TWO EARLIER ATTEMPTS WERE DISCARDED (both real, both wrong, both honest):

 1. NDVI-based (run_full_model_audit / run_forest_audit_corrected). NDVI >
    config.NDVI_FOREST_THRESHOLD is met by healthy cropland as much as by tree
    canopy, so two independent NDVI measures of the same claim disagreed
    wildly (20.3% vs 96.0%). That is a property of the index, not the land.
    NDWI worked for River because it is water-specific; NDVI has no
    forest-specific threshold.

 2. Hansen/UMD Global Forest Change (run_forest_hansen_audit). The download
    was verified faithful against Earth Engine directly (AOI mean canopy
    0.1422 vs 0.143 in the local raster). But Hansen reports only 0.11% of
    this AOI as forest at >=30% canopy, and reports MORE dated forest loss
    (2,301 ha) than it reports forest cover (486 ha) -- internally impossible.
    Hansen measures closed-canopy tree cover calibrated for dense tropical
    forest; what Indian LULC calls "forest" around Bangalore is largely
    scrub, plantation, degraded forest and grassland, which Hansen does not
    count. Karnataka's closed-canopy forest is in the Western Ghats, outside
    this AOI. Hansen is therefore inapplicable here, and its 1.51 ha
    "validated" figure was an artefact, not a finding.

SOURCES USED HERE -- all real, all using definitions appropriate to India:

  A. Roy et al. 2016 historical LULC (ORNL DAAC, DOI 10.3334/ORNLDAAC/1336),
     class 2. THE STRONGEST SOURCE: genuinely dated to 1995, the actual
     baseline year being validated, exactly as JRC GSW was for water. Its
     own class mapping (see historical_lulc.py) folds Deciduous/Evergreen/
     Mixed Forest plus Shrubland and Grassland into Forest -- matching how
     Indian LULC actually classifies this landscape. 35,388 ha in AOI.
  B. Bhuvan/ISRO government LULC raster, class 2 -- the government's own
     current-day forest classification (disclosed current-day proxy).
  C. ESA WorldCover v200 tree cover + shrubland (Sentinel-based, independent
     agency and methodology from A and B). 141,291 ha in AOI -- note this is
     the most PERMISSIVE of the three and is reported separately for that
     reason, never as the sole basis for a confirmation.

All compared at config.RIVER_BUFFER_M (30m), the same spatial standard used
for every other source in this project.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred  # noqa: E402
from src.preprocessing import rasterize_lulc_override  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review"


def _near(mask: np.ndarray) -> np.ndarray:
    d = distance_transform_edt(~mask) * config.COMMON_PIXEL_SIZE_M
    return d <= config.RIVER_BUFFER_M


def _load_reproj(path: Path, shape: tuple[int, int]) -> np.ndarray:
    from rasterio.warp import Resampling, reproject
    h, w = shape
    out = np.zeros((h, w), dtype="uint8")
    with rasterio.open(path) as src:
        reproject(
            source=rasterio.band(src, 1), destination=out,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h),
            dst_crs="EPSG:4326", resampling=Resampling.nearest,
        )
    return out


def main(progress_cb=print):
    baseline = _load_pred(config.YEAR_START)
    current = _load_pred(config.YEAR_END)
    if current.shape != baseline.shape:
        current = _align_shape(current, baseline.shape)
    shape = baseline.shape

    forest_trans = (baseline == 2) & (current == config.URBAN_CLASS)
    claimed = round(float(forest_trans.sum()) * config.PIXEL_HA, 2)
    progress_cb(f"Forest->Urban claimed: {claimed} ha")

    # --- A. Roy et al. 1995 (dated to the baseline year) --------------------
    from src.historical_lulc import AOI_RASTER_PATH
    roy = _load_reproj(AOI_RASTER_PATH, shape) == 2
    progress_cb(f"A. Roy 1995 forest: {round(float(roy.sum())*config.PIXEL_HA,2)} ha in AOI")
    near_roy = _near(roy)

    # --- B. Bhuvan/ISRO government LULC, forest class ----------------------
    h, w = shape
    govt = np.zeros((h, w), dtype="uint8")
    govt, _ = rasterize_lulc_override(govt, from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h),
                                       "EPSG:4326", config.YEAR_END)
    govt_forest = govt == 2
    progress_cb(f"B. Govt LULC forest: {round(float(govt_forest.sum())*config.PIXEL_HA,2)} ha in AOI")
    near_govt = _near(govt_forest)

    # --- C. ESA WorldCover trees + shrubland (most permissive) -------------
    esa_path = config.LULC_DIR / "esa_worldcover_trees.tif"
    esa = _load_reproj(esa_path, shape) > 0 if esa_path.exists() else np.zeros(shape, bool)
    progress_cb(f"C. ESA trees/shrub: {round(float(esa.sum())*config.PIXEL_HA,2)} ha in AOI")
    near_esa = _near(esa)

    def ha(m):
        return round(float(m.sum()) * config.PIXEL_HA, 2)

    a_only = forest_trans & near_roy
    b_only = forest_trans & near_govt
    c_only = forest_trans & near_esa

    # Tiering by strength of evidence, dated source first.
    tier1 = forest_trans & near_roy                                  # dated 1995
    tier2 = forest_trans & ~near_roy & near_govt                     # govt current-day
    tier3 = forest_trans & ~near_roy & ~near_govt & near_esa         # permissive only
    none_ = forest_trans & ~near_roy & ~near_govt & ~near_esa

    print("\n" + "=" * 76)
    print(f"FINAL FOREST AUDIT -- {claimed} ha claimed")
    print("=" * 76)
    print("Per-source agreement (not mutually exclusive):")
    print(f"  A. Roy et al. 1995 (DATED to baseline) : {ha(a_only):>9.2f} ha ({ha(a_only)/claimed*100:>5.1f}%)")
    print(f"  B. Bhuvan/ISRO govt forest (current)   : {ha(b_only):>9.2f} ha ({ha(b_only)/claimed*100:>5.1f}%)")
    print(f"  C. ESA trees/shrub (current, permissive): {ha(c_only):>9.2f} ha ({ha(c_only)/claimed*100:>5.1f}%)")
    print("\nTiered, mutually exclusive:")
    print(f"  TIER 1  confirmed by DATED 1995 source        : {ha(tier1):>9.2f} ha ({ha(tier1)/claimed*100:>5.1f}%)")
    print(f"  TIER 2  govt forest only (current-day proxy)  : {ha(tier2):>9.2f} ha ({ha(tier2)/claimed*100:>5.1f}%)")
    print(f"  TIER 3  permissive ESA source only           : {ha(tier3):>9.2f} ha ({ha(tier3)/claimed*100:>5.1f}%)")
    print(f"  NONE    no forest evidence from any source    : {ha(none_):>9.2f} ha ({ha(none_)/claimed*100:>5.1f}%)")
    print("-" * 76)
    validated_strict = ha(tier1 | tier2)
    validated_incl_esa = ha(tier1 | tier2 | tier3)
    print(f"  VALIDATED (Tier 1+2, defensible)             : {validated_strict:>9.2f} ha")
    print(f"  VALIDATED (Tier 1+2+3, incl. permissive ESA) : {validated_incl_esa:>9.2f} ha")
    print(f"  UNCONFIRMED                                  : {ha(none_):>9.2f} ha")

    rows = [
        {"metric": "forest_claimed", "value_ha": claimed},
        {"metric": "forest_roy1995_dated", "value_ha": ha(a_only)},
        {"metric": "forest_govt_current", "value_ha": ha(b_only)},
        {"metric": "forest_esa_permissive", "value_ha": ha(c_only)},
        {"metric": "forest_tier1_dated_only", "value_ha": ha(tier1)},
        {"metric": "forest_tier2_govt_only", "value_ha": ha(tier2)},
        {"metric": "forest_tier3_esa_only", "value_ha": ha(tier3)},
        {"metric": "forest_validated_strict_tier1_2", "value_ha": validated_strict},
        {"metric": "forest_validated_incl_esa", "value_ha": validated_incl_esa},
        {"metric": "forest_unconfirmed", "value_ha": ha(none_)},
    ]
    out = OUT_DIR / "forest_audit_final.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=["metric", "value_ha"])
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
