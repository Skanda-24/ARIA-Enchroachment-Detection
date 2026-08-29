"""
Programmatic coordinate-based resolution of the 269 ha unconfirmed area.

THE BUG THIS FIXES (in my own earlier method)
change_detection.river_confidence_mask gives every GOVERNMENT source a 30 m
spatial tolerance via _near(), to absorb registration error between datasets
on different grids. But the raw 32-year NDWI trajectory test applied ZERO
tolerance -- it asked "was this exact pixel wet?" That inconsistency is why
visual review of cluster #2 (Kadirayyanapalya) showed an obvious dark,
water-like patch immediately ADJACENT to the cluster in 1995-1997 that the
numeric test scored as bone dry. At 30 m Landsat resolution a one-pixel
offset is enough to lose a real signal entirely.

Applying the project's OWN existing 30 m standard consistently to the direct
observation is a correction, not a relaxation.

THE TEST -- and it must be an encroachment signature, not merely "wet once"
A pixel is confirmed only if BOTH hold:
  1. PROXIMITY: real water (NDWI > threshold) existed within
     config.RIVER_BUFFER_M of it in at least one early year (1995-2004).
  2. DECLINE: that neighbourhood was WETTER early than it is now
     (early wet fraction > late wet fraction). This is what distinguishes a
     genuinely lost water body from a place that is simply near water and
     always has been -- without it, land beside a surviving lake would
     confirm forever, which would be the exact over-claiming this whole
     audit exists to prevent.

Forest gets the identical treatment using NDVI and canopy decline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from src.change_detection import (_align_shape, _load_pred,  # noqa: E402
                                   forest_confidence_mask,
                                   forest_misclassified_mask,
                                   river_confidence_mask)
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402

EARLY = list(range(1995, 2005))
LATE = list(range(2022, 2027))
OUT = config.DATA_DIR / "traversal_review" / "coord_fix_269.npz"


def main():
    b = _load_pred(config.YEAR_START)
    c = _load_pred(config.YEAR_END)
    if c.shape != b.shape:
        c = _align_shape(c, b.shape)
    shape = b.shape
    now_urban = c == config.URBAN_CLASS

    rc = river_confidence_mask(config.YEAR_START, shape)
    if rc.shape != shape:
        rc = _align_shape(rc.astype("uint8"), shape).astype(bool)
    fc = forest_confidence_mask(config.YEAR_START, shape)
    if fc.shape != shape:
        fc = _align_shape(fc.astype("uint8"), shape).astype(bool)
    mis = forest_misclassified_mask(shape)

    river_unc = (b == 1) & now_urban & ~rc
    forest_unc = (b == 2) & now_urban & ~fc & ~mis
    print(f"River unconfirmed : {round(float(river_unc.sum())*config.PIXEL_HA,2)} ha")
    print(f"Forest unconfirmed: {round(float(forest_unc.sum())*config.PIXEL_HA,2)} ha")

    # dilation radius in pixels for the project's standard 30 m tolerance
    rad = max(1, int(round(config.RIVER_BUFFER_M / config.COMMON_PIXEL_SIZE_M)))
    struct = np.ones((2 * rad + 1, 2 * rad + 1), dtype=bool)
    print(f"\nSpatial tolerance: {config.RIVER_BUFFER_M} m ({rad} px radius) "
          f"-- same standard already used for every government source")

    near_water_early = np.zeros(shape, dtype=bool)
    near_forest_early = np.zeros(shape, dtype=bool)
    water_early_n = np.zeros(shape, dtype="int16")
    water_late_n = np.zeros(shape, dtype="int16")
    forest_early_n = np.zeros(shape, dtype="int16")
    forest_late_n = np.zeros(shape, dtype="int16")

    for yr in config.ALL_YEARS:
        if yr not in EARLY and yr not in LATE:
            continue
        try:
            st, _ = load_year_stack(yr)
            nw = ndwi(st[1], st[2])
            nv = ndvi(st[2], st[0])
            if nw.shape != shape:
                nw = _align_shape(nw, shape)
                nv = _align_shape(nv, shape)
            wet = np.nan_to_num(nw, nan=-1.0) > config.NDWI_WATER_THRESHOLD
            grn = np.nan_to_num(nv, nan=-1.0) > config.NDVI_FOREST_THRESHOLD
            wet_d = binary_dilation(wet, structure=struct)
            grn_d = binary_dilation(grn, structure=struct)
            if yr in EARLY:
                near_water_early |= wet_d
                near_forest_early |= grn_d
                water_early_n += wet_d
                forest_early_n += grn_d
            else:
                water_late_n += wet_d
                forest_late_n += grn_d
            del st, nw, nv, wet, grn, wet_d, grn_d
            print(f"  {yr} done")
        except Exception as e:  # noqa: BLE001
            print(f"  {yr}: unavailable ({e})")

    n_early, n_late = len(EARLY), len(LATE)
    water_declined = (water_early_n / n_early) > (water_late_n / n_late)
    forest_declined = (forest_early_n / n_early) > (forest_late_n / n_late)

    river_fixed = river_unc & near_water_early & water_declined
    forest_fixed = forest_unc & near_forest_early & forest_declined

    ha = lambda m: round(float(m.sum()) * config.PIXEL_HA, 2)  # noqa: E731
    print("\n" + "=" * 74)
    print("COORDINATE-BASED RESOLUTION (30 m tolerance + decline requirement)")
    print("=" * 74)
    print(f"  RIVER  unconfirmed {ha(river_unc):>8.2f} ha")
    print(f"    water existed within 30 m in an early year : {ha(river_unc & near_water_early):>8.2f} ha")
    print(f"    AND that neighbourhood has since dried     : {ha(river_fixed):>8.2f} ha  <-- CONFIRMED")
    print(f"    remaining unconfirmed                      : {ha(river_unc & ~river_fixed):>8.2f} ha")
    print(f"\n  FOREST unconfirmed {ha(forest_unc):>8.2f} ha")
    print(f"    canopy existed within 30 m in an early year : {ha(forest_unc & near_forest_early):>8.2f} ha")
    print(f"    AND that neighbourhood has since lost it    : {ha(forest_fixed):>8.2f} ha  <-- CONFIRMED")
    print(f"    remaining unconfirmed                       : {ha(forest_unc & ~forest_fixed):>8.2f} ha")
    total_fixed = ha(river_fixed) + ha(forest_fixed)
    print("-" * 74)
    print(f"  TOTAL newly CONFIRMED : {round(total_fixed,2)} ha of 269.24")
    print(f"  still unconfirmed     : {round(269.24 - total_fixed,2)} ha")

    np.savez_compressed(OUT, river_fixed=river_fixed, forest_fixed=forest_fixed)
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
