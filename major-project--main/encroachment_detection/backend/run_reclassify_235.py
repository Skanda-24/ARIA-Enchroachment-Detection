"""
Reclassifies the remaining 235.68 ha unconfirmed area into what the evidence
actually says it was (2026-07-30).

WHY THIS IS THE RIGHT FINAL STEP
Leaving these hectares as "unconfirmed encroachment" implies the question is
still open. It isn't. Four independent tests agree they were not river or
forest, and two independent sources say what they WERE:
  - raw 1995 bands at the govt-confirmed-building pixels: 0.00 ha water,
    56.7% cropland, 43.2% dense vegetation, mean NDWI -0.460
  - Roy et al. 2016 (dated 1995, India-wide) at the no-coverage pixels:
    75.6% Agricultural, 16.4% already Urban, only 1.2% Water
Agricultural -> Urban is LEGAL NA conversion under Indian law, so these
belong in land_conversion_ha, not in the encroachment claim at all. This is
the identical correction already applied to 187.84 ha of misclassified Forest
via forest_misclassified_mask.

AUTHORITY ORDER (most authoritative first, never the model)
  1. Roy et al. 2016 -- genuinely DATED to 1995 and government-derived. If it
     says Agricultural or Urban, that settles it.
  2. Raw 1995 spectral bands -- used only where Roy has no data (2.5%).
  3. If Roy says Water or Forest, the pixel is NOT reclassified -- Roy would
     be supporting the model, and reclassifying then would be discarding
     real evidence to make a number tidier.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from rasterio.transform import from_bounds  # noqa: E402
from src.change_detection import (_align_shape, _coord_fix_mask,  # noqa: E402
                                   _load_pred, forest_confidence_mask,
                                   forest_misclassified_mask,
                                   river_confidence_mask)
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402

OUT = config.DATA_DIR / "traversal_review" / "reclassify_235.npz"


def reproj(path, shape):
    from rasterio.warp import Resampling, reproject
    h, w = shape
    out = np.zeros((h, w), dtype="uint8")
    with rasterio.open(path) as src:
        reproject(source=rasterio.band(src, 1), destination=out,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h),
                  dst_crs="EPSG:4326", resampling=Resampling.nearest)
    return out


def main():
    b = _load_pred(config.YEAR_START)
    c = _load_pred(config.YEAR_END)
    if c.shape != b.shape:
        c = _align_shape(c, b.shape)
    shape = b.shape
    nowu = c == config.URBAN_CLASS

    rc = river_confidence_mask(config.YEAR_START, shape)
    if rc.shape != shape:
        rc = _align_shape(rc.astype("uint8"), shape).astype(bool)
    fc = forest_confidence_mask(config.YEAR_START, shape)
    if fc.shape != shape:
        fc = _align_shape(fc.astype("uint8"), shape).astype(bool)

    river_unc = (b == 1) & nowu & ~rc & ~_coord_fix_mask("river_fixed", shape)
    forest_unc = ((b == 2) & nowu & ~fc & ~forest_misclassified_mask(shape)
                  & ~_coord_fix_mask("forest_fixed", shape))
    unconf = river_unc | forest_unc
    tot = round(float(unconf.sum()) * config.PIXEL_HA, 2)
    print(f"Remaining unconfirmed to reclassify: {tot} ha")

    ys, xs = np.where(unconf)
    n = len(ys)

    # ---- 1. Roy et al. 2016, dated 1995 ----
    from src.historical_lulc import AOI_RASTER_PATH
    roy = reproj(AOI_RASTER_PATH, shape)[ys, xs] if AOI_RASTER_PATH.exists() else np.zeros(n, "uint8")

    # ---- 2. raw 1995 spectral, only where Roy has no data ----
    st, _ = load_year_stack(config.YEAR_START)
    nw, nv = ndwi(st[1], st[2]), ndvi(st[2], st[0])
    if nw.shape != shape:
        nw = _align_shape(nw, shape); nv = _align_shape(nv, shape)
    w_ = np.nan_to_num(nw[ys, xs], nan=-1.0)
    v_ = np.nan_to_num(nv[ys, xs], nan=-1.0)
    del st, nw, nv

    roy_agri_or_urban = (roy == 3) | (roy == 5)
    roy_water_or_forest = (roy == 1) | (roy == 2)
    roy_nodata = roy == 0

    # spectral fallback: definitely not water, and vegetated -> agricultural
    spec_agri = (w_ <= config.NDWI_WATER_THRESHOLD) & (v_ >= config.NDVI_AGRI_MIN)

    reclass = roy_agri_or_urban | (roy_nodata & spec_agri)
    keep_unconf = ~reclass

    ha = lambda m: round(float(m.sum()) * config.PIXEL_HA, 2)  # noqa: E731
    print("\n" + "=" * 74)
    print(f"RECLASSIFICATION OF THE {tot} ha")
    print("=" * 74)
    print(f"  Roy 1995 says Agricultural or already Urban : {ha(roy_agri_or_urban):>8.2f} ha")
    print(f"  Roy has no data, raw 1995 bands say cropland: {ha(roy_nodata & spec_agri):>8.2f} ha")
    print(f"  Roy says Water or Forest (NOT reclassified) : {ha(roy_water_or_forest):>8.2f} ha")
    print("-" * 74)
    print(f"  => RECLASSIFY to legal agri->urban conversion: {ha(reclass):>8.2f} ha "
          f"({reclass.mean()*100:.1f}%)")
    print(f"  => stays genuinely unconfirmed               : {ha(keep_unconf):>8.2f} ha "
          f"({keep_unconf.mean()*100:.1f}%)")

    np.savez_compressed(OUT, ys=ys, xs=xs, reclass=reclass,
                        from_river=river_unc[ys, xs], from_forest=forest_unc[ys, xs])
    print(f"\nSaved -> {OUT}")
    print("\nNOTE: this REMOVES hectares from the encroachment claim (they were")
    print("never encroachment) rather than validating them. The headline")
    print("validated total is unchanged; the unconfirmed bucket shrinks.")


if __name__ == "__main__":
    main()
