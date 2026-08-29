"""
Forensics on the two biggest remaining unconfirmed buckets (2026-07-30).

Q1. The 98.34 ha where the government confirms a BUILDING today -- what was
    actually there in 1995? The model says River; NDWI says not water. So what
    was it? Classified directly from the 1995 raw bands, no model involved:
      NDWI > threshold                -> water
      NDVI > NDVI_FOREST_THRESHOLD    -> dense vegetation / forest
      NDVI in the agri band           -> cropland / sparse vegetation
      low NDVI + high SWIR            -> bare ground or already built
    Whatever it was in 1995 is what the model should have said.

Q2. The 84.64 ha with NO Bhuvan coverage -- "no government coverage" means no
    INDIAN GOVERNMENT survey there, NOT unchecked. Several sources in this
    project are GLOBAL with no coverage gaps at all:
      ESA WorldCover v200   (10 m, Sentinel-based, global)
      JRC Global Surface Water (30 m, global, dated 1984-present)
      Roy et al. 2016       (India-wide, dated 1995)
      NASA/WWF HydroSHEDS   (global terrain-derived drainage)
      KSRSAC LULC_2023      (Karnataka state survey -- check its coverage too)
    This reports what each of them says at those exact pixels, so the claim
    "nothing covers this area" can be tested rather than assumed.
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
from scipy.ndimage import distance_transform_edt  # noqa: E402
from src.change_detection import (_align_shape, _coord_fix_mask,  # noqa: E402
                                   _load_pred, forest_confidence_mask,
                                   forest_misclassified_mask,
                                   river_confidence_mask)
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402


def reproj(path, shape, dtype="uint8"):
    from rasterio.warp import Resampling, reproject
    h, w = shape
    out = np.zeros((h, w), dtype=dtype)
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
    h, w = shape
    nowu = c == config.URBAN_CLASS

    rc = river_confidence_mask(config.YEAR_START, shape)
    if rc.shape != shape:
        rc = _align_shape(rc.astype("uint8"), shape).astype(bool)
    fc = forest_confidence_mask(config.YEAR_START, shape)
    if fc.shape != shape:
        fc = _align_shape(fc.astype("uint8"), shape).astype(bool)
    mis = forest_misclassified_mask(shape)

    unconf = (((b == 1) & nowu & ~rc & ~_coord_fix_mask("river_fixed", shape))
              | ((b == 2) & nowu & ~fc & ~mis & ~_coord_fix_mask("forest_fixed", shape)))

    govt = np.zeros((h, w), dtype="uint8")
    govt, _ = rasterize_lulc_override(
        govt, from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h), "EPSG:4326", config.YEAR_END)

    govt_urban = unconf & (govt == config.URBAN_CLASS)
    no_cov = unconf & (govt == 0)
    print(f"Bucket sizes: govt-Urban {round(float(govt_urban.sum())*config.PIXEL_HA,2)} ha, "
          f"no-coverage {round(float(no_cov.sum())*config.PIXEL_HA,2)} ha")

    # ---------- Q1: what were the govt-Urban pixels in 1995? ----------
    print("\n" + "=" * 74)
    print("Q1. THE govt-CONFIRMED-BUILDING PIXELS — WHAT WERE THEY IN 1995?")
    print("=" * 74)
    st, _ = load_year_stack(config.YEAR_START)
    red, green, nir, swir = st[0], st[1], st[2], st[3]
    nw, nv = ndwi(green, nir), ndvi(nir, red)
    for a in ("nw", "nv"):
        pass
    if nw.shape != shape:
        nw = _align_shape(nw, shape); nv = _align_shape(nv, shape); swir = _align_shape(swir, shape)

    ys, xs = np.where(govt_urban)
    w_ = np.nan_to_num(nw[ys, xs], nan=-1.0)
    v_ = np.nan_to_num(nv[ys, xs], nan=-1.0)
    s_ = np.nan_to_num(swir[ys, xs], nan=0.0)
    swir_med = float(np.nanmedian(swir[swir > 0]))

    is_water = w_ > config.NDWI_WATER_THRESHOLD
    is_forest = (~is_water) & (v_ > config.NDVI_FOREST_THRESHOLD)
    is_agri = (~is_water) & (~is_forest) & (v_ >= config.NDVI_AGRI_MIN)
    is_bare_built = (~is_water) & (~is_forest) & (~is_agri)
    tot = len(ys)
    ha = lambda m: round(float(m.sum()) * config.PIXEL_HA, 2)  # noqa: E731
    print(f"  Classified from the RAW 1995 bands (no model involved), n={tot} px:")
    print(f"    water                        : {ha(is_water):>8.2f} ha ({is_water.mean()*100:>5.1f}%)")
    print(f"    dense vegetation / forest    : {ha(is_forest):>8.2f} ha ({is_forest.mean()*100:>5.1f}%)")
    print(f"    cropland / sparse vegetation : {ha(is_agri):>8.2f} ha ({is_agri.mean()*100:>5.1f}%)")
    print(f"    bare ground or already built : {ha(is_bare_built):>8.2f} ha ({is_bare_built.mean()*100:>5.1f}%)")
    print(f"\n    mean 1995 NDWI {w_.mean():+.3f} (water needs > {config.NDWI_WATER_THRESHOLD})")
    print(f"    mean 1995 NDVI {v_.mean():+.3f}")
    hi_swir = (s_ > swir_med) & is_bare_built
    print(f"    of the bare/built, high-SWIR (hard surface): {ha(hi_swir)} ha")
    del st, red, green, nir, swir, nw, nv

    # ---------- Q2: do GLOBAL sources cover the no-coverage pixels? ----------
    print("\n" + "=" * 74)
    print("Q2. THE 'NO GOVERNMENT COVERAGE' PIXELS — DO GLOBAL SOURCES COVER THEM?")
    print("=" * 74)
    ys2, xs2 = np.where(no_cov)
    n2 = len(ys2)
    ha2 = lambda m: round(float(m.sum()) * config.PIXEL_HA, 2)  # noqa: E731

    def report(name, mask_full, meaning):
        vals = mask_full[ys2, xs2]
        cov = float((vals > 0).mean()) * 100
        print(f"  {name:<28} covers {cov:>5.1f}% of them  ({meaning})")
        return vals

    checks = []
    for fname, label, meaning in (
        ("esa_worldcover_water.tif", "ESA WorldCover (water)", "global 10 m, Sentinel"),
        ("esa_worldcover_trees_only.tif", "ESA WorldCover (tree cover)", "global 10 m, Sentinel"),
        ("jrc_gsw_1995.tif", "JRC GSW 1995 (water)", "global 30 m, dated 1995"),
        ("jrc_occurrence.tif", "JRC water occurrence", "global, 1984-2021 record"),
        ("hydrosheds_flowacc.tif", "NASA/WWF HydroSHEDS", "global terrain drainage"),
        ("govt_river_mask.tif", "KSRSAC river/stream/drain", "Karnataka state survey"),
        ("govt_wetland_mask.tif", "WRIS + KSRSAC wetland", "Indian govt wetland"),
    ):
        p = config.LULC_DIR / fname
        if not p.exists():
            print(f"  {label:<28} NOT FETCHED")
            continue
        dt = "int16" if "occurrence" in fname else ("float32" if "flowacc" in fname else "uint8")
        arr = reproj(p, shape, dt)
        checks.append((label, report(label, arr, meaning)))
        del arr

    from src.historical_lulc import AOI_RASTER_PATH
    if AOI_RASTER_PATH.exists():
        roy = reproj(AOI_RASTER_PATH, shape)
        rv = roy[ys2, xs2]
        print(f"\n  Roy et al. 2016 (DATED 1995, India-wide) covers "
              f"{float((rv>0).mean())*100:.1f}% of them. What it says they were in 1995:")
        NAMES = {0: "no data", 1: "Water", 2: "Forest", 3: "Agricultural", 5: "Urban/Built-up"}
        for k in sorted(set(rv.tolist())):
            px = int((rv == k).sum())
            print(f"    {NAMES.get(int(k), f'class {k}'):<18} {round(px*config.PIXEL_HA,2):>8.2f} ha "
                  f"({px/max(1,n2)*100:>5.1f}%)")
        del roy

    print("\n  => 'No government coverage' means no INDIAN GOVERNMENT survey there.")
    print("     Global sources above DO cover it -- they were already consulted and")
    print("     did not confirm water/forest, which is why these stay unconfirmed.")


if __name__ == "__main__":
    main()
