"""
ARIA -- resolve the remaining 222.22 ha of AMBIGUOUS Forest (2026-07-30).

run_forest_resolve.py split the 712.01 ha unconfirmed Forest into:
    484.02 ha CONFIRMED  (persistent canopy, or real ESA tree cover)
      5.77 ha MODEL ERROR (never vegetated at all)
    222.22 ha AMBIGUOUS  (vegetated intermittently -- crop-like, not
                          canopy-like, so neither test settled it)

An intermittent-NDVI pixel is almost by definition NOT forest: tree canopy is
perennial. The real question for these is therefore not "was it forest?" but
"what WAS it?", because the answer changes which bucket the hectare belongs
in -- and leaving it in "Forest encroachment" would be wrong either way.

Three real, independent checks decide it:

  1. GOVERNMENT'S OWN 1995-ERA CLASS (Roy et al. 2016, dated). If Roy maps
     the pixel as Agricultural in 1995, the model calling it Forest is a
     straightforward misclassification -- and the transition is then
     agri->urban, i.e. LEGAL land conversion, not encroachment at all.
  2. CROP SEASONALITY. Real cropland swings between bare and green within
     the growing cycle. Measured as the spread (p90-p10) of NDVI across the
     pixel's own pre-urban years: high spread = cultivated, low = stable
     cover. This is what actually separates a farmed plot from scrub.
  3. CURRENT GOVERNMENT CLASS as corroboration.

Anything these three cannot place stays honestly unconfirmed -- but it is
reported as a number, not left as an open question.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred  # noqa: E402
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402
from src.spectral import ndvi  # noqa: E402

RES = config.DATA_DIR / "traversal_review" / "forest_resolution.npz"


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
    z = np.load(RES)
    ys, xs, amb = z["ys"], z["xs"], z["ambiguous"].astype(bool)
    ys, xs = ys[amb], xs[amb]
    n = len(ys)
    print(f"Ambiguous Forest pixels to resolve: {round(n*config.PIXEL_HA,2)} ha ({n} px)")

    base = _load_pred(config.YEAR_START)
    cur = _load_pred(config.YEAR_END)
    if cur.shape != base.shape:
        cur = _align_shape(cur, base.shape)
    shape = base.shape
    h, w = shape

    # --- 1. Roy et al. 1995 class at these pixels ---
    from src.historical_lulc import AOI_RASTER_PATH
    roy = reproj(AOI_RASTER_PATH, shape)[ys, xs] if AOI_RASTER_PATH.exists() else np.zeros(n, "uint8")

    # --- 3. current government class ---
    govt = np.zeros((h, w), dtype="uint8")
    govt, _ = rasterize_lulc_override(
        govt, from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h), "EPSG:4326", config.YEAR_END)
    govt_v = govt[ys, xs]

    # --- 2. crop seasonality across each pixel's own pre-urban years ---
    years = config.ALL_YEARS
    T = len(years)
    vals = np.full((T, n), np.nan, dtype="float32")
    urb = np.zeros((T, n), dtype=bool)
    print("Walking 32 years for NDVI spread + urbanisation timing...")
    for ti, yr in enumerate(years):
        try:
            p = _load_pred(yr)
            if p.shape != shape:
                p = _align_shape(p, shape)
            urb[ti] = p[ys, xs] == config.URBAN_CLASS
            del p
        except Exception:  # noqa: BLE001
            pass
        try:
            st, _ = load_year_stack(yr)
            nd = ndvi(st[2], st[0])
            if nd.shape != shape:
                nd = _align_shape(nd, shape)
            vals[ti] = nd[ys, xs]
            del st, nd
        except Exception:  # noqa: BLE001
            pass
        if ti % 8 == 0:
            print(f"  {yr} ({ti+1}/{T})")

    first_urban = np.full(n, T, dtype="int16")
    for ti in range(T - 1, -1, -1):
        first_urban[urb[ti]] = ti

    pre = np.arange(T)[:, None] < first_urban[None, :]
    masked = np.where(pre, vals, np.nan)
    with np.errstate(all="ignore"):
        p90 = np.nanpercentile(masked, 90, axis=0)
        p10 = np.nanpercentile(masked, 10, axis=0)
    spread = np.nan_to_num(p90 - p10, nan=0.0)

    CROP_SPREAD = 0.25   # NDVI swing across years typical of a cultivated plot
    seasonal = spread >= CROP_SPREAD

    roy_agri = roy == 3
    govt_agri = govt_v == 3

    # Decision, most authoritative evidence first.
    is_agri = roy_agri | (seasonal & govt_agri) | (seasonal & roy_agri)
    reclass_agri = is_agri
    still_unknown = ~reclass_agri

    ha = lambda m: round(float(m.sum()) * config.PIXEL_HA, 2)  # noqa: E731
    tot = round(n * config.PIXEL_HA, 2)

    print("\n" + "=" * 74)
    print(f"RESOLUTION OF THE {tot} ha AMBIGUOUS FOREST")
    print("=" * 74)
    print(f"  Roy 1995 says Agricultural            : {ha(roy_agri):>9.2f} ha")
    print(f"  Crop-like NDVI seasonality (>={CROP_SPREAD})   : {ha(seasonal):>9.2f} ha")
    print(f"  Government currently says Agricultural : {ha(govt_agri):>9.2f} ha")
    print("-" * 74)
    print(f"  => RECLASSIFY as agricultural land     : {ha(reclass_agri):>9.2f} ha ({reclass_agri.mean()*100:.1f}%)")
    print(f"     (was never forest -- so this is LEGAL agri->urban conversion,")
    print(f"      not forest encroachment. Removed from the encroachment claim.)")
    print(f"  => genuinely undetermined              : {ha(still_unknown):>9.2f} ha ({still_unknown.mean()*100:.1f}%)")
    print("=" * 74)

    out = config.DATA_DIR / "traversal_review" / "forest_ambiguous_resolution.npz"
    np.savez_compressed(out, ys=ys, xs=xs, reclass_agri=reclass_agri, still_unknown=still_unknown)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
