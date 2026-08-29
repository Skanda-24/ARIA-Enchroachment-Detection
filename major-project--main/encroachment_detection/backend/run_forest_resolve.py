"""
ARIA -- RESOLVE the 712.01 ha of unconfirmed Forest encroachment, using the
same method that resolved the 923 ha River question (2026-07-30).

THE RIVER PRECEDENT
For River we ran a 32-year NDWI trajectory over every unconfirmed pixel and
found 922.00 of 923.39 ha was never water in the entire satellite record ->
model error, not hidden encroachment. Resolved by REMOVING it from the claim.

WHY FOREST NEEDS A DIFFERENT DISCRIMINATOR
A single-year NDVI threshold cannot separate forest from cropland (both exceed
0.4 at peak growth) -- that failure is documented in METHODOLOGY_NOTES.md §4.
But PERSISTENCE can: tree canopy is perennial and holds high NDVI across most
years, while cropland swings with planting/harvest/monsoon and drops out
repeatedly. So instead of "was NDVI high once", this asks "was NDVI high in
most of this pixel's own pre-urbanisation years" -- a real structural
difference between trees and crops, not a threshold guess.

Each pixel is scored ONLY on its own pre-transition years (the year it first
became Urban is located from the real year-by-year predictions), so forest
cleared early in the record isn't unfairly failed for the years after it was
already concrete.

PLUS A STRICTER THIRD SOURCE
The earlier forest audit used ESA WorldCover classes 10+20 (tree cover AND
shrubland) as one mask, which covered 32% of the AOI -- too permissive to
carry a headline, so it was excluded from validation. Class 10 alone (actual
tree cover) is far more specific and IS defensible. Fetched here separately.

OUTCOME PER PIXEL
  CONFIRMED-VEGETATION : persistent canopy in its own pre-urban years, or
                         inside real ESA tree cover -> genuine natural
                         vegetation lost to construction
  MODEL ERROR          : never vegetated at all before urbanising -> the
                         model was simply wrong; feed to the amplifier
  AMBIGUOUS            : intermittent (crop-like) -> stays disclosed
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.merge import merge
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import (_align_shape, _load_pred,  # noqa: E402
                                   forest_confidence_mask)
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi  # noqa: E402

ESA_TREES_ONLY = config.LULC_DIR / "esa_worldcover_trees_only.tif"
PERSIST_FRAC = 0.60      # >=60% of a pixel's own pre-urban years must show canopy
MIN_PRE_YEARS = 3


def fetch_esa_trees_only():
    """ESA WorldCover v200 class 10 (Tree cover) ONLY -- no shrubland."""
    if ESA_TREES_ONLY.exists():
        print(f"  cached: {ESA_TREES_ONLY.name}")
        return
    import ee
    ee.Initialize()
    bbox = config.STUDY_AREA_BBOX

    def grid(b, n):
        x0, y0, x1, y1 = b
        xs = [x0 + i * (x1 - x0) / n for i in range(n + 1)]
        ys = [y0 + i * (y1 - y0) / n for i in range(n + 1)]
        return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(n) for j in range(n)]

    img = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").eq(10)
    ds = []
    for i, (a, b_, c, d) in enumerate(grid(bbox, 4)):
        r = ee.Geometry.Rectangle([a, b_, c, d])
        url = img.clip(r).getDownloadURL({"region": r, "scale": config.COMMON_PIXEL_SIZE_M,
                                          "crs": "EPSG:4326", "format": "GEO_TIFF"})
        resp = requests.get(url, timeout=180)
        resp.raise_for_status()
        ds.append(rasterio.open(io.BytesIO(resp.content)))
        print(f"    tile {i+1}/16")
    mos, tr = merge(ds, bounds=bbox)
    for d_ in ds:
        d_.close()
    arr = (mos[0] > 0).astype("uint8")
    with rasterio.open(ESA_TREES_ONLY, "w", driver="GTiff", height=arr.shape[0],
                       width=arr.shape[1], count=1, dtype="uint8", crs="EPSG:4326",
                       transform=tr, compress="deflate") as dst:
        dst.write(arr[np.newaxis, :, :])
    print(f"  saved {ESA_TREES_ONLY.name}: {round(float(arr.sum())*config.PIXEL_HA,2)} ha tree cover in AOI")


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
    print("\n[1] Fetching ESA WorldCover TREE COVER ONLY (class 10, no shrubland)...")
    fetch_esa_trees_only()

    base = _load_pred(config.YEAR_START)
    cur = _load_pred(config.YEAR_END)
    if cur.shape != base.shape:
        cur = _align_shape(cur, base.shape)
    shape = base.shape

    fc = forest_confidence_mask(config.YEAR_START, shape)
    if fc.shape != shape:
        fc = _align_shape(fc.astype("uint8"), shape).astype(bool)

    forest_trans = (base == 2) & (cur == config.URBAN_CLASS)
    unconfirmed = forest_trans & ~fc
    ys, xs = np.where(unconfirmed)
    n = len(ys)
    print(f"\n[2] Unconfirmed Forest->Urban to resolve: {round(n*config.PIXEL_HA,2)} ha ({n} px)")

    years = config.ALL_YEARS
    T = len(years)

    print(f"\n[3] Walking all {T} years: locating each pixel's urbanisation year "
          f"and scoring canopy persistence before it...")
    is_urban = np.zeros((T, n), dtype=bool)
    is_green = np.zeros((T, n), dtype=bool)
    have = np.zeros(T, dtype=bool)

    for ti, yr in enumerate(years):
        try:
            p = _load_pred(yr)
            if p.shape != shape:
                p = _align_shape(p, shape)
            is_urban[ti] = p[ys, xs] == config.URBAN_CLASS
            del p
        except Exception as e:  # noqa: BLE001
            print(f"    {yr}: pred unavailable ({e})")
        try:
            st, _ = load_year_stack(yr)
            nd = ndvi(st[2], st[0])
            if nd.shape != shape:
                nd = _align_shape(nd, shape)
            v = np.nan_to_num(nd[ys, xs], nan=-1.0)
            is_green[ti] = v > config.NDVI_FOREST_THRESHOLD
            have[ti] = True
            del st, nd
        except Exception as e:  # noqa: BLE001
            print(f"    {yr}: stack unavailable ({e})")
        if ti % 8 == 0:
            print(f"    {yr} done ({ti+1}/{T})")

    first_urban = np.full(n, T, dtype="int16")
    for ti in range(T - 1, -1, -1):
        first_urban[is_urban[ti]] = ti

    pre_n = np.zeros(n, dtype="int16")
    pre_green = np.zeros(n, dtype="int16")
    for ti in range(T):
        if not have[ti]:
            continue
        usable = ti < first_urban
        pre_n += usable
        pre_green += usable & is_green[ti]

    enough = pre_n >= MIN_PRE_YEARS
    frac = np.zeros(n, dtype="float32")
    np.divide(pre_green, np.maximum(pre_n, 1), out=frac, casting="unsafe")

    esa = reproj(ESA_TREES_ONLY, shape) > 0
    d = distance_transform_edt(~esa) * config.COMMON_PIXEL_SIZE_M
    near_esa = (d <= config.RIVER_BUFFER_M)[ys, xs]

    persistent = enough & (frac >= PERSIST_FRAC)
    never_green = pre_green == 0
    confirmed = persistent | near_esa
    model_error = never_green & ~near_esa
    ambiguous = ~confirmed & ~model_error

    ha = lambda m: round(float(m.sum()) * config.PIXEL_HA, 2)  # noqa: E731
    tot = round(n * config.PIXEL_HA, 2)

    print("\n" + "=" * 74)
    print(f"RESOLUTION OF THE {tot} ha UNCONFIRMED FOREST")
    print("=" * 74)
    print(f"  CONFIRMED as real vegetation lost   : {ha(confirmed):>9.2f} ha ({confirmed.mean()*100:>5.1f}%)")
    print(f"     - persistent canopy >= {int(PERSIST_FRAC*100)}% pre-urban yrs : {ha(persistent):>9.2f} ha")
    print(f"     - inside real ESA tree cover (30m)       : {ha(near_esa):>9.2f} ha")
    print(f"  MODEL ERROR (never vegetated at all): {ha(model_error):>9.2f} ha ({model_error.mean()*100:>5.1f}%)")
    print(f"  AMBIGUOUS (intermittent, crop-like) : {ha(ambiguous):>9.2f} ha ({ambiguous.mean()*100:>5.1f}%)")
    print("=" * 74)

    out = config.DATA_DIR / "traversal_review" / "forest_resolution.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ys=ys, xs=xs, confirmed=confirmed,
                        model_error=model_error, ambiguous=ambiguous)
    print(f"\nSaved per-pixel resolution -> {out}")
    print("\nNEXT: confirmed -> counts as validated; model_error -> suppressed by the amplifier.")


if __name__ == "__main__":
    main()
