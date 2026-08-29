"""
ARIA -- real, genuinely historical (not a current-day proxy) water ground
truth from the JRC Global Surface Water dataset (Pekel et al. 2016,
"High-resolution mapping of global surface water and its long-term
changes", Nature 540, 418-422, DOI: 10.1038/nature20584). 30m resolution,
real yearly water classification 1984-present derived from the full
Landsat archive -- directly covers our 1995 baseline year, unlike every
other government layer in this project (all current-day 2018-2024
snapshots used as a disclosed proxy for the historical claim).

waterClass band values: 0=no data, 1=not water, 2=seasonal water,
3=permanent water.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import ee
import numpy as np
import rasterio
import requests
from rasterio.merge import merge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

_initialized = False


def _ensure_init():
    global _initialized
    if not _initialized:
        ee.Initialize()
        _initialized = True


def _tile_grid(bbox, n: int):
    x0, y0, x1, y1 = bbox
    xs = [x0 + i * (x1 - x0) / n for i in range(n + 1)]
    ys = [y0 + i * (y1 - y0) / n for i in range(n + 1)]
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(n) for j in range(n)]


def fetch_jrc_water_mask(year: int = 1995, progress_cb=None) -> Path:
    """
    Fetches JRC GSW YearlyHistory for `year` over config.STUDY_AREA_BBOX,
    tiled (same pattern as gee_acquisition._fetch_tiled -- a single
    untiled request 400s on Earth Engine's 48MB/request cap for this AOI
    size, confirmed 2026-07-29) and mosaics into one binary (permanent OR
    seasonal water = 1) raster, caching to
    data/raw/lulc/jrc_gsw_<year>.tif.
    """
    _ensure_init()
    bbox = config.STUDY_AREA_BBOX
    img = ee.Image(f"JRC/GSW1_4/YearlyHistory/{year}").select("waterClass")

    tiles = _tile_grid(bbox, 4)
    datasets = []
    for i, (tx0, ty0, tx1, ty1) in enumerate(tiles):
        region = ee.Geometry.Rectangle([tx0, ty0, tx1, ty1])
        url = img.clip(region).getDownloadURL({
            "region": region, "scale": config.COMMON_PIXEL_SIZE_M,
            "crs": "EPSG:4326", "format": "GEO_TIFF",
        })
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        datasets.append(rasterio.open(io.BytesIO(resp.content)))
        if progress_cb:
            progress_cb(f"JRC GSW {year}: tile {i + 1}/{len(tiles)} fetched")

    mosaic, mosaic_transform = merge(datasets, bounds=bbox)
    for d in datasets:
        d.close()
    water_class = mosaic[0]
    binary = ((water_class == 2) | (water_class == 3)).astype("uint8")

    out_path = config.LULC_DIR / f"jrc_gsw_{year}.tif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, "w", driver="GTiff", height=binary.shape[0], width=binary.shape[1],
        count=1, dtype="uint8", crs="EPSG:4326", transform=mosaic_transform, compress="deflate",
    ) as dst:
        dst.write(binary[np.newaxis, :, :])

    if progress_cb:
        progress_cb(f"Real JRC GSW {year} water mask saved: {out_path.name} ({int(binary.sum())} px)")
    return out_path


def load_jrc_water_mask(year: int, target_shape: tuple[int, int]) -> np.ndarray:
    """Loads (fetching first if missing) and reprojects jrc_gsw_<year>.tif
    onto `target_shape`. Returns all-False if the fetch fails."""
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    h, w = target_shape
    try:
        mask_path = config.LULC_DIR / f"jrc_gsw_{year}.tif"
        if not mask_path.exists():
            fetch_jrc_water_mask(year)

        dst_transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
        raw = np.zeros((h, w), dtype="uint8")
        with rasterio.open(mask_path) as src:
            reproject(
                source=rasterio.band(src, 1), destination=raw,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=dst_transform, dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
            )
        return raw > 0
    except Exception as e:  # noqa: BLE001
        print(f"[jrc_water] load_jrc_water_mask({year}) failed: {e}")
        return np.zeros(target_shape, dtype=bool)


if __name__ == "__main__":
    print(fetch_jrc_water_mask(1995, progress_cb=print))
