"""
ARIA -- real, genuinely dated forest ground truth from the Hansen/UMD Global
Forest Change dataset (Hansen et al. 2013, "High-Resolution Global Maps of
21st-Century Forest Cover Change", Science 342, 850-853, DOI:
10.1126/science.1244693). 30m resolution, produced from the full Landsat
archive.

WHY THIS DATASET EXISTS IN THIS PROJECT
Added 2026-07-30 after a real audit found NDVI cannot validate the Forest
class. NDWI worked for River because it is genuinely water-specific, but
NDVI > config.NDVI_FOREST_THRESHOLD is met by healthy cropland as well as
tree canopy -- two independent NDVI measures of the same Forest->Urban claim
disagreed wildly (20.3% vs 96.0%), which is a property of the index, not of
the land. Hansen is the correct instrument: it measures TREE CANOPY
specifically, and it is temporally dated rather than a current-day proxy.

Bands used:
  treecover2000 -- percent tree canopy cover in the year 2000, 0-100.
      This is the closest genuinely-dated forest baseline available for a
      1995 claim (5 years later, versus the current-day 2018-2024 surveys
      used elsewhere and disclosed as proxies). Forest is taken as
      >= TREECOVER_THRESHOLD percent.
  lossyear -- year of stand-replacement forest loss, 1=2001 ... N=2000+N,
      0 = no loss detected. This is the strongest possible corroboration of
      a forest->urban claim: an independent, dated record that tree cover at
      that exact pixel was actually destroyed, and when.

Disclosed limitation: treecover2000 is dated 2000, not 1995. Forest that was
cleared between 1995 and 2000 would not appear as canopy here, so this source
can under-credit very early encroachment. It is used additively (it can only
confirm, never remove evidence), the same pattern as every other source in
change_detection.river_confidence_mask.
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

# Current (non-deprecated) Hansen asset -- the 2023_v1_11 asset GEE previously
# served now emits a deprecation warning pointing here (checked 2026-07-30).
HANSEN_ASSET = "UMD/hansen/global_forest_change_2025_v1_13"
TREECOVER_THRESHOLD = 30   # percent canopy; the standard FAO/Hansen forest
                            # definition threshold, not a tuned value.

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


def fetch_hansen(progress_cb=None) -> tuple[Path, Path]:
    """
    Fetches Hansen treecover2000 and lossyear over config.STUDY_AREA_BBOX,
    tiled 4x4 (Earth Engine enforces a 48MB/request cap -- same constraint
    already handled in jrc_water.fetch_jrc_water_mask). Caches to
    data/raw/lulc/hansen_treecover2000.tif and hansen_lossyear.tif.
    """
    _ensure_init()
    bbox = config.STUDY_AREA_BBOX
    img = ee.Image(HANSEN_ASSET)
    tiles = _tile_grid(bbox, 4)

    outputs = {}
    for band, fname, dtype in (("treecover2000", "hansen_treecover2000.tif", "uint8"),
                                ("lossyear", "hansen_lossyear.tif", "uint8")):
        datasets = []
        for i, (tx0, ty0, tx1, ty1) in enumerate(tiles):
            region = ee.Geometry.Rectangle([tx0, ty0, tx1, ty1])
            url = img.select(band).clip(region).getDownloadURL({
                "region": region, "scale": config.COMMON_PIXEL_SIZE_M,
                "crs": "EPSG:4326", "format": "GEO_TIFF",
            })
            resp = requests.get(url, timeout=180)
            resp.raise_for_status()
            datasets.append(rasterio.open(io.BytesIO(resp.content)))
            if progress_cb:
                progress_cb(f"Hansen {band}: tile {i + 1}/{len(tiles)} fetched")

        mosaic, mosaic_transform = merge(datasets, bounds=bbox)
        for d in datasets:
            d.close()
        arr = mosaic[0].astype(dtype)

        out_path = config.LULC_DIR / fname
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            out_path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
            count=1, dtype=dtype, crs="EPSG:4326", transform=mosaic_transform,
            compress="deflate",
        ) as dst:
            dst.write(arr[np.newaxis, :, :])
        outputs[band] = out_path
        if progress_cb:
            progress_cb(f"Saved {fname} (nonzero px: {int((arr > 0).sum())})")

    return outputs["treecover2000"], outputs["lossyear"]


def _load(fname: str, target_shape: tuple[int, int]) -> np.ndarray:
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    h, w = target_shape
    path = config.LULC_DIR / fname
    if not path.exists():
        fetch_hansen()
    dst_transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
    raw = np.zeros((h, w), dtype="uint8")
    with rasterio.open(path) as src:
        reproject(
            source=rasterio.band(src, 1), destination=raw,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_transform, dst_crs="EPSG:4326",
            resampling=Resampling.nearest,
        )
    return raw


def load_treecover_mask(target_shape: tuple[int, int]) -> np.ndarray:
    """Real 2000 tree-canopy mask (>= TREECOVER_THRESHOLD percent). All-False
    on failure, so a fetch problem degrades to 'no extra evidence' rather
    than crashing the audit."""
    try:
        return _load("hansen_treecover2000.tif", target_shape) >= TREECOVER_THRESHOLD
    except Exception as e:  # noqa: BLE001
        print(f"[hansen_forest] load_treecover_mask failed: {e}")
        return np.zeros(target_shape, dtype=bool)


def load_lossyear(target_shape: tuple[int, int]) -> np.ndarray:
    """Real year-of-forest-loss raster (0 = none, N = year 2000+N)."""
    try:
        return _load("hansen_lossyear.tif", target_shape)
    except Exception as e:  # noqa: BLE001
        print(f"[hansen_forest] load_lossyear failed: {e}")
        return np.zeros(target_shape, dtype="uint8")


if __name__ == "__main__":
    print(fetch_hansen(progress_cb=print))
