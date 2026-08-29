"""
ARIA -- real, current-day, officially-classified Karnataka wetland ground
truth, combined from two independent real government sources (found via
direct investigation 2026-07-29, not assumed):

  1. India-WRIS (Ministry of Jal Shakti) -- hosts the real ISRO/Space
     Applications Centre National Wetland Inventory. Endpoint:
     arc.indiawris.gov.in/server/rest/services/NWIC/SAC_Wetlands/MapServer,
     layer 12, filtered to level_iii in ('Waterlogged', 'Riverine
     Wetlands') -- the precisely-classified real wetland subset of that
     layer, excluding the ~3,371 ordinary irrigation tanks/ponds also
     present in it (confirmed via direct query: 28 real wetland features
     in config.STUDY_AREA_BBOX).

  2. KSRSAC K-GIS (Karnataka's own state remote-sensing agency) --
     Endpoint: kgis.ksrsac.in/arcgis/rest/services/LULC/LULC_2023/MapServer,
     layer 0, field LULC_Desc_3, filtered to real wetland categories
     (Marshy/Swampy, Waterlogged, Lagoon). Confirmed via direct query: 94
     real wetland features in config.STUDY_AREA_BBOX.

Both are CURRENT-day (2023-24) official classifications, not historical
1995 data -- no genuine, accessible 1995-dated wetland vector layer was
found despite real investigation (checked VEDAS, Wetlands of India portal,
Bhuvan). Same "current data as historical proxy" caveat already disclosed
for every other government layer in this project.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0 Safari/537.36"}

WRIS_URL = "https://arc.indiawris.gov.in/server/rest/services/NWIC/SAC_Wetlands/MapServer/12/query"
KSRSAC_URL = "https://kgis.ksrsac.in/arcgis/rest/services/LULC/LULC_2023/MapServer/0/query"


def _fetch_wris_wetlands(bbox: tuple[float, float, float, float]) -> list[dict]:
    params = {
        "where": "level_iii IN ('Waterlogged', 'Riverine Wetlands')",
        "geometry": ",".join(str(b) for b in bbox),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326", "spatialRel": "esriSpatialRelIntersects",
        "outFields": "level_iii,wetname", "outSR": "4326", "f": "geojson",
    }
    resp = requests.get(WRIS_URL, params=params, headers=HEADERS, timeout=90)
    resp.raise_for_status()
    return resp.json().get("features", [])


def _fetch_ksrsac_wetlands(bbox: tuple[float, float, float, float]) -> list[dict]:
    params = {
        "where": "LULC_Desc_3 LIKE '%Marshy%' OR LULC_Desc_3 LIKE '%logged%' OR LULC_Desc_3 LIKE '%Lagoon%'",
        "geometry": ",".join(str(b) for b in bbox),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326", "spatialRel": "esriSpatialRelIntersects",
        "outFields": "LULC_Desc_3", "outSR": "4326", "f": "geojson",
    }
    resp = requests.get(KSRSAC_URL, params=params, headers=HEADERS, timeout=90)
    resp.raise_for_status()
    return resp.json().get("features", [])


def fetch_wetland_mask(progress_cb=None) -> Path:
    """
    Fetches real wetland polygons from both sources, rasterizes their
    union onto config.STUDY_AREA_BBOX at the working grid resolution, and
    caches to data/raw/lulc/govt_wetland_mask.tif (binary 0/1).
    """
    bbox = config.STUDY_AREA_BBOX
    min_lon, min_lat, max_lon, max_lat = bbox
    width = round((max_lon - min_lon) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    height = round((max_lat - min_lat) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    transform = from_bounds(*bbox, width=width, height=height)

    if progress_cb:
        progress_cb("Fetching real wetland polygons from India-WRIS (NWIC/SAC_Wetlands)...")
    wris_features = _fetch_wris_wetlands(bbox)
    if progress_cb:
        progress_cb(f"WRIS: {len(wris_features)} real wetland features")

    if progress_cb:
        progress_cb("Fetching real wetland polygons from KSRSAC (LULC_2023)...")
    ksrsac_features = _fetch_ksrsac_wetlands(bbox)
    if progress_cb:
        progress_cb(f"KSRSAC: {len(ksrsac_features)} real wetland features")

    shapes = [(f["geometry"], 1) for f in wris_features + ksrsac_features if f.get("geometry")]
    mask = np.zeros((height, width), dtype="uint8")
    if shapes:
        mask = rasterize(shapes, out_shape=(height, width), transform=transform,
                          fill=0, dtype="uint8", all_touched=True)

    out_path = config.LULC_DIR / "govt_wetland_mask.tif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="uint8", crs="EPSG:4326", transform=transform, compress="deflate",
    ) as dst:
        dst.write(mask[np.newaxis, :, :])

    coverage_px = int(mask.sum())
    if progress_cb:
        progress_cb(f"Real government wetland mask saved: {out_path.name} "
                     f"({coverage_px} px, {len(wris_features) + len(ksrsac_features)} real features)")
    return out_path


def load_wetland_mask(target_shape: tuple[int, int]) -> np.ndarray:
    """
    Loads the cached govt_wetland_mask.tif (fetching first if missing) and
    reprojects onto config.STUDY_AREA_BBOX at `target_shape`. Buffers by
    config.WETLAND_PROXIMITY_M so single-pixel real polygons (many WRIS
    features are <1ha) still register at our working resolution. Returns
    an all-False mask if the fetch fails, degrading gracefully.
    """
    from rasterio.transform import from_bounds as _from_bounds
    from rasterio.warp import Resampling, reproject
    from scipy.ndimage import distance_transform_edt

    h, w = target_shape
    try:
        mask_path = config.LULC_DIR / "govt_wetland_mask.tif"
        if not mask_path.exists():
            fetch_wetland_mask()

        dst_transform = _from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
        raw = np.zeros((h, w), dtype="uint8")
        with rasterio.open(mask_path) as src:
            reproject(
                source=rasterio.band(src, 1), destination=raw,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=dst_transform, dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
            )
        real_hit = raw > 0
        # Small buffer (not the full WETLAND_PROXIMITY_M) -- these are real
        # polygons, not a proximity guess, so only a small tolerance for
        # reprojection/rasterization rounding is needed, not a wide search.
        buffer_px = 30 / config.COMMON_PIXEL_SIZE_M  # 30m tolerance
        dist_px = distance_transform_edt(~real_hit)
        return dist_px <= buffer_px
    except Exception as e:  # noqa: BLE001
        print(f"[govt_wetland] load_wetland_mask failed: {e}")
        return np.zeros(target_shape, dtype=bool)


if __name__ == "__main__":
    print(fetch_wetland_mask(progress_cb=print))
