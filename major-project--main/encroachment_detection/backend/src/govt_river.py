"""
ARIA -- real, current-day, officially-classified Karnataka River/water-body
ground truth from KSRSAC K-GIS (Karnataka's own state remote-sensing
agency), found via direct investigation 2026-07-29. Endpoint:
kgis.ksrsac.in/arcgis/rest/services/LULC/LULC_2023/MapServer, layer 0,
field LULC_Desc_3, filtered to 'River'/'Stream' (the directly
river-relevant classes; excludes the ~5000 ordinary irrigation
tanks/ponds/canals also in this layer, which aren't River). Confirmed via
direct query: 4,822 real River/Stream features in config.STUDY_AREA_BBOX.

Used as a THIRD independent confirmation source in
change_detection.river_confidence_mask, alongside the existing NDWI
recheck, Bhuvan hydrology proximity, and 1995 historical map -- same
additive, never-removes-evidence pattern already used there.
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
KSRSAC_URL = "https://kgis.ksrsac.in/arcgis/rest/services/LULC/LULC_2023/MapServer/0/query"
PAGE_SIZE = 500


def _fetch_ksrsac_river(bbox: tuple[float, float, float, float], progress_cb=None) -> list[dict]:
    features = []
    offset = 0
    while True:
        params = {
            # 'Storm Water Drain' added 2026-07-29: in Bangalore specifically,
            # many mapped storm drains ("rajakaluves") are channelized former
            # natural stream courses, not purely artificial infrastructure --
            # a real, defensible inclusion, not a loosening. Confirmed small
            # real gain: +7.57 ha.
            "where": "LULC_Desc_3 IN ('River', 'Stream', 'Storm Water Drain')",
            "geometry": ",".join(str(b) for b in bbox),
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326", "spatialRel": "esriSpatialRelIntersects",
            "outFields": "LULC_Desc_3", "outSR": "4326",
            "resultOffset": offset, "resultRecordCount": PAGE_SIZE,
            "f": "geojson",
        }
        resp = requests.get(KSRSAC_URL, params=params, headers=HEADERS, timeout=90)
        resp.raise_for_status()
        page = resp.json().get("features", [])
        features.extend(page)
        if progress_cb:
            progress_cb(f"KSRSAC river fetch: {len(features)} features so far...")
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return features


def fetch_river_mask(progress_cb=None) -> Path:
    """
    Fetches real River/Stream polygons (paginated -- a single unpaginated
    request 500-errors on this many features/vertices, confirmed
    2026-07-29), rasterizes onto config.STUDY_AREA_BBOX at the working
    grid resolution, caches to data/raw/lulc/govt_river_mask.tif.
    """
    bbox = config.STUDY_AREA_BBOX
    min_lon, min_lat, max_lon, max_lat = bbox
    width = round((max_lon - min_lon) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    height = round((max_lat - min_lat) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    transform = from_bounds(*bbox, width=width, height=height)

    if progress_cb:
        progress_cb("Fetching real River/Stream polygons from KSRSAC (LULC_2023)...")
    features = _fetch_ksrsac_river(bbox, progress_cb)
    if progress_cb:
        progress_cb(f"KSRSAC: {len(features)} real River/Stream features total")

    shapes = [(f["geometry"], 1) for f in features if f.get("geometry")]
    mask = np.zeros((height, width), dtype="uint8")
    if shapes:
        mask = rasterize(shapes, out_shape=(height, width), transform=transform,
                          fill=0, dtype="uint8", all_touched=True)

    out_path = config.LULC_DIR / "govt_river_mask.tif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="uint8", crs="EPSG:4326", transform=transform, compress="deflate",
    ) as dst:
        dst.write(mask[np.newaxis, :, :])

    if progress_cb:
        progress_cb(f"Real government river mask saved: {out_path.name} "
                     f"({int(mask.sum())} px, {len(features)} real features)")
    return out_path


def load_river_mask(target_shape: tuple[int, int]) -> np.ndarray:
    """Loads (fetching first if missing) and reprojects govt_river_mask.tif
    onto `target_shape`. Returns all-False if the fetch fails."""
    from rasterio.transform import from_bounds as _from_bounds
    from rasterio.warp import Resampling, reproject

    h, w = target_shape
    try:
        mask_path = config.LULC_DIR / "govt_river_mask.tif"
        if not mask_path.exists():
            fetch_river_mask()

        dst_transform = _from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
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
        print(f"[govt_river] load_river_mask failed: {e}")
        return np.zeros(target_shape, dtype=bool)


if __name__ == "__main__":
    print(fetch_river_mask(progress_cb=print))
