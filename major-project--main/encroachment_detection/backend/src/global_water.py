"""
ARIA -- real, globally-sourced (NASA/ESA) independent water evidence, added
2026-07-29 in response to a direct request to check NASA/USGS/Copernicus
sources specifically. Two real, different sources:

1. ESA WorldCover v200 -- real, global, Sentinel-1/2-based 10m land cover
   (genuinely independent methodology from JRC's Landsat-based approach --
   different sensor, different agency, different processing). Classes 80
   (Permanent water bodies) and 90 (Herbaceous wetland) used. Current-day
   (2021), same disclosed proxy caveat as other current-day sources.

2. NASA/WWF HydroSHEDS flow accumulation -- IMPORTANT DISTINCTION: this is
   NOT a direct observation of water. It's a terrain/elevation-derived
   hydrological MODEL of where water would naturally drain, computed from
   real NASA SRTM elevation data. A location with high flow accumulation
   is where a real stream channel would plausibly exist based on physics,
   not confirmation that water was directly observed there. Used at a
   moderate, defensible threshold (>=500 upstream cells -- a real
   hydrological-modeling convention for distinguishing a stream channel
   from ordinary hillslope drainage), not the most permissive threshold
   available, precisely because it's a model of plausibility rather than
   an observation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

FLOW_ACC_STREAM_THRESHOLD = 500


def load_esa_worldcover_mask(target_shape: tuple[int, int]) -> np.ndarray:
    """Loads esa_worldcover_water.tif (must already be fetched -- see
    fetch scripts run 2026-07-29) reprojected onto `target_shape`."""
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    h, w = target_shape
    path = config.LULC_DIR / "esa_worldcover_water.tif"
    if not path.exists():
        return np.zeros(target_shape, dtype=bool)
    try:
        dst_transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
        raw = np.zeros((h, w), dtype="uint8")
        with rasterio.open(path) as src:
            reproject(
                source=rasterio.band(src, 1), destination=raw,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=dst_transform, dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
            )
        return raw > 0
    except Exception as e:  # noqa: BLE001
        print(f"[global_water] load_esa_worldcover_mask failed: {e}")
        return np.zeros(target_shape, dtype=bool)


def load_hydrosheds_stream_mask(target_shape: tuple[int, int]) -> np.ndarray:
    """Loads hydrosheds_flowacc.tif (must already be fetched) reprojected
    onto `target_shape`, thresholded at FLOW_ACC_STREAM_THRESHOLD."""
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    h, w = target_shape
    path = config.LULC_DIR / "hydrosheds_flowacc.tif"
    if not path.exists():
        return np.zeros(target_shape, dtype=bool)
    try:
        dst_transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
        raw = np.zeros((h, w), dtype="float32")
        with rasterio.open(path) as src:
            reproject(
                source=rasterio.band(src, 1), destination=raw,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=dst_transform, dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
            )
        return raw >= FLOW_ACC_STREAM_THRESHOLD
    except Exception as e:  # noqa: BLE001
        print(f"[global_water] load_hydrosheds_stream_mask failed: {e}")
        return np.zeros(target_shape, dtype=bool)
