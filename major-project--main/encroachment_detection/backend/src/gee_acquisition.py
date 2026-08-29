"""
ARIA — Google Earth Engine acquisition path for Sentinel-1/2.

Same real ESA Copernicus Sentinel-1/2 archives as data_acquisition.py's
Planetary Computer / AWS paths -- Earth Engine is a third access point to
the identical satellite data, not a different dataset. Added because the
cloud-median compositing happens server-side on Google's infrastructure
instead of pulling ~12 raw scenes to this machine first, which matters a
lot on a slow/unstable home connection (roughly a 10x reduction in what
actually needs to cross the network for one year's composite).

Earth Engine's direct-download endpoint caps a single request at 48MB
(`getDownloadURL`), while one year's full-resolution 4-band AOI composite
is ~1.6GB uncompressed -- so this tiles the AOI into a grid, downloads
each tile (each safely under the cap), and mosaics them back into one
array matching the exact same format data_acquisition.py's other paths
produce (float32, [0,1], same band order, same bbox), so it drops into
the rest of the pipeline identically regardless of which path built it.
"""

from __future__ import annotations

import datetime as dt
import io
import sys
from pathlib import Path

import ee
import numpy as np
import rasterio
import requests
from rasterio.merge import merge
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.data_acquisition import _append_sources_manifest, _write_geotiff  # noqa: E402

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


def _fetch_tiled(ee_image_01: "ee.Image", bbox, n_bands: int, n_tiles: int = 6,
                  scale: float = 10.0) -> tuple[np.ndarray, dict]:
    """
    Downloads ee_image_01 (expected already scaled to [0,1] float) over bbox
    as an n_tiles x n_tiles grid, mosaics into one [bands, H, W] float32
    array in [0,1]. Returns (array, transform_info).

    Requests uint16 (0-10000, matching Sentinel-2's native DN scale) instead
    of float32 -- half the bytes per pixel for identical real precision
    (the source data is 16-bit sensor data either way; float32 wasn't
    adding real precision, just extra bytes). Combined with a coarser grid
    now safe at the smaller per-tile size, this cuts what actually has to
    cross the network for one year's composite substantially versus the
    first version of this function, which pulled the full uncompressed
    float32 composite (~1.6GB/year, ~3.5-4hrs at the bandwidths seen this
    session) -- found and fixed after checking real transfer time before
    committing to it for all remaining years, not after.
    """
    ee_image_u16 = ee_image_01.multiply(10000).uint16()
    tiles = _tile_grid(bbox, n_tiles)
    datasets = []
    for tx0, ty0, tx1, ty1 in tiles:
        region = ee.Geometry.Rectangle([tx0, ty0, tx1, ty1])
        url = ee_image_u16.clip(region).getDownloadURL({
            "region": region, "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF",
        })
        resp = requests.get(url, timeout=200)
        resp.raise_for_status()
        datasets.append(rasterio.open(io.BytesIO(resp.content)))

    mosaic, mosaic_transform = merge(datasets, bounds=bbox)
    for d in datasets:
        d.close()
    return (mosaic.astype("float32") / 10000.0).clip(0, 1), mosaic_transform


def build_sentinel2_composite_gee(year: int, cloud_cover_lt: int = 30) -> Path | None:
    _ensure_init()
    bbox = config.STUDY_AREA_BBOX
    aoi = ee.Geometry.Rectangle(list(bbox))

    today = dt.date.today()
    end = f"{year}-12-31" if year < today.year else today.isoformat()
    if year == today.year:
        print(f"[sentinel2-gee {year}] partial-year composite: {year}-01-01 to {end} only")

    def mask_clouds(img):
        scl = img.select("SCL")
        mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        return img.updateMask(mask)

    coll = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(f"{year}-01-01", end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_cover_lt))
        .map(mask_clouds)
    )
    n_scenes = coll.size().getInfo()
    if n_scenes == 0:
        print(f"[sentinel2-gee {year}] no scenes found over AOI")
        return None

    composite = coll.select(["B4", "B3", "B8", "B11"]).median().divide(10000).clamp(0, 1)
    data, _ = _fetch_tiled(composite, bbox, n_bands=4)
    data = np.nan_to_num(data, nan=0.0)

    out_path = config.SENTINEL2_DIR / f"{year}_optical.tif"
    _write_geotiff(out_path, data, bbox)

    _append_sources_manifest([
        f"| {year} | Sentinel-2 L2A | `sentinel-2-l2a` "
        f"(ESA Copernicus Sentinel-2, via Google Earth Engine) | "
        f"{n_scenes} scenes (cloud-masked median composite, computed server-side) | "
        f"CC-BY 4.0 (Copernicus/ESA) | {dt.datetime.now().isoformat(timespec='seconds')} |"
    ])
    print(f"[sentinel2-gee {year}] wrote {out_path} from {n_scenes} scenes")
    return out_path


def build_sentinel1_composite_gee(year: int) -> Path | None:
    """
    NOTE: COPERNICUS/S1_GRD on Earth Engine is raw Ground Range Detected
    data, NOT radiometrically terrain-corrected (RTC) like the Planetary
    Computer sentinel-1-rtc collection the rest of this project uses.
    Terrain effects (radar brightness distortion on slopes) are not
    corrected here. Used only as a fallback when PC's RTC source is
    too slow/unavailable -- flagged here and in the manifest so this
    limitation stays visible rather than silently degrading SAR quality
    for whichever years end up using this path.
    """
    _ensure_init()
    bbox = config.STUDY_AREA_BBOX
    aoi = ee.Geometry.Rectangle(list(bbox))

    today = dt.date.today()
    end = f"{year}-12-31" if year < today.year else today.isoformat()

    coll = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(f"{year}-01-01", end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    n_scenes = coll.size().getInfo()
    if n_scenes == 0:
        print(f"[sentinel1-gee {year}] no scenes found over AOI")
        return None

    composite = coll.select(["VV", "VH"]).median()
    # Same dB -> [0,1] normalization as data_acquisition.build_sentinel1_composite,
    # kept identical so downstream code (preprocessing, model) sees consistent scaling
    # regardless of which path produced the file.
    norm = composite.add(25).divide(25).clamp(0, 1)
    data, _ = _fetch_tiled(norm, bbox, n_bands=2)
    data = np.nan_to_num(data, nan=0.0)

    out_path = config.SENTINEL1_DIR / f"{year}_sar.tif"
    _write_geotiff(out_path, data, bbox)

    _append_sources_manifest([
        f"| {year} | Sentinel-1 GRD (SAR, NOT terrain-corrected -- see docstring) | "
        f"`COPERNICUS/S1_GRD` (ESA Copernicus Sentinel-1, via Google Earth Engine) | "
        f"{n_scenes} scenes (median composite, computed server-side) | "
        f"CC-BY 4.0 (Copernicus/ESA) | {dt.datetime.now().isoformat(timespec='seconds')} |"
    ])
    print(f"[sentinel1-gee {year}] wrote {out_path} from {n_scenes} scenes (raw GRD, not RTC)")
    return out_path
