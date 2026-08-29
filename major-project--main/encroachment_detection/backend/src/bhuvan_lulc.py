"""
ARIA — real government LULC ground truth from Bhuvan (ISRO/NRSC).

Fetches classified land-use rasters directly from Bhuvan's public WMS
(no login required) for the SIS-DP Phase2 dataset (10m-class resolution,
2018-23 vintage) covering our three target districts — Bangalore Rural,
Bangalore Urban, and Mandya — which together span the Arkavathi watershed
AOI. This is the official government ground-truth layer that
preprocessing.rasterize_lulc_override() burns onto the spectral hybrid
mask, and that validation.government_match() checks predictions against.

Endpoint discovery note: Bhuvan's site (bhuvan.nrsc.gov.in) is an
interactive map viewer; the actual OGC WMS lives on a different host
(bhuvan-vec1.nrsc.gov.in) and only responds to requests carrying a
Referer header pointing back at the Bhuvan portal — found by inspecting
the portal's own GetCapabilities/GetMap traffic, not documented anywhere
obvious. The "gwc/service/wms" path is a tile cache (GeoWebCache) that
only accepts pre-aligned tile-grid bboxes; the plain "wms" path is the
full WMS and accepts arbitrary bbox/width/height, which is what we need
to fetch a raster clipped to our exact AOI.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

WMS_URL = "https://bhuvan-vec1.nrsc.gov.in/bhuvan/wms"
REFERER = "https://bhuvan-app1.nrsc.gov.in/thematic/thematic/index.php"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0 Safari/537.36",
    "Referer": REFERER,
}

# SIS-DP Phase2 (2018-23), 10m-class LULC — one layer per district. Discovered
# via the WMS GetCapabilities document (5136 layers total); these three are
# the ones covering Bangalore Rural, Bangalore Urban, and Mandya districts,
# which together span the Arkavathi watershed AOI.
DISTRICT_LAYERS = {
    "Bangalore Urban": "sisdpv2:KA_Banglore_lulc_v2",
    "Bangalore Rural": "sisdpv2:KA_Banglore_Rural_lulc_v2",
    "Mandya": "sisdpv2:KA_Mandya_lulc_v2",
}
DATASET_LABEL = "Bhuvan SIS-DP Phase2 LULC (10m-class, 2018-23), ISRO/NRSC"

# Official Bhuvan SIS-DP Phase2 legend colors (extracted from the WMS
# GetLegendGraphic response, see module docstring) mapped onto ARIA's
# 6-class scheme (config.CLASS_NAMES). Two near-duplicate legend blocks
# exist in the source (a coarse scheme + a detailed sub-class scheme);
# both are included here so either renders correctly.
COLOR_TO_CLASS: dict[tuple[int, int, int], int] = {
    # --- Built-up -> Urban (5) ---
    (255, 0, 0): 5, (255, 0, 94): 5, (200, 133, 68): 5, (185, 0, 0): 5,
    (132, 43, 0): 5, (220, 80, 101): 5, (255, 127, 127): 5, (230, 0, 0): 5,
    (239, 69, 39): 5, (255, 174, 174): 5,
    # --- Agriculture / grassland -> Agricultural (3) ---
    (255, 255, 115): 3, (253, 243, 23): 3, (255, 201, 176): 3,
    (181, 214, 41): 3, (214, 144, 214): 3,
    # --- Forest -> Forest (2) ---
    (80, 187, 62): 2, (121, 200, 0): 2,
    # --- Swamp/mangrove/waterlogged -> Wetland (4) ---
    (76, 230, 166): 4, (0, 168, 132): 4, (0, 153, 153): 4,
    # --- Water bodies / aquaculture -> Water/River (1) ---
    (0, 61, 222): 1, (99, 153, 255): 1, (51, 102, 255): 1,
    (51, 153, 255): 1, (52, 52, 254): 1,
    # --- Barren/wasteland/snow/rann -> Background (0) ---
    (225, 171, 242): 0, (210, 10, 255): 0, (255, 30, 250): 0,
    (229, 207, 255): 0, (255, 150, 232): 0, (230, 230, 248): 0,
    (225, 225, 225): 0, (255, 51, 255): 0, (204, 51, 204): 0,
    (255, 153, 255): 0, (204, 204, 204): 0,
}
_PALETTE = np.array(list(COLOR_TO_CLASS.keys()), dtype="int16")
_PALETTE_CLASSES = np.array(list(COLOR_TO_CLASS.values()), dtype="uint8")


def _nearest_class(rgb_image: np.ndarray) -> np.ndarray:
    """rgb_image: [H, W, 3] uint8. Maps every pixel to the nearest legend
    color's class id (handles WMS anti-aliasing at polygon edges, which
    produces off-palette blended colors along boundaries)."""
    h, w, _ = rgb_image.shape
    # int32 is required here: squared channel differences can reach ~200^2 =
    # 40000, which overflows int16 (max 32767) and wraps negative, silently
    # making genuinely far colors look "closest". This previously caused
    # ~70-80% of pixels to be misclassified as water. Verified fixed by
    # checking (255,255,114) [near-exact match to Agri (255,255,115)] maps
    # to class 3, not class 1.
    flat = rgb_image.reshape(-1, 3).astype("int32")
    dists = ((flat[:, None, :] - _PALETTE[None, :, :].astype("int32")) ** 2).sum(axis=2)
    nearest = dists.argmin(axis=1)
    return _PALETTE_CLASSES[nearest].reshape(h, w)


def fetch_district_layer(layer: str, bbox: tuple[float, float, float, float],
                          width: int = 1024, height: int = 1024) -> np.ndarray | None:
    """GetMap for one district layer over `bbox` (min_lon, min_lat, max_lon,
    max_lat). Returns a [H, W] uint8 class-id array (ARIA's 6-class scheme),
    or None if the layer has no coverage in this bbox."""
    params = {
        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap",
        "LAYERS": layer, "STYLES": "", "SRS": "EPSG:4326",
        "BBOX": ",".join(str(b) for b in bbox),
        "WIDTH": width, "HEIGHT": height, "FORMAT": "image/png",
        "TRANSPARENT": "true",
    }
    resp = requests.get(WMS_URL, params=params, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    if resp.headers.get("Content-Type", "").startswith("application/vnd.ogc"):
        return None  # WMS service exception (e.g. no data at this bbox)

    import io
    from PIL import Image
    img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
    arr = np.array(img)
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3]

    class_map = _nearest_class(rgb)
    # Alpha varies smoothly (anti-aliased polygon edges + a genuinely
    # transparent "outside this district's polygon" fill), it is not a
    # clean 0/255 mask. Anything below a solid-opacity threshold is NOT
    # trustworthy classified data — treating only alpha==0 as "no data"
    # let a default background fill color leak through as a false class
    # (observed: ~46% of the merged AOI misclassified as water). Require
    # near-full opacity before trusting the color.
    class_map[alpha < 200] = 0
    return class_map


def fetch_aoi_lulc_raster(progress_cb=None) -> Path:
    """
    Fetches all three district layers over config.STUDY_AREA_BBOX at the
    common working resolution, merges them (later districts in
    DISTRICT_LAYERS override earlier ones only where the earlier one was
    background — i.e. first-hit-wins per pixel), and writes a single
    georeferenced GeoTIFF to data/raw/lulc/govt_lulc_raster.tif.
    """
    bbox = config.STUDY_AREA_BBOX
    min_lon, min_lat, max_lon, max_lat = bbox
    width = round((max_lon - min_lon) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    height = round((max_lat - min_lat) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    # WMS servers commonly cap request dimensions; keep requests reasonable.
    width, height = min(width, 4096), min(height, 4096)

    merged = np.zeros((height, width), dtype="uint8")
    manifest_lines = []

    for district, layer in DISTRICT_LAYERS.items():
        if progress_cb:
            progress_cb(f"Fetching Bhuvan LULC for {district} ({layer})...")
        try:
            class_map = fetch_district_layer(layer, bbox, width, height)
        except requests.RequestException as e:
            print(f"[bhuvan_lulc] {district} fetch failed: {e}")
            continue
        if class_map is None:
            print(f"[bhuvan_lulc] {district}: no coverage in AOI")
            continue

        hit = (class_map != 0) & (merged == 0)
        merged[hit] = class_map[hit]

        coverage_pct = round(float((class_map != 0).mean()) * 100, 1)
        manifest_lines.append(
            f"| {district} | `{layer}` | {DATASET_LABEL} | {coverage_pct}% of AOI window | "
            f"Public (ISRO/NRSC, Bhuvan) | {dt.datetime.now().isoformat(timespec='seconds')} |"
        )
        if progress_cb:
            progress_cb(f"{district}: {coverage_pct}% coverage of AOI window")

    transform = from_bounds(*bbox, width=width, height=height)
    out_path = config.LULC_DIR / "govt_lulc_raster.tif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="uint8", crs="EPSG:4326", transform=transform, compress="deflate",
    ) as dst:
        dst.write(merged[np.newaxis, :, :])
        dst.write_colormap(1, {k: (*v, 255) for k, v in config.CLASS_COLORS_RGB.items()})

    _append_sources_manifest(manifest_lines)
    if progress_cb:
        progress_cb(f"Government LULC raster saved: {out_path.name}")
    return out_path


HYDROLOGY_LAYER = "mmi:KA_HYDROLOGY_R_Q4_2022"
HYDROLOGY_LABEL = "Bhuvan Karnataka Hydrology (streams/waterbodies, Q4 2022), ISRO/NRSC"


def fetch_hydrology_mask(progress_cb=None) -> Path:
    """
    Fetches Bhuvan's dedicated Karnataka hydrology layer (real stream/
    waterbody network, separate from and more precise than the coarse
    6-class LULC raster's "Water" bucket) over config.STUDY_AREA_BBOX, and
    writes a binary (0/1) georeferenced mask to
    data/raw/lulc/govt_hydrology_mask.tif.

    Real diagnostic 2026-07-29 (see config.RIVER_PROXIMITY_M's comment):
    used as a second, independent confirmation source for the River class,
    alongside a direct NDWI recheck, in change_detection's
    river_ha_validated/unconfirmed split. WFS (vector) access is disabled
    on this server ("Service WFS is disabled" — confirmed by direct
    request), so this fetches the WMS-rendered raster and thresholds on
    alpha (same anti-aliasing-tolerant approach as fetch_district_layer,
    but simpler since we only need "is there real hydrology data here",
    not a specific class color).
    """
    bbox = config.STUDY_AREA_BBOX
    min_lon, min_lat, max_lon, max_lat = bbox
    width = round((max_lon - min_lon) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    height = round((max_lat - min_lat) * 111_320 / config.COMMON_PIXEL_SIZE_M)
    width, height = min(width, 4096), min(height, 4096)  # WMS server request-size cap

    if progress_cb:
        progress_cb(f"Fetching Bhuvan hydrology layer ({HYDROLOGY_LAYER})...")
    params = {
        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap",
        "LAYERS": HYDROLOGY_LAYER, "STYLES": "", "SRS": "EPSG:4326",
        "BBOX": ",".join(str(b) for b in bbox),
        "WIDTH": width, "HEIGHT": height, "FORMAT": "image/png",
        "TRANSPARENT": "true",
    }
    resp = requests.get(WMS_URL, params=params, headers=HEADERS, timeout=90)
    resp.raise_for_status()

    import io
    from PIL import Image
    img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
    arr = np.array(img)
    # Real opacity threshold, not >0: anti-aliased line edges have low but
    # nonzero alpha and would otherwise register as false hydrology hits
    # (same reasoning as fetch_district_layer's alpha<200 exclusion).
    mask = (arr[:, :, 3] >= 200).astype("uint8")
    coverage_pct = round(float(mask.mean()) * 100, 3)

    transform = from_bounds(*bbox, width=width, height=height)
    out_path = config.LULC_DIR / "govt_hydrology_mask.tif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="uint8", crs="EPSG:4326", transform=transform, compress="deflate",
    ) as dst:
        dst.write(mask[np.newaxis, :, :])

    _append_sources_manifest([
        f"| Karnataka (state) | `{HYDROLOGY_LAYER}` | {HYDROLOGY_LABEL} | "
        f"{coverage_pct}% of AOI window | Public (ISRO/NRSC, Bhuvan) | "
        f"{dt.datetime.now().isoformat(timespec='seconds')} |"
    ])
    if progress_cb:
        progress_cb(f"Government hydrology mask saved: {out_path.name} ({coverage_pct}% coverage)")
    return out_path


def load_hydrology_mask(target_shape: tuple[int, int]) -> np.ndarray:
    """
    Loads the cached govt_hydrology_mask.tif (fetching it first if missing)
    and reprojects it onto config.STUDY_AREA_BBOX at `target_shape`, so
    callers get a ready-to-use [H, W] bool array aligned to their own
    raster grid. Shared by change_detection.river_confidence_mask (River
    validated/unconfirmed split) and predict.predict_year (Wetland
    location-precision fix) so the reproject logic has one source of truth.
    Returns an all-False mask if the fetch fails (offline, WMS down) --
    callers degrade gracefully rather than crashing.
    """
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    h, w = target_shape
    try:
        hydro_path = config.LULC_DIR / "govt_hydrology_mask.tif"
        if not hydro_path.exists():
            fetch_hydrology_mask()

        dst_transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
        hydro_mask = np.zeros((h, w), dtype="uint8")
        with rasterio.open(hydro_path) as src:
            reproject(
                source=rasterio.band(src, 1), destination=hydro_mask,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=dst_transform, dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
            )
        return hydro_mask > 0
    except Exception as e:  # noqa: BLE001
        print(f"[bhuvan_lulc] load_hydrology_mask failed: {e}")
        return np.zeros(target_shape, dtype=bool)


def _append_sources_manifest(lines: list[str]):
    if not lines:
        return
    is_new = not config.SOURCES_MANIFEST.exists()
    with open(config.SOURCES_MANIFEST, "a", encoding="utf-8") as f:
        if is_new:
            f.write("# ARIA — Dataset Source Manifest\n\n")
            f.write("| District | WMS Layer | Source | Coverage | License | Acquired |\n")
            f.write("|---|---|---|---|---|---|\n")
        for line in lines:
            f.write(line + "\n")


if __name__ == "__main__":
    print(fetch_aoi_lulc_raster(progress_cb=print))
