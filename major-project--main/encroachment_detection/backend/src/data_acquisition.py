"""
ARIA — real satellite data acquisition.

Pulls REAL Landsat, Sentinel-1, and Sentinel-2 imagery for the Arkavathi
watershed AOI from Microsoft Planetary Computer
(https://planetarycomputer.microsoft.com) — a free, public, NO-LOGIN STAC
catalog that serves the actual USGS Landsat Collection 2 and ESA Copernicus
Sentinel-1/2 archives as cloud-optimized GeoTIFFs.

For every requested year this builds a cloud-filtered temporal-median
composite over the study-area bounding box and writes it to
data/raw/{landsat,sentinel1,sentinel2}/<year>.tif (float32, normalized to
[0, 1], EPSG:4326), and appends a traceable entry — collection id, item IDs
actually used, acquisition dates, license — to data/SOURCES.md. That manifest
is the direct answer to "how valid is your dataset": every pixel in the
training data traces back to a named, dated, publicly verifiable USGS/ESA
scene, not a synthetic or unsourced image.

Landsat bands  : Red, Green, NIR, SWIR                (matches config.INPUT_CHANNELS[:4])
Sentinel-2 bands: B4(Red), B3(Green), B8(NIR), B11(SWIR)  -- same 4-channel order
Sentinel-1 bands: VV, VH
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
AWS_STAC_URL = "https://earth-search.aws.element84.com/v1"

LANDSAT_COLLECTION = "landsat-c2-l2"
SENTINEL2_COLLECTION = "sentinel-2-l2a"  # same collection id on both hosts
SENTINEL1_COLLECTION = "sentinel-1-rtc"  # Planetary-Computer-only -- AWS only has
                                          # raw (non-terrain-corrected) GRD, which
                                          # would need its own terrain-correction
                                          # step to be equivalent; not swapped.

# Output composite resolution (degrees) — matches native GSD roughly.
LANDSAT_RES_DEG = 30 / 111_320   # ~30m
SENTINEL_RES_DEG = 10 / 111_320  # ~10m


def _get_catalog() -> pystac_client.Client:
    return pystac_client.Client.open(
        PC_STAC_URL, modifier=planetary_computer.sign_inplace
    )


def _get_aws_catalog() -> pystac_client.Client:
    """
    Sentinel-2 L2A is the same real ESA Copernicus data on both Microsoft's
    Planetary Computer (Azure-hosted) and this AWS-hosted mirror (Element84
    Earth Search) -- just a different real host for identical data, no
    signing/auth needed (public bucket). Added because a direct bandwidth
    test found Azure blob storage running ~500-700 B/s on this network at
    one point while AWS S3 ran ~120 KB/s from the same connection at the
    same time -- a routing/peering issue to Azure specifically, not a
    general internet speed problem. Same cloud-median-composite logic
    either way, just different asset (band) key names -- see
    build_sentinel2_composite.
    """
    return pystac_client.Client.open(AWS_STAC_URL)


MAX_ITEMS_PER_YEAR = 12  # caps the "time" stacking dimension so a temporal
# median composite over the AOI doesn't have to hold dozens of full scenes
# in memory at once. Sorted by cloud cover ascending first, so the scenes
# actually used are the clearest available.


def _aoi_coverage_frac(item, aoi_bbox) -> float:
    """
    Fraction of the AOI bbox actually covered by this item's real footprint
    geometry (not just its bounding box, which can be much larger than the
    actual scene footprint and technically "intersect" the AOI while barely
    touching it). Found the hard way: AWS Earth Search's bbox-only STAC
    search returned scenes from neighboring MGRS tiles whose bbox brushed
    the AOI corner but whose real footprint covered ~5% of it -- a median
    composite built from mostly out-of-footprint (zero) pixels came out
    ~94% empty. A proper covering tile (~100km) is larger than this AOI
    (~65km), so it should cover nearly all of it; anything covering much
    less is a marginal neighboring-tile scene, not a real source for this
    composite.
    """
    from shapely.geometry import box, shape
    aoi_poly = box(*aoi_bbox)
    item_poly = shape(item.geometry)
    if not item_poly.is_valid:
        item_poly = item_poly.buffer(0)
    return item_poly.intersection(aoi_poly).area / aoi_poly.area


def _search(catalog, collection: str, year: int, extra_query: dict | None = None,
            cloud_cover_lt: int | None = None, min_aoi_coverage: float = 0.8):
    import datetime as _dt
    today = _dt.date.today()
    end = f"{year}-12-31" if year < today.year else today.isoformat()
    if year == today.year:
        print(f"[{collection} {year}] partial-year composite: only {year}-01-01 to {end} "
              f"exists so far -- fewer/no cloud-free scenes than a full year, by definition, "
              f"not a bug. Should be labeled as year-to-date wherever it's shown.")
    date_range = f"{year}-01-01/{end}"
    query = dict(extra_query or {})
    if cloud_cover_lt is not None:
        query["eo:cloud_cover"] = {"lt": cloud_cover_lt}
    search = catalog.search(
        collections=[collection],
        bbox=config.STUDY_AREA_BBOX,
        datetime=date_range,
        query=query or None,
        limit=200,
    )
    items = list(search.item_collection())
    before = len(items)
    items = [i for i in items if _aoi_coverage_frac(i, config.STUDY_AREA_BBOX) >= min_aoi_coverage]
    dropped = before - len(items)
    if dropped:
        print(f"[{collection} {year}] dropped {dropped}/{before} scenes with <{min_aoi_coverage:.0%} "
              f"real AOI coverage (bbox-only intersection isn't enough -- see _aoi_coverage_frac)")
    items.sort(key=lambda i: i.properties.get("eo:cloud_cover", 100))
    return items[:MAX_ITEMS_PER_YEAR]


def _write_geotiff(path: Path, data: np.ndarray, bbox: tuple[float, float, float, float]):
    """data: shape [bands, H, W], float32 in [0,1]."""
    bands, h, w = data.shape
    transform = from_bounds(*bbox, width=w, height=h)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff",
        height=h, width=w, count=bands, dtype="float32",
        crs="EPSG:4326", transform=transform, compress="deflate",
    ) as dst:
        dst.write(data.astype("float32"))


def _append_sources_manifest(entry_lines: list[str]):
    config.SOURCES_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    is_new = not config.SOURCES_MANIFEST.exists()
    with open(config.SOURCES_MANIFEST, "a", encoding="utf-8") as f:
        if is_new:
            f.write("# ARIA — Dataset Source Manifest\n\n")
            f.write(
                "Every raster/vector file under `data/raw/` is pulled from a named, "
                "public, verifiable source and logged here at acquisition time. "
                "This is the traceability record for the project's dataset-validity claim.\n\n"
            )
            f.write(f"Manifest started: {dt.datetime.now().isoformat(timespec='seconds')}\n\n")
            f.write("| Year | Sensor | Collection (source) | Items used | License | Acquired |\n")
            f.write("|------|--------|----------------------|------------|---------|----------|\n")
        for line in entry_lines:
            f.write(line + "\n")


# ---------------------------------------------------------------------------
# Landsat (1995-2014)
# ---------------------------------------------------------------------------
def build_landsat_composite(year: int, catalog=None) -> Path | None:
    import odc.stac

    catalog = catalog or _get_catalog()
    items = _search(catalog, LANDSAT_COLLECTION, year, cloud_cover_lt=40)
    if not items:
        print(f"[landsat {year}] no scenes found over AOI")
        return None

    ds = odc.stac.load(
        items,
        bands=["red", "green", "nir08", "swir16", "qa_pixel"],
        bbox=config.STUDY_AREA_BBOX,
        resolution=LANDSAT_RES_DEG,
        crs="EPSG:4326",
        chunks={"x": 512, "y": 512},
    )

    # Landsat C2 L2 QA_PIXEL bit 3 = cloud, bit 4 = cloud shadow
    qa = ds["qa_pixel"].astype("uint16")
    cloud_mask = ((qa & (1 << 3)) != 0) | ((qa & (1 << 4)) != 0)

    scale, offset = 0.0000275, -0.2  # USGS C2 L2 SR reflectance scaling
    out_bands = []
    for band in ["red", "green", "nir08", "swir16"]:
        refl = ds[band].astype("float32") * scale + offset
        refl = refl.where(~cloud_mask)
        composite = refl.median(dim="time", skipna=True)
        out_bands.append(np.clip(composite.values, 0, 1))

    stacked = np.stack(out_bands, axis=0)
    stacked = np.nan_to_num(stacked, nan=0.0)

    out_path = config.LANDSAT_DIR / f"{year}.tif"
    _write_geotiff(out_path, stacked, config.STUDY_AREA_BBOX)

    item_ids = ", ".join(i.id for i in items[:6]) + (" ..." if len(items) > 6 else "")
    platforms = sorted({i.properties.get("platform", "landsat") for i in items})
    _append_sources_manifest([
        f"| {year} | Landsat ({'/'.join(platforms)}) | `{LANDSAT_COLLECTION}` "
        f"(USGS Landsat Collection 2 Level-2, via Microsoft Planetary Computer) | "
        f"{len(items)} scenes: {item_ids} | Public Domain (USGS) | "
        f"{dt.datetime.now().isoformat(timespec='seconds')} |"
    ])
    print(f"[landsat {year}] wrote {out_path} from {len(items)} scenes")
    return out_path


# ---------------------------------------------------------------------------
# Sentinel-2 (2015-2024)
# ---------------------------------------------------------------------------
def build_sentinel2_composite(year: int, catalog=None) -> Path | None:
    import odc.stac

    # AWS Earth Search is the default source now (see _get_aws_catalog for
    # why) -- same real Sentinel-2 L2A scenes, just different asset key
    # names than Planetary Computer (red/green/nir/swir16/scl vs
    # B04/B03/B08/B11/SCL). Detected by catalog.id since both hosts always
    # get passed in explicitly by acquire_all now (never None in practice;
    # the None default just makes ad-hoc/test calls fall back to AWS).
    catalog = catalog or _get_aws_catalog()
    if catalog.id == "microsoft-pc":
        band_names = ["B04", "B03", "B08", "B11", "SCL"]
    else:
        band_names = ["red", "green", "nir", "swir16", "scl"]

    items = _search(catalog, SENTINEL2_COLLECTION, year, cloud_cover_lt=30)
    if not items:
        print(f"[sentinel2 {year}] no scenes found over AOI")
        return None

    ds = odc.stac.load(
        items,
        bands=band_names,
        bbox=config.STUDY_AREA_BBOX,
        resolution=SENTINEL_RES_DEG,
        crs="EPSG:4326",
        chunks={"x": 512, "y": 512},
    )

    # SCL: 3=cloud shadow, 8=cloud medium prob, 9=cloud high prob, 10=cirrus
    scl = ds[band_names[4]].astype("uint8")
    cloud_mask = scl.isin([3, 8, 9, 10])

    out_bands = []
    for band in band_names[:4]:
        refl = ds[band].astype("float32") / 10000.0
        refl = refl.where(~cloud_mask)
        composite = refl.median(dim="time", skipna=True)
        out_bands.append(np.clip(composite.values, 0, 1))

    stacked = np.stack(out_bands, axis=0)
    stacked = np.nan_to_num(stacked, nan=0.0)

    out_path = config.SENTINEL2_DIR / f"{year}_optical.tif"
    _write_geotiff(out_path, stacked, config.STUDY_AREA_BBOX)

    item_ids = ", ".join(i.id for i in items[:6]) + (" ..." if len(items) > 6 else "")
    _append_sources_manifest([
        f"| {year} | Sentinel-2 L2A | `{SENTINEL2_COLLECTION}` "
        f"(ESA Copernicus Sentinel-2, via Microsoft Planetary Computer) | "
        f"{len(items)} scenes: {item_ids} | CC-BY 4.0 (Copernicus/ESA) | "
        f"{dt.datetime.now().isoformat(timespec='seconds')} |"
    ])
    print(f"[sentinel2 {year}] wrote {out_path} from {len(items)} scenes")
    return out_path


# ---------------------------------------------------------------------------
# Sentinel-1 SAR (2015-2024)
# ---------------------------------------------------------------------------
def build_sentinel1_composite(year: int, catalog=None) -> Path | None:
    import odc.stac

    catalog = catalog or _get_catalog()
    items = _search(catalog, SENTINEL1_COLLECTION, year)
    if not items:
        print(f"[sentinel1 {year}] no scenes found over AOI")
        return None

    ds = odc.stac.load(
        items,
        bands=["vv", "vh"],
        bbox=config.STUDY_AREA_BBOX,
        resolution=SENTINEL_RES_DEG,
        crs="EPSG:4326",
        chunks={"x": 512, "y": 512},
    )

    out_bands = []
    for band in ["vv", "vh"]:
        power = ds[band].astype("float32")
        composite = power.median(dim="time", skipna=True)
        # linear power -> dB, then normalize a typical -25..0 dB range to [0,1]
        db = 10 * np.log10(np.clip(composite.values, 1e-6, None))
        norm = np.clip((db + 25) / 25, 0, 1)
        out_bands.append(norm)

    stacked = np.stack(out_bands, axis=0)
    stacked = np.nan_to_num(stacked, nan=0.0)

    out_path = config.SENTINEL1_DIR / f"{year}_sar.tif"
    _write_geotiff(out_path, stacked, config.STUDY_AREA_BBOX)

    item_ids = ", ".join(i.id for i in items[:6]) + (" ..." if len(items) > 6 else "")
    _append_sources_manifest([
        f"| {year} | Sentinel-1 RTC (SAR) | `{SENTINEL1_COLLECTION}` "
        f"(ESA Copernicus Sentinel-1, via Microsoft Planetary Computer) | "
        f"{len(items)} scenes: {item_ids} | CC-BY 4.0 (Copernicus/ESA) | "
        f"{dt.datetime.now().isoformat(timespec='seconds')} |"
    ])
    print(f"[sentinel1 {year}] wrote {out_path} from {len(items)} scenes")
    return out_path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def acquire_all(years: list[int] | None = None, progress_cb=None):
    """
    Build annual composites for every requested year, dispatching to Landsat
    (<=2014) or Sentinel-1+2 (>=2015) as appropriate. Skips years whose
    output file already exists (cache-friendly, matches the rest of the
    pipeline's "skip if cached" behavior).
    """
    years = years or config.ALL_YEARS
    catalog = _get_catalog()  # Planetary Computer, still used for Landsat + Sentinel-1

    for year in years:
        if progress_cb:
            progress_cb(f"Acquiring satellite data for {year}...")

        if year in config.LANDSAT_YEARS:
            out = config.LANDSAT_DIR / f"{year}.tif"
            if out.exists():
                print(f"[landsat {year}] cached, skipping")
                continue
            _build_with_retry(build_landsat_composite, year, lambda: catalog, progress_cb, "landsat")
        else:
            out2 = config.SENTINEL2_DIR / f"{year}_optical.tif"
            out1 = config.SENTINEL1_DIR / f"{year}_sar.tif"
            if not out2.exists():
                _build_with_retry(build_sentinel2_composite, year, _get_aws_catalog, progress_cb, "sentinel2")
            else:
                print(f"[sentinel2 {year}] cached, skipping")
            if not out1.exists():
                _build_with_retry(build_sentinel1_composite, year, lambda: catalog, progress_cb, "sentinel1")
            else:
                print(f"[sentinel1 {year}] cached, skipping")


def _build_with_retry(build_fn, year: int, catalog_factory, progress_cb, label: str, attempts: int = 2):
    """
    Wraps a single year's composite build so one bad scene (a transient
    network blip, an expired signed-URL token on a long multi-hour run, or a
    genuinely corrupted source file) can't kill the entire 30-year
    acquisition loop — the original bug: one failed Sentinel-1 scene for
    2015 raised out of acquire_all() and silently aborted every later year.
    Retries once with a freshly-obtained catalog from catalog_factory()
    (covers expired Planetary Computer SAS tokens); on final failure, logs
    and moves on. catalog_factory is a zero-arg callable rather than a fixed
    catalog object so each data source can get its own appropriate host
    (Sentinel-2 now defaults to the AWS mirror, everything else stays on
    Planetary Computer — see _get_aws_catalog).
    """
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            build_fn(year, catalog_factory())
            return
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(f"[{label} {year}] attempt {attempt}/{attempts} failed: {e}")
    msg = f"[{label} {year}] skipped after {attempts} failed attempts: {last_error}"
    print(msg)
    if progress_cb:
        progress_cb(msg)


if __name__ == "__main__":
    # Quick manual test: pull a single recent + a single historical year.
    acquire_all(years=[2024, 2000])
