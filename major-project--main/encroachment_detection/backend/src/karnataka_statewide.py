"""
ARIA — STATEWIDE KARNATAKA encroachment analysis.

WHY THIS EXISTS, AND HOW IT DIFFERS FROM THE WATERSHED PIPELINE
---------------------------------------------------------------
The main ARIA pipeline (predict.py / change_detection.py) trains a U-Net on
6-band Landsat/Sentinel stacks at 10 m over the 4,322 km2 Arkavathi
watershed. That cannot be scaled to all of Karnataka on this hardware: at
10 m the state is 1.98 BILLION pixels per band, so ONE year's 6-band stack
needs ~47.5 GB of RAM (machine has 31.4 GB) and 32 years needs ~1.5 TB of
disk (147 GB free). Measured, not estimated.

So statewide uses a different, honest method: instead of training our own
model on raw bands, it compares two ALREADY-PUBLISHED, independently
peer-reviewed land-cover products at 100 m. No training, no GPU, ~40 M
pixels per epoch (~40 MB), which fits comfortably.

  PAST     Roy et al. 2016, Decadal LULC India (ORNL DAAC,
           doi:10.3334/ORNLDAAC/1336) -- 1985/1995/2005, 100 m, national.
           Published accuracy 94.46%, Kappa 0.9445 (their figure, on the
           2005 map, 12,606 stratified ground samples).
  PRESENT  ESA WorldCover v200 (2021), 10 m, global, produced by ESA from
           Sentinel-1 + Sentinel-2 with a pretrained deep-learning
           classifier. Published overall accuracy ~76.7% globally.
           Downsampled here to the 100 m analysis grid with MODE
           resampling (correct for categorical class labels -- never
           bilinear, which would invent classes that don't exist).
  FUTURE   Linear trend extrapolation from the observed epochs. Explicitly
           a projection, carries no ground evidence, and is labelled as
           such everywhere it is shown.

THE PROOF, for "how do you know this is encroachment?"
------------------------------------------------------
Identical definition to the watershed pipeline, so the two are directly
comparable: a pixel counts as ILLEGAL ENCROACHMENT only if it was
Water/River, Forest, or Wetland in the 1995 baseline and is Built-up now.
Agricultural -> Built-up is tracked SEPARATELY as legal land conversion
(India's standard NA process) and is never folded into the encroachment
figure. Both inputs are third-party published datasets with stated
accuracies -- the evidence is that two independent, citable surveys
disagree about that pixel in a specific, directional way.

DISCLOSED LIMITATIONS (state these, do not hide them)
-----------------------------------------------------
1. 100 m resolution. A 30 m-wide river channel is under one third of a
   pixel and is effectively invisible. Statewide river-encroachment
   figures are therefore a LOWER BOUND and much less sensitive than the
   10 m watershed analysis. Narrow urban streams will be missed.
2. The two products use different sensors, methods and epochs, so some
   apparent "change" is really inter-product classification difference,
   not real land-cover change. This is why the watershed analysis (one
   consistent model across all years) remains the rigorous result and
   this is the broad screening layer.
3. Class schemes are harmonised via the SAME judgment calls already used
   in historical_lulc.IGBP_TO_ARIA_CLASS (e.g. Shrubland and Grassland
   both -> Forest). Applying different mappings to the two epochs would
   manufacture fake change, so the mappings below are deliberately
   consistent with each other.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# Karnataka state bounding box (WGS84). Slightly generous so the whole state
# is inside it; pixels outside the state but inside the box are still real
# land-cover data, and the UI says "Karnataka region" rather than implying a
# precise administrative clip.
KARNATAKA_BBOX = (74.0, 11.5, 78.6, 18.5)

# 100 m analysis grid. ~0.0009 deg latitude is ~100 m; using a single value
# for both axes keeps the grid square in degrees (slight east-west stretch
# with latitude, acceptable for a screening product and consistent between
# the two epochs, which is what matters for differencing).
GRID_DEG = 0.0009

STATEWIDE_DIR = config.OUTPUTS_DIR / "karnataka"
BASELINE_TIF = STATEWIDE_DIR / "karnataka_1995_baseline.tif"
CURRENT_TIF = STATEWIDE_DIR / "karnataka_2021_current.tif"
CHANGE_TIF = STATEWIDE_DIR / "karnataka_change_1995_2021.tif"
STATS_JSON = STATEWIDE_DIR / "karnataka_stats.json"

BASELINE_YEAR = 1995
CURRENT_YEAR = 2021

# ESA WorldCover v200 -> ARIA 6-class. Kept deliberately consistent with
# historical_lulc.IGBP_TO_ARIA_CLASS (Shrubland/Grassland -> Forest,
# Bare/Snow/Moss -> Background) so the two epochs are mapped on the same
# logic and differencing them measures land-cover change rather than a
# mapping mismatch.
ESA_TO_ARIA_CLASS = {
    10: 2,   # Tree cover        -> Forest
    20: 2,   # Shrubland         -> Forest   (matches Roy Shrubland -> Forest)
    30: 2,   # Grassland         -> Forest   (matches Roy Grassland -> Forest)
    40: 3,   # Cropland          -> Agricultural
    50: 5,   # Built-up          -> Urban
    60: 0,   # Bare / sparse veg -> Background (matches Roy Barren -> Background)
    70: 0,   # Snow and ice      -> Background
    80: 1,   # Permanent water   -> Water/River
    90: 4,   # Herbaceous wetland-> Wetland
    95: 4,   # Mangroves         -> Wetland
    100: 0,  # Moss and lichen   -> Background
}

# Impact Observatory / Esri annual land cover (io-lulc-annual-v02), 10 m,
# derived from Sentinel-2 with a deep-learning classifier. Available ANNUALLY
# 2017-2023 for Karnataka via Planetary Computer with no login.
#
# This is what gives ARIA a real per-year series statewide instead of a single
# before/after pair. It also fixes wetland: ESA WorldCover's herbaceous-wetland
# class is essentially absent over Karnataka (measured 0 ha), whereas IO's
# "Flooded vegetation" class is genuinely present (~0.06% of a sample tile), so
# wetland encroachment becomes measurable rather than a permanent zero.
IO_LULC_COLLECTION = "io-lulc-annual-v02"
IO_YEARS = list(range(2017, 2024))

# IO 9-class -> ARIA. Kept consistent with the other two mappings on purpose:
# Rangeland joins Forest exactly as Roy's Grassland/Shrubland do, so a year
# built from IO can be differenced against the Roy 1995 baseline without the
# mapping itself manufacturing change.
IO_TO_ARIA_CLASS = {
    0: 0,    # No data
    1: 1,    # Water              -> River/Water
    2: 2,    # Trees              -> Forest
    4: 4,    # Flooded vegetation -> Wetland
    5: 3,    # Crops              -> Agricultural
    7: 5,    # Built area         -> Urban
    8: 0,    # Bare ground        -> Background (matches Roy Barren -> Background)
    9: 0,    # Snow/ice           -> Background
    10: 0,   # Clouds             -> Background
    11: 2,   # Rangeland          -> Forest (matches Roy Grassland -> Forest)
}


def year_tif(year: int) -> Path:
    """Path to the ARIA-classed Karnataka layer for a given year."""
    if year == BASELINE_YEAR:
        return BASELINE_TIF
    return STATEWIDE_DIR / f"karnataka_{year}.tif"


def available_years() -> list[int]:
    """Years that actually have a built layer on disk, newest last."""
    yrs = [y for y in [BASELINE_YEAR] + IO_YEARS if year_tif(y).exists()]
    return sorted(set(yrs))


# Years the app can report on but which have NO satellite classification.
# The annual product (io-lulc-annual-v02) genuinely ends at 2023 -- verified
# against the Planetary Computer STAC catalogue, this is a real limit of the
# data, not a build gap we could fill. Requirement is 1995-2026, so these three
# years are answered by TREND PROJECTION and are labelled as predictions
# everywhere they appear. They are deliberately NOT written into the measured
# fields of the stats file: a projection that gets stored where a measurement
# belongs is how a demo ends up quoting an invented number as fact.
LATEST_REAL_YEAR = IO_YEARS[-1]
PROJECTED_YEARS = [2024, 2025, 2026]


def project_to_year(year_to: int, base: dict) -> dict:
    """
    Straight-line extrapolation of a measured result out to `year_to`.

    `base` is a real measured stats dict (from run_change_detection). The rate
    is the rate that dict actually measured, so the projection is always tied
    to, and reported alongside, the observation it came from.
    """
    span = max(1, base["current_year"] - base["baseline_year"])
    ahead = year_to - base["current_year"]
    per_enc = base["encroachment_ha"] / span
    per_conv = base["land_conversion_ha"] / span
    return {
        "projected": True,
        "projected_year": year_to,
        "measured_from_year": base["baseline_year"],
        "measured_to_year": base["current_year"],
        "encroachment_ha": round(base["encroachment_ha"] + per_enc * ahead, 2),
        "land_conversion_ha": round(base["land_conversion_ha"] + per_conv * ahead, 2),
        "measured_encroachment_ha": base["encroachment_ha"],
        "per_year_encroachment_ha": round(per_enc, 2),
        "years_extrapolated": ahead,
        "method": "straight-line continuation of the measured rate",
        "disclaimer": (
            f"PREDICTED, NOT DETECTED. No satellite land-cover classification exists "
            f"for {year_to} — the annual product ends at {LATEST_REAL_YEAR}. This "
            f"continues the measured {base['baseline_year']}–{base['current_year']} "
            f"rate of {per_enc:,.0f} ha/year for {ahead} more year(s). It is a "
            f"planning estimate, and nothing about it is validated against ground "
            f"evidence."
        ),
    }


def build_year(year: int, progress_cb=None) -> Path:
    """Build the ARIA-classed Karnataka layer for one IO_LULC year."""
    import planetary_computer
    import pystac_client

    out = year_tif(year)
    if out.exists():
        return out
    width, height, transform = target_grid()
    if progress_cb:
        progress_cb(f"Fetching annual land cover for {year}...")
    cat = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    items = [i for i in cat.search(collections=[IO_LULC_COLLECTION],
                                   bbox=list(KARNATAKA_BBOX)).items()
             if i.id.endswith(str(year))]
    if not items:
        raise RuntimeError(f"No {IO_LULC_COLLECTION} tiles for {year}.")

    dst = np.zeros((height, width), dtype="uint8")
    for n, item in enumerate(items, 1):
        try:
            with rasterio.open(item.assets["data"].href) as src:
                # Overview read, same reason as build_current: these tiles are
                # ~64k x 89k at 10 m and streaming them at full resolution is
                # unusably slow.
                dec = max(1, int(round(GRID_DEG * 111_320 / abs(src.transform.a))))
                band = src.read(1, out_shape=(max(1, src.height // dec),
                                              max(1, src.width // dec)),
                                resampling=Resampling.mode)
                src_tf = src.transform * src.transform.scale(
                    src.width / band.shape[1], src.height / band.shape[0])
                tmp = np.zeros((height, width), dtype="uint8")
                reproject(source=band, destination=tmp,
                          src_transform=src_tf, src_crs=src.crs,
                          dst_transform=transform, dst_crs="EPSG:4326",
                          resampling=Resampling.mode, src_nodata=0, dst_nodata=0)
                dst = np.where((dst == 0) & (tmp > 0), tmp, dst)
        except Exception as e:  # noqa: BLE001
            if progress_cb:
                progress_cb(f"  {year} tile {item.id} failed ({e}) — continuing")
        if progress_cb:
            progress_cb(f"  {year}: {n}/{len(items)} tiles")

    aria = _remap(dst, IO_TO_ARIA_CLASS)
    _write(out, aria, transform)
    if progress_cb:
        progress_cb(f"{year} layer written.")
    return out


# Citation + published accuracy for each real source, keyed by which product
# actually supplies a given year. Roy et al. supplies ONLY the 1995 baseline;
# every year from 2017 on comes from the Impact Observatory annual product.
ROY_CITATION = (
    "Roy et al. 2016, Decadal Land Use and Land Cover Classifications across "
    "India, 1985, 1995, 2005. ORNL DAAC. doi:10.3334/ORNLDAAC/1336. "
    "Published national accuracy 94.46%, Kappa 0.9445."
)
ROY_ACCURACY = "94.46% (Kappa 0.9445)"
IO_CITATION = (
    "Impact Observatory / Esri, io-lulc-annual-v02: annual global land cover, "
    "10 m from Sentinel-2, produced with a pretrained deep-learning classifier "
    "and distributed via Microsoft Planetary Computer. Published overall "
    "accuracy ~75% (Karra et al. 2021, IGARSS, doi:10.1109/IGARSS47720.2021.9553499)."
)
IO_ACCURACY = "~75% overall"


def citation_for(year: int) -> dict:
    """
    Citation + published accuracy for the product that ACTUALLY supplies `year`.

    This used to be a fixed CITATIONS constant naming Roy et al. 1995 and ESA
    WorldCover 2021 no matter which years were compared, so a 2019->2021 run
    still displayed 1995/ESA as its evidence -- the proof pages were citing
    datasets the number had not been computed from. Deriving it from the year
    makes that class of mismatch impossible.
    """
    if year == BASELINE_YEAR:
        return {"year": year, "source": "Roy et al. 2016 decadal LULC (ORNL DAAC)",
                "citation": ROY_CITATION, "accuracy": ROY_ACCURACY,
                "independently_published": True}
    return {"year": year, "source": "Impact Observatory / Esri annual land cover (io-lulc-annual-v02)",
            "citation": IO_CITATION, "accuracy": IO_ACCURACY,
            "independently_published": True}


def target_grid() -> tuple[int, int, "rasterio.Affine"]:
    min_lon, min_lat, max_lon, max_lat = KARNATAKA_BBOX
    width = int(round((max_lon - min_lon) / GRID_DEG))
    height = int(round((max_lat - min_lat) / GRID_DEG))
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    return width, height, transform


STATE_BOUNDARY_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_10m_admin_1_states_provinces.geojson"
)
STATE_BOUNDARY_PATH = STATEWIDE_DIR / "karnataka_boundary.geojson"
STATE_MASK_TIF = STATEWIDE_DIR / "karnataka_state_mask.tif"


def fetch_state_boundary(progress_cb=None) -> Path:
    """
    Real Karnataka administrative boundary (Natural Earth 1:10m admin-1,
    feature iso_3166_2 == 'IN-KA').

    Needed for honesty, not decoration: KARNATAKA_BBOX is a rectangle, and a
    rectangle around Karnataka necessarily also contains large parts of
    Maharashtra, Telangana, Andhra Pradesh, Tamil Nadu, Kerala and Goa, plus
    sea. Measured on the first run: the bbox contains ~34.9 M ha of land
    against Karnataka's real ~19.2 M ha -- i.e. reporting bbox totals as
    "Karnataka" would overstate the analysed area by ~80% and attribute other
    states' land-cover change to Karnataka. Every statewide figure is
    therefore clipped to this real boundary.
    """
    import urllib.request

    if STATE_BOUNDARY_PATH.exists():
        return STATE_BOUNDARY_PATH
    STATE_BOUNDARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb("Fetching real Karnataka state boundary (Natural Earth admin-1)...")
    req = urllib.request.Request(STATE_BOUNDARY_URL, headers={"User-Agent": "ARIA/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)
    feats = [f for f in data.get("features", [])
             if f.get("properties", {}).get("iso_3166_2") == "IN-KA"]
    if not feats:
        raise RuntimeError("Karnataka (IN-KA) not found in the admin-1 boundary dataset.")
    STATE_BOUNDARY_PATH.write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    if progress_cb:
        progress_cb("Karnataka boundary saved.")
    return STATE_BOUNDARY_PATH


def state_mask(progress_cb=None) -> np.ndarray:
    """Boolean [H, W] mask: True only inside the real Karnataka boundary."""
    from rasterio.features import rasterize

    width, height, transform = target_grid()
    path = fetch_state_boundary(progress_cb)
    geo = json.loads(path.read_text(encoding="utf-8"))
    shapes = [(f["geometry"], 1) for f in geo["features"]]
    mask = rasterize(shapes, out_shape=(height, width), transform=transform,
                     fill=0, dtype="uint8").astype(bool)
    return mask


def _remap(arr: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Vectorised class remap via a 256-entry lookup table. Anything not in
    the mapping falls to 0 (Background) rather than silently keeping a raw
    source code that the rest of ARIA would misinterpret as an ARIA class."""
    lut = np.zeros(256, dtype="uint8")
    for src, dst in mapping.items():
        if 0 <= src < 256:
            lut[src] = dst
    return lut[arr]


def build_baseline(progress_cb=None) -> Path:
    """Crop + reproject the Roy et al. 1995 NATIONAL raster onto the
    Karnataka 100 m grid, then remap to ARIA classes."""
    from src.historical_lulc import IGBP_TO_ARIA_CLASS, NATIONAL_RASTER_PATH

    if not NATIONAL_RASTER_PATH.exists():
        raise FileNotFoundError(
            f"Roy et al. national 1995 raster not found at {NATIONAL_RASTER_PATH}. "
            "It is required for the statewide baseline."
        )
    width, height, transform = target_grid()
    if progress_cb:
        progress_cb(f"Reprojecting Roy et al. 1995 national LULC onto the "
                    f"{width}x{height} Karnataka 100 m grid...")

    dst = np.zeros((height, width), dtype="uint8")
    with rasterio.open(NATIONAL_RASTER_PATH) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=transform, dst_crs="EPSG:4326",
            # MODE, never bilinear: these are categorical class codes, and
            # interpolating them would invent classes that were never there.
            resampling=Resampling.mode,
            src_nodata=127, dst_nodata=0,
        )
    aria = _remap(dst, IGBP_TO_ARIA_CLASS)
    _write(BASELINE_TIF, aria, transform)
    if progress_cb:
        progress_cb(f"1995 statewide baseline written: {BASELINE_TIF.name}")
    return BASELINE_TIF


def build_current(progress_cb=None) -> Path:
    """Fetch ESA WorldCover 2021 tiles covering Karnataka from Microsoft
    Planetary Computer (public, no login) and mosaic them onto the same
    100 m grid, then remap to ARIA classes."""
    import planetary_computer
    import pystac_client

    width, height, transform = target_grid()
    if progress_cb:
        progress_cb("Searching ESA WorldCover 2021 tiles for Karnataka...")
    cat = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    items = list(cat.search(collections=["esa-worldcover"], bbox=list(KARNATAKA_BBOX)).items())
    # The collection contains multiple versions/years per tile; keep 2021 (v200)
    # when present so the epoch is a single, stateable year.
    items_2021 = [i for i in items if "2021" in i.id] or items
    if not items_2021:
        raise RuntimeError("No ESA WorldCover tiles returned for Karnataka.")
    if progress_cb:
        progress_cb(f"Mosaicking {len(items_2021)} ESA WorldCover tiles (10 m -> 100 m, mode resampling)...")

    dst = np.zeros((height, width), dtype="uint8")
    for n, item in enumerate(items_2021, 1):
        href = item.assets["map"].href
        try:
            with rasterio.open(href) as src:
                # CRITICAL for speed: each WorldCover tile is 3x3 degrees at
                # 10 m == ~36,000 x 36,000 == 1.3 BILLION pixels. Streaming
                # that at full resolution over the network for 24 tiles is
                # unusably slow (measured: minutes per tile, would be well
                # over an hour). Reading with out_shape makes rasterio pull
                # the nearest COG OVERVIEW instead -- these tiles are Cloud
                # Optimized GeoTIFFs specifically so this works -- which is
                # the same data pre-decimated server-side. We only need ~100 m
                # here anyway, so requesting a 10x-reduced read is not a
                # quality loss for this grid, it just skips downloading detail
                # that would immediately be thrown away by the mode resample.
                dec = max(1, int(round(GRID_DEG / abs(src.transform.a))))
                out_h = max(1, src.height // dec)
                out_w = max(1, src.width // dec)
                band = src.read(1, out_shape=(out_h, out_w),
                                resampling=Resampling.mode)
                # Scale the transform to match the decimated read.
                src_tf = src.transform * src.transform.scale(
                    src.width / out_w, src.height / out_h)

                tmp = np.zeros((height, width), dtype="uint8")
                reproject(
                    source=band,
                    destination=tmp,
                    src_transform=src_tf, src_crs=src.crs,
                    dst_transform=transform, dst_crs="EPSG:4326",
                    resampling=Resampling.mode,
                    src_nodata=0, dst_nodata=0,
                )
                # Tiles are disjoint; fill only where nothing has been written.
                dst = np.where((dst == 0) & (tmp > 0), tmp, dst)
        except Exception as e:  # noqa: BLE001
            if progress_cb:
                progress_cb(f"  tile {item.id} failed ({e}) — continuing with remaining tiles")
        if progress_cb:
            progress_cb(f"  {n}/{len(items_2021)} tiles mosaicked")

    aria = _remap(dst, ESA_TO_ARIA_CLASS)
    _write(CURRENT_TIF, aria, transform)
    if progress_cb:
        progress_cb(f"2021 statewide current layer written: {CURRENT_TIF.name}")
    return CURRENT_TIF


def _write(path: Path, arr: np.ndarray, transform) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
        count=1, dtype="uint8", crs="EPSG:4326", transform=transform,
        compress="deflate", tiled=True,
    ) as dst:
        dst.write(arr, 1)


def _pixel_ha(transform, lat_mid: float) -> float:
    """Real ground area of one grid cell, in hectares, at this latitude."""
    import math
    deg = abs(transform.a)
    m_lat = deg * 111_320.0
    m_lon = deg * 111_320.0 * math.cos(math.radians(lat_mid))
    return (m_lat * m_lon) / 10_000.0


def run_change_detection(year_from: int = BASELINE_YEAR, year_to: int = 2023,
                         progress_cb=None) -> dict:
    """
    Change detection between ANY two available Karnataka years.

    Reworked 2026-08-01 from a fixed 1995-vs-2021 pair. ARIA now holds a real
    per-year statewide series (Roy 1995 + Impact Observatory annual 2017-2023),
    so the user picks the years and this computes that specific comparison --
    the same workflow the watershed pipeline had, but for the whole state.

    Encroachment definition is unchanged and identical to the watershed
    pipeline, so results remain comparable:
      illegal encroachment = (Water/River | Forest | Wetland) at year_from
                             AND Built-up at year_to
      legal land conversion = Agricultural at year_from AND Built-up at year_to
                              (tracked separately, never counted as encroachment)
    """
    # A projected compare-to year has no imagery to compare against, so the
    # only honest thing to do is measure as far as the real data goes and
    # extrapolate the remainder -- clearly separated, never merged into the
    # measured fields. year_from must still be a REAL year: extrapolating
    # backwards from a projection would compound two estimates.
    if year_to in PROJECTED_YEARS:
        measured = run_change_detection(year_from, LATEST_REAL_YEAR, progress_cb)
        if progress_cb:
            progress_cb(f"{year_to} has no satellite classification — "
                        f"projecting from the measured {year_from}–{LATEST_REAL_YEAR} rate.")
        measured["projection"] = project_to_year(year_to, measured)
        measured["requested_year_to"] = year_to
        STATS_JSON.write_text(json.dumps(measured, indent=2), encoding="utf-8")
        return measured

    for y in (year_from, year_to):
        if y != BASELINE_YEAR and y not in IO_YEARS:
            raise ValueError(
                f"No statewide layer available for {y}. Available years: "
                f"{[BASELINE_YEAR] + IO_YEARS + PROJECTED_YEARS} "
                f"({PROJECTED_YEARS} are projections, not detections)."
            )
    if year_from >= year_to:
        raise ValueError(f"Baseline year ({year_from}) must be before compare-to year ({year_to}).")

    if not year_tif(year_from).exists():
        build_baseline(progress_cb) if year_from == BASELINE_YEAR else build_year(year_from, progress_cb)
    if not year_tif(year_to).exists():
        build_year(year_to, progress_cb)

    with rasterio.open(year_tif(year_from)) as s_:
        base = s_.read(1)
        transform = s_.transform
    with rasterio.open(year_tif(year_to)) as s_:
        cur = s_.read(1)
    if base.shape != cur.shape:
        raise ValueError(f"grid mismatch: {base.shape} vs {cur.shape}")

    if progress_cb:
        progress_cb("Clipping to the real Karnataka state boundary...")
    inside_state = state_mask(progress_cb)

    lat_mid = (KARNATAKA_BBOX[1] + KARNATAKA_BBOX[3]) / 2
    px_ha = _pixel_ha(transform, lat_mid)
    if progress_cb:
        progress_cb(f"Computing {year_from} -> {year_to} change "
                    f"({base.shape[0]}x{base.shape[1]} px, {px_ha:.3f} ha/px)...")

    now_urban = cur == config.URBAN_CLASS
    valid = (base != 0) & (cur != 0) & inside_state

    change = np.zeros(base.shape, dtype="int8")
    per_class = {}
    for cls, key in ((1, "river_ha"), (2, "forest_ha"), (4, "wetland_ha")):
        m = (base == cls) & now_urban & valid
        change[m] = -1
        per_class[key] = round(float(m.sum()) * px_ha, 2)
    agri = (base == 3) & now_urban & valid
    change[agri] = -2
    per_class["agri_ha"] = round(float(agri.sum()) * px_ha, 2)

    restored = (base == config.URBAN_CLASS) & (~now_urban) & (cur != 0) & valid
    change[restored] = 1

    encroachment_ha = round(per_class["river_ha"] + per_class["forest_ha"]
                            + per_class["wetland_ha"], 2)

    src_label = {
        BASELINE_YEAR: "Roy et al. 2016 decadal LULC (ORNL DAAC), published accuracy 94.46%",
    }
    io_label = ("Impact Observatory / Esri annual land cover (io-lulc-annual-v02), "
                "10 m from Sentinel-2")

    stats = {
        "region": "Karnataka — full state, clipped to the real administrative boundary",
        "boundary_source": "Natural Earth 1:10m admin-1 (iso_3166_2 = IN-KA)",
        "bbox": list(KARNATAKA_BBOX),
        "baseline_year": year_from,
        "current_year": year_to,
        "available_years": [BASELINE_YEAR] + IO_YEARS,
        "resolution_m": 100,
        "grid": [int(base.shape[1]), int(base.shape[0])],
        "pixel_ha": round(px_ha, 4),
        "encroachment_ha": encroachment_ha,
        "land_conversion_ha": per_class["agri_ha"],
        "restored_ha": round(float(restored.sum()) * px_ha, 2),
        "analysed_ha": round(float(valid.sum()) * px_ha, 2),
        **per_class,
        "baseline_class_areas_ha": {
            k: round(float(((base == c) & inside_state).sum()) * px_ha, 2)
            for c, k in ((1, "river_ha"), (2, "forest_ha"), (3, "agri_ha"),
                         (4, "wetland_ha"), (5, "urban_ha"))
        },
        "current_class_areas_ha": {
            k: round(float(((cur == c) & inside_state).sum()) * px_ha, 2)
            for c, k in ((1, "river_ha"), (2, "forest_ha"), (3, "agri_ha"),
                         (4, "wetland_ha"), (5, "urban_ha"))
        },
        "source_baseline": src_label.get(year_from, io_label),
        "source_current": src_label.get(year_to, io_label),
        # Year-derived, so the cited evidence always matches the years that
        # actually produced these numbers.
        "citations": {"baseline": citation_for(year_from)["citation"],
                      "current": citation_for(year_to)["citation"]},
        "evidence": {"baseline": citation_for(year_from),
                     "current": citation_for(year_to)},
        "method": (
            f"Two independently published land-cover surveys for {year_from} and {year_to}, "
            f"compared on a common 100 m grid clipped to the real Karnataka boundary. "
            f"Encroachment = (Water/Forest/Wetland in {year_from}) AND (Built-up in {year_to}). "
            f"Agricultural->Built-up is reported separately as legal NA conversion and is NOT "
            f"counted as encroachment."
        ),
        "limitations": [
            "100 m analysis grid: river channels narrower than ~100 m are not resolvable, so "
            "river encroachment is a LOWER BOUND.",
            ("Cross-product comparison: 1995 comes from Roy et al. and later years from Impact "
             "Observatory, so a small part of any 1995-based change is classification-scheme "
             "difference rather than real land-cover change. Comparisons BETWEEN two "
             "Impact Observatory years (2017-2023) do not have this issue — they use one "
             "consistent product, and are the more rigorous comparison."
             if year_from == BASELINE_YEAR else
             "Both years come from the same Impact Observatory annual product, so this "
             "comparison uses one consistent classifier and is not affected by cross-product "
             "class-definition differences."),
            "Wetland is a very small fraction of Karnataka's mapped area, so wetland figures are "
            "weakly constrained and should not be leaned on.",
            "The two class-area columns document what each survey reports; they must NOT be "
            "subtracted to infer change when the years come from different products.",
        ],
        "class_area_warning": (
            "Class areas come from the source survey for each year. Only subtract them to infer "
            "change when both years come from the same product (any pair within 2017-2023)."
        ),
    }

    _write_int8(_change_tif(year_from, year_to), change, transform)
    STATS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if progress_cb:
        progress_cb(f"Statewide {year_from}->{year_to} complete: {encroachment_ha:,.0f} ha "
                    f"encroachment, {per_class['agri_ha']:,.0f} ha legal conversion.")
    return stats


def _change_tif(year_from: int, year_to: int) -> Path:
    return STATEWIDE_DIR / f"karnataka_change_{year_from}_{year_to}.tif"


def _write_int8(path: Path, arr: np.ndarray, transform) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
        count=1, dtype="int8", crs="EPSG:4326", transform=transform,
        compress="deflate", tiled=True,
    ) as dst:
        dst.write(arr.astype("int8"), 1)


def stats_for_bbox(bbox: tuple[float, float, float, float],
                   year_from: int = BASELINE_YEAR, year_to: int = 2023) -> dict:
    """
    Same statewide change analysis, restricted to a user-drawn box.

    bbox is (min_lon, min_lat, max_lon, max_lat) in EPSG:4326. Anywhere
    inside Karnataka is valid -- the whole state has data, so unlike the old
    watershed-only tool there is no small sub-region the user must stay
    inside. Areas of the box that fall outside the state boundary are
    excluded from the totals rather than rejected, so a box that straddles
    the border still returns the Karnataka part of it.
    """
    from rasterio.features import rasterize
    from shapely.geometry import box as shp_box

    # Projected compare-to year: measure the drawn box as far as real imagery
    # goes, then extrapolate THAT box's own measured rate. Same separation as
    # the statewide path -- measured fields stay measured, the projection is a
    # clearly-flagged sibling block.
    if year_to in PROJECTED_YEARS:
        measured = stats_for_bbox(bbox, year_from, LATEST_REAL_YEAR)
        measured["projection"] = project_to_year(year_to, measured)
        measured["requested_year_to"] = year_to
        return measured

    if not (year_tif(year_from).exists() and year_tif(year_to).exists()):
        raise FileNotFoundError(
            f"Statewide layers for {year_from}/{year_to} not built yet — run detection first.")

    width, height, transform = target_grid()
    with rasterio.open(year_tif(year_from)) as s_:
        base = s_.read(1)
    with rasterio.open(year_tif(year_to)) as s_:
        cur = s_.read(1)
    ch_path = _change_tif(year_from, year_to)
    if ch_path.exists():
        with rasterio.open(ch_path) as s_:
            change = s_.read(1)
    else:
        # Derive on the fly rather than forcing a full rebuild -- the drawn-box
        # summary must work the moment the two year layers exist.
        change = np.zeros(base.shape, dtype="int8")
        nu = cur == config.URBAN_CLASS
        for c in (1, 2, 4):
            change[(base == c) & nu] = -1
        change[(base == 3) & nu] = -2
        change[(base == config.URBAN_CLASS) & (~nu) & (cur != 0)] = 1

    area_mask = rasterize([(shp_box(*bbox), 1)], out_shape=(height, width),
                          transform=transform, fill=0, dtype="uint8").astype(bool)
    inside = state_mask() & area_mask
    if not inside.any():
        raise ValueError(
            f"The drawn area (SW {bbox[1]:.3f},{bbox[0]:.3f} — NE {bbox[3]:.3f},{bbox[2]:.3f}) "
            f"does not overlap Karnataka. Draw inside the state outline."
        )

    px_ha = _pixel_ha(transform, (KARNATAKA_BBOX[1] + KARNATAKA_BBOX[3]) / 2)
    enc = (change == -1) & inside
    conv = (change == -2) & inside
    rest = (change == 1) & inside

    per_class = {}
    for cls, key in ((1, "river_ha"), (2, "forest_ha"), (4, "wetland_ha")):
        per_class[key] = round(float(((base == cls) & (cur == config.URBAN_CLASS) & inside).sum()) * px_ha, 2)

    return {
        "bbox": list(bbox),
        "baseline_year": year_from,
        "current_year": year_to,
        "resolution_m": 100,
        "encroachment_ha": round(float(enc.sum()) * px_ha, 2),
        "land_conversion_ha": round(float(conv.sum()) * px_ha, 2),
        "restored_ha": round(float(rest.sum()) * px_ha, 2),
        "area_ha": round(float(inside.sum()) * px_ha, 2),
        **per_class,
        "baseline_class_areas_ha": {
            k: round(float(((base == c) & inside).sum()) * px_ha, 2)
            for c, k in ((1, "river_ha"), (2, "forest_ha"), (3, "agri_ha"),
                         (4, "wetland_ha"), (5, "urban_ha"))
        },
        "current_class_areas_ha": {
            k: round(float(((cur == c) & inside).sum()) * px_ha, 2)
            for c, k in ((1, "river_ha"), (2, "forest_ha"), (3, "agri_ha"),
                         (4, "wetland_ha"), (5, "urban_ha"))
        },
    }


def load_stats() -> dict | None:
    if STATS_JSON.exists():
        return json.loads(STATS_JSON.read_text(encoding="utf-8"))
    return None


def project_future(years_ahead: int = 10) -> dict:
    """
    Straight-line extrapolation of the observed 1995->2021 change rate.

    This is explicitly a PATTERN PROJECTION, not detection: no imagery exists
    for these years and nothing here is validated against ground evidence.
    It answers "what will happen if the observed rate simply continues",
    which is a planning question, not a measurement.
    """
    s = load_stats()
    if not s:
        return {"available": False, "reason": "Run the statewide analysis first."}
    span = max(1, s["current_year"] - s["baseline_year"])
    per_year_enc = s["encroachment_ha"] / span
    per_year_conv = s["land_conversion_ha"] / span
    years = [s["current_year"] + i for i in range(1, years_ahead + 1)]
    return {
        "available": True,
        "years": years,
        "encroachment_ha": [round(s["encroachment_ha"] + per_year_enc * i, 2)
                            for i in range(1, years_ahead + 1)],
        "land_conversion_ha": [round(s["land_conversion_ha"] + per_year_conv * i, 2)
                               for i in range(1, years_ahead + 1)],
        "per_year_encroachment_ha": round(per_year_enc, 2),
        "observed_span_years": span,
        "disclaimer": (
            "PROJECTION ONLY — straight-line continuation of the measured "
            f"{s['baseline_year']}–{s['current_year']} rate "
            f"({per_year_enc:,.0f} ha/year). No satellite imagery exists for these "
            "years; nothing here is detected or validated. Shown for planning "
            "context only."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_change_detection(progress_cb=print), indent=2)[:2000])
