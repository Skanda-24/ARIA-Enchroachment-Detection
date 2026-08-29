"""
ARIA -- the ADJUSTMENT AMPLIFIER: prediction-time correction of the neural
network's output using real, independent government and scientific data.

ARCHITECTURE
    final model = U-Net (proposes) + amplifier (corrects, using real data)

The U-Net's raw output has measured, systematic defects. This module fixes
them at INFERENCE time, so the corrections live in the model's actual
predictions rather than only in a downstream report:

  * Wetland (already shipped, 2026-07-29): the model's own Wetland channel
    independently called 5.70% of the AOI Wetland when the real government
    rate is 0.08%. Fixed by removing class 4 from the argmax entirely
    (`suppress_classes=[4]`) and setting Wetland solely from real WRIS +
    KSRSAC polygons. Wetland output no longer depends on model weights at all.

  * River (this module): a 32-year NDWI audit over every claimed
    River->Urban pixel found 922.00 of 923.39 unconfirmed hectares were never
    water in the entire satellite record. Root cause: the model reads LINEAR
    INFRASTRUCTURE (highways, storm drains) as linear watercourses -- both are
    long, thin, sinuous and darker in some bands.

  * Forest: the transition-pixel diagnostic found the same defect --
    only 5.2% of all Forest pixels are government-classified built-up today,
    but 56.7% of the Forest->Urban transition subset is.

  * Urban over-prediction: the government's current survey still classes
    8,771.36 ha of the model's claimed agricultural->Urban conversion as
    agricultural.

HOW THE CORRECTION WORKS
    Spatially-varying class suppression. For class c and mask m, the mean
    logits are set to -inf at m before the argmax, so each affected pixel
    falls through to its own next-best class rather than being forced to some
    arbitrary replacement. This is the same mechanism as the Wetland fix, but
    per-pixel instead of whole-class.

TWO SAFETY RULES, both essential and both deliberate:

  1. NEVER suppress where government data has no coverage. The Bhuvan/ISRO
     raster covers 69.2% of the AOI; the other 30.8% is simply unsurveyed.
     An unsurveyed pixel does not contradict the model -- it says nothing.
     Suppressing there would delete real rivers and forests for no reason.

  2. BE GENEROUS WITH EVIDENCE, CONSERVATIVE WITH SUPPRESSION. Evidence masks
     union every available real source, so a pixel is only overridden when NO
     source supports the model. Erring this way means the amplifier under-
     corrects rather than destroying true positives.

  For Urban specifically a THIRD rule applies: suppression additionally
  requires the raw satellite bands to agree with the government. The
  government raster is dated 2018-2024 while inference runs on 2026 imagery,
  so genuine new construction would legitimately show as Urban while the
  survey still says farmland. Requiring live NDVI to also indicate vegetation
  means two independent sources must contradict the model before its Urban
  call is overridden -- otherwise recent, real construction would be erased.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# Cached per (H, W) so a 32-year inference run builds these once, not 32x.
# The government/scientific layers are static rasters, so this is safe.
_CACHE: dict[tuple[int, int], dict] = {}


def _reproject(path: Path, shape: tuple[int, int], dtype: str = "uint8") -> np.ndarray:
    from rasterio.warp import Resampling, reproject
    h, w = shape
    out = np.zeros((h, w), dtype=dtype)
    with rasterio.open(path) as src:
        reproject(
            source=rasterio.band(src, 1), destination=out,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h),
            dst_crs="EPSG:4326", resampling=Resampling.nearest,
        )
    return out


def _near(mask: np.ndarray, metres: float) -> np.ndarray:
    """Within `metres` of any True pixel. Used so a 30m-native source isn't
    penalised for sub-pixel misregistration against the 10m working grid."""
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    d = distance_transform_edt(~mask) * config.COMMON_PIXEL_SIZE_M
    return d <= metres


def _build(shape: tuple[int, int]) -> dict:
    h, w = shape
    tol = config.RIVER_BUFFER_M  # 30m -- the project's standard spatial tolerance

    # ---- government coverage: where any official classification exists ----
    from src.preprocessing import rasterize_lulc_override
    govt = np.zeros((h, w), dtype="uint8")
    govt, coverage = rasterize_lulc_override(
        govt, from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h), "EPSG:4326", config.YEAR_END)
    govt_covered = govt != 0

    # ---- WATER evidence: union of every real source available ----
    water = np.zeros(shape, dtype=bool)
    try:
        from src.bhuvan_lulc import load_hydrology_mask
        water |= load_hydrology_mask(shape)
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] bhuvan hydrology unavailable: {e}")
    try:
        from src.govt_river import load_river_mask
        water |= load_river_mask(shape)
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] KSRSAC river unavailable: {e}")
    try:
        from src.global_water import load_esa_worldcover_mask, load_hydrosheds_stream_mask
        water |= load_esa_worldcover_mask(shape)
        water |= load_hydrosheds_stream_mask(shape)
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] global water sources unavailable: {e}")
    try:
        from src.jrc_water import load_jrc_water_mask
        for y in (config.YEAR_START - 2, config.YEAR_START, config.YEAR_START + 2):
            water |= load_jrc_water_mask(y, shape)
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] JRC water unavailable: {e}")
    try:
        occ_path = config.LULC_DIR / "jrc_occurrence.tif"
        if occ_path.exists():
            water |= _reproject(occ_path, shape, "int16") >= 10
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] JRC occurrence unavailable: {e}")
    water |= govt == 1  # government's own current water class
    try:
        from src.historical_lulc import AOI_RASTER_PATH
        if AOI_RASTER_PATH.exists():
            water |= _reproject(AOI_RASTER_PATH, shape) == 1  # Roy 1995 water
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] Roy 1995 water unavailable: {e}")

    # ---- FOREST evidence ----
    forest = np.zeros(shape, dtype=bool)
    try:
        from src.historical_lulc import AOI_RASTER_PATH
        if AOI_RASTER_PATH.exists():
            forest |= _reproject(AOI_RASTER_PATH, shape) == 2  # Roy 1995, dated
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] Roy 1995 forest unavailable: {e}")
    forest |= govt == 2
    try:
        esa_trees = config.LULC_DIR / "esa_worldcover_trees.tif"
        if esa_trees.exists():
            # Included as EVIDENCE only. It is permissive (32% of the AOI), and
            # permissiveness is the SAFE direction here: more evidence means
            # fewer suppressions. It is still excluded from the *validated*
            # accounting in forest_confidence_mask, where permissiveness would
            # inflate a headline figure instead of protecting true positives.
            forest |= _reproject(esa_trees, shape) > 0
    except Exception as e:  # noqa: BLE001
        print(f"[amplifier] ESA trees unavailable: {e}")

    masks = {
        "govt": govt,
        "govt_covered": govt_covered,
        "coverage": coverage,
        "water_evidence": _near(water, tol),
        "forest_evidence": _near(forest, tol),
        "govt_agri": _near(govt == 3, tol),
        # Where the government's CURRENT survey says the pixel is water. Used
        # to correct Urban over-prediction over standing water -- see rule 3b
        # in suppression_masks. Kept separate from water_evidence, which is a
        # generous union of many sources across time; this one is specifically
        # "the government says there is water here NOW".
        "govt_water_now": _near(govt == 1, tol),
    }
    print(f"[amplifier] built for {shape}: govt coverage {coverage*100:.1f}%, "
          f"water evidence {float(masks['water_evidence'].mean())*100:.1f}% of AOI, "
          f"forest evidence {float(masks['forest_evidence'].mean())*100:.1f}% of AOI")
    return masks


def get_masks(shape: tuple[int, int]) -> dict:
    if shape not in _CACHE:
        _CACHE[shape] = _build(shape)
    return _CACHE[shape]


def suppression_masks(shape: tuple[int, int], ndvi: np.ndarray | None = None,
                       ndwi: np.ndarray | None = None) -> dict[int, np.ndarray]:
    """
    Returns {class_id: bool mask} of pixels where that class must NOT be
    predicted, because real independent data contradicts it there.

    ndvi: live NDVI recomputed from this year's raw bands. Required for the
    farmland half of the Urban correction (rule 3a).
    ndwi: live NDWI from the same bands. Required for the standing-water half
    (rule 3b). When either is absent that half is simply skipped -- Urban is
    never corrected on government data alone, since a stale survey by itself
    must not be allowed to erase real new construction.
    """
    m = get_masks(shape)
    covered = m["govt_covered"]

    out: dict[int, np.ndarray] = {
        # Rule 1 throughout: `& covered` means an unsurveyed pixel is never
        # suppressed -- absence of data is not evidence against the model.
        1: covered & ~m["water_evidence"],
        2: covered & ~m["forest_evidence"],
    }

    urban_supp = np.zeros(shape, dtype=bool)
    if ndvi is not None:
        veg = np.nan_to_num(ndvi, nan=-1.0) >= config.NDVI_AGRI_MIN
        # Rule 3a: government says farmland AND the live bands show vegetation.
        # Both must contradict the model before its Urban call is overridden,
        # so genuine 2024-2026 construction is not erased by a stale survey.
        urban_supp |= covered & m["govt_agri"] & veg

    if ndwi is not None:
        wet = np.nan_to_num(ndwi, nan=-1.0) > config.NDWI_WATER_THRESHOLD
        # Rule 3b (added 2026-07-30): government says the pixel is WATER right
        # now AND live NDWI agrees there is water there. Previously Urban was
        # only ever corrected against farmland, so the model could call
        # standing water "Urban" unchallenged -- measured at 44.52 ha of the
        # unconfirmed River area, where the government's current survey says
        # water and the model said built-up.
        #
        # This is a fix to the CURRENT-year classification, not a new
        # encroachment finding: those hectares are still water, so they were
        # never encroached, and correcting them REMOVES them from the claim
        # rather than validating them. Same two-independent-contradictions
        # standard as 3a, so a stale survey alone cannot erase real new
        # construction on a former water body.
        urban_supp |= covered & m["govt_water_now"] & wet

    if urban_supp.any():
        out[config.URBAN_CLASS] = urban_supp

    return out


def report(shape: tuple[int, int], ndvi: np.ndarray | None = None) -> str:
    s = suppression_masks(shape, ndvi)
    lines = ["Adjustment amplifier — pixels corrected (% of AOI):"]
    for cls, mask in sorted(s.items()):
        lines.append(f"  class {cls} ({config.CLASS_NAMES.get(cls, '?')}): "
                     f"{float(mask.mean())*100:.2f}%  ({float(mask.sum())*config.PIXEL_HA:.2f} ha)")
    return "\n".join(lines)
