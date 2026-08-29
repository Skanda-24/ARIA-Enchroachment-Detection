"""
ARIA -- INDEPENDENT validation of the adjustment amplifier (2026-07-30).

WHY GOVERNMENT MATCH CANNOT BE USED HERE
The amplifier corrects predictions USING government rasters, so measuring the
corrected predictions AGAINST those same rasters is circular -- agreement would
improve by construction and prove nothing. Any government-match figure quoted
after amplification must be disclosed as partly self-referential.

WHAT THIS SCRIPT USES INSTEAD
1. SPECTRAL PHYSICS (primary, genuinely independent). NDWI/NDVI are recomputed
   from this project's own raw acquired reflectance bands. No government raster
   is involved, so this is a real external check on whether the amplifier
   removed genuine errors or destroyed true positives. If the amplifier is
   working, the fraction of claimed transitions that satisfy the expected
   physical signature should RISE.

2. HELD-OUT GOVERNMENT SOURCE (secondary). KSRSAC (Karnataka's own state
   survey) is compared separately. It IS used inside the amplifier's water
   evidence, so this is only partially independent and is reported as
   corroborating context, not proof -- stated explicitly rather than implied.

Compares data/outputs/predictions_backup_preamplifier/ (model only) against
data/outputs/predictions/ (model + amplifier).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402

BACKUP = config.PREDICTIONS_DIR.parent / "predictions_backup_preamplifier"


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as s:
        return s.read(1)


def main():
    y0, y1 = config.YEAR_START, config.YEAR_END

    pairs = {}
    for tag, d in (("model_only", BACKUP), ("model_plus_amplifier", config.PREDICTIONS_DIR)):
        b = _read(d / f"pred_{y0}.tif")
        c = _read(d / f"pred_{y1}.tif")
        if c.shape != b.shape:
            c = _align_shape(c, b.shape)
        pairs[tag] = (b, c)

    st0, _ = load_year_stack(y0)
    st1, _ = load_year_stack(y1)
    nd_w0 = ndwi(st0[1], st0[2]); nd_v0 = ndvi(st0[2], st0[0])
    nd_w1 = ndwi(st1[1], st1[2]); nd_v1 = ndvi(st1[2], st1[0])

    shape = pairs["model_only"][0].shape
    for a in ("nd_w0", "nd_v0", "nd_w1", "nd_v1"):
        arr = locals()[a]
        if arr.shape != shape:
            locals()[a] = _align_shape(arr, shape)

    def fit(arr):
        return _align_shape(arr, shape) if arr.shape != shape else arr

    nd_w0, nd_v0, nd_w1, nd_v1 = fit(nd_w0), fit(nd_v0), fit(nd_w1), fit(nd_v1)

    print("=" * 78)
    print("INDEPENDENT SPECTRAL VALIDATION — physics only, no government raster")
    print("=" * 78)
    print(f"{'claim':<28} {'variant':<22} {'pixels':>10} {'confirmed':>11}")

    results = {}
    for cls, label, idx0, idx1, rule in (
        (1, "River->Urban", nd_w0, nd_w1,
         lambda a, b: (a > config.NDWI_WATER_THRESHOLD) & (b <= config.NDWI_WATER_THRESHOLD)),
        (2, "Forest->Urban", nd_v0, nd_v1,
         lambda a, b: (a > config.NDVI_FOREST_THRESHOLD) & (b <= config.NDVI_FOREST_THRESHOLD)),
    ):
        for tag, (base, cur) in pairs.items():
            trans = (base == cls) & (cur == config.URBAN_CLASS)
            n = int(trans.sum())
            if n == 0:
                print(f"{label:<28} {tag:<22} {0:>10} {'—':>11}")
                results[(label, tag)] = (0, float("nan"))
                continue
            ok = rule(idx0[trans], idx1[trans])
            pct = float(ok.mean()) * 100
            results[(label, tag)] = (n, pct)
            print(f"{label:<28} {tag:<22} {n:>10,} {pct:>10.1f}%")

    print("\nEFFECT OF THE AMPLIFIER (physics-confirmed share of what it claims):")
    for label in ("River->Urban", "Forest->Urban"):
        n_b, p_b = results[(label, "model_only")]
        n_a, p_a = results[(label, "model_plus_amplifier")]
        if n_b and n_a:
            print(f"  {label}: {p_b:.1f}% -> {p_a:.1f}%  ({p_a - p_b:+.1f} pts), "
                  f"claim {round(n_b*config.PIXEL_HA,2)} ha -> {round(n_a*config.PIXEL_HA,2)} ha")
            verdict = ("amplifier IMPROVED physical correctness"
                       if p_a > p_b else
                       "amplifier did NOT improve physical correctness — investigate")
            print(f"    verdict: {verdict}")

    # secondary, partially-dependent corroboration
    try:
        from src.govt_river import load_river_mask
        ks = load_river_mask(shape)
        print("\nSECONDARY (KSRSAC — partially dependent, context only):")
        for tag, (base, _) in pairs.items():
            riv = base == 1
            if riv.any():
                print(f"  {tag}: {float(ks[riv].mean())*100:.1f}% of predicted 1995 River "
                      f"coincides with KSRSAC river/stream features "
                      f"({round(float(riv.sum())*config.PIXEL_HA,2)} ha predicted)")
    except Exception as e:  # noqa: BLE001
        print(f"  KSRSAC check unavailable: {e}")


if __name__ == "__main__":
    main()
