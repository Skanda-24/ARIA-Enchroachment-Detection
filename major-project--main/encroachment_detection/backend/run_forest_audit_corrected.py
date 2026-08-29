"""
ARIA -- CORRECTED Forest encroachment audit (2026-07-30).

Fixes a real methodological flaw in run_full_model_audit.py's forest test.
That test asked "did this pixel look like forest (NDVI > NDVI_FOREST_THRESHOLD)
in >=7 of the 10 years 1995-2004?" -- which unfairly fails genuine forest that
was encroached EARLY. A pixel built over in 1999 can only show forest for
1995-1998; demanding 7 wet-canopy years guarantees a false negative. The
42.2% / 398.14 ha it produced is therefore a floor, not an estimate.

This version establishes, per pixel, WHEN it actually became urban (walking
the real year-by-year predictions), then tests the forest signature ONLY in
that pixel's own pre-transition years. Two independent measures are reported
so neither carries the conclusion alone:

  A. pre_transition_forest_frac -- of the years before this pixel urbanised,
     what fraction had NDVI above config.NDVI_FOREST_THRESHOLD. A genuine
     forest pixel should be high (canopy is persistent while it exists).
  B. baseline_window_forest -- did the pixel look like forest in the earliest
     available years (1995-1997), independent of transition timing. This is
     a simple, timing-proof cross-check on measure A.

Pixels whose transition is too early to leave usable history (fewer than
MIN_PRE_YEARS pre-transition years) are reported as a separate, disclosed
"insufficient history" bucket rather than being silently counted either way.

NDVI is recomputed from raw acquired Red/NIR reflectance. Transition timing
comes from the model's own year predictions -- used only to locate the change
in time, never as evidence that the pixel was forest.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review"
BASELINE_WINDOW = [1995, 1996, 1997]
MIN_PRE_YEARS = 3
FOREST_FRAC = 0.7


def main(progress_cb=print):
    baseline = _load_pred(config.YEAR_START)
    current = _load_pred(config.YEAR_END)
    if current.shape != baseline.shape:
        current = _align_shape(current, baseline.shape)
    gh, gw = baseline.shape

    forest_trans = (baseline == 2) & (current == config.URBAN_CLASS)
    ys, xs = np.where(forest_trans)
    n = len(ys)
    claimed_ha = round(n * config.PIXEL_HA, 2)
    progress_cb(f"Forest->Urban claimed: {claimed_ha} ha ({n} px)")

    years = config.ALL_YEARS
    T = len(years)
    is_urban = np.zeros((T, n), dtype=bool)
    is_forest_ndvi = np.zeros((T, n), dtype=bool)
    have_ndvi = np.zeros(T, dtype=bool)

    for ti, year in enumerate(years):
        try:
            pred = _load_pred(year)
            if pred.shape != (gh, gw):
                pred = _align_shape(pred, (gh, gw))
            is_urban[ti] = pred[ys, xs] == config.URBAN_CLASS
            del pred
        except Exception as e:  # noqa: BLE001
            progress_cb(f"  {year}: pred load failed ({e})")

        try:
            stack, _ = load_year_stack(year)
            red, nir = stack[0], stack[2]
            nd = ndvi(nir, red)
            yh, yw = nd.shape
            yy = np.clip((ys * (yh / gh)).astype(int), 0, yh - 1)
            xx = np.clip((xs * (yw / gw)).astype(int), 0, yw - 1)
            vals = np.nan_to_num(nd[yy, xx], nan=-1.0)
            is_forest_ndvi[ti] = vals > config.NDVI_FOREST_THRESHOLD
            have_ndvi[ti] = True
            del stack, red, nir, nd
        except Exception as e:  # noqa: BLE001
            progress_cb(f"  {year}: stack load failed ({e})")

        progress_cb(f"  {year} done ({ti + 1}/{T})")

    progress_cb("\nLocating each pixel's transition year and scoring pre-transition history...")
    # first year index where the pixel is urban; T if never
    first_urban = np.full(n, T, dtype="int16")
    for ti in range(T - 1, -1, -1):
        first_urban[is_urban[ti]] = ti

    pre_counts = np.zeros(n, dtype="int16")
    pre_forest = np.zeros(n, dtype="int16")
    for ti in range(T):
        if not have_ndvi[ti]:
            continue
        usable = ti < first_urban          # this year precedes the pixel's urbanisation
        pre_counts += usable
        pre_forest += usable & is_forest_ndvi[ti]

    enough = pre_counts >= MIN_PRE_YEARS
    frac = np.zeros(n, dtype="float32")
    np.divide(pre_forest, np.maximum(pre_counts, 1), out=frac, casting="unsafe")

    verified = enough & (frac >= FOREST_FRAC)
    contradicted = enough & (frac == 0)
    partial = enough & (frac > 0) & (frac < FOREST_FRAC)
    insufficient = ~enough

    # timing-proof cross-check: forest in the earliest available years
    bw_idx = [years.index(y) for y in BASELINE_WINDOW if y in years and have_ndvi[years.index(y)]]
    baseline_forest = np.zeros(n, dtype=bool)
    for ti in bw_idx:
        baseline_forest |= is_forest_ndvi[ti]

    def ha(m):
        return round(float(m.sum()) * config.PIXEL_HA, 2)

    print("\n" + "=" * 70)
    print(f"CORRECTED FOREST AUDIT -- {claimed_ha} ha claimed")
    print("=" * 70)
    print(f"A. Pre-transition NDVI history (each pixel judged on its OWN pre-urban years)")
    print(f"   VERIFIED forest   (>={int(FOREST_FRAC*100)}% of pre-years had canopy): {ha(verified):>10.2f} ha  ({verified.mean()*100:.1f}%)")
    print(f"   PARTIAL           (some canopy years, below threshold)      : {ha(partial):>10.2f} ha  ({partial.mean()*100:.1f}%)")
    print(f"   CONTRADICTED      (never any canopy before urbanising)      : {ha(contradicted):>10.2f} ha  ({contradicted.mean()*100:.1f}%)")
    print(f"   INSUFFICIENT      (<{MIN_PRE_YEARS} pre-transition years, undecidable) : {ha(insufficient):>10.2f} ha  ({insufficient.mean()*100:.1f}%)")
    print(f"\nB. Timing-proof cross-check (forest signature in {BASELINE_WINDOW}):")
    print(f"   looked like forest in an earliest year: {ha(baseline_forest):>10.2f} ha  ({baseline_forest.mean()*100:.1f}%)")
    print(f"   never did                            : {ha(~baseline_forest):>10.2f} ha  ({(~baseline_forest).mean()*100:.1f}%)")

    agree = verified | (baseline_forest & enough & (frac >= 0.5))
    print(f"\nCOMBINED defensible forest figure (A verified, or strong A + B agreement): {ha(agree)} ha")
    print(f"Previous (flawed, fixed-window) figure was 398.14 ha -- treat as a floor.")

    rows = [
        {"metric": "forest_claimed", "value_ha": claimed_ha},
        {"metric": "forest_verified_pre_transition", "value_ha": ha(verified)},
        {"metric": "forest_partial", "value_ha": ha(partial)},
        {"metric": "forest_contradicted", "value_ha": ha(contradicted)},
        {"metric": "forest_insufficient_history", "value_ha": ha(insufficient)},
        {"metric": "forest_baseline_window_positive", "value_ha": ha(baseline_forest)},
        {"metric": "forest_combined_defensible", "value_ha": ha(agree)},
    ]
    out = OUT_DIR / "forest_audit_corrected.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=["metric", "value_ha"])
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
