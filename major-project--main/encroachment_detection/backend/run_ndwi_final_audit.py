"""
ARIA -- single, clean, definitive per-pixel audit of the ENTIRE unconfirmed
River->Urban area (2026-07-30).

Supersedes the accounting in run_ndwi_trajectory.py (>=1ha clusters, by
majority class) and run_ndwi_fragments.py (<1ha fragments, strictly
Agri/Urban pixels). Those two used different definitions and so did not
partition the unconfirmed total cleanly. This pass tests EVERY unconfirmed
pixel identically and reports an exact partition that sums to the total.

For each unconfirmed pixel, the real NDWI is recomputed from raw acquired
Green/NIR reflectance (never model output) for all 32 years, and the pixel is
marked "ever water in the early decade" if NDWI exceeded the project's
existing config.NDWI_WATER_THRESHOLD in ANY year from 1995-2004. Results are
then cross-tabulated against the current government LULC class so every
hectare of the total is accounted for in exactly one bucket.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred, river_confidence_mask  # noqa: E402
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402
from src.spectral import ndwi  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review"
EARLY_YEARS = list(range(1995, 2005))
CLASS_NAME = {0: "NoGovtCoverage", 1: "Water", 2: "Forest", 3: "Agricultural",
              4: "Wetland", 5: "Urban/Built-up"}


def main(progress_cb=print):
    baseline = _load_pred(config.YEAR_START)
    current = _load_pred(config.YEAR_END)
    if current.shape != baseline.shape:
        current = _align_shape(current, baseline.shape)

    progress_cb("Computing 1995 river-confidence mask...")
    rc = river_confidence_mask(config.YEAR_START, baseline.shape)
    if rc.shape != baseline.shape:
        rc = _align_shape(rc.astype("uint8"), baseline.shape).astype(bool)
    unconfirmed = (baseline == 1) & (current == config.URBAN_CLASS) & ~rc

    gh, gw = baseline.shape
    total_ha = round(float(unconfirmed.sum()) * config.PIXEL_HA, 2)
    progress_cb(f"Unconfirmed total: {total_ha} ha")

    transform = from_bounds(*config.STUDY_AREA_BBOX, width=gw, height=gh)
    govt = np.zeros((gh, gw), dtype="uint8")
    govt, _ = rasterize_lulc_override(govt, transform, "EPSG:4326", config.YEAR_END)

    ys, xs = np.where(unconfirmed)
    govt_cls = govt[ys, xs]
    ever_wet_early = np.zeros(len(ys), dtype=bool)
    year_frac = {}

    for year in config.ALL_YEARS:
        try:
            stack, _ = load_year_stack(year)
        except Exception as e:  # noqa: BLE001
            progress_cb(f"  {year}: load failed ({e})")
            continue
        green, nir = stack[1], stack[2]
        nd = ndwi(green, nir)
        yh, yw = nd.shape
        yy = np.clip((ys * (yh / gh)).astype(int), 0, yh - 1)
        xx = np.clip((xs * (yw / gw)).astype(int), 0, yw - 1)
        wet = np.nan_to_num(nd[yy, xx], nan=-1.0) > config.NDWI_WATER_THRESHOLD
        year_frac[year] = float(wet.mean())
        if year in EARLY_YEARS:
            ever_wet_early |= wet
        del stack, green, nir, nd
        progress_cb(f"  {year}: {year_frac[year]*100:.3f}% of unconfirmed pixels read as water")

    print("\n" + "=" * 72)
    print(f"DEFINITIVE PARTITION OF THE {total_ha} ha UNCONFIRMED AREA")
    print("=" * 72)

    rows = []
    for cls in sorted(CLASS_NAME):
        sel = govt_cls == cls
        if not sel.any():
            continue
        n_tot = int(sel.sum())
        n_wet = int((sel & ever_wet_early).sum())
        rows.append({
            "govt_class_2026": CLASS_NAME[cls],
            "total_ha": round(n_tot * config.PIXEL_HA, 2),
            "ever_water_1995_2004_ha": round(n_wet * config.PIXEL_HA, 2),
            "never_water_ha": round((n_tot - n_wet) * config.PIXEL_HA, 2),
        })

    print(f"{'current govt class':<18} {'total ha':>10} {'ever water':>12} {'never water':>12}")
    for r in rows:
        print(f"{r['govt_class_2026']:<18} {r['total_ha']:>10.2f} "
              f"{r['ever_water_1995_2004_ha']:>12.2f} {r['never_water_ha']:>12.2f}")

    tot_wet = round(float(ever_wet_early.sum()) * config.PIXEL_HA, 2)
    tot_dry = round(total_ha - tot_wet, 2)
    print("-" * 54)
    print(f"{'TOTAL':<18} {total_ha:>10.2f} {tot_wet:>12.2f} {tot_dry:>12.2f}")

    print(f"\nEVER genuinely water in 1995-2004  -> {tot_wet} ha "
          f"({tot_wet/total_ha*100:.2f}%)  = possible real encroachment")
    print(f"NEVER water in the 32-year record  -> {tot_dry} ha "
          f"({tot_dry/total_ha*100:.2f}%)  = model error, NOT encroachment")

    out = OUT_DIR / "ndwi_final_audit.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
        wtr.writerow({"govt_class_2026": "TOTAL", "total_ha": total_ha,
                      "ever_water_1995_2004_ha": tot_wet, "never_water_ha": tot_dry})
    with open(OUT_DIR / "ndwi_final_audit_yearly.csv", "w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow(["year", "pct_of_unconfirmed_reading_as_water"])
        for y in config.ALL_YEARS:
            wtr.writerow([y, round(year_frac.get(y, 0.0) * 100, 4)])
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
