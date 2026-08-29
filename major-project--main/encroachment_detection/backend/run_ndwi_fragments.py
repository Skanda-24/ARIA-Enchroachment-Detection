"""
ARIA -- extends the 32-year NDWI trajectory test to the SUB-1ha fragments of
the unconfirmed River->Urban area (2026-07-30).

run_ndwi_trajectory.py handled the 233 clusters >=1ha (563.6 ha) and found
every one of them was never water in the satellite record. The remaining
Agricultural/Urban unconfirmed area sits in ~2,345 scattered fragments each
under 1 hectare, which are too small to review visually -- but NDWI is a
per-pixel arithmetic test and doesn't care about region size, so the same
real check applies.

Rather than per-fragment stats (thousands of tiny, noisy samples), this
measures the fragment population as a whole, per year: what fraction of ALL
fragment pixels read as water in each of the 32 years. If these fragments
were genuine 1995 river/water that got built over, the early years should
show a substantially higher water fraction than the late years. Also reports
the per-fragment distribution so a minority of genuinely-wet fragments can't
hide inside a dry average.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from rasterio.transform import from_bounds
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred, river_confidence_mask  # noqa: E402
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402
from src.spectral import ndwi  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review"
EARLY_YEARS = list(range(1995, 2005))
LATE_YEARS = list(range(2022, 2027))
WET_FRAC = 0.25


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
    transform = from_bounds(*config.STUDY_AREA_BBOX, width=gw, height=gh)
    govt = np.zeros((gh, gw), dtype="uint8")
    govt, _ = rasterize_lulc_override(govt, transform, "EPSG:4326", config.YEAR_END)

    progress_cb("Labelling and isolating sub-1ha fragments...")
    labeled, _ = label(unconfirmed)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    min_px = int(1.0 / config.PIXEL_HA)

    # sub-1ha fragments whose CURRENT govt class is Agricultural or Urban
    small_ids = np.where((sizes > 0) & (sizes < min_px))[0]
    small_mask = np.isin(labeled, small_ids)
    agri_urban = (govt == 3) | (govt == 5)
    frag_mask = small_mask & agri_urban
    frag_ha = round(float(frag_mask.sum()) * config.PIXEL_HA, 2)
    progress_cb(f"Fragments (<1ha, Agri/Urban today): {frag_ha} ha across ~{len(small_ids)} regions")

    ys, xs = np.where(frag_mask)
    frag_labels = labeled[ys, xs]

    # per-year population-wide water fraction
    year_frac: dict[int, float] = {}
    # per-fragment wet-year counts, accumulated over EARLY_YEARS
    uniq = np.unique(frag_labels)
    lab_index = {lab: i for i, lab in enumerate(uniq)}
    idx_of_px = np.array([lab_index[l] for l in frag_labels])
    per_frag_early_max = np.zeros(len(uniq), dtype="float32")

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
        vals = nd[yy, xx]
        wet = np.nan_to_num(vals, nan=-1.0) > config.NDWI_WATER_THRESHOLD
        year_frac[year] = float(wet.mean())

        if year in EARLY_YEARS:
            # per-fragment wet fraction this year; keep running max
            sums = np.bincount(idx_of_px, weights=wet.astype("float64"), minlength=len(uniq))
            cnts = np.bincount(idx_of_px, minlength=len(uniq))
            this_year = (sums / np.maximum(cnts, 1)).astype("float32")
            per_frag_early_max = np.maximum(per_frag_early_max, this_year)

        del stack, green, nir, nd
        progress_cb(f"  {year}: water fraction {year_frac[year]*100:.2f}%")

    early_mean = float(np.mean([year_frac.get(y, 0.0) for y in EARLY_YEARS]))
    late_mean = float(np.mean([year_frac.get(y, 0.0) for y in LATE_YEARS]))

    px_per_frag = np.bincount(idx_of_px, minlength=len(uniq))
    ha_per_frag = px_per_frag * config.PIXEL_HA
    wet_frags = per_frag_early_max >= WET_FRAC
    wet_ha = round(float(ha_per_frag[wet_frags].sum()), 2)

    print("\n=== FRAGMENT POPULATION RESULT ===")
    print(f"Total fragment area tested: {frag_ha} ha ({len(uniq)} fragments)")
    print(f"Mean water fraction, early decade (1995-2004): {early_mean*100:.2f}%")
    print(f"Mean water fraction, recent years (2022-2026):  {late_mean*100:.2f}%")
    print(f"Fragments reaching >={int(WET_FRAC*100)}% water in ANY early year: "
          f"{int(wet_frags.sum())} of {len(uniq)}  ->  {wet_ha} ha")
    print(f"Remaining (never meaningfully water): {round(frag_ha - wet_ha, 2)} ha")

    out = OUT_DIR / "ndwi_fragments.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow(["year", "water_fraction_pct"])
        for y in config.ALL_YEARS:
            wtr.writerow([y, round(year_frac.get(y, 0.0) * 100, 3)])
        wtr.writerow([])
        wtr.writerow(["total_fragment_ha", frag_ha])
        wtr.writerow(["early_mean_pct", round(early_mean * 100, 3)])
        wtr.writerow(["late_mean_pct", round(late_mean * 100, 3)])
        wtr.writerow([f"fragments_wet_ge_{int(WET_FRAC*100)}pct_any_early_year", int(wet_frags.sum())])
        wtr.writerow(["wet_fragment_ha", wet_ha])
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
