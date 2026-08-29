"""
ARIA -- fast, quantitative replacement for eyeballing 233 contact sheets
(2026-07-30).

The visual review of the unconfirmed River->Urban clusters comes down to one
question per cluster: "was the outlined area genuinely WATER in the early
years, and did it then permanently stop being water?" In the false-colour
sheets that reads as "is it navy/black inside the yellow outline". That is
exactly what NDWI measures, so this computes it directly instead:

For every >=1ha Agricultural/Urban unconfirmed cluster, for all 32 years
(1995-2026), the real NDWI is recomputed from the raw acquired Green/NIR
reflectance bands (NOT from any model output) and averaged over the exact
cluster pixels. Each cluster then gets:

    early_water_frac : max fraction of cluster pixels above the project's
                       existing config.NDWI_WATER_THRESHOLD in any single
                       year of the first decade (1995-2004)
    early_years_wet  : how many of those early years were >=25% wet
    late_water_frac  : mean wet fraction over the final 5 years (2022-2026)

and is ranked by early_water_frac, so the clusters most likely to be REAL
water-to-building encroachment surface at the top for human review, and the
ones that were never water are cleared quantitatively.

Honest caveat, stated because it shapes the expected result: this unconfirmed
bucket was constructed by EXCLUDING pixels that already passed a 1995 NDWI
water check, so most clusters here are pre-selected to look non-watery in
1995. The value of this pass is catching the cases a single-year, fixed-
threshold, 30m-Landsat check genuinely misses -- narrow streams, seasonal
water, turbid water -- by looking at the whole 32-year trajectory instead.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from rasterio.transform import from_bounds
from scipy.ndimage import center_of_mass, label

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred, river_confidence_mask  # noqa: E402
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402
from src.spectral import ndwi  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review"
EARLY_YEARS = list(range(1995, 2005))
LATE_YEARS = list(range(2022, 2027))
WET_PIXEL_FRAC = 0.25   # a year counts as "wet" if >=25% of the cluster is above NDWI threshold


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

    progress_cb("Labelling clusters...")
    labeled, _ = label(unconfirmed)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    min_px = int(1.0 / config.PIXEL_HA)

    min_lon, min_lat, max_lon, max_lat = config.STUDY_AREA_BBOX
    clusters = []
    for rid in np.where(sizes >= min_px)[0]:
        region = labeled == rid
        counts = np.bincount(govt[region], minlength=6)
        dominant = int(np.argmax(counts))
        if dominant not in (3, 5):
            continue
        ys, xs = np.where(region)
        ccy, ccx = center_of_mass(region)
        clusters.append({
            "ha": round(float(sizes[rid]) * config.PIXEL_HA, 2),
            "cls": "Agri" if dominant == 3 else "Urban",
            "lat": round(max_lat - (ccy / gh) * (max_lat - min_lat), 5),
            "lon": round(min_lon + (ccx / gw) * (max_lon - min_lon), 5),
            "ys": ys, "xs": xs,
            "wet": {},   # year -> fraction of pixels above NDWI threshold
        })
    clusters.sort(key=lambda c: -c["ha"])
    progress_cb(f"{len(clusters)} clusters, {round(sum(c['ha'] for c in clusters), 2)} ha")

    for year in config.ALL_YEARS:
        try:
            stack, _ = load_year_stack(year)
        except Exception as e:  # noqa: BLE001
            progress_cb(f"  {year}: load failed ({e})")
            continue
        green, nir = stack[1], stack[2]
        nd = ndwi(green, nir)
        yh, yw = nd.shape
        sr, sc = yh / gh, yw / gw

        for cl in clusters:
            yy = np.clip((cl["ys"] * sr).astype(int), 0, yh - 1)
            xx = np.clip((cl["xs"] * sc).astype(int), 0, yw - 1)
            vals = nd[yy, xx]
            vals = vals[~np.isnan(vals)]
            cl["wet"][year] = float((vals > config.NDWI_WATER_THRESHOLD).mean()) if vals.size else 0.0

        del stack, green, nir, nd
        progress_cb(f"  {year} done")

    rows = []
    for i, cl in enumerate(clusters):
        early = [cl["wet"].get(y, 0.0) for y in EARLY_YEARS]
        late = [cl["wet"].get(y, 0.0) for y in LATE_YEARS]
        early_max = max(early) if early else 0.0
        rows.append({
            "rank_by_ha": i + 1,
            "ha": cl["ha"],
            "govt_class_2026": cl["cls"],
            "lat": cl["lat"], "lon": cl["lon"],
            "early_water_frac": round(early_max, 3),
            "early_years_wet": sum(1 for v in early if v >= WET_PIXEL_FRAC),
            "late_water_frac": round(float(np.mean(late)) if late else 0.0, 3),
            "verdict_hint": "",
            "trajectory": " ".join(f"{cl['wet'].get(y, 0.0):.2f}" for y in config.ALL_YEARS),
        })

    for r in rows:
        if r["early_water_frac"] >= 0.5 and r["late_water_frac"] < 0.2:
            r["verdict_hint"] = "STRONG water->built candidate"
        elif r["early_water_frac"] >= 0.25 and r["late_water_frac"] < 0.2:
            r["verdict_hint"] = "possible - review sheet"
        elif r["early_water_frac"] < 0.10:
            r["verdict_hint"] = "never water - clear as NOT"
        else:
            r["verdict_hint"] = "ambiguous - review sheet"

    rows.sort(key=lambda r: -r["early_water_frac"])
    out = OUT_DIR / "ndwi_trajectory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    print("\n=== SUMMARY (ranked by how water-like the early years were) ===")
    buckets: dict[str, list[float]] = {}
    for r in rows:
        buckets.setdefault(r["verdict_hint"], []).append(r["ha"])
    for k, v in sorted(buckets.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {k}: {len(v)} clusters, {round(sum(v), 2)} ha")

    print("\n=== TOP 25 candidates worth a human look ===")
    print(f"{'ha':>7} {'class':6} {'early':>6} {'wetyr':>5} {'late':>6}  coords")
    for r in rows[:25]:
        print(f"{r['ha']:>7.2f} {r['govt_class_2026']:6} {r['early_water_frac']:>6.2f} "
              f"{r['early_years_wet']:>5} {r['late_water_frac']:>6.2f}  {r['lat']},{r['lon']}")
    print(f"\nFull ranked table -> {out}")


if __name__ == "__main__":
    main()
