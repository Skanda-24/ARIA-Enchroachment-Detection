"""
Visual 32-year traversal of the 269 ha still-unconfirmed clusters.

The NDWI trajectory already said 99.60% of the River portion was never water,
but NDWI is a NUMBER -- it cannot recognise WHAT a thing is. That distinction
mattered before: in the 923 ha investigation the contact sheets revealed
cluster #2 was plainly the NH48 highway, something no index could have told
us. So this renders the actual imagery for every >=1 ha cluster here, at every
year, and lets a human (or me) look at it directly.

Only 37 clusters qualify, so this is cheap -- unlike the 233-sheet run.
Reads the cluster list produced by run_269_places.py.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402

PLACES = config.DATA_DIR / "traversal_review" / "unconfirmed_269_places.csv"
OUT_DIR = config.DATA_DIR / "traversal_review" / "unconfirmed_269"
FRAME = 130
COLS = 8
LABEL_H = 14
HALF_WIN = 45          # ~900 m across at 10 m/px -- enough context to identify a feature


def stretch(a):
    a = np.nan_to_num(a, nan=0.0)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    if hi <= lo:
        return np.zeros(a.shape, dtype="uint8")
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype("uint8")


def main(limit: int = 12):
    rows = list(csv.DictReader(open(PLACES, encoding="utf-8")))[:limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    min_lon, min_lat, max_lon, max_lat = config.STUDY_AREA_BBOX
    years = config.ALL_YEARS

    # collect crops per cluster, one year-load at a time (memory-safe)
    crops: list[dict] = [{} for _ in rows]
    for yi, yr in enumerate(years):
        try:
            stack, _ = load_year_stack(yr)
        except Exception as e:  # noqa: BLE001
            print(f"  {yr}: unavailable ({e})")
            continue
        red, green, nir = stack[0], stack[1], stack[2]
        yh, yw = red.shape
        for ci, r in enumerate(rows):
            lat, lon = float(r["lat"]), float(r["lon"])
            row_i = int((max_lat - lat) / (max_lat - min_lat) * yh)
            col_i = int((lon - min_lon) / (max_lon - min_lon) * yw)
            r0, r1 = max(0, row_i - HALF_WIN), min(yh, row_i + HALF_WIN)
            c0, c1 = max(0, col_i - HALF_WIN), min(yw, col_i + HALF_WIN)
            if r1 - r0 < 4 or c1 - c0 < 4:
                continue
            crops[ci][yr] = np.stack([stretch(nir[r0:r1, c0:c1]),
                                      stretch(red[r0:r1, c0:c1]),
                                      stretch(green[r0:r1, c0:c1])], axis=-1)
        del stack, red, green, nir
        if yi % 8 == 0:
            print(f"  {yr} rendered ({yi+1}/{len(years)})")

    grid_rows = (len(years) + COLS - 1) // COLS
    for ci, r in enumerate(rows):
        sheet = Image.new("RGB", (COLS * FRAME, grid_rows * (FRAME + LABEL_H)), (14, 14, 16))
        d = ImageDraw.Draw(sheet)
        for yi, yr in enumerate(years):
            gx, gy = yi % COLS, yi // COLS
            px, py = gx * FRAME, gy * (FRAME + LABEL_H)
            arr = crops[ci].get(yr)
            if arr is None or arr.size == 0:
                d.rectangle([px, py + LABEL_H, px + FRAME, py + FRAME + LABEL_H], fill=(40, 40, 44))
            else:
                img = Image.fromarray(arr, "RGB").resize((FRAME, FRAME), Image.NEAREST)
                # crosshair marks the cluster centroid -- the exact spot in question
                dd = ImageDraw.Draw(img)
                m = FRAME // 2
                dd.line([(m - 7, m), (m - 3, m)], fill=(255, 230, 0), width=1)
                dd.line([(m + 3, m), (m + 7, m)], fill=(255, 230, 0), width=1)
                dd.line([(m, m - 7), (m, m - 3)], fill=(255, 230, 0), width=1)
                dd.line([(m, m + 3), (m, m + 7)], fill=(255, 230, 0), width=1)
                sheet.paste(img, (px, py + LABEL_H))
            d.text((px + 3, py + 2), str(yr), fill=(235, 235, 235))
        name = (f"u269_{ci+1:02d}_{r['ha']}ha_{r['class']}_"
                f"govt-{r['govt_says_now'].replace('/','-')}_{r['lat']}_{r['lon']}.png")
        sheet.save(OUT_DIR / name)
        print(f"  {name}")
    print(f"\nSaved {len(rows)} sheets -> {OUT_DIR}")


if __name__ == "__main__":
    main()
