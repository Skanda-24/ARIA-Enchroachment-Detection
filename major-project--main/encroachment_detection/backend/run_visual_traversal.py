"""
ARIA -- generates a MANUAL-REVIEW platter for the unconfirmed River->Urban
hectares that could not be resolved programmatically (2026-07-30).

For every >=1ha cluster whose CURRENT government LULC class is Agricultural
or Urban/Built-up (i.e. the "needs legality/history check" bucket), this
renders one contact sheet per cluster containing all 32 real satellite years
(1995-2026) side by side, with the exact disputed pixels outlined in yellow.

Rendering is a standard false-colour infrared composite (NIR->R, Red->G,
Green->B) because the acquired bands are Red/Green/NIR/SWIR -- there is no
blue band, so a true-colour photo is not possible from this data. In false
colour:
    water            -> very dark / black
    vegetation/crops -> bright red / pink
    built-up, roads  -> cyan / grey / white
    bare soil        -> pale tan

Nothing here is a model prediction: the imagery is the raw acquired
satellite reflectance, and the yellow outline comes from the pixel
geometry only. The purpose is to let a human read the year-by-year
progression directly.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from rasterio.transform import from_bounds
from scipy.ndimage import binary_dilation, center_of_mass, find_objects, label

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred, river_confidence_mask  # noqa: E402
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review" if hasattr(config, "DATA_DIR") else Path(__file__).resolve().parent.parent / "data" / "traversal_review"

FRAME_PX = 150          # display size of each year tile
GRID_COLS = 8           # 8 x 4 = 32 years
LABEL_H = 16
MIN_CROP_PX = 60        # never crop tighter than this (keeps context around small clusters)
MAX_CROP_PX = 260
MARGIN_FRAC = 0.6       # expand cluster bbox by this fraction for context


def build_cluster_list(progress_cb=print):
    """Recomputes the exact unconfirmed bucket and returns the >=1ha
    Agricultural/Urban clusters needing manual review."""
    baseline = _load_pred(config.YEAR_START)
    current = _load_pred(config.YEAR_END)
    if current.shape != baseline.shape:
        current = _align_shape(current, baseline.shape)

    progress_cb("Computing 1995 river-confidence mask (8 real sources)...")
    rc = river_confidence_mask(config.YEAR_START, baseline.shape)
    if rc.shape != baseline.shape:
        rc = _align_shape(rc.astype("uint8"), baseline.shape).astype(bool)

    unconfirmed = (baseline == 1) & (current == config.URBAN_CLASS) & ~rc

    h, w = baseline.shape
    transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
    govt = np.zeros((h, w), dtype="uint8")
    govt, _ = rasterize_lulc_override(govt, transform, "EPSG:4326", config.YEAR_END)

    progress_cb("Labelling connected regions...")
    labeled, _ = label(unconfirmed)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    min_px = int(1.0 / config.PIXEL_HA)
    slices = find_objects(labeled)

    min_lon, min_lat, max_lon, max_lat = config.STUDY_AREA_BBOX
    clusters = []
    for rid in np.where(sizes >= min_px)[0]:
        region = labeled == rid
        counts = np.bincount(govt[region], minlength=6)
        dominant = int(np.argmax(counts))
        if dominant not in (3, 5):      # only Agricultural / Urban need review
            continue

        sl = slices[rid - 1]
        r0b, r1b = sl[0].start, sl[0].stop
        c0b, c1b = sl[1].start, sl[1].stop
        bh, bw = r1b - r0b, c1b - c0b
        side = max(bh, bw)
        side = int(min(MAX_CROP_PX, max(MIN_CROP_PX, side * (1 + MARGIN_FRAC))))
        cy, cx = (r0b + r1b) // 2, (c0b + c1b) // 2
        r0 = max(0, cy - side // 2); r1 = min(h, r0 + side)
        c0 = max(0, cx - side // 2); c1 = min(w, c0 + side)
        r0 = max(0, r1 - side); c0 = max(0, c1 - side)

        ccy, ccx = center_of_mass(region)
        lat = max_lat - (ccy / h) * (max_lat - min_lat)
        lon = min_lon + (ccx / w) * (max_lon - min_lon)

        local = region[r0:r1, c0:c1]
        outline = binary_dilation(local, iterations=1) & ~local

        clusters.append({
            "ha": round(float(sizes[rid]) * config.PIXEL_HA, 2),
            "cls": "Agri" if dominant == 3 else "Urban",
            "lat": round(float(lat), 5), "lon": round(float(lon), 5),
            "box": (r0, r1, c0, c1),
            "outline": outline,
            "grid_shape": (h, w),
        })

    clusters.sort(key=lambda c: -c["ha"])
    return clusters


def _stretch(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(a, nan=0.0)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    if hi <= lo:
        return np.zeros(a.shape, dtype="uint8")
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype("uint8")


def main(progress_cb=print):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clusters = build_cluster_list(progress_cb)
    total_ha = round(sum(c["ha"] for c in clusters), 2)
    progress_cb(f"{len(clusters)} clusters to review, {total_ha} ha total")

    years = config.ALL_YEARS
    # frames[cluster_idx][year] = uint8 HxWx3 native-resolution crop
    frames: list[dict[int, np.ndarray]] = [{} for _ in clusters]

    for yi, year in enumerate(years):
        try:
            stack, _ = load_year_stack(year)
        except Exception as e:  # noqa: BLE001
            progress_cb(f"  {year}: load failed ({e}) -- frame will be blank")
            continue
        red, green, nir = stack[0], stack[1], stack[2]
        yh, yw = red.shape

        for ci, cl in enumerate(clusters):
            gh, gw = cl["grid_shape"]
            r0, r1, c0, c1 = cl["box"]
            # scale crop box onto THIS year's native grid (Landsat vs Sentinel differ)
            sr, sc = yh / gh, yw / gw
            yr0, yr1 = int(r0 * sr), max(int(r1 * sr), int(r0 * sr) + 2)
            yc0, yc1 = int(c0 * sc), max(int(c1 * sc), int(c0 * sc) + 2)
            yr1, yc1 = min(yh, yr1), min(yw, yc1)

            rgb = np.stack([
                _stretch(nir[yr0:yr1, yc0:yc1]),
                _stretch(red[yr0:yr1, yc0:yc1]),
                _stretch(green[yr0:yr1, yc0:yc1]),
            ], axis=-1)
            frames[ci][year] = rgb

        del stack, red, green, nir
        progress_cb(f"  {year} rendered ({yi + 1}/{len(years)})")

    progress_cb("Assembling contact sheets...")
    rows_meta = []
    grid_rows = (len(years) + GRID_COLS - 1) // GRID_COLS
    sheet_w = GRID_COLS * FRAME_PX
    sheet_h = grid_rows * (FRAME_PX + LABEL_H)

    for ci, cl in enumerate(clusters):
        sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 14, 16))
        draw = ImageDraw.Draw(sheet)
        outline = cl["outline"]

        for yi, year in enumerate(years):
            gx, gy = yi % GRID_COLS, yi // GRID_COLS
            px, py = gx * FRAME_PX, gy * (FRAME_PX + LABEL_H)
            rgb = frames[ci].get(year)
            if rgb is None or rgb.size == 0:
                draw.rectangle([px, py + LABEL_H, px + FRAME_PX, py + FRAME_PX + LABEL_H],
                               fill=(40, 40, 44))
            else:
                img = Image.fromarray(rgb, "RGB")
                # paint the disputed-pixel outline (resized to this crop) in yellow
                om = np.array(Image.fromarray(outline.astype("uint8") * 255).resize(
                    (img.width, img.height), Image.NEAREST)) > 127
                arr = np.array(img)
                arr[om] = (255, 230, 0)
                img = Image.fromarray(arr, "RGB").resize((FRAME_PX, FRAME_PX), Image.NEAREST)
                sheet.paste(img, (px, py + LABEL_H))
            draw.text((px + 4, py + 3), str(year), fill=(235, 235, 235))

        fname = f"cluster_{ci + 1:03d}_{cl['ha']}ha_{cl['cls']}_{cl['lat']}_{cl['lon']}.png"
        sheet.save(OUT_DIR / fname)
        rows_meta.append({
            "file": fname, "rank": ci + 1, "ha": cl["ha"], "govt_class_2026": cl["cls"],
            "lat": cl["lat"], "lon": cl["lon"],
            "google_maps": f"https://www.google.com/maps/@{cl['lat']},{cl['lon']},17z/data=!3m1!1e3",
            "verdict": "", "notes": "",
        })
        if (ci + 1) % 25 == 0:
            progress_cb(f"  {ci + 1}/{len(clusters)} sheets written")

    with open(OUT_DIR / "clusters.csv", "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows_meta[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows_meta)

    _write_gallery(rows_meta, total_ha)
    progress_cb(f"DONE -- {len(clusters)} sheets, {total_ha} ha, in {OUT_DIR}")


def _write_gallery(rows_meta, total_ha):
    cards = "\n".join(
        f"""<div class="card" id="c{r['rank']}">
  <div class="hd"><b>#{r['rank']}</b> &middot; {r['ha']} ha &middot;
    <span class="cls {r['govt_class_2026'].lower()}">{r['govt_class_2026']} today</span>
    <a href="{r['google_maps']}" target="_blank">satellite &#8599;</a>
    <span class="ll">{r['lat']}, {r['lon']}</span></div>
  <img loading="lazy" src="{r['file']}" alt="cluster {r['rank']}">
</div>"""
        for r in rows_meta
    )
    html = f"""<!doctype html><meta charset="utf-8">
<title>ARIA — manual traversal review ({len(rows_meta)} clusters, {total_ha} ha)</title>
<style>
 body{{background:#0e0e10;color:#e8e8ea;font:14px/1.5 system-ui,sans-serif;margin:0;padding:24px}}
 h1{{font-size:19px;margin:0 0 6px}} .sub{{color:#9a9aa2;margin-bottom:18px;max-width:900px}}
 .legend{{background:#17171b;border:1px solid #2a2a31;border-radius:8px;padding:12px 14px;margin-bottom:22px;max-width:900px}}
 .legend b{{color:#fff}} .sw{{display:inline-block;width:11px;height:11px;border-radius:2px;margin:0 5px 0 12px;vertical-align:middle}}
 .card{{background:#17171b;border:1px solid #2a2a31;border-radius:8px;padding:12px;margin-bottom:20px}}
 .hd{{margin-bottom:8px;color:#c7c7cf}} .hd a{{color:#6fa8ff;margin-left:12px}}
 .ll{{color:#7a7a84;margin-left:12px;font-size:12px}}
 .cls{{padding:1px 7px;border-radius:10px;font-size:12px}}
 .cls.urban{{background:#2b3a52;color:#9dc0ff}} .cls.agri{{background:#33402b;color:#b6d98d}}
 img{{width:100%;max-width:1200px;border-radius:5px;display:block;image-rendering:pixelated}}
</style>
<h1>ARIA — manual year-by-year traversal review</h1>
<div class="sub">{len(rows_meta)} clusters &middot; {total_ha} ha. Each sheet shows all 32 real satellite
years (1995&ndash;2026). The <b style="color:#ffe600">yellow outline</b> marks the exact disputed pixels.
Imagery is raw acquired satellite reflectance &mdash; not model output.</div>
<div class="legend"><b>False-colour infrared key</b> (no blue band exists in this data, so true colour is not possible):
<span class="sw" style="background:#111"></span>water = very dark/black
<span class="sw" style="background:#e0506a"></span>vegetation/crops = red/pink
<span class="sw" style="background:#9fd0d8"></span>built-up/roads = cyan/grey
<span class="sw" style="background:#d8c9a0"></span>bare soil = pale tan
<br><br><b>What to look for:</b> a persistently dark (water) area that turns cyan/grey (built) and
<i>stays</i> that way &mdash; not seasonal flicker between wet and dry years.</div>
{cards}
"""
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
