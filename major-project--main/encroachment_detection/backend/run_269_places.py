"""
Locates the 269 ha still-unconfirmed encroachment on the ground, so it can be
checked against news / government portals rather than only against rasters.

Rationale for trying at all, given the 32-year NDWI test came back negative:
NDWI is computed on 30 m Landsat pixels, so a watercourse NARROWER than a
pixel gets diluted below the water threshold and is effectively invisible to
it. Bangalore's encroachment record is dominated by *rajakaluves* -- narrow
channelized storm-water drains -- which is precisely the failure mode. A
negative NDWI result therefore does not rule out a narrow drain, only open
water. Government drain inventories can see what NDWI cannot.

Emits the largest clusters with lat/lon + a Google satellite link so each can
be checked individually. Any evidence found must be matched to THESE
coordinates -- the earlier Hennagara Lake lesson was that locality-level news
("lake X was encroached") proved nothing when the cluster sat 359 m away.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from rasterio.transform import from_bounds  # noqa: E402
from scipy.ndimage import center_of_mass, label  # noqa: E402
from src.change_detection import (_align_shape, _load_pred,  # noqa: E402
                                   forest_confidence_mask,
                                   forest_misclassified_mask,
                                   river_confidence_mask)
from src.preprocessing import rasterize_lulc_override  # noqa: E402

OUT = config.DATA_DIR / "traversal_review" / "unconfirmed_269_places.csv"


def main():
    b = _load_pred(config.YEAR_START)
    c = _load_pred(config.YEAR_END)
    if c.shape != b.shape:
        c = _align_shape(c, b.shape)
    shape = b.shape
    h, w = shape
    now_urban = c == config.URBAN_CLASS

    rc = river_confidence_mask(config.YEAR_START, shape)
    if rc.shape != shape:
        rc = _align_shape(rc.astype("uint8"), shape).astype(bool)
    fc = forest_confidence_mask(config.YEAR_START, shape)
    if fc.shape != shape:
        fc = _align_shape(fc.astype("uint8"), shape).astype(bool)
    mis = forest_misclassified_mask(shape)

    river_unc = (b == 1) & now_urban & ~rc
    forest_unc = (b == 2) & now_urban & ~fc & ~mis
    unconf = river_unc | forest_unc
    print(f"River unconfirmed : {round(float(river_unc.sum())*config.PIXEL_HA,2)} ha")
    print(f"Forest unconfirmed: {round(float(forest_unc.sum())*config.PIXEL_HA,2)} ha")
    print(f"TOTAL             : {round(float(unconf.sum())*config.PIXEL_HA,2)} ha")

    govt = np.zeros((h, w), dtype="uint8")
    govt, _ = rasterize_lulc_override(
        govt, from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h), "EPSG:4326", config.YEAR_END)

    labeled, n = label(unconf)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    print(f"\n{n} distinct clusters; {int((sizes >= 100).sum())} are >=1 ha")

    min_lon, min_lat, max_lon, max_lat = config.STUDY_AREA_BBOX
    GOVT = {0: "NoCoverage", 1: "Water", 2: "Forest", 3: "Agricultural",
            4: "Wetland", 5: "Urban/Built-up"}
    rows = []
    for rid in np.where(sizes >= 100)[0]:      # >= 1 ha
        m = labeled == rid
        cy, cx = center_of_mass(m)
        lat = max_lat - (cy / h) * (max_lat - min_lat)
        lon = min_lon + (cx / w) * (max_lon - min_lon)
        gv = np.bincount(govt[m], minlength=6)
        # elongation: a narrow drain/stream is long and thin, a misclassified
        # field is blocky. Highly elongated clusters are the ones where the
        # "narrow watercourse invisible to NDWI" theory is actually plausible.
        ys_, xs_ = np.where(m)
        bh = ys_.max() - ys_.min() + 1
        bw = xs_.max() - xs_.min() + 1
        fill = m.sum() / (bh * bw)
        rows.append({
            "ha": round(float(sizes[rid]) * config.PIXEL_HA, 2),
            "class": "River" if river_unc[m].sum() >= forest_unc[m].sum() else "Forest",
            "lat": round(float(lat), 5), "lon": round(float(lon), 5),
            "govt_says_now": GOVT[int(np.argmax(gv))],
            "elongation": round(max(bh, bw) / max(1, min(bh, bw)), 1),
            "fill_ratio": round(float(fill), 2),
            "satellite": f"https://www.google.com/maps/@{lat:.5f},{lon:.5f},18z/data=!3m1!1e3",
        })
    rows.sort(key=lambda r: -r["ha"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    print(f"\nTop 20 clusters (elongation >2.5 = plausibly a narrow drain/stream):")
    print(f"{'ha':>7} {'class':<7} {'govt now':<15} {'elong':>6} {'fill':>5}  coords")
    for r in rows[:20]:
        print(f"{r['ha']:>7.2f} {r['class']:<7} {r['govt_says_now']:<15} "
              f"{r['elongation']:>6.1f} {r['fill_ratio']:>5.2f}  {r['lat']},{r['lon']}")
    elong = [r for r in rows if r["elongation"] > 2.5]
    print(f"\nElongated (drain-like) clusters: {len(elong)}, "
          f"{round(sum(r['ha'] for r in elong),2)} ha")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
