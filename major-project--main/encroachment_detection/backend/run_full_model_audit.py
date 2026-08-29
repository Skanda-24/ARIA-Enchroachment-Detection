"""
ARIA -- COMPLETE per-class model audit (2026-07-30).

Applies to Forest, Agricultural and the river-buffer figure the same rigour
already applied to River. Four real checks, all computed from raw acquired
satellite reflectance and/or real government rasters -- never from the model's
own output as evidence for itself:

1. RIVER BUFFER RECOMPUTE.
   change_detection._river_buffer_violation_ha draws the 30m no-build buffer
   around `baseline == 1`, i.e. the MODEL's 1995 River footprint. The 32-year
   NDWI audit proved that footprint contains ~922 ha of river that never
   existed, so the buffer is drawn partly around phantom watercourses. This
   recomputes it around the INDEPENDENTLY CONFIRMED river footprint only
   (baseline == 1 AND river_confidence), giving an honest figure.

2. TRANSITION-PIXEL GOVERNMENT DIAGNOSTIC (per class).
   The diagnostic that started this whole investigation: for River, 4.1% of
   all River pixels were govt-classified built-up today, but 60.2% of the
   specific River->Urban *transition* pixels were -- proving the error was
   concentrated exactly where it mattered. Same test now run for Forest and
   Agricultural, since a healthy class-level match rate can hide a badly
   wrong transition subset.

3. 32-YEAR SPECTRAL TRAJECTORY (per class), the direct analogue of the NDWI
   audit that resolved the 923 ha:
     Forest -- real forest has a PERSISTENT canopy, so NDVI should exceed
       config.NDVI_FOREST_THRESHOLD in most of the early decade, not just
       one lucky year. Reported as "in how many of 1995-2004 did this pixel
       actually look like forest".
     Agricultural -- crops legitimately fluctuate seasonally, so persistence
       is the wrong test; reported as whether the pixel was ever genuinely
       in the agricultural NDVI band during the early decade.

4. CURRENT GOVERNMENT CROSS-TAB (per class), so every hectare claimed is
   accounted against what the government's own current survey says is there.

Output: data/traversal_review/full_model_audit.csv + printed report.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred, river_confidence_mask  # noqa: E402
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402
from src.spectral import ndvi, ndwi  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review"
EARLY_YEARS = list(range(1995, 2005))
CLASS_NAME = {0: "NoGovtCoverage", 1: "Water", 2: "Forest", 3: "Agricultural",
              4: "Wetland", 5: "Urban/Built-up"}
FOREST_PERSIST_FRAC = 0.7   # >=7 of the 10 early years must look like forest


def main(progress_cb=print):
    report: list[dict] = []

    baseline = _load_pred(config.YEAR_START)
    current = _load_pred(config.YEAR_END)
    if current.shape != baseline.shape:
        current = _align_shape(current, baseline.shape)
    gh, gw = baseline.shape

    progress_cb("Computing river confidence mask...")
    rc = river_confidence_mask(config.YEAR_START, baseline.shape)
    if rc.shape != baseline.shape:
        rc = _align_shape(rc.astype("uint8"), baseline.shape).astype(bool)

    transform = from_bounds(*config.STUDY_AREA_BBOX, width=gw, height=gh)
    govt = np.zeros((gh, gw), dtype="uint8")
    govt, _ = rasterize_lulc_override(govt, transform, "EPSG:4326", config.YEAR_END)
    govt_urban = govt == config.URBAN_CLASS
    govt_known = govt != 0

    now_urban = current == config.URBAN_CLASS

    # ---------------------------------------------------------------- 1. buffer
    progress_cb("\n[1] Recomputing river buffer violations on the CONFIRMED footprint...")
    buffer_px = config.RIVER_BUFFER_M / config.COMMON_PIXEL_SIZE_M
    was_not_urban = baseline != config.URBAN_CLASS

    def buffer_ha(water_mask: np.ndarray) -> float:
        if not water_mask.any():
            return 0.0
        d = distance_transform_edt(~water_mask)
        in_buf = (d > 0) & (d <= buffer_px)
        return round(float((in_buf & now_urban & was_not_urban).sum()) * config.PIXEL_HA, 2)

    model_footprint = baseline == 1
    confirmed_footprint = model_footprint & rc
    buf_model = buffer_ha(model_footprint)
    buf_confirmed = buffer_ha(confirmed_footprint)
    print(f"  buffer around MODEL river footprint      : {buf_model} ha  (current headline)")
    print(f"  buffer around CONFIRMED river footprint  : {buf_confirmed} ha  (honest)")
    print(f"  overstatement                            : {round(buf_model - buf_confirmed, 2)} ha")
    report.append({"metric": "river_buffer_violation_model_footprint", "value_ha": buf_model, "note": "current headline, drawn around unverified model river"})
    report.append({"metric": "river_buffer_violation_confirmed_footprint", "value_ha": buf_confirmed, "note": "drawn around independently confirmed river only"})

    # -------------------------------------------- 2. transition-pixel diagnostic
    progress_cb("\n[2] Transition-pixel government diagnostic per class...")
    print(f"  {'class':<14} {'all-class px govt-urban':>24} {'TRANSITION px govt-urban':>26}")
    for cls in (1, 2, 3):
        was_cls = baseline == cls
        trans = was_cls & now_urban
        base_sel = was_cls & govt_known
        tr_sel = trans & govt_known
        base_pct = round(float(govt_urban[base_sel].mean()) * 100, 1) if base_sel.any() else float("nan")
        tr_pct = round(float(govt_urban[tr_sel].mean()) * 100, 1) if tr_sel.any() else float("nan")
        print(f"  {CLASS_NAME[cls]:<14} {base_pct:>23.1f}% {tr_pct:>25.1f}%")
        report.append({"metric": f"govt_urban_pct_all_{CLASS_NAME[cls]}_pixels", "value_ha": base_pct, "note": "% of this class govt-classified built-up today"})
        report.append({"metric": f"govt_urban_pct_transition_{CLASS_NAME[cls]}_pixels", "value_ha": tr_pct, "note": "% of the class->Urban transition subset govt-classified built-up today"})

    # ------------------------------------------- 3. 32-year spectral trajectory
    progress_cb("\n[3] 32-year spectral trajectory for Forest and Agricultural...")
    forest_trans = (baseline == 2) & now_urban
    agri_trans = (baseline == 3) & now_urban
    f_ys, f_xs = np.where(forest_trans)
    a_ys, a_xs = np.where(agri_trans)
    print(f"  Forest->Urban pixels: {len(f_ys)} ({round(len(f_ys)*config.PIXEL_HA,2)} ha)")
    print(f"  Agri->Urban pixels  : {len(a_ys)} ({round(len(a_ys)*config.PIXEL_HA,2)} ha)")

    f_forest_years = np.zeros(len(f_ys), dtype="uint8")
    a_ever_agri = np.zeros(len(a_ys), dtype=bool)
    n_early = 0

    for year in config.ALL_YEARS:
        try:
            stack, _ = load_year_stack(year)
        except Exception as e:  # noqa: BLE001
            progress_cb(f"  {year}: load failed ({e})")
            continue
        if year not in EARLY_YEARS:
            del stack
            continue
        red, green, nir = stack[0], stack[1], stack[2]
        nd_v = ndvi(nir, red)
        yh, yw = nd_v.shape

        fy = np.clip((f_ys * (yh / gh)).astype(int), 0, yh - 1)
        fx = np.clip((f_xs * (yw / gw)).astype(int), 0, yw - 1)
        f_vals = np.nan_to_num(nd_v[fy, fx], nan=-1.0)
        f_forest_years += (f_vals > config.NDVI_FOREST_THRESHOLD).astype("uint8")

        ay = np.clip((a_ys * (yh / gh)).astype(int), 0, yh - 1)
        ax = np.clip((a_xs * (yw / gw)).astype(int), 0, yw - 1)
        a_vals = np.nan_to_num(nd_v[ay, ax], nan=-1.0)
        a_ever_agri |= (a_vals >= config.NDVI_AGRI_MIN) & (a_vals < config.NDVI_AGRI_MAX)

        n_early += 1
        del stack, red, green, nir, nd_v
        progress_cb(f"  {year} done")

    need = max(1, int(round(FOREST_PERSIST_FRAC * n_early)))
    f_persistent = f_forest_years >= need
    f_never = f_forest_years == 0
    print(f"\n  FOREST (of {round(len(f_ys)*config.PIXEL_HA,2)} ha claimed):")
    print(f"    looked like forest in >={need}/{n_early} early years (persistent canopy): "
          f"{round(int(f_persistent.sum())*config.PIXEL_HA,2)} ha "
          f"({f_persistent.mean()*100:.1f}%)  <- genuinely verified")
    print(f"    NEVER looked like forest in any early year: "
          f"{round(int(f_never.sum())*config.PIXEL_HA,2)} ha ({f_never.mean()*100:.1f}%)  <- model error")
    report.append({"metric": "forest_encroachment_claimed", "value_ha": round(len(f_ys)*config.PIXEL_HA, 2), "note": "raw model claim"})
    report.append({"metric": "forest_spectrally_verified_persistent", "value_ha": round(int(f_persistent.sum())*config.PIXEL_HA, 2), "note": f"NDVI>{config.NDVI_FOREST_THRESHOLD} in >={need}/{n_early} early years"})
    report.append({"metric": "forest_never_looked_like_forest", "value_ha": round(int(f_never.sum())*config.PIXEL_HA, 2), "note": "model error"})

    print(f"\n  AGRICULTURAL (of {round(len(a_ys)*config.PIXEL_HA,2)} ha claimed, reported as LEGAL conversion):")
    print(f"    was genuinely in the agricultural NDVI band in some early year: "
          f"{round(int(a_ever_agri.sum())*config.PIXEL_HA,2)} ha ({a_ever_agri.mean()*100:.1f}%)")
    print(f"    never was: {round(int((~a_ever_agri).sum())*config.PIXEL_HA,2)} ha "
          f"({(~a_ever_agri).mean()*100:.1f}%)")
    report.append({"metric": "agri_conversion_claimed", "value_ha": round(len(a_ys)*config.PIXEL_HA, 2), "note": "raw model claim (legal conversion, not encroachment)"})
    report.append({"metric": "agri_spectrally_verified", "value_ha": round(int(a_ever_agri.sum())*config.PIXEL_HA, 2), "note": f"NDVI in [{config.NDVI_AGRI_MIN},{config.NDVI_AGRI_MAX}) in some early year"})

    # ------------------------------------------------- 4. government cross-tab
    progress_cb("\n[4] Current government cross-tab per class...")
    for cls, ys_, xs_ in ((2, f_ys, f_xs), (3, a_ys, a_xs)):
        g = govt[ys_, xs_]
        print(f"\n  {CLASS_NAME[cls]}->Urban, by CURRENT govt class:")
        for c in sorted(CLASS_NAME):
            n = int((g == c).sum())
            if n:
                print(f"    {CLASS_NAME[c]:<16} {round(n*config.PIXEL_HA,2):>10.2f} ha")
                report.append({"metric": f"{CLASS_NAME[cls]}_transition_govt_{CLASS_NAME[c]}", "value_ha": round(n*config.PIXEL_HA, 2), "note": "current govt classification of claimed pixels"})

    out = OUT_DIR / "full_model_audit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=["metric", "value_ha", "note"])
        wtr.writeheader()
        wtr.writerows(report)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
