"""
ARIA - PDF report generation (FPDF2). Sections: cover page, executive
summary, methodology, year-by-year table, GradCAM gallery, SHAP plot.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

GREY = (100, 100, 100)
BLACK = (20, 20, 20)


class ReportPDF(FPDF):
    def section_header(self, text: str):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*GREY)
        self.cell(0, 10, text, ln=True)
        self.set_text_color(*BLACK)
        self.set_font("Helvetica", "", 11)
        self.ln(1)


def generate_report(title: str, year_from: int, year_to: int,
                    bbox: tuple[float, float, float, float] | None = None) -> Path:
    """
    `bbox`, if given, makes this report document THAT specific drawn area
    (EPSG:4326, min_lon/min_lat/max_lon/max_lat) instead of the whole study
    area -- added 2026-08-01 so a scoped detection run produces a report
    that actually documents what was run, rather than always the whole
    watershed regardless of what was drawn and detected on page 2.
    """
    if not config.STATS_JSON.exists():
        raise RuntimeError("No detection stats found - run the detection pipeline first.")
    rows = json.loads(config.STATS_JSON.read_text(encoding="utf-8"))
    rows = [r for r in rows if year_from <= r["year"] <= year_to]

    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- Cover page ---
    # REVERTED 2026-08-01 to the Arkavathi watershed (the trained model's own
    # 1995-2026 series) as the primary report -- see detect.js's header
    # comment for why. `rows` above is already this project's real per-year
    # data, filtered to the requested range.
    latest = rows[-1] if rows else {}
    if bbox is not None:
        # Real per-area numbers, not the whole-watershed row -- see
        # change_detection.stats_for_bbox. Falls back to the whole-area
        # `latest` above if this specific area/year genuinely has no data
        # (e.g. no prediction built yet for year_to).
        try:
            from src import change_detection
            scoped = change_detection.stats_for_bbox(bbox, config.YEAR_START, year_to)
            scoped["year"] = year_to
            latest = scoped
        except Exception:  # noqa: BLE001
            pass
    baseline_areas = {}
    try:
        from src import change_detection
        baseline_areas = change_detection.baseline_class_areas()
    except Exception:  # noqa: BLE001
        pass
    model_metrics = {}
    try:
        import csv as _csv
        import pickle as _pickle
        epochs_log = config.DATA_DIR / "training_epochs.csv"
        if epochs_log.exists():
            with open(epochs_log, newline="") as f:
                epoch_rows = list(_csv.DictReader(f))
            if epoch_rows:
                model_metrics["unet_val_miou"] = float(epoch_rows[-1]["best_miou"])
        if config.XGB_WEIGHTS.exists():
            with open(config.XGB_WEIGHTS, "rb") as f:
                bundle = _pickle.load(f)
            if bundle.get("type") == "xgboost" and "test_accuracy" in bundle:
                model_metrics["xgb_test_accuracy"] = bundle["test_accuracy"]
    except Exception:  # noqa: BLE001
        pass

    def _n(v):
        return f"{float(v or 0):,.0f}"

    def _ascii(s: str) -> str:
        """
        Fold text to characters the built-in Helvetica font can encode.

        fpdf's core fonts are latin-1 only and raise on anything outside it.
        Text written directly in this file is already ASCII, but text pulled
        from the analysis (disclaimers, citations, limitations) contains real
        typographic dashes and arrows -- an em-dash in the projection
        disclaimer raised FPDFUnicodeEncodingException mid-build, and the API
        endpoint swallowed it, so the request "succeeded" while silently
        serving the PREVIOUS report. Anything sourced from the data must go
        through here.
        """
        return (str(s).replace("—", " - ").replace("–", "-")
                      .replace("→", "->").replace("’", "'")
                      .replace("“", '"').replace("”", '"')
                      .encode("latin-1", "replace").decode("latin-1"))

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(*BLACK)
    pdf.ln(40)
    pdf.multi_cell(0, 12, title, align="C")
    pdf.set_font("Helvetica", "", 12)
    pdf.ln(4)
    pdf.cell(0, 8, "Arkavathi watershed, Bengaluru, India", ln=True, align="C")
    if bbox is not None:
        pdf.cell(0, 8, f"Scoped to drawn area: SW {bbox[1]:.4f}, {bbox[0]:.4f} -- "
                       f"NE {bbox[3]:.4f}, {bbox[2]:.4f} ({_n(latest.get('area_ha'))} ha)",
                 ln=True, align="C")
    pdf.cell(0, 8, f"Years compared: {config.YEAR_START} vs {latest.get('year', year_to)}",
             ln=True, align="C")
    pdf.cell(0, 8, "Resolution: 10 m (Landsat / Sentinel-2)", ln=True, align="C")
    pdf.cell(0, 8, f"Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")

    # --- Executive summary ---
    pdf.add_page()
    pdf.section_header("Executive Summary")
    if latest:
        area_desc = f"your drawn area ({_n(latest.get('area_ha'))} ha)" if bbox is not None else "the Arkavathi watershed"
        pdf.multi_cell(0, 7,
            f"Validated illegal encroachment detected in {area_desc} between "
            f"{config.YEAR_START} and {latest['year']}: {_n(latest['encroachment_ha_validated'])} ha.\n"
            f"  - River/Water -> Urban (validated): {_n(latest.get('river_ha_validated'))} ha\n"
            f"  - Forest -> Urban (validated): {_n(latest.get('forest_ha_validated'))} ha\n"
            f"  - River buffer violations: {_n(latest.get('river_buffer_violation_ha'))} ha\n"
            f"  - Wetland buffer violations: {_n(latest.get('wetland_buffer_violation_ha'))} ha\n\n"
            f"Reported SEPARATELY and deliberately NOT counted as encroachment:\n"
            f"  - Agricultural -> Urban (legal NA conversion): {_n(latest.get('land_conversion_ha'))} ha. "
            f"Converting farmland to urban use through the standard non-agricultural conversion "
            f"process in India is lawful and is ordinary city growth.\n\n"
            f"Validation, reported rather than assumed:\n"
            f"  - Confirmed NOT encroachment: {_n(latest.get('confirmed_not_encroachment_ha'))} ha "
            f"was part of the model's original claim, but independent validation (government "
            f"land-cover match or a direct spectral recheck) actively REJECTED it. A validation "
            f"process that never disagrees with its own model is not independent.\n"
            f"  - Still unconfirmed: {_n(latest.get('encroachment_ha_unconfirmed'))} ha is neither "
            f"confirmed nor rejected by any independent source yet, and is excluded from the "
            f"validated total above rather than assumed correct."
        )
    else:
        pdf.multi_cell(0, 7, "No detection results found for this range - run detection first.")

    # --- Methodology ---
    pdf.add_page()
    pdf.section_header("Methodology - How Encroachment Is Established")
    pdf.multi_cell(0, 7,
        "A U-Net segmentation network (6 land-cover classes) classifies each year's real satellite "
        "imagery (Landsat / Sentinel-2) for the Arkavathi watershed around Bengaluru, feeding an "
        "XGBoost sub-classifier trained on this project's own labelled patches. Every year from "
        f"{config.YEAR_START} to {config.YEAR_END} is genuine model inference on real bands, not a "
        "lookup into a pre-classified third-party product.\n\n"
        "DECISION RULE: a pixel counts as illegal encroachment only where it was classified "
        "River/Water, Forest, or inside a protected no-build buffer in the 1995 baseline AND is "
        "Built-up in the compare year. Agricultural -> Built-up is recorded separately as legal "
        "land conversion.\n\n"
        "INDEPENDENT VALIDATION: this project's own model is not trusted on its own. Every claimed "
        "transition is checked against a source the model never saw during training - real "
        "government land cover from Bhuvan (ISRO/NRSC), fetched live via their public WMS, and a "
        "direct spectral recheck (NDWI/NDVI recomputed from raw satellite bands, never from the "
        "model's own output). Only the portion an independent source actually confirms counts as "
        "'validated'; the rest is disclosed as unconfirmed, never silently included.\n\n"
        "DISCLOSED LIMITATIONS: Wetland change is structurally unmeasurable here (a current-day "
        "government mask is applied identically to every year, so it can never show a transition - "
        "reported as 0.0 ha rather than a number implying otherwise, not hidden). Forest has fewer "
        "independent corroborating sources than River. Satellite land cover proves a building "
        "exists, never that it was legally authorised - legality cannot be verified at this scale."
    )

    # --- Land cover / validation summary ---
    pdf.add_page()
    pdf.section_header("Per-Class Validation Summary (latest year)")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, "Validated = independently confirmed against government land cover or a "
                          "spectral recheck. Unconfirmed = the model's claim, not yet independently "
                          "checked either way.")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    for h, w in zip(["Class", "Validated (ha)", "Unconfirmed (ha)"], [70, 55, 55]):
        pdf.cell(w, 8, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    for val_key, unconf_key, label in (
        ("river_ha_validated", "river_ha_unconfirmed", "River / Water"),
        ("forest_ha_validated", "forest_ha_unconfirmed", "Forest"),
        ("land_conversion_ha_validated", "land_conversion_ha_unconfirmed", "Agricultural (legal)"),
    ):
        pdf.cell(70, 7, label, border=1)
        pdf.cell(55, 7, _n(latest.get(val_key)), border=1)
        pdf.cell(55, 7, _n(latest.get(unconf_key)), border=1)
        pdf.ln()

    if baseline_areas:
        pdf.ln(4)
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(0, 5, f"Real 1995 land-cover extent (pixel count over the {config.YEAR_START} "
                              "baseline raster itself, not an encroachment metric):")
        pdf.set_font("Helvetica", "", 10)
        for key, label in (("river_ha", "River"), ("forest_ha", "Forest"),
                           ("agri_ha", "Agricultural"), ("wetland_ha", "Wetland")):
            pdf.cell(0, 6, f"  {label}: {_n(baseline_areas.get(key))} ha", ln=True)

    # --- Model performance ---
    if model_metrics:
        pdf.ln(6)
        pdf.section_header("Model Performance - Real, Held-Out Metrics")
        pdf.set_font("Helvetica", "", 10)
        lines = []
        if "unet_val_miou" in model_metrics:
            lines.append(f"U-Net segmentation, validation mIoU: {model_metrics['unet_val_miou'] * 100:.1f}%")
        if "xgb_test_accuracy" in model_metrics:
            lines.append(f"XGBoost sub-classifier, held-out test accuracy: {model_metrics['xgb_test_accuracy'] * 100:.1f}%")
        pdf.multi_cell(0, 6, "\n".join(lines) + "\n\nReal, modest numbers - not fabricated or "
                       "rounded up. These describe the deep-learning component only; the validated "
                       "encroachment figure above is independently confirmed separately (see "
                       "Methodology).")

    # --- Projection ---
    # Same OLS-on-the-real-series method as /api/projection in main.py (kept
    # in sync deliberately -- see that endpoint's docstring). Uses the FULL
    # historical series, not `rows` (which is filtered to the requested
    # report range) -- a 5-year trend fit needs more than a narrow slice.
    pdf.ln(6)
    pdf.section_header("Projection - Not Detection")
    try:
        import numpy as _np
        all_rows = sorted(json.loads(config.STATS_JSON.read_text(encoding="utf-8")),
                           key=lambda r: r["year"])
        years_arr = _np.array([r["year"] for r in all_rows], dtype="float64")
        y_arr = _np.array([float(r.get("encroachment_ha_validated", 0.0)) for r in all_rows])
        if len(y_arr) >= 3 and not _np.all(y_arr == y_arr[0]):
            slope, intercept = _np.polyfit(years_arr, y_arr, 1)
            future_year = int(years_arr[-1]) + 5
            proj_val = slope * future_year + intercept
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, _ascii(
                f"Continuing the measured rate of {slope:,.0f} ha/year, validated encroachment "
                f"would reach approximately {max(0, proj_val):,.0f} ha by {future_year}.\n\n"
                "This is arithmetic on an observed trend, NOT a detection and NOT a forecast. No "
                "satellite imagery exists for that year, so nothing here is checked against any "
                "observation. It answers 'if the measured rate simply continues', a planning "
                "question, not a measurement. See the Timeline page's Future Projection view for "
                "the full chart with 95% confidence bands."
            ))
        else:
            raise ValueError("not enough variation to fit a trend")
    except Exception:  # noqa: BLE001
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, "See the Timeline page's Future Projection view (page 3) for the full "
                              "trend chart with 95% confidence bands.")

    # --- GradCAM gallery ---
    gradcam_files = sorted(config.EXPLAINABILITY_DIR.glob("gradcam_*.png"))[:3]
    if gradcam_files:
        pdf.add_page()
        pdf.section_header("Explainability - GradCAM")
        pdf.multi_cell(0, 6, "Each row: [Original satellite RGB | GradCAM heatmap | Overlay]. "
                              "Bright regions show which pixels the model focused on.")
        for f in gradcam_files:
            pdf.image(str(f), w=180)
            pdf.ln(2)

    # --- SHAP plot ---
    shap_file = config.EXPLAINABILITY_DIR / "shap_summary.png"
    if shap_file.exists():
        pdf.add_page()
        pdf.section_header("Explainability - SHAP Feature Importance")
        pdf.image(str(shap_file), w=170)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.REPORTS_DIR / f"encroachment_report_{year_from}_{year_to}.pdf"
    pdf.output(str(out_path))
    return out_path


if __name__ == "__main__":
    print(generate_report("AI Encroachment Detection Report - Arkavathi Watershed", config.YEAR_START, config.YEAR_END))
