"""
ARIA — FastAPI backend. Single entry point: `python main.py` starts uvicorn
on http://127.0.0.1:8000. The Electron frontend talks to this over plain
HTTP + Server-Sent Events (see frontend/renderer/js/api.js).

Endpoint groups (see ARIA_Project_Explanation.txt Section 8 for the full
original spec this mirrors):
  System status      /api/status, /api/image/{year}
  Pipeline control    /api/detect, /api/detect/stream
  Detection results   /api/stats, /api/prediction/{year}, /api/changemap/{year},
                       /api/class_areas_trend, /api/pixel_history
  Map data (GeoJSON)  /api/geojson_overlay/{year}, /api/geojson_lulc/{year},
                       /api/geojson_encroachment/{y1}/{y2}
  Explainability       /api/xai/gradcam/{idx}, /api/xai/shap
  Validation           /api/validation_samples, /api/proof/{y1}/{y2}
  Chatbot              /api/chat, /api/chat/stream
  Reports              /api/report, /api/report/{filename}
  Gesture control       /api/gesture/start, /stop, /stream, /video
"""

from __future__ import annotations

import os

# Must be set before numpy/scipy/sklearn are imported (here or in any module
# this one imports) so that classification.train_classifier's worker
# processes -- spawned from this process on Windows, which re-runs this
# module's top-level code in each child -- don't each try to grab multiple
# MKL/OpenBLAS threads on top of already being one of many parallel worker
# processes. Without this, more workers can oversubscribe the CPU instead of
# actually speeding things up.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import asyncio
import csv
import io
import json
import pickle
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

import config
from src import (
    bhuvan_lulc, change_detection, classification, data_acquisition, explainability,
    generate_validation_samples, historical_lulc, karnataka_statewide, predict,
    preprocessing, report_generator, train, validation,
)
from src.llm_assistant import chat_stream, chat_once
from src.gesture_detector import GestureController

app = FastAPI(title="ARIA — Encroachment Detection API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pipeline state (single global run at a time, matches the original SSE design)
# ---------------------------------------------------------------------------
_pipeline_lock = threading.Lock()
_pipeline_status = {"running": False, "last_error": None, "last_run": None}
_pipeline_queue: "queue.Queue[str]" = queue.Queue()

gesture_controller = GestureController()


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


# Cost model, re-measured 2026-07-31 after two real fixes:
#  1. The river/forest/agri confidence masks AND the river/wetland buffer
#     zones are now disk-cached (change_detection.cached_mask) instead of
#     being recomputed by every run -- they depend only on the fixed 1995
#     baseline, never on which years are being compared.
#  2. The buffer-zone cache was keyed by a hardcoded config.YEAR_START
#     regardless of which year's raster was actually passed in, so a
#     non-1995 "Baseline Year" (stats_for_bbox) silently rebuilt them, or
#     worse, could read a mismatched cache. Fixed to key by the real year.
# Measured with warm caches: full 32-year range 72.7s, 3-year range 9.1s,
# 3-year + drawn area first time 20.2s / repeat 10.1s. All comfortably under
# the 1-2 minute target. Presented as an estimate, never a guarantee.
_SECONDS_PER_YEAR = 2.2
_MASK_BUILD_S = 65.0             # only the very first run ever, coldest cache
_BBOX_FIRST_YEAR_S = 12.0        # extra cost only the first time THIS baseline year is used
_BASE_OVERHEAD_S = 4.0


def _estimate_runtime(n_years: int, retrain: bool, has_bbox: bool = False,
                      year_from: int = None) -> float:
    if retrain:
        return -1.0             # training time is not predictable from here
    masks_cached = (config.OUTPUTS_DIR / "mask_cache").exists()
    year_cached = (year_from is None or year_from == config.YEAR_START
                   or (config.OUTPUTS_DIR / "mask_cache" /
                       f"river_buffer_{year_from}_6681x6681.npz").exists())
    return (_BASE_OVERHEAD_S
            + (0.0 if masks_cached else _MASK_BUILD_S)
            + n_years * _SECONDS_PER_YEAR
            + (0.0 if not has_bbox or year_cached else _BBOX_FIRST_YEAR_S))


def _run_full_pipeline(year_from: int, year_to: int, retrain: bool, bbox=None):
    started = time.time()
    total_steps = {"done": 0}

    def progress(msg: str, phase: str = "pipeline"):
        # Every message now carries elapsed + estimated-remaining so the UI can
        # show a real countdown. Previously a run gave no indication of how
        # long it would take, and a 6-minute wait with a static progress bar is
        # indistinguishable from a hang.
        elapsed = time.time() - started
        _pipeline_queue.put(_sse({
            "phase": phase, "msg": msg, "ts": time.time(),
            "elapsed_s": round(elapsed, 1),
            "eta_s": (round(max(0.0, _pipeline_status.get("eta_total", 0) - elapsed), 1)
                      if _pipeline_status.get("eta_total") else None),
        }))
        total_steps["done"] += 1

    try:
        years = [y for y in config.ALL_YEARS if year_from <= y <= year_to]
        if not years:
            raise ValueError(
                f"No valid years between {year_from} and {year_to} "
                f"(must have year_from <= year_to, both within "
                f"{config.YEAR_START}-{config.YEAR_END})."
            )
        _pipeline_status["eta_total"] = _estimate_runtime(len(years), retrain, bbox is not None, year_from)
        if bbox:
            progress(f"Restricting analysis to the drawn area "
                     f"(SW {bbox[1]:.4f},{bbox[0]:.4f} — NE {bbox[3]:.4f},{bbox[2]:.4f}).", "data")
        else:
            progress("No area drawn — analysing the full study area.", "data")
        est = _pipeline_status["eta_total"]
        if est > 0:
            progress(f"Estimated time: ~{est/60:.1f} min for {len(years)} year(s) "
                     f"(model is cached; tick Force retrain only if you need to rebuild it).", "data")
        else:
            progress("Force retrain is on — this rebuilds the model and will take "
                     "considerably longer than a normal detection run.", "data")
        # NOTE: the empty-years guard above is load-bearing. Every downstream
        # stage does `years = years or config.ALL_YEARS`, and [] is falsy, so
        # passing an empty list would make each of them treat "no years matched
        # this range" as "no years specified, process everything" and kick off
        # an unintended full 32-year re-run (confirmed live: year_from=2014 >
        # year_to=2000 triggered a full re-acquisition). It must stay BEFORE
        # any stage runs.
        progress("Checking datasets...", "data")
        data_acquisition.acquire_all(years=years, progress_cb=lambda m: progress(m, "data"))

        govt_raster = config.LULC_DIR / "govt_lulc_raster.tif"
        if not govt_raster.exists():
            progress("Fetching real government LULC ground truth from Bhuvan (ISRO/NRSC)...", "data")
            try:
                bhuvan_lulc.fetch_aoi_lulc_raster(progress_cb=lambda m: progress(m, "data"))
            except Exception as e:  # noqa: BLE001
                progress(f"Bhuvan LULC fetch failed, continuing with spectral-only labeling: {e}", "data")
        else:
            progress("Government LULC ground truth already cached.", "data")

        # FAST PATH vs FULL REBUILD (2026-07-30).
        # "Run Detection" previously always rebuilt the ENTIRE model pipeline:
        # regenerating training patches, retraining XGBoost and re-rendering
        # GradCAM/SHAP -- none of which is detection. With everything already
        # cached that still cost tens of minutes, which is unusable in a demo
        # (reported live: "the detection is taking too much time").
        #
        # Detection = inference + change detection. Model *building* only
        # needs to happen when the user explicitly asks to retrain, or when
        # the trained weights genuinely don't exist yet.
        full_rebuild = retrain or not config.UNET_WEIGHTS.exists()

        if full_rebuild:
            progress("Generating patches from government LULC ground truth + spectral rules...", "preprocess")
            preprocessing.preprocess_all(years=years, progress_cb=lambda m: progress(m, "preprocess"))
            progress("Training U-Net (this is the slow step — real GPU training, not simulated)...", "train")
            train.train(years=years, progress_cb=lambda m: progress(m, "train"))
        else:
            progress("Trained model found — skipping patch generation and training (cached).", "train")

        progress("Running inference across all requested years...", "predict")
        predict.predict_all(years=years, progress_cb=lambda m: progress(m, "predict"), force=retrain)

        progress("Computing change detection vs 1995 baseline...", "change")
        change_detection.run_change_detection(years=years, progress_cb=lambda m: progress(m, "change"))

        if full_rebuild:
            progress("Training XGBoost encroachment sub-type classifier...", "classify")
            classification.train_classifier(years=years, progress_cb=lambda m: progress(m, "classify"))

            progress("Generating GradCAM + SHAP explainability outputs...", "xai")
            try:
                explainability.generate_gradcam_gallery(progress_cb=lambda m: progress(m, "xai"))
                explainability.generate_shap_summary(progress_cb=lambda m: progress(m, "xai"))
            except RuntimeError as e:
                progress(f"Explainability skipped: {e}", "xai")

            progress("Generating government-dataset validation samples...", "validate")
            generate_validation_samples.generate_validation_samples(
                year=year_to, progress_cb=lambda m: progress(m, "validate")
            )
        else:
            progress("Sub-classifier, explainability and validation samples are cached "
                     "— tick 'Force retrain model' to regenerate them.", "classify")

        # Scope the RESULT to the drawn area. The U-Net is a whole-scene
        # segmentation model, so inference legitimately runs over the full
        # raster; what the drawn box must change is which pixels are counted.
        # stats_for_bbox reuses compare_to_baseline's identical class split and
        # hectare math on purpose -- two definitions of "encroachment" that
        # could drift apart would be far worse than a slower query.
        if bbox:
            progress("Computing encroachment totals inside the drawn area...", "change")
            area_row = change_detection.stats_for_bbox(bbox, year_from, year_to)
            _pipeline_status["last_area_stats"] = area_row
            progress(
                f"Drawn area: {area_row.get('encroachment_ha', 0):,.2f} ha encroachment, "
                f"{area_row.get('land_conversion_ha', 0):,.2f} ha legal conversion.", "done")
        else:
            _pipeline_status["last_area_stats"] = None

        progress(f"Detection complete in {time.time() - started:.0f}s.", "done")
        _pipeline_status["last_run"] = {"year_from": year_from, "year_to": year_to, "ts": time.time()}
    except Exception as e:  # noqa: BLE001
        _pipeline_status["last_error"] = str(e)
        progress(f"ERROR: {e}", "error")
    finally:
        _pipeline_status["running"] = False
        _pipeline_queue.put("event: end\ndata: {}\n\n")


# ---------------------------------------------------------------------------
# System status
# ---------------------------------------------------------------------------
@app.get("/api/status")
def api_status():
    return {
        "api_online": True,
        "model_trained": config.UNET_WEIGHTS.exists(),
        "xgb_trained": config.XGB_WEIGHTS.exists(),
        "data_ready": config.STATS_JSON.exists(),
        "pipeline_running": _pipeline_status["running"],
        "last_error": _pipeline_status["last_error"],
        "gesture_active": gesture_controller.is_running(),
        "gesture_diag": gesture_controller.diagnostics(),
        "llm_model": config.OLLAMA_MODEL,
    }


@app.get("/api/model_metrics")
def api_model_metrics():
    """
    Real, computed model performance numbers only -- no placeholder/rounded
    numbers (this project's standing rule: a fabricated-looking metric is
    worse than an honest, modest real one). Two genuinely distinct sources:
    U-Net's best validation mIoU (from the real per-epoch training log) and
    the XGBoost sub-classifier's held-out test accuracy (from its saved
    bundle, set by classification.train_classifier). Returns whatever subset
    is actually available -- doesn't fabricate a metric that was never
    computed (e.g. no separate "F1"/pixel-accuracy exists for the U-Net,
    so it's simply absent here, not filled in with an invented number).
    """
    metrics = {}

    epochs_log = config.DATA_DIR / "training_epochs.csv"
    if epochs_log.exists():
        with open(epochs_log, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            metrics["unet_val_miou"] = float(rows[-1]["best_miou"])

    if config.XGB_WEIGHTS.exists():
        with open(config.XGB_WEIGHTS, "rb") as f:
            bundle = pickle.load(f)
        if bundle.get("type") == "xgboost" and "test_accuracy" in bundle:
            metrics["xgb_test_accuracy"] = bundle["test_accuracy"]
            if "test_precision_macro" in bundle:
                metrics["xgb_test_precision_macro"] = bundle["test_precision_macro"]
            if "test_recall_macro" in bundle:
                metrics["xgb_test_recall_macro"] = bundle["test_recall_macro"]

    return metrics


@app.get("/api/image/{year}")
def api_image(year: int):
    for d, suffix in [(config.LANDSAT_DIR, f"{year}.tif"),
                       (config.SENTINEL2_DIR, f"{year}_optical.tif")]:
        p = d / suffix
        if p.exists():
            return FileResponse(p, media_type="image/tiff")
    raise HTTPException(404, f"No source imagery cached for {year}")


# ---------------------------------------------------------------------------
# Pipeline control
# ---------------------------------------------------------------------------
class DetectRequest(BaseModel):
    year_from: int = config.YEAR_START
    year_to: int = config.YEAR_END
    retrain: bool = False
    # The area drawn on the map. Until 2026-07-31 the frontend tracked a
    # selection but NEVER SENT IT -- there was no field here to send it to --
    # so drawing a box changed the summary card and nothing else, and
    # detection always ran over the entire study area. Reported as "I select
    # the area and the detection doesn't run on it".
    min_lon: Optional[float] = None
    min_lat: Optional[float] = None
    max_lon: Optional[float] = None
    max_lat: Optional[float] = None

    def bbox(self):
        vals = (self.min_lon, self.min_lat, self.max_lon, self.max_lat)
        return None if any(v is None for v in vals) else vals


def _bbox_overlaps_study_area(bbox) -> bool:
    """
    (min_lon, min_lat, max_lon, max_lat) vs config.STUDY_AREA_BBOX. The
    Leaflet map lets a user draw ANYWHERE on the visible OSM tile, which is a
    much wider view than the actual data coverage (STUDY_AREA_BBOX =
    77.2-77.8 lon, 12.7-13.3 lat around Bengaluru) -- confirmed live: a box
    drawn near Vellore (78.5-79.0 lon) is fully outside it and returns 400
    from stats_for_bbox. Checked here, BEFORE the pipeline thread starts, so a
    doomed selection is rejected in milliseconds instead of after an 8-minute
    run reaches its very last step and only then discovers there is nothing to
    compute.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    sw_lon, sw_lat, ne_lon, ne_lat = config.STUDY_AREA_BBOX
    return min_lon < ne_lon and max_lon > sw_lon and min_lat < ne_lat and max_lat > sw_lat


@app.get("/api/debug/threads")
def api_debug_threads():
    """
    Stack of every live thread. Added 2026-07-31 because a detection run sat
    with running=True and emitted NO progress messages for minutes: without
    stacks there is no way to tell a genuinely slow stage from a hang (several
    stages fetch remote rasters, and a socket with no timeout hangs forever
    while looking identical to 'still working'). Never guess where it stopped.
    """
    import sys as _sys
    import traceback
    frames = _sys._current_frames()
    out = {}
    for th in threading.enumerate():
        stack = frames.get(th.ident)
        out[f"{th.name}({th.ident})"] = (
            [f"{f.filename.split('backend')[-1]}:{f.lineno} {f.name}"
             for f in traceback.extract_stack(stack)][-12:] if stack else ["<no frame>"]
        )
    return {"pipeline": _pipeline_status, "threads": out}


@app.post("/api/detect/cancel")
def api_detect_cancel():
    """
    Clear a wedged pipeline flag.

    _run_full_pipeline resets `running` in a finally block, so the flag can
    only stay set while its thread is genuinely alive -- but a thread stuck in
    a no-timeout network read never returns, and every later Run Detection
    then fails with 409 "Pipeline already running" forever. Before this, the
    only recovery was restarting the backend, which is why Run Detection
    appeared permanently broken.
    """
    with _pipeline_lock:
        was = _pipeline_status["running"]
        _pipeline_status["running"] = False
        _pipeline_status["last_error"] = None
    _pipeline_queue.put("event: end\ndata: {}\n\n")
    return {"was_running": was, "status": "cleared"}


@app.post("/api/detect")
def api_detect(req: DetectRequest):
    bbox = req.bbox()
    if bbox and not _bbox_overlaps_study_area(bbox):
        sw_lon, sw_lat, ne_lon, ne_lat = config.STUDY_AREA_BBOX
        raise HTTPException(
            400,
            f"The drawn area (SW {bbox[1]:.3f},{bbox[0]:.3f} — NE {bbox[3]:.3f},{bbox[2]:.3f}) "
            f"is outside the study area with actual data coverage "
            f"(SW {sw_lat:.3f},{sw_lon:.3f} — NE {ne_lat:.3f},{ne_lon:.3f}, around Bengaluru). "
            f"Draw a box inside the highlighted boundary on the map.",
        )
    with _pipeline_lock:
        if _pipeline_status["running"]:
            raise HTTPException(409, "Pipeline already running")
        _pipeline_status["running"] = True
        _pipeline_status["last_error"] = None
        while not _pipeline_queue.empty():
            _pipeline_queue.get_nowait()
        n_years = len([y for y in config.ALL_YEARS if req.year_from <= y <= req.year_to])
        eta = _estimate_runtime(n_years, req.retrain, req.bbox() is not None, req.year_from)
        thread = threading.Thread(
            target=_run_full_pipeline,
            args=(req.year_from, req.year_to, req.retrain, req.bbox()),
            daemon=True,
        )
        thread.start()
    # Returned so the UI can show a countdown from the moment Run is pressed,
    # rather than waiting for the first progress message to arrive.
    return {"status": "started", "years": n_years,
            "eta_seconds": None if eta < 0 else round(eta),
            "area": "drawn selection" if req.bbox() else "full study area"}


# Async for the same reason as the gesture streams: a detection run streams for
# minutes, and as a sync generator it blocked `_pipeline_queue.get(timeout=30)`
# on a threadpool thread for that entire time.
@app.get("/api/detect/stream")
async def api_detect_stream():
    async def event_gen():
        while True:
            try:
                item = _pipeline_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.1)     # yields to the loop, holds nothing
                continue
            yield item
            if item.startswith("event: end"):
                break
    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Detection results
# ---------------------------------------------------------------------------
@app.get("/api/stats")
def api_stats():
    if not config.STATS_JSON.exists():
        raise HTTPException(404, "No stats yet — run detection first.")
    return json.loads(config.STATS_JSON.read_text(encoding="utf-8"))


@app.get("/api/projection")
def api_projection(years_ahead: int = 10):
    """
    Statistical TREND PROJECTION only -- explicitly NOT validated detection.
    There is no satellite imagery of the future, so nothing here is checked
    against government data or physics the way every other figure in this
    app is. A simple ordinary-least-squares linear fit is applied to each
    class's real 32-year encroachment series and extrapolated forward, with
    a 95% confidence band from the fit's own residual scatter (so the band
    widens honestly for noisier series rather than presenting a false sense
    of precision). Every response field carries "projection" in its name and
    the frontend must never render this without a clearly-labeled banner.
    """
    if not config.STATS_JSON.exists():
        raise HTTPException(404, "No stats yet — run detection first.")
    rows = json.loads(config.STATS_JSON.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: r["year"])
    years = np.array([r["year"] for r in rows], dtype="float64")

    metrics = ["encroachment_ha_validated", "river_ha_validated", "forest_ha_validated",
               "river_buffer_violation_ha", "land_conversion_ha"]
    future_years = list(range(config.YEAR_END + 1, config.YEAR_END + 1 + years_ahead))
    out = {"historical_years": [int(y) for y in years], "future_years": future_years,
           "series": {}, "disclaimer": (
               "Statistical trend projection from the validated 32-year series. "
               "No satellite imagery exists for these years -- this is NOT "
               "validated detection and carries no government or physical "
               "confirmation. Shown for planning context only."
           )}
    for m in metrics:
        y = np.array([float(r.get(m, 0.0)) for r in rows])
        if len(y) < 3 or np.all(y == y[0]):
            continue
        slope, intercept = np.polyfit(years, y, 1)
        fitted = slope * years + intercept
        resid_std = float(np.std(y - fitted))
        fut = np.array(future_years, dtype="float64")
        proj = slope * fut + intercept
        # widen the band for years further from the historical data, since
        # extrapolation uncertainty genuinely grows with distance
        widen = 1.0 + 0.05 * (fut - years[-1])
        band = 1.96 * resid_std * widen
        out["series"][m] = {
            "projection_ha": [round(max(0.0, v), 2) for v in proj],
            "lower_95_ha": [round(max(0.0, v - b), 2) for v, b in zip(proj, band)],
            "upper_95_ha": [round(v + b, 2) for v, b in zip(proj, band)],
            "annual_trend_ha": round(float(slope), 2),
        }
    return out


# ---------------------------------------------------------------------------
# STATEWIDE KARNATAKA (100 m screening layer). Entirely separate from the 10 m
# Arkavathi watershed pipeline -- different method, different resolution,
# different evidence basis. See src/karnataka_statewide.py's module docstring
# for why statewide cannot use the trained model (hardware limits, measured)
# and what the two published datasets are.
# ---------------------------------------------------------------------------
@app.get("/api/karnataka/stats")
def api_karnataka_stats():
    s = karnataka_statewide.load_stats()
    if not s:
        raise HTTPException(404, "Statewide analysis has not been built yet.")
    return s


@app.get("/api/karnataka/projection")
def api_karnataka_projection(years_ahead: int = 10):
    return karnataka_statewide.project_future(years_ahead)


@app.get("/api/karnataka/stats_area")
def api_karnataka_stats_area(min_lon: float, min_lat: float, max_lon: float, max_lat: float,
                             year_from: int = 1995, year_to: int = 2023):
    """Statewide analysis restricted to a user-drawn box, for the chosen years.
    Anywhere inside Karnataka is valid -- the whole state has data."""
    try:
        return karnataka_statewide.stats_for_bbox(
            (min_lon, min_lat, max_lon, max_lat), year_from, year_to)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/karnataka/boundary")
def api_karnataka_boundary():
    """Real Karnataka administrative outline, so the map makes it visually
    obvious the analysis covers the whole state and where its edge is."""
    p = karnataka_statewide.STATE_BOUNDARY_PATH
    if not p.exists():
        karnataka_statewide.fetch_state_boundary()
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.get("/api/karnataka/geojson/{layer}")
def api_karnataka_geojson(layer: str):
    """layer: 'change' | 'baseline' | 'current'."""
    st = karnataka_statewide.load_stats() or {}
    yf = st.get("baseline_year", karnataka_statewide.BASELINE_YEAR)
    yt = st.get("current_year", 2023)
    paths = {
        "change": karnataka_statewide._change_tif(yf, yt),
        "baseline": karnataka_statewide.year_tif(yf),
        "current": karnataka_statewide.year_tif(yt),
    }
    if layer not in paths:
        raise HTTPException(400, f"layer must be one of {sorted(paths)}")
    return JSONResponse(_raster_to_geojson(paths[layer]))


@app.get("/api/karnataka/years")
def api_karnataka_years():
    """Which statewide years exist, which are buildable, and which are
    PROJECTED. `projected` years have no satellite classification at all --
    they are trend extrapolations and the UI must label them as predictions,
    never mix them into the detected series."""
    return {
        "available": karnataka_statewide.available_years(),
        "buildable": [karnataka_statewide.BASELINE_YEAR] + karnataka_statewide.IO_YEARS,
        "projected": karnataka_statewide.PROJECTED_YEARS,
        "latest_real_year": karnataka_statewide.LATEST_REAL_YEAR,
        "baseline_year": karnataka_statewide.BASELINE_YEAR,
    }


@app.post("/api/karnataka/build")
def api_karnataka_build(req: DetectRequest):
    """Build/rebuild the statewide layers. Long-running; runs in a thread and
    reuses the same progress stream as the main pipeline."""
    with _pipeline_lock:
        if _pipeline_status["running"]:
            raise HTTPException(409, "Pipeline already running")
        _pipeline_status["running"] = True
        _pipeline_status["last_error"] = None
        while not _pipeline_queue.empty():
            _pipeline_queue.get_nowait()

    yf, yt = req.year_from, req.year_to

    def _run():
        def progress(msg: str, phase: str = "karnataka"):
            _pipeline_queue.put(_sse({"phase": phase, "msg": msg, "ts": time.time()}))
        try:
            karnataka_statewide.run_change_detection(yf, yt, progress_cb=progress)
            progress("Statewide Karnataka analysis complete.", "done")
        except Exception as e:  # noqa: BLE001
            _pipeline_status["last_error"] = str(e)
            progress(f"ERROR: {e}", "error")
        finally:
            _pipeline_status["running"] = False
            _pipeline_queue.put("event: end\ndata: {}\n\n")

    threading.Thread(target=_run, daemon=True).start()
    return {"status": "started"}


@app.get("/api/baseline_class_areas")
def api_baseline_class_areas():
    """Real total 1995 land-cover extent per class -- see
    change_detection.baseline_class_areas for why this is a separate
    computation from the encroachment_stats.json columns of the same name."""
    try:
        return change_detection.baseline_class_areas()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


@app.get("/api/stats_area")
def api_stats_area(min_lon: float, min_lat: float, max_lon: float, max_lat: float,
                    year_from: int, year_to: int):
    """Same real encroachment math as /api/stats, scoped to a user-drawn
    sub-area instead of the whole study area (Area & Time Selection page)."""
    try:
        return change_detection.stats_for_bbox(
            (min_lon, min_lat, max_lon, max_lat), year_from, year_to
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/stats_area_series")
def api_stats_area_series(min_lon: float, min_lat: float, max_lon: float, max_lat: float):
    """
    Full 32-year series scoped to a drawn area -- added 2026-08-01 so the
    Statistics table (page 4) can show data for the area actually detected
    on page 2, not always the whole study area regardless of what was drawn.
    Measured: ~43s for the full range on this machine (32 calls, but the
    expensive confidence/buffer masks are disk-cached and built only once --
    see stats_for_bbox_series's docstring), so the frontend should show a
    loading state and cache the result per bbox rather than call this on
    every render.
    """
    try:
        rows = change_detection.stats_for_bbox_series((min_lon, min_lat, max_lon, max_lat))
        if not rows:
            raise HTTPException(404, "No years available for this area.")
        return rows
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


def _tif_to_png_response(tif_path: Path, colorize_classes: bool = False):
    import cv2
    import rasterio

    if not tif_path.exists():
        raise HTTPException(404, f"{tif_path.name} not found")
    with rasterio.open(tif_path) as src:
        arr = src.read(1)

    if colorize_classes:
        out = np.zeros((*arr.shape, 3), dtype="uint8")
        for cls, rgb in config.CLASS_COLORS_RGB.items():
            out[arr == cls] = rgb
        img = out
    else:
        # change map: -1 encroached (red), +1 restored (green), 0 unchanged (dark)
        out = np.full((*arr.shape, 3), 15, dtype="uint8")
        out[arr < 0] = [220, 38, 38]
        out[arr > 0] = [34, 197, 94]
        img = out

    ok, buf = cv2.imencode(".png", img[:, :, ::-1])
    return Response(content=buf.tobytes(), media_type="image/png")


@app.get("/api/prediction/{year}")
def api_prediction(year: int):
    return _tif_to_png_response(config.PREDICTIONS_DIR / f"pred_{year}.tif", colorize_classes=True)


@app.get("/api/changemap/{year}")
def api_changemap(year: int):
    return _tif_to_png_response(config.CHANGE_MAPS_DIR / f"change_1995_vs_{year}.tif", colorize_classes=False)


@app.get("/api/class_areas_trend")
def api_class_areas_trend():
    if not config.STATS_JSON.exists():
        raise HTTPException(404, "No stats yet — run detection first.")
    return json.loads(config.STATS_JSON.read_text(encoding="utf-8"))


@app.get("/api/pixel_history")
def api_pixel_history(lat: float, lon: float):
    import rasterio

    history = []
    for year in config.ALL_YEARS:
        p = config.PREDICTIONS_DIR / f"pred_{year}.tif"
        if not p.exists():
            continue
        with rasterio.open(p) as src:
            row, col = src.index(lon, lat)
            if 0 <= row < src.height and 0 <= col < src.width:
                cls = int(src.read(1)[row, col])
                history.append({"year": year, "class_id": cls, "class_name": config.CLASS_NAMES[cls]})
    return {"lat": lat, "lon": lon, "history": history}


# ---------------------------------------------------------------------------
# Map data (GeoJSON)
# ---------------------------------------------------------------------------
def _raster_to_geojson(tif_path: Path, class_filter: Optional[list[int]] = None) -> dict:
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import shape as shp_shape
    from shapely.ops import unary_union

    if not tif_path.exists():
        raise HTTPException(404, f"{tif_path.name} not found")

    with rasterio.open(tif_path) as src:
        arr = src.read(1)
        transform = src.transform

    # This endpoint feeds a map overlay for visualization only -- the
    # authoritative hectare numbers come from direct pixel counts in
    # change_detection.py, not from these polygons. Vectorizing at full
    # pixel resolution (thousands x thousands) produces an enormous number
    # of tiny speckle-noise fragments, and unary_union/simplify on that many
    # polygons effectively hangs a real request (confirmed via py-spy during
    # a live app test: a single year's overlay never returned). Nearest-
    # neighbor downsampling first (safe for categorical class labels, unlike
    # smoothing/interpolating resamplers) cuts the polygon count enough for
    # this to return in real time, at a map-appropriate loss of pixel-level
    # boundary precision that doesn't matter for a visual overlay. The
    # rescaled Affine transform is passed straight to shapes() below, which
    # does the pixel->geo conversion itself -- no need to transform the
    # resulting geometries afterward.
    DOWNSAMPLE = 16
    if DOWNSAMPLE > 1 and arr.shape[0] > DOWNSAMPLE and arr.shape[1] > DOWNSAMPLE:
        from scipy import ndimage as ndi
        small = ndi.zoom(arr, 1 / DOWNSAMPLE, order=0)
        scale_y = arr.shape[0] / small.shape[0]
        scale_x = arr.shape[1] / small.shape[1]
        transform = transform * transform.scale(scale_x, scale_y)
        arr = small

    features = []
    # REAL BUG fixed 2026-07-31: this used to default to
    # [c for c in config.CLASS_NAMES if c != 0] == [1,2,3,4,5], which is only
    # correct for PREDICTION rasters. Change maps (change_1995_vs_YYYY.tif)
    # are int8 and encode -1 validated encroachment, -2 legal conversion,
    # -3 unconfirmed, +1 restored, 0 unchanged -- so of the four meaningful
    # values, only +1 was ever vectorized. The "Encroachment Mapping" layer
    # therefore rendered ONLY "restored to natural" areas and never showed a
    # single hectare of actual encroachment (confirmed live: the endpoint
    # returned 1196 features, every one class_id=1). Deriving the classes
    # from the raster's real contents handles both raster kinds correctly:
    # predictions still yield [1..5], change maps yield [-3,-2,-1,1].
    if class_filter is not None:
        class_ids = class_filter
    else:
        class_ids = [int(v) for v in np.unique(arr) if int(v) != 0]
    for cls in class_ids:
        mask = arr == cls
        if not mask.any():
            continue
        geoms = [shp_shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask, transform=transform) if v == 1]
        if not geoms:
            continue
        merged = unary_union(geoms).simplify(0.0008, preserve_topology=True)
        polys = merged.geoms if hasattr(merged, "geoms") else [merged]
        # Approximate per-polygon area, added 2026-08-01 so map popups can
        # show a real number, not just a class label. Deliberately labelled
        # "approximate" wherever it's displayed -- this comes from a
        # downsampled, simplified visualization polygon (see DOWNSAMPLE
        # above), not the authoritative pixel-count hectare figures that
        # drive every other number in this app.
        lat_mid = (config.STUDY_AREA_BBOX[1] + config.STUDY_AREA_BBOX[3]) / 2
        deg_to_km = (111.32, 111.32 * np.cos(np.radians(lat_mid)))
        for poly in polys:
            area_ha = round(poly.area * deg_to_km[0] * deg_to_km[1] * 100, 2)
            features.append({
                "type": "Feature",
                "properties": {"class_id": cls, "class_name": config.CLASS_NAMES.get(cls, "Unknown"),
                               "approx_area_ha": area_ha},
                "geometry": poly.__geo_interface__,
            })
    return {"type": "FeatureCollection", "features": features}


@app.get("/api/geojson_overlay/{year}")
def api_geojson_overlay(year: int):
    return JSONResponse(_raster_to_geojson(config.PREDICTIONS_DIR / f"pred_{year}.tif"))


@app.get("/api/geojson_lulc/{year}")
def api_geojson_lulc(year: int):
    import geopandas as gpd

    shp_files = sorted(config.LULC_DIR.glob("*.shp"))
    if not shp_files:
        raise HTTPException(404, "No government LULC shapefiles available")
    gdfs = [gpd.read_file(f) for f in shp_files]
    combined = gdfs[0] if len(gdfs) == 1 else gdfs[0]._append(gdfs[1:], ignore_index=True)
    return JSONResponse(json.loads(combined.to_json()))


@app.get("/api/geojson_encroachment/{y1}/{y2}")
def api_geojson_encroachment(y1: int, y2: int):
    return JSONResponse(_raster_to_geojson(config.CHANGE_MAPS_DIR / f"change_{y1}_vs_{y2}.tif", class_filter=None))


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
@app.get("/api/xai/gradcam/{idx}")
def api_xai_gradcam(idx: int):
    p = config.EXPLAINABILITY_DIR / f"gradcam_{idx}.png"
    if not p.exists():
        raise HTTPException(404, "GradCAM sample not found — run detection first.")
    return FileResponse(p, media_type="image/png")


@app.get("/api/xai/shap")
def api_xai_shap():
    p = config.EXPLAINABILITY_DIR / "shap_summary.png"
    if not p.exists():
        raise HTTPException(404, "SHAP summary not found — run detection first.")
    return FileResponse(p, media_type="image/png")


# ---------------------------------------------------------------------------
# Validation ("proof of correctness" — see src/validation.py)
# ---------------------------------------------------------------------------
@app.get("/api/validation_samples")
def api_validation_samples():
    import glob
    samples = sorted(Path(p).name for p in glob.glob(str(config.VALIDATION_DIR / "*.png")))
    return {"samples": samples}


@app.get("/api/validation_samples_meta")
def api_validation_samples_meta():
    """
    Per-sample class_fraction (how much of that 256x256 patch really is the
    target class, per the government survey) + match_pct. Lets the UI explain
    a near-solid-colour sample honestly -- see generate_validation_samples.py
    for why a class like Urban can legitimately produce one.
    """
    meta_path = config.VALIDATION_DIR / "samples_meta.json"
    if not meta_path.exists():
        return {"samples": []}
    return {"samples": json.loads(meta_path.read_text(encoding="utf-8"))}


@app.get("/api/validation_samples/{filename}")
def api_validation_sample_file(filename: str):
    p = config.VALIDATION_DIR / filename
    if not p.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(p, media_type="image/png")


# ---------------------------------------------------------------------------
# Manual verification (human review of the traversal-review platter)
#
# This is a THIRD, independent layer, deliberately kept separate from both the
# model and the automated validation:
#   model claim  ->  automated validation (dated independent sources)
#                ->  human verdict on the imagery (this)
#
# It never mutates encroachment_stats.json. The headline 1,277.70 ha stays
# exactly what the automated evidence supports; the human layer is reported on
# its own terms. Folding hand-entered verdicts back into the validated figure
# would make the accuracy number partly self-assessed -- the same circularity
# trap documented for govt-match after amplification.
# ---------------------------------------------------------------------------
VALID_VERDICTS = {"confirmed", "rejected", "unsure", ""}


def _load_manual_verdicts() -> dict:
    """file -> {"verdict", "notes", "ts"} for every decision recorded so far."""
    out: dict[str, dict] = {}
    if not config.MANUAL_VERDICTS_CSV.exists():
        return out
    with config.MANUAL_VERDICTS_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("file"):
                out[row["file"]] = {
                    "verdict": (row.get("verdict") or "").strip(),
                    "notes": row.get("notes") or "",
                    "ts": row.get("ts") or "",
                }
    return out


def _save_manual_verdicts(verdicts: dict) -> None:
    config.MANUAL_VERDICTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    # Written whole rather than appended: a reviewer changing their mind about
    # a cluster must not leave two conflicting rows for the same file.
    tmp = config.MANUAL_VERDICTS_CSV.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "verdict", "notes", "ts"])
        w.writeheader()
        for fname in sorted(verdicts):
            w.writerow({"file": fname, **verdicts[fname]})
    tmp.replace(config.MANUAL_VERDICTS_CSV)


def _load_review_clusters() -> list:
    if not config.REVIEW_CLUSTERS_CSV.exists():
        return []
    with config.REVIEW_CLUSTERS_CSV.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        try:
            ha = float(r.get("ha") or 0.0)
        except ValueError:
            ha = 0.0
        out.append({
            "file": r.get("file", ""),
            "rank": int(r.get("rank") or 0),
            "ha": ha,
            "govt_class": r.get("govt_class_2026", ""),
            "lat": float(r.get("lat") or 0.0),
            "lon": float(r.get("lon") or 0.0),
            "google_maps": r.get("google_maps", ""),
        })
    return out


def _review_summary(clusters: list, verdicts: dict) -> dict:
    buckets = {"confirmed": [0, 0.0], "rejected": [0, 0.0],
               "unsure": [0, 0.0], "pending": [0, 0.0]}
    for c in clusters:
        v = (verdicts.get(c["file"], {}).get("verdict") or "").strip() or "pending"
        if v not in buckets:
            v = "pending"
        buckets[v][0] += 1
        buckets[v][1] += c["ha"]
    total_n = len(clusters)
    reviewed = total_n - buckets["pending"][0]
    return {
        "total_clusters": total_n,
        "total_ha": round(sum(c["ha"] for c in clusters), 2),
        "reviewed": reviewed,
        "progress_pct": round(100.0 * reviewed / total_n, 1) if total_n else 0.0,
        "confirmed_n": buckets["confirmed"][0], "confirmed_ha": round(buckets["confirmed"][1], 2),
        "rejected_n": buckets["rejected"][0], "rejected_ha": round(buckets["rejected"][1], 2),
        "unsure_n": buckets["unsure"][0], "unsure_ha": round(buckets["unsure"][1], 2),
        "pending_n": buckets["pending"][0], "pending_ha": round(buckets["pending"][1], 2),
        # Agreement is computed over DECIDED clusters only. Reporting it over
        # all 233 would silently count un-reviewed clusters as agreement.
        "agreement_pct": (round(100.0 * buckets["confirmed"][0]
                                / (buckets["confirmed"][0] + buckets["rejected"][0]), 1)
                          if (buckets["confirmed"][0] + buckets["rejected"][0]) else None),
    }


@app.get("/api/review/clusters")
def api_review_clusters():
    clusters = _load_review_clusters()
    if not clusters:
        raise HTTPException(404, "traversal_review/clusters.csv not found")
    verdicts = _load_manual_verdicts()
    for c in clusters:
        d = verdicts.get(c["file"], {})
        c["verdict"] = d.get("verdict", "")
        c["notes"] = d.get("notes", "")
        c["reviewed_at"] = d.get("ts", "")
    return {"clusters": clusters, "summary": _review_summary(clusters, verdicts)}


@app.get("/api/review/image/{filename}")
def api_review_image(filename: str):
    # Resolve and confine to the review directory -- `filename` arrives from the
    # client and would otherwise accept "../.." path traversal.
    p = (config.TRAVERSAL_REVIEW_DIR / filename).resolve()
    if not str(p).startswith(str(config.TRAVERSAL_REVIEW_DIR.resolve())):
        raise HTTPException(400, "Invalid path")
    if not p.exists() or p.suffix.lower() != ".png":
        raise HTTPException(404, "Not found")
    return FileResponse(p, media_type="image/png")


class ReviewVerdictRequest(BaseModel):
    file: str
    verdict: str
    notes: Optional[str] = ""


@app.post("/api/review/verdict")
def api_review_verdict(req: ReviewVerdictRequest):
    verdict = (req.verdict or "").strip().lower()
    if verdict not in VALID_VERDICTS:
        raise HTTPException(400, f"verdict must be one of {sorted(VALID_VERDICTS - {''})} or empty")
    clusters = _load_review_clusters()
    known = {c["file"] for c in clusters}
    if req.file not in known:
        raise HTTPException(404, f"unknown cluster: {req.file}")

    verdicts = _load_manual_verdicts()
    if verdict == "":
        verdicts.pop(req.file, None)          # cleared -> back to pending
    else:
        verdicts[req.file] = {
            "verdict": verdict,
            "notes": (req.notes or "").strip(),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    _save_manual_verdicts(verdicts)
    return {"ok": True, "summary": _review_summary(clusters, verdicts)}


@app.get("/api/review/summary")
def api_review_summary():
    clusters = _load_review_clusters()
    return _review_summary(clusters, _load_manual_verdicts())


@app.get("/api/review/export")
def api_review_export():
    """clusters.csv joined with the human verdicts, as a downloadable CSV."""
    clusters = _load_review_clusters()
    verdicts = _load_manual_verdicts()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["rank", "file", "ha", "govt_class", "lat", "lon",
                                        "verdict", "notes", "reviewed_at", "google_maps"])
    w.writeheader()
    for c in sorted(clusters, key=lambda r: r["rank"]):
        d = verdicts.get(c["file"], {})
        w.writerow({**{k: c[k] for k in ("rank", "file", "ha", "govt_class", "lat", "lon", "google_maps")},
                    "verdict": d.get("verdict", ""), "notes": d.get("notes", ""),
                    "reviewed_at": d.get("ts", "")})
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="manual_verification.csv"'})


@app.get("/api/proof/govt_match/{year}")
def api_proof_govt_match(year: int, min_lon: float = None, min_lat: float = None,
                          max_lon: float = None, max_lat: float = None):
    # Optional bbox scopes the match percentages to a drawn area -- added
    # 2026-08-01 so a scoped detection run can show validation for THAT
    # specific area, not just a fixed whole-study-area number regardless of
    # what was actually just run.
    bbox = (min_lon, min_lat, max_lon, max_lat) if min_lon is not None else None
    return validation.government_match(year, bbox=bbox)


@app.get("/api/proof/historical_1995")
def api_proof_historical_1995():
    """
    Real, independent validation of the model's 1995 BASELINE specifically
    (not just its current-year classification) against a real,
    ISRO/ORNL-sourced historical land-use map -- see
    historical_lulc.py's module docstring for full provenance. This is a
    single literal path segment (no int param), so it can't collide with
    the /api/proof/{y1}/{y2} route's shape the way govt_match/{year} once did.
    """
    return historical_lulc.validate_against_1995_baseline()


@app.get("/api/proof/{y1}/{y2}")
def api_proof(y1: int, y2: int, min_lon: float = None, min_lat: float = None,
               max_lon: float = None, max_lat: float = None):
    # This literal route MUST stay below /api/proof/govt_match/{year} --
    # Starlette matches routes by registration order using the URL's path
    # shape, not by type-annotation validity, so if this generic two-segment
    # route were registered first, a request to /api/proof/govt_match/2024
    # would match here (binding "govt_match" -> y1: int), fail int
    # conversion, and 422 -- it would NOT fall through to try the more
    # specific route below. Confirmed live: this exact shadowing caused the
    # frontend's XAI page to show "Run detection first" for BOTH the
    # spectral proof cards AND the government match, even though spectral
    # proof had already fetched successfully -- the govt-match failure's
    # catch handler was overwriting the proof cards' already-populated HTML.
    # Optional bbox scopes this to a drawn area -- see api_proof_govt_match's
    # comment for why.
    bbox = (min_lon, min_lat, max_lon, max_lat) if min_lon is not None else None
    try:
        return validation.spectral_proof(y1, y2, bbox=bbox)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------------------
# Chatbot
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    return {"response": chat_once(req.message)}


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest):
    def gen():
        for token in chat_stream(req.message):
            yield _sse({"token": token})
        yield "event: end\ndata: {}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
class ReportRequest(BaseModel):
    title: str = "AI Encroachment Detection Report - Arkavathi Watershed"
    year_from: int = config.YEAR_START
    year_to: int = config.YEAR_END
    # Optional -- when set, the report documents THAT specific drawn area
    # (added 2026-08-01: the report used to always describe the whole study
    # area regardless of what was actually drawn and run on page 2).
    min_lon: Optional[float] = None
    min_lat: Optional[float] = None
    max_lon: Optional[float] = None
    max_lat: Optional[float] = None


@app.post("/api/report")
def api_report(req: ReportRequest):
    bbox = ((req.min_lon, req.min_lat, req.max_lon, req.max_lat)
            if req.min_lon is not None else None)
    path = report_generator.generate_report(req.title, req.year_from, req.year_to, bbox=bbox)
    return {"filename": path.name}


@app.get("/api/report/{filename}")
def api_report_download(filename: str):
    p = config.REPORTS_DIR / filename
    if not p.exists():
        raise HTTPException(404, "Report not found")
    return FileResponse(p, media_type="application/pdf", filename=filename)


@app.get("/api/reports")
def api_reports_list():
    return {"reports": sorted(p.name for p in config.REPORTS_DIR.glob("*.pdf"))}


# ---------------------------------------------------------------------------
# Gesture control
# ---------------------------------------------------------------------------
@app.post("/api/gesture/start")
def api_gesture_start():
    gesture_controller.start()
    return {"status": "started"}


@app.post("/api/gesture/stop")
def api_gesture_stop():
    gesture_controller.stop()
    return {"status": "stopped"}


# Both of these MUST stay `async def` with async generators. Starlette runs a
# sync endpoint -- and a sync StreamingResponse generator -- in the anyio
# worker threadpool, and a stream lives as long as the client stays connected.
# As sync code they therefore parked one threadpool thread per open gesture
# stream and one per MJPEG viewer, indefinitely, competing with every ordinary
# request for the same limited pool. Combined with a genuinely slow endpoint
# (stats_area measured at 71 s) the pool starved, requests queued behind each
# other, and the whole UI degraded the longer it ran -- which is exactly the
# "it keeps getting more stuck the more I do" symptom. Async generators use
# no threadpool threads at all.
@app.get("/api/gesture/stream")
async def api_gesture_stream():
    async def gen():
        async for event in gesture_controller.event_stream_async():
            yield _sse(event)
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/gesture/video")
async def api_gesture_video():
    async def gen():
        async for frame_bytes in gesture_controller.mjpeg_stream_async():
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
