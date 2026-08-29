// ARIA — Detect / Run Pipeline page. Reverted 2026-08-01 to the Arkavathi
// watershed as the primary scope (Vignesh's explicit decision: the trained
// U-Net + XGBoost pipeline already has real 1995-2026 data, real government
// validation (Bhuvan/ISRO), and real validation samples -- the Karnataka
// statewide screening layer stays in the codebase but is no longer the
// headline; see js/pages/timeline.js's karnataka toggle for that).
(function () {
  let map, drawnRect = null;
  let drawMode = false;   // true while the user is drawing a selection box
  let startPt = null;
  let lastLatLng = null;  // most recent in-map pointer position
  let selectedBbox = null; // {minLon,minLat,maxLon,maxLat} or null = whole study area
  // The Arkavathi watershed AOI this model was trained and validated on.
  const STUDY_AREA_BBOX = { minLon: 77.2, minLat: 12.7, maxLon: 77.8, maxLat: 13.3 };
  const YEAR_MIN = 1995, YEAR_MAX = 2026;
  let yearsLoaded = false;
  // Results are GATED until Run Detection is pressed (or real results are
  // already on disk -- see updateAreaSummary()'s disk fallback).
  let hasRun = false;

  function selectedYears() {
    return {
      from: parseInt(document.getElementById("detect-year-from").value, 10),
      to: parseInt(document.getElementById("detect-year-to").value, 10),
    };
  }

  // All 32 years (1995-2026) are real model inference on real satellite
  // bands -- unlike a pre-classified third-party product, this model can
  // classify any year for which raw imagery exists, so there is no "will
  // build" / "predicted" distinction needed for the selectable range itself.
  function loadYears() {
    if (yearsLoaded) return;
    const fromEl = document.getElementById("detect-year-from");
    const toEl = document.getElementById("detect-year-to");
    const opt = (v) => `<option value="${v}">${v}</option>`;
    const years = [];
    for (let y = YEAR_MIN; y <= YEAR_MAX; y++) years.push(y);
    fromEl.innerHTML = years.map(opt).join("");
    toEl.innerHTML = years.map(opt).join("");
    fromEl.value = String(YEAR_MIN);
    toEl.value = String(YEAR_MAX);
    yearsLoaded = true;
  }

  function validateYears() {
    const { from, to } = selectedYears();
    const errEl = document.getElementById("detect-year-error");
    let msg = "";
    if (Number.isNaN(from) || Number.isNaN(to)) msg = "Select both years.";
    else if (from >= to) msg = `Baseline year (${from}) must be BEFORE the compare-to year (${to}).`;
    else if (from < YEAR_MIN || to > YEAR_MAX) msg = `Years must be between ${YEAR_MIN} and ${YEAR_MAX}.`;
    if (errEl) { errEl.textContent = msg; errEl.style.display = msg ? "" : "none"; }
    document.getElementById("detect-run-btn").disabled = !!msg;
    return !msg;
  }

  function initMap() {
    if (map) { window.ariaActiveLeafletMap = () => map; return; }
    map = L.map("detect-map", { zoomControl: true })
      .setView([(STUDY_AREA_BBOX.minLat + STUDY_AREA_BBOX.maxLat) / 2,
                (STUDY_AREA_BBOX.minLon + STUDY_AREA_BBOX.maxLon) / 2], 11);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "OSM" }).addTo(map);
    window.ariaActiveLeafletMap = () => map;

    // The real Arkavathi watershed study-area boundary -- this is the AOI
    // the model was trained and validated on. Drawn once as a fixed
    // rectangle (no external boundary service needed for this small AOI).
    L.rectangle(
      L.latLngBounds([STUDY_AREA_BBOX.minLat, STUDY_AREA_BBOX.minLon],
                     [STUDY_AREA_BBOX.maxLat, STUDY_AREA_BBOX.maxLon]),
      { color: "#c026d3", weight: 2, dashArray: "8 5", fill: false, interactive: false }
    ).addTo(map).bindTooltip("Arkavathi watershed — the trained model's study area",
                             { sticky: true, className: "aria-area-label" });
    map.fitBounds(L.latLngBounds(
      [STUDY_AREA_BBOX.minLat, STUDY_AREA_BBOX.minLon],
      [STUDY_AREA_BBOX.maxLat, STUDY_AREA_BBOX.maxLon]).pad(0.15));

    // REAL BUG fixed 2026-07-30: Leaflet enables map DRAGGING by default, so
    // a click-and-drag panned the map instead of drawing a selection box.
    // Drawing now happens in an explicit mode that disables panning.
    map.on("mousedown", (e) => {
      if (!drawMode) return;
      startPt = e.latlng;
      if (drawnRect) map.removeLayer(drawnRect);
    });
    map.on("mousemove", (e) => {
      lastLatLng = e.latlng;    // kept for the document-level mouseup fallback
      if (!drawMode || !startPt) return;
      const bounds = L.latLngBounds(startPt, e.latlng);
      if (drawnRect) map.removeLayer(drawnRect);
      drawnRect = L.rectangle(bounds, { color: "#22d3ee", weight: 2, dashArray: "4" }).addTo(map);
    });
    map.on("mouseup", (e) => finishDraw(e.latlng));

    // Leaflet's map-level mouseup never fires if the drag ENDS outside the
    // map container. Completing on the document guarantees every drag
    // terminates; the last known in-map point is used as the corner.
    document.addEventListener("mouseup", () => {
      if (drawMode && startPt && lastLatLng) finishDraw(lastLatLng);
    });
  }

  function finishDraw(endLatLng) {
    if (!drawMode || !startPt || !endLatLng) return;
    const bounds = L.latLngBounds(startPt, endLatLng);
    startPt = null;
    const sw = bounds.getSouthWest(), ne = bounds.getNorthEast();
    if (Math.abs(ne.lat - sw.lat) < 0.001 || Math.abs(ne.lng - sw.lng) < 0.001) {
      toast.info("Selection too small — drag a larger box to select an area.");
      if (drawnRect) { map.removeLayer(drawnRect); drawnRect = null; }
      return;
    }
    const K = STUDY_AREA_BBOX;
    const overlaps = sw.lng < K.maxLon && ne.lng > K.minLon &&
                     sw.lat < K.maxLat && ne.lat > K.minLat;
    if (!overlaps) {
      toast.error("That area is outside the study area — draw inside the magenta outline.");
      if (drawnRect) { map.removeLayer(drawnRect); drawnRect = null; }
      document.getElementById("detect-area-info").textContent =
        "No area selected — the whole study area will be used.";
      return;
    }

    const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
    selectedBbox = {
      minLon: clamp(sw.lng, K.minLon, K.maxLon),
      minLat: clamp(sw.lat, K.minLat, K.maxLat),
      maxLon: clamp(ne.lng, K.minLon, K.maxLon),
      maxLat: clamp(ne.lat, K.minLat, K.maxLat),
    };
    const clampedBounds = L.latLngBounds(
      [selectedBbox.minLat, selectedBbox.minLon],
      [selectedBbox.maxLat, selectedBbox.maxLon]);

    if (drawnRect) map.removeLayer(drawnRect);
    drawnRect = L.rectangle(clampedBounds, {
      color: "#06e6d4", weight: 2, fillColor: "#22d3ee", fillOpacity: 0.14,
    }).addTo(map);
    drawnRect.bindTooltip("Detection area — Run Detection analyses this box",
                          { permanent: true, direction: "center", className: "aria-area-label" })
             .openTooltip();
    map.fitBounds(clampedBounds.pad(0.35));

    const b = selectedBbox;
    const areaKm2 = Math.abs(b.maxLat - b.minLat) * 111 * Math.abs(b.maxLon - b.minLon) * 111 *
                    Math.cos((b.minLat + b.maxLat) / 2 * Math.PI / 180);
    document.getElementById("detect-area-info").innerHTML =
      `<b style="color:var(--cyan-bright)">Area selected</b> — SW (${b.minLat.toFixed(4)}, ${b.minLon.toFixed(4)})
       · NE (${b.maxLat.toFixed(4)}, ${b.maxLon.toFixed(4)}) · ~${areaKm2.toFixed(1)} km².
       <b>Run Detection will analyse this area.</b>`;
    setDrawMode(false);       // one box per activation; re-enables panning
    updateAreaSummary();
  }

  function setDrawMode(on) {
    drawMode = on;
    const btn = document.getElementById("detect-draw-btn");
    const el = document.getElementById("detect-map");
    if (on) {
      map.dragging.disable();
      map.doubleClickZoom.disable();
      map.boxZoom.disable();
      if (el) el.style.cursor = "crosshair";
      if (btn) { btn.textContent = "✏ Drawing — drag on the map (click to cancel)"; btn.classList.add("active"); }
    } else {
      map.dragging.enable();
      map.doubleClickZoom.enable();
      map.boxZoom.enable();
      startPt = null;
      if (el) el.style.cursor = "";
      if (btn) { btn.textContent = "✏ Draw Area"; btn.classList.remove("active"); }
    }
  }

  function resetSelection() {
    selectedBbox = null;
    if (drawnRect) { map.removeLayer(drawnRect); drawnRect = null; }
    setDrawMode(false);
    document.getElementById("detect-area-info").textContent = "No area selected — full study area will be used.";
    updateAreaSummary();
  }

  let summaryKey = null, summaryCache = null, summaryAbort = null;

  // Whole-study-area extent, computed from the fixed bbox -- the per-year
  // stats rows have no `area_ha` field at all (that field only exists on
  // stats_for_bbox()'s DRAWN-BOX response), so reading row.area_ha for the
  // whole-area case silently read undefined -> 0 ha every time.
  function fullAreaHa() {
    const K = STUDY_AREA_BBOX;
    const latKm = (K.maxLat - K.minLat) * 111;
    const lonKm = (K.maxLon - K.minLon) * 111 * Math.cos((K.minLat + K.maxLat) / 2 * Math.PI / 180);
    return latKm * lonKm * 100; // km² -> ha
  }

  function paintSummary(row) {
    document.getElementById("detect-summary-encroachment").textContent =
      `${(row.encroachment_ha_validated ?? row.encroachment_ha ?? row.total_ha ?? 0).toLocaleString()} ha`;
    document.getElementById("detect-summary-conversion").textContent =
      `${(row.land_conversion_ha ?? row.agri_ha ?? 0).toLocaleString()} ha`;
    document.getElementById("detect-summary-area").textContent =
      `${Math.round(row.area_ha ?? fullAreaHa()).toLocaleString()} ha`;
    document.getElementById("detect-summary-status").textContent = "";
  }

  async function updateAreaSummary() {
    const statusEl = document.getElementById("detect-summary-status");
    const { from, to } = selectedYears();
    document.getElementById("detect-summary-range").textContent =
      Number.isNaN(from) ? "—" : `${from}–${to}`;
    document.getElementById("detect-summary-range-sub").textContent =
      selectedBbox ? "Custom drawn area" : "Whole study area";

    // "Has a run happened" means "do real results exist", not "was the
    // button pressed this session" -- the session flag resets on reload,
    // which would blank the summary even with a finished run on disk.
    if (!hasRun) {
      try {
        const disk = await ariaApi.stats();
        if (disk && disk.length) hasRun = true;
      } catch (e) { /* nothing on disk yet */ }
    }
    if (!hasRun) {
      ["detect-summary-encroachment", "detect-summary-conversion", "detect-summary-area"]
        .forEach((id) => { document.getElementById(id).textContent = "—"; });
      statusEl.textContent = "Select an area and a year range, then press Run Detection.";
      return;
    }
    if (!validateYears()) { statusEl.textContent = "Fix the year range."; return; }

    const key = `${from}|${to}|${selectedBbox ? JSON.stringify(selectedBbox) : "full"}`;
    if (key === summaryKey && summaryCache) { paintSummary(summaryCache); return; }
    if (summaryAbort) summaryAbort.abort();
    summaryAbort = new AbortController();
    statusEl.textContent = "Loading…";
    try {
      let row;
      if (selectedBbox) {
        row = await ariaApi.statsArea(selectedBbox, from, to, summaryAbort.signal);
      } else {
        // Whole-area summary: pull the matching row from the 32-year series
        // (always compares against config.YEAR_START=1995, same as everywhere
        // else in the app) rather than firing a fresh backend query.
        const all = await ariaApi.stats();
        row = all.find((r) => r.year === to) || all[all.length - 1];
      }
      summaryKey = key;
      summaryCache = row;
      paintSummary(row);
    } catch (e) {
      if (e.name === "AbortError") return;
      statusEl.textContent = `Could not load summary: ${e.message}`;
    }
  }

  function log(msg, isError) {
    const el = document.getElementById("detect-log");
    const line = document.createElement("div");
    if (isError) line.className = "err";
    line.textContent = "> " + msg;
    el.appendChild(line);
    el.scrollTop = el.scrollHeight;
  }

  function setProgress(pct) {
    document.getElementById("detect-progress-fill").style.width = `${pct}%`;
  }

  let countdownTimer = null;
  let lastEtaSeconds = null;   // from /api/detect's own real eta_seconds field

  function stopCountdown(finalText) {
    if (countdownTimer) { clearInterval(countdownTimer); countdownTimer = null; }
    const el = document.getElementById("detect-timer");
    if (el && finalText !== undefined) el.textContent = finalText;
  }

  function startCountdown() {
    stopCountdown();
    const el = document.getElementById("detect-timer");
    if (!el) return;
    const t0 = Date.now();
    // Measured directly (two timed runs): 57s and 60s for a full 1995-2026
    // range with the model cached -- NOT the ~370s a stale note once claimed.
    // The backend's own /api/detect response already returns a real
    // eta_seconds computed from measured per-year cost; reusing it here
    // keeps this estimate from drifting out of sync with that one.
    const ETA = lastEtaSeconds || 74;
    const fmt = (s) => `${Math.floor(s / 60)}m ${String(Math.floor(s % 60)).padStart(2, "0")}s`;
    countdownTimer = setInterval(() => {
      const elapsed = (Date.now() - t0) / 1000;
      el.textContent = elapsed <= ETA
        ? `Running detection — elapsed ${fmt(elapsed)}, about ${fmt(ETA - elapsed)} left`
        : `Running detection — elapsed ${fmt(elapsed)} (over the ~${fmt(ETA)} estimate; still working)`;
    }, 500);
    el.textContent = `Starting — a full-range run takes about ${fmt(ETA)} on this machine.`;
  }

  async function runDetection() {
    if (!validateYears()) {
      toast.error(document.getElementById("detect-year-error").textContent);
      return;
    }
    document.getElementById("detect-log").innerHTML = "";
    document.getElementById("detect-run-btn").disabled = true;
    setProgress(2);

    const { from: yearFrom, to: yearTo } = selectedYears();

    try {
      // retrain=false: plain detection re-runs inference/change-detection
      // for the selected range without rebuilding the trained model itself.
      const started = await ariaApi.startDetect(yearFrom, yearTo, false, selectedBbox);
      lastEtaSeconds = (started && started.eta_seconds > 0) ? started.eta_seconds : null;
    } catch (e) {
      if (String(e.message).includes("409")) {
        toast.error("A previous detection is still marked as running. Clearing it — press Run again.");
        try { await ariaApi.cancelDetect(); } catch { /* backend gone */ }
      } else {
        toast.error("Could not start detection: " + e.message);
      }
      document.getElementById("detect-run-btn").disabled = false;
      return;
    }

    startCountdown();

    let progress = 2;
    ariaApi.detectStream(
      (msg) => {
        log(msg.msg, msg.phase === "error");
        progress = Math.min(progress + 3, 96);
        setProgress(progress);
        if (msg.phase === "error") toast.error(msg.msg);
      },
      () => {
        setProgress(100);
        stopCountdown("");
        document.getElementById("detect-run-btn").disabled = false;
        toast.success("Detection complete");
        hasRun = true;
        summaryKey = null; summaryCache = null;
        updateAreaSummary();
        // Unlocks pages 3 & 4's run-specific correctness proof.
        ariaApp.markDetectionComplete({
          yearFrom, yearTo,
          bbox: selectedBbox ? { ...selectedBbox } : null,
        });
      }
    );
  }

  async function render() {
    initMap();
    setTimeout(() => map.invalidateSize(), 200);
    loadYears();
    validateYears();
    updateAreaSummary();
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("detect-run-btn").addEventListener("click", runDetection);
    document.getElementById("detect-reset-btn").addEventListener("click", resetSelection);
    const drawBtn = document.getElementById("detect-draw-btn");
    if (drawBtn) drawBtn.addEventListener("click", () => setDrawMode(!drawMode));
    ["detect-year-from", "detect-year-to"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("change", () => { validateYears(); updateAreaSummary(); });
    });
  });
  window.addEventListener("aria:page-shown", (e) => {
    if (e.detail.page === "detect") render();
  });
})();
