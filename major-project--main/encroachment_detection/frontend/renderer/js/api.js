// ARIA — thin fetch wrapper for the FastAPI backend.
window.ariaApi = (function () {
  const BASE = (window.aria && window.aria.apiBase) || "http://127.0.0.1:8000";

  // Surfaces the backend's actual error detail instead of a bare status code.
  // FastAPI's HTTPException bodies are {"detail": "..."} -- e.g. "Selected
  // area does not overlap the study area" -- and dropping that in favour of
  // "GET ... -> 400" is exactly why an out-of-bounds selection read as an
  // unexplained failure instead of a clear, actionable message.
  async function _errorFor(res, method, path) {
    try {
      const body = await res.json();
      if (body && body.detail) return new Error(body.detail);
    } catch { /* not JSON, or empty body -- fall through */ }
    return new Error(`${method} ${path} -> ${res.status}`);
  }

  async function getJson(path, signal) {
    // cache: "no-store" is essential, not defensive. Every GET here reads a
    // file the pipeline REWRITES (encroachment_stats.json, change maps,
    // validation samples). Confirmed live 2026-07-30: after a detection
    // re-run the Home page still showed the PREVIOUS run's figures
    // (1,277.92 ha instead of 1,277.70 ha, and the newly added
    // confirmed_not_encroachment_ha field missing entirely) because the
    // browser served a cached /api/stats response -- an explicit fetch in
    // the console returned the correct new values at the same moment.
    // Showing a stale headline after the user just re-ran detection is a
    // demo-breaking bug, so responses are never cached.
    const res = await fetch(BASE + path, { cache: "no-store", signal });
    if (!res.ok) throw await _errorFor(res, "GET", path);
    return res.json();
  }

  async function postJson(path, body) {
    const res = await fetch(BASE + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    if (!res.ok) throw await _errorFor(res, "POST", path);
    return res.json();
  }

  function imageUrl(path) {
    return BASE + path;
  }

  function sse(path, onMessage, onEnd) {
    const es = new EventSource(BASE + path);
    es.onmessage = (e) => {
      try {
        onMessage(JSON.parse(e.data));
      } catch {
        onMessage({ raw: e.data });
      }
    };
    es.addEventListener("end", () => {
      es.close();
      if (onEnd) onEnd();
    });
    es.onerror = () => {
      es.close();
      if (onEnd) onEnd();
    };
    return es;
  }

  return {
    base: BASE,
    status: () => getJson("/api/status"),
    modelMetrics: () => getJson("/api/model_metrics"),
    stats: () => getJson("/api/stats"),
    baselineClassAreas: () => getJson("/api/baseline_class_areas"),

    // Statewide Karnataka (100 m screening layer) — separate method and
    // resolution from the 10 m watershed pipeline, see backend module docstring.
    karnatakaStats: () => getJson("/api/karnataka/stats"),
    karnatakaStatsArea: (bbox, yearFrom, yearTo, signal) =>
      getJson(`/api/karnataka/stats_area?min_lon=${bbox.minLon}&min_lat=${bbox.minLat}`
              + `&max_lon=${bbox.maxLon}&max_lat=${bbox.maxLat}`
              + `&year_from=${yearFrom}&year_to=${yearTo}`, signal),
    karnatakaYears: () => getJson("/api/karnataka/years"),
    karnatakaProjection: (n) => getJson(`/api/karnataka/projection?years_ahead=${n || 10}`),
    karnatakaGeojson: (layer) => getJson(`/api/karnataka/geojson/${layer}`),
    karnatakaBuild: (yearFrom, yearTo) =>
      postJson("/api/karnataka/build", { year_from: yearFrom, year_to: yearTo }),
    classAreasTrend: () => getJson("/api/class_areas_trend"),
    pixelHistory: (lat, lon) => getJson(`/api/pixel_history?lat=${lat}&lon=${lon}`),
    statsArea: (bbox, yearFrom, yearTo, signal) =>
      getJson(`/api/stats_area?min_lon=${bbox.minLon}&min_lat=${bbox.minLat}&max_lon=${bbox.maxLon}&max_lat=${bbox.maxLat}&year_from=${yearFrom}&year_to=${yearTo}`, signal),
    // Full 32-year series scoped to a drawn area -- real ~40s computation,
    // so callers should cache the result and show a loading state.
    statsAreaSeries: (bbox, signal) =>
      getJson(`/api/stats_area_series?min_lon=${bbox.minLon}&min_lat=${bbox.minLat}&max_lon=${bbox.maxLon}&max_lat=${bbox.maxLat}`, signal),
    geojsonOverlay: (year) => getJson(`/api/geojson_overlay/${year}`),
    geojsonLulc: (year) => getJson(`/api/geojson_lulc/${year}`),
    geojsonEncroachment: (y1, y2) => getJson(`/api/geojson_encroachment/${y1}/${y2}`),
    projection: (yearsAhead) => getJson(`/api/projection?years_ahead=${yearsAhead || 10}`),
    // bbox is optional -- when given, validation is scoped to that specific
    // drawn area instead of the whole study area. This is what lets page 4
    // answer "how valid is the app at predicting THIS particular
    // encroachment" for a scoped detection run, not just a fixed
    // whole-area number that doesn't reflect what was actually just run.
    proof: (y1, y2, bbox) => getJson(`/api/proof/${y1}/${y2}`
      + (bbox ? `?min_lon=${bbox.minLon}&min_lat=${bbox.minLat}&max_lon=${bbox.maxLon}&max_lat=${bbox.maxLat}` : "")),
    govtMatch: (year, bbox) => getJson(`/api/proof/govt_match/${year}`
      + (bbox ? `?min_lon=${bbox.minLon}&min_lat=${bbox.minLat}&max_lon=${bbox.maxLon}&max_lat=${bbox.maxLat}` : "")),
    historicalProof: () => getJson(`/api/proof/historical_1995`),
    validationSamples: () => getJson("/api/validation_samples"),
    validationSamplesMeta: () => getJson("/api/validation_samples_meta"),
    reportsList: () => getJson("/api/reports"),

    reviewClusters: () => getJson("/api/review/clusters"),
    reviewSummary: () => getJson("/api/review/summary"),
    reviewSetVerdict: (file, verdict, notes) =>
      postJson("/api/review/verdict", { file, verdict, notes }),
    reviewImageUrl: (filename) => imageUrl(`/api/review/image/${encodeURIComponent(filename)}`),
    reviewExportUrl: () => imageUrl("/api/review/export"),

    // bbox is the area drawn on the map. It used not to be sent at all, so a
    // drawn selection had no effect on what detection actually analysed.
    startDetect: (yearFrom, yearTo, retrain, bbox) =>
      postJson("/api/detect", {
        year_from: yearFrom, year_to: yearTo, retrain,
        min_lon: bbox ? bbox.minLon : null, min_lat: bbox ? bbox.minLat : null,
        max_lon: bbox ? bbox.maxLon : null, max_lat: bbox ? bbox.maxLat : null,
      }),
    cancelDetect: () => postJson("/api/detect/cancel"),
    debugThreads: () => getJson("/api/debug/threads"),
    detectStream: (onMessage, onEnd) => sse("/api/detect/stream", onMessage, onEnd),

    chat: (message) => postJson("/api/chat", { message }),
    chatStream: (message, onToken, onEnd) => {
      // POST-based streaming isn't natively EventSource-able; use fetch + ReadableStream.
      return fetch(BASE + "/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      }).then(async (res) => {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split("\n\n");
          buffer = parts.pop();
          for (const part of parts) {
            if (part.startsWith("event: end")) {
              onEnd && onEnd();
              return;
            }
            const line = part.split("\n").find((l) => l.startsWith("data: "));
            if (line) {
              const data = JSON.parse(line.slice(6));
              if (data.token) onToken(data.token);
            }
          }
        }
        onEnd && onEnd();
      });
    },

    // bbox is optional -- when given, the report documents that specific
    // drawn area instead of the whole study area.
    generateReport: (title, yearFrom, yearTo, bbox) =>
      postJson("/api/report", {
        title, year_from: yearFrom, year_to: yearTo,
        ...(bbox ? { min_lon: bbox.minLon, min_lat: bbox.minLat, max_lon: bbox.maxLon, max_lat: bbox.maxLat } : {}),
      }),
    reportUrl: (filename) => imageUrl(`/api/report/${filename}`),

    predictionImageUrl: (year) => imageUrl(`/api/prediction/${year}`),
    changemapImageUrl: (year) => imageUrl(`/api/changemap/${year}`),
    gradcamImageUrl: (idx) => imageUrl(`/api/xai/gradcam/${idx}`),
    shapImageUrl: () => imageUrl("/api/xai/shap"),
    validationSampleUrl: (filename) => imageUrl(`/api/validation_samples/${filename}`),

    gestureStart: () => postJson("/api/gesture/start"),
    gestureStop: () => postJson("/api/gesture/stop"),
    gestureStream: (onEvent, onEnd) => sse("/api/gesture/stream", onEvent, onEnd),
    gestureVideoUrl: () => imageUrl("/api/gesture/video"),
  };
})();
