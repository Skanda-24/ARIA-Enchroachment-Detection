// ARIA — page 3: Before vs After & Mapping. Locked behind a completed
// detection run (see gate.js) since it shows THIS run's result, not a
// static dataset. Four timeframe modes (Current / Before / Split /
// Future) x three mapping layers (LULC Baseline / Encroachment /
// Urbanization), plus per-layer stats+trend and an impact section.
(function () {
  let map, mapBefore, mapAfter, overlayLayer, overlayLayerBefore, overlayLayerAfter;
  let currentYear = config_year_end();
  let mode = "current";      // current | before | split | future
  let layer = "lulc";        // lulc | encroachment | urbanization
  let layerChart = null, futureChart = null, compositionChart = null;
  // Persistent across renders on purpose -- see renderSingle's comment.
  const singleRef = {}, beforeRef = {}, afterRef = {};

  // ---- Karnataka statewide (100 m) ----------------------------------
  // Deliberately a separate SCOPE, not another "layer": it is a different
  // method (two published land-cover products, no trained model), a
  // different resolution (100 m vs 10 m) and a different evidence basis.
  // Presenting it as just another layer of the watershed analysis would
  // imply the trained model produced it, which it did not.
  // Karnataka IS the analysis now. The old watershed scope has been removed
  // -- keeping a toggle implied the app had two competing answers, when it
  // has one: the whole state.
  let scope = "karnataka";
  let kMap = null, kBoundary = null, kChangeChart = null, kProjChart = null;
  const kRef = {};
  let kLoaded = false;


  async function renderKarnataka() {
    if (!kMap) {
      kMap = L.map("karnataka-map").setView([15.0, 76.0], 7);
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        { attribution: "Esri World Imagery" }).addTo(kMap);
    }
    setTimeout(() => kMap.invalidateSize(), 150);
    if (kLoaded) return;

    try {
      const [stats, geo, proj] = await Promise.all([
        ariaApi.karnatakaStats(),
        ariaApi.karnatakaGeojson("change"),
        ariaApi.karnatakaProjection(10),
      ]);
      const num = (v) => Number(v || 0).toLocaleString(undefined, { maximumFractionDigits: 0 });

      // ---- map. Encroachment is drawn LAST, thickest and brightest so it
      // is unmissable: at statewide zoom an encroachment patch is only a
      // few pixels, and with the same styling as the far larger legal-
      // conversion areas it was effectively invisible (reported directly:
      // "encroachment, highlight its not visible properly").
      if (kRef.layer) kMap.removeLayer(kRef.layer);
      const order = { "-1": 3, "-2": 1, "1": 2 };
      const feats = [...(geo.features || [])].sort(
        (a, b) => (order[String(a.properties.class_id)] || 0) - (order[String(b.properties.class_id)] || 0));
      kRef.layer = L.geoJSON({ type: "FeatureCollection", features: feats }, {
        style: (f) => {
          const v = f.properties.class_id;
          if (v === -1) return { color: "#ff2d2d", weight: 2.5, opacity: 1, fillColor: "#ff2d2d", fillOpacity: 0.95 };
          if (v === -2) return { color: "#eab308", weight: 0, fillColor: "#eab308", fillOpacity: 0.35 };
          if (v > 0)    return { color: "#22c55e", weight: 0, fillColor: "#22c55e", fillOpacity: 0.35 };
          return { weight: 0, fillOpacity: 0 };
        },
        onEachFeature: (f, lyr) => {
          const v = f.properties.class_id;
          const label = v === -1
            ? "<b style='color:#ff2d2d'>ILLEGAL ENCROACHMENT</b><br>This land was classified River/Forest/Wetland in the Roy et al. 1995 survey and is classified Built-up in ESA WorldCover 2021.<br><i>Two independent published datasets, directional disagreement.</i>"
            : v === -2
            ? "<b style='color:#eab308'>Legal land conversion</b><br>Agricultural in 1995 → Built-up now. Normal, legal urban growth via India's NA process. Not encroachment."
            : "<b style='color:#22c55e'>Restored to natural cover</b><br>Built-up in 1995 → natural land cover now.";
          lyr.bindPopup(label);
        },
      }).addTo(kMap);

      // Real state boundary outline, so it is obvious this is the whole state.
      if (!kBoundary) {
        try {
          const b = await fetch(ariaApi.base + "/api/karnataka/boundary").then((r) => r.json());
          kBoundary = L.geoJSON(b, { style: { color: "#c026d3", weight: 2, dashArray: "6 4", fill: false } }).addTo(kMap);
          kMap.fitBounds(kBoundary.getBounds());
        } catch { /* boundary endpoint optional */ }
      }

      // ---- stat cards
      document.getElementById("karnataka-stat-cards").innerHTML = `
        <div class="glass-card stat-card alert"><div class="value">${num(stats.encroachment_ha)}</div>
          <div class="label">Illegal Encroachment</div><div class="sub">ha, statewide 1995→2021</div></div>
        <div class="glass-card stat-card"><div class="value" style="color:var(--yellow)">${num(stats.land_conversion_ha)}</div>
          <div class="label">Legal Conversion</div><div class="sub">agri→urban (ha), not encroachment</div></div>
        <div class="glass-card stat-card"><div class="value" style="color:var(--green)">${num(stats.restored_ha)}</div>
          <div class="label">Restored to Natural</div><div class="sub">ha — counter-evidence</div></div>
        <div class="glass-card stat-card"><div class="value">${num(stats.analysed_ha)}</div>
          <div class="label">Area Analysed</div><div class="sub">ha, clipped to real state boundary</div></div>`;

      // ---- what happened
      if (kChangeChart) kChangeChart.destroy();
      kChangeChart = new Chart(document.getElementById("karnataka-change-chart"), {
        type: "bar",
        data: {
          labels: ["Illegal encroachment", "Legal conversion", "Restored"],
          datasets: [{ label: "hectares",
            data: [stats.encroachment_ha, stats.land_conversion_ha, stats.restored_ha],
            backgroundColor: ["#ff2d2d", "#eab308", "#22c55e"] }],
        },
        options: { responsive: true, plugins: { legend: { display: false } },
                   scales: { x: { ticks: { color: "#9a9aa2" } }, y: { ticks: { color: "#9a9aa2" } } } },
      });

      // ---- what will happen
      document.getElementById("karnataka-projection-disclaimer").textContent = proj.disclaimer || "";
      if (proj.available) {
        if (kProjChart) kProjChart.destroy();
        kProjChart = new Chart(document.getElementById("karnataka-projection-chart"), {
          type: "line",
          data: {
            labels: [stats.baseline_year, stats.current_year, ...proj.years],
            datasets: [
              { label: "Measured", data: [0, stats.encroachment_ha, ...proj.years.map(() => null)],
                borderColor: "#22d3ee", backgroundColor: "transparent", spanGaps: false },
              { label: "Projected (no evidence)",
                data: [null, stats.encroachment_ha, ...proj.encroachment_ha],
                borderColor: "#fb923c", borderDash: [6, 4], backgroundColor: "transparent" },
            ],
          },
          options: { responsive: true, plugins: { legend: { labels: { color: "#c7c7cf" } } },
                     scales: { x: { ticks: { color: "#9a9aa2" } }, y: { ticks: { color: "#9a9aa2" } } } },
        });
      }

      // Section titles carry the year range they actually describe. They were
      // hardcoded "1995 → 2021", so every other selectable range was labelled
      // with a comparison it wasn't.
      const yrLabel = `${stats.baseline_year} → ${stats.current_year}`;
      ["karnataka-map-years", "karnataka-happened-years"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.textContent = stats.projection
          ? `${yrLabel} measured · ${stats.projection.projected_year} predicted`
          : yrLabel;
      });

      // ---- the proof (this is the answer to "how do you know?")
      document.getElementById("karnataka-method").innerHTML = `
        <p class="sub">${stats.method}</p>
        <table style="margin-top:8px">
          <thead><tr><th>Epoch</th><th>Dataset</th><th>Published accuracy</th></tr></thead>
          <tbody>
            <tr><td><b>${stats.baseline_year} (before)</b></td>
                <td class="sub">${(stats.evidence?.baseline?.citation) || stats.citations.baseline}</td>
                <td>${(stats.evidence?.baseline?.accuracy) || "—"}</td></tr>
            <tr><td><b>${stats.current_year} (after)</b></td>
                <td class="sub">${(stats.evidence?.current?.citation) || stats.citations.current}</td>
                <td>${(stats.evidence?.current?.accuracy) || "—"}</td></tr>
            ${stats.projection ? `
            <tr><td><b style="color:var(--orange)">${stats.projection.projected_year} (predicted)</b></td>
                <td class="sub">No satellite classification exists for this year.
                    ${stats.projection.method}, anchored to the measured
                    ${stats.projection.measured_from_year}–${stats.projection.measured_to_year} rate.</td>
                <td style="color:var(--orange)">Not measured</td></tr>` : ""}
          </tbody>
        </table>
        <p class="sub" style="margin-top:8px">Boundary: ${stats.boundary_source}. Grid:
        ${stats.grid[0]}×${stats.grid[1]} at ${stats.resolution_m} m (${stats.pixel_ha} ha/pixel).
        Neither dataset is produced by this project — both are third-party, peer-reviewed and citable,
        which is precisely what makes this checkable by someone else.</p>`;

      document.getElementById("karnataka-limitations").innerHTML =
        (stats.limitations || []).map((l) => `<li style="margin-bottom:6px">${l}</li>`).join("");

      kLoaded = true;
    } catch (e) {
      document.getElementById("karnataka-stat-cards").innerHTML =
        `<div class="sub">Statewide layer unavailable: ${e.message}</div>`;
    }
  }

  // Real diagnostic 2026-07-31: this page was reported as "too simple" --
  // tabs and a map with no explanation of what each one actually shows, and
  // exactly one trend line with no other graph. These two maps are the fix
  // for "what does each mapping mean": genuine, specific descriptions of the
  // real methodology behind each mode/layer, not generic labels.
  const MODE_EXPLAINERS = {
    current: "Shows the model's classification for the year selected on the slider above, straight from that year's satellite scene.",
    before: "The fixed 1995 baseline every other year in this system is compared against — this is the reference state, not a prediction.",
    split: "1995 and the selected year side by side on two independent maps, so the change is visible directly rather than inferred from numbers.",
    future: "A statistical trend extrapolation from the 32 validated real years — NOT a new detection run. No satellite imagery exists for these years, so this carries no government or physical confirmation; shown for planning context only.",
  };
  const LAYER_EXPLAINERS = {
    lulc: "The classified 1995 land cover, pixel by pixel, from the U-Net segmentation — this is the reference land cover every encroachment figure in this app is measured against, not a live/current map.",
    encroachment: "Only pixels that were River/Water, Forest, or Wetland in 1995 and are Urban/Built-up now, PLUS new construction inside the river's legal no-build buffer. Colour shows evidence status: red = independently validated, amber = the model's claim but unconfirmed by any independent source (excluded from the headline total), yellow = legal land conversion (not encroachment), green = reverted to natural cover.",
    urbanization: "Every pixel classified Urban/Built-up in the selected year, regardless of what it was in 1995 or whether that change was legal. This is broader than the Encroachment layer on purpose — urbanization includes normal, legal city growth; encroachment is the illegal subset of it.",
  };

  function updateExplainers() {
    document.getElementById("timeline-mode-explainer").textContent = MODE_EXPLAINERS[mode] || "";
    document.getElementById("timeline-layer-explainer").textContent = LAYER_EXPLAINERS[layer] || "";
  }

  function config_year_end() { return 2026; } // matches backend config.YEAR_END; overwritten by real stats on load

  function colorForClass(id) {
    return { 1: "#3b82f6", 2: "#166534", 3: "#eab308", 4: "#06b6d4", 5: "#ef4444" }[id] || "#555";
  }

  function initMaps() {
    // Lets the hand-cursor's pinch gesture (cursor.js) zoom whichever map is
    // actually visible right now, without cursor.js needing to know about
    // every page's map variable names.
    window.ariaActiveLeafletMap = () => {
      if (mode === "split") return mapAfter || mapBefore;
      return map;
    };
    if (!map) {
      map = L.map("timeline-map").setView([12.97, 77.5], 9);
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        { attribution: "Esri World Imagery" }).addTo(map);
      map.on("click", onMapClick);
    }
    if (!mapBefore) {
      mapBefore = L.map("timeline-map-before").setView([12.97, 77.5], 8);
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        { attribution: "Esri" }).addTo(mapBefore);
    }
    if (!mapAfter) {
      mapAfter = L.map("timeline-map-after").setView([12.97, 77.5], 8);
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        { attribution: "Esri" }).addTo(mapAfter);
    }
  }

  async function onMapClick(e) {
    try {
      const hist = await ariaApi.pixelHistory(e.latlng.lat, e.latlng.lng);
      const rows = hist.history.map((h) => `${h.year}: ${h.class_name}`).join("<br>");
      L.popup().setLatLng(e.latlng).setContent(`<b>Pixel history</b><br>${rows || "No data"}`).openOn(map);
    } catch (err) {
      toast.error("Pixel history unavailable");
    }
  }

  // Which real endpoint backs each mapping layer. LULC Baseline uses the
  // baseline-year full-class overlay rather than /api/geojson_lulc -- that
  // endpoint requires government SHAPEFILES which this project never has
  // (confirmed: 0 .shp files on disk), so it always 404s. The baseline-year
  // raster overlay is real, already-amplifier-corrected, and shows exactly
  // what "LULC baseline" means here: the classified 1995 land cover.
  async function loadLayer(targetMap, year, overlayRef) {
    if (overlayRef.layer) targetMap.removeLayer(overlayRef.layer);
    try {
      let geo;
      if (layer === "lulc") {
        geo = await ariaApi.geojsonOverlay(1995);
      } else if (layer === "urbanization") {
        geo = await ariaApi.geojsonOverlay(year);
        geo = { ...geo, features: geo.features.filter((f) => f.properties.class_id === 5) };
      } else {
        geo = await ariaApi.geojsonEncroachment(1995, year);
      }
      overlayRef.layer = L.geoJSON(geo, {
        style: (f) => {
          if (layer === "encroachment") {
            // Change-map codes (see change_detection.compare_to_baseline):
            //  -1 validated illegal encroachment  -3 flagged but unconfirmed
            //  -2 legal agri->urban conversion    +1 restored to natural
            // Darkened 2026-08-01 (reported live: "colours are light and
            // invisible" against the satellite basemap) -- weight:0 meant NO
            // outline at all, so a fill alone at 0.5-0.68 opacity read as a
            // faint tint over busy imagery. Every encroachment-relevant class
            // now gets a real dark stroke plus a deeper, more saturated fill;
            // only "unchanged" (v===0) stays understated on purpose, since
            // drawing 90%+ of the map at full strength would bury the
            // signal it's supposed to highlight.
            const v = f.properties.class_id ?? f.properties.value;
            const col = v === -1 ? "#dc2626"    // deep red    = validated
                      : v === -3 ? "#d97706"    // deep amber  = unconfirmed
                      : v === -2 ? "#ca8a04"    // deep yellow = legal conversion
                      : v > 0 ? "#15803d"       // deep green  = restored
                      : "#333";
            const strokeCol = v === -1 ? "#7f1d1d"
                             : v === -3 ? "#78350f"
                             : v === -2 ? "#713f12"
                             : v > 0 ? "#14532d"
                             : "#222";
            return { color: strokeCol, weight: v === 0 ? 0 : 1.5, opacity: v === 0 ? 0 : 0.9,
                     fillColor: col, fillOpacity: v === 0 ? 0.04 : (v === -3 ? 0.62 : 0.82) };
          }
          if (layer === "urbanization") {
            return { color: "#7f1d1d", weight: 1, opacity: 0.8, fillColor: "#dc2626", fillOpacity: 0.75 };
          }
          return { color: "#111", weight: 0.5, opacity: 0.5,
                   fillColor: colorForClass(f.properties.class_id), fillOpacity: 0.6 };
        },
        onEachFeature: (f, lyr) => {
          if (layer !== "encroachment") return;
          const v = f.properties.class_id ?? f.properties.value;
          const ha = f.properties.approx_area_ha;
          const haLine = (typeof ha === "number")
            ? `<div class="sub" style="margin-top:4px">~${ha.toLocaleString()} ha (approximate, from this
               simplified map shape -- see page 4 for the authoritative pixel-counted total)</div>`
            : "";
          const label = v === -1 ? `<b style='color:#dc2626'>Validated illegal encroachment</b><br>
                Independently corroborated by real government/scientific data at the 10&nbsp;m standard.${haLine}`
                      : v === -3 ? `<b style='color:#d97706'>Flagged but UNCONFIRMED</b><br>
                The model claims encroachment here, but no independent source corroborates it. Excluded
                from the headline total.${haLine}`
                      : v === -2 ? `<b style='color:#ca8a04'>Legal land conversion</b><br>
                Agricultural&rarr;Urban via India's standard NA process. Not encroachment.${haLine}`
                      : v > 0 ? `<b style='color:#15803d'>Restored to natural cover</b><br>
                Built-up in 1995, natural land cover again now.${haLine}`
                      : null;
          if (label) lyr.bindPopup(label);
        },
      }).addTo(targetMap);
    } catch (e) { /* no data for this year/layer yet */ }
  }

  function updateLegend() {
    const el = document.getElementById("timeline-legend");
    if (layer === "lulc") {
      el.textContent = "Blue = Water | Dark Green = Forest | Yellow = Agriculture | Cyan = Wetland | Red = Urban. Click the map for pixel history.";
    } else if (layer === "encroachment") {
      el.innerHTML = `<span style="color:#dc2626">■</span> Validated illegal encroachment &nbsp;
        <span style="color:#d97706">■</span> Flagged but unconfirmed (excluded from headline) &nbsp;
        <span style="color:#ca8a04">■</span> Legal land conversion &nbsp;
        <span style="color:#15803d">■</span> Restored to natural &nbsp;
        <span style="color:#666">■</span> Unchanged &nbsp;— click any coloured area for its evidence
        status and approximate hectares.`;
    } else {
      el.textContent = "Dark red = Urban/Built-up footprint for the selected year. Click any area for its approximate hectares.";
    }
  }

  async function renderSingle() {
    initMaps();
    setTimeout(() => map.invalidateSize(), 150);
    const year = mode === "before" ? 1995 : currentYear;
    document.getElementById("timeline-current-controls").style.display = mode === "before" ? "none" : "flex";
    if (mode !== "before") document.getElementById("timeline-year-label").textContent = year;
    // REAL BUG fixed 2026-07-31: these used to be fresh `{}` objects created
    // per call, so loadLayer's `if (overlayRef.layer) removeLayer(...)` guard
    // was ALWAYS false and the previous overlay was never removed -- every
    // layer/year switch stacked another polygon set on top of the last one.
    // Reported live as "what does this mean": an Encroachment Mapping view
    // still showing the yellow/red LULC overlay underneath it. The refs must
    // PERSIST across calls for that removal to ever fire.
    await loadLayer(map, year, singleRef);
    overlayLayer = singleRef.layer;
    updateLegend();
  }

  async function renderSplit() {
    initMaps();
    setTimeout(() => { mapBefore.invalidateSize(); mapAfter.invalidateSize(); }, 150);
    document.getElementById("timeline-split-after-label").textContent = String(currentYear);
    await Promise.all([loadLayer(mapBefore, 1995, beforeRef), loadLayer(mapAfter, currentYear, afterRef)]);
    overlayLayerBefore = beforeRef.layer;
    overlayLayerAfter = afterRef.layer;
  }

  async function renderFuture() {
    try {
      const proj = await ariaApi.projection(10);
      document.getElementById("timeline-future-disclaimer").textContent = proj.disclaimer;
      const key = layer === "lulc" ? "river_ha_validated"
                : layer === "urbanization" ? "land_conversion_ha"
                : "encroachment_ha_validated";
      const series = proj.series[key];
      if (!series) {
        document.getElementById("timeline-future-disclaimer").textContent += " (No stable trend to project for this layer.)";
        return;
      }
      const labels = [...proj.historical_years, ...proj.future_years];
      const rows = await ariaApi.stats();
      const histVals = proj.historical_years.map((y) => {
        const r = rows.find((rr) => rr.year === y);
        return r ? r[key] ?? null : null;
      });
      const projVals = new Array(proj.historical_years.length).fill(null).concat(series.projection_ha);
      const lower = new Array(proj.historical_years.length).fill(null).concat(series.lower_95_ha);
      const upper = new Array(proj.historical_years.length).fill(null).concat(series.upper_95_ha);

      if (futureChart) futureChart.destroy();
      futureChart = new Chart(document.getElementById("timeline-future-chart"), {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Historical (validated)", data: histVals, borderColor: "#22d3ee", backgroundColor: "transparent", spanGaps: false },
            { label: "Projected (unvalidated)", data: projVals, borderColor: "#fb923c", borderDash: [6, 4], backgroundColor: "transparent" },
            { label: "95% band (upper)", data: upper, borderColor: "rgba(251,146,60,0.25)", backgroundColor: "transparent", pointRadius: 0 },
            { label: "95% band (lower)", data: lower, borderColor: "rgba(251,146,60,0.25)", backgroundColor: "rgba(251,146,60,0.08)", fill: "-1", pointRadius: 0 },
          ],
        },
        options: { responsive: true, plugins: { legend: { labels: { color: "#c7c7cf" } } },
                   scales: { x: { ticks: { color: "#9a9aa2" } }, y: { ticks: { color: "#9a9aa2" } } } },
      });
    } catch (e) {
      document.getElementById("timeline-future-disclaimer").textContent = "Projection unavailable: " + e.message;
    }
  }

  // First year with a real, non-baseline row -- used as the "then" side of
  // the composition-change comparison chart. Not hardcoded to 1996: if a
  // narrower detection run ever changes which years exist, this still finds
  // the genuine earliest one instead of silently comparing against nothing.
  function firstRealYear(rows) {
    return rows.find((r) => r.year !== rows[0].year) || rows[0];
  }

  const STATS_EXPLAINERS = {
    lulc: "Real pixel count over the 1995 baseline raster itself -- the actual land-cover extent, not an encroachment figure (see the note above).",
    encroachment: `Figures for ${new Date().getFullYear() <= 2026 ? "the latest processed year" : "the latest year"} — validated is independently corroborated, unconfirmed is disclosed but excluded from the headline total.`,
    urbanization: "All legal Agricultural→Urban land conversion for the latest year — this is normal city growth, not encroachment, split by whether government data corroborates it.",
  };

  async function loadLayerStats() {
    try {
      const rows = await ariaApi.stats();
      if (!rows.length) return;
      const r = rows[rows.length - 1];
      const early = firstRealYear(rows);
      const cards = document.getElementById("timeline-layer-stats");
      const num = (v) => (typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "—");
      document.getElementById("timeline-layer-stats-explainer").textContent = STATS_EXPLAINERS[layer] || "";
      if (layer === "lulc") {
        // REAL BUG fixed 2026-07-31: this used to read river_ha/forest_ha/etc
        // from rows[rows.length-1] (the LATEST year) and label it "(ha,
        // 1995)". Those columns are an ENCROACHMENT metric -- hectares of
        // 1995-classified X that had become Urban by that later year -- not
        // a land-cover extent, so the card was showing (e.g.) 2026's
        // encroachment total mislabelled as "how much river existed in
        // 1995". baseline_class_areas() computes the actual thing the label
        // claims: a real pixel count over the 1995 raster itself.
        try {
          const b = await ariaApi.baselineClassAreas();
          cards.innerHTML = `
            <div class="glass-card stat-card"><div class="value">${num(b.river_ha)}</div><div class="label">River (ha, 1995)</div></div>
            <div class="glass-card stat-card"><div class="value">${num(b.forest_ha)}</div><div class="label">Forest (ha, 1995)</div></div>
            <div class="glass-card stat-card"><div class="value">${num(b.agri_ha)}</div><div class="label">Agricultural (ha, 1995)</div></div>
            <div class="glass-card stat-card"><div class="value">${num(b.wetland_ha)}</div><div class="label">Wetland (ha, 1995)</div></div>`;
        } catch (e) {
          cards.innerHTML = `<div class="sub">Could not load 1995 land-cover extent: ${e.message}</div>`;
        }
      } else if (layer === "encroachment") {
        cards.innerHTML = `
          <div class="glass-card stat-card alert"><div class="value">${num(r.encroachment_ha_validated)}</div><div class="label">Validated Encroachment (ha)</div></div>
          <div class="glass-card stat-card"><div class="value">${num(r.encroachment_ha_unconfirmed)}</div><div class="label">Unconfirmed (ha)</div></div>
          <div class="glass-card stat-card"><div class="value">${num(r.river_buffer_violation_ha)}</div><div class="label">Buffer Violations (ha)</div></div>
          <div class="glass-card stat-card"><div class="value">${num(r.land_conversion_ha)}</div><div class="label">Legal Conversion (ha)</div></div>`;
      } else {
        cards.innerHTML = `
          <div class="glass-card stat-card"><div class="value">${num(r.land_conversion_ha)}</div><div class="label">Total Urbanized (ha, legal)</div></div>
          <div class="glass-card stat-card"><div class="value">${num(r.land_conversion_ha_validated)}</div><div class="label">Government-confirmed built (ha)</div></div>
          <div class="glass-card stat-card"><div class="value">${num(r.land_conversion_ha_unconfirmed)}</div><div class="label">Still unconfirmed (ha)</div></div>
          <div class="glass-card stat-card"><div class="value">${r.year}</div><div class="label">Latest Year</div></div>`;
      }

      // ---- Chart 1: 32-year trend, upgraded from a single raw line -----
      // REAL BUG this replaces: the old version plotted "river_ha" for the
      // lulc layer under a chart titled "32-Year Trend for This Layer" --
      // river_ha is an encroachment count, not a land-cover extent, so a
      // rising line there read as "river area growing over time", backwards
      // from the truth. Each layer now plots the metrics that actually
      // change year over year, stacked so validated vs unconfirmed (the
      // thing a reviewer actually wants to see trend) is visible directly.
      const labels = rows.map((rr) => rr.year);
      const chart1Title = document.getElementById("timeline-chart1-title");
      const chart1Exp = document.getElementById("timeline-chart1-explainer");
      let datasets1;
      if (layer === "lulc") {
        chart1Title.textContent = "River & Forest — Cumulative Encroachment Since 1995";
        chart1Exp.textContent = "Hectares of 1995 River/Forest that had become Urban by each year, independently validated. This is the real year-over-year change; the static cards above are the fixed 1995 starting point.";
        datasets1 = [
          { label: "River validated (ha)", data: rows.map((rr) => rr.river_ha_validated ?? 0), borderColor: "#3b82f6", backgroundColor: "rgba(59,130,246,0.12)", fill: true, tension: 0.2 },
          { label: "Forest validated (ha)", data: rows.map((rr) => rr.forest_ha_validated ?? 0), borderColor: "#166534", backgroundColor: "rgba(22,101,52,0.12)", fill: true, tension: 0.2 },
        ];
      } else if (layer === "encroachment") {
        chart1Title.textContent = "32-Year Trend — Validated vs Unconfirmed Encroachment";
        chart1Exp.textContent = "Stacked so the total height is everything the model claimed; the split shows how much of that claim independent evidence actually corroborates each year.";
        datasets1 = [
          { label: "Validated (ha)", data: rows.map((rr) => rr.encroachment_ha_validated ?? 0), borderColor: "#ef4444", backgroundColor: "rgba(239,68,68,0.35)", fill: true, stack: "s" },
          { label: "Unconfirmed (ha)", data: rows.map((rr) => rr.encroachment_ha_unconfirmed ?? 0), borderColor: "#f59e0b", backgroundColor: "rgba(245,158,11,0.35)", fill: true, stack: "s" },
        ];
      } else {
        chart1Title.textContent = "32-Year Trend — Legal Land Conversion";
        chart1Exp.textContent = "Total Agricultural→Urban conversion, split by whether government data corroborates it. This is legal city growth, tracked separately from the Encroachment layer.";
        datasets1 = [
          { label: "Government-confirmed (ha)", data: rows.map((rr) => rr.land_conversion_ha_validated ?? 0), borderColor: "#eab308", backgroundColor: "rgba(234,179,8,0.35)", fill: true, stack: "s" },
          { label: "Unconfirmed (ha)", data: rows.map((rr) => rr.land_conversion_ha_unconfirmed ?? 0), borderColor: "#a16207", backgroundColor: "rgba(161,98,7,0.35)", fill: true, stack: "s" },
        ];
      }
      if (layerChart) layerChart.destroy();
      layerChart = new Chart(document.getElementById("timeline-layer-chart"), {
        type: "line",
        data: { labels, datasets: datasets1 },
        options: { responsive: true, interaction: { mode: "index", intersect: false },
                   plugins: { legend: { labels: { color: "#c7c7cf" } } },
                   scales: { x: { ticks: { color: "#9a9aa2" } },
                             y: { ticks: { color: "#9a9aa2" }, stacked: layer !== "lulc" } } },
      });

      // ---- Chart 2: earliest-real-year vs latest-year comparison ----
      // Genuinely new information, not just a restyled trend line: a direct
      // "then vs now" bar comparison over the full study period, using
      // fields already computed and verified elsewhere in the app.
      const chart2Exp = document.getElementById("timeline-chart2-explainer");
      document.getElementById("timeline-chart2-title").textContent = `${early.year} vs ${r.year} — Composition Change`;
      let compLabels, compEarly, compLate;
      if (layer === "lulc") {
        chart2Exp.textContent = "Validated encroachment into each protected class, compared between the earliest and latest processed years.";
        compLabels = ["River validated", "Forest validated", "River buffer viol.", "Wetland buffer viol."];
        compEarly = [early.river_ha_validated, early.forest_ha_validated, early.river_buffer_violation_ha, early.wetland_buffer_violation_ha];
        compLate = [r.river_ha_validated, r.forest_ha_validated, r.river_buffer_violation_ha, r.wetland_buffer_violation_ha];
      } else if (layer === "encroachment") {
        chart2Exp.textContent = "The full encroachment breakdown, then vs now -- shows both how much the claim has grown AND how much better-corroborated it has become.";
        compLabels = ["Validated", "Unconfirmed", "Confirmed NOT encroachment"];
        compEarly = [early.encroachment_ha_validated, early.encroachment_ha_unconfirmed, early.confirmed_not_encroachment_ha];
        compLate = [r.encroachment_ha_validated, r.encroachment_ha_unconfirmed, r.confirmed_not_encroachment_ha];
      } else {
        chart2Exp.textContent = "Legal land conversion, then vs now, split by government corroboration.";
        compLabels = ["Total conversion", "Government-confirmed", "Unconfirmed"];
        compEarly = [early.land_conversion_ha, early.land_conversion_ha_validated, early.land_conversion_ha_unconfirmed];
        compLate = [r.land_conversion_ha, r.land_conversion_ha_validated, r.land_conversion_ha_unconfirmed];
      }
      if (compositionChart) compositionChart.destroy();
      compositionChart = new Chart(document.getElementById("timeline-composition-chart"), {
        type: "bar",
        data: { labels: compLabels, datasets: [
          { label: `${early.year}`, data: compEarly.map((v) => v ?? 0), backgroundColor: "rgba(147,160,194,0.55)" },
          { label: `${r.year}`, data: compLate.map((v) => v ?? 0), backgroundColor: "#c026d3" },
        ] },
        options: { responsive: true, plugins: { legend: { labels: { color: "#c7c7cf" } } },
                   scales: { x: { ticks: { color: "#9a9aa2" } }, y: { ticks: { color: "#9a9aa2" } } } },
      });

      // ---- Impact of Encroachment: expanded from 3 cards to 5 ----
      // The 2 new cards are real, computed SCALE context (what fraction of
      // the entire 1995 class this represents) rather than a restated
      // hectare figure -- genuinely new information, and still traceable to
      // real numbers only (baselineClassAreas + the validated totals above).
      const impact = document.getElementById("timeline-impact-cards");
      const buffer = r.river_buffer_violation_ha ?? 0;
      const forestLoss = r.forest_ha_validated ?? 0;
      const riverLoss = r.river_ha_validated ?? 0;
      impact.innerHTML = `
        <div class="glass-card"><div class="section-title" style="font-size:12px">Flood &amp; drainage risk</div>
          <div class="sub"><b style="color:var(--red)">${num(buffer)} ha</b> of construction sits within the river's 30m no-build buffer — a direct real-world flood/drainage risk indicator, not a projection.</div></div>
        <div class="glass-card"><div class="section-title" style="font-size:12px">Habitat &amp; canopy loss</div>
          <div class="sub"><b style="color:var(--red)">${num(forestLoss)} ha</b> of government/historically-confirmed forest converted to built-up land.</div></div>
        <div class="glass-card"><div class="section-title" style="font-size:12px">Water body loss</div>
          <div class="sub"><b style="color:var(--red)">${num(riverLoss)} ha</b> of independently confirmed river/water converted to built-up land.</div></div>`;

      const impact2 = document.getElementById("timeline-impact-cards-2");
      try {
        const b = await ariaApi.baselineClassAreas();
        const riverPct = b.river_ha ? (riverLoss / b.river_ha) * 100 : null;
        const forestPct = b.forest_ha ? (forestLoss / b.forest_ha) * 100 : null;
        impact2.innerHTML = `
          <div class="glass-card"><div class="section-title" style="font-size:12px">Scale — River</div>
            <div class="sub">${riverPct === null ? "n/a" : `<b style="color:var(--red)">${riverPct.toFixed(2)}%</b> of all 1995 river area (${num(b.river_ha)} ha total) has been independently confirmed lost to urban construction.`}</div></div>
          <div class="glass-card"><div class="section-title" style="font-size:12px">Scale — Forest</div>
            <div class="sub">${forestPct === null ? "n/a" : `<b style="color:var(--red)">${forestPct.toFixed(2)}%</b> of all 1995 forest area (${num(b.forest_ha)} ha total) has been independently confirmed lost to urban construction.`}</div></div>`;
      } catch (e) {
        impact2.innerHTML = `<div class="sub">Scale context unavailable: ${e.message}</div>`;
      }
    } catch (e) {
      console.error("[timeline] loadLayerStats failed:", e);
    }
  }

  function setActiveTab(container, selector, val) {
    container.querySelectorAll(selector).forEach((b) => b.classList.toggle("active", b.dataset.mode === val || b.dataset.layer === val));
  }

  // REVERTED 2026-08-01: the watershed pipeline (trained model, real 1995-2026
  // series, real government validation) is the primary scope again -- see
  // detect.js's header comment. The Karnataka statewide screening layer stays
  // in the codebase (its endpoints and render function are untouched) but is
  // no longer shown by default; only the run banner and the watershed's own
  // cards are visible now. HIDDEN, not deleted, in case it's ever wanted again.
  const HIDDEN_BY_DEFAULT = new Set(["timeline-karnataka-view"]);

  async function renderAll() {
    [...document.getElementById("page-timeline").children].forEach((el) => {
      el.style.display = HIDDEN_BY_DEFAULT.has(el.id) ? "none" : "";
    });
    document.getElementById("timeline-timeframe-card").style.display = "";

    updateExplainers();
    updateLegend();
    if (mode === "current" || mode === "before") await renderSingle();
    else if (mode === "split") await renderSplit();
    else if (mode === "future") await renderFuture();
    await loadLayerStats();

    // Toggle which of the 4 per-mode view containers is visible.
    document.getElementById("timeline-single-view").style.display = (mode === "current" || mode === "before") ? "" : "none";
    document.getElementById("timeline-split-view").style.display = mode === "split" ? "" : "none";
    document.getElementById("timeline-future-view").style.display = mode === "future" ? "" : "none";
  }

  function render() {
    ariaGate.guard("page-timeline", "timeline-run-banner", renderAll);
  }

  document.addEventListener("DOMContentLoaded", () => {
    const slider = document.getElementById("timeline-year-slider");
    slider.addEventListener("input", () => {
      currentYear = parseInt(slider.value, 10);
      document.getElementById("timeline-year-label").textContent = currentYear;
      if (mode === "current") renderSingle();
    });

    // Scope tabs are NOT gated on hasRunDetection: the statewide layer is
    // prebuilt from published datasets and does not depend on this session
    // having run the watershed pipeline.
    const scopeTabsEl = document.getElementById("timeline-scope-tabs");
    if (scopeTabsEl) scopeTabsEl.addEventListener("click", (e) => {
      const btn = e.target.closest(".scope-tab");
      if (!btn) return;
      scope = btn.dataset.scope;
      document.querySelectorAll("#timeline-scope-tabs .scope-tab")
        .forEach((b) => b.classList.toggle("active", b.dataset.scope === scope));
      renderAll();
    });

    // NOT gated on ariaApp.hasRunDetection(): that's an in-memory session
    // flag that resets on reload, and gate.js already decides whether this
    // page is visible at all (using real on-disk data, not the session
    // flag). Once the page is showing, tab clicks must work regardless of
    // whether THIS session ran detection -- gating them here too silently
    // no-op'd every tab click after a fresh app start.
    document.getElementById("timeline-mode-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".mode-tab");
      if (!btn) return;
      mode = btn.dataset.mode;
      setActiveTab(document.getElementById("timeline-mode-tabs"), ".mode-tab", mode);
      renderAll();
    });
    document.getElementById("timeline-layer-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".layer-tab");
      if (!btn) return;
      layer = btn.dataset.layer;
      setActiveTab(document.getElementById("timeline-layer-tabs"), ".layer-tab", layer);
      renderAll();
    });
  });

  window.addEventListener("aria:page-shown", (e) => {
    if (e.detail.page === "timeline") render();
  });
  // If detection completes WHILE the user is sitting on this page, refresh
  // immediately rather than requiring a page revisit.
  window.addEventListener("aria:detection-complete", () => {
    if (document.getElementById("page-timeline").classList.contains("active")) render();
  });
})();
