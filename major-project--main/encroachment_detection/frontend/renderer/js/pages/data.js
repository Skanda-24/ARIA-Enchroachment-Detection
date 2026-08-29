// ARIA — Statistics / Data page.
(function () {
  let barChart, lineChart;

  // encroachment_ha/land_conversion_ha are the correct fields (illegal vs
  // legal, see config.py). Fall back to the legacy total_ha/agri_ha only
  // for stats.json files generated before this split existed.
  function encroached(r) { return r.encroachment_ha ?? r.total_ha ?? 0; }
  function converted(r) { return r.land_conversion_ha ?? r.agri_ha ?? 0; }

  // Cached per-bbox so revisiting the page doesn't re-pay the real ~40s
  // scoped-series computation every time.
  let scopedCache = null, scopedCacheKey = null;

  async function render() {
    let stats;
    // If the run that unlocked this page drew a specific area, show THAT
    // area's real 32-year series -- added 2026-08-01. This used to always
    // show the whole-study-area series regardless of what was actually
    // drawn and run on page 2, so the table never reflected a scoped run.
    const run = ariaApp.hasRunDetection() ? ariaApp.lastRun : null;
    const bbox = run && run.bbox;
    const scopeNote = document.getElementById("data-scope-note");

    if (bbox) {
      const key = JSON.stringify(bbox);
      if (scopeNote) {
        scopeNote.textContent = `Scoped to your drawn area — SW ${bbox.minLat.toFixed(4)}, `
          + `${bbox.minLon.toFixed(4)} · NE ${bbox.maxLat.toFixed(4)}, ${bbox.maxLon.toFixed(4)}`;
      }
      if (scopedCacheKey === key && scopedCache) {
        stats = scopedCache;
      } else {
        document.getElementById("data-table-body").innerHTML =
          `<tr><td colspan="7">Computing scoped 32-year series for your drawn area — this takes about 40s the first time…</td></tr>`;
        try {
          stats = await ariaApi.statsAreaSeries(bbox);
          scopedCache = stats; scopedCacheKey = key;
        } catch (e) {
          document.getElementById("data-table-body").innerHTML =
            `<tr><td colspan="7">Could not load scoped series: ${e.message}</td></tr>`;
          return;
        }
      }
    } else {
      if (scopeNote) scopeNote.textContent = "Whole study area (no specific area was drawn for this run).";
      try {
        stats = await ariaApi.stats();
      } catch (e) {
        document.getElementById("data-table-body").innerHTML =
          `<tr><td colspan="7">No data yet — run detection first.</td></tr>`;
        return;
      }
    }
    if (!stats.length) return;

    const latest = stats[stats.length - 1];
    document.getElementById("data-stat-total").textContent = `${encroached(latest).toLocaleString()} ha`;
    document.getElementById("data-stat-growth").textContent = `+${encroached(latest).toLocaleString()} ha`;
    const peak = stats.reduce((a, b) => (encroached(b) > encroached(a) ? b : a), stats[0]);
    document.getElementById("data-stat-peak").textContent = peak.year;
    document.getElementById("data-stat-years").textContent = stats.length;

    const tbody = document.getElementById("data-table-body");
    tbody.innerHTML = stats
      .map(
        (r) => `<tr class="${encroached(r) > encroached(peak) * 0.7 ? "high-encroachment" : ""}">
          <td>${r.year}</td><td>${(r.river_ha || 0).toFixed(1)}</td><td>${(r.forest_ha || 0).toFixed(1)}</td>
          <td>${(r.wetland_ha || 0).toFixed(1)}</td><td>${(r.river_buffer_violation_ha || 0).toFixed(1)}</td>
          <td>${converted(r).toFixed(1)}</td>
          <td><b>${encroached(r).toFixed(1)}</b></td></tr>`
      )
      .join("");

    const years = stats.map((r) => r.year);
    if (barChart) barChart.destroy();
    barChart = new Chart(document.getElementById("data-bar-chart"), {
      type: "bar",
      data: { labels: years, datasets: [{ label: "Illegal Encroachment (ha)", data: stats.map(encroached), backgroundColor: "#c026d3" }] },
      options: chartOptions(),
    });

    if (lineChart) lineChart.destroy();
    lineChart = new Chart(document.getElementById("data-line-chart"), {
      type: "line",
      data: {
        labels: years,
        datasets: [
          { label: "River→Urban", data: stats.map((r) => r.river_ha || 0), borderColor: "#3b82f6", fill: false, tension: 0.3 },
          { label: "Forest→Urban", data: stats.map((r) => r.forest_ha || 0), borderColor: "#22c55e", fill: false, tension: 0.3 },
          { label: "Wetland→Urban", data: stats.map((r) => r.wetland_ha || 0), borderColor: "#06b6d4", fill: false, tension: 0.3 },
          { label: "Agri→Urban (legal)", data: stats.map(converted), borderColor: "#eab308", borderDash: [5, 4], fill: false, tension: 0.3 },
        ],
      },
      options: chartOptions(),
    });
  }

  function chartOptions() {
    return {
      plugins: { legend: { labels: { color: "#93a0c2" } } },
      scales: {
        x: { ticks: { color: "#5b6684" }, grid: { color: "rgba(255,255,255,0.04)" } },
        y: { ticks: { color: "#5b6684" }, grid: { color: "rgba(255,255,255,0.04)" } },
      },
    };
  }

  // Renders on "xai" since the 2026-07-30 restructure merged the standalone
  // Statistics page into page 4 (Accuracy, Proofs & Statistics). The element
  // IDs this module targets (data-bar-chart, data-table-body, etc.) moved
  // into #page-xai unchanged, so only the trigger needed updating.
  window.addEventListener("aria:page-shown", (e) => {
    if (e.detail.page === "xai") render();
  });
})();
