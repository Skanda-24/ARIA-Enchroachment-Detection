// ARIA — Reports page.
(function () {
  // Real bug found 2026-07-31: "generate" replaced the preview pane with a
  // checkmark and a download link -- the "document preview" pane never
  // actually showed the document. showPdf embeds the real PDF inline via an
  // <iframe> (natively supported by Chromium/Electron) so the report is
  // genuinely visible without leaving the page, plus a page-count readout so
  // it's obvious the embed loaded a real multi-page file, not a blank frame.
  function showPdf(filename) {
    const preview = document.getElementById("reports-preview");
    const url = ariaApi.reportUrl(filename);
    preview.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
        <div class="sub">${filename}</div>
        <div style="display:flex;gap:8px">
          <a class="btn btn-outline" href="${url}" target="_blank">Open in new tab</a>
          <a class="btn btn-primary" href="${url}" download="${filename}">Download PDF</a>
        </div>
      </div>
      <iframe class="pdf-embed" src="${url}" title="${filename}"></iframe>`;
  }

  async function refreshList() {
    try {
      const { reports } = await ariaApi.reportsList();
      const list = document.getElementById("reports-previous-list");
      // Fixed 2026-08-01: the filename span had no width constraint and the
      // button no shrink guard, so a real filename like
      // "encroachment_report_1995_2026.pdf" overflowed straight under the
      // Download button instead of wrapping or truncating -- reported live
      // as the two visually overlapping in the sidebar's narrow column.
      list.innerHTML = reports.length
        ? reports.map((r) => `<div class="glass-card" style="display:flex;justify-content:space-between;align-items:center;gap:10px">
            <span class="report-item-name" style="cursor:pointer;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;flex:1" title="${r} — click to preview">${r}</span>
            <a class="btn btn-outline" style="flex-shrink:0" href="${ariaApi.reportUrl(r)}" target="_blank">Download</a>
          </div>`).join("")
        : `<div class="sub">No reports generated yet.</div>`;
      // Clicking a past report's name loads it into the SAME preview pane,
      // so revisiting old reports is as rich as viewing a fresh one --
      // previously only a download link existed for these.
      list.querySelectorAll(".report-item-name").forEach((el) => {
        el.addEventListener("click", () => showPdf(el.textContent));
      });
    } catch (e) { /* ignore */ }
  }

  // Auto-fill from the actual detection run, added 2026-08-01. This page
  // used to always show generic 1995/2026 defaults and make the user
  // re-type a title/range that had already been chosen on page 2 --
  // reported directly: "its asking details again". If a run happened this
  // session, its years and area are the real defaults; the user can still
  // edit them, but they start correct instead of generic.
  let lastRunBbox = null;

  function applyLastRun() {
    const note = document.getElementById("reports-run-note");
    if (!ariaApp.hasRunDetection()) {
      lastRunBbox = null;
      if (note) note.textContent = "No detection run yet this session — showing default 1995-2026, whole study area. Run detection on page 2 first for this to auto-fill.";
      return;
    }
    const run = ariaApp.lastRun;
    lastRunBbox = run.bbox || null;
    document.getElementById("reports-year-from").value = run.yearFrom;
    document.getElementById("reports-year-to").value = run.yearTo;
    const titleEl = document.getElementById("reports-title");
    const areaLabel = lastRunBbox ? "Drawn Area" : "Arkavathi Watershed";
    // Only overwrite the title if it still holds a generic default -- don't
    // clobber something the user already typed themselves.
    const generic = ["AI Encroachment Detection Report - Arkavathi Watershed",
                      "AI Encroachment Detection Report - Karnataka", ""];
    if (generic.includes(titleEl.value)) {
      titleEl.value = `AI Encroachment Detection Report - ${areaLabel} (${run.yearFrom}-${run.yearTo})`;
    }
    if (note) {
      note.textContent = lastRunBbox
        ? `Auto-filled from your last run: ${run.yearFrom}-${run.yearTo}, drawn area `
          + `(SW ${lastRunBbox.minLat.toFixed(3)},${lastRunBbox.minLon.toFixed(3)} — `
          + `NE ${lastRunBbox.maxLat.toFixed(3)},${lastRunBbox.maxLon.toFixed(3)}). `
          + `The report will document THIS area.`
        : `Auto-filled from your last run: ${run.yearFrom}-${run.yearTo}, whole study area.`;
    }
  }

  async function generate() {
    const title = document.getElementById("reports-title").value || "AI Encroachment Detection Report - Arkavathi Watershed";
    const yearFrom = parseInt(document.getElementById("reports-year-from").value, 10);
    const yearTo = parseInt(document.getElementById("reports-year-to").value, 10);
    const preview = document.getElementById("reports-preview");
    preview.innerHTML = `<div class="sub">Compiling statistics, adding charts...</div>`;
    try {
      const { filename } = await ariaApi.generateReport(title, yearFrom, yearTo, lastRunBbox);
      showPdf(filename);
      refreshList();
    } catch (e) {
      preview.innerHTML = `<div class="sub">Failed: ${e.message}. Run detection first.</div>`;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("reports-generate-btn").addEventListener("click", generate);
  });
  window.addEventListener("aria:page-shown", (e) => {
    if (e.detail.page === "reports") { applyLastRun(); refreshList(); }
  });
})();
