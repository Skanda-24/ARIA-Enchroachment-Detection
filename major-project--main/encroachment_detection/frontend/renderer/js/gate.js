// ARIA — the detection-run gate shared by page 3 (Before/After & Mapping)
// and page 4 (Accuracy, Proofs & Statistics). Both pages show run-specific
// correctness proof, so both stay locked behind a real "Run Detection"
// completion for the current session (see app.js's markDetectionComplete /
// hasRunDetection). This module owns the single lock-screen markup so the
// two pages don't duplicate it and can't drift out of sync.
window.ariaGate = (function () {
  function lockScreenHtml() {
    return `
      <div class="glass-card" style="text-align:center;padding:48px 24px">
        <div style="font-size:40px;margin-bottom:12px">🔒</div>
        <div class="section-title" style="justify-content:center">Run Detection First</div>
        <p class="sub" style="max-width:520px;margin:8px auto 18px">
          This page shows how correctly the final model's predictions were verified for a
          specific detection run — that proof is generated fresh each run, not stored as a
          static page. Select an area and time range on page&nbsp;2, then click
          <b>Run Detection</b> to unlock this page.
        </p>
        <button class="btn btn-primary" onclick="ariaApp.showPage('detect')">⚡ Go to Area &amp; Time Selection</button>
      </div>`;
  }

  function runBannerHtml(run) {
    const area = run.bbox
      ? `custom area (SW ${run.bbox.minLat.toFixed(3)}, ${run.bbox.minLon.toFixed(3)} — NE ${run.bbox.maxLat.toFixed(3)}, ${run.bbox.maxLon.toFixed(3)})`
      : "full study area";
    const when = new Date(run.ts).toLocaleString();
    return `<div class="sub" style="margin-bottom:14px">
      Showing results for: <b style="color:var(--cyan-bright)">${run.yearFrom}→${run.yearTo}</b>,
      ${area}. Run on ${when}.
      <a href="#" onclick="ariaApp.showPage('detect');return false;" style="color:var(--cyan-bright);margin-left:8px">Run a different analysis &rarr;</a>
    </div>`;
  }

  // Banner for results that exist on disk but were not produced in THIS
  // browser session (app restarted, or the analysis was run earlier). The
  // numbers are just as real -- what's missing is only the in-session record
  // of which box/years produced them, so say that rather than hiding them.
  function diskBannerHtml(stats) {
    return `<div class="sub" style="margin-bottom:14px">
      Showing the latest completed analysis on disk:
      <b style="color:var(--cyan-bright)">${stats.baseline_year}&rarr;${stats.current_year}</b>, whole of Karnataka.
      <a href="#" onclick="ariaApp.showPage('detect');return false;" style="color:var(--cyan-bright);margin-left:8px">Run a new analysis &rarr;</a>
    </div>`;
  }

  // Wraps a page's real render function.
  //
  // REWRITTEN 2026-08-01. This used to unlock purely on ariaApp.hasRunDetection(),
  // which reads an IN-MEMORY variable that resets to null on every app reload
  // or restart. Real, completed results sitting on disk were therefore hidden
  // behind "Run Detection First" after any restart -- the page was locked
  // against data it already had. The gate now asks the real question ("do
  // completed results exist?") by checking the backend, and only shows the
  // lock screen when there genuinely is nothing to show.
  async function guard(pageId, bannerElId, renderFn) {
    const root = document.getElementById(pageId);
    let lockEl = root.querySelector(".gate-lock");

    let stats = null;
    if (!ariaApp.hasRunDetection()) {
      // No run this session -- fall back to what's actually on disk.
      try { stats = await ariaApi.karnatakaStats(); } catch (e) { stats = null; }
      if (!stats || !stats.current_year) {
        if (!lockEl) {
          lockEl = document.createElement("div");
          lockEl.className = "gate-lock";
          lockEl.innerHTML = lockScreenHtml();
          root.prepend(lockEl);
        }
        root.querySelectorAll(":scope > .glass-card:not(.gate-lock)").forEach((c) => (c.style.display = "none"));
        return;
      }
    }

    if (lockEl) lockEl.remove();
    root.querySelectorAll(":scope > .glass-card").forEach((c) => (c.style.display = ""));
    const bannerEl = document.getElementById(bannerElId);
    if (bannerEl) {
      bannerEl.innerHTML = ariaApp.hasRunDetection()
        ? runBannerHtml(ariaApp.lastRun)
        : diskBannerHtml(stats);
    }
    renderFn();
  }

  return { guard };
})();
