// ARIA — page 4: Accuracy, Proofs & Statistics. GradCAM gallery, SHAP plot,
// the independent validation proof (spectral physics + government match), the
// per-class validated/unconfirmed breakdown, and disclosed edge cases.
(function () {
  let gradcamIdx = 0;
  let gradcamCount = 0;
  let latestYear = null;

  // Which real, cited sources corroborate each class. Kept in sync with
  // change_detection.river_confidence_mask / forest_confidence_mask and
  // documented in data/METHODOLOGY_NOTES.md.
  const CLASS_SOURCES = {
    river: "NDWI recompute, Bhuvan hydrology, India-WRIS, KSRSAC LULC_2023, Roy et al. 1995, JRC Global Surface Water (Pekel 2016), ESA WorldCover, NASA/WWF HydroSHEDS",
    forest: "Roy et al. 1995 (dated to baseline), Bhuvan/ISRO govt forest classification",
    wetland: "WRIS + KSRSAC only — model output suppressed entirely (see edge cases)",
  };

  async function render() {
    try {
      const samples = await ariaApi.validationSamples();
      gradcamCount = samples.samples.filter((s) => s.startsWith("gradcam") || true).length;
    } catch (e) { /* ignore */ }

    document.getElementById("xai-shap-img").src = ariaApi.shapImageUrl() + `?t=${Date.now()}`;
    loadGradcam(0);
    // Awaited in order: loadProof() reads `latestYear`, which loadAccuracy()
    // sets -- these used to fire concurrently (both un-awaited), so loadProof
    // could read latestYear before loadAccuracy's fetch resolved.
    await loadAccuracy();
    loadProof();
    loadModelPerformance();
  }

  // Checklist D.3 ("model performance accuracy" belongs on THIS page, not
  // only Home) -- identical logic to home.js's renderModelPerformance, which
  // is deliberate: these are the same real, held-out-set metrics, and having
  // two different renderings of the same numbers risks them drifting apart.
  // Only ever shows a metric that was genuinely computed and saved; a missing
  // metric is omitted, never filled with an invented placeholder.
  async function loadModelPerformance() {
    const el = document.getElementById("xai-perf-bars");
    try {
      const m = await ariaApi.modelMetrics();
      const rows = [];
      if (typeof m.unet_val_miou === "number") rows.push(["U-Net Segmentation (val mIoU)", m.unet_val_miou]);
      if (typeof m.xgb_test_accuracy === "number") rows.push(["XGBoost Sub-Classifier (test accuracy)", m.xgb_test_accuracy]);
      if (typeof m.xgb_test_precision_macro === "number") rows.push(["XGBoost Sub-Classifier (precision, macro-avg)", m.xgb_test_precision_macro]);
      if (rows.length === 0) { el.textContent = "No model metrics saved yet."; return; }
      el.innerHTML = rows.map(([label, value]) => `
        <div style="margin-bottom:12px">
          <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px">
            <span>${label}</span><span style="color:var(--cyan-bright)">${(value * 100).toFixed(1)}%</span>
          </div>
          <div class="progress-bar-track"><div class="progress-bar-fill" style="width:${(value * 100).toFixed(1)}%"></div></div>
        </div>`).join("");
    } catch (e) {
      el.textContent = "Could not load model metrics: " + e.message;
    }
  }

  // Populates the headline accuracy block and the evidence-chain table from
  // the real 32-year watershed series -- never hardcoded, so these stay
  // correct automatically after any re-run of change detection.
  // REVERTED 2026-08-01 to the watershed's validated/unconfirmed split (see
  // detect.js's header comment): this is not "do two published surveys
  // disagree" but "does an independent source confirm THIS model's claim".
  async function loadAccuracy() {
    try {
      const stats = await ariaApi.stats();
      const r = stats[stats.length - 1] || {};
      latestYear = r.year;
      const n = (v) => Number(v || 0).toLocaleString(undefined, { maximumFractionDigits: 0 });
      const set = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };

      set("acc-validated", n(r.encroachment_ha_validated));
      set("acc-restored", n(r.confirmed_not_encroachment_ha));
      set("acc-unconfirmed", n(r.encroachment_ha_unconfirmed));
      set("acc-conversion", n(r.land_conversion_ha));

      const bd = document.getElementById("acc-breakdown");
      if (bd) {
        bd.innerHTML = `For 1995 &rarr; ${r.year}: <b style="color:var(--red)">${n(r.encroachment_ha_validated)} ha</b> `
          + `validated encroachment = River ${n(r.river_ha_validated)} ha + Forest ${n(r.forest_ha_validated)} ha `
          + `+ river buffer violations ${n(r.river_buffer_violation_ha)} ha + wetland buffer violations `
          + `${n(r.wetland_buffer_violation_ha)} ha. <b style="color:var(--green)">${n(r.confirmed_not_encroachment_ha)} ha</b> `
          + `was part of the model's ORIGINAL claim but independent validation actively rejected it — `
          + `the direct answer to "does your validation ever disagree with your model?" `
          + `<b style="color:var(--orange)">${n(r.encroachment_ha_unconfirmed)} ha</b> remains unconfirmed either way. `
          + `Agricultural&rarr;Urban of <b style="color:var(--yellow)">${n(r.land_conversion_ha)} ha</b> is legal NA `
          + `conversion, tracked separately and never counted as encroachment.`;
      }

      const tb = document.getElementById("acc-class-table");
      if (tb) {
        tb.innerHTML = `
          <tr><td><b>1995 baseline classification</b><br><span class="sub">the reference state</span></td>
              <td class="sub">U-Net segmentation trained on this project's own labelled patches</td>
              <td style="color:var(--orange)">No — this project's own model</td>
              <td>See "Model Performance" below</td></tr>
          <tr><td><b>Government cross-check</b><br><span class="sub">independent confirmation</span></td>
              <td class="sub">Bhuvan / ISRO-NRSC official land-cover ground truth, fetched live via
              their public WMS</td>
              <td style="color:var(--green)">Yes — government-published, not produced by this project</td>
              <td>See "Government Dataset Match" below</td></tr>
          <tr><td><b>Spectral cross-check</b><br><span class="sub">independent confirmation</span></td>
              <td class="sub">NDWI/NDVI recomputed directly from raw satellite bands (not the model's
              output)</td>
              <td style="color:var(--green)">Yes — physics-based, computed independently of the model</td>
              <td>See "Proof of Prediction Correctness" below</td></tr>
          <tr><td><b>Encroachment rule</b><br><span class="sub">how a pixel qualifies</span></td>
              <td class="sub">River/Forest/protected-buffer in 1995 <b>AND</b> Built-up in ${r.year}.
              Agricultural&rarr;Built-up tracked separately as legal conversion.</td>
              <td style="color:var(--cyan-bright)">Reproducible from the saved rasters</td>
              <td>10 m grid</td></tr>`;
      }
    } catch (e) {
      const bd = document.getElementById("acc-breakdown");
      if (bd) bd.textContent = "Could not load accuracy data: " + e.message;
    }
  }

  function loadGradcam(idx) {
    gradcamIdx = idx;
    document.getElementById("xai-gradcam-img").src = ariaApi.gradcamImageUrl(idx) + `?t=${Date.now()}`;
  }

  async function loadProof() {
    try {
      const status = await ariaApi.status();
      if (!status.data_ready) return;
      // Use the real latest year from stats rather than a hardcoded one --
      // this was pinned to 2024 while the dataset actually runs to 2026,
      // so the proof cards and government match were both a stale year out.
      const yr = latestYear || 2026;
      // If the run that unlocked this page drew a specific area, scope the
      // proof to THAT area -- added 2026-08-01. This used to always compute
      // over the whole study area regardless of what was actually drawn and
      // run on page 2, so "how valid is the app at predicting THIS
      // encroachment" had no real answer for a scoped run. ariaApp.lastRun
      // is only set for a run THIS session; there's no on-disk record of a
      // past run's bbox, so a reload without a fresh run shows the whole-area
      // proof (labelled as such below), which is still real, just not scoped.
      const run = ariaApp.hasRunDetection() ? ariaApp.lastRun : null;
      const bbox = run && run.bbox;
      const scopeNote = document.getElementById("xai-proof-scope");
      if (scopeNote) {
        scopeNote.textContent = bbox
          ? `Scoped to your drawn area (SW ${bbox.minLat.toFixed(3)},${bbox.minLon.toFixed(3)} — `
            + `NE ${bbox.maxLat.toFixed(3)},${bbox.maxLon.toFixed(3)}) — this is validation for `
            + `THAT specific selection, not the whole study area.`
          : "Whole study area (no specific area was drawn for this run).";
      }
      const proof = await ariaApi.proof(1995, yr, bbox);
      const container = document.getElementById("xai-proof-cards");
      container.innerHTML = Object.entries(proof.results)
        .map(([label, r]) => {
          const tag = r.is_illegal_encroachment
            ? `<span class="sub" style="color:var(--red)">ILLEGAL ENCROACHMENT</span>`
            : `<span class="sub" style="color:var(--yellow)">LEGAL LAND CONVERSION</span>`;
          if (r.pixels_analyzed === 0) {
            return `<div class="glass-card"><b>${label}</b><br>${tag}<div class="sub">No transitions detected</div></div>`;
          }
          // A class whose index cannot resolve it at 10 m must NOT be shown as
          // "0% physically confirmed" beside Forest's 71.4% -- read side by
          // side that says the river claim failed its physics check, when in
          // fact the check was never capable of firing. See validation._applicability.
          if (r.applicable === false) {
            return `<div class="glass-card" style="border-color:rgba(251,146,60,0.35)">
              <b>${label} → Urban</b><br>${tag}
              <span class="sub" style="color:var(--orange)">${r.index} NOT APPLICABLE</span>
              <div style="margin-top:8px;font-size:12px;color:var(--text-dim)">
                1995 baseline ${r.index}: ${r.baseline_mean} &rarr; ${yr} current: ${r.current_mean}
                · ${r.pixels_analyzed.toLocaleString()} pixels analyzed
              </div>
              <div class="sub" style="margin-top:6px">${r.not_applicable_reason}</div>
            </div>`;
          }
          return `<div class="glass-card">
            <b>${label} → Urban</b><br>${tag} <span class="sub">(validated via ${r.index})</span>
            <div style="margin-top:8px;font-size:12px;color:var(--text-dim)">
              1995 baseline ${r.index}: ${r.baseline_mean} &rarr; ${yr} current: ${r.current_mean} (drop ${r.drop})
            </div>
            <div style="margin-top:6px;font-size:13px;color:var(--cyan-bright)">
              Physically confirmed: ${r.confirmed_pct}% of ${r.pixels_analyzed.toLocaleString()} pixels analyzed
              <span class="sub">· ${r.index} fires on ${r.index_class_pass_pct}% of all ${label} pixels, so the test is meaningful here</span>
            </div>
          </div>`;
        })
        .join("");

      const govt = await ariaApi.govtMatch(yr, bbox);
      const govtEl = document.getElementById("xai-govt-match");
      if (govt.available) {
        // Disclosed deliberately: predictions are now partly CORRECTED using
        // this same government raster (the adjustment amplifier), so a
        // government-match figure here is partly self-referential -- it
        // would improve by construction, not prove new accuracy. The
        // trustworthy accuracy checks are the spectral proof cards above
        // (independent physics, no government data) and the per-class
        // validation table in section 4.2, which uses sources OUTSIDE the
        // amplifier's own evidence where possible.
        govtEl.innerHTML = `<div class="sub" style="color:var(--orange);margin-bottom:8px">
            Note: predictions are now partly corrected using this same government layer
            (the adjustment amplifier — see Edge Cases above), so this figure is partly
            self-referential and should not be read as independent accuracy. See the
            spectral proof cards above for an independent, physics-only check.</div>` +
          Object.entries(govt.per_class)
            .map(([label, v]) => `<div>${label}: <b>${v.match_pct}%</b> match with government LULC (${v.govt_pixels.toLocaleString()} px)</div>`)
            .join("");
      } else {
        govtEl.textContent = govt.reason || "Government LULC data not available.";
      }
    } catch (e) {
      console.error("[xai] loadProof failed:", e);
      document.getElementById("xai-proof-cards").innerHTML =
        `<div class="glass-card">Run detection first to see validation proof.</div>`;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("xai-gradcam-prev").addEventListener("click", () => loadGradcam(Math.max(0, gradcamIdx - 1)));
    document.getElementById("xai-gradcam-next").addEventListener("click", () => loadGradcam(gradcamIdx + 1));
  });
  function guardedRender() {
    ariaGate.guard("page-xai", "xai-run-banner", render);
  }
  window.addEventListener("aria:page-shown", (e) => {
    if (e.detail.page === "xai") guardedRender();
  });
  window.addEventListener("aria:detection-complete", () => {
    if (document.getElementById("page-xai").classList.contains("active")) guardedRender();
  });
})();
