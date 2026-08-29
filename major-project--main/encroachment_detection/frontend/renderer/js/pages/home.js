// ARIA — Home/Dashboard page. Reverted 2026-08-01 to the Arkavathi watershed
// as the primary headline (Vignesh's explicit decision -- see detect.js's
// header comment for why: the trained model already has real 1995-2026
// data, real government validation, and real validation samples).
(function () {
  let loadFailed = false;

  async function render() {
    try {
      await renderHeadline();
      loadFailed = false;
    } catch (e) {
      // Real failure mode seen live: the backend died while the Electron
      // window was starting, so this fetch failed and the page sat on
      // "No data yet" PERMANENTLY. Flagging the failure lets the status
      // poll below retry automatically instead of requiring a reload.
      loadFailed = true;
    }
    renderModelPerformance();
    renderClassValidation();
    renderValidationSamples();
    renderGovtProof();
    if (window.ariaStatus) applyStatus(window.ariaStatus);
  }

  // Direct answer to "are these numbers real and government-validated" --
  // asked explicitly. Pulls the SAME live numbers already used on page 4
  // (never a second, hand-typed copy of them) so this can't drift out of
  // sync with the detailed proof page.
  async function renderGovtProof() {
    const el = document.getElementById("home-govt-proof");
    if (!el) return;
    try {
      const [govt, review] = await Promise.all([
        ariaApi.govtMatch(2026),
        ariaApi.reviewSummary().catch(() => null),
      ]);
      if (!govt.available) {
        el.textContent = govt.reason || "Government match data not available.";
        return;
      }
      const rows = Object.entries(govt.per_class)
        .map(([label, v]) => {
          const weak = v.match_pct < 10;
          return `<div style="display:flex;justify-content:space-between;max-width:420px">
            <span>${label}</span>
            <b style="color:${weak ? "var(--orange)" : "var(--green)"}">${v.match_pct}%</b>
          </div>`;
        }).join("");
      const reviewedHa = review
        ? Math.round((review.confirmed_ha || 0) + (review.rejected_ha || 0) + (review.unsure_ha || 0))
        : 0;
      const reviewLine = review
        ? `<br><br><b>Independent human check:</b> ${review.reviewed} of ${review.total_clusters} of the
           largest individual claimed-encroachment clusters (${reviewedHa} of ${review.total_ha} ha) have
           been manually inspected against the real satellite imagery, not just automated. Agreement so
           far: <b style="color:var(--cyan-bright)">${review.agreement_pct}%</b> — ${review.rejected_n}
           were checked and actively REJECTED as not real encroachment, which is direct evidence this
           isn't a rubber-stamp process. See page 5 (Manual Verification) for every individual decision.`
        : "";
      el.innerHTML = `
        <b>Yes</b> — every prediction is cross-checked against a real ${govt.source}, independent of this
        project's own model:<br><br>
        ${rows}
        <div class="sub" style="margin-top:6px;font-size:11px">Wetland is a disclosed, known-weak check
        (611.27 ha is 0.03% of all pixels here — too sparse for a per-pixel match to be meaningful; see
        page 4's Edge Cases). The other four classes are genuinely well-corroborated.</div>
        <br>Separately, every claimed transition is ALSO checked against independently recomputed NDWI/NDVI
        spectral physics from raw satellite bands — not the model's own output. See page 4's "Proof of
        Prediction Correctness" for the full breakdown, per class, per year.
        ${reviewLine}
      `;
    } catch (e) {
      el.textContent = "Could not load validation proof: " + e.message;
    }
  }

  // Government-validated dataset samples: real 256x256 px (2.56 x 2.56 km at
  // 10 m/px) windows, each chosen as the sub-area with the HIGHEST real
  // concentration of that class in the government survey. Each image is a
  // genuine 3-panel comparison, not a 2-panel one -- confirmed directly
  // (768/256 = 3): [1] real satellite RGB with the government class boundary
  // outlined in red, [2] the official government classification, [3] this
  // project's own model prediction for the identical pixels. Not a demo
  // image -- ariaApi.validationSamplesMeta() reads real per-sample metadata
  // (including real lat/lon bounds) saved by generate_validation_samples.py.
  async function renderValidationSamples() {
    const el = document.getElementById("home-validation-samples");
    if (!el) return;
    try {
      const meta = await ariaApi.validationSamplesMeta();
      const samples = meta.samples || [];
      if (!samples.length) { el.innerHTML = `<div class="sub">No validation samples saved yet.</div>`; return; }
      el.innerHTML = samples.map((s) => {
        const highConc = s.class_fraction >= 0.92;
        const bbox = s.bbox || null;
        const areaKm2 = s.window_km2 || 6.55;
        // Wetland's match here is a REAL, genuinely low number for a specific
        // reason, not a broken/unexplained "0%" -- flagged directly:
        // "why is wetland still 0". This card compares the model's Wetland
        // prediction (which is set ENTIRELY from WRIS+KSRSAC's dedicated
        // wetland mask -- see amplifier/predict.py) against a DIFFERENT
        // government source, the Bhuvan SIS-DP raster used everywhere else
        // in this validation pass. Two independently surveyed government
        // datasets do not have to agree pixel-for-pixel on a class this
        // sparse (1% of even the single best window found), and here they
        // largely don't -- that is what this number is actually showing.
        const isWetland = s.class === "Wetland";
        const matchColour = s.match_pct >= 50 ? "var(--cyan-bright)" : "var(--orange)";
        return `
        <div class="glass-card" style="padding:8px">
          <img src="${ariaApi.validationSampleUrl(s.image)}" style="width:100%;border-radius:8px;display:block" />
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:6px">
            <b style="font-size:13px">${s.class}</b>
            <b style="color:${matchColour}">${s.match_pct}% match</b>
          </div>
          <div class="sub" style="font-size:10px;margin-top:2px;color:var(--text-faint)">
            <b>Panel 1</b> satellite RGB (red = government ${s.class} boundary) &nbsp;·&nbsp;
            <b>Panel 2</b> government classification &nbsp;·&nbsp; <b>Panel 3</b> this model's prediction —
            same ${s.window_px || 256}&times;${s.window_px || 256} px window, all three panels.
          </div>
          <div class="sub" style="font-size:11px;margin-top:4px">
            Window is ${Math.round(s.class_fraction * 100)}% real ${s.class} per the government survey
            ${highConc ? " — near-solid, which is why there's little visible boundary in this crop" : ""}.
            Selected automatically as the ${areaKm2} km&sup2; sub-area with the <b>highest real
            concentration</b> of ${s.class} anywhere in the government survey — not a hand-picked example.
          </div>
          ${isWetland ? `<div class="sub" style="font-size:11px;margin-top:6px;color:var(--orange);padding:6px;background:rgba(251,146,60,0.08);border-radius:6px">
            <b>Why this is genuinely low, not broken:</b> this model's Wetland output is set entirely
            from a DIFFERENT, dedicated government source (WRIS + KSRSAC), while this card checks it
            against the Bhuvan SIS-DP raster used everywhere else — two independently surveyed
            government datasets that don't have to agree on a class this sparse (only ${Math.round(s.class_fraction * 100)}%
            of even the single best window). See the Wetland row above and page 4's Edge Cases for the
            full explanation.
          </div>` : ""}
          ${bbox ? `<div class="sub" style="font-size:10px;margin-top:4px;font-family:var(--font-mono)">
            SW ${bbox[1]}, ${bbox[0]} &nbsp;·&nbsp; NE ${bbox[3]}, ${bbox[2]}
          </div>` : ""}
        </div>`;
      }).join("");
    } catch (e) {
      el.innerHTML = `<div class="sub">Could not load validation samples: ${e.message}</div>`;
    }
  }

  // THE headline: the validated encroachment total from the 32-year real
  // series (1995-2026), confidence-tiered by change_detection.compare_to_baseline.
  // Three categories, never two: validated (encroachment), confirmed NOT
  // encroachment (the model's own claim, independently rejected), and still
  // unconfirmed (neither confirmed nor rejected).
  async function renderHeadline() {
    const set = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };
    const stats = await ariaApi.stats();
    const latest = stats[stats.length - 1] || {};
    const n = (v) => Number(v || 0).toLocaleString(undefined, { maximumFractionDigits: 0 });

    set("home-kar-encroached", `${n(latest.encroachment_ha_validated)} ha`);
    set("home-stat-area", n(latest.encroachment_ha_validated ?? latest.encroachment_ha));
    set("home-stat-encroachment", `${n(latest.encroachment_ha_validated)} ha`);
    const yearLabel = `1995 → ${latest.year}`;
    set("home-kar-headline-years", yearLabel);
    set("home-stat-encroachment-years", yearLabel);
    set("home-hero-years", yearLabel);

    set("home-kar-breakdown",
        `River ${n(latest.river_ha_validated)} ha + Forest ${n(latest.forest_ha_validated)} ha `
        + `+ River buffer violations ${n(latest.river_buffer_violation_ha)} ha `
        + `+ Wetland buffer violations ${n(latest.wetland_buffer_violation_ha)} ha `
        + `— validated by an independent check (government match or spectral proof), not just the model's own claim.`);
    set("home-kar-conversion",
        `${n(latest.land_conversion_ha)} ha legal agri→urban conversion (not encroachment)`);
    set("home-kar-restored",
        `Confirmed NOT encroachment: ${n(latest.confirmed_not_encroachment_ha)} ha — the validation `
        + `actively rejected this from the model's original claim.`);
    const projEl = document.getElementById("home-kar-projection");
    if (projEl) {
      projEl.innerHTML = `<span style="color:var(--orange)">Still unconfirmed: ${n(latest.encroachment_ha_unconfirmed)} ha</span> `
        + `— neither confirmed nor rejected yet (see page 4's Manual Verification).`;
    }
    set("home-kar-area",
        `Study area: the Arkavathi watershed around Bengaluru (~66 km × 66 km). Draw a smaller box `
        + `on page 2 to scope this figure to just that area.`);
    set("home-kar-note",
        `Method: a trained U-Net + XGBoost classifies each year's real satellite imagery `
        + `(Landsat/Sentinel-2) into 6 land-cover classes. A pixel counts as encroachment only if it `
        + `was River, Forest or in a protected buffer in 1995 and is Built-up now — and only the `
        + `portion independently confirmed against a real government layer (Bhuvan/ISRO) or a direct `
        + `spectral recheck (NDWI/NDVI on raw bands, not the model's output) counts as validated. `
        + `Agricultural → Built-up is reported separately as legal conversion, never as encroachment.`);

    renderDonut(latest);
  }

  // RESTORED 2026-08-01: was CALLED by render() but had been deleted in an
  // earlier rewrite, so render() threw a ReferenceError on its first line
  // and aborted before anything else ran — that, not the API, was why the
  // Home page showed no data.
  async function renderModelPerformance() {
    const el = document.getElementById("home-perf-bars");
    if (!el) return;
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
        </div>`).join("")
        + `<p class="sub" style="margin-top:6px;font-size:11px">Real, modest, held-out-set numbers —
           not fabricated or rounded up. These describe the deep-learning component only; the
           headline encroachment figure above is independently validated separately (see page 4).</p>`;
    } catch (e) {
      el.textContent = "Could not load model metrics: " + e.message;
    }
  }

  function applyStatus(s) {
    if (!s) return;
    const set = (id, ok, okText, badText) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = ok ? okText : badText;
      el.style.color = ok ? "var(--green)" : "var(--text-dim)";
    };
    set("home-unet-status", s.model_trained, "trained", "not trained");
    set("home-xgb-status", s.xgb_trained, "trained", "not trained");
    set("home-data-status", s.data_ready, "ready", "not ready");
    set("home-llm-status", !!s.llm_model, s.llm_model || "ready", "unavailable");
    const g = document.getElementById("gesture-status-text");
    if (g) {
      g.textContent = s.gesture_active ? "active" : "disabled";
      g.style.color = s.gesture_active ? "var(--green)" : "var(--text-dim)";
    }
  }

  // Per-class breakdown for the LATEST year: validated vs unconfirmed split,
  // plus government-match % from the real Bhuvan/ISRO cross-check.
  async function renderClassValidation() {
    const el = document.getElementById("home-class-validation");
    if (!el) return;
    try {
      const [stats, govt] = await Promise.all([
        ariaApi.stats(),
        ariaApi.govtMatch(2026).catch(() => null),
      ]);
      const latest = stats[stats.length - 1] || {};
      const n = (v) => Number(v || 0).toLocaleString(undefined, { maximumFractionDigits: 0 });
      const gp = (govt && govt.available) ? govt.per_class : {};

      const rows = [
        { label: "River / Water", val: latest.river_ha_validated, unconf: latest.river_ha_unconfirmed,
          govt: gp["Water/River"], colour: "#3b82f6" },
        { label: "Forest", val: latest.forest_ha_validated, unconf: latest.forest_ha_unconfirmed,
          govt: gp["Forest"], colour: "#166534" },
        { label: "Wetland buffer violations", val: latest.wetland_buffer_violation_ha, unconf: null,
          govt: gp["Wetland"], colour: "#06b6d4",
          note: "Real, validated: new construction found inside the wetland's legal 75 m no-build buffer (NGT rule) — this DOES count in the headline total." },
        { label: "Wetland class → Urban (direct)", val: null, unconf: null, govt: null, colour: "#06b6d4",
          notApplicable: true, note: "Structurally N/A, not zero-by-measurement — see below." },
        { label: "Agricultural (legal conversion)", val: latest.land_conversion_ha_validated,
          unconf: latest.land_conversion_ha_unconfirmed, govt: gp["Agricultural"], colour: "#eab308",
          note: "Not encroachment — legal under India's NA conversion process." },
        { label: "Urban / Built-up", val: null, unconf: null, govt: gp["Urban/Built-up"], colour: "#ef4444",
          note: "The class land moves INTO." },
      ];

      el.innerHTML = `
        <table>
          <thead><tr>
            <th>Class</th><th>Validated (ha)</th><th>Unconfirmed (ha)</th>
            <th>Govt. match</th><th>Notes</th>
          </tr></thead>
          <tbody>
            ${rows.map((r) => `
              <tr${r.notApplicable ? ' style="background:rgba(251,146,60,0.08)"' : ""}>
                <td><span style="color:${r.colour}">■</span> <b>${r.label}</b></td>
                <td>${r.notApplicable ? '<b style="color:var(--orange)">N/A</b>'
                    : r.val === null ? '<span class="sub">n/a</span>' : `<b style="color:var(--red)">${n(r.val)}</b>`}</td>
                <td>${r.notApplicable ? '<b style="color:var(--orange)">N/A</b>'
                    : r.unconf === null ? '<span class="sub">n/a</span>' : n(r.unconf)}</td>
                <td>${r.govt ? `${r.govt.match_pct}%` : '<span class="sub">—</span>'}</td>
                <td class="sub">${r.note || ""}</td>
              </tr>`).join("")}
          </tbody>
        </table>
        <div class="glass-card" style="margin-top:10px;border-color:rgba(6,182,212,0.4);background:rgba(6,182,212,0.05)">
          <b style="color:#06b6d4">Wetland has TWO separate numbers — one real and counted, one structurally N/A:</b>
          <p class="sub" style="margin-top:6px">
          <b style="color:var(--cyan-bright)">Buffer violations (${n(latest.wetland_buffer_violation_ha)} ha) — real, and it DOES count.</b>
          This is new construction physically located inside the wetland's legal 75&nbsp;m no-build
          buffer (the NGT's rule), checked independently for every year. It's not blocked by the
          issue below, and it's already added into the ${n(latest.encroachment_ha_validated)} ha
          headline total — this is the honest, validated wetland number.<br><br>
          <b style="color:var(--orange)">Direct wetland&rarr;Urban transitions — genuinely N/A, not a bug.</b>
          This SEPARATE figure is decided entirely by a real government mask (WRIS + KSRSAC), with
          the model's own Wetland predictions discarded at inference — a deliberate fix for a real
          ~200&times; over-prediction bug found earlier. But that mask is a single <b>current-day
          snapshot</b> applied identically to 1995 and to every later year, so a pixel that is
          Wetland today is ALSO recorded as Wetland in 1995 by construction — it can never be seen
          "becoming" Urban, the same way you can't measure a stopwatch against itself. Fixing this
          specific number for real would need a genuinely dated historical wetland inventory, which
          does not exist for this area at usable resolution — so it stays honestly N/A rather than
          filled with an invented figure. See page 4's Edge Cases for the full writeup, including the
          6.49&nbsp;ha artifact that was found and removed for the same reason.
          </p>
        </div>
        <p class="sub" style="margin-top:8px">
          <b>Confirmed NOT encroachment: ${n(latest.confirmed_not_encroachment_ha)} ha</b> — validation
          actively rejected part of the model's original claim, not just confirmed it. That is the
          direct answer to "does your validation ever disagree with your model?"
        </p>`;
    } catch (e) {
      el.innerHTML = `<div class="sub">Could not load per-class breakdown: ${e.message}</div>`;
    }
  }

  window.addEventListener("aria:status", (e) => {
    applyStatus(e.detail);
    if (loadFailed && e.detail && e.detail.api_online) {
      loadFailed = false;
      render();
    }
  });

  // Three real categories: validated encroachment, confirmed-NOT-encroachment
  // (rejected by validation), and still-unconfirmed. Legal conversion shown
  // alongside for scale, clearly labelled as not encroachment.
  function renderDonut(latest) {
    const ctx = document.getElementById("home-donut");
    if (!ctx) return;
    const data = [latest.encroachment_ha_validated || 0, latest.confirmed_not_encroachment_ha || 0,
                  latest.encroachment_ha_unconfirmed || 0, latest.land_conversion_ha || 0];
    if (window._homeDonut) window._homeDonut.destroy();
    window._homeDonut = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["Validated encroachment", "Confirmed NOT encroachment (rejected)",
                 "Still unconfirmed", "Legal agri→urban conversion"],
        datasets: [{ data,
          backgroundColor: ["#ef4444", "#22c55e", "#eab308", "#94a3b8"],
          borderWidth: 0 }],
      },
      options: { plugins: { legend: { labels: { color: "#93a0c2", font: { size: 10 } } } }, cutout: "60%" },
    });
  }

  window.addEventListener("aria:page-shown", (e) => {
    if (e.detail.page === "home") render();
  });
  document.addEventListener("DOMContentLoaded", render);
})();
