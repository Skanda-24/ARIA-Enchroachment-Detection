// ARIA — page 5: Manual Verification.
//
// Builds the data/traversal_review/ platter (233 change clusters + their real
// contact sheets) into the app as a reviewable list: pick a cluster, look at
// the imagery, confirm or reject it by eye, with the decision persisted
// backend-side to traversal_review/manual_verdicts.csv.
//
// The verdicts are a THIRD layer (model -> automated validation -> human) and
// are deliberately kept out of the validated hectare figure on page 4. See the
// note rendered at the bottom of the page and the comment in main.py.
(function () {
  let clusters = [];        // full list, as returned by the backend
  let filtered = [];        // current filter view -- what prev/next walk
  let selected = null;      // the cluster object currently open
  let loaded = false;

  const VERDICT_LABEL = {
    confirmed: "Confirmed encroachment",
    rejected: "Not encroachment",
    unsure: "Marked unsure",
  };

  const fmt = (v) => Number(v || 0).toLocaleString(undefined, { maximumFractionDigits: 2 });

  async function render() {
    // Only fetch once per session -- the platter is a fixed artefact and
    // re-reading 233 rows on every page visit would throw away the reviewer's
    // scroll position and current selection for no benefit.
    if (loaded) return;
    try {
      const data = await ariaApi.reviewClusters();
      clusters = data.clusters || [];
      applySummary(data.summary);
      applyFilter();
      loaded = true;
      if (filtered.length) select(filtered[0]);
    } catch (e) {
      console.error("[review] load failed:", e);
      document.getElementById("review-empty").innerHTML =
        `Could not load the review platter.<br><span class="sub">${e.message}
         — check that the backend is running and data/traversal_review/clusters.csv exists.</span>`;
    }
  }

  function applySummary(s) {
    if (!s) return;
    const set = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };
    set("review-total-n", s.total_clusters);
    set("review-total-ha", fmt(s.total_ha));
    for (const k of ["confirmed", "rejected", "unsure", "pending"]) {
      set(`review-n-${k}`, s[`${k}_n`]);
      set(`review-ha-${k}`, `${fmt(s[`${k}_ha`])} ha`);
    }
    set("review-progress-text", `${s.reviewed} of ${s.total_clusters} reviewed (${s.progress_pct}%)`);
    const bar = document.getElementById("review-progress-bar");
    if (bar) bar.style.width = `${s.progress_pct}%`;

    // Agreement is over DECIDED clusters only, and is stated as an agreement
    // rate rather than an accuracy -- one reviewer eyeballing imagery is not
    // ground truth, and labelling it "accuracy" would overstate what it is.
    const agree = document.getElementById("review-agreement");
    if (agree) {
      agree.innerHTML = s.agreement_pct === null
        ? "No confirm/reject decisions recorded yet."
        : `Human agreement with the model on decided clusters:
           <b style="color:var(--cyan-bright)">${s.agreement_pct}%</b>
           (${s.confirmed_n} of ${s.confirmed_n + s.rejected_n}). Unsure and pending excluded.`;
    }
  }

  function applyFilter() {
    const mode = document.getElementById("review-filter").value;
    filtered = clusters.filter((c) => {
      const v = c.verdict || "pending";
      return mode === "all" ? true : v === mode;
    });
    renderList();
  }

  function renderList() {
    const list = document.getElementById("review-list");
    if (!filtered.length) {
      list.innerHTML = `<div class="sub" style="padding:12px">No clusters match this filter.</div>`;
      return;
    }
    list.innerHTML = filtered.map((c) => {
      const v = c.verdict || "pending";
      const active = selected && selected.file === c.file ? " active" : "";
      return `<div class="review-item${active}" data-file="${c.file}">
        <span class="dot ${v}"></span>
        <span class="review-item-rank">#${c.rank}</span>
        <span class="review-item-ha">${fmt(c.ha)} ha</span>
        <span class="sub review-item-class">${c.govt_class}</span>
      </div>`;
    }).join("");
    list.querySelectorAll(".review-item").forEach((el) => {
      el.addEventListener("click", () => {
        const c = clusters.find((x) => x.file === el.dataset.file);
        if (c) select(c);
      });
    });
  }

  function select(c) {
    selected = c;
    document.getElementById("review-empty").style.display = "none";
    document.getElementById("review-detail").style.display = "";

    document.getElementById("review-detail-title").textContent =
      `Cluster #${c.rank} — ${fmt(c.ha)} ha`;
    document.getElementById("review-detail-meta").innerHTML =
      `Government class today: <b>${c.govt_class}</b> ·
       ${c.lat.toFixed(5)}, ${c.lon.toFixed(5)}`;
    document.getElementById("review-img").src = ariaApi.reviewImageUrl(c.file);
    document.getElementById("review-maps-link").href = c.google_maps;
    document.getElementById("review-notes").value = c.notes || "";

    document.querySelectorAll(".btn-verdict").forEach((b) => b.classList.remove("chosen"));
    if (c.verdict) {
      const btn = document.getElementById(`review-btn-${c.verdict}`);
      if (btn) btn.classList.add("chosen");
    }
    document.getElementById("review-saved-state").textContent = c.verdict
      ? `${VERDICT_LABEL[c.verdict]}${c.reviewed_at ? ` — saved ${c.reviewed_at.replace("T", " ")}` : ""}`
      : "No verdict recorded for this cluster yet.";

    renderList();  // repaint so the active highlight follows the selection
  }

  async function setVerdict(verdict) {
    if (!selected) return;
    const notes = document.getElementById("review-notes").value;
    const target = selected;
    try {
      const res = await ariaApi.reviewSetVerdict(target.file, verdict, notes);
      target.verdict = verdict;
      target.notes = verdict ? notes : "";
      target.reviewed_at = verdict ? new Date().toISOString().slice(0, 19) : "";
      applySummary(res.summary);
      // Re-apply the filter, not just the list: under "Pending only" a cluster
      // that was just decided has to leave the view, and prev/next must walk
      // the new list rather than a stale one.
      const wasIndex = filtered.indexOf(target);
      applyFilter();
      if (!filtered.includes(target) && filtered.length) {
        select(filtered[Math.min(wasIndex, filtered.length - 1)]);
      } else {
        select(target);
      }
      toast.success(verdict ? VERDICT_LABEL[verdict] : "Verdict cleared");
    } catch (e) {
      toast.error("Could not save verdict: " + e.message);
    }
  }

  function step(delta) {
    if (!selected || !filtered.length) return;
    const i = filtered.indexOf(selected);
    if (i === -1) { select(filtered[0]); return; }
    select(filtered[(i + delta + filtered.length) % filtered.length]);
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("review-filter").addEventListener("change", () => {
      applyFilter();
      if (filtered.length && !filtered.includes(selected)) select(filtered[0]);
    });
    document.getElementById("review-prev").addEventListener("click", () => step(-1));
    document.getElementById("review-next").addEventListener("click", () => step(1));
    document.getElementById("review-btn-confirmed").addEventListener("click", () => setVerdict("confirmed"));
    document.getElementById("review-btn-rejected").addEventListener("click", () => setVerdict("rejected"));
    document.getElementById("review-btn-unsure").addEventListener("click", () => setVerdict("unsure"));
    document.getElementById("review-btn-clear").addEventListener("click", () => setVerdict(""));
    document.getElementById("review-export-btn").addEventListener("click", () => {
      window.open(ariaApi.reviewExportUrl(), "_blank");
    });

    // Keyboard shortcuts make grading 233 clusters practical. Scoped to the
    // review page, and suppressed while typing in the notes field.
    document.addEventListener("keydown", (e) => {
      const page = document.getElementById("page-review");
      if (!page || !page.classList.contains("active")) return;
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      const map = { c: "confirmed", r: "rejected", u: "unsure" };
      if (map[e.key.toLowerCase()]) { setVerdict(map[e.key.toLowerCase()]); e.preventDefault(); }
      else if (e.key === "ArrowRight") { step(1); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { step(-1); e.preventDefault(); }
    });
  });

  window.addEventListener("aria:page-shown", (e) => {
    if (e.detail.page === "review") render();
  });
})();
