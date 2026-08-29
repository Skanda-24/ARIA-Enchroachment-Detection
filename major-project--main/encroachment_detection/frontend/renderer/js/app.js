// ARIA — main application logic: page router, top-bar status polling,
// sidebar navigation, gesture toggle.
window.ariaApp = (function () {
  // 7-page order (2026-07-31: Manual Verification added). The old standalone "data"
  // (Statistics) page was merged into "xai" -- it now renders as the
  // Statistics block at the bottom of page 4, so gesture next/prev
  // navigation must not try to visit it as a separate page.
  // "review" (Manual Verification, added 2026-07-31) sits after xai: it is a
  // human layer on top of the automated proof, so it reads naturally right
  // after the accuracy page. It is NOT gated behind Run Detection -- the
  // traversal-review platter is a fixed audit artefact on disk, not
  // run-specific output, and a reviewer must be able to grade it at any time.
  const PAGES = ["home", "detect", "timeline", "xai", "review", "assistant", "reports"];
  let currentIndex = 0;
  let locked = false;

  // ---------------------------------------------------------------------
  // Detection-run gate (2026-07-30, per explicit design decision): pages 3
  // (Before/After & Mapping) and 4 (Accuracy, Proofs & Statistics) show
  // "how correctly THIS run's predictions were verified" -- that proof is
  // specific to a completed detection run, not a static page, so it must
  // only appear AFTER "Run Detection" is clicked on page 2, every session,
  // even though validated data already exists on disk from earlier runs.
  // Page 1's own validation section is unaffected -- it's the general,
  // always-available dataset-sample validation, not a run-specific proof.
  let lastRun = null; // { yearFrom, yearTo, bbox, ts } once a run completes
  function markDetectionComplete(meta) {
    lastRun = { ...meta, ts: Date.now() };
    window.dispatchEvent(new CustomEvent("aria:detection-complete", { detail: lastRun }));
  }
  function hasRunDetection() {
    return lastRun !== null;
  }

  function showPage(name) {
    if (locked) return;
    document.querySelectorAll(".page").forEach((p) => p.classList.remove("active"));
    document.querySelectorAll(".nav-icon").forEach((i) => i.classList.remove("active"));
    const page = document.getElementById(`page-${name}`);
    const icon = document.querySelector(`.nav-icon[data-page="${name}"]`);
    if (page) page.classList.add("active");
    if (icon) icon.classList.add("active");
    currentIndex = PAGES.indexOf(name);
    window.dispatchEvent(new CustomEvent("aria:page-shown", { detail: { page: name } }));
  }

  function nextPage() {
    showPage(PAGES[(currentIndex + 1) % PAGES.length]);
  }
  function prevPage() {
    showPage(PAGES[(currentIndex - 1 + PAGES.length) % PAGES.length]);
  }

  function setLocked(v) {
    locked = v;
    toast[v ? "info" : "success"](v ? "Page locked" : "Page unlocked");
  }

  async function pollStatus() {
    try {
      const status = await ariaApi.status();
      const apiBadge = document.getElementById("badge-api");
      apiBadge.classList.toggle("online", status.api_online);
      apiBadge.querySelector(".label").textContent = status.api_online ? "API ONLINE" : "API OFFLINE";

      const gestureBadge = document.getElementById("badge-gesture");
      gestureBadge.classList.toggle("online", status.gesture_active);

      window.ariaStatus = status;
      window.dispatchEvent(new CustomEvent("aria:status", { detail: status }));
    } catch (e) {
      document.getElementById("badge-api").classList.remove("online");
      document.getElementById("badge-api").querySelector(".label").textContent = "API OFFLINE";
    }
  }

  function initNav() {
    document.querySelectorAll(".nav-icon").forEach((icon) => {
      icon.addEventListener("click", () => showPage(icon.dataset.page));
    });
  }

  function initGestureToggle() {
    let active = false;
    let busy = false;

    // Both the topbar badge and the Home page's "Enable Gesture Control"
    // button route through this one handler -- gesture control needs the
    // BACKEND detector started too (gestureStart/gestureStop), not just the
    // SSE stream attached, so duplicating the logic per control would leave
    // one of them showing a dead overlay that never fires an event.
    async function toggleGesture() {
      if (busy) return;                    // guard against double-clicks
      busy = true;
      try {
        if (!active) {
          await ariaApi.gestureStart();
          window.ariaGesture.attach();
          toast.success("Gesture control started");
        } else {
          await ariaApi.gestureStop();
          window.ariaGesture.detach();
          toast.info("Gesture control stopped");
        }
        active = !active;
      } catch (e) {
        toast.error("Gesture control unavailable: " + e.message);
        window.ariaGesture.detach();
        active = false;
      } finally {
        busy = false;
      }
    }

    ["badge-gesture", "gesture-toggle-btn"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("click", toggleGesture);
    });
  }

  function init() {
    initNav();
    initGestureToggle();
    showPage("home");
    pollStatus();
    setInterval(pollStatus, 4000);
  }

  document.addEventListener("DOMContentLoaded", init);

  return {
    showPage, nextPage, prevPage, setLocked, get locked() { return locked; },
    markDetectionComplete, hasRunDetection, get lastRun() { return lastRun; },
  };
})();
