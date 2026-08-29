// ARIA — consumes gesture events streamed from the Python backend (SSE)
// and drives page navigation / lock / scroll / zoom.
window.ariaGesture = (function () {
  let stream = null;
  let legendVisible = true;
  let active = false;

  // Human-readable names for the Home page's live status readout, so the
  // guide there reflects what the detector actually fired rather than raw
  // event type strings.
  const LABELS = {
    swipe_right: "swipe right → next page",
    swipe_left: "swipe left → previous page",
    lock: "fist → UI locked",
    unlock: "open palm → UI unlocked",
    clap_home: "hands together → Home",
    scroll_down: "scroll down",
    scroll_up: "scroll up",
    legend_toggle: "peace → legend toggled",
    confirm: "thumbs up → confirm",
    zoom_in: "left-hand pinch → zoom in",
    zoom_out: "right-hand pinch → zoom out",
    select: "point + fist → select",
  };

  // Mirrors ariaApp.locked so scroll can be suppressed while locked. Page
  // navigation is already blocked inside ariaApp.showPage, but scrolling
  // bypasses it entirely -- a "locked" UI that still scrolls isn't locked.
  let uiLocked = false;
  const SCROLL_STEP = 220;   // matches config.GESTURE_SCROLL_STEP_PX

  function setStatus(id, text, color) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    if (color) el.style.color = color;
  }

  function reportState() {
    setStatus("gesture-status-text", active ? "active — tracking" : "disabled",
              active ? "var(--green)" : "var(--text-dim)");
    const btn = document.getElementById("gesture-toggle-btn");
    if (btn) btn.textContent = active ? "Disable Gesture Control" : "Enable Gesture Control";
    if (!active) {
      setStatus("gesture-last-text", "—", "var(--text-dim)");
      setStatus("gesture-lock-text", "unlocked", "var(--text-dim)");
    }
  }

  function handleEvent(evt) {
    // Two-hand mode: shown explicitly so the user knows which role set is
    // live. With both hands up the roles split (left = cursor/zoom-in/lock,
    // right = navigate/zoom-out/click) and two operations run at once; with
    // one hand, that hand gets the full navigation set instead.
    if (evt.type === "hands_mode") {
      setStatus("gesture-mode-text",
                evt.two_hand ? "TWO-HAND MODE — left: cursor · right: navigate"
                             : "one-hand mode — full navigation",
                evt.two_hand ? "var(--cyan-bright)" : "var(--text-dim)");
      document.body.classList.toggle("two-hand-mode", !!evt.two_hand);
      return;
    }
    const label = LABELS[evt.type];
    if (label) setStatus("gesture-last-text", label, "var(--cyan-bright)");
    if (evt.type === "lock") setStatus("gesture-lock-text", "LOCKED", "var(--red)");
    if (evt.type === "unlock") setStatus("gesture-lock-text", "unlocked", "var(--green)");

    switch (evt.type) {
      case "swipe_right":
        ariaApp.nextPage();
        break;
      case "swipe_left":
        ariaApp.prevPage();
        break;
      case "lock":
        uiLocked = true;
        ariaApp.setLocked(true);
        break;
      case "unlock":
        uiLocked = false;
        ariaApp.setLocked(false);
        break;
      case "clap_home":
        ariaApp.showPage("home");
        break;
      case "scroll_down":
      case "scroll_up":
        if (uiLocked) break;
        document.getElementById("page-container").scrollBy({
          top: evt.type === "scroll_down" ? SCROLL_STEP : -SCROLL_STEP,
          behavior: "smooth",
        });
        break;
      case "legend_toggle":
        legendVisible = !legendVisible;
        document.querySelectorAll(".map-legend").forEach((l) => (l.style.display = legendVisible ? "" : "none"));
        break;
      case "confirm": {
        // If hand-cursor mode is active (toggled via "point"), thumbs-up
        // clicks whatever's actually under the tracked cursor -- forwarded
        // to cursor.js, which owns that logic. Otherwise fall back to the
        // simpler pre-cursor behaviour: click the page's one primary CTA.
        if (window.ariaCursor && window.ariaCursor.active) {
          window.dispatchEvent(new CustomEvent("aria:gesture", { detail: evt }));
        } else {
          const primary = document.querySelector(".page.active .btn-primary");
          if (primary) primary.click();
        }
        break;
      }
      case "select":
      case "zoom_in":
      case "zoom_out":
      case "hand_move":
        // hand_move fires at GESTURE_MOVE_HZ (20/sec) -- deliberately NOT
        // routed through setStatus above (would flicker the "last gesture"
        // readout at 20fps instead of showing discrete, meaningful actions).
        // cursor.js owns turning this into the on-screen pointer + parallax.
        window.dispatchEvent(new CustomEvent("aria:gesture", { detail: evt }));
        break;
      default:
        break;
    }
  }

  function attach() {
    // Never leave a previous EventSource open. A browser EventSource
    // reconnects on its own, so an abandoned one keeps a live server-side
    // listener AND keeps delivering events -- with two attached, every
    // hand_move ran the handlers twice, which is why the UI got heavier the
    // more gesture control was toggled during a session.
    if (stream) { try { stream.close(); } catch { /* already closed */ } stream = null; }
    const overlay = document.getElementById("gesture-overlay");
    overlay.classList.add("active");
    overlay.querySelector("img").src = ariaApi.gestureVideoUrl();
    stream = ariaApi.gestureStream(handleEvent, () => {
      overlay.classList.remove("active");
      active = false;
      reportState();
    });
    active = true;
    reportState();
  }

  function detach() {
    if (stream) { try { stream.close(); } catch { /* already closed */ } stream = null; }
    const overlay = document.getElementById("gesture-overlay");
    // Blank the MJPEG <img> too. Left pointed at the stream URL it keeps the
    // connection open (and the backend encoding JPEGs) even while hidden.
    const img = overlay.querySelector("img");
    if (img) img.src = "";
    document.getElementById("gesture-overlay").classList.remove("active");
    active = false;
    reportState();
    window.dispatchEvent(new CustomEvent("aria:gesture-detached"));
  }

  // NOTE: button wiring lives in app.js initGestureToggle(), not here --
  // starting gesture control also requires the backend detector to be
  // started/stopped (ariaApi.gestureStart/gestureStop), so both the topbar
  // badge and the Home page button must go through that one shared handler.
  // Attaching the stream without starting the backend would show a dead
  // overlay and never fire an event.
  document.addEventListener("DOMContentLoaded", reportState);

  // Detach on reload/close as well as on quit. Without this, an Electron
  // reload abandons the EventSource and MJPEG connections mid-flight and the
  // backend keeps them until they time out, stacking listeners across reloads.
  window.addEventListener("beforeunload", () => {
    if (stream) { try { stream.close(); } catch { /* already closed */ } }
    // keepalive so the request still goes out while the page is tearing down
    try {
      fetch(ariaApi.base + "/api/gesture/stop", { method: "POST", keepalive: true });
    } catch { /* backend already gone */ }
  });

  return { attach, detach, reportState, get active() { return active; } };
})();
