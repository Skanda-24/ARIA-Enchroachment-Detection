// ARIA — hand-driven cursor + parallax (2026-07-30). Consumes the
// continuous "hand_move" gesture events (backend, ~20Hz) forwarded by
// gesture.js as "aria:gesture" CustomEvents, and:
//   1. drives a smoothed on-screen pointer dot that follows the hand,
//   2. applies a subtle parallax tilt to glass-cards based on cursor
//      position relative to each card,
//   3. "clicks" whatever element the cursor is hovering when a thumbs-up
//      (the existing "confirm" gesture) fires, while cursor mode is active.
// Cursor mode toggles on the existing "point" gesture (cursor_toggle),
// already wired in gesture_detector.py -- this module just gives that
// event somewhere real to land.
window.ariaCursor = (function () {
  let el = null;
  let active = false;
  // Raw target (where the hand actually is) vs smoothed display position --
  // separated so motion reads as fluid hand-tracking instead of jittery
  // frame-to-frame teleporting. Exponential smoothing, not a CSS transition,
  // because a fixed-duration transition looks wrong at variable event
  // spacing (real camera frame times aren't perfectly uniform).
  let targetX = 0.5, targetY = 0.5;
  let curX = 0.5, curY = 0.5;
  let rafId = null;
  const SMOOTHING = 0.25; // 0-1, higher = snappier/less smoothed

  const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const PARALLAX_STRENGTH = reduceMotion ? 0 : 10; // px of max card translate
  const PARALLAX_RADIUS = 380; // px -- cards further than this from the cursor get no tilt

  function ensureEl() {
    if (el) return el;
    el = document.createElement("div");
    el.id = "hand-cursor";
    el.innerHTML = `<div class="hc-ring"></div><div class="hc-dot"></div>`;
    document.body.appendChild(el);
    return el;
  }

  function screenPos() {
    return { x: curX * window.innerWidth, y: curY * window.innerHeight };
  }

  // getBoundingClientRect() forces a synchronous layout, and the old code did
  // one PER CARD PER FRAME (60fps x every card on the page). On the longer
  // pages that is real, continuous main-thread work, and it is the reason the
  // UI felt heavier the longer the cursor stayed on screen. Rects are now
  // cached and refreshed a few times a second instead -- cards don't move
  // between frames, so re-measuring every frame bought nothing.
  let rectCache = [];
  let rectCacheAt = 0;
  const RECT_CACHE_MS = 250;

  function cardRects(now) {
    if (now - rectCacheAt < RECT_CACHE_MS && rectCache.length) return rectCache;
    const active_page = document.querySelector(".page.active");
    rectCache = !active_page ? [] :
      Array.from(active_page.querySelectorAll(":scope > .glass-card")).map((card) => {
        const r = card.getBoundingClientRect();
        return { card, cx: r.left + r.width / 2, cy: r.top + r.height / 2 };
      });
    rectCacheAt = now;
    return rectCache;
  }

  function invalidateRects() { rectCacheAt = 0; }
  window.addEventListener("resize", invalidateRects);
  window.addEventListener("aria:page-shown", invalidateRects);
  document.addEventListener("scroll", invalidateRects, true);

  function applyParallax(px, py) {
    if (PARALLAX_STRENGTH === 0) return;
    cardRects(performance.now()).forEach(({ card, cx, cy }) => {
      const dx = px - cx, dy = py - cy;
      const dist = Math.hypot(dx, dy);
      if (dist > PARALLAX_RADIUS) {
        card.style.transform = "";
        return;
      }
      const falloff = 1 - dist / PARALLAX_RADIUS; // 1 at cursor, 0 at edge of radius
      const tx = (dx / PARALLAX_RADIUS) * PARALLAX_STRENGTH * falloff;
      const ty = (dy / PARALLAX_RADIUS) * PARALLAX_STRENGTH * falloff;
      card.style.transform = `translate(${tx.toFixed(1)}px, ${ty.toFixed(1)}px)`;
    });
  }

  function tick() {
    curX += (targetX - curX) * SMOOTHING;
    curY += (targetY - curY) * SMOOTHING;
    const { x, y } = screenPos();
    if (el) el.style.transform = `translate(${x}px, ${y}px)`;
    applyParallax(x, y);
    rafId = requestAnimationFrame(tick);
  }

  function show() {
    ensureEl().classList.add("visible");
    document.body.classList.add("hand-cursor-active");
    if (!rafId) rafId = requestAnimationFrame(tick);
  }

  function hide() {
    if (el) el.classList.remove("visible");
    document.body.classList.remove("hand-cursor-active");
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    document.querySelectorAll(".page.active > .glass-card").forEach((c) => (c.style.transform = ""));
  }

  function clickUnderCursor() {
    const { x, y } = screenPos();
    const target = document.elementFromPoint(x, y);
    if (!target) return;
    const clickable = target.closest("button, a, .nav-icon, .mode-tab, .layer-tab, [onclick]");
    if (clickable) {
      clickable.classList.add("hc-pulse");
      setTimeout(() => clickable.classList.remove("hc-pulse"), 250);
      clickable.click();
    }
  }

  window.addEventListener("aria:gesture", (e) => {
    const evt = e.detail;
    if (evt.type === "hand_move") {
      targetX = evt.x; targetY = evt.y;

      // Cursor mode is now a STATE owned by the backend (`pointing`: index up,
      // other fingers curled), not a toggle and not "any hand is visible".
      // Previously ANY detected hand switched the cursor on and it never went
      // off, so the pointer was permanently on screen and dragged around by
      // every hand movement, including swipes and scrolls (reported live: "the
      // cursor shouldn't be always on"). Now the pointer exists exactly while
      // the user is pointing.
      const wantActive = evt.pointing === true;
      if (wantActive && !active) {
        active = true;
        curX = targetX; curY = targetY;   // jump, don't glide in from 0,0
        show();
      } else if (!wantActive && active) {
        active = false;
        hide();
      }
      if (!active) return;
      if (el) {
        // pinch is now a palm-normalised ratio (~0.2 pinched, ~1.0 open),
        // so map that range onto the ring size.
        const pinchScale = Math.max(0.55, Math.min(1.35, evt.pinch));
        el.style.setProperty("--hc-scale", pinchScale.toFixed(2));
      }
      return;
    }
    // "select" = pointing hand + a fist on the OTHER hand (2026-07-31).
    // Thumbs-up is kept as a one-handed fallback.
    if ((evt.type === "select" || evt.type === "confirm") && active) {
      clickUnderCursor();
    }
    if (evt.type === "zoom_in" || evt.type === "zoom_out") {
      // Documented in the Home page's gesture guide since it was written,
      // but never actually wired to anything -- pinch fired the event and
      // nothing consumed it. Zooms whichever Leaflet map instance is
      // visible on the current page, found via window.ariaActiveLeafletMap
      // (each map-owning page module sets this when it creates its map).
      const m = window.ariaActiveLeafletMap && window.ariaActiveLeafletMap();
      if (m) {
        if (evt.type === "zoom_in") m.zoomIn(0.5);
        else m.zoomOut(0.5);
      }
    }
  });

  window.addEventListener("aria:gesture-detached", () => {
    active = false;
    hide();
  });

  return { get active() { return active; } };
})();
