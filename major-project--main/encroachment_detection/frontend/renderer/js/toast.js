// ARIA — popup notification system.
window.toast = (function () {
  let container = null;

  function ensureContainer() {
    if (!container) {
      container = document.createElement("div");
      container.className = "toast-container";
      document.body.appendChild(container);
    }
    return container;
  }

  // Gesture control can fire notifications far faster than a human reads them
  // (a lock, an unlock and several page changes in a couple of seconds), and
  // each one sat in the DOM for a full 4s. Stacked up they cost layout and
  // compositing on every frame, which showed up as the UI getting heavier the
  // more gestures were performed. Oldest are evicted past the cap, and an
  // identical message repeated back-to-back refreshes the existing toast
  // instead of adding another.
  const MAX_TOASTS = 4;
  let lastMessage = null;
  let lastEl = null;

  function show(message, type = "info", duration = 4000) {
    const c = ensureContainer();
    if (message === lastMessage && lastEl && lastEl.isConnected) {
      clearTimeout(lastEl._t);
      lastEl._t = setTimeout(() => lastEl.remove(), duration);
      return;
    }
    while (c.childElementCount >= MAX_TOASTS) c.firstElementChild.remove();
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    c.appendChild(el);
    el._t = setTimeout(() => el.remove(), duration);
    lastMessage = message;
    lastEl = el;
  }

  return {
    info: (msg) => show(msg, "info"),
    success: (msg) => show(msg, "success"),
    error: (msg) => show(msg, "error", 6000),
  };
})();
