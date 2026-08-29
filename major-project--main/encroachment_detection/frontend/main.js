const { app, BrowserWindow, net } = require("electron");
const path = require("path");

let mainWindow;

// Closing the ARIA window used to leave the backend's gesture detector — and
// with it the webcam — running in the Python process. Nothing in the app ever
// told the backend to stop, so the camera light stayed on until the backend
// itself was killed. Quitting now sends an explicit stop.
//
// This is fire-and-forget on purpose: the backend may already be gone, and a
// failure here must never block or delay the app from quitting. The detector
// also shuts itself down when no client has been listening for a few seconds
// (config.GESTURE_IDLE_SHUTDOWN), which covers a crash or force-kill where
// this request can't be sent at all.
const API_BASE = process.env.ARIA_API_BASE || "http://127.0.0.1:8000";
let gestureStopSent = false;

function stopGestureControl() {
  if (gestureStopSent) return;
  gestureStopSent = true;
  try {
    const req = net.request({ method: "POST", url: `${API_BASE}/api/gesture/stop` });
    req.on("error", () => {});   // backend already down — nothing to stop
    req.end();
  } catch {
    /* never let shutdown cleanup throw */
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1600,
    height: 1000,
    minWidth: 1100,
    minHeight: 700,
    backgroundColor: "#0a0e17",
    title: "ARIA — Encroachment Detection System",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"));
  // "close" fires BEFORE the window is destroyed, which is the last moment the
  // request can reliably be issued; "closed" is too late on some platforms.
  mainWindow.on("close", stopGestureControl);
  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

app.whenReady().then(createWindow);

// Belt and braces: covers Cmd/Ctrl+Q and OS-initiated shutdown, which don't
// necessarily go through the window's own close handler.
app.on("before-quit", stopGestureControl);
app.on("will-quit", stopGestureControl);

app.on("window-all-closed", () => {
  stopGestureControl();
  if (process.platform !== "darwin") app.quit();
});

app.on("activate", () => {
  if (BrowserWindow.getAllWindows().length === 0) createWindow();
});
