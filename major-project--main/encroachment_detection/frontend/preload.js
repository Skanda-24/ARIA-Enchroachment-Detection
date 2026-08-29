const { contextBridge } = require("electron");

// Security bridge — renderer runs with contextIsolation on and no direct
// Node access. Everything the renderer needs from the backend goes over
// plain HTTP/SSE to http://127.0.0.1:8000 (see renderer/js/api.js), so this
// bridge only needs to expose a couple of environment facts.
contextBridge.exposeInMainWorld("aria", {
  apiBase: "http://127.0.0.1:8000",
  platform: process.platform,
});
