# ARIA — Automated River & Landscape Intelligence Analyst

AI-based encroachment detection system. Segments 30 years (1995–2024) of
Landsat + Sentinel-1/2 satellite imagery over the Arkavathi watershed,
Karnataka, into 6 land-cover classes with a U-Net (EfficientNet-B0 encoder),
flags pixels that transitioned from a protected class (Water/Forest/
Agricultural/Wetland) to Urban/Built-up as encroachment, sub-types each
encroached region with XGBoost, and validates every prediction against
(1) raw-band spectral physics and (2) official government LULC ground
truth — see `data/SOURCES.md` and the `/api/proof` endpoint. Ships as an
Electron desktop app with a local FastAPI backend, a local LLM assistant
(Ollama), and webcam gesture control.

## Quick start

```powershell
# 1. Install everything (Python env, npm deps, pulls the local LLM model)
.\setup\install.ps1

# 2. Run the backend + desktop app
.\setup\run.ps1
```

That's it for exploring the UI. To generate real results, open the app,
go to **Detect**, and click **Run Detection** — this runs the full pipeline
(data acquisition → preprocessing → training → inference → change detection
→ classification → explainability → validation) and can take from minutes
(cached years) to hours (fresh training/acquisition) depending on what's
already cached under `data/` and `models/`.

## Requirements

- Windows 10/11
- Python 3.11–3.13 (via [Anaconda](https://www.anaconda.com/) recommended —
  see the rasterio note below) or a plain `venv` if you don't use conda
- [Node.js](https://nodejs.org/) 18+
- [Ollama](https://ollama.com/) (for the AI assistant page)
- An NVIDIA GPU is strongly recommended for training in reasonable time
  (falls back to CPU otherwise, much slower)
- A webcam (optional, only needed for gesture control)

### ⚠️ Windows Smart App Control note

If Windows **Smart App Control** is enabled on your machine (Settings → Privacy
& security → Windows Security → App & browser control), the plain `pip`
wheel for `rasterio` will fail to import with:

```
Cannot find gdalvrt.xsd (GDAL_DATA is not defined)
... An Application Control policy has blocked this file.
```

This is Smart App Control blocking one unsigned DLL bundled in the pip
wheel (`proj_9-*.dll`) — it is not a bug in this project. `setup/install.ps1`
already works around it by installing `rasterio`/`geopandas`/`shapely`/
`fiona`/`pyproj` via **conda-forge** instead of pip, which uses a
differently-built binary that passes the check. Don't disable Smart App
Control to work around this — per Microsoft, once disabled it cannot be
re-enabled without reinstalling Windows.

## Where the data comes from

All satellite imagery is pulled from **Microsoft Planetary Computer**
(`planetarycomputer.microsoft.com`), a free, public, no-login STAC catalog
serving the actual USGS Landsat Collection 2 and ESA Copernicus Sentinel-1/2
archives as cloud-optimized GeoTIFFs. Government land-use ground truth
(Survey of India / Bhuvan LULC) is stored under `data/raw/lulc/`. Every file
pulled is logged to `data/SOURCES.md` with its exact source collection,
scene IDs, license, and acquisition timestamp — that file is the
traceability record for the project's dataset-validity claim.

## Project layout

```
backend/            FastAPI server + all Python AI/ML pipeline code
  main.py             35+ REST endpoints, SSE streaming
  config.py            paths, constants, class definitions
  src/
    data_acquisition.py   pulls real satellite composites (Planetary Computer)
    preprocessing.py      6-channel stack, hybrid labeling, patch extraction
    model.py / train.py   U-Net (EfficientNet-B0), two-stage training
    predict.py             sliding-window inference, all 30 years
    change_detection.py    encroachment vs 1995 baseline, area in hectares
    classification.py      XGBoost encroachment sub-type classifier
    explainability.py      GradCAM + SHAP
    validation.py          independent spectral-physics + govt-match proof
    generate_validation_samples.py
    gesture_detector.py    MediaPipe hand-gesture control
    llm_assistant.py       Ollama-backed chat, grounded on live stats
    report_generator.py    PDF report (FPDF2)
frontend/           Electron desktop app
  main.js / preload.js
  renderer/           index.html, glass.css, all page JS
data/                raw/processed/outputs — see .gitignore, mostly regenerated
models/              trained weights — regenerated, not committed
setup/               install.ps1, run.ps1
```

## Development

Backend only (for API testing without the desktop shell):

```powershell
cd backend
python main.py   # http://127.0.0.1:8000
```

Frontend only (backend must already be running):

```powershell
cd frontend
npm install
npm start
```
