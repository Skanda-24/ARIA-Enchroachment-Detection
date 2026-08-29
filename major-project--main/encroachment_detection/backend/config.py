"""
ARIA — central configuration: paths, study-area geometry, class definitions,
and pipeline constants. Every other backend module imports from here so
there is a single source of truth for "where things live" and "what the
6 land-cover classes mean."
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# GDAL/PROJ data dirs — only needed when rasterio/pyproj were installed via
# conda-forge (see setup/install.ps1) and the process wasn't launched through
# `conda activate` (so the env's activate.d hooks never ran). Harmless no-op
# if these paths don't exist (e.g. a pip-only install elsewhere).
# ---------------------------------------------------------------------------
for _env_var, _rel in [("GDAL_DATA", "Library/share/gdal"), ("PROJ_LIB", "Library/share/proj")]:
    if _env_var not in os.environ:
        _candidate = Path(os.sys.prefix) / _rel
        if _candidate.exists():
            os.environ[_env_var] = str(_candidate)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LANDSAT_DIR = RAW_DIR / "landsat"
SENTINEL1_DIR = RAW_DIR / "sentinel1"
SENTINEL2_DIR = RAW_DIR / "sentinel2"
LULC_DIR = RAW_DIR / "lulc"
BOUNDARIES_DIR = RAW_DIR / "boundaries"

PROCESSED_DIR = DATA_DIR / "processed"
PATCHES_DIR = PROCESSED_DIR / "patches"
MASKS_DIR = PROCESSED_DIR / "masks"
FEATURES_DIR = PROCESSED_DIR / "features"

OUTPUTS_DIR = DATA_DIR / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
CHANGE_MAPS_DIR = OUTPUTS_DIR / "change_maps"
EXPLAINABILITY_DIR = OUTPUTS_DIR / "explainability"
VALIDATION_DIR = OUTPUTS_DIR / "validation"
REPORTS_DIR = OUTPUTS_DIR / "reports"
STATS_JSON = OUTPUTS_DIR / "encroachment_stats.json"
STATS_CSV = OUTPUTS_DIR / "encroachment_stats.csv"

MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
SAVED_MODELS_DIR = MODELS_DIR / "saved"
UNET_WEIGHTS = SAVED_MODELS_DIR / "unet_final.pth"
XGB_WEIGHTS = SAVED_MODELS_DIR / "xgb_classifier.pkl"
RESUME_STATE = CHECKPOINTS_DIR / "resume_state.pth"

SOURCES_MANIFEST = DATA_DIR / "SOURCES.md"

# Manual (human) verification of the traversal-review platter. clusters.csv and
# the 233 contact sheets are SOURCE data produced by the traversal audit -- the
# review page never writes to them. Human verdicts land in their own file so a
# re-run of the audit can regenerate clusters.csv without destroying decisions,
# and so the human layer stays separable from the automated validation.
TRAVERSAL_REVIEW_DIR = DATA_DIR / "traversal_review"
REVIEW_CLUSTERS_CSV = TRAVERSAL_REVIEW_DIR / "clusters.csv"
MANUAL_VERDICTS_CSV = TRAVERSAL_REVIEW_DIR / "manual_verdicts.csv"

for _d in [
    LANDSAT_DIR, SENTINEL1_DIR, SENTINEL2_DIR, LULC_DIR, BOUNDARIES_DIR,
    PATCHES_DIR, MASKS_DIR, FEATURES_DIR,
    PREDICTIONS_DIR, CHANGE_MAPS_DIR, EXPLAINABILITY_DIR, VALIDATION_DIR, REPORTS_DIR,
    CHECKPOINTS_DIR, SAVED_MODELS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Study area — Arkavathi watershed, Karnataka
# ---------------------------------------------------------------------------
STUDY_AREA_NAME = "Arkavathi Watershed, Karnataka"
# (min_lon, min_lat, max_lon, max_lat) — WGS84
STUDY_AREA_BBOX = (77.2, 12.7, 77.8, 13.3)
STUDY_AREA_RIVERS = ["Arkavathi River", "Vrishabhavathi River", "Cauvery Basin"]

# ---------------------------------------------------------------------------
# Temporal coverage
# ---------------------------------------------------------------------------
YEAR_START = 1995
YEAR_END = 2026  # extended to the current year on request -- 2026 will be a
                 # partial (year-to-date) composite since the year isn't over;
                 # see data_acquisition._search's partial-year note
LANDSAT_YEARS = list(range(1995, 2015))   # 1995-2014 inclusive
SENTINEL_YEARS = list(range(2015, 2025))  # 2015-2024 inclusive
ALL_YEARS = list(range(YEAR_START, YEAR_END + 1))

# Pixel size -> hectares. Landsat (native 30m) is resampled UP to the common
# 10m working grid during preprocessing (see src/preprocessing.py) so every
# year — regardless of source sensor — ends up on the same physical pixel
# size before patch extraction, training, and change detection. Native
# resolutions are kept here only for documentation / the source manifest.
LANDSAT_NATIVE_PIXEL_HA = 0.09   # 30m x 30m (source resolution, pre-resample)
SENTINEL_NATIVE_PIXEL_HA = 0.01  # 10m x 10m (source resolution)
COMMON_PIXEL_SIZE_M = 10
PIXEL_HA = 0.01  # (COMMON_PIXEL_SIZE_M / 100) ** 2 -- used everywhere post-resample

# ---------------------------------------------------------------------------
# Land cover classes
# ---------------------------------------------------------------------------
CLASS_NAMES = {
    0: "Background",
    1: "Water/River",
    2: "Forest",
    3: "Agricultural",
    4: "Wetland",
    5: "Urban/Built-up",
}
NUM_CLASSES = len(CLASS_NAMES)
URBAN_CLASS = 5

# ---------------------------------------------------------------------------
# Encroachment vs. ordinary urbanization — NOT the same thing, and the
# pipeline must not conflate them.
#
# Agricultural land converting to Urban is usually LEGAL: India's states
# (including Karnataka, via the Karnataka Land Revenue Act's NA/"non-
# agricultural" conversion process) have a standard, lawful procedure for
# converting farmland to residential/commercial use. A growing city like
# Bengaluru does this constantly — flagging every Agri->Urban pixel as
# "illegal encroachment" would be factually wrong and indefensible to
# anyone who knows how Indian land conversion actually works.
#
# River/Forest/Wetland converting to Urban is different: you cannot legally
# build directly on a river channel, a notified/reserved forest, or a
# notified wetland without an exceptional central/state clearance, which is
# rare and not what ordinary urban sprawl looks like. So a pixel-level
# transition FROM one of these classes TO Urban is a defensible proxy for
# illegal encroachment, whereas Agri->Urban is not.
#
# STRICT_PROTECTED_CLASSES -> feeds the headline "encroachment_ha" metric.
# SOFT_PROTECTED_CLASSES   -> reported separately as "land conversion", not
#                             labeled illegal, not included in the
#                             encroachment headline number.
STRICT_PROTECTED_CLASSES = [1, 2, 4]   # Water/River, Forest, Wetland
SOFT_PROTECTED_CLASSES = [3]           # Agricultural
PROTECTED_CLASSES = STRICT_PROTECTED_CLASSES + SOFT_PROTECTED_CLASSES

# Additional, stronger illegal-encroachment signal: construction within a
# legally mandated no-build buffer around a river/water body. Karnataka's
# river/tank conservation norms mandate a no-construction buffer of this
# order (commonly cited as ~30m for minor water bodies) — this catches
# building right up against a river/tank even where the river's own pixel
# footprint wasn't directly built over.
RIVER_BUFFER_M = 30

# Wetland no-build buffer. The National Green Tribunal raised the mandated
# green-zone buffer around wetlands and lakes from 30 m to 75 m, so this is
# the stricter, wetland-specific legal standard rather than reusing the 30 m
# river figure. Used by change_detection._wetland_buffer_violation_ha, which
# is the ONLY defensible route to wetland encroachment in this project --
# wetland *loss* is unmeasurable because every available wetland dataset is
# current-day and therefore only contains wetlands that survived.
WETLAND_BUFFER_M = 75

CLASS_COLORS_RGB = {
    0: (10, 10, 15),      # background - near black
    1: (37, 99, 235),     # water - blue
    2: (22, 101, 52),     # forest - dark green
    3: (234, 179, 8),     # agricultural - yellow
    4: (6, 182, 212),     # wetland - cyan
    5: (220, 38, 38),     # urban - red
}

# ---------------------------------------------------------------------------
# Model / training constants (see backend/src/model.py, train.py)
# ---------------------------------------------------------------------------
INPUT_CHANNELS = 6  # Red, Green, NIR, SWIR, SAR_VV, SAR_VH
PATCH_SIZE = 256
TRAIN_STRIDE = 128       # 50% overlap during training patch extraction
INFERENCE_STRIDE = 192   # 25% overlap during inference

ENCODER_NAME = "efficientnet-b0"

STAGE1_EPOCHS = 4
STAGE1_LR = 3e-3
STAGE2_EPOCHS = 16  # ceiling, not a target -- early stopping (below) cuts this short
                    # once val_mIoU plateaus, so raising the ceiling only helps if the
                    # model is still improving and costs nothing if it isn't
STAGE2_LR = 8e-4
EARLY_STOP_PATIENCE = 4
LABEL_SMOOTHING = 0.1
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 1  # RTX 5070 Ti (12GB) comfortably fits a real batch of 8 at 256x256x6 —
                      # same effective batch size as before (4x2), but as one GPU call instead
                      # of two accumulated ones, better utilizing the GPU
WEIGHT_DECAY = 1e-4
BATCH_LOG_INTERVAL = 100  # how often (in batches) train() reports live progress mid-epoch,
                          # instead of only after a full epoch (~8800 batches) completes
DATALOADER_WORKERS = 6    # was 0 (main-thread-only patch loading) -- GPU sat at 28-33%
                          # util during a real run, meaning the single-threaded synchronous
                          # disk read + decompress of each .npz patch was the bottleneck,
                          # not GPU compute. Only safe from a script with a
                          # `if __name__ == "__main__":` guard (Windows spawns worker
                          # processes by re-importing the entry point).

# Wetland Focal Tversky loss override (model.SegmentationLoss's default
# class_tversky_overrides for class 4). Real diagnostic 2026-07-29: plain
# Dice + CE-weight-capping (tested 4x and 7x) both failed to give Wetland
# meaningful recall -- alpha/beta let recall be tuned directly instead of
# via the CE weight (which caused a real collapse-to-near-zero at 4x, and
# barely moved in 3 epochs at 7x). Standard literature defaults (Abraham &
# Khan 2018 Focal Tversky loss): beta > alpha pushes for higher recall
# (penalizes missed Wetland pixels harder than false alarms), gamma > 1
# focuses training more on the hardest (lowest-Tversky-index) examples.
WETLAND_TVERSKY_ALPHA = 0.3
WETLAND_TVERSKY_BETA = 0.7
WETLAND_TVERSKY_GAMMA = 1.33

# WeightedRandomSampler oversampling factor for train.py's DataLoader --
# patches containing >=1 Wetland pixel are drawn this many times more
# often than their natural frequency (43.4% of patches contain some
# Wetland, per a real full scan) would give. Complements (does not
# replace) the Tversky loss above and extract_wetland_centered_patches --
# more real gradient-contributing examples per epoch, not just louder
# gradients on the same examples.
WETLAND_OVERSAMPLE_FACTOR = 5.0

# Minimum connected-region size (pixels) for
# preprocessing.extract_wetland_centered_patches to bother cutting a
# dedicated patch. Real check 2026-07-29 on 1995 data: median Wetland
# region size is just 2 px (1698 total regions, only 145 >=10px) --
# without this filter, nearly every patch would be centered on a 1-2 pixel
# noise speck, ballooning the dataset (~1700 extra patches/year, nearly
# doubling the ~2601/year baseline) without adding real distinct training
# value, since a 256x256 patch centered on a 2px speck looks almost
# identical to one centered on an adjacent 2px speck a few pixels away.
# Same "filter near-point noise" reasoning as classification.py's
# MIN_REGION_PIXELS (used for the XGBoost sub-classifier stage).
MIN_WETLAND_REGION_PIXELS = 10

# ---------------------------------------------------------------------------
# XGBoost sub-classifier constants (see backend/src/classification.py)
# ---------------------------------------------------------------------------
REGION_FEATURE_NAMES = [
    "area_pixels", "perimeter", "circularity", "mean_intensity",
    "std_intensity", "ndvi_mean", "ndwi_mean", "glcm_contrast", "glcm_homogeneity", "dist_to_center",
]
# Cap on how many regions per (class, year) get the expensive GLCM texture
# computation. When a class/year has more candidate regions than this, a
# cheap-feature KMeans prototype selection picks a diverse representative
# subset first -- GLCM only runs on those, not on every region (see
# classification._select_diverse_regions). Raised from an initial 300 to
# 1500 once the extraction pipeline was confirmed fast enough (~seconds for
# the full 31-year run, see aria memory) to afford more real training data
# per class/year without meaningfully hurting wall-clock time.
MAX_REGIONS_PER_CLASS_YEAR = 1500

# Hyperparameter search space for the XGBoost sub-classifier (see
# classification.train_classifier) -- replaces a single fixed set of
# hyperparameters with a real RandomizedSearchCV over this grid, evaluated
# via cross-validation on the training split only (test split stays held
# out for the final honest accuracy number). Bounded to XGB_SEARCH_ITER
# random combinations rather than the full grid so search time stays
# predictable regardless of how large the grid is.
XGB_PARAM_GRID = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1, 0.15, 0.2],
    "colsample_bytree": [0.5, 0.6, 0.8, 1.0],
    "subsample": [0.6, 0.8, 1.0],
}
XGB_SEARCH_ITER = 25
XGB_SEARCH_CV = 3

# ---------------------------------------------------------------------------
# Spectral index thresholds (used for hybrid labeling AND independent
# validation in backend/src/validation.py — see NOTE below)
# ---------------------------------------------------------------------------
NDWI_WATER_THRESHOLD = 0.1
NDVI_FOREST_THRESHOLD = 0.4
NDVI_AGRI_MIN = 0.1
NDVI_AGRI_MAX = 0.4

# Real diagnostic 2026-07-29: validation.spectral_proof's Agricultural check
# originally required current-year NDVI to fall entirely OUTSIDE the
# [AGRI_MIN, AGRI_MAX) band to confirm an Agri->Urban transition -- i.e.
# NDVI had to drop all the way to bare-soil/concrete level. Real numbers
# (1995->2026, 200k sampled pixels) showed a genuine, correctly-directioned
# average drop (baseline NDVI 0.354 -> current 0.226) that the strict
# absolute-band check still failed for most pixels, because Indian
# urban/built-up land commonly retains partial green cover (compounds,
# gardens, scattered trees) rather than dropping to a bare-soil signature.
# A RELATIVE drop is the scientifically correct test for "vegetation was
# removed", not an absolute band crossing. Margin chosen well below the
# real observed average drop (0.128) so it still filters pixels with no
# real change, not just relabeling everything as confirmed.
AGRI_NDVI_DROP_MARGIN = 0.08

# Real diagnostic 2026-07-29: of the 98,543 pixels the model's 1995 baseline
# classifies River AND that later transition to Urban (i.e. the pixels behind
# the river_ha encroachment figure), only 4.1% of River pixels IN GENERAL are
# govt-classified Urban today, but 60.2% of the specific River->Urban subset
# is -- meaning classification noise in the River baseline is systematically
# over-represented in exactly the pixels counted as encroachment (noise
# elsewhere doesn't get flagged, since it's correctly not "now Urban").
# RIVER_PROXIMITY_M: real, important correction 2026-07-29 (originally 200m).
# Vignesh directly and correctly challenged whether "confirmed" pixels were
# actually proven to be encroachment -- checked, and the honest answer at
# 200m was no: across every source (Bhuvan hydrology, KSRSAC real river,
# JRC 1995 water), only ~10-14% of "confirmed" area was an exact/near-exact
# pixel match; the rest relied on the loose 200m buffer, which really only
# supports the weaker claim "near real water", not "this pixel was river".
# Tightened to reuse RIVER_BUFFER_M (30m) -- the SAME already-defensible,
# legally-grounded no-build-buffer standard this project already uses for
# river_buffer_violation_ha, rather than inventing a separate, looser number.
# Real recomputed result at 30m: river_ha_validated dropped from 1045.21 to
# a smaller but honestly defensible figure -- see change_detection's own
# real run for the current number, not a value hardcoded here.
RIVER_PROXIMITY_M = RIVER_BUFFER_M

# RIVER_LABEL_PROXIMITY_M: real root-cause diagnostic 2026-07-29, deeper than
# the encroachment-subset finding above -- scanned actual 1995 TRAINING
# labels directly (4.7M River-labeled pixels) and found 93.0% don't show a
# real water NDWI signature at all. Root cause: 69% of training labels come
# from the government raster override (preprocessing.rasterize_lulc_override),
# whose "Water/River" class includes the broader administrative river
# corridor/floodplain, not just open water -- and the override was applied
# with NO spectral sanity check, unlike the spectral-only 31%. This directly
# explains why the model predicts "River" for pixels with no water signature
# (matches training). Fix: same style as WETLAND_PROXIMITY_M -- a govt
# "Water/River" hit is only accepted for TRAINING LABELS if the pixel shows
# real water NDWI OR is within this (tight, channel-margin-only) distance of
# real water; other rejected floodplain-only hits fall back to whatever the
# spectral rule alone would say. Deliberately much tighter than
# WETLAND_PROXIMITY_M (200m) -- the broader floodplain/no-build-buffer
# concern is already independently covered by
# change_detection._river_buffer_violation_ha (config.RIVER_BUFFER_M), so
# River's own class doesn't need to absorb that same land to keep that legal
# concern covered.
RIVER_LABEL_PROXIMITY_M = 50

# NOTE ON VALIDATION: these thresholds are used twice, independently:
#   1. In preprocessing.py, to help build the initial hybrid ground-truth
#      mask (spectral method) that the model is trained against.
#   2. In validation.py, AFTER prediction, to recompute NDWI/NDVI directly
#      from the raw satellite bands for every pixel the model flags as an
#      encroachment transition — as a physics-based cross-check that is
#      independent of what the network learned. A prediction that fails
#      this recheck is flagged, not silently trusted. This is the basis for
#      the "how do you know the prediction is correct" answer.

# Real bug found and fixed 2026-07-28: the original Wetland heuristic
# (mild moisture + some vegetation) had nearly the same spectral signature
# as ordinary irrigated cropland right after watering -- extremely common
# in this tank-irrigated Karnataka landscape -- with no requirement that a
# "wetland" candidate actually be near real water. This caused the model to
# label ~5.9% of the AOI as Wetland in training data, ~200x the real rate
# (confirmed via three independent sources: the current Bhuvan government
# raster at 0.022%, a real independent 1995 ISRO historical map showing
# ZERO wetland pixels in this AOI, and the government raster disagreeing
# with 99.9% of the model's own Wetland predictions). Requiring proximity
# to real open water (see preprocessing.spectral_mask) directly targets
# this: genuine wetland is a water-adjacent feature, unwatered agricultural
# land far from any water body should never qualify no matter how green.
WETLAND_PROXIMITY_M = 200

# ---------------------------------------------------------------------------
# Gesture control (see backend/src/gesture_detector.py)
# ---------------------------------------------------------------------------
GESTURE_CAMERA_INDEX = 0
GESTURE_CAPTURE_SIZE = (640, 480)
GESTURE_PROCESS_SIZE = (320, 240)  # MediaPipe runs on a downscaled frame (CPU budget)
# 1, not 2 (2026-07-31): skipping every other frame halved the landmark rate to
# ~10-15 Hz, which put only 3-4 samples inside a 0.30 s swipe window -- barely
# enough to measure a velocity, and the single biggest reason swipes felt slow
# to respond. MediaPipe on a 320x240 frame is cheap enough to run every frame.
GESTURE_PROCESS_EVERY_N_FRAMES = 1
GESTURE_MIN_DETECTION_CONFIDENCE = 0.60
GESTURE_MIN_PRESENCE_CONFIDENCE = 0.60
GESTURE_MIN_TRACKING_CONFIDENCE = 0.50

GESTURE_HOLD_TIME_LOCK = 0.60      # fist / open palm hold-to-fire
GESTURE_HOLD_TIME_POINT = 0.50
GESTURE_HOLD_TIME_PEACE = 0.50
GESTURE_HOLD_TIME_THUMBS_UP = 0.55
GESTURE_ENTRY_GRACE = 0.55         # no gestures fire this long after a hand first appears
# 2026-07-31 (2nd pass): swipe felt sluggish because a fired swipe imposed
# LOCKOUT + SETTLE = 1.05 s of total dead time before the next one could be
# seen, on top of a 0.55 s cooldown -- so back-to-back page changes were
# impossible. Halved; the travel+velocity minimums are what reject noise, the
# long dead time was doing little except making it feel unresponsive.
GESTURE_SWIPE_LOCKOUT = 0.22       # history frozen this long after a swipe fires
GESTURE_SWIPE_SETTLE = 0.13        # additional dead time before swipe re-evaluated
GESTURE_COOLDOWN_SWIPE = 0.30
GESTURE_COOLDOWN_SCROLL = 0.18
GESTURE_COOLDOWN_LOCK = 1.20
GESTURE_SWIPE_MIN_VELOCITY = 0.55   # normalized screen-widths/sec
GESTURE_HISTORY_SECONDS = 1.0

# --- 2026-07-31 gesture rework -------------------------------------------
# Swipe velocity was measured over the full GESTURE_HISTORY_SECONDS (1.0 s)
# window. A real swipe takes ~0.2-0.3 s, so averaging it over a second of
# mostly-stationary history divided the true speed by 3-5x and it never
# cleared GESTURE_SWIPE_MIN_VELOCITY -- reported live: "when i move my hand
# sideways, the page is not moving to next page". Swipes are now measured
# over their own short window.
GESTURE_SWIPE_WINDOW = 0.30         # seconds of history a swipe is measured over
GESTURE_SWIPE_MIN_TRAVEL = 0.11     # and it must cover this much frame width

# One-hand vertical scroll (was two-hand only, which is not what a user
# reaches for). Same short-window treatment as swipe.
# 2nd pass: the first values (0.35 / 0.10) never fired in practice -- a
# comfortable vertical hand move is markedly slower than a horizontal flick,
# because the arm pivots at the elbow rather than sweeping. Loosened, and
# scroll no longer waits out the swipe lockout (it has its own cooldown).
GESTURE_SCROLL_WINDOW = 0.30
GESTURE_SCROLL_MIN_VELOCITY = 0.20  # normalized frame-heights/sec
GESTURE_SCROLL_MIN_TRAVEL = 0.055
GESTURE_SCROLL_STEP_PX = 260
GESTURE_COOLDOWN_SCROLL_ONE_HAND = 0.16

# Selection = POINT with one hand, FIST with the other (2026-07-31, 2nd pass).
# Replaces "push the index finger forward": MediaPipe's z for a single
# fingertip is noisy and a push is hard to separate from the hand drifting
# toward the camera, so clicks were unreliable and fired unintentionally. A
# fist on the opposite hand is unambiguous, can't be produced by accident
# while pointing, and leaves the pointing hand perfectly still during the
# click -- which is what makes a hand-driven cursor usable at all.
# A hand missing for fewer than this many seconds keeps its track (and its
# motion history). MediaPipe drops a hand for a frame or two constantly;
# rebuilding the track reset first_seen, which re-armed the entry grace and
# swallowed whatever gesture was mid-flight.
GESTURE_TRACK_KEEPALIVE = 0.45

# Showing both hands enters two-hand mode (roles split, two operations at
# once). Held this long before the switch is announced -- MediaPipe flickers a
# second hand in and out at the edge of frame, and switching modes on every
# flicker would strobe the UI and reassign roles mid-gesture.
GESTURE_MODE_SWITCH_HOLD = 0.30

# How long one hand keeps exclusive ownership of an operation after last
# performing it (see _OperationArbiter). Either hand may do any operation;
# this only stops BOTH hands firing the SAME one -- two hands sweeping
# together must change the page once, not twice. Long enough to cover the
# gap between frames of a single continuous gesture, short enough that
# handing an operation to the other hand is just a brief pause.
GESTURE_CLAIM_TTL = 0.55

# --- resource hygiene (2026-07-31) ---------------------------------------
# A browser EventSource (and an MJPEG <img>) reconnects on its own whenever
# the connection drops, and the SSE generator is synchronous, so the server
# only learns a client is gone when it next tries to write. Page reloads and
# gesture toggles therefore stacked up server-side listeners that nothing was
# reading, and every broadcast paid for all of them ~30x/sec -- the app got
# progressively less responsive the longer it ran and the more was done in
# it. Oldest listeners are evicted past this cap; the newest connection is
# always the live window.
GESTURE_MAX_LISTENERS = 4
# Release the camera if nothing has been listening for this long. Backstop for
# the app being closed or killed without a clean /api/gesture/stop.
GESTURE_IDLE_SHUTDOWN = 8.0

# How many DISCRETE events (swipe, select, lock...) a client may have pending.
# Deliberately small. Continuous hand positions are NOT queued at all -- the
# newest overwrites the pending one (see _Listener) -- because replaying a
# backlog of stale coordinates makes the cursor trace where the hand WAS and
# makes every action appear seconds after it was performed.
GESTURE_EVENT_BUFFER = 12
# Async stream poll interval. 20 ms is well under the ~50 ms gap between hand
# position samples, so it adds no perceptible latency, and costs nothing --
# these are coroutines, not threads.
GESTURE_STREAM_POLL = 0.02

# Return-stroke suppression. After a swipe fires, the hand must come to REST
# before another swipe arms -- otherwise bringing your arm back to where it
# started is itself a fast movement the other way and pages you straight back.
# A settle test beats a long fixed dead time: a deliberate repeat swipe
# (move, brief pause, move) fires immediately, while one continuous
# back-and-forth sweep produces exactly one page change.
GESTURE_SETTLE_WINDOW = 0.12        # seconds of motion examined for "at rest"
GESTURE_SETTLE_MAX_SPEED = 0.28     # frame-widths/sec that still counts as rest

GESTURE_SELECT_FIST_HOLD = 0.18     # opposite-hand fist held this long = click
GESTURE_COOLDOWN_SELECT = 0.60      # and the fist must open before the next one

# Pinch-to-zoom is now per-hand rather than per-direction (2nd pass): pinching
# with the LEFT hand zooms IN, the RIGHT hand zooms OUT. Pinch-open vs
# pinch-close was confusing because releasing a pinch fired the opposite zoom,
# so every deliberate zoom-in was immediately undone on release.
GESTURE_ZOOM_LEFT_HAND = "in"
GESTURE_ZOOM_RIGHT_HAND = "out"
# MediaPipe assigns handedness assuming a MIRRORED (selfie) image. ARIA feeds
# the raw, unmirrored frame, so the reported label is the opposite of the
# user's actual hand and has to be flipped. Set False if zoom comes out
# backwards on a given machine/camera.
GESTURE_HANDEDNESS_NEEDS_FLIP = True

# Cursor mode is a STATE, not a toggle: it is on exactly while the hand is
# held in the point shape (index up, middle/ring/pinky curled). Held this
# long before the cursor appears, so a hand passing through the shape on its
# way to something else doesn't flash a cursor on screen.
GESTURE_POINT_ACTIVATE_HOLD = 0.18
# ...and this long after the shape is dropped before it disappears, so brief
# landmark noise mid-point doesn't strobe the cursor off and on.
GESTURE_POINT_RELEASE_GRACE = 0.45

# Continuous hand-position broadcast rate for the on-screen cursor + parallax
# (2026-07-30). Camera runs at ~20-30fps; broadcasting every frame would
# flood the SSE channel and starve the discrete gesture events (swipe/lock/
# etc share the same queue). 20Hz is smooth enough for cursor motion (a
# human can't perceive sub-50ms latency as "laggy" for this kind of pointer)
# while cutting event volume by roughly 2-3x versus raw camera framerate.
GESTURE_MOVE_HZ = 20

# Pinch-zoom thresholds, as a RATIO of thumb-index gap to palm length (see
# gesture_detector._pinch_distance) -- NOT raw image distance. The old
# absolute thresholds (0.05/0.15) scaled with camera distance, so a hand
# merely resting in frame read as "pinching" and emitted pinch_close every
# frame. Two separate values give hysteresis: once closed, the hand must
# open past the wider threshold before another event can fire, so a hand
# sitting near the boundary can't oscillate.
GESTURE_PINCH_CLOSE_RATIO = 0.45   # gap < 45% of palm length = deliberate pinch
GESTURE_PINCH_OPEN_RATIO = 0.75    # must exceed this to count as re-opened
GESTURE_COOLDOWN_PINCH = 0.35      # min seconds between zoom steps

# ---------------------------------------------------------------------------
# LLM assistant
# ---------------------------------------------------------------------------
OLLAMA_MODEL = "llama3.2:1b"

# ---------------------------------------------------------------------------
# API server
# ---------------------------------------------------------------------------
API_HOST = "127.0.0.1"
API_PORT = 8000
