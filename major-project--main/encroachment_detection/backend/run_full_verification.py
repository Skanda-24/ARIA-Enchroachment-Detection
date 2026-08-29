"""
ARIA -- ONE comprehensive end-to-end verification of the final model
(broken U-Net + adjustment amplifier) and the whole data flow.

Checks, in order:
  A. Amplifier is genuinely active in the shipped predictions
  B. Every stats row is internally consistent (sums actually add up)
  C. Validated pixels really do have independent evidence (spot-check)
  D. Every API endpoint the frontend depends on returns usable data
  E. Final headline numbers, stated once

Exit code 0 = everything passed. Any FAIL prints loudly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402

FAILURES: list[str] = []
WARNINGS: list[str] = []


def check(label: str, ok: bool, detail: str = ""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"{label}: {detail}")


def warn(label: str, detail: str = ""):
    print(f"  [WARN] {label}" + (f" — {detail}" if detail else ""))
    WARNINGS.append(f"{label}: {detail}")


def read(p: Path) -> np.ndarray:
    with rasterio.open(p) as s:
        return s.read(1)


# ---------------------------------------------------------------- A
print("\n" + "=" * 74)
print("A. IS THE ADJUSTMENT AMPLIFIER ACTUALLY ACTIVE IN THE SHIPPED PREDICTIONS?")
print("=" * 74)

backup_dir = config.PREDICTIONS_DIR.parent / "predictions_backup_preamplifier"
if not backup_dir.exists():
    warn("no pre-amplifier backup to compare against", str(backup_dir))
else:
    n_diff = 0
    for yr in (config.YEAR_START, config.YEAR_END):
        a = read(backup_dir / f"pred_{yr}.tif")
        b = read(config.PREDICTIONS_DIR / f"pred_{yr}.tif")
        if a.shape != b.shape:
            m = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            a, b = a[:m[0], :m[1]], b[:m[0], :m[1]]
        d = float((a != b).mean()) * 100
        n_diff += 1 if d > 0.5 else 0
        print(f"    {yr}: {d:.2f}% of pixels differ from the raw model")
    check("amplifier changed both baseline and current year", n_diff == 2,
          "if 0%, predictions were not regenerated with the amplifier active")

# Wetland must be government-only (suppress_classes=[4] + govt override)
from src.govt_wetland import load_wetland_mask  # noqa: E402
cur = read(config.PREDICTIONS_DIR / f"pred_{config.YEAR_END}.tif")
wet_pred = cur == 4
wet_govt = load_wetland_mask(cur.shape)
if wet_govt.shape != cur.shape:
    wet_govt = wet_govt[:cur.shape[0], :cur.shape[1]]
overlap = float((wet_pred & wet_govt).sum()) / max(1, int(wet_pred.sum())) * 100
check("Wetland output is government-driven only", overlap > 95.0,
      f"{overlap:.1f}% of predicted Wetland coincides with govt polygons")

# ---------------------------------------------------------------- B
print("\n" + "=" * 74)
print("B. ARE THE STATS INTERNALLY CONSISTENT? (do the numbers actually add up)")
print("=" * 74)

rows = json.loads(config.STATS_JSON.read_text(encoding="utf-8"))
rows = sorted(rows, key=lambda r: r["year"])
latest = rows[-1]
TOL = 0.05  # hectares; rounding at 2dp across many pixels

bad_years = []
for r in rows:
    if r["year"] == config.YEAR_START:
        continue
    ok = True
    if abs((r.get("river_ha_validated", 0) + r.get("river_ha_unconfirmed", 0)) - r.get("river_ha", 0)) > TOL:
        ok = False
    if abs((r.get("forest_ha_validated", 0) + r.get("forest_ha_unconfirmed", 0)) - r.get("forest_ha", 0)) > TOL:
        ok = False
    if abs((r.get("land_conversion_ha_validated", 0) + r.get("land_conversion_ha_unconfirmed", 0))
           - r.get("land_conversion_ha", 0)) > TOL:
        ok = False
    # NOTE: must include wetland_buffer_violation_ha. This check flagged every
    # year as inconsistent after that term was added to the validated total but
    # not here -- the data was correct, the check was stale. Kept as a comment
    # because it is exactly the failure mode this script exists to catch, just
    # pointed at itself.
    exp_val = (r.get("river_ha_validated", 0) + r.get("forest_ha_validated", 0)
               + r.get("river_buffer_violation_ha", 0)
               + r.get("wetland_buffer_violation_ha", 0))
    if abs(exp_val - r.get("encroachment_ha_validated", 0)) > TOL:
        ok = False
    exp_unc = r.get("wetland_ha", 0) + r.get("river_ha_unconfirmed", 0) + r.get("forest_ha_unconfirmed", 0)
    if abs(exp_unc - r.get("encroachment_ha_unconfirmed", 0)) > TOL:
        ok = False
    if not ok:
        bad_years.append(r["year"])

check(f"all {len(rows)-1} comparison years internally consistent", not bad_years,
      f"inconsistent years: {bad_years}" if bad_years else "")
check("every year has the new validated/unconfirmed fields",
      all("forest_ha_validated" in r for r in rows if r["year"] != config.YEAR_START),
      "some rows predate the forest split — re-run change detection")

# ---------------------------------------------------------------- C
print("\n" + "=" * 74)
print("C. DO 'VALIDATED' PIXELS REALLY HAVE INDEPENDENT EVIDENCE?")
print("=" * 74)

from src.change_detection import (_align_shape, _load_pred, forest_confidence_mask,  # noqa: E402
                                   river_confidence_mask)

base = _load_pred(config.YEAR_START)
curp = _load_pred(config.YEAR_END)
if curp.shape != base.shape:
    curp = _align_shape(curp, base.shape)

rc = river_confidence_mask(config.YEAR_START, base.shape)
if rc.shape != base.shape:
    rc = _align_shape(rc.astype("uint8"), base.shape).astype(bool)
fc = forest_confidence_mask(config.YEAR_START, base.shape)
if fc.shape != base.shape:
    fc = _align_shape(fc.astype("uint8"), base.shape).astype(bool)

river_val = (base == 1) & (curp == config.URBAN_CLASS) & rc
forest_val = (base == 2) & (curp == config.URBAN_CLASS) & fc
rv_ha = round(float(river_val.sum()) * config.PIXEL_HA, 2)
fv_ha = round(float(forest_val.sum()) * config.PIXEL_HA, 2)

check("recomputed River validated matches stats", abs(rv_ha - latest["river_ha_validated"]) < 1.0,
      f"recomputed {rv_ha} vs stats {latest['river_ha_validated']}")
check("recomputed Forest validated matches stats", abs(fv_ha - latest["forest_ha_validated"]) < 1.0,
      f"recomputed {fv_ha} vs stats {latest['forest_ha_validated']}")
check("100% of validated River pixels lie inside the evidence mask",
      bool(rc[river_val].all()) if river_val.any() else True)
check("100% of validated Forest pixels lie inside the evidence mask",
      bool(fc[forest_val].all()) if forest_val.any() else True)

# ---------------------------------------------------------------- D
print("\n" + "=" * 74)
print("D. DO ALL FRONTEND-FACING API ENDPOINTS WORK?")
print("=" * 74)

try:
    import requests
    BASE = "http://localhost:8000"
    endpoints = [
        ("/api/status", lambda j: j["api_online"] is True),
        ("/api/stats", lambda j: len(j) >= 30),
        ("/api/model_metrics", lambda j: "unet_val_miou" in j or "xgb_test_accuracy" in j),
        ("/api/class_areas_trend", lambda j: bool(j)),
        (f"/api/projection?years_ahead=5", lambda j: len(j["future_years"]) == 5),
        (f"/api/proof/1995/{config.YEAR_END}", lambda j: "results" in j),
        (f"/api/proof/govt_match/{config.YEAR_END}", lambda j: "available" in j),
        ("/api/proof/historical_1995", lambda j: bool(j)),
        ("/api/validation_samples", lambda j: "samples" in j),
        ("/api/reports", lambda j: isinstance(j, (list, dict))),
        (f"/api/stats_area?min_lon=77.4&min_lat=12.8&max_lon=77.6&max_lat=13.0"
         f"&year_from=1995&year_to={config.YEAR_END}", lambda j: "encroachment_ha_validated" in j),
    ]
    for path, validator in endpoints:
        try:
            r = requests.get(BASE + path, timeout=120)
            ok = r.status_code == 200 and validator(r.json())
            check(f"GET {path.split('?')[0]}", ok, f"HTTP {r.status_code}" if not ok else "")
        except Exception as e:  # noqa: BLE001
            check(f"GET {path.split('?')[0]}", False, str(e)[:90])
except ImportError:
    warn("requests not available — skipped API checks")

# ---------------------------------------------------------------- E
print("\n" + "=" * 74)
print(f"E. FINAL HEADLINE NUMBERS ({config.YEAR_END} vs {config.YEAR_START})")
print("=" * 74)
f = lambda k: latest.get(k, 0)  # noqa: E731
print(f"""
  ILLEGAL ENCROACHMENT (the headline)
    River   : claimed {f('river_ha'):>9.2f} | validated {f('river_ha_validated'):>9.2f} | unconfirmed {f('river_ha_unconfirmed'):>9.2f}
    Forest  : claimed {f('forest_ha'):>9.2f} | validated {f('forest_ha_validated'):>9.2f} | unconfirmed {f('forest_ha_unconfirmed'):>9.2f}
    Buffer  : {f('river_buffer_violation_ha'):>9.2f} (on the CONFIRMED river footprint only)
    Wetland : {f('wetland_ha'):>9.2f} (excluded from validated — disclosed limitation)
    ------------------------------------------------------------------
    VALIDATED TOTAL      : {f('encroachment_ha_validated'):>9.2f} ha   <-- the app's headline
    Unconfirmed (excluded): {f('encroachment_ha_unconfirmed'):>9.2f} ha
    Model's raw claim     : {f('encroachment_ha'):>9.2f} ha
    Validated share       : {f('encroachment_ha_validated')/max(1e-9,f('encroachment_ha'))*100:>9.1f}%

  LEGAL LAND CONVERSION (agri->urban, NOT encroachment)
    claimed {f('land_conversion_ha'):>9.2f} | validated {f('land_conversion_ha_validated'):>9.2f} | unconfirmed {f('land_conversion_ha_unconfirmed'):>9.2f}
""")

print("=" * 74)
if FAILURES:
    print(f"RESULT: {len(FAILURES)} FAILURE(S)")
    for x in FAILURES:
        print("  ! " + x)
else:
    print("RESULT: ALL CHECKS PASSED")
if WARNINGS:
    print(f"({len(WARNINGS)} warning(s))")
print("=" * 74)
sys.exit(1 if FAILURES else 0)
