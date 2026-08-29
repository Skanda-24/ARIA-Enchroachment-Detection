"""
Two investigations (2026-07-30):

A) WETLAND BUFFER VIOLATIONS -- a route to real, defensible wetland
   encroachment that sidesteps the "no dated source" problem entirely.

   Wetland *loss* is unmeasurable here: every available wetland dataset is
   current-day, so it only ever contains wetlands that SURVIVED, and a
   surviving wetland is by definition not destroyed. But construction inside
   a surviving wetland's legally-protected buffer is illegal in its own
   right, and needs no historical data at all:
       - government says where the wetland is (current, authoritative)
       - satellite shows new construction N metres from its edge
       - the NGT mandates a no-build buffer around wetlands
   This is the identical logic already used for river buffer violations
   (235.99 ha of the validated total), just applied to wetlands.

   Reported at 30 m (this project's existing standard, matching Karnataka's
   river rule) and at 75 m (the stricter NGT wetland standard), so the
   figure can be defended at either threshold. Only counts construction
   that is NEW since 1995 -- pre-existing built-up land is not encroachment.

B) THE 229.09 ha REMAINING UNCONFIRMED RIVER -- same 32-year NDWI
   trajectory test that resolved the original 923 ha. That earlier
   investigation ran on PRE-amplifier predictions; the amplifier has since
   removed ~700 ha of phantom river from the claim outright, so this
   remaining 229.09 ha is a different, smaller set that has not yet been
   put through the test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from src.change_detection import (_align_shape, _load_pred,  # noqa: E402
                                   river_confidence_mask)
from src.govt_wetland import load_wetland_mask  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndwi  # noqa: E402

EARLY = list(range(1995, 2005))


def main():
    base = _load_pred(config.YEAR_START)
    cur = _load_pred(config.YEAR_END)
    if cur.shape != base.shape:
        cur = _align_shape(cur, base.shape)
    shape = base.shape
    now_urban = cur == config.URBAN_CLASS
    was_not_urban = base != config.URBAN_CLASS

    # ================= A. WETLAND BUFFER VIOLATIONS =================
    print("=" * 74)
    print("A. WETLAND BUFFER VIOLATIONS (new construction near govt wetlands)")
    print("=" * 74)
    wet = load_wetland_mask(shape)
    if wet.shape != shape:
        wet = _align_shape(wet.astype("uint8"), shape).astype(bool)
    print(f"  government-mapped wetland extent: {round(float(wet.sum())*config.PIXEL_HA,2)} ha")

    dist = distance_transform_edt(~wet) * config.COMMON_PIXEL_SIZE_M
    for metres in (30, 75):
        in_buf = (dist > 0) & (dist <= metres)   # exclude the wetland itself
        violation = in_buf & now_urban & was_not_urban
        total_buf = round(float(in_buf.sum()) * config.PIXEL_HA, 2)
        v = round(float(violation.sum()) * config.PIXEL_HA, 2)
        print(f"\n  at {metres} m buffer:")
        print(f"    buffer zone area              : {total_buf} ha")
        print(f"    NEW construction inside it    : {v} ha   <-- defensible encroachment")
        print(f"    share of buffer built over    : {v/max(1e-9,total_buf)*100:.1f}%")

    # ================= B. THE REMAINING 229 ha RIVER =================
    print("\n" + "=" * 74)
    print("B. THE 229.09 ha STILL-UNCONFIRMED RIVER — 32-year NDWI trajectory")
    print("=" * 74)
    rc = river_confidence_mask(config.YEAR_START, shape)
    if rc.shape != shape:
        rc = _align_shape(rc.astype("uint8"), shape).astype(bool)
    unconf = (base == 1) & now_urban & ~rc
    ys, xs = np.where(unconf)
    n = len(ys)
    print(f"  pixels to test: {round(n*config.PIXEL_HA,2)} ha ({n} px)")

    ever_wet = np.zeros(n, dtype=bool)
    per_year = {}
    for yr in config.ALL_YEARS:
        try:
            st, _ = load_year_stack(yr)
            nd = ndwi(st[1], st[2])
            if nd.shape != shape:
                nd = _align_shape(nd, shape)
            w = np.nan_to_num(nd[ys, xs], nan=-1.0) > config.NDWI_WATER_THRESHOLD
            per_year[yr] = float(w.mean()) * 100
            if yr in EARLY:
                ever_wet |= w
            del st, nd
        except Exception as e:  # noqa: BLE001
            print(f"    {yr}: unavailable ({e})")

    ha = lambda m: round(float(m.sum()) * config.PIXEL_HA, 2)  # noqa: E731
    print(f"\n  EVER water in 1995-2004 : {ha(ever_wet)} ha ({ever_wet.mean()*100:.2f}%)")
    print(f"  NEVER water in 32 yrs   : {ha(~ever_wet)} ha ({(~ever_wet).mean()*100:.2f}%)")
    early = np.mean([per_year.get(y, 0) for y in EARLY])
    late = np.mean([per_year.get(y, 0) for y in range(2022, 2027)])
    print(f"\n  mean water fraction, 1995-2004 : {early:.3f}%")
    print(f"  mean water fraction, 2022-2026 : {late:.3f}%")
    print("  (encroachment would look like wet EARLY, dry LATE — if early <= late,")
    print("   the data argues against these ever having been water)")


if __name__ == "__main__":
    main()
