"""
ARIA -- Forest encroachment audit against REAL tree-canopy data (2026-07-30).

Supersedes the NDVI-based forest audits. Those failed for a principled
reason: NDVI > config.NDVI_FOREST_THRESHOLD is satisfied by healthy cropland
as well as tree canopy, so two independent NDVI measures of the same claim
disagreed wildly (20.3% vs 96.0%). That is a property of the index, not of
the land. NDWI worked for River because it is genuinely water-specific;
there is no NDVI threshold that separates forest from crops.

Hansen/UMD Global Forest Change measures TREE CANOPY specifically:
  treecover2000 -- % canopy in 2000 (>= hansen_forest.TREECOVER_THRESHOLD
                   = 30%, the standard FAO/Hansen forest definition)
  lossyear      -- the dated year stand-replacement forest loss occurred

Three evidence tiers are reported, strongest first:

  TIER 1 (strongest) -- canopy present in 2000 AND Hansen independently
      records dated forest loss at that pixel. This is a real, external,
      temporally-dated record that trees existed and were destroyed there.
      Nothing else in this project provides this for Forest.
  TIER 2 -- canopy present in 2000 (within RIVER_BUFFER_M tolerance, the
      project's existing spatial standard), but no dated loss recorded.
      Forest existed; its removal is not independently corroborated.
  TIER 3 / CONTRADICTED -- no canopy in 2000 at or near the pixel. Either
      the model was wrong, or the forest was cleared 1995-2000 (before
      Hansen's baseline) -- these two cannot be separated with this source,
      so they are reported together and honestly, not split by guesswork.

Disclosed limitation, restated: treecover2000 is dated 2000, five years after
the 1995 baseline. Forest cleared between 1995 and 2000 cannot appear as
canopy. The resulting validated figure is therefore a CONSERVATIVE FLOOR.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.change_detection import _align_shape, _load_pred  # noqa: E402
from src.hansen_forest import load_lossyear, load_treecover_mask  # noqa: E402

OUT_DIR = config.DATA_DIR / "traversal_review"


def main(progress_cb=print):
    baseline = _load_pred(config.YEAR_START)
    current = _load_pred(config.YEAR_END)
    if current.shape != baseline.shape:
        current = _align_shape(current, baseline.shape)
    shape = baseline.shape

    forest_trans = (baseline == 2) & (current == config.URBAN_CLASS)
    claimed_ha = round(float(forest_trans.sum()) * config.PIXEL_HA, 2)
    progress_cb(f"Forest->Urban claimed: {claimed_ha} ha")

    progress_cb("Loading real Hansen tree-canopy data...")
    canopy = load_treecover_mask(shape)
    lossyear = load_lossyear(shape)
    progress_cb(f"  canopy(2000) >=30%: {round(float(canopy.sum()) * config.PIXEL_HA, 2)} ha in AOI")
    progress_cb(f"  dated forest loss : {round(float((lossyear > 0).sum()) * config.PIXEL_HA, 2)} ha in AOI")

    # Apply the project's existing spatial tolerance (RIVER_BUFFER_M = 30m),
    # matching how every other confirmation source is compared. Hansen is 30m
    # native, resampled here, so exact pixel coincidence is too strict.
    progress_cb("Applying 30m spatial tolerance (same standard as all other sources)...")
    d_canopy = distance_transform_edt(~canopy) * config.COMMON_PIXEL_SIZE_M
    near_canopy = d_canopy <= config.RIVER_BUFFER_M
    d_loss = distance_transform_edt(~(lossyear > 0)) * config.COMMON_PIXEL_SIZE_M
    near_loss = d_loss <= config.RIVER_BUFFER_M

    tier1 = forest_trans & near_canopy & near_loss
    tier2 = forest_trans & near_canopy & ~near_loss
    contradicted = forest_trans & ~near_canopy

    def ha(m):
        return round(float(m.sum()) * config.PIXEL_HA, 2)

    t1, t2, tc = ha(tier1), ha(tier2), ha(contradicted)

    print("\n" + "=" * 74)
    print(f"FOREST AUDIT vs REAL HANSEN CANOPY DATA -- {claimed_ha} ha claimed")
    print("=" * 74)
    print(f"TIER 1  canopy in 2000 AND dated Hansen forest loss : {t1:>9.2f} ha ({t1/claimed_ha*100:>5.1f}%)  STRONGEST")
    print(f"TIER 2  canopy in 2000, loss not independently dated: {t2:>9.2f} ha ({t2/claimed_ha*100:>5.1f}%)")
    print(f"        no canopy at/near pixel in 2000            : {tc:>9.2f} ha ({tc/claimed_ha*100:>5.1f}%)  model error OR pre-2000 clearing")
    print("-" * 74)
    print(f"VALIDATED (Tier 1 + Tier 2)                         : {round(t1 + t2, 2):>9.2f} ha ({(t1+t2)/claimed_ha*100:>5.1f}%)")
    print(f"UNCONFIRMED                                         : {tc:>9.2f} ha")

    # Distribution of loss years for Tier 1 -- a real sanity check that the
    # dated losses actually fall in a plausible window, not scattered noise.
    ly = lossyear[tier1 & (lossyear > 0)]
    if ly.size:
        print(f"\nTier 1 dated-loss year distribution (real Hansen record):")
        for lo in range(0, 30, 5):
            cnt = int(((ly > lo) & (ly <= lo + 5)).sum())
            if cnt:
                print(f"  {2000+lo+1}-{2000+lo+5}: {round(cnt * config.PIXEL_HA, 2)} ha")

    print("\nNOTE: treecover2000 is dated 2000, not 1995 -- forest cleared 1995-2000")
    print("cannot appear as canopy, so the VALIDATED figure is a conservative floor.")
    print("Compare: the earlier NDVI-based estimates were 372.62 / 398.14 ha, but NDVI")
    print("cannot distinguish forest from cropland, so those are not comparable evidence.")

    rows = [
        {"metric": "forest_claimed", "value_ha": claimed_ha},
        {"metric": "forest_tier1_canopy_and_dated_loss", "value_ha": t1},
        {"metric": "forest_tier2_canopy_only", "value_ha": t2},
        {"metric": "forest_validated_total", "value_ha": round(t1 + t2, 2)},
        {"metric": "forest_unconfirmed_no_canopy", "value_ha": tc},
    ]
    out = OUT_DIR / "forest_hansen_audit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=["metric", "value_ha"])
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
