"""Re-runs change detection with the corrected river buffer (confirmed
footprint only) and the new Forest confidence split. See
change_detection.forest_confidence_mask and _river_buffer_violation_ha."""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


if __name__ == "__main__":
    import config
    from src.change_detection import run_change_detection

    rows = run_change_detection(progress_cb=log)
    final = [r for r in rows if r["year"] == config.YEAR_END]
    if final:
        r = final[0]
        print("\n" + "=" * 62)
        print(f"FINAL {config.YEAR_END} vs {config.YEAR_START}")
        print("=" * 62)
        for k in ("river_ha", "river_ha_validated", "river_ha_unconfirmed",
                  "forest_ha", "forest_ha_validated", "forest_ha_unconfirmed",
                  "wetland_ha", "river_buffer_violation_ha",
                  "encroachment_ha", "encroachment_ha_validated",
                  "encroachment_ha_unconfirmed", "agri_ha", "land_conversion_ha"):
            print(f"  {k:<32} {r.get(k)}")
