"""Re-runs inference for all 32 years with the adjustment amplifier active.
Backup of the pre-amplifier predictions is in
data/outputs/predictions_backup_preamplifier/."""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def log(m):
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


if __name__ == "__main__":
    from src.predict import predict_all
    # force=True is essential: predict_all has an exists()-based skip cache and
    # would otherwise silently keep every pre-amplifier prediction.
    out = predict_all(progress_cb=log, force=True)
    log(f"Done — {len(out)} predictions written with amplifier active.")
