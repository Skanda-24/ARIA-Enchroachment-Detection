import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import predict, change_detection

if __name__ == "__main__":
    t0 = time.time()

    def cb(msg):
        print(f"[{time.time() - t0:.0f}s] {msg}", flush=True)

    cb("Running inference on all 32 years with the new Wetland-fixed model (force=True)...")
    predict.predict_all(years=None, progress_cb=cb, force=True)

    cb("Running change detection...")
    change_detection.run_change_detection(years=None, progress_cb=cb)

    print("VERIFY_DONE", flush=True)
