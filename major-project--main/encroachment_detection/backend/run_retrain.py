import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import train

if __name__ == "__main__":
    t0 = time.time()

    def cb(msg):
        print(f"[{time.time() - t0:.0f}s] {msg}", flush=True)

    train.train(years=None, progress_cb=cb, resume=False)
    print("TRAIN_DONE", flush=True)
