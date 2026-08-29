import os

# Must be set before numpy/scipy/sklearn are imported anywhere in this
# process (and, since this is the __main__ module for a Windows spawn-based
# ProcessPoolExecutor, before each worker's fresh interpreter imports them
# too -- this line runs in every worker since it's outside the __main__
# guard below). Without this, each of the ~20 worker processes would also
# try to grab multiple MKL/OpenBLAS threads for its own numpy/sklearn calls,
# oversubscribing the CPU well past its actual core count and working
# against the whole point of raising max_workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path


def cb(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from src import classification
    from src import explainability

    classification.train_classifier(years=None, progress_cb=cb)
    print("CLASSIFIER TRAINING DONE", flush=True)

    explainability.generate_shap_summary(progress_cb=cb)
    print("SHAP SUMMARY DONE", flush=True)
