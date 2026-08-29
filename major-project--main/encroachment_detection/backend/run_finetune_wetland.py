import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import train

if __name__ == "__main__":
    t0 = time.time()

    def cb(msg):
        print(f"[{time.time() - t0:.0f}s] {msg}", flush=True)

    result = train.train(
        years=None,
        progress_cb=cb,
        resume=False,
        finetune_from_best=True,
        finetune_epochs=6,
        class_weight_caps={4: 7.0},
    )
    print(f"FINETUNE_DONE best_miou={result['best_miou']:.4f}", flush=True)
