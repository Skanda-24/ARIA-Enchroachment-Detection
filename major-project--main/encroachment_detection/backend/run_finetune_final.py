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
        finetune_epochs=8,
        # Wetland's CE weight cap reset to neutral (no special override) --
        # the Tversky loss override, oversampling, and dense patches are the
        # new, properly-targeted mechanisms; stacking the old blunt CE cap
        # on top risks an unpredictable compounding over/under-correction,
        # the same failure pattern already seen with the CE cap alone.
        class_weight_caps={},
    )
    print(f"FINAL_FINETUNE_DONE best_miou={result['best_miou']:.4f}", flush=True)
