"""Measures what the adjustment amplifier ACTUALLY changes, on real years,
without overwriting any cached prediction. Compares model-only output against
model+amplifier output pixel-for-pixel."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from src.amplifier import suppression_masks  # noqa: E402
from src.govt_wetland import load_wetland_mask  # noqa: E402
from src.predict import _load_model, predict_stack  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402
from src.spectral import ndvi  # noqa: E402

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(device)
    names = config.CLASS_NAMES

    for year in (config.YEAR_START, config.YEAR_END):
        stack, _ = load_year_stack(year)
        shape = (stack.shape[1], stack.shape[2])
        wet = load_wetland_mask(shape)

        before = predict_stack(stack, model, device, suppress_classes=[4])
        before[wet] = 4

        supp = suppression_masks(shape, ndvi=ndvi(stack[2], stack[0]))
        after = predict_stack(stack, model, device, suppress_classes=[4], suppress_masks=supp)
        after[wet] = 4

        changed = before != after
        print(f"\n{'='*66}\n{year}: {float(changed.mean())*100:.2f}% of pixels changed "
              f"({float(changed.sum())*config.PIXEL_HA:.2f} ha)\n{'='*66}")
        print(f"{'class':<16} {'before ha':>12} {'after ha':>12} {'delta':>12}")
        for c in sorted(names):
            b = float((before == c).sum()) * config.PIXEL_HA
            a = float((after == c).sum()) * config.PIXEL_HA
            print(f"{names[c]:<16} {b:>12.2f} {a:>12.2f} {a-b:>+12.2f}")

        # where did suppressed pixels actually go?
        for c in (1, 2, config.URBAN_CLASS):
            lost = (before == c) & (after != c)
            n = int(lost.sum())
            if n:
                dest = np.bincount(after[lost], minlength=len(names) + 1)
                top = ", ".join(f"{names.get(i,'?')} {round(v*config.PIXEL_HA,1)}ha"
                                for i, v in enumerate(dest) if v > 0)
                print(f"  {names[c]} lost {round(n*config.PIXEL_HA,2)} ha -> {top}")
        del stack, before, after
