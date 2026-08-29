"""
Tests whether Wetland can use the River/Forest CONFIRMATION-FILTER pattern
instead of the current whole-class replacement (2026-07-30).

CURRENT (replacement): predict_stack suppresses class 4 everywhere, then the
government mask is pasted over the result. Fixes the ~200x over-prediction but
stamps an identical current-day footprint on every year, so the layer is static
and wetland change is unmeasurable.

PROPOSED (spatial filter, same as River/Forest): suppress Wetland ONLY where
government data does not support it. Near real government wetlands the model's
Wetland logit competes normally, so the model still decides WHEN a pixel stops
being wetland -> change becomes measurable. Over-predictions elsewhere are
still killed, so other classes aren't corrupted.

This only works if the model actually has Wetland signal near real wetlands.
Its Wetland location accuracy was previously measured at ~0.3% govt match, so
that is genuinely in doubt -- hence testing before committing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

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
    results = {}

    for year in (config.YEAR_START, config.YEAR_END):
        stack, _ = load_year_stack(year)
        shape = (stack.shape[1], stack.shape[2])
        wet_govt = load_wetland_mask(shape)
        d = distance_transform_edt(~wet_govt) * config.COMMON_PIXEL_SIZE_M
        near_wet = d <= config.RIVER_BUFFER_M

        supp = suppression_masks(shape, ndvi=ndvi(stack[2], stack[0]))
        # PROPOSED: Wetland allowed ONLY near real government wetland.
        supp_new = dict(supp)
        supp_new[4] = ~near_wet

        pred = predict_stack(stack, model, device, suppress_classes=None,
                             suppress_masks=supp_new)
        wet_px = int((pred == 4).sum())
        results[year] = pred
        print(f"\n{year}:")
        print(f"  model Wetland surviving the govt filter: {round(wet_px*config.PIXEL_HA,2)} ha")
        print(f"  govt wetland extent                    : {round(float(wet_govt.sum())*config.PIXEL_HA,2)} ha")
        print(f"  recall of govt wetland by the model    : "
              f"{float((pred==4)[wet_govt].mean())*100:.1f}%")
        del stack

    b, c = results[config.YEAR_START], results[config.YEAR_END]
    if c.shape != b.shape:
        from src.change_detection import _align_shape
        c = _align_shape(c, b.shape)
    wb, wc = (b == 4), (c == 4)
    trans = wb & (c == config.URBAN_CLASS)
    print("\n" + "=" * 66)
    print("IS CHANGE MEASURABLE UNDER THE PROPOSED PATTERN?")
    print("=" * 66)
    print(f"  Wetland 1995 : {round(float(wb.sum())*config.PIXEL_HA,2)} ha")
    print(f"  Wetland 2026 : {round(float(wc.sum())*config.PIXEL_HA,2)} ha")
    print(f"  delta        : {round((float(wc.sum())-float(wb.sum()))*config.PIXEL_HA,2)} ha")
    print(f"  pixel agreement between years: {float((wb==wc).mean())*100:.2f}%")
    print(f"  Wetland->Urban detected      : {round(float(trans.sum())*config.PIXEL_HA,2)} ha")
    verdict = ("MEASURABLE -- footprint genuinely varies, adopt this pattern"
               if float((wb == wc).mean()) < 0.995 and wb.sum() > 0
               else "still effectively static OR model has no wetland signal -- keep current")
    print(f"\n  VERDICT: {verdict}")
