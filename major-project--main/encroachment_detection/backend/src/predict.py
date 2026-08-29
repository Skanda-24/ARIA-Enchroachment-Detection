"""
ARIA — inference: run the trained U-Net over every year's full composite
using sliding-window patches (25% overlap, lighter than training's 50%),
averaging logits where windows overlap, and write a georeferenced
pred_YYYY.tif (uint8 class ids) per year.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.govt_wetland import load_wetland_mask  # noqa: E402
from src.model import build_model  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402


def _load_model(device) -> torch.nn.Module:
    if not config.UNET_WEIGHTS.exists():
        raise FileNotFoundError(
            f"No trained model at {config.UNET_WEIGHTS} — run train.train() first."
        )
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(config.UNET_WEIGHTS, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def predict_stack(stack: np.ndarray, model, device, batch_size: int = 32, tta: bool = True,
                   suppress_classes: list[int] | None = None,
                   suppress_masks: dict[int, np.ndarray] | None = None) -> np.ndarray:
    """
    stack: [6, H, W] float32. Returns [H, W] uint8 class-id map, built from
    sliding-window patches at config.INFERENCE_STRIDE with overlapping
    logits averaged (voting) before the final argmax.

    tta=True runs each patch both as-is and horizontally flipped, averaging
    the two logit maps (flipping the second back first). This is a one-time
    inference-only cost (roughly 2x inference compute, no effect on
    training time) that tends to reduce prediction noise/artifacts at patch
    boundaries and orientation-dependent errors -- standard test-time
    augmentation, no retraining or extra data needed.

    suppress_classes: real fix 2026-07-29 -- predict_year's Wetland
    override (wetland_rule_mask) was found to be purely ADDITIVE: it sets
    pixels TO Wetland where the rule fires, but never clears the model's
    OWN independent Wetland predictions elsewhere. Direct measurement: the
    rule itself confirms 0.08% of the AOI (correct, matches the real
    government rate), but the model's raw argmax independently called
    5.70% of the AOI "Wetland" on its own (almost no overlap with the
    rule), and every one of those wrong pixels survived uncorrected since
    nothing ever removed them. Excluding class 4 from the argmax entirely
    here means Wetland is ALWAYS decided solely by the deterministic rule,
    regardless of what the model's own (possibly wrong, possibly
    checkpoint-dependent) Wetland channel says -- makes Wetland output
    robust to which checkpoint is loaded, not just the current one.

    suppress_masks: {class_id: bool [H, W]} -- the ADJUSTMENT AMPLIFIER
    (src/amplifier.py). Same mechanism as suppress_classes but SPATIALLY
    VARYING: at each masked pixel that class's logit is set to -inf, so the
    pixel falls through to its own next-best class rather than an arbitrary
    replacement. This is what corrects the model's two measured systematic
    defects at inference time -- reading linear infrastructure as rivers, and
    over-predicting Urban -- using only real government/scientific data, and
    only where that data actually contradicts the model (never where it is
    simply absent). See amplifier.py for the three safety rules.
    """
    P = config.PATCH_SIZE
    stride = config.INFERENCE_STRIDE
    _, H, W = stack.shape

    # Pad so every pixel is covered by at least one full patch.
    pad_h = max(0, P - H % stride if H % stride else 0)
    pad_w = max(0, P - W % stride if W % stride else 0)
    if H < P:
        pad_h = P - H
    if W < P:
        pad_w = P - W
    padded = np.pad(stack, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, PH, PW = padded.shape

    logit_sum = np.zeros((config.NUM_CLASSES, PH, PW), dtype="float32")
    count = np.zeros((PH, PW), dtype="float32")

    ys = list(range(0, PH - P + 1, stride)) or [0]
    xs = list(range(0, PW - P + 1, stride)) or [0]
    if ys[-1] != PH - P:
        ys.append(PH - P)
    if xs[-1] != PW - P:
        xs.append(PW - P)

    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i:i + batch_size]
        batch = np.stack([padded[:, y:y + P, x:x + P] for y, x in batch_coords])
        tensor = torch.from_numpy(batch).to(device)
        logits = model(tensor)
        if tta:
            flipped_logits = model(torch.flip(tensor, dims=[3]))
            logits = (logits + torch.flip(flipped_logits, dims=[3])) / 2.0
        logits = logits.cpu().numpy()  # [B, C, P, P]
        for (y, x), l in zip(batch_coords, logits):
            logit_sum[:, y:y + P, x:x + P] += l
            count[y:y + P, x:x + P] += 1

    count[count == 0] = 1
    mean_logits = logit_sum / count
    if suppress_classes:
        for c in suppress_classes:
            mean_logits[c] = -np.inf
    if suppress_masks:
        for c, m in suppress_masks.items():
            if m is None or not m.any():
                continue
            # Masks are built on the unpadded (H, W) grid; pad to the working
            # grid so the assignment lines up with mean_logits.
            mm = np.zeros((PH, PW), dtype=bool)
            mm[:min(H, m.shape[0]), :min(W, m.shape[1])] = m[:H, :W]
            mean_logits[c][mm] = -np.inf
    class_map = mean_logits.argmax(axis=0).astype("uint8")
    return class_map[:H, :W]


def predict_year(year: int, model=None, device=None) -> Path:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model or _load_model(device)

    stack, meta = load_year_stack(year)
    # class 4 (Wetland) excluded from the model's own argmax entirely --
    # see predict_stack's suppress_classes docstring for the real
    # measurement behind this (model's own Wetland channel independently
    # over-predicted 5.70% of the AOI, almost none overlapping the real
    # rule, and nothing was ever clearing those wrong pixels before this
    # fix). Wetland is now decided SOLELY by real government data
    # (govt_wetland.load_wetland_mask -- 122 real, officially-classified
    # wetland polygons from India-WRIS's NWIC/SAC_Wetlands and Karnataka's
    # own KSRSAC LULC_2023, confirmed via direct investigation 2026-07-29).
    # Deliberately NOT unioned with the old spectral proximity guess
    # (wetland_rule_mask) -- that guess's location accuracy was measured
    # at only 0.3% govt-match despite roughly-correct overall quantity, so
    # mixing it in would dilute this real data's precision with noise,
    # not add real coverage.
    #
    # ADJUSTMENT AMPLIFIER (src/amplifier.py): corrects the model's two other
    # measured systematic defects at inference time, using only real
    # government/scientific data and only where that data actually
    # contradicts the model. River suppression fixes the roads-as-rivers
    # error (922.00 of 923.39 unconfirmed hectares were never water in the
    # 32-year record); Forest suppression fixes the same defect measured for
    # Forest; Urban suppression requires BOTH the government survey and live
    # NDVI to disagree, so genuine recent construction is not erased.
    from src.amplifier import suppression_masks
    from src.spectral import ndvi as _ndvi
    from src.spectral import ndwi as _ndwi
    live_ndvi = _ndvi(stack[2], stack[0])   # (nir, red) on this year's raw bands
    live_ndwi = _ndwi(stack[1], stack[2])   # (green, nir) -- needed for rule 3b,
                                            # the standing-water Urban correction
    supp = suppression_masks((stack.shape[1], stack.shape[2]),
                             ndvi=live_ndvi, ndwi=live_ndwi)

    class_map = predict_stack(stack, model, device, suppress_classes=[4],
                              suppress_masks=supp)
    class_map[load_wetland_mask(class_map.shape)] = 4  # Wetland

    h, w = class_map.shape
    transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)
    out_path = config.PREDICTIONS_DIR / f"pred_{year}.tif"
    with rasterio.open(
        out_path, "w", driver="GTiff", height=h, width=w, count=1,
        dtype="uint8", crs="EPSG:4326", transform=transform, compress="deflate",
    ) as dst:
        dst.write(class_map[np.newaxis, :, :])
        dst.write_colormap(1, {k: (*v, 255) for k, v in config.CLASS_COLORS_RGB.items()})

    return out_path


def predict_all(years: list[int] | None = None, progress_cb=None, force: bool = False):
    years = years or config.ALL_YEARS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(device)

    written = []
    for year in years:
        out_path = config.PREDICTIONS_DIR / f"pred_{year}.tif"
        if out_path.exists() and not force:
            if progress_cb:
                progress_cb(f"Prediction for {year} cached, skipping")
            written.append(out_path)
            continue
        if progress_cb:
            progress_cb(f"Running inference on {year}...")
        try:
            written.append(predict_year(year, model, device))
        except FileNotFoundError as e:
            print(f"[predict {year}] skipped: {e}")
    return written


if __name__ == "__main__":
    predict_all(years=[2024, 2000])
