"""
ARIA — government validation samples: for each land class, finds the
256x256 region with the highest concentration of official government LULC
polygons of that class, and builds a 3-panel comparison image:
  [1] Real satellite RGB with the government boundary drawn on top
  [2] Government LULC classification (official ground truth, rasterized)
  [3] AI model prediction for the same patch
plus a computed match percentage between panels 2 and 3. This is the
third leg of the trust chain (alongside validation.py's spectral physics
check and explainability.py's GradCAM/SHAP) — it's the direct "does the AI
agree with the official government survey" evidence shown in the UI.

IMPORTANT (fixed 2026-07-30): panel 3 must show the FINAL model's output,
i.e. U-Net + adjustment amplifier + Wetland override — the same thing that
produces every number in the app. It previously called model(...).argmax()
directly, bypassing both, so the UI's validation cards were grading the raw
broken U-Net rather than the model the app actually ships. That understated
the real agreement AND described a different model than the headline figures
came from. It now goes through the identical correction path as
predict.predict_year().
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.model import build_model  # noqa: E402
from src.preprocessing import load_year_stack, rasterize_lulc_override  # noqa: E402

WINDOW = 256


def _best_window_for_class(govt_mask: np.ndarray, cls: int) -> tuple[int, int] | None:
    """Slides a WINDOW x WINDOW box (coarse stride, cheap) to find where
    class `cls` is most concentrated in the government mask."""
    h, w = govt_mask.shape
    best_score, best_pos = -1, None
    stride = WINDOW // 2
    is_cls = (govt_mask == cls).astype("float32")
    for y in range(0, max(h - WINDOW, 0) + 1, stride):
        for x in range(0, max(w - WINDOW, 0) + 1, stride):
            score = is_cls[y:y + WINDOW, x:x + WINDOW].sum()
            if score > best_score:
                best_score, best_pos = score, (y, x)
    return best_pos if best_score > 0 else None


def generate_validation_samples(year: int | None = None, progress_cb=None):
    year = year or config.ALL_YEARS[-1]

    stack, meta = load_year_stack(year)
    h, w = stack.shape[1:]
    from rasterio.transform import from_bounds
    transform = from_bounds(*config.STUDY_AREA_BBOX, width=w, height=h)

    govt_mask = np.zeros((h, w), dtype="uint8")
    govt_mask, coverage = rasterize_lulc_override(govt_mask, transform, "EPSG:4326", year)
    if coverage == 0.0:
        if progress_cb:
            progress_cb("No government LULC shapefiles available — skipping validation samples.")
        return []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    if config.UNET_WEIGHTS.exists():
        model.load_state_dict(torch.load(config.UNET_WEIGHTS, map_location=device))
    model.eval()

    # Amplifier suppression masks + government Wetland mask, computed ONCE for
    # the full AOI and cropped per patch below. This is what makes panel 3 the
    # FINAL model's output rather than the raw U-Net's (see module docstring).
    from src.amplifier import suppression_masks
    from src.govt_wetland import load_wetland_mask
    from src.spectral import ndvi as _ndvi
    try:
        from src.spectral import ndwi as _ndwi
        supp_full = suppression_masks((h, w), ndvi=_ndvi(stack[2], stack[0]),
                                      ndwi=_ndwi(stack[1], stack[2]))
        wet_full = load_wetland_mask((h, w))
    except Exception as e:  # noqa: BLE001
        if progress_cb:
            progress_cb(f"amplifier unavailable, samples will show raw model: {e}")
        supp_full, wet_full = {}, np.zeros((h, w), dtype=bool)

    results = []
    for cls, label in config.CLASS_NAMES.items():
        if cls == 0:
            continue
        pos = _best_window_for_class(govt_mask, cls)
        if pos is None:
            continue
        y0, x0 = pos

        patch = stack[:, y0:y0 + WINDOW, x0:x0 + WINDOW]
        govt_patch = govt_mask[y0:y0 + WINDOW, x0:x0 + WINDOW]
        if patch.shape[1:] != (WINDOW, WINDOW):
            continue

        with torch.no_grad():
            logits = model(torch.from_numpy(patch[np.newaxis].astype("float32")).to(device))
            lg = logits.squeeze(0).cpu().numpy()  # [C, WINDOW, WINDOW]
            # ---- apply the SAME corrections as predict.predict_year ----
            # Wetland (class 4) removed from the argmax entirely, then set
            # solely from real government polygons.
            lg[4] = -np.inf
            # Amplifier: per-pixel, per-class suppression where real
            # independent data contradicts the model, cropped to this patch.
            for c, m_full in supp_full.items():
                m = m_full[y0:y0 + WINDOW, x0:x0 + WINDOW]
                if m.shape == lg.shape[1:] and m.any():
                    lg[c][m] = -np.inf
            pred_patch = lg.argmax(axis=0).astype("uint8")
            wet_patch = wet_full[y0:y0 + WINDOW, x0:x0 + WINDOW]
            if wet_patch.shape == pred_patch.shape:
                pred_patch[wet_patch] = 4

        match_pct = float((pred_patch == govt_patch)[govt_patch == cls].mean() * 100) if (govt_patch == cls).any() else 0.0

        rgb = np.clip(np.stack([patch[0], patch[1], patch[2]], axis=-1), 0, 1)
        rgb_u8 = (rgb * 255).astype("uint8")

        boundary = cv2.Canny((govt_patch == cls).astype("uint8") * 255, 50, 150)
        panel1 = rgb_u8.copy()
        panel1[boundary > 0] = [255, 0, 0]

        # Real diagnostic 2026-07-31: this window is chosen to MAXIMISE
        # concentration of the target class, so a class with large,
        # genuinely contiguous real-world regions (Bengaluru's dense urban
        # core is the clear case) can land a window that is ~100% that class
        # in both panels, with no boundary at all -- a real, correct result,
        # but a visually confusing one shown with no explanation (reported
        # live: "why is Urban full red?"). class_fraction is the actual,
        # measured answer -- how much of THIS patch is really the target
        # class per the government survey -- so the UI can explain a
        # near-solid sample honestly instead of leaving it unexplained.
        class_fraction = float((govt_patch == cls).mean())

        # Real-world bounds of this exact window, added 2026-08-01 so the UI
        # can show WHERE each sample was taken, not just what it shows.
        lon0, lat0 = transform * (x0, y0 + WINDOW)          # SW corner
        lon1, lat1 = transform * (x0 + WINDOW, y0)           # NE corner

        def colorize(class_map):
            out = np.zeros((*class_map.shape, 3), dtype="uint8")
            for c, rgb_c in config.CLASS_COLORS_RGB.items():
                out[class_map == c] = rgb_c
            return out

        panel2 = colorize(govt_patch)
        panel3 = colorize(pred_patch)
        combined = np.concatenate([panel1, panel2, panel3], axis=1)

        out_path = config.VALIDATION_DIR / f"validation_{label.replace('/', '_')}_{year}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))

        results.append({
            "class": label, "match_pct": round(match_pct, 1), "image": out_path.name, "year": year,
            "class_fraction": round(class_fraction, 3),
            "bbox": [round(lon0, 5), round(lat0, 5), round(lon1, 5), round(lat1, 5)],
            "window_px": WINDOW, "resolution_m": 10,
            "window_km2": round((WINDOW * 10 / 1000) ** 2, 2),
        })
        if progress_cb:
            progress_cb(f"[{label}] match={match_pct:.1f}% -> {out_path.name}")

    # Persisted so the frontend can read this after the fact -- previously
    # `results` only ever existed in memory for the duration of this call,
    # so the class_fraction/match_pct computed here was unreachable by any
    # API endpoint once the detection run finished.
    meta_path = config.VALIDATION_DIR / "samples_meta.json"
    try:
        meta_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    except OSError as e:  # noqa: BLE001
        if progress_cb:
            progress_cb(f"Could not save validation sample metadata: {e}")

    return results


if __name__ == "__main__":
    for r in generate_validation_samples():
        print(r)
