"""
ARIA — explainability: GradCAM (visual proof of which pixels the U-Net
attended to) and SHAP (quantitative proof of which handcrafted features
drove the XGBoost sub-classifier). This is one leg of the trust chain — see
validation.py for the independent spectral-physics check, and
generate_validation_samples.py for the government ground-truth comparison.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import shap
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.model import build_model  # noqa: E402
from src.preprocessing import load_year_stack  # noqa: E402


# ---------------------------------------------------------------------------
# GradCAM
# ---------------------------------------------------------------------------
class GradCAM:
    """Hooks the last block of the EfficientNet-B0 encoder. Computes
    gradients of the predicted class's summed logits w.r.t. that block's
    feature maps, then a channel-weighted, ReLU'd, upsampled heatmap —
    standard GradCAM (Selvaraju et al. 2017), adapted for dense segmentation
    output (we sum logits for the target class over all pixels rather than
    a single scalar class score, since there's no single "image class")."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer = list(model.encoder.children())[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, patch: torch.Tensor, target_class: int) -> np.ndarray:
        """patch: [1, 6, P, P]. Returns heatmap [P, P] in [0, 1]."""
        self.model.zero_grad()
        logits = self.model(patch)  # [1, C, P, P]
        score = logits[:, target_class, :, :].sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1, C_feat, 1, 1]
        cam = torch.relu((weights * self.activations).sum(dim=1)).squeeze(0)  # [h, w]
        cam = cam.cpu().numpy()
        cam = cv2.resize(cam, (patch.shape[-1], patch.shape[-2]))
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam


def generate_gradcam_gallery(n_samples: int = 5, target_class: int = 5, progress_cb=None):
    """Picks n_samples patches (default target: Urban class, since that's
    what defines encroachment), runs GradCAM, and saves 3-panel
    [Original RGB | Heatmap | Overlay] PNGs to data/outputs/explainability/."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    if config.UNET_WEIGHTS.exists():
        model.load_state_dict(torch.load(config.UNET_WEIGHTS, map_location=device))
    model.eval()

    gradcam = GradCAM(model)

    # Pull sample patches straight from any available processed year.
    sample_years = [y for y in config.ALL_YEARS if (config.PATCHES_DIR / str(y)).exists()]
    if not sample_years:
        raise RuntimeError("No processed patches found — run preprocessing first.")

    saved = []
    count = 0
    for year in sample_years:
        patch_files = sorted((config.PATCHES_DIR / str(year)).glob("*.npz"))
        for pf in patch_files:
            if count >= n_samples:
                break
            d = np.load(pf)
            patch_np, mask_np = d["patch"], d["mask"]
            if (mask_np == target_class).sum() < 20:  # skip patches with little of the target class
                continue

            patch_t = torch.from_numpy(patch_np[np.newaxis].astype("float32")).to(device)
            heatmap = gradcam.generate(patch_t, target_class)

            rgb = np.stack([patch_np[0], patch_np[1], patch_np[2]], axis=-1)  # Red, Green, NIR as a false-color RGB
            rgb = np.clip(rgb, 0, 1)
            rgb_u8 = (rgb * 255).astype("uint8")

            heatmap_color = cv2.applyColorMap((heatmap * 255).astype("uint8"), cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            overlay = (0.55 * rgb_u8 + 0.45 * heatmap_color).astype("uint8")

            panel = np.concatenate([rgb_u8, heatmap_color, overlay], axis=1)
            out_path = config.EXPLAINABILITY_DIR / f"gradcam_{count}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            saved.append(out_path)
            count += 1
            if progress_cb:
                progress_cb(f"Generated GradCAM sample {count}/{n_samples}")
        if count >= n_samples:
            break

    return saved


# ---------------------------------------------------------------------------
# SHAP (on the XGBoost sub-classifier)
# ---------------------------------------------------------------------------
def generate_shap_summary(progress_cb=None):
    if not config.XGB_WEIGHTS.exists():
        raise RuntimeError("No trained XGBoost classifier found — run classification.train_classifier() first.")

    with open(config.XGB_WEIGHTS, "rb") as f:
        bundle = pickle.load(f)

    if bundle.get("type") != "xgboost":
        if progress_cb:
            progress_cb("SHAP skipped — classifier is the KMeans fallback (not a tree model), no SHAP explainer applies.")
        return None

    model = bundle["model"]
    feature_names = bundle["feature_names"]

    # Reuse the SAME features train_classifier() already extracted (cached
    # to disk specifically for this) instead of re-running the entire
    # expensive raster-load + GLCM extraction a second time just to get a
    # sample to explain -- that redundant second pass was real, avoidable
    # cost (confirmed: this used to call extract_training_regions() again
    # from scratch here). Only falls back to re-extracting if the cache is
    # somehow missing (e.g. classifier trained by an older code version).
    cache_path = config.FEATURES_DIR / "classifier_regions_cache.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        X_rows = cached["features"][:200]
    else:
        from src.classification import extract_training_regions
        X_rows = []
        for year in config.ALL_YEARS:
            try:
                feats, _ = extract_training_regions(year)
            except FileNotFoundError:
                continue
            X_rows.extend(feats)
            if len(X_rows) >= 200:
                break
    if not X_rows:
        raise RuntimeError("No encroached regions available to explain.")

    X = np.array([[f[k] for k in feature_names] for f in X_rows])

    if progress_cb:
        progress_cb(f"Computing SHAP values for {len(X)} regions...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure()
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    out_path = config.EXPLAINABILITY_DIR / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

    if progress_cb:
        progress_cb(f"SHAP summary plot saved to {out_path.name}")
    return out_path


if __name__ == "__main__":
    generate_gradcam_gallery()
    generate_shap_summary()
