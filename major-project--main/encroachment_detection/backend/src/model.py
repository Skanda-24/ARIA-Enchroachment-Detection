"""
ARIA — U-Net segmentation model definition.

Encoder: EfficientNet-B0 (pretrained on ImageNet, ~5.3M params) via
segmentation-models-pytorch. Decoder: 5 upsampling blocks with skip
connections (standard U-Net decoder, provided by smp).

Input:  [B, 6, 256, 256]  (Red, Green, NIR, SWIR, SAR_VV, SAR_VH)
Output: [B, 6, 256, 256]  (per-pixel logits over the 6 land-cover classes)

The only non-default wrinkle is `in_channels=6` — EfficientNet-B0's first
conv is normally 3-channel (RGB); smp handles this by re-initializing that
first layer for 6 channels (ImageNet pretraining still helps every layer
after it).
"""

from __future__ import annotations

import sys
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def build_model(pretrained: bool = True) -> nn.Module:
    return smp.Unet(
        encoder_name=config.ENCODER_NAME,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=config.INPUT_CHANNELS,
        classes=config.NUM_CLASSES,
        activation=None,  # raw logits; softmax/argmax applied by caller
    )


def freeze_encoder(model: nn.Module):
    for p in model.encoder.parameters():
        p.requires_grad = False


def unfreeze_encoder(model: nn.Module):
    for p in model.encoder.parameters():
        p.requires_grad = True


# ---------------------------------------------------------------------------
# Loss: 0.5 x Tversky(Dice-equivalent by default) + 0.5 x CrossEntropy(label_smoothing=0.1)
# ---------------------------------------------------------------------------
class TverskyLoss(nn.Module):
    """
    Generalizes DiceLoss with separate false-positive/false-negative
    weights (alpha/beta) and an optional focal exponent (gamma), per
    class. alpha=beta=0.5, gamma=1 is mathematically identical to plain
    Dice loss (2*TP/(2*TP+FP+FN) either way) -- so any class without an
    override behaves exactly as before, no regression risk for
    Forest/Agri/Urban/River/Background.

    Real motivation 2026-07-29 (Wetland's extreme sparsity -- see
    wetland_rule_mask's docstring for the full diagnostic): plain Dice's
    per-class-averaged loss VALUE doesn't translate into proportionally
    equal GRADIENT magnitude when one class has orders-of-magnitude fewer
    real pixels than others (confirmed by direct experiment: 4x and 7x CE
    weight caps stacked on top of Dice both still failed for Wetland).
    Tversky's alpha/beta let one class's recall/precision tradeoff be
    tuned directly and predictably -- beta > alpha pushes for higher
    recall (fewer missed positives) at some precision cost -- and the
    focal exponent additionally up-weights harder (lower-Tversky-index)
    examples during training. Standard technique for rare/thin structures
    in segmentation (Salehi et al. 2017 Tversky loss; Abraham & Khan 2018
    Focal Tversky loss), not a novel guess.
    """

    def __init__(self, num_classes: int, class_alpha: dict[int, float] | None = None,
                 class_beta: dict[int, float] | None = None, class_gamma: dict[int, float] | None = None,
                 eps: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps
        alpha = torch.full((num_classes,), 0.5)
        beta = torch.full((num_classes,), 0.5)
        gamma = torch.ones(num_classes)
        for cls, v in (class_alpha or {}).items():
            alpha[cls] = v
        for cls, v in (class_beta or {}).items():
            beta[cls] = v
        for cls, v in (class_gamma or {}).items():
            gamma[cls] = v
        self.register_buffer("alpha", alpha)
        self.register_buffer("beta", beta)
        self.register_buffer("gamma", gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        target_onehot = nn.functional.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        tp = torch.sum(probs * target_onehot, dims)
        fp = torch.sum(probs * (1 - target_onehot), dims)
        fn = torch.sum((1 - probs) * target_onehot, dims)

        tversky_index = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        focal_tversky = (1.0 - tversky_index) ** self.gamma

        present = target_onehot.sum(dims) > 0
        if present.any():
            return focal_tversky[present].mean()
        return focal_tversky.mean()


class SegmentationLoss(nn.Module):
    """
    class_weights (optional): per-class weights for the CE term, computed by
    train._compute_class_weights via median-frequency balancing (SegNet,
    Badrinarayanan et al.) -- real class pixel counts here are extremely
    skewed (Agri ~68%, Wetland ~0.03% in a sample check), and Wetland is one
    of the three STRICT protected classes the encroachment definition
    depends on (River/Forest/Wetland -> Urban). Unweighted CE would let the
    majority classes dominate the gradient and the model would likely never
    learn to recognize Wetland at all, silently making any Wetland-related
    encroachment number meaningless.

    The Dice term (2026-07-29: generalized to TverskyLoss, see its
    docstring) defaults to a per-class Wetland override
    (config.WETLAND_TVERSKY_ALPHA/BETA/GAMMA) -- real diagnostic found
    plain Dice + CE-weight-capping alone still couldn't push Wetland past
    near-zero recall (tested 4x and 7x weight caps), so this pushes on the
    other, previously-untouched lever instead. Every other class keeps
    alpha=beta=0.5, gamma=1, which is mathematically identical to the
    plain Dice loss this replaces -- no behavior change for them.
    class_tversky_overrides lets a caller override the default (e.g. to
    disable it for an A/B comparison) without editing this file.
    """

    def __init__(self, num_classes: int = config.NUM_CLASSES,
                 label_smoothing: float = config.LABEL_SMOOTHING,
                 class_weights: torch.Tensor | None = None,
                 class_tversky_overrides: dict[int, tuple[float, float, float]] | None = None):
        super().__init__()
        if class_tversky_overrides is None:
            class_tversky_overrides = {4: (config.WETLAND_TVERSKY_ALPHA, config.WETLAND_TVERSKY_BETA, config.WETLAND_TVERSKY_GAMMA)}
        class_alpha = {c: a for c, (a, b, g) in class_tversky_overrides.items()}
        class_beta = {c: b for c, (a, b, g) in class_tversky_overrides.items()}
        class_gamma = {c: g for c, (a, b, g) in class_tversky_overrides.items()}
        self.tversky = TverskyLoss(num_classes, class_alpha, class_beta, class_gamma)
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing, weight=class_weights)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.tversky(logits, target) + 0.5 * self.ce(logits, target)


# ---------------------------------------------------------------------------
# Metric: per-class + mean IoU
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_iou(logits: torch.Tensor, target: torch.Tensor, num_classes: int = config.NUM_CLASSES):
    pred = logits.argmax(dim=1)
    ious = []
    for c in range(num_classes):
        pred_c = pred == c
        target_c = target == c
        intersection = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()
        if union == 0:
            continue  # class absent from both pred and target in this batch
        ious.append(intersection / union)
    return ious, (sum(ious) / len(ious) if ious else 0.0)


if __name__ == "__main__":
    m = build_model()
    x = torch.randn(2, config.INPUT_CHANNELS, config.PATCH_SIZE, config.PATCH_SIZE)
    y = m(x)
    print("input:", x.shape, "-> output:", y.shape)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"total params: {n_params:,}")
