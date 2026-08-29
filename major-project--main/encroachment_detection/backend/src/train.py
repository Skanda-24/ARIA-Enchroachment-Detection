"""
ARIA — U-Net two-stage training loop.

Stage 1 (decoder warm-up): encoder frozen, decoder trained from scratch,
  high LR (3e-3), OneCycleLR, config.STAGE1_EPOCHS epochs.
Stage 2 (full fine-tune): encoder unfrozen, low LR (8e-4), early stopping
  on validation mIoU (patience = config.EARLY_STOP_PATIENCE).

Saves a checkpoint after every epoch to config.RESUME_STATE (model +
optimizer + scheduler + epoch number) so an interrupted run can resume
exactly where it left off, and the final weights to config.UNET_WEIGHTS.
"""

from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.model import (  # noqa: E402
    SegmentationLoss, build_model, compute_iou, freeze_encoder, unfreeze_encoder,
)


def _group_key(path: Path) -> str:
    """Files are named g<group_id>_a<aug_index>.npz within a per-year
    folder — augmented copies (rotations/flips) of the same base window
    share group_id. Prefixing with the year makes the key globally unique
    across years. See preprocessing.extract_patches for why this matters:
    a train/val split must never separate a patch from its own augmented
    copies, or validation IoU gets inflated by near-duplicate leakage."""
    year = path.parent.name
    group_part = path.stem.split("_a")[0]  # "g00042"
    return f"{year}_{group_part}"


class PatchDataset(Dataset):
    """Reads pre-extracted patches written by preprocessing.extract_patches
    (data/processed/patches/<year>/*.npz, each with 'patch' [6,P,P] and
    'mask' [P,P])."""

    def __init__(self, files: list[Path]):
        self.files = files
        if not self.files:
            raise RuntimeError(
                "No training patches found under data/processed/patches/ — "
                "run preprocessing.preprocess_all() first."
            )

    @staticmethod
    def collect_files(years: list[int] | None = None,
                       max_groups_per_year: int | None = None,
                       seed: int = 42) -> list[Path]:
        """
        max_groups_per_year caps how many base windows are used per year
        (each file on disk is one base window -- augmentation is applied
        on-the-fly in __getitem__ rather than pre-stored, see below). This
        scopes total training volume down (all 30 years' patches pre-stored
        with 6x augmentation would have needed ~400GB disk and ~25-30h to
        train on, see aria-technical-notes) while still training on real
        data from every year rather than dropping years outright.
        """
        years = years or config.ALL_YEARS
        rng = np.random.default_rng(seed)
        files: list[Path] = []
        for year in years:
            year_dir = config.PATCHES_DIR / str(year)
            if not year_dir.exists():
                continue
            year_files = sorted(year_dir.glob("*.npz"))
            if max_groups_per_year is None:
                files.extend(year_files)
                continue
            groups: dict[str, list[Path]] = {}
            for f in year_files:
                groups.setdefault(f.stem.split("_a")[0], []).append(f)
            group_ids = sorted(groups.keys())
            if len(group_ids) > max_groups_per_year:
                chosen = rng.choice(group_ids, size=max_groups_per_year, replace=False)
            else:
                chosen = group_ids
            for gid in chosen:
                files.extend(groups[gid])
        return files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # A truncated/corrupted .npz (observed once, from a forcefully-killed
        # preprocessing worker leaving a partial write) used to crash the
        # entire multi-hour training run on one bad file. Skip it and fall
        # back to a different random sample instead -- losing one patch out
        # of tens of thousands doesn't meaningfully affect training, losing
        # the whole run does.
        try:
            d = np.load(self.files[idx])
            patch, mask = d["patch"], d["mask"]
        except Exception as e:  # noqa: BLE001
            print(f"[train] skipping unreadable patch {self.files[idx]}: {e}")
            return self.__getitem__(np.random.randint(len(self.files)))

        # On-the-fly augmentation (90/180/270 rotation, h/v flip, or
        # identity, picked uniformly at random) -- replaces the old
        # approach of pre-computing and storing all 6 variants per patch on
        # disk (~6x the storage for the same effective training signal).
        # A fresh random choice each time a patch is read means variety is
        # spread across epochs rather than fixed once at preprocess time.
        choice = np.random.randint(6)
        if choice in (1, 2, 3):
            patch = np.rot90(patch, choice, axes=(1, 2))
            mask = np.rot90(mask, choice)
        elif choice == 4:
            patch, mask = patch[:, ::-1, :], mask[::-1, :]
        elif choice == 5:
            patch, mask = patch[:, :, ::-1], mask[:, ::-1]

        patch = patch.astype("float32").copy()

        # Mild brightness/contrast jitter on the optical bands only (Red,
        # Green, NIR, SWIR -- channels 0-3), not the SAR bands (VV/VH,
        # channels 4-5, a different physical quantity where this jitter
        # wouldn't mean anything). Justified by a real property of this
        # dataset, not a generic default: the model trains across Landsat
        # (1995-2014) and Sentinel-2 (2015-2024), two sensors with different
        # radiometric calibration, plus 30 years of seasonal/atmospheric
        # variation -- this jitter approximates that real shift so the
        # model doesn't overfit to one sensor's exact brightness profile.
        if np.random.random() < 0.5:
            brightness = np.random.uniform(0.9, 1.1)
            contrast = np.random.uniform(0.9, 1.1)
            optical = patch[:4]
            mean = optical.mean()
            patch[:4] = np.clip((optical - mean) * contrast + mean * brightness, 0.0, 1.0)

        patch = torch.from_numpy(patch)
        mask = torch.from_numpy(mask.astype("int64").copy())
        return patch, mask


def _group_split(files: list[Path], val_fraction: float = 0.15, seed: int = 42):
    """Splits files into (train_files, val_files) at the GROUP level (see
    _group_key) so every augmented copy of a patch stays on the same side."""
    groups: dict[str, list[Path]] = {}
    for f in files:
        groups.setdefault(_group_key(f), []).append(f)

    keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)

    n_val_groups = max(int(len(keys) * val_fraction), 1)
    val_keys = set(keys[:n_val_groups])

    train_files, val_files = [], []
    for key, group_files in groups.items():
        (val_files if key in val_keys else train_files).extend(group_files)
    return train_files, val_files


def _compute_class_weights(files: list[Path], num_classes: int, sample_size: int = 4000,
                            seed: int = 42, max_ratio: float = 10.0,
                            background_class: int = 0, background_weight: float = 0.2,
                            class_weight_caps: dict[int, float] | None = None) -> torch.Tensor:
    """
    Median-frequency class balancing (SegNet, Badrinarayanan et al. 2015):
    weight_c = median(class pixel frequency) / freq_c. Computed from a
    random sample of training masks only (not the full set) since this is
    just for estimating class balance, not exact counts -- loading every
    mask would cost real time for no real precision gain.

    max_ratio caps the highest weight relative to the lowest. Lowered from
    an original 50x after a real diagnostic run showed the model collapsed
    to predicting almost nothing but Background and Wetland everywhere
    (0% recall on Agriculture and Urban -- 84% of all real pixels combined)
    when both those classes got the max 50x weight. 10x still gives real
    extra attention to rare classes without letting them dominate the loss.

    background_class/background_weight: class 0 ("Background") isn't a real
    land-cover category -- it means "no confident label," not something the
    model should work hard to predict. Its true pixel frequency is tiny
    (~0.08-0.46% in spot checks), so median-frequency balancing was giving
    it the same max weight as Wetland, which was HALF of what caused the
    collapse above (Background ended up predicted for 37% of all pixels
    vs its real 0.08%). Excluded from the frequency-based formula and
    given a small fixed weight instead -- present in the loss so the model
    isn't rewarded for randomly guessing it, but never treated as a class
    worth optimizing hard for.

    class_weight_caps: per-class override ceiling, applied after the shared
    max_ratio clip. Added for Wetland (class 4): the real 200x over-prediction
    diagnostic (govt raster vs model, 5.9% predicted vs ~0.02-0.03% real)
    traced partly to Wetland getting the same 10x ceiling as every other rare
    class, even though its mislabeled-cropland confusion (see
    preprocessing.spectral_mask's WETLAND_PROXIMITY_M fix) means that under
    ambiguity the shared ceiling gives it an outsized incentive to be
    over-predicted. A lower per-class cap (4.0) trades a little recall on an
    already-rare class for real precision, same reasoning as the 50x->10x
    max_ratio change above but targeted rather than global.
    """
    rng = np.random.default_rng(seed)
    sample = files if len(files) <= sample_size else list(rng.choice(files, size=sample_size, replace=False))

    counts = np.zeros(num_classes, dtype=np.int64)
    for f in sample:
        counts += np.bincount(np.load(f)["mask"].ravel(), minlength=num_classes)

    counts[background_class] = 0  # excluded from the frequency calc entirely, see docstring
    freq = counts / max(counts.sum(), 1)
    freq_present = freq[freq > 0]
    median_freq = np.median(freq_present) if len(freq_present) else 1.0

    weights = np.ones(num_classes, dtype=np.float32)
    nonzero = freq > 0
    weights[nonzero] = median_freq / freq[nonzero]
    weights = np.clip(weights, weights[nonzero].min() if nonzero.any() else 1.0, max_ratio)
    weights[~nonzero] = weights[nonzero].mean() if nonzero.any() else 1.0  # classes absent from the sample
    weights[background_class] = background_weight

    if class_weight_caps:
        for cls, cap in class_weight_caps.items():
            weights[cls] = min(weights[cls], cap)

    return torch.tensor(weights, dtype=torch.float32)


def _compute_wetland_sample_weights(files: list[Path], oversample_factor: float) -> torch.Tensor:
    """
    Per-file sample weights for a WeightedRandomSampler: patches containing
    >=1 Wetland pixel get `oversample_factor`x the weight of patches that
    don't, so the DataLoader draws them more often per epoch than their
    natural ~43.4% frequency (real full-scan count) would give. Real
    motivation 2026-07-29 (see model.TverskyLoss's docstring): more actual
    gradient-contributing Wetland examples per epoch, complementing (not
    replacing) the Tversky loss's per-example weighting and
    preprocessing.extract_wetland_centered_patches' extra positive-centered
    patches. One-time cost: opens every file to check for Wetland presence
    (mask array only, not the full patch) -- real but modest (a similar
    full scan over 83k patches this session took well under a minute).
    """
    weights = np.ones(len(files), dtype=np.float32)
    for i, f in enumerate(files):
        if (np.load(f)["mask"] == 4).any():
            weights[i] = oversample_factor
    return torch.tensor(weights, dtype=torch.double)  # WeightedRandomSampler requires double


def _log_epoch_csv(stage: int, epoch: int, val_loss: float, val_miou: float,
                    best_miou: float, lr: float, seconds: float):
    """
    Appends one row directly to a CSV, opened/written/flushed/closed on
    every single call -- deliberately not relying on print()/progress_cb,
    which buffer and get lost if the process is killed rather than exited
    gracefully (confirmed: three real training log files this session came
    back completely empty -- zero epoch rows -- after a Stop-Process -Force,
    even though training had genuinely run for hours). This is the record
    to check for real per-epoch history, not the console log.
    """
    path = config.DATA_DIR / "training_epochs.csv"
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        if is_new:
            f.write("timestamp,stage,epoch,val_loss,val_miou,best_miou,lr,seconds\n")
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')},{stage},{epoch},"
                f"{val_loss:.4f},{val_miou:.4f},{best_miou:.4f},{lr:.2e},{seconds:.0f}\n")
        f.flush()


def _save_checkpoint(model, optimizer, scheduler, epoch, stage, best_miou, path):
    torch.save({
        "epoch": epoch, "stage": stage, "best_miou": best_miou,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
    }, path)


@torch.no_grad()
def _validate(model, loader, criterion, device):
    model.eval()
    total_loss, all_ious = 0.0, []
    for patches, masks in loader:
        patches, masks = patches.to(device), masks.to(device)
        logits = model(patches)
        total_loss += criterion(logits, masks).item()
        _, miou = compute_iou(logits, masks)
        all_ious.append(miou)
    model.train()
    return total_loss / max(len(loader), 1), (sum(all_ious) / len(all_ious) if all_ious else 0.0)


def train(years: list[int] | None = None, progress_cb=None, resume: bool = True,
          max_groups_per_year: int | None = None, finetune_from_best: bool = False,
          finetune_epochs: int | None = None, finetune_lr: float | None = None,
          finetune_patience: int | None = None,
          class_weight_caps: dict[int, float] | None = None):
    """
    finetune_from_best=True loads weights from config.UNET_WEIGHTS (the best
    checkpoint by val_mIoU) instead of config.RESUME_STATE (which saves
    EVERY epoch regardless of whether it improved -- after early stopping,
    that file holds the LAST, worse epoch, not the best one). Starts a
    fresh bounded Stage-2-only fine-tune from those weights, with best_miou
    seeded from the real best so far so the run can never overwrite
    unet_final.pth with something worse than what's already there.
    finetune_epochs overrides config.STAGE2_EPOCHS as the ceiling for this
    run (defaults to the config value if not given).

    class_weight_caps overrides the default {4: 4.0} (Wetland) passed to
    _compute_class_weights. Exposed as a real parameter (not hardcoded)
    after the 4.0 cap, combined with the already-cleaned proximity-based
    Wetland labels (see preprocessing.spectral_mask), overcorrected the
    original ~200x over-prediction bug into near-total recall collapse
    (0.0003% predicted vs real ~0.02-0.03%, govt-match 0.0%) -- letting a
    finetune_from_best run try a different cap without a full retrain.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if progress_cb:
        progress_cb(f"Training on device: {device}")

    all_files = PatchDataset.collect_files(years, max_groups_per_year=max_groups_per_year)
    train_files, val_files = _group_split(all_files, val_fraction=0.15)
    train_ds, val_ds = PatchDataset(train_files), PatchDataset(val_files)
    if progress_cb:
        progress_cb(f"Train/val split: {len(train_files)} train patches, {len(val_files)} val patches "
                     f"(split by base window, not by augmented copy — no leakage)")

    if progress_cb:
        progress_cb("Scanning train patches for Wetland presence (oversampling weights)...")
    sample_weights = _compute_wetland_sample_weights(train_files, config.WETLAND_OVERSAMPLE_FACTOR)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_files), replacement=True)
    # sampler replaces shuffle=True -- DataLoader disallows both at once, and a
    # WeightedRandomSampler already draws in shuffled (non-sequential) order.
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, sampler=sampler,
                               num_workers=config.DATALOADER_WORKERS, pin_memory=(device.type == "cuda"),
                               persistent_workers=(config.DATALOADER_WORKERS > 0))
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=config.DATALOADER_WORKERS, pin_memory=(device.type == "cuda"),
                             persistent_workers=(config.DATALOADER_WORKERS > 0))

    if class_weight_caps is None:
        class_weight_caps = {4: 4.0}
    class_weights = _compute_class_weights(train_files, config.NUM_CLASSES,
                                            class_weight_caps=class_weight_caps).to(device)
    if progress_cb:
        progress_cb(f"Class weights (median-frequency balanced, capped 10x, Background fixed low, "
                     f"Wetland cap override {class_weight_caps.get(4)}): "
                     f"{[round(w, 2) for w in class_weights.tolist()]}")

    model = build_model(pretrained=True).to(device)
    criterion = SegmentationLoss(class_weights=class_weights).to(device)

    start_stage, start_epoch, best_miou = 1, 0, 0.0
    resumed_ckpt = None
    stage2_epoch_ceiling = finetune_epochs or config.STAGE2_EPOCHS
    if finetune_from_best:
        if not config.UNET_WEIGHTS.exists():
            raise FileNotFoundError(f"finetune_from_best=True but no best checkpoint at {config.UNET_WEIGHTS}")
        model.load_state_dict(torch.load(config.UNET_WEIGHTS, map_location=device))
        start_stage, start_epoch = 2, 0
        # Seed best_miou from a real validation pass on the loaded weights
        # (not hardcoded) so this run can only ever improve on the true
        # prior best, never silently regress unet_final.pth with a worse
        # checkpoint. Same val split every time (fixed seed=42 in
        # _group_split), so this reproduces the real number.
        _, best_miou = _validate(model, val_loader, criterion, device)
        if progress_cb:
            progress_cb(f"Fine-tuning from best checkpoint {config.UNET_WEIGHTS} "
                         f"(verified starting val_mIoU={best_miou:.4f}), "
                         f"fresh Stage 2 run of up to {stage2_epoch_ceiling} epochs with LR decay")
    elif resume and config.RESUME_STATE.exists():
        ckpt = torch.load(config.RESUME_STATE, map_location=device)
        resumed_ckpt = ckpt
        model.load_state_dict(ckpt["model_state"])
        start_stage, start_epoch, best_miou = ckpt["stage"], ckpt["epoch"] + 1, ckpt["best_miou"]
        if progress_cb:
            progress_cb(f"Resuming from stage {start_stage}, epoch {start_epoch}")

    # -----------------------------------------------------------------
    # Stage 1: decoder warm-up (encoder frozen)
    # -----------------------------------------------------------------
    if start_stage <= 1:
        freeze_encoder(model)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.STAGE1_LR, weight_decay=config.WEIGHT_DECAY,
        )
        steps_per_epoch = max(len(train_loader) // config.GRAD_ACCUM_STEPS, 1)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config.STAGE1_LR,
            steps_per_epoch=steps_per_epoch, epochs=config.STAGE1_EPOCHS,
        )
        n_batches = len(train_loader)
        for epoch in range(start_epoch if start_stage == 1 else 0, config.STAGE1_EPOCHS):
            t0 = time.time()
            optimizer.zero_grad()
            for i, (patches, masks) in enumerate(train_loader):
                patches, masks = patches.to(device), masks.to(device)
                logits = model(patches)
                loss = criterion(logits, masks) / config.GRAD_ACCUM_STEPS
                loss.backward()
                if (i + 1) % config.GRAD_ACCUM_STEPS == 0:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                if progress_cb and (i + 1) % config.BATCH_LOG_INTERVAL == 0:
                    batch_elapsed = time.time() - t0
                    rate = (i + 1) / batch_elapsed
                    eta = (n_batches - i - 1) / rate if rate > 0 else 0
                    progress_cb(f"  Stage 1 epoch {epoch + 1}/{config.STAGE1_EPOCHS} "
                                f"— batch {i + 1}/{n_batches} | loss={loss.item():.4f} "
                                f"| {batch_elapsed:.0f}s elapsed | ETA {eta:.0f}s this epoch")

            val_loss, val_miou = _validate(model, val_loader, criterion, device)
            best_miou = max(best_miou, val_miou)
            elapsed = time.time() - t0
            msg = (f"Stage 1/2 (decoder warm-up) — Epoch {epoch + 1}/{config.STAGE1_EPOCHS} "
                   f"| val_loss={val_loss:.4f} | val_mIoU={val_miou:.4f} | {elapsed:.0f}s")
            print(msg)
            if progress_cb:
                progress_cb(msg)
            _log_epoch_csv(1, epoch, val_loss, val_miou, best_miou, config.STAGE1_LR, elapsed)
            _save_checkpoint(model, optimizer, scheduler, epoch, 1, best_miou, config.RESUME_STATE)
        start_epoch = 0  # reset for stage 2

    # -----------------------------------------------------------------
    # Stage 2: full fine-tune (encoder unfrozen)
    # -----------------------------------------------------------------
    unfreeze_encoder(model)
    # finetune_from_best resumes a model that's already converged near a good
    # optimum -- starting it at the same LR used for a fresh unfrozen-encoder
    # run (config.STAGE2_LR) is too aggressive and immediately knocks it away
    # from that optimum (observed: every epoch of a first attempt at this
    # came in worse than the starting point, despite LR decay over the run --
    # decay wasn't the issue, the STARTING lr itself was too high for
    # continuing from an already-good checkpoint). Default to a much gentler
    # LR for this case unless the caller overrides it.
    stage2_lr = finetune_lr if finetune_lr is not None else (
        config.STAGE2_LR * 0.125 if finetune_from_best else config.STAGE2_LR
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=stage2_lr, weight_decay=config.WEIGHT_DECAY)
    # Cosine decay from stage2_lr down to ~1% of it over the epoch ceiling.
    # Previously Stage 2 ran at a FIXED lr for all 16 possible epochs, which
    # is why a real run peaked at epoch 8 (val_mIoU 0.124) then got *worse*
    # for 4 straight epochs even as val_loss kept improving -- a classic
    # sign of the LR being too large to settle into the optimum once close
    # to it, not overfitting (train/val loss both kept improving). Decay
    # lets it slow down and stabilize near the optimum instead of
    # overshooting it every step.
    remaining_epochs = stage2_epoch_ceiling - (start_epoch if start_stage == 2 else 0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(remaining_epochs, 1), eta_min=stage2_lr * 0.01,
    )
    # Resuming mid-Stage-2 (a genuine pause/continue, not finetune_from_best
    # and not Stage 2 just starting fresh after Stage 1 completed in this
    # same run) needs the ACTUAL optimizer/scheduler state restored, not
    # fresh ones. Confirmed bug: without this, every pause/resume discarded
    # Adam's accumulated momentum and restarted the LR decay cycle from the
    # top -- the model got hit with close to full-strength LR again right
    # after it had carefully decayed down, causing flat/stalled epochs right
    # after every resume that looked like plateauing but was actually this.
    # _save_checkpoint already stores optimizer_state/scheduler_state for
    # exactly this purpose; only the resume path was never reading them back.
    if resumed_ckpt is not None and start_stage == 2 and start_epoch > 0:
        if resumed_ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(resumed_ckpt["optimizer_state"])
        if resumed_ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(resumed_ckpt["scheduler_state"])
        if progress_cb:
            progress_cb("Restored optimizer + scheduler state from checkpoint (continuing LR decay, not restarting it)")

    # finetune_from_best resets Adam's momentum/variance state to zero even
    # though the model weights are already good, causing a real temporary
    # dip before it finds its footing again (observed: a real run climbed
    # monotonically 0.102->0.107->0.113->0.114 over 4 epochs without yet
    # catching back up to the seeded starting best -- genuinely recovering,
    # just needed more than config.EARLY_STOP_PATIENCE's 4 epochs to do it).
    effective_patience = finetune_patience if finetune_patience is not None else config.EARLY_STOP_PATIENCE
    patience_counter = 0
    n_batches = len(train_loader)
    for epoch in range(start_epoch if start_stage == 2 else 0, stage2_epoch_ceiling):
        t0 = time.time()
        optimizer.zero_grad()
        for i, (patches, masks) in enumerate(train_loader):
            patches, masks = patches.to(device), masks.to(device)
            logits = model(patches)
            loss = criterion(logits, masks) / config.GRAD_ACCUM_STEPS
            loss.backward()
            if (i + 1) % config.GRAD_ACCUM_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
            if progress_cb and (i + 1) % config.BATCH_LOG_INTERVAL == 0:
                batch_elapsed = time.time() - t0
                rate = (i + 1) / batch_elapsed
                eta = (n_batches - i - 1) / rate if rate > 0 else 0
                progress_cb(f"  Stage 2 epoch {epoch + 1}/{stage2_epoch_ceiling} "
                            f"— batch {i + 1}/{n_batches} | loss={loss.item():.4f} "
                            f"| {batch_elapsed:.0f}s elapsed | ETA {eta:.0f}s this epoch")
        scheduler.step()

        val_loss, val_miou = _validate(model, val_loader, criterion, device)
        improved = val_miou > best_miou
        best_miou = max(best_miou, val_miou)
        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]
        msg = (f"Stage 2/2 (fine-tune) — Epoch {epoch + 1}/{stage2_epoch_ceiling} "
               f"| val_loss={val_loss:.4f} | val_mIoU={val_miou:.4f} | best={best_miou:.4f} "
               f"| lr={current_lr:.2e} | {elapsed:.0f}s")
        print(msg)
        if progress_cb:
            progress_cb(msg)
        _log_epoch_csv(2, epoch, val_loss, val_miou, best_miou, current_lr, elapsed)
        _save_checkpoint(model, optimizer, scheduler, epoch, 2, best_miou, config.RESUME_STATE)

        if improved:
            patience_counter = 0
            torch.save(model.state_dict(), config.UNET_WEIGHTS)
        else:
            patience_counter += 1
            if patience_counter >= effective_patience:
                if progress_cb:
                    progress_cb(f"Early stopping — no val_mIoU improvement for {effective_patience} epochs")
                break

    if not config.UNET_WEIGHTS.exists():
        torch.save(model.state_dict(), config.UNET_WEIGHTS)

    if progress_cb:
        progress_cb(f"Training complete. Best validation mIoU: {best_miou:.4f}")
    return {"best_miou": best_miou}


if __name__ == "__main__":
    train()
