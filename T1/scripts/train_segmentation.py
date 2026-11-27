"""
Train the sclera VLM segmentation model with an input data folder.

Supports two data modes:
  --mode adapted : loads pre-processed .pt files from data_adapt.py
  --mode raw     : loads raw images/masks (applies full augmentation)

Usage:
    # Adapted data (fastest — no I/O or distance transform during training)
    python scripts/train_segmentation.py \
        --mode adapted \
        --data-root /path/to/adapted_data \
        --splits /path/to/splits \
        --config configs/default.yaml \
        --output-dir runs/my_experiment

    # Raw data (full spatial augmentation)
    python scripts/train_segmentation.py \
        --mode raw \
        --data-root /path/to/datasets \
        --splits /path/to/splits \
        --config configs/default.yaml \
        --output-dir runs/my_experiment

Output structure:
    <output-dir>/
        checkpoints/
            last.pt
            best.pt
        logs/
            experiment_meta.csv   — one-shot run metadata
            metrics.csv           — per-epoch losses + val scores
            system.csv            — per-epoch CPU/RAM/GPU
            timing.csv            — per-epoch wall-clock
        tb/                       — TensorBoard scalars
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data import (
    ConcatScleraDataset,
    build_dataset,
    build_transforms,
    collate_samples,
    derive_points_inside_box,
    split_indices,
)
from data.datasets import _load_image, _load_mask
from data.preprocessing import derive_box_from_mask, derive_negative_points_from_mask, derive_points_from_mask
from models import ModelConfig, ScleraSAMSegmenter, ScleraVLMSegmenter
from training.losses import CombinedSegLoss
from training.metrics import all_metrics
from utils import (
    CSVLogger as LegacyCSVLogger,
    METRICS_FIELDS as LEGACY_METRICS_FIELDS,
    SYSTEM_FIELDS as LEGACY_SYSTEM_FIELDS,
    TIMING_FIELDS as LEGACY_TIMING_FIELDS,
    SystemMonitor,
    atomic_save,
    make_checkpoint,
    restore_checkpoint,
    seed_everything,
)
from utils.experiment_logger import (
    CSVLogger,
    META_FIELDS,
    METRICS_FIELDS,
    SYSTEM_FIELDS,
    TIMING_FIELDS,
    collect_system_metadata,
    finalize_meta_logger,
    init_meta_logger,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train sclera VLM segmentation model.")
    p.add_argument("--mode", choices=["adapted", "raw"], default="adapted",
                    help="Data loading mode.")
    p.add_argument("--data-root", required=True,
                    help="Root folder with data (adapted .pt files or raw datasets).")
    p.add_argument("--splits", required=True,
                    help="Folder with train.json / val.json from make_splits.py.")
    p.add_argument("--config", required=True, help="YAML config file.")
    p.add_argument("--model-type", default="vlm", choices=["vlm", "sam"],
                    help="Model architecture: vlm (Swin+GSC+FUE) or sam (SAM ViT + mask decoder)")
    p.add_argument("--output-dir", default="runs/segmentation",
                    help="Output directory for checkpoints and logs.")
    p.add_argument("--resume", default=None,
                    help="Explicit checkpoint path to resume from.")
    p.add_argument("--no-resume", action="store_true",
                    help="Force fresh start even if last.pt exists.")
    p.add_argument("--device", default="cuda",
                    help="Device (cuda or cpu).")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ===================== Dataset classes =====================

class AdaptedDataset(Dataset):
    """Loads pre-processed .pt files from data_adapt.py.

    Images are [0,1] float tensors — training applies normalisation
    (no spatial augment since box/points are pre-computed).
    """

    def __init__(
        self,
        samples: list[dict[str, Any]],
        image_size: int = 512,
        augment: bool = True,
    ) -> None:
        self.samples = samples
        self.augment = augment
        self.image_size = image_size
        self.normalize = self._build_normalize()

    @staticmethod
    def _build_normalize():
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        return A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

    def _apply_color_aug(self, img: np.ndarray) -> np.ndarray:
        """Lightweight colour augmentation (no spatial)."""
        if not self.augment:
            return img
        import albumentations as A
        aug = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.3),
            A.GaussNoise(p=0.2),
        ])
        return aug(image=img)["image"]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        pt = torch.load(s["pt_path"], map_location="cpu", weights_only=True)

        img = pt["image"]                          # 3xHxW float [0,1]
        mask = pt["mask"]                           # 1xHxW float {0,1}
        box = pt["box"]                             # 4,
        points = pt["points"]                       # max_points x 2
        point_labels = pt["point_labels"]            # max_points,

        # Colour augment on numpy (no spatial).
        if self.augment:
            img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img_np = self._apply_color_aug(img_np)
            img = torch.from_numpy(img_np.transpose(2, 0, 1).astype(np.float32) / 255.0)

        # Normalise.
        img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img_norm = self.normalize(image=img_np)["image"]

        return {
            "image": img_norm,
            "mask": mask,
            "box": box,
            "points": points,
            "point_labels": point_labels,
            "text": s.get("text", "sclera region of the human eye, the white area surrounding the iris"),
            "image_path": s.get("image_path", ""),
        }


class RawDataset(Dataset):
    """Loads raw images + masks directly (full spatial augmentation)."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        data_root: str,
        image_size: int = 512,
        text_template: str = "sclera region of the human eye, the white area surrounding the iris",
        augment: bool = True,
        max_points: int = 4,
    ) -> None:
        self.samples = samples
        self.data_root = data_root
        self.image_size = image_size
        self.text_template = text_template
        self.augment = augment
        self.max_points = max_points
        self.transforms = build_transforms(image_size=image_size, augment=augment)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        if "image_path" in s and "mask_path" in s:
            img_path = s["image_path"]
            mask_path = s["mask_path"]
        else:
            # Build path from dataset + uid.
            ds_root = Path(self.data_root) / s["dataset"]
            img_path = str(ds_root / s.get("image_relative", ""))
            mask_path = str(ds_root / s.get("mask_relative", ""))

        img = _load_image(img_path)
        mask_arr = _load_mask(mask_path)

        out = self.transforms(image=img, mask=mask_arr)
        img_t = out["image"]
        mask_t = out["mask"].float()
        if mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)

        mask_np = mask_t.squeeze(0).cpu().numpy().astype(np.uint8)
        box = derive_box_from_mask(mask_np)
        if box is None:
            H, W = mask_np.shape
            box = [0, 0, W - 1, H - 1]

        n_pos = self.max_points // 2
        pos_pts = derive_points_from_mask(mask_np, max_points=n_pos)
        neg_pts = derive_negative_points_from_mask(mask_np, n_neg=n_pos)

        all_pts = pos_pts + neg_pts
        all_labels = [1.0] * len(pos_pts) + [0.0] * len(neg_pts)

        pts_arr = np.full((self.max_points, 2), -1, dtype=np.float32)
        labels = np.full((self.max_points,), -1, dtype=np.float32)
        for i, (x, y) in enumerate(all_pts):
            if i >= self.max_points:
                break
            pts_arr[i] = [x, y]
            labels[i] = all_labels[i]

        return {
            "image": img_t,
            "mask": mask_t,
            "box": torch.tensor(box, dtype=torch.float32),
            "points": torch.from_numpy(pts_arr),
            "point_labels": torch.from_numpy(labels),
            "text": self.text_template,
            "image_path": img_path,
        }


def collate_adapted(batch: list[dict]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "box": torch.stack([b["box"] for b in batch]),
        "points": torch.stack([b["points"] for b in batch]),
        "point_labels": torch.stack([b["point_labels"] for b in batch]),
        "text": [b["text"] for b in batch],
        "image_path": [b["image_path"] for b in batch],
    }


# ===================== Build model =====================

def build_model(cfg: dict, model_type: str = "vlm") -> nn.Module:
    if model_type == "sam":
        return ScleraSAMSegmenter(
            sam_checkpoint=cfg["model"].get("sam_checkpoint", "checkpoints/sam_vit_b.pth"),
            text_encoder=cfg["model"].get("text_encoder", "biomedclip"),
            text_freeze=cfg["model"].get("text_freeze", True),
            freeze_image_encoder=True,
        )
    mcfg = ModelConfig(
        backbone=cfg["model"]["backbone"],
        swin_variant=cfg["model"]["swin_variant"],
        pretrained=cfg["model"]["pretrained"],
        use_gsc_fue=cfg["model"]["use_gsc_fue"],
        use_murf=cfg["model"]["use_murf"],
        murf_scales=tuple(cfg["model"]["murf_scales"]),
        text_encoder=cfg["model"]["text_encoder"],
        text_freeze=cfg["model"]["text_freeze"],
        sam_checkpoint=cfg["model"].get("sam_checkpoint"),
        fusion_n_layers=cfg["model"]["fusion"]["n_layers"],
        fusion_n_heads=cfg["model"]["fusion"]["n_heads"],
        fusion_pool_size=cfg["model"]["fusion"].get("pool_size", 8),
        decoder_stages=tuple(cfg["model"]["fusion"]["decoder_stages"]),
        image_size=cfg["data"]["image_size"],
    )
    return ScleraVLMSegmenter(mcfg)


def build_optim_sched(
    model: torch.nn.Module, cfg: dict, n_steps_per_epoch: int
) -> tuple[torch.optim.Optimizer, Any]:
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    total_steps = cfg["train"]["epochs"] * max(1, n_steps_per_epoch)
    warmup_steps = cfg["train"]["warmup_epochs"] * max(1, n_steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    return optim, scheduler


def maybe_perturb_box(
    gt_boxes: torch.Tensor,
    gt_points: torch.Tensor,
    gt_point_labels: torch.Tensor,
    image_shape: tuple[int, int],
    p_gt: float,
    n_points: int = 4,
    n_pos: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if p_gt >= 1.0:
        return gt_boxes, gt_points, gt_point_labels
    H, W = image_shape
    nb = gt_boxes.clone()
    np_ = gt_points.clone()
    nl = gt_point_labels.clone()
    for i in range(gt_boxes.shape[0]):
        if torch.rand(()).item() < p_gt:
            continue
        x0, y0, x1, y1 = gt_boxes[i].tolist()
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        dx0 = (torch.randn(()).item() * 0.10) * w
        dy0 = (torch.randn(()).item() * 0.10) * h
        dx1 = (torch.randn(()).item() * 0.10) * w
        dy1 = (torch.randn(()).item() * 0.10) * h
        nx0 = max(0.0, min(W - 2, x0 + dx0))
        ny0 = max(0.0, min(H - 2, y0 + dy0))
        nx1 = max(nx0 + 1, min(W - 1, x1 + dx1))
        ny1 = max(ny0 + 1, min(H - 1, y1 + dy1))
        nb[i] = torch.tensor([nx0, ny0, nx1, ny1])
        # Regenerate positive points from perturbed box.
        pts = derive_points_inside_box([nx0, ny0, nx1, ny1], n_points=n_pos)
        # Keep original GT negative points.
        neg_mask = gt_point_labels[i] == 0.0
        neg_list = [
            (float(gt_points[i, j, 0]), float(gt_points[i, j, 1]))
            for j in range(gt_points.shape[1]) if neg_mask[j]
        ]
        for j in range(np_.shape[1]):
            if j < n_pos:
                if j < len(pts):
                    np_[i, j, 0] = float(pts[j][0])
                    np_[i, j, 1] = float(pts[j][1])
                    nl[i, j] = 1.0
                else:
                    np_[i, j, :] = -1.0
                    nl[i, j] = -1.0
            else:
                n_idx = j - n_pos
                if n_idx < len(neg_list):
                    np_[i, j, 0] = neg_list[n_idx][0]
                    np_[i, j, 1] = neg_list[n_idx][1]
                    nl[i, j] = 0.0
                else:
                    np_[i, j, :] = -1.0
                    nl[i, j] = -1.0
    return nb, np_, nl


def maybe_perturb_points(
    points: torch.Tensor,
    point_labels: torch.Tensor,
    image_shape: tuple[int, int],
    jitter_std: float = 20.0,
    dropout_prob: float = 0.15,
    n_pos: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply point jitter and dropout during training so the model cannot
    rely on points always being at distance-transform peaks.

    - Jitter: add Gaussian noise to positive point positions, clamped
      to image bounds.
    - Dropout: randomly set some point labels to -1 (padding), but
      always keep at least one point of each type (pos/neg).

    Returns perturbed (points, point_labels).
    """
    if jitter_std <= 0 and dropout_prob <= 0:
        return points, point_labels

    H, W = image_shape
    p = points.clone()
    pl = point_labels.clone()

    # --- Jitter: shift positive points ---
    if jitter_std > 0:
        pos_mask = pl == 1.0
        if pos_mask.any():
            noise = torch.randn_like(p[pos_mask]) * jitter_std
            p[pos_mask] = p[pos_mask] + noise
            p[pos_mask] = torch.clamp(p[pos_mask], 0.0, float(W - 1))

    # --- Dropout: randomly drop points ---
    if dropout_prob > 0:
        # Never drop the first pos/neg slots (guarantee at least one each).
        keep_first_pos = n_pos > 0
        keep_first_neg = pl.shape[1] > n_pos

        for i in range(pl.shape[0]):  # per sample in batch
            drop = torch.rand(pl.shape[1], device=pl.device) < dropout_prob
            # Protect first positive slot.
            if keep_first_pos:
                drop[0] = False
            # Protect first negative slot.
            if keep_first_neg:
                drop[n_pos] = False
            # After protecting, apply drop.
            for j in range(pl.shape[1]):
                if drop[j] and pl[i, j] >= 0:
                    p[i, j, 0] = -1.0
                    p[i, j, 1] = -1.0
                    pl[i, j] = -1.0

    return p, pl


def point_consistency_loss(
    logits: torch.Tensor,
    points: torch.Tensor,
    point_labels: torch.Tensor,
) -> torch.Tensor:
    """
    Auxiliary loss that penalises the model for ignoring SAM prompt points.

    For each non-padding point, compute BCE between the predicted probability
    at that location and the expected value (1.0 for positive, 0.0 for negative).
    This directly enforces that the model attends to its prompt conditioning.
    """
    B, _, H, W = logits.shape
    probs = torch.sigmoid(logits)  # (B, 1, H, W)
    loss = 0.0
    count = 0
    for b in range(B):
        for j in range(points.shape[1]):
            lbl = point_labels[b, j]
            if lbl < 0:
                continue
            x = int(round(float(points[b, j, 0])))
            y = int(round(float(points[b, j, 1])))
            x = max(0, min(x, W - 1))
            y = max(0, min(y, H - 1))
            pred = probs[b, 0, y, x]
            target = lbl  # 1.0 for positive, 0.0 for negative
            loss += torch.nn.functional.binary_cross_entropy(
                pred.view(1), target.view(1)
            )
            count += 1
    return loss / max(1, count)


def gt_box_probability(epoch: int, cfg: dict) -> float:
    p_start = cfg["prompts"]["gt_box_prob_start"]
    p_end = cfg["prompts"]["gt_box_prob_end"]
    warmup = cfg["prompts"]["train_yolo_warmup_epochs"]
    if warmup <= 0 or epoch >= warmup:
        return p_end
    return p_start + (p_end - p_start) * (epoch / warmup)


def train_one_epoch(
    model, loader, optim, scheduler, loss_fn, device, cfg, epoch, p_gt
) -> dict[str, float]:
    model.train()
    sums = {"total_loss": 0.0, "dice_loss": 0.0, "bce_loss": 0.0, "boundary_loss": 0.0, "point_consistency": 0.0}
    n = 0
    pbar = tqdm(loader, desc=f"epoch {epoch} train", leave=False)
    for batch in pbar:
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        box = batch["box"].to(device, non_blocking=True)
        pts = batch["points"].to(device, non_blocking=True)
        lbl = batch["point_labels"].to(device, non_blocking=True)
        text = batch["text"]

        box, pts, lbl = maybe_perturb_box(
            box, pts, lbl, image.shape[-2:], p_gt,
            n_points=cfg.get("prompts", {}).get("n_points", 4),
        )
        pts, lbl = maybe_perturb_points(
            pts, lbl, image.shape[-2:],
            jitter_std=cfg.get("prompts", {}).get("point_jitter_std", 20.0),
            dropout_prob=cfg.get("prompts", {}).get("point_dropout_prob", 0.15),
            n_pos=cfg.get("prompts", {}).get("n_points", 4) // 2,
        )
        box, pts, lbl = box.to(device), pts.to(device), lbl.to(device)

        optim.zero_grad(set_to_none=True)
        logits = model(image=image, boxes=box, points=pts,
                       point_labels=lbl, texts=text)
        loss, parts = loss_fn(logits, mask)

        # Point-consistency auxiliary loss — forces model to attend to SAM prompts.
        pc_weight = cfg.get("prompts", {}).get("point_consistency_weight", 0.0)
        if pc_weight > 0:
            pc_loss = point_consistency_loss(logits, pts, lbl)
            loss = loss + pc_weight * pc_loss
            parts["point_consistency"] = float(pc_loss)
        else:
            parts["point_consistency"] = 0.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        optim.step()
        scheduler.step()

        sums["total_loss"] += float(loss)
        sums["dice_loss"] += float(parts["dice"])
        sums["bce_loss"] += float(parts["bce"])
        sums["boundary_loss"] += float(parts["boundary"])
        sums["point_consistency"] += float(parts["point_consistency"])
        n += 1
        pbar.set_postfix(loss=f"{float(loss):.4f}", lr=f"{optim.param_groups[0]['lr']:.2e}")

    out = {k: v / max(1, n) for k, v in sums.items()}
    out["n_steps"] = n
    out["lr"] = optim.param_groups[0]["lr"]
    out["p_gt_box"] = p_gt
    return out


@torch.no_grad()
def validate(model, loader, device, loss_fn, epoch) -> dict[str, float]:
    model.eval()
    loss_sums = {"total_loss": 0.0, "dice_loss": 0.0, "bce_loss": 0.0, "boundary_loss": 0.0}
    metric_sums: dict[str, float] = {}
    n_images = 0
    n_steps = 0
    for batch in tqdm(loader, desc=f"epoch {epoch} val", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        box = batch["box"].to(device, non_blocking=True)
        pts = batch["points"].to(device, non_blocking=True)
        lbl = batch["point_labels"].to(device, non_blocking=True)
        text = batch["text"]
        logits = model(image=image, boxes=box, points=pts,
                       point_labels=lbl, texts=text)
        loss, parts = loss_fn(logits, mask)
        bsz = image.shape[0]
        loss_sums["total_loss"] += float(loss) * bsz
        loss_sums["dice_loss"] += float(parts["dice"]) * bsz
        loss_sums["bce_loss"] += float(parts["bce"]) * bsz
        loss_sums["boundary_loss"] += float(parts["boundary"]) * bsz
        m = all_metrics(logits, mask)
        for k, v in m.items():
            metric_sums[k] = metric_sums.get(k, 0.0) + v * bsz
        n_images += bsz
        n_steps += 1

    out: dict[str, float] = {}
    for k, v in loss_sums.items():
        out[k] = v / max(1, n_images)
    for k, v in metric_sums.items():
        key = "dice_score" if k == "dice" else k
        out[key] = v / max(1, n_images)
    out["n_steps"] = n_steps
    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["experiment"]["seed"])

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")

    # ---- output dirs ------------------------------------------------
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    tb_dir = out_dir / "tb"
    for d in (ckpt_dir, log_dir, tb_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- data -------------------------------------------------------
    with open(Path(args.splits) / "train.json") as f:
        train_samples = json.load(f)
    with open(Path(args.splits) / "val.json") as f:
        val_samples = json.load(f)
    print(f"Train: {len(train_samples)}  Val: {len(val_samples)} samples")

    if args.mode == "adapted" and train_samples:
        if "pt_path" not in train_samples[0]:
            raise KeyError(
                "Split JSON entries are missing 'pt_path'. "
                "Either:\n"
                "  1. Run make_splits.py with --mode adapted, OR\n"
                "  2. Use --mode raw with train_segmentation.py"
            )

    if args.mode == "adapted":
        ds_train = AdaptedDataset(
            train_samples, image_size=cfg["data"]["image_size"], augment=cfg["data"]["augment"],
        )
        ds_val = AdaptedDataset(
            val_samples, image_size=cfg["data"]["image_size"], augment=False,
        )
        collate_fn = collate_adapted
    else:
        train_root = str(Path(args.data_root) if not cfg.get("data", {}).get("roots") else "")
        ds_train = RawDataset(
            train_samples, data_root=args.data_root,
            image_size=cfg["data"]["image_size"],
            text_template=cfg["prompts"]["text_template"],
            augment=True,
            max_points=cfg["prompts"].get("n_points", 4),
        )
        ds_val = RawDataset(
            val_samples, data_root=args.data_root,
            image_size=cfg["data"]["image_size"],
            text_template=cfg["prompts"]["text_template"],
            augment=False,
            max_points=cfg["prompts"].get("n_points", 4),
        )
        collate_fn = collate_adapted

    train_loader = DataLoader(
        ds_train, batch_size=cfg["data"]["batch_size"], shuffle=True,
        num_workers=cfg["data"]["num_workers"], collate_fn=collate_fn,
        pin_memory=device.type == "cuda", drop_last=True,
    )
    val_loader = DataLoader(
        ds_val, batch_size=cfg["data"]["batch_size"], shuffle=False,
        num_workers=cfg["data"]["num_workers"], collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    # ---- model + optim ---------------------------------------------
    model = build_model(cfg, args.model_type).to(device)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {n_train_params/1e6:.2f}M trainable params, "
          f"type = {args.model_type}")
    optim, scheduler = build_optim_sched(model, cfg, len(train_loader))
    loss_fn = CombinedSegLoss(
        dice_weight=cfg["loss"]["dice_weight"],
        bce_weight=cfg["loss"]["bce_weight"],
        boundary_weight=cfg["loss"]["boundary_weight"],
    )

    # ---- resume -----------------------------------------------------
    last_ckpt_path = ckpt_dir / "last.pt"
    start_epoch = 0
    best_metric = 0.0
    best_epoch = 0
    run_id: str | None = None

    resume_path: Path | None = None
    if not args.no_resume:
        if args.resume:
            resume_path = Path(args.resume)
        elif last_ckpt_path.exists():
            resume_path = last_ckpt_path

    if resume_path is not None and resume_path.exists():
        print(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        info = restore_checkpoint(ckpt, model, optim, scheduler)
        start_epoch = info["epoch"] + 1
        best_metric = info["best_metric"]
        run_id = info["run_id"]
        print(f"  resumed at epoch {start_epoch}, best_metric={best_metric:.4f}, "
              f"run_id={run_id}")
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Starting new run, run_id={run_id}")

    if start_epoch >= cfg["train"]["epochs"]:
        print(f"Already trained for {start_epoch} epochs >= "
              f"{cfg['train']['epochs']} target. Nothing to do.")
        return

    # ---- meta data --------------------------------------------------
    meta = collect_system_metadata(cfg)
    meta["n_train_samples"] = len(train_samples)
    meta["n_val_samples"] = len(val_samples)
    meta_log = init_meta_logger(log_dir, run_id, meta)

    # ---- CSV loggers + TB ------------------------------------------
    metrics_csv = CSVLogger(log_dir / "metrics.csv", METRICS_FIELDS)
    system_csv = CSVLogger(log_dir / "system.csv", SYSTEM_FIELDS)
    timing_csv = CSVLogger(log_dir / "timing.csv", TIMING_FIELDS)
    writer = SummaryWriter(tb_dir)

    sysmon_interval = float(cfg["experiment"].get("sysmon_interval", 5.0))

    # ---- train loop -------------------------------------------------
    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        epoch_start = time.time()
        epoch_start_iso = datetime.now().isoformat(timespec="seconds")

        sysmon = SystemMonitor(interval=sysmon_interval)
        sysmon.start()

        p_gt = gt_box_probability(epoch, cfg)

        train_start = time.time()
        train_stats = train_one_epoch(
            model, train_loader, optim, scheduler, loss_fn,
            device, cfg, epoch, p_gt,
        )
        train_end = time.time()

        val_stats: dict[str, float] = {}
        if (epoch + 1) % cfg["experiment"]["val_every"] == 0:
            val_start = time.time()
            val_stats = validate(model, val_loader, device, loss_fn, epoch)
            val_end = time.time()
        else:
            val_start = val_end = train_end

        sys_stats = sysmon.stop()

        # ---- save checkpoint -----------------------------------
        save_start = time.time()
        ckpt_state = make_checkpoint(
            model=model, optim=optim, scheduler=scheduler,
            epoch=epoch, best_metric=best_metric, cfg=cfg, run_id=run_id,
        )
        atomic_save(ckpt_state, last_ckpt_path)

        improved = False
        if val_stats and val_stats.get("iou", -1.0) > best_metric:
            best_metric = float(val_stats["iou"])
            best_epoch = epoch
            ckpt_state["best_metric"] = best_metric
            atomic_save(ckpt_state, ckpt_dir / "best.pt")
            improved = True
        save_end = time.time()

        epoch_end = time.time()
        epoch_end_iso = datetime.now().isoformat(timespec="seconds")

        # ---- log -------------------------------------------------
        metrics_row = {
            "run_id": run_id, "epoch": epoch,
            "train_total_loss": train_stats["total_loss"],
            "train_dice_loss": train_stats["dice_loss"],
            "train_bce_loss": train_stats["bce_loss"],
            "train_boundary_loss": train_stats["boundary_loss"],
            "val_total_loss": val_stats.get("total_loss", ""),
            "val_dice_loss": val_stats.get("dice_loss", ""),
            "val_bce_loss": val_stats.get("bce_loss", ""),
            "val_boundary_loss": val_stats.get("boundary_loss", ""),
            "val_iou": val_stats.get("iou", ""),
            "val_dice_score": val_stats.get("dice_score", ""),
            "val_precision": val_stats.get("precision", ""),
            "val_recall": val_stats.get("recall", ""),
            "val_f1": val_stats.get("f1", ""),
            "val_pixel_acc": val_stats.get("pixel_acc", ""),
            "lr": train_stats["lr"],
            "p_gt_box": train_stats["p_gt_box"],
        }
        metrics_csv.append(metrics_row)
        system_csv.append({"run_id": run_id, "epoch": epoch, **sys_stats})
        timing_csv.append({
            "run_id": run_id, "epoch": epoch,
            "epoch_start_iso": epoch_start_iso,
            "epoch_end_iso": epoch_end_iso,
            "epoch_start_unix": epoch_start,
            "epoch_end_unix": epoch_end,
            "total_sec": epoch_end - epoch_start,
            "train_sec": train_end - train_start,
            "val_sec": val_end - val_start,
            "save_sec": save_end - save_start,
            "n_train_steps": train_stats.get("n_steps", 0),
            "n_val_steps": val_stats.get("n_steps", 0),
            "mean_step_sec": (train_end - train_start) / max(1, train_stats.get("n_steps", 1)),
        })

        for k, v in metrics_row.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                writer.add_scalar(f"epoch/{k}", v, epoch)

        flag = "  *NEW BEST*" if improved else ""
        print(
            f"[epoch {epoch}] "
            f"train_loss={train_stats['total_loss']:.4f} "
            f"val_iou={val_stats.get('iou', float('nan')):.4f} "
            f"val_loss={val_stats.get('total_loss', float('nan')):.4f} "
            f"lr={train_stats['lr']:.2e} "
            f"epoch_time={epoch_end - epoch_start:.1f}s{flag}"
        )

    writer.close()

    # ---- finalise meta ----------------------------------------------
    meta_updated = collect_system_metadata(cfg)
    meta_updated["n_train_samples"] = len(train_samples)
    meta_updated["n_val_samples"] = len(val_samples)
    meta_updated["timestamp_end_iso"] = datetime.now().isoformat(timespec="seconds")
    meta_updated["timestamp_end_unix"] = time.time()
    meta_updated["total_runtime_sec"] = epoch_end - (meta.get("timestamp_start_unix", epoch_start))
    meta_updated["best_val_iou"] = best_metric
    meta_updated["best_val_epoch"] = best_epoch if improved else start_epoch
    finalize_meta_logger(meta_log, run_id, log_dir)

    print(f"Done. Best val IoU = {best_metric:.4f}. Logs in {log_dir}.")


if __name__ == "__main__":
    main()
