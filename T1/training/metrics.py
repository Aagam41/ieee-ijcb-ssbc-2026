"""
Segmentation metrics: IoU, Dice, Precision, Recall, F1, pixel accuracy.

All functions accept raw logits (no sigmoid) and binary ground truth.
"""

from __future__ import annotations

import torch


def _prep(pred: torch.Tensor, target: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.dtype != torch.bool:
        pred = torch.sigmoid(pred)
        pred = pred > threshold
    target = target > 0.5
    return pred, target


def iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    p, t = _prep(pred, target, threshold)
    dims = tuple(range(1, p.ndim))
    inter = (p & t).sum(dim=dims).float()
    union = (p | t).sum(dim=dims).float()
    return (inter / union.clamp(min=1.0)).mean()


def dice(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    p, t = _prep(pred, target, threshold)
    dims = tuple(range(1, p.ndim))
    inter = (p & t).sum(dim=dims).float()
    p_sum = p.sum(dim=dims).float()
    t_sum = t.sum(dim=dims).float()
    return (2 * inter / (p_sum + t_sum).clamp(min=1.0)).mean()


def precision_recall_f1(
    pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p, t = _prep(pred, target, threshold)
    dims = tuple(range(1, p.ndim))
    tp = (p & t).sum(dim=dims).float()
    fp = (p & ~t).sum(dim=dims).float()
    fn = (~p & t).sum(dim=dims).float()
    prec = tp / (tp + fp).clamp(min=1.0)
    rec = tp / (tp + fn).clamp(min=1.0)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-6)
    return prec.mean(), rec.mean(), f1.mean()


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    p, t = _prep(pred, target, threshold)
    return (p == t).float().mean()


def all_metrics(
    pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5
) -> dict[str, float]:
    p, t = _prep(pred, target, threshold)
    dims = tuple(range(1, p.ndim))
    inter = (p & t).sum(dim=dims).float()
    union = (p | t).sum(dim=dims).float()
    p_sum = p.sum(dim=dims).float()
    t_sum = t.sum(dim=dims).float()
    tp = inter
    fp = (p & ~t).sum(dim=dims).float()
    fn = (~p & t).sum(dim=dims).float()
    prec = tp / (tp + fp).clamp(min=1.0)
    rec = tp / (tp + fn).clamp(min=1.0)
    return {
        "iou": float((inter / union.clamp(min=1.0)).mean()),
        "dice": float((2 * inter / (p_sum + t_sum).clamp(min=1.0)).mean()),
        "precision": float(prec.mean()),
        "recall": float(rec.mean()),
        "f1": float((2 * prec * rec / (prec + rec).clamp(min=1e-6)).mean()),
        "pixel_acc": float((p == t).float().mean()),
    }
