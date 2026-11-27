"""
Loss functions.

- Dice loss: standard region-overlap loss, robust to class imbalance.
- BCE loss: per-pixel binary cross-entropy with logits.
- Boundary loss (Kervadec et al. 2019): distance-transform-weighted
  pixel loss focused on the mask boundary. Helps with the thin
  scleral crescent boundary near the iris.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        # Per-image dice, then mean over batch.
        dims = (1, 2, 3)
        inter = (probs * target).sum(dim=dims)
        union = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BoundaryLoss(nn.Module):
    """Distance-transform-weighted boundary loss.

    For each ground truth mask, precompute a signed distance map (negative
    inside, positive outside). Loss is the integral of `pred * dt` — pushes
    predictions away from the wrong side of the boundary.
    """

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dt = self._compute_dt(target)
        return (probs * dt).mean()

    @staticmethod
    @torch.no_grad()
    def _compute_dt(target: torch.Tensor) -> torch.Tensor:
        """Per-image signed distance transform on CPU, returned to target's device."""
        device = target.device
        t_np = target.detach().cpu().numpy().astype(np.uint8)
        out = np.zeros_like(t_np, dtype=np.float32)
        # Iterate batch+channel.
        for b in range(t_np.shape[0]):
            for c in range(t_np.shape[1]):
                pos = t_np[b, c]
                neg = 1 - pos
                d_pos = distance_transform_edt(neg)   # outside positive
                d_neg = distance_transform_edt(pos)   # inside positive
                # Kervadec et al. 2019 convention: negative inside, positive outside.
                # d_pos = distance to foreground (zero in neg), d_neg = distance to background (zero in pos).
                signed = d_pos - d_neg
                out[b, c] = signed
        return torch.from_numpy(out).to(device)


class CombinedSegLoss(nn.Module):
    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        boundary_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.boundary = BoundaryLoss()
        self.dw = dice_weight
        self.bw = bce_weight
        self.bdw = boundary_weight

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        l_dice = self.dice(logits, target)
        l_bce = self.bce(logits, target)
        l_b = (
            self.boundary(logits, target)
            if self.bdw > 0
            else torch.zeros((), device=logits.device)
        )
        total = self.dw * l_dice + self.bw * l_bce + self.bdw * l_b
        return total, {"dice": l_dice.detach(), "bce": l_bce.detach(), "boundary": l_b.detach()}
