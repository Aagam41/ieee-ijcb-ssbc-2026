"""Loss functions for the semi-supervised sclera segmentation pipeline.

Composite supervised loss (Eq. 7 of the paper):
    Ls = LCEL * (λ1 + λ2 * LBAL) + λ3 * LDL + λ4 * LSL
where λ3 = 1 - α and λ4 = α, with α = epoch / total_epochs (capped at 1).

`SupervisedComposite` can return either just the scalar total or a 5-tuple
of (total, ce_term, boundary_term, dice_term, surface_term) when
`return_components=True`, used by the metrics logger.

The "ce_term" we report is the *unweighted* CE part LCEL (averaged over the
fused output and 7 side maps), so the four reported components sum to a
weighted total that matches the optimizer's loss.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt as edt


# ---------------------------------------------------------------------------
# Supervised primitives
# ---------------------------------------------------------------------------
def binary_cross_entropy_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target.float())


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    t = target.float()
    inter = (probs * t).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def boundary_aware_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    t = target.float()
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                      dtype=t.dtype, device=t.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(t, kx, padding=1)
    gy = F.conv2d(t, ky, padding=1)
    edges = (gx.abs() + gy.abs()).clamp(0, 1)
    w = 1.0 + 5.0 * edges
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    return (w * bce).mean()


def _signed_distance_map(mask_np: np.ndarray) -> np.ndarray:
    pos_mask = mask_np.astype(bool)
    if pos_mask.any() and (~pos_mask).any():
        outer = edt(~pos_mask)
        inner = edt(pos_mask)
        return outer - inner
    return np.zeros_like(mask_np, dtype=np.float32)


def surface_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    target_np = target.detach().cpu().numpy()
    sdm = np.stack([_signed_distance_map(m[0]) for m in target_np], axis=0)
    sdm_t = torch.from_numpy(sdm).to(logits.device, logits.dtype).unsqueeze(1)
    return (probs * sdm_t).mean()


# ---------------------------------------------------------------------------
# Composite supervised loss
# ---------------------------------------------------------------------------
class SupervisedComposite(nn.Module):
    """Implements Eq. (7) with deep supervision over fused + 7 side maps."""

    def __init__(self, lambda1: float = 1.0, lambda2: float = 1.0):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2

    @staticmethod
    def _alpha(epoch: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return min(1.0, max(0.0, epoch / total))

    def forward(self, logits_fuse: torch.Tensor, side_logits, target: torch.Tensor,
                epoch: int, total_epochs: int, return_components: bool = False):
        """If return_components=True, returns
            (total, ce_mean, boundary_mean, dice_mean, surface_mean)
        each averaged over (fused + side maps). Else returns total only.
        """
        alpha = self._alpha(epoch, total_epochs)
        lam3 = 1.0 - alpha
        lam4 = alpha

        # Per-map components
        def per_map(logit):
            ce = binary_cross_entropy_loss(logit, target)
            ba = boundary_aware_loss(logit, target)
            dl = dice_loss(logit, target)
            if lam4 > 0:
                sl = surface_loss(logit, target)
            else:
                sl = torch.tensor(0.0, device=logit.device, dtype=logit.dtype)
            # Per-map composite for the optimizer
            composite = ce * (self.lambda1 + self.lambda2 * ba) + lam3 * dl + lam4 * sl
            return composite, ce, ba, dl, sl

        all_logits = [logits_fuse] + list(side_logits)
        comps = [per_map(L) for L in all_logits]

        total = sum(c[0] for c in comps) / len(comps)

        if not return_components:
            return total

        ce_mean = sum(c[1] for c in comps) / len(comps)
        ba_mean = sum(c[2] for c in comps) / len(comps)
        dl_mean = sum(c[3] for c in comps) / len(comps)
        sl_mean = sum(c[4] for c in comps) / len(comps)
        return total, ce_mean, ba_mean, dl_mean, sl_mean


# ---------------------------------------------------------------------------
# Unsupervised consistency loss
# ---------------------------------------------------------------------------
def consistency_l2(probs: torch.Tensor, guessed: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(probs, guessed.detach())
