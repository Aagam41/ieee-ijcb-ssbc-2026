"""Augmentation pipeline for the SSL framework.

Two families:

1. Domain-specific augmentations (CLAHE + gamma) — applied to *both* labeled
   and unlabeled images (paper §3.2). These vary contrast/brightness without
   moving any pixel, so they leave the segmentation target unchanged.

2. Image-based spatial transformations T (rotation, translation) — applied
   only in the SSL-SS stage and only to unlabeled inputs. Predictions made on
   T(x) are mapped back through T⁻¹ before averaging into a pseudo-label, so
   we need an *invertible* affine that we can reapply to the model's outputs.
"""

from __future__ import annotations
import random
from typing import Tuple
import numpy as np
import cv2
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Domain-specific augmentations (apply to numpy uint8 RGB images)
# ---------------------------------------------------------------------------
def apply_clahe(img: np.ndarray, clip_limit: float, grid_size: int) -> np.ndarray:
    """CLAHE on the luminance channel only — preserves colour."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)],
                     dtype="uint8")
    return cv2.LUT(img, table)


def random_domain_augmentation(img: np.ndarray, cfg) -> np.ndarray:
    """One CLAHE + gamma combo drawn at random from the paper's grid."""
    idx = random.randrange(len(cfg.clahe_clip_limits))
    img = apply_clahe(img, cfg.clahe_clip_limits[idx], cfg.clahe_grid_sizes[idx])
    gamma = random.uniform(cfg.gamma_low, cfg.gamma_high)
    img = apply_gamma(img, gamma)
    return img


# ---------------------------------------------------------------------------
# Spatial T transform (used in SSL-SS)
# ---------------------------------------------------------------------------
class TTransform:
    """Random rigid transform expressible as a 2×3 affine matrix.

    Rotation (±rot_degrees) about the image centre, plus integer-pixel
    translation in both axes (±translate_pixels). The affine is stored so
    that the *exact* inverse can be applied to the model's predictions.
    """

    def __init__(self, rot_deg: float, dx: int, dy: int):
        self.rot_deg = rot_deg
        self.dx = dx
        self.dy = dy

    @classmethod
    def random(cls, cfg) -> "TTransform":
        rot = random.uniform(-cfg.rot_degrees, cfg.rot_degrees) if random.random() < cfg.p_rot else 0.0
        dx = random.randint(-cfg.translate_pixels, cfg.translate_pixels) if random.random() < cfg.p_trans else 0
        dy = random.randint(-cfg.translate_pixels, cfg.translate_pixels) if random.random() < cfg.p_trans else 0
        return cls(rot, dx, dy)

    @classmethod
    def identity(cls) -> "TTransform":
        return cls(0.0, 0, 0)

    # ---- affine grid helpers (for batched torch tensors) ------------------
    def _theta(self, H: int, W: int, inverse: bool) -> torch.Tensor:
        """Build the normalised affine matrix used by F.affine_grid.

        F.affine_grid expects θ such that input pixel = θ · output pixel
        (in normalised coords, i.e. [-1, 1]). So we put the *inverse* of the
        intended forward transform into θ.

        Convention here: the "forward" direction T(x) is the rotation+shift
        applied to the image; the inverse undoes them.
        """
        rad = np.deg2rad(self.rot_deg if not inverse else -self.rot_deg)
        cos, sin = np.cos(rad), np.sin(rad)
        # Translation in pixels → normalised coords
        tx_pix = self.dx if not inverse else -self.dx
        ty_pix = self.dy if not inverse else -self.dy
        tx = -2 * tx_pix / W       # negative because we invert for affine_grid
        ty = -2 * ty_pix / H
        # When applying in inverse direction we need the matrix that maps
        # output→input; since we already negated the angle/translation above,
        # we just build the standard rotation matrix.
        theta = torch.tensor([[cos, -sin, tx],
                              [sin,  cos, ty]], dtype=torch.float32)
        return theta

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply T to a (B, C, H, W) tensor."""
        B, _, H, W = x.shape
        theta = self._theta(H, W, inverse=False).unsqueeze(0).repeat(B, 1, 1).to(x.device)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=False)

    def apply_inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Apply T⁻¹ to a (B, C, H, W) tensor."""
        B, _, H, W = x.shape
        theta = self._theta(H, W, inverse=True).unsqueeze(0).repeat(B, 1, 1).to(x.device)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=False)


# ---------------------------------------------------------------------------
# Tensor / numpy conversion
# ---------------------------------------------------------------------------
def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 H×W×3 → float32 [0, 1] 3×H×W tensor."""
    t = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
    return t


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    """uint8 H×W (0/255) → float32 1×H×W tensor in {0, 1}."""
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    t = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)
    return t
