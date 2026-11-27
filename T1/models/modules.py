"""
2D adaptations of SegMamba's auxiliary modules.

SegMamba (Xing et al., 2024) was designed for 3D volumetric segmentation.
Two of its components, however, are architecture-orthogonal and translate
cleanly to 2D:

- **GSC** (Gated Spatial Convolution): a small two-branch conv block where
  one branch gates the other before a residual fuse. We use it
  before the cross-attention fusion at decoder skip junctions.

- **FUE** (Feature-level Uncertainty Estimation): treats the channel-mean
  activation map as a soft probability and weights skip features by
  (1 - entropy). Suppresses uncertain skips during decoding.

Both are 1:1 ports of the 3D versions in the SegMamba paper, with `Conv3d`
replaced by `Conv2d` and the spatial dimension reduced by one.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GSC2D(nn.Module):
    """Gated Spatial Convolution for 2D features.

    GSC(z) = z + Conv3x3( Conv3x3(z) * Conv1x1(z) )
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act1 = nn.GELU()

        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=1)
        self.act2 = nn.GELU()

        self.norm3 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act3 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.act1(self.conv1(self.norm1(x)))
        b = self.act2(self.conv2(self.norm2(x)))
        gated = a * b
        out = self.act3(self.conv3(self.norm3(gated)))
        return x + out


class FUE2D(nn.Module):
    """Feature-level Uncertainty Estimation.

    Computes a per-pixel uncertainty from the channel-mean activation
    (after sigmoid), and reweights the input by (1 - uncertainty).
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        z = torch.sigmoid(x.mean(dim=1, keepdim=True))           # (B,1,H,W)
        z = z.clamp(self.eps, 1.0 - self.eps)
        u = -z * torch.log(z) - (1 - z) * torch.log(1 - z)        # entropy in (0,ln2]
        u = u / float(torch.log(torch.tensor(2.0)))               # normalise to [0,1]
        return x * (1.0 - u)


class GSCFUEBlock(nn.Module):
    """Convenience: GSC then FUE, for use at skip-connection points."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gsc = GSC2D(channels)
        self.fue = FUE2D()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fue(self.gsc(x))
