"""
Multi-Resolution Fusion (MuRF) — Zou et al., arXiv 2603.25744.

The paper's pitch: process the same image at multiple resolutions through
a frozen Vision Foundation Model and fuse the resulting features. Low-res
views capture global semantics, high-res views recover fine detail. The
fusion is at *feature* level, not pixel level.

Since the official code wasn't available at time of writing, this is a
faithful reimplementation of the strategy described in the paper:

  for s in scales:
      f_s = VFM( resize(image, s) )
      f_s = upsample( f_s, target_size )
  fused = AttnFuse( {f_s} )

We expose this as a wrapper that takes any backbone module and returns
a backbone-compatible feature map list. Use sparingly — it multiplies
forward cost by len(scales).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MuRFWrapper(nn.Module):
    """Wraps an encoder so its forward pass runs at multiple input scales.

    The wrapped encoder must:
      - accept (B, 3, H, W) input
      - return a list of feature maps [(B, C_i, H_i, W_i), ...] in
        increasing depth order (lowest spatial resolution last).

    The fused output preserves the same shapes as the encoder's output
    at the *base* scale, so downstream decoders don't need to change.
    """

    def __init__(
        self,
        encoder: nn.Module,
        scales: list[int] | None = None,
        base_scale: int = 512,
        fuse: str = "attn",   # "attn" | "mean"
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.scales = scales or [384, 512, 768]
        if base_scale not in self.scales:
            raise ValueError(
                f"base_scale {base_scale} must be one of scales {self.scales}"
            )
        self.base_scale = base_scale
        self.fuse_kind = fuse
        self._fuse_modules: nn.ModuleList | None = None
        # Lazily built once we know how many feature stages the encoder emits.

    @torch.no_grad()
    def _peek_stages(self, x: torch.Tensor) -> list[tuple[int, int, int, int]]:
        feats = self.encoder(x)
        return [tuple(f.shape) for f in feats]

    def _build_fuse(self, stage_channels: list[int]) -> None:
        if self.fuse_kind == "mean":
            self._fuse_modules = nn.ModuleList(
                [_MeanFuse() for _ in stage_channels]
            )
        elif self.fuse_kind == "attn":
            mods = []
            for c in stage_channels:
                mods.append(_AttnFuse(channels=c, n_views=len(self.scales)))
            self._fuse_modules = nn.ModuleList(mods)
        else:
            raise ValueError(self.fuse_kind)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # Run encoder at each scale.
        per_scale_feats: list[list[torch.Tensor]] = []
        for s in self.scales:
            xs = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
            feats = self.encoder(xs)
            per_scale_feats.append(feats)

        # Resample every scale's features to the base-scale's spatial grid.
        base_idx = self.scales.index(self.base_scale)
        target_shapes = [tuple(f.shape[-2:]) for f in per_scale_feats[base_idx]]
        n_stages = len(target_shapes)

        # Lazy fusion module init.
        if self._fuse_modules is None:
            channels = [f.shape[1] for f in per_scale_feats[base_idx]]
            self._build_fuse(channels)
            # Move to the same device as input.
            self._fuse_modules.to(x.device)

        fused: list[torch.Tensor] = []
        for stage in range(n_stages):
            views = []
            tgt_h, tgt_w = target_shapes[stage]
            for s_idx in range(len(self.scales)):
                f = per_scale_feats[s_idx][stage]
                if (f.shape[-2], f.shape[-1]) != (tgt_h, tgt_w):
                    f = F.interpolate(
                        f, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False
                    )
                views.append(f)
            fused.append(self._fuse_modules[stage](views))
        return fused


class _MeanFuse(nn.Module):
    """Trivial baseline: average over views."""

    def forward(self, views: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(views, dim=0).mean(dim=0)


class _AttnFuse(nn.Module):
    """Per-pixel attention over multi-resolution views.

    For each spatial location, compute a softmax over the V views from
    a small score net, and use it to combine them.
    """

    def __init__(self, channels: int, n_views: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv2d(channels * n_views, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, n_views, kernel_size=1),
        )
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, views: list[torch.Tensor]) -> torch.Tensor:
        # views: list of (B, C, H, W) tensors, all same shape.
        cat = torch.cat(views, dim=1)             # (B, V*C, H, W)
        logits = self.score(cat)                  # (B, V, H, W)
        weights = torch.softmax(logits, dim=1)    # over views
        stacked = torch.stack(views, dim=1)       # (B, V, C, H, W)
        weighted = (stacked * weights.unsqueeze(2)).sum(dim=1)  # (B, C, H, W)
        return self.proj(weighted)
