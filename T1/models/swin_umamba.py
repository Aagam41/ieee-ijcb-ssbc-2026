"""
Swin Transformer backbone wrapper.

Loads a Swin Transformer encoder via `timm` and exposes a uniform interface:
    forward(x) -> list of 4 feature maps at strides 4, 8, 16, 32.

`channels` returns the channel count at each stage so downstream
modules can size themselves correctly.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _load_swin_encoder(variant: str, pretrained: bool, image_size: int = 512) -> tuple[nn.Module, list[int]]:
    import timm

    name_map = {
        "tiny":  "swin_tiny_patch4_window7_224",
        "small": "swin_small_patch4_window7_224",
        "base":  "swin_base_patch4_window7_224",
    }
    name = name_map.get(variant, name_map["tiny"])
    model = timm.create_model(
        name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3),
        img_size=image_size,
    )
    channels = list(model.feature_info.channels())
    return model, channels


class SwinEncoder(nn.Module):
    """Swin Transformer encoder wrapper (pure Swin, no Mamba)."""

    def __init__(self, variant: str = "tiny", pretrained: bool = True, image_size: int = 512) -> None:
        super().__init__()
        self.encoder, self._channels = _load_swin_encoder(variant, pretrained, image_size)

    @property
    def channels(self) -> list[int]:
        return list(self._channels)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats: Any = self.encoder(x)
        out: list[torch.Tensor] = []
        for f in feats:
            if f.ndim == 4 and f.shape[1] != self._channels[len(out)]:
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)
        return out
