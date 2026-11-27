"""
End-to-end promptable sclera segmentation model.

           ┌─────────────────────────────────────────────────────────┐
image ────►│ (optional MuRF) ► Swin encoder ► f1..f4                │
           └────────────────────┬─────────────────────────────────┬──────┘
                                │ skips                           │
                                ▼                                 ▼
                       GSC+FUE per stage              U-Net decoder bottom-up
                                                                  │
text  ────► BiomedCLIP ──┐                                        │
                           ├─► PromptGuidedModulation at configured stages
box,pts ─► SAM PE   ──────┘                                        │
                                                                  ▼
                                                          1x1 conv → mask
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion import PromptGuidedModulation
from .modules import GSCFUEBlock
from .murf import MuRFWrapper
from .prompt_encoder import SAMPromptEncoder
from .swin_umamba import SwinEncoder
from .text_encoder import TextEncoder


@dataclass
class ModelConfig:
    backbone: str = "swin"
    swin_variant: str = "tiny"
    pretrained: bool = True
    use_gsc_fue: bool = True
    use_murf: bool = False
    murf_scales: tuple[int, ...] = (384, 512, 768)
    text_encoder: str = "biomedclip"
    text_freeze: bool = True
    sam_checkpoint: str | None = None
    fusion_n_layers: int = 2
    fusion_n_heads: int = 8
    decoder_stages: tuple[int, ...] = (2, 3)   # 0 is highest-res skip
    fusion_pool_size: int = 8                 # spatial pooling for SAM-style self-attn
    embed_dim: int = 256
    image_size: int = 512


class _DecoderBlock(nn.Module):
    """Up + concat-skip + double conv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # In rare cases (odd input dims) the up-sampled tensor may be off-by-one
        # vs the skip. Resize to match.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ScleraVLMSegmenter(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # ---- backbone ---------------------------------------------------
        encoder = SwinEncoder(
            variant=cfg.swin_variant, pretrained=cfg.pretrained,
            image_size=cfg.image_size,
        )
        if cfg.use_murf:
            self.encoder = MuRFWrapper(
                encoder, scales=list(cfg.murf_scales), base_scale=cfg.image_size
            )
        else:
            self.encoder = encoder
        self.encoder_channels = encoder.channels   # always available on the inner

        # ---- skip refinement (SegMamba 2D) ------------------------------
        if cfg.use_gsc_fue:
            self.skip_refine = nn.ModuleList(
                [GSCFUEBlock(c) for c in self.encoder_channels]
            )
        else:
            self.skip_refine = nn.ModuleList(
                [nn.Identity() for _ in self.encoder_channels]
            )

        # ---- decoder ----------------------------------------------------
        # Build top-down: stage 3 (deepest) -> stage 0 (shallowest).
        c = self.encoder_channels   # e.g. [96, 192, 384, 768]
        self.dec3 = _DecoderBlock(c[3], c[2], c[2])
        self.dec2 = _DecoderBlock(c[2], c[1], c[1])
        self.dec1 = _DecoderBlock(c[1], c[0], c[0])
        # After dec1 we're at stride 4. Upsample 4x with two halve-stride
        # convs to reach full resolution before the head.
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(c[0], c[0] // 2, kernel_size=2, stride=2),
            nn.GroupNorm(8, c[0] // 2),
            nn.GELU(),
            nn.ConvTranspose2d(c[0] // 2, c[0] // 4, kernel_size=2, stride=2),
            nn.GroupNorm(8, c[0] // 4),
            nn.GELU(),
        )
        self.head = nn.Conv2d(c[0] // 4, 1, kernel_size=1)

        # ---- prompt + text + fusion ------------------------------------
        self.prompt_encoder = SAMPromptEncoder(
            sam_checkpoint=cfg.sam_checkpoint,
            embed_dim=cfg.embed_dim,
        )
        self.text_encoder = TextEncoder(
            kind=cfg.text_encoder, out_dim=cfg.embed_dim, freeze=cfg.text_freeze
        )

        # Cross-attn at the stages indicated by cfg.decoder_stages.
        # Stage indices refer to encoder skip indices (0..3).
        self.fusion_modules = nn.ModuleDict()
        for stage in cfg.decoder_stages:
            self.fusion_modules[str(stage)] = PromptGuidedModulation(
                channels=self.encoder_channels[stage],
                prompt_dim=cfg.embed_dim,
                n_heads=cfg.fusion_n_heads,
                n_layers=cfg.fusion_n_layers,
                pool_size=cfg.fusion_pool_size,
            )

    # ------------------------------------------------------------------
    def encode_prompts(
        self,
        texts: list[str],
        boxes: torch.Tensor,
        points: torch.Tensor,
        point_labels: torch.Tensor,
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        text_tokens = self.text_encoder(texts)
        prompt_tokens = self.prompt_encoder(
            boxes=boxes,
            points=points,
            point_labels=point_labels,
            image_size=image_size,
        )
        return text_tokens, prompt_tokens

    # ------------------------------------------------------------------
    def forward(
        self,
        image: torch.Tensor,                # (B, 3, H, W)
        boxes: torch.Tensor,                # (B, 4)
        points: torch.Tensor,               # (B, N, 2)
        point_labels: torch.Tensor,         # (B, N)
        texts: list[str],
    ) -> torch.Tensor:
        H, W = image.shape[-2:]
        feats = self.encoder(image)         # list of 4 maps, stride 4/8/16/32
        # Refine skips.
        feats = [self.skip_refine[i](f) for i, f in enumerate(feats)]

        # Get prompt + text tokens.
        text_tokens, prompt_tokens = self.encode_prompts(
            texts=texts,
            boxes=boxes,
            points=points,
            point_labels=point_labels,
            image_size=(H, W),
        )

        # Decoder.
        f0, f1, f2, f3 = feats
        # Cross-attn at deepest stage (3) before decoding starts.
        if "3" in self.fusion_modules:
            f3 = self.fusion_modules["3"](f3, text_tokens, prompt_tokens)
        x = self.dec3(f3, f2)               # -> stride 16
        if "2" in self.fusion_modules:
            x = self.fusion_modules["2"](x, text_tokens, prompt_tokens)
        x = self.dec2(x, f1)                # -> stride 8
        if "1" in self.fusion_modules:
            x = self.fusion_modules["1"](x, text_tokens, prompt_tokens)
        x = self.dec1(x, f0)                # -> stride 4
        if "0" in self.fusion_modules:
            x = self.fusion_modules["0"](x, text_tokens, prompt_tokens)
        x = self.final_up(x)                # -> stride 1 (or close)
        logits = self.head(x)
        # Ensure full-res output even if strides didn't divide cleanly.
        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(
                logits, size=(H, W), mode="bilinear", align_corners=False
            )
        return logits
