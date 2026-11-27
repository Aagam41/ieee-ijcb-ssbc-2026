"""
Prompt-guided feature modulation for SAM-style sclera segmentation.

Unlike the old CrossAttnFusion (one-directional spatial→prompt, additive
residual that the model can learn to zero out), this module ensures prompt
tokens ACTIVELY guide feature decoding at every stage:

1. Pool spatial features to a compact grid (e.g. 8×8).
2. Concatenate pooled spatial + text + point-prompt tokens.
3. Run full multi-head SELF-attention across ALL tokens (bidirectional).
4. Upsample the updated pooled-spatial tokens and use them to
   MULTIPLICATIVELY gate the original full-resolution features.

Because the gate is multiplicative (not additive-residual), the model
CANNOT ignore the prompt information — it controls which spatial
features get amplified or suppressed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptGuidedModulation(nn.Module):
    """Prompt-guided feature modulation via pooled self-attention + gating.

    Args:
        channels: decoder feature channels (C).
        prompt_dim: dimension of text/prompt token embeddings.
        n_heads: attention heads.
        n_layers: transformer blocks.
        pool_size: spatial pooling grid size (e.g. 8 = 8×8 = 64 tokens).
    """

    def __init__(
        self,
        channels: int,
        prompt_dim: int,
        n_heads: int = 8,
        n_layers: int = 2,
        pool_size: int = 8,
    ) -> None:
        super().__init__()
        self.pool_size = pool_size
        self.channels = channels

        # Project prompt tokens to decoder channel dim.
        self.text_proj = nn.Linear(prompt_dim, channels)
        self.prompt_proj = nn.Linear(prompt_dim, channels)

        # Transformer blocks.
        self.blocks = nn.ModuleList([
            _SelfAttnBlock(channels, n_heads) for _ in range(n_layers)
        ])

        # Gate predictor: takes updated pooled-spatial → scale + bias.
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, 3, padding=1),
        )

    def forward(
        self,
        feat: torch.Tensor,          # (B, C, H, W) decoder feature map
        text_tokens: torch.Tensor,   # (B, T_text, prompt_dim)
        prompt_tokens: torch.Tensor, # (B, T_prompt, prompt_dim)
    ) -> torch.Tensor:
        B, C, H, W = feat.shape

        # Pool spatial → compact token set.
        ps = self.pool_size
        pooled = F.adaptive_avg_pool2d(feat, ps)          # (B, C, ps, ps)
        spatial_tokens = pooled.flatten(2).transpose(1, 2) # (B, ps*ps, C)

        # Project prompts to decoder channel dim.
        n_text = text_tokens.shape[1]
        text_feat = self.text_proj(text_tokens)            # (B, T_text, C)
        prompt_feat = self.prompt_proj(prompt_tokens)      # (B, T_prompt, C)

        # Concatenate ALL tokens: spatial + text + prompt.
        tokens = torch.cat([spatial_tokens, text_feat, prompt_feat], dim=1)

        # Full self-attention (bidirectional).
        for block in self.blocks:
            tokens = block(tokens)                         # (B, total_tokens, C)

        # Split off updated spatial tokens.
        n_spatial = ps * ps
        updated_spatial = tokens[:, :n_spatial]            # (B, ps*ps, C)
        updated_spatial = updated_spatial.transpose(1, 2).reshape(B, C, ps, ps)

        # Upsample to original spatial size.
        gate_params = self.gate_conv(updated_spatial)      # (B, 2*C, ps, ps)
        gate_params = F.interpolate(
            gate_params, size=(H, W), mode='bilinear', align_corners=False,
        )
        scale, bias = gate_params.chunk(2, dim=1)          # (B, C, H, W) each

        # Multiplicative gating (FiLM-style).
        return feat * torch.sigmoid(scale) + bias


class _SelfAttnBlock(nn.Module):
    """Pre-norm Transformer block with self-attention + FFN."""

    def __init__(self, channels: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=n_heads, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            nn.Linear(4 * channels, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.ffn(self.norm2(x))
        return x
