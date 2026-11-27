"""
SAM prompt encoder wrapper.

We borrow the prompt encoder from Meta's `segment-anything` package as-is.
It cleanly handles boxes + positive/negative points and produces a fixed
set of sparse tokens (and dense mask embeddings, which we ignore here).

Why use SAM's encoder rather than rolling our own?
- It's already proven on natural images.
- It gives us positional encoding for box corners and point coordinates,
  which we'd otherwise have to design from scratch.
- Future work can swap in a fully-trained MedSAM prompt encoder by just
  changing the checkpoint path.

We do NOT use SAM's image encoder. Our backbone is a Swin Transformer.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class SAMPromptEncoder(nn.Module):
    """Thin wrapper over the SAM ViT-B prompt encoder.

    Inputs (per batch element):
        box:    (4,) [x0, y0, x1, y1] in *image* pixel coords.
        points: (N, 2) (x, y) in image pixel coords. Padding rows = -1.
        labels: (N,) 1 = positive, -1 = padding.
    Output:
        sparse_embeddings: (B, T, embed_dim)
            T = (#points + 2 box corners), padding tokens dropped per-sample
            via attention masking handled downstream.
        embed_dim: typically 256.
    """

    def __init__(
        self,
        sam_checkpoint: str | None = None,
        image_size: int = 1024,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        try:
            from segment_anything.modeling.prompt_encoder import (  # type: ignore
                PromptEncoder,
            )
            from segment_anything.modeling.common import LayerNorm2d  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "segment-anything package not installed. "
                "Run `pip install segment-anything`."
            ) from exc

        self.image_size = image_size
        self.embed_dim = embed_dim
        # SAM's prompt encoder is configured with the embedding spatial size
        # (= image_size // 16 for ViT-B). We don't actually use the dense
        # output here, so this size is mostly bookkeeping.
        self.encoder = PromptEncoder(
            embed_dim=embed_dim,
            image_embedding_size=(image_size // 16, image_size // 16),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        )

        if sam_checkpoint is not None and Path(sam_checkpoint).exists():
            try:
                state = torch.load(sam_checkpoint, map_location="cpu")
                # SAM full checkpoint keys are "prompt_encoder.*". Strip prefix.
                pe_state = {
                    k.replace("prompt_encoder.", "", 1): v
                    for k, v in state.items()
                    if k.startswith("prompt_encoder.")
                }
                if pe_state:
                    missing, unexpected = self.encoder.load_state_dict(
                        pe_state, strict=False
                    )
                    if missing or unexpected:
                        import warnings
                        warnings.warn(
                            f"SAM prompt encoder partial load: "
                            f"missing={len(missing)} unexpected={len(unexpected)}",
                            stacklevel=2,
                        )
            except Exception as exc:  # noqa: BLE001
                import warnings
                warnings.warn(
                    f"Could not load SAM checkpoint {sam_checkpoint}: {exc}. "
                    "Prompt encoder will use random init.",
                    stacklevel=2,
                )

    def forward(
        self,
        boxes: torch.Tensor,             # (B, 4)
        points: torch.Tensor,            # (B, N, 2)
        point_labels: torch.Tensor,      # (B, N), -1 means pad
        image_size: tuple[int, int],     # (H, W) of the input image
    ) -> torch.Tensor:
        """Returns sparse prompt embeddings (B, T, D)."""
        B = boxes.shape[0]
        # SAM's prompt encoder expects coords in its own input_image_size
        # frame; we rescale from our actual image_size to that frame.
        H, W = image_size
        scale_x = self.image_size / float(W)
        scale_y = self.image_size / float(H)

        # Boxes
        boxes_in = boxes.clone().float()
        boxes_in[:, 0] *= scale_x
        boxes_in[:, 1] *= scale_y
        boxes_in[:, 2] *= scale_x
        boxes_in[:, 3] *= scale_y

        # Points: replace pad rows with (0,0) and label=-1 so SAM
        # treats them as "not a point" via its own masking. SAM uses label
        # -1 to denote padding internally.
        pts_in = points.clone().float()
        lbl_in = point_labels.clone().float()
        pad_mask = lbl_in < 0
        # Set padded coords to (0,0) — off-corner of the image so the
        # positional encoding is least meaningful for masked-out points.
        pts_in[..., 0] = torch.where(
            pad_mask, torch.zeros_like(pts_in[..., 0]), pts_in[..., 0]
        )
        pts_in[..., 1] = torch.where(
            pad_mask, torch.zeros_like(pts_in[..., 1]), pts_in[..., 1]
        )
        pts_in[..., 0] *= scale_x
        pts_in[..., 1] *= scale_y

        sparse_emb, _dense_emb = self.encoder(
            points=(pts_in, lbl_in.long()),
            boxes=boxes_in,
            masks=None,
        )
        # sparse_emb: (B, T, D). Box adds 2 tokens; each point adds 1.
        return sparse_emb
