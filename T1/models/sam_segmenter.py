"""
SAM-based sclera segmenter with BiomedCLIP text conditioning.

Architecture:
  image (512) ──► resize to 1024 ──► SAM ViT encoder ──► image_emb (64×64)
                                                              │
  box,pts ──► SAM prompt encoder ──► sparse tokens ──┐         │
                                                     ▼         ▼
  text ──► BiomedCLIP ──► projection ──► text token ──► SAM mask decoder
                                                              │
                                                         mask (256×256)
                                                              │
                                                         upsample to 512
                                                              │
                                                         logits (512×512)
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .text_encoder import TextEncoder


class ScleraSAMSegmenter(nn.Module):
    def __init__(
        self,
        sam_checkpoint: str = "checkpoints/sam_vit_b.pth",
        text_encoder: str = "biomedclip",
        text_freeze: bool = True,
        embed_dim: int = 256,
        freeze_image_encoder: bool = True,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.sam_scale = 1024  # SAM's native input size

        # ---- Load SAM components ---------------------------------------
        self._load_sam(sam_checkpoint)

        # Freeze image encoder (usually desired for fine-tuning)
        if freeze_image_encoder:
            for p in self.image_encoder.parameters():
                p.requires_grad_(False)

        # ---- BiomedCLIP text encoder -----------------------------------
        self.text_encoder = TextEncoder(
            kind=text_encoder, out_dim=embed_dim, freeze=text_freeze
        )

    def _load_sam(self, checkpoint_path: str) -> None:
        from segment_anything import sam_model_registry

        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
        else:
            sam = sam_model_registry["vit_b"]()
        self.image_encoder = sam.image_encoder
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder

        self.register_buffer("pixel_mean", torch.tensor(sam.pixel_mean).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(sam.pixel_std).view(1, 3, 1, 1))

    # ------------------------------------------------------------------
    def _preprocess_for_sam(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Convert our ImageNet-normalized tensor to SAM's input format.

        Our pipeline: ImageNet normalize (mean/std in [0,1] space) → ToTensor.
        SAM expects: pixels in [0,255], then internally applies its own
        pixel_mean/pixel_std (also in [0,255] space).

        So: denormalize from ImageNet → [0,1] → scale to 255 → resize to 1024
        → normalize with SAM's pixel_mean/pixel_std.
        """
        B, C, H, W = image.shape
        img_mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        img_std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = image * img_std + img_mean
        x = x * 255.0
        x = F.interpolate(x, size=(self.sam_scale, self.sam_scale), mode="bilinear", align_corners=False)
        x = (x - self.pixel_mean) / self.pixel_std
        return x, (H, W)

    def _unscale_coords(
        self, coords: torch.Tensor, orig_size: tuple[int, int]
    ) -> torch.Tensor:
        """Scale coords from 512 space to 1024 space for SAM."""
        H, W = orig_size
        scale = self.sam_scale / max(H, W)
        target_size = int(H * scale), int(W * scale)
        scale_x = self.sam_scale / float(W)
        scale_y = self.sam_scale / float(H)
        coords = coords.clone().float()
        coords[..., 0] *= scale_x
        coords[..., 1] *= scale_y
        return coords

    # ------------------------------------------------------------------
    def forward(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor,
        points: torch.Tensor,
        point_labels: torch.Tensor,
        texts: list[str],
    ) -> torch.Tensor:
        B = image.shape[0]

        # ---- Image encoding --------------------------------------------
        sam_input, orig_size = self._preprocess_for_sam(image)
        image_embeddings = self.image_encoder(sam_input)  # (B, 256, 64, 64)

        # ---- Prompt encoding -------------------------------------------
        boxes_1024 = self._unscale_coords(boxes, orig_size)
        pts_1024 = self._unscale_coords(points, orig_size)
        # SAM's prompt encoder returns (sparse, dense) when masks is None
        sparse_emb, dense_emb = self.prompt_encoder(
            points=(pts_1024, point_labels.long()),
            boxes=boxes_1024,
            masks=None,
        )

        # ---- Text encoding ---------------------------------------------
        text_tokens = self.text_encoder(texts)  # (B, 1, 256)

        # Concatenate text token with sparse prompt tokens
        sparse_with_text = torch.cat([sparse_emb, text_tokens], dim=1)

        # Image positional encoding from SAM's ViT
        image_pe = self.image_encoder.pos_embed  # (1, 256, 64, 64)

        # ---- Mask decoding ---------------------------------------------
        masks, iou_pred = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_with_text,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False,
        )
        # masks: (B, 1, 256, 256)
        logits = masks

        # Upsample back to original resolution (512)
        logits = F.interpolate(
            logits, size=orig_size, mode="bilinear", align_corners=False
        )
        return logits

    def get_image_embeddings(self, image: torch.Tensor) -> torch.Tensor:
        """Get image embeddings without running full forward (for caching)."""
        sam_input, _ = self._preprocess_for_sam(image)
        return self.image_encoder(sam_input)
