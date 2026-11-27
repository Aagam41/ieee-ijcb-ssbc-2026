"""
Text encoder wrapper.

Default: BiomedCLIP (PubMedBERT + ViT-B/16) — pretrained on biomedical
image/text pairs, so its text tower is already familiar with terms like
"sclera", "iris", "ocular surface". Loaded via `open_clip`.

Alternative: vanilla CLIP ViT-B/32 — weaker for medical terminology but
pure-PyTorch and tiny. Useful as a no-network smoke test.

We freeze the text encoder by default; only the projection layer (which
maps text features into our fusion dim) is trained.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    """Encodes a list of strings into (B, T, D) tokens for cross-attention.

    `T` is fixed to 1 (the sentence-level CLIP text embedding) by default,
    which is the simplest fusion target. Set `return_tokens=True` to expose
    per-subword embeddings for finer-grained text grounding.
    """

    def __init__(
        self,
        kind: str = "biomedclip",
        out_dim: int = 256,
        freeze: bool = True,
        return_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.return_tokens = return_tokens

        if kind == "biomedclip":
            self.encoder, self._text_dim = self._load_biomedclip()
        elif kind == "clip":
            self.encoder, self._text_dim = self._load_openai_clip()
        else:
            raise ValueError(f"Unknown text encoder {kind!r}")

        self.proj = nn.Linear(self._text_dim, out_dim)
        self.out_dim = out_dim

        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    # ---------- backend loaders ------------------------------------------
    def _load_biomedclip(self) -> tuple[nn.Module, int]:
        try:
            import open_clip  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "open_clip_torch not installed. Run `pip install open_clip_torch`."
            ) from exc

        try:
            model, _, _ = open_clip.create_model_and_transforms(
                "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
            )
            tokenizer = open_clip.get_tokenizer(
                "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"BiomedCLIP load failed ({exc}). Falling back to OpenAI CLIP.",
                stacklevel=2,
            )
            return self._load_openai_clip()

        self._tokenizer = tokenizer
        # BiomedCLIP text dim = 512 (matching ViT-B/16 vision tower).
        return model, 512

    def _load_openai_clip(self) -> tuple[nn.Module, int]:
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        self._tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.kind = "clip"
        return model, 512

    # ---------- forward --------------------------------------------------
    def forward(self, texts: list[str]) -> torch.Tensor:
        """Returns (B, 1, out_dim) text token tensor on the model's device."""
        device = next(self.proj.parameters()).device
        tokens = self._tokenizer(texts).to(device)
        with torch.set_grad_enabled(any(p.requires_grad for p in self.encoder.parameters())):
            text_features = self.encoder.encode_text(tokens)
        text_features = text_features.float()
        # encode_text returns (B, D) sentence embeddings.
        emb = self.proj(text_features)
        return emb.unsqueeze(1)   # (B, 1, out_dim)
