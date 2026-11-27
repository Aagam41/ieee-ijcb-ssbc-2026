# Sclera VLM Segmentation — SSBC 2026

Promptable sclera segmentation combining:

- **Swin Transformer** as the 2D backbone (via `timm`)
- **SegMamba's GSC + FUE** modules adapted to 2D, dropped into decoder skips (Xing et al., 2024)
- **MuRF** multi-resolution feature fusion at the encoder (Zou et al., 2026, arXiv 2603.25744) — optional, ablation-only
- **SAM prompt encoder** for box + positive points
- **BiomedCLIP** text encoder for class-conditioning ("sclera region of the human eye …")
- **Cross-attention fusion** between text + prompt tokens and decoder features
- **YOLO** finetuned on mask-derived boxes for inference-time box prompts

Targeted datasets: **MOBIUS, SBVPI, SYNCROI**.

## Honest scope

This is a "full attempt" scaffold per the user's request — every piece is wired,
nothing is silently faked — but you should expect to debug the following on first run:

1. **Swin backbone** is loaded via `timm` (pre-trained ImageNet weights).
   See `docs/swin_umamba_setup.md`.
2. **BiomedCLIP** is loaded via `open_clip` from HuggingFace
   (`hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`). Needs
   network access on first run.
3. **SAM prompt encoder** is loaded via the `segment-anything` package; the
   image-embedding side is unused, only the prompt encoder is.
4. **Dataset paths and folder layouts** for MOBIUS / SBVPI / SYNCROI vary.
   `data/datasets.py` has sensible defaults — verify against your actual download.
5. The MuRF block is a faithful re-implementation of the paper's described
   strategy (multi-resolution forward + concat-then-fuse), not the official code,
   which wasn't released at time of writing.

## Pipeline

```
RGB image ─► YOLO detector ─► box                                          ┐
                                                                           │
mask (train only) ─► dt-peak points ─► positive points ─► SAM prompt enc ─►┤
                                                                           ├─► Cross-attn
text prompt "sclera region…" ─► BiomedCLIP text encoder ─► t_emb           ┘    fusion
                                                                                 │
RGB ─► [MuRF wrapper] ─► Swin enc ─► {f1..f4, GSC+FUE in skips} ─► decoder ◄┘
                                                                                 │
                                                                                 ▼
                                                                         sclera mask
```

## Quick start

```bash
# 1. Environment (Python 3.10+, CUDA 11.8+ recommended)
pip install -r requirements.txt

# 2. Convert masks → YOLO labels and prompts cache
python scripts/make_yolo_labels.py --dataset mobius --root /path/to/MOBIUS
python scripts/derive_prompts.py   --dataset mobius --root /path/to/MOBIUS

# 3. Train YOLO
python yolo/train_yolo.py --data yolo/data_mobius.yaml --model yolov8n.pt --epochs 100

# 4. Train segmentation model
python training/train.py --config configs/default.yaml

# 5. Predict
python inference/predict.py --image path/to/eye.png --ckpt runs/best.pt
```

## Layout

```
configs/         YAML configs
data/            Datasets, transforms, prompt derivation
models/          Backbone, modules, fusion, full model
yolo/            YOLO data prep + training entry
training/        Train loop, losses, metrics
inference/       Predict + visualize
scripts/         CLI wrappers for common one-shot jobs
utils/           Shared helpers
docs/            Setup notes and design rationale
```

## Citations to keep alongside in the writeup

- Swin Transformer: https://arxiv.org/abs/2103.14030
- SegMamba: https://arxiv.org/abs/2401.13560
- MuRF: https://arxiv.org/abs/2603.25744
- SAM: https://arxiv.org/abs/2304.02643
- MedSAM (closely related precedent): https://arxiv.org/abs/2304.12306
- BiomedCLIP: https://arxiv.org/abs/2303.00915

## License & reuse

This scaffold is yours to extend for the SSBC submission. The third-party model
weights (Swin, SAM, BiomedCLIP) carry their own licenses — check before
publishing.
