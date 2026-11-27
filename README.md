# SSBC 2026 — Sclera Segmentation (IEEE IJCB)

Code for our participation in the **Sclera Segmentation Benchmarking Competition
(SSBC) 2026**, held at the IEEE International Joint Conference on Biometrics
(IJCB) 2026. SSBC is a privacy-enhancing sclera-segmentation benchmark across
three datasets (MOBIUS, SMD+SLD, SynMOBIUS) and two tracks:

- **Track 1 — Foundation Model Adaptation** (fully supervised, annotated data)
- **Track 2 — Label-Efficient Learning** (restricted to unlabelled imagery)

Paper: *Label-Efficient Sclera Segmentation with Foundation Models: SSBC 2026*
(Vitek et al., IJCB 2026) — https://lmi.fe.uni-lj.si/wp-content/uploads/2026/09/IJCB_SSBC_2026.pdf

## Where we stand

We (Ahmedabad University, team AU-3) participated in both tracks:

| Track | Model | Rank | F1 | Precision | Recall | IoU |
|-------|-------|------|----|-----------|--------|-----|
| 1 (Foundation Model Adaptation) | **VLS-SegNet** | 4th | 0.813 | 0.782 | 0.880 | 0.707 |
| 2 (Label-Efficient Learning) | **U2Net-SSL** | 5th | 0.668 | 0.701 | 0.722 | 0.546 |

- **VLS-SegNet** (Track 1): Swin-Tiny backbone with GSC/FUE skip blocks and
  frozen BiomedCLIP text conditioning, YOLO-derived box prompts, SAM prompt
  encoder. (see `T1/`)
- **U2Net-SSL** (Track 2): enhanced U²-Net in a two-stage semi-supervised
  pipeline (SSLD + SSL-SS) leveraging ~28k unlabelled images. (see `T2/`)

## Repository layout

- `T1/` — VLS-SegNet (Task 1, fully supervised). See `T1/README.md`.
- `T2/` — U2Net-SSL (Task 2, label-efficient SSL). See `T2/README.md`.
- `check_submission/` — submission validation utilities.

## Setup

Each task has its own environment. See the respective READMEs. Heavy artifacts
(datasets, checkpoints, runs, venv) are intentionally excluded from this repo.

## Citation

If you use this code, please cite the SSBC 2026 paper:

> Vitek et al., "Label-Efficient Sclera Segmentation with Foundation Models: SSBC 2026",
> IEEE IJCB 2026.
