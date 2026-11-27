# Semi-Supervised Sclera Segmentation (SSBC 2026)

PyTorch implementation of **"Boosting Sclera Segmentation through
Semi-supervised Learning with Fewer Labels"** (Wang et al., 2025,
arXiv:2501.07750), tuned for RTX 5090 / Threadripper class hardware.

The method is a two-stage SSL pipeline on an enhanced U²-Net (7-encoder /
6-decoder, ~53 M parameters):

1. **SSLD** — SSL with domain-specific augmentation (CLAHE + gamma).
2. **SSL-SS** — SSL with self-supervised spatial transforms
   (rotation/translation + inverse transform), applied on top of SSLD.

**Composite supervised loss:** `Ls = LCEL·(λ1 + λ2·LBAL) + λ3·LDL + λ4·LSL`
**Total objective:** `L = Ls + λu·Lu + λss·Lss`

`λ3` and `λ4` are annealed across epochs so Dice dominates early and the
surface (signed-distance) loss dominates late, sharpening boundaries.

---

## 1. Install

For the **RTX 5090 (Blackwell, sm_120)** you need PyTorch ≥ 2.7 with CUDA 12.8:

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -r requirements.txt
```

Verify the GPU is recognized:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: 2.7.x  True  NVIDIA GeForce RTX 5090
```

---

## 2. Data layout

```
data/
├── MASD/{Images,Masks}      # full-res originals (some images have masks, rest unlabeled)
├── SBVPI/{Images,Masks}     # full-res originals (some images have masks, rest unlabeled)
├── SynCROI/{Images,Masks}   # already 256×256, no resize needed
└── MOBIUS/Images/           # fully unlabeled
```

Either keep your data at `./data/` or set:

```bash
export SSBC_DATA_ROOT='/home/aagamsheth/Documents/SSBC_10th_2026/T2/data'
```

**Pairing rule (no name matching):** for each labeled source we list
`Images/` and `Masks/` sorted, then take the first `min(N_imgs, N_masks)` as
labeled pairs and feed any leftover images to the SSL arm. MOBIUS doesn't
need a `Masks/` folder.

**Aspect-ratio handling:** all inputs are letterboxed (resize-with-padding)
to a square. Wide MASD frames keep their proper proportions, and inference
unwraps the letterbox before producing the SSBC submission.

---

## 3. Preparation: pre-resize large sources (mandatory)

SBVPI and MASD originals are huge (~3000+ pixels per side). Decoding and
resizing them on every training step hammers RAM and CPU. Run the
preparation script **once** to create downsized copies:

```bash
python prepare_data.py --source SBVPI --target 512
python prepare_data.py --source MASD  --target 512
```

This creates `SBVPI_resized/` and `MASD_resized/` directories that
`data_sources.py` is already configured to use. SynCROI is already small
and MOBIUS isn't part of the supervised arm, so neither needs preparation
(though you can resize MOBIUS too if your originals are large).

This step takes ~10-20 minutes total but cuts per-epoch training time by
3-5× and prevents the "RAM at max" condition.

---

## 4. Train

### Fresh run

```bash
python train.py --stage sslds --epochs 100 --ckpt_out checkpoints/sslds.pt --run_id sslds_initial
```

The checkpoint is overwritten **after each epoch**, so any kill is recoverable.

### Resume an interrupted run

```bash
python train.py --stage sslds --epochs 100 --ckpt_in checkpoints/sslds.pt --ckpt_out checkpoints/sslds.pt --run_id sslds_initial --resume
```

`--resume` continues epoch counter, optimizer state, and the loss-annealing
schedule from where the previous run left off. Without it, `--ckpt_in`
loads only model weights and restarts everything else.

You should see at startup:

```
Loaded model weights from: checkpoints/sslds.pt
Resuming at epoch 31 (checkpoint completed epoch 30).
Restored optimizer state.
```

### Stage 1 → Stage 2 transition (NO `--resume`)

```bash
python train.py --stage sslss --epochs 100 --ckpt_in checkpoints/sslds.pt --ckpt_out checkpoints/sslss.pt --run_id sslss_initial
```

Note: **no `--resume`** here. SSL-SS has a different loss landscape, so
fresh optimizer momentum and a reset annealing schedule (α=0) are correct.

### Resuming an interrupted Stage 2

```bash
python train.py --stage sslss --epochs 100 --ckpt_in checkpoints/sslss.pt --ckpt_out checkpoints/sslss.pt --resume --run_id sslss_initial
```

---

## 5. Hardware tuning (`config.py`)

| Knob                   | Default       | What it does                                  |
| ---------------------- | ------------- | --------------------------------------------- |
| `batch_labeled`        | 16            | Labeled mini-batch                            |
| `batch_unlabeled`      | 8 (× k=2)     | Unlabeled mini-batch (× `k_aug`)              |
| `num_workers`          | 12            | DataLoader processes per loader (×2 loaders)  |
| `prefetch_factor`      | 4             | Batches each worker pre-buffers               |
| `persistent_workers`   | True          | Keep worker procs alive across epochs         |
| `use_amp`              | True          | bf16 autocast around forward + loss           |
| `amp_dtype`            | `"bfloat16"`  | bf16 (no GradScaler) or fp16                  |
| `use_channels_last`    | True          | NHWC memory format — 10-25% conv speedup      |
| `use_compile`          | True          | `torch.compile`                               |
| `compile_mode`         | `"max-autotune"` | Searches for fastest kernels at first step |
| `tf32`                 | True          | TF32 in fp32 matmul/conv paths                |
| `cudnn_benchmark`      | True          | Picks fastest conv algo per input shape       |

If `torch.compile` autotune OOMs on your first run, change
`compile_mode = "default"` in `config.py`.

If GPU SM utilization is still alternating after pre-resizing, raise
`num_workers` or `prefetch_factor`. If RAM is pegged, lower them.

---

## 6. Generate the SSBC 2026 submission

```bash
python predict.py --ckpt checkpoints/sslss.pt \
                  --test_root '/home/aagamsheth/Documents/SSBC_10th_2026/T2/test' \
                  --out_dir ./submission/T2_Segmentator \
                  --expected_files '/home/aagamsheth/Documents/SSBC_10th_2026/check_submission/expected_files.json' \
                  --batch_size 32 --num_workers 8
```

Predictions/binarised masks are written at 400×300 (SSBC required),
with letterbox geometry correctly inverted.

---

## 7. Validate and zip

```bash
python check_submission.py ./submission/T2_Segmentator -e expected_files.json
# -> Submission OK

cd submission && zip -r "T2_Segmentator.zip" T2_Segmentator
```

---

## End-to-end command sequence

For a complete cold-start run on a fresh machine:

```bash
# 0. Install (once)
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -r requirements.txt

# 1. Pre-resize large data (once, ~15 min)
export SSBC_DATA_ROOT=/path/to/your/data
python prepare_data.py --source SBVPI --target 512
python prepare_data.py --source MASD  --target 512

# 2. Stage 1 (fresh) — ~8-10 hours on a 5090 once data is pre-resized
python train.py --stage sslds --epochs 100 --ckpt_out checkpoints/sslds.pt

# 3. Stage 2 (no --resume since this is a stage transition) — another ~8-10 hours
python train.py --stage sslss --epochs 100 \
                --ckpt_in checkpoints/sslds.pt \
                --ckpt_out checkpoints/sslss.pt

# 4. Inference on the SSBC test data (~10 minutes)
python predict.py --ckpt checkpoints/sslss.pt \
                  --test_root /path/to/sequestered_test_data \
                  --out_dir ./submission/T2_Segmentator \
                  --expected_files expected_files.json

# 5. Validate and zip the submission
python check_submission.py ./submission/T2_Segmentator -e expected_files.json
cd submission && zip -r "T2_Segmentator.zip" T2_Segmentator
```

---

## Project layout

```
sclera_segmentation/
├── config.py                # Hyperparameters + perf knobs
├── data_sources.py          # Where MASD / SBVPI / SynCROI / MOBIUS live
├── prepare_data.py          # One-time downsize of large source images
├── model.py                 # Enhanced U²-Net (7-enc / 6-dec)
├── losses.py                # CE + Dice + Boundary + Surface + L2
├── augmentations.py         # CLAHE, gamma, invertible affine T
├── dataset.py               # Letterbox + horizontal flip + multi-source loaders
├── train.py                 # Two-stage SSL training with resume support
├── predict.py               # Inference + SSBC submission generation
├── make_placeholder_submission.py
├── requirements.txt
└── README.md
```
