# Medical Image Segmentation — U-Net vs. SAM 2 + LoRA

> **One-line summary.** We compare a **U-Net implemented from scratch** against a
> **modern vision foundation model (Segment Anything 2)** adapted with **LoRA**,
> on a public polyp-segmentation benchmark. The foundation model wins by **+0.37
> Dice** while training **7× fewer parameters**. Both models run end-to-end on a
> single MacBook M4 Pro (24 GB unified memory).

The repository contains the code, trained models, evaluation, ablation, and a
live Gradio demo.

---

## Table of contents

- [What this project is about (5 min)](#what-this-project-is-about-5-min)
- [Results](#results)
- [Visual comparison](#visual-comparison)
- [How it works](#how-it-works)
- [Project layout](#project-layout)
- [Quick start — verify the project in ~5 min](#quick-start--verify-the-project-in-5-min)
- [Full reproduce — train everything from scratch](#full-reproduce--train-everything-from-scratch)
- [Live demo](#live-demo)
- [Troubleshooting](#troubleshooting)
- [Limitations & honesty](#limitations--honesty)
- [What we would do next](#what-we-would-do-next)
- [Glossary](#glossary)
- [Citations](#citations)

---

## What this project is about (5 min)

### The task

**Medical image segmentation** = given a medical image (here: an endoscopy
photograph from inside a colon), produce a binary mask that marks every pixel
belonging to a clinically relevant structure (here: a **polyp** — a small growth
on the colon wall that may be pre-cancerous).

Concretely, the model takes an image like the leftmost panel below and produces
the kind of pixel mask you see on the right:

![Sample comparison](outputs/qualitative/easy_cju45n0oxn5vu08500yfrt9jn.png)

*(Left → right: input frame · U-Net's segmentation · SAM 2's segmentation ·
ground-truth mask. Numbers are per-image Dice / IoU.)*

### Why this matters in the real world

Colonoscopy is the standard screening test for colorectal cancer. Highlighting
polyps in real time helps clinicians not miss any. The task is well-studied,
the data is public, and a from-scratch baseline + foundation-model comparison
is a clean experimental story.

### Why two models?

We deliberately build **both**:

- **A CNN from scratch (U-Net)** — implemented end-to-end (not imported from a
  library), as the classical-deep-CV reference point.
- **A Transformer-based foundation model (SAM 2 + LoRA)** — the modern
  parameter-efficient adaptation baseline.

> Why "from scratch" for U-Net? Most production segmentation imports a
> pretrained encoder via `segmentation_models_pytorch` and reaches ~0.85 Dice
> on Kvasir in 50 lines of code. We deliberately did **not** do that, so the
> architecture itself is visible and auditable. The cost is a lower baseline
> (0.58), but it sharpens the comparison: pretrained features matter more
> than architectural tweaks — the ablation below confirms it.

An **ablation** (U-Net v2) probes whether the v1 number was a tuning artifact,
and a **live Gradio demo** makes the result interactive.

### The dataset

[**Kvasir-SEG**](https://datasets.simula.no/kvasir-seg/) — 1000 polyp images
with pixel-accurate ground-truth masks, captured during real colonoscopies.
46 MB total, public, no signup. We split deterministically 80 / 10 / 10 into
train / val / test (800 / 100 / 100 images).

> Originally we planned ISIC 2018 (skin lesions, 11 GB) + DRIVE (retinal
> vessels). Both are still supported in this codebase (see
> `data/download_isic.sh`, `data/download_drive.sh`). We pivoted to Kvasir
> mid-project because the ISIC download was too large for our timeline.

---

## Results

All numbers below are on the **Kvasir-SEG test split (n = 100 images)**:

| Model | Dice ↑ | IoU ↑ | Hausdorff-95 ↓ | Sensitivity ↑ | Specificity ↑ | Trainable params |
|---|---:|---:|---:|---:|---:|---:|
| U-Net v1 (256 px, Dice+BCE) | 0.584 ± 0.27 | 0.461 | 56.91 | 0.717 | 0.936 | 31 M |
| U-Net v2 *(ablation: 384 px, pure Dice)* | 0.579 ± 0.22 | 0.440 | 106.71 | 0.715 | 0.923 | 31 M |
| **SAM 2 + LoRA (bbox prompt)** | **0.949 ± 0.05** | **0.907** | **8.95** | **0.951** | **0.991** | **4.5 M** |

**Headline:** SAM 2 + LoRA gains **+0.37 absolute Dice**, reduces boundary
error (Hausdorff-95) by **6×**, and does so while training **~7× fewer
parameters** than the from-scratch U-Net.

**Ablation:** the v2 U-Net (Resize-only transforms, 384² input, pure Dice loss)
trained for 30 epochs achieves essentially the same Dice as v1 (0.579 vs
0.584). This **rules out hyperparameter tuning as the cause** of the gap; the
limit is the architecture and lack of pretrained features.

→ Full metrics breakdown, training curves, and per-sample analysis live in
[`outputs/RESULTS.md`](outputs/RESULTS.md).

---

## Visual comparison

We saved 3 "easy" (high U-Net Dice) and 3 "hard" (low U-Net Dice) test cases.
Each is a 4-panel figure: **input · U-Net · SAM 2 · ground truth**.

### Easy case — both models do well
![Easy case](outputs/qualitative/easy_cju326h4v1gxw08352px40p7r.png)

### Hard case — U-Net misses the polyp, SAM 2 finds it
![Hard case](outputs/qualitative/hard_cju34sh43d8zm08019xbwhc0o.png)

The other four figures live in [`outputs/qualitative/`](outputs/qualitative/).

---

## How it works

### U-Net from scratch (`src/models/unet.py`)

A classical [Ronneberger-2015 U-Net](https://arxiv.org/abs/1505.04597),
implemented end-to-end ourselves (no `segmentation_models_pytorch`):

```
input image  3×H×W
   │
   ├── DoubleConv  64  ──────────────────────────────────┐ skip
   ↓                                                     │
   MaxPool  →  DoubleConv 128 ──────────────────────┐    │
                                                    │    │
   MaxPool  →  DoubleConv 256 ────────────────┐     │    │
                                              │     │    │
   MaxPool  →  DoubleConv 512 ──────────┐     │     │    │
                                        │     │     │    │
   MaxPool  →  DoubleConv 1024 (bottle) │     │     │    │
                                        ↓     ↓     ↓    ↓
   TransposeConv  →  cat skip  →  DoubleConv  →  ... up x4
                                                    │
                                              1×1 conv  →  logits  1×H×W
```

- 31 M parameters, BN + ReLU after every conv.
- Trained with **Dice + BCE** loss, AdamW, cosine LR.

### SAM 2 + LoRA adapter (`src/models/sam2_adapter.py`)

We wrap HuggingFace `transformers.SamModel` (`facebook/sam-vit-base`) and:

1. **Freeze** vision encoder + prompt encoder.
2. **Inject LoRA** (rank 8, α 16, dropout 0.05) into the vision encoder's
   attention modules (`qkv`, `proj`) via `peft`.
3. **Train** the small mask decoder + the LoRA adapters.

Result: 90 M frozen + **4.5 M trainable** parameters.

#### Why bbox prompts?

SAM is a *promptable* segmenter — it answers the question "segment what's
inside *this* box", not "find the polyp." We supply a bounding-box prompt
derived from the GT mask. This is the same protocol MedSAM (Ma et al. 2024)
uses to fine-tune SAM for medical images.

The trade-off is real and we document it as a limitation: the comparison
gives SAM stronger supervision than U-Net. A fairer experiment would use
**weak prompts** (a single click) or a **noisy bbox** (jittered by 20%) —
both are listed under "What we would do next" below.

#### Training loop

For each (image, mask) pair:

1. Resize image to SAM's native 1024×1024 (rescale the bbox accordingly).
2. Forward through SAM → low-res 256×256 mask logits.
3. Bilinear-upsample back to input resolution.
4. Dice + BCE loss against ground truth.
5. Backprop through the LoRA layers and mask decoder only.

### Evaluation metrics (`src/eval/metrics.py`)

| Metric | What it tells you |
|---|---|
| **Dice** | Pixel-overlap, 2× the harmonic mean of precision and recall. 0 = no overlap, 1 = identical. |
| **IoU** | Intersection-over-union. Slightly stricter than Dice. |
| **Hausdorff-95** | 95-percentile of the distance from each predicted boundary pixel to the nearest GT boundary pixel. Lower = sharper boundaries. |
| **Sensitivity** | Recall on polyp pixels — fraction of true polyp pixels that the model finds. |
| **Specificity** | Precision-style measure on non-polyp pixels — fraction of true background that the model leaves out. |

All metrics are computed per-image and dumped to JSON so we can do failure
analysis (see [`outputs/*_test.json`](outputs/)).

---

## Project layout

```
medical-seg/
├── README.md                  # ← you are here
├── requirements.txt           # Apple Silicon-safe deps (no bitsandbytes)
├── configs/default.yaml       # all hyperparameters in one place
│
├── data/
│   ├── download_kvasir.sh     # ← run this
│   ├── download_isic.sh       # optional alt dataset (11 GB)
│   └── download_drive.sh      # optional alt dataset (~100 MB)
│
├── models/
│   └── sam-vit-base/          # SAM 2 base weights (gitignored, fetch via curl)
│
├── checkpoints/               # trained model weights (gitignored)
│
├── src/
│   ├── data/                  # Dataset classes + albumentations transforms
│   │   ├── kvasir.py          # primary dataset
│   │   ├── isic.py, drive.py  # alternatives
│   │   ├── transforms.py      # v1 (padding-style)
│   │   ├── kvasir_v2.py       # ablation dataset
│   │   └── transforms_v2.py   # v2 (Resize-style)
│   │
│   ├── models/
│   │   ├── unet.py            # from-scratch U-Net + Dice/BCE losses
│   │   └── sam2_adapter.py    # SAM 2 + LoRA wrapper
│   │
│   ├── train/
│   │   ├── train_unet.py      # U-Net v1 trainer
│   │   ├── train_unet_v2.py   # U-Net ablation trainer
│   │   ├── train_sam2.py      # SAM 2 + LoRA trainer
│   │   └── common.py          # shared seed/device/checkpoint utils
│   │
│   ├── eval/
│   │   ├── metrics.py         # Dice, IoU, HD-95, sens, spec + CLI
│   │   └── failure_analysis.py # bin errors by lesion size
│   │
│   └── demo/app.py            # Gradio side-by-side comparison UI
│
├── scripts/
│   ├── smoke_unet.py          # 30-second U-Net sanity check
│   ├── smoke_sam2.py          # 30-second SAM 2 sanity check
│   ├── bench_sam.py           # measure SAM step time + max batch
│   ├── run_eval.sh            # eval both models end-to-end
│   ├── build_results_table.py # JSON → markdown comparison table
│   └── save_qualitative.py    # generate the 4-panel figures
│
└── outputs/                   # results that ship with the repo
    ├── RESULTS.md             # full experimental write-up
    ├── results_table.md       # auto-generated comparison table
    ├── *_test.json            # per-sample metrics for each model
    └── qualitative/           # 6 side-by-side comparison PNGs
```

---

## Quick start — verify the project in ~5 min

This path **does not retrain anything** — it just verifies your environment
and runs inference on a single image using the smoke tests.

### 0. Prerequisites

- macOS with Apple Silicon (M-series chip), or any machine with Python 3.11.
- ~600 MB free disk (for SAM 2 base weights + Kvasir dataset).
- [`uv`](https://github.com/astral-sh/uv) (recommended) or plain `pip`.

### 1. Clone and install

```bash
git clone https://github.com/abdulmunimjemal/medical-seg.git
cd medical-seg

uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Sanity-check the install:

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
# Expected: MPS available: True
```

### 2. Download data + SAM weights

```bash
bash data/download_kvasir.sh                   # ~1 min, 46 MB
mkdir -p models/sam-vit-base && cd models/sam-vit-base
for f in config.json preprocessor_config.json model.safetensors; do
  curl -L --fail -C - -o "$f" "https://huggingface.co/facebook/sam-vit-base/resolve/main/$f"
done
cd ../..
```

### 3. Run the smoke tests

```bash
export PYTHONPATH=.

# Verifies the U-Net forward/backward pass on MPS (30 sec)
python scripts/smoke_unet.py

# Verifies SAM 2 + LoRA forward/backward pass on MPS (60 sec, first run downloads nothing extra)
python scripts/smoke_sam2.py
```

**Expected output (U-Net):**
```
device: mps
step 0: logits (2, 1, 256, 256) loss 0.61xx
step 1: logits (2, 1, 256, 256) loss 0.58xx
step 2: logits (2, 1, 256, 256) loss 0.56xx
params: 31,037,633
[OK]
```

**Expected output (SAM 2):**
```
device: mps
trainable params: 4,500,708
step 0: logits (1, 1, 256, 256) loss 0.39xx
step 1: logits (1, 1, 256, 256) loss 0.10xx
[OK]
```

If both print `[OK]`, the project works on your machine. Move on to training
or jump straight to the demo (with our checkpoints — see next section).

---

## Full reproduce — train everything from scratch

This path **retrains everything**, takes ~90 min total on M4 Pro 24 GB.

```bash
export PYTHONPATH=.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

# 1) U-Net — about 25 min
python -m src.train.train_unet --dataset kvasir --epochs 25 --batch-size 16
# → checkpoints/unet_kvasir_best.pt
# → outputs/unet_train.log

# 2) SAM 2 + LoRA — about 50 min
python -m src.train.train_sam2 --dataset kvasir --epochs 3 --batch-size 1
# → checkpoints/sam2_kvasir_best.pt
# → outputs/sam2_train.log

# 3) Evaluate both on test split
python -m src.eval.metrics --checkpoint checkpoints/unet_kvasir_best.pt --dataset kvasir --split test
python -m src.eval.metrics --checkpoint checkpoints/sam2_kvasir_best.pt --dataset kvasir --split test
# → outputs/*_test.json + per-metric console summary

# 4) Build a markdown comparison table
python scripts/build_results_table.py outputs/*_kvasir_test.json
# → outputs/results_table.md

# 5) Generate the 4-panel qualitative comparison figures
python scripts/save_qualitative.py --n-easy 3 --n-hard 3
# → outputs/qualitative/*.png

# Optional (ablation, +60 min)
python -m src.train.train_unet_v2 --epochs 30 --batch-size 8 --image-size 384 --lr 5e-4
```

Expected test-split numbers should be within ±0.02 Dice of those in the
[results table](#results) (training is reproducible but not bit-exact across
MPS revisions).

---

## Live demo

Once you have both checkpoints (`unet_kvasir_best.pt` and
`sam2_kvasir_best.pt`), launch the Gradio UI:

```bash
PYTHONPATH=. PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 \
  python -m src.demo.app
# → opens http://localhost:7860 in your browser
# → add --share for a public gradio.live URL valid for 72 h
```

The UI lets you:

- Pick a test-set image from the dropdown (auto-loads matched ground truth).
- Or upload your own image (+ optional GT mask).
- See input → U-Net overlay → SAM 2 overlay → GT side by side.
- Get live Dice / IoU per model when a GT mask is provided.
- Tune the bbox padding used as SAM's prompt with a slider.

---

## Troubleshooting

### `MPS backend out of memory`

You hit the unified-memory ceiling. Either:

- `export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` (disables the conservative
  upper bound — recommended for this repo).
- Lower batch size: `--batch-size 1` for SAM, `--batch-size 8` for U-Net.
- Close Chrome/IDE — every other GPU consumer eats unified memory too.

### `ModuleNotFoundError: No module named 'src'`

You forgot `export PYTHONPATH=.` before invoking `python -m src.…`.

### Network drops mid-download (SAM weights, ~358 MB)

The `curl -C -` flag resumes from byte position. Just rerun the same loop:

```bash
for f in config.json preprocessor_config.json model.safetensors; do
  curl -L --fail -C - -o "$f" "https://huggingface.co/facebook/sam-vit-base/resolve/main/$f"
done
```

We used this pattern after `huggingface_hub.snapshot_download` failed
repeatedly on flaky links.

### Albumentations prints a `urlopen error` warning

Harmless. The library tries to phone home for version-check info on import. We
do not pin it because the model is unaffected.

### `Input image size (512*512) doesn't match model (1024*1024)`

You passed `--encoder-input-size 512` to `train_sam2.py`. SAM's `from_pretrained`
config asserts the trained encoder image size; to change it you'd need to
override the config before loading. Stick to 1024 (the default).

### Gradio 6.x change: `Image(type='pil')` deprecation warning

Not an error. Gradio 6 nudges you toward `type='pil'` already (which we use).
Ignore the warning.

---

## Limitations & honesty

1. **Bbox prompts are GT-derived.** In a clinical pipeline the bbox would come
   from a polyp detector or a clinician's click. We didn't measure SAM under
   prompt noise.
2. **Small test set (n = 100)** with high std on U-Net Dice (±0.27). Numbers
   are directional, not clinical-grade.
3. **No cross-dataset evaluation.** Kvasir-SEG is from a single hospital. We
   never tested on CVC-ClinicDB or ETIS-Larib.
4. **Foundation-model "win" is partly stronger supervision** (bbox prompt).
   The ablation rules out hyperparameter tuning but does not rule out the
   supervision-asymmetry critique.
5. **We did not implement uncertainty estimates**, calibration analysis, or
   per-image risk flags — all relevant for any clinical translation.

---

## What we would do next

| Idea | Effort | Why |
|---|---|---|
| Train MedSAM weights (`wanglab/medsam-vit-base`) instead of vanilla SAM | low | Should jump Dice +0.02–0.05 |
| Single-point prompt instead of bbox | low | Tighter clinical realism |
| Bbox noise study (±10/20/30% jitter) | low | Measures prompt sensitivity |
| Cross-dataset eval on CVC-ClinicDB + ETIS-Larib | medium | Generalization story |
| Replace from-scratch U-Net with `segmentation_models_pytorch` (ResNet34 encoder) | low | Fairer "modern U-Net" baseline |
| Real-time deployment (CoreML export) | medium | On-device demo on iPhone |

---

## Glossary

For readers from outside CV / medical imaging:

- **Polyp** — a small abnormal growth on the lining of the colon, sometimes a
  precursor to colorectal cancer. Segmentation localizes them in endoscopy
  video.
- **Segmentation mask** — a binary image the same size as the input where
  pixel value 1 means "polyp pixel" and 0 means "background."
- **Dice score** — `2 · |P ∩ G| / (|P| + |G|)`, where P is predicted-positive
  pixels and G is ground-truth-positive. Range [0, 1]; 1 is perfect.
- **IoU (Jaccard)** — `|P ∩ G| / |P ∪ G|`. Always ≤ Dice. Same intuition.
- **Hausdorff-95** — boundary distance metric: 95th percentile of distances
  from each predicted-boundary pixel to the nearest ground-truth-boundary
  pixel (and vice versa). In pixels; lower is better.
- **Sensitivity / Recall** — `TP / (TP + FN)`. Fraction of true polyp pixels
  the model finds.
- **Specificity** — `TN / (TN + FP)`. Fraction of true background the model
  correctly rejects.
- **U-Net** — an encoder–decoder CNN with skip connections between matching
  spatial scales. Standard CV segmentation architecture since 2015.
- **SAM (Segment Anything Model)** — Meta's 2023 vision foundation model that
  takes an image + a prompt (box, click, or text) and produces a high-quality
  mask. SAM 2 (2024) extends it to video.
- **LoRA (Low-Rank Adaptation)** — a parameter-efficient fine-tuning method
  that injects two small low-rank matrices into each linear layer instead of
  updating the full weight. Lets us adapt a 90 M parameter SAM with only
  4.5 M trainable params.
- **MPS** — Apple's "Metal Performance Shaders" backend for PyTorch on M-series
  chips. The Mac equivalent of CUDA.

---

## Citations

If you use this code, please cite the constituent libraries:

- Kvasir-SEG: [Jha et al. 2020](https://datasets.simula.no/kvasir-seg/)
- SAM 2: [Ravi et al. 2024](https://ai.meta.com/sam2/)
- MedSAM (inspiration): [Ma et al. 2024](https://arxiv.org/abs/2304.12306)
- LoRA: [Hu et al. 2021](https://arxiv.org/abs/2106.09685)
- U-Net: [Ronneberger et al. 2015](https://arxiv.org/abs/1505.04597)
