<h1 align="center">Hardware-Aware Benchmarking of Single &amp; Dual Visual Backbones</h1>
<p align="center">
  <em>When is Hybrid Better? Hardware-Aware Benchmarking of Single and Dual Visual Backbones for Real-Time Driving Scenario Video Understanding</em><br>
  Reference implementation — H100 / server profiling + Jetson Orin Nano edge validation (IEEE JETCAS, 2026)
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20artifact-orange">
</p>

This repository profiles five frozen visual foundation backbones and all ten
pairwise hybrids for real-time driving-scenario-video understanding, pairing
downstream accuracy with directly measured throughput, power, memory, and energy
at FP32, FP16, and weight-only INT8. It contains **both** stages of the paper's
hardware methodology:

- **H100 / server** controlled profiling — `train.py` at the repository root
  (this README).
- **Jetson Orin Nano** embedded validation — the [`jetson/`](jetson/) folder
  (Dockerized JetPack PyTorch pipeline; see [`jetson/README.md`](jetson/README.md)).

> **Scope:** classification accuracy and macro-F1 on a `T=3` frame (one-second,
> 2 Hz) early-anticipation window, plus the H100 hardware leaderboard and the
> Jetson Orin Nano edge hardware benchmark.

---

## Table of contents
- [Highlights](#highlights)
- [Method at a glance](#method-at-a-glance)
- [Installation](#installation)
- [Datasets](#datasets)
- [Quick start](#quick-start)
- [Command-line reference](#command-line-reference)
- [Outputs](#outputs)
- [Reproducibility &amp; fairness protocol](#reproducibility--fairness-protocol)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [Citing](#citing)
- [License](#license)

---

## Highlights

- **15 systems × 3 precisions.** Five single backbones and all
  `C(5,2)=10` pairwise hybrids, each at FP32 / FP16 / weight-only INT8.
- **Accuracy + hardware in one run.** Macro-F1 from a frozen-backbone shared
  head, alongside metered throughput, board power, peak VRAM, and energy/frame.
- **Paper-faithful protocol.** Temporal-transformer head, `T=3` early window,
  z-score (train-only) normalization, ℓ2-normalized feature fusion, seed-42
  deterministic kernels — see [the fairness protocol](#reproducibility--fairness-protocol).
- **Hybrids for free.** Dual-backbone accuracy is trained from cached
  single-backbone features (no extra forward passes); hybrid hardware cost is
  derived under an explicit serial-execution model.
- **Restart-friendly.** Per-backbone and per-hybrid checkpoints mean an
  interrupted SLURM job resumes without recomputation (`--reuse_cache`).

### Backbones

| Key | Checkpoint | Params | Feat. dim | Paradigm |
|---|---|---:|---:|---|
| `dinov2`  | `facebook/dinov2-base`                    | 86.6 M | 768  | Self-supervised distillation |
| `dinov3`  | `facebook/dinov3-vitb16-pretrain-lvd1689m`| 85.7 M | 768  | Self-supervised + Gram |
| `clip`    | `openai/clip-vit-base-patch16`            | 87.5 M | 768  | Contrastive image–text |
| `siglip2` | `google/siglip2-base-patch16-224`         | 92.9 M | 768  | Sigmoid contrastive |
| `qwen3vl` | `Qwen/Qwen3-VL-2B-Instruct`               | 2.0 B  | 2048 | Full multimodal VLM |

---

## Method at a glance

```
T=3 frame clip ─► frozen backbone(s) ─► per-frame features
                                          │
              single:  z-score ───────────┤
              hybrid:  ℓ2-norm each ─► concat ─► z-score
                                          │
                                          ▼
                        shared temporal-transformer head ─► maneuver class
```

- **Single:** `feat` → z-score → head.
- **Hybrid `(A,B)`:** `[ f_A/‖f_A‖ ; f_B/‖f_B‖ ]` → z-score → head
  (`d = 1536` for dual-vision, `2816` for Qwen hybrids).
- **Head (paper §III-C):** linear proj → `d_model=256`, learnable `[CLS]` +
  sinusoidal positional encoding, 2-layer transformer (4 heads, FFN 512,
  pre-LN, GELU, dropout 0.1), MLP head `LN → 256→128 → GELU → 128→C`
  (1.29–1.81 M trainable params).

---

## Installation

Requires Python 3.10+ and an NVIDIA GPU with a working CUDA toolchain for the
hardware measurements (the accuracy path also runs on CPU).

```bash
git clone <your-fork-url>
cd benchmark-jetson-h100-3frames

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Credentials (gated checkpoints)

DINOv3 and Qwen3-VL are gated on the Hugging Face Hub. Provide a read token
through the environment or a local `.env` file — **never commit it**:

```bash
cp .env.example .env
# then edit .env and set HF_TOKEN=hf_xxx
```

`train.py` loads `.env` at import time (existing environment variables take
precedence). You can also point at datasets the same way via `CARLA_DATA_ROOT`
and `DAAD_DATA_ROOT`.

---

## Datasets

Two corpora, selected with `--dataset`. Each is read as **one clip per
recording**, taking the first `T=3` frames (clips shorter than 3 frames are
tail-padded by repeating the last frame).

**CARLA** — simulated, 9 classes, `split_first` layout:

```
CARLA_DATA_ROOT/
  ├── train/<ClassName>/<clip_id>/frame_*.jpg
  ├── val/<ClassName>/<clip_id>/frame_*.jpg
  └── test/<ClassName>/<clip_id>/frame_*.jpg
```

**DAAD** — real-world, 7 classes, `class_first` layout:

```
DAAD_DATA_ROOT/
  └── <ClassName>/{train,val,test}/<clip_id>/frame_*.jpg
```

Class folder names must match the dataset's class list (`--class_names` to
override). Splits are disjoint at the recording level.

---

## Quick start

```bash
# Full CARLA grid (all backbones + precisions + hybrids + tables):
python train.py --dataset carla --out_dir ./hw_out_carla \
    --data_root /path/to/carla

# Full DAAD grid:
python train.py --dataset daad --out_dir ./hw_out_daad \
    --data_root /path/to/daad

# Quick smoke test (5% stratified subsample, tiny timing subset):
python train.py --dataset carla --data_root /path/to/carla \
    --data_frac 0.05 --energy_clips 64 --out_dir ./hw_out_smoke
```

On a SLURM cluster:

```bash
DATASET=carla sbatch run.sh      # or DATASET=daad
```

### Parallel / resumable runs

```bash
# One backbone per array task (writes feat_cache + <backbone>.json):
python train.py --dataset carla --backbone dinov3 --out_dir ./hw_out_carla

# After all five singles finish: compose hybrids, then build tables/report:
python train.py --hybrids_only --out_dir ./hw_out_carla
python train.py --aggregate    --out_dir ./hw_out_carla
```

---

## Command-line reference

`python train.py --help` prints the full, self-documenting list. The most
common options:

| Flag | Default | Description |
|---|---|---|
| `--dataset {carla,daad}` | `carla` | Preset that fills dataset-dependent defaults. |
| `--data_root PATH` | env / preset | Dataset root (or set `CARLA_DATA_ROOT`/`DAAD_DATA_ROOT`). |
| `--out_dir PATH` | `./hw_out` | Output directory for caches, JSONs, tables, report. |
| `--backbone {…}` | all | Run a single backbone instead of the full grid. |
| `--precisions …` | `fp32 fp16 int8` | Subset of precisions to evaluate. |
| `--num_frames N` | `3` | Early-window frames per clip (`T`). |
| `--data_frac F` | `1.0` | Stratified fraction of each split (`(0,1]`). |
| `--n_seeds N` | `1` | Head-training seeds (paper uses seed 42). |
| `--head {transformer,mlp}` | `transformer` | Probe head (transformer is the paper default). |
| `--reuse_cache` | off | Reuse `feat_cache/*.pt` and skip finished hybrids. |
| `--hybrids_only` / `--aggregate` | off | Run only that stage from existing artifacts. |
| `--log_level {DEBUG,INFO,WARNING,ERROR}` | `INFO` | Console verbosity. |

Selecting `--dataset` auto-applies the paper-aligned protocol (CARLA: batch
256, class-weighting on; DAAD: batch 32, class-weighting on; both `T=3`, 60
epochs, patience 10, seed 42). Any preset value can be overridden explicitly.
Invalid numeric arguments (e.g. `--data_frac 1.5`) are rejected with a clear
message.

---

## Outputs

Everything lands under `--out_dir`:

| Path | Contents |
|---|---|
| `feat_cache/<backbone>_<prec>.pt` | Cached per-frame features per split (reused by hybrids). |
| `<backbone>.json` | Per-precision hardware rows + accuracy for one single backbone. |
| `hybrids.json`, `hybrids/<a>__<b>.json` | Per-precision accuracy for every hybrid. |
| `summary.json` | Machine-readable singles + hybrids + derived hybrid costs. |
| `latex_tables.txt` | Paper-style LaTeX table fragments. |
| `report.md` | Human-readable methodology, leaderboard, per-class, confusion. |
| `env.json` | Captured environment (GPU, driver, library versions, numerics policy). |

---

## Reproducibility &amp; fairness protocol

Enforced in code and recorded in `env.json`:

- **True FP32.** TF32 disabled for matmul *and* cuDNN; `cudnn.deterministic=True`,
  `cudnn.benchmark=False`; global seed 42.
- **Identical head for all 15 systems** — only the input projection changes with
  feature width, so accuracy gaps reflect the representation, not the classifier.
- **Leakage-free normalization.** z-score statistics fit on the train split only.
- **Untimed preprocessing.** Image decode and processor calls (including Qwen
  tokenization/packing) run *outside* the measurement window; only H2D +
  forward + D2H are timed. Warmup iterations are isolated and the GPU cache is
  cleared before the timed region.
- **Metered energy.** NVML on-board energy counter integrated around each timed
  window (power-poll integration as fallback); idle power measured and reported.
- **Weight-only INT8 (W8A16).** torchao `Int8WeightOnly` for the ViT encoders
  (bf16 activations to avoid fp16 overflow on DINOv3 / SigLIP-2), bitsandbytes
  LLM.int8 for Qwen; the kernel path is recorded per row.
- **Derived hybrid cost** under a serial-execution model: throughput
  `1/(1/thr_A + 1/thr_B)`, energy `E_A + E_B`, power = energy-weighted
  time-average. Marked as estimates in the tables.

---

## Project layout

```
.
├── train.py            # H100/server benchmark (data, backbones, head, profiling, aggregation)
├── run.sh              # SLURM submission wrapper
├── requirements.txt    # pinned dependency floors
├── .env.example        # template for HF_TOKEN / dataset roots
├── CITATION.cff        # citation metadata
├── LICENSE             # MIT
├── README.md
└── jetson/             # Jetson Orin Nano edge-validation pipeline
    ├── main.py            # edge hardware measurements (throughput, power, energy)
    ├── run.sh             # full-suite runner (ViTs + Qwen3-VL + aggregate)
    ├── Dockerfile         # CUDA-enabled JetPack PyTorch image
    ├── docker-compose.yaml
    ├── .env.example       # DATA_ROOT / HF_TOKEN / BASE_IMAGE
    └── README.md
```

---

## Troubleshooting

- **`401 / gated repo` on model download** — set `HF_TOKEN` (see
  [Credentials](#credentials-gated-checkpoints)) and accept the model's license
  on its Hugging Face page.
- **CUDA out of memory** — the grid skips an OOM precision and frees the GPU
  before continuing; reduce `--batch_size`, or run one `--backbone` at a time.
- **`no CUDA — energy numbers will be meaningless`** — expected on CPU; the
  accuracy path still works, hardware metrics do not.
- **Qwen3-VL fails to load** — needs `transformers>=4.57`; upgrade the package.
- **Wrong GPU is metered on a shared node** — NVML handles are resolved through
  `CUDA_VISIBLE_DEVICES`, so launch with it set to the allocated device.

---

## Citing

If you use this benchmark, please cite the paper (see `CITATION.cff`):

```bibtex
@article{abedinia2026hybrid,
  title   = {When is Hybrid Better? Hardware-Aware Benchmarking of Single and Dual
             Visual Backbones for Real-Time Driving Scenario Video Understanding},
  author  = {Abedinia, Aydin and Lazzaroni, Luca and Berta, Riccardo and
             Fresta, Matteo and Ballout, Hadi and Pighetti, Alessandro and
             Bellotti, Francesco},
  journal = {IEEE Journal on Emerging and Selected Topics in Circuits and Systems},
  year    = {2026}
}
```

---

## License

Released under the [MIT License](LICENSE).

This project received funding from the European Union's Horizon 2020 research
and innovation programme under grant agreement No 101006664.
