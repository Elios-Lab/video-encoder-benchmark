# Jetson Orin Nano edge benchmark

Embedded-validation pipeline for the paper *When is Hybrid Better? Hardware-Aware
Benchmarking of Single and Dual Visual Backbones for Real-Time Driving Scenario
Video Understanding* (IEEE JETCAS, 2026). It reproduces the **Jetson Orin Nano**
hardware numbers (Table: *Jetson Orin Nano edge hardware benchmark*): directly
measured throughput (img/s), active board power (W), and energy per frame
(mJ/frame) for the five frozen visual backbones at FP32 / FP16 / weight-only INT8.

The high-end **H100 / server** accuracy + profiling pipeline lives in
[`../carla-benchmark/`](../carla-benchmark/) (`train.py`). This folder is the
edge half of the same methodology.

> **Frame protocol:** `T=3` early-anticipation window, matching the paper and the
> server pipeline. Per-frame energy is reported, so it is comparable across both
> platforms.

> **Feature extraction differs from the server pipeline for two backbones**, to
> fit the 8 GB Orin Nano:
> - **CLIP** uses the 512-d contrastive image embedding (`get_image_features`),
>   whereas `../carla-benchmark/` reads the 768-d pooled ViT token.
> - **Qwen3-VL** loads only its **vision tower** (≈1024-d) — the full
>   multimodal model (2048-d on the server) cannot fit on 8 GB.
>
> Throughput / power / energy are unaffected, but the CLIP and Qwen3-VL
> **accuracy-retention** rows therefore come from a different feature width than
> the H100 rows and are not a like-for-like accuracy comparison for those two.
> (DINOv2, DINOv3, SigLIP-2 use the same 768-d token on both platforms.)

---

## What it measures

`main.py` profiles each backbone in `{dinov2, dinov3, clip, siglip2, qwen3vl}`:

1. **Feature-extraction throughput** (img/s) over a fixed extraction loop.
2. **Energy per frame** (mJ) — real board power via `jtop` / NVML / INA3221
   sysfs, integrated over the timed window (no estimation). Idle power is
   measured and subtracted for the "active" figure.
3. **Accuracy retention** — re-extract features at each precision and train the
   same temporal head, reporting Test F1-macro (with `--retrain_head`).

All preprocessing runs **outside** the timed/powered window; only H2D + forward +
feature D2H is timed. Library versions, TF32 flags, and sampler mode are recorded
in the per-backbone JSON.

### Precision policy

| Precision | Weights | Activations | Notes |
|---|---|---|---|
| FP32 | fp32 | fp32 | TF32 explicitly disabled (pure IEEE). |
| FP16 | fp16 | fp16 | Recommended edge precision. |
| INT8 | int8 weight-only | fp16/bf16 | Orin (sm_87) has no native int8 matmul kernel — weights dequantize at matmul, so this measures the memory win, not int8 compute. |

Qwen3-VL-2B runs **FP16 + INT8 only**: the FP32 checkpoint does not fit in the
8 GB unified memory (this is the "memory wall" result in the paper).

---

## Run with Docker (recommended)

The [`Dockerfile`](Dockerfile) builds on NVIDIA's CUDA-enabled Jetson PyTorch
base (`dustynv/pytorch`) so `torch.cuda.is_available()` is `True` on Tegra.

```bash
cp .env.example .env        # set DATA_ROOT, HF_TOKEN, BASE_IMAGE
docker compose up --build   # full suite -> ./hw_out/
```

Real board power needs the host `jtop` service:

```bash
sudo pip3 install jetson-stats
sudo systemctl enable --now jtop.service
```

(`docker-compose.yaml` mounts `/run/jtop.sock`; it falls back to the INA3221
`hwmon` sysfs if the socket is unavailable.)

## Run natively (without Docker)

Requires a CUDA-enabled `torch` for your JetPack (do **not** install the CPU-only
PyPI wheel) plus `transformers>=4.45`, `accelerate`, `scikit-learn`, `Pillow`,
and (for real power) `jetson-stats`.

```bash
# single backbone, all precisions
python3 main.py --backbone dinov3 --data_root /path/to/data \
    --out_dir ./hw_out --num_frames 3 --precisions fp32 fp16 int8

# full suite + LaTeX table
bash run.sh /path/to/data
```

`run.sh` runs the four ViT backbones at batch 32, then Qwen3-VL at batch 2
(FP16/INT8 only), then `python3 main.py --aggregate` to write the LaTeX table.

---

## Outputs (`./hw_out/`)

| Path | Contents |
|---|---|
| `<backbone>.json` | Per-precision throughput, power, energy/frame, F1, env. |
| `latex_tables.txt` | Paper-style LaTeX table (after `--aggregate`). |

---

## Jetson-specific notes

- **`expandable_segments` is forced OFF** (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`).
  The CUDA VMM allocator asserts on Tegra's NvMap/unified-memory stack; the
  legacy `cudaMalloc` path works.
- **Base image must match your L4T release** (`cat /etc/nv_tegra_release`).
  torch ≥ 2.7 is required for DINOv3 / Qwen3-VL on modern `transformers`.
- **INT8 backends are best-effort** at build time: torchao/bitsandbytes are
  installed only if they still allow a model import on the image's torch, so
  FP32/FP16 always work even if an INT8 backend is incompatible.

See the [root README](../README.md) for the full method, datasets, and citation.
