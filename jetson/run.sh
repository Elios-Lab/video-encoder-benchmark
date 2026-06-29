#!/usr/bin/env bash
# run.sh - Automate JETCAS edge benchmark on Jetson Orin Nano

set -euo pipefail

# Load .env first so DATA_ROOT default is available before arg parsing
if [ -f "$(dirname "$0")/.env" ]; then
    set -o allexport
    # shellcheck source=.env
    source "$(dirname "$0")/.env"
    set +o allexport
fi

# Data root — pass as the first arg or set DATA_ROOT in .env (no built-in default).
DATA_ROOT="${1:-${DATA_ROOT:-}}"
if [ $# -ge 1 ]; then shift; fi
if [ -z "${DATA_ROOT}" ]; then
    echo "[error] DATA_ROOT is unset. Pass it as the first argument or set it in .env." >&2
    exit 1
fi

ADDITIONAL_ARGS=("$@")

OUT_DIR="./hw_out"
echo "=== Starting JETCAS Benchmarks on Jetson ==="
echo "Data root: ${DATA_ROOT}"
echo "Output directory: ${OUT_DIR}"
echo "Additional args: ${ADDITIONAL_ARGS[*]}"

# List of backbones to run
VIT_BACKBONES=("clip" "siglip2" "dinov3" "dinov2")
VLM_BACKBONES=("qwen3vl")

# 1. Run ViT backbones with batch_size=32 (default)
for b in "${VIT_BACKBONES[@]}"; do
    echo ""
    echo "------------------------------------------------------------"
    echo "Running Backbone: $b"
    echo "------------------------------------------------------------"
    # `|| echo` so an uncatchable native crash (e.g. a CUDA abort) in one
    # backbone doesn't take down the whole suite + the aggregate step below.
    python3 main.py --backbone "$b" --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}" \
        --batch_size 32 --num_frames 3 "${ADDITIONAL_ARGS[@]}" \
        || echo "[warn] backbone $b exited non-zero; continuing"
done

# 2. Run Qwen3-VL with smaller batch_size=2 (to avoid Out-Of-Memory on Jetson Orin Nano).
#    Skip fp32: the full Qwen3-VL-2B checkpoint in fp32 (~8GB + activations +
#    CUDA context) cannot fit in the 8GB unified memory, and the cached vision
#    tower is saved from an fp16 load anyway — so a true fp32 reference does not
#    exist for this backbone. The paper table must footnote that Qwen3-VL's
#    "full-precision" column is fp16, not fp32 (the aggregate step does this
#    fallback explicitly). We run fp16 and int8.
#    NOTE: Qwen batches at clip granularity (8 images/forward vs 32 for ViTs)
#    and uses native dynamic resolution — both are recorded in the result rows
#    (frames_per_forward, mean_pixels_per_img) and must be disclosed.
for b in "${VLM_BACKBONES[@]}"; do
    echo ""
    echo "------------------------------------------------------------"
    echo "Running Backbone: $b (VLM - optimized batch size)"
    echo "------------------------------------------------------------"
    python3 main.py --backbone "$b" --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}" \
        --batch_size 2 --num_frames 3 --precisions fp16 int8 "${ADDITIONAL_ARGS[@]}" \
        || echo "[warn] backbone $b exited non-zero; continuing"
done

# 3. Aggregate all results to generate LaTeX tables
echo ""
echo "------------------------------------------------------------"
echo "Aggregating Benchmark Results"
echo "------------------------------------------------------------"
python3 main.py --aggregate --out_dir "${OUT_DIR}"

echo "=== Benchmarks Completed ==="