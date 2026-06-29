#!/bin/bash
#SBATCH --partition=gpushort
#SBATCH --account=pilot_sae_gpu
#SBATCH -J carla_benchmark
#SBATCH -o %x.o%j
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 1:0:0
#SBATCH --gres=gpu:1

# =============================================================================
# CARLA hardware-aware benchmark (T=3 early-window, 2 Hz: 0.0/0.5/1.0 s).
# Profiles 5 single backbones + 10 hybrids at FP32/FP16/INT8.
#
# Usage:
#   Full run (singles + hybrids + aggregate):
#     sbatch run.sh
#
#   Singles only (all backbones, all precisions):
#     MODE=singles sbatch run.sh
#
#   One backbone only:
#     MODE=singles BACKBONE=qwen3vl sbatch run.sh
#
#   Hybrids only (requires singles already done):
#     MODE=hybrids sbatch run.sh
#
#   Aggregate only (rebuild tables/report from existing JSONs):
#     MODE=aggregate sbatch run.sh
# =============================================================================

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"

# ---- configurable via environment -------------------------------------------
DATASET="${DATASET:-carla}"         # carla | daad
MODE="${MODE:-full}"                # full | singles | hybrids | aggregate
BACKBONE="${BACKBONE:-}"            # empty = all backbones; e.g. qwen3vl
PRECISIONS="${PRECISIONS:-fp32 fp16 int8}"
ENERGY_CLIPS="${ENERGY_CLIPS:-2000}"
POWER_HZ="${POWER_HZ:-100}"
SEED="${SEED:-42}"
N_SEEDS="${N_SEEDS:-1}"             # head-training seeds (paper uses 1 @ seed 42)
OUT_DIR="${OUT_DIR:-./hw_out_${DATASET}}"

# Load .env (HF_TOKEN, CARLA_DATA_ROOT, DAAD_DATA_ROOT, ...).
# Checked here first, then the repository root (one level up).
for ENV_FILE in ".env" "../.env"; do
    if [ -f "$ENV_FILE" ]; then
        set -a
        # shellcheck disable=SC1090
        source "$ENV_FILE"
        set +a
    fi
done

# Require the dataset root (no built-in default). train.py reads this env var.
DATA_ROOT_VAR="CARLA_DATA_ROOT"
[ "$DATASET" = "daad" ] && DATA_ROOT_VAR="DAAD_DATA_ROOT"
if [ "$MODE" != "aggregate" ] && [ -z "${!DATA_ROOT_VAR:-}" ]; then
    echo "[error] ${DATA_ROOT_VAR} is unset. Set it in .env or the environment." >&2
    exit 1
fi

if command -v module >/dev/null 2>&1; then
    module purge
    module load miniforge
fi

pip install --quiet --user -r ../requirements.txt

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export MALLOC_ARENA_MAX=2
export PYTHONWARNINGS="ignore::FutureWarning:torch"

echo "[job] dataset=${DATASET}  mode=${MODE}  backbone=${BACKBONE:-all}  precisions=${PRECISIONS}"
echo "[job] out_dir=${OUT_DIR}  started: $(date)"

# ---- helper: build the backbone flag ----------------------------------------
backbone_flag=""
if [ -n "$BACKBONE" ]; then
    backbone_flag="--backbone $BACKBONE"
fi

# ---- singles ----------------------------------------------------------------
run_singles() {
    echo "[job] === SINGLES ==="
    # shellcheck disable=SC2086
    python -u train.py \
        --dataset      "$DATASET"       \
        --out_dir      "$OUT_DIR"       \
        --precisions   $PRECISIONS      \
        --energy_clips "$ENERGY_CLIPS"  \
        --power_hz     "$POWER_HZ"      \
        --reuse_cache                   \
        --no_hybrids                    \
        --seed         "$SEED"          \
        --n_seeds      "$N_SEEDS"       \
        $backbone_flag
    echo "[job] Singles finished: $(date)"
}

# ---- hybrids ----------------------------------------------------------------
run_hybrids() {
    echo "[job] === HYBRIDS ==="
    python -u train.py \
        --dataset  "$DATASET" \
        --out_dir  "$OUT_DIR" \
        --hybrids_only
    echo "[job] Hybrids finished: $(date)"
}

# ---- aggregate --------------------------------------------------------------
run_aggregate() {
    echo "[job] === AGGREGATE ==="
    python -u train.py \
        --dataset  "$DATASET" \
        --out_dir  "$OUT_DIR" \
        --aggregate
    echo "[job] Aggregate finished: $(date)"
}

# ---- dispatch ---------------------------------------------------------------
case "$MODE" in
    full)
        run_singles
        run_hybrids
        run_aggregate
        ;;
    singles)
        run_singles
        run_aggregate
        ;;
    hybrids)
        run_hybrids
        run_aggregate
        ;;
    aggregate)
        run_aggregate
        ;;
    *)
        echo "[error] Unknown MODE='$MODE'. Use: full | singles | hybrids | aggregate"
        exit 1
        ;;
esac

echo "[job] All done: $(date)"
