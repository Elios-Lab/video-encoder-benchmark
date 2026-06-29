#!/bin/bash
#SBATCH --partition=gpushort
#SBATCH --account=pilot_sae_gpu
#SBATCH -J hw_benchmark
#SBATCH -o %x.o%j
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 1:0:0
#SBATCH --gres=gpu:1

# =============================================================================
# Usage:
#   Full run (singles + hybrids + aggregate):
#     DATASET=daad sbatch run.sh
#
#   Singles only (all backbones, all precisions):
#     MODE=singles DATASET=daad sbatch run.sh
#
#   One backbone only:
#     MODE=singles BACKBONE=qwen3vl DATASET=daad sbatch run.sh
#
#   Hybrids only (requires singles already done):
#     MODE=hybrids DATASET=daad sbatch run.sh
#
#   Aggregate only (rebuild tables/report from existing JSONs):
#     MODE=aggregate DATASET=daad sbatch run.sh
# =============================================================================

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"

# ---- configurable via environment -------------------------------------------
DATASET="${DATASET:-daad}"          # daad | carla
MODE="${MODE:-full}"                # full | singles | hybrids | aggregate
BACKBONE="${BACKBONE:-}"            # empty = all backbones; e.g. qwen3vl
PRECISIONS="${PRECISIONS:-fp32 fp16 int8}"
ENERGY_CLIPS="${ENERGY_CLIPS:-2000}"
POWER_HZ="${POWER_HZ:-100}"
SEED="${SEED:-42}"
OUT_DIR="${OUT_DIR:-./hw_out_${DATASET}}"

# Load .env (picks up HF_TOKEN, DAAD_DATA_ROOT, CARLA_DATA_ROOT, etc.)
if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

if command -v module >/dev/null 2>&1; then
    module purge
    module load miniforge
fi

pip install --quiet --user -r requirements.txt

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
        --retrain_head                  \
        --reuse_cache                   \
        --no_hybrids                    \
        --seed         "$SEED"          \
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
