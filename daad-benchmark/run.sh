#!/bin/bash
#SBATCH --partition=gpushort
#SBATCH --account=pilot_sae_gpu
#SBATCH -J daad16
#SBATCH -o %x.o%j
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 1:0:0
#SBATCH --gres=gpu:1

# =============================================================================
# DAAD 16-frame maneuver classification (new approach).
#
# Uses ALL 16 frames in each DAAD clip folder as one input -> one label
# (not the T=3 early-window slice used by the CARLA benchmark), with a deeper
# temporal transformer head.
#
# Usage:
#   Default (DINOv3, fp16, singles only):
#     DATA_ROOT=/path/to/DAAD sbatch run.sh
#
#   All 5 single backbones at fp32 + fp16 + int8:
#     ALL_BACKBONES=1 PRECISIONS="fp32 fp16 int8" DATA_ROOT=/path/to/DAAD sbatch run.sh
#
#   Full run (all backbones x precisions + hybrids + late fusion + report):
#     MODE=full ALL_BACKBONES=1 PRECISIONS="fp32 fp16 int8" \
#       DATA_ROOT=/path/to/DAAD sbatch run.sh
#
#   Hybrids only at all precisions (requires those singles already cached):
#     MODE=hybrids PRECISIONS="fp32 fp16 int8" sbatch run.sh
#
#   Late fusion only (average several backbones' head probabilities):
#     MODE=fusion FUSION_BACKBONES="dinov3 clip dinov2" sbatch run.sh
#
#   Aggregate only (rebuild report from existing JSONs):
#     MODE=aggregate PRECISIONS="fp32 fp16 int8" sbatch run.sh
#
#   Pick a specific backbone / precision:
#     BACKBONE=siglip2 PRECISIONS=fp32 DATA_ROOT=/path/to/DAAD sbatch run.sh
#
#   Reuse cached features, just retrain a bigger head:
#     REUSE_CACHE=1 D_MODEL=768 ENC_LAYERS=6 ENC_HEADS=12 FFN=3072 MLP_DEPTH=3 \
#       BACKBONE=dinov3 sbatch run.sh
#
#   Accuracy bundle (on by default): FEAT_MODE rich, FRAME_DROPOUT, MIXUP_ALPHA,
#   LOSS focal, FOCAL_GAMMA, BALANCED_SAMPLER. Ablate e.g.:
#     FEAT_MODE=pooled LOSS=ce BALANCED_SAMPLER=0 sbatch run.sh
#
#   Local (no SLURM): just `bash run.sh` after exporting DATA_ROOT.
# =============================================================================

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"

# ---- configurable via environment -------------------------------------------
BACKBONE="${BACKBONE:-dinov3}"          # dinov2 | dinov3 | clip | siglip2 | qwen3vl
# PRECISIONS is a space-separated list, e.g. "fp32 fp16 int8". Singles are
# extracted/trained once per precision; hybrids/fusion/aggregate use the list.
# (PRECISION, singular, still works as a one-precision shortcut.)
PRECISIONS="${PRECISIONS:-${PRECISION:-fp16}}"   # fp32 | fp16 | int8 (any subset)
DATA_ROOT="${DATA_ROOT:-${DAAD_DATA_ROOT:-}}"
OUT_DIR="${OUT_DIR:-./out_daad16}"
N_SEEDS="${N_SEEDS:-1}"
SEED="${SEED:-42}"
REUSE_CACHE="${REUSE_CACHE:-0}"
ALL_BACKBONES="${ALL_BACKBONES:-0}"
MODE="${MODE:-singles}"                 # full | singles | hybrids | fusion | aggregate

# Head / optimisation (override to scale the model up).
D_MODEL="${D_MODEL:-512}"
ENC_LAYERS="${ENC_LAYERS:-4}"
ENC_HEADS="${ENC_HEADS:-8}"
FFN="${FFN:-2048}"
MLP_HIDDEN="${MLP_HIDDEN:-512}"
MLP_DEPTH="${MLP_DEPTH:-2}"
DROPOUT="${DROPOUT:-0.2}"
EPOCHS="${EPOCHS:-120}"
PATIENCE="${PATIENCE:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"

# Accuracy bundle (frozen-regime; see README). Override to ablate.
FEAT_MODE="${FEAT_MODE:-rich}"          # rich | pooled
FRAME_DROPOUT="${FRAME_DROPOUT:-0.2}"
MIXUP_ALPHA="${MIXUP_ALPHA:-0.2}"
LOSS="${LOSS:-focal}"                   # focal | ce
FOCAL_GAMMA="${FOCAL_GAMMA:-1.5}"
BALANCED_SAMPLER="${BALANCED_SAMPLER:-1}"   # 1 = on, 0 = off
NO_CLASS_WEIGHTED="${NO_CLASS_WEIGHTED:-0}"  # 1 = disable inverse-freq class weighting
FUSION_BACKBONES="${FUSION_BACKBONES:-}"    # empty = all cached; e.g. "dinov3 clip dinov2"

# Load .env (HF_TOKEN, DAAD_DATA_ROOT, ...) from here or the repo root.
for ENV_FILE in ".env" "../.env"; do
    if [ -f "$ENV_FILE" ]; then
        set -a
        # shellcheck disable=SC1090
        source "$ENV_FILE"
        set +a
    fi
done
DATA_ROOT="${DATA_ROOT:-${DAAD_DATA_ROOT:-}}"

if command -v module >/dev/null 2>&1; then
    module purge
    module load miniforge
fi

# Requirements are shared with the root project.
pip install --quiet --user -r ../requirements.txt || true

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export MALLOC_ARENA_MAX=2

echo "[job] DAAD-16frame  mode=${MODE}  backbone=${BACKBONE}  precisions=${PRECISIONS}"
echo "[job] data_root=${DATA_ROOT:-<unset>}  out_dir=${OUT_DIR}  started: $(date)"

reuse_flag=""
[ "$REUSE_CACHE" = "1" ] && reuse_flag="--reuse_cache"

data_flag=""
[ -n "${DATA_ROOT}" ] && data_flag="--data_root ${DATA_ROOT}"

# Common head / optimisation flags passed to every training call.
bal_flag="--balanced_sampler"
[ "$BALANCED_SAMPLER" = "0" ] && bal_flag="--no-balanced_sampler"
ncw_flag=""
[ "$NO_CLASS_WEIGHTED" = "1" ] && ncw_flag="--no_class_weighted"
HEAD_FLAGS="--d_model $D_MODEL --enc_layers $ENC_LAYERS --enc_heads $ENC_HEADS
            --ffn $FFN --mlp_hidden $MLP_HIDDEN --mlp_depth $MLP_DEPTH
            --dropout $DROPOUT --epochs $EPOCHS --patience $PATIENCE
            --batch_size $BATCH_SIZE --n_seeds $N_SEEDS --seed $SEED
            --feat_mode $FEAT_MODE --frame_dropout $FRAME_DROPOUT
            --mixup_alpha $MIXUP_ALPHA --loss $LOSS --focal_gamma $FOCAL_GAMMA
            $bal_flag $ncw_flag"

# ---- run one single backbone at one precision -------------------------------
run_one() {
    local bb="$1" prec="$2"
    echo "[job] === single: ${bb} @ ${prec} ==="
    # shellcheck disable=SC2086
    python -u train.py \
        --backbone   "$bb"     \
        --precision  "$prec"   \
        --out_dir    "$OUT_DIR" \
        $HEAD_FLAGS            \
        $data_flag $reuse_flag
}

# ---- run all singles (every requested backbone x precision) -----------------
run_singles() {
    local backbones="$BACKBONE"
    [ "$ALL_BACKBONES" = "1" ] && backbones="dinov2 dinov3 clip siglip2 qwen3vl"
    for bb in $backbones; do
        for prec in $PRECISIONS; do
            run_one "$bb" "$prec" || echo "[warn] ${bb}@${prec} failed — continuing"
        done
    done
}

# ---- hybrids ----------------------------------------------------------------
run_hybrids() {
    echo "[job] === HYBRIDS ==="
    # shellcheck disable=SC2086
    python -u train.py \
        --hybrids_only             \
        --precisions $PRECISIONS   \
        --out_dir    "$OUT_DIR"    \
        $HEAD_FLAGS                \
        $reuse_flag
    echo "[job] Hybrids finished: $(date)"
}

# ---- late fusion ------------------------------------------------------------
run_fusion() {
    echo "[job] === LATE FUSION ==="
    local fb_flag=""
    [ -n "$FUSION_BACKBONES" ] && fb_flag="--fusion_backbones $FUSION_BACKBONES"
    # shellcheck disable=SC2086
    python -u train.py \
        --late_fusion              \
        --precisions $PRECISIONS   \
        --out_dir    "$OUT_DIR"    \
        $HEAD_FLAGS $fb_flag
    echo "[job] Late fusion finished: $(date)"
}

# ---- aggregate --------------------------------------------------------------
run_aggregate() {
    echo "[job] === AGGREGATE ==="
    # shellcheck disable=SC2086
    python -u train.py \
        --aggregate                \
        --precisions $PRECISIONS   \
        --out_dir    "$OUT_DIR"
    echo "[job] Aggregate finished: $(date)"
}

# ---- dispatch ---------------------------------------------------------------
case "$MODE" in
    full)
        run_singles
        run_hybrids
        run_fusion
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
    fusion)
        run_fusion
        run_aggregate
        ;;
    aggregate)
        run_aggregate
        ;;
    *)
        echo "[error] Unknown MODE='$MODE'. Use: full | singles | hybrids | fusion | aggregate"
        exit 1
        ;;
esac

echo "[job] All done: $(date)"
