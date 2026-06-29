# DAAD 16-frame maneuver classification (new approach)

A self-contained, **accuracy-focused** variant of the
[CARLA benchmark](../carla-benchmark/) for the DAAD driving dataset. It differs
from `../carla-benchmark/train.py` in two ways:

1. **Data — all 16 frames, not a time window.**
   The CARLA pipeline keeps only the first 3 frames (the opening ~1 s) of each
   clip. DAAD clip folders already contain exactly 16 pre-extracted frames:

   ```
   DAAD_ROOT/<ClassName>/{train,val,test}/<uuid>/frame_000.jpg … frame_015.jpg
   ```

   This script feeds **all 16 frames** as one sequence → one maneuver label,
   spanning the whole maneuver rather than just its first second. Clips with
   more frames are uniformly down-sampled to 16; shorter clips are tail-padded.

2. **Head — a deeper temporal transformer.**
   Instead of the small paper head (d_model=256, 2 layers, 4 heads), this uses a
   `DeepTemporalHead`: d_model=512, 4 pre-LN layers, 8 heads, FFN 2048, a dual
   `[CLS]` + learned-attention-pooling read-out, and a deep residual-MLP
   classifier (~10× more trainable parameters; scale it further from the CLI).

The frozen-backbone probing protocol is otherwise the same as the paper:
features cached per split, z-score fit on train only, early stopping on
validation macro-F1, test touched once.

## Accuracy bundle (on by default)

To push macro-F1 well past a plain pooled-token probe **without unfreezing the
backbone**, the following are enabled by default (all toggleable / ablatable):

- **Richer per-frame features** (`--feat_mode rich`): each frame becomes
  `[CLS ; mean(patch tokens) ; std(patch tokens)]` (ViT/CLIP/SigLIP) or
  `[masked-mean ; masked-std]` (Qwen) — ~3× wider, exposing spatial road/lane
  structure a single global token discards. This is the biggest frozen-regime
  lever. (`--feat_mode pooled` restores the old single-token input.)
- **Regularisation for small data**: per-sample **frame dropout**
  (`--frame_dropout`, default 0.2) and **feature mixup** (`--mixup_alpha`,
  default 0.2).
- **Imbalance handling for macro-F1**: **focal loss** (`--loss focal`,
  `--focal_gamma 1.5`) and a **class-balanced batch sampler**
  (`--balanced_sampler`, default on — it replaces inverse-frequency loss
  weighting to avoid double-correcting).
- **Ensembling**: seeds are averaged at the **probability** level (a seed
  ensemble, reported next to the mean ± std), and **late fusion**
  (`--late_fusion`) averages several backbones' head softmaxes — often stronger
  than the feature-concat hybrids.

> ⚠️ Horizontal-flip augmentation is intentionally **not** used: it swaps
> Left↔Right turns / lane changes and would corrupt the labels.

Ablate the bundle to recover the plain probe:

```bash
python train.py --backbone dinov3 --reuse_cache --out_dir ./out_daad16 \
    --feat_mode pooled --loss ce --no-balanced_sampler \
    --frame_dropout 0 --mixup_alpha 0
```

## Quick start

```bash
# from this directory
export HF_TOKEN=hf_xxx                 # gated checkpoints (DINOv3, Qwen3-VL)
python train.py --backbone dinov3 --data_root /path/to/DAAD --out_dir ./out_daad16
```

### Full workflow — single backbones (fp32 / fp16 / int8) then hybrids

A single-backbone run does ONE backbone at ONE precision and caches its
features. Run it once per (backbone, precision); hybrids and late fusion then
compose those caches. Pure `python` (no SLURM):

```bash
export HF_TOKEN=hf_xxx
ROOT=/path/to/DAAD
OUT=./out_daad16

# 1) Singles — every backbone at every precision (caches features each time)
for bb in dinov2 dinov3 clip siglip2 qwen3vl; do
  for prec in fp32 fp16 int8; do
    python train.py --backbone "$bb" --precision "$prec" \
        --data_root "$ROOT" --out_dir "$OUT"
  done
done

# 2) Hybrids — all 10 pairs, at all three precisions, from the cached features
python train.py --hybrids_only --precisions fp32 fp16 int8 --out_dir "$OUT"

# 3) (optional) Late fusion of the strongest backbones
python train.py --late_fusion --fusion_backbones dinov3 clip dinov2 \
    --precisions fp32 fp16 int8 --out_dir "$OUT"

# 4) Build the combined leaderboard / report (no GPU needed)
python train.py --aggregate --precisions fp32 fp16 int8 --out_dir "$OUT"
```

`int8` is weight-only **W8A16** (see [Precisions](#precisions-fp32--fp16--int8))
and needs a CUDA GPU. The SLURM wrapper below does the same loop in one job.

Reuse cached features and just retrain a bigger head:

```bash
python train.py --backbone dinov3 --reuse_cache --out_dir ./out_daad16 \
    --d_model 768 --enc_layers 6 --enc_heads 12 --ffn 3072 --mlp_depth 3
```

## Precisions: fp32 / fp16 / int8

Each backbone is run independently per precision; the features are cached as
`feat_cache/<backbone>_<prec>_<feat_mode>_16f.pt`, so hybrids and late fusion
reuse them with no extra forward passes.

- **fp32 / fp16** — true IEEE FP32 and half precision.
- **int8** — weight-only **W8A16** (int8 weights, 16-bit activations): torchao
  `Int8WeightOnly` for the ViT/CLIP/SigLIP encoders (bf16 activations, since
  fp16 overflows DINOv3 / SigLIP-2 once quantised), bitsandbytes LLM.int8 for
  Qwen. These come from the shared [`../requirements.txt`](../requirements.txt)
  (`torchao`, `bitsandbytes`); int8 needs a CUDA GPU.

## Running on SLURM

```bash
# Single backbone, fp16 (default)
DATA_ROOT=/path/to/DAAD sbatch run.sh

# All 5 single backbones at fp32 + fp16 + int8 (one job, loops internally)
ALL_BACKBONES=1 PRECISIONS="fp32 fp16 int8" DATA_ROOT=/path/to/DAAD sbatch run.sh

# Full run: all backbones x precisions + 10 hybrids + late fusion + report
MODE=full ALL_BACKBONES=1 PRECISIONS="fp32 fp16 int8" \
    DATA_ROOT=/path/to/DAAD sbatch run.sh

# Hybrids only at all three precisions (after the singles are cached)
MODE=hybrids PRECISIONS="fp32 fp16 int8" sbatch run.sh

# Late fusion of chosen backbones (after their singles are cached)
MODE=fusion FUSION_BACKBONES="dinov3 clip dinov2" sbatch run.sh

# Rebuild the aggregate report from existing JSONs (no GPU needed)
MODE=aggregate PRECISIONS="fp32 fp16 int8" sbatch run.sh
```

`PRECISIONS` is a space-separated subset of `fp32 fp16 int8` (default `fp16`).
Locally (no SLURM): replace `sbatch` with `bash`.

## Hybrid systems

Hybrids are all 10 pairwise combinations of the 5 backbones
(`dinov2+dinov3`, `dinov2+clip`, …, `siglip2+qwen3vl`). They are derived by
composing cached features — the backbones are **not** re-run. Per-sample, per-frame
features from each backbone are L2-normalised and concatenated, then the
`DeepTemporalHead` is trained on the combined representation using the same
protocol as the singles.

A hybrid for a precision is only built if **both** backbones have a cache for
that precision, so run the singles for every precision you want hybrids at
first. Typical workflow on SLURM:

```
1. All singles, all precisions   ALL_BACKBONES=1 PRECISIONS="fp32 fp16 int8" DATA_ROOT=... sbatch run.sh
2. Hybrids (reads from cache)     MODE=hybrids PRECISIONS="fp32 fp16 int8" sbatch run.sh
3. Aggregate report any time      MODE=aggregate PRECISIONS="fp32 fp16 int8" sbatch run.sh
```

Equivalently without SLURM:

```bash
python train.py --hybrids_only --precisions fp32 fp16 int8 --out_dir ./out_daad16
python train.py --aggregate    --precisions fp32 fp16 int8 --out_dir ./out_daad16
```

## Key options

| Flag | Default | Description |
|---|---|---|
| `--backbone` | `dinov3` | `dinov2` / `dinov3` / `clip` / `siglip2` / `qwen3vl` |
| `--precision` | `fp16` | `fp32` / `fp16` / `int8` (single-backbone runs) |
| `--precisions` | `fp16` | space-separated subset of `fp32 fp16 int8` (`--hybrids_only` / `--late_fusion` / `--aggregate`) |
| `--data_root` | `DAAD_DATA_ROOT` | DAAD root (`<Class>/{train,val,test}/<uuid>/`) |
| `--num_frames` | `16` | frames per clip |
| `--d_model` / `--enc_layers` / `--enc_heads` / `--ffn` | `512`/`4`/`8`/`2048` | transformer size |
| `--mlp_hidden` / `--mlp_depth` | `512`/`2` | classifier MLP size |
| `--epochs` / `--patience` | `120`/`20` | training budget / early stop |
| `--n_seeds` | `1` | seeds to average (and seed-ensemble) |
| `--feat_mode` | `rich` | `rich` (CLS+patch mean/std) or `pooled` (token only) |
| `--frame_dropout` | `0.2` | fraction of the 16 frames dropped per step |
| `--mixup_alpha` | `0.2` | feature-mixup strength (0 disables) |
| `--loss` / `--focal_gamma` | `focal`/`1.5` | classification loss |
| `--balanced_sampler` | on | class-balanced sampler (`--no-balanced_sampler` off) |
| `--reuse_cache` | off | reuse `feat_cache/*_<mode>_16f.pt` |
| `--no_class_weighted` | off | disable inverse-frequency class weighting |
| `--hybrids_only` | off | skip extraction; train heads on all pairwise pairs |
| `--late_fusion` / `--fusion_backbones` | off / all | average several backbones' head softmaxes |
| `--aggregate` | off | build `summary.json` + `report_aggregate.md` from existing JSONs |

`run.sh` environment variables mirror the flags above: `BACKBONE`, `PRECISIONS`
(space-separated, e.g. `"fp32 fp16 int8"`), `DATA_ROOT`, `OUT_DIR`, `MODE`
(`full` / `singles` / `hybrids` / `fusion` / `aggregate`), `ALL_BACKBONES`,
`FUSION_BACKBONES`, `REUSE_CACHE`, `N_SEEDS`,
`SEED`, the head-size variables (`D_MODEL`, `ENC_LAYERS`, `ENC_HEADS`, `FFN`,
`MLP_HIDDEN`, `MLP_DEPTH`, `DROPOUT`, `EPOCHS`, `PATIENCE`, `BATCH_SIZE`), and the
accuracy-bundle variables (`FEAT_MODE`, `FRAME_DROPOUT`, `MIXUP_ALPHA`, `LOSS`,
`FOCAL_GAMMA`, `BALANCED_SAMPLER`, `NO_CLASS_WEIGHTED`).

## Outputs (under `--out_dir`)

| Path | Contents |
|---|---|
| `feat_cache/<backbone>_<prec>_<mode>_16f.pt` | cached 16-frame features per split |
| `result_<backbone>_<prec>.json` | single-backbone metrics + config |
| `report_<backbone>_<prec>.md` | test metrics (incl. seed ensemble), per-class, confusion |
| `hybrids.json`, `hybrids/<a>__<b>.json` | all hybrid pair metrics + per-pair checkpoints |
| `late_fusion.json` | late-fusion (probability-averaged) metrics per precision |
| `summary.json` | combined singles + hybrids + late fusion (machine-readable) |
| `report_aggregate.md` | leaderboard + tables for all systems |

## Pushing past ~65% macro-F1

The bundle above targets the strong end of the **frozen** regime. Frozen
features ultimately cap accuracy; to go higher, fine-tune the backbone (LoRA on
the last blocks, or unfreeze the last 2–4 transformer blocks) and train
end-to-end — a different, more expensive protocol than this frozen-probe script.

Requirements are shared with the root project (`../requirements.txt`).
