"""train.py — DAAD 16-frame maneuver classification (NEW approach).

This is a *different* data + head recipe from the CARLA benchmark
(`../carla-benchmark/train.py`, which profiles 5 backbones at a `T=3`
early-window snapshot for the hardware paper). Here the goal is **accuracy**,
not hardware profiling, and the recipe changes in two ways:

1. Data — all 16 frames, not a time-window slice
   ------------------------------------------------
   The CARLA pipeline keeps only the first 3 frames of each clip (the opening
   0.0/0.5/1.0 s at 2 fps) — a strict *early-anticipation* window that bypasses
   the maneuver tail. The DAAD recording folders, however, already contain
   exactly 16 pre-extracted frames per clip:

       DAAD_ROOT/<ClassName>/{train,val,test}/<uuid>/frame_000.jpg … frame_015.jpg

   This script uses **all 16 of those frames** as a single input sequence mapped
   to a single maneuver label. Selection is content-based (every frame the
   folder provides), not a clock-based early window, so the head sees the whole
   maneuver, not just its first second. Clips with more than 16 frames are
   uniformly down-sampled to 16; clips with fewer are tail-padded — but the DAAD
   front-frame export is always exactly 16, so neither branch normally fires.

2. Head — a deeper, wider temporal transformer
   --------------------------------------------
   The root probe is the paper's small TemporalHead (d_model=256, 2 layers,
   4 heads, FFN 512 — ~1.3 M params). With 16 frames instead of 3 there is far
   more temporal structure to model, so this script uses a substantially larger
   `DeepTemporalHead`:
     * linear projection -> d_model=512 (default), input LayerNorm + dropout
     * learnable [CLS] + sinusoidal positional encoding (max_len 64)
     * 4-layer pre-LN transformer encoder, 8 heads, FFN 2048, GELU
     * dual sequence read-out: the [CLS] token AND a learned attention-pooled
       summary of the 16 frame tokens are concatenated (2*d_model)
     * a deep residual MLP classifier head (LayerNorm + GELU + dropout)
   -> ~12-25 M trainable params (scales with d_model / depth), all configurable
   from the CLI so the head can be made larger still ("train more, learn more").

3. Accuracy bundle (frozen-regime, all on by default)
   --------------------------------------------------
   To push macro-F1 well past a plain pooled-token probe without unfreezing the
   backbone:
     * Richer per-frame descriptor (`--feat_mode rich`, default): instead of only
       the pooled/CLS token, each frame is `[CLS ; mean(patch tokens) ;
       std(patch tokens)]` (ViT/CLIP/SigLIP) or `[masked-mean ; masked-std]`
       (Qwen) — ~3x wider, capturing spatial road/lane layout, not just a global
       token.
     * Regularisation for a small set: per-sample frame dropout
       (`--frame_dropout`) and feature-space mixup (`--mixup_alpha`).
     * Imbalance handling aimed at macro-F1: focal loss (`--loss focal`,
       `--focal_gamma`) and a class-balanced batch sampler
       (`--balanced_sampler`, on by default; it replaces inverse-frequency loss
       weighting to avoid double-correcting).
     * Ensembling: seeds are averaged at the probability level (a seed ensemble,
       reported alongside the mean +/- std), and `--late_fusion` averages the
       softmax of several backbones' heads (late fusion, often stronger than the
       feature-concat hybrids).

Everything else follows the same fair frozen-probing protocol: the visual
backbone is never updated, features are cached per split, z-score statistics are
fit on train only, early stopping is on validation macro-F1, and the test split
is touched exactly once.

NOTE: horizontal-flip augmentation is intentionally NOT used — it swaps
Left<->Right turns / lane changes and would corrupt the labels.

Usage
-----
    # Extract DINOv3 features (all 16 frames) and train the deep head:
    python train.py --backbone dinov3 --data_root /path/to/DAAD --out_dir ./out

    # Reuse cached features, just retrain a bigger head:
    python train.py --backbone dinov3 --reuse_cache \
        --d_model 768 --enc_layers 6 --enc_heads 12 --ffn 3072 \
        --mlp_depth 3 --out_dir ./out

    # Average over 3 seeds:
    python train.py --backbone dinov3 --n_seeds 3 --out_dir ./out

Credentials / paths
-------------------
    HF_TOKEN          gated checkpoints (DINOv3, Qwen3-VL)   [env or ./.env]
    DAAD_DATA_ROOT    dataset root (overridden by --data_root)
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import itertools
import json
import logging
import math
import os
import platform
import random
from typing import Any, Callable, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger("daad16")


# ==============================================================================
# .env loading (HF_TOKEN, DAAD_DATA_ROOT) — never commit secrets
# ==============================================================================

def _load_dotenv() -> None:
    """Load ``KEY=VALUE`` pairs from a local ``.env`` into ``os.environ``.

    Looks first beside this script, then in the repository root, so a single
    shared ``.env`` works for every sub-benchmark. Existing environment
    variables are never overwritten.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for env_file in (os.path.join(here, ".env"),
                     os.path.join(os.path.dirname(here), ".env")):
        if not os.path.isfile(env_file):
            continue
        with open(env_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a concise, timestamped console logger (idempotent)."""
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S"))
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setLevel(level)


# Third-party imports come after the env setup above (E402 is expected).
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import (DataLoader, TensorDataset,  # noqa: E402
                              WeightedRandomSampler)
from PIL import Image  # noqa: E402
from sklearn.metrics import (f1_score, accuracy_score,  # noqa: E402
                             balanced_accuracy_score,
                             precision_recall_fscore_support,
                             classification_report, confusion_matrix)


# ==============================================================================
# CONFIG
# ==============================================================================

# DAAD maneuver classes (the seven front-camera maneuvers); folder names on disk
# must match these exactly. Override with --class_names if your export differs.
DAAD_CLASS_NAMES = ["Left Lane Change", "Left Turn", "Right Lane Change",
                    "Right Turn", "Stop", "Straight", "U Turn"]

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Number of frames per clip in the DAAD front-frame export. The whole point of
# this script: use ALL 16, as one sequence -> one label.
NUM_FRAMES = 16

# The five frozen backbones (same checkpoints as the CARLA benchmark). `feat_dim`
# is the per-frame descriptor width; it is re-checked against the measured width
# at runtime. fp32 / fp16 / weight-only INT8 (W8A16) are all supported.
BACKBONES = {
    "dinov2":  dict(hf_id="facebook/dinov2-base",  family="vit",    feat_dim=768),
    "dinov3":  dict(hf_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
                    family="vit",    feat_dim=768),
    "clip":    dict(hf_id="openai/clip-vit-base-patch16",
                    family="clip",   feat_dim=768),
    "siglip2": dict(hf_id="google/siglip2-base-patch16-224",
                    family="siglip", feat_dim=768),
    "qwen3vl": dict(hf_id="Qwen/Qwen3-VL-2B-Instruct",
                    family="qwen",   feat_dim=2048),
}

# Weight-only INT8 (W8A16) path preference per family: which to try FIRST. Both
# paths quantise weights to int8 and keep 16-bit activations. The ViT encoders
# use torchao Int8WeightOnly with bf16 activations (fp16 overflows DINOv3 /
# SigLIP-2 to NaN once quantised; bf16 keeps FP32's exponent range); Qwen uses
# bitsandbytes LLM.int8 in fp16.
INT8_PREF = {"vit": "torchao", "clip": "torchao", "siglip": "torchao",
             "qwen": "bnb"}


# ==============================================================================
# REPRODUCIBILITY
# ==============================================================================

def seed_all(seed: int) -> None:
    """Seed Python/NumPy/torch and enable deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _trim_host_memory() -> None:
    """Return freed glibc heap pages to the OS during long decode loops."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


# ==============================================================================
# FRAME DISCOVERY — class_first layout, ALL 16 frames per clip
# ==============================================================================

def _is_image(p: str) -> bool:
    return p.lower().endswith(IMG_EXTS)


def _list_images(sample_dir: str) -> list[str]:
    """Return the clip's frame paths in chronological (sorted-filename) order."""
    return [os.path.join(sample_dir, f)
            for f in sorted(os.listdir(sample_dir))
            if _is_image(os.path.join(sample_dir, f))]


def select_all_frames(items: list[str], k: int = NUM_FRAMES) -> list[str]:
    """Select exactly ``k`` frames spanning the WHOLE clip (content-based).

    Unlike the CARLA benchmark's early-window rule (first ``k`` frames = the
    opening second), this samples across the full recording:

      * ``len == k``  -> use every frame as-is (the normal DAAD case: 16).
      * ``len  > k``  -> ``k`` evenly spaced indices over the whole clip, so the
                         entire maneuver is represented rather than just its
                         start.
      * ``len  < k``  -> tail-pad by repeating the last frame to keep ``k``.

    ``items`` must already be in chronological order.
    """
    if k <= 0 or not items:
        raise ValueError("need k>=1 and non-empty items")
    n = len(items)
    if n == k:
        return items
    if n > k:
        idx = np.linspace(0, n - 1, k).round().astype(int)
        return [items[i] for i in idx]
    return items + [items[-1]] * (k - n)


def load_splits_class_first(data_root: str, num_frames: int,
                            class_names: list[str]) -> tuple[list, list, list]:
    """Load DAAD train/val/test clip records.

    Layout:  ``data_root/<ClassName>/{train,val,test}/<uuid>/frame_*.jpg``
    Each record is ``{"frames": [16 paths], "label": int, "path": dir}``.
    """
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    result: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for cname in sorted(os.listdir(data_root)):
        cdir = os.path.join(data_root, cname)
        if not os.path.isdir(cdir) or cname not in name_to_idx:
            continue
        label = name_to_idx[cname]
        for split in ("train", "val", "test"):
            sdir = os.path.join(cdir, split)
            if not os.path.isdir(sdir):
                continue
            for sample_name in sorted(os.listdir(sdir)):
                sample_dir = os.path.join(sdir, sample_name)
                if not os.path.isdir(sample_dir):
                    continue
                imgs = _list_images(sample_dir)
                if imgs:
                    result[split].append(dict(
                        frames=select_all_frames(imgs, num_frames),
                        label=label, path=sample_dir))
    if not result["train"]:
        raise FileNotFoundError(
            f"no training samples under {data_root}; expected class dirs "
            f"named {class_names} each containing train/val/test/<uuid>/")
    return result["train"], result["val"], result["test"]


def stratified_subsample(samples: list[dict], frac: float,
                         seed: int) -> list[dict]:
    """Per-class subsampling so smoke tests keep every class."""
    rng = random.Random(seed)
    by_label: dict[int, list[dict]] = {}
    for s in samples:
        by_label.setdefault(s["label"], []).append(s)
    out: list[dict] = []
    for label in sorted(by_label):
        items = by_label[label]
        k = max(1, int(round(len(items) * frac)))
        out.extend(rng.sample(items, min(k, len(items))))
    rng.shuffle(out)
    return out


# ==============================================================================
# BACKBONE LOADING (frozen feature extractor; fp32 / fp16)
# ==============================================================================

def _hf_token() -> Optional[str]:
    return (os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None)


def load_backbone(name: str, precision: str, device: torch.device,
                  feat_mode: str = "rich") -> tuple[Callable, Callable]:
    """Return ``(prep_fn, forward_fn)`` for a frozen backbone.

    ``prep`` maps a list of PIL frames to CPU model inputs; ``forward`` maps
    those inputs to ``[B, D]`` float32 CPU features.

    ``feat_mode`` controls the per-frame descriptor:
      * ``"pooled"`` — the single pooled/CLS token (768-d for the ViT encoders),
        the original lightweight probe input.
      * ``"rich"`` (default) — ``[CLS ; mean(patch tokens) ; std(patch tokens)]``
        (3x wider). The patch statistics expose spatial road/lane structure that
        a single global token discards, which is the largest frozen-regime
        accuracy lever. SigLIP-2 has no CLS token in its sequence, so its
        attention-pooled ``pooler_output`` plays the CLS role.
    """
    cfg = BACKBONES[name]
    if cfg["family"] == "qwen":
        return _load_qwen(cfg, precision, device, feat_mode)

    from transformers import AutoModel, AutoImageProcessor
    token = _hf_token()
    proc = AutoImageProcessor.from_pretrained(cfg["hf_id"], token=token)
    model = AutoModel.from_pretrained(cfg["hf_id"], token=token)
    # CLIP/SigLIP: read the vision tower's pooled token (768-d), not the
    # lower-dim contrastive projection head.
    if cfg["family"] in ("clip", "siglip"):
        model = model.vision_model
    model.eval().to(device)

    in_dtype = torch.float32
    if precision == "fp16":
        model = model.half()
        in_dtype = torch.float16
    elif precision == "int8":
        # W8A16: int8 weights + 16-bit activations. The torchao weight-only path
        # accumulates in the activation dtype, so the ViT encoders run bf16
        # activations (fp16 overflows DINOv3 / SigLIP-2 to NaN once quantised).
        in_dtype = torch.bfloat16
        model = model.to(in_dtype)
        model, _ = _quantize_int8(model, cfg["family"], device)
    cast_in = precision in ("fp16", "int8")
    has_cls = cfg["family"] != "siglip"   # SigLIP-2 has no [CLS] in the sequence

    def prep(pil_imgs: list[Image.Image]) -> torch.Tensor:
        return proc(images=pil_imgs, return_tensors="pt").pixel_values

    def forward(px: torch.Tensor) -> torch.Tensor:
        x = px.to(device, non_blocking=True)
        if cast_in:
            x = x.to(in_dtype)
        with torch.no_grad():
            out = model(pixel_values=x)
        pooled = (out if isinstance(out, torch.Tensor)
                  else getattr(out, "pooler_output", None))
        lhs = (None if isinstance(out, torch.Tensor)
               else getattr(out, "last_hidden_state", None))
        if feat_mode == "pooled" or lhs is None:
            feats = pooled if pooled is not None else lhs[:, 0]
            return feats.float().cpu()
        # rich: [CLS ; mean(patches) ; std(patches)]
        cls = pooled if pooled is not None else lhs[:, 0]
        patches = lhs if not has_cls else lhs[:, 1:]
        feats = torch.cat([cls, patches.mean(1), patches.std(1)], dim=-1)
        return feats.float().cpu()

    return prep, forward


def _quantize_int8(model: nn.Module, family: str,
                   device: torch.device) -> tuple[nn.Module, str]:
    """Try W8A16 INT8 paths in family-preferred order (torchao, then bnb).

    Each attempt runs on a deep copy so a half-quantized model never leaks into
    the fallback path. Returns ``(model, method_used)``.
    """
    order = [INT8_PREF[family],
             "bnb" if INT8_PREF[family] == "torchao" else "torchao"]
    last_err = None
    for method in order:
        try:
            if method == "torchao":
                from torchao.quantization import quantize_
                try:
                    from torchao.quantization import Int8WeightOnlyConfig
                    qcfg = Int8WeightOnlyConfig()
                except ImportError:                       # torchao < 0.10
                    from torchao.quantization import int8_weight_only
                    qcfg = int8_weight_only()
                m = copy.deepcopy(model).to(device)
                quantize_(m, qcfg)
                return m, "torchao-int8wo-W8A16"
            import bitsandbytes as bnb
            # Build on CPU: Int8Params quantizes during the CPU->CUDA move.
            m = _swap_linear_to_bnb8(copy.deepcopy(model).cpu(), bnb)
            return m.to(device), "bnb-llmint8-W8A16"
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning(f"  [int8] {method} failed: {type(e).__name__}: {e}")
    raise RuntimeError(f"all INT8 paths failed; last error: {last_err}")


def _swap_linear_to_bnb8(model: nn.Module, bnb: Any) -> nn.Module:
    """Recursively replace ``nn.Linear`` with bitsandbytes ``Linear8bitLt``."""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            new = bnb.nn.Linear8bitLt(child.in_features, child.out_features,
                                      bias=child.bias is not None,
                                      has_fp16_weights=False)
            new.weight = bnb.nn.Int8Params(
                child.weight.data.to(torch.float16).clone(), requires_grad=False)
            if child.bias is not None:
                new.bias = nn.Parameter(child.bias.data.clone())
            setattr(model, name, new)
        else:
            _swap_linear_to_bnb8(child, bnb)
    return model


def _load_qwen(cfg: dict, precision: str, device: torch.device,
               feat_mode: str = "rich") -> tuple[Callable, Callable]:
    """Qwen3-VL: full multimodal forward over the final hidden state.

    ``feat_mode="pooled"`` returns the masked mean; ``"rich"`` (default) returns
    ``[masked-mean ; masked-std]`` so per-clip variation across tokens is kept.
    """
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    token = _hf_token()
    processor = Qwen3VLProcessor.from_pretrained(cfg["hf_id"], token=token)
    kw: dict = dict(device_map={"": device.index or 0}, token=token)
    if precision == "int8":
        # W8A16 via bitsandbytes LLM.int8 (int8 weights, fp16 activations).
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kw["dtype"] = model_dtype = torch.float16
    elif precision == "fp16":
        kw["dtype"] = model_dtype = torch.float16
    else:
        kw["dtype"] = model_dtype = torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(cfg["hf_id"], **kw)
    model.eval()

    msgs = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "Describe the driving scene."}]}]
    text = processor.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)

    def prep(pil_imgs: list[Image.Image]) -> dict:
        return processor(text=[text] * len(pil_imgs), images=pil_imgs,
                         padding=True, return_tensors="pt")

    def forward(enc: dict) -> torch.Tensor:
        enc = {k: (v.to(device=device, dtype=model_dtype)
                   if v.is_floating_point() else v.to(device))
               for k, v in enc.items()}
        with torch.no_grad():
            out = model.model(**enc, use_cache=False)
        h = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        denom = mask.sum(1).clamp_min(1.0)
        mean = (h * mask).sum(1) / denom
        if feat_mode == "pooled":
            return mean.float().cpu()
        var = ((h - mean.unsqueeze(1)) ** 2 * mask).sum(1) / denom
        feats = torch.cat([mean, var.clamp_min(0).sqrt()], dim=-1)
        return feats.float().cpu()

    return prep, forward


# ==============================================================================
# FEATURE EXTRACTION  ->  [N, 16, D]
# ==============================================================================

def extract_split_features(name: str, prep: Callable, forward: Callable,
                           samples: list[dict],
                           num_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-frame features for every clip in a split.

    Returns ``(features [N, num_frames, D], labels [N])`` over the clips that
    decoded cleanly.
    """
    feats: Optional[torch.Tensor] = None
    labels = torch.empty(len(samples), dtype=torch.long)
    n_ok = 0
    for i, s in enumerate(samples):
        pils: list[Image.Image] = []
        try:
            pils = [Image.open(fp).convert("RGB") for fp in s["frames"]]
            if len(pils) != num_frames:
                continue
            f = forward(prep(pils)).view(num_frames, -1)        # [T, D]
            if feats is None:
                feats = torch.empty(len(samples), num_frames, f.size(-1),
                                    dtype=torch.float32)
            feats[n_ok].copy_(f)
            labels[n_ok] = int(s["label"])
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            logger.warning(f"  [skip] {s['path']}: {e}")
        finally:
            for im in pils:
                im.close()
        if i % 200 == 0:
            logger.info(f"    [{name}] {i}/{len(samples)}")
        if i and i % 4000 == 0:
            _trim_host_memory()
    if n_ok == 0:
        raise RuntimeError(f"no features extracted for {name}")
    _trim_host_memory()
    return feats[:n_ok], labels[:n_ok]


# ==============================================================================
# DEEP TEMPORAL HEAD — the bigger classifier
# ==============================================================================

class DeepTemporalHead(nn.Module):
    """Deeper/wider temporal transformer over the 16 frame features.

    Architecture (all dimensions configurable from the CLI):
      1. input projection  Linear(feat_dim -> d_model) + LayerNorm + Dropout
      2. learnable [CLS] token prepended, sinusoidal positional encoding added
      3. ``n_layers`` pre-LN transformer encoder layers (``n_heads`` heads,
         feed-forward ``ffn``, GELU, dropout)
      4. **dual read-out**: the contextualised [CLS] token AND a learned
         attention-pooled summary over the 16 frame tokens are concatenated
         (-> ``2 * d_model``). The CLS path captures a global sequence token;
         the attention-pool path lets the head weight individual frames (e.g.
         the moment a turn actually begins), which the small root head cannot.
      5. deep residual MLP classifier: ``mlp_depth`` residual blocks of width
         ``mlp_hidden`` (LayerNorm + Linear + GELU + Dropout + Linear), then a
         final LayerNorm -> Linear -> ``n_classes``.

    Defaults give roughly an order of magnitude more trainable parameters than
    the root TemporalHead, so the head "can train more and learn more"; raising
    ``d_model`` / ``n_layers`` / ``mlp_depth`` scales it up further.
    """

    def __init__(self, feat_dim: int, n_classes: int, d_model: int = 512,
                 n_layers: int = 4, n_heads: int = 8, ffn: int = 2048,
                 dropout: float = 0.2, mlp_hidden: int = 512, mlp_depth: int = 2,
                 max_len: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, ffn, dropout, activation="gelu",
            batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.enc_norm = nn.LayerNorm(d_model)

        # Learned attention pooling over the frame tokens (excludes [CLS]).
        self.pool_score = nn.Linear(d_model, 1)

        # Deep residual MLP classifier over [cls ; attn_pool] (2*d_model wide).
        self.cls_in = nn.Sequential(
            nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, mlp_hidden),
            nn.GELU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(mlp_hidden),
                          nn.Linear(mlp_hidden, mlp_hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(mlp_hidden, mlp_hidden))
            for _ in range(mlp_depth))
        self.out = nn.Sequential(nn.LayerNorm(mlp_hidden),
                                 nn.Linear(mlp_hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # x: [B, T, feat]
        h = self.in_proj(x)
        B = h.size(0)
        h = torch.cat([self.cls.expand(B, -1, -1), h], dim=1)  # [B, T+1, d]
        h = h + self.pe[:, :h.size(1)]
        h = self.enc_norm(self.enc(h))

        cls_tok = h[:, 0]                                      # [B, d]
        frames = h[:, 1:]                                     # [B, T, d]
        attn = torch.softmax(self.pool_score(frames), dim=1)  # [B, T, 1]
        pooled = (attn * frames).sum(1)                       # [B, d]

        z = self.cls_in(torch.cat([cls_tok, pooled], dim=-1))
        for blk in self.blocks:                               # residual MLP
            z = z + blk(z)
        return self.out(z)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ==============================================================================
# TRAIN / EVAL
# ==============================================================================

def class_weights(labels: torch.Tensor, n_classes: int,
                  device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights for the long-tailed DAAD distribution."""
    counts = torch.bincount(labels, minlength=n_classes).double()
    w = counts.sum() / (n_classes * counts.clamp_min(1.0))
    return w.float().to(device)


def zscore_fit(feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-feature mean and floored std over all frames (fit on train only)."""
    flat = feats.reshape(-1, feats.size(-1))
    return flat.mean(0), flat.std(0).clamp_min(1e-6)


def _focal_ce(logits: torch.Tensor, target: torch.Tensor,
              weight: Optional[torch.Tensor], gamma: float,
              label_smoothing: float) -> torch.Tensor:
    """Focal cross-entropy: down-weights easy examples (``(1-p_t)**gamma``).

    Sharpens the gradient on the hard, rare DAAD maneuvers that drag macro-F1.
    Reduces to standard CE at ``gamma=0``.
    """
    ce = F.cross_entropy(logits, target, weight=weight,
                         label_smoothing=label_smoothing, reduction="none")
    pt = torch.exp(-ce).clamp(0.0, 1.0)
    return ((1.0 - pt) ** gamma * ce).mean()


def _frame_dropout(x: torch.Tensor, p: float) -> torch.Tensor:
    """Randomly zero a fraction ``p`` of the T frames per sample (augmentation).

    On z-scored features a zeroed frame equals the dataset mean (a neutral
    token), so the head learns to classify from a random subset of the clip —
    a cheap temporal regulariser for the small DAAD splits. At least one frame
    is always kept.
    """
    if p <= 0.0:
        return x
    B, T = x.size(0), x.size(1)
    keep = (torch.rand(B, T, 1, device=x.device) >= p).float()
    keep = torch.maximum(keep, F.one_hot(
        torch.randint(0, T, (B,), device=x.device), T).unsqueeze(-1).float())
    return x * keep


Split = tuple[torch.Tensor, torch.Tensor]


def train_head(tr: Split, va: Split, te: Split, feat_dim: int,
               device: torch.device, cfg: dict, class_names: list[str],
               seed: int = 42, want_report: bool = False) -> tuple:
    """One head-training run with early stopping on val macro-F1.

    z-score is fit on TRAIN only; the test split is touched exactly once.

    Returns ``(metrics, test_probs, val_probs, yte, yva)`` where the ``*_probs``
    are softmax arrays ``[N, C]`` (used for seed- and late-fusion ensembling);
    ``metrics`` is the JSON-safe metric dict.
    """
    n_classes = len(class_names)
    seed_all(seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = tr, va, te
    mu, sd = zscore_fit(Xtr)

    def norm(features: torch.Tensor) -> torch.Tensor:
        return (features - mu) / sd

    Xtr, Xva, Xte = norm(Xtr), norm(Xva), norm(Xte)

    head = DeepTemporalHead(
        feat_dim, n_classes, d_model=cfg["d_model"], n_layers=cfg["enc_layers"],
        n_heads=cfg["enc_heads"], ffn=cfg["ffn"], dropout=cfg["dropout"],
        mlp_hidden=cfg["mlp_hidden"], mlp_depth=cfg["mlp_depth"]).to(device)
    if want_report:
        logger.info(f"  [head] DeepTemporalHead trainable params = "
                    f"{count_params(head):,}")

    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    # A class-balanced batch sampler and inverse-frequency loss weighting both
    # correct imbalance; using both over-corrects, so the loss weight is dropped
    # whenever the balanced sampler is active.
    balanced = cfg.get("balanced_sampler", False)
    weight = (class_weights(ytr, n_classes, device)
              if cfg["class_weighted"] and not balanced else None)
    gamma = cfg.get("focal_gamma", 0.0) if cfg.get("loss") == "focal" else 0.0
    ls = cfg["label_smoothing"]

    def loss_one(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if gamma > 0.0:
            return _focal_ce(logits, y, weight, gamma, ls)
        return F.cross_entropy(logits, y, weight=weight, label_smoothing=ls)

    mixup_alpha = cfg.get("mixup_alpha", 0.0)
    frame_drop = cfg.get("frame_dropout", 0.0)

    epochs = cfg["epochs"]
    bs = min(cfg["batch_size"], len(Xtr))
    gen = torch.Generator().manual_seed(seed)
    if balanced:
        cw = class_weights(ytr, n_classes, torch.device("cpu"))
        sample_w = cw[ytr].double()
        sampler = WeightedRandomSampler(sample_w, num_samples=len(Xtr),
                                        replacement=True, generator=gen)
        tr_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs,
                           sampler=sampler, drop_last=False)
    else:
        tr_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True,
                           drop_last=False, generator=gen)
    total = epochs * max(1, len(tr_dl))
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    rng = np.random.default_rng(seed)
    patience = cfg["patience"]
    best_va, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        head.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            xb = _frame_dropout(xb, frame_drop)
            opt.zero_grad()
            if mixup_alpha > 0.0 and xb.size(0) > 1:
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(xb.size(0), device=device)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                logits = head(xb)
                loss = (lam * loss_one(logits, yb)
                        + (1.0 - lam) * loss_one(logits, yb[perm]))
            else:
                loss = loss_one(head(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
        head.eval()
        with torch.no_grad():
            vp = head(Xva.to(device)).argmax(1).cpu()
        vf = f1_score(yva, vp, average="macro", labels=list(range(n_classes)),
                      zero_division=0)
        if vf > best_va:
            best_va, bad = vf, 0
            best_state = {k: v.detach().clone()
                          for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                logger.info(f"  [head] early stop at epoch {ep} "
                            f"(best val F1-macro={best_va:.4f})")
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        test_probs = head(Xte.to(device)).softmax(1).cpu().numpy()
        val_probs = head(Xva.to(device)).softmax(1).cpu().numpy()
    tp = test_probs.argmax(1)
    vp = val_probs.argmax(1)

    labels = list(range(n_classes))
    pc_p, pc_r, pc_f, pc_s = precision_recall_fscore_support(
        yte, tp, labels=labels, zero_division=0)
    out = {
        "test_f1_macro": float(f1_score(yte, tp, average="macro",
                                        labels=labels, zero_division=0)),
        "test_f1_weighted": float(f1_score(yte, tp, average="weighted",
                                           labels=labels, zero_division=0)),
        "test_acc": float(accuracy_score(yte, tp)),
        "test_balanced_acc": float(balanced_accuracy_score(yte, tp)),
        "val_f1_macro": float(f1_score(yva, vp, average="macro",
                                       labels=labels, zero_division=0)),
        "per_class": {class_names[i]: {
            "precision": float(pc_p[i]), "recall": float(pc_r[i]),
            "f1": float(pc_f[i]), "support": int(pc_s[i])} for i in labels},
        "confusion": confusion_matrix(yte, tp, labels=labels).tolist(),
    }
    if want_report:
        out["report"] = classification_report(
            yte, tp, labels=labels, target_names=class_names,
            digits=4, zero_division=0)
    return out, test_probs, val_probs, yte, yva


_MEAN_KEYS = ("test_f1_macro", "test_f1_weighted", "test_acc",
              "test_balanced_acc", "val_f1_macro")


def train_head_multi(tr: Split, va: Split, te: Split, feat_dim: int,
                     device: torch.device, cfg: dict, class_names: list[str],
                     seed: int, n_seeds: int) -> tuple:
    """Train over ``n_seeds`` seeds and aggregate the metrics.

    Returns ``(metrics, ens_test_probs, yte)``. ``metrics`` carries the per-seed
    mean +/- std AND the *seed-ensemble* scores (``*_ens`` keys), obtained by
    averaging the seeds' softmax probabilities — usually a touch higher and more
    stable than any single seed. ``ens_test_probs`` (``[N, C]``) is reused by
    the late-fusion path; ``yte`` are the test labels.
    """
    results = [train_head(tr, va, te, feat_dim, device, cfg, class_names,
                          seed=seed + i, want_report=(i == 0))
               for i in range(n_seeds)]
    runs = [r[0] for r in results]                      # metric dicts
    test_probs = np.stack([r[1] for r in results])      # [S, N, C]
    yte = np.asarray(results[0][3])
    labels = list(range(len(class_names)))

    out: dict = {}
    for k in _MEAN_KEYS:
        vals = [r[k] for r in runs]
        out[k] = round(100 * float(np.mean(vals)), 2)
        out[k + "_std"] = round(100 * float(np.std(vals)), 2)
    out["test_f1_macro_runs"] = [round(100 * r["test_f1_macro"], 2)
                                 for r in runs]
    out["per_class"] = {}
    for cname in class_names:
        for metric in ("precision", "recall", "f1"):
            vals = [r["per_class"][cname][metric] for r in runs]
            out["per_class"].setdefault(cname, {})[metric] = \
                round(100 * float(np.mean(vals)), 2)
        out["per_class"][cname]["support"] = runs[0]["per_class"][cname]["support"]
    out["confusion"] = np.sum([np.array(r["confusion"]) for r in runs],
                              axis=0).tolist()
    out["n_seeds"] = n_seeds
    out["report"] = runs[0].get("report", "")

    # ---- seed ensemble (average softmax over seeds) -------------------------
    ens_probs = test_probs.mean(0)                      # [N, C]
    ens_pred = ens_probs.argmax(1)
    out["test_f1_macro_ens"] = round(100 * float(f1_score(
        yte, ens_pred, average="macro", labels=labels, zero_division=0)), 2)
    out["test_f1_weighted_ens"] = round(100 * float(f1_score(
        yte, ens_pred, average="weighted", labels=labels, zero_division=0)), 2)
    out["test_acc_ens"] = round(100 * float(accuracy_score(yte, ens_pred)), 2)
    return out, ens_probs, yte


# ==============================================================================
# FEATURE CACHE
# ==============================================================================

def _cache_path(out_dir: str, name: str, precision: str,
                feat_mode: str = "rich") -> str:
    return os.path.join(out_dir, "feat_cache",
                        f"{name}_{precision}_{feat_mode}_16f.pt")


def save_feature_cache(out_dir: str, name: str, precision: str,
                       splits: tuple[Split, Split, Split],
                       feat_mode: str = "rich") -> None:
    os.makedirs(os.path.join(out_dir, "feat_cache"), exist_ok=True)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits
    torch.save({"Xtr": Xtr, "ytr": ytr, "Xva": Xva, "yva": yva,
                "Xte": Xte, "yte": yte},
               _cache_path(out_dir, name, precision, feat_mode))


def load_feature_cache(out_dir: str, name: str, precision: str,
                       feat_mode: str = "rich",
                       ) -> Optional[tuple[Split, Split, Split]]:
    p = _cache_path(out_dir, name, precision, feat_mode)
    if not os.path.isfile(p):
        return None
    d = torch.load(p, weights_only=True)
    return ((d["Xtr"], d["ytr"]), (d["Xva"], d["yva"]), (d["Xte"], d["yte"]))


# ==============================================================================
# REPORT
# ==============================================================================

def write_report(out_dir: str, name: str, precision: str, cfg: dict,
                 metrics: dict, class_names: list[str],
                 counts: dict) -> None:
    """Render a human-readable ``report.md`` for this run."""
    L = ["# DAAD 16-frame classification report", ""]
    L.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    L.append("")
    L.append("## Setup")
    L += [
        f"- Backbone (frozen): **{name}** @ {precision}",
        f"- Frames per clip: **{NUM_FRAMES}** (all frames, full-clip sampling — "
        "not an early-window slice)",
        f"- Splits: train={counts['train']} val={counts['val']} test={counts['test']}",
        f"- Head: DeepTemporalHead d_model={cfg['d_model']} layers={cfg['enc_layers']} "
        f"heads={cfg['enc_heads']} ffn={cfg['ffn']} mlp_hidden={cfg['mlp_hidden']} "
        f"mlp_depth={cfg['mlp_depth']} dropout={cfg['dropout']}",
        f"- Optimiser: AdamW lr={cfg['lr']} wd={cfg['weight_decay']}, cosine + 10% warmup, "
        f"label smoothing {cfg['label_smoothing']}, "
        f"class_weighted={cfg['class_weighted']}, "
        f"up to {cfg['epochs']} epochs (patience {cfg['patience']}), "
        f"batch {cfg['batch_size']}, seeds {metrics['n_seeds']}.",
        "",
    ]
    L.append("## Test metrics (mean ± std over seeds)")
    L.append("")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    for label, key in [("Accuracy", "test_acc"),
                       ("Balanced accuracy", "test_balanced_acc"),
                       ("F1-macro", "test_f1_macro"),
                       ("F1-weighted", "test_f1_weighted"),
                       ("Val F1-macro", "val_f1_macro")]:
        L.append(f"| {label} | {metrics[key]} ± {metrics[key + '_std']} |")
    L.append(f"| F1-macro per seed | {metrics['test_f1_macro_runs']} |")
    if "test_f1_macro_ens" in metrics:
        L.append(f"| **F1-macro (seed ensemble)** | "
                 f"**{metrics['test_f1_macro_ens']}** |")
        L.append(f"| Acc (seed ensemble) | {metrics['test_acc_ens']} |")
    L.append("")
    L.append("## Per-class (test)")
    L.append("")
    L.append("| Class | Precision | Recall | F1 | Support |")
    L.append("|---|---|---|---|---|")
    for c in class_names:
        pc = metrics["per_class"][c]
        L.append(f"| {c} | {pc['precision']} | {pc['recall']} | {pc['f1']} "
                 f"| {pc['support']} |")
    L.append("")
    L.append("## Confusion matrix (rows = true, cols = predicted, summed over seeds)")
    L.append("")
    L.append("| true ⧵ pred | " + " | ".join(class_names) + " |")
    L.append("|---|" + "|".join(["---"] * len(class_names)) + "|")
    for i, c in enumerate(class_names):
        L.append(f"| **{c}** | "
                 + " | ".join(str(x) for x in metrics["confusion"][i]) + " |")
    L.append("")
    if metrics.get("report"):
        L.append("## sklearn classification report (seed 0)")
        L.append("")
        L.append("```")
        L.append(metrics["report"])
        L.append("```")
    rp = os.path.join(out_dir, f"report_{name}_{precision}.md")
    with open(rp, "w") as f:
        f.write("\n".join(L))
    logger.info(f"[done] wrote {rp}")


# ==============================================================================
# HYBRID COMPOSITION (derived from cached features — no extra forward passes)
# ==============================================================================

def l2norm_lastdim(X: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-frame L2 normalisation along the feature axis."""
    return X / X.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def save_hybrid_json(out_dir: str, key: str, ent: dict) -> None:
    """Write one hybrid's record to hybrids/<a>__<b>.json (checkpoint)."""
    hdir = os.path.join(out_dir, "hybrids")
    os.makedirs(hdir, exist_ok=True)
    safe = key.replace("+", "__")
    with open(os.path.join(hdir, f"{safe}.json"), "w") as f:
        json.dump({"hybrid": key, **ent}, f, indent=2)


def run_hybrids(args: argparse.Namespace, device: torch.device) -> dict:
    """Train the deep head on all 10 L2-normalised concatenated backbone pairs.

    Reads the cached per-precision features written by the single-backbone
    runs (no extra forward passes through the backbones). Every finished pair
    is checkpointed to hybrids/hybrids.json and a per-pair hybrids/<a>__<b>.json
    so a killed job can resume. Alignment of the two feature caches is verified
    before fusion.
    """
    logger.info("=" * 70)
    logger.info("  HYBRIDS — composing all pairwise pairs from feature cache")
    logger.info("=" * 70)

    class_names = args.class_names
    cfg = _head_cfg(args)

    hyb: dict = {}
    hp = os.path.join(args.out_dir, "hybrids.json")
    if os.path.isfile(hp):
        with open(hp) as f:
            hyb = json.load(f)
        logger.info(f"[hybrid] resuming from {hp}")
        for _k, _ent in hyb.items():
            save_hybrid_json(args.out_dir, _k, _ent)

    for prec in args.precisions:
        caches: dict = {}
        for n in BACKBONES:
            c = load_feature_cache(args.out_dir, n, prec, args.feat_mode)
            if c is not None:
                caches[n] = c
            else:
                logger.warning(f"[hybrid] no {prec} cache for {n} — "
                               f"its {prec} hybrids are skipped.")

        for a, b in itertools.combinations(BACKBONES.keys(), 2):
            if a not in caches or b not in caches:
                continue
            key = f"{a}+{b}"
            if prec in hyb.get(key, {}).get("precisions", {}):
                logger.info(f"[hybrid] {key} @ {prec}: already done — skipped.")
                continue

            (Xtr_a, ytr), (Xva_a, yva), (Xte_a, yte) = caches[a]
            (Xtr_b, ytr_b), (Xva_b, yva_b), (Xte_b, yte_b) = caches[b]

            if not (torch.equal(ytr, ytr_b) and torch.equal(yva, yva_b)
                    and torch.equal(yte, yte_b)):
                logger.warning(f"[hybrid] {key} @ {prec}: caches misaligned "
                               f"(different samples survived extraction) — skipped.")
                continue

            def cat(Xa: torch.Tensor, Xb: torch.Tensor) -> torch.Tensor:
                return torch.cat([l2norm_lastdim(Xa), l2norm_lastdim(Xb)], dim=-1)

            Xtr = cat(Xtr_a, Xtr_b)
            Xva = cat(Xva_a, Xva_b)
            Xte = cat(Xte_a, Xte_b)
            feat_dim = int(Xtr.size(-1))

            logger.info(f"--- hybrid {a}+{b} @ {prec} (d={feat_dim}) ---")
            m, _, _ = train_head_multi((Xtr, ytr), (Xva, yva), (Xte, yte),
                                       feat_dim, device, cfg, class_names,
                                       seed=args.seed, n_seeds=args.n_seeds)
            logger.info(f"  {key} @ {prec}: Test F1-macro = "
                        f"{m['test_f1_macro']} ± {m['test_f1_macro_std']}")

            ent = hyb.setdefault(key, {"dim": feat_dim, "precisions": {}})
            ent["precisions"][prec] = m

            del Xtr, Xva, Xte
            _trim_host_memory()

            # Checkpoint after each pair.
            os.makedirs(args.out_dir, exist_ok=True)
            with open(hp, "w") as f:
                json.dump(hyb, f, indent=2)
            save_hybrid_json(args.out_dir, key, ent)

        del caches
        _trim_host_memory()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(hp, "w") as f:
        json.dump(hyb, f, indent=2)
    logger.info(f"[done] wrote {hp}")
    return hyb


# ==============================================================================
# LATE FUSION (average the softmax of several backbones' heads)
# ==============================================================================

def run_late_fusion(args: argparse.Namespace, device: torch.device) -> dict:
    """Average the seed-ensembled softmax of several backbones (late fusion).

    For each precision: train a (seed-ensembled) head per backbone from its
    cached features, then average the per-backbone test probabilities. Late
    fusion of independent classifiers is often stronger than the feature-concat
    hybrids because each head specialises on its own representation before the
    decision is combined. Writes late_fusion.json into out_dir.

    The backbone set is ``args.fusion_backbones`` (default: every backbone with
    a cache for that precision).
    """
    logger.info("=" * 70)
    logger.info("  LATE FUSION — averaging backbone head probabilities")
    logger.info("=" * 70)

    class_names = args.class_names
    cfg = _head_cfg(args)
    labels = list(range(len(class_names)))
    result: dict = {}

    for prec in args.precisions:
        wanted = args.fusion_backbones or list(BACKBONES.keys())
        probs_list, used, yte_ref = [], [], None
        for n in wanted:
            cache = load_feature_cache(args.out_dir, n, prec, args.feat_mode)
            if cache is None:
                logger.warning(f"[fusion] no {prec} cache for {n} — skipped.")
                continue
            (Xtr, ytr), (Xva, yva), (Xte, yte) = cache
            if yte_ref is None:
                yte_ref = np.asarray(yte)
            elif not np.array_equal(yte_ref, np.asarray(yte)):
                logger.warning(f"[fusion] {n} @ {prec}: test labels misaligned "
                               "with the others — skipped.")
                continue
            logger.info(f"--- fusion member {n} @ {prec} ---")
            _, ens_probs, _ = train_head_multi(
                (Xtr, ytr), (Xva, yva), (Xte, yte), int(Xtr.size(-1)), device,
                cfg, class_names, seed=args.seed, n_seeds=args.n_seeds)
            probs_list.append(ens_probs)
            used.append(n)

        if len(probs_list) < 2:
            logger.warning(f"[fusion] {prec}: need >=2 members, got "
                           f"{len(probs_list)} — skipped.")
            continue

        avg = np.mean(probs_list, axis=0)
        pred = avg.argmax(1)
        m = {
            "members": used,
            "test_f1_macro": round(100 * float(f1_score(
                yte_ref, pred, average="macro", labels=labels,
                zero_division=0)), 2),
            "test_f1_weighted": round(100 * float(f1_score(
                yte_ref, pred, average="weighted", labels=labels,
                zero_division=0)), 2),
            "test_acc": round(100 * float(accuracy_score(yte_ref, pred)), 2),
            "test_balanced_acc": round(100 * float(
                balanced_accuracy_score(yte_ref, pred)), 2),
            "confusion": confusion_matrix(yte_ref, pred,
                                          labels=labels).tolist(),
        }
        result[prec] = m
        logger.info(f"[fusion] {prec} ({'+'.join(used)}): "
                    f"Test F1-macro = {m['test_f1_macro']}  Acc = {m['test_acc']}")

    os.makedirs(args.out_dir, exist_ok=True)
    fp = os.path.join(args.out_dir, "late_fusion.json")
    with open(fp, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"[done] wrote {fp}")
    return result


# ==============================================================================
# AGGREGATION → summary.json + aggregate report.md
# ==============================================================================

def aggregate(args: argparse.Namespace) -> None:
    """Combine all single-backbone and hybrid JSONs into a summary report.

    Reads result_<backbone>_<prec>.json files and hybrids.json, then writes
    summary.json (machine-readable) and report_aggregate.md (human-readable)
    into out_dir. Safe to run at any time; missing inputs produce fewer rows.
    """
    logger.info("=" * 70)
    logger.info("  AGGREGATE — building summary from completed runs")
    logger.info("=" * 70)
    os.makedirs(args.out_dir, exist_ok=True)

    # Collect single-backbone results (one per backbone × precision).
    singles: dict = {}
    for name in BACKBONES:
        for prec in args.precisions:
            jp = os.path.join(args.out_dir, f"result_{name}_{prec}.json")
            if os.path.isfile(jp):
                with open(jp) as f:
                    singles.setdefault(name, {})[prec] = json.load(f)

    # Collect hybrid results.
    hyb: dict = {}
    hp = os.path.join(args.out_dir, "hybrids.json")
    if os.path.isfile(hp):
        with open(hp) as f:
            hyb = json.load(f)

    # Collect late-fusion results (per precision), if present.
    fusion: dict = {}
    fpth = os.path.join(args.out_dir, "late_fusion.json")
    if os.path.isfile(fpth):
        with open(fpth) as f:
            fusion = json.load(f)

    # ---- summary.json -------------------------------------------------------
    summary = {"singles": singles, "hybrids": hyb, "late_fusion": fusion}
    sp = os.path.join(args.out_dir, "summary.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"[done] wrote {sp}")

    # ---- aggregate report.md -----------------------------------------------
    L = ["# DAAD 16-frame benchmark — aggregate report", ""]
    L.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    L.append("")

    # Singles table.
    L.append("## Singles — classification quality")
    L.append("")
    L.append("| Backbone | Prec | Acc | Bal-Acc | F1-macro | F1-weighted | "
             "Val F1-macro |")
    L.append("|---|---|---|---|---|---|---|")

    def _pm(m: dict, key: str) -> str:
        v = m.get(key)
        s = m.get(key + "_std")
        return f"{v} ± {s}" if v is not None else "--"

    for name in BACKBONES:
        for prec in args.precisions:
            d = singles.get(name, {}).get(prec)
            if not d:
                continue
            m = d["metrics"]
            L.append(f"| {name} | {prec} | {_pm(m,'test_acc')} | "
                     f"{_pm(m,'test_balanced_acc')} | {_pm(m,'test_f1_macro')} | "
                     f"{_pm(m,'test_f1_weighted')} | {_pm(m,'val_f1_macro')} |")
    L.append("")

    # Hybrids table — sorted by best F1-macro across available precisions.
    L.append("## Hybrids — classification quality")
    L.append("")
    L.append("| Pair | Prec | feat-dim | Acc | Bal-Acc | F1-macro | F1-weighted | "
             "Val F1-macro |")
    L.append("|---|---|---|---|---|---|---|---|")

    hybrid_rows = []
    for key, ent in hyb.items():
        for prec, m in ent.get("precisions", {}).items():
            hybrid_rows.append((key, prec, ent.get("dim", "--"), m))
    # Sort by F1-macro descending.
    hybrid_rows.sort(key=lambda r: r[3].get("test_f1_macro", 0.0), reverse=True)
    for key, prec, dim, m in hybrid_rows:
        L.append(f"| {key} | {prec} | {dim} | {_pm(m,'test_acc')} | "
                 f"{_pm(m,'test_balanced_acc')} | {_pm(m,'test_f1_macro')} | "
                 f"{_pm(m,'test_f1_weighted')} | {_pm(m,'val_f1_macro')} |")
    L.append("")

    # Leaderboard (all systems, best precision by F1-macro, FP16 preferred).
    L.append("## Leaderboard (all systems, FP16)")
    L.append("")
    L.append("| Rank | System | Acc | F1-macro | F1-weighted |")
    L.append("|---|---|---|---|---|")
    board = []
    for name in BACKBONES:
        d = singles.get(name, {}).get("fp16") or next(
            iter(singles.get(name, {}).values()), None)
        if d:
            m = d["metrics"]
            board.append((name, m.get("test_f1_macro", 0.0),
                          m.get("test_acc", "--"), m.get("test_f1_macro", "--"),
                          m.get("test_f1_weighted", "--")))
    for key, ent in hyb.items():
        m = (ent.get("precisions", {}).get("fp16")
             or next(iter(ent.get("precisions", {}).values()), None))
        if m:
            board.append((key, m.get("test_f1_macro", 0.0),
                          m.get("test_acc", "--"), m.get("test_f1_macro", "--"),
                          m.get("test_f1_weighted", "--")))
    m = fusion.get("fp16") or next(iter(fusion.values()), None)
    if m:
        nm = "late-fusion(" + "+".join(m.get("members", [])) + ")"
        board.append((nm, m.get("test_f1_macro", 0.0), m.get("test_acc", "--"),
                      m.get("test_f1_macro", "--"), m.get("test_f1_weighted", "--")))
    board.sort(key=lambda r: r[1], reverse=True)
    for rank, (name, _, acc, f1m, f1w) in enumerate(board, 1):
        L.append(f"| {rank} | {name} | {acc} | {f1m} | {f1w} |")
    L.append("")

    rp = os.path.join(args.out_dir, "report_aggregate.md")
    with open(rp, "w") as f:
        f.write("\n".join(L))
    logger.info(f"[done] wrote {rp}")


# ==============================================================================
# CLI / MAIN
# ==============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="train.py",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="DAAD 16-frame maneuver classification with a deep temporal "
                    "transformer head (frozen-backbone probing).")

    # ---- mode flags ---------------------------------------------------------
    p.add_argument("--hybrids_only", action="store_true",
                   help="Skip single-backbone extraction; train heads only on "
                        "all 10 L2-concatenated pairs from cached features.")
    p.add_argument("--aggregate", action="store_true",
                   help="Build summary.json + report_aggregate.md from existing "
                        "result JSONs (singles + hybrids). No GPU needed.")
    p.add_argument("--late_fusion", action="store_true",
                   help="Average the softmax of several backbones' heads (late "
                        "fusion) from cached features; writes late_fusion.json.")
    p.add_argument("--fusion_backbones", nargs="+", default=None,
                   choices=list(BACKBONES),
                   help="Backbones to combine for --late_fusion "
                        "(default: all with a cache for the precision).")
    p.add_argument("--precisions", nargs="+", default=["fp16"],
                   choices=["fp32", "fp16", "int8"],
                   help="Precisions to run hybrids/fusion/aggregate for.")

    # ---- single-backbone options --------------------------------------------
    p.add_argument("--backbone", choices=list(BACKBONES), default="dinov3",
                   help="Frozen visual backbone to extract per-frame features.")
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"],
                   default="fp16",
                   help="Precision for single-backbone extraction (int8 = "
                        "weight-only W8A16).")
    p.add_argument("--data_root", type=str, default=None,
                   help="DAAD root (or set DAAD_DATA_ROOT). Layout: "
                        "root/<Class>/{train,val,test}/<uuid>/frame_*.jpg")
    p.add_argument("--out_dir", type=str, default="./out_daad16")
    p.add_argument("--class_names", nargs="+", default=None,
                   help="Override the 7 DAAD class folder names.")
    p.add_argument("--num_frames", type=int, default=NUM_FRAMES,
                   help="Frames per clip (DAAD export = 16).")
    p.add_argument("--data_frac", type=float, default=1.0,
                   help="Stratified fraction of each split, in (0, 1].")
    p.add_argument("--reuse_cache", action="store_true",
                   help="Reuse cached features instead of re-extracting.")
    p.add_argument("--feat_mode", choices=["pooled", "rich"], default="rich",
                   help="Per-frame descriptor: 'pooled' (CLS/pooled token only) "
                        "or 'rich' ([CLS ; patch-mean ; patch-std], ~3x wider).")

    # ---- head (bigger by default; raise these for an even larger model) ----
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--enc_layers", type=int, default=4)
    p.add_argument("--enc_heads", type=int, default=8)
    p.add_argument("--ffn", type=int, default=2048)
    p.add_argument("--mlp_hidden", type=int, default=512)
    p.add_argument("--mlp_depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)

    # ---- optimisation ----
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--no_class_weighted", action="store_true",
                   help="Disable inverse-frequency class weighting.")

    # ---- accuracy bundle (frozen-regime regularisation / imbalance) ----------
    p.add_argument("--frame_dropout", type=float, default=0.2,
                   help="Fraction of the 16 frames randomly dropped per sample "
                        "each step (temporal augmentation; 0 disables).")
    p.add_argument("--mixup_alpha", type=float, default=0.2,
                   help="Beta(a, a) feature-mixup strength (0 disables).")
    p.add_argument("--loss", choices=["ce", "focal"], default="focal",
                   help="Classification loss: cross-entropy or focal.")
    p.add_argument("--focal_gamma", type=float, default=1.5,
                   help="Focusing parameter for --loss focal.")
    p.add_argument("--balanced_sampler", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Class-balanced batch sampler (replaces inverse-freq "
                        "loss weighting). Use --no-balanced_sampler to disable.")

    p.add_argument("--n_seeds", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args()

    if not 0.0 < args.data_frac <= 1.0:
        p.error("--data_frac must be in (0, 1].")
    if not 0.0 <= args.frame_dropout < 1.0:
        p.error("--frame_dropout must be in [0, 1).")
    if args.mixup_alpha < 0.0:
        p.error("--mixup_alpha must be >= 0.")
    if args.focal_gamma < 0.0:
        p.error("--focal_gamma must be >= 0.")
    if args.data_root is None:
        args.data_root = os.environ.get("DAAD_DATA_ROOT")
    if args.class_names is None:
        args.class_names = DAAD_CLASS_NAMES
    return args


def _head_cfg(args: argparse.Namespace) -> dict:
    return dict(d_model=args.d_model, enc_layers=args.enc_layers,
                enc_heads=args.enc_heads, ffn=args.ffn,
                mlp_hidden=args.mlp_hidden, mlp_depth=args.mlp_depth,
                dropout=args.dropout, epochs=args.epochs,
                patience=args.patience, batch_size=args.batch_size,
                lr=args.lr, weight_decay=args.weight_decay,
                label_smoothing=args.label_smoothing,
                class_weighted=not args.no_class_weighted,
                frame_dropout=args.frame_dropout, mixup_alpha=args.mixup_alpha,
                loss=args.loss, focal_gamma=args.focal_gamma,
                balanced_sampler=args.balanced_sampler)


def main() -> None:
    args = parse_args()
    configure_logging(getattr(logging, args.log_level))

    # ---- aggregate-only mode (no GPU needed) --------------------------------
    if args.aggregate:
        if args.class_names is None:
            args.class_names = DAAD_CLASS_NAMES
        aggregate(args)
        return

    # ---- hybrids-only mode --------------------------------------------------
    if args.hybrids_only:
        if args.class_names is None:
            args.class_names = DAAD_CLASS_NAMES
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_hybrids(args, device)
        aggregate(args)
        return

    # ---- late-fusion mode ---------------------------------------------------
    if args.late_fusion:
        if args.class_names is None:
            args.class_names = DAAD_CLASS_NAMES
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_late_fusion(args, device)
        return

    # ---- normal single-backbone mode ----------------------------------------
    if not args.data_root:
        raise SystemExit("need --data_root or DAAD_DATA_ROOT")

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _head_cfg(args)
    class_names = args.class_names
    os.makedirs(args.out_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  DAAD 16-FRAME CLASSIFICATION")
    logger.info("=" * 70)
    logger.info(f"  backbone={args.backbone} precision={args.precision} "
                f"device={device.type}")
    logger.info(f"  python={platform.python_version()} torch={torch.__version__}")
    logger.info(f"  data_root={args.data_root}")

    # ---- features (cache or extract) ----------------------------------------
    splits = (load_feature_cache(args.out_dir, args.backbone, args.precision,
                                 args.feat_mode)
              if args.reuse_cache else None)
    if splits is not None:
        logger.info("[data] reusing cached features (%s)" % _cache_path(
            args.out_dir, args.backbone, args.precision, args.feat_mode))
        (Xtr, ytr), (Xva, yva), (Xte, yte) = splits
        counts = {"train": len(ytr), "val": len(yva), "test": len(yte)}
    else:
        tr_s, va_s, te_s = load_splits_class_first(
            args.data_root, args.num_frames, class_names)
        if args.data_frac < 1.0:
            tr_s = stratified_subsample(tr_s, args.data_frac, args.seed)
            va_s = stratified_subsample(va_s, args.data_frac, args.seed + 1)
            te_s = stratified_subsample(te_s, args.data_frac, args.seed + 2)
        logger.info(f"[data] train={len(tr_s)} val={len(va_s)} test={len(te_s)} "
                    f"({args.num_frames} frames/clip, feat_mode={args.feat_mode})")
        prep, forward = load_backbone(args.backbone, args.precision, device,
                                      args.feat_mode)
        Xtr, ytr = extract_split_features(args.backbone, prep, forward,
                                          tr_s, args.num_frames)
        Xva, yva = extract_split_features(args.backbone, prep, forward,
                                          va_s, args.num_frames)
        Xte, yte = extract_split_features(args.backbone, prep, forward,
                                          te_s, args.num_frames)
        save_feature_cache(args.out_dir, args.backbone, args.precision,
                           ((Xtr, ytr), (Xva, yva), (Xte, yte)), args.feat_mode)
        counts = {"train": len(ytr), "val": len(yva), "test": len(yte)}
        del prep, forward
        if device.type == "cuda":
            torch.cuda.empty_cache()

    feat_dim = Xtr.size(-1)
    logger.info(f"[feat] dim={feat_dim}  shape={tuple(Xtr.shape)}")

    # ---- train the deep head ------------------------------------------------
    metrics, _, _ = train_head_multi((Xtr, ytr), (Xva, yva), (Xte, yte),
                                     feat_dim, device, cfg, class_names,
                                     seed=args.seed, n_seeds=args.n_seeds)
    logger.info(f"[result] Test F1-macro = {metrics['test_f1_macro']} "
                f"± {metrics['test_f1_macro_std']}  "
                f"Acc = {metrics['test_acc']}  "
                f"Bal-Acc = {metrics['test_balanced_acc']}")

    # ---- persist ------------------------------------------------------------
    result = {"backbone": args.backbone, "precision": args.precision,
              "num_frames": args.num_frames, "feat_mode": args.feat_mode,
              "feat_dim": int(feat_dim), "counts": counts, "head_cfg": cfg,
              "seed": args.seed, "metrics": metrics}
    jp = os.path.join(args.out_dir,
                      f"result_{args.backbone}_{args.precision}.json")
    with open(jp, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"[done] wrote {jp}")
    write_report(args.out_dir, args.backbone, args.precision, cfg, metrics,
                 class_names, counts)


if __name__ == "__main__":
    main()
