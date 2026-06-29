"""train.py — Single-file hardware-aware benchmark for the JETCAS paper
"When is Hybrid Better? Hardware-Aware Benchmarking of Single and Dual Visual
Backbones for Real-Time Driving Video Understanding."

NOTE: This repository covers the H100 / server profiling pipeline only. The
Jetson Orin Nano edge measurements (Table V in the paper) were produced by a
separate JetPack/TensorRT evaluation pipeline and are not part of this repo.

One run, everything:
  * For each of the 5 single backbones {dinov2, dinov3, clip, siglip2, qwen3vl}

    and each precision {fp32, fp16, int8}  (= 15 measured configurations):
      - feature-extraction THROUGHPUT (img/s)                            [measured]
      - on-board mean POWER (W) and ENERGY via the NVML energy counter
        (nvmlDeviceGetTotalEnergyConsumption; falls back to ~hz power
        polling integration on GPUs without the counter)                 [measured]
      - ENERGY-per-frame (mJ) = E_J / frames  (== P_mean / throughput)   [derived]
      - peak VRAM, mean GPU temperature and SM clock during the run      [measured]
      - ACCURACY: extract features for train/val/test, train the shared
        temporal-transformer head (paper §III-C; early stopping on val
        F1-macro; optional class-weighting) over --n_seeds seeds, report
        Test F1-macro mean ± std.
  * All 10 pairwise HYBRIDS are DERIVED by composition (no extra forward
    passes), per precision, from the cached per-precision features:
      - energy     = sum of the two constituents' energy-per-frame
      - throughput = min of the two constituents (parallel deployment) and
                     the harmonic combination 1/(1/ta+1/tb) (sequential,
                     single-accelerator deployment) — both reported
      - accuracy   = head trained on per-sample L2-normalised, concatenated
                     cached features (same seeds / protocol as singles)
    → 5 singles + 10 hybrids = 15 classification systems, each at 3
      precisions.
  * Aggregates LaTeX rows (latex_tables.txt), a machine-readable
    summary.json and a human-readable report.md.

Fairness protocol (enforced in code, recorded in env metadata):
  * TF32 is explicitly DISABLED (matmul + cuDNN), so "fp32" is true
    IEEE FP32 on H100; cudnn.benchmark=False, cudnn.deterministic=True.
  * Per-model preprocessing comes from each checkpoint's own
    AutoImageProcessor (no hand-rolled resize/normalise drift).
  * Image decode + preprocessing happen OUTSIDE the timed region for every
    backbone, including Qwen (tokenisation/packing is untimed); only
    device transfer + forward + D2H readback are timed, identically for all.
  * INT8 is uniformly W8A16 (int8 weights, 16-bit activations):
    torchao Int8WeightOnly for the ViT encoders, bitsandbytes LLM.int8 for
    Qwen (method used is recorded per row). The torchao path is weight-only
    (matmul accumulates in the activation dtype), so the ViT encoders use
    bf16 activations -- DINOv3/SigLIP-2 overflow fp16 once quantised, giving
    NaN features; bf16 keeps FP32's exponent range. bnb/Qwen stays fp16.
  * Qwen3-VL runs its full multimodal stack; frames of a clip are batched
    together (batch = num_frames) with attention-mask-aware mean pooling of
    the final hidden state, so padding never leaks into features.
  * NVML handles are resolved through CUDA_VISIBLE_DEVICES, so power is
    read from the GPU the job actually uses (critical on shared SLURM
    nodes).
  * Timed region can be repeated (--timing_reps); the median rep is the
    headline, all reps are stored.
  * Head training: the paper's temporal-transformer head (linear proj ->
    d_model=256, learnable [CLS] + sinusoidal PE, 2-layer encoder with 4
    heads / FFN 512 / pre-LN / GELU / dropout 0.1, then LN -> 256->128 ->
    GELU -> 128->C). Trained up to --head_epochs (paper: 60) with early
    stopping (--head_patience, paper: 10) on val F1-macro, AdamW (lr 3e-4,
    wd 1e-4), cosine schedule with 10% warmup, grad-clip 1.0, label
    smoothing 0.1, and optional inverse-frequency class weighting
    (--class_weighted); z-score fit on train only, test touched once;
    identical head/optimiser/schedule for all 15 systems; --n_seeds seeds
    → mean ± std. (--head mlp selects the deep-residual-MLP variant.)

Temporal sampling
-----------------
  Frames are dumped at a fixed rate (e.g. 2 fps), so the first k frames of a
  clip are the absolute milestones 0, 1/fps, 2/fps, ... seconds. With the
  default --num_frames 3 at 2 fps this is the 0.0s / 0.5s / 1.0s early-window
  snapshot: the pipeline reads only the opening second of every clip and does
  NOT wait for the maneuver to conclude.

Usage
-----
  # Whole grid (all backbones, all precisions) + hybrids + aggregate:
  python train.py --dataset carla --out_dir ./hw_out_carla

  # One backbone (e.g. for parallel SLURM array jobs), then aggregate:
  python train.py --dataset carla --backbone dinov3 --out_dir ./hw_out_carla
  python train.py --hybrids_only --out_dir ./hw_out_carla  # after all 5 done
  python train.py --aggregate --out_dir ./hw_out_carla

  # Quick smoke test on 5% of the data:
  python train.py --dataset carla --out_dir ./hw_out --data_frac 0.05 \
                  --energy_clips 64

Credentials
-----------
  Gated checkpoints (e.g. DINOv3, Qwen3-VL) need a Hugging Face token. Provide
  it via the environment or a local ``.env`` file (never commit it):
      export HF_TOKEN=hf_xxx          # or put HF_TOKEN=hf_xxx in ./.env
  Dataset roots may likewise be set via ``CARLA_DATA_ROOT`` / ``DAAD_DATA_ROOT``.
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
import threading
import time
from typing import Any, Callable, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger("benchmark")


def _load_dotenv() -> None:
    """Load ``KEY=VALUE`` pairs from a local ``.env`` file into ``os.environ``.

    This keeps gated-model credentials (``HF_TOKEN``) and other secrets out of
    source control and out of SLURM submission scripts. Looks first beside this
    script, then in the repository root (one level up), so a single shared
    ``.env`` works for every sub-benchmark. Existing environment variables are
    never overwritten (``setdefault`` semantics). Missing or malformed lines are
    silently ignored.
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
    """Configure the root logger with a concise, timestamped console format.

    Idempotent: calling it more than once does not add duplicate handlers.

    Args:
        level: Logging threshold for the console handler (e.g.
            ``logging.INFO`` or ``logging.DEBUG``).
    """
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


# Third-party imports are deliberately placed after the os.environ setup and
# .env loading above so that allocator/tokenizer settings take effect before
# torch is imported; E402 is therefore expected and suppressed.
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (f1_score, accuracy_score,  # noqa: E402
                             balanced_accuracy_score,
                             precision_recall_fscore_support,
                             classification_report, confusion_matrix)


# ==============================================================================
# CONFIG — must match the benchmark / paper
# ==============================================================================

# Dataset-specific configurations
CARLA_CLASS_NAMES = ["BF", "CINF", "COUTF", "FLF_B1", "FLF_B2", "FLF_B3", "FLF_B4", "FRF", "LCF"]
DAAD_CLASS_NAMES = ["Left Lane Change", "Left Turn", "Right Lane Change",
                    "Right Turn", "Stop", "Straight", "U Turn"]

# Default to CARLA (can be overridden by command line args)
CLASS_NAMES = CARLA_CLASS_NAMES
NUM_CLASSES = len(CLASS_NAMES)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# HF ids for the five backbones. Preprocessing is taken from each
# checkpoint's own image processor at load time. `feat_dim` is the per-frame
# descriptor width used in the paper: the four specialist encoders emit the
# 768-d pooled ViT token (CLIP/SigLIP-2 read the vision tower's pooled token,
# NOT the lower-dim contrastive projection head), and Qwen-2B emits 2048-d. The
# measured width is also recorded at runtime and cross-checked against this hint.
BACKBONES = {
    "dinov2":  dict(hf_id="facebook/dinov2-base",  family="vit",   feat_dim=768),
    "dinov3":  dict(hf_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
                    family="vit",   feat_dim=768),
    "clip":    dict(hf_id="openai/clip-vit-base-patch16",
                    family="clip",  feat_dim=768),
    "siglip2": dict(hf_id="google/siglip2-base-patch16-224",
                    family="siglip", feat_dim=768),
    "qwen3vl": dict(hf_id="Qwen/Qwen3-VL-2B-Instruct",
                    family="qwen",  feat_dim=2048),
}

# Display names + paper "Type" tags + static param counts (millions) for tables.
DISP = {"clip": "CLIP", "siglip2": "SigLIP~2", "dinov3": "DINOv3",
        "dinov2": "DINOv2", "qwen3vl": "Qwen-2B"}
PARAM_M = {"dinov2": 86.6, "dinov3": 85.7, "clip": 87.5, "siglip2": 92.9,
           "qwen3vl": 2000}
TYPE_TAG = {"dinov2": "VE", "dinov3": "VE", "clip": "VE", "siglip2": "VE",
            "qwen3vl": "VLM"}

# INT8 path preference per family: which to try FIRST. Both paths are W8A16.
INT8_PREF = {"vit": "torchao", "clip": "torchao", "siglip": "torchao",
             "qwen": "bnb"}

PRECISIONS_ALL = ["fp32", "fp16", "int8"]


# ==============================================================================
# REPRODUCIBILITY / NUMERICS POLICY
# ==============================================================================

def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and torch (CPU+CUDA) and enable deterministic cuDNN.

    Args:
        seed: The seed applied to every random number generator.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def enforce_strict_fp32() -> None:
    """Disable TF32 everywhere so 'fp32' really is IEEE FP32 on Ampere+.

    cuDNN enables TF32 by default; PyTorch matmul does not — without this,
    the fp32 column would silently mix numeric formats across op types.
    """
    torch.set_float32_matmul_precision("highest")
    try:  # torch >= 2.9 API
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    except (AttributeError, RuntimeError):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _trim_host_memory() -> None:
    """Return freed glibc heap pages to the OS.

    Long extraction loops (10^5+ PIL decodes + processor calls) fragment the
    glibc heap; RSS grows until the SLURM cgroup OOM-kills the job even
    though Python has freed the objects. malloc_trim(0) hands the pages back.
    """
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001  (non-glibc platforms)
        pass


def _pkg_version(pkg: str) -> str:
    try:
        import importlib.metadata as md
        return md.version(pkg)
    except Exception:  # noqa: BLE001
        return "n/a"


def collect_env(device: torch.device, monitor: Optional["GpuMonitor"]) -> dict:
    """Capture the runtime environment for reproducibility metadata.

    Args:
        device: The active torch device.
        monitor: An active :class:`GpuMonitor` for static device info, or
            ``None`` (e.g. on CPU).

    Returns:
        A JSON-serialisable dict of library versions, numerics policy, and
        (when available) GPU/driver details.
    """
    info = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": _pkg_version("torchvision"),
        "transformers": _pkg_version("transformers"),
        "torchao": _pkg_version("torchao"),
        "bitsandbytes": _pkg_version("bitsandbytes"),
        "cuda": torch.version.cuda,
        "cudnn": (torch.backends.cudnn.version()
                  if torch.backends.cudnn.is_available() else None),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_capability"] = ".".join(
            map(str, torch.cuda.get_device_capability(device)))
    if monitor is not None:
        info.update(monitor.device_info())
    return info


# ==============================================================================
# FRAME DISCOVERY (mirrors the benchmark)
# ==============================================================================

def _is_image(p: str) -> bool:
    return p.lower().endswith(IMG_EXTS)


def _list_images_recursive(path: str) -> list[str]:
    if os.path.isdir(path):
        out = []
        for root, _, files in os.walk(path):
            for f in sorted(files):
                p = os.path.join(root, f)
                if _is_image(p):
                    out.append(p)
        return out
    if os.path.isfile(path) and _is_image(path):
        return [path]
    return []


def _early_window_sample(items: list[str], k: int) -> list[str]:
    """Early-window snapshot selection: the first k frames of the clip.

    Frames are dumped at a fixed rate, so the first k frames are the absolute
    temporal milestones 0, 1/fps, 2/fps, ... seconds (e.g. 0.0/0.5/1.0s at
    2fps for k=3). This is a strict early-window strategy bounded within the
    opening of the clip — it does NOT wait for the maneuver to conclude and
    bypasses everything past the k-th frame. `items` is assumed to be in
    chronological (sorted-filename) order, which `_list_images_recursive`
    guarantees. Shorter clips are tail-padded by repeating the last available
    frame so the batch stays exactly k frames.
    """
    if k <= 0 or not items:
        raise ValueError("need k>=1 and non-empty items")
    if len(items) >= k:
        return items[:k]
    return items + [items[-1]] * (k - len(items))


def _resolve_split_dir(data_root: str, split: str) -> str:
    for s in (split, split.lower(), split.upper(), split.capitalize()):
        p = os.path.join(data_root, s)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(f"split '{split}' not found under {data_root}")


def gather_recordings(split_dir: str, num_frames: int,
                      class_names: list[str] = CLASS_NAMES) -> list[dict]:
    """Collect clip records from a ``split_first`` split directory.

    Expects ``split_dir/<ClassName>/<clip>/frame_*.jpg`` and selects the first
    ``num_frames`` frames of each clip (tail-padded if shorter).

    Args:
        split_dir: Path to one split (e.g. ``.../train``).
        num_frames: Frames to keep per clip (``T``).
        class_names: Ordered class labels; folders outside this list are
            ignored, and the label index is the list position.

    Returns:
        A list of ``{"frames", "label", "path"}`` records.

    Raises:
        FileNotFoundError: If no class subfolders or no samples are found.
    """
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    class_dirs = sorted(
        os.path.join(split_dir, d) for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d)))
    if not class_dirs:
        raise FileNotFoundError(f"no class subfolders under {split_dir}")
    samples = []
    for cdir in class_dirs:
        base = os.path.basename(cdir)
        if base not in name_to_idx:
            continue
        label = int(name_to_idx[base])
        for n in sorted(os.listdir(cdir)):
            child = os.path.join(cdir, n)
            if os.path.isdir(child):
                imgs = _list_images_recursive(child)
                if imgs:
                    samples.append(dict(frames=_early_window_sample(imgs, num_frames),
                                        label=label, path=child))
            elif os.path.isfile(child) and _is_image(child):
                samples.append(dict(frames=_early_window_sample([child], num_frames),
                                    label=label, path=child))
    if not samples:
        raise FileNotFoundError(f"no samples under {split_dir}")
    return samples


def _load_splits_class_first(data_root: str, num_frames: int,
                             class_names: list[str]) -> tuple:
    """Load a dataset whose top-level dirs are *class names* containing
    train/val/test sub-dirs (e.g. the DAAD driving dataset).

    Layout:  data_root/<ClassName>/{train,val,test}/<uuid>/…/frame_N.jpg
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
                imgs = _list_images_recursive(sample_dir)
                if imgs:
                    result[split].append(dict(
                        frames=_early_window_sample(imgs, num_frames),
                        label=label, path=sample_dir))
    if not result["train"]:
        raise FileNotFoundError(
            f"no training samples found under {data_root}; "
            f"expected class dirs named: {class_names}")
    return result["train"], result["val"], result["test"]


def stratified_subsample(samples: list[dict], frac: float,
                         seed: int) -> list[dict]:
    """Per-class subsampling so smoke tests keep all classes."""
    rng = random.Random(seed)
    by_label: dict[int, list[dict]] = {}
    for s in samples:
        by_label.setdefault(s["label"], []).append(s)
    out = []
    for label in sorted(by_label):
        items = by_label[label]
        k = max(1, int(round(len(items) * frac)))
        out.extend(rng.sample(items, min(k, len(items))))
    rng.shuffle(out)
    return out


# ==============================================================================
# BACKBONE LOADING
# Every backbone exposes the same two functions:
#   prep(list[PIL])  -> CPU-side model inputs           (UNTIMED, no GPU work)
#   forward(inputs)  -> [B, D] float32 CPU features     (TIMED: H2D+fwd+D2H)
# ==============================================================================

def _hf_token() -> Optional[str]:
    return (os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None)


def load_backbone(name: str, precision: str,
                  device: torch.device) -> tuple[Callable, Callable, str]:
    """Returns (prep_fn, forward_fn, int8_method_str)."""
    cfg = BACKBONES[name]
    if cfg["family"] == "qwen":
        return _load_qwen(cfg, precision, device)

    from transformers import AutoModel, AutoImageProcessor
    token = _hf_token()
    # Per-checkpoint official preprocessing (resize/crop/normalise/resample).
    proc = AutoImageProcessor.from_pretrained(cfg["hf_id"], token=token)
    model = AutoModel.from_pretrained(cfg["hf_id"], token=token)
    # Paper §III-B: the per-frame descriptor is the 768-d pooled ViT token. For
    # the contrastive image-text models (CLIP, SigLIP-2) we therefore read the
    # vision tower's pooled token rather than the contrastive projection head
    # (CLIP's get_image_features projects 768 -> 512, which would break the
    # stated 768-d / 1536-d / 2816-d feature and hybrid widths).
    if cfg["family"] in ("clip", "siglip"):
        model = model.vision_model
    model.eval().to(device)

    int8_method = ""
    in_dtype = torch.float32
    if precision == "fp16":
        model = model.half()
        in_dtype = torch.float16
    elif precision == "int8":
        # W8A16: int8 weights + 16-bit activations. torchao Int8WeightOnly is
        # weight-only, so the matmul accumulates in the *activation* dtype.
        # DINOv3 and SigLIP-2 have intermediate activations large enough that
        # the quantisation perturbation pushes them past fp16's ±65504 range
        # (-> inf -> NaN features -> head collapses to one class, ~3% F1).
        # bf16 has FP32's exponent range, so it stays finite while remaining a
        # 16-bit activation path; CLIP/DINOv2 (which never overflowed) are
        # numerically unaffected. Bnb/Qwen keeps fp16 (LLM.int8 handles
        # outliers in fp16 explicitly).
        in_dtype = torch.bfloat16
        model = model.to(in_dtype)
        model, int8_method = _quantize_int8(model, cfg["family"], device)

    use_proj = (cfg["family"] in ("clip", "siglip")
                and hasattr(model, "get_image_features"))
    cast_in = precision in ("fp16", "int8")

    def prep(pil_imgs: list[Image.Image]) -> torch.Tensor:
        return proc(images=pil_imgs, return_tensors="pt").pixel_values

    def forward(px: torch.Tensor) -> torch.Tensor:
        x = px.to(device, non_blocking=True)
        if cast_in:
            x = x.to(in_dtype)
        with torch.no_grad():
            if use_proj:
                out = model.get_image_features(pixel_values=x)
            else:
                out = model(pixel_values=x)
            if isinstance(out, torch.Tensor):
                feats = out
            elif getattr(out, "pooler_output", None) is not None:
                feats = out.pooler_output
            elif getattr(out, "last_hidden_state", None) is not None:
                feats = out.last_hidden_state[:, 0]
            else:
                feats = out[1]
        return feats.float().cpu()

    return prep, forward, int8_method


def _quantize_int8(model: nn.Module, family: str,
                   device: torch.device) -> tuple[nn.Module, str]:
    """Try W8A16 INT8 paths in family-preferred order.

    Each attempt runs on a deep copy so a half-quantized model never leaks
    into the fallback path. Returns (model, method_used).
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
                except ImportError:  # torchao < 0.10
                    from torchao.quantization import int8_weight_only
                    qcfg = int8_weight_only()
                m = copy.deepcopy(model).to(device)
                quantize_(m, qcfg)
                return m, "torchao-int8wo-W8A16"
            else:
                import bitsandbytes as bnb
                # Build on CPU: Int8Params quantizes during the CPU->CUDA move.
                m = _swap_linear_to_bnb8(copy.deepcopy(model).cpu(), bnb)
                m = m.to(device)
                return m, "bnb-llmint8-W8A16"
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning(f"  [int8] {method} failed: {type(e).__name__}: {e}")
            continue
    raise RuntimeError(f"all INT8 paths failed; last error: {last_err}")


def _swap_linear_to_bnb8(model: nn.Module, bnb: Any) -> nn.Module:
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            new = bnb.nn.Linear8bitLt(child.in_features, child.out_features,
                                      bias=child.bias is not None,
                                      has_fp16_weights=False)
            new.weight = bnb.nn.Int8Params(
                child.weight.data.to(torch.float16).clone(),
                requires_grad=False)
            if child.bias is not None:
                new.bias = nn.Parameter(child.bias.data.clone())
            setattr(model, name, new)
        else:
            _swap_linear_to_bnb8(child, bnb)
    return model


def _load_qwen(cfg: dict, precision: str, device: torch.device) -> tuple[Callable, Callable, str]:
    """Qwen3-VL: full multimodal forward, final hidden state, masked mean.

    Frames of a clip are processed as ONE padded batch; pooling uses the
    attention mask so pad tokens never contaminate features.
    """
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    token = _hf_token()
    processor = Qwen3VLProcessor.from_pretrained(cfg["hf_id"], token=token)

    int8_method = ""
    kw: dict = dict(device_map={"": device.index or 0}, token=token)
    if precision == "int8":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kw["dtype"] = torch.float16
        int8_method = "bnb-llmint8-W8A16"
        model_dtype = torch.float16
    elif precision == "fp16":
        kw["dtype"] = torch.float16
        model_dtype = torch.float16
    else:
        kw["dtype"] = torch.float32
        model_dtype = torch.float32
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
            # Call the base model, not the CausalLM head: feature extraction
            # only needs the final hidden state. This skips materialising the
            # full-vocab logits (~152k wide) and storing every layer's hidden
            # state, cutting peak VRAM with bitwise-identical features.
            out = model.model(**enc, use_cache=False)
        h = out.last_hidden_state                     # [B, L, 2048]
        mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        feats = (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return feats.float().cpu()                    # [B, 2048]

    return prep, forward, int8_method


# ==============================================================================
# NVML GPU MONITOR (power / energy / temperature / clocks)
# ==============================================================================

def _resolve_nvml_handle(pynvml: Any, cuda_index: int) -> Any:
    """Map a *CUDA* device index to the physical NVML handle.

    NVML ignores CUDA_VISIBLE_DEVICES; without this mapping a SLURM job
    given e.g. physical GPU 2 would read power from GPU 0 (someone else's
    job).
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None or not cvd.strip():
        return pynvml.nvmlDeviceGetHandleByIndex(cuda_index)
    entries = [e.strip() for e in cvd.split(",") if e.strip()]
    ent = entries[cuda_index]
    if ent.lstrip("-").isdigit():
        return pynvml.nvmlDeviceGetHandleByIndex(int(ent))
    try:                                   # UUID form (GPU-xxxx / MIG-xxxx)
        return pynvml.nvmlDeviceGetHandleByUUID(ent)
    except TypeError:
        return pynvml.nvmlDeviceGetHandleByUUID(ent.encode())


class GpuMonitor:
    """Windowed GPU telemetry.

    Energy comes from the driver's cumulative energy counter
    (nvmlDeviceGetTotalEnergyConsumption, mJ — exact integration at driver
    granularity); a background sampling thread additionally records
    (power, temperature, SM clock) at ~hz while a measurement window is
    active, for thermal/throttling diagnostics and as the energy fallback.
    """

    def __init__(self, cuda_index: int = 0, hz: int = 100) -> None:
        import pynvml
        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.handle = _resolve_nvml_handle(pynvml, cuda_index)
        self.interval = 1.0 / max(1, hz)
        self._samples: list[tuple[float, float, float]] = []
        self._run = False
        self._active = False
        self._thread: Optional[threading.Thread] = None
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            self.has_energy_counter = True
        except Exception:  # noqa: BLE001
            self.has_energy_counter = False

    # ---- energy counter ------------------------------------------------------
    def energy_mj(self) -> Optional[float]:
        """Return the driver's cumulative energy counter (mJ), or ``None``.

        ``None`` is returned on GPUs that do not expose
        ``nvmlDeviceGetTotalEnergyConsumption``; callers then fall back to
        power-sample integration.
        """
        if not self.has_energy_counter:
            return None
        return float(self.pynvml.nvmlDeviceGetTotalEnergyConsumption(
            self.handle))

    # ---- sampling thread -----------------------------------------------------
    def _loop(self) -> None:
        nv = self.pynvml
        while self._run:
            if self._active:
                try:
                    p = nv.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                    t = float(nv.nvmlDeviceGetTemperature(
                        self.handle, nv.NVML_TEMPERATURE_GPU))
                    c = float(nv.nvmlDeviceGetClockInfo(
                        self.handle, nv.NVML_CLOCK_SM))
                    self._samples.append((p, t, c))
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(self.interval)

    def begin(self) -> None:
        """Start the background sampling thread (idle until :meth:`resume`)."""
        self._samples = []
        self._run = True
        self._active = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def resume(self) -> None:
        """Open a measurement window: start recording power/temp/clock samples."""
        self._active = True

    def pause(self) -> None:
        """Close the measurement window: stop recording samples."""
        self._active = False

    def end(self) -> dict:
        """Stop the thread and return aggregate power/temperature/clock stats."""
        self._run = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if not self._samples:
            return dict(power_w_mean=float("nan"), power_w_max=float("nan"),
                        temp_c_mean=float("nan"), sm_clock_mhz_mean=float("nan"),
                        n_power_samples=0)
        arr = np.asarray(self._samples)
        return dict(power_w_mean=float(arr[:, 0].mean()),
                    power_w_max=float(arr[:, 0].max()),
                    temp_c_mean=float(arr[:, 1].mean()),
                    sm_clock_mhz_mean=float(arr[:, 2].mean()),
                    n_power_samples=int(arr.shape[0]))

    # ---- idle baseline ------------------------------------------------------
    def measure_idle(self, seconds: float = 5.0) -> float:
        """Measure mean idle board power over a short window.

        Args:
            seconds: Sampling duration.

        Returns:
            Mean idle power in watts (from the energy counter when available,
            else from power-sample integration; ``0.0`` if no samples).
        """
        e0 = self.energy_mj()
        t0 = time.perf_counter()
        self.begin()
        self.resume()
        time.sleep(seconds)
        self.pause()
        stats = self.end()
        e1 = self.energy_mj()
        dt = time.perf_counter() - t0
        if e0 is not None and e1 is not None and e1 > e0:
            return (e1 - e0) / 1000.0 / dt
        return stats["power_w_mean"] if stats["n_power_samples"] else 0.0

    # ---- static device info --------------------------------------------------
    def device_info(self) -> dict:
        """Return static GPU/driver metadata (name, driver, power limit, ...)."""
        nv, h = self.pynvml, self.handle
        info = {"nvml_energy_counter": self.has_energy_counter}

        def _try(key, fn) -> None:
            try:
                v = fn()
                info[key] = v.decode() if isinstance(v, bytes) else v
            except Exception:  # noqa: BLE001
                info[key] = None

        _try("nvml_gpu_name", lambda: nv.nvmlDeviceGetName(h))
        _try("driver_version", lambda: nv.nvmlSystemGetDriverVersion())
        _try("power_limit_w",
             lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0)
        _try("gpu_total_mem_gb",
             lambda: round(nv.nvmlDeviceGetMemoryInfo(h).total / 2 ** 30, 1))
        _try("max_sm_clock_mhz",
             lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM))
        return info


# ==============================================================================
# THROUGHPUT + ENERGY MEASUREMENT
# ==============================================================================

def _load_clip_pils(sample: dict, num_frames: int) -> Optional[list]:
    try:
        imgs = [Image.open(fp).convert("RGB") for fp in sample["frames"]]
        return imgs if len(imgs) == num_frames else None
    except Exception as e:  # noqa: BLE001
        logger.warning(f"  [skip] {sample['path']}: {e}")
        return None


def measure_throughput_energy(
    name: str,
    prep: Callable,
    forward: Callable,
    samples: list[dict],
    precision: str,
    num_frames: int,
    batch_size: int,
    n_clips: int,
    device: torch.device,
    monitor: "GpuMonitor",
    idle_w: float,
    timing_reps: int,
    chunk_clips: int = 128,
    warmup_iters: int = 3,
) -> dict:
    """Measure feature-extraction throughput, power, and energy for a backbone.

    Decode and preprocessing run per chunk *outside* the measurement window for
    every backbone (including Qwen tokenisation/packing); only the
    host-to-device transfer, forward pass, and device-to-host readback are
    timed and metered. Energy is integrated from the NVML energy counter around
    each forward window, falling back to power-sample integration on GPUs
    without the counter. The timed region is repeated ``timing_reps`` times and
    the median repetition (by throughput) is reported as the headline.

    Args:
        name: Backbone key in :data:`BACKBONES`.
        prep: Untimed preprocessing callable mapping PIL frames to model inputs.
        forward: Timed callable mapping model inputs to ``[B, D]`` CPU features.
        samples: Clip records; the first ``n_clips`` are used for timing.
        precision: One of ``"fp32"``, ``"fp16"``, ``"int8"`` (for logging only).
        num_frames: Frames per clip (``T``).
        batch_size: Forward batch size for the ViT encoders (Qwen batches a
            whole clip at once).
        n_clips: Number of clips in the timed/powered subset.
        device: Target torch device.
        monitor: Active :class:`GpuMonitor` providing energy/power telemetry.
        idle_w: Measured idle board power (W), used for the active-energy field.
        timing_reps: Number of timed repetitions; the median is the headline.
        chunk_clips: Clips decoded/preprocessed per untimed chunk.
        warmup_iters: Untimed forward passes used to trigger lazy CUDA
            initialisation, autotuning, and allocator warm-up before timing.

    Returns:
        A dict with the headline throughput, power, energy-per-frame, peak
        VRAM, thermal/clock telemetry, and the per-repetition breakdown.

    Raises:
        RuntimeError: If no clip in the subset can be decoded.
    """
    is_qwen = BACKBONES[name]["family"] == "qwen"
    sel = samples[:n_clips]

    # ---- warmup: identical code path to the timed loop, but never metered ----
    # Triggers lazy CUDA context creation, cuDNN/cuBLAS autotuning, and
    # allocator growth so none of that one-off cost leaks into the timings.
    warm = None
    for s in sel:
        warm = _load_clip_pils(s, num_frames)
        if warm is not None:
            break
    if warm is None:
        raise RuntimeError("no clips loadable for timing")
    win = prep(warm)
    for im in warm:
        im.close()
    feat_dim = None
    for _ in range(max(1, warmup_iters)):
        if is_qwen:
            out = forward(win)
        else:
            out = forward(win[:min(batch_size, win.size(0))])
        feat_dim = int(out.shape[-1])
    # Clear the warmup cache and reset the peak-memory counter so the reported
    # VRAM reflects the steady-state timed run, not transient warmup blocks.
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # ---- timed repetitions ---------------------------------------------------
    rep_rows = []
    for rep in range(timing_reps):
        wall = 0.0
        energy_mj = 0.0
        frames_done = 0
        clips_done = 0
        monitor.begin()
        for c0 in range(0, len(sel), chunk_clips):
            chunk = sel[c0:c0 + chunk_clips]
            # UNTIMED: decode + preprocess.
            preps = []
            for s in chunk:
                pils = _load_clip_pils(s, num_frames)
                if pils is not None:
                    preps.append(prep(pils))
                    for im in pils:
                        im.close()
            if not preps:
                continue
            if is_qwen:
                batches = preps                       # one clip = one batch
            else:
                flat = torch.cat(preps, dim=0)
                batches = [flat[i:i + batch_size]
                           for i in range(0, flat.size(0), batch_size)]
            # TIMED + METERED: H2D + forward + D2H only.
            if device.type == "cuda":
                torch.cuda.synchronize()
            monitor.resume()
            e0 = monitor.energy_mj()
            t0 = time.perf_counter()
            for b in batches:
                _ = forward(b)
            if device.type == "cuda":
                torch.cuda.synchronize()
            wall += time.perf_counter() - t0
            e1 = monitor.energy_mj()
            monitor.pause()
            if e0 is not None and e1 is not None:
                energy_mj += (e1 - e0)
            clips_done += len(preps)
            frames_done += len(preps) * num_frames
        stats = monitor.end()

        if clips_done == 0:
            raise RuntimeError("no clips loaded for timing")
        thru = frames_done / wall
        if energy_mj > 0:
            mean_w = energy_mj / 1000.0 / wall
            energy_src = "nvml_energy_counter"
        else:
            mean_w = stats["power_w_mean"]
            energy_src = "power_poll_integration"
        e_frame_mj = (mean_w / thru) * 1000.0
        e_frame_active_mj = (max(0.0, mean_w - idle_w) / thru) * 1000.0
        rep_rows.append(dict(
            rep=rep, wall_s=round(wall, 4), n_clips=clips_done,
            throughput_img_s=round(thru, 2),
            mean_power_w=round(mean_w, 2),
            energy_per_frame_mJ=round(e_frame_mj, 3),
            energy_per_frame_active_mJ=round(e_frame_active_mj, 3),
            energy_per_clip_mJ=round(e_frame_mj * num_frames, 3),
            energy_source=energy_src,
            temp_c_mean=round(stats["temp_c_mean"], 1),
            sm_clock_mhz_mean=round(stats["sm_clock_mhz_mean"], 0),
            power_w_max=round(stats["power_w_max"], 1),
            n_power_samples=stats["n_power_samples"],
        ))
        logger.info(f"  [{name}/{precision}] rep {rep}: "
                    f"thru={rep_rows[-1]['throughput_img_s']} img/s  "
                    f"P={rep_rows[-1]['mean_power_w']}W  "
                    f"E_frame={rep_rows[-1]['energy_per_frame_mJ']} mJ "
                    f"({energy_src})")

    peak_vram_gb = (round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
                    if device.type == "cuda" else 0.0)

    # Headline = median rep by throughput (robust to stragglers).
    med = sorted(rep_rows, key=lambda r: r["throughput_img_s"])[len(rep_rows) // 2]
    thrus = [r["throughput_img_s"] for r in rep_rows]
    row = dict(
        backbone=name, precision=precision,
        n_clips=med["n_clips"], num_frames=num_frames,
        batch_size=(num_frames if is_qwen else batch_size),
        timing_reps=timing_reps,
        wall_s=med["wall_s"],
        throughput_img_s=med["throughput_img_s"],
        throughput_img_s_std=round(float(np.std(thrus)), 2),
        mean_power_w=med["mean_power_w"],
        idle_power_w=round(idle_w, 2),
        energy_per_frame_mJ=med["energy_per_frame_mJ"],
        energy_per_frame_active_mJ=med["energy_per_frame_active_mJ"],
        energy_per_clip_mJ=med["energy_per_clip_mJ"],
        energy_source=med["energy_source"],
        temp_c_mean=med["temp_c_mean"],
        sm_clock_mhz_mean=med["sm_clock_mhz_mean"],
        power_w_max=med["power_w_max"],
        n_power_samples=med["n_power_samples"],
        peak_vram_gb=peak_vram_gb,
        feat_dim_measured=feat_dim,
        reps=rep_rows,
    )
    logger.info(f"  [{name}/{precision}] headline: thru={row['throughput_img_s']} "
                f"img/s  P={row['mean_power_w']}W (idle {idle_w:.0f}W)  "
                f"E_frame={row['energy_per_frame_mJ']} mJ  "
                f"VRAM={peak_vram_gb} GB")
    return row


# ==============================================================================
# FULL FEATURE EXTRACTION (for accuracy)
# ==============================================================================

def extract_split_features(
    name: str,
    prep: Callable,
    forward: Callable,
    samples: list[dict],
    precision: str,
    num_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-frame features for every clip in a split.

    Args:
        name: Backbone key (for logging).
        prep: Preprocessing callable (PIL frames -> model inputs).
        forward: Forward callable (model inputs -> ``[B, D]`` CPU features).
        samples: Clip records for this split.
        precision: Precision tag (for logging).
        num_frames: Frames per clip (``T``).

    Returns:
        A ``(features, labels)`` pair with features of shape ``[N, T, D]`` and
        labels of shape ``[N]``, covering only the clips that decoded cleanly.

    Raises:
        RuntimeError: If no clip in the split yields features.
    """
    # Preallocate [N, F, D] once (no list + torch.stack, which transiently
    # doubles the full feature tensor in host RAM) and close every PIL image.
    feats: Optional[torch.Tensor] = None
    labels = torch.empty(len(samples), dtype=torch.long)
    n_ok = 0
    for i, s in enumerate(samples):
        pils = []
        try:
            pils = [Image.open(fp).convert("RGB") for fp in s["frames"]]
            if len(pils) != num_frames:
                continue
            f = forward(prep(pils)).view(num_frames, -1)   # [F, D]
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
        if i % 400 == 0:
            logger.info(f"    [{name}/{precision}] {i}/{len(samples)}")
        if i and i % 4000 == 0:
            _trim_host_memory()
    if n_ok == 0:
        raise RuntimeError(f"no features extracted for {name}/{precision}")
    _trim_host_memory()
    return feats[:n_ok], labels[:n_ok]


# ==============================================================================
# TEMPORAL HEAD (paper spec) + TRAIN/EVAL
# ==============================================================================

class TemporalHead(nn.Module):
    """Paper §III-C temporal-transformer head (the default probe).

    Given T per-frame feature vectors of width d_feat: (1) a linear input
    projection maps each frame to d_model=256; (2) a learnable [CLS] token is
    prepended and sinusoidal positional embeddings added; (3) a 2-layer
    transformer encoder (4 heads, FFN 512, pre-LayerNorm, GELU, dropout 0.1)
    processes the sequence; (4) the final [CLS] passes through an MLP head
    (LayerNorm -> Linear(256->128) -> GELU -> Linear(128->C)). Trainable
    parameters scale only with d_feat through the input projection (1.29 M at
    d_feat=768, 1.81 M at d_feat=2816), not with the label count C.
    """

    def __init__(self, feat_dim: int, d_model: int = 256, n_layers: int = 2,
                 n_heads: int = 4, ffn: int = 512,
                 n_classes: int = NUM_CLASSES, dropout: float = 0.1,
                 max_len: int = 16) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feat_dim, d_model)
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
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 128),
            nn.GELU(), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: [B, F, feat_dim]
        h = self.in_proj(x)
        B = h.size(0)
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
        h = h + self.pe[:, :h.size(1)]
        h = self.enc(h)
        return self.head(h[:, 0])


class DeepMLPHead(nn.Module):
    """Alternative probe head (selected with --head mlp; the paper default is
    the TemporalHead above): temporal mean+std pooling over the F frames ->
    deep residual MLP (LayerNorm + GELU + dropout).

    Why mean+std pooling: the std term carries the short-range *motion* signal
    that separates turns from lane-changes (the dominant confusion in the
    frozen probe) without any extra forward passes. Why LayerNorm and not
    BatchNorm: LayerNorm is robust to a size-1 final batch and to the small,
    imbalanced DAAD splits, so the head can be trained long without the
    drop-last/odd-batch hacks BatchNorm needs. The SAME head (same width,
    depth, dropout, optimiser, schedule, seeds) is trained for every single
    and every hybrid, so accuracy differences reflect the *representation*,
    not the classifier — which is the fairness requirement for the paper.
    """

    def __init__(self, feat_dim: int, n_classes: int = NUM_CLASSES,
                 width: int = 1024, depth: int = 4,
                 dropout: float = 0.4) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(2 * feat_dim)
        self.in_proj = nn.Linear(2 * feat_dim, width)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                          nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(width, width))
            for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width),
                                 nn.Linear(width, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # x: [B, F, D]
        pooled = torch.cat([x.mean(1), x.std(1, unbiased=False)], dim=-1)
        h = self.drop(self.act(self.in_proj(self.in_norm(pooled))))
        for blk in self.blocks:                            # residual MLP
            h = h + blk(h)
        return self.out(h)


def build_head(kind: str, feat_dim: int, n_classes: int, width: int = 1024,
               depth: int = 4, dropout: float = 0.4) -> nn.Module:
    """Construct the shared probe head.

    Args:
        kind: ``"transformer"`` (default; the paper §III-C temporal head) or
            ``"mlp"`` (the deep-residual-MLP variant).
        feat_dim: Per-frame feature width fed to the head.
        n_classes: Number of output classes ``C``.
        width: Hidden width of the MLP head (ignored by the transformer head).
        depth: Number of residual blocks in the MLP head (ignored by the
            transformer head).
        dropout: Dropout probability.

    Returns:
        The constructed head module.

    Raises:
        ValueError: If ``kind`` is not ``"mlp"`` or ``"transformer"``.
    """
    if kind == "transformer":
        return TemporalHead(feat_dim, n_classes=n_classes, dropout=dropout)
    if kind == "mlp":
        return DeepMLPHead(feat_dim, n_classes, width=width, depth=depth,
                           dropout=dropout)
    raise ValueError(f"unknown head '{kind}' (choose mlp | transformer)")


def class_weights(labels: torch.Tensor, n_classes: int,
                  device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights (imbalance-aware loss -> better
    macro-F1 on the long-tailed DAAD maneuver classes)."""
    counts = torch.bincount(labels, minlength=n_classes).double()
    w = counts.sum() / (n_classes * counts.clamp_min(1.0))
    return w.float().to(device)


def zscore_fit(feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-feature mean and (floored) std over all frames.

    Args:
        feats: Feature tensor of shape ``[N, F, D]``.

    Returns:
        A ``(mean, std)`` pair of shape ``[D]`` each; the std is clamped to a
        small positive floor to avoid division by zero.
    """
    flat = feats.reshape(-1, feats.size(-1))
    return flat.mean(0), flat.std(0).clamp_min(1e-6)


# A dataset split is a (features, labels) tensor pair.
Split = tuple[torch.Tensor, torch.Tensor]


def train_head(tr: Split, va: Split, te: Split, feat_dim: int,
               device: torch.device, epochs: int = 200, seed: int = 42,
               want_report: bool = False,
               class_names: list[str] = CLASS_NAMES,
               cfg: Optional[dict] = None) -> dict:
    """One head-training run. z-score fit on TRAIN only; early stop on val
    F1-macro; test set touched exactly once at the end.

    The frozen-feature head (paper §III-C temporal transformer by default) is
    trained up to cfg['... epochs'] with early stopping on val F1-macro and an
    optional imbalance-aware loss. `cfg` carries the head/optimiser hyper-
    parameters; it is IDENTICAL for every single and hybrid system so only the
    representation varies."""
    cfg = cfg or {}
    n_classes = len(class_names)
    seed_all(seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = tr, va, te
    mu, sd = zscore_fit(Xtr)

    def norm(features: torch.Tensor) -> torch.Tensor:
        return (features - mu) / sd

    Xtr, Xva, Xte = norm(Xtr), norm(Xva), norm(Xte)

    head = build_head(cfg.get("head", "transformer"), feat_dim, n_classes,
                      width=cfg.get("width", 1024), depth=cfg.get("depth", 4),
                      dropout=cfg.get("dropout", 0.4)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.get("lr", 3e-4),
                            weight_decay=cfg.get("weight_decay", 1e-4))
    weight = (class_weights(ytr, n_classes, device)
              if cfg.get("class_weighted") else None)
    lossf = nn.CrossEntropyLoss(
        weight=weight, label_smoothing=cfg.get("label_smoothing", 0.1))

    bs = min(cfg.get("batch_size", 256), len(Xtr))
    gen = torch.Generator().manual_seed(seed)
    tr_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True,
                       drop_last=False, generator=gen)
    total = epochs * max(1, len(tr_dl))
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    patience = cfg.get("patience", 40)
    best_va, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        head.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(head(xb), yb)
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
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        tp = head(Xte.to(device)).argmax(1).cpu()
        vp = head(Xva.to(device)).argmax(1).cpu()

    labels = list(range(n_classes))
    # Per-class precision/recall/F1/support on the test split (always computed
    # so every system x precision can be compared label-by-label, not only the
    # fp32 reference). balanced_accuracy = mean per-class recall, the imbalance-
    # robust accuracy companion to macro-F1.
    pc_p, pc_r, pc_f, pc_s = precision_recall_fscore_support(
        yte, tp, labels=labels, zero_division=0)
    out = {
        "test_f1_macro": float(f1_score(
            yte, tp, average="macro", labels=labels, zero_division=0)),
        "test_f1_weighted": float(f1_score(
            yte, tp, average="weighted", labels=labels, zero_division=0)),
        "test_f1_micro": float(f1_score(
            yte, tp, average="micro", labels=labels, zero_division=0)),
        "test_acc": float(accuracy_score(yte, tp)),
        "test_balanced_acc": float(balanced_accuracy_score(yte, tp)),
        "val_f1_macro": float(f1_score(
            yva, vp, average="macro", labels=labels, zero_division=0)),
        "val_acc": float(accuracy_score(yva, vp)),
        "per_class": {class_names[i]: {
            "precision": float(pc_p[i]), "recall": float(pc_r[i]),
            "f1": float(pc_f[i]), "support": int(pc_s[i])}
            for i in labels},
        "confusion": confusion_matrix(yte, tp, labels=labels).tolist(),
    }
    if want_report:
        out["report"] = classification_report(
            yte, tp, labels=labels,
            target_names=class_names, digits=4, zero_division=0)
    return out


_MEAN_KEYS = ("test_f1_macro", "test_f1_weighted", "test_f1_micro",
              "test_acc", "test_balanced_acc", "val_f1_macro", "val_acc")


def train_head_multi(tr: Split, va: Split, te: Split, feat_dim: int,
                     device: torch.device, epochs: int, seed: int,
                     n_seeds: int, want_report: bool = False,
                     class_names: list[str] = CLASS_NAMES,
                     cfg: Optional[dict] = None) -> dict:
    """Train the head over ``n_seeds`` seeds and aggregate the metrics.

    Args:
        tr: Training ``(features, labels)`` split.
        va: Validation split (early-stopping signal).
        te: Test split (evaluated once per seed).
        feat_dim: Per-frame feature width.
        device: Target torch device.
        epochs: Maximum epochs per seed.
        seed: Base seed; run ``i`` uses ``seed + i``.
        n_seeds: Number of seeds to average over.
        want_report: If True, attach a text classification report for seed 0.
        class_names: Ordered class labels.
        cfg: Shared head/optimiser configuration (see :func:`_head_cfg`).

    Returns:
        A metrics dict with percent mean and std for every headline metric,
        plus per-class statistics and a summed confusion matrix.
    """
    runs = []
    for i in range(n_seeds):
        runs.append(train_head(tr, va, te, feat_dim, device, epochs=epochs,
                               seed=seed + i, want_report=(want_report and i == 0),
                               class_names=class_names, cfg=cfg))
    out = {}
    for k in _MEAN_KEYS:
        vals = [r[k] for r in runs]
        out[k] = round(100 * float(np.mean(vals)), 2)
        out[k + "_std"] = round(100 * float(np.std(vals)), 2)
    out["test_f1_macro_runs"] = [round(100 * r["test_f1_macro"], 2)
                                 for r in runs]
    # Per-class metrics: mean +/- std across seeds (support is fixed by split).
    out["per_class"] = {}
    for cname in class_names:
        for metric in ("precision", "recall", "f1"):
            vals = [r["per_class"][cname][metric] for r in runs]
            out["per_class"].setdefault(cname, {})[metric] = \
                round(100 * float(np.mean(vals)), 2)
            out["per_class"][cname][metric + "_std"] = \
                round(100 * float(np.std(vals)), 2)
        out["per_class"][cname]["support"] = runs[0]["per_class"][cname]["support"]
    # Confusion matrix summed over seeds (integer counts, comparable scale).
    out["confusion"] = np.sum([np.array(r["confusion"]) for r in runs],
                              axis=0).tolist()
    out["n_seeds"] = n_seeds
    if want_report:
        out["report"] = runs[0]["report"]
    return out


# ==============================================================================
# FEATURE CACHE (per backbone × precision, so hybrids reuse singles' features)
# ==============================================================================

def _cache_path(out_dir: str, name: str, precision: str) -> str:
    """Return the on-disk path of a backbone's cached features for a precision."""
    return os.path.join(out_dir, "feat_cache", f"{name}_{precision}.pt")


def save_feature_cache(
    out_dir: str,
    name: str,
    precision: str,
    splits: tuple[Split, Split, Split],
) -> None:
    """Persist a backbone's train/val/test features so hybrids can reuse them."""
    os.makedirs(os.path.join(out_dir, "feat_cache"), exist_ok=True)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits
    torch.save({"Xtr": Xtr, "ytr": ytr, "Xva": Xva, "yva": yva,
                "Xte": Xte, "yte": yte}, _cache_path(out_dir, name, precision))


def load_feature_cache(
    out_dir: str, name: str, precision: str,
) -> Optional[tuple[Split, Split, Split]]:
    """Load cached features for a backbone/precision, or ``None`` if absent."""
    p = _cache_path(out_dir, name, precision)
    if not os.path.isfile(p):
        return None
    d = torch.load(p, weights_only=True)
    return ((d["Xtr"], d["ytr"]), (d["Xva"], d["yva"]), (d["Xte"], d["yte"]))


def l2norm_lastdim(X: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-frame L2 normalisation along the last (feature) axis.

    Args:
        X: Feature tensor of shape ``[N, F, D]``.

    Returns:
        The L2-normalised tensor (same shape), with a small denominator floor.
    """
    return X / X.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def save_hybrid_json(out_dir: str, key: str, ent: dict) -> None:
    """Write one hybrid's full record to its own file (e.g.
    hybrids/dinov2+clip.json), so every model — single or hybrid — has a
    standalone JSON with all per-precision detail, not only the combined
    hybrids.json."""
    hdir = os.path.join(out_dir, "hybrids")
    os.makedirs(hdir, exist_ok=True)
    safe = key.replace("+", "__")     # keep filenames shell/path friendly
    with open(os.path.join(hdir, f"{safe}.json"), "w") as f:
        json.dump({"hybrid": key, **ent}, f, indent=2)


# ==============================================================================
# DRIVER — single backbone
# ==============================================================================

def run_backbone(
    args: argparse.Namespace,
    monitor: Optional["GpuMonitor"],
    idle_w: float,
    samples: tuple[list[dict], list[dict], list[dict]],
    device: torch.device,
    env_info: dict,
    class_names: list[str] = CLASS_NAMES,
) -> dict:
    """Profile and (optionally) train heads for one single backbone.

    For each requested precision this measures hardware cost, extracts (or
    reuses cached) features, trains the shared head over the configured seeds,
    and checkpoints a ``<backbone>.json`` after every precision so an
    interrupted run keeps its progress.

    Args:
        args: Parsed command-line arguments.
        monitor: Active GPU telemetry monitor, or ``None`` on CPU.
        idle_w: Measured idle board power (W).
        samples: ``(train, val, test)`` clip-record lists.
        device: Target torch device.
        env_info: Environment metadata recorded into the result.
        class_names: Ordered class labels for this dataset.

    Returns:
        The accumulated result dict for this backbone (also written to disk).
    """
    name = args.backbone
    tr_s, va_s, te_s = samples
    results = {"backbone": name, "rows": [], "f1": {}, "f1_std": {},
               "f1_runs": {}, "f1_full": {}, "param_m": PARAM_M[name],
               "type": TYPE_TAG[name], "feat_dim_measured": None,
               "n_seeds": args.n_seeds, "head_epochs": args.head_epochs,
               "seed": args.seed, "env": env_info}

    for prec in args.precisions:
        logger.info(f"=== {name} @ {prec} ===")
        prep = forward = None
        try:
            prep, forward, int8m = load_backbone(name, prec, device)

            if monitor:
                row = measure_throughput_energy(
                    name, prep, forward, tr_s, prec, args.num_frames,
                    args.batch_size, args.energy_clips, device, monitor,
                    idle_w, args.timing_reps, args.chunk_clips)
                row["int8_method"] = int8m
                results["rows"].append(row)
                results["feat_dim_measured"] = row["feat_dim_measured"]

            if args.retrain_head:
                splits = (load_feature_cache(args.out_dir, name, prec)
                          if args.reuse_cache else None)
                if splits is not None:
                    logger.info(f"  [{name}/{prec}] reusing cached features "
                                f"({_cache_path(args.out_dir, name, prec)})")
                    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits
                else:
                    Xtr, ytr = extract_split_features(name, prep, forward,
                                                      tr_s, prec,
                                                      args.num_frames)
                    Xva, yva = extract_split_features(name, prep, forward,
                                                      va_s, prec,
                                                      args.num_frames)
                    Xte, yte = extract_split_features(name, prep, forward,
                                                      te_s, prec,
                                                      args.num_frames)
                    # Cache features per precision so hybrids compose later.
                    save_feature_cache(args.out_dir, name, prec,
                                       ((Xtr, ytr), (Xva, yva), (Xte, yte)))
                feat_dim = Xtr.size(-1)
                results["feat_dim_measured"] = int(feat_dim)
                m = train_head_multi((Xtr, ytr), (Xva, yva), (Xte, yte),
                                     feat_dim, device, epochs=args.head_epochs,
                                     seed=args.seed, n_seeds=args.n_seeds,
                                     want_report=(prec == "fp32"),
                                     class_names=class_names,
                                     cfg=getattr(args, "head_cfg", None))
                results["f1"][prec] = m["test_f1_macro"]
                results["f1_std"][prec] = m["test_f1_macro_std"]
                results["f1_runs"][prec] = m["test_f1_macro_runs"]
                # Keep the full metric block (acc, balanced-acc, per-class,
                # confusion) for every precision, not just fp32.
                results["f1_full"][prec] = m
                logger.info(f"  [{name}/{prec}] Test F1-macro = "
                            f"{m['test_f1_macro']} ± {m['test_f1_macro_std']} "
                            f"({args.n_seeds} seeds)")
                del Xtr, ytr, Xva, yva, Xte, yte, splits
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as e:
            # OOM / CUDA error in load OR forward: drop this precision but free
            # the GPU so the leak can't starve the next precision (the cause of
            # fp16 OOMing right after an fp32 load failure), then continue.
            logger.warning(f"[skip] {name}@{prec}: out of memory "
                           f"({type(e).__name__}) — freed GPU, continuing.")
        except Exception as e:  # noqa: BLE001
            logger.error(f"[fail] {name}@{prec}: {type(e).__name__}: {e}")
        finally:
            prep = forward = None
            _trim_host_memory()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Checkpoint after every precision so an OOM/timeout keeps progress.
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
            json.dump(results, f, indent=2)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"[done] wrote {os.path.join(args.out_dir, f'{name}.json')}")
    return results


# ==============================================================================
# DRIVER — hybrids (derived by composition; no extra forward passes)
# ==============================================================================

def run_hybrids(
    args: argparse.Namespace,
    device: torch.device,
    class_names: list[str] = CLASS_NAMES,
) -> dict:
    """Train the shared head on every L2-normalised concatenated pair.

    Operates entirely from the cached per-precision single-backbone features,
    so no extra forward passes are run; hybrid energy and throughput are
    derived from the singles during aggregation. Caches are checked for sample
    alignment before fusion, and each finished pair is checkpointed.

    Args:
        args: Parsed command-line arguments.
        device: Target torch device.
        class_names: Ordered class labels for this dataset.

    Returns:
        A nested dict keyed by ``"<a>+<b>"`` with per-precision metrics.
    """
    logger.info("=" * 70)
    logger.info("  HYBRIDS — composing all pairwise combinations from feature cache")
    logger.info("=" * 70)

    hyb: dict = {}
    hp = os.path.join(args.out_dir, "hybrids.json")
    if args.reuse_cache and os.path.isfile(hp):
        with open(hp) as f:
            hyb = json.load(f)
        logger.info(f"[hybrid] resuming from existing {hp}")
        # Backfill the per-hybrid files for anything already in hybrids.json.
        for _k, _ent in hyb.items():
            save_hybrid_json(args.out_dir, _k, _ent)

    for prec in args.precisions:
        caches = {}
        for n in BACKBONES:
            c = load_feature_cache(args.out_dir, n, prec)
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
            # Caches must be sample-aligned (a backbone that skipped a bad
            # sample the other kept would silently shift every label).
            if not (torch.equal(ytr, ytr_b) and torch.equal(yva, yva_b)
                    and torch.equal(yte, yte_b)):
                logger.warning(f"[hybrid] {a}+{b} @ {prec}: caches misaligned "
                               f"(different samples survived extraction) — skipped.")
                continue

            def cat(Xa: torch.Tensor, Xb: torch.Tensor) -> torch.Tensor:
                """L2-normalise each stream, then concatenate (Eq. 1)."""
                return torch.cat(
                    [l2norm_lastdim(Xa), l2norm_lastdim(Xb)], dim=-1)

            Xtr, Xva, Xte = (cat(Xtr_a, Xtr_b), cat(Xva_a, Xva_b),
                             cat(Xte_a, Xte_b))
            feat_dim = Xtr.size(-1)
            logger.info(f"--- hybrid {DISP[a]}+{DISP[b]} @ {prec} (d={feat_dim}) ---")
            m = train_head_multi((Xtr, ytr), (Xva, yva), (Xte, yte),
                                 feat_dim, device, epochs=args.head_epochs,
                                 seed=args.seed, n_seeds=args.n_seeds,
                                 want_report=(prec == "fp32"),
                                 class_names=class_names,
                                 cfg=getattr(args, "head_cfg", None))
            ent = hyb.setdefault(key, {"param_m": PARAM_M[a] + PARAM_M[b],
                                       "dim": int(feat_dim),
                                       "precisions": {}})
            ent["precisions"][prec] = m
            logger.info(f"  {key} @ {prec}: Test F1-macro = "
                        f"{m['test_f1_macro']} ± {m['test_f1_macro_std']}")
            del Xtr, Xva, Xte
            _trim_host_memory()
            # Checkpoint after every pair so a kill keeps finished hybrids:
            # the combined hybrids.json AND a per-hybrid file (one file per
            # model, mirroring the per-single {name}.json), each carrying the
            # full per-precision detail (accuracy, per-class, confusion).
            os.makedirs(args.out_dir, exist_ok=True)
            with open(os.path.join(args.out_dir, "hybrids.json"), "w") as f:
                json.dump(hyb, f, indent=2)
            save_hybrid_json(args.out_dir, key, ent)
        del caches
        _trim_host_memory()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "hybrids.json"), "w") as f:
        json.dump(hyb, f, indent=2)
    logger.info(f"[done] wrote {os.path.join(args.out_dir, 'hybrids.json')}")
    return hyb


# ==============================================================================
# AGGREGATION → LaTeX + summary.json + report.md
# ==============================================================================

def _hybrid_cost(
    rows_a: Optional[dict], rows_b: Optional[dict],
) -> Optional[dict]:
    """Derive a hybrid's hardware cost from its two constituents' measured rows.

    Uses the paper's serial-execution model (§III-C / Table II footnote): the
    two frozen passes run back-to-back on one accelerator, so per-frame energy
    is the sum ``E_A + E_B``, sequential throughput is the reciprocal sum
    ``1 / (1/thr_A + 1/thr_B)``, and mean power is the energy-weighted
    time-average ``P = E_frame * thr_seq`` (NOT the sum of the two powers). A
    two-accelerator parallel throughput, ``min(thr_A, thr_B)``, is also
    reported.

    The function is defensive: a missing measurement row, an absent throughput
    or energy field, or a non-positive throughput (which would make the
    reciprocal sum undefined) all yield ``None`` rather than raising, so the
    aggregator can simply emit ``"--"`` for that cell.

    Args:
        rows_a: The first constituent's measured hardware row, or ``None``.
        rows_b: The second constituent's measured hardware row, or ``None``.

    Returns:
        A dict with ``throughput_parallel_img_s``,
        ``throughput_sequential_img_s``, ``energy_per_frame_mJ``,
        ``mean_power_w`` and ``peak_vram_gb``; or ``None`` if either input is
        missing or incomplete.
    """
    if not rows_a or not rows_b:
        return None
    ta = rows_a.get("throughput_img_s")
    tb = rows_b.get("throughput_img_s")
    ea = rows_a.get("energy_per_frame_mJ")
    eb = rows_b.get("energy_per_frame_mJ")
    if None in (ta, tb, ea, eb) or ta <= 0 or tb <= 0:
        return None
    thr_seq = 1.0 / (1.0 / ta + 1.0 / tb)
    e_frame = ea + eb
    return dict(
        throughput_parallel_img_s=round(min(ta, tb), 2),
        throughput_sequential_img_s=round(thr_seq, 2),
        energy_per_frame_mJ=round(e_frame, 3),
        # Energy-weighted time-average power: E_frame(mJ) * thr_seq(fr/s) / 1000.
        mean_power_w=round(e_frame * thr_seq / 1000.0, 2),
        peak_vram_gb=round((rows_a.get("peak_vram_gb") or 0.0)
                           + (rows_b.get("peak_vram_gb") or 0.0), 2),
    )


def aggregate(args: argparse.Namespace) -> None:
    """Combine per-backbone and hybrid JSONs into LaTeX, summary, and report.

    Reads every ``<backbone>.json`` and ``hybrids.json`` present in
    ``args.out_dir`` and emits ``latex_tables.txt``, ``summary.json`` and
    ``report.md``. Safe to run at any time; missing inputs simply produce
    fewer rows.

    Args:
        args: Parsed command-line arguments (only ``out_dir`` is required).
    """
    rows: dict = {}
    for name in BACKBONES:
        p = os.path.join(args.out_dir, f"{name}.json")
        if os.path.isfile(p):
            with open(p) as f:
                rows[name] = json.load(f)
    hyb: dict = {}
    hp = os.path.join(args.out_dir, "hybrids.json")
    if os.path.isfile(hp):
        with open(hp) as f:
            hyb = json.load(f)

    def get_row(name: str, prec: str) -> Optional[dict]:
        for r in rows.get(name, {}).get("rows", []):
            if r["precision"] == prec:
                return r
        return None

    def f1(name: str, prec: str) -> Optional[float]:
        return rows.get(name, {}).get("f1", {}).get(prec)

    def f1_std(name: str, prec: str) -> Optional[float]:
        return rows.get(name, {}).get("f1_std", {}).get(prec)

    def full_metrics(name: str, prec: str) -> Optional[dict]:
        return rows.get(name, {}).get("f1_full", {}).get(prec)

    def dim_of(name: str) -> int:
        return (rows.get(name, {}).get("feat_dim_measured")
                or BACKBONES[name]["feat_dim"])

    def pm(x: Any, s: Any) -> str:
        return f"{x} $\\pm$ {s}" if isinstance(s, (int, float)) else f"{x}"

    lines = []

    # ---- tab:backbones ----
    lines.append("% ==== tab:backbones ====")
    for n in ["dinov2", "dinov3", "clip", "siglip2", "qwen3vl"]:
        if n not in rows:
            continue
        lines.append(f"{DISP[n]:9s} & {PARAM_M[n]}\\,M & {dim_of(n)} & "
                     f"{TYPE_TAG[n]} \\\\")

    # ---- tab:precision (singles: thru / power / energy / F1 / ΔF1) ----
    lines.append("\n% ==== tab:precision (singles) ====")
    lines.append("% backbone & prec & img/s & W & mJ/frame & F1-macro & dF1 vs fp32")
    for n in ["clip", "dinov2", "dinov3", "siglip2", "qwen3vl"]:
        base = f1(n, "fp32")
        for prec in PRECISIONS_ALL:
            e = get_row(n, prec)
            v, s = f1(n, prec), f1_std(n, prec)
            if not e and v is None:
                continue
            thru = e["throughput_img_s"] if e else "--"
            pw = e["mean_power_w"] if e else "--"
            en = e["energy_per_frame_mJ"] if e else "--"
            f1c = pm(v, s) if v is not None else "--"
            d = (round(v - base, 2)
                 if v is not None and base is not None else "--")
            lines.append(f"{DISP[n]:9s} & {prec.upper()} & {thru} & {pw} & "
                         f"{en} & {f1c} & {d} \\\\")
        lines.append("\\hline")

    # ---- tab:leaderboard (singles + hybrids @ FP32, sorted by F1-macro) ----
    lines.append("\n% ==== tab:leaderboard (FP32) ====")
    lines.append("% system & type & params & dim & acc & F1-macro & F1-w & "
                 "val F1 & d(test-val)")
    board = []
    for n in BACKBONES:
        full = rows.get(n, {}).get("f1_full", {}).get("fp32")
        if not full:
            continue
        board.append((full["test_f1_macro"], DISP[n], TYPE_TAG[n],
                      PARAM_M[n], dim_of(n), full))
    for key, ent in hyb.items():
        full = ent.get("precisions", {}).get("fp32")
        if not full:
            continue
        a, b = key.split("+")
        nm = f"{DISP[a]}+{DISP[b]}"
        # Paper leaderboard groups: Vision-Language Hybrids vs Dual-Vision
        # Encoder Hybrids.
        tt = "VLM" if "qwen3vl" in (a, b) else "VE"
        board.append((full["test_f1_macro"], nm, tt,
                      ent["param_m"], ent["dim"], full))
    board.sort(key=lambda r: r[0], reverse=True)
    for _, nm, tt, pmm, dim, full in board:
        f1m = pm(full["test_f1_macro"], full.get("test_f1_macro_std"))
        vf = full.get("val_f1_macro", "--")
        delta = (round(full["test_f1_macro"] - vf, 2)
                 if isinstance(vf, (int, float)) else "--")
        lines.append(f"{nm:22s} & {tt} & {pmm}\\,M & {dim} & "
                     f"{full.get('test_acc', '--')} & "
                     f"\\textbf{{{f1m}}} & "
                     f"{full.get('test_f1_weighted', '--')} & {vf} & "
                     f"{delta} \\\\")

    # ---- tab:hybrid_precision (derived hardware cost + accuracy per prec) ----
    lines.append("\n% ==== tab:hybrid_precision (derived) ====")
    lines.append("% pair & prec & img/s (seq) & img/s (par) & ~Power/W & "
                 "~mJ/frame & F1-macro  (~ = serial-execution estimate)")
    for key, ent in hyb.items():
        a, b = key.split("+")
        for prec in PRECISIONS_ALL:
            m = ent.get("precisions", {}).get(prec)
            hc = _hybrid_cost(get_row(a, prec), get_row(b, prec))
            if not m and not hc:
                continue
            ts_ = hc["throughput_sequential_img_s"] if hc else "--"
            tp_ = hc["throughput_parallel_img_s"] if hc else "--"
            pw = f"$\\sim${hc['mean_power_w']}" if hc else "--"
            en = f"$\\sim${hc['energy_per_frame_mJ']}" if hc else "--"
            f1c = (pm(m["test_f1_macro"], m.get("test_f1_macro_std"))
                   if m else "--")
            lines.append(f"{DISP[a]}+{DISP[b]} & {prec.upper()} & {ts_} & "
                         f"{tp_} & {pw} & {en} & {f1c} \\\\")
        lines.append("\\hline")

    # ---- tab:hwcost (deployability frontier, FP16 operating points) ----
    lines.append("\n% ==== tab:hwcost (FP16 operating points) ====")
    lines.append("% system & params & img/s & mJ/frame & FP32 F1-macro "
                 "(hybrid img/s = parallel; % seq=sequential)")
    for n in ["siglip2", "clip", "dinov2", "dinov3", "qwen3vl"]:
        e = get_row(n, "fp16")
        full = rows.get(n, {}).get("f1_full", {}).get("fp32")
        if not e or not full:
            continue
        lines.append(f"{DISP[n]:9s} & {PARAM_M[n]}\\,M & "
                     f"{e['throughput_img_s']} & {e['energy_per_frame_mJ']} & "
                     f"{full['test_f1_macro']} \\\\")
    lines.append("\\hline")
    for key, ent in hyb.items():
        a, b = key.split("+")
        hc = _hybrid_cost(get_row(a, "fp16"), get_row(b, "fp16"))
        m = ent.get("precisions", {}).get("fp32")
        if not (hc and m):
            continue
        lines.append(f"{DISP[a]}+{DISP[b]} & {ent['param_m']}\\,M & "
                     f"{hc['throughput_parallel_img_s']} & "
                     f"{hc['energy_per_frame_mJ']} & {m['test_f1_macro']} \\\\"
                     f"  % seq={hc['throughput_sequential_img_s']} img/s")

    out = os.path.join(args.out_dir, "latex_tables.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    logger.info("\n".join(lines))
    logger.info(f"[done] wrote {out}")

    # ---- machine-readable summary -------------------------------------------
    summary = {"singles": rows, "hybrids": hyb,
               "derived_hybrid_costs": {}}
    for key in hyb:
        a, b = key.split("+")
        summary["derived_hybrid_costs"][key] = {
            prec: _hybrid_cost(get_row(a, prec), get_row(b, prec))
            for prec in PRECISIONS_ALL}
    sp = os.path.join(args.out_dir, "summary.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"[done] wrote {sp}")

    _write_report(args, rows, hyb, get_row, f1, f1_std, dim_of, full_metrics)


def _write_report(args: argparse.Namespace, rows: dict, hyb: dict,
                  get_row: Callable, f1: Callable, f1_std: Callable,
                  dim_of: Callable, full: Callable) -> None:
    """Render the human-readable ``report.md`` from aggregated results.

    Args:
        args: Parsed command-line arguments.
        rows: Per-backbone result dicts keyed by backbone name.
        hyb: Hybrid result dict keyed by ``"<a>+<b>"``.
        get_row: Accessor returning a backbone's measured row for a precision.
        f1: Accessor returning a backbone's test macro-F1 for a precision.
        f1_std: Accessor returning the macro-F1 std for a precision.
        dim_of: Accessor returning a backbone's feature width.
        full: Accessor returning the full metric block for a precision.
    """
    env = next((r["env"] for r in rows.values() if r.get("env")), {})
    L = ["# Hardware-aware benchmark report", ""]
    L.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    L.append("")
    L.append("## Environment")
    L.append("")
    for k in ["gpu_name", "nvml_gpu_name", "driver_version", "power_limit_w",
              "gpu_total_mem_gb", "max_sm_clock_mhz", "nvml_energy_counter",
              "cuda", "cudnn", "torch", "transformers", "torchao",
              "bitsandbytes", "python", "hostname",
              "float32_matmul_precision", "cudnn_deterministic"]:
        if k in env:
            L.append(f"- **{k}**: {env[k]}")
    L.append("")
    L.append("## Methodology")
    L.append("")
    head_kind = getattr(args, "head", "transformer")
    if head_kind == "mlp":
        head_desc = (" (width %s x depth %s)"
                     % (getattr(args, "head_width", "?"),
                        getattr(args, "head_depth", "?")))
    else:
        head_desc = (" (paper §III-C: d_model=256, 2-layer encoder, 4 heads, "
                     "FFN 512, dropout 0.1)")
    class_w = (" inverse-frequency class weighting,"
               if getattr(args, "class_weighted", False) else "")
    L += [
        "- Temporal sampling: T=%d early-window snapshot — the first %d frames"
        " of each clip (fixed-rate dump, so e.g. 0.0/0.5/1.0s at 2fps for T=3);"
        " the maneuver tail is bypassed." % (getattr(args, "num_frames", 3),
                                             getattr(args, "num_frames", 3)),
        "- TF32 disabled (matmul + cuDNN): the FP32 column is IEEE FP32.",
        "- Preprocessing from each checkpoint's own `AutoImageProcessor`.",
        "- Decode + preprocessing excluded from the timed region for *all*"
        " backbones (incl. Qwen tokenisation/packing); only H2D + forward +"
        " D2H are timed.",
        "- Energy from the NVML on-board energy counter around the timed"
        " windows (fallback: power-poll integration); idle power measured"
        " and reported, active energy = (P - P_idle)/throughput.",
        "- INT8 = W8A16 everywhere (int8 weights, 16-bit activations). The"
        " torchao ViT path is weight-only and runs bf16 activations"
        " (fp16 overflows DINOv3/SigLIP-2 -> NaN); bnb/Qwen runs fp16."
        " Per-row `int8_method` records the kernel path used.",
        f"- Head: {head_kind} probe{head_desc}"
        f", trained up to {getattr(args, 'head_epochs', '?')} epochs with"
        f" early-stopping patience {getattr(args, 'head_patience', '?')},"
        f" batch size {getattr(args, 'head_batch_size', '?')},"
        f"{class_w}"
        f" AdamW (lr {getattr(args, 'head_lr', '?')}, wd {getattr(args, 'head_wd', '?')}), "
        f" cosine schedule with 10% warmup, grad-clip 1.0, label smoothing"
        f" {getattr(args, 'label_smoothing', '?')}, "
        f" over {getattr(args, 'n_seeds', '?')} seed(s) from seed"
        f" {getattr(args, 'seed', '?')}; mean +/- std reported."
        " z-score fit on train only; early stopping on val F1-macro; test"
        " evaluated once. The identical head is trained for every single and"
        " hybrid system, so accuracy gaps reflect the representation only.",
        "- **Frozen-feature probing**: backbones are frozen; only the shared"
        " temporal-transformer head is trained (per the paper protocol)."
        " This isolates *representation quality* and keeps the"
        " energy/throughput numbers meaningful. It is NOT end-to-end"
        " fine-tuning — papers reporting 70%+ on this dataset fine-tune the"
        " backbone (or use full-video models), a different, far more expensive"
        " setup. On a small, imbalanced, fine-grained maneuver task, frozen"
        " features cap well below fine-tuned numbers; this protocol reports"
        " the best achievable frozen-probe accuracy under a fixed, fair"
        " comparison across all backbones.",
        "- Hybrids composed from cached per-precision features"
        " (L2-normalised, concatenated). Hybrid throughput reported both as"
        " min(t_a, t_b) (two-accelerator parallel) and 1/(1/t_a + 1/t_b)"
        " (sequential on one accelerator); energy is the sum.",
        "",
    ]

    L.append("## Singles — hardware metrics")
    L.append("")
    L.append("| Backbone | Prec | img/s | Power (W) | mJ/frame | mJ/frame (active) "
             "| Peak VRAM (GB) | Temp (°C) | SM (MHz) | INT8 path |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for n in BACKBONES:
        for prec in PRECISIONS_ALL:
            e = get_row(n, prec)
            if not e:
                continue
            L.append(f"| {DISP[n]} | {prec.upper()} | "
                     f"{e['throughput_img_s']} | {e['mean_power_w']} | "
                     f"{e['energy_per_frame_mJ']} | "
                     f"{e['energy_per_frame_active_mJ']} | "
                     f"{e['peak_vram_gb']} | {e['temp_c_mean']} | "
                     f"{e['sm_clock_mhz_mean']} | "
                     f"{e.get('int8_method', '') or '--'} |")
    L.append("")

    L.append("## Singles — classification quality (test, mean ± std over seeds)")
    L.append("")
    L.append("Macro-F1 / balanced-accuracy weight every class equally (robust "
             "to the class imbalance); weighted-F1 and accuracy are "
             "support-weighted. Val macro-F1 is the early-stopping signal — a "
             "large val→test gap reflects the small test split, not a leak.")
    L.append("")
    L.append("| Backbone | Prec | Acc | Bal-Acc | F1-macro | F1-weighted "
             "| F1-micro | Val F1-macro |")
    L.append("|---|---|---|---|---|---|---|---|")

    def _pm(m, key) -> str:
        v = m.get(key)
        s = m.get(key + "_std")
        return f"{v} ± {s}" if v is not None else "--"

    for n in BACKBONES:
        for prec in PRECISIONS_ALL:
            m = full(n, prec)
            if not m:
                continue
            L.append(f"| {DISP[n]} | {prec.upper()} | {_pm(m, 'test_acc')} | "
                     f"{_pm(m, 'test_balanced_acc')} | {_pm(m, 'test_f1_macro')} | "
                     f"{_pm(m, 'test_f1_weighted')} | {_pm(m, 'test_f1_micro')} | "
                     f"{_pm(m, 'val_f1_macro')} |")
    L.append("")

    # ---- per-class F1 (test) at the deployment precision (fp16) -------------
    class_names = (args.class_names if getattr(args, "class_names", None)
                   else CLASS_NAMES)
    L.append("## Per-class F1 (test, FP16) — where each backbone wins/loses")
    L.append("")
    hdr = "| Backbone | " + " | ".join(class_names) + " |"
    L.append(hdr)
    L.append("|---|" + "|".join(["---"] * len(class_names)) + "|")
    for n in BACKBONES:
        m = full(n, "fp16") or full(n, "fp32")
        if not m or "per_class" not in m:
            continue
        cells = []
        for c in class_names:
            pc = m["per_class"].get(c, {})
            cells.append(f"{pc.get('f1', '--')} (n={pc.get('support', '?')})")
        L.append(f"| {DISP[n]} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- confusion matrix for the strongest single (fp32) ------------------
    best = max(
        (n for n in BACKBONES if full(n, "fp32")),
        key=lambda n: full(n, "fp32")["test_f1_macro"], default=None)
    if best is not None and full(best, "fp32").get("confusion"):
        cm = full(best, "fp32")["confusion"]
        L.append(f"## Confusion matrix — {DISP[best]} FP32 "
                 f"(summed over {full(best, 'fp32').get('n_seeds', '?')} seeds, "
                 "rows = true, cols = predicted)")
        L.append("")
        L.append("| true ⧵ pred | " + " | ".join(class_names) + " |")
        L.append("|---|" + "|".join(["---"] * len(class_names)) + "|")
        for i, c in enumerate(class_names):
            L.append(f"| **{c}** | " + " | ".join(str(x) for x in cm[i]) + " |")
        L.append("")

    L.append("## Hybrids — accuracy (trained) & hardware cost (derived)")
    L.append("")
    L.append("| Pair | Prec | Acc | Bal-Acc | F1-macro | F1-weighted "
             "| img/s (sequential) | img/s (parallel) | Power (W) | mJ/frame |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for key, ent in hyb.items():
        a, b = key.split("+")
        for prec in PRECISIONS_ALL:
            m = ent.get("precisions", {}).get(prec)
            hc = _hybrid_cost(get_row(a, prec), get_row(b, prec))
            if not m and not hc:
                continue
            L.append(f"| {DISP[a]}+{DISP[b]} | {prec.upper()} | "
                     f"{_pm(m, 'test_acc') if m else '--'} | "
                     f"{_pm(m, 'test_balanced_acc') if m else '--'} | "
                     f"{_pm(m, 'test_f1_macro') if m else '--'} | "
                     f"{_pm(m, 'test_f1_weighted') if m else '--'} | "
                     f"{hc['throughput_sequential_img_s'] if hc else '--'} | "
                     f"{hc['throughput_parallel_img_s'] if hc else '--'} | "
                     f"{hc['mean_power_w'] if hc else '--'} | "
                     f"{hc['energy_per_frame_mJ'] if hc else '--'} |")
    L.append("")

    rp = os.path.join(args.out_dir, "report.md")
    with open(rp, "w") as f:
        f.write("\n".join(L))
    logger.info(f"[done] wrote {rp}")


# ==============================================================================
# CLI / MAIN
# ==============================================================================

def parse_args() -> argparse.Namespace:
    """Build the CLI parser, parse ``sys.argv``, and apply dataset presets.

    Selecting ``--dataset {carla,daad}`` fills in any unspecified
    dataset-dependent option (data root, layout, class names, frame count,
    seeds, batch size, class weighting) with the paper-aligned default; every
    such option can still be overridden explicitly on the command line.

    Dataset roots additionally fall back to the ``CARLA_DATA_ROOT`` /
    ``DAAD_DATA_ROOT`` environment variables before the built-in default, so
    paths need not be hard-coded for a given machine.

    Returns:
        The parsed and preset-completed argument namespace.

    Raises:
        SystemExit: If argparse rejects an invalid argument, or if a numeric
            argument falls outside its valid range.
    """
    class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                     argparse.RawDescriptionHelpFormatter):
        """Show argument defaults while preserving epilog line breaks."""

    p = argparse.ArgumentParser(
        prog="train.py",
        description="Hardware-aware benchmark of single and dual visual "
                    "backbones for real-time driving video understanding "
                    "(IEEE JETCAS). H100 / server profiling pipeline.",
        formatter_class=_Formatter,
        epilog="Examples:\n"
               "  # Full CARLA grid (all backbones, precisions, hybrids):\n"
               "  python train.py --dataset carla --out_dir ./hw_out_carla\n\n"
               "  # One backbone (e.g. a SLURM array task):\n"
               "  python train.py --dataset carla --backbone dinov3\n\n"
               "  # Compose hybrids from existing caches, then aggregate:\n"
               "  python train.py --hybrids_only --out_dir ./hw_out_carla\n\n"
               "  # Build tables/report from existing JSONs only:\n"
               "  python train.py --aggregate --out_dir ./hw_out_carla\n")
    p.add_argument("--dataset", choices=["carla", "daad"], default="carla",
                   help="Dataset preset; fills unspecified data_root, layout, "
                        "class_names, num_frames, data_frac, seeds, batch "
                        "size and class weighting with paper-aligned defaults.")
    p.add_argument("--backbone", choices=list(BACKBONES), default=None,
                   help="Run ONE backbone. Omit to run the full grid.")
    p.add_argument("--data_root", type=str, default=None,
                   help="Path to dataset root (overrides --dataset preset)")
    p.add_argument("--out_dir", type=str, default="./hw_out")
    p.add_argument("--precisions", nargs="+", default=PRECISIONS_ALL,
                   choices=PRECISIONS_ALL)
    p.add_argument("--num_frames", type=int, default=None,
                   help="early-window keyframes per clip (overrides --dataset preset)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--energy_clips", type=int, default=2000,
                   help="clips in the timed/powered loop")
    p.add_argument("--timing_reps", type=int, default=3,
                   help="repetitions of the timed loop (median is headline)")
    p.add_argument("--chunk_clips", type=int, default=128,
                   help="clips preprocessed per untimed chunk")
    p.add_argument("--power_hz", type=int, default=50,
                   help="NVML telemetry sampling rate")
    p.add_argument("--retrain_head", action="store_true", default=True,
                   help="extract full features + train head for F1")
    p.add_argument("--reuse_cache", action="store_true",
                   help="reuse existing feat_cache/*.pt instead of "
                        "re-extracting, and skip hybrids already in "
                        "hybrids.json (restart-friendly)")
    p.add_argument("--head_epochs", type=int, default=60,
                   help="max head-training epochs (paper §III-C: up to 60, "
                        "early stopping below)")
    p.add_argument("--head", choices=["mlp", "transformer"], default="transformer",
                   help="probe head: temporal transformer (default, paper "
                        "§III-C) or the deep residual MLP variant")
    p.add_argument("--head_width", type=int, default=1024,
                   help="MLP head hidden width (only used when --head mlp)")
    p.add_argument("--head_depth", type=int, default=4,
                   help="MLP head residual blocks (only used when --head mlp)")
    p.add_argument("--head_dropout", type=float, default=0.1,
                   help="dropout (paper §III-C: 0.1 for the temporal head)")
    p.add_argument("--head_lr", type=float, default=3e-4)
    p.add_argument("--head_wd", type=float, default=1e-4)
    p.add_argument("--head_batch_size", type=int, default=256,
                   help="paper §III-C: 256 for CARLA, 32 for DAAD (auto-set "
                        "by --dataset)")
    p.add_argument("--head_patience", type=int, default=10,
                   help="early-stopping patience (paper §III-C: 10)")
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--class_weighted", action="store_true", default=None,
                   help="inverse-frequency class weights (overrides --dataset preset)")
    p.add_argument("--n_seeds", type=int, default=None,
                   help="head-training seeds (overrides --dataset preset)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_frac", type=float, default=None,
                   help="stratified fraction of each split (overrides --dataset preset)")
    p.add_argument("--no_hybrids", action="store_true",
                   help="skip deriving hybrids in a full-grid run")
    p.add_argument("--hybrids_only", action="store_true",
                   help="ONLY train hybrids from existing feature caches")
    p.add_argument("--aggregate", action="store_true",
                   help="ONLY combine existing JSONs into tables/report")
    p.add_argument("--class_names", nargs="+", default=None,
                   help="Override class names (overrides --dataset preset). "
                        "Must match the directory names in the dataset.")
    p.add_argument("--layout", choices=["split_first", "class_first"],
                   default=None,
                   help="Dataset layout (overrides --dataset preset): "
                        "split_first (carla): data_root/{train,val,test}/class/. "
                        "class_first (daad): data_root/class/{train,val,test}/.")
    p.add_argument("--log_level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Console logging verbosity.")
    args = p.parse_args()

    # ---- input validation (fail fast with a clear message) ------------------
    if args.data_frac is not None and not 0.0 < args.data_frac <= 1.0:
        p.error("--data_frac must be in the interval (0, 1].")
    for name in ("num_frames", "batch_size", "energy_clips", "timing_reps",
                 "chunk_clips", "power_hz", "head_epochs", "head_batch_size",
                 "head_patience", "head_width", "head_depth", "n_seeds"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            p.error(f"--{name} must be a positive integer (got {value}).")
    if not 0.0 <= args.label_smoothing < 1.0:
        p.error("--label_smoothing must be in the interval [0, 1).")

    # Apply dataset presets. Defaults follow the paper's training protocol
    # (§III-A/§III-C): T=3 early-window frames for BOTH corpora, full splits,
    # batch 256 (CARLA) / 32 (DAAD), and a single seed-42 deterministic run.
    if args.dataset == "carla":
        if args.data_root is None:
            # No built-in default: set CARLA_DATA_ROOT (or pass --data_root).
            args.data_root = os.environ.get("CARLA_DATA_ROOT")
        if args.num_frames is None:
            args.num_frames = 3            # paper §III-A: T=3 (0.0/0.5/1.0 s)
        if args.data_frac is None:
            args.data_frac = 1.0           # paper: full 76,436/16,381/16,388 split
        if args.layout is None:
            args.layout = "split_first"
        if args.class_names is None:
            args.class_names = CARLA_CLASS_NAMES
        if args.n_seeds is None:
            args.n_seeds = 1               # paper §III-C: "all runs use seed 42"
        if args.class_weighted is None:
            # paper §III-A: "the downstream heads employ inverse-frequency
            # class weighting" (stated for the benchmark generally).
            args.class_weighted = True
        # paper §III-C: batch size 256 for CARLA (argparse default already 256)
    elif args.dataset == "daad":
        if args.data_root is None:
            # No built-in default: set DAAD_DATA_ROOT (or pass --data_root).
            args.data_root = os.environ.get("DAAD_DATA_ROOT")
        if args.num_frames is None:
            args.num_frames = 3            # paper §III-A: T=3, same rule as CARLA
        if args.data_frac is None:
            args.data_frac = 1.0
        if args.layout is None:
            args.layout = "class_first"
        if args.class_names is None:
            args.class_names = DAAD_CLASS_NAMES
        if args.n_seeds is None:
            args.n_seeds = 1               # paper §III-C: "all runs use seed 42"
        if args.class_weighted is None:
            args.class_weighted = True
        if args.head_batch_size == 256:    # paper §III-C: batch size 32 for DAAD
            args.head_batch_size = 32

    # Ensure defaults are set for any remaining None values
    if args.num_frames is None:
        args.num_frames = 3
    if args.data_frac is None:
        args.data_frac = 1.0
    if args.layout is None:
        args.layout = "split_first"
    if args.n_seeds is None:
        args.n_seeds = 1
    if args.class_weighted is None:
        args.class_weighted = False

    return args


def _head_cfg(args: argparse.Namespace) -> dict:
    """Pack the shared probe-head hyper-parameters into a single dict.

    The returned configuration is applied identically to every single and
    hybrid system, so that downstream accuracy differences reflect only the
    frozen representation and never the classifier.

    Args:
        args: Parsed command-line arguments.

    Returns:
        A dict of head/optimiser hyper-parameters consumed by
        :func:`build_head` and :func:`train_head`.
    """
    return dict(head=args.head, width=args.head_width, depth=args.head_depth,
                dropout=args.head_dropout, lr=args.head_lr,
                weight_decay=args.head_wd, batch_size=args.head_batch_size,
                patience=args.head_patience,
                label_smoothing=args.label_smoothing,
                class_weighted=args.class_weighted)


def _load_all_splits(
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Load the train/val/test clip lists for the configured dataset.

    Dispatches on ``args.layout`` between the two on-disk conventions
    (``split_first`` for CARLA, ``class_first`` for DAAD) and optionally
    applies stratified subsampling when ``args.data_frac < 1.0``.

    Args:
        args: Parsed command-line arguments.

    Returns:
        A ``(train, val, test)`` tuple of sample-record lists.
    """
    class_names = args.class_names if args.class_names else CLASS_NAMES
    if getattr(args, "layout", "split_first") == "class_first":
        tr, va, te = _load_splits_class_first(
            args.data_root, args.num_frames, class_names)
    else:
        tr = gather_recordings(_resolve_split_dir(args.data_root, "train"),
                               args.num_frames, class_names)
        va = gather_recordings(_resolve_split_dir(args.data_root, "val"),
                               args.num_frames, class_names)
        te = gather_recordings(_resolve_split_dir(args.data_root, "test"),
                               args.num_frames, class_names)
    logger.info("[data] train=%d val=%d test=%d", len(tr), len(va), len(te))
    if args.data_frac < 1.0:
        tr = stratified_subsample(tr, args.data_frac, args.seed)
        va = stratified_subsample(va, args.data_frac, args.seed + 1)
        te = stratified_subsample(te, args.data_frac, args.seed + 2)
        logger.info("[data:frac=%s] train=%d val=%d test=%d",
                    args.data_frac, len(tr), len(va), len(te))
    return tr, va, te


def _print_startup_banner(args: argparse.Namespace) -> None:
    """Print a concise startup summary of env vars, resolved config, and args."""
    sep = "=" * 70
    has_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    # Never echo any of the token value — these logs land in shared SLURM .o files.
    token_disp = ("SET" if has_token
                  else "NOT SET — gated models (DINOv3, Qwen3-VL) will fail")
    lines = [
        sep,
        "  BENCHMARK STARTUP",
        sep,
        "",
        "── Environment ──────────────────────────────────────────────────────",
        f"  Python               : {platform.python_version()}",
        f"  PyTorch              : {torch.__version__}",
        f"  CUDA available       : {torch.cuda.is_available()}"
        + (f"  →  {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""),
        f"  CUDA_VISIBLE_DEVICES : {os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)')}",
        f"  HF_TOKEN             : {token_disp}",
        f"  DAAD_DATA_ROOT       : {os.environ.get('DAAD_DATA_ROOT', '(not set)')}",
        f"  CARLA_DATA_ROOT      : {os.environ.get('CARLA_DATA_ROOT', '(not set)')}",
        f"  SLURM_JOB_ID         : {os.environ.get('SLURM_JOB_ID', '(not set)')}",
        f"  SLURM_NODELIST       : {os.environ.get('SLURM_NODELIST', '(not set)')}",
        "",
        "── Resolved dataset config ──────────────────────────────────────────",
        f"  dataset              : {args.dataset}",
        f"  data_root            : {args.data_root}",
        f"  layout               : {args.layout}",
        f"  class_names          : {args.class_names}",
        f"  num_frames           : {args.num_frames}",
        f"  data_frac            : {args.data_frac}",
        "",
        "── Run config ───────────────────────────────────────────────────────",
        f"  backbone             : {args.backbone or '(all)'}",
        f"  precisions           : {args.precisions}",
        f"  out_dir              : {args.out_dir}",
        f"  batch_size           : {args.batch_size}",
        f"  energy_clips         : {args.energy_clips}",
        f"  timing_reps          : {args.timing_reps}",
        f"  power_hz             : {args.power_hz}",
        f"  reuse_cache          : {args.reuse_cache}",
        "",
        "── Head / training ──────────────────────────────────────────────────",
        f"  retrain_head         : {args.retrain_head}",
        f"  head                 : {args.head}",
        f"  head_epochs          : {args.head_epochs}  (patience={args.head_patience})",
        f"  head_batch_size      : {args.head_batch_size}",
        f"  head_lr / wd         : {args.head_lr} / {args.head_wd}",
        f"  label_smoothing      : {args.label_smoothing}",
        f"  class_weighted       : {args.class_weighted}",
        f"  n_seeds              : {args.n_seeds}",
        f"  seed                 : {args.seed}",
        "",
        "── Mode flags ───────────────────────────────────────────────────────",
        f"  hybrids_only         : {args.hybrids_only}",
        f"  no_hybrids           : {args.no_hybrids}",
        f"  aggregate            : {args.aggregate}",
        "",
        sep,
    ]
    for line in lines:
        logger.info(line)


def main() -> None:
    """Entry point: parse arguments, then dispatch to the requested stage.

    Supports four mutually compatible run modes selected by CLI flags:
    aggregate-only, hybrids-only, single-backbone, and the full grid.
    """
    args = parse_args()
    configure_logging(getattr(logging, args.log_level))
    args.head_cfg = _head_cfg(args)

    _print_startup_banner(args)

    if args.aggregate:
        aggregate(args)
        return

    enforce_strict_fp32()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = args.class_names if args.class_names else CLASS_NAMES

    if args.hybrids_only:
        run_hybrids(args, device, class_names=class_names)
        aggregate(args)
        return

    if not args.data_root:
        raise SystemExit("need --data_root (or --aggregate / --hybrids_only)")

    if device.type != "cuda":
        logger.warning("[warn] no CUDA — energy numbers will be meaningless.")

    samples = _load_all_splits(args)

    monitor = (GpuMonitor(cuda_index=device.index or 0, hz=args.power_hz)
               if device.type == "cuda" else None)
    idle_w = monitor.measure_idle(5.0) if monitor else 0.0
    logger.info(f"[power] idle = {idle_w:.1f} W")

    env_info = collect_env(device, monitor)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "env.json"), "w") as f:
        json.dump(env_info, f, indent=2)
    logger.info(f"[env] {env_info.get('gpu_name', 'cpu')} | "
                f"driver {env_info.get('driver_version')} | "
                f"power limit {env_info.get('power_limit_w')} W | "
                f"energy counter: {env_info.get('nvml_energy_counter')}")

    # --- Single backbone mode (e.g. parallel SLURM array jobs) ---
    if args.backbone:
        run_backbone(args, monitor, idle_w, samples, device, env_info,
                     class_names=class_names)
        return

    # --- Full grid: every single backbone, then hybrids, then tables ---
    for name in BACKBONES:
        args.backbone = name
        try:
            run_backbone(args, monitor, idle_w, samples, device, env_info,
                         class_names=class_names)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[fail] backbone {name}: {type(e).__name__}: {e}")
    args.backbone = None

    if args.retrain_head and not args.no_hybrids:
        run_hybrids(args, device, class_names=class_names)
    elif not args.retrain_head:
        logger.info("[hybrid] --retrain_head off → no caches → hybrids skipped.")

    aggregate(args)


if __name__ == "__main__":
    main()
