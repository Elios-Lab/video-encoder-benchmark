"""main.py — Jetson Orin Nano hardware-axis measurements for the JETCAS paper.

Fills two tables in the LaTeX:
  * tab:quant  — Test F1-macro at FP32 / FP16 / INT8 + retention ratio
  * tab:energy — Energy-per-clip (mJ) and throughput (img/s) at FP32 / INT8

What it measures, per backbone in {dinov2, dinov3, clip, siglip2, qwen3vl}:
  1. Feature-extraction THROUGHPUT (images/s, batch 32) — matches paper protocol.
  2. ENERGY-per-clip (mJ, T=3 frames) — real board power via NVML / jtop / sysfs,
     integrated over a fixed extraction loop. No estimation.
  3. ACCURACY RETENTION — re-extract features at each precision, train the SAME
     temporal head (paper spec), report Test F1-macro.

Precisions (compute-dtype policy, identical across backbones):
  * FP32  : fp32 weights + activations, TF32 explicitly DISABLED (pure IEEE).
  * FP16  : fp16 weights + activations.
  * INT8  : int8 WEIGHT-ONLY + fp16 activations. Orin (sm_87) has no native
            int8wo matmul kernel, so weights dequantize to the activation dtype
            at matmul — this row measures the memory win of weight-only quant,
            NOT int8 compute. (torchao preferred, bitsandbytes fallback.)
  * INT4  : int4 weight-only (torchao tinygemm) + bf16 activations.

Fairness protocol (applies to every backbone equally):
  * ALL preprocessing (decode, resize, normalize, HF image_processor) runs
    OUTSIDE the timed/powered window; inputs are pre-cast to the compute dtype.
    The window contains only H2D copy + forward + feature D2H.
  * Warmup at the same batch shapes for --warmup_s before any timing.
  * --repeats fixed-duration windows of --min_window_s each; mean +/- std
    reported. Long windows give the slow (~1 Hz) INA3221/jtop power stream
    enough independent readings.
  * Energy_J = mean_power_W * wall_time_s per window;
    E_per_clip_mJ = Energy_J / clips_processed * 1000. Idle power (measured for
    --idle_s after a --cooldown_s rest) is subtracted for the "active" figure;
    both are reported.
  * Board temperature is recorded before/after each window; sampler mode,
    library versions, and TF32 flags are recorded in the output JSON.

Usage (single backbone, all precisions):
    python main.py --backbone dinov3 --data_root /path/to/data \
        --out_dir ./hw_out --precisions fp32 fp16 int8

Run all five then aggregate:
    for b in dinov2 dinov3 clip siglip2 qwen3vl; do
        python main.py --backbone $b --data_root /path --out_dir ./hw_out
    done
    python main.py --aggregate --out_dir ./hw_out   # writes latex_tables.txt
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import gc
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from typing import Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ---- .env loader (so secrets stay out of source/SLURM scripts) ---------------
# Checked beside this script first, then the repository root (one level up), so a
# single shared .env works for every sub-benchmark.
_here = os.path.dirname(os.path.abspath(__file__))
for _env_file in (os.path.join(_here, ".env"), os.path.join(_here, "..", ".env")):
    if os.path.isfile(_env_file):
        with open(_env_file) as _ef:
            for _line in _ef:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    os.environ.setdefault(_k.strip(), _v.strip())

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
from sklearn.metrics import (f1_score, accuracy_score, precision_score,
                             recall_score)


# ==============================================================================
# CONFIG — must match the benchmark
# ==============================================================================

CLASS_NAMES = ["BF", "CINF", "COUTF", "FLF_B1", "FLF_B2",
               "FLF_B3", "FLF_B4", "FRF", "LCF"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# HF ids for the five backbones. Edit if you used different checkpoints.
BACKBONES = {
    "dinov2":  dict(hf_id="facebook/dinov2-base",
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                    size=224, crop=True,  family="vit",  feat_dim=768),
    "dinov3":  dict(hf_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                    size=224, crop=True,  family="vit",  feat_dim=768),
    "clip":    dict(hf_id="openai/clip-vit-base-patch16",
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                    size=224, crop=False, family="clip", feat_dim=768),
    "siglip2": dict(hf_id="google/siglip2-base-patch16-224",
                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                    size=224, crop=False, family="siglip", feat_dim=768),
    "qwen3vl": dict(hf_id="Qwen/Qwen3-VL-2B-Instruct",
                    mean=None, std=None, size=None, crop=None,
                    family="qwen", feat_dim=2048),
}

# INT8 path preference per family: which to try FIRST.
INT8_PREF = {"vit": "torchao", "clip": "torchao", "siglip": "torchao",
             "qwen": "bnb"}


# ==============================================================================
# REPRODUCIBILITY
# ==============================================================================

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def _uniform_sample(items: list[str], k: int) -> list[str]:
    if k <= 0 or not items:
        raise ValueError("need k>=1 and non-empty items")
    if len(items) >= k:
        idx = torch.linspace(0, len(items) - 1, steps=k).round().long().tolist()
        return [items[i] for i in idx]
    reps = (k + len(items) - 1) // len(items)
    return (items * reps)[:k]


def _resolve_split_dir(data_root: str, split: str) -> str:
    for s in (split, split.lower(), split.upper(), split.capitalize()):
        p = os.path.join(data_root, s)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(f"split '{split}' not found under {data_root}")


def gather_recordings(split_dir: str, num_frames: int) -> list[dict]:
    name_to_idx = {n: i for i, n in enumerate(CLASS_NAMES)}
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
                    samples.append(dict(frames=_uniform_sample(imgs, num_frames),
                                        label=label, path=child))
            elif os.path.isfile(child) and _is_image(child):
                samples.append(dict(frames=_uniform_sample([child], num_frames),
                                    label=label, path=child))
    if not samples:
        raise FileNotFoundError(f"no samples under {split_dir}")
    return samples


# ==============================================================================
# TRANSFORMS / BACKBONE LOADING
# ==============================================================================

def build_transform(cfg: dict):
    from torchvision import transforms as T
    steps = [T.Resize(cfg["size"], interpolation=T.InterpolationMode.BICUBIC)]
    steps.append(T.CenterCrop(cfg["size"]) if cfg["crop"]
                 else T.Resize((cfg["size"], cfg["size"]),
                               interpolation=T.InterpolationMode.BICUBIC))
    steps += [T.ToTensor(), T.Normalize(mean=cfg["mean"], std=cfg["std"])]
    return T.Compose(steps)


def load_backbone(name: str, precision: str, device: torch.device,
                  qwen_max_pixels: int = 0):
    """Returns (callable extract_fn, transform_or_processor, int8_method_str).

    extract_fn(batch_pixel_or_pil) -> Tensor [B, feat_dim] on CPU float32.
    """
    cfg = BACKBONES[name]
    int8_method = ""

    # ---- Qwen3-VL vision tower -----------------------------------------------
    if cfg["family"] == "qwen":
        from transformers import Qwen3VLProcessor
        processor = Qwen3VLProcessor.from_pretrained(cfg["hf_id"],
                                                     trust_remote_code=True)
        ip = processor.image_processor
        if qwen_max_pixels:
            # Optional: cap Qwen's native dynamic-resolution processing to a
            # fixed pixel budget so its per-image compute is comparable to the
            # fixed-224px ViTs. Off by default; either way the actual mean
            # pixels/image is recorded in the result row so the resolution
            # asymmetry is always disclosed.
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = qwen_max_pixels
            if isinstance(getattr(ip, "size", None), dict) and \
               "longest_edge" in ip.size:
                ip.size["longest_edge"] = qwen_max_pixels
            print(f"  [qwen] image processor capped at {qwen_max_pixels} px/img")
        # `vision` is Qwen3-VL's standalone vision tower already on `device`
        # (the language model is dropped — see _load_qwen_tower).
        vision, int8_method = _load_qwen_tower(cfg["hf_id"], precision, device)

        def extract(inp) -> torch.Tensor:
            # Accepts EITHER a dict already produced by the image processor
            # (benchmark path — preprocessing must run OUTSIDE the timed
            # window, exactly like the ViTs' torchvision transform) OR a list
            # of PIL images (accuracy-retention path, untimed).
            if isinstance(inp, dict):
                enc = {k: v.to(device) for k, v in inp.items()}
            else:
                enc = ip(images=inp, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
            # Match the tower's compute dtype: bf16 for int4 (tinygemm),
            # fp16 for fp16 and int8wo (which dequantizes to fp16 at matmul).
            if "pixel_values" in enc:
                tgt = torch.bfloat16 if precision == "int4" else torch.float16
                if enc["pixel_values"].dtype != tgt:
                    enc["pixel_values"] = enc["pixel_values"].to(tgt)
            with torch.no_grad():
                # penultimate hidden state, mean-pooled (matches paper)
                out = vision(enc["pixel_values"],
                             grid_thw=enc.get("image_grid_thw"))
                feats = out if isinstance(out, torch.Tensor) else out[0]
                if feats.dim() == 3:
                    feats = feats.mean(dim=1)
            return feats.float().cpu()

        return extract, processor, int8_method

    # ---- ViT-style encoders (DINOv2/v3, CLIP, SigLIP2) -----------------------
    from transformers import AutoModel
    hf_token = (os.environ.get("HF_TOKEN")
                or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None)

    # Compute-dtype policy (must be IDENTICAL across backbones for fairness):
    #   fp16 -> fp16 weights + activations.
    #   int8 -> int8 WEIGHTS, fp16 ACTIVATIONS. Orin (sm_87) has no native
    #           int8wo matmul kernel, so weights dequantize to the activation
    #           dtype at matmul. Quantizing an fp32 model would silently
    #           benchmark int8-weights + fp32-activations — a config nobody
    #           deploys, ~2x slower, and inconsistent with the Qwen tower
    #           (which is fp16). Load fp16, then quantize.
    kw = {}
    if precision in ("fp16", "int8"):
        kw["torch_dtype"] = torch.float16

    model = AutoModel.from_pretrained(cfg["hf_id"], trust_remote_code=True,
                                      token=hf_token, **kw)
    model.eval().to(device)

    if precision == "int8":
        model, int8_method = _quantize_int8(model, cfg["family"], device)
    elif precision == "int4":
        model, int8_method = _quantize_int4(model, device)

    transform = build_transform(cfg)

    def extract(pixel_batch: torch.Tensor) -> torch.Tensor:
        x = pixel_batch.to(device)
        # int8 is weight-only with fp16 activations (see dtype policy above).
        if precision in ("fp16", "int8") and x.dtype != torch.float16:
            x = x.half()
        elif precision == "int4" and x.dtype != torch.bfloat16:
            # int4 tinygemm computes in bf16, so the model is bf16 too — match it.
            x = x.to(torch.bfloat16)
        with torch.no_grad():
            if cfg["family"] in ("clip", "siglip") and \
               hasattr(model, "get_image_features"):
                out = model.get_image_features(pixel_values=x)
            else:
                out = model(pixel_values=x)
            # Unwrap model output objects — some transformers versions return
            # BaseModelOutputWithPooling even from get_image_features.
            if isinstance(out, torch.Tensor):
                feats = out
            elif getattr(out, "pooler_output", None) is not None:
                feats = out.pooler_output
            elif getattr(out, "last_hidden_state", None) is not None:
                feats = out.last_hidden_state[:, 0]
            else:
                feats = out[1]  # pooler_output by position in ModelOutput tuple
        return feats.float().cpu()

    return extract, transform, int8_method


def _quantize_int8(model, family: str, device: torch.device):
    """Try INT8 paths in family-preferred order; return (model, method_used)."""
    order = ([INT8_PREF[family], "bnb" if INT8_PREF[family] == "torchao"
              else "torchao"])
    last_err = None
    for method in order:
        try:
            if method == "torchao":
                from torchao.quantization import quantize_
                try:
                    # torchao >= 0.16: factory fn replaced by config class
                    from torchao.quantization import Int8WeightOnlyConfig
                    cfg_obj = Int8WeightOnlyConfig()
                except ImportError:
                    from torchao.quantization import int8_weight_only
                    cfg_obj = int8_weight_only()
                # Quantize on CPU, THEN move only the int8 weights to the GPU.
                # Quantizing while the fp32 model is on the GPU peaks at fp32+int8
                # at once; on Jetson's 8GB unified memory the largest ViT
                # (siglip2 ~1.5GB) trips NvMap OOM -> the NVML assert in
                # CUDACachingAllocator. CPU-side quantize keeps the GPU footprint
                # at just the int8 model (~1/4 the fp32 size).
                model = model.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                quantize_(model, cfg_obj)
                m = model.to(device)
                return m, "torchao-int8wo"
            else:  # bitsandbytes — replace Linear with Linear8bitLt
                import bitsandbytes as bnb
                m = _swap_linear_to_bnb8(model, bnb).to(device)
                return m, "bnb-int8"
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"  [int8] {method} failed: {type(e).__name__}: {e}")
            continue
    raise RuntimeError(f"all INT8 paths failed; last error: {last_err}")


def _quantize_int4(model, device: torch.device):
    """INT4 weight-only via torchao (tinygemm) — the real sub-fp16 win on Jetson.

    Unlike int8-weight-only, which on Orin (sm_87) has no native int8 matmul
    kernel and so dequantizes back to fp16 at every forward (peak memory ENDS UP
    >= fp16 — the exact reason qwen3vl@int8 OOMs), int4 uses the
    `tensor_core_tiled` tinygemm kernel that IS supported on sm_80+. It packs two
    4-bit weights per byte (~4x smaller than fp32, ~2x smaller than int8) and
    computes in bf16, so peak memory actually drops below fp16.

    Quantize on CPU first, then move only the packed int4 weights to the GPU —
    same peak-memory discipline as the int8 path so the fp32/bf16 staging copy
    never lands on the 8GB unified memory.
    """
    from torchao.quantization import quantize_
    try:  # torchao >= 0.16: factory fn replaced by config class
        from torchao.quantization import Int4WeightOnlyConfig
        cfg_obj = Int4WeightOnlyConfig(group_size=128)
    except ImportError:
        from torchao.quantization import int4_weight_only
        cfg_obj = int4_weight_only(group_size=128)
    model = model.to("cpu").to(torch.bfloat16)  # tinygemm requires bf16
    if device.type == "cuda":
        torch.cuda.empty_cache()
    quantize_(model, cfg_obj)
    return model.to(device), "torchao-int4wo"


def _swap_linear_to_bnb8(model, bnb):
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            new = bnb.nn.Linear8bitLt(child.in_features, child.out_features,
                                      bias=child.bias is not None,
                                      has_fp16_weights=False)
            new.weight = bnb.nn.Int8Params(child.weight.data.clone(),
                                           requires_grad=False)
            if child.bias is not None:
                new.bias = nn.Parameter(child.bias.data.clone())
            setattr(model, name, new)
        else:
            _swap_linear_to_bnb8(child, bnb)
    return model


def _load_qwen_tower(hf_id: str, precision: str, device: torch.device):
    """Load ONLY Qwen3-VL's vision tower — the language model is never used.

    Loading the full Qwen3VLForConditionalGeneration is what made qwen3vl
    unrunnable on the 8GB Jetson: fp32 (~8GB) and fp16 (~4GB + activations + CUDA
    context) both OOM, and bitsandbytes int8 crashes because its prebuilt CUDA
    kernels don't support Jetson's sm_87 ("named symbol not found at ops.cu").
    Since feature extraction only touches the vision tower, we load the
    checkpoint to CPU, lift out the tower, move just that to the GPU (~0.5GB in
    fp16), and drop the LLM. INT8 quantizes the fp16 tower with torchao on CPU
    before moving to GPU, so GPU only ever sees the smaller INT8 weights.

    The extracted tower is cached to disk (qwen3vl_vision_tower.pt) so that the
    4GB full-model checkpoint is only streamed once — subsequent precision runs
    load the ~0.5GB tower file directly.
    """
    import gc
    from transformers import Qwen3VLForConditionalGeneration
    int8_method = ""

    # Cache path sits next to this script
    cache_dir = os.path.dirname(os.path.abspath(__file__))
    tower_cache = os.path.join(cache_dir, "qwen3vl_vision_tower.pt")

    if os.path.isfile(tower_cache):
        print(f"  [qwen] loading vision tower from cache: {tower_cache}")
        vision = torch.load(tower_cache, map_location="cpu", weights_only=False)
    else:
        print("  [qwen] extracting vision tower from full checkpoint (one-time)…")
        full = Qwen3VLForConditionalGeneration.from_pretrained(
            hf_id, trust_remote_code=True, dtype=torch.float16,
            low_cpu_mem_usage=True)
        vision = full.model.visual if hasattr(full.model, "visual") else full.visual
        vision = vision.eval().cpu()
        # Save tower before freeing the full model
        torch.save(vision, tower_cache)
        print(f"  [qwen] vision tower cached to {tower_cache}")
        del full
        gc.collect()

    vision = vision.eval()

    if precision == "int8":
        # Quantize on CPU first — GPU only receives the smaller INT8 weights
        print("  [qwen] quantizing vision tower to INT8 on CPU…")
        from torchao.quantization import quantize_
        try:
            from torchao.quantization import Int8WeightOnlyConfig
            cfg_obj = Int8WeightOnlyConfig()
        except ImportError:
            from torchao.quantization import int8_weight_only
            cfg_obj = int8_weight_only()
        quantize_(vision, cfg_obj)
        int8_method = "torchao-int8wo"

    elif precision == "int4":
        # Real sub-fp16 path on Jetson — see _quantize_int4 for why int4 (not
        # int8) is what actually lowers peak memory on Orin.
        print("  [qwen] quantizing vision tower to INT4 (bf16) on CPU…")
        from torchao.quantization import quantize_
        try:
            from torchao.quantization import Int4WeightOnlyConfig
            cfg_obj = Int4WeightOnlyConfig(group_size=128)
        except ImportError:
            from torchao.quantization import int4_weight_only
            cfg_obj = int4_weight_only(group_size=128)
        vision = vision.to(torch.bfloat16)  # tinygemm requires bf16
        quantize_(vision, cfg_obj)
        int8_method = "torchao-int4wo"

    if device.type == "cuda":
        torch.cuda.empty_cache()

    vision = vision.to(device)
    return vision, int8_method


# ==============================================================================
# UNIFIED POWER SAMPLER (Tegra/Jetson + NVML)
# ==============================================================================

class SysfsPowerMonitor:
    """Direct reading of INA3221 power/current/voltage files from sysfs."""
    def __init__(self):
        self.node_path = None
        self.volt_path = None
        self.curr_path = None
        
        # Search for the total module input power node
        # It's usually the first channel (in1) of the main ina3221 monitor
        for hwmon_dir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            try:
                with open(os.path.join(hwmon_dir, "name"), "r") as f:
                    name = f.read().strip()
                if "ina3221" in name or "ina3221x" in name:
                    for i in range(1, 4):
                        label_file = os.path.join(hwmon_dir, f"in{i}_label")
                        label = ""
                        if os.path.exists(label_file):
                            with open(label_file, "r") as lf:
                                label = lf.read().strip().upper()
                        # If label matches main rails or is empty (assumed channel 1 by convention)
                        if label in ["VDD_IN", "POM_5V_IN", "MAIN", "TOTAL"] or (i == 1 and not label):
                            p_file = os.path.join(hwmon_dir, f"power{i}_input")
                            v_file = os.path.join(hwmon_dir, f"in{i}_input")
                            c_file = os.path.join(hwmon_dir, f"curr{i}_input")
                            
                            if os.path.exists(p_file):
                                self.node_path = p_file
                                return
                            elif os.path.exists(v_file) and os.path.exists(c_file):
                                self.volt_path = v_file
                                self.curr_path = c_file
                                return
            except Exception:
                continue

    def read_power_w(self) -> float:
        if self.node_path:
            try:
                with open(self.node_path, "r") as f:
                    uw = float(f.read().strip())
                    return uw / 1000000.0
            except Exception:
                pass
        elif self.volt_path and self.curr_path:
            try:
                with open(self.volt_path, "r") as vf, open(self.curr_path, "r") as cf:
                    v_mv = float(vf.read().strip())
                    c_ma = float(cf.read().strip())
                    return (v_mv * c_ma) / 1000000.0
            except Exception:
                pass
        return 0.0


def read_max_temp_c() -> Optional[float]:
    """Max temperature across all hwmon sensors (deg C), or None if unreadable.
    Recorded before/after each timed window so thermal state is disclosed."""
    vals = []
    for p in glob.glob("/sys/class/hwmon/hwmon*/temp*_input"):
        try:
            with open(p) as f:
                vals.append(float(f.read().strip()) / 1000.0)
        except Exception:  # noqa: BLE001
            continue
    return round(max(vals), 1) if vals else None


class PowerSampler:
    """Background thread polling board or GPU power (W) at ~hz.
    Supports:
      1. jtop (jetson-stats API) - preferred on Jetson
      2. sysfs hwmon (direct INA3221 read) - fallback on Jetson/Tegra
      3. NVML (pynvml) - default on Discrete NVIDIA GPUs (H100, etc.)
    """

    def __init__(self, device_index: int = 0, hz: int = 100):
        self.device_index = device_index
        self.interval = 1.0 / hz
        self._samples: list[float] = []
        self._run = False
        self._thread: Optional[threading.Thread] = None
        self._jetson = None  # persistent jtop connection (see _loop)
        self.mode = "none"
        
        # 1. Try to detect Tegra/Jetson platform
        is_tegra = False
        if os.path.exists("/sys/firmware/devicetree/base/model"):
            try:
                with open("/sys/firmware/devicetree/base/model", "r") as f:
                    model_name = f.read().lower()
                if "tegra" in model_name or "jetson" in model_name:
                    is_tegra = True
            except Exception:
                pass
        
        if not is_tegra:
            import platform
            if platform.machine() == "aarch64":
                is_tegra = True

        # Try to initialize jtop if Tegra
        self.jtop_api = None
        if is_tegra:
            try:
                from jtop import jtop
                self.jtop_api = jtop
                self.mode = "jtop"
                print("[power] Tegra platform detected. Using jtop API.")
            except ImportError:
                # Fall back to sysfs hwmon
                self.sysfs_monitor = SysfsPowerMonitor()
                if self.sysfs_monitor.node_path or (self.sysfs_monitor.volt_path and self.sysfs_monitor.curr_path):
                    self.mode = "sysfs"
                    p_path = self.sysfs_monitor.node_path or self.sysfs_monitor.volt_path
                    print(f"[power] Tegra platform detected. Using direct sysfs path: {p_path}")
                else:
                    print("[warn] Tegra platform detected but neither jtop nor INA3221 hwmon files could be found/read.")

        # 2. Try NVML if not Tegra (or if Tegra detection fell back to nothing)
        if self.mode == "none":
            try:
                import pynvml
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
                self.pynvml = pynvml
                self.mode = "nvml"
                print(f"[power] Discrete GPU detected. Using NVML (device {device_index}).")
            except Exception as e:
                print(f"[warn] NVML/Jetson stats initialization failed: {e}. Power sampling will be disabled.")

    def _loop(self):
        if self.mode == "jtop" and self.jtop_api:
            try:
                # Connect ONCE and keep the connection across windows. The old
                # per-window `with jtop()` reconnect lost the first ~1s of each
                # window to 0.0 readings while the stream came up — on short
                # windows that biased the mean toward late (steady-state) power.
                if self._jetson is None:
                    self._jetson = self.jtop_api()
                    self._jetson.start()
                while self._run:
                    if self._jetson.ok():
                        p_w = self._get_jtop_power(self._jetson.power)
                        self._samples.append(p_w)
                    time.sleep(self.interval)
            except Exception as e:
                print(f"[power] jtop polling loop error: {e}")
                self._jetson = None
        elif self.mode == "sysfs" and hasattr(self, "sysfs_monitor"):
            while self._run:
                p_w = self.sysfs_monitor.read_power_w()
                self._samples.append(p_w)
                time.sleep(self.interval)
        elif self.mode == "nvml" and hasattr(self, "pynvml"):
            while self._run:
                try:
                    mw = self.pynvml.nvmlDeviceGetPowerUsage(self.handle)
                    self._samples.append(mw / 1000.0)
                except Exception:
                    pass
                time.sleep(self.interval)

    def _get_jtop_power(self, power_dict) -> float:
        if not power_dict:
            return 0.0
        # Check for 'tot' -> 'power'
        if 'tot' in power_dict and 'power' in power_dict['tot']:
            p_val = power_dict['tot']['power']
            return p_val / 1000.0 if p_val is not None else 0.0
        # Check rails
        if 'rail' in power_dict:
            rails = power_dict['rail']
            for k in ['VDD_IN', 'POM_5V_IN', 'Main']:
                if k in rails and 'power' in rails[k]:
                    p_val = rails[k]['power']
                    return p_val / 1000.0 if p_val is not None else 0.0
            # Fallback sum
            total_mw = 0.0
            for rname, rdata in rails.items():
                if 'power' in rdata and isinstance(rdata['power'], (int, float)):
                    total_mw += rdata['power']
            return total_mw / 1000.0
        return 0.0

    def start(self):
        if self.mode == "none":
            return
        self._samples = []
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[float]:
        self._run = False
        if self._thread:
            self._thread.join(timeout=2.0)
        return list(self._samples)

    def measure_idle(self, seconds: float = 3.0) -> float:
        if self.mode == "none":
            return 0.0
        # On a cold container the sampler thread needs a moment to connect to
        # jtop / the INA3221 stream; until then it yields 0.0 readings that drag
        # the mean to ~0 and zero out the active-energy baseline subtraction.
        # Add a warm-up, average ONLY non-zero samples, and retry if we got none.
        for attempt in range(3):
            self.start()
            time.sleep(seconds + 1.0)  # +1s warm-up for the sampler to connect
            s = self.stop()
            nz = [x for x in s if x > 0.0]
            if nz:
                return float(np.mean(nz))
            print(f"[power] idle read empty (attempt {attempt + 1}/3); retrying...")
            time.sleep(1.0)
        print("[warn] idle power read 0 W after retries; active-energy figures "
              "will not subtract a baseline.")
        return 0.0


# ==============================================================================
# THROUGHPUT + ENERGY MEASUREMENT
# ==============================================================================

def make_pixel_clips(samples: list[dict], transform, num_frames: int,
                     n_clips: int, device) -> list:
    """Pre-load n_clips worth of pixel tensors (CPU) to remove I/O from timing.
    Returns a list of [num_frames, 3, H, W] tensors."""
    clips = []
    for s in samples[:n_clips]:
        try:
            frames = [transform(Image.open(fp).convert("RGB"))
                      for fp in s["frames"]]
            if len(frames) == num_frames:
                clips.append(torch.stack(frames, 0))
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {s['path']}: {e}")
    if not clips:
        raise RuntimeError("no clips loaded for timing")
    return clips


def measure_throughput_energy(name: str, extract, transform_or_proc,
                              samples: list[dict], precision: str,
                              num_frames: int, batch_size: int,
                              n_clips: int, device, sampler: PowerSampler,
                              idle_w: float, repeats: int = 3,
                              min_window_s: float = 30.0,
                              warmup_s: float = 10.0,
                              seed: int = 42) -> dict:
    cfg = BACKBONES[name]
    is_qwen = cfg["family"] == "qwen"

    # Draw the timed subset from the WHOLE split with a fixed seed. `samples`
    # arrives sorted by class, so `[:n_clips]` would time only the first
    # class(es) — for Qwen's native dynamic resolution the per-class image
    # sizes would then bias compute. Same seed => same subset for every
    # backbone and precision.
    samples = list(samples)
    random.Random(seed).shuffle(samples)

    # ---- Pre-load AND pre-process ALL inputs outside the timed region -------
    # Fairness-critical: the ViTs' torchvision transform always ran before
    # timing, but Qwen's HF image_processor used to run INSIDE extract(),
    # charging Qwen for CPU preprocessing the others excluded. Both are now
    # fully preprocessed (and pre-cast to the compute dtype) up front, so the
    # timed window contains only H2D copy + forward + feature D2H for every
    # backbone.
    qwen_px_per_img = None
    if is_qwen:
        clips, px_counts, used_bytes = [], [], 0
        for s in samples[:n_clips]:
            try:
                imgs = [Image.open(fp).convert("RGB") for fp in s["frames"]]
                if len(imgs) != num_frames:
                    continue
                enc = dict(transform_or_proc.image_processor(
                    images=imgs, return_tensors="pt"))
                if "pixel_values" in enc:
                    tgt = (torch.bfloat16 if precision == "int4"
                           else torch.float16)
                    enc["pixel_values"] = enc["pixel_values"].to(tgt)
                # Native dynamic resolution => disclose mean pixels per image
                # (patch grid h*w at 16px patches).
                if "image_grid_thw" in enc:
                    g = enc["image_grid_thw"]
                    px_counts += (g[:, 1] * g[:, 2] * 16 * 16).tolist()
                nbytes = sum(v.numel() * v.element_size()
                             for v in enc.values() if torch.is_tensor(v))
                # Cap pre-encoded memory at ~0.5GB. On Jetson this "CPU" cache
                # sits in the SAME 8GB unified pool the GPU allocates from —
                # a 1.5GB cap left no room for tower + CUDA context + native-
                # resolution activations and OOM'd qwen3vl@fp16/int8 (the
                # CUDACachingAllocator NVML assert). The windows below cycle
                # the clip set anyway, so fewer clips does not change per-clip
                # energy.
                if used_bytes + nbytes > 0.5e9 and clips:
                    print(f"  [qwen] pre-encode capped at {len(clips)} clips "
                          f"({used_bytes / 1e9:.2f} GB)")
                    break
                used_bytes += nbytes
                clips.append(enc)
            except Exception as e:  # noqa: BLE001
                print(f"  [skip] {s['path']}: {e}")
        if not clips:
            raise RuntimeError("no clips loaded for timing")
        if px_counts:
            qwen_px_per_img = int(round(float(np.mean(px_counts))))
        n_loaded = len(clips)

        def batches():
            # Qwen batches at clip granularity (variable patch grid).
            for enc in clips:
                yield enc, num_frames
    else:
        clips = make_pixel_clips(samples, transform_or_proc, num_frames,
                                 n_clips, device)
        # Concatenate OUTSIDE the timed region (this is a ~GB-scale CPU memcpy
        # that previously sat inside the window) and pre-cast to compute dtype
        # so the H2D copy moves the bytes a deployed pipeline would.
        flat = torch.cat(clips, dim=0)  # [n_clips*F, 3, H, W]
        n_loaded = len(clips)
        # `clips` and `flat` are two full copies of the pixel data, and on
        # Jetson they occupy the same 8GB unified pool the GPU allocates
        # from — keeping both around is what tipped siglip2@fp32 into OOM.
        del clips
        if precision in ("fp16", "int8"):
            flat = flat.half()
        elif precision == "int4":
            flat = flat.to(torch.bfloat16)

        def batches():
            for i in range(0, flat.size(0), batch_size):
                xb = flat[i:i + batch_size]
                yield xb, xb.size(0)

    def run_window(seconds: float, powered: bool):
        """Loop over the clip set until `seconds` elapse (>= 1 batch).
        Returns (frames_done, wall_s, power_samples)."""
        if powered:
            sampler.start()
        t0 = time.perf_counter()
        frames, done = 0, False
        while not done:
            for inp, nfr in batches():
                _ = extract(inp)
                frames += nfr
                if time.perf_counter() - t0 >= seconds:
                    done = True
                    break
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        return frames, wall, (sampler.stop() if powered else [])

    temp_before = read_max_temp_c()
    # Warmup at the SAME batch shapes as the timed loop, long enough for GPU
    # clocks (DVFS) and the allocator to reach steady state — a couple of
    # forward passes is not.
    run_window(warmup_s, powered=False)

    # Repeated fixed-duration windows -> mean +/- std. Long windows also give
    # the slow (~1 Hz) INA3221/jtop power stream enough independent readings.
    reps = []
    for r in range(repeats):
        frames, wall, ps = run_window(min_window_s, powered=True)
        # Drop 0.0 readings (sampler thread spin-up) so they don't deflate the mean.
        nz = [p for p in ps if p > 0.0]
        mean_w = float(np.mean(nz)) if nz else 0.0
        clips_eq = frames / num_frames
        e_j = mean_w * wall
        e_j_act = max(0.0, mean_w - idle_w) * wall
        reps.append(dict(
            thru=frames / wall, wall=wall, frames=frames, mean_w=mean_w,
            n_power=len(nz),
            e_clip=e_j / clips_eq * 1000 if clips_eq else 0.0,
            e_clip_act=e_j_act / clips_eq * 1000 if clips_eq else 0.0,
            e_frame=e_j / frames * 1000 if frames else 0.0))
    temp_after = read_max_temp_c()

    def mstd(key):
        v = [x[key] for x in reps]
        return (float(np.mean(v)),
                float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

    thru_m, thru_s = mstd("thru")
    pw_m, pw_s = mstd("mean_w")
    ec_m, ec_s = mstd("e_clip")
    eca_m, _ = mstd("e_clip_act")
    ef_m, _ = mstd("e_frame")
    wall_m, _ = mstd("wall")

    res = dict(
        backbone=name, precision=precision,
        n_clips=n_loaded, num_frames=num_frames, batch_size=batch_size,
        frames_per_forward=(num_frames if is_qwen else batch_size),
        repeats=repeats, min_window_s=min_window_s, warmup_s=warmup_s,
        wall_s=round(wall_m, 4),
        throughput_img_s=round(thru_m, 2),
        throughput_img_s_std=round(thru_s, 2),
        mean_power_w=round(pw_m, 2),
        mean_power_w_std=round(pw_s, 2),
        idle_power_w=round(idle_w, 2),
        energy_per_clip_mJ=round(ec_m, 3),
        energy_per_clip_mJ_std=round(ec_s, 3),
        energy_per_clip_active_mJ=round(eca_m, 3),
        energy_per_frame_mJ=round(ef_m, 3),
        n_power_samples=int(np.mean([x["n_power"] for x in reps])),
        power_sampler=sampler.mode,
        temp_c_before=temp_before, temp_c_after=temp_after,
    )
    if qwen_px_per_img is not None:
        res["mean_pixels_per_img"] = qwen_px_per_img
    print(f"  [{name}/{precision}] thru={res['throughput_img_s']}"
          f"±{res['throughput_img_s_std']} img/s  "
          f"P={res['mean_power_w']}±{res['mean_power_w_std']}W "
          f"(idle {idle_w:.1f}W)  "
          f"E={res['energy_per_clip_mJ']}±{res['energy_per_clip_mJ_std']} mJ/clip "
          f"(active {res['energy_per_clip_active_mJ']})  "
          f"[{repeats}x{min_window_s:.0f}s windows, "
          f"T {temp_before}->{temp_after}°C]")
    return res


# ==============================================================================
# FULL FEATURE EXTRACTION (for accuracy retention)
# ==============================================================================

def extract_split_features(name: str, extract, transform_or_proc,
                           samples: list[dict], precision: str,
                           num_frames: int, device) -> tuple:
    cfg = BACKBONES[name]
    is_qwen = cfg["family"] == "qwen"
    feats_all, labels_all = [], []
    for start in range(0, len(samples), 8):
        chunk = samples[start:start + 8]
        for s in chunk:
            try:
                if is_qwen:
                    imgs = [Image.open(fp).convert("RGB") for fp in s["frames"]]
                    if len(imgs) != num_frames:
                        continue
                    f = extract(imgs)                    # [F, D] expected
                    if f.dim() == 2 and f.size(0) != num_frames:
                        f = f.mean(0, keepdim=True).repeat(num_frames, 1)
                else:
                    px = torch.stack(
                        [transform_or_proc(Image.open(fp).convert("RGB"))
                         for fp in s["frames"]], 0)
                    if px.size(0) != num_frames:
                        continue
                    f = extract(px)                      # [F, D]
                feats_all.append(f.view(num_frames, -1))
                labels_all.append(int(s["label"]))
            except Exception as e:  # noqa: BLE001
                print(f"  [skip] {s['path']}: {e}")
        if start % 400 == 0:
            print(f"    [{name}/{precision}] {start}/{len(samples)}")
    feats = torch.stack(feats_all, 0).float()            # [N, F, D]
    labels = torch.tensor(labels_all, dtype=torch.long)
    return feats, labels


# ==============================================================================
# TEMPORAL HEAD (paper spec) + TRAIN
# ==============================================================================

class TemporalHead(nn.Module):
    def __init__(self, feat_dim: int, d_model: int = 256, n_layers: int = 2,
                 n_heads: int = 4, ffn: int = 512, n_classes: int = NUM_CLASSES,
                 dropout: float = 0.1, max_len: int = 16):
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

    def forward(self, x):                                # x: [B, F, feat_dim]
        h = self.in_proj(x)
        B = h.size(0)
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
        h = h + self.pe[:, :h.size(1)]
        h = self.enc(h)
        return self.head(h[:, 0])


def zscore_fit(feats):
    flat = feats.reshape(-1, feats.size(-1))
    return flat.mean(0), flat.std(0).clamp_min(1e-6)


def eval_metrics(y_true, y_pred) -> dict:
    """All classification metrics we report, as percentages rounded to 2dp."""
    labels = list(range(NUM_CLASSES))
    return dict(
        f1_macro=round(100 * f1_score(y_true, y_pred, average="macro",
                                      labels=labels, zero_division=0), 2),
        f1_weighted=round(100 * f1_score(y_true, y_pred, average="weighted",
                                         labels=labels, zero_division=0), 2),
        accuracy=round(100 * accuracy_score(y_true, y_pred), 2),
        precision_macro=round(100 * precision_score(y_true, y_pred,
                              average="macro", labels=labels,
                              zero_division=0), 2),
        recall_macro=round(100 * recall_score(y_true, y_pred, average="macro",
                           labels=labels, zero_division=0), 2),
    )


def train_head(tr, va, te, feat_dim, device, epochs=60, seed=42) -> dict:
    seed_all(seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = tr, va, te
    mu, sd = zscore_fit(Xtr)
    norm = lambda X: (X - mu) / sd
    Xtr, Xva, Xte = norm(Xtr), norm(Xva), norm(Xte)

    head = TemporalHead(feat_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    total = epochs * max(1, len(Xtr) // 256)
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)

    bs = min(256, len(Xtr))
    tr_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True,
                       drop_last=(len(Xtr) > bs))
    best_va, best_state, patience, bad = -1.0, None, 10, 0
    step = 0
    for ep in range(epochs):
        head.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(head(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
        head.eval()
        with torch.no_grad():
            vp = head(Xva.to(device)).argmax(1).cpu()
        vf = f1_score(yva, vp, average="macro", labels=list(range(NUM_CLASSES)),
                      zero_division=0)
        if vf > best_va:
            best_va, bad = vf, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        tp = head(Xte.to(device)).argmax(1).cpu()
    return eval_metrics(yte, tp)


# ==============================================================================
# DRIVER
# ==============================================================================

def _run_backbone_multiproc(args):
    """Run each precision in a fresh subprocess, then merge the per-backbone
    JSONs into one. Each worker is `main.py --precisions <one>` writing to
    a private temp dir; we concat their `rows` and merge `f1`/`metrics`. A
    crashing precision only loses its own row — the others are still merged."""
    os.makedirs(args.out_dir, exist_ok=True)
    merged = None
    part_dirs = []
    for prec in args.precisions:
        part_dir = os.path.join(args.out_dir, f".part_{args.backbone}_{prec}")
        os.makedirs(part_dir, exist_ok=True)
        part_dirs.append(part_dir)
        cmd = [sys.executable, os.path.abspath(__file__),
               "--backbone", args.backbone,
               "--data_root", args.data_root,
               "--out_dir", part_dir,
               "--precisions", prec,
               "--num_frames", str(args.num_frames),
               "--batch_size", str(args.batch_size),
               "--energy_clips", str(args.energy_clips),
               "--power_hz", str(args.power_hz),
               "--head_epochs", str(args.head_epochs),
               "--seed", str(args.seed),
               "--data_frac", str(args.data_frac),
               "--repeats", str(args.repeats),
               "--min_window_s", str(args.min_window_s),
               "--warmup_s", str(args.warmup_s),
               "--idle_s", str(args.idle_s),
               "--cooldown_s", str(args.cooldown_s),
               "--qwen_max_pixels", str(args.qwen_max_pixels)]
        if args.retrain_head:
            cmd.append("--retrain_head")
        print(f"\n[multiproc] {args.backbone} @ {prec} -> fresh subprocess")
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"[multiproc] {args.backbone}@{prec} subprocess exited rc={rc}")
        part_json = os.path.join(part_dir, f"{args.backbone}.json")
        if not os.path.isfile(part_json):
            continue
        with open(part_json) as f:
            part = json.load(f)
        if merged is None:
            merged = {"backbone": part.get("backbone", args.backbone),
                      "device": part.get("device", "cuda"),
                      "env": part.get("env", {}),
                      "rows": [], "f1": {}, "metrics": {}}
        merged["rows"].extend(part.get("rows", []))
        merged["f1"].update(part.get("f1", {}))
        merged["metrics"].update(part.get("metrics", {}))

    if merged is None:
        merged = {"backbone": args.backbone, "device": "cuda",
                  "rows": [], "f1": {}, "metrics": {}}
    out_pt = os.path.join(args.out_dir, f"{args.backbone}.json")
    with open(out_pt, "w") as f:
        json.dump(merged, f, indent=2)
    for d in part_dirs:  # tidy up the per-precision temp dirs
        shutil.rmtree(d, ignore_errors=True)
    print(f"\n[done] wrote {out_pt} "
          f"(merged {len(merged['rows'])} precision rows from subprocesses)")


def run_backbone(args):
    # On the 8GB Jetson, running multiple precisions in ONE process leaks the
    # CUDA context (~1-2GB) and allocator fragmentation across precisions —
    # del/gc/empty_cache reclaim the weights but NOT the context — so the
    # later/heavier quant pass OOMs (the NvMap error 12 + NVML assert seen at
    # qwen3vl@int8). Run each precision in its own subprocess so the OS fully
    # reclaims everything between them, then merge the per-precision JSONs.
    # A single-precision call (the worker, or a manual run) executes inline.
    # NOTE: this branch runs BEFORE any torch.cuda call so the parent never
    # holds a CUDA context while the children run.
    if len(args.precisions) > 1:
        return _run_backbone_multiproc(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("[warn] no CUDA — energy numbers will be meaningless.")
    seed_all(args.seed)
    # Pin "fp32" to pure IEEE fp32. On Ampere (Orin) cuDNN convs default to
    # TF32 while matmuls default to fp32 — an undefined mix for a paper.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tr_dir = _resolve_split_dir(args.data_root, "train")
    va_dir = _resolve_split_dir(args.data_root, "val")
    te_dir = _resolve_split_dir(args.data_root, "test")
    tr_s = gather_recordings(tr_dir, args.num_frames)
    va_s = gather_recordings(va_dir, args.num_frames)
    te_s = gather_recordings(te_dir, args.num_frames)
    print(f"[data] train={len(tr_s)} val={len(va_s)} test={len(te_s)}")

    if args.data_frac < 1.0:
        _rng = random.Random(args.seed)
        def _subsample(lst):
            k = max(1, int(len(lst) * args.data_frac))
            return _rng.sample(lst, k)
        tr_s, va_s, te_s = _subsample(tr_s), _subsample(va_s), _subsample(te_s)
        print(f"[data:frac={args.data_frac}] train={len(tr_s)} val={len(va_s)} test={len(te_s)}")

    # Cooldown so every precision starts from a comparable thermal state and
    # the idle baseline isn't inflated by heat from the previous run.
    if args.cooldown_s > 0:
        print(f"[thermal] cooling down {args.cooldown_s:.0f}s "
              f"(T={read_max_temp_c()}°C)…")
        time.sleep(args.cooldown_s)

    # Unified power sampler. It self-detects Jetson/NVML; on CPU-only hosts it
    # runs in mode="none" (power=0) but throughput is still measured so we
    # always get rows written.
    sampler = PowerSampler(device_index=device.index or 0, hz=args.power_hz)
    idle_w = sampler.measure_idle(args.idle_s)
    print(f"[power] idle = {idle_w:.1f} W")

    try:
        import transformers as _tfm
        _tfm_ver = _tfm.__version__
    except Exception:  # noqa: BLE001
        _tfm_ver = "unknown"
    results = {"backbone": args.backbone, "device": device.type,
               "env": dict(
                   torch=torch.__version__, transformers=_tfm_ver,
                   device_name=(torch.cuda.get_device_name(0)
                                if device.type == "cuda" else "cpu"),
                   tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                   tf32_cudnn=torch.backends.cudnn.allow_tf32,
                   cudnn_deterministic=torch.backends.cudnn.deterministic,
                   power_sampler=sampler.mode, power_hz=args.power_hz,
                   idle_power_w=round(idle_w, 2), idle_s=args.idle_s,
                   cooldown_s=args.cooldown_s, repeats=args.repeats,
                   min_window_s=args.min_window_s, warmup_s=args.warmup_s,
                   qwen_max_pixels=args.qwen_max_pixels, seed=args.seed),
               "rows": [], "f1": {}, "metrics": {}}
    feat_dim = BACKBONES[args.backbone]["feat_dim"]

    for prec in args.precisions:
        print(f"\n=== {args.backbone} @ {prec} ===")
        # Guard the WHOLE precision (load + measure + head). A failure on one
        # precision (e.g. a forward-time NVML/OOM assert at qwen3vl int8) must
        # only skip that precision — not abort the process and discard the rows
        # already collected for the other precisions, which are written below.
        extract = None
        try:
            extract, tp, int8m = load_backbone(args.backbone, prec, device,
                                               qwen_max_pixels=args.qwen_max_pixels)

            # --- throughput + energy on a fixed clip subset ---
            row = measure_throughput_energy(
                args.backbone, extract, tp, tr_s, prec, args.num_frames,
                args.batch_size, args.energy_clips, device, sampler, idle_w,
                repeats=args.repeats, min_window_s=args.min_window_s,
                warmup_s=args.warmup_s, seed=args.seed)
            row["int8_method"] = int8m
            results["rows"].append(row)

            # --- accuracy retention: full extract + head train ---
            if args.retrain_head:
                Xtr, ytr = extract_split_features(args.backbone, extract, tp,
                                                  tr_s, prec, args.num_frames, device)
                Xva, yva = extract_split_features(args.backbone, extract, tp,
                                                  va_s, prec, args.num_frames, device)
                Xte, yte = extract_split_features(args.backbone, extract, tp,
                                                  te_s, prec, args.num_frames, device)
                m = train_head((Xtr, ytr), (Xva, yva), (Xte, yte),
                               feat_dim, device, epochs=args.head_epochs,
                               seed=args.seed)
                results["metrics"][prec] = m
                results["f1"][prec] = m["f1_macro"]
                print(f"  [{args.backbone}/{prec}] Test F1-macro={m['f1_macro']} "
                      f"acc={m['accuracy']} F1-w={m['f1_weighted']} "
                      f"P={m['precision_macro']} R={m['recall_macro']}")
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {args.backbone}@{prec}: {e}")
        finally:
            # Free this precision's model BEFORE the next one loads/quantizes.
            # On Jetson's 8 GB unified memory, leftover weights push the next
            # load/quantize past the NvMap limit -> OOM -> the NVML assert in
            # CUDACachingAllocator. `del` alone doesn't reclaim it: nn.Module
            # reference cycles need gc.collect() before empty_cache() can return
            # the memory to the allocator. Runs even on failure so a crashed
            # precision doesn't leak into the next one.
            if extract is not None:
                del extract
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    os.makedirs(args.out_dir, exist_ok=True)
    out_pt = os.path.join(args.out_dir, f"{args.backbone}.json")
    with open(out_pt, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] wrote {out_pt}")


def aggregate(args):
    """Read all per-backbone JSONs and emit LaTeX for tab:energy and tab:quant."""
    rows = {}
    for name in BACKBONES:
        p = os.path.join(args.out_dir, f"{name}.json")
        if os.path.isfile(p):
            rows[name] = json.load(open(p))

    def get_energy(name, prec):
        for r in rows.get(name, {}).get("rows", []):
            if r["precision"] == prec:
                return r
        return None

    # ---- consolidated flat metrics (one row per backbone x precision) -------
    import csv
    metric_keys = ["f1_macro", "f1_weighted", "accuracy",
                   "precision_macro", "recall_macro"]
    energy_keys = ["throughput_img_s", "throughput_img_s_std",
                   "mean_power_w", "mean_power_w_std", "idle_power_w",
                   "energy_per_clip_mJ", "energy_per_clip_mJ_std",
                   "energy_per_clip_active_mJ",
                   "energy_per_frame_mJ", "wall_s", "n_clips",
                   "batch_size", "frames_per_forward", "repeats",
                   "n_power_samples", "power_sampler", "mean_pixels_per_img",
                   "temp_c_before", "temp_c_after", "int8_method"]
    header = ["backbone", "precision"] + energy_keys + metric_keys
    csv_rows = []
    for name in BACKBONES:
        if name not in rows:
            continue
        precisions = sorted({r["precision"] for r in rows[name].get("rows", [])}
                            | set(rows[name].get("metrics", {})))
        for prec in precisions:
            e = get_energy(name, prec) or {}
            m = rows[name].get("metrics", {}).get(prec, {})
            row = {"backbone": name, "precision": prec}
            row.update({k: e.get(k, "") for k in energy_keys})
            row.update({k: m.get(k, "") for k in metric_keys})
            csv_rows.append(row)
    csv_path = os.path.join(args.out_dir, "all_metrics.csv")
    with open(csv_path, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=header)
        w.writeheader()
        w.writerows(csv_rows)
    json_path = os.path.join(args.out_dir, "all_metrics.json")
    with open(json_path, "w") as jf:
        json.dump(csv_rows, jf, indent=2)
    print(f"[done] wrote {csv_path} ({len(csv_rows)} rows) and {json_path}")

    lines = []
    # ---- tab:energy ----
    lines.append("% ==== tab:energy ====")
    order = ["clip", "siglip2", "dinov3", "dinov2", "qwen3vl"]
    disp = {"clip": "CLIP", "siglip2": "SigLIP~2", "dinov3": "DINOv3",
            "dinov2": "DINOv2", "qwen3vl": "Qwen3-VL"}
    # Full-precision column prefers fp32, but falls back to fp16 when fp32 is
    # absent — qwen3vl only runs in fp16 on the 8GB board, so without this it
    # shows "--" despite having a valid result. (NOTE: for qwen3vl this column
    # therefore reports fp16, not fp32.)
    def efull(n):
        return get_energy(n, "fp32") or get_energy(n, "fp16")
    for n in order:
        ef = efull(n); e8 = get_energy(n, "int8")
        thru = ef["throughput_img_s"] if ef else "--"
        cfull = ef["energy_per_clip_mJ"] if ef else "--"
        c8 = e8["energy_per_clip_mJ"] if e8 else "--"
        lines.append(f"{disp[n]:9s} & {thru} & {cfull} & {c8} \\\\")
    # hybrids (sum of constituents)
    def esum(a, b, prec):
        ra, rb = get_energy(a, prec), get_energy(b, prec)
        if ra and rb:
            return round(ra["energy_per_clip_mJ"] + rb["energy_per_clip_mJ"], 1)
        return "--"
    def esum_full(a, b):  # full-precision sum with the same fp32->fp16 fallback
        ra, rb = efull(a), efull(b)
        if ra and rb:
            return round(ra["energy_per_clip_mJ"] + rb["energy_per_clip_mJ"], 1)
        return "--"
    def thru_hybrid(a, b):
        # Hybrid throughput, MEASURED constituents: both backbones process every
        # image sequentially, so per-image time adds -> 1/t = 1/t_a + 1/t_b.
        ra, rb = efull(a), efull(b)
        try:
            ta, tb = float(ra["throughput_img_s"]), float(rb["throughput_img_s"])
            return round(ta * tb / (ta + tb), 1)
        except (TypeError, KeyError, ZeroDivisionError):
            return "--"
    lines.append("\\hline")
    lines.append(f"DINOv2+DINOv3   & {thru_hybrid('dinov2','dinov3')} & "
                 f"{esum_full('dinov2','dinov3')}"
                 f" & {esum('dinov2','dinov3','int8')} \\\\")
    lines.append(f"DINOv3+Qwen3-VL & {thru_hybrid('dinov3','qwen3vl')} & "
                 f"{esum_full('dinov3','qwen3vl')}"
                 f" & {esum('dinov3','qwen3vl','int8')} \\\\")

    # ---- tab:quant ----
    lines.append("\n% ==== tab:quant ====")
    def f1s(name, prec):
        return rows.get(name, {}).get("f1", {}).get(prec, "--")
    def ret(name):
        a, b = f1s(name, "fp32"), f1s(name, "int8")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
            return f"{100*b/a:.1f}\\%"
        return "--"
    lines.append(f"DINOv3          & {f1s('dinov3','fp32')} & {f1s('dinov3','fp16')}"
                 f" & {f1s('dinov3','int8')} & {ret('dinov3')} \\\\")
    lines.append("% DINOv2+DINOv3 and DINOv3+Qwen3-VL rows: build a hybrid "
                 "feature cache (concat the per-precision features) and run "
                 "train_head on the concatenation; this script emits singles.")

    out = os.path.join(args.out_dir, "latex_tables.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n[done] wrote {out}")


def parse_args():
    p = argparse.ArgumentParser(description="Hardware measurements for JETCAS tables")
    p.add_argument("--backbone", choices=list(BACKBONES), default=None)
    p.add_argument("--data_root", type=str, default="")
    p.add_argument("--out_dir", type=str, default="./hw_out")
    p.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8"],
                   choices=["fp32", "fp16", "int8", "int4"])
    p.add_argument("--num_frames", type=int, default=3,
                   help="Early-window frames per clip (T). Paper protocol: T=3.")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--energy_clips", type=int, default=2000,
                   help="clips in the timed/powered loop")
    p.add_argument("--power_hz", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3,
                   help="measurement windows per precision (mean±std reported)")
    p.add_argument("--min_window_s", type=float, default=30.0,
                   help="minimum duration of each timed/powered window")
    p.add_argument("--warmup_s", type=float, default=10.0,
                   help="untimed warmup at the same batch shapes before timing")
    p.add_argument("--idle_s", type=float, default=10.0,
                   help="idle-power measurement duration")
    p.add_argument("--cooldown_s", type=float, default=30.0,
                   help="rest before each precision so thermal state is comparable")
    p.add_argument("--qwen_max_pixels", type=int, default=0,
                   help="cap Qwen3-VL pixels/image (0 = native resolution; "
                        "actual mean pixels/img is always recorded)")
    p.add_argument("--retrain_head", action="store_true",
                   help="extract full features + train head for F1 retention")
    p.add_argument("--head_epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_frac", type=float, default=1.0,
                   help="fraction of each split to use, e.g. 0.01=1%%, 0.1=10%%")
    p.add_argument("--aggregate", action="store_true",
                   help="combine per-backbone JSONs into LaTeX tables")
    return p.parse_args()


def main():
    args = parse_args()
    if args.aggregate:
        aggregate(args)
        return
    if not args.backbone or not args.data_root:
        raise SystemExit("need --backbone and --data_root (or --aggregate)")
    run_backbone(args)


if __name__ == "__main__":
    main()