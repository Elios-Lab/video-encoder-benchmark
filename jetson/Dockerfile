# =============================================================================
# benchmark-jetson — Dockerfile for NVIDIA Jetson Orin Nano (JetPack 6.x)
# =============================================================================
#
# WHY THIS IMAGE:
#   The benchmark ran on "device": cpu because the PyPI `torch` wheel is CPU-only
#   on aarch64/Tegra. NVIDIA's Jetson PyTorch containers (built by the
#   jetson-containers project, published under dustynv/) ship a CUDA-enabled
#   torch + torchvision, so `torch.cuda.is_available()` returns True.
#
# WHY torch 2.7 (not the l4t-pytorch:r36.4.0 torch-2.4 image):
#   Modern transformers (needed for DINOv3 >= 4.56 and Qwen3-VL >= 4.57)
#   references torch.float8_e8m0fnu / torch.int1 — dtypes that only exist in
#   torch >= 2.7 — at IMPORT time, so on torch 2.4 every model import fails. The
#   2.7-r36.4.0 image fixes that and also lets modern torchao load (real INT8).
#
#   CUDA note: this image is CUDA 12.8 (cu128). It runs on the stock JetPack 6.1/
#   6.2 driver (nvidia-smi "CUDA Version: 12.6") via CUDA Enhanced Compatibility
#   (any 12.x-built app runs on a >=12.0 driver of the same major version).
#
# TAGS (match your JetPack / L4T — check: cat /etc/nv_tegra_release):
#     R36 rev 4.x -> JetPack 6.1/6.2 -> dustynv/pytorch:2.7-r36.4.0   (default)
#   If you must stay on torch 2.4 (e.g. dustynv/l4t-pytorch:r36.4.0), pin
#   transformers<=4.54 and drop DINOv3 + Qwen3-VL — they cannot run there.
#   Override without editing this file:
#     docker build --build-arg BASE_IMAGE=dustynv/pytorch:2.7-r36.4.0 .
#   (docker-compose reads BASE_IMAGE from .env — see .env.example.)
# -----------------------------------------------------------------------------

ARG BASE_IMAGE=dustynv/pytorch:2.7-r36.4.0
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    # expandable_segments uses the CUDA VMM API + NVML, which Jetson's NvMap /
    # unified-memory stack doesn't fully support — it asserts in the CUDA caching
    # allocator on every model load. Keep it OFF on Tegra. (main.py would
    # otherwise default it to True; this pre-sets it so that default is skipped.)
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    # keep downloaded HF checkpoints on a mounted volume so rebuilds don't refetch
    HF_HOME=/app/.cache/huggingface \
    # The Jetson base pins pip to NVIDIA's Jetson index (jetson-ai-lab /
    # pypi.ngc.nvidia.com), which does NOT carry transformers/accelerate/sklearn
    # and whose redirect host often fails DNS. Point pip back at PyPI for the
    # pure-Python deps below. torch/torchvision are NOT reinstalled, so the
    # CUDA build baked into this image is preserved regardless of index.
    PIP_INDEX_URL=https://pypi.org/simple \
    PIP_EXTRA_INDEX_URL=https://pypi.ngc.nvidia.com

WORKDIR /app

# --- System libraries --------------------------------------------------------
# transformers' shared import chain pulls in `soundfile`, which dlopen()s the
# native libsndfile at import — without it, importing ANY model raises
# "OSError: ... library called 'sndfile'". libGL/glib are the usual Pillow/
# OpenCV-style runtime deps for image handling. Tiny, but required for imports.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# --- Python dependencies -----------------------------------------------------
# torch / torchvision are already CUDA-enabled in the base image; do NOT pip
# install them again (that would pull the CPU-only PyPI wheel and re-break GPU
# execution). We install the rest explicitly so a transitive dep can never
# silently downgrade the CUDA torch.
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir \
        "transformers>=4.45.0" \
        "accelerate>=0.30.0" \
        "Pillow>=10.0.0" \
        "numpy>=1.24.0" \
        "scikit-learn>=1.3.0" \
        "jetson-stats>=4.2.0"

# --- INT8 quantization libs (self-healing, best-effort) ----------------------
# transformers eagerly imports any installed quant backend (torchao, bitsandbytes)
# the instant a model is loaded — so a backend that is incompatible with the base
# image's torch breaks ALL model loading, not just INT8. On torch 2.4 the latest
# torchao references torch.int1 (a torch >= 2.6 dtype) and crashes every import,
# which is exactly what silently produced empty result tables.
#
# Strategy: install each backend, then check that transformers can STILL import a
# model. If it can't, uninstall that backend. This guarantees FP32/FP16 always
# work, enables INT8 only when the backend is genuinely compatible, and adapts
# automatically to whatever torch the base image ships (e.g. keeps torchao on a
# torch >= 2.6 image).
RUN python3 -m pip install --no-cache-dir "torchao>=0.3.0" \
      && ( python3 -c "from transformers import CLIPModel" \
           || ( echo "[build] torchao incompatible with this torch — removing it (INT8 torchao path disabled)." \
                && python3 -m pip uninstall -y torchao ) ) \
      || echo "[build] torchao could not be installed for this platform."
RUN python3 -m pip install --no-cache-dir "bitsandbytes>=0.43.0" \
      && ( python3 -c "from transformers import CLIPModel" \
           || ( echo "[build] bitsandbytes incompatible with this torch — removing it (INT8 bnb path disabled)." \
                && python3 -m pip uninstall -y bitsandbytes ) ) \
      || echo "[build] bitsandbytes could not be installed for this platform."

# --- Project source ----------------------------------------------------------
COPY main.py run.sh README.md ./
RUN chmod +x run.sh

# Build-time gates. The torch line is informational (GPU is only visible at run
# time via `runtime: nvidia`). The model-import line is a HARD gate: if a model
# can't be imported, fail the build now instead of emitting empty tables later.
RUN python3 -c "import torch; print('[build] torch', torch.__version__, 'cuda-built:', torch.version.cuda)" || true
RUN python3 -c "from transformers import CLIPModel; print('[build] transformers model import OK')"

# Data is mounted read-only at /data; results land in /app/hw_out (mounted).
CMD ["bash", "run.sh", "/data"]