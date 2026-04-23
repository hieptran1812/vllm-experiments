"""Shared configuration for vLLM experiments."""

import os

# ---------- Models ----------
# Small model for fast iteration (downloads from HF if needed)
SMALL_MODEL = "Qwen/Qwen3-0.6B"

# Medium model (local)
MEDIUM_MODEL = "/vast/llm/halley/models/Qwen/Qwen3-32B"

# MoE model
MOE_MODEL = "Qwen/Qwen3-30B-A3B"

# ---------- GPU Configuration ----------
# GPU selection respects the parent's CUDA_VISIBLE_DEVICES.
# When a subprocess needs N GPUs, we slice the first N entries from
# the parent's CUDA_VISIBLE_DEVICES (preserving physical IDs).


_CVD_UNSET_MSG = (
    "CUDA_VISIBLE_DEVICES is not set. Experiments must pin themselves to "
    "known-free GPUs — set it explicitly before running, e.g.\n"
    "    CUDA_VISIBLE_DEVICES=4,5,6,7 python expNN_...py\n"
    "This prevents vLLM from grabbing busy GPUs (e.g. cuda:0-3 running "
    "another workload) and crashing with opaque memory / ParallelConfig errors."
)


def get_visible_gpus(strict=False):
    """Return the list of physical GPU IDs visible to this process.

    If CUDA_VISIBLE_DEVICES is set (e.g. "6,7"), returns ["6", "7"].
    Otherwise returns None (unless strict=True, which raises).
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd:
        return [x.strip() for x in cvd.split(",") if x.strip()]
    if strict:
        raise RuntimeError(_CVD_UNSET_MSG)
    return None


def get_visible_gpu_count(strict=False):
    """Return how many GPUs are visible."""
    gpus = get_visible_gpus(strict=strict)
    if gpus is not None:
        return len(gpus)
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 1


def require_gpus(n):
    """Assert that at least n GPUs are explicitly exposed via CUDA_VISIBLE_DEVICES.

    Raises with a clear message if CVD is unset or exposes fewer than n GPUs,
    so experiments fail fast instead of spilling onto busy GPUs.
    """
    gpus = get_visible_gpus(strict=True)
    if len(gpus) < n:
        raise RuntimeError(
            f"This experiment needs {n} GPUs, but CUDA_VISIBLE_DEVICES only "
            f"exposes {len(gpus)}: {','.join(gpus)}. Expand CUDA_VISIBLE_DEVICES "
            f"or reduce the configured parallelism."
        )
    return gpus


def gpu_string_for_subprocess(n=None):
    """Return a CUDA_VISIBLE_DEVICES value for a child subprocess using N GPUs.

    Strict: always requires the parent's CUDA_VISIBLE_DEVICES to be set, so
    subprocesses can never grab GPUs outside the pinned set. Raises if the
    parent is unset or exposes fewer than n GPUs.

    If the parent has CUDA_VISIBLE_DEVICES=6,7 and n=1, returns "6".
    If the parent has CUDA_VISIBLE_DEVICES=6,7 and n=2, returns "6,7".
    """
    gpus = get_visible_gpus(strict=True)
    if n is not None:
        if n > len(gpus):
            raise RuntimeError(
                f"Requested {n} GPUs but CUDA_VISIBLE_DEVICES only exposes "
                f"{len(gpus)}: {','.join(gpus)}. Expand CUDA_VISIBLE_DEVICES "
                f"or reduce the requested GPU count."
            )
        gpus = gpus[:n]
    return ",".join(gpus)


# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# ---------- Server defaults ----------
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8100  # avoid conflict with user's existing 8003 server

# ---------- Benchmark defaults ----------
DEFAULT_OUTPUT_LEN = 128
DEFAULT_NUM_PROMPTS = 20
