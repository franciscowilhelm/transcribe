"""Persistent GPU kernel caching for Intel Xe iGPUs.

The first inference on an Intel GPU compiles SYCL/oneDNN kernels from scratch.
Measured on this project's Xe-LPG iGPU with whisper-large-v3, that cost
**1524 seconds for fp32** before the first transcript appeared, against a
steady-state 5.66 s per 30 s window afterwards. Without a persistent cache
that cost is paid once per process, i.e. on every transcription session.

Enabling the cache moves it to once per machine, at the price of a few GB on
disk.

**This module must be imported before ``torch``.** Both the SYCL runtime and
the Level Zero driver read these variables when they initialise, which can
happen as early as ``import torch``. Importing it later silently does nothing.

    import xpu_runtime  # noqa: F401 - must precede torch
    import torch

Existing values are never overwritten, so an explicit environment setting from
the caller still wins.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "intel-gpu-kernels"
DEFAULT_MAX_BYTES = 4 * 1024**3


def enable_persistent_kernel_cache(
    cache_dir: Path | None = None, max_bytes: int = DEFAULT_MAX_BYTES
) -> Path:
    """Point the SYCL and Level Zero kernel caches at a persistent directory.

    Returns the directory in use. Safe to call more than once.
    """
    cache_dir = Path(cache_dir or os.environ.get("TRANSCRIBE_GPU_CACHE_DIR")
                     or DEFAULT_CACHE_DIR)
    neo_dir = cache_dir / "neo"
    cache_dir.mkdir(parents=True, exist_ok=True)
    neo_dir.mkdir(parents=True, exist_ok=True)

    # SYCL runtime JIT cache (the oneDNN/SYCL kernels torch+xpu builds).
    os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
    os.environ.setdefault("SYCL_CACHE_DIR", str(cache_dir))
    # Intel Compute Runtime (NEO) cache for driver-compiled binaries.
    os.environ.setdefault("NEO_CACHE_PERSISTENT", "1")
    os.environ.setdefault("NEO_CACHE_DIR", str(neo_dir))
    os.environ.setdefault("NEO_CACHE_MAX_SIZE", str(max_bytes))
    return cache_dir


def cache_size_bytes(cache_dir: Path | None = None) -> int:
    """Total bytes currently held in the kernel cache."""
    cache_dir = Path(cache_dir or os.environ.get("SYCL_CACHE_DIR") or DEFAULT_CACHE_DIR)
    if not cache_dir.is_dir():
        return 0
    return sum(path.stat().st_size for path in cache_dir.rglob("*") if path.is_file())


enable_persistent_kernel_cache()
