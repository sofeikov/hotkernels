"""Shared multi-core thread count resolution for eager and lazy hotkernels.

Both `hotkernels.install(threads=...)` and `hotkernels.fuse.enable(threads=...)`
use the same environment variable (`HOTKERNELS_THREADS`), default (`1`), auto cap
(`AUTO_MAX_THREADS = 4`), and external BLAS/OpenMP oversubscription caps.
"""
from __future__ import annotations

import os

# Environment variable controlling the default worker thread count.
THREADS_ENV = "HOTKERNELS_THREADS"
# Default thread count when neither `threads=...` nor `HOTKERNELS_THREADS` is set.
DEFAULT_THREADS = 1
# Maximum thread count chosen when `threads=0` or `HOTKERNELS_THREADS=auto`.
AUTO_MAX_THREADS = 4
# Environment variables that indicate an external BLAS or OpenMP thread limit.
EXTERNAL_THREAD_ENVS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def auto_threads() -> int:
    """Choose a bounded default worker count that avoids oversubscribing beside BLAS/OpenMP.

    Returns:
        Thread count between 1 and `AUTO_MAX_THREADS`.
    """
    available = os.cpu_count() or 1
    chosen = min(available, AUTO_MAX_THREADS)
    for name in EXTERNAL_THREAD_ENVS:
        raw = os.environ.get(name, "").strip()
        if raw.isdigit() and int(raw) >= 1:
            chosen = min(chosen, int(raw))
    return max(1, chosen)


def resolve_threads(threads: int | None) -> int:
    """Resolve an explicit thread count or the `HOTKERNELS_THREADS` environment setting.

    Args:
        threads: Explicit thread count (`>= 1`), `0` for automatic selection,
            or `None` to consult `HOTKERNELS_THREADS` and fall back to
            `DEFAULT_THREADS`. Booleans are rejected.

    Returns:
        Positive thread count to configure on the native thread pool.

    Raises:
        ValueError: When `threads` is a bool, negative, or `HOTKERNELS_THREADS`
            is invalid.
    """
    if threads is not None:
        if isinstance(threads, bool):
            raise ValueError(f"threads must be an int >= 0, got {threads!r}")
        if threads < 0:
            raise ValueError(f"threads must be >= 0, got {threads}")
        return auto_threads() if threads == 0 else int(threads)
    raw = os.environ.get(THREADS_ENV, "").strip().lower()
    if not raw:
        return DEFAULT_THREADS
    if raw == "auto":
        return auto_threads()
    value = int(raw)
    if value < 0:
        raise ValueError(f"{THREADS_ENV} must be >= 0, got {value}")
    return auto_threads() if value == 0 else value
