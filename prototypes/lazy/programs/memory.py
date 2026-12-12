"""Allocator memory states for the lazy layer's timing tools (`fusion_time` and `limit`).

On Linux with glibc, freeing large temporary arrays returns their pages to the
operating system (`munmap` above `M_MMAP_THRESHOLD` or `sbrk` trimming above
`M_TRIM_THRESHOLD`), so a program run alone pays kernel minor page faults on
every run. Inside a longer-lived process with arrays alive above its heap, or
with glibc configured to retain freed memory, those page faults disappear.

`uv run` strips `MALLOC_*` environment variables before invoking Python, so
setting `MALLOC_MMAP_THRESHOLD_` / `MALLOC_TRIM_THRESHOLD_` in the shell does
not reach the Python process under `uv run`. Calling glibc's `mallopt` in
process works reliably under `uv run` and lets a single run time the default
state first and then switch glibc into the kept-memory state to print both
tables (issue 326).
"""
from __future__ import annotations

import ctypes
import enum
import sys

# glibc `mallopt` option constants from <malloc.h>.
# Disabling trim (`-1`) prevents glibc from shrinking the top of the `brk` heap back to the OS.
M_TRIM_THRESHOLD = -1
# Raising the mmap threshold keeps large allocations on the `brk` heap so freed blocks stay mapped.
M_MMAP_THRESHOLD = -3
# Value passed to `M_TRIM_THRESHOLD` to disable heap trimming altogether.
KEEP_TRIM_THRESHOLD = -1
# 256 MiB mmap threshold: covers every large temporary in the corpus and codebases, including
# `hdiff`'s 83.9 MB grids and `prysm_zernike`'s 33.5–41.9 MB arrays (32 MiB left `hdiff` faulting).
KEEP_MMAP_THRESHOLD_BYTES = 256 * 1024 * 1024
# Human-readable MiB figure for table headings.
KEEP_MMAP_THRESHOLD_MIB = KEEP_MMAP_THRESHOLD_BYTES // (1024 * 1024)


class MemoryState(enum.StrEnum):
    """Which allocator state(s) a timing tool measures."""

    # System allocator as started (pages given back by glibc on Linux).
    DEFAULT = "default"
    # glibc configured via `mallopt` to keep freed memory mapped.
    KEPT = "kept"
    # Time DEFAULT first, then switch glibc to KEPT and print both tables (Linux/glibc only).
    BOTH = "both"


def _glibc_mallopt() -> ctypes._FuncPtr | None:
    """Return a typed handle to glibc's `mallopt(int, int) -> int`, or None when unavailable.

    Returns:
        The ctypes function pointer on Linux/glibc, or None on macOS, Windows, or non-glibc Linux.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None)
        fn = libc.mallopt
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn


def can_keep_memory() -> bool:
    """Say whether this process can ask glibc via `mallopt` to keep freed memory.

    Returns:
        True on Linux with glibc `mallopt`, False on macOS and other platforms.
    """
    return _glibc_mallopt() is not None


def keep_memory(mmap_threshold: int = KEEP_MMAP_THRESHOLD_BYTES) -> bool:
    """Configure glibc in this process to keep freed large allocations mapped.

    Sets `M_MMAP_THRESHOLD` to `mmap_threshold` and `M_TRIM_THRESHOLD` to `-1`.
    Must be called only *after* any default-state timing has finished, because
    glibc retains the heap grown from that point on for the rest of the process.

    Args:
        mmap_threshold: Byte threshold below which glibc serves allocations from
            the `brk` heap instead of `mmap`. Defaults to `KEEP_MMAP_THRESHOLD_BYTES`.

    Returns:
        True when both `mallopt` calls succeeded, False when `mallopt` is unavailable
        or either call failed.
    """
    fn = _glibc_mallopt()
    if fn is None:
        return False
    return bool(fn(M_MMAP_THRESHOLD, mmap_threshold)) and bool(fn(M_TRIM_THRESHOLD, KEEP_TRIM_THRESHOLD))


def states_for(requested: MemoryState) -> list[MemoryState]:
    """Resolve the ordered list of memory states to time for a CLI `--memory` choice.

    Args:
        requested: The `--memory` option value (`both`, `default`, or `kept`).

    Returns:
        `[DEFAULT, KEPT]` when `requested` is `BOTH` and glibc `mallopt` is available;
        `[DEFAULT]` when `requested` is `BOTH` on a platform without `mallopt`;
        otherwise `[requested]`.
    """
    if requested == MemoryState.BOTH:
        return [MemoryState.DEFAULT, MemoryState.KEPT] if can_keep_memory() else [MemoryState.DEFAULT]
    return [requested]


def describe(state: MemoryState) -> str:
    """Return the short phrase a timing table heading uses for a memory state.

    Args:
        state: `MemoryState.DEFAULT` or `MemoryState.KEPT`.

    Returns:
        A short human-readable description of the allocator state.
    """
    if state == MemoryState.KEPT:
        return f"glibc memory kept (mallopt {KEEP_MMAP_THRESHOLD_MIB} MiB)"
    return "pages given back" if can_keep_memory() else "system allocator"
