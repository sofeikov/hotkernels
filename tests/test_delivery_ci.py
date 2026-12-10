"""Tests for delivery check sharding, memory-only mode, and scoped guard pages."""
from __future__ import annotations

import signal
import subprocess
import sys

import numpy as np
import pytest

from delivery import check as C
from delivery import guard_pages as GP

# Subprocess snippet that allocates an array inside guard_pages.active() and
# reads one byte past its end after restoring the default allocator, proving
# arrays keep the guard-page handler and still fault on overread.
_OVERREAD_PROGRAM = """
import ctypes
from pathlib import Path
import numpy as np
from delivery import guard_pages as GP

GP.load(Path({path!r}))
with GP.active():
    arr = np.zeros(17, dtype=np.uint8)
assert np._core.multiarray.get_handler_name() != GP.HANDLER_NAME
ctypes.c_uint8.from_address(arr.ctypes.data + arr.nbytes).value
"""


def test_parse_shard_valid() -> None:
    """Valid 1-based INDEX/TOTAL specs parse to (index, total)."""
    assert C.parse_shard("1/1") == (1, 1)
    assert C.parse_shard("1/3") == (1, 3)
    assert C.parse_shard("3/3") == (3, 3)
    assert C.parse_shard("2/12") == (2, 12)


@pytest.mark.parametrize("bad", ["", "1", "0/3", "4/3", "1/0", "-1/3", "1/3/1", "a/b"])
def test_parse_shard_rejects_invalid(bad: str) -> None:
    """Malformed or out-of-range shard specs raise ValueError."""
    with pytest.raises(ValueError):
        C.parse_shard(bad)


@pytest.mark.parametrize("total", [1, 2, 3, 4, 7])
def test_select_tasks_partitions_all_blocks_without_overlap(total: int) -> None:
    """Shards 1/N .. N/N form a disjoint partition of every (operation, inexact, block)."""
    work = [("argmax", False), ("clip", False), ("cumsum", True)]
    full = C._select_tasks(work, None)
    by_shard = [C._select_tasks(work, (index, total)) for index in range(1, total + 1)]
    combined = [task for part in by_shard for task in part]
    assert len(combined) == len(full)
    assert set(combined) == set(full)
    # Every shard receives nearly the same number of blocks (within 1).
    sizes = [len(part) for part in by_shard]
    assert max(sizes) - min(sizes) <= 1


def test_guard_pages_active_toggles_handler_and_catches_overread() -> None:
    """guard_pages.active() enables the handler only inside its block and still faults on overread."""
    module_path = GP.build()
    GP.load(module_path)
    default_name = np._core.multiarray.get_handler_name()
    assert default_name != GP.HANDLER_NAME
    with GP.active():
        assert np._core.multiarray.get_handler_name() == GP.HANDLER_NAME
        guarded = np.arange(16, dtype=np.float64)
    assert np._core.multiarray.get_handler_name() == default_name
    assert np.array_equal(guarded, np.arange(16, dtype=np.float64))

    proc = subprocess.run(
        [sys.executable, "-c", _OVERREAD_PROGRAM.format(path=str(module_path))],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode < 0
    assert -proc.returncode in (signal.SIGSEGV, signal.SIGBUS)
