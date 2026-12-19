"""Tests for delivery check sharding, memory-only mode, and scoped guard pages."""
from __future__ import annotations

import importlib
import json
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import hotkernels
from hotkernels.environment import BINDING_MODULE

from delivery import check as C
from delivery import guard_pages as GP
from delivery import pytest_plugin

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


def test_guard_pages_is_loaded_tracks_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """`guard_pages.is_loaded()` reflects whether a module is currently loaded."""
    monkeypatch.setattr(GP, "_loaded", None)
    assert not GP.is_loaded()
    module_path = GP.build()
    GP.load(module_path)
    assert GP.is_loaded()


def test_binding_kernel_names_and_taken_at() -> None:
    """`binding.kernel_names()` and `binding.taken_at()` match `counters()[0]` and validate indices."""
    binding = importlib.import_module(BINDING_MODULE)
    names = binding.kernel_names()
    assert isinstance(names, tuple)
    assert len(names) > 0
    assert names == tuple(binding.counters()[0].keys())

    idx = names.index("argmax_f64")
    with hotkernels.enabled():
        before = binding.taken_at((idx,))
        np.argmax(np.arange(100, dtype=np.float64))
        after = binding.taken_at((idx,))
    assert len(before) == 1 and len(after) == 1
    assert after[0] == before[0] + 1

    with pytest.raises(TypeError):
        binding.taken_at([idx])
    with pytest.raises(IndexError):
        binding.taken_at((-1,))
    with pytest.raises(IndexError):
        binding.taken_at((len(names),))


def test_describe_preserves_exact_semantics() -> None:
    """`describe()` distinguishes signed zeros, NaN payloads, flags, dtypes, shapes, and masked arrays."""
    # Small (<= _INLINE_BYTES) and large (> _INLINE_BYTES) arrays.
    pos_small = np.array([0.0, 1.0], dtype=np.float64)
    neg_small = np.array([-0.0, 1.0], dtype=np.float64)
    assert C.describe(pos_small) != C.describe(neg_small)
    assert C.describe(pos_small) == C.describe(pos_small.copy())

    pos_large = np.zeros(32, dtype=np.float64)
    neg_large = pos_large.copy()
    neg_large[17] = -0.0
    assert C.describe(pos_large) != C.describe(neg_large)
    assert C.describe(pos_large) == C.describe(pos_large.copy())

    # Distinct quiet NaN payloads.
    nan_a = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)
    nan_b = np.frombuffer(np.uint64(0x7FF8000000000002).tobytes(), dtype=np.float64)
    assert C.describe(nan_a) != C.describe(nan_b)

    # 0-d, non-contiguous 2-d, float16, complex128.
    assert C.describe(np.array(3.5, dtype=np.float16)) == C.describe(np.array(3.5, dtype=np.float16))
    mat = np.arange(20, dtype=np.complex128).reshape(4, 5)
    assert C.describe(mat.T) == C.describe(mat.T.copy(order="F"))
    assert C.describe(mat.T) != C.describe(np.ascontiguousarray(mat.T))

    # Scalars preserve exact bit pattern.
    assert C.describe(np.float64(0.0)) != C.describe(np.float64(-0.0))
    assert C.describe(np.int32(7)) != C.describe(np.int64(7))

    # Masked arrays include mask.
    masked_a = np.ma.array([1.0, 2.0], mask=[False, True])
    masked_b = np.ma.array([1.0, 2.0], mask=[False, False])
    assert C.describe(masked_a) != C.describe(masked_b)

    # 0-d and 1-d longdouble / clongdouble (exercises x87 ravel+view path on Linux).
    for dt in (np.longdouble, np.clongdouble):
        zero_d = np.array(1.5, dtype=dt)
        one_d = np.array([1.5, 2.5], dtype=dt)
        assert C.describe(zero_d) == C.describe(zero_d.copy())
        assert C.describe(one_d) == C.describe(one_d.copy())
        assert C.describe(zero_d) != C.describe(np.array(2.5, dtype=dt))


def test_cases_template_cache_returns_isolated_writable_copies() -> None:
    """Cached `values()` and `_table()` templates stay deterministic and isolated from caller mutation."""
    from delivery import cases as DC

    first = DC.values("f64", 16, "random", 0, "x")
    assert first.flags.writeable
    expected = first.copy()
    first[:] = -999.0
    second = DC.values("f64", 16, "random", 0, "x")
    assert np.array_equal(second, expected)
    assert second is not first

    t1 = DC._table(16, "random", "f64")
    assert t1.flags.writeable
    t_expected = t1.copy()
    t1[:] = 123.0
    t2 = DC._table(16, "random", "f64")
    assert np.array_equal(t2, t_expected)
    assert t2 is not t1


def test_pytest_plugin_skips_write_on_xdist_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under pytest-xdist, worker processes must not overwrite the controller's outcome JSON."""
    out = tmp_path / "outcomes.json"
    monkeypatch.setenv(pytest_plugin.OUTCOMES_VARIABLE, str(out))
    monkeypatch.setattr(pytest_plugin, "_outcomes", {"test_a": "call:passed"})

    worker_session = SimpleNamespace(config=SimpleNamespace(workerinput={"workerid": "gw0"}))
    pytest_plugin.pytest_sessionfinish(worker_session, 0)
    assert not out.exists()

    controller_session = SimpleNamespace(config=SimpleNamespace())
    pytest_plugin.pytest_sessionfinish(controller_session, 0)
    assert json.loads(out.read_text()) == {"test_a": "call:passed"}
