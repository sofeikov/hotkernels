"""Convergence of counted-loop replay with large lazy array inputs (#547)."""
from __future__ import annotations

import gc
import sys
import warnings

import numpy as np
import pytest

import hotkernels
from prototypes.lazy import array, fuse, get_lazy, replay
from prototypes.lazy.programs import corpus

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="lazy-input replay convergence needs a CPython 3.12-3.14 GIL build",
)


def _same_bits(actual: object, expected: object) -> bool:
    """Compare nested arrays and scalars bit-for-bit.

    Args:
        actual: Value from the lazy/replay path.
        expected: Value from plain NumPy.

    Returns:
        True when types, sizes, dtypes and bytes match.
    """
    if isinstance(expected, np.ndarray):
        return (isinstance(actual, np.ndarray) and actual.shape == expected.shape
                and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes())
    if isinstance(expected, tuple):
        return (isinstance(actual, tuple) and len(actual) == len(expected)
                and all(_same_bits(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, np.generic):
        return (type(actual) is type(expected)
                and np.asarray(actual).tobytes() == np.asarray(expected).tobytes())
    return type(actual) is type(expected) and actual == expected


def _scaled_loop(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Counted elementwise loop over a vector.

    Args:
        x: Input vector.
        out: Output vector.

    Returns:
        `out`.
    """
    for i in range(x.shape[0]):
        out[i] = x[i] * 2.0 + 1.0
    return out


def _pending_sum(x: np.ndarray) -> float:
    """Counted scalar sum over a vector.

    Args:
        x: Input vector.

    Returns:
        Sum as a Python float.
    """
    total = 0.0
    for i in range(x.shape[0]):
        total = total + x[i]
    return float(total)


def test_replay_accepts_lazy_leaf_array_input_above_at_once_below() -> None:
    """A large lazy leaf argument replays a counted loop without materializing intermediates."""
    n = 40_000
    x = np.linspace(0.1, 2.0, n)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            lazy_x = lazy_np.asarray(x)
            assert isinstance(lazy_x, array.LazyArray)
            out = np.zeros(n)
            expected = _scaled_loop(x, np.zeros(n))
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(4):
                        got = _scaled_loop(lazy_x, out)
                st = replay.stats()
            finally:
                replay.disable()
        assert st["hits"] >= 1 and st["tapes_compiled"] == 1
        assert _same_bits(got, expected)
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


def test_replay_rejects_pending_lazy_array_and_falls_back_exact() -> None:
    """A pending lazy argument is not forced; replay leaves it to the safe lazy path."""
    x = np.linspace(0.1, 2.0, 40_000)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            pending = lazy_np.asarray(x) * 1.0
            assert isinstance(pending, array.LazyArray)
            assert replay._replay_input_array(pending) is None
            expected = _pending_sum(x)
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    got = _pending_sum(pending)
                st = replay.stats()
            finally:
                replay.disable()
        assert st["hits"] == 0
        assert _same_bits(got, expected)
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


def test_make_decision_large_replays_through_lazy_input() -> None:
    """`make_decision` large reaches its counted-loop tape through the lazy leaf input."""
    program = corpus.by_name(["make_decision"])[0]
    inputs = program.make("large")
    expected = program.run(np, inputs)
    expected = tuple(np.asarray(value) for value in expected)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(4):
                        got = array.gather(*program.run(lazy_np, inputs))
                st = replay.stats()
            finally:
                replay.disable()
        assert st["hits"] >= 1 and st["tapes_compiled"] == 1
        assert _same_bits(tuple(got), expected)
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


def test_lazy_leaf_replay_does_not_retain_input_references() -> None:
    """Compiled lazy-leaf tapes release extracted input array references after each call."""
    n = 40_000
    x = np.linspace(0.1, 2.0, n)
    base_rc = sys.getrefcount(x)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            lazy_x = lazy_np.asarray(x)
            out = np.zeros(n)
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(4):
                        _scaled_loop(lazy_x, out)
                assert replay.stats()["hits"] >= 1
                del lazy_x
                gc.collect()
                assert sys.getrefcount(x) == base_rc
            finally:
                replay.disable()
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


def test_lazy_array_c_extraction_direct_held_and_plain_fallback() -> None:
    """C `IN_LAZY_ARRAY` extracts direct-held `LazyArray`s and `ndarray`s without leaking refs."""
    n = 40_000
    x = np.linspace(0.1, 2.0, n)
    base_rc = sys.getrefcount(x)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            leaf = lazy_np.asarray(x)
            # Construct a direct-ndarray `_held` LazyArray (matching C core's VALUED form).
            direct_lazy = array.LazyArray.__new__(array.LazyArray)
            direct_lazy._held = x
            direct_lazy._steps = ()
            direct_lazy._seen = None
            pending = leaf * 1.0
            out = np.zeros(n)
            expected = _scaled_loop(x, np.zeros(n))

            replay.clear()
            replay.enable(warmup=1)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _assert_bit_exact_arr = _scaled_loop(leaf, out)
                    assert _same_bits(_assert_bit_exact_arr, expected)
                    # Hit via Cell-backed LazyArray, direct-held LazyArray, and plain ndarray.
                    assert _same_bits(_scaled_loop(leaf, out), expected)
                    assert _same_bits(_scaled_loop(direct_lazy, out), expected)
                    assert _same_bits(_scaled_loop(x, out), expected)
                    st_before_pending = replay.stats()
                    assert st_before_pending["hits"] >= 3
                    assert st_before_pending["tapes_compiled"] == 1
                    # Pending LazyArray must be rejected cleanly without executing tape or crash.
                    got_pending = _scaled_loop(pending, np.zeros(n))
                    assert _same_bits(got_pending, expected)
                del leaf, direct_lazy, pending, _assert_bit_exact_arr, got_pending
                gc.collect()
                assert sys.getrefcount(x) == base_rc
            finally:
                replay.disable()
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()
