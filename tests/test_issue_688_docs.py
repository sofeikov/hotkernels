"""Regression tests for GitHub issue #688 Bug 7 (documented `gather()` usage).

Under `hotkernels.fuse.enable()`, `fuse.BARE_ARRAYS = True` returns results
smaller than `fuse.MIN_ELEMENTS` (32,768) directly as plain `numpy.ndarray`s
with no wrapper overhead. Therefore, the documented quickstart examples use
`hotkernels.gather(w)[0]` (or real NumPy's `np.asarray(w)`), which work at
every array size, while `w.gather()` applies only to `LazyArray`s (arrays of
at least 32,768 elements, calls without `fuse.enable()`, or calls under
`get_lazy(strict=True)`).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels.lazy import fuse

# Large array size at or above `fuse.MIN_ELEMENTS` (32,768).
LARGE_N = 1_000_000
# Small array size below `fuse.MIN_ELEMENTS` (32,768).
SMALL_N = 1_000
# Scale factor used in the documented quickstart expression `weights - LR * gradient`.
LEARNING_RATE = 0.1


@pytest.fixture(autouse=True)
def _clean_fusion_state() -> Iterator[None]:
    """Reset fusion and installation state around every test."""
    fuse.disable()
    hotkernels.uninstall()
    yield
    fuse.disable()
    hotkernels.uninstall()


def _make_inputs(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic float64 inputs and their eager NumPy reference.

    Args:
        size: Number of elements in each array.

    Returns:
        Tuple `(weights, gradient, expected)` where
        `expected = weights - LEARNING_RATE * gradient`.
    """
    rng = np.random.default_rng(688)
    weights = rng.standard_normal(size)
    gradient = rng.standard_normal(size)
    expected = weights - LEARNING_RATE * gradient
    return weights, gradient, expected


@pytest.mark.parametrize("size", [LARGE_N, SMALL_N])
def test_fuse_enable_gather_and_asarray_work_at_every_size(size: int) -> None:
    """`hotkernels.gather(w)[0]` and `np.asarray(w)` work at large and small sizes."""
    assert fuse.enable()
    lnp = hotkernels.get_lazy()
    weights, gradient, expected = _make_inputs(size)

    w_for_gather = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    w_for_asarray = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    if size >= fuse.MIN_ELEMENTS:
        assert isinstance(w_for_gather, hotkernels.LazyArray)
    else:
        assert type(w_for_gather) is np.ndarray
        with pytest.raises(AttributeError):
            w_for_gather.gather()

    got_gather = hotkernels.gather(w_for_gather)[0]
    got_asarray = np.asarray(w_for_asarray)

    assert type(got_gather) is np.ndarray
    assert type(got_asarray) is np.ndarray
    np.testing.assert_array_equal(got_gather, expected)
    np.testing.assert_array_equal(got_asarray, expected)


def test_small_array_gather_method_without_fuse_enable() -> None:
    """Without `fuse.enable()`, `w.gather()` works on a 1,000-element `LazyArray`."""
    lnp = hotkernels.get_lazy()
    weights, gradient, expected = _make_inputs(SMALL_N)

    w = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    assert isinstance(w, hotkernels.LazyArray)

    got = w.gather()
    assert type(got) is np.ndarray
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("use_fuse", [False, True])
def test_small_array_gather_method_under_strict_lazy(use_fuse: bool) -> None:
    """Under `get_lazy(strict=True)`, `w.gather()` works on 1,000-element arrays.

    Args:
        use_fuse: Whether `fuse.enable()` is active for the test.
    """
    if use_fuse:
        assert fuse.enable()
    lnp = hotkernels.get_lazy(strict=True)
    weights, gradient, expected = _make_inputs(SMALL_N)

    w = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    assert isinstance(w, hotkernels.LazyArray)

    got = w.gather()
    assert type(got) is np.ndarray
    np.testing.assert_array_equal(got, expected)
