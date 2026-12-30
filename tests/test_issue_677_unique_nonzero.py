"""Regression tests for GitHub issue #677 Bugs 6 and 7 (`np.unique` cardinality gate and 2-D `np.nonzero`).

Covers:
1. Bug 6: Wide-range integer `np.unique(x)` and `np.unique(x, return_counts=True)` on
   low-cardinality inputs (~20-1000 distinct values with wide outliers) must route to
   NumPy instead of `unique_radix_*`, while high-cardinality wide-range inputs
   (`n >= UNIQUE_RADIX_MIN_N`) continue to use `unique_radix_*` with exact results.
2. Bug 7: 2-D boolean `np.nonzero(mask)` and `np.where(mask)` must allocate peak memory
   proportional to the final `(count, 2)` result (~1x, not ~2x), handle edge-case
   shapes (empty, 1-row, 1-column, wide rows exceeding the band limit, dirty bytes),
   preserve exact `(count, 2)` view semantics, and remain memory-safe under concurrent
   mutation of the mask.
"""
from __future__ import annotations

import resource
import subprocess
import sys
import textwrap
import threading
import time
from typing import Iterator

import numpy as np
import pytest

import hotkernels

# Constants mirroring `UNIQUE_RADIX_*` in `hotkernels/src/hotkernels/_binding/hook_function.c`.
UNIQUE_RADIX_MIN_N = 256
UNIQUE_RADIX_SAMPLE = 256
UNIQUE_RADIX_MIN_DISTINCT = 248
# Band width constant mirroring `NONZERO_2D_BAND_ELEMS` in `hook_method.c`.
NONZERO_2D_BAND_ELEMS = 2048
# Element count used for Bug 6 #677 reproducer and cardinality sweeps.
UNIQUE_REPRO_N = 1_000_000
# Wide negative outlier matching the Bug 6 reproducer in issue #677.
UNIQUE_OUTLIER = -999_999_999
# Small share of elements replaced with `UNIQUE_OUTLIER` in the Bug 6 reproducer.
UNIQUE_OUTLIER_PROB = 0.02
# Side length of the Bug 7 #677 reproducer mask (4000 x 4000 booleans).
RSS_MASK_SIDE = 4000
# True fraction of the Bug 7 #677 reproducer mask (95% True).
RSS_MASK_PROB = 0.95
# Upper bound on `ru_maxrss` delta relative to final output bytes for Bug 7.
# Before the fix this ratio was ~2.0x; after the fix it is ~1.0x.
RSS_MAX_RATIO = 1.35
# Duration in seconds for the concurrent mask mutation stress test.
MUTATION_DURATION_S = 0.35
# Shape for the concurrent mutation stress test (multiple row bands).
MUTATION_SHAPE = (500, 100)
# Fixed seed for deterministic test generation.
SEED = 677


@pytest.fixture(autouse=True)
def _clean_hotkernels() -> Iterator[None]:
    """Ensure hotkernels is uninstalled before and after every test.

    Yields:
        Control to the test body with hotkernels uninstalled on entry.
    """
    hotkernels.uninstall()
    try:
        yield
    finally:
        hotkernels.uninstall()


def _taken_map() -> dict[str, int]:
    """Return a mapping of kernel name to recorded call count from `hotkernels.report()`.

    Returns:
        Dictionary mapping each kernel or builtin loop name to its `calls` count.
    """
    return {kernel.name: int(kernel.calls) for kernel in hotkernels.report().kernels}


def _taken_count(kernel_name: str) -> int:
    """Return how many calls `kernel_name` handled in the current report.

    Args:
        kernel_name: Name of the kernel or builtin loop in `hotkernels.report()`.

    Returns:
        Recorded call count for `kernel_name`, or 0 if not present.
    """
    return _taken_map().get(kernel_name, 0)


def _assert_unique_matches(
    x: np.ndarray,
    return_index: bool = False,
    return_inverse: bool = False,
    return_counts: bool = False,
) -> dict[str, int]:
    """Compare `np.unique` with and without hotkernels and return taken counts.

    Args:
        x: Input integer array.
        return_index: Whether to request first-occurrence indices.
        return_inverse: Whether to request inverse reconstruction indices.
        return_counts: Whether to request value counts.

    Returns:
        Mapping of kernel names to calls taken during the hotkernels run.
    """
    hotkernels.uninstall()
    expected = np.unique(
        x,
        return_index=return_index,
        return_inverse=return_inverse,
        return_counts=return_counts,
    )
    hotkernels.install()
    got = np.unique(
        x,
        return_index=return_index,
        return_inverse=return_inverse,
        return_counts=return_counts,
    )
    taken = _taken_map()
    hotkernels.uninstall()
    if isinstance(expected, tuple):
        assert isinstance(got, tuple)
        assert len(got) == len(expected)
        for exp_arr, got_arr in zip(expected, got, strict=True):
            assert got_arr.dtype == exp_arr.dtype
            assert got_arr.shape == exp_arr.shape
            assert np.array_equal(got_arr, exp_arr)
    else:
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert np.array_equal(got, expected)
    return taken


def _assert_nonzero_2d_matches(mask: np.ndarray, use_where: bool = False) -> None:
    """Assert `np.nonzero(mask)` (or `np.where(mask)`) matches NumPy exactly.

    Args:
        mask: Two-dimensional boolean array.
        use_where: If True, call `np.where(mask)` instead of `np.nonzero(mask)`.
    """
    fn = np.where if use_where else np.nonzero
    hotkernels.uninstall()
    exp_r, exp_c = fn(mask)
    hotkernels.install()
    got_r, got_c = fn(mask)
    taken = _taken_count("nonzero_2d_bool")
    hotkernels.uninstall()
    assert taken >= 1
    assert got_r.dtype == np.intp
    assert got_c.dtype == np.intp
    assert got_r.shape == exp_r.shape
    assert got_c.shape == exp_c.shape
    assert np.array_equal(got_r, exp_r)
    assert np.array_equal(got_c, exp_c)
    assert got_r.base is got_c.base
    assert got_r.base is not None
    assert got_r.base.shape == (exp_r.size, 2)


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
@pytest.mark.parametrize("return_counts", [False, True])
def test_unique_bug6_reproducer_declines_radix(dtype: type, return_counts: bool) -> None:
    """Verify the exact #677 Bug 6 reproducer declines `unique_radix_*` to NumPy.

    Args:
        dtype: Integer element type (`np.int64` or `np.int32`).
        return_counts: Whether to pass `return_counts=True`.
    """
    rng = np.random.default_rng(SEED)
    x = np.where(
        rng.random(UNIQUE_REPRO_N) < UNIQUE_OUTLIER_PROB,
        UNIQUE_OUTLIER,
        rng.integers(0, 100, UNIQUE_REPRO_N),
    ).astype(dtype)
    taken = _assert_unique_matches(x, return_counts=return_counts)
    suffix = "i32" if dtype is np.int32 else "i64"
    assert taken.get(f"unique_radix_{suffix}", 0) == 0


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
@pytest.mark.parametrize("cardinality", [20, 50, 100, 300, 1000])
@pytest.mark.parametrize("return_counts", [False, True])
def test_unique_low_cardinality_wide_range_declines_radix(
    dtype: type,
    cardinality: int,
    return_counts: bool,
) -> None:
    """Verify wide-range arrays with 20-1000 distinct values go to NumPy.

    Args:
        dtype: Integer element type (`np.int64` or `np.int32`).
        cardinality: Number of distinct base values before adding the outlier.
        return_counts: Whether to pass `return_counts=True`.
    """
    rng = np.random.default_rng(SEED + cardinality)
    x = rng.integers(0, cardinality, UNIQUE_REPRO_N, dtype=dtype)
    x[0] = UNIQUE_OUTLIER
    taken = _assert_unique_matches(x, return_counts=return_counts)
    suffix = "i32" if dtype is np.int32 else "i64"
    assert taken.get(f"unique_radix_{suffix}", 0) == 0


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
@pytest.mark.parametrize("n", [UNIQUE_RADIX_MIN_N, 1_000, 10_000, 100_000])
def test_unique_high_cardinality_wide_range_takes_radix(dtype: type, n: int) -> None:
    """Verify high-cardinality wide-range arrays still use `unique_radix_*`.

    Args:
        dtype: Integer element type (`np.int64` or `np.int32`).
        n: Array length (`>= UNIQUE_RADIX_MIN_N`).
    """
    rng = np.random.default_rng(SEED + n)
    info = np.iinfo(dtype)
    x = rng.integers(info.min, info.max, n, dtype=dtype, endpoint=True)
    taken = _assert_unique_matches(x)
    suffix = "i32" if dtype is np.int32 else "i64"
    assert taken.get(f"unique_radix_{suffix}", 0) == 1


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
def test_unique_sample_threshold_boundary(dtype: type) -> None:
    """Verify exact boundary behavior at `UNIQUE_RADIX_MIN_DISTINCT` and `UNIQUE_RADIX_MIN_N`.

    Args:
        dtype: Integer element type (`np.int64` or `np.int32`).
    """
    info = np.iinfo(dtype)
    suffix = "i32" if dtype is np.int32 else "i64"
    # Spread values across full range so narrow-range kernel never triggers.
    step = (int(info.max) - int(info.min)) // UNIQUE_RADIX_SAMPLE
    palette = np.array([int(info.min) + k * step for k in range(UNIQUE_RADIX_SAMPLE)], dtype=dtype)
    palette[0] = info.min
    palette[1] = 0
    palette[-1] = info.max

    # Below UNIQUE_RADIX_MIN_N: always declined.
    below_min = palette[: UNIQUE_RADIX_MIN_N - 1].copy()
    assert _assert_unique_matches(below_min).get(f"unique_radix_{suffix}", 0) == 0

    # Exactly UNIQUE_RADIX_MIN_DISTINCT distinct values in 256 samples: taken.
    at_threshold = palette.copy()
    at_threshold[UNIQUE_RADIX_MIN_DISTINCT:] = palette[1]
    assert _assert_unique_matches(at_threshold).get(f"unique_radix_{suffix}", 0) == 1

    # One below UNIQUE_RADIX_MIN_DISTINCT distinct values: declined.
    below_threshold = palette.copy()
    below_threshold[UNIQUE_RADIX_MIN_DISTINCT - 1 :] = palette[1]
    assert _assert_unique_matches(below_threshold).get(f"unique_radix_{suffix}", 0) == 0

    # return_index / return_inverse still use radix even with low cardinality.
    taken_parts = _assert_unique_matches(below_threshold, return_index=True, return_inverse=True, return_counts=True)
    assert taken_parts.get(f"unique_radix_{suffix}", 0) == 1


@pytest.mark.parametrize(
    "shape",
    [
        (0, 0),
        (0, 5),
        (5, 0),
        (1, 1),
        (1, 50),
        (1, 128),
        (1, 129),
        (1, NONZERO_2D_BAND_ELEMS - 1),
        (1, NONZERO_2D_BAND_ELEMS),
        (1, NONZERO_2D_BAND_ELEMS + 1),
        (1, NONZERO_2D_BAND_ELEMS * 3 + 17),
        (2, NONZERO_2D_BAND_ELEMS),
        (2, NONZERO_2D_BAND_ELEMS + 1),
        (5, NONZERO_2D_BAND_ELEMS + 500),
        (10_000, 1),
        (100, 22),
        (250, 33),
        (8, 16),
        (9, 15),
    ],
)
@pytest.mark.parametrize("density", [0.0, 0.05, 0.5, 1.0])
def test_nonzero_2d_edge_shapes_and_densities(shape: tuple[int, int], density: float) -> None:
    """Verify `np.nonzero` and `np.where` on 2-D bool masks across shapes and densities.

    Args:
        shape: Two-dimensional mask shape `(rows, cols)`.
        density: Fraction of elements set to True (`0.0` to `1.0`).
    """
    rng = np.random.default_rng(SEED + shape[0] * 31 + shape[1])
    if density == 0.0:
        mask = np.zeros(shape, dtype=bool)
    elif density == 1.0:
        mask = np.ones(shape, dtype=bool)
    else:
        mask = rng.random(shape) < density
    _assert_nonzero_2d_matches(mask, use_where=False)
    _assert_nonzero_2d_matches(mask, use_where=True)


def test_nonzero_2d_dirty_bytes() -> None:
    """Verify 2-D `np.nonzero` matches NumPy when mask holds non-canonical bool bytes."""
    raw = np.zeros((300, 200), dtype=np.uint8)
    raw[::3, ::5] = 2
    raw[1::7, 2::11] = 255
    raw[2::13, 3::17] = 1
    mask = raw.view(bool)
    hotkernels.uninstall()
    exp_r, exp_c = np.nonzero(mask)
    hotkernels.install()
    got_r, got_c = np.nonzero(mask)
    hotkernels.uninstall()
    assert np.array_equal(got_r, exp_r)
    assert np.array_equal(got_c, exp_c)


def test_nonzero_2d_peak_rss_matches_numpy() -> None:
    """Verify the #677 Bug 7 reproducer does not allocate a 2x scratch buffer."""
    script = textwrap.dedent(
        f"""
        import resource, sys, numpy as np, hotkernels
        hotkernels.install()
        rng = np.random.default_rng(0)
        valid = np.empty(({RSS_MASK_SIDE}, {RSS_MASK_SIDE}), dtype=bool)
        for i in range({RSS_MASK_SIDE}):
            valid[i] = rng.random({RSS_MASK_SIDE}) < {RSS_MASK_PROB}
        scale = 1 if sys.platform == "darwin" else 1024
        r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
        rows, cols = np.nonzero(valid)
        r1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
        out_bytes = rows.base.nbytes
        delta = r1 - r0
        taken = sum(k.calls for k in hotkernels.report().kernels if k.name == "nonzero_2d_bool")
        print(f"{{delta}} {{out_bytes}} {{taken}}")
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
    delta_str, out_str, taken_str = proc.stdout.strip().split()
    delta = int(delta_str)
    out_bytes = int(out_str)
    assert int(taken_str) == 1
    assert out_bytes > 0
    assert delta <= int(out_bytes * RSS_MAX_RATIO), (
        f"nonzero_2d peak RSS delta {delta} exceeded {RSS_MAX_RATIO}x output size {out_bytes}"
    )


def test_nonzero_2d_concurrent_mutation_bounds() -> None:
    """Verify concurrent dirty-byte mutations to a 2-D mask stay safe and in bounds.

    Toggles selected True bytes between canonical ``1`` and non-canonical ``7``
    so the True count stays invariant even if a call declines to NumPy's
    ``PyArray_Nonzero`` (which itself overflows its output buffer if the True
    count grows between its own count and fill passes).
    """
    rng = np.random.default_rng(SEED)
    mask = rng.random(MUTATION_SHAPE) < 0.5
    true_rows, true_cols = np.nonzero(mask)
    sample_r = true_rows[::10]
    sample_c = true_cols[::10]
    stop = threading.Event()
    errors: list[BaseException] = []

    def mutate() -> None:
        """Continuously toggle True bytes between 1 and 7 across multiple row bands."""
        raw = mask.view(np.uint8)
        dirty = False
        while not stop.is_set():
            try:
                dirty = not dirty
                raw[sample_r, sample_c] = 7 if dirty else 1
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                errors.append(exc)
                return

    hotkernels.install()
    worker = threading.Thread(target=mutate)
    worker.start()
    try:
        deadline = time.monotonic() + MUTATION_DURATION_S
        nrows, ncols = MUTATION_SHAPE
        while time.monotonic() < deadline:
            rows, cols = np.nonzero(mask)
            assert rows.shape == cols.shape
            assert rows.size == true_rows.size
            if rows.size > 0:
                assert int(rows.min()) >= 0
                assert int(rows.max()) < nrows
                assert int(cols.min()) >= 0
                assert int(cols.max()) < ncols
    finally:
        stop.set()
        worker.join(timeout=5.0)
        hotkernels.uninstall()
    assert not errors
