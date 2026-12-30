"""Regression tests for GitHub issue #677 performance and memory fixes.

Covers:
1. Bug 1 (`reduce_axis.c`): `sum`, `mean`, `var`, and `std` along axis 0 (and
   general contiguous axes) on narrow and wide tables with `threads=1, 2, 4`,
   verifying bit-identical results to NumPy including NaN, Inf, overflow,
   subnormal, empty, and odd-width cases.
2. Bug 2 (`sort_stable.c`): local-jitter detection in `hk_stable_look_spread`
   for `argsort(kind="stable")`, `sort(kind="stable")`, `x.sort(kind="stable")`,
   default `argsort()`, and `np.lexsort` across jittered, reverse-jittered,
   sorted, reverse-sorted, partially sorted, shuffled-runs, swapped, and
   uniformly shuffled arrays.
3. Bug 5 (`hotkernels/__init__.py`): lazy PEP 562 loading of `replay` and
   `lazy` so plain `import hotkernels` and the default `install()` /
   `report()` / `uninstall()` lifecycle do not import them.
4. Bug 6 (`hook_function.c`): wide-range integer `np.unique(x)` and
   `np.unique(x, return_counts=True)` on low-cardinality inputs route to NumPy
   instead of `unique_radix_*`, while high-cardinality wide-range inputs
   continue to use `unique_radix_*` with exact results.
5. Bug 7 (`hook_method.c`): 2-D boolean `np.nonzero(mask)` and `np.where(mask)`
   allocate peak memory proportional to the final `(count, 2)` result (~1x),
   handle edge-case shapes and dirty bytes, preserve exact view semantics, and
   stay safe under concurrent mutation.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from typing import Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels import _binding, environment

# Thread counts checked for multi-threaded axis reduction parity.
THREAD_COUNTS = (1, 2, 4)
# Low parallel dispatch threshold so modest test shapes exercise worker paths.
LOW_PAR_THRESHOLD = 128
# Row count for the narrow-table axis=0 matrix used across column sweeps.
SWEEP_ROWS = 512
# Column widths spanning narrow (<=64), boundary, wide, and odd shapes.
SWEEP_COLS = (1, 2, 4, 8, 10, 16, 32, 48, 64, 65, 96, 128, 129, 256, 257)
# Sample array length well above STABLE_LOCAL_WINDOWS * STABLE_LOCAL_WINDOW (4096).
SORT_N = 20_000
# Sizes straddling the single-window / multi-window boundary in stable_local_*.
SORT_BOUNDARY_SIZES = (256, 1024, 4096, 4097, SORT_N)
# Standard deviation of local clock jitter expected to route to NumPy timsort.
JITTER_SMALL = 0.3
# Larger local jitter still globally ascending.
JITTER_MEDIUM = 2.0
# Number of shuffled sorted runs for verifying global-order rejection.
SHUFFLED_RUN_COUNT = 100
# Fraction of random pairwise swaps for verifying long-range inversion rejection.
SWAP_FRACTION = 0.01

# Subprocess timeout in seconds for isolated import checks.
SUBPROCESS_TIMEOUT_S = 30
# Public names lazily re-exported from `hotkernels.lazy`.
LAZY_EXPORTS = (
    "LazyArray",
    "NotGathered",
    "explain",
    "fuse",
    "gather",
    "get_lazy",
    "lazy_report",
    "record_graphs",
)
# Modules that must not be imported during a plain `import hotkernels`.
IMPORT_FORBIDDEN_MODULES = (
    "hotkernels.replay",
    "hotkernels.lazy",
    "hotkernels._pool",
    "shaperules",
    "numpy.random",
)
# Modules that must not be imported during the default `install()` / `report()` / `uninstall()` lifecycle.
# (`install()` legitimately loads `hotkernels._pool` for eager threading and `numpy.random` for self-test probes.)
LIFECYCLE_FORBIDDEN_MODULES = (
    "hotkernels.replay",
    "hotkernels.lazy",
    "shaperules",
)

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


def _assert_bits_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two arrays or scalars match in shape, dtype, and raw bytes.

    Args:
        actual: Result produced with hotkernels installed.
        expected: Reference result produced by plain NumPy.
    """
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape
    assert a.dtype == e.dtype
    assert a.tobytes() == e.tobytes()


def _kernel_hits(report_obj: hotkernels.Report, *names: str) -> int:
    """Sum the taken-call counts for the named kernels in a report.

    Args:
        report_obj: Report returned by `hotkernels.report()`.
        *names: Kernel names as recorded in `report_obj.kernels`.

    Returns:
        Total number of calls served by the named kernels.
    """
    return sum(entry.calls for entry in report_obj.kernels if entry.name in names)


def _run_python(script: str) -> subprocess.CompletedProcess[str]:
    """Run a Python snippet in a clean subprocess.

    Args:
        script: Python source code to execute via `python -c`.

    Returns:
        The completed subprocess result.
    """
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )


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


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Reset installation and parallel threshold around every test.

    Yields:
        Control to the test body with hotkernels uninstalled and default threshold set.
    """
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported on this platform")
    hotkernels.uninstall()
    _binding.set_parallel_threshold(0)
    try:
        yield
    finally:
        _binding.set_parallel_threshold(0)
        hotkernels.uninstall()


# ---------------------------------------------------------------------------
# Bug 1: narrow-table axis=0 reductions with threads=N
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("cols", SWEEP_COLS)
@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_axis0_reductions_bit_exact_across_widths(
    dtype: type,
    cols: int,
    threads: int,
) -> None:
    """Verify `sum`/`mean`/`var`/`std` along axis=0 match NumPy bit-for-bit.

    Args:
        dtype: Floating-point element type (`np.float64` or `np.float32`).
        cols: Number of columns in the `(SWEEP_ROWS, cols)` test array.
        threads: Number of worker threads passed to `hotkernels.install()`.
    """
    rng = np.random.default_rng(1000 + cols)
    x = rng.standard_normal((SWEEP_ROWS, cols)).astype(dtype)
    ops = (
        lambda a: np.sum(a, axis=0),
        lambda a: np.mean(a, axis=0),
        lambda a: np.var(a, axis=0),
        lambda a: np.std(a, axis=0),
        lambda a: np.std(a, axis=0, ddof=1),
        lambda a: np.mean(a, axis=0, keepdims=True),
    )

    refs = [op(x) for op in ops]
    _binding.set_parallel_threshold(LOW_PAR_THRESHOLD)
    hotkernels.install(threads=threads)
    for op, ref in zip(ops, refs):
        _assert_bits_equal(op(x), ref)


def test_axis_reductions_real_threshold_and_3d_narrow_inner() -> None:
    """Verify real-threshold `(100_000, 10)` axis=0 and 3D narrow-inner reductions."""
    rng = np.random.default_rng(42)
    x2d = rng.random((100_000, 10))
    x3d = rng.random((5, 300, 10))
    ops2d = (
        lambda a: a.sum(axis=0),
        lambda a: a.mean(axis=0),
        lambda a: a.var(axis=0),
        lambda a: a.std(axis=0),
    )
    refs2d = [op(x2d) for op in ops2d]
    refs3d = [
        np.sum(x3d, axis=1),
        np.mean(x3d, axis=1),
        np.var(x3d, axis=1),
        np.std(x3d, axis=1),
    ]

    for threads in THREAD_COUNTS:
        hotkernels.install(threads=threads)
        for op, ref in zip(ops2d, refs2d):
            _assert_bits_equal(op(x2d), ref)
        for got, ref in zip(
            (np.sum(x3d, axis=1), np.mean(x3d, axis=1), np.var(x3d, axis=1), np.std(x3d, axis=1)),
            refs3d,
        ):
            _assert_bits_equal(got, ref)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_axis0_reductions_special_values_and_empty(threads: int) -> None:
    """Verify NaN, Inf, overflow, subnormal, and zero-row fallback parity.

    Args:
        threads: Number of worker threads passed to `hotkernels.install()`.
    """
    rng = np.random.default_rng(7)
    _binding.set_parallel_threshold(LOW_PAR_THRESHOLD)

    # Late-column NaN must roll back cleanly to NumPy.
    nan_arr = rng.standard_normal((256, 130))
    nan_arr[-1, -1] = np.nan
    # Overflow in late column must raise when errstate requires it.
    over_arr = rng.standard_normal((256, 130))
    over_arr[-1, -1] = 1e308
    over_arr[-2, -1] = 1e308
    # Subnormal output division must fall back cleanly.
    sub_arr = np.full((256, 10), 1e-309, dtype=np.float64)
    # Empty reduction axis (mid == 0).
    empty_rows = np.empty((0, 10), dtype=np.float64)

    hotkernels.uninstall()
    ref_nan = [
        np.sum(nan_arr, axis=0),
        np.mean(nan_arr, axis=0),
        np.var(nan_arr, axis=0),
        np.std(nan_arr, axis=0),
    ]
    ref_sub = np.mean(sub_arr, axis=0)
    ref_empty = np.sum(empty_rows, axis=0)

    hotkernels.install(threads=threads)
    for got, ref in zip(
        (
            np.sum(nan_arr, axis=0),
            np.mean(nan_arr, axis=0),
            np.var(nan_arr, axis=0),
            np.std(nan_arr, axis=0),
        ),
        ref_nan,
    ):
        _assert_bits_equal(got, ref)
    _assert_bits_equal(np.mean(sub_arr, axis=0), ref_sub)
    _assert_bits_equal(np.sum(empty_rows, axis=0), ref_empty)
    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError):
            np.sum(over_arr, axis=0)


# ---------------------------------------------------------------------------
# Bug 2: stable sort/argsort/lexsort local-jitter detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", SORT_BOUNDARY_SIZES)
@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.float32, np.int32])
def test_stable_sort_bit_exact_on_jitter_and_order_shapes(n: int, dtype: type) -> None:
    """Verify stable argsort, sort, in-place sort, and lexsort match NumPy bit-for-bit.

    Args:
        n: Array length spanning single-window and multi-window regimes.
        dtype: Numeric element type to test.
    """
    rng = np.random.default_rng(200 + n)
    base = np.arange(n, dtype=np.float64)
    is_float = np.issubdtype(dtype, np.floating)

    def convert(values: np.ndarray) -> np.ndarray:
        """Convert float values to the parametrized array dtype."""
        return values.astype(dtype) if is_float else np.rint(values).astype(dtype)

    arrays = [
        convert(base + rng.normal(0.0, JITTER_SMALL, n)),
        convert(base + rng.normal(0.0, JITTER_MEDIUM, n)),
        convert(base),
        convert(base[::-1]),
        convert(base[::-1] + rng.normal(0.0, JITTER_SMALL, n)),
        convert(np.concatenate([base[: n - max(1, n // 100)], rng.random(max(1, n // 100)) * n])),
        convert(np.concatenate([base[: n - max(1, n // 10)], rng.random(max(1, n // 10)) * n])),
        convert(rng.permutation(base)),
    ]
    sec_ordered = np.arange(n, dtype=np.float64)
    sec_random = rng.random(n)

    refs = []
    for arr in arrays:
        refs.append(
            (
                np.argsort(arr, kind="stable"),
                np.sort(arr, kind="stable"),
                np.lexsort((arr,)),
                np.lexsort((sec_ordered, arr)),
                np.lexsort((sec_random, arr)),
            )
        )

    _binding.set_parallel_threshold(LOW_PAR_THRESHOLD)
    hotkernels.install(threads=4)
    for arr, (ref_as, ref_s, ref_l1, ref_lo, ref_lr) in zip(arrays, refs):
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)
        inplace = arr.copy()
        inplace.sort(kind="stable")
        _assert_bits_equal(inplace, ref_s)
        _assert_bits_equal(np.lexsort((arr,)), ref_l1)
        _assert_bits_equal(np.lexsort((sec_ordered, arr)), ref_lo)
        _assert_bits_equal(np.lexsort((sec_random, arr)), ref_lr)


@pytest.mark.parametrize("dtype,kernel_prefix", [(np.float64, "f64"), (np.int64, "i64")])
def test_stable_sort_routing_decisions(dtype: type, kernel_prefix: str) -> None:
    """Verify locally jittered arrays leave to NumPy while disordered/ordered ones hit kernels.

    Args:
        dtype: Element type (`np.float64` or `np.int64`).
        kernel_prefix: Short suffix used in `argsort_<prefix>` / `sort_stable_<prefix>`.
    """
    rng = np.random.default_rng(77)
    base = np.arange(SORT_N, dtype=np.float64)
    is_float = np.issubdtype(dtype, np.floating)

    def convert(values: np.ndarray) -> np.ndarray:
        """Convert float values to the target dtype."""
        return values.astype(dtype) if is_float else np.rint(values).astype(dtype)

    jit_small = convert(base + rng.normal(0.0, JITTER_SMALL, SORT_N))
    jit_med = convert(base + rng.normal(0.0, JITTER_MEDIUM, SORT_N))
    ordered = convert(base)
    reversed_arr = convert(base[::-1])
    rev_jit = convert(base[::-1] + rng.normal(0.0, JITTER_SMALL, SORT_N))
    shuffled = convert(rng.permutation(base))

    chunks = np.array_split(ordered, SHUFFLED_RUN_COUNT)
    rng.shuffle(chunks)
    shuffled_runs = np.concatenate(chunks)

    swapped = ordered.copy()
    swap_count = int(SORT_N * SWAP_FRACTION)
    idx_a = rng.integers(0, SORT_N, swap_count)
    idx_b = rng.integers(0, SORT_N, swap_count)
    swapped[idx_a], swapped[idx_b] = swapped[idx_b].copy(), swapped[idx_a].copy()

    as_kernel = f"argsort_{kernel_prefix}"
    s_kernel = f"sort_stable_{kernel_prefix}"

    # Locally jittered ascending arrays must be left to NumPy's timsort.
    for arr in (jit_small, jit_med):
        hotkernels.uninstall()
        ref_as = np.argsort(arr, kind="stable")
        ref_s = np.sort(arr, kind="stable")
        hotkernels.install()
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)
        assert _kernel_hits(hotkernels.report(), as_kernel, s_kernel) == 0

    # Ordered, reverse-ordered, reverse-jittered, shuffled runs, swapped, and
    # shuffled arrays must still use the kernels.
    for arr in (ordered, reversed_arr, rev_jit, shuffled_runs, swapped, shuffled):
        hotkernels.uninstall()
        ref_as = np.argsort(arr, kind="stable")
        ref_s = np.sort(arr, kind="stable")
        hotkernels.install()
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)
        assert _kernel_hits(hotkernels.report(), as_kernel) == 1
        assert _kernel_hits(hotkernels.report(), s_kernel) == 1


def test_stable_sort_jitter_with_special_values_and_views() -> None:
    """Verify NaN, signed zero, ties, NaT, and strided views match NumPy bit-for-bit."""
    rng = np.random.default_rng(123)
    base = np.arange(SORT_N, dtype=np.float64) + rng.normal(0.0, JITTER_SMALL, SORT_N)

    # NaNs at start, middle, and end plus signed zeros.
    with_nan_mid = base.copy()
    with_nan_mid[SORT_N // 2] = np.nan
    with_nan_start = base.copy()
    with_nan_start[0] = -np.nan
    with_nan_end = base.copy()
    with_nan_end[-1] = np.nan
    with_zeros = base.copy()
    with_zeros[0] = 0.0
    with_zeros[1] = -0.0
    with_zeros[2] = 0.0

    # datetime64 with NaT.
    dates = (np.arange(SORT_N, dtype=np.int64) + np.rint(rng.normal(0.0, JITTER_SMALL, SORT_N)).astype(np.int64)).astype(
        "datetime64[s]"
    )
    dates[SORT_N // 3] = np.datetime64("NaT", "s")

    # Strided and reversed views.
    strided = base[::2]
    rev_view = base[::-1]

    cases = [with_nan_mid, with_nan_start, with_nan_end, with_zeros, dates, strided, rev_view]
    refs = [(np.argsort(c, kind="stable"), np.sort(c, kind="stable")) for c in cases]

    hotkernels.install()
    for arr, (ref_as, ref_s) in zip(cases, refs):
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)


# ---------------------------------------------------------------------------
# Bug 5: lazy import of `replay` and `lazy`
# ---------------------------------------------------------------------------


def test_plain_import_does_not_load_lazy_or_replay() -> None:
    """Plain `import hotkernels` does not import `replay`, `lazy`, or their heavy dependencies."""
    script = f"""
    import sys
    import hotkernels

    forbidden = {IMPORT_FORBIDDEN_MODULES!r}
    loaded = [name for name in forbidden if name in sys.modules]
    loaded_lazy = [name for name in sys.modules if name.startswith("hotkernels.lazy.")]
    assert not loaded, f"unexpectedly loaded: {{loaded}}"
    assert not loaded_lazy, f"unexpectedly loaded lazy submodules: {{loaded_lazy}}"
    assert set(hotkernels.__all__).issubset(dir(hotkernels))
    assert "lazy" in dir(hotkernels)
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_default_lifecycle_does_not_load_lazy_or_replay() -> None:
    """Default `install()`, `enabled()`, `report()`, thread APIs, `dir()`, and `uninstall()` stay lazy."""
    script = f"""
    import sys
    import hotkernels

    hotkernels.install()
    rep = hotkernels.report()
    assert rep.replay is False
    assert rep.replay_stats is None
    _ = hotkernels.get_threads()
    _ = hotkernels.set_threads(1)
    with hotkernels.enabled():
        assert hotkernels.report().replay is False
    hotkernels.install(inexact=True)
    assert hotkernels.report().replay is False
    hotkernels.uninstall()
    names = dir(hotkernels)
    assert set(hotkernels.__all__).issubset(names)
    assert "lazy" in names

    forbidden = {LIFECYCLE_FORBIDDEN_MODULES!r}
    loaded = [name for name in forbidden if name in sys.modules]
    loaded_lazy = [name for name in sys.modules if name.startswith("hotkernels.lazy.")]
    assert not loaded, f"unexpectedly loaded: {{loaded}}"
    assert not loaded_lazy, f"unexpectedly loaded lazy submodules: {{loaded_lazy}}"
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_deferred_attribute_and_from_imports() -> None:
    """Attribute access, `from` imports, wildcard imports, and unknown attributes match PEP 562."""
    script = f"""
    import sys
    import hotkernels
    from hotkernels import fuse, get_lazy, replay

    assert replay is sys.modules["hotkernels.replay"]
    assert hotkernels.replay is replay
    assert fuse is hotkernels.lazy.fuse
    assert get_lazy is hotkernels.lazy.get_lazy
    for name in {LAZY_EXPORTS!r}:
        assert getattr(hotkernels, name) is getattr(hotkernels.lazy, name), name

    try:
        _ = hotkernels.definitely_missing_attr_677
    except AttributeError:
        pass
    else:
        raise AssertionError("expected AttributeError for missing attribute")
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_star_import_exports_all() -> None:
    """`from hotkernels import *` resolves every entry in `__all__`."""
    script = """
    import hotkernels

    namespace = {}
    exec("from hotkernels import *", namespace)
    for name in hotkernels.__all__:
        assert name in namespace, f"missing {name} from star import"
        assert namespace[name] is getattr(hotkernels, name), name
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_reload_preserves_lazy_and_loaded_replay_behavior() -> None:
    """`importlib.reload(hotkernels)` stays lazy when unloaded and preserves loaded `replay`."""
    lazy_reload = """
    import importlib, sys
    import hotkernels

    importlib.reload(hotkernels)
    assert "hotkernels.replay" not in sys.modules
    assert "hotkernels.lazy" not in sys.modules
    assert "replay" in dir(hotkernels)
    assert "fuse" in dir(hotkernels)
    """
    proc_lazy = _run_python(lazy_reload)
    assert proc_lazy.returncode == 0, f"stdout={proc_lazy.stdout}\nstderr={proc_lazy.stderr}"

    loaded_reload = """
    import importlib
    import hotkernels

    replay_before = hotkernels.replay
    hotkernels.install(replay=True)
    importlib.reload(hotkernels)
    assert hotkernels.replay is replay_before
    rep = hotkernels.report()
    if replay_before.supported():
        assert rep.replay is True
    else:
        assert rep.replay is False
    hotkernels.uninstall()
    assert not replay_before.is_enabled()
    """
    proc_loaded = _run_python(loaded_reload)
    assert proc_loaded.returncode == 0, f"stdout={proc_loaded.stdout}\nstderr={proc_loaded.stderr}"


def test_direct_submodule_import_is_seen_by_report_install_and_uninstall() -> None:
    """Importing `hotkernels.replay` directly is detected via `sys.modules` by lifecycle hooks."""
    script = """
    import hotkernels
    import hotkernels.replay as replay_mod

    cleared = []
    enabled = [True]
    orig_is_enabled = replay_mod.is_enabled
    orig_stats = replay_mod.stats
    orig_clear = replay_mod.clear
    replay_mod.is_enabled = lambda: enabled[0]
    replay_mod.stats = lambda: {"tapes_compiled": 0, "hits": 0}
    replay_mod.clear = lambda: cleared.append(True)
    try:
        # Remove the cached package attribute so `_loaded_replay()` must fall back to `sys.modules`.
        delattr(hotkernels, "replay")
        rep = hotkernels.report()
        assert rep.replay is True
        hotkernels.install(inexact=True, replay=False)
        assert len(cleared) == 1
        hotkernels.uninstall()
        assert len(cleared) == 2
        assert enabled[0] is True
    finally:
        replay_mod.is_enabled = orig_is_enabled
        replay_mod.stats = orig_stats
        replay_mod.clear = orig_clear
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_install_with_replay_true_loads_replay() -> None:
    """`install(replay=True)` loads `hotkernels.replay` and reports its real state."""
    script = """
    import sys
    import hotkernels

    hotkernels.install(replay=True)
    assert "hotkernels.replay" in sys.modules
    rep = hotkernels.report()
    assert rep.replay is hotkernels.replay.supported()
    hotkernels.uninstall()
    assert not hotkernels.replay.is_enabled()
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# Bug 6: wide-range low-cardinality `np.unique`
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Bug 7: 2-D `np.nonzero` / `np.where` memory and band handling
# ---------------------------------------------------------------------------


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
