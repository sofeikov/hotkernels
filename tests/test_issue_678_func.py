"""Regression tests for the `hook_function.c` fixes of GitHub issue #678.

Covers the function-hook subset of issue #678 ("Small differences from NumPy:
metadata, views, warnings and subnormals"):
- Bug 1: Preserving `dtype.metadata` in `np.clip`, `np.unique`, `np.quantile`,
  `np.percentile`, `np.take_along_axis`, and `np.ix_`.
- Bug 2: Matching NumPy 2.3 vs 2.4+ `np.quantile(x, 0)` and `np.quantile(x, 1)`
  with Python `int` `q` on infinities, overflowing gaps, and `-0.0`.
- Bug 3: Propagating `KeyboardInterrupt` and signal-handler exceptions out of
  `np.histogram` (`histogram_range` and `histogram_edges`).
- Bug 4: Guarding float `hook_function.c` hooks (`count_nonzero`, `clip`,
  `median`, `quantile`, `percentile`, `nanmedian`) under hardware FTZ/DAZ mode.
- Bug 5: Preserving the first NaN's sign bit in `np.bincount(x, weights=w)`
  when a bin mixes NaNs of both signs.
- Bug 6: Avoiding duplicate `RuntimeWarning` emissions on fallback in
  `np.interp` and `np.histogram`.
- Bug 7: Returning a reshape view (`flags.owndata is False`, `.base` is a 1-D
  `ndarray`) from `np.isin` across 1-D, N-D, and empty shapes.
- Bug 8: Preserving NumPy's `DeprecationWarning` on in-place `np.clip(..., out=a)`
  and `a.clip(..., out=a)` into an `np.broadcast_arrays` result.
- Bug 9: Reading unaligned short `int32`/`int64` test arrays safely in `np.isin`.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

import hotkernels

# Sample metadata dict modeled after h5py enum dtypes.
ENUM_METADATA = {"enum": {"RED": 0, "GREEN": 1, "BLUE": 2}}
# Secondary metadata dict used to confirm precedence when two dtypes meet.
OTHER_METADATA = {"tag": "other"}
# Array length large enough to trigger the wide-range radix path in np.unique (>= 256).
WIDE_UNIQUE_N = 512
# Stride step for wide-range unique test values so span > n.
WIDE_UNIQUE_STEP = 10_000
# Number of SIGALRM iterations for the Bug 3 signal propagation test.
ALARM_TRIALS = 15
# Array length for the Bug 3 histogram signal test (large enough to spend time in min/max).
ALARM_HISTOGRAM_N = 4_000_000
# Number of histogram bins used in the Bug 3 alarm test.
ALARM_HISTOGRAM_BINS = 40
# Number of bins for Bug 6 underflow test.
UNDERFLOW_BINS = 10
# Width multiplier (in ULPs from 0.0) for Bug 6 underflow test range.
UNDERFLOW_STEPS = 3
# Length of arrays used in Bug 8 broadcast_arrays tests.
BROADCAST_N = 300
# Raw float32 signalling NaN bit pattern.
F32_SNAN_BITS = 0x7F800001
# Raw float16 signalling NaN bit pattern.
F16_SNAN_BITS = 0x7C01
# C source compiled in a subprocess to enable hardware flush-to-zero / DAZ mode.
FTZ_HELPER_C = """
#if defined(__x86_64__)
#include <xmmintrin.h>
void enable_ftz(void) { _mm_setcsr(_mm_getcsr() | 0x8040); }
#elif defined(__aarch64__)
void enable_ftz(void) {
    unsigned long v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v));
    __asm__ volatile("msr fpcr, %0" : : "r"(v | (1ul << 24)));
}
#else
void enable_ftz(void) {}
#endif
"""


@pytest.fixture(autouse=True)
def _clean_hotkernels() -> Iterator[None]:
    """Ensure hotkernels is uninstalled before and after every test."""
    hotkernels.uninstall()
    yield
    hotkernels.uninstall()


def _kernel_calls(name: str) -> int:
    """Return the recorded call count for kernel `name` in `hotkernels.report()`.

    Args:
        name: Kernel name as reported in `hotkernels.report().kernels`.

    Returns:
        Total calls handled by that kernel since the last `install()`.
    """
    return sum(row.calls for row in hotkernels.report().kernels if row.name == name)


# ---------------------------------------------------------------------------
# Bug 1: dtype.metadata preservation in hook_function.c
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype_code", "kernel_name"),
    [
        ("f8", "clip_f64"),
        ("f4", "clip_f32"),
        ("i8", "clip_i64"),
    ],
)
def test_bug1_clip_preserves_metadata(dtype_code: str, kernel_name: str) -> None:
    """`np.clip` preserves input `dtype.metadata` for float64, float32, and int64.

    Args:
        dtype_code: Short NumPy dtype code.
        kernel_name: Expected hotkernels kernel name.
    """
    dt = np.dtype(dtype_code, metadata=ENUM_METADATA)
    x = np.array([0, 1, 2, 3, 4], dtype=dt)
    expected = np.clip(x, 1, 3)

    hotkernels.install()
    got = np.clip(x, 1, 3)
    assert _kernel_calls(kernel_name) >= 1
    np.testing.assert_array_equal(got, expected)
    assert got.dtype.metadata == expected.dtype.metadata == ENUM_METADATA

    if dtype_code != "i8":
        x_in = x.copy()
        got_in = np.clip(x_in, 1, 3, out=x_in)
        assert got_in is x_in
        assert got_in.dtype.metadata == ENUM_METADATA


@pytest.mark.parametrize(
    ("dtype_code", "narrow_kernel", "parts_kernel", "radix_kernel"),
    [
        ("i8", "unique_i64", "unique_counts_i64", "unique_radix_i64"),
        ("i4", "unique_i32", "unique_counts_i32", "unique_radix_i32"),
    ],
)
def test_bug1_unique_preserves_metadata(
    dtype_code: str,
    narrow_kernel: str,
    parts_kernel: str,
    radix_kernel: str,
) -> None:
    """`np.unique` preserves `dtype.metadata` across narrow, parts, non-contiguous, and radix paths.

    Args:
        dtype_code: Short NumPy integer dtype code (`"i8"` or `"i4"`).
        narrow_kernel: Kernel name for narrow-range plain `np.unique`.
        parts_kernel: Kernel name for narrow-range `np.unique` with parts.
        radix_kernel: Kernel name for wide-range radix `np.unique`.
    """
    dt = np.dtype(dtype_code, metadata=ENUM_METADATA)
    narrow = np.array([2, 0, 1, 1, 2, 0], dtype=dt)
    wide = (np.arange(WIDE_UNIQUE_N, dtype=dtype_code) * WIDE_UNIQUE_STEP).astype(dt)

    exp_narrow = np.unique(narrow)
    exp_parts = np.unique(narrow, return_index=True, return_inverse=True, return_counts=True)
    exp_strided = np.unique(narrow[::2])
    exp_wide = np.unique(wide)
    exp_wide_parts = np.unique(wide, return_index=True, return_inverse=True, return_counts=True)

    hotkernels.install()

    got_narrow = np.unique(narrow)
    assert _kernel_calls(narrow_kernel) >= 1
    np.testing.assert_array_equal(got_narrow, exp_narrow)
    assert got_narrow.dtype.metadata == exp_narrow.dtype.metadata == ENUM_METADATA

    got_parts = np.unique(narrow, return_index=True, return_inverse=True, return_counts=True)
    assert _kernel_calls(parts_kernel) >= 1
    for g, e in zip(got_parts, exp_parts):
        np.testing.assert_array_equal(g, e)
        assert g.dtype.metadata == e.dtype.metadata
    assert got_parts[0].dtype.metadata == ENUM_METADATA

    got_strided = np.unique(narrow[::2])
    np.testing.assert_array_equal(got_strided, exp_strided)
    assert got_strided.dtype.metadata == exp_strided.dtype.metadata == ENUM_METADATA

    got_wide = np.unique(wide)
    assert _kernel_calls(radix_kernel) >= 1
    np.testing.assert_array_equal(got_wide, exp_wide)
    assert got_wide.dtype.metadata == exp_wide.dtype.metadata == ENUM_METADATA

    got_wide_parts = np.unique(wide, return_index=True, return_inverse=True, return_counts=True)
    for g, e in zip(got_wide_parts, exp_wide_parts):
        np.testing.assert_array_equal(g, e)
        assert g.dtype.metadata == e.dtype.metadata
    assert got_wide_parts[0].dtype.metadata == ENUM_METADATA


def test_bug1_quantile_and_percentile_metadata() -> None:
    """`np.quantile` and `np.percentile` match NumPy's `dtype.metadata` rules."""
    f8_meta = np.dtype("f8", metadata=ENUM_METADATA)
    f4_meta = np.dtype("f4", metadata=ENUM_METADATA)
    f4_other = np.dtype("f4", metadata=OTHER_METADATA)

    a8 = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=f8_meta)
    a4 = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=f4_meta)
    q4_other = np.array([0.25, 0.75], dtype=f4_other)

    cases = [
        lambda: np.quantile(a8, [0.25, 0.75]),
        lambda: np.quantile(a8, 0.5, axis=1),
        lambda: np.percentile(a8, [25, 75]),
        lambda: np.quantile(a4, [0.25, 0.75]),
        lambda: np.quantile(a4, [0, 1]),
        lambda: np.quantile(a4, 0.5, axis=1),
        lambda: np.quantile(a4, q4_other),
        lambda: np.percentile(a4, 50, axis=1),
        lambda: np.percentile(a4, np.array([25.0, 75.0], dtype="f4")),
    ]
    expected = [fn() for fn in cases]

    hotkernels.install()
    got = [fn() for fn in cases]
    assert _kernel_calls("quantile_f64") >= 1
    assert _kernel_calls("quantile_f32") >= 1
    assert _kernel_calls("percentile_f64") >= 1
    assert _kernel_calls("percentile_f32") >= 1
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(g, e)
        assert g.dtype == e.dtype
        assert g.dtype.metadata == e.dtype.metadata


def test_bug1_other_function_hooks_metadata_parity() -> None:
    """`np.where`, `np.take_along_axis`, and `np.ix_` match NumPy metadata behavior."""
    dt = np.dtype("i8", metadata=ENUM_METADATA)
    a = np.array([10, 20, 30, 40], dtype=dt)
    mask = np.array([True, False, True, False])
    idx = np.array([3, 1])

    exp_where = np.where(mask, a, a)
    exp_taa = np.take_along_axis(a, idx, axis=0)
    exp_ix = np.ix_(a)[0]

    hotkernels.install()
    got_where = np.where(mask, a, a)
    got_taa = np.take_along_axis(a, idx, axis=0)
    got_ix = np.ix_(a)[0]

    assert got_where.dtype.metadata == exp_where.dtype.metadata is None
    assert got_taa.dtype.metadata == exp_taa.dtype.metadata == ENUM_METADATA
    assert got_ix.dtype.metadata == exp_ix.dtype.metadata == ENUM_METADATA


# ---------------------------------------------------------------------------
# Bug 2: np.quantile(x, 0) / np.quantile(x, 1) with Python int q
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_bug2_quantile_int_endpoints_match_numpy(dtype: type) -> None:
    """`np.quantile` with Python `int` `q=0`/`1` matches plain NumPy bits and warnings.

    Covers both NumPy 2.3 (which interpolates scalar Python `int` `q`) and
    NumPy 2.4+ (which takes the endpoint directly).

    Args:
        dtype: Floating-point NumPy scalar type (`np.float64` or `np.float32`).
    """
    big = 1e308 if dtype is np.float64 else 3e38
    arrays = [
        np.array([1.0, 2.0, 3.0, 4.0, np.inf], dtype=dtype),
        np.array([-np.inf, 1.0, 2.0, 3.0, 4.0], dtype=dtype),
        -np.arange(5.0, dtype=dtype),
        np.array([-0.0, 1.0, 2.0, 3.0, 4.0], dtype=dtype),
        np.array([-big, big], dtype=dtype),
        np.array([-0.0], dtype=dtype),
    ]
    queries = (0, 0.25, 0.5, 0.75, 1, [0, 1], (0, 1))

    def run_all() -> list[tuple[np.ndarray, list[str]]]:
        """Run all `(array, query)` combinations capturing values and warning texts.

        Returns:
            List of `(result_array, warning_messages)` pairs.
        """
        out = []
        for arr in arrays:
            for q in queries:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = np.quantile(arr, q)
                out.append((np.asarray(res), [str(m.message) for m in caught]))
        return out

    plain = run_all()
    hotkernels.install()
    hk = run_all()

    for (g_val, g_warn), (e_val, e_warn) in zip(hk, plain):
        assert g_val.dtype == e_val.dtype
        np.testing.assert_array_equal(g_val, e_val)
        np.testing.assert_array_equal(np.signbit(g_val), np.signbit(e_val))
        assert g_warn == e_warn


# ---------------------------------------------------------------------------
# Bug 3: np.histogram must not swallow signal-handler exceptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_range", [False, True])
def test_bug3_histogram_propagates_signal_exception(use_range: bool) -> None:
    """`np.histogram` propagates a custom `SIGALRM` exception without swallowing it.

    Args:
        use_range: If True, pass an explicit `range=` to exercise `histogram_edges`;
            if False, omit `range=` to exercise `histogram_range` (`min`/`max`).
    """
    class Limit(Exception):
        """Synthetic time-limit exception raised from SIGALRM."""

    def ring(*_args: object) -> None:
        """Raise `Limit` when SIGALRM fires.

        Args:
            *_args: Signal number and frame (unused).
        """
        raise Limit

    rng = np.random.default_rng(3)
    x = rng.standard_normal(ALARM_HISTOGRAM_N)
    hist_range = (-5.0, 5.0) if use_range else None
    bins = ALARM_HISTOGRAM_BINS if not use_range else 200_000

    hotkernels.install()
    previous = signal.signal(signal.SIGALRM, ring)
    stopped = 0
    try:
        for k in range(ALARM_TRIALS):
            signal.setitimer(signal.ITIMER_REAL, 0.02 + k * 0.0013)
            deadline = time.time() + 0.5
            try:
                while time.time() < deadline:
                    np.histogram(x, bins, range=hist_range)
            except Limit:
                stopped += 1
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)

    assert stopped == ALARM_TRIALS


# ---------------------------------------------------------------------------
# Bug 5: np.bincount(x, weights=w) preserves the first NaN sign bit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("idx_dtype", "kernel_name"),
    [
        (np.int64, "bincount_weights_i64"),
        (np.int32, "bincount_weights_i32"),
        (np.int16, "bincount_weights_i16"),
        (np.uint8, "bincount_weights_u8"),
    ],
)
def test_bug5_bincount_weighted_nan_signbit(idx_dtype: type, kernel_name: str) -> None:
    """Weighted `np.bincount` preserves the sign bit of the first NaN in every bin.

    Args:
        idx_dtype: Index array NumPy integer dtype.
        kernel_name: Expected hotkernels weighted bincount kernel name.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        top = np.array([1.0, np.nan, 0.0, 2.0, 1.0, 1.0, 4.0, 1.0])
        bottom = np.array([2.0, 1.0, 0.0, 1.0, 1.0, 2.0, 2.0, 1.0])
        ratio_weights = top / bottom

    cases = [
        (np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=idx_dtype), ratio_weights),
        (np.array([1, 1], dtype=idx_dtype), np.array([np.nan, -np.nan])),
        (np.array([1, 1], dtype=idx_dtype), np.array([-np.nan, np.nan])),
        (np.array([0, 0], dtype=idx_dtype), np.array([np.nan, -np.nan])),
        (np.array([0, 0], dtype=idx_dtype), np.array([-np.nan, np.nan])),
        (
            np.array([0, 1, 1, 2, 1, 2, 0, 1], dtype=idx_dtype),
            np.array([1.0, np.nan, -np.nan, -np.nan, -np.nan, np.nan, 2.0, 3.0]),
        ),
    ]
    expected = [np.bincount(idx, weights=w) for idx, w in cases]

    hotkernels.install()
    got = [np.bincount(idx, weights=w) for idx, w in cases]
    assert _kernel_calls(kernel_name) == len(cases)
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(g, e)
        np.testing.assert_array_equal(np.signbit(g), np.signbit(e))


# ---------------------------------------------------------------------------
# Bug 6: np.interp and np.histogram must not emit duplicate RuntimeWarnings
# ---------------------------------------------------------------------------


def test_bug6_interp_no_duplicate_warning_on_fallback() -> None:
    """`np.interp` emits a single cast `RuntimeWarning` when falling back on NaN `xp`."""
    xp_f32 = np.linspace(0, 1, 5, dtype=np.float32)
    xp_f32.view(np.uint32)[4] = F32_SNAN_BITS
    xp_f16 = np.linspace(0, 1, 5, dtype=np.float16)
    xp_f16.view(np.uint16)[4] = F16_SNAN_BITS
    x_f64 = np.linspace(0, 1, 20)
    x_f32 = np.linspace(0, 1, 20, dtype=np.float32)
    x_f32.view(np.uint32)[0] = F32_SNAN_BITS
    fp = np.arange(5.0)

    cases = [
        (x_f64, xp_f32, fp),
        (x_f64, xp_f16, fp),
        (x_f32, xp_f32, fp),
    ]

    def run_all() -> list[list[str]]:
        """Run all interp cases and collect warning messages for each.

        Returns:
            List of warning message lists.
        """
        out = []
        for x, xp, vals in cases:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                np.interp(x, xp, vals)
            out.append([str(m.message) for m in caught])
        return out

    plain = run_all()
    hotkernels.install()
    hk = run_all()
    assert hk == plain
    assert len(hk[0]) == 1


@pytest.mark.parametrize("pass_range", [True, False])
def test_bug6_histogram_no_duplicate_underflow_warning(pass_range: bool) -> None:
    """`np.histogram` emits underflow warnings once and raises NumPy's `ValueError`.

    Args:
        pass_range: Whether to pass an explicit narrow subnormal `range=` tuple.
    """
    hi = float(np.nextafter(0.0, 1.0) * UNDERFLOW_STEPS)
    arr = np.array([0.0, hi], dtype=np.float64)
    hist_range = (0.0, hi) if pass_range else None

    def run_once() -> tuple[str, list[str]]:
        """Call `np.histogram` under `under='warn'` and capture error and warnings.

        Returns:
            Tuple of `(error_message, warning_messages)`.
        """
        with np.errstate(under="warn"), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError) as exc_info:
                np.histogram(arr, bins=UNDERFLOW_BINS, range=hist_range)
        return str(exc_info.value), [str(m.message) for m in caught]

    plain_err, plain_warns = run_once()
    hotkernels.install()
    hk_err, hk_warns = run_once()

    assert hk_err == plain_err
    assert hk_warns == plain_warns
    assert len(hk_warns) >= 1


# ---------------------------------------------------------------------------
# Bug 7: np.isin returns a reshape view matching NumPy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
@pytest.mark.parametrize("shape", [(0,), (2, 0), (1,), (10,), (2, 5), (2, 2, 3)])
def test_bug7_isin_returns_view_matching_numpy(dtype: type, shape: tuple[int, ...]) -> None:
    """`np.isin` returns a non-owning view over a 1-D bool `ndarray`, matching NumPy.

    Args:
        dtype: Element dtype (`np.int64` or `np.int32`).
        shape: Shape of the input array.
    """
    arr = np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
    test_vals = [1, 2, 5]
    expected = np.isin(arr, test_vals)

    hotkernels.install()
    got = np.isin(arr, test_vals)
    kernel = "isin_i64" if dtype is np.int64 else "isin_i32"
    assert _kernel_calls(kernel) == 1

    np.testing.assert_array_equal(got, expected)
    assert got.shape == expected.shape
    assert got.strides == expected.strides
    assert got.flags.owndata is expected.flags.owndata is False
    assert isinstance(got.base, np.ndarray)
    assert got.base.shape == expected.base.shape == (arr.size,)
    assert got.base.dtype == np.bool_
    assert got.base.flags.owndata is True
    assert got.flags.writeable is expected.flags.writeable is True

    with pytest.raises(ValueError):
        got.resize((arr.size + 1,))


# ---------------------------------------------------------------------------
# Bug 8: in-place clip into np.broadcast_arrays emits DeprecationWarning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("use_method", [False, True])
def test_bug8_clip_inplace_broadcast_warns(dtype: type, use_method: bool) -> None:
    """In-place `np.clip` / `a.clip` on a `broadcast_arrays` view emits `DeprecationWarning`.

    Args:
        dtype: Floating-point element dtype (`np.float64` or `np.float32`).
        use_method: If True call `a.clip(..., out=a)`; else `np.clip(a, ..., out=a)`.
    """
    def do_clip(arr: np.ndarray) -> np.ndarray:
        """Execute the in-place clip call under test.

        Args:
            arr: Target array to clip in place.

        Returns:
            The clipped array.
        """
        if use_method:
            return arr.clip(0.1, 0.9, out=arr)
        return np.clip(arr, 0.1, 0.9, out=arr)

    rng = np.random.default_rng(8)
    base_data = rng.random(BROADCAST_N).astype(dtype)

    plain_a, _ = np.broadcast_arrays(base_data.copy(), np.ones((1, BROADCAST_N), dtype=dtype))
    with warnings.catch_warnings(record=True) as plain_w:
        warnings.simplefilter("always")
        do_clip(plain_a)

    hotkernels.install()
    hk_a, _ = np.broadcast_arrays(base_data.copy(), np.ones((1, BROADCAST_N), dtype=dtype))
    with warnings.catch_warnings(record=True) as hk_w:
        warnings.simplefilter("always")
        do_clip(hk_a)

    np.testing.assert_array_equal(hk_a, plain_a)
    assert [(m.category, str(m.message)) for m in hk_w] == [
        (m.category, str(m.message)) for m in plain_w
    ]
    assert len(hk_w) == 1 and hk_w[0].category is DeprecationWarning

    # Second write after the flag is cleared emits no warning and takes the kernel.
    with warnings.catch_warnings(record=True) as second_w:
        warnings.simplefilter("always")
        do_clip(hk_a)
    assert second_w == []
    kernel = "clip_f64" if dtype is np.float64 else "clip_f32"
    assert _kernel_calls(kernel) >= 1

    # Under error filter, raises DeprecationWarning before modifying the array.
    err_a, _ = np.broadcast_arrays(base_data.copy(), np.ones((1, BROADCAST_N), dtype=dtype))
    snapshot = err_a.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(DeprecationWarning):
            do_clip(err_a)
    np.testing.assert_array_equal(err_a, snapshot)


# ---------------------------------------------------------------------------
# Bug 9: np.isin reads unaligned short int32 / int64 test arrays safely
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "kernel_name"),
    [
        (np.int32, "isin_i32"),
        (np.int64, "isin_i64"),
    ],
)
def test_bug9_isin_unaligned_test_values(dtype: type, kernel_name: str) -> None:
    """`np.isin` handles unaligned 1-D `int32`/`int64` test arrays at odd byte offsets.

    Args:
        dtype: Integer element dtype (`np.int32` or `np.int64`).
        kernel_name: Expected hotkernels kernel name.
    """
    elements = np.arange(16, dtype=dtype)
    raw = np.array([1, 2, 3, 7, 11], dtype=dtype).tobytes()
    blob = b"\x07" + raw
    unaligned_test = np.frombuffer(blob, dtype=dtype, offset=1)
    assert unaligned_test.ctypes.data % np.dtype(dtype).itemsize != 0

    expected = np.isin(elements, unaligned_test)

    hotkernels.install()
    got = np.isin(elements, unaligned_test)
    assert _kernel_calls(kernel_name) == 1
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------------
# Bug 4 (hook_function.c guards): FTZ/DAZ fallback for subnormals
# ---------------------------------------------------------------------------


def test_bug4_ftz_guards_in_hook_function(tmp_path: Path) -> None:
    """Under hardware FTZ/DAZ mode, guarded function hooks decline cleanly to NumPy.

    Runs inside a child Python process so FPCR/MXCSR state cannot leak into
    other pytest tests.

    Args:
        tmp_path: Pytest temporary directory for compiling the tiny FTZ library.
    """
    lib_path = tmp_path / "ftz.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(lib_path)],
        input=FTZ_HELPER_C,
        text=True,
        check=True,
    )
    common = f"""
import ctypes, json, numpy as np, hotkernels

sub64 = np.array([3e-310, 1e-310, 0.0, 2e-310, -1e-310, 1.0] * 16, dtype=np.float64)
sub32 = np.array([3e-40, 1e-40, 0.0, 2e-40, -1e-40, 1.0] * 16, dtype=np.float32)

def measure():
    return {{
        "cnz": int(np.count_nonzero(sub64)),
        "med64": float(np.median(sub64)),
        "med32": float(np.median(sub32)),
        "q64": np.quantile(sub64, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist(),
        "q32": np.quantile(sub32, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist(),
        "p64": np.percentile(sub64, [0.0, 50.0, 100.0]).tolist(),
        "clip64": np.clip(sub64, -1e-310, 2e-310).tolist(),
        "clip32": np.clip(sub32, -1e-40, 2e-40).tolist(),
    }}
"""
    plain_script = common + f"""
ctypes.CDLL({str(lib_path)!r}).enable_ftz()
print(json.dumps(measure()))
"""
    hk_script = common + f"""
hotkernels.install()
ctypes.CDLL({str(lib_path)!r}).enable_ftz()
out = measure()
taken = {{row.name: row.calls for row in hotkernels.report().kernels}}
for name in (
    "count_nonzero_f64",
    "median_f64",
    "median_f32",
    "quantile_f64",
    "quantile_f32",
    "percentile_f64",
    "percentile_f32",
):
    assert taken.get(name, 0) == 0, f"{{name}} should decline under FTZ: {{taken.get(name)}}"
print(json.dumps(out))
"""
    plain_out = subprocess.run(
        [sys.executable, "-c", plain_script], capture_output=True, text=True, check=True
    ).stdout
    hk_out = subprocess.run(
        [sys.executable, "-c", hk_script], capture_output=True, text=True, check=True
    ).stdout
    assert hk_out == plain_out

