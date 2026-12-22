"""Stream-exactness, state-parity, and thread-safety tests for random hooks."""
from __future__ import annotations

import hashlib
import re
import signal
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

import hotkernels

# Draw count for full-stream bit-exactness verification.
STREAM_N = 10_000_000
# FMA-sensitive affine parameters for Generator.normal.
NORMAL_LOC = 3.141592653589793
NORMAL_SCALE = 2.718281828459045
# FMA-sensitive bounds for Generator.uniform.
UNIFORM_LOW = -2.718281828459045
UNIFORM_HIGH = 3.141592653589793
# Scale for Generator.exponential whose products round.
EXPONENTIAL_SCALE = 2.718281828459045
# Where the exponential Ziggurat's tail begins: a value above it came from `log1p`.
EXPONENTIAL_TAIL = 7.697117470131050
# Seeds used across stream and chained tests.
STREAM_SEED = 631
MIXED_SEEDS = (0, 1, 42, 631)
# Thread count and per-thread draw size for concurrency test.
THREAD_COUNT = 4
THREAD_REPS = 16
THREAD_DRAW_SIZE = 512
# Fewest elements the hooks take (STANDARD_NORMAL_MIN_N and the others in hook_random.c).
MIN_N = 256
# The loops of hook_random.c, by the name report() gives them.
KERNELS = ("standard_normal_f64", "standard_normal_f32", "normal_f64", "random_f64", "random_f32", "uniform_f64",
           "standard_exponential_f64", "standard_exponential_f32", "exponential_f64")
# The header with the frozen Ziggurat tables, and the C types of its arrays.
TABLES_H = Path(__file__).resolve().parents[1] / "hotkernels/src/hotkernels/_binding/ziggurat_tables.h"
TABLE_TYPES = {"double": np.float64, "uint64_t": np.uint64, "float": np.float32, "uint32_t": np.uint32}
# Seconds a test gives a thread to reach the generator's lock and wait there.
LOCK_WAIT = 0.2
# Longest time in seconds that a test lets a draw take before it fails.
LOCK_LIMIT = 30.0
# Element counts around the threshold and around the loops' four words per step.
EDGE_SIZES = (*range(MIN_N - 2, MIN_N + 18), 511, 512, 513, 1023, 4099)


def _bits(array: np.ndarray) -> np.ndarray:
    """View a floating-point array as unsigned integer bits of the same width.

    Args:
        array: A contiguous float32 or float64 ndarray.

    Returns:
        A uint32 or uint64 view over the array's raw IEEE-754 bits.
    """
    view_dtype = np.uint64 if array.dtype == np.float64 else np.uint32
    return array.view(view_dtype)


def _draw_stream(seed: int, kind: str) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """Draw `STREAM_N` values and trailing sentinel draws from a fresh PCG64 Generator.

    Args:
        seed: Seed passed to `np.random.default_rng`.
        kind: One of `"random"`, `"random_f32"`, `"uniform"`, `"normal"`,
            `"standard_normal_f32"`, `"standard_exponential"`,
            `"standard_exponential_f32"`, or `"exponential"`.

    Returns:
        Tuple of (main array, post-call `bit_generator.state`, trailing float32
        normal draw, trailing uint32 draw).
    """
    rng = np.random.default_rng(seed)
    if kind == "random":
        out = rng.random(STREAM_N)
    elif kind == "random_f32":
        # After half a word, so the draw starts and ends inside a word.
        rng.integers(0, 1000, size=1, dtype=np.uint32)
        out = rng.random(STREAM_N, dtype=np.float32)
    elif kind == "uniform":
        out = rng.uniform(UNIFORM_LOW, UNIFORM_HIGH, size=STREAM_N)
    elif kind == "normal":
        out = rng.normal(NORMAL_LOC, NORMAL_SCALE, size=STREAM_N)
    elif kind == "standard_normal_f32":
        out = rng.standard_normal(STREAM_N, dtype=np.float32)
    elif kind == "standard_exponential":
        out = rng.standard_exponential(STREAM_N)
    elif kind == "standard_exponential_f32":
        rng.integers(0, 1000, size=1, dtype=np.uint32)
        out = rng.standard_exponential(STREAM_N, dtype=np.float32)
    elif kind == "exponential":
        out = rng.exponential(EXPONENTIAL_SCALE, size=STREAM_N)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    state = rng.bit_generator.state
    tail_f32 = rng.standard_normal(16, dtype=np.float32)
    tail_u32 = rng.integers(0, 1000, size=16, dtype=np.uint32)
    return out, state, tail_f32, tail_u32


@pytest.mark.parametrize("kind", ("random", "random_f32", "uniform", "normal", "standard_normal_f32",
                                  "standard_exponential", "standard_exponential_f32", "exponential"))
def test_stream_exact_10m(kind: str) -> None:
    """Verify 10M-draw bit-exact stream parity and post-call PCG64 state.

    Args:
        kind: Hooked distribution to test.
    """
    hotkernels.uninstall()
    ref_out, ref_state, ref_tail_f32, ref_tail_u32 = _draw_stream(STREAM_SEED, kind)

    with hotkernels.enabled():
        got_out, got_state, got_tail_f32, got_tail_u32 = _draw_stream(STREAM_SEED, kind)

    assert np.array_equal(_bits(got_out), _bits(ref_out))
    assert got_state == ref_state
    assert np.array_equal(_bits(got_tail_f32), _bits(ref_tail_f32))
    assert np.array_equal(got_tail_u32, ref_tail_u32)
    if kind == "standard_normal_f32":
        # Confirm -0.0f bit pattern occurs and matches NumPy.
        neg_zero_bits = np.uint32(0x80000000)
        assert np.any(_bits(ref_out) == neg_zero_bits)
        assert np.array_equal(_bits(got_out) == neg_zero_bits, _bits(ref_out) == neg_zero_bits)
    if kind.startswith("standard_exponential"):
        # Confirm the stream reaches the Ziggurat's tail.
        assert np.count_nonzero(ref_out > EXPONENTIAL_TAIL) > 1000


def _run_mixed_sequence(seed: int) -> tuple[list[np.ndarray], list[dict]]:
    """Run a mixed sequence of small, odd, even, C/F `out=`, and uint32 draws.

    Args:
        seed: Seed passed to `np.random.default_rng`.

    Returns:
        Lists of output arrays and intermediate `bit_generator.state` dicts.
    """
    rng = np.random.default_rng(seed)
    outputs: list[np.ndarray] = []
    states: list[dict] = []

    def record(arr: np.ndarray) -> None:
        """Append draw result and snapshot of `bit_generator.state`."""
        outputs.append(arr.copy())
        states.append(rng.bit_generator.state)

    record(rng.random(17))
    record(rng.random(257))
    record(rng.integers(0, 1000, size=1, dtype=np.uint32))
    record(rng.standard_normal(513, dtype=np.float32))
    record(rng.normal(NORMAL_LOC, NORMAL_SCALE, size=300))
    record(rng.standard_normal(256))
    record(rng.uniform(UNIFORM_LOW, UNIFORM_HIGH, size=301))
    record(rng.random(259, dtype=np.float32))
    record(rng.uniform(size=(13, 21)))
    record(rng.random(258, dtype=np.float32))
    record(rng.normal(-0.0, 0.0, size=259))
    record(rng.standard_exponential(257, dtype=np.float32))
    record(rng.standard_exponential(511))
    record(rng.standard_exponential(33, dtype=np.float32, method="inv"))
    record(rng.exponential(EXPONENTIAL_SCALE, size=(13, 23)))

    out_c_f64 = np.empty((16, 20), dtype=np.float64, order="C")
    rng.random(out=out_c_f64)
    record(out_c_f64)

    out_f_f64 = np.empty((16, 20), dtype=np.float64, order="F")
    rng.random(out=out_f_f64)
    record(out_f_f64)

    out_odd_f32 = np.empty((17, 19), dtype=np.float32, order="F")
    rng.random(dtype=np.float32, out=out_odd_f32)
    record(out_odd_f32)

    record(rng.integers(0, 1000, size=1, dtype=np.uint32))

    out_c_f32 = np.empty((17, 19), dtype=np.float32, order="C")
    rng.standard_normal(dtype=np.float32, out=out_c_f32)
    record(out_c_f32)

    out_f_f32 = np.empty((16, 21), dtype=np.float32, order="F")
    rng.standard_normal(dtype=np.float32, out=out_f_f32)
    record(out_f_f32)

    out_exp_f32 = np.empty((19, 17), dtype=np.float32, order="F")
    rng.standard_exponential(dtype=np.float32, out=out_exp_f32)
    record(out_exp_f32)

    record(rng.standard_normal(15, dtype=np.float32))
    record(rng.integers(0, 1000, size=7, dtype=np.uint32))
    return outputs, states


@pytest.mark.parametrize("seed", MIXED_SEEDS)
def test_mixed_chained_draws(seed: int) -> None:
    """Verify mixed chained calls across all hooks preserve exact state and bits.

    Args:
        seed: Seed passed to `_run_mixed_sequence`.
    """
    hotkernels.uninstall()
    ref_outs, ref_states = _run_mixed_sequence(seed)

    with hotkernels.enabled():
        got_outs, got_states = _run_mixed_sequence(seed)

    assert len(got_outs) == len(ref_outs)
    for got, ref, g_state, r_state in zip(got_outs, ref_outs, got_states, ref_states):
        assert got.dtype == ref.dtype
        assert got.shape == ref.shape
        if np.issubdtype(ref.dtype, np.floating):
            assert np.array_equal(_bits(got), _bits(ref))
        else:
            assert np.array_equal(got, ref)
        assert g_state == r_state


def _run_call(call: Callable[[np.random.Generator], object], cached: bool) -> tuple[object, dict]:
    """Run `call` on a fresh Generator and describe what it did to it.

    Args:
        call: Takes the Generator and returns the draw.
        cached: Whether the Generator starts with half a word cached.

    Returns:
        The result as (type, dtype, shape, strides, bytes), or the exception as
        (type, message), and the `bit_generator.state` afterwards.
    """
    rng = np.random.default_rng(STREAM_SEED)
    if cached:
        rng.integers(0, 1000, size=1, dtype=np.uint32)
    try:
        result = call(rng)
    except Exception as error:  # NumPy's own error is the expected outcome of some calls.
        return (type(error), str(error)), rng.bit_generator.state
    array = np.asarray(result)
    description = (type(result), array.dtype, array.shape, array.strides, array.tobytes("A"))
    return description, rng.bit_generator.state


# A call to check: its name, the call, and the counter of the loop that must
# serve it, or None when it must be left to NumPy.
Checked = tuple[str, Callable[[np.random.Generator], object], str | None]


def _check_calls(checks: list[Checked]) -> None:
    """Compare calls with and without hotkernels, from both `has_uint32` states.

    All of them run under one `install()`, which takes longer than the calls.

    Args:
        checks: The calls, with what must serve each.
    """
    hotkernels.uninstall()
    expected = {(name, cached): _run_call(call, cached) for name, call, _ in checks for cached in (False, True)}
    with hotkernels.enabled():
        for name, call, kernel in checks:
            for cached in (False, True):
                before = {row.name: row.calls for row in hotkernels.report().kernels}
                got = _run_call(call, cached)
                after = {row.name: row.calls for row in hotkernels.report().kernels}
                assert got == expected[name, cached], (name, cached)
                served = {name for name in KERNELS if after[name] > before[name]}
                assert served == ({kernel} if kernel else set()), (name, cached)


def test_sizes_around_the_threshold() -> None:
    """Verify bits and state at every tail length, on both sides of the threshold."""
    checks: list[Checked] = []
    for n in EDGE_SIZES:
        taken = n >= MIN_N
        checks.append((f"random, {n}", lambda rng, n=n: rng.random(n, dtype=np.float32), "random_f32" if taken else None))
        checks.append((f"uniform, {n}", lambda rng, n=n: rng.uniform(UNIFORM_LOW, UNIFORM_HIGH, n),
                       "uniform_f64" if taken else None))
        checks.append((f"standard_normal, {n}", lambda rng, n=n: rng.standard_normal(n, dtype=np.float32),
                       "standard_normal_f32" if taken else None))
        for dtype, kernel in ((np.float64, "standard_exponential_f64"), (np.float32, "standard_exponential_f32")):
            checks.append((f"standard_exponential {kernel}, {n}",
                           lambda rng, n=n, t=dtype: rng.standard_exponential(n, dtype=t), kernel if taken else None))
        checks.append((f"exponential, {n}", lambda rng, n=n: rng.exponential(EXPONENTIAL_SCALE, n),
                       "exponential_f64" if taken else None))
    _check_calls(checks)


# Element counts and seeds of the short draws below. Together they put rejections
# in every lane, beside each other, and at the end of the output.
SHORT_SIZES = (MIN_N, MIN_N + 1, MIN_N + 7, MIN_N + 9)
SHORT_SEEDS = 400


@pytest.mark.parametrize("name", ("standard_normal", "standard_exponential", "standard_exponential_f64"))
def test_many_short_ziggurat_draws(name: str) -> None:
    """Verify bits and state of short Ziggurat draws from many seeds, with and without a cached half word.

    A long stream meets each way a draw can end only once; many short ones meet
    all of them, rejections among the last elements included.

    Args:
        name: The method, on float32 unless the name ends in `_f64`.
    """
    dtype = np.float64 if name.endswith("_f64") else np.float32
    method = name.removesuffix("_f64")

    def draw() -> list[tuple[bytes, dict]]:
        """Return the bytes and the final state of every draw."""
        results = []
        for seed in range(SHORT_SEEDS):
            rng = np.random.default_rng(seed)
            for n in SHORT_SIZES:
                array = getattr(rng, method)(n, dtype=dtype)
                results.append((array.tobytes(), rng.bit_generator.state))
        return results

    hotkernels.uninstall()
    expected = draw()
    with hotkernels.enabled():
        assert draw() == expected


def test_random_f32_out() -> None:
    """Verify float32 `random` fills `out=` in memory order, in both orders, and returns it."""
    checks: list[Checked] = []
    for shape in ((16, 20), (17, 19), (5, 7, 11)):
        for order in ("C", "F"):
            checks.append((f"{shape} {order}, out only", lambda rng, s=shape, o=order: rng.random(
                dtype=np.float32, out=np.empty(s, np.float32, order=o)), "random_f32"))
            checks.append((f"{shape} {order}, size and out", lambda rng, s=shape, o=order: rng.random(
                s, np.float32, np.empty(s, np.float32, order=o)), "random_f32"))
    _check_calls(checks)
    out = np.empty((17, 19), np.float32)
    with hotkernels.enabled():
        assert np.random.default_rng(0).random(dtype=np.float32, out=out) is out


def test_standard_exponential_out() -> None:
    """Verify `standard_exponential` fills `out=` in memory order, in both orders, and returns it."""
    checks: list[Checked] = []
    for dtype, kernel in ((np.float64, "standard_exponential_f64"), (np.float32, "standard_exponential_f32")):
        for shape in ((16, 20), (17, 19), (5, 7, 11)):
            for order in ("C", "F"):
                checks.append((f"{kernel} {shape} {order}, out only", lambda rng, s=shape, o=order, t=dtype:
                               rng.standard_exponential(dtype=t, out=np.empty(s, t, order=o)), kernel))
                checks.append((f"{kernel} {shape} {order}, size and out", lambda rng, s=shape, o=order, t=dtype:
                               rng.standard_exponential(s, t, "zig", np.empty(s, t, order=o)), kernel))
    _check_calls(checks)
    out = np.empty((17, 19))
    with hotkernels.enabled():
        assert np.random.default_rng(0).standard_exponential(out=out) is out


# Scales `exponential` serves: zero, both ends of what a double holds, and the
# scalar types the hook reads.
SCALE_TAKEN = (0.0, 1.0, 5e-324, 1.7e308, 3, 2**53 + 1, np.float64(0.1), np.float32(0.1), np.int64(2**62 + 1),
               np.int32(3))

# Scales NumPy raises on, and scales it accepts that the hook does not read.
SCALE_LEFT = (-1.0, -0.0, float("nan"), float("inf"), float("-inf"), 10**400, "1", None, 1 + 0j,
              True, np.bool_(True), np.float16(0.1), np.uint64(3), np.longdouble(0.5), np.array(0.5), np.ones(500),
              [1.0] * 500, np.ones(3))


@pytest.mark.parametrize(("scales", "kernel"), ((SCALE_TAKEN, "exponential_f64"), (SCALE_LEFT, None)),
                         ids=("taken", "left"))
def test_exponential_scales(scales: tuple[object, ...], kernel: str | None) -> None:
    """Verify the scales the hook reads, and that others give NumPy's result or error.

    Args:
        scales: Values of `scale`.
        kernel: Counter of the loop that must serve them, or None.
    """
    _check_calls([(f"{index}: {scale!r}", lambda rng, scale=scale: rng.exponential(scale, 500), kernel)
                  for index, scale in enumerate(scales)])


# Bounds `uniform` serves: equal ones, signed zeros, the scalar types the hook
# reads, integers that round, and ranges at both ends of what a double holds.
UNIFORM_TAKEN = (
    (0.0, 1.0), (3.0, 3.0), (-0.0, 0.0), (-0.0, -0.0), (-3, 2), (2**53 + 1, 2**70),
    (np.float64(-1.5), np.float32(0.1)), (np.int64(-(2**62) - 1), np.int32(3)),
    (-8e307, 8e307), (5e-324, 1e-323), (1e16, 1e16 + 4),
)

# Bounds NumPy raises on, and bounds it accepts that the hook does not read.
UNIFORM_LEFT = (
    (1.0, 0.0), (0.0, -0.0), (float("nan"), 1.0), (0.0, float("nan")), (0.0, float("inf")),
    (float("-inf"), 1.0), (float("inf"), float("inf")), (-1e308, 1e308), (0.0, 10**400),
    ("0", 1.0), (None, 1.0), (0.0, 1 + 0j),
    (True, 2.0), (0.0, np.bool_(True)), (np.float16(0.1), 1.0), (0.0, np.uint64(3)), (np.longdouble(0.5), 1.0),
    (np.array(0.5), 1.0), (np.zeros(500), 1.0), (0.0, [1.0] * 500), (np.zeros(3), 1.0),
)


@pytest.mark.parametrize(("bounds", "kernel"), ((UNIFORM_TAKEN, "uniform_f64"), (UNIFORM_LEFT, None)),
                         ids=("taken", "left"))
def test_uniform_bounds(bounds: tuple[tuple[object, object], ...], kernel: str | None) -> None:
    """Verify the bounds the hook reads, and that others give NumPy's result or error.

    Args:
        bounds: Pairs of `low` and `high`.
        kernel: Counter of the loop that must serve them, or None.
    """
    _check_calls([(repr(pair), lambda rng, pair=pair: rng.uniform(*pair, 500), kernel) for pair in bounds])


# Other calls the hooks leave to NumPy, by what makes them different.
CALLS_LEFT: dict[str, Callable[[np.random.Generator], object]] = {
    "uniform, no size": lambda rng: rng.uniform(1.0, 2.0),
    "uniform, size=()": lambda rng: rng.uniform(size=()),
    "uniform, size=0": lambda rng: rng.uniform(size=0),
    "uniform, size=-1": lambda rng: rng.uniform(size=-1),
    "uniform, size is a list": lambda rng: rng.uniform(size=[20, 20]),
    "uniform, size is a NumPy integer": lambda rng: rng.uniform(size=np.int64(500)),
    "uniform, size is a float": lambda rng: rng.uniform(size=500.0),
    "uniform, out=": lambda rng: rng.uniform(size=500, out=np.empty(500)),
    "uniform, too many arguments": lambda rng: rng.uniform(0.0, 1.0, 500, 1),
    "uniform, argument given twice": lambda rng: rng.uniform(0.0, 1.0, 500, low=0.0),
    "random, no size": lambda rng: rng.random(dtype=np.float32),
    "random, size=()": lambda rng: rng.random((), np.float32),
    "random, size=0": lambda rng: rng.random(0, np.float32),
    "random, float16": lambda rng: rng.random(500, np.float16),
    "random, other byte order": lambda rng: rng.random(500, ">f4"),
    "random, out= of float64": lambda rng: rng.random(dtype=np.float32, out=np.empty(500)),
    "random, out= of float32 without dtype": lambda rng: rng.random(out=np.empty(500, np.float32)),
    "random, out= of another shape": lambda rng: rng.random((10, 40), np.float32, np.empty((40, 10), np.float32)),
    "random, strided out=": lambda rng: rng.random(dtype=np.float32, out=np.empty(1000, np.float32)[::2]),
    "random, misaligned out=": lambda rng: rng.random(
        dtype=np.float32, out=np.zeros(2001, np.uint8)[1:].view(np.float32)),
    "random, zero-dimensional out=": lambda rng: rng.random(dtype=np.float32, out=np.empty((), np.float32)),
    "random, small out=": lambda rng: rng.random(dtype=np.float32, out=np.empty(MIN_N - 1, np.float32)),
    "random, out= is a list": lambda rng: rng.random(dtype=np.float32, out=[0.0] * 500),
    "standard_exponential, method='inv'": lambda rng: rng.standard_exponential(500, method="inv"),
    "standard_exponential, method='inv', float32": lambda rng: rng.standard_exponential(500, np.float32, "inv"),
    "standard_exponential, unknown method": lambda rng: rng.standard_exponential(500, method="Zig"),
    "standard_exponential, method=None": lambda rng: rng.standard_exponential(500, method=None),
    "standard_exponential, method of a str subclass": lambda rng: rng.standard_exponential(500, method=np.str_("zig")),
    "standard_exponential, no size": lambda rng: rng.standard_exponential(),
    "standard_exponential, no size, float32": lambda rng: rng.standard_exponential(dtype=np.float32),
    "standard_exponential, size=()": lambda rng: rng.standard_exponential(()),
    "standard_exponential, size=0": lambda rng: rng.standard_exponential(0),
    "standard_exponential, size=-1": lambda rng: rng.standard_exponential(-1),
    "standard_exponential, size is a list": lambda rng: rng.standard_exponential([20, 20]),
    "standard_exponential, float16": lambda rng: rng.standard_exponential(500, np.float16),
    "standard_exponential, other byte order": lambda rng: rng.standard_exponential(500, ">f8"),
    "standard_exponential, out= of another type": lambda rng: rng.standard_exponential(out=np.empty(500, np.float32)),
    "standard_exponential, out= of another shape": lambda rng: rng.standard_exponential(
        (10, 40), out=np.empty((40, 10))),
    "standard_exponential, strided out=": lambda rng: rng.standard_exponential(out=np.empty(1000)[::2]),
    "standard_exponential, misaligned out=": lambda rng: rng.standard_exponential(
        out=np.zeros(4001, np.uint8)[1:].view(np.float64)),
    "standard_exponential, small out=": lambda rng: rng.standard_exponential(out=np.empty(MIN_N - 1)),
    "standard_exponential, too many arguments": lambda rng: rng.standard_exponential(500, np.float64, "zig", None, 1),
    "standard_exponential, unknown argument": lambda rng: rng.standard_exponential(500, scale=2.0),
    "exponential, no size": lambda rng: rng.exponential(2.0),
    "exponential, size=()": lambda rng: rng.exponential(size=()),
    "exponential, size=0": lambda rng: rng.exponential(size=0),
    "exponential, size=-1": lambda rng: rng.exponential(size=-1),
    "exponential, size is a list": lambda rng: rng.exponential(size=[20, 20]),
    "exponential, size is a NumPy integer": lambda rng: rng.exponential(size=np.int64(500)),
    "exponential, out=": lambda rng: rng.exponential(size=500, out=np.empty(500)),
    "exponential, argument given twice": lambda rng: rng.exponential(1.0, 500, scale=1.0),
}


def test_calls_left_to_numpy() -> None:
    """Verify every other declined form gives NumPy's own result or error, and its state."""
    _check_calls([(name, call, None) for name, call in CALLS_LEFT.items()])


def test_bound_methods_captured_before_install() -> None:
    """Verify bound methods captured before `install()` still route to hooks."""
    hotkernels.uninstall()
    rng_ref = np.random.default_rng(STREAM_SEED)
    ref_r = rng_ref.random(512)
    ref_n = rng_ref.normal(NORMAL_LOC, NORMAL_SCALE, size=512)
    ref_s32 = rng_ref.standard_normal(512, dtype=np.float32)
    ref_u = rng_ref.uniform(UNIFORM_LOW, UNIFORM_HIGH, 512)
    ref_e = rng_ref.standard_exponential(512)
    ref_x = rng_ref.exponential(EXPONENTIAL_SCALE, 512)

    rng_hk = np.random.default_rng(STREAM_SEED)
    bound_r = rng_hk.random
    bound_n = rng_hk.normal
    bound_s32 = rng_hk.standard_normal
    bound_u = rng_hk.uniform
    bound_e = rng_hk.standard_exponential
    bound_x = rng_hk.exponential

    with hotkernels.enabled():
        got_r = bound_r(512)
        got_n = bound_n(NORMAL_LOC, NORMAL_SCALE, size=512)
        got_s32 = bound_s32(512, dtype=np.float32)
        got_u = bound_u(UNIFORM_LOW, UNIFORM_HIGH, 512)
        got_e = bound_e(512)
        got_x = bound_x(EXPONENTIAL_SCALE, 512)
        rep = hotkernels.report()

    assert np.array_equal(_bits(got_r), _bits(ref_r))
    assert np.array_equal(_bits(got_n), _bits(ref_n))
    assert np.array_equal(_bits(got_s32), _bits(ref_s32))
    assert np.array_equal(_bits(got_u), _bits(ref_u))
    assert np.array_equal(_bits(got_e), _bits(ref_e))
    assert np.array_equal(_bits(got_x), _bits(ref_x))
    counts = {row.name: row.calls for row in rep.kernels}
    assert counts["random_f64"] >= 1
    assert counts["normal_f64"] >= 1
    assert counts["standard_normal_f32"] >= 1
    assert counts["uniform_f64"] >= 1
    assert counts["standard_exponential_f64"] >= 1
    assert counts["exponential_f64"] >= 1


# One draw of each hooked method that a loop serves.
SERVED_DRAWS: dict[str, Callable[[np.random.Generator], object]] = {
    "random": lambda rng: rng.random(MIN_N),
    "random_f32": lambda rng: rng.random(MIN_N, dtype=np.float32),
    "standard_normal": lambda rng: rng.standard_normal(MIN_N),
    "standard_normal_f32": lambda rng: rng.standard_normal(MIN_N, dtype=np.float32),
    "normal": lambda rng: rng.normal(NORMAL_LOC, NORMAL_SCALE, MIN_N),
    "uniform": lambda rng: rng.uniform(UNIFORM_LOW, UNIFORM_HIGH, MIN_N),
    "standard_exponential": lambda rng: rng.standard_exponential(MIN_N),
    "standard_exponential_f32": lambda rng: rng.standard_exponential(MIN_N, dtype=np.float32),
    "exponential": lambda rng: rng.exponential(2.5, MIN_N),
}


class _Interrupted(Exception):
    """What the signal handler of `test_signal_while_waiting_for_the_lock` raises."""


@contextmanager
def _lock_held(lock: object) -> Iterator[threading.Event]:
    """Hold `lock` in another thread for as long as the block runs.

    Args:
        lock: A bit generator's lock.

    Yields:
        An event that makes the other thread release the lock when it is set.
    """
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        """Take the lock, say so, and keep it until told to stop."""
        with lock:
            held.set()
            release.wait(LOCK_LIMIT)

    thread = threading.Thread(target=hold)
    thread.start()
    assert held.wait(LOCK_LIMIT)
    try:
        yield release
    finally:
        release.set()
        thread.join()


@pytest.mark.parametrize("name", SERVED_DRAWS)
def test_signal_while_waiting_for_the_lock(name: str) -> None:
    """Verify an exception from a signal handler ends a draw that waits for the lock, as in NumPy.

    Args:
        name: The draw, a key of `SERVED_DRAWS`.
    """

    def interrupt(signum: int, frame: object) -> None:
        """Raise, as Python's own handler of Ctrl-C does."""
        raise _Interrupted

    rng = np.random.default_rng(STREAM_SEED)
    before = rng.bit_generator.state
    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        with hotkernels.enabled(), _lock_held(rng.bit_generator.lock) as release:
            # If the exception is lost, the draw returns once the lock is free.
            fallback = threading.Timer(5 * LOCK_WAIT, release.set)
            fallback.start()
            signal.setitimer(signal.ITIMER_REAL, LOCK_WAIT)
            with pytest.raises(_Interrupted):
                SERVED_DRAWS[name](rng)
            fallback.cancel()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("name", SERVED_DRAWS)
def test_uninstall_while_a_draw_waits_for_the_lock(name: str) -> None:
    """Verify a draw that declines after `uninstall()` still reaches NumPy.

    The generator is made anew while the draw waits, so the hook declines once it
    has the lock, and NumPy draws from the new bit generator.

    Args:
        name: The draw, a key of `SERVED_DRAWS`.
    """
    hotkernels.uninstall()
    expected = np.asarray(SERVED_DRAWS[name](np.random.default_rng(STREAM_SEED)))
    rng = np.random.default_rng(STREAM_SEED + 1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        hotkernels.install()
        try:
            with _lock_held(rng.bit_generator.lock):
                draw = pool.submit(SERVED_DRAWS[name], rng)
                time.sleep(LOCK_WAIT)
                rng.__init__(np.random.PCG64(STREAM_SEED))
                hotkernels.uninstall()
        finally:
            hotkernels.uninstall()
        got = np.asarray(draw.result(LOCK_LIMIT))
    assert got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("name", SERVED_DRAWS)
def test_replaced_bit_generator_attribute(name: str) -> None:
    """Verify a Generator whose `_bit_generator` was replaced draws what NumPy draws.

    NumPy goes on drawing from the bit generator the Generator was made with.

    Args:
        name: The draw, a key of `SERVED_DRAWS`.
    """

    def run() -> tuple[bytes, dict, dict]:
        """Draw, and return the bytes and the states of the first and the second bit generator."""
        first = np.random.PCG64(STREAM_SEED)
        second = np.random.PCG64(STREAM_SEED + 1)
        rng = np.random.Generator(first)
        rng._bit_generator = second
        drawn = np.asarray(SERVED_DRAWS[name](rng)).tobytes()
        return drawn, first.state, second.state

    hotkernels.uninstall()
    expected = run()
    with hotkernels.enabled():
        assert run() == expected


def test_multithreaded_shared_generator() -> None:
    """Verify concurrent draws on one Generator stay finite and race-free."""
    rng = np.random.default_rng(STREAM_SEED)

    def worker(idx: int) -> bool:
        """Issue interleaved draws of every hooked method."""
        for step in range(THREAD_REPS):
            choice = (idx + step) % 8
            if choice == 0:
                arr = rng.random(THREAD_DRAW_SIZE)
            elif choice == 1:
                arr = rng.normal(1.0, 2.0, size=THREAD_DRAW_SIZE)
            elif choice == 2:
                arr = rng.standard_normal(THREAD_DRAW_SIZE + 1, dtype=np.float32)
            elif choice == 3:
                arr = rng.random(THREAD_DRAW_SIZE + 1, dtype=np.float32)
            elif choice == 4:
                arr = rng.uniform(-1.0, 1.0, THREAD_DRAW_SIZE)
            elif choice == 5:
                arr = rng.standard_exponential(THREAD_DRAW_SIZE + 1, dtype=np.float32)
            elif choice == 6:
                arr = rng.exponential(2.0, THREAD_DRAW_SIZE)
            else:
                arr = rng.standard_normal(THREAD_DRAW_SIZE)
            if not np.all(np.isfinite(arr)):
                return False
        return True

    with hotkernels.enabled():
        with ThreadPoolExecutor(max_workers=THREAD_COUNT) as pool:
            results = list(pool.map(worker, range(THREAD_COUNT)))
    assert all(results)


def test_ziggurat_tables_are_numpys() -> None:
    """Verify every table of ziggurat_tables.h against its recorded digest and the installed NumPy.

    NumPy ships the compiled object the tables come from, `libnpyrandom.a`, and
    each must be in it byte for byte.
    """
    text = TABLES_H.read_text(encoding="ascii")
    digests = dict(re.findall(r"^//   (\w+): ([0-9a-f]{64})$", text, re.MULTILINE))
    arrays = re.findall(r"static const (\w+) hk_zig_(\w+)\[256\] = \{(.*?)\};", text, re.DOTALL)
    assert len(arrays) == len(digests) == 12
    library = Path(np.random.__file__).parent / "lib" / "libnpyrandom.a"
    compiled = library.read_bytes() if library.exists() else None
    for c_type, short_name, body in arrays:
        dtype = TABLE_TYPES[c_type]
        items = [item.strip() for item in body.split(",") if item.strip()]
        values = [float.fromhex(item.rstrip("f")) if "p" in item else int(item.rstrip("UL"), 16) for item in items]
        data = np.array(values, dtype=dtype).tobytes()
        name = short_name.removesuffix("_f") + ("_float" if dtype in (np.float32, np.uint32) else "_double")
        assert hashlib.sha256(data).hexdigest() == digests[name], name
        assert compiled is None or data in compiled, name
