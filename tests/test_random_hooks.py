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
# Fewest elements the hooks take (STANDARD_NORMAL_MIN_N and the others in
# hook_random.c). `integers` takes every draw that is not empty.
MIN_N = 256
# The loops of hook_random.c, by the name report() gives them.
KERNELS = ("standard_normal_f64", "standard_normal_f32", "normal_f64", "random_f64", "random_f32", "uniform_f64",
           "standard_exponential_f64", "standard_exponential_f32", "exponential_f64",
           "integers_i64", "integers_i32", "integers_i16", "integers_i8",
           "integers_u64", "integers_u32", "integers_u16", "integers_u8", "integers_bool")
# The half word a Generator that starts with one has in its cache.
CACHED_UINTEGER = 0xDEADBEEF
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
    record(rng.integers(0, 10, size=(7, 9)))
    record(rng.choice(1000, 33))
    record(rng.integers(0, 200, size=301, dtype=np.uint8))
    record(np.asarray(rng.integers(7)))
    record(rng.random(258, dtype=np.float32))
    record(rng.integers(-(10**15), 10**15, size=77))
    record(rng.integers(0, 2, size=299, dtype=bool))
    record(rng.choice(np.arange(50.0), 401, p=np.full(50, 0.02)))
    record(rng.integers(-3000, 3000, size=259, dtype=np.int16))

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


def _generator(seed: int, cached: bool) -> np.random.Generator:
    """Return a seeded Generator on PCG64.

    Args:
        seed: Seed passed to `np.random.default_rng`.
        cached: Whether it starts with half a word cached. The state is set, not
            drawn, since a draw of `uint32` is served itself.
    """
    rng = np.random.default_rng(seed)
    if cached:
        rng.bit_generator.state = {**rng.bit_generator.state, "has_uint32": 1, "uinteger": CACHED_UINTEGER}
    return rng


def _run_call(call: Callable[[np.random.Generator], object], cached: bool) -> tuple[object, dict]:
    """Run `call` on a fresh Generator and describe what it did to it.

    Args:
        call: Takes the Generator and returns the draw.
        cached: Whether the Generator starts with half a word cached.

    Returns:
        The result as (type, dtype, shape, strides, bytes), or the exception as
        (type, message), and the `bit_generator.state` afterwards.
    """
    rng = _generator(STREAM_SEED, cached)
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


# A closed range of an element type, with a name: each way `integers` reads the
# stream, and for each unit the range that rejects the most and one that rejects
# little or nothing.
INTEGER_RANGES: tuple[tuple[str, type, int, int], ...] = (
    ("i64, ten values", np.int64, 0, 9),
    ("i64, 2**31 + 1 values", np.int64, -(2**31), 0),
    ("i64, 2**32 - 1 values", np.int64, -7, 2**32 - 9),
    ("i64, 2**32 values", np.int64, -(2**62), -(2**62) + 2**32 - 1),
    ("i64, 2**32 + 1 values", np.int64, 5, 2**32 + 5),
    ("i64, 10**12 values", np.int64, 1, 10**12),
    ("i64, 2**63 + 1 values", np.int64, -(2**63), 0),
    ("i64, all", np.int64, -(2**63), 2**63 - 1),
    ("u64, 2**63 + 1 values", np.uint64, 2**63 - 1, 2**64 - 1),
    ("u64, all", np.uint64, 0, 2**64 - 1),
    ("i32, ten values", np.int32, -5, 4),
    ("i32, 2**31 + 1 values", np.int32, -(2**31), 0),
    ("u32, all", np.uint32, 0, 2**32 - 1),
    ("i16, 1000 values", np.int16, -500, 499),
    ("u16, 2**15 + 1 values", np.uint16, 100, 2**15 + 100),
    ("u16, all", np.uint16, 0, 2**16 - 1),
    ("i8, 100 values", np.int8, -50, 49),
    ("u8, 129 values", np.uint8, 127, 255),
    ("u8, 16 values", np.uint8, 3, 18),
    ("i8, all", np.int8, -128, 127),
    ("bool", np.bool_, 0, 1),
)
INTEGER_RANGE_IDS = tuple(name for name, *_ in INTEGER_RANGES)


def _integers_kernel(dtype: type) -> str:
    """Return the name of the kernel that draws an element type."""
    kind = np.dtype(dtype)
    return "integers_bool" if kind.kind == "b" else f"integers_{kind.kind}{8 * kind.itemsize}"


@pytest.mark.parametrize(("name", "dtype", "low", "high"), INTEGER_RANGES, ids=INTEGER_RANGE_IDS)
def test_integers_stream_exact_10m(name: str, dtype: type, low: int, high: int) -> None:
    """Verify 10M integers and the state after them, from both states of the cached half word.

    Args:
        name: Name of the range.
        dtype: Element type.
        low: Lowest value.
        high: Highest value.
    """
    def draw(cached: bool) -> tuple[np.ndarray, dict]:
        """Return the draw, one element longer than an even split of the stream, and the state."""
        rng = _generator(STREAM_SEED, cached)
        return rng.integers(low, high, STREAM_N + 1, dtype, endpoint=True), rng.bit_generator.state

    for cached in (False, True):
        hotkernels.uninstall()
        expected, expected_state = draw(cached)
        with hotkernels.enabled():
            got, got_state = draw(cached)
        assert got.dtype == expected.dtype
        assert np.array_equal(got, expected)
        assert got_state == expected_state
        assert expected.min() >= low and expected.max() <= high


@pytest.mark.parametrize(("name", "dtype", "low", "high"), INTEGER_RANGES, ids=INTEGER_RANGE_IDS)
def test_integers_every_short_size(name: str, dtype: type, low: int, high: int) -> None:
    """Verify every size up to a few steps of the loop, drawn one after another on one stream.

    Each draw starts where the one before it left the cached half word, so the
    sizes meet both states and rejections in every place of a step.

    Args:
        name: Name of the range.
        dtype: Element type.
        low: Lowest value.
        high: Highest value.
    """
    def draw() -> list[tuple[bytes, dict]]:
        """Return the bytes of every draw and the state after it."""
        results = []
        for seed in range(6):
            rng = _generator(seed, seed % 2 == 1)
            for n in (*range(1, 100), *range(250, 300), *range(510, 520)):
                results.append((rng.integers(low, high, n, dtype, endpoint=True).tobytes(), rng.bit_generator.state))
        return results

    hotkernels.uninstall()
    expected = draw()
    with hotkernels.enabled():
        assert draw() == expected


def test_integers_calls_taken() -> None:
    """Verify the kernel, the result and the state of each spelling of a served call."""
    checks: list[Checked] = []
    for name, dtype, low, high in INTEGER_RANGES:
        kernel = _integers_kernel(dtype)
        for n in (1, 2, 16, 255, 500):
            checks.append((f"{name}, {n}", lambda rng, a=(low, high, n, dtype): rng.integers(*a, endpoint=True), kernel))
        checks.append((f"{name}, half open", lambda rng, lo=low, hi=high, t=dtype: rng.integers(lo, hi + 1, 500, t), kernel))
        checks.append((f"{name}, 3D", lambda rng, a=(low, high, (3, 5, 7), dtype): rng.integers(*a, endpoint=True), kernel))
        checks.append((f"{name}, size=()", lambda rng, a=(low, high, (), dtype): rng.integers(*a, endpoint=True), kernel))
        checks.append((f"{name}, no size", lambda rng, a=(low, high, None, dtype): rng.integers(*a, endpoint=True), kernel))
    checks += [
        ("one bound", lambda rng: rng.integers(10, size=5), "integers_i64"),
        ("high=None", lambda rng: rng.integers(10, None), "integers_i64"),
        ("keywords", lambda rng: rng.integers(dtype=np.int16, endpoint=True, size=5, low=-3, high=3), "integers_i16"),
        ("NumPy bounds", lambda rng: rng.integers(np.int8(-3), np.uint64(2**63 - 1), 5), "integers_i64"),
        ("NumPy bounds, uint64", lambda rng: rng.integers(np.uint8(3), np.uint64(2**64 - 1), 5, np.uint64), "integers_u64"),
        ("dtype=int, no size", lambda rng: rng.integers(10, dtype=int), "integers_i64"),
        ("dtype=int, no size, negative", lambda rng: rng.integers(-(2**63), 0, dtype=int), "integers_i64"),
        ("dtype=bool, no size", lambda rng: rng.integers(2, dtype=bool), "integers_bool"),
        ("dtype='bool', no size", lambda rng: rng.integers(2, dtype="bool"), "integers_bool"),
        ("dtype='u2'", lambda rng: rng.integers(9, size=5, dtype="u2"), "integers_u16"),
        ("dtype=np.longlong", lambda rng: rng.integers(9, size=5, dtype=np.longlong), "integers_i64"),
        ("dtype is a descriptor", lambda rng: rng.integers(9, size=5, dtype=np.dtype(np.uint32)), "integers_u32"),
    ]
    _check_calls(checks)


class _IntSubclass(int):
    """An int subclass, which the hook does not read as a bound."""


# Calls of `integers` the hook leaves to NumPy, by what makes them different.
INTEGERS_LEFT: dict[str, Callable[[np.random.Generator], object]] = {
    "one value": lambda rng: rng.integers(5, 6, size=500),
    "one value, endpoint": lambda rng: rng.integers(5, 5, size=500, endpoint=True),
    "one value, no size": lambda rng: rng.integers(1),
    "no values": lambda rng: rng.integers(5, 5, size=500),
    "no values, no size": lambda rng: rng.integers(0),
    "high < low": lambda rng: rng.integers(5, 4, size=500),
    "low out of bounds": lambda rng: rng.integers(-1, 5, size=500, dtype=np.uint8),
    "high out of bounds": lambda rng: rng.integers(0, 257, size=500, dtype=np.uint8),
    "high out of bounds, endpoint": lambda rng: rng.integers(0, 256, size=500, dtype=np.uint8, endpoint=True),
    "high out of bounds, int64": lambda rng: rng.integers(0, 2**63 + 1, size=500),
    "high out of bounds, uint64": lambda rng: rng.integers(0, 2**64 + 1, size=500, dtype=np.uint64),
    "low out of bounds, int64": lambda rng: rng.integers(-(2**63) - 1, 0, size=500),
    "high out of bounds, bool": lambda rng: rng.integers(0, 3, size=500, dtype=bool),
    "bounds of 70 bits": lambda rng: rng.integers(-(2**70), 2**70, size=500),
    "array of lows": lambda rng: rng.integers(np.arange(500), 1000),
    "array of highs and a size": lambda rng: rng.integers(0, [3, 4], size=(250, 2)),
    "0-d array": lambda rng: rng.integers(np.array(10), size=500),
    "float bound": lambda rng: rng.integers(0, 10.7, size=500),
    "np.float64 bound": lambda rng: rng.integers(np.float64(10), size=500),
    "bool bound": lambda rng: rng.integers(False, 10, size=500),
    "np.bool bound": lambda rng: rng.integers(np.bool_(False), 10, size=500),
    "int subclass bound": lambda rng: rng.integers(_IntSubclass(10), size=500),
    "low=None": lambda rng: rng.integers(None, 10, size=500),
    "str bound": lambda rng: rng.integers("ten", size=500),
    "nan bound": lambda rng: rng.integers(0, float("nan"), size=500),
    "dtype=None": lambda rng: rng.integers(10, size=500, dtype=None),
    "dtype=float": lambda rng: rng.integers(10, size=500, dtype=float),
    "dtype, other byte order": lambda rng: rng.integers(10, size=500, dtype=">i8"),
    "dtype, a less usual name": lambda rng: rng.integers(10, size=500, dtype="long"),
    "dtype=np.integer": lambda rng: rng.integers(10, size=500, dtype=np.integer),
    "dtype=object": lambda rng: rng.integers(10, size=500, dtype=object),
    "endpoint=1": lambda rng: rng.integers(10, size=500, endpoint=1),
    "endpoint=None": lambda rng: rng.integers(10, size=500, endpoint=None),
    "endpoint is an array": lambda rng: rng.integers(10, size=500, endpoint=np.ones(2)),
    "size=0": lambda rng: rng.integers(10, size=0),
    "size=(3, 0)": lambda rng: rng.integers(10, size=(3, 0)),
    "size=-1": lambda rng: rng.integers(10, size=-1),
    "size=(-2, -200)": lambda rng: rng.integers(10, size=(-2, -200)),
    "size is a list": lambda rng: rng.integers(10, size=[20, 20]),
    "size is a NumPy integer": lambda rng: rng.integers(10, size=np.int64(500)),
    "size is a float": lambda rng: rng.integers(10, size=500.0),
    "size=True": lambda rng: rng.integers(10, size=True),
    "size overflows": lambda rng: rng.integers(10, size=(2**32, 2**32)),
    "no arguments": lambda rng: rng.integers(),
    "out=": lambda rng: rng.integers(10, size=500, out=np.empty(500, np.int64)),
    "too many arguments": lambda rng: rng.integers(0, 10, 500, np.int64, False, 1),
    "argument given twice": lambda rng: rng.integers(10, 20, high=30),
}


def test_integers_calls_left_to_numpy() -> None:
    """Verify each declined form of `integers` gives NumPy's own result or error, and its state."""
    _check_calls([(name, call, None) for name, call in INTEGERS_LEFT.items()])


def test_integers_too_large_to_allocate() -> None:
    """Verify a size no memory holds raises NumPy's error and leaves the state alone."""
    call = (lambda rng: rng.integers(10, size=2**58), lambda rng: rng.integers(10, size=2**62))
    _check_calls([(f"{index}", item, None) for index, item in enumerate(call)])


@pytest.mark.parametrize("name", ("PCG64DXSM", "MT19937", "SFC64", "Philox"))
def test_integers_on_other_bit_generators(name: str) -> None:
    """Verify `integers` on every other bit generator is NumPy's.

    Args:
        name: Class of `numpy.random`.
    """
    def draw() -> list[bytes]:
        """Return the bytes of draws of each unit, and of a scalar."""
        rng = np.random.Generator(getattr(np.random, name)(STREAM_SEED))
        draws = [rng.integers(low, high, 300, dtype, endpoint=True) for _, dtype, low, high in INTEGER_RANGES]
        return [array.tobytes() for array in (*draws, rng.integers(10))]

    hotkernels.uninstall()
    expected = draw()
    with hotkernels.enabled():
        assert draw() == expected
        counts = {row.name: row.calls for row in hotkernels.report().kernels}
    assert not any(counts[kernel] for kernel in KERNELS)


def test_choice_through_its_inner_calls() -> None:
    """Verify what `choice` draws, and which hook serves the call it makes inside NumPy.

    `choice` has no hook. With replacement it calls `self.integers`, or
    `self.random` when `p` is given. Without replacement and without `p` it draws
    in a loop of its own, which nothing serves.
    """
    items = np.arange(1000) * 1.5
    table = np.arange(3000.0).reshape(1000, 3)
    weights = np.arange(1.0, 1001.0) / 500500.0
    _check_calls([
        ("one index", lambda rng: rng.choice(1000), "integers_i64"),
        ("one element", lambda rng: rng.choice(items), "integers_i64"),
        ("one of a list", lambda rng: rng.choice(["a", "b", "c"]), "integers_i64"),
        ("three indices", lambda rng: rng.choice(1000, 3), "integers_i64"),
        ("indices", lambda rng: rng.choice(1000, 5000), "integers_i64"),
        ("indices, 2D", lambda rng: rng.choice(1000, (50, 41)), "integers_i64"),
        ("indices, shuffle=False", lambda rng: rng.choice(1000, 5000, shuffle=False), "integers_i64"),
        ("more than 2**32 indices to choose from", lambda rng: rng.choice(2**40, 5000), "integers_i64"),
        ("elements", lambda rng: rng.choice(items, 5000), "integers_i64"),
        ("rows", lambda rng: rng.choice(table, 5000), "integers_i64"),
        ("columns", lambda rng: rng.choice(table, 50, axis=1), "integers_i64"),
        ("one index to choose from", lambda rng: rng.choice(1, 500), None),
        ("weighted", lambda rng: rng.choice(1000, 5000, p=weights), "random_f64"),
        ("weighted, short", lambda rng: rng.choice(1000, 5, p=weights), None),
        # Here NumPy gives `random` a size of type np.int64, which the hook does not read.
        ("weighted, without replacement", lambda rng: rng.choice(1000, 300, replace=False, p=weights), None),
        ("without replacement, a hash set", lambda rng: rng.choice(1000, 500, replace=False), None),
        ("without replacement, swaps", lambda rng: rng.choice(20_000, 5000, replace=False), None),
        ("empty population", lambda rng: rng.choice(0, 5), None),
        ("size=0", lambda rng: rng.choice(1000, 0), None),
        ("bytes", lambda rng: rng.bytes(1001), "integers_u32"),
    ])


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
    ref_i = rng_ref.integers(0, 10, 512)

    rng_hk = np.random.default_rng(STREAM_SEED)
    bound_r = rng_hk.random
    bound_n = rng_hk.normal
    bound_s32 = rng_hk.standard_normal
    bound_u = rng_hk.uniform
    bound_e = rng_hk.standard_exponential
    bound_x = rng_hk.exponential
    bound_i = rng_hk.integers

    with hotkernels.enabled():
        got_r = bound_r(512)
        got_n = bound_n(NORMAL_LOC, NORMAL_SCALE, size=512)
        got_s32 = bound_s32(512, dtype=np.float32)
        got_u = bound_u(UNIFORM_LOW, UNIFORM_HIGH, 512)
        got_e = bound_e(512)
        got_x = bound_x(EXPONENTIAL_SCALE, 512)
        got_i = bound_i(0, 10, 512)
        rep = hotkernels.report()

    assert np.array_equal(_bits(got_r), _bits(ref_r))
    assert np.array_equal(_bits(got_n), _bits(ref_n))
    assert np.array_equal(_bits(got_s32), _bits(ref_s32))
    assert np.array_equal(_bits(got_u), _bits(ref_u))
    assert np.array_equal(_bits(got_e), _bits(ref_e))
    assert np.array_equal(_bits(got_x), _bits(ref_x))
    assert np.array_equal(got_i, ref_i)
    counts = {row.name: row.calls for row in rep.kernels}
    assert counts["random_f64"] >= 1
    assert counts["normal_f64"] >= 1
    assert counts["standard_normal_f32"] >= 1
    assert counts["uniform_f64"] >= 1
    assert counts["standard_exponential_f64"] >= 1
    assert counts["exponential_f64"] >= 1
    assert counts["integers_i64"] >= 1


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
    "integers": lambda rng: rng.integers(0, 10, MIN_N),
    "integers_one": lambda rng: rng.integers(10**9),
    "choice": lambda rng: rng.choice(1000, MIN_N),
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
            choice = (idx + step) % 10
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
            elif choice == 7:
                arr = rng.integers(-5, 5, THREAD_DRAW_SIZE + 1, dtype=np.int8)
            elif choice == 8:
                arr = np.array([rng.integers(10) for _ in range(20)])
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
