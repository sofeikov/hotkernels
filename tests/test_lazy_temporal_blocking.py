"""Differential and conservative legality tests for temporal blocking of 2D affine stencil loops."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import time
import warnings
from typing import Any, Callable

import numpy as np
import pytest

import hotkernels
from prototypes.lazy import array, dependences, fuse, get_lazy, replay
from prototypes.lazy.programs import corpus, gray_scott, loop_bench, loops, wave
from prototypes.lazy.programs.corpus import LARGE, SMALL
from prototypes.lazy.programs.vendor.npbench import cavity_flow_numpy

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="temporal blocking replay tests need a CPython 3.12-3.14 GIL build",
)

# Transform label emitted by replay when temporal blocking lowers a stencil loop.
TEMPORAL_TRANSFORM = "temporal-stencil"
# Thread counts verified on every temporal-blocked stencil workload.
THREAD_COUNTS: tuple[int, ...] = (1, 4)
# Warm-up call count before measuring compiled tape hits.
WARMUP_CALLS = 1
# Warm-up step count ensuring counted loops execute at least two iterations during trace.
WARMUP_STEPS = 5

# Step counts exercised on dynamic step-count tapes (covering 0, 1, partial wave, boundary, multi-wave).
WAVE_STEPS: tuple[int, ...] = (0, 1, 2, 3, 5, 8, 9, 16, 17, 50)
GRAY_SCOTT_STEPS: tuple[int, ...] = (0, 1, 2, 3, 7, 8, 9, 17, 50)
CAVITY_NIT_COUNTS: tuple[int, ...] = (1, 2, 3, 5, 8, 10, 17)
CUSTOM_STENCIL_STEPS: tuple[int, ...] = (0, 1, 2, 3, 8, 9, 17)

# Grid shapes spanning small, odd/prime, and L2-spilling dimensions.
PRIME_SHAPE = (67, 73)
SMALL_SQUARE_SHAPE = (32, 32)
LARGE_WAVE_SHAPE = (200, 200)
LARGE_GS_SHAPE = (258, 258)
SMALL_CAVITY_SHAPE = (31, 31)
L2_SPILL_SHAPES: tuple[tuple[int, int], ...] = ((401, 401), (513, 513))

# Physical parameters for wave and cavity_flow differential tests.
WAVE_SPACING = 0.05
WAVE_COURANT = wave.COURANT
CAVITY_NT = 2
CAVITY_DT = 0.001
CAVITY_DX = 0.05
CAVITY_DY = 0.05
CAVITY_RHO = 1.0
CAVITY_NU = 0.1

# Edge floating-point constants and bit patterns for bit-exact IEEE-754 checks.
NEG_ZERO_F64 = -0.0
NEG_ZERO_F32 = np.float32(-0.0)
SUBNORMAL_F64 = float(np.ldexp(1.0, -1074))
SUBNORMAL_F32 = np.float32(np.ldexp(np.float32(1.0), -149))
QNAN_F64_BITS = 0x7FF8000000001234
NEG_QNAN_F64_BITS = 0xFFF8000000005678
QNAN_F32_BITS = 0x7FC01234
NEG_QNAN_F32_BITS = 0xFFC05678

# Conservative upper bound (seconds) verifying cold-path trace+compile does not unroll or hang.
COLD_COMPILE_MAX_SECONDS = 5.0
# Upper bound on tape ops for temporal-blocked stencil loops (O(1) ops, never unrolled by T).
MAX_TEMPORAL_TAPE_OPS = 48

# `OP_TEMPORAL_STENCIL` operand and boundary kind constants from `_replay_internal.h`.
TOPERAND_STATE_CUR = 0
TOPERAND_CONST_2D = 2
TBOUND_FILL = 0

# Non-stencil and non-temporal control cases from `loop_bench`.
EXCLUDED_LOOP_BENCH_NAMES: tuple[str, ...] = (
    "stencil_1d",
    "stencil_2d",
    "stencil_3d",
    "double_buffered_step",
    "order_sensitive_reduction",
    "independent_elementwise",
)


def _float_from_bits(bits: int, dtype: np.dtype) -> float | np.floating:
    """Construct a float scalar preserving an exact IEEE-754 bit pattern.

    Args:
        bits: Unsigned integer bit pattern (32-bit for float32, 64-bit for float64).
        dtype: Target floating-point NumPy dtype.

    Returns:
        Scalar floating-point value with the requested bit representation.
    """
    if np.dtype(dtype) == np.dtype(np.float32):
        return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]
    return float(np.frombuffer(struct.pack("<Q", bits), dtype=np.float64)[0])


def _same_bits(actual: Any, expected: Any) -> bool:
    """Compare nested arrays and scalars bit-for-bit, preserving -0.0 and NaN payloads.

    Args:
        actual: Value produced under test.
        expected: Reference value from plain NumPy.

    Returns:
        True when types, shapes, dtypes, and exact bytes match.
    """
    if isinstance(expected, np.ndarray):
        return (
            isinstance(actual, np.ndarray)
            and actual.dtype == expected.dtype
            and actual.shape == expected.shape
            and actual.tobytes() == expected.tobytes()
            and bool(np.array_equal(actual, expected, equal_nan=True))
        )
    if isinstance(expected, (tuple, list)):
        return (
            type(actual) is type(expected)
            and len(actual) == len(expected)
            and all(_same_bits(one, other) for one, other in zip(actual, expected))
        )
    if isinstance(expected, np.generic):
        return (
            type(actual) is type(expected)
            and np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
        )
    return type(actual) is type(expected) and actual == expected


def _gather_value(value: Any) -> Any:
    """Gather every `LazyArray` inside nested tuples or lists into concrete NumPy arrays.

    Args:
        value: Arbitrary return value from a test function.

    Returns:
        Structure matching `value` with all `LazyArray` leaves materialized.
    """
    if isinstance(value, array.LazyArray):
        return value.gather()
    if isinstance(value, tuple):
        return tuple(_gather_value(item) for item in value)
    if isinstance(value, list):
        return [_gather_value(item) for item in value]
    return value


def _temporal_tiled_count(stats: dict[str, int]) -> int:
    """Read the temporal-blocking counter from `replay.stats()`.

    Args:
        stats: Mapping returned by `replay.stats()`.

    Returns:
        Number of loops lowered to `OP_TEMPORAL_STENCIL`.
    """
    return int(stats.get("temporal_loops_tiled", 0))


def _make_wave_initial(shape: tuple[int, int], dtype: np.dtype | type, seed: int = 7) -> np.ndarray:
    """Create a deterministic initial wave field with zeroed Dirichlet edges.

    Args:
        shape: Two-dimensional grid shape `(H, W)`.
        dtype: Element dtype (`np.float64` or `np.float32`).
        seed: Random generator seed.

    Returns:
        C-contiguous array of `shape` and `dtype` with edges zeroed.
    """
    rng = np.random.default_rng(seed)
    field = rng.standard_normal(shape).astype(dtype)
    field[0, :] = 0.0
    field[-1, :] = 0.0
    field[:, 0] = 0.0
    field[:, -1] = 0.0
    return np.ascontiguousarray(field)


def _make_gray_scott_fields(
    shape: tuple[int, int],
    dtype: np.dtype | type,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic Gray-Scott `(U, V)` fields with distinct non-zero border sentinels.

    Args:
        shape: Two-dimensional grid shape `(H, W)`.
        dtype: Element dtype (`np.float64` or `np.float32`).
        seed: Random generator seed.

    Returns:
        Tuple `(U, V)` of C-contiguous initial fields.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.4, 1.0, shape).astype(dtype)
    v = rng.uniform(0.0, 0.3, shape).astype(dtype)
    # Stamp distinctive border values so untouched-border preservation is observable.
    u[0, :] = np.asarray(-0.25, dtype=dtype)
    u[-1, :] = np.asarray(0.75, dtype=dtype)
    u[:, 0] = np.asarray(1.25, dtype=dtype)
    u[:, -1] = np.asarray(-0.5, dtype=dtype)
    v[0, :] = np.asarray(0.125, dtype=dtype)
    v[-1, :] = np.asarray(-0.125, dtype=dtype)
    v[:, 0] = np.asarray(0.375, dtype=dtype)
    v[:, -1] = np.asarray(-0.375, dtype=dtype)
    return np.ascontiguousarray(u), np.ascontiguousarray(v)


def _make_cavity_fields(shape: tuple[int, int], seed: int = 19) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create deterministic `(u, v, p, b)` arrays for cavity flow / pressure Poisson tests.

    Args:
        shape: Two-dimensional grid shape `(H, W)`.
        seed: Random generator seed.

    Returns:
        Tuple `(u, v, p, b)` of float64 C-contiguous arrays.
    """
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(shape).astype(np.float64) * 0.1
    v = rng.standard_normal(shape).astype(np.float64) * 0.1
    p = rng.standard_normal(shape).astype(np.float64) * 0.2
    b = rng.standard_normal(shape).astype(np.float64) * 0.5
    return (
        np.ascontiguousarray(u),
        np.ascontiguousarray(v),
        np.ascontiguousarray(p),
        np.ascontiguousarray(b),
    )


def _advance_vectorized_typed(
    u: Any,
    u_n: Any,
    u_nm1: Any,
    f_a: Any,
    cx2: float,
    cy2: float,
    dt2: float,
    step1: bool = False,
) -> Any:
    """Same-module copy of `wave.advance_vectorized` so replay admits it as a helper.

    Args:
        u: Output field updated in place.
        u_n: Current field.
        u_nm1: Previous field (unused when `step1` is True).
        f_a: Source field.
        cx2: Squared Courant number along axis 0.
        cy2: Squared Courant number along axis 1.
        dt2: Squared time step.
        step1: True on the initial step from rest.

    Returns:
        Updated `u`.
    """
    if step1:
        cx2 = 0.5 * cx2
        cy2 = 0.5 * cy2
        dt2 = 0.5 * dt2
        d1 = 1
        d2 = 0
    else:
        d1 = 2
        d2 = 1
    u_xx = u_n[:-2, 1:-1] - 2 * u_n[1:-1, 1:-1] + u_n[2:, 1:-1]
    u_yy = u_n[1:-1, :-2] - 2 * u_n[1:-1, 1:-1] + u_n[1:-1, 2:]
    u[1:-1, 1:-1] = (
        d1 * u_n[1:-1, 1:-1] - d2 * u_nm1[1:-1, 1:-1] + cx2 * u_xx + cy2 * u_yy + dt2 * f_a[1:-1, 1:-1]
    )
    u[:, 0] = 0
    u[:, u.shape[1] - 1] = 0
    u[0, :] = 0
    u[u.shape[0] - 1, :] = 0
    return u


def _wave_solve_typed(np_mod: Any, initial: Any, spacing: float, steps: int) -> Any:
    """Solve the 2D wave equation while preserving `initial.dtype` (`float32` or `float64`).

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial field `(H, W)` with zeroed edges.
        spacing: Grid spacing.
        steps: Time steps after the first step.

    Returns:
        Field after the final step.
    """
    dt = WAVE_COURANT * spacing
    cx2 = cy2 = WAVE_COURANT ** 2
    dt2 = dt ** 2
    u_n = np_mod.array(initial)
    u = np_mod.zeros_like(u_n)
    u_nm1 = np_mod.zeros_like(u_n)
    f_a = np_mod.zeros_like(u_n)
    u = _advance_vectorized_typed(u, u_n, u_nm1, f_a, cx2, cy2, dt2, step1=True)
    u_nm1, u_n, u = u_n, u, u_nm1
    for _ in range(steps):
        u = _advance_vectorized_typed(u, u_n, u_nm1, f_a, cx2, cy2, dt2)
        u_nm1, u_n, u = u_n, u, u_nm1
    return u_n


def _nine_point_stencil(np_mod: Any, initial: Any, steps: int) -> Any:
    """Advance an isotropic 9-point stencil with zero Dirichlet borders.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        steps: Number of stencil steps.

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.zeros_like(cur)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = (
            0.25 * cur[1:-1, 1:-1]
            + 0.125 * (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:])
            + 0.0625 * (cur[:-2, :-2] + cur[:-2, 2:] + cur[2:, :-2] + cur[2:, 2:])
        )
        nxt[0, :] = 0.0
        nxt[-1, :] = 0.0
        nxt[:, 0] = 0.0
        nxt[:, -1] = 0.0
        cur, nxt = nxt, cur
    return cur


def _asymmetric_stencil(np_mod: Any, initial: Any, steps: int) -> Any:
    """Advance an asymmetric stencil (`dy_minus=1, dy_plus=2, dx_minus=2, dx_plus=1`).

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array with `H >= 6, W >= 6`.
        steps: Number of stencil steps.

    Returns:
        Updated `(H, W)` array with untouched asymmetric border margins.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    for _ in range(steps):
        nxt[1:-2, 2:-1] = (
            0.2 * cur[1:-2, 2:-1]
            + 0.1 * cur[:-3, 2:-1]
            + 0.15 * cur[2:-1, 2:-1]
            + 0.05 * cur[3:, 2:-1]
            + 0.15 * cur[1:-2, :-3]
            + 0.15 * cur[1:-2, 1:-2]
            + 0.2 * cur[1:-2, 3:]
        )
        cur, nxt = nxt, cur
    return cur


def _five_point_f32_stencil(np_mod: Any, initial: Any, steps: int) -> Any:
    """Advance a 5-point float32 stencil with untouched borders.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `float32` `(H, W)` array.
        steps: Number of stencil steps.

    Returns:
        Updated `float32` `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = 0.2 * (
            cur[1:-1, 1:-1]
            + cur[:-2, 1:-1]
            + cur[2:, 1:-1]
            + cur[1:-1, :-2]
            + cur[1:-1, 2:]
        )
        cur, nxt = nxt, cur
    return cur


def _stencil_const_interior(np_mod: Any, initial: Any, rhs_interior: Any, steps: int) -> Any:
    """Advance a 5-point stencil reading an invariant `(H - 2, W - 2)` forcing array.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        rhs_interior: Invariant `(H - 2, W - 2)` forcing term.
        steps: Number of stencil steps.

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    rhs = np_mod.asarray(rhs_interior)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = (
            0.25 * (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:])
            - 0.1 * rhs
        )
        cur, nxt = nxt, cur
    return cur


def _stencil_const_full(np_mod: Any, initial: Any, rhs_full: Any, steps: int) -> Any:
    """Advance a 5-point stencil reading an invariant `(H, W)` forcing array.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        rhs_full: Invariant `(H, W)` forcing term.
        steps: Number of stencil steps.

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    rhs = np_mod.asarray(rhs_full)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = (
            0.25 * (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:])
            - 0.1 * rhs[1:-1, 1:-1]
        )
        cur, nxt = nxt, cur
    return cur


def _stencil_dynamic_fill(np_mod: Any, initial: Any, edge_val: float, steps: int) -> Any:
    """Advance a 5-point stencil with a runtime scalar Dirichlet boundary value.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        edge_val: Runtime scalar written to all four edges each step.
        steps: Number of stencil steps.

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.zeros_like(cur)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = 0.25 * (
            cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:]
        )
        nxt[0, :] = edge_val
        nxt[-1, :] = edge_val
        nxt[:, 0] = edge_val
        nxt[:, -1] = edge_val
        cur, nxt = nxt, cur
    return cur


def _inplace_overflow_stencil(u: np.ndarray, steps: int) -> np.ndarray:
    """Square-and-diffuse in-place stencil used to trigger controlled overflow mid-wave.

    Args:
        u: Mutable `(H, W)` float64 field modified in place.
        steps: Number of steps.

    Returns:
        Mutated `u`.
    """
    pn = np.empty_like(u)
    for _ in range(steps):
        pn = u.copy()
        u[1:-1, 1:-1] = (
            pn[1:-1, 1:-1] * pn[1:-1, 1:-1]
            + 0.01 * (pn[:-2, 1:-1] + pn[2:, 1:-1] + pn[1:-1, :-2] + pn[1:-1, 2:])
        )
    return u


def _inplace_divide_stencil(u: np.ndarray, v: np.ndarray, num: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Countdown-and-divide in-place stencil used to trigger divide-by-zero mid-wave.

    Args:
        u: Mutable `(H, W)` float64 countdown field modified in place.
        v: Mutable `(H, W)` float64 quotient field modified in place.
        num: Invariant `(H, W)` numerator array.
        steps: Number of steps.

    Returns:
        Tuple `(u, v)`.
    """
    pn = np.empty_like(u)
    for _ in range(steps):
        pn = u.copy()
        u[1:-1, 1:-1] = (
            0.25 * (pn[:-2, 1:-1] + pn[2:, 1:-1] + pn[1:-1, :-2] + pn[1:-1, 2:]) - 1.0
        )
        v[1:-1, 1:-1] = num[1:-1, 1:-1] / pn[1:-1, 1:-1]
    return u, v


def _inplace_invalid_stencil(u: np.ndarray, steps: int) -> np.ndarray:
    """Grow-then-trigger-NaN in-place stencil used to test `invalid='raise'` mid-wave.

    Args:
        u: Mutable `(H, W)` float64 field modified in place.
        steps: Number of steps (`inf - inf` triggers once magnitude overflows).

    Returns:
        Mutated `u`.
    """
    pn = np.empty_like(u)
    for _ in range(steps):
        pn = u.copy()
        sq = pn[1:-1, 1:-1] * pn[1:-1, 1:-1]
        u[1:-1, 1:-1] = sq - 0.5 * sq + 0.01 * (
            pn[:-2, 1:-1] + pn[2:, 1:-1] + pn[1:-1, :-2] + pn[1:-1, 2:]
        )
    return u


def _live_out_scratch_stencil(np_mod: Any, initial: Any, steps: int) -> tuple[Any, Any]:
    """Stencil whose per-step scratch `tmp` escapes the loop and MUST NOT be temporal-tiled.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        steps: Positive number of steps.

    Returns:
        Tuple `(cur, tmp)` where `tmp` is read after the loop ends.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    tmp = np_mod.zeros((initial.shape[0] - 2, initial.shape[1] - 2), dtype=initial.dtype)
    for _ in range(steps):
        tmp = 0.25 * (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:])
        nxt[1:-1, 1:-1] = tmp + 0.1 * cur[1:-1, 1:-1]
        cur, nxt = nxt, cur
    return cur, tmp * 2.0


def _broadcast_col_stencil(np_mod: Any, initial: Any, col_bias: Any, steps: int) -> Any:
    """Stencil with a `col_strides == 0` column-broadcast operand that MUST be excluded.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        col_bias: `(H - 2, 1)` column vector broadcast across columns.
        steps: Number of steps.

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    bias = np_mod.asarray(col_bias)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = 0.25 * (
            cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:]
        ) + bias
        cur, nxt = nxt, cur
    return cur


def _four_buffer_rotation_stencil(np_mod: Any, initial: Any, steps: int) -> Any:
    """Stencil with `k=4` cyclic buffer rotation that MUST be conservatively excluded.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        steps: Number of steps.

    Returns:
        Final rotated field.
    """
    a = np_mod.array(initial)
    b = np_mod.array(initial)
    c = np_mod.array(initial)
    d = np_mod.zeros_like(a)
    for _ in range(steps):
        d[1:-1, 1:-1] = 0.25 * (
            a[:-2, 1:-1] + b[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]
        )
        a, b, c, d = b, c, d, a
    return c


def _intrastep_raw_hazard_stencil(np_mod: Any, initial: Any, steps: int) -> Any:
    """Stencil where two interior updates read/write the same state in one step (MUST exclude).

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        steps: Number of steps.

    Returns:
        Updated `(H, W)` array.
    """
    u = np_mod.array(initial)
    for _ in range(steps):
        u[1:-1, 1:-1] = 0.5 * u[1:-1, 1:-1] + 0.125 * (
            u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        )
        u[1:-1, 1:-1] = 0.5 * u[1:-1, 1:-1] + 0.125 * (
            u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        )
    return u


def _nested_stencil_loop(np_mod: Any, initial: Any, outer_steps: int, inner_steps: int) -> Any:
    """Nested stencil loop whose outer loop contains an inner loop and MUST NOT be outer-tiled.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        outer_steps: Outer iteration count.
        inner_steps: Inner iteration count (even so outer plain-mode tracer keeps buffer order).

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    for _ in range(outer_steps):
        for _ in range(inner_steps):
            nxt[1:-1, 1:-1] = 0.25 * (
                cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:]
            )
            cur, nxt = nxt, cur
        cur[1:-1, 1:-1] = cur[1:-1, 1:-1] + 0.01
    return cur


def _nested_snapshot_stencil(np_mod: Any, initial: Any, outer_steps: int, inner_steps: int) -> Any:
    """Nested non-rotated snapshot stencil: inner loop tiles while outer loop stays untiled.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        outer_steps: Outer iteration count.
        inner_steps: Inner snapshot stencil iteration count.

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    for _ in range(outer_steps):
        for _ in range(inner_steps):
            pn = cur.copy()
            cur[1:-1, 1:-1] = 0.25 * (
                pn[:-2, 1:-1] + pn[2:, 1:-1] + pn[1:-1, :-2] + pn[1:-1, 2:]
            )
        cur[1:-1, 1:-1] += 0.01
    return cur


def _boundary_only_non_rotated_state(np_mod: Any, u_init: Any, v_init: Any, steps: int) -> tuple[Any, Any]:
    """Non-rotated loop where `u` receives only boundary writes while `v` gets interior updates.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        u_init: Initial `(H, W)` array for `u`.
        v_init: Initial `(H, W)` array for `v`.
        steps: Iteration count.

    Returns:
        Tuple `(u, v)`.
    """
    u = np_mod.array(u_init)
    v = np_mod.array(v_init)
    for _ in range(steps):
        v[1:-1, 1:-1] = 0.25 * (
            u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        )
        u[0, :] = 0.0
    return u, v


def _doubly_nested_live_scratch_stencil(np_mod: Any, initial: Any, steps: int) -> Any:
    """Doubly-nested loop reading an inner-loop scratch array between middle and outer loops.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        initial: Initial `(H, W)` array.
        steps: Inner stencil iteration count.

    Returns:
        Updated `(H, W)` array.
    """
    cur = np_mod.array(initial)
    nxt = np_mod.array(initial)
    tmp = np_mod.zeros((initial.shape[0] - 2, initial.shape[1] - 2), dtype=initial.dtype)
    for _ in range(2):
        for _ in range(2):
            for _ in range(steps):
                tmp = 0.25 * (
                    cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:]
                )
                nxt[1:-1, 1:-1] = tmp + 0.1 * cur[1:-1, 1:-1]
                cur, nxt = nxt, cur
        cur[1:-1, 1:-1] = cur[1:-1, 1:-1] + 0.05 * tmp
    return cur


def _rotated_mismatched_borders_stencil(np_mod: Any, cur_init: Any, nxt_init: Any, steps: int) -> Any:
    """Rotated 2-buffer stencil starting with distinct `-0.0` vs `+0.0` border bits.

    Args:
        np_mod: `numpy` module or lazy stand-in.
        cur_init: Initial `cur` array.
        nxt_init: Initial `nxt` array.
        steps: Number of steps.

    Returns:
        Final `cur` array.
    """
    cur = np_mod.array(cur_init)
    nxt = np_mod.array(nxt_init)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = 0.25 * (
            cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:]
        )
        cur, nxt = nxt, cur
    return cur


def _inplace_underflow_stencil(u: np.ndarray, steps: int) -> np.ndarray:
    """Scale-down in-place stencil used to trigger `FE_UNDERFLOW` on step >= 1.

    Args:
        u: Mutable `(H, W)` float64 field modified in place.
        steps: Number of steps.

    Returns:
        Mutated `u`.
    """
    pn = np.empty_like(u)
    for _ in range(steps):
        pn = u.copy()
        u[1:-1, 1:-1] = (
            0.25 * (pn[:-2, 1:-1] + pn[2:, 1:-1] + pn[1:-1, :-2] + pn[1:-1, 2:]) * 1e-100
        )
    return u


def _inplace_two_input_stencil(u: np.ndarray, v: np.ndarray, steps: int) -> np.ndarray:
    """In-place stencil reading both `u` (via snapshot) and invariant `v`.

    Args:
        u: Mutable `(H, W)` float64 array updated in place.
        v: Read-only `(H, W)` float64 forcing array (must not alias `u` for temporal tiling).
        steps: Number of steps.

    Returns:
        Mutated `u`.
    """
    pn = np.empty_like(u)
    for _ in range(steps):
        pn = u.copy()
        u[1:-1, 1:-1] = 0.25 * (
            pn[:-2, 1:-1] + pn[2:, 1:-1] + pn[1:-1, :-2] + pn[1:-1, 2:]
        ) + 0.1 * v[1:-1, 1:-1]
    return u


@pytest.fixture(autouse=True)
def _clean_replay_and_fuse() -> Any:
    """Ensure replay and fusion start and end clean around every test."""
    replay.disable()
    replay.clear()
    fuse.disable()
    yield
    replay.disable()
    replay.clear()
    fuse.disable()


# ---------------------------------------------------------------------------
# Wave 2D (float64 & float32, dynamic steps, dynamic threads, prime & large)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREAD_COUNTS)
@pytest.mark.parametrize("shape", [SMALL_SQUARE_SHAPE, PRIME_SHAPE, LARGE_WAVE_SHAPE])
def test_wave_f64_temporal_blocking_bit_exact(shape: tuple[int, int], threads: int) -> None:
    """`wave.solve` compiles one temporal-blocked tape and matches NumPy across all step counts."""
    initial = _make_wave_initial(shape, np.float64, seed=101)
    expected_by_steps = {
        steps: wave.solve(np, initial, WAVE_SPACING, steps)
        for steps in WAVE_STEPS
    }
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Warm up with a positive step count so the counted loop traces cleanly.
                got_warm = array.gather(wave.solve(lazy_np, initial, WAVE_SPACING, WARMUP_STEPS))[0]
                assert _same_bits(got_warm, expected_by_steps[WARMUP_STEPS])
                warm_tape_ops = replay.stats()["tape_ops"]
                for steps in WAVE_STEPS:
                    got = array.gather(wave.solve(lazy_np, initial, WAVE_SPACING, steps))[0]
                    assert _same_bits(got, expected_by_steps[steps]), f"wave f64 {shape} T={steps} t={threads}"
                st = replay.stats()
        finally:
            replay.disable()

    assert st["tapes_compiled"] <= 2
    assert st["hits"] >= sum(1 for s in WAVE_STEPS if s >= 1)
    assert warm_tape_ops <= MAX_TEMPORAL_TAPE_OPS
    assert _temporal_tiled_count(st) == 1
    assert replay.loop_classes(wave.solve.__code__) == [dependences.STENCIL]
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(wave.solve.__code__)


def test_wave_dynamic_set_threads_on_compiled_tape() -> None:
    """Changing thread count via `fuse.set_threads(4)` affects an already-compiled tape bit-for-bit."""
    initial = _make_wave_initial(LARGE_WAVE_SHAPE, np.float64, seed=103)
    expected = wave.solve(np, initial, WAVE_SPACING, 17)
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=1)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got_t1 = array.gather(wave.solve(lazy_np, initial, WAVE_SPACING, 17))[0]
                assert _same_bits(got_t1, expected)
                tapes_before = replay.stats()["tapes_compiled"]
                fuse.set_threads(4)
                got_t4 = array.gather(wave.solve(lazy_np, initial, WAVE_SPACING, 17))[0]
                assert _same_bits(got_t4, expected)
                st = replay.stats()
        finally:
            replay.disable()

    assert tapes_before == 1 and st["tapes_compiled"] == 1
    assert st["hits"] >= 1
    assert _temporal_tiled_count(st) >= 1
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(wave.solve.__code__)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
@pytest.mark.parametrize("shape", [PRIME_SHAPE, (131, 139)])
def test_wave_f32_temporal_blocking_bit_exact(shape: tuple[int, int], threads: int) -> None:
    """Typed float32 wave equation temporal-blocks and matches NumPy bit-for-bit."""
    initial = _make_wave_initial(shape, np.float32, seed=107)
    expected_by_steps = {
        steps: _wave_solve_typed(np, initial, WAVE_SPACING, steps)
        for steps in WAVE_STEPS
    }
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = array.gather(_wave_solve_typed(lazy_np, initial, WAVE_SPACING, WARMUP_STEPS))[0]
                for steps in WAVE_STEPS:
                    got = array.gather(_wave_solve_typed(lazy_np, initial, WAVE_SPACING, steps))[0]
                    assert _same_bits(got, expected_by_steps[steps]), f"wave f32 {shape} T={steps} t={threads}"
                st = replay.stats()
        finally:
            replay.disable()

    assert st["tapes_compiled"] <= 2
    assert st["hits"] >= sum(1 for s in WAVE_STEPS if s >= 1)
    assert _temporal_tiled_count(st) == 1
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(_wave_solve_typed.__code__)


# ---------------------------------------------------------------------------
# Gray-Scott (float64 & float32, border preservation, identity preservation)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREAD_COUNTS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shape", [(34, 34), PRIME_SHAPE, LARGE_GS_SHAPE])
def test_gray_scott_temporal_blocking_bit_exact_and_identity(
    shape: tuple[int, int],
    dtype: type,
    threads: int,
) -> None:
    """`gray_scott.simulate` preserves input identity, untouched borders, and exact bits."""
    u0, v0 = _make_gray_scott_fields(shape, dtype, seed=211)
    expected_by_steps = {
        steps: gray_scott.simulate(np, u0.copy(), v0.copy(), steps)
        for steps in GRAY_SCOTT_STEPS
    }
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wu, wv = lazy_np.array(u0), lazy_np.array(v0)
                w_out_u, w_out_v = gray_scott.simulate(lazy_np, wu, wv, WARMUP_STEPS)
                assert w_out_u is wu and w_out_v is wv
                _ = array.gather(w_out_u, w_out_v)
                for steps in GRAY_SCOTT_STEPS:
                    lu, lv = lazy_np.array(u0), lazy_np.array(v0)
                    out_u, out_v = gray_scott.simulate(lazy_np, lu, lv, steps)
                    assert out_u is lu and out_v is lv
                    gu, gv = array.gather(out_u, out_v)
                    ref_u, ref_v = expected_by_steps[steps]
                    assert _same_bits(gu, ref_u), f"gray_scott U {dtype} {shape} T={steps} t={threads}"
                    assert _same_bits(gv, ref_v), f"gray_scott V {dtype} {shape} T={steps} t={threads}"
                    # Explicit untouched border byte checks on all 4 edges.
                    assert gu[0, :].tobytes() == u0[0, :].tobytes()
                    assert gu[-1, :].tobytes() == u0[-1, :].tobytes()
                    assert gu[:, 0].tobytes() == u0[:, 0].tobytes()
                    assert gu[:, -1].tobytes() == u0[:, -1].tobytes()
                    assert gv[0, :].tobytes() == v0[0, :].tobytes()
                    assert gv[-1, :].tobytes() == v0[-1, :].tobytes()
                    assert gv[:, 0].tobytes() == v0[:, 0].tobytes()
                    assert gv[:, -1].tobytes() == v0[:, -1].tobytes()
                st = replay.stats()
        finally:
            replay.disable()

    assert st["tapes_compiled"] == 1
    assert st["hits"] >= sum(1 for s in GRAY_SCOTT_STEPS if s >= 1)
    assert _temporal_tiled_count(st) == 1
    assert replay.loop_classes(gray_scott.simulate.__code__) == [dependences.STENCIL]
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(gray_scott.simulate.__code__)


# ---------------------------------------------------------------------------
# Cavity flow (pressure_poisson inner loop, Neumann/Dirichlet corners, L2-spilling)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREAD_COUNTS)
@pytest.mark.parametrize("shape", [SMALL_CAVITY_SHAPE, PRIME_SHAPE])
def test_pressure_poisson_temporal_blocking_bit_exact(shape: tuple[int, int], threads: int) -> None:
    """`pressure_poisson` matches NumPy corners, Neumann/Dirichlet walls, and invariant `b`."""
    _, _, p0, b0 = _make_cavity_fields(shape, seed=307)
    expected_by_nit: dict[int, np.ndarray] = {}
    for nit in CAVITY_NIT_COUNTS:
        ref_p = p0.copy()
        cavity_flow_numpy.pressure_poisson(nit, ref_p, CAVITY_DX, CAVITY_DY, b0)
        expected_by_nit[nit] = ref_p

    lazy_np = get_lazy()
    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings(), corpus.numpy_of(lazy_np, cavity_flow_numpy):
                warnings.simplefilter("ignore")
                lp_w, lb_w = lazy_np.array(p0), lazy_np.array(b0)
                cavity_flow_numpy.pressure_poisson(WARMUP_STEPS, lp_w, CAVITY_DX, CAVITY_DY, lb_w)
                _ = array.gather(lp_w, lb_w)
                for nit in CAVITY_NIT_COUNTS:
                    lp = lazy_np.array(p0)
                    lb = lazy_np.array(b0)
                    cavity_flow_numpy.pressure_poisson(nit, lp, CAVITY_DX, CAVITY_DY, lb)
                    gp, gb = array.gather(lp, lb)
                    assert _same_bits(gp, expected_by_nit[nit]), f"poisson {shape} nit={nit} t={threads}"
                    assert _same_bits(gb, b0), "invariant `b` must remain untouched"
                st = replay.stats()
        finally:
            replay.disable()

    assert st["tapes_compiled"] == 1
    assert st["hits"] >= len(CAVITY_NIT_COUNTS)
    assert _temporal_tiled_count(st) >= 1
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(cavity_flow_numpy.pressure_poisson.__code__)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
@pytest.mark.parametrize("shape", L2_SPILL_SHAPES)
def test_pressure_poisson_l2_spilling_bit_exact(shape: tuple[int, int], threads: int) -> None:
    """L2-spilling `(401, 401)` and `(513, 513)` `pressure_poisson` runs match NumPy bit-for-bit."""
    _, _, p0, b0 = _make_cavity_fields(shape, seed=313)
    nit_cases = (1, 8, 10, 17)
    expected_by_nit: dict[int, np.ndarray] = {}
    for nit in nit_cases:
        ref_p = p0.copy()
        cavity_flow_numpy.pressure_poisson(nit, ref_p, CAVITY_DX, CAVITY_DY, b0)
        expected_by_nit[nit] = ref_p

    lazy_np = get_lazy()
    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings(), corpus.numpy_of(lazy_np, cavity_flow_numpy):
                warnings.simplefilter("ignore")
                lp_w, lb_w = lazy_np.array(p0), lazy_np.array(b0)
                cavity_flow_numpy.pressure_poisson(WARMUP_STEPS, lp_w, CAVITY_DX, CAVITY_DY, lb_w)
                _ = array.gather(lp_w, lb_w)
                for nit in nit_cases:
                    lp = lazy_np.array(p0)
                    lb = lazy_np.array(b0)
                    cavity_flow_numpy.pressure_poisson(nit, lp, CAVITY_DX, CAVITY_DY, lb)
                    gp, gb = array.gather(lp, lb)
                    assert _same_bits(gp, expected_by_nit[nit]), f"poisson L2 {shape} nit={nit} t={threads}"
                    assert _same_bits(gb, b0)
                st = replay.stats()
        finally:
            replay.disable()

    assert st["tapes_compiled"] == 1
    assert _temporal_tiled_count(st) >= 1
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(cavity_flow_numpy.pressure_poisson.__code__)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_cavity_flow_full_nested_bit_exact(threads: int) -> None:
    """Full `cavity_flow` (`nt=2`) tiles its inner `pressure_poisson` loop and matches NumPy."""
    shape = (61, 61)
    u0, v0, p0, _ = _make_cavity_fields(shape, seed=317)
    nit_cases = (1, 2, 3, 5, 8, 10, 17)
    expected_by_nit: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for nit in nit_cases:
        ru, rv, rp = u0.copy(), v0.copy(), p0.copy()
        cavity_flow_numpy.cavity_flow(
            shape[1], shape[0], CAVITY_NT, nit, ru, rv, CAVITY_DT, CAVITY_DX, CAVITY_DY, rp, CAVITY_RHO, CAVITY_NU,
        )
        expected_by_nit[nit] = (ru, rv, rp)

    lazy_np = get_lazy()
    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings(), corpus.numpy_of(lazy_np, cavity_flow_numpy):
                warnings.simplefilter("ignore")
                wu, wv, wp = lazy_np.array(u0), lazy_np.array(v0), lazy_np.array(p0)
                cavity_flow_numpy.cavity_flow(
                    shape[1], shape[0], CAVITY_NT, WARMUP_STEPS, wu, wv,
                    CAVITY_DT, CAVITY_DX, CAVITY_DY, wp, CAVITY_RHO, CAVITY_NU,
                )
                _ = array.gather(wu, wv, wp)
                wu2, wv2, wp2 = lazy_np.array(u0), lazy_np.array(v0), lazy_np.array(p0)
                cavity_flow_numpy.cavity_flow(
                    shape[1], shape[0], CAVITY_NT, WARMUP_STEPS, wu2, wv2,
                    CAVITY_DT, CAVITY_DX, CAVITY_DY, wp2, CAVITY_RHO, CAVITY_NU,
                )
                got_warm = tuple(array.gather(wu2, wv2, wp2))
                assert _same_bits(got_warm, expected_by_nit[WARMUP_STEPS])
                st_warm = replay.stats()
                for nit in nit_cases:
                    lu, lv, lp = lazy_np.array(u0), lazy_np.array(v0), lazy_np.array(p0)
                    cavity_flow_numpy.cavity_flow(
                        shape[1], shape[0], CAVITY_NT, nit, lu, lv,
                        CAVITY_DT, CAVITY_DX, CAVITY_DY, lp, CAVITY_RHO, CAVITY_NU,
                    )
                    got = tuple(array.gather(lu, lv, lp))
                    assert _same_bits(got, expected_by_nit[nit]), f"cavity_flow nit={nit} t={threads}"
        finally:
            replay.disable()

    assert st_warm["tapes_compiled"] == 1
    assert st_warm["hits"] >= 1
    assert _temporal_tiled_count(st_warm) == 1
    assert replay.loop_transforms(cavity_flow_numpy.cavity_flow.__code__).count(TEMPORAL_TRANSFORM) == 1


# ---------------------------------------------------------------------------
# Generic 2D affine stencil shapes (non-workload-specific!)
# ---------------------------------------------------------------------------

def _run_generic_stencil_suite(
    fn: Callable[..., Any],
    make_args: Callable[[int], tuple[Any, ...]],
    steps_seq: tuple[int, ...],
    threads: int,
    expect_tiled: bool = True,
) -> dict[str, int]:
    """Run a generic stencil function across `steps_seq`, verifying bit-exactness vs NumPy.

    Args:
        fn: Stencil callable accepting `(np_mod, *args)`.
        make_args: Callable returning arguments for a given step count.
        steps_seq: Sequence of step counts to verify.
        threads: Worker thread count for `fuse.enable`.
        expect_tiled: Whether temporal tiling is expected for `fn`.

    Returns:
        Final `replay.stats()` dictionary.
    """
    expected = {steps: fn(np, *make_args(steps)) for steps in steps_seq}
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = array.gather(fn(lazy_np, *make_args(WARMUP_STEPS)))[0]
                for steps in steps_seq:
                    got = array.gather(fn(lazy_np, *make_args(steps)))[0]
                    assert _same_bits(got, expected[steps]), f"{fn.__name__} T={steps} t={threads}"
                st = replay.stats()
        finally:
            replay.disable()

    has_zero = 0 in steps_seq
    assert st["tapes_compiled"] <= (2 if has_zero else 1)
    if expect_tiled:
        assert _temporal_tiled_count(st) == 1
        assert st["hits"] >= sum(1 for s in steps_seq if s >= 1)
        assert TEMPORAL_TRANSFORM in replay.loop_transforms(fn.__code__)
    return st


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_custom_nine_point_stencil_bit_exact(threads: int) -> None:
    """Generic 9-point stencil with Dirichlet walls is temporal-tiled and bit-exact."""
    initial = _make_wave_initial(PRIME_SHAPE, np.float64, seed=401)
    _run_generic_stencil_suite(
        _nine_point_stencil,
        lambda steps: (initial, steps),
        CUSTOM_STENCIL_STEPS,
        threads,
    )


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_custom_asymmetric_halo_stencil_bit_exact(threads: int) -> None:
    """Generic asymmetric stencil (`dy_minus=1, dy_plus=2, dx_minus=2, dx_plus=1`) is bit-exact."""
    rng = np.random.default_rng(409)
    initial = np.ascontiguousarray(rng.standard_normal(PRIME_SHAPE))
    _run_generic_stencil_suite(
        _asymmetric_stencil,
        lambda steps: (initial, steps),
        CUSTOM_STENCIL_STEPS,
        threads,
    )


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_custom_f32_five_point_stencil_bit_exact(threads: int) -> None:
    """Generic float32 5-point stencil is temporal-tiled and bit-exact on prime grid."""
    rng = np.random.default_rng(419)
    initial = np.ascontiguousarray(rng.standard_normal(PRIME_SHAPE).astype(np.float32))
    _run_generic_stencil_suite(
        _five_point_f32_stencil,
        lambda steps: (initial, steps),
        CUSTOM_STENCIL_STEPS,
        threads,
    )


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_custom_const2d_interior_and_full_bit_exact(threads: int) -> None:
    """Invariant `CONST_2D` arrays of shape `(H - 2, W - 2)` and `(H, W)` both match NumPy."""
    rng = np.random.default_rng(421)
    initial = np.ascontiguousarray(rng.standard_normal(PRIME_SHAPE))
    rhs_interior = np.ascontiguousarray(rng.uniform(-1.0, 1.0, (PRIME_SHAPE[0] - 2, PRIME_SHAPE[1] - 2)))
    rhs_full = np.ascontiguousarray(rng.uniform(-1.0, 1.0, PRIME_SHAPE))

    _run_generic_stencil_suite(
        _stencil_const_interior,
        lambda steps: (initial, rhs_interior, steps),
        CUSTOM_STENCIL_STEPS,
        threads,
    )
    _run_generic_stencil_suite(
        _stencil_const_full,
        lambda steps: (initial, rhs_full, steps),
        CUSTOM_STENCIL_STEPS,
        threads,
    )


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_custom_dynamic_scalar_fill_boundary_bit_exact(threads: int) -> None:
    """Dynamic scalar `OP_FILL` boundary condition matches NumPy bit-for-bit across values."""
    rng = np.random.default_rng(431)
    initial = np.ascontiguousarray(rng.standard_normal(PRIME_SHAPE))
    edge_values = (0.0, -1.25, 3.5)
    expected = {
        (edge_val, steps): _stencil_dynamic_fill(np, initial, edge_val, steps)
        for edge_val in edge_values
        for steps in (0, 1, 3, 9, 17)
    }
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = array.gather(_stencil_dynamic_fill(lazy_np, initial, 0.5, WARMUP_STEPS))[0]
                for (edge_val, steps), ref in expected.items():
                    got = array.gather(_stencil_dynamic_fill(lazy_np, initial, edge_val, steps))[0]
                    assert _same_bits(got, ref), f"dynamic fill edge={edge_val} T={steps} t={threads}"
                st = replay.stats()
        finally:
            replay.disable()

    assert _temporal_tiled_count(st) >= 1
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(_stencil_dynamic_fill.__code__)


# ---------------------------------------------------------------------------
# Edge IEEE-754 bit patterns (-0.0, subnormals, quiet NaN payloads)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREAD_COUNTS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_edge_ieee754_bits_preserved_interior_and_border(dtype: type, threads: int) -> None:
    """`-0.0`, subnormals, and quiet NaN payloads in interior/border match NumPy bit-for-bit."""
    u0, v0 = _make_gray_scott_fields((41, 47), dtype, seed=503)
    is_f32 = np.dtype(dtype) == np.dtype(np.float32)
    neg_zero = NEG_ZERO_F32 if is_f32 else NEG_ZERO_F64
    subnormal = SUBNORMAL_F32 if is_f32 else SUBNORMAL_F64
    qnan = _float_from_bits(QNAN_F32_BITS if is_f32 else QNAN_F64_BITS, np.dtype(dtype))
    neg_qnan = _float_from_bits(NEG_QNAN_F32_BITS if is_f32 else NEG_QNAN_F64_BITS, np.dtype(dtype))

    # Place special bit patterns in both untouched border cells and interior cells.
    # Keep distinct NaN payloads in separated regions so they never collide over T=9 steps
    # (NaN + finite has one deterministic payload; NaN_A + NaN_B depends on operand order).
    u0[0, 22] = neg_zero
    u0[-1, 22] = subnormal
    v0[20, 0] = neg_zero
    v0[20, -1] = subnormal
    u0[20, 22] = neg_zero
    u0[21, 23] = subnormal
    v0[20, 22] = neg_zero
    v0[21, 23] = subnormal

    # Top-left region (qnan only, reach <= row 13 / col 13 over T=9).
    u0[3, 0] = qnan
    u0[4, 4] = qnan

    # Bottom-right region (neg_qnan only, reach >= row 27 / col 33 over T=9).
    u0[37, -1] = neg_qnan
    v0[-1, 43] = neg_qnan
    u0[36, 42] = neg_qnan

    steps_to_check = (0, 1, 3, 9)
    expected = {s: gray_scott.simulate(np, u0.copy(), v0.copy(), s) for s in steps_to_check}
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wu, wv = _make_gray_scott_fields((41, 47), dtype, seed=509)
                lwu, lwv = lazy_np.array(wu), lazy_np.array(wv)
                _ = array.gather(*gray_scott.simulate(lazy_np, lwu, lwv, WARMUP_STEPS))
                for steps in steps_to_check:
                    lu, lv = lazy_np.array(u0), lazy_np.array(v0)
                    gu, gv = array.gather(*gray_scott.simulate(lazy_np, lu, lv, steps))
                    ref_u, ref_v = expected[steps]
                    assert _same_bits(gu, ref_u), f"edge bits U {dtype} T={steps} t={threads}"
                    assert _same_bits(gv, ref_v), f"edge bits V {dtype} T={steps} t={threads}"
                st = replay.stats()
        finally:
            replay.disable()

    assert _temporal_tiled_count(st) >= 1
    assert TEMPORAL_TRANSFORM in replay.loop_transforms(gray_scott.simulate.__code__)


# ---------------------------------------------------------------------------
# Transactional FP rollback under `np.errstate`
# ---------------------------------------------------------------------------

def test_transactional_fp_rollback_overflow_mid_wave_and_step0() -> None:
    """Mid-wave and step-0 overflow raises `FloatingPointError`, rolls back, and increments `fp_fallbacks`."""
    shape = (49, 53)
    rng = np.random.default_rng(601)
    u_safe = np.ascontiguousarray(rng.uniform(0.1, 0.5, shape))

    # Step-0 immediate overflow (`1e200 ** 2` overflows on step 0 before mutating `u`).
    u_step0_init = np.ascontiguousarray(np.full(shape, 0.5, dtype=np.float64))
    u_step0_init[24, 26] = 1e200

    # Mid-wave overflow (`1e4 ** (2**6) = 1e256 -> step 6 overflows > 1e308`).
    u_mid_init = np.ascontiguousarray(np.full(shape, 0.25, dtype=np.float64))
    u_mid_init[24, 26] = 1e4

    # Capture NumPy reference exception & post-exception input state.
    u_mid_np = u_mid_init.copy()
    with np.errstate(all="ignore", over="raise"):
        with pytest.raises(FloatingPointError):
            _inplace_overflow_stencil(u_mid_np, 10)

    u_step0_np = u_step0_init.copy()
    with np.errstate(all="ignore", over="raise"):
        with pytest.raises(FloatingPointError):
            _inplace_overflow_stencil(u_step0_np, 10)
    assert u_step0_np.tobytes() == u_step0_init.tobytes()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=4)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _inplace_overflow_stencil(u_safe.copy(), 10)
                assert _temporal_tiled_count(replay.stats()) >= 1
                assert TEMPORAL_TRANSFORM in replay.loop_transforms(_inplace_overflow_stencil.__code__)

                fb_before = replay.stats()["fp_fallbacks"]
                u_step0_replay = u_step0_init.copy()
                with np.errstate(all="ignore", over="raise"):
                    with pytest.raises(FloatingPointError):
                        _inplace_overflow_stencil(u_step0_replay, 10)
                assert replay.stats()["fp_fallbacks"] > fb_before
                assert u_step0_replay.tobytes() == u_step0_init.tobytes()

                fb_mid_before = replay.stats()["fp_fallbacks"]
                u_mid_replay = u_mid_init.copy()
                with np.errstate(all="ignore", over="raise"):
                    with pytest.raises(FloatingPointError):
                        _inplace_overflow_stencil(u_mid_replay, 10)
                assert replay.stats()["fp_fallbacks"] > fb_mid_before
                assert u_mid_replay.tobytes() == u_mid_np.tobytes()
        finally:
            replay.disable()


def test_transactional_fp_rollback_divide_and_invalid_mid_wave() -> None:
    """Mid-wave divide-by-zero and invalid flags match NumPy exception and rollback state."""
    shape = (45, 51)
    u_safe = np.full(shape, 20.0, dtype=np.float64)
    v_safe = np.zeros(shape, dtype=np.float64)
    num = np.ones(shape, dtype=np.float64)

    # Uniform 5.0 interior counts down 5 -> 4 -> 3 -> 2 -> 1 -> 0, triggering divide-by-zero on step 5.
    u_div_init = np.full(shape, 5.0, dtype=np.float64)
    v_div_init = np.zeros(shape, dtype=np.float64)
    u_div_np = u_div_init.copy()
    v_div_np = v_div_init.copy()
    with np.errstate(all="ignore", divide="raise"):
        with pytest.raises(FloatingPointError):
            _inplace_divide_stencil(u_div_np, v_div_np, num, 10)

    # Invalid (`inf - 0.5 * inf` triggers once magnitude overflows into `inf` around step 6).
    u_inv_init = np.full(shape, 0.25, dtype=np.float64)
    u_inv_init[22, 25] = 1e4
    u_inv_np = u_inv_init.copy()
    with np.errstate(all="ignore", invalid="raise"):
        with pytest.raises(FloatingPointError):
            _inplace_invalid_stencil(u_inv_np, 10)

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=4)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # 1. Mid-wave divide-by-zero rollback.
                _inplace_divide_stencil(u_safe.copy(), v_safe.copy(), num, 10)
                assert _temporal_tiled_count(replay.stats()) >= 1
                assert TEMPORAL_TRANSFORM in replay.loop_transforms(_inplace_divide_stencil.__code__)
                fb_div = replay.stats()["fp_fallbacks"]
                u_div_replay = u_div_init.copy()
                v_div_replay = v_div_init.copy()
                with np.errstate(all="ignore", divide="raise"):
                    with pytest.raises(FloatingPointError):
                        _inplace_divide_stencil(u_div_replay, v_div_replay, num, 10)
                assert replay.stats()["fp_fallbacks"] > fb_div
                assert u_div_replay.tobytes() == u_div_np.tobytes()
                assert v_div_replay.tobytes() == v_div_np.tobytes()

                # 2. Mid-wave invalid rollback.
                replay.clear()
                _inplace_invalid_stencil(np.full(shape, 0.25, dtype=np.float64), 10)
                assert _temporal_tiled_count(replay.stats()) >= 1
                assert TEMPORAL_TRANSFORM in replay.loop_transforms(_inplace_invalid_stencil.__code__)
                fb_inv = replay.stats()["fp_fallbacks"]
                u_inv_replay = u_inv_init.copy()
                with np.errstate(all="ignore", invalid="raise"):
                    with pytest.raises(FloatingPointError):
                        _inplace_invalid_stencil(u_inv_replay, 10)
                assert replay.stats()["fp_fallbacks"] > fb_inv
                assert u_inv_replay.tobytes() == u_inv_np.tobytes()
        finally:
            replay.disable()


# ---------------------------------------------------------------------------
# Conservative exclusion tests & cold-path compile bound
# ---------------------------------------------------------------------------

def test_seidel_2d_excluded_from_temporal_blocking() -> None:
    """`loops.seidel_2d` (intra-step Gauss-Seidel RAW hazard) MUST NOT be temporal-tiled."""
    program = corpus.by_name(["seidel_2d"])[0]
    inputs = program.make(SMALL)
    expected = _gather_value(program.run(np, inputs))
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=4)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(3):
                    got = _gather_value(program.run(lazy_np, inputs))
                    assert _same_bits(got, expected)
                st = replay.stats()
        finally:
            replay.disable()

    assert _temporal_tiled_count(st) == 0
    assert TEMPORAL_TRANSFORM not in replay.loop_transforms(loops.seidel_2d.__code__)


@pytest.mark.parametrize("case_name", EXCLUDED_LOOP_BENCH_NAMES)
def test_loop_bench_non_temporal_controls_excluded_and_exact(case_name: str) -> None:
    """`stencil_{1d,2d,3d}`, `order_sensitive_reduction`, and `independent_elementwise` stay untiled."""
    case = {each.name: each for each in loop_bench.cases()}[case_name]
    inputs = case.make(SMALL)
    expected, _ = loop_bench.run_inputs(case, np, inputs)
    expected_gathered = _gather_value(expected)
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=4)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(3):
                    got, _ = loop_bench.run_inputs(case, lazy_np, inputs)
                    assert _same_bits(_gather_value(got), expected_gathered)
                st = replay.stats()
        finally:
            replay.disable()

    assert _temporal_tiled_count(st) == 0
    assert TEMPORAL_TRANSFORM not in replay.loop_transforms(case.function.__code__)


def test_conservative_exclusions_live_scratch_broadcast_k4_raw_and_nested() -> None:
    """Live-out scratch, col-broadcast, `k=4` rotation, intra-step RAW, and nested outer loops stay untiled."""
    rng = np.random.default_rng(701)
    grid = np.ascontiguousarray(rng.standard_normal((43, 47)))
    col_bias = np.ascontiguousarray(rng.standard_normal((grid.shape[0] - 2, 1)))
    lazy_np = get_lazy()

    exclusions: tuple[tuple[Callable[..., Any], Callable[[], tuple[Any, ...]], bool], ...] = (
        (_live_out_scratch_stencil, lambda: (grid, 6), False),
        (_broadcast_col_stencil, lambda: (grid, col_bias, 6), False),
        (_four_buffer_rotation_stencil, lambda: (grid, 6), False),
        (_intrastep_raw_hazard_stencil, lambda: (grid, 6), False),
        (_nested_stencil_loop, lambda: (grid, 3, 4), False),
        (_nested_snapshot_stencil, lambda: (grid, 3, 4), True),
    )

    for fn, make_args, has_inner_stencil in exclusions:
        expected = fn(np, *make_args())
        with hotkernels.enabled():
            assert fuse.enable(install=False, threads=4)
            replay.clear()
            replay.enable(warmup=WARMUP_CALLS)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(3):
                        got = _gather_value(fn(lazy_np, *make_args()))
                        assert _same_bits(got, expected), fn.__name__
                    st = replay.stats()
            finally:
                replay.disable()

        if has_inner_stencil:
            # Inner stencil loop tiles cleanly while the enclosing outer nested loop MUST NOT tile.
            assert _temporal_tiled_count(st) == 1
            assert replay.loop_transforms(fn.__code__).count(TEMPORAL_TRANSFORM) == 1
        else:
            assert _temporal_tiled_count(st) == 0, f"{fn.__name__} must not be temporal-tiled"
            assert TEMPORAL_TRANSFORM not in replay.loop_transforms(fn.__code__)


def test_boundary_only_non_rotated_state_excluded_and_parse_rejected() -> None:
    """Boundary-only non-rotated state is conservatively excluded at compile and rejected at parse time."""
    from hotkernels.lazy import replay_ir

    rng = np.random.default_rng(709)
    u0 = np.ascontiguousarray(rng.standard_normal((41, 47)))
    v0 = np.ascontiguousarray(rng.standard_normal((41, 47)))
    steps_seq = (2, 3, 7)
    expected = {s: _boundary_only_non_rotated_state(np, u0, v0, s) for s in steps_seq}
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=1)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = _gather_value(_boundary_only_non_rotated_state(lazy_np, u0, v0, WARMUP_STEPS))
                for threads in THREAD_COUNTS:
                    fuse.set_threads(threads)
                    for steps in steps_seq:
                        got = _gather_value(_boundary_only_non_rotated_state(lazy_np, u0, v0, steps))
                        assert _same_bits(got, expected[steps]), f"boundary-only state T={steps} t={threads}"
                st = replay.stats()
        finally:
            replay.disable()

    assert _temporal_tiled_count(st) == 0
    assert TEMPORAL_TRANSFORM not in replay.loop_transforms(_boundary_only_non_rotated_state.__code__)

    # Capture a real valid `OP_TEMPORAL_STENCIL` spec and verify C parse rejects an unwritten non-rotated state.
    captured: list[dict[str, Any]] = []
    orig_reg = replay_ir._replay.register_tape

    def _spy_register(code: Any, spec: dict[str, Any]) -> bool:
        """Capture `spec` before delegating to the C `register_tape`."""
        captured.append(
            dict(spec, inputs=list(spec["inputs"]), bufs=list(spec["bufs"]), ops=list(spec["ops"]))
        )
        return orig_reg(code, spec)

    replay_ir._replay.register_tape = _spy_register
    try:
        with hotkernels.enabled():
            assert fuse.enable(install=False, threads=1)
            replay.clear()
            replay.enable(warmup=WARMUP_CALLS)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _inplace_two_input_stencil(u0.copy(), v0.copy(), 4)
            finally:
                replay.disable()
    finally:
        replay_ir._replay.register_tape = orig_reg

    assert captured, "expected a compiled tape spec for _inplace_two_input_stencil"
    base_spec = captured[0]
    ts_ops = [op for op in base_spec["ops"] if op["opcode"] == replay_ir._replay.OP_TEMPORAL_STENCIL]
    assert len(ts_ops) == 1
    ts_op = ts_ops[0]
    ts = ts_op["temporal_stencil"]
    assert ts["rotate_len"] == 0 and len(ts["states"]) == 1

    # Add a second non-rotated state (repurposing const `v` BUF_INPUT as mutated state 1)
    # that only receives a boundary fill and no interior write step.
    bad_spec = dict(base_spec)
    bad_bufs = [dict(b) for b in base_spec["bufs"]]
    v_buf_id = ts["consts"][0]["buf_id"]
    bad_bufs[v_buf_id]["mutated"] = True
    bad_bufs.append({
        "kind": replay_ir._replay.BUF_LARGE_SCRATCH,
        "typenum": ts["typenum"],
        "shape": (41, 47),
        "strides": (47 * 8, 8),
        "parent": -1,
        "offset": 0,
        "mutated": False,
        "dyn_terms": (),
        "len_dyn_idx": -1,
        "scratch_offset": 0,
    })
    ping_v_id = len(bad_bufs) - 1

    bad_ts = dict(ts)
    bad_ts["states"] = list(ts["states"]) + [{"buf_id": v_buf_id, "ping_buf_id": ping_v_id, "seed_borders": 1}]
    bad_ts["consts"] = []
    # Replace interior step's const operand with state 1 (`TOPERAND_STATE_CUR`, `idx = 1`),
    # leaving state 1 without any interior write step (`state_written[1] == 0`).
    bad_steps = []
    replaced_count = 0
    for st_entry in ts["steps"]:
        st_copy = dict(st_entry)
        if "operands" in st_copy:
            new_ops = []
            for opd in st_copy["operands"]:
                opd_copy = dict(opd)
                if opd_copy["kind"] == TOPERAND_CONST_2D:
                    opd_copy["kind"] = TOPERAND_STATE_CUR
                    opd_copy["idx"] = 1
                    replaced_count += 1
                new_ops.append(opd_copy)
            st_copy["operands"] = new_ops
        bad_steps.append(st_copy)
    assert replaced_count >= 1
    bad_ts["steps"] = bad_steps
    bad_ts["boundaries"] = list(ts["boundaries"]) + [{
        "kind": TBOUND_FILL,
        "state_idx": 1,
        "axis": 0,
        "lo": 0,
        "hi": 1,
        "in_scalar0": -1,
        "c0": 0.0,
    }]
    bad_op = dict(ts_op)
    bad_op["temporal_stencil"] = bad_ts
    bad_spec["bufs"] = bad_bufs
    bad_spec["ops"] = [bad_op if op is ts_op else op for op in base_spec["ops"]]

    def _dummy_valid(_u: Any, _v: Any, _steps: int) -> None:
        """Code object placeholder for testing valid `register_tape`."""

    def _dummy_bad(_u: Any, _v: Any, _steps: int) -> None:
        """Code object placeholder for testing malformed `register_tape`."""

    replay.clear()
    assert replay_ir._replay.register_tape(_dummy_valid.__code__, base_spec)
    assert not replay_ir._replay.register_tape(_dummy_bad.__code__, bad_spec)
    replay.clear()


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_doubly_nested_live_scratch_no_unsound_elision(threads: int) -> None:
    """Scratch written in an inner loop and read between middle and outer loops stays bit-exact."""
    rng = np.random.default_rng(719)
    initial = np.ascontiguousarray(rng.standard_normal((37, 41)))
    lazy_np = get_lazy()

    for steps in (2, 4):
        expected = _doubly_nested_live_scratch_stencil(np, initial, steps)
        with hotkernels.enabled():
            assert fuse.enable(install=False, threads=threads)
            replay.clear()
            replay.enable(warmup=WARMUP_CALLS)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(3):
                        got = _gather_value(_doubly_nested_live_scratch_stencil(lazy_np, initial, steps))
                        assert _same_bits(got, expected), f"doubly nested T={steps} t={threads}"
                    st = replay.stats()
            finally:
                replay.disable()
        assert _temporal_tiled_count(st) == 0


def test_temporal_blocking_toggle_and_env_var() -> None:
    """`set_temporal_blocking`, `is_temporal_blocking_enabled`, and `HOTKERNELS_TEMPORAL_BLOCKING=0` work."""
    initial = _make_wave_initial((41, 47), np.float64, seed=727)
    expected = wave.solve(np, initial, WAVE_SPACING, 8)
    lazy_np = get_lazy()
    prev = replay.is_temporal_blocking_enabled()

    try:
        assert prev is True
        assert replay.set_temporal_blocking(False) is False
        assert replay.is_temporal_blocking_enabled() is False

        with hotkernels.enabled():
            assert fuse.enable(install=False, threads=4)
            replay.clear()
            replay.enable(warmup=WARMUP_CALLS)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    got_off = array.gather(wave.solve(lazy_np, initial, WAVE_SPACING, 8))[0]
                    st_off = replay.stats()
            finally:
                replay.disable()
        assert _same_bits(got_off, expected)
        assert _temporal_tiled_count(st_off) == 0
        assert TEMPORAL_TRANSFORM not in replay.loop_transforms(wave.solve.__code__)

        assert replay.set_temporal_blocking(True) is True
        assert replay.is_temporal_blocking_enabled() is True

        with hotkernels.enabled():
            assert fuse.enable(install=False, threads=4)
            replay.clear()
            replay.enable(warmup=WARMUP_CALLS)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    got_on = array.gather(wave.solve(lazy_np, initial, WAVE_SPACING, 8))[0]
                    st_on = replay.stats()
            finally:
                replay.disable()
        assert _same_bits(got_on, expected)
        assert _temporal_tiled_count(st_on) >= 1
        assert TEMPORAL_TRANSFORM in replay.loop_transforms(wave.solve.__code__)
    finally:
        replay.set_temporal_blocking(prev)

    # Verify fresh subprocess honors `HOTKERNELS_TEMPORAL_BLOCKING="0"`.
    env = dict(os.environ)
    env["HOTKERNELS_TEMPORAL_BLOCKING"] = "0"
    script = (
        "import numpy as np, hotkernels\n"
        "from prototypes.lazy import array, fuse, get_lazy, replay\n"
        "from prototypes.lazy.programs import wave\n"
        "assert replay.is_temporal_blocking_enabled() is False\n"
        "x = np.zeros((32, 32))\n"
        "x[16, 16] = 1.0\n"
        "ref = wave.solve(np, x, 0.05, 6)\n"
        "lz = get_lazy()\n"
        "with hotkernels.enabled():\n"
        "    fuse.enable(install=False, threads=2)\n"
        "    replay.enable(warmup=1)\n"
        "    got = array.gather(wave.solve(lz, x, 0.05, 6))[0]\n"
        "    assert replay.stats().get('temporal_loops_tiled', 0) == 0\n"
        "    assert got.tobytes() == ref.tobytes()\n"
        "    replay.disable()\n"
        "    fuse.disable()\n"
    )
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_rotated_mismatched_signed_zero_borders_bit_exact(threads: int) -> None:
    """Rotated buffers with `-0.0` vs `+0.0` borders match NumPy bit-for-bit across even and odd steps."""
    rng = np.random.default_rng(733)
    cur_init = np.ascontiguousarray(rng.standard_normal((35, 39)))
    cur_init[0, :] = NEG_ZERO_F64
    cur_init[-1, :] = NEG_ZERO_F64
    cur_init[:, 0] = NEG_ZERO_F64
    cur_init[:, -1] = NEG_ZERO_F64

    nxt_init = np.ascontiguousarray(rng.standard_normal((35, 39)))
    nxt_init[0, :] = 0.0
    nxt_init[-1, :] = 0.0
    nxt_init[:, 0] = 0.0
    nxt_init[:, -1] = 0.0

    steps_cases = (0, 1, 2, 3, 5, 8)
    expected = {s: _rotated_mismatched_borders_stencil(np, cur_init, nxt_init, s) for s in steps_cases}
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=threads)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = array.gather(_rotated_mismatched_borders_stencil(lazy_np, cur_init, nxt_init, WARMUP_STEPS))[0]
                for steps in steps_cases:
                    got = array.gather(_rotated_mismatched_borders_stencil(lazy_np, cur_init, nxt_init, steps))[0]
                    assert _same_bits(got, expected[steps]), f"signed zero borders T={steps} t={threads}"
        finally:
            replay.disable()


def test_transactional_fp_rollback_underflow_mid_wave() -> None:
    """Mid-wave `FP_UNDERFLOW` on `t > 0` raises `FloatingPointError`, increments `fp_fallbacks`, and rolls back."""
    shape = (39, 43)
    # Start high enough that 6 steps of `* 1e-100` stay normal (1e295 -> 1e-305), keeping `silent_flags == 0`.
    u_safe = np.full(shape, 1e295, dtype=np.float64)
    # 1e-150 * 1e-100 = 1e-250 (normal on step 0); step 1 hits 1e-350 -> underflow!
    u_under_init = np.full(shape, 1e-150, dtype=np.float64)
    u_under_np = u_under_init.copy()
    with np.errstate(all="ignore", under="raise"):
        with pytest.raises(FloatingPointError):
            _inplace_underflow_stencil(u_under_np, 6)

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=4)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _inplace_underflow_stencil(u_safe.copy(), 6)
                assert _temporal_tiled_count(replay.stats()) >= 1
                assert TEMPORAL_TRANSFORM in replay.loop_transforms(_inplace_underflow_stencil.__code__)

                fb_before = replay.stats()["fp_fallbacks"]
                u_under_replay = u_under_init.copy()
                with np.errstate(all="ignore", under="raise"):
                    with pytest.raises(FloatingPointError):
                        _inplace_underflow_stencil(u_under_replay, 6)
                assert replay.stats()["fp_fallbacks"] > fb_before
                assert u_under_replay.tobytes() == u_under_np.tobytes()
        finally:
            replay.disable()


def test_runtime_strided_views_and_aliased_inputs_fallback_bit_exact() -> None:
    """Non-contiguous runtime views and overlapping aliased inputs fall back cleanly and match NumPy."""
    rng = np.random.default_rng(743)
    u_contig = np.ascontiguousarray(rng.standard_normal((41, 45)))
    v_contig = np.ascontiguousarray(rng.standard_normal((41, 45)))

    # 1. Non-contiguous transposed and strided slice inputs on an already-compiled tape.
    u_trans_base = np.ascontiguousarray(rng.standard_normal((45, 41)))
    u_trans_ref = u_trans_base.T.copy()
    _inplace_two_input_stencil(u_trans_ref, v_contig, 6)

    u_slice_base = np.ascontiguousarray(rng.standard_normal((82, 90)))
    u_slice_ref = u_slice_base.copy()
    _inplace_two_input_stencil(u_slice_ref[::2, ::2], v_contig, 6)

    # 2. Overlapping / aliased `(u, v)` sharing storage on the same compiled tape.
    shared_overlap_init = np.ascontiguousarray(rng.standard_normal((42, 45)))
    shared_overlap_ref = shared_overlap_init.copy()
    _inplace_two_input_stencil(shared_overlap_ref[:-1, :], shared_overlap_ref[1:, :], 6)

    shared_self_init = u_contig.copy()
    shared_self_ref = shared_self_init.copy()
    _inplace_two_input_stencil(shared_self_ref, shared_self_ref.view(), 6)

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=4)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _inplace_two_input_stencil(u_contig.copy(), v_contig.copy(), 6)
                assert _temporal_tiled_count(replay.stats()) >= 1
                assert TEMPORAL_TRANSFORM in replay.loop_transforms(_inplace_two_input_stencil.__code__)

                u_trans_got = u_trans_base.copy().T
                _inplace_two_input_stencil(u_trans_got, v_contig, 6)
                assert _same_bits(u_trans_got, u_trans_ref)

                u_slice_got = u_slice_base.copy()
                _inplace_two_input_stencil(u_slice_got[::2, ::2], v_contig, 6)
                assert _same_bits(u_slice_got, u_slice_ref)

                shared_overlap_got = shared_overlap_init.copy()
                _inplace_two_input_stencil(shared_overlap_got[:-1, :], shared_overlap_got[1:, :], 6)
                assert _same_bits(shared_overlap_got, shared_overlap_ref)

                shared_self_got = shared_self_init.copy()
                _inplace_two_input_stencil(shared_self_got, shared_self_got.view(), 6)
                assert _same_bits(shared_self_got, shared_self_ref)
        finally:
            replay.disable()


def test_cold_path_trace_and_compile_latency_bounded() -> None:
    """Cold trace+compile of temporal-blocked stencils stays fast and O(1) in `tape_ops`."""
    initial = _make_wave_initial(LARGE_WAVE_SHAPE, np.float64, seed=809)
    expected = wave.solve(np, initial, WAVE_SPACING, 50)
    lazy_np = get_lazy()

    with hotkernels.enabled():
        assert fuse.enable(install=False, threads=4)
        replay.clear()
        replay.enable(warmup=WARMUP_CALLS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                started = time.perf_counter()
                got = array.gather(wave.solve(lazy_np, initial, WAVE_SPACING, 50))[0]
                elapsed = time.perf_counter() - started
                st = replay.stats()
        finally:
            replay.disable()

    assert _same_bits(got, expected)
    assert elapsed < COLD_COMPILE_MAX_SECONDS
    assert st["tape_ops"] <= MAX_TEMPORAL_TAPE_OPS
    assert _temporal_tiled_count(st) >= 1
