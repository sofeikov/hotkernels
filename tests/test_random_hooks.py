"""Stream-exactness, state-parity, and thread-safety tests for random hooks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import hotkernels

# Draw count for full-stream bit-exactness verification.
STREAM_N = 10_000_000
# FMA-sensitive affine parameters for Generator.normal.
NORMAL_LOC = 3.141592653589793
NORMAL_SCALE = 2.718281828459045
# Seeds used across stream and chained tests.
STREAM_SEED = 631
MIXED_SEEDS = (0, 1, 42, 631)
# Thread count and per-thread draw size for concurrency test.
THREAD_COUNT = 4
THREAD_REPS = 16
THREAD_DRAW_SIZE = 512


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
        kind: One of `"random"`, `"normal"`, or `"standard_normal_f32"`.

    Returns:
        Tuple of (main array, post-call `bit_generator.state`, trailing float32
        normal draw, trailing uint32 draw).
    """
    rng = np.random.default_rng(seed)
    if kind == "random":
        out = rng.random(STREAM_N)
    elif kind == "normal":
        out = rng.normal(NORMAL_LOC, NORMAL_SCALE, size=STREAM_N)
    elif kind == "standard_normal_f32":
        out = rng.standard_normal(STREAM_N, dtype=np.float32)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    state = rng.bit_generator.state
    tail_f32 = rng.standard_normal(16, dtype=np.float32)
    tail_u32 = rng.integers(0, 1000, size=16, dtype=np.uint32)
    return out, state, tail_f32, tail_u32


@pytest.mark.parametrize("kind", ("random", "normal", "standard_normal_f32"))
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
    record(rng.normal(-0.0, 0.0, size=259))

    out_c_f64 = np.empty((16, 20), dtype=np.float64, order="C")
    rng.random(out=out_c_f64)
    record(out_c_f64)

    out_f_f64 = np.empty((16, 20), dtype=np.float64, order="F")
    rng.random(out=out_f_f64)
    record(out_f_f64)

    record(rng.integers(0, 1000, size=1, dtype=np.uint32))

    out_c_f32 = np.empty((17, 19), dtype=np.float32, order="C")
    rng.standard_normal(dtype=np.float32, out=out_c_f32)
    record(out_c_f32)

    out_f_f32 = np.empty((16, 21), dtype=np.float32, order="F")
    rng.standard_normal(dtype=np.float32, out=out_f_f32)
    record(out_f_f32)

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


def test_bound_methods_captured_before_install() -> None:
    """Verify bound methods captured before `install()` still route to hooks."""
    hotkernels.uninstall()
    rng_ref = np.random.default_rng(STREAM_SEED)
    ref_r = rng_ref.random(512)
    ref_n = rng_ref.normal(NORMAL_LOC, NORMAL_SCALE, size=512)
    ref_s32 = rng_ref.standard_normal(512, dtype=np.float32)

    rng_hk = np.random.default_rng(STREAM_SEED)
    bound_r = rng_hk.random
    bound_n = rng_hk.normal
    bound_s32 = rng_hk.standard_normal

    with hotkernels.enabled():
        got_r = bound_r(512)
        got_n = bound_n(NORMAL_LOC, NORMAL_SCALE, size=512)
        got_s32 = bound_s32(512, dtype=np.float32)
        rep = hotkernels.report()

    assert np.array_equal(_bits(got_r), _bits(ref_r))
    assert np.array_equal(_bits(got_n), _bits(ref_n))
    assert np.array_equal(_bits(got_s32), _bits(ref_s32))
    counts = {row.name: row.calls for row in rep.kernels}
    assert counts["random_f64"] >= 1
    assert counts["normal_f64"] >= 1
    assert counts["standard_normal_f32"] >= 1


def test_multithreaded_shared_generator() -> None:
    """Verify concurrent draws on one Generator stay finite and race-free."""
    rng = np.random.default_rng(STREAM_SEED)

    def worker(idx: int) -> bool:
        """Issue interleaved draws of all three hooked methods."""
        for step in range(THREAD_REPS):
            choice = (idx + step) % 4
            if choice == 0:
                arr = rng.random(THREAD_DRAW_SIZE)
            elif choice == 1:
                arr = rng.normal(1.0, 2.0, size=THREAD_DRAW_SIZE)
            elif choice == 2:
                arr = rng.standard_normal(THREAD_DRAW_SIZE + 1, dtype=np.float32)
            else:
                arr = rng.standard_normal(THREAD_DRAW_SIZE)
            if not np.all(np.isfinite(arr)):
                return False
        return True

    with hotkernels.enabled():
        with ThreadPoolExecutor(max_workers=THREAD_COUNT) as pool:
            results = list(pool.map(worker, range(THREAD_COUNT)))
    assert all(results)
