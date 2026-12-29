"""Loop-aware IR and counted-loop capture tests for PEP 523 replay (#542)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from prototypes.lazy import replay

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="counted-loop capture needs a CPython 3.12-3.14 GIL build",
)


def _same(actual: object, expected: object) -> bool:
    """Compare values in type, shape, dtype and exact bytes."""
    if isinstance(expected, np.ndarray):
        return (isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
                and actual.shape == expected.shape and actual.tobytes() == expected.tobytes())
    if isinstance(expected, (tuple, list)):
        return (type(actual) is type(expected) and len(actual) == len(expected)
                and all(_same(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, np.generic):
        return (type(actual) is type(expected)
                and np.asarray(actual).tobytes() == np.asarray(expected).tobytes())
    return type(actual) is type(expected) and actual == expected


def _assert_same(actual: object, expected: object, where: str = "") -> None:
    """Assert two values are bit-identical."""
    assert _same(actual, expected), f"{where}: {actual!r} != {expected!r}"


@pytest.fixture(autouse=True)
def _clean_replay():
    """Keep replay disabled and empty around every test."""
    replay.disable()
    replay.clear()
    yield
    replay.disable()
    replay.clear()


def test_counted_loop_captured_once_bounded_ops() -> None:
    """A counted loop records body ops once instead of N unrolled copies."""
    def sum_prefix(x: np.ndarray, n: int) -> float:
        total = 0.0
        for i in range(n):
            total = total * 0.5 + x[i]
        return float(total)

    x = np.linspace(0.1, 2.0, 200)
    refs = {n: sum_prefix(x, n) for n in (50, 150)}
    replay.enable()
    try:
        for n, ref in refs.items():
            got = None
            for _ in range(3):
                got = sum_prefix(x, n)
            _assert_same(got, ref, f"n={n}")
        st = replay.stats()
        assert st["hits"] >= 2
        assert st["tapes_compiled"] <= 2
        assert st["tape_ops"] <= 40, st
    finally:
        replay.disable()


def test_nested_counted_loops_captured_bounded_ops() -> None:
    """Nested 2-D loops capture as nested loop nodes with bounded tape ops."""
    def stencil(a: np.ndarray) -> np.ndarray:
        n = a.shape[0]
        out = np.zeros_like(a)
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                out[i, j] = (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1]) * 0.25
        return out

    rng = np.random.default_rng(4)
    for n in (12, 24):
        a = rng.standard_normal((n, n))
        ref = stencil(a)
        replay.clear()
        replay.enable()
        try:
            for _ in range(3):
                got = stencil(a)
            st = replay.stats()
        finally:
            replay.disable()
        _assert_same(got, ref, f"n={n}")
        assert st["hits"] >= 1
        assert st["tape_ops"] <= 60, st


def test_large_base_buffer_row_loop_and_output_ownership() -> None:
    """A base input/output larger than MAX_TAPE_ELEMS replays when each iteration touches one bounded row."""
    def rows(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        for i in range(x.shape[0]):
            out[i] = x[i] * 2.0 + 1.0
        return out

    x = np.arange(400_000.0, dtype=np.float64).reshape(100_000, 4)
    ref = rows(x)
    replay.enable()
    try:
        for _ in range(3):
            got = rows(x)
        st = replay.stats()
        _assert_same(got, ref, "large rows result")
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert got is not x
        # Returned output is owned by the caller and not overwritten by a later replay.
        copy = got.copy()
        got[0, 0] = -123.0
        again = rows(x)
        _assert_same(again, ref, "second output")
        _assert_same(copy, ref, "first output untouched")
        assert st["hits"] >= 1
        assert st["tapes_compiled"] == 1
        assert st["tape_ops"] <= 30, st
    finally:
        replay.disable()


def test_array_carried_state_replays() -> None:
    """A loop-carried array recurrence (element i reads i-1) replays with bounded ops."""
    def recurrence(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out[0] = x[0]
        for i in range(1, x.shape[0]):
            out[i] = out[i - 1] * 0.75 + x[i]
        return out

    x = np.linspace(0.1, 1.0, 300)
    ref = recurrence(x)
    replay.enable()
    try:
        for _ in range(3):
            got = recurrence(x)
        st = replay.stats()
        _assert_same(got, ref, "recurrence")
        assert st["hits"] >= 1
        assert st["tapes_compiled"] == 1
        assert st["tape_ops"] <= 40, st
    finally:
        replay.disable()


def test_loop_transactional_fp_fallback() -> None:
    """A counted-loop tape hitting a watched divide flag falls back with exact warning/exception and inputs."""
    def divide_rows(x: np.ndarray, y: np.ndarray, out: np.ndarray) -> np.ndarray:
        for i in range(x.shape[0]):
            out[i] = x[i] / y[i]
            x[i] = x[i] + 1.0
        return out

    n = 64
    clean = (np.linspace(1.0, 2.0, n), np.ones(n), np.zeros(n))
    bad = (clean[0].copy(), np.ones(n), np.zeros(n))
    bad[1][n // 2] = 0.0

    replay.enable()
    try:
        for _ in range(2):
            loop_bench_like = clean[2].copy()
            divide_rows(clean[0].copy(), clean[1].copy(), loop_bench_like)
        assert replay.stats()["tapes_compiled"] == 1
        fpb = replay.stats()["fp_fallbacks"]
        for action in ("warn", "raise"):
            expected = (bad[0].copy(), bad[1].copy(), bad[2].copy())
            got_args = (bad[0].copy(), bad[1].copy(), bad[2].copy())
            with np.errstate(divide=action), warnings.catch_warnings(record=True) as exp_w:
                warnings.simplefilter("always")
                exp_err = None
                try:
                    exp_res = divide_rows(*expected)
                except Exception as exc:  # noqa: BLE001
                    exp_err = (type(exc), str(exc))
            with np.errstate(divide=action), warnings.catch_warnings(record=True) as got_w:
                warnings.simplefilter("always")
                got_err = None
                try:
                    got_res = divide_rows(*got_args)
                except Exception as exc:  # noqa: BLE001
                    got_err = (type(exc), str(exc))
            assert got_err == exp_err
            if exp_err is None:
                _assert_same(got_res, exp_res, f"{action} result")
            for name, got_i, exp_i in zip((0, 1, 2), got_args, expected):
                _assert_same(got_i, exp_i, f"{action} input {name}")
            assert [(w.category, str(w.message)) for w in got_w] == [(w.category, str(w.message)) for w in exp_w]
            assert replay.stats()["fp_fallbacks"] > fpb
            fpb = replay.stats()["fp_fallbacks"]
    finally:
        replay.disable()


def test_uncapturable_loop_falls_back_safely() -> None:
    """A loop with break / variable shape falls back unrolled and stays bit-exact."""
    def break_light(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        for i in range(x.shape[0]):
            out[i] = x[i] * 2.0
            if x[i] > 3.0:
                break
        return out

    x = np.linspace(0.0, 5.0, 100)
    ref = break_light(x)
    replay.enable()
    try:
        for _ in range(3):
            got = break_light(x)
        _assert_same(got, ref, "break loop")
    finally:
        replay.disable()


def test_loop_index_equality_branch_not_silently_dropped() -> None:
    """An equality check on the induction variable aborts loop capture rather than dropping the branch."""
    def f(a: np.ndarray) -> np.ndarray:
        out = np.empty_like(a)
        for i in range(10):
            if i == 5:
                out[i] = 999.0
            else:
                out[i] = a[i] + 1.0
        return out

    x = np.arange(10, dtype=np.float64)
    ref = f(x)
    replay.enable(warmup=1)
    try:
        for _ in range(4):
            _assert_same(f(x), ref, "eq branch")
    finally:
        replay.disable()


def test_loop_index_floordiv_not_silently_frozen() -> None:
    """Integer floor-division on the induction variable cannot fold as affine and stays exact."""
    def f(a: np.ndarray) -> np.ndarray:
        out = np.empty_like(a)
        for i in range(10):
            out[i] = a[i // 2]
        return out

    x = np.arange(10, dtype=np.float64)
    ref = f(x)
    replay.enable(warmup=1)
    try:
        for _ in range(4):
            _assert_same(f(x), ref, "floordiv index")
    finally:
        replay.disable()


def test_scalar_carried_noncommutative_sub_and_div_trace_and_replay() -> None:
    """Carried scalar subtraction and division match NumPy on both the trace call and replay hits."""
    def sub_loop(a: np.ndarray) -> float:
        s = 100.0
        for i in range(6):
            s = s - a[i]
        return float(s)

    def div_loop(a: np.ndarray) -> float:
        s = 100.0
        for i in range(6):
            s = s / a[i]
        return float(s)

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    for fn in (sub_loop, div_loop):
        ref = fn(x)
        replay.clear()
        replay.enable(warmup=1)
        try:
            for call_idx in range(4):
                _assert_same(fn(x), ref, f"{fn.__name__} call {call_idx}")
        finally:
            replay.disable()


def test_overlapping_view_copy_falls_back_exact() -> None:
    """Overlapping slice writes on the same root buffer fall back cleanly without corruption."""
    def shift_2d(a: np.ndarray) -> np.ndarray:
        a[1:, :] = a[:-1, :]
        return a

    def shift_1d(a: np.ndarray) -> np.ndarray:
        a[1:] = a[:-1]
        return a

    ref_2d = shift_2d(np.arange(16, dtype=np.float64).reshape(4, 4).copy())
    ref_1d = shift_1d(np.arange(8, dtype=np.float64))
    replay.enable(warmup=1)
    try:
        for _ in range(4):
            _assert_same(shift_2d(np.arange(16, dtype=np.float64).reshape(4, 4).copy()), ref_2d, "2d")
            _assert_same(shift_1d(np.arange(8, dtype=np.float64)), ref_1d, "1d")
    finally:
        replay.disable()


def test_multislot_traced_int_arithmetic() -> None:
    """Affine multi-slot `_TracedInt` expressions (`i + j`, `i - j`, cancellation, bounds) replay cleanly."""
    def sum_idx(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                out[i, j] = a[i + j] + a[i + j + 1]
        return out

    def diff_idx(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        for i in range(4, 8):
            for j in range(4):
                out[i - 4, j] = a[i - j] + a[i - i]
        return out

    def oob_sum_idx(a: np.ndarray) -> float:
        total = 0.0
        for i in range(3):
            for j in range(3):
                if i + j < a.shape[0]:
                    total = total + a[i + j]
        return float(total)

    def too_many_terms(a: np.ndarray) -> float:
        total = 0.0
        for i0 in range(2):
            for i1 in range(2):
                for i2 in range(2):
                    for i3 in range(2):
                        for i4 in range(2):
                            total = total + a[i0 + i1 + i2 + i3 + i4]
        return float(total)

    vec = np.arange(16, dtype=np.float64) * 1.25 + 0.5
    for fn, out_shape in ((sum_idx, (4, 5)), (diff_idx, (4, 4))):
        ref = fn(vec, np.zeros(out_shape, dtype=np.float64))
        replay.clear()
        replay.enable(warmup=1)
        try:
            for call_idx in range(4):
                got = fn(vec, np.zeros(out_shape, dtype=np.float64))
                _assert_same(got, ref, f"{fn.__name__} call {call_idx}")
            st = replay.stats()
            assert st["tapes_compiled"] == 1
            assert st["hits"] >= 2
            assert replay.loop_classes(fn.__code__)
        finally:
            replay.disable()

    small_vec = np.arange(4, dtype=np.float64)
    for fn, arg in ((oob_sum_idx, small_vec), (too_many_terms, vec)):
        ref = fn(arg)
        replay.clear()
        replay.enable(warmup=1)
        try:
            for call_idx in range(4):
                _assert_same(fn(arg), ref, f"{fn.__name__} call {call_idx}")
        finally:
            replay.disable()


def test_nested_peeled_loops_capture_and_replay() -> None:
    """Nested scalar-carried (peeled) loops validate, capture, and replay bit-exactly."""
    def row_sums(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        for i in range(x.shape[0]):
            acc = 0.0
            for j in range(x.shape[1]):
                acc = acc + x[i, j]
            out[i] = acc
        return out

    def doubly_peeled(x: np.ndarray) -> float:
        acc = 0.0
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                acc = acc + x[i, j]
        return float(acc)

    def offset_inner(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        for i in range(x.shape[0]):
            acc = 1.0
            for j in range(1, x.shape[1]):
                acc = acc + x[i, j - 1]
            out[i] = acc
        return out

    rng = np.random.default_rng(77)
    for cols in (2, 5):
        mat = rng.standard_normal((4, cols))
        ref_rows = row_sums(mat, np.zeros(4, dtype=np.float64))
        ref_dbl = doubly_peeled(mat)
        ref_off = offset_inner(mat, np.zeros(4, dtype=np.float64))

        for fn, args, ref in (
            (row_sums, (mat, np.zeros(4, dtype=np.float64)), ref_rows),
            (doubly_peeled, (mat,), ref_dbl),
            (offset_inner, (mat, np.zeros(4, dtype=np.float64)), ref_off),
        ):
            replay.clear()
            replay.enable(warmup=1)
            try:
                for call_idx in range(4):
                    call_args = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)
                    got = fn(*call_args)
                    _assert_same(got, ref, f"{fn.__name__} cols={cols} call={call_idx}")
                st = replay.stats()
                assert st["tapes_compiled"] == 1
                assert st["hits"] >= 2
                # Three iterations of a sum are compared, so a sum of two is recorded unrolled.
                # The inner loop of `offset_inner` then has one, and its outer loop is recorded once.
                assert bool(replay.loop_classes(fn.__code__)) == (cols > 2 or fn is offset_inner), fn.__name__
            finally:
                replay.disable()
