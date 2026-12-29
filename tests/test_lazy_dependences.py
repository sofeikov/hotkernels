"""Conservative dependence classifier tests and differential oracle checks (#544).

The unit tests verify the bounded affine solver against exhaustive enumeration,
check that the classifier never calls a conflicting access independent, and
run property tests where any loop classified independent is replayed in
shuffled/tiled iteration order and compared bit for bit.  Integration tests
cover the loop microbenchmarks, `loops.py` and the corpus's captured loops.
"""
from __future__ import annotations

import itertools
import random
import warnings
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prototypes.lazy import dependences, replay

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="loop dependence classification needs a CPython 3.12-3.14 GIL build",
)


def _classes(func: Any, *args: Any, calls: int = 3) -> list[str]:
    """Trace a function under replay and return the classifier result for its loops.

    Args:
        func: Function to trace.
        *args: Positional arguments passed to the function.
        calls: Number of calls to make (first two warm up, third hits).

    Returns:
        List of loop class strings recorded for `func.__code__`.
    """
    replay.clear()
    replay.enable()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(calls):
                func(*args)
        return replay.loop_classes(func.__code__)
    finally:
        replay.disable()


def _classifications(func: Any, *args: Any, calls: int = 3) -> list[Any]:
    """Trace a function under replay and return full loop classifications.

    Args:
        func: Function to trace.
        *args: Positional arguments passed to the function.
        calls: Number of calls to make.

    Returns:
        List of `dependences.LoopClassification` records for `func.__code__`.
    """
    replay.clear()
    replay.enable()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(calls):
                func(*args)
        return replay.loop_classifications(func.__code__)
    finally:
        replay.disable()


def _bytes_same(a: object, b: object) -> bool:
    """Compare nested NumPy results bit-for-bit.

    Args:
        a: Actual value.
        b: Expected value.

    Returns:
        True when types, shapes, dtypes and bytes all match.
    """
    if isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape
                and a.tobytes() == b.tobytes())
    if isinstance(b, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(_bytes_same(x, y) for x, y in zip(a, b))
    if isinstance(b, np.generic):
        return type(a) is type(b) and np.asarray(a).tobytes() == np.asarray(b).tobytes()
    return type(a) is type(b) and a == b


def _affine_scatter(x: np.ndarray, out: np.ndarray, n: int, stride: int, scale: float) -> np.ndarray:
    """Independent affine loop writing `out[i * stride] = x[i] * scale + 1`.

    Args:
        x: Input vector.
        out: Output vector of at least `n * stride` elements.
        n: Trip count, at least 2 for loop capture.
        stride: Positive integer output stride.
        scale: Multiplier scalar.

    Returns:
        `out`.
    """
    for i in range(n):
        out[i * stride] = x[i] * scale + 1.0
    return out


def _overlapping(a: dependences.Access, b: dependences.Access, ia: tuple[int, ...],
                 ib: tuple[int, ...]) -> bool:
    """Return whether two concrete accesses overlap in bytes.

    Args:
        a: First access.
        b: Second access.
        ia: Concrete iteration values for `a` in sorted slot order.
        ib: Concrete iteration values for `b` in sorted slot order.

    Returns:
        True when their byte intervals overlap.
    """
    slots = sorted(set(a.terms) | set(b.terms))
    off_a = a.const + sum(a.terms.get(s, 0) * ia[slots.index(s)] for s in slots if s in a.terms)
    off_b = b.const + sum(b.terms.get(s, 0) * ib[slots.index(s)] for s in slots if s in b.terms)
    if a.exact and b.exact:
        return off_a == off_b
    return off_a < off_b + b.width and off_b < off_a + a.width


# ---- Classifier and solver units.

def test_classifier_independent_elementwise_and_row_reduction() -> None:
    """Independent elementwise and independent row-reduction loops classify independent."""
    def elementwise(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Write one element per iteration."""
        for i in range(x.shape[0]):
            out[i] = x[i] * 2.0 + 1.0
        return out

    def row_sum(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Reduce one row per iteration."""
        for i in range(x.shape[0]):
            out[i] = np.sum(x[i] * x[i])
        return out

    x = np.linspace(0.1, 2.0, 128)
    out = np.zeros_like(x)
    assert _classes(elementwise, x, out) == ["independent"]
    out = np.zeros(x.shape[0])
    assert _classes(row_sum, x.reshape(8, 16), out) == ["independent"]


def test_classifier_recurrences_stencils_and_reduction() -> None:
    """Scalar/array recurrences, out-of-place stencils and reduction classes match the contract."""
    def scalar_rec(x: np.ndarray) -> float:
        """Recurrence with two scalar operations per iteration."""
        s = 0.0
        for i in range(x.shape[0]):
            s = s * 0.5 + x[i]
        return float(s)

    def array_rec(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Array recurrence one element behind."""
        out[0] = x[0]
        for i in range(1, x.shape[0]):
            out[i] = out[i - 1] * 0.5 + x[i]
        return out

    def stencil1(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        """1-D three-point stencil."""
        n = a.shape[0]
        for i in range(1, n - 1):
            out[i] = (a[i - 1] + a[i] + a[i + 1]) * 1.0 / 3.0
        return out

    def stencil2(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        """2-D five-point stencil."""
        n = a.shape[0]
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                out[i, j] = (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1]) * 0.25
        return out

    def reduction(x: np.ndarray) -> float:
        """Fixed-order scalar sum."""
        total = 0.0
        for i in range(x.shape[0]):
            total = total + x[i]
        return float(total)

    x = np.linspace(0.1, 2.0, 128)
    assert _classes(scalar_rec, x) == ["recurrence"]
    out = np.zeros_like(x)
    assert _classes(array_rec, x, out) == ["recurrence"]
    assert _classes(stencil1, x, out) == ["stencil"]
    a = np.linspace(0.1, 2.0, 64).reshape(8, 8)
    out2 = np.zeros_like(a)
    assert _classes(stencil2, a, out2) == ["stencil", "stencil"]
    assert _classes(reduction, x) == ["reduction"]

    rec = _classifications(array_rec, x, out)[0]
    assert rec.kind == "recurrence" and rec.dependence
    assert rec.dependences and rec.dependences[0].distance == ((0, 1),)
    st = _classifications(stencil1, x, out)[0]
    assert st.kind == "stencil" and st.neighbor_offsets


def test_classifier_invariant_scalar_is_not_carried() -> None:
    """A scalar read from outside the loop and never written in the body is invariant, not carried."""
    def invariant(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Use an invariant scalar loaded from `x[0]`."""
        s = x[0]
        for i in range(1, x.shape[0]):
            out[i] = x[i] * s
        return out

    def shift(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Carry the previous value of `s` across iterations."""
        s = x[0]
        for i in range(1, x.shape[0]):
            out[i] = s
            s = x[i]
        return out

    x = np.linspace(0.1, 2.0, 24)
    out = np.zeros_like(x)
    inv = _classifications(invariant, x, out)[0]
    assert inv.kind == "independent" and inv.carried_scalars == ()
    sh = _classifications(shift, x, out)[0]
    assert sh.kind == "recurrence" and sh.carried_scalars


def test_private_scratch_requires_full_first_write() -> None:
    """Only scratch roots whose first access is a full-root write are loop-local."""
    bufs = [
        replay._BufInfo(kind=replay._replay.BUF_SCRATCH, typenum=replay._replay.NPY_DOUBLE,
                        shape=(4,), strides=(8,)),
        replay._BufInfo(kind=replay._replay.BUF_INPUT, typenum=replay._replay.NPY_DOUBLE,
                        shape=(4,), strides=(8,)),
    ]
    full = dependences.Access(root=0, source=0, mode="write", const=0, width=32, exact=False, op_index=0)
    partial = dependences.Access(root=0, source=0, mode="write", const=8, width=16, exact=False, op_index=0)
    first_read = dependences.Access(root=0, source=0, mode="read", const=0, width=32, exact=False, op_index=0)
    write_later = dependences.Access(root=0, source=0, mode="write", const=0, width=32, exact=False, op_index=1)
    input_full = dependences.Access(root=1, source=1, mode="write", const=0, width=32, exact=False, op_index=0)
    assert dependences._private_scratch_roots([full, write_later], bufs) == (0,)
    assert dependences._private_scratch_roots([partial, write_later], bufs) == ()
    assert dependences._private_scratch_roots([first_read, write_later], bufs) == ()
    assert dependences._private_scratch_roots([input_full], bufs) == ()


@settings(max_examples=150, deadline=None)
@given(
    nslots=st.integers(min_value=1, max_value=3),
    bounds=st.lists(st.integers(min_value=0, max_value=4), min_size=1, max_size=3),
    terms=st.lists(st.sampled_from([-4, -3, -2, -1, 0, 1, 2, 3, 4]), min_size=1, max_size=3),
    const=st.integers(min_value=-12, max_value=12),
    span=st.integers(min_value=0, max_value=6),
    offset=st.integers(min_value=-6, max_value=3),
)
def test_solver_matches_bruteforce_affine_interval(nslots: int, bounds: list[int], terms: list[int],
                                                   const: int, span: int, offset: int) -> None:
    """`_solve_interval` agrees with exhaustive bounded enumeration and returns valid witnesses."""
    slots = list(range(nslots))
    bound_map = {slot: (-bounds[slot % len(bounds)], bounds[slot % len(bounds)]) for slot in slots}
    coeff_map = {slot: terms[slot % len(terms)] for slot in slots}
    target = random.Random(nslots * 17 + const).choice(slots)
    low = offset
    high = offset + span
    ranges = [range(bound_map[s][0], bound_map[s][1] + 1) for s in slots]
    expected = False
    for values in itertools.product(*ranges):
        if values[target] == 0:
            continue
        val = const + sum(coeff_map[s] * values[s] for s in slots)
        if low <= val <= high:
            expected = True
            break
    status, witness = dependences._solve_interval(const, coeff_map, bound_map, target, low, high)
    if status is None:
        return
    assert bool(status) is expected
    if status:
        assert witness is not None and target in witness and witness[target] != 0
        for slot, delta in witness.items():
            assert bound_map[slot][0] <= delta <= bound_map[slot][1]
        val = const + sum(coeff_map[s] * witness.get(s, 0) for s in slots)
        assert low <= val <= high


@settings(max_examples=120, deadline=None)
@given(
    nslots=st.integers(min_value=1, max_value=2),
    counts=st.lists(st.integers(min_value=2, max_value=4), min_size=1, max_size=2),
    coeffs=st.lists(st.sampled_from([-16, -8, 0, 8, 16]), min_size=1, max_size=2),
    starts=st.lists(st.integers(min_value=-2, max_value=2), min_size=1, max_size=2),
    const_w=st.integers(min_value=-4, max_value=4),
    const_r=st.integers(min_value=-4, max_value=4),
    widths=st.lists(st.sampled_from([8, 16, 24]), min_size=1, max_size=2),
    exact=st.booleans(),
    different_slope=st.booleans(),
)
def test_access_dependence_never_false_independent(nslots: int, counts: list[int], coeffs: list[int],
                                                   starts: list[int], const_w: int, const_r: int,
                                                   widths: list[int], exact: bool,
                                                   different_slope: bool) -> None:
    """A false `_access_dependence` result means no true overlap exists; witnesses verify overlap."""
    slots = list(range(nslots))
    slot_bounds = {(s): (starts[s % len(starts)], counts[s % len(counts)]) for s in slots}
    cw = {s: coeffs[s % len(coeffs)] for s in slots}
    cr = dict(cw)
    if different_slope:
        cr[0] = cr[0] + 8
    width = widths[0] * 8 if exact else widths[0]
    # For exact element accesses use aligned offsets (multiples of element width).
    mul = width if exact else 1
    w = dependences.Access(
        root=0, source=0, mode="write", const=const_w * mul, terms=cw, width=width,
        exact=exact, op_index=0,
    )
    r = dependences.Access(
        root=0, source=1, mode="read", const=const_r * mul, terms=cr, width=width,
        exact=exact, op_index=1,
    )
    target = slots[0]
    ranges = [range(slot_bounds[s][0], slot_bounds[s][0] + slot_bounds[s][1]) for s in slots]
    expected_witness = None
    for iw in itertools.product(*ranges):
        for ir in itertools.product(*ranges):
            if iw[target] == ir[target]:
                continue
            if _overlapping(w, r, iw, ir):
                expected_witness = (iw, ir)
                break
        if expected_witness is not None:
            break
    status, witness = dependences._access_dependence(w, r, target, slot_bounds)
    if status is False:
        assert expected_witness is None, (w, r, expected_witness, witness)
    elif status is True and witness is not None:
        # The witness maps sink - source deltas; place the source so both iterations are in bounds.
        iw_list: list[int] = []
        ir_list: list[int] = []
        for s in slots:
            start, count = slot_bounds[s]
            delta = witness.get(s, 0)
            source_start = start + max(0, -delta)
            assert start <= source_start < start + count
            iw_list.append(source_start)
            ir_list.append(source_start + delta)
            assert start <= ir_list[-1] < start + count
        iw = tuple(iw_list)
        ir = tuple(ir_list)
        assert witness.get(target, 0) != 0
        assert _overlapping(w, r, iw, ir), (w, r, witness)
    if not different_slope and status is not None:
        assert bool(status) is (expected_witness is not None)


def test_solver_budget_exhaustion_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exhausting the solver budget returns an unknown status rather than independent."""
    monkeypatch.setattr(dependences, "MAX_SOLVER_STEPS", 1)
    bounds = {0: (-100, 100), 1: (-100, 100)}
    status, witness = dependences._solve_interval(3, {1: 7}, bounds, 0, 0, 0)
    assert status in (False, None)
    status2, _ = dependences._solve_interval(
        1, {1: 7}, bounds, 1, 0, 10,
    )
    assert status2 in (True, None)
    # 2*d0 + 7*d1 = 0 needs d1 = 2 (then d0 = -7); the search tests d1 = 0 and
    # d1 = 1 before that, so the one-step budget is exhausted on the second candidate.
    status3, witness3 = dependences._solve_interval(
        0, {0: 2, 1: 7}, bounds, 0, 0, 0,
    )
    assert status3 is None and witness3 is None


def test_unproven_dependence_classifies_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A None from the dependence test makes the whole loop unknown."""
    def rec(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Array recurrence whose dependence test will be forced unknown."""
        out[0] = x[0]
        for i in range(1, x.shape[0]):
            out[i] = out[i - 1] + x[i]
        return out

    x = np.linspace(0.1, 2.0, 16)
    out = np.zeros_like(x)
    monkeypatch.setattr(dependences, "_access_dependence", lambda *args: (None, None))
    assert _classes(rec, x, out) == ["unknown"]


def test_classifier_loop_bench_coverage() -> None:
    """Captured loop_bench cases classify as their Phase 0 contract says."""
    from prototypes.lazy import replay
    from prototypes.lazy.programs import loop_bench
    expected = {
        "independent_elementwise": ["independent"],
        "independent_row_reduction": ["independent"],
        "scalar_recurrence": ["recurrence"],
        "array_recurrence": ["recurrence"],
        "stencil_1d": ["stencil"],
        "stencil_2d": ["stencil", "stencil"],
        "stencil_3d": ["stencil", "stencil", "stencil"],
        "order_sensitive_reduction": ["reduction"],
        "invariant_if": ["independent"],
        "overlapping_views": ["recurrence"],
        "mid_loop_divide": ["independent"],
    }
    cases = {case.name: case for case in loop_bench.cases()}
    captured = set()
    for name, case in cases.items():
        inputs = case.make("small")
        replay.clear()
        replay.enable()
        try:
            # A call that warns is not recorded, and one of the cases divides by zero.
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                for _ in range(3):
                    args = loop_bench.clone_inputs(inputs, np)
                    try:
                        case.function(*args)
                    except Exception:  # noqa: BLE001 - flag cases can raise on plain inputs
                        pass
            classes = replay.loop_classes(case.function.__code__)
        finally:
            replay.disable()
        if classes:
            captured.add(name)
        assert classes == expected.get(name, []), (name, classes, expected.get(name, []))
    assert set(expected) <= captured


def test_classifier_loops_py_and_unknown_operations() -> None:
    """`loops.py` seidel/wdist classify stencil/recurrence and independent; argmin loops are unknown."""
    from prototypes.lazy.programs import corpus, loops
    steps, points, grid = loops._seidel_data("small")
    assert set(_classes(loops.seidel_2d, np, steps, points, grid)) == {"stencil", "recurrence"}
    A, B, W = loops._wdist_data("small")
    assert _classes(loops.wdist, np, A, B, W) == ["independent", "independent"]
    wdist_classes = _classifications(loops.wdist, np, A, B, W)
    assert all(c.private_buffers for c in wdist_classes)

    prog = corpus.by_name(["make_decision"])[0]
    inp = prog.make("small")
    replay.clear()
    replay.enable()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(3):
                prog.run(np, inp)
        code = next(iter(replay._LOOP_CLASSIFICATIONS))
        cls = replay.loop_classes(code)
    finally:
        replay.disable()
    assert cls == ["unknown"]


# ---- Differential oracle checks on classifier promises.

def _tiled_shuffled_elementwise(x: np.ndarray, tile: int = 7) -> np.ndarray:
    """Run an independent elementwise loop with tiled, reversed iteration order.

    Args:
        x: Input vector.
        tile: Block size for tiled execution.

    Returns:
        Output array computed in reordered iterations.
    """
    out = np.zeros_like(x)
    n = x.shape[0]
    blocks = [list(range(start, min(start + tile, n))) for start in range(0, n, tile)]
    for block in reversed(blocks):
        for i in reversed(block):
            out[i] = x[i] * 2.0 + 1.0
    return out


def test_independent_loop_survives_shuffled_tiled_oracle_execution() -> None:
    """A loop classified independent gives bit-identical output under shuffled/tiled iteration order."""
    def elementwise(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Elementwise loop over a vector."""
        for i in range(x.shape[0]):
            out[i] = x[i] * 2.0 + 1.0
        return out

    rng = np.random.default_rng(11)
    x = rng.standard_normal(200)
    out = np.zeros_like(x)
    classes = _classes(elementwise, x, out)
    assert classes == ["independent"]
    ref = elementwise(x, np.zeros_like(x))
    oracle = _tiled_shuffled_elementwise(x)
    assert _bytes_same(oracle, ref)


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=24),
    stride=st.integers(min_value=1, max_value=4),
    scale=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False,
                    width=64),
    seed=st.integers(min_value=0, max_value=2**16),
)
def test_independent_affine_loop_property_oracle(n: int, stride: int, scale: float, seed: int) -> None:
    """Random independent affine-scatter loops stay bit-identical under reordered execution."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    out = np.zeros(n * stride)
    replay.clear()
    replay.enable()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(3):
                _affine_scatter(x, out.copy(), n, stride, scale)
        assert replay.loop_classes(_affine_scatter.__code__) == ["independent"]
        assert replay.loop_transforms(_affine_scatter.__code__) == [
            "scalar-elementwise-batch"
        ]
    finally:
        replay.disable()
    ref = _affine_scatter(x, np.zeros(n * stride), n, stride, scale)
    # Oracle: reversed tiled order of the same independent iteration body.
    oracle = np.zeros(n * stride)
    order = list(range(n))
    rng_order = random.Random(seed)
    rng_order.shuffle(order)
    tile = 3
    grouped: list[list[int]] = []
    for start in range(0, len(order), tile):
        grouped.append(order[start:start + tile])
    for block in reversed(grouped):
        for i in block:
            oracle[i * stride] = x[i] * scale + 1.0
    assert _bytes_same(oracle, ref)


def test_dependent_loop_rejects_reordered_oracle_execution() -> None:
    """Recurrence and reduction classes are not independent; reversing iteration order changes bits."""
    def array_rec(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Array recurrence one element behind."""
        out[0] = x[0]
        for i in range(1, x.shape[0]):
            out[i] = out[i - 1] * 0.5 + x[i]
        return out

    def reduction(x: np.ndarray) -> float:
        """Left-to-right floating-point sum."""
        total = 0.0
        for i in range(x.shape[0]):
            total = total + x[i]
        return float(total)

    x = np.array([1.0, 1e-16, -1.0, 1e-16] * 32, dtype=np.float64)
    out = np.zeros_like(x)
    assert _classes(array_rec, x, out) == ["recurrence"]
    assert _classes(reduction, x) == ["reduction"]
    ref_rec = array_rec(x, np.zeros_like(x))
    # Reverse iteration produces a different result for a true recurrence.
    rev_out = np.zeros_like(x)
    rev_out[-1] = x[-1]
    for i in range(x.shape[0] - 2, -1, -1):
        rev_out[i] = rev_out[i + 1] * 0.5 + x[i]
    assert not _bytes_same(rev_out, ref_rec)
    ref_sum = reduction(x)
    rev_sum = 0.0
    for i in range(x.shape[0] - 1, -1, -1):
        rev_sum = rev_sum + x[i]
    assert not _bytes_same(np.float64(rev_sum), np.float64(ref_sum))


def test_self_waw_loop_invariant_write_not_independent() -> None:
    """Overwriting the same output slot across iterations is a WAW dependence, never independent."""
    def overwrite_zero(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Overwrite out[0] on every iteration."""
        for i in range(a.shape[0]):
            out[0] = a[i]
        return out

    a = np.arange(10, dtype=np.float64)
    out = np.zeros(4, dtype=np.float64)
    assert _classes(overwrite_zero, a, out) == [dependences.RECURRENCE]


def test_self_waw_nested_outer_not_independent() -> None:
    """An outer loop overwriting the same row across iterations is never independent."""
    def overwrite_cols(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Write each row into out[j], overwriting across outer iterations."""
        for i in range(4):
            for j in range(4):
                out[j] = a[i, j]
        return out

    a = np.arange(16, dtype=np.float64).reshape(4, 4)
    out = np.zeros(4, dtype=np.float64)
    assert _classes(overwrite_cols, a, out) == [dependences.RECURRENCE, dependences.INDEPENDENT]


def test_live_out_scratch_not_private() -> None:
    """A scratch buffer overwritten each iteration and read after the loop is not private."""
    def live_out(a: np.ndarray) -> np.ndarray:
        """Keep the last iteration's scratch array and add 1 after the loop."""
        for i in range(2):
            tmp = a[i] * 2.0
        return tmp + 1.0

    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    replay.clear()
    replay.enable(warmup=1)
    try:
        ref = live_out(a)
        got = live_out(a)
        assert _bytes_same(got, ref)
        classes = replay.loop_classifications(live_out.__code__)
        assert len(classes) == 1
        assert classes[0].kind != dependences.INDEPENDENT
        assert classes[0].private_buffers == ()
    finally:
        replay.disable()
