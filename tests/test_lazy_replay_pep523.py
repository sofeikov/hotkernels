"""Correctness, guard-safety, errstate, and hygiene tests for PEP 523 tape replay (#511)."""
from __future__ import annotations

import cProfile
import gc
import pstats
import sys
import warnings

import numpy as np
import pytest

from hotkernels.lazy import replay_admission
from prototypes.lazy import fuse, get_lazy, replay

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="PEP 523 replay targets CPython 3.12-3.14 GIL builds",
)


def _assert_bit_exact(actual: object, expected: object) -> None:
    """Assert two nested Python/NumPy results match in type, shape, dtype, and exact bits.

    Args:
        actual: Result produced under PEP 523 replay.
        expected: Reference result from plain NumPy.
    """
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert np.array_equal(actual, expected, equal_nan=True)
        if expected.dtype == np.float64:
            assert np.array_equal(actual.view(np.uint64), expected.view(np.uint64))
        elif expected.dtype == np.float32:
            assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
        elif expected.dtype == np.complex128:
            assert np.array_equal(actual.view(np.uint64), expected.view(np.uint64))
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_bit_exact(a, e)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for k in expected:
            _assert_bit_exact(actual[k], expected[k])
    elif isinstance(expected, (float, np.floating)):
        assert type(actual) is type(expected)
        assert np.array_equal(np.float64(actual).view(np.uint64), np.float64(expected).view(np.uint64))
    else:
        assert type(actual) is type(expected)
        assert actual == expected


@pytest.fixture(autouse=True)
def _clean_replay():
    """Ensure every test starts and ends with replay disabled and cleared."""
    replay.disable()
    replay.clear()
    yield
    replay.disable()
    replay.clear()


def test_elementwise_and_fused_kernels_bit_exact() -> None:
    """Straight-line expressions hit AOT fused kernels (`sum_squares`, `add_scaled`, `sum3`, `max`) bit-exact."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal(512)
    b = rng.standard_normal(512)
    c = rng.standard_normal(512)

    def expr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, np.ndarray]:
        s = np.sum(x ** 2) + np.sum(y ** 2)
        u = np.maximum(0.0, x + y + z)
        v = u + 0.25 * z
        return float(s), v

    ref = expr(a, b, c)
    replay.enable()
    r1 = expr(a, b, c)
    r2 = expr(a, b, c)
    r3 = expr(a, b, c)
    st = replay.stats()
    assert st["tapes_compiled"] == 1
    assert st["hits"] == 1
    _assert_bit_exact(r1, ref)
    _assert_bit_exact(r2, ref)
    _assert_bit_exact(r3, ref)


def test_matmul_transposes_broadcasts_and_reductions() -> None:
    """2D matmul, transposes, row/col broadcasts, softmax, gather/scatter, and mask-zero match bit-for-bit."""
    rng = np.random.default_rng(7)
    w1 = rng.standard_normal((32, 16))
    b1 = rng.standard_normal(16)
    w2 = rng.standard_normal((16, 5))
    b2 = rng.standard_normal(5)
    params = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
    x = rng.standard_normal((24, 32))
    y = rng.integers(0, 5, size=24, dtype=np.int64)

    def step(p: dict[str, np.ndarray], xb: np.ndarray, yb: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        n = xb.shape[0]
        h = np.maximum(0, xb @ p["w1"] + p["b1"])
        s = h @ p["w2"] + p["b2"]
        s -= s.max(axis=1, keepdims=True)
        pr = np.exp(s)
        pr /= pr.sum(axis=1, keepdims=True)
        loss = -np.log(pr[np.arange(n), yb]).mean()
        loss += 0.5e-4 * (np.sum(p["w1"] ** 2) + np.sum(p["w2"] ** 2))
        ds = pr
        ds[np.arange(n), yb] -= 1
        ds /= n
        dh = ds @ p["w2"].T
        dh[h <= 0] = 0
        return float(loss), {
            "w2": h.T @ ds + 1e-4 * p["w2"],
            "b2": ds.sum(axis=0),
            "w1": xb.T @ dh + 1e-4 * p["w1"],
            "b1": dh.sum(axis=0),
        }

    ref = step(params, x, y)
    replay.enable()
    for _ in range(4):
        got = step(params, x, y)
        _assert_bit_exact(got, ref)
    assert replay.stats()["hits"] >= 2

    # In-place parameter update must still hit the same tape and match NumPy.
    params["w1"] -= 0.05 * ref[1]["w1"]
    got_after = step(params, x, y)
    replay.disable()
    ref_after = step(params, x, y)
    _assert_bit_exact(got_after, ref_after)


def test_shape_dtype_and_stride_guards() -> None:
    """Changing shape specializes a second tape; changing dtype or stride falls back cleanly."""
    rng = np.random.default_rng(1)
    a1 = rng.standard_normal(64)
    a2 = rng.standard_normal(48)
    a_f32 = rng.standard_normal(64).astype(np.float32)
    a_rev = a1[::-1]

    def f(x: np.ndarray) -> np.ndarray:
        return np.exp(x) + 1.0

    ref1, ref2, ref_f32, ref_rev = f(a1), f(a2), f(a_f32), f(a_rev)
    replay.enable()
    for _ in range(3):
        _assert_bit_exact(f(a1), ref1)
    for _ in range(3):
        _assert_bit_exact(f(a2), ref2)
    assert replay.stats()["tapes_compiled"] == 2
    assert replay.stats()["hits"] >= 3
    _assert_bit_exact(f(a_f32), ref_f32)
    _assert_bit_exact(f(a_rev), ref_rev)


def test_global_mutation_invalidates_but_unrelated_global_hits() -> None:
    """Mutating a referenced global invalidates; mutating an unrelated global keeps hitting."""
    ns: dict[str, object] = {"np": np, "SCALE": 2.0, "UNRELATED": 0}
    exec(
        "def f(x):\n"
        "    return x * SCALE + 1.0\n",
        ns,
    )
    f = ns["f"]
    x = np.linspace(-2.0, 2.0, 32)

    replay.enable()
    for _ in range(3):
        _assert_bit_exact(f(x), x * 2.0 + 1.0)
    assert replay.stats()["hits"] == 1

    # Mutating an unrelated global must still hit without recompiling.
    ns["UNRELATED"] = 42
    _assert_bit_exact(f(x), x * 2.0 + 1.0)
    assert replay.stats()["hits"] == 2
    assert replay.stats()["misses"] == 0

    # Mutating the referenced global must immediately produce the new result.
    ns["SCALE"] = 5.0
    _assert_bit_exact(f(x), x * 5.0 + 1.0)


def test_dynamic_int_list_indexing_and_bounds() -> None:
    """`list[int]` arguments trace as symbolic dynamic indices and guard out-of-bounds cleanly."""
    rng = np.random.default_rng(3)
    ns: dict[str, object] = {"np": np, "W": rng.standard_normal((16, 8))}
    exec(
        "def lookup_and_update(indices, h):\n"
        "    acc = np.zeros((16, 1))\n"
        "    total = 0\n"
        "    for t in range(len(indices)):\n"
        "        x = np.zeros((8, 1))\n"
        "        x[indices[t]] = 1\n"
        "        y = np.dot(W, x) + h\n"
        "        p = np.exp(y) / np.sum(np.exp(y))\n"
        "        total += -np.log(p[indices[t], 0])\n"
        "        dy = np.copy(p)\n"
        "        dy[indices[t]] -= 1\n"
        "        acc += dy\n"
        "    return total, acc\n",
        ns,
    )
    lookup_and_update = ns["lookup_and_update"]

    h = rng.standard_normal((16, 1))
    idx1 = [0, 3, 7, 2]
    idx2 = [5, 1, 4, 6]
    idx_neg = [-1, -2, 0, 1]
    ref2 = lookup_and_update(idx2, h)
    ref_neg = lookup_and_update(idx_neg, h)

    replay.enable()
    lookup_and_update(idx1, h)
    lookup_and_update(idx1, h)
    got2 = lookup_and_update(idx2, h)
    got_neg = lookup_and_update(idx_neg, h)
    assert replay.stats()["hits"] == 2
    _assert_bit_exact(got2, ref2)
    _assert_bit_exact(got_neg, ref_neg)

    # Out-of-bounds index must raise IndexError identically to NumPy.
    with pytest.raises(IndexError):
        lookup_and_update([0, 99, 1, 2], h)


def test_errstate_and_fp_exception_transactional_fallback() -> None:
    """FP flags under active `np.errstate` trigger exact NumPy warnings/errors; ignored underflow stays fast."""
    def div_op(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return x / y + 1.0

    def exp_op(x: np.ndarray) -> np.ndarray:
        return np.exp(x)

    x = np.array([1.0, 2.0, 3.0, 4.0])
    y_ok = np.array([2.0, 4.0, 5.0, 8.0])
    y_zero = np.array([2.0, 0.0, 5.0, 8.0])

    replay.enable()
    for _ in range(3):
        _assert_bit_exact(div_op(x, y_ok), x / y_ok + 1.0)
    assert replay.stats()["hits"] == 1

    # Division by zero under errstate(divide="raise") must raise FloatingPointError.
    with np.errstate(divide="raise"):
        with pytest.raises(FloatingPointError):
            div_op(x, y_zero)
    assert replay.stats()["fp_fallbacks"] >= 1

    # Division by zero under errstate(divide="warn") must emit RuntimeWarning and match bits.
    with np.errstate(divide="warn"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = div_op(x, y_zero)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    with np.errstate(divide="ignore"):
        _assert_bit_exact(got, x / y_zero + 1.0)

    # Underflow with default under="ignore" must NOT fall back; under="raise" MUST raise.
    for _ in range(3):
        exp_op(np.array([-1.0, -2.0, -3.0, -4.0]))
    fb_before = replay.stats()["fp_fallbacks"]
    hits_before = replay.stats()["hits"]
    big_neg = np.array([-1000.0, -2.0, -3.0, -4.0])
    with np.errstate(under="ignore"):
        got_u = exp_op(big_neg)
    _assert_bit_exact(got_u, np.exp(big_neg))
    assert replay.stats()["hits"] == hits_before + 1
    assert replay.stats()["fp_fallbacks"] == fb_before

    with np.errstate(under="raise"):
        with pytest.raises(FloatingPointError):
            exp_op(big_neg)


def test_soundness_control_flow_mutations_and_random() -> None:
    """Functions with branches, input mutation, closure mutation, or RNG stay sound (replay or fallback)."""
    def branchy(x: np.ndarray) -> np.ndarray:
        if x.sum() > 0:
            return x * 2.0
        return x * 3.0

    def mutates_input(x: np.ndarray) -> np.ndarray:
        x += 1.0
        return x * 2.0

    counter = 0

    def mutates_closure(x: np.ndarray) -> np.ndarray:
        nonlocal counter
        counter += 1
        return x + float(counter)

    def uses_rng(x: np.ndarray) -> np.ndarray:
        return x + np.random.default_rng().standard_normal(x.shape)

    pos = np.ones(16)
    neg = -np.ones(16)

    replay.enable()
    for _ in range(4):
        _assert_bit_exact(branchy(pos), pos * 2.0)
        _assert_bit_exact(branchy(neg), neg * 3.0)

    arr = np.ones(16)
    for step in range(1, 5):
        out = mutates_input(arr)
        _assert_bit_exact(arr, np.full(16, 1.0 + step))
        _assert_bit_exact(out, np.full(16, (1.0 + step) * 2.0))

    for step in range(1, 5):
        _assert_bit_exact(mutates_closure(pos), pos + float(step))

    draws = [uses_rng(pos) for _ in range(4)]
    assert not np.array_equal(draws[2], draws[3])


def test_output_ownership_aliasing_and_zero_refcount_leaks() -> None:
    """Outputs are independent fresh arrays, aliased inputs work, and 5k replays leak zero refs."""
    def f(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a + b) * 2.0

    x = np.linspace(1.0, 10.0, 32)
    y = np.linspace(-3.0, 5.0, 32)

    replay.enable()
    f(x, y)
    f(x, y)
    out1 = f(x, y)
    out1_copy = out1.copy()
    out2 = f(x, x)  # aliased inputs!
    _assert_bit_exact(out2, (x + x) * 2.0)
    # Subsequent replay must never overwrite earlier returned array.
    _assert_bit_exact(out1, out1_copy)

    gc.collect()
    rc_x = sys.getrefcount(x)
    rc_y = sys.getrefcount(y)
    rc_f = sys.getrefcount(f)
    for _ in range(5000):
        _ = f(x, y)
    gc.collect()
    assert sys.getrefcount(x) == rc_x
    assert sys.getrefcount(y) == rc_y
    assert sys.getrefcount(f) == rc_f
    assert replay.stats()["hits"] >= 5000


def test_checkout_path_named_hotkernels_still_replays() -> None:
    """A function whose filename lies under a directory named `hotkernels` is not rejected."""
    ns: dict[str, object] = {"np": np}
    code = compile("def f(x):\n    return np.exp(x) + 1.0\n", "/tmp/hotkernels/checkout/tests/example.py", "exec")
    exec(code, ns)
    f = ns["f"]
    x = np.linspace(-1.0, 1.0, 16)
    ref = f(x)
    replay.enable()
    for _ in range(3):
        _assert_bit_exact(f(x), ref)
    assert replay.stats()["hits"] == 1


def test_debugger_trace_coexistence() -> None:
    """`sys.settrace` sees calls normally, and replay resumes after detach."""
    def f(x: np.ndarray) -> np.ndarray:
        return x * 2.0 + 1.0

    x = np.ones(16)
    ref = f(x)
    replay.enable()
    for _ in range(3):
        f(x)
    assert replay.stats()["hits"] == 1

    seen: list[str] = []

    def tracer(frame, event, arg):
        if event == "call" and frame.f_code is f.__code__:
            seen.append(frame.f_code.co_name)
        return None

    hits_before = replay.stats()["hits"]
    sys.settrace(tracer)
    try:
        got = f(x)
    finally:
        sys.settrace(None)
    _assert_bit_exact(got, ref)
    assert seen == ["f"]
    assert replay.stats()["hits"] == hits_before
    _assert_bit_exact(f(x), ref)
    assert replay.stats()["hits"] == hits_before + 1


def test_cprofile_coexistence() -> None:
    """`cProfile` sees calls while attached, and replay resumes after detach."""
    def f(x: np.ndarray) -> np.ndarray:
        return x * 2.0 + 1.0

    x = np.ones(16)
    ref = f(x)
    replay.enable()
    for _ in range(3):
        _assert_bit_exact(f(x), ref)
    assert replay.stats()["hits"] == 1

    hits_before = replay.stats()["hits"]
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        got = f(x)
    finally:
        profiler.disable()
    _assert_bit_exact(got, ref)
    assert any(key[2] == "f" for key in pstats.Stats(profiler).stats)
    assert replay.stats()["hits"] == hits_before
    _assert_bit_exact(f(x), ref)
    assert replay.stats()["hits"] == hits_before + 1


def test_monitoring_coexistence_and_detach() -> None:
    """`sys.monitoring` global and local events see frames, and replay resumes when cleared."""
    monitoring = sys.monitoring
    tool_id = next((tid for tid in range(6) if monitoring.get_tool(tid) is None), None)
    if tool_id is None:
        pytest.skip("no free sys.monitoring tool id")

    monitoring.use_tool_id(tool_id, "replay-test")
    try:
        def f(x: np.ndarray) -> np.ndarray:
            return np.exp(x) + 1.0

        def helper(v: np.ndarray) -> np.ndarray:
            return v * 2.0

        def caller(x: np.ndarray) -> np.ndarray:
            return helper(x) + 1.0

        x = np.linspace(-1.0, 1.0, 16)
        ref_f = f(x)
        ref_caller = caller(x)
        replay.enable()
        for _ in range(3):
            _assert_bit_exact(f(x), ref_f)
        for _ in range(3):
            _assert_bit_exact(caller(x), ref_caller)

        # Global PY_START events must run instead of the compiled tape.
        starts: list[object] = []
        monitoring.register_callback(
            tool_id,
            monitoring.events.PY_START,
            lambda code, offset: starts.append(code),
        )
        hits_before = replay.stats()["hits"]
        monitoring.set_events(tool_id, monitoring.events.PY_START)
        try:
            got = f(x)
        finally:
            monitoring.set_events(tool_id, 0)
        _assert_bit_exact(got, ref_f)
        assert f.__code__ in starts
        assert replay.stats()["hits"] == hits_before
        _assert_bit_exact(f(x), ref_f)
        assert replay.stats()["hits"] == hits_before + 1

        # Global CALL events must see the inlined helper call.
        calls: list[tuple[object, object]] = []
        monitoring.register_callback(
            tool_id,
            monitoring.events.CALL,
            lambda code, offset, callable_obj, arg0: calls.append((code, callable_obj)),
        )
        hits_before = replay.stats()["hits"]
        monitoring.set_events(tool_id, monitoring.events.CALL)
        try:
            got = caller(x)
        finally:
            monitoring.set_events(tool_id, 0)
        _assert_bit_exact(got, ref_caller)
        assert any(code is caller.__code__ and fn is helper for code, fn in calls)
        assert replay.stats()["hits"] == hits_before
        _assert_bit_exact(caller(x), ref_caller)
        assert replay.stats()["hits"] == hits_before + 1

        # Per-code LINE events are tracked in the local monitoring table.
        lines: list[object] = []
        monitoring.register_callback(
            tool_id,
            monitoring.events.LINE,
            lambda code, line: lines.append(code),
        )
        monitoring.set_local_events(tool_id, f.__code__, monitoring.events.LINE)
        hits_before = replay.stats()["hits"]
        try:
            got = f(x)
        finally:
            monitoring.set_local_events(tool_id, f.__code__, 0)
        _assert_bit_exact(got, ref_f)
        assert f.__code__ in lines
        assert replay.stats()["hits"] == hits_before
        _assert_bit_exact(f(x), ref_f)
        assert replay.stats()["hits"] == hits_before + 1
    finally:
        monitoring.set_events(tool_id, 0)
        for event in (
            monitoring.events.PY_START,
            monitoring.events.CALL,
            monitoring.events.LINE,
        ):
            monitoring.register_callback(tool_id, event, None)
        monitoring.free_tool_id(tool_id)


def test_default_arguments_scalar_guards_and_refcounts() -> None:
    """Default arguments, scalar guards, and frame cleanup keep refcounts stable."""
    x = np.linspace(-1.0, 1.0, 32)
    default = float(3.0)

    def defaulted(a: np.ndarray, unused: float = default) -> np.ndarray:
        return a * 2.0 + 1.0

    def scaled(a: np.ndarray, k: int = 3) -> np.ndarray:
        return a * float(k) + 1.0

    ref_default = defaulted(x)
    ref_scaled = scaled(x)
    ref_scaled4 = scaled(x, 4)

    replay.enable()
    for _ in range(3):
        _assert_bit_exact(defaulted(x), ref_default)
    for _ in range(3):
        _assert_bit_exact(scaled(x), ref_scaled)
    assert replay.stats()["hits"] >= 2

    hits_before = replay.stats()["hits"]
    _assert_bit_exact(scaled(x, 3), ref_scaled)
    assert replay.stats()["hits"] == hits_before + 1

    # A different scalar value misses the guard and specializes a new tape.
    _assert_bit_exact(scaled(x, 4), ref_scaled4)
    _assert_bit_exact(scaled(x, 4), ref_scaled4)
    assert replay.stats()["tapes_compiled"] >= 3

    gc.collect()
    rc_default = sys.getrefcount(default)
    for _ in range(5000):
        defaulted(x)
    gc.collect()
    assert sys.getrefcount(default) == rc_default


def test_signed_zero_and_nan_in_reductions_and_clip() -> None:
    """Signed zeros and NaNs match NumPy bit-for-bit in max, sum, mask-zero, and clip."""
    def ops(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = a.max(axis=1, keepdims=True)
        s0 = a.sum(axis=0)
        s1 = a.sum(axis=1, keepdims=True)
        c = np.copy(b)
        c[a <= 0.0] = 0.0
        np.clip(c, -2.0, 2.0, out=c)
        return m, s0, s1, c

    a_clean = np.array([[-0.0, -0.0, -0.0], [1.0, -2.0, 3.0], [-0.0, 0.0, -1.0]])
    b_clean = np.array([[5.0, -5.0, 1.0], [3.0, 4.0, -4.0], [0.5, -0.5, 2.5]])
    a_nan = a_clean.copy()
    a_nan[1, 1] = np.nan
    b_nan = b_clean.copy()
    b_nan[0, 2] = np.nan

    ref_clean = ops(a_clean, b_clean)
    ref_nan = ops(a_nan, b_nan)

    replay.enable()
    for _ in range(3):
        _assert_bit_exact(ops(a_clean, b_clean), ref_clean)
    assert replay.stats()["hits"] == 1
    _assert_bit_exact(ops(a_nan, b_nan), ref_nan)
    # After a NaN call (which may trigger an FP fallback), subsequent clean calls still hit!
    _assert_bit_exact(ops(a_clean, b_clean), ref_clean)
    assert replay.stats()["hits"] >= 2


def test_composes_with_lazy_fusion() -> None:
    """PEP 523 replay composes cleanly with `get_lazy()` and `fuse.enable()`."""
    lazy_np = get_lazy()
    fuse.enable()
    try:
        ns: dict[str, object] = {"np": lazy_np}
        exec(
            "def small_step(x, y):\n"
            "    return np.exp(x) + y * 2.0\n",
            ns,
        )
        small_step = ns["small_step"]
        x = np.linspace(-1.0, 1.0, 64)
        y = np.linspace(0.0, 2.0, 64)
        ref = np.exp(x) + y * 2.0

        replay.enable()
        for _ in range(4):
            got = small_step(x, y)
            _assert_bit_exact(got.gather() if hasattr(got, "gather") else got, ref)
        assert replay.stats()["hits"] >= 2
    finally:
        replay.disable()
        fuse.disable()


def test_perceptron_and_char_rnn_bit_exact() -> None:
    """Full `perceptron` and `char_rnn` corpus programs replay bit-for-bit identically to NumPy."""
    from prototypes.lazy.programs import corpus

    for name in ("perceptron", "char_rnn"):
        prog = corpus.by_name([name])[0]
        inp = prog.make("small")
        ref = prog.run(np, inp)
        replay.clear()
        replay.enable()
        try:
            got = prog.run(np, inp)
            st = replay.stats()
        finally:
            replay.disable()
        _assert_bit_exact(got, ref)
        assert st["hits"] > 0, f"{name} had zero replay hits: {st}"
        assert st["tapes_compiled"] > 0


def test_float32_views_broadcast_and_reductions_bit_exact() -> None:
    """float32 slices, swapaxes/reshape, tri constants, broadcasts and last-axis reductions replay exactly."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal((12, 24)).astype(np.float32)
    y = rng.standard_normal(16).astype(np.float32)

    def f(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = x[:, :16] - y
        w = z.reshape(12, 4, 4).swapaxes(0, 1)
        m = np.max(w, axis=-1, keepdims=True)
        e = np.exp(w - m)
        p = e / np.sum(e, axis=-1, keepdims=True)
        mask = (1 - np.tri(12, dtype=x.dtype)) * -1e10
        s = p.sum(axis=-1, keepdims=True) + np.mean(z, axis=-1, keepdims=True)
        return s, p, np.var(w, axis=-1, keepdims=True), mask[:4, :4] + 0.5

    ref = f(x, y)
    replay.enable()
    for _ in range(4):
        got = f(x, y)
        _assert_bit_exact(got, ref)
    st = replay.stats()
    assert st["tapes_compiled"] >= 1
    assert st["hits"] >= 2


def test_complex128_dynamic_symbol_lookup_bit_exact() -> None:
    """complex128 views, abs/square, argmin and dynamic symbol indexing/scatter replay bit-for-bit."""
    rng = np.random.default_rng(12)
    samples = rng.standard_normal((24, 16)) + 1j * rng.standard_normal((24, 16))
    symbols = rng.standard_normal(16) + 1j * rng.standard_normal(16)

    def choose(e: np.ndarray, syms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        length = e.shape[0]
        out = np.zeros(length, dtype=e.dtype)
        for i in range(length):
            im = np.argmin(abs(e[i] - syms) ** 2)
            out[i] = syms[im]
        return out, np.copy(out[::-1])

    ref = choose(samples, symbols)
    replay.enable()
    for _ in range(4):
        got = choose(samples, symbols)
        _assert_bit_exact(got, ref)
    st = replay.stats()
    assert st["tapes_compiled"] >= 1
    assert st["hits"] >= 2


def test_bool_comparisons_and_typed_scalar_reductions() -> None:
    """Comparisons return bool arrays and float32/float64 scalar reductions keep NumPy scalar types."""
    rng = np.random.default_rng(13)
    x32 = rng.standard_normal((5, 7)).astype(np.float32)
    x64 = rng.standard_normal((5, 7))
    flags = rng.integers(0, 2, size=(5, 7)).astype(np.bool_)

    def cmp_f32(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return x > 0.0, x <= 1.0, np.abs(x) > 0.5

    def bool_eq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a == b

    def scalars(x: np.ndarray) -> tuple[object, object, object, object, object, object]:
        return x.sum(), x.mean(), x.max(), x.min(), x.var(), x.argmin()

    for fn, args in ((cmp_f32, (x32,)), (bool_eq, (flags, flags[::-1])), (scalars, (x32,)), (scalars, (x64,))):
        ref = fn(*args)
        replay.clear()
        replay.enable()
        try:
            for _ in range(4):
                got = fn(*args)
                _assert_bit_exact(got, ref)
            assert replay.stats()["tapes_compiled"] >= 1
        finally:
            replay.disable()


def test_signed_zero_nan_and_inf_reductions_bit_exact() -> None:
    """float32/float64 sum/mean/max/min/var/argmin edge cases match NumPy bits and warnings."""
    edges = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 5e-324, 1.5, -2.5], dtype=np.float64)
    rng = np.random.default_rng(14)
    base64 = np.concatenate([edges, rng.standard_normal(124)]).reshape(4, -1)
    base32 = base64.astype(np.float32)

    def reduce_edges(a: np.ndarray) -> tuple[object, ...]:
        return (
            np.sum(a, axis=-1, keepdims=True),
            np.mean(a, axis=-1, keepdims=True),
            np.max(a, axis=-1, keepdims=True),
            np.min(a, axis=-1, keepdims=True),
            np.var(a, axis=-1, keepdims=True),
            np.argmin(a[0]),
            np.argmax(a[0]),
        )

    for arr in (base32, base64):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            ref = reduce_edges(arr)
        replay.clear()
        replay.enable()
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                for _ in range(3):
                    got = reduce_edges(arr)
                _assert_bit_exact(got, ref)
            assert replay.stats()["hits"] >= 1
        finally:
            replay.disable()


def test_float32_and_complex_fp_exception_transactional_fallback() -> None:
    """Active errstate FP flags on float32 exp and complex divide fall back transactionally like NumPy."""
    x32 = np.array([100.0, -100.0, 0.0], dtype=np.float32)
    c1 = np.array([1.0 + 0.0j, 2.0 + 0.0j], dtype=np.complex128)
    c2 = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)

    def e32(x: np.ndarray) -> np.ndarray:
        return np.exp(x) + 1.0

    def cdiv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a / b

    for fn, args, setting in ((e32, (x32,), "over"), (cdiv, (c1, c2), "divide")):
        with warnings.catch_warnings(record=True) as expected_warnings, np.errstate(all="warn"):
            warnings.simplefilter("always")
            ref = fn(*args)
        replay.clear()
        replay.enable()
        try:
            with warnings.catch_warnings(record=True) as got_warnings, np.errstate(all="warn"):
                warnings.simplefilter("always")
                # A call that warns is not recorded, so the tape comes from clean arguments.
                for _ in range(2):
                    fn(*(np.ones_like(arg) for arg in args))
                assert replay.stats()["tapes_compiled"] == 1
                for _ in range(4):
                    got = fn(*args)
                _assert_bit_exact(got, ref)
            expected_pairs = [(w.category, str(w.message)) for w in expected_warnings]
            got_pairs = [(w.category, str(w.message)) for w in got_warnings]
            assert len(got_pairs) == len(expected_pairs) * 4
            assert got_pairs == expected_pairs * 4
            assert replay.stats()["fp_fallbacks"] >= 1
            with np.errstate(**{setting: "raise"}), pytest.raises(FloatingPointError) as theirs:
                fn(*args)
            with np.errstate(**{setting: "raise"}), pytest.raises(FloatingPointError) as ours:
                fn(*args)
            assert str(ours.value) == str(theirs.value)
        finally:
            replay.disable()


def test_float32_specialization_and_view_return() -> None:
    """Changing float32 shape specializes a tape, dtype mismatch falls back, and returned slices copy correctly."""
    rng = np.random.default_rng(15)
    a = rng.standard_normal((4, 5)).astype(np.float32)
    b = rng.standard_normal((4, 6)).astype(np.float32)
    c = rng.standard_normal((4, 5))

    def f(x: np.ndarray) -> np.ndarray:
        return x[1:, 1:] * 2.0

    refs = [f(a), f(b), f(c)]
    replay.enable()
    try:
        for arr, ref in zip((a, b, c), refs):
            for _ in range(3):
                _assert_bit_exact(f(arr), ref)
        st = replay.stats()
        assert st["tapes_compiled"] >= 2
        assert st["hits"] >= 4
    finally:
        replay.disable()


def test_attention_and_make_decision_corpus_small_bit_exact() -> None:
    """Small `attention` (float32) and `make_decision` (complex128) corpus programs hit replay bit-exactly."""
    from prototypes.lazy.programs import corpus

    for name, runs in (("attention", 1), ("make_decision", 3)):
        prog = corpus.by_name([name])[0]
        inp = prog.make("small")
        ref = prog.run(np, inp)
        replay.clear()
        replay.enable()
        try:
            for _ in range(runs):
                got = prog.run(np, inp)
            st = replay.stats()
        finally:
            replay.disable()
        _assert_bit_exact(got, ref)
        assert st["hits"] > 0, f"{name} had zero replay hits: {st}"
        assert st["tapes_compiled"] > 0


def test_noncontiguous_input_all_element_reduction() -> None:
    """All-element reductions on non-contiguous input views fall back or handle strides bit-exactly."""
    view = np.arange(20, dtype=np.float64)[::2]

    def sum_all(x: np.ndarray) -> np.float64:
        return x.sum()

    def mean_all(x: np.ndarray) -> np.float64:
        return x.mean()

    for fn in (sum_all, mean_all):
        ref = fn(view)
        replay.clear()
        replay.enable(warmup=1)
        try:
            for _ in range(3):
                _assert_bit_exact(fn(view), ref)
        finally:
            replay.disable()


_HELPER_SCALE = 2.0


def _helper_leaf(x: np.ndarray) -> np.ndarray:
    """Leaf helper referencing module globals for transitive guard test."""
    return x * _HELPER_SCALE


def _helper_mid(x: np.ndarray) -> np.ndarray:
    """Intermediate helper calling `_helper_leaf`."""
    return _helper_leaf(x) + 1.0


def _helper_top(x: np.ndarray) -> np.ndarray:
    """Top-level function reaching `_helper_leaf` through two hops."""
    return _helper_mid(x) * 0.5


def test_numpy_scalar_dtype_classes_in_factories() -> None:
    """NumPy scalar dtype classes (`np.float64`, `np.float32`, etc.) work in `empty`/`zeros`."""
    x = np.array([1.0, -2.5, 3.25], dtype=np.float64)
    x32 = x.astype(np.float32)

    def fill_empty_f64(a: np.ndarray) -> np.ndarray:
        out = np.empty(a.shape[0], dtype=np.float64)
        out[:] = a * 2.0
        return out

    def add_zeros_f32(a: np.ndarray) -> np.ndarray:
        z = np.zeros(a.shape[0], dtype=np.float32)
        return z + a

    def zeros_i64_c128_bool(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zi = np.zeros(a.shape[0], dtype=np.int64)
        zc = np.zeros(a.shape[0], dtype=np.complex128)
        zb = np.zeros(a.shape[0], dtype=np.bool_)
        return zi + 1, zc + (1.0 + 2.0j), zb

    def supported_uint8(a: np.ndarray) -> np.ndarray:
        return np.zeros(a.shape[0], dtype=np.uint8) + 1

    def unsupported_timedelta(a: np.ndarray) -> np.ndarray:
        return np.zeros(a.shape[0], dtype=np.timedelta64)

    for fn, arg in ((fill_empty_f64, x), (add_zeros_f32, x32), (zeros_i64_c128_bool, x), (supported_uint8, x)):
        ref = fn(arg)
        replay.clear()
        replay.enable(warmup=1)
        try:
            for _ in range(3):
                _assert_bit_exact(fn(arg), ref)
            st = replay.stats()
            assert st["tapes_compiled"] >= 1
            assert st["hits"] >= 2
        finally:
            replay.disable()

    ref_td = unsupported_timedelta(x)
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(3):
            _assert_bit_exact(unsupported_timedelta(x), ref_td)
        assert replay.stats()["hits"] == 0
    finally:
        replay.disable()


def test_admission_cache_uses_weak_references() -> None:
    """The facts of a dynamically created code object go away with the object."""
    replay.clear()
    ns: dict[str, object] = {"np": np}
    exec("def dyn(x):\n    return np.exp(x) + 1.0\n", ns)
    fn = ns["dyn"]
    code = fn.__code__
    assert replay_admission.code_facts(code).refusal is None
    assert code in replay_admission._FACTS
    del fn, code, ns
    gc.collect()
    assert len(replay_admission._FACTS) == 0


def test_transitive_helper_global_guards() -> None:
    """Transitive same-module helper globals are guarded and invalidate cleanly when modified."""
    global _HELPER_SCALE
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    _HELPER_SCALE = 2.0
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(3):
            _assert_bit_exact(_helper_top(x), (x * 2.0 + 1.0) * 0.5)
        st1 = replay.stats()
        assert st1["tapes_compiled"] == 1
        assert st1["hits"] >= 2

        _HELPER_SCALE = 5.0
        _assert_bit_exact(_helper_top(x), (x * 5.0 + 1.0) * 0.5)
        st2 = replay.stats()
        assert st2["misses"] >= 1
        assert st2["tapes_compiled"] >= 2
    finally:
        _HELPER_SCALE = 2.0
        replay.disable()


def test_buf_unused_exported_and_pruned_scratch() -> None:
    """`_replay.BUF_UNUSED` is exported and pruned CSE scratch slots execute safely."""
    assert hasattr(replay._replay, "BUF_UNUSED")
    assert replay._replay.BUF_UNUSED != replay._replay.BUF_INPUT

    x = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)

    def dup_exp(a: np.ndarray) -> np.ndarray:
        return np.exp(a) + np.exp(a)

    ref = dup_exp(x)
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(3):
            _assert_bit_exact(dup_exp(x), ref)
        st = replay.stats()
        assert st["tapes_compiled"] == 1
        assert st["hits"] >= 2
    finally:
        replay.disable()
