"""Cross-code-object and repeated-exec tape cache tests for PEP 523 replay (#538)."""
from __future__ import annotations

import builtins
import cProfile
import gc
import math
import pstats
import sys
import warnings
import weakref
from typing import Any

import numpy as np
import pytest

from hotkernels.lazy import graph
from prototypes.lazy import fuse, get_lazy, replay

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="PEP 523 replay requires CPython 3.12-3.14 GIL build and clang",
)

# Bounded LRU code-cache capacity defined in `_replay_internal.h`.
CODE_CACHE_MAX_ENTRIES = 128
# Number of distinct functions used to exercise LRU cache eviction.
EVICTION_FUNC_COUNT = 140
# Iteration count for reference-count stability checks.
REFCOUNT_ITERS = 1000


def _assert_bit_exact(actual: Any, expected: Any) -> None:
    """Assert two nested Python/NumPy results match in type, shape, dtype, and exact bits.

    Args:
        actual: Value produced under replay.
        expected: Reference value produced by plain NumPy.
    """
    if isinstance(actual, tuple):
        assert isinstance(expected, tuple)
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_bit_exact(a, e)
    elif isinstance(actual, list):
        assert isinstance(expected, list)
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_bit_exact(a, e)
    elif isinstance(actual, dict):
        assert isinstance(expected, dict)
        assert actual.keys() == expected.keys()
        for k in actual:
            _assert_bit_exact(actual[k], expected[k])
    elif isinstance(actual, np.ndarray):
        assert isinstance(expected, np.ndarray)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
    elif isinstance(actual, np.generic):
        assert isinstance(expected, np.generic)
        assert actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
    elif isinstance(actual, float):
        assert isinstance(expected, float)
        assert np.float64(actual).view(np.uint64) == np.float64(expected).view(np.uint64)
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


def test_char_rnn_reuses_tape_across_exec_runs() -> None:
    """Repeated `char_rnn` runs rebind `f_globals` onto one compiled tape without recompiling."""
    from prototypes.lazy.programs import corpus

    for size in ("small", "large"):
        prog = corpus.by_name(["char_rnn"])[0]
        inp = prog.make(size)
        ref = prog.run(np, inp)
        replay.clear()
        replay.enable()
        try:
            got1 = prog.run(np, inp)
            st1 = replay.stats()
            got2 = prog.run(np, inp)
            st2 = replay.stats()
            got3 = prog.run(np, inp)
            st3 = replay.stats()
        finally:
            replay.disable()

        _assert_bit_exact(got1, ref)
        _assert_bit_exact(got2, ref)
        _assert_bit_exact(got3, ref)
        assert st1["tapes_compiled"] == 1
        assert st2["tapes_compiled"] == 1
        assert st3["tapes_compiled"] == 1
        assert st2["globals_rebinds"] >= 1
        assert st3["globals_rebinds"] >= 2
        hits_run2 = st2["hits"] - st1["hits"]
        hits_run3 = st3["hits"] - st2["hits"]
        assert hits_run2 > 0
        assert hits_run3 == hits_run2


def test_repeated_exec_reuses_tape_across_fresh_code_objects() -> None:
    """Fresh `exec(source, scope)` code objects attach the cached tape and hit on call 1."""
    source = (
        "def step(x, w):\n"
        "    y = np.tanh(np.dot(w, x) + BIAS)\n"
        "    return y * SCALE\n"
    )
    rng = np.random.default_rng(11)
    w = rng.standard_normal((8, 8))
    x = rng.standard_normal((8, 1))
    ref = np.tanh(np.dot(w, x) + 0.25) * 1.5

    replay.enable(warmup=2)
    # Warm up on first compiled code object (warmup=2 -> compile on call 2).
    scope0: dict[str, Any] = {"np": np, "BIAS": 0.25, "SCALE": 1.5}
    exec(compile(source, "<rnn_0>", "exec"), scope0)
    f0 = scope0["step"]
    _assert_bit_exact(f0(x, w), ref)
    _assert_bit_exact(f0(x, w), ref)
    st0 = replay.stats()
    assert st0["tapes_compiled"] == 1
    assert st0["code_cache_entries"] == 1

    # Fresh code objects hit on call 1 (even as 1-shot functions!).
    for idx in range(1, 5):
        scope: dict[str, Any] = {"np": np, "BIAS": 0.25, "SCALE": 1.5}
        exec(compile(source, f"<rnn_{idx}>", "exec"), scope)
        got = scope["step"](x, w)
        _assert_bit_exact(got, ref)

    st = replay.stats()
    assert st["tapes_compiled"] == 1
    assert st["code_cache_hits"] == 4
    assert st["hits"] == 4


def test_repeated_exec_reuses_loop_ir_tape() -> None:
    """Loop-IR functions compiled via fresh `exec` reuse the bounded loop tape."""
    source = (
        "def row_energy(a, b):\n"
        "    n = a.shape[0]\n"
        "    out = np.empty(n, dtype=np.float64)\n"
        "    for i in range(n):\n"
        "        out[i] = np.sum(a[i] * b[i] + 1.0)\n"
        "    return out\n"
    )
    rng = np.random.default_rng(17)
    a = rng.standard_normal((24, 16))
    b = rng.standard_normal((24, 16))
    ref = np.sum(a * b + 1.0, axis=1)

    replay.enable(warmup=1)
    s0: dict[str, Any] = {"np": np}
    exec(source, s0)
    _assert_bit_exact(s0["row_energy"](a, b), ref)
    st0 = replay.stats()
    assert st0["tapes_compiled"] == 1

    for _ in range(3):
        s: dict[str, Any] = {"np": np}
        exec(source, s)
        _assert_bit_exact(s["row_energy"](a, b), ref)

    st = replay.stats()
    assert st["tapes_compiled"] == 1
    assert st["code_cache_hits"] == 3
    assert st["hits"] >= 3


def test_scalar_global_guards_distinguish_exact_values_and_bits() -> None:
    """Cached tapes distinguish big ints, signed zeros, NaN payloads, complex, str, bytes, and tuples."""
    source = (
        "def compute(x):\n"
        "    return x + OFFSET, TAG\n"
    )
    x = np.array([1.0, -2.0, 3.5], dtype=np.float64)
    nan1 = float.fromhex("nan")
    nan2 = math.copysign(float("nan"), -1.0)
    values = [
        (1000000, ("a", b"x", 1)),
        (1000001, ("a", b"x", 1)),
        (0.0, ("a", b"x", 1)),
        (-0.0, ("a", b"x", 1)),
        (nan1, ("a", b"y", 1)),
        (nan2, ("a", b"y", 1)),
        (1.0 + 2.0j, ("b", b"z", (1, 2))),
        (1.0 + 3.0j, ("b", b"z", (1, 2))),
    ]

    replay.enable(warmup=1)
    for offset_val, tag_val in values:
        s1: dict[str, Any] = {"np": np, "OFFSET": offset_val, "TAG": tag_val}
        exec(source, s1)
        got1 = s1["compute"](x)
        _assert_bit_exact(got1, (x + offset_val, tag_val))

        # Identical values with equal non-interned objects must reuse the specialization.
        s2: dict[str, Any] = {
            "np": np,
            "OFFSET": offset_val,
            "TAG": tuple(tag_val),
        }
        exec(source, s2)
        tapes_before = replay.stats()["tapes_compiled"]
        got2 = s2["compute"](x)
        _assert_bit_exact(got2, (x + offset_val, tag_val))
        assert replay.stats()["tapes_compiled"] == tapes_before


def test_global_array_guards_and_mutated_readonly_reject() -> None:
    """Global arrays check shape, dtype, strides, and writeability across rebinds."""
    source = (
        "def scale_global(x):\n"
        "    return x * G\n"
    )
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    g1 = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    g_same_shape = np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    g_diff_shape = np.array([1.0, 2.0], dtype=np.float64)
    g_diff_dtype = np.array([1, 2, 3, 4], dtype=np.int64)
    g_rev = g1[::-1]

    replay.enable(warmup=1)
    s1: dict[str, Any] = {"np": np, "G": g1}
    exec(source, s1)
    _assert_bit_exact(s1["scale_global"](x), x * g1)

    for g_alt in (g_same_shape, g_diff_shape, g_diff_dtype, g_rev):
        s_alt: dict[str, Any] = {"np": np, "G": g_alt}
        exec(source, s_alt)
        if g_alt.shape == g1.shape:
            _assert_bit_exact(s_alt["scale_global"](x), x * g_alt)
        else:
            with pytest.raises(ValueError):
                s_alt["scale_global"](x)

    # Mutated global array must fall back cleanly when writeable=False.
    mut_source = (
        "def add_in_place(x):\n"
        "    G[:] += x\n"
        "    return G.sum()\n"
    )
    g_rw = np.ones(4, dtype=np.float64)
    s_rw: dict[str, Any] = {"np": np, "G": g_rw}
    exec(mut_source, s_rw)
    _assert_bit_exact(s_rw["add_in_place"](x), np.float64((np.ones(4) + x).sum()))

    g_ro = np.ones(4, dtype=np.float64)
    g_ro.flags.writeable = False
    s_ro: dict[str, Any] = {"np": np, "G": g_ro}
    exec(mut_source, s_ro)
    with pytest.raises(ValueError):
        s_ro["add_in_place"](x)


def test_absent_global_and_builtins_invalidation() -> None:
    """GG_ABSENT and builtins dictionary mutation invalidate cached tapes."""
    source = (
        "def f(x):\n"
        "    return np.sin(x) + abs(-3.0)\n"
    )
    x = np.array([0.0, 0.5, 1.0], dtype=np.float64)

    replay.enable(warmup=1)
    s_clean: dict[str, Any] = {"np": np}
    exec(source, s_clean)
    _assert_bit_exact(s_clean["f"](x), np.sin(x) + 3.0)

    # Shadowing `abs` in a fresh scope must invalidate GG_ABSENT and not hit.
    s_shadow: dict[str, Any] = {"np": np, "abs": lambda _a: 100.0}
    exec(source, s_shadow)
    _assert_bit_exact(s_shadow["f"](x), np.sin(x) + 100.0)

    # Reverse: traced with `abs` present, then absent in new scope.
    s_clean2: dict[str, Any] = {"np": np}
    exec(source, s_clean2)
    _assert_bit_exact(s_clean2["f"](x), np.sin(x) + 3.0)

    # Mutating builtins must invalidate immediately.
    orig_abs = builtins.abs
    try:
        builtins.abs = lambda _a: 42.0  # type: ignore[assignment]
        _assert_bit_exact(s_clean["f"](x), np.sin(x) + 42.0)
    finally:
        builtins.abs = orig_abs


def test_helper_function_guard_reuse_and_invalidation() -> None:
    """Same-module helpers reuse across identical execs and invalidate on any change."""
    base_src = (
        "def helper(v, scale=2.0, *, bias=1.0):\n"
        "    return v * scale + bias + EXTRA\n"
        "def top(x):\n"
        "    return helper(x) * 0.5\n"
    )
    changed_body_src = (
        "def helper(v, scale=2.0, *, bias=1.0):\n"
        "    return v * scale - bias + EXTRA\n"
        "def top(x):\n"
        "    return helper(x) * 0.5\n"
    )
    changed_def_src = (
        "def helper(v, scale=3.0, *, bias=1.0):\n"
        "    return v * scale + bias + EXTRA\n"
        "def top(x):\n"
        "    return helper(x) * 0.5\n"
    )
    changed_kwdef_src = (
        "def helper(v, scale=2.0, *, bias=5.0):\n"
        "    return v * scale + bias + EXTRA\n"
        "def top(x):\n"
        "    return helper(x) * 0.5\n"
    )
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    replay.enable(warmup=1)
    s0: dict[str, Any] = {"np": np, "EXTRA": 0.25}
    exec(base_src, s0)
    _assert_bit_exact(s0["top"](x), (x * 2.0 + 1.0 + 0.25) * 0.5)
    assert replay.stats()["tapes_compiled"] == 1

    # Identical recreated helper hits cache without recompiling.
    s1: dict[str, Any] = {"np": np, "EXTRA": 0.25}
    exec(base_src, s1)
    _assert_bit_exact(s1["top"](x), (x * 2.0 + 1.0 + 0.25) * 0.5)
    assert replay.stats()["tapes_compiled"] == 1
    assert replay.stats()["code_cache_hits"] == 1

    # Changed EXTRA invalidates cleanly.
    s2: dict[str, Any] = {"np": np, "EXTRA": 2.0}
    exec(base_src, s2)
    _assert_bit_exact(s2["top"](x), (x * 2.0 + 1.0 + 2.0) * 0.5)

    # Changed body, defaults, kwdefaults, and helper.__dict__ each invalidate cleanly.
    for alt_src, expected in (
        (changed_body_src, (x * 2.0 - 1.0 + 0.25) * 0.5),
        (changed_def_src, (x * 3.0 + 1.0 + 0.25) * 0.5),
        (changed_kwdef_src, (x * 2.0 + 5.0 + 0.25) * 0.5),
    ):
        sa: dict[str, Any] = {"np": np, "EXTRA": 0.25}
        exec(alt_src, sa)
        _assert_bit_exact(sa["top"](x), expected)

    s_attr: dict[str, Any] = {"np": np, "EXTRA": 0.25}
    exec(base_src, s_attr)
    s_attr["helper"].tag = 99
    _assert_bit_exact(s_attr["top"](x), (x * 2.0 + 1.0 + 0.25) * 0.5)


def test_code_key_distinguishes_constants_and_closures() -> None:
    """CodeKey distinguishes 1 / 1.0 / True, +0.0 / -0.0, frozensets, and never shares closures."""
    x = np.array([2.0, 4.0], dtype=np.float64)
    replay.enable(warmup=1)

    for src, expected in (
        ("def k(x):\n    return x + 1\n", x + 1),
        ("def k(x):\n    return x + 1.0\n", x + 1.0),
        ("def k(x):\n    return x + True\n", x + True),
        ("def k(x):\n    return x + 0.0\n", x + 0.0),
        ("def k(x):\n    return x + (-0.0)\n", x + (-0.0)),
    ):
        s: dict[str, Any] = {"np": np}
        exec(src, s)
        _assert_bit_exact(s["k"](x), expected)
    assert replay.stats()["code_cache_hits"] == 0

    # Closures are never cached or shared across distinct freevar cells.
    def make_adder(bias: float):
        """Return a closure adding `bias` to `x`."""
        def add(v: np.ndarray) -> np.ndarray:
            return v + bias
        return add

    f_a = make_adder(1.0)
    f_b = make_adder(5.0)
    _assert_bit_exact(f_a(x), x + 1.0)
    _assert_bit_exact(f_b(x), x + 5.0)
    assert replay.stats()["code_cache_hits"] == 0

    # Frozenset constants work canonically in CodeKey.
    fs_src = (
        "def fs(x):\n"
        "    if frozenset((1, 2)) == frozenset((2, 1)):\n"
        "        return x * 2.0\n"
        "    return x\n"
    )
    s_fs1: dict[str, Any] = {"np": np}
    s_fs2: dict[str, Any] = {"np": np}
    exec(fs_src, s_fs1)
    exec(fs_src, s_fs2)
    _assert_bit_exact(s_fs1["fs"](x), x * 2.0)
    _assert_bit_exact(s_fs2["fs"](x), x * 2.0)
    assert replay.stats()["code_cache_hits"] >= 1


def test_non_weakrefable_global_skips_code_cache_safely() -> None:
    """Functions referencing non-weakrefable custom globals still work locally without entering cache."""
    source = (
        "def f(x):\n"
        "    if CFG:\n"
        "        return x * 2.0\n"
        "    return x * 3.0\n"
    )
    x = np.array([1.0, 2.0], dtype=np.float64)
    replay.enable(warmup=1)

    s1: dict[str, Any] = {"np": np, "CFG": {"flag": True}}
    exec(source, s1)
    _assert_bit_exact(s1["f"](x), x * 2.0)
    assert replay.stats()["code_cache_entries"] == 0

    s2: dict[str, Any] = {"np": np, "CFG": {}}
    exec(source, s2)
    _assert_bit_exact(s2["f"](x), x * 3.0)


def test_alternating_live_scopes_and_lifecycle() -> None:
    """Alternating two scopes stays exact; disable preserves cache while clear wipes it."""
    source = (
        "def f(x):\n"
        "    return x + G\n"
    )
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    g1 = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    g2 = np.array([100.0, 200.0, 300.0], dtype=np.float64)
    s1: dict[str, Any] = {"np": np, "G": g1}
    s2: dict[str, Any] = {"np": np, "G": g2}
    exec(source, s1)
    exec(source, s2)

    replay.enable(warmup=1)
    for _ in range(4):
        _assert_bit_exact(s1["f"](x), x + g1)
        _assert_bit_exact(s2["f"](x), x + g2)

    # disable() stops interception but keeps cached tapes for the next enable().
    replay.disable()
    assert not replay.is_enabled()
    hits_before_disabled = replay.stats()["hits"]
    _assert_bit_exact(s1["f"](x), x + g1)
    assert replay.stats()["hits"] == hits_before_disabled
    assert replay.stats()["code_cache_entries"] == 1

    replay.enable(warmup=1)
    s3: dict[str, Any] = {"np": np, "G": g1}
    exec(source, s3)
    _assert_bit_exact(s3["f"](x), x + g1)
    assert replay.stats()["hits"] > hits_before_disabled

    # clear() wipes the code-content cache and bumps generation.
    replay.clear()
    st_cleared = replay.stats()
    assert st_cleared["code_cache_entries"] == 0
    assert st_cleared["tapes_compiled"] == 0


def test_weakref_collection_refcounts_and_lru_eviction() -> None:
    """Cached tapes drop zero-ref objects before clear(), stay refcount-stable, and bound LRU."""
    class _Token:
        """Weakrefable sentinel held in a temporary exec scope."""

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    lazy_np = get_lazy()
    token = _Token()

    src = (
        "def helper(v):\n"
        "    return v * 2.0\n"
        "def run_lazy(lib, v):\n"
        "    if TOK is not None:\n"
        "        return lib.exp(helper(v) + ARR)\n"
        "    return v\n"
    )
    scope: dict[str, Any] = {"ARR": np.array([0.5, 0.5, 0.5]), "TOK": token}
    exec(src, scope)
    fn = scope["run_lazy"]
    wr_fn = weakref.ref(fn)
    wr_helper = weakref.ref(scope["helper"])
    wr_code = weakref.ref(fn.__code__)
    wr_tok = weakref.ref(token)
    wr_lazy = weakref.ref(lazy_np)

    fuse.enable(install=False)
    replay.enable(warmup=1)
    try:
        # The recording call returns what the plain call returns, which is lazy here.
        _assert_bit_exact(np.asarray(fn(lazy_np, x)), np.exp(x * 2.0 + 0.5))
        assert replay.stats()["code_cache_entries"] == 1
    finally:
        fuse.disable()
    # The lazy layer remembers the lines that made pending arrays, with their code, whether or not replay runs.
    graph._origins.clear()

    # Drop all user references BEFORE calling replay.clear().
    del fn, scope, token, lazy_np
    gc.collect()
    assert wr_fn() is None
    assert wr_helper() is None
    assert wr_code() is None
    assert wr_tok() is None
    assert wr_lazy() is None

    # Refcount stability across repeated exec + replay iterations.
    loop_src = "def step(v):\n    return np.exp(v) + 1.0\n"
    replay.clear()
    s_warm: dict[str, Any] = {"np": np}
    exec(loop_src, s_warm)
    _assert_bit_exact(s_warm["step"](x), np.exp(x) + 1.0)
    gc.collect()
    rc_x = sys.getrefcount(x)
    for _ in range(REFCOUNT_ITERS):
        s_it: dict[str, Any] = {"np": np}
        exec(loop_src, s_it)
        _ = s_it["step"](x)
    gc.collect()
    assert sys.getrefcount(x) == rc_x

    # Bounded LRU eviction at CODE_CACHE_MAX_ENTRIES.
    replay.clear()
    for idx in range(EVICTION_FUNC_COUNT):
        s_ev: dict[str, Any] = {"np": np}
        exec(f"def fn_{idx}(v):\n    return v + {float(idx)}\n", s_ev)
        _assert_bit_exact(s_ev[f"fn_{idx}"](x), x + float(idx))
    assert replay.stats()["code_cache_entries"] <= CODE_CACHE_MAX_ENTRIES


def test_cached_tape_fp_fallback_and_instrumentation_coexistence() -> None:
    """Cache-hit tapes preserve transactional FP fallback and monitoring/trace coexistence."""
    src = (
        "def div_op(a, b):\n"
        "    return np.true_divide(a, b)\n"
    )
    a = np.array([1.0, 2.0], dtype=np.float64)
    b_ok = np.array([2.0, 4.0], dtype=np.float64)
    b_zero = np.array([2.0, 0.0], dtype=np.float64)

    replay.enable(warmup=1)
    s0: dict[str, Any] = {"np": np}
    exec(src, s0)
    _assert_bit_exact(s0["div_op"](a, b_ok), a / b_ok)

    # Fresh code object hits cache, then falls back cleanly under divide="raise" / "warn".
    s1: dict[str, Any] = {"np": np}
    exec(src, s1)
    f1 = s1["div_op"]
    with np.errstate(divide="raise"):
        with pytest.raises(FloatingPointError):
            f1(a, b_zero)
    with np.errstate(divide="warn"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = f1(a, b_zero)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    with np.errstate(divide="ignore"):
        _assert_bit_exact(got, a / b_zero)

    # sys.settrace observes cached code object and replay resumes after detach.
    traced_names: list[str] = []

    def _trace_fn(frame, event, _arg):
        """Record Python function call events while tracing is active."""
        if event == "call":
            traced_names.append(frame.f_code.co_name)
        return None

    s2: dict[str, Any] = {"np": np}
    exec(src, s2)
    f2 = s2["div_op"]
    sys.settrace(_trace_fn)
    try:
        _assert_bit_exact(f2(a, b_ok), a / b_ok)
    finally:
        sys.settrace(None)
    assert "div_op" in traced_names

    hits_before = replay.stats()["hits"]
    _assert_bit_exact(f2(a, b_ok), a / b_ok)
    assert replay.stats()["hits"] > hits_before

    # cProfile sees cached code object cleanly.
    s3: dict[str, Any] = {"np": np}
    exec(src, s3)
    prof = cProfile.Profile()
    prof.enable()
    _assert_bit_exact(s3["div_op"](a, b_ok), a / b_ok)
    prof.disable()
    stats = pstats.Stats(prof).stats
    assert any(name == "div_op" for _, _, name in stats)

    # sys.monitoring observes PY_START on cached code object and resumes after detach.
    mon_calls: list[str] = []
    tool_id = 4
    sys.monitoring.use_tool_id(tool_id, "test_replay_cache")
    try:
        def _on_start(code_obj, _offset):
            """Record monitored PY_START events."""
            mon_calls.append(code_obj.co_name)

        sys.monitoring.register_callback(tool_id, sys.monitoring.events.PY_START, _on_start)
        sys.monitoring.set_events(tool_id, sys.monitoring.events.PY_START)
        s4: dict[str, Any] = {"np": np}
        exec(src, s4)
        _assert_bit_exact(s4["div_op"](a, b_ok), a / b_ok)
        assert "div_op" in mon_calls
    finally:
        sys.monitoring.set_events(tool_id, 0)
        sys.monitoring.free_tool_id(tool_id)

    hits_after_mon = replay.stats()["hits"]
    _assert_bit_exact(s4["div_op"](a, b_ok), a / b_ok)
    assert replay.stats()["hits"] > hits_after_mon
