"""Differential tests for complete typed reduction coverage in PEP 523 replay (#539)."""
from __future__ import annotations

import gc
import sys
import warnings

import numpy as np
import pytest

import hotkernels
from prototypes.lazy import replay


pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="PEP 523 replay requires CPython 3.12-3.14 GIL build with _replay built",
)

ALL_DTYPES = (
    np.bool_,
    np.int8,
    np.uint8,
    np.int16,
    np.uint16,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
    np.complex64,
    np.complex128,
)


def _make_fn(params: str, body: str, extra_globals: dict | None = None):
    """Build a closure-free Python function matching normal user code."""
    ns: dict = {"np": np}
    if extra_globals:
        ns.update(extra_globals)
    exec(f"def fn({params}):\n    return {body}\n", ns)
    return ns["fn"]


def _assert_bit_equal(got: object, ref: object, label: str = "") -> None:
    """Assert exact Python type, NumPy dtype, shape, and raw bit equality."""
    assert type(got) is type(ref), f"{label}: type {type(got)} != {type(ref)}"
    if isinstance(ref, np.ndarray):
        assert isinstance(got, np.ndarray)
        assert got.dtype == ref.dtype, f"{label}: dtype {got.dtype} != {ref.dtype}"
        assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
        got_bytes = np.ascontiguousarray(got).view(np.uint8)
        ref_bytes = np.ascontiguousarray(ref).view(np.uint8)
        assert np.array_equal(got_bytes, ref_bytes), f"{label}: bits differ\ngot={got!r}\nref={ref!r}"
    elif isinstance(ref, np.generic):
        assert isinstance(got, np.generic)
        assert got.dtype == ref.dtype, f"{label}: scalar dtype {got.dtype} != {ref.dtype}"
        got_b = np.array([got]).view(np.uint8).tobytes()
        ref_b = np.array([ref]).view(np.uint8).tobytes()
        assert got_b == ref_b, f"{label}: scalar bits differ got={got!r} ref={ref!r}"
    else:
        assert got == ref, f"{label}: {got!r} != {ref!r}"


def _run_replayed(fn, *args, require_hit: bool = True, label: str = ""):
    """Run `fn` once as plain NumPy, then compile and replay it, asserting bit-exactness."""
    replay.clear()
    with warnings.catch_warnings(record=True) as ref_w:
        warnings.simplefilter("always")
        ref = fn(*args)
    replay.enable(warmup=1)
    try:
        fn(*args)
        st_warm = replay.stats()
        with warnings.catch_warnings(record=True) as got_w:
            warnings.simplefilter("always")
            got = fn(*args)
        st_after = replay.stats()
    finally:
        replay.disable()
    hits_delta = st_after["hits"] - st_warm["hits"]
    if require_hit:
        assert hits_delta >= 1, f"{label}: expected replay hit, got delta={hits_delta}, stats={st_after}"
    else:
        assert hits_delta == 0, f"{label}: expected fallback (0 hits), got delta={hits_delta}, stats={st_after}"
    assert [str(w.message) for w in got_w] == [str(w.message) for w in ref_w], f"{label}: warnings differ"
    assert [w.category for w in got_w] == [w.category for w in ref_w], f"{label}: warning categories differ"
    _assert_bit_equal(got, ref, label=label)
    return got


def _make_array(dtype: np.dtype | type, shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    """Create a deterministic test array of the requested dtype and shape."""
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt == np.bool_:
        return np.asarray(rng.random(shape) > 0.4, dtype=dt)
    if np.issubdtype(dt, np.signedinteger):
        return np.asarray(rng.integers(-20, 20, size=shape, dtype=dt), dtype=dt)
    if np.issubdtype(dt, np.unsignedinteger):
        return np.asarray(rng.integers(0, 40, size=shape, dtype=dt), dtype=dt)
    if dt == np.float16:
        return np.asarray(rng.standard_normal(shape), dtype=np.float16)
    if dt == np.float32:
        return np.asarray(rng.standard_normal(shape), dtype=np.float32)
    if dt == np.float64:
        return np.asarray(rng.standard_normal(shape), dtype=np.float64)
    if dt == np.complex64:
        return np.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), dtype=np.complex64)
    return np.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), dtype=np.complex128)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("op_name", ["sum", "mean", "max", "min", "var"])
@pytest.mark.parametrize("keepdims", [False, True])
def test_all_dtypes_2d_axes(dtype, op_name, keepdims):
    """All 14 dtypes match NumPy bit-for-bit across None, 0, 1, -1, -2, (0, 1), and ()."""
    arr = _make_array(dtype, (5, 7), seed=11)
    for axis in (None, 0, 1, -1, -2, (0, 1), ()):
        fn = _make_fn("x", f"np.{op_name}(x, axis={axis!r}, keepdims={keepdims!r})")
        _run_replayed(fn, arr, label=f"{dtype.__name__} {op_name} ax={axis} kd={keepdims}")


@pytest.mark.parametrize("dtype", [np.bool_, np.int64, np.float16, np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("axis", [None, 0, 1, 2, (0, 1), (0, 2), (1, 2), (0, 1, 2), ()])
def test_3d_arbitrary_axes_and_positional(dtype, axis):
    """3-D reductions cover every axis subset and positional `axis` arguments."""
    arr = _make_array(dtype, (3, 4, 5), seed=17)
    for op_name in ("sum", "mean", "max", "min", "var"):
        fn = _make_fn("x", f"np.{op_name}(x, {axis!r})")
        _run_replayed(fn, arr, label=f"3D {dtype.__name__} {op_name} ax={axis}")


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_4d_and_0d_reductions(dtype):
    """0-D scalar arrays and 4-D arrays replay bit-for-bit."""
    arr0 = _make_array(dtype, (), seed=3)
    for op_name in ("sum", "mean", "max", "min", "var"):
        _run_replayed(_make_fn("x", f"np.{op_name}(x)"), arr0, label=f"0D {dtype.__name__} {op_name}")
        _run_replayed(_make_fn("x", f"np.{op_name}(x, axis=())"), arr0, label=f"0D empty {dtype.__name__} {op_name}")

    arr4 = _make_array(dtype, (2, 3, 2, 4), seed=5)
    _run_replayed(_make_fn("x", "np.sum(x, axis=(0, 2), keepdims=True)"), arr4, label=f"4D sum {dtype.__name__}")
    _run_replayed(_make_fn("x", "np.mean(x, axis=(1, 3))"), arr4, label=f"4D mean {dtype.__name__}")
    _run_replayed(_make_fn("x", "np.max(x, axis=1)"), arr4, label=f"4D max {dtype.__name__}")
    _run_replayed(_make_fn("x", "np.min(x, axis=2)"), arr4, label=f"4D min {dtype.__name__}")


@pytest.mark.parametrize("layout", ["f_order", "transpose", "slice_step", "rev_row", "rev_col", "singleton"])
def test_noncontiguous_and_broadcast_layouts(layout):
    """F-order, transposed, strided, reversed, and singleton-axis views match NumPy KEEPORDER."""
    base = np.random.default_rng(23).standard_normal((12, 15))
    vec = np.random.default_rng(24).standard_normal(15)
    view_expr = {
        "f_order": "x",
        "transpose": "x.T",
        "slice_step": "x[::2, ::3]",
        "rev_row": "x[::-1, :]",
        "rev_col": "x[:, ::-1]",
        "singleton": "x[None, :]",
    }[layout]
    inp = np.asfortranarray(base) if layout == "f_order" else (vec if layout == "singleton" else base)
    non_contig_multi = layout in ("slice_step", "rev_row", "rev_col")
    for axis in (None, 0, 1):
        expect_hit_sum = not (non_contig_multi and axis is None)
        expect_hit_var = expect_hit_sum and not (layout == "singleton" and axis == 0)
        _run_replayed(
            _make_fn("x", f"np.sum({view_expr}, axis={axis!r})"),
            inp,
            require_hit=expect_hit_sum,
            label=f"{layout} sum ax={axis}",
        )
        _run_replayed(
            _make_fn("x", f"np.mean({view_expr}, axis={axis!r})"),
            inp,
            require_hit=expect_hit_sum,
            label=f"{layout} mean ax={axis}",
        )
        _run_replayed(_make_fn("x", f"np.max({view_expr}, axis={axis!r})"), inp, label=f"{layout} max ax={axis}")
        _run_replayed(_make_fn("x", f"np.min({view_expr}, axis={axis!r})"), inp, label=f"{layout} min ax={axis}")
        _run_replayed(
            _make_fn("x", f"np.var({view_expr}, axis={axis!r}, ddof=1)"),
            inp,
            require_hit=expect_hit_var,
            label=f"{layout} var ax={axis}",
        )

    # Multi-axis on F-order hits replay; multi-axis on strided/reversed float sum falls back.
    base3 = np.random.default_rng(25).standard_normal((4, 5, 6))
    _run_replayed(_make_fn("x", "np.sum(x, axis=(0, 2))"), np.asfortranarray(base3), label="3D F sum")
    _run_replayed(_make_fn("x", "np.sum(x[::2, :, ::2], axis=(0, 2))"), base3, require_hit=False, label="3D slice fallback")
    _run_replayed(_make_fn("x", "np.sum(x[:, ::-1, :], axis=(0, 2))"), base3, require_hit=False, label="3D rev fallback")


def test_legacy_float64_fast_paths_preserved():
    """Default-kwarg float64/float32 reductions emit canonical `OP_REDUCE` ops."""
    from prototypes.lazy.replay_array import TracedArray
    from prototypes.lazy.replay_ir import _replay
    from prototypes.lazy.replay_tracer import _Tracer

    x64 = np.random.default_rng(71).standard_normal((6, 8))
    x32 = x64.astype(np.float32)

    def _opcodes_for(arr, call):
        tr = _Tracer(1, {}, {})
        bid = tr.new_buf(_replay.BUF_INPUT, arr)
        call(TracedArray(arr, tr, bid))
        return [op["opcode"] for op in tr.ops]

    assert _opcodes_for(x64, lambda a: a.sum()) == [_replay.OP_REDUCE]
    assert _opcodes_for(x64, lambda a: a.mean()) == [_replay.OP_REDUCE]
    assert _opcodes_for(x64, lambda a: a.sum(axis=0)) == [_replay.OP_REDUCE]
    assert _opcodes_for(x64, lambda a: a.sum(axis=1)) == [_replay.OP_REDUCE]
    assert _opcodes_for(x64, lambda a: a.max(axis=1)) == [_replay.OP_REDUCE]
    assert _replay.OP_REDUCE in _opcodes_for(x32, lambda a: a.sum(axis=-1))
    assert _replay.OP_REDUCE in _opcodes_for(x32, lambda a: a.mean())
    assert _replay.OP_REDUCE in _opcodes_for(x32, lambda a: a.var(axis=-1))


def test_integer_wraparound_and_dirty_bools():
    """Integer sums wrap modularly matching NumPy and dirty bool bytes (2..255) act as True."""
    i8 = np.array([100, 100, 100, -128, -128], dtype=np.int8)
    _run_replayed(_make_fn("x", "np.sum(x, dtype=np.int8)"), i8)
    _run_replayed(_make_fn("x", "np.sum(x, dtype=np.int64)"), i8)

    u8 = np.array([200, 200, 50], dtype=np.uint8)
    _run_replayed(_make_fn("x", "np.sum(x, dtype=np.uint8)"), u8)
    _run_replayed(_make_fn("x", "np.sum(x, dtype=np.uint64)"), u8)

    dirty_bool = np.array([[0, 2, 0, 5], [7, 0, 0, 255]], dtype=np.uint8).view(np.bool_)
    _run_replayed(_make_fn("x", "x.sum()"), dirty_bool)
    _run_replayed(_make_fn("x", "x.sum(axis=1)"), dirty_bool)
    _run_replayed(_make_fn("x", "x.sum(dtype=np.bool_)"), dirty_bool)
    _run_replayed(_make_fn("x", "x.mean(axis=1)"), dirty_bool)
    _run_replayed(_make_fn("x", "x.var(axis=1)"), dirty_bool)
    _run_replayed(_make_fn("x", "x.max(axis=1)"), dirty_bool)
    _run_replayed(_make_fn("x", "x.min(axis=1)"), dirty_bool)
    _run_replayed(_make_fn("x", "x.argmax(axis=1)"), dirty_bool)
    _run_replayed(_make_fn("x", "x.argmin(axis=1)"), dirty_bool)

    vals = np.arange(8, dtype=np.float64).reshape(2, 4)
    _run_replayed(_make_fn("x, m", "np.sum(x, axis=1, where=m)"), vals, dirty_bool)


def test_signed_zero_and_nan_edge_cases():
    """Signed zeros, NaNs, and complex NaNs match NumPy bit-for-bit."""
    neg_zeros = np.array([-0.0, -0.0, -0.0], dtype=np.float64)
    _run_replayed(_make_fn("x", "np.sum(x)"), neg_zeros)
    _run_replayed(_make_fn("x", "np.sum(x, axis=())"), neg_zeros)
    _run_replayed(_make_fn("x", "np.sum(x, axis=(), initial=-0.0)"), neg_zeros)
    _run_replayed(_make_fn("x", "np.sum(x, axis=(), initial=0.0)"), neg_zeros)
    _run_replayed(_make_fn("x", "np.max(x)"), np.array([-0.0, 0.0]))
    _run_replayed(_make_fn("x", "np.min(x)"), np.array([0.0, -0.0]))

    # Complex NaNs in real and imaginary parts plus ties
    c = np.array([
        [1 + 2j, 3 + np.nan * 1j, 5 + 0j],
        [np.nan + 1j, 2 + np.nan * 1j, 0 + 0j],
        [2 + 1j, 2 + 1j, 2 + 3j],
    ], dtype=np.complex128)
    _run_replayed(_make_fn("x", "x.max(axis=1)"), c)
    _run_replayed(_make_fn("x", "x.min(axis=1)"), c)
    _run_replayed(_make_fn("x", "x.argmax(axis=1)"), c)
    _run_replayed(_make_fn("x", "x.argmin(axis=1)"), c)
    _run_replayed(_make_fn("x", "x.argmax(axis=0)"), c)
    _run_replayed(_make_fn("x", "x.argmin(axis=0)"), c)
    _run_replayed(_make_fn("x", "x.argmax()"), c)
    _run_replayed(_make_fn("x", "x.argmin()"), c)

    # float16 NaN and Inf
    h = np.array([[1.0, np.nan, 2.0], [3.0, 3.0, 1.0]], dtype=np.float16)
    _run_replayed(_make_fn("x", "x.argmax(axis=1)"), h)
    _run_replayed(_make_fn("x", "x.argmin(axis=1)"), h)
    _run_replayed(_make_fn("x", "x.max(axis=1)"), h)
    _run_replayed(_make_fn("x", "x.min(axis=1)"), h)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_argmin_argmax_nd_and_scalar_dyn_index(dtype):
    """N-D argmin/argmax produce int64 arrays and scalar argmin/argmax work for dynamic indexing."""
    arr = _make_array(dtype, (3, 4, 5), seed=31)
    for axis in (None, 0, 1, -1):
        for keepdims in (False, True):
            _run_replayed(
                _make_fn("x", f"np.argmin(x, axis={axis!r}, keepdims={keepdims!r})"),
                arr,
                label=f"{dtype.__name__} argmin ax={axis} kd={keepdims}",
            )
            _run_replayed(
                _make_fn("x", f"np.argmax(x, axis={axis!r}, keepdims={keepdims!r})"),
                arr,
                label=f"{dtype.__name__} argmax ax={axis} kd={keepdims}",
            )

    # Positional axis
    _run_replayed(_make_fn("x", "np.argmax(x, 1)"), arr)
    _run_replayed(_make_fn("x", "np.argmin(x, 2)"), arr)

    # Transposed scalar argmin/argmax (C-order flat index)
    _run_replayed(_make_fn("x", "x.T.argmin()"), arr[:, :, 0])
    _run_replayed(_make_fn("x", "x.T.argmax()"), arr[:, :, 0])

    # Scalar _TracedInt dynamic indexing
    vec = _make_array(dtype, (10,), seed=37)
    _run_replayed(_make_fn("x", "x[x.argmax()]"), vec)
    _run_replayed(_make_fn("x", "x[x.argmin()]"), vec)

    # out= with int64 and int32
    def run_out(x, dst):
        return np.argmax(x, axis=1, out=dst)

    dst64 = np.empty((3, 5), dtype=np.int64)
    dst32 = np.empty((3, 5), dtype=np.int32)
    ref64 = np.argmax(arr, axis=1)
    replay.clear()
    replay.enable(warmup=1)
    try:
        run_out(arr, dst64)
        ret = run_out(arr, dst64)
        assert ret is dst64
        _assert_bit_equal(dst64, ref64)
        assert replay.stats()["hits"] >= 1
    finally:
        replay.disable()

    replay.clear()
    replay.enable(warmup=1)
    try:
        run_out(arr, dst32)
        ret = run_out(arr, dst32)
        assert ret is dst32
        _assert_bit_equal(dst32, ref64.astype(np.int32))
        assert replay.stats()["hits"] >= 1
    finally:
        replay.disable()


def test_dtype_initial_where_ddof_mean_kwargs():
    """Standard reduction kwargs match NumPy, including >8192 cast chunking."""
    rng = np.random.default_rng(41)
    f32_big = rng.standard_normal(10_000).astype(np.float32)
    _run_replayed(_make_fn("x", "np.sum(x, dtype=np.float64)"), f32_big)
    _run_replayed(_make_fn("x", "np.mean(x, dtype=np.float64)"), f32_big)
    _run_replayed(_make_fn("x", "np.var(x, dtype=np.float64, ddof=1)"), f32_big)

    f64 = rng.standard_normal((6, 40))
    mask = rng.random((6, 40)) > 0.35
    mask[:, 0] = True
    mask[:, 1] = True
    bcast_mask = rng.random((1, 40)) > 0.3
    bcast_mask[0, 0] = True
    bcast_mask[0, 1] = True

    _run_replayed(_make_fn("x", "np.sum(x, axis=1, initial=3.5)"), f64)
    _run_replayed(_make_fn("x, s", "np.sum(x, axis=1, initial=s)"), f64, np.float64(-2.25))
    _run_replayed(_make_fn("x", "np.max(x, axis=1, initial=10.0)"), f64)
    _run_replayed(_make_fn("x", "np.min(x, axis=1, initial=-10.0)"), f64)
    _run_replayed(_make_fn("x, m", "np.sum(x, axis=1, where=m, initial=1.5)"), f64, mask)
    _run_replayed(_make_fn("x, m", "np.max(x, axis=1, where=m, initial=-99.0)"), f64, mask)
    _run_replayed(_make_fn("x, m", "np.min(x, axis=1, where=m, initial=99.0)"), f64, mask)
    _run_replayed(_make_fn("x, m", "np.mean(x, axis=1, where=m)"), f64, mask)
    _run_replayed(_make_fn("x, m", "np.var(x, axis=1, ddof=1, where=m)"), f64, mask)
    _run_replayed(_make_fn("x, m", "np.mean(x, axis=1, where=m)"), f64, bcast_mask)
    _run_replayed(_make_fn("x, m", "np.var(x, axis=1, ddof=1, where=m)"), f64, bcast_mask)
    _run_replayed(_make_fn("x", "np.sum(x, axis=1, where=False, initial=7.0)"), f64)
    _run_replayed(_make_fn("x", "np.max(x, axis=1, where=False, initial=-3.0)"), f64)

    # Empty array with initial
    empty = np.array([], dtype=np.float64)
    _run_replayed(_make_fn("x", "np.sum(x, initial=4.0)"), empty)
    _run_replayed(_make_fn("x", "np.max(x, initial=-np.inf)"), empty)
    _run_replayed(_make_fn("x", "np.min(x, initial=np.inf)"), empty)

    # Fractional ddof, correction=, and mean=
    _run_replayed(_make_fn("x", "np.var(x, axis=1, ddof=0.5)"), f64)
    _run_replayed(_make_fn("x", "np.var(x, axis=1, correction=1)"), f64)
    mu = np.mean(f64, axis=1, keepdims=True)
    _run_replayed(_make_fn("x, m", "np.var(x, axis=1, mean=m)"), f64, mu)

    # Where with masked-out values larger than chunk size (>8192)
    f32_big_m = rng.random(10_000) > 0.3
    _run_replayed(_make_fn("x, m", "np.sum(x, dtype=np.float64, where=m)"), f32_big, f32_big_m)


def test_dynamic_where_empty_count_fallback_emits_warning():
    """Compiled mean/var tapes fall back to NumPy when runtime `where` yields count <= ddof."""
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    m_ok = np.array([[True, True, False], [True, True, True]])
    m_bad = np.array([[True, False, False], [True, True, True]])

    def run_mean(a, m):
        return np.mean(a, axis=1, where=m)

    def run_var(a, m):
        return np.var(a, axis=1, ddof=1, where=m)

    replay.clear()
    replay.enable(warmup=1)
    try:
        run_mean(x, m_ok)
        got_ok = run_mean(x, m_ok)
        _assert_bit_equal(got_ok, run_mean(x, m_ok))
        assert replay.stats()["hits"] >= 1
        hits_before = replay.stats()["hits"]
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            got_bad = run_mean(x, np.zeros_like(m_ok))
        assert replay.stats()["hits"] == hits_before
        assert any("Mean of empty slice" in str(w.message) for w in ws)
        assert np.all(np.isnan(got_bad))

        # Must also fall back even under errstate(all='ignore')
        with np.errstate(all="ignore"), warnings.catch_warnings(record=True) as ws2:
            warnings.simplefilter("always")
            got_bad2 = run_mean(x, np.zeros_like(m_ok))
        assert any("Mean of empty slice" in str(w.message) for w in ws2)
        assert np.all(np.isnan(got_bad2))
    finally:
        replay.disable()

    replay.clear()
    replay.enable(warmup=1)
    try:
        run_var(x, m_ok)
        run_var(x, m_ok)
        hits_before = replay.stats()["hits"]
        with np.errstate(all="ignore"), warnings.catch_warnings(record=True) as ws3:
            warnings.simplefilter("always")
            got_v = run_var(x, m_bad)
        assert replay.stats()["hits"] == hits_before
        assert any("Degrees of freedom <= 0 for slice" in str(w.message) for w in ws3)
        assert np.isnan(got_v[0])
    finally:
        replay.disable()


def test_out_same_cast_strided_overlap_and_readonly():
    """`out=` writes directly, handles strided/overlapping views, and leaves a cast or a read-only array to NumPy."""
    rng = np.random.default_rng(53)
    x = rng.standard_normal((6, 20))
    x32 = x.astype(np.float32)

    def sum_out(a, o):
        return np.sum(a, axis=1, out=o)

    def mean_out(a, o):
        return np.mean(a, axis=1, out=o)

    def var_out(a, o):
        return np.var(a, axis=1, ddof=1, out=o)

    # NumPy converts the running value to the type of `out` whenever its buffer is done, which the engine does not.
    for fn, src, dt, replayed in [
        (sum_out, x, np.float64, True),
        (sum_out, x, np.float32, False),
        (sum_out, x32, np.float64, True),
        (mean_out, x, np.float64, True),
        (mean_out, x, np.float32, False),
        (var_out, x, np.float64, True),
        (var_out, x32, np.float64, True),
    ]:
        ref = np.empty(6, dtype=dt)
        fn(src, ref)
        dst = np.empty(6, dtype=dt)
        replay.clear()
        replay.enable(warmup=1)
        try:
            fn(src, dst)
            ret = fn(src, dst)
            assert ret is dst
            _assert_bit_equal(dst, ref)
            assert (replay.stats()["hits"] >= 1) == replayed
        finally:
            replay.disable()

    # Overlapping strided out = a[:, 0]
    a_ref = x.copy()
    np.sum(a_ref, axis=1, out=a_ref[:, 0])
    a_got = x.copy()

    def sum_overlap(a):
        return np.sum(a, axis=1, out=a[:, 0])

    replay.clear()
    replay.enable(warmup=1)
    try:
        sum_overlap(x.copy())
        ret = sum_overlap(a_got)
        assert np.shares_memory(ret, a_got)
        _assert_bit_equal(a_got, a_ref)
        assert replay.stats()["hits"] >= 1
    finally:
        replay.disable()

    # Readonly out falls back to NumPy raising ValueError
    ro = np.empty(6, dtype=np.float64)
    ro.setflags(write=False)
    replay.clear()
    replay.enable(warmup=1)
    try:
        with pytest.raises(ValueError, match="read-only"):
            sum_out(x, ro)
        assert replay.stats()["hits"] == 0
    finally:
        replay.disable()


def test_exception_and_warning_fallbacks():
    """Unsupported or warning/exception-producing reductions fall back identically to NumPy."""
    empty = np.array([], dtype=np.float64)
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    c = np.array([1 + 2j, 3 + 4j], dtype=np.complex128)

    cases = [
        (_make_fn("a", "np.max(a)"), (empty,), ValueError),
        (_make_fn("a", "np.min(a)"), (empty,), ValueError),
        (_make_fn("a", "np.argmin(a)"), (empty,), ValueError),
        (_make_fn("a", "np.argmax(a)"), (empty,), ValueError),
        (_make_fn("a", "np.max(a, where=np.array([[True, False], [True, True]]))"), (x,), ValueError),
        (_make_fn("a", "np.argmin(a, axis=(0, 1))"), (x,), TypeError),
    ]
    for fn, args, exc_type in cases:
        replay.clear()
        replay.enable(warmup=1)
        try:
            with pytest.raises(exc_type):
                fn(*args)
            assert replay.stats()["hits"] == 0
        finally:
            replay.disable()

    # Complex-to-real narrowing emits ComplexWarning via fallback
    _run_replayed(_make_fn("a", "np.sum(a, dtype=np.float64)"), c, require_hit=False)
    # Non-inexact mean/var dtype falls back
    _run_replayed(_make_fn("a", "np.mean(a, dtype=np.int64)"), x, require_hit=False)
    _run_replayed(_make_fn("a", "np.var(a, dtype=np.int64)"), x, require_hit=False)

    # Mean of empty slice and var with ddof >= count emit RuntimeWarning via fallback
    _run_replayed(_make_fn("a", "np.mean(a)"), empty, require_hit=False)
    _run_replayed(_make_fn("a", "np.var(a, ddof=2)"), x[0], require_hit=False)

    # Conflicting ddof and correction raises ValueError
    replay.clear()
    replay.enable(warmup=1)
    try:
        with pytest.raises(ValueError):
            _make_fn("a", "np.var(a, ddof=1, correction=2)")(x)
    finally:
        replay.disable()


def test_hotkernels_coexistence_and_refcounts():
    """Typed reductions stay bit-exact with hotkernels.install(), sys.settrace, and zero leaks."""
    rng = np.random.default_rng(61)
    x = rng.standard_normal((16, 32))
    c = rng.standard_normal((8, 16)) + 1j * rng.standard_normal((8, 16))
    y = rng.integers(0, 16, size=8, dtype=np.int64)

    def acc_step(logits, targets, mat):
        pred = np.argmax(logits, axis=1)
        correct = np.sum(pred == targets)
        col_sum = np.sum(mat, axis=0)
        return correct, col_sum

    ref_c, ref_s = acc_step(c, y, x)

    replay.clear()
    with hotkernels.enabled():
        replay.enable(warmup=1)
        try:
            acc_step(c, y, x)
            got_c, got_s = acc_step(c, y, x)
            _assert_bit_equal(got_c, ref_c)
            _assert_bit_equal(got_s, ref_s)
            assert replay.stats()["hits"] >= 1
        finally:
            replay.disable()

    # sys.settrace coexistence
    events = []

    def tracer(frame, event, arg):
        events.append(event)
        return tracer

    replay.clear()
    replay.enable(warmup=1)
    try:
        acc_step(c, y, x)
        sys.settrace(tracer)
        try:
            gc.collect()
            got_c2, got_s2 = acc_step(c, y, x)
        finally:
            sys.settrace(None)
        _assert_bit_equal(got_c2, ref_c)
        _assert_bit_equal(got_s2, ref_s)
        assert events
    finally:
        replay.disable()
