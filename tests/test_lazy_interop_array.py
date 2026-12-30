"""Regression tests for Bugs 2, 4, 5, and 7 of GitHub issue #687 (lazy array interop).

Covers:
- Bug 2: 1-D lenient `LazyArray.__iter__` yielding NumPy scalars so pandas
  `Series.isin`, `Index.isin`, `DataFrame.isin`, and `eval`/`query` (`in @ids`)
  produce exact results in O(N) time across sizes and compressed representations.
- Bug 4: Documented pandas boolean-mask interop (`mask.gather()` and `list(mask)`
  workarounds for `df[mask]`, `df.loc[mask]`, and `df.iloc[mask]`).
- Bug 5: Binary operator (`_binary`, `_divmod`) deferral for `__array_ufunc__`
  and `__array_priority__`, plus foreign `__array_ufunc__` / `__array_function__`
  handoff for Astropy `Unit`/`Quantity`, SciPy sparse / `LinearOperator`, and
  pandas `Series`.
- Bug 7: `from_arrow` handling of sliced and nullable boolean arrays, sliced and
  nullable run-end encoded arrays, and `int32`-coded dictionary arrays (such as
  `dictionary_encode()`).
"""
from __future__ import annotations

import gc
import time
from typing import Any, Iterator

import numpy
import pandas as pd
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from hotkernels import _core as hotkernels_core
from hotkernels.lazy import (
    LazyArray,
    NotGathered,
    array,
    compressed,
    encode_dictionary,
    encode_rle,
    from_arrow,
    fuse,
    get_lazy,
    graph,
)

# Sizes spanning both below and above `fuse.MIN_ELEMENTS` (32,768).
SMALL_IDS = 4
MEDIUM_IDS = 5_000
LARGE_IDS = 40_000
TIMING_IDS = 50_000
# Generous wall-clock bound (seconds) proving `Series.isin` is O(N) rather than quadratic.
MAX_ISIN_SECONDS = 5.0
# Matrix dimensions matching issue #687's dense-times-sparse repro.
SPARSE_ROWS = 2_000
SPARSE_COLS = 30
# Vector length >= `fuse.MIN_ELEMENTS` for Astropy / foreign-op tests.
LARGE_VEC = 40_000
# Boolean array length for Arrow slice tests.
ARROW_BOOL_LEN = 1_000
# Core execution modes tested for every regression.
CORE_MODES = ("python", "c")


def _same_bits(expected: Any, got: Any) -> bool:
    """Return True when two array-like results match in dtype, shape, and raw bytes.

    Args:
        expected: Reference NumPy result.
        got: Result produced with the lazy layer.

    Returns:
        True if dtype, shape, and byte contents are identical.
    """
    exp_arr = numpy.asarray(expected)
    got_arr = numpy.asarray(got)
    if exp_arr.dtype == object or got_arr.dtype == object:
        return (
            exp_arr.dtype == got_arr.dtype
            and exp_arr.shape == got_arr.shape
            and exp_arr.tolist() == got_arr.tolist()
        )
    return (
        exp_arr.dtype == got_arr.dtype
        and exp_arr.shape == got_arr.shape
        and exp_arr.tobytes() == got_arr.tobytes()
    )


def _set_core(mode: str) -> Any:
    """Switch the lazy layer to `"python"` or `"c"` and return the previous core.

    Args:
        mode: Either `"python"` or `"c"`.

    Returns:
        The previously active core module (or None) to restore in fixture teardown.
    """
    before = array._core
    if graph._pending:
        gc.collect()
    graph._logged.clear()
    array.views_stand_alone(False)
    if mode == "c":
        array.use_core(hotkernels_core)
        assert array.core_in_use()
        assert hotkernels_core.VERSION == array.CORE_VERSION
    else:
        array.use_core(None)
        assert not array.core_in_use()
    return before


@pytest.fixture(params=CORE_MODES)
def plain_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    """Provide plain `get_lazy()` without `fuse.enable()` on both Python and C cores.

    Args:
        request: Pytest fixture request supplying `"python"` or `"c"`.

    Yields:
        Tuple of `(lazy_numpy_standin, core_mode)`.
    """
    mode: str = request.param
    before = _set_core(mode)
    fuse.disable()
    try:
        yield get_lazy(), mode
    finally:
        array.use_core(before)
        if graph._pending:
            gc.collect()


@pytest.fixture(params=CORE_MODES)
def fused_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    """Provide `get_lazy()` with `fuse.enable()` on both Python and C cores.

    Args:
        request: Pytest fixture request supplying `"python"` or `"c"`.

    Yields:
        Tuple of `(lazy_numpy_standin, core_mode)`.
    """
    mode: str = request.param
    before = _set_core(mode)
    fuse._flagged.clear()
    assert fuse.enable()
    try:
        yield get_lazy(), mode
    finally:
        fuse.disable()
        fuse._flagged.clear()
        array.use_core(before)
        if graph._pending:
            gc.collect()


# ---------------------------------------------------------------------------
# Bug 2: pandas isin(ids), eval/query `in @ids`, and 1-D iteration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [SMALL_IDS, MEDIUM_IDS, LARGE_IDS])
def test_bug2_pandas_isin_plain(plain_env: tuple[Any, str], size: int) -> None:
    """`Series.isin`, `Index.isin`, `DataFrame.isin`, `eval`, and `query` match NumPy with plain `get_lazy()`."""
    lnp, _ = plain_env
    _check_pandas_isin_suite(lnp, size)


@pytest.mark.parametrize("size", [SMALL_IDS, MEDIUM_IDS, LARGE_IDS])
def test_bug2_pandas_isin_fused(fused_env: tuple[Any, str], size: int) -> None:
    """`Series.isin`, `Index.isin`, `DataFrame.isin`, `eval`, and `query` match NumPy with `fuse.enable()`."""
    lnp, _ = fused_env
    _check_pandas_isin_suite(lnp, size)


def _check_pandas_isin_suite(lnp: Any, size: int) -> None:
    """Assert every pandas membership entry point matches NumPy for `arange` and deferred ids.

    Args:
        lnp: Lazy NumPy stand-in module.
        size: Length of the id array.
    """
    probes = [0, 1, 2, 3, size - 1, size, -1]
    s = pd.Series(probes)
    idx = pd.Index(probes)
    df = pd.DataFrame({"a": probes, "b": [p + 1 for p in probes]})

    for make_ids in (
        lambda mod: mod.arange(size),
        lambda mod: mod.arange(size) + 1,
        lambda mod: mod.asarray(numpy.arange(size, dtype=numpy.float64)),
    ):
        ref_ids = make_ids(numpy)
        ids = make_ids(lnp)

        assert s.isin(ids).tolist() == s.isin(ref_ids).tolist()
        assert idx.isin(ids).tolist() == idx.isin(ref_ids).tolist()
        assert df.isin(ids).equals(df.isin(ref_ids))
        assert df.eval("a in @ids").tolist() == df.eval("a in @ref_ids").tolist()
        assert df.query("a in @ids")["a"].tolist() == df.query("a in @ref_ids")["a"].tolist()


def test_bug2_pandas_isin_compressed_and_linear_time(fused_env: tuple[Any, str]) -> None:
    """`Series.isin` handles compressed representations (`Constant`, `Dictionary`, `RLE`) and runs in O(N) time."""
    lnp, _ = fused_env

    # Constant symbolic array.
    const_ids = lnp.full(LARGE_IDS, 7, dtype=numpy.int64)
    assert pd.Series([6, 7, 8]).isin(const_ids).tolist() == [False, True, False]

    # Dictionary-encoded array.
    raw_dict = numpy.tile(numpy.array([10, 20, 30, 40], dtype=numpy.int64), LARGE_IDS // 4)
    dict_ids = encode_dictionary(raw_dict)
    assert type(dict_ids._node.value) is compressed.Dictionary
    assert pd.Series([10, 15, 30, 40, 50]).isin(dict_ids).tolist() == [True, False, True, True, False]

    # RLE-encoded array.
    raw_rle = numpy.repeat(numpy.arange(40, dtype=numpy.int64), LARGE_IDS // 40)
    rle_ids = encode_rle(raw_rle)
    assert type(rle_ids._node.value) is compressed.RLE
    assert pd.Series([0, 39, 40, -1]).isin(rle_ids).tolist() == [True, True, False, False]

    # Linear-time check on 50,000 ids (previously quadratic and did not finish in reasonable time).
    big_ids = lnp.arange(TIMING_IDS)
    t0 = time.perf_counter()
    got = pd.Series([0, 1, 2, 3, TIMING_IDS - 1, TIMING_IDS]).isin(big_ids).tolist()
    elapsed = time.perf_counter() - t0
    assert got == [True, True, True, True, True, False]
    assert elapsed < MAX_ISIN_SECONDS


def test_bug2_iter_semantics_1d_2d_strict_0d_and_failed(plain_env: tuple[Any, str]) -> None:
    """1-D lenient iteration yields hashable NumPy scalars; 2-D, strict, 0-D, and failed arrays keep their contracts."""
    lnp, _ = plain_env
    strict_np = get_lazy(strict=True)

    # 1-D pending lenient array yields NumPy scalars matching ndarray.__iter__.
    vec = lnp.arange(5) * 2
    items = list(vec)
    assert all(isinstance(v, numpy.int64) for v in items)
    assert items == list(numpy.arange(5) * 2)
    assert set(lnp.arange(5)) == {0, 1, 2, 3, 4}

    # Empty 1-D array yields nothing.
    assert list(lnp.arange(0)) == []

    # 2-D array still yields pending LazyArray row views without computing values.
    mat = lnp.arange(6.0).reshape(2, 3) * 2
    rows = list(mat)
    assert len(rows) == 2
    assert all(type(r) is LazyArray and r._node.pending for r in rows)
    assert _same_bits(numpy.arange(6.0).reshape(2, 3)[1] * 2, rows[1].gather())

    # 1-D strict array still yields strict LazyArray elements and refuses escaping reads.
    strict_items = list(strict_np.arange(3))
    assert all(type(el) is LazyArray and el._node.strict for el in strict_items)
    with pytest.raises(NotGathered):
        int(strict_items[0])

    # 0-D array raises NumPy's TypeError.
    with pytest.raises(TypeError, match="iteration over a 0-d array"):
        iter(lnp.arange(3.0).sum())

    # Failed 1-D node re-raises its stored failure when iterated.
    with numpy.errstate(divide="raise"):
        bad = lnp.ones(4) / lnp.zeros(4)
    with pytest.raises(FloatingPointError):
        bad.gather()
    with pytest.raises(FloatingPointError):
        list(bad)


# ---------------------------------------------------------------------------
# Bug 4: pandas boolean mask workarounds (`mask.gather()` / `list(mask)`)
# ---------------------------------------------------------------------------


def test_bug4_pandas_mask_workarounds_plain_and_fused(fused_env: tuple[Any, str]) -> None:
    """`mask.gather()` and `list(mask)` filter DataFrames and Series identically to NumPy across `[]`, `.loc`, `.iloc`."""
    lnp, _ = fused_env
    df = pd.DataFrame({"b": numpy.arange(TIMING_IDS) % 10})
    ref_keep = numpy.isin(df.b.values, [2, 3])
    keep = lnp.isin(df.b.values, [2, 3])

    expected_df = df[ref_keep]
    expected_s = df["b"][ref_keep]

    for resolved in (keep.gather(), list(keep)):
        assert df[resolved].equals(expected_df)
        assert df.loc[resolved].equals(expected_df)
        assert df.iloc[resolved].equals(expected_df)
        assert df["b"][resolved].equals(expected_s)
        assert df["b"].loc[resolved].equals(expected_s)
        assert df["b"].iloc[resolved].equals(expected_s)


# ---------------------------------------------------------------------------
# Bug 5: NEP-13 `__array_ufunc__`, `__array_priority__`, SciPy & Astropy
# ---------------------------------------------------------------------------


class _MockQuantity(numpy.ndarray):
    """Minimal `ndarray` subclass mirroring Astropy `Quantity`'s `__array_ufunc__` and `__array_function__`."""

    __array_priority__ = 10_000.0

    def __new__(cls, data: Any, unit: str) -> "_MockQuantity":
        """Create a `_MockQuantity` wrapping `data` with a unit tag.

        Args:
            data: Array-like numeric values.
            unit: String unit label.

        Returns:
            A `_MockQuantity` instance.
        """
        obj = numpy.asarray(data, dtype=numpy.float64).view(cls)
        obj.unit = unit
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        """Propagate `.unit` across NumPy views.

        Args:
            obj: Parent array or None.
        """
        if obj is None:
            return
        self.unit = getattr(obj, "unit", "")

    def __array_ufunc__(self, ufunc: numpy.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Mirror Astropy `Quantity.__array_ufunc__`: strip `.value`, call `super()`, and re-attach unit.

        Args:
            ufunc: NumPy ufunc.
            method: Ufunc method name.
            *inputs: Ufunc inputs.
            **kwargs: Ufunc keyword arguments.

        Returns:
            Result with unit attached, or `NotImplemented` if `super().__array_ufunc__` defers.
        """
        units = [getattr(x, "unit", "") for x in inputs if isinstance(x, _MockQuantity)]
        raw_inputs = tuple(x.view(numpy.ndarray) if isinstance(x, _MockQuantity) else x for x in inputs)
        out = kwargs.get("out")
        if out is not None:
            kwargs = dict(kwargs)
            kwargs["out"] = tuple(o.view(numpy.ndarray) if isinstance(o, _MockQuantity) else o for o in out)
        result = super().__array_ufunc__(ufunc, method, *raw_inputs, **kwargs)
        if result is NotImplemented or result is None:
            return result
        if ufunc in (numpy.equal, numpy.not_equal, numpy.less, numpy.less_equal, numpy.greater, numpy.greater_equal):
            return result
        unit = "*".join(u for u in units if u)
        if isinstance(result, tuple):
            return tuple(numpy.asarray(part).view(_MockQuantity) for part in result)
        wrapped = numpy.asarray(result).view(_MockQuantity)
        wrapped.unit = unit
        return wrapped

    def __array_function__(self, func: Any, types: tuple, args: tuple, kwargs: dict) -> Any:
        """Mirror Astropy `Quantity.__array_function__` for `np.dot`.

        Args:
            func: Public NumPy function.
            types: Dispatching array types.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            Result wrapped as `_MockQuantity`, or `NotImplemented` when other non-ndarray types are present.
        """
        if not all(issubclass(t, numpy.ndarray) for t in types):
            return NotImplemented
        raw_args = tuple(a.view(numpy.ndarray) if isinstance(a, _MockQuantity) else a for a in args)
        unit = next((a.unit for a in args if isinstance(a, _MockQuantity)), "")
        res = func(*raw_args, **kwargs)
        wrapped = numpy.asarray(res).view(_MockQuantity)
        wrapped.unit = unit
        return wrapped


class _MockUnit:
    """Minimal unit object mirroring Astropy `PrefixUnit` (`__array_priority__ = 1000`, no `__array_ufunc__`)."""

    __array_priority__ = 1_000.0

    def __init__(self, name: str) -> None:
        """Store unit name.

        Args:
            name: Unit label such as `"km"`.
        """
        self.name = name

    def __mul__(self, other: Any) -> Any:
        """Mirror `UnitBase.__mul__`: delegate to `Quantity(1.0, self) * other`.

        Args:
            other: Right-hand operand.

        Returns:
            Product with unit attached.
        """
        return _MockQuantity(1.0, self.name) * other

    def __rmul__(self, other: Any) -> Any:
        """Mirror `UnitBase.__rmul__`: convert `other` to `_MockQuantity`.

        Args:
            other: Left-hand array-like operand.

        Returns:
            `_MockQuantity` carrying this unit.
        """
        return _MockQuantity(other, self.name)

    def __rtruediv__(self, other: Any) -> Any:
        """Mirror `x / unit`.

        Args:
            other: Left-hand array-like operand.

        Returns:
            `_MockQuantity` with inverse unit.
        """
        return _MockQuantity(other, f"1/{self.name}")


class _MockUfuncOnlyDuck:
    """Duck array with `__array_ufunc__` and no `__mul__`, exercising reflected operator handoff."""

    def __init__(self, factor: float) -> None:
        """Store scaling factor.

        Args:
            factor: Scalar multiplier applied on ufunc dispatch.
        """
        self.factor = factor

    def __array_ufunc__(self, ufunc: numpy.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Handle binary ufuncs by substituting `self.factor` and returning a tagged tuple.

        Args:
            ufunc: NumPy ufunc.
            method: Ufunc method name.
            *inputs: Ufunc inputs.
            **kwargs: Ufunc keyword arguments.

        Returns:
            Tuple `("duck", ndarray_result)`.
        """
        if any(type(inp) is LazyArray for inp in inputs):
            return NotImplemented
        vals = tuple(x.factor if isinstance(x, _MockUfuncOnlyDuck) else x for x in inputs)
        return ("duck", getattr(ufunc, method)(*vals, **kwargs))


def _check_scipy_interop(lnp: Any) -> None:
    """Verify SciPy sparse arrays/matrices and `LinearOperator` match NumPy with `lnp`.

    Args:
        lnp: Lazy NumPy stand-in module.
    """
    raw_x = numpy.arange(SPARSE_ROWS * SPARSE_COLS, dtype=numpy.float64).reshape(SPARSE_ROWS, SPARSE_COLS)
    x_lz = lnp.asarray(raw_x)
    csr_arr = sp.eye_array(SPARSE_ROWS).tocsr()
    csr_mat = sp.eye(SPARSE_ROWS).tocsr()

    # X.T @ csr_array and csr_array @ X (issue #687 exact repro).
    got_at = x_lz.T @ csr_arr
    ref_at = raw_x.T @ csr_arr
    assert type(got_at) is type(ref_at)
    assert _same_bits(ref_at, got_at)

    got_rat = csr_arr @ x_lz
    ref_rat = csr_arr @ raw_x
    assert type(got_rat) is type(ref_rat)
    assert _same_bits(ref_rat, got_rat)

    # Elementwise sparse multiply, add, and comparisons on square arrays.
    sq_raw = numpy.arange(16.0).reshape(4, 4)
    sq_lz = lnp.asarray(sq_raw) + 0.0
    s4_arr = sp.eye_array(4).tocsr()
    s4_mat = sp.eye(4).tocsr()

    for lhs_ref, lhs_lz, op in (
        (sq_raw, sq_lz, lambda a, b: a * b),
        (sq_raw, sq_lz, lambda a, b: b * a),
        (sq_raw, sq_lz, lambda a, b: a + b),
        (sq_raw, sq_lz, lambda a, b: b + a),
        (sq_raw, sq_lz, lambda a, b: a @ b),
        (sq_raw, sq_lz, lambda a, b: b @ a),
        (sq_raw, sq_lz, lambda a, b: a == b),
        (sq_raw, sq_lz, lambda a, b: a < b),
    ):
        for sparse_obj in (s4_arr, s4_mat):
            ref = op(lhs_ref, sparse_obj)
            got = op(lhs_lz, sparse_obj)
            assert type(got) is type(ref)
            if sp.issparse(ref):
                assert _same_bits(ref.toarray(), got.toarray())
            else:
                assert _same_bits(ref, got)

    # Unsupported operator (`|`) raises TypeError rather than creating an object array.
    with pytest.raises(TypeError):
        _ = sq_lz | s4_arr

    # LinearOperator (`__array_ufunc__ = None`).
    lo = spla.LinearOperator(
        (4, 4),
        matvec=lambda v: v * 2.0,
        matmat=lambda m: m * 2.0,
        rmatvec=lambda v: v * 3.0,
        rmatmat=lambda m: m * 3.0,
        dtype=numpy.float64,
    )
    v_raw = numpy.array([1.0, 2.0, 3.0, 4.0])
    v_lz = lnp.asarray(v_raw) + 0.0
    assert _same_bits(sq_raw @ lo, sq_lz @ lo)
    assert _same_bits(lo @ sq_raw, lo @ sq_lz)
    assert _same_bits(v_raw @ lo, v_lz @ lo)
    assert _same_bits(lo @ v_raw, lo @ v_lz)
    assert _same_bits(sq_raw * lo, sq_lz * lo)
    assert _same_bits(lo * sq_raw, lo * sq_lz)
    lo_no_rmat = spla.LinearOperator((4, 4), matvec=lambda v: v * 2.0, dtype=numpy.float64)
    with pytest.raises(TypeError):
        _ = sq_lz * lo_no_rmat


def test_bug5_scipy_sparse_and_linear_operator_plain(plain_env: tuple[Any, str]) -> None:
    """SciPy sparse arrays/matrices and `LinearOperator` match NumPy under plain `get_lazy()`."""
    lnp, _ = plain_env
    _check_scipy_interop(lnp)


def test_bug5_scipy_sparse_and_linear_operator_fused(fused_env: tuple[Any, str]) -> None:
    """SciPy sparse arrays/matrices and `LinearOperator` match NumPy under `fuse.enable()`."""
    lnp, _ = fused_env
    _check_scipy_interop(lnp)


def test_bug5_mock_unit_quantity_series_and_strict(fused_env: tuple[Any, str]) -> None:
    """Foreign `__array_priority__`, `__array_ufunc__`, and `__array_function__` types keep their types and respect strict mode."""
    lnp, _ = fused_env
    raw = numpy.ones(LARGE_VEC, dtype=numpy.float64) * 3.0
    x = lnp.asarray(raw)
    km = _MockUnit("km")
    q = _MockQuantity(numpy.full(LARGE_VEC, 2.0), "km")

    # Unit on right and on left (`x * u.km`, `u.km * x`, `x / u.km`).
    for got, exp_unit, exp_vals in (
        (x * km, "km", raw),
        (km * x, "km", raw),
        (x / km, "1/km", raw),
    ):
        assert type(got) is _MockQuantity
        assert got.unit == exp_unit
        assert _same_bits(exp_vals, got.view(numpy.ndarray))

    # Quantity on right, on left, explicit ufunc, matmul, comparisons, divmod, __array_function__.
    for got, exp_vals in (
        (x * q, raw * 2.0),
        (q * x, 2.0 * raw),
        (numpy.multiply(x, q), raw * 2.0),
        (numpy.multiply(q, x), 2.0 * raw),
        (x @ q, numpy.asarray(raw @ q.view(numpy.ndarray))),
        (q @ x, numpy.asarray(q.view(numpy.ndarray) @ raw)),
        (numpy.dot(x, q), numpy.asarray(numpy.dot(raw, q.view(numpy.ndarray)))),
    ):
        assert type(got) is _MockQuantity
        assert got.unit == "km"
        assert _same_bits(exp_vals, got.view(numpy.ndarray))

    assert _same_bits(raw < q.view(numpy.ndarray), x < q)
    assert _same_bits(raw == q.view(numpy.ndarray), x == q)

    dq, dr = divmod(x, _MockQuantity(numpy.full(LARGE_VEC, 2.0), "km"))
    assert type(dq) is _MockQuantity and type(dr) is _MockQuantity
    assert _same_bits(raw // 2.0, dq.view(numpy.ndarray))
    assert _same_bits(raw % 2.0, dr.view(numpy.ndarray))

    # Duck array with only `__array_ufunc__` on left hits reflected handoff cleanly.
    duck = _MockUfuncOnlyDuck(5.0)
    tag, res = duck * x
    assert tag == "duck" and _same_bits(5.0 * raw, res)

    # pandas Series binary operators with a LazyArray return a Series matching NumPy.
    s = pd.Series([10.0, 20.0, 30.0, 40.0])
    v_raw = numpy.array([1.0, 2.0, 3.0, 4.0])
    v_lz = lnp.asarray(v_raw) + 0.0
    assert (v_lz * s).equals(v_raw * s)
    assert (s * v_lz).equals(s * v_raw)
    assert (v_lz + s).equals(v_raw + s)
    assert (v_lz == s).equals(v_raw == s)

    # Strict arrays refuse every foreign handoff with NotGathered.
    strict_np = get_lazy(strict=True)
    sx = strict_np.asarray(numpy.ones(4, dtype=numpy.float64)) * 2.0
    sq = _MockQuantity(numpy.ones(4), "km")
    lo = spla.LinearOperator((4, 4), matvec=lambda v: v, rmatvec=lambda v: v, dtype=numpy.float64)
    for op in (
        lambda: sx * km,
        lambda: km * sx,
        lambda: sx * sq,
        lambda: sq * sx,
        lambda: numpy.dot(sx, sq),
        lambda: sx @ lo,
    ):
        with pytest.raises(NotGathered):
            op()


def test_bug5_astropy_real(fused_env: tuple[Any, str]) -> None:
    """Real Astropy `Unit` and `Quantity` preserve units and dtypes when combined with `LazyArray`."""
    units = pytest.importorskip("astropy.units")
    lnp, _ = fused_env
    raw = numpy.ones(LARGE_VEC, dtype=numpy.float64) * 2.5
    x = lnp.asarray(raw)
    q = numpy.full(LARGE_VEC, 4.0) * units.km

    for got, ref in (
        (x * units.km, raw * units.km),
        (units.km * x, units.km * raw),
        (x / units.s, raw / units.s),
        (units.km / x, units.km / raw),
        (x * q, raw * q),
        (q * x, q * raw),
        (x @ q, raw @ q),
        (q @ x, q @ raw),
        (numpy.multiply(x, q), numpy.multiply(raw, q)),
        (numpy.multiply(q, x), numpy.multiply(q, raw)),
        (numpy.dot(x, q), numpy.dot(raw, q)),
    ):
        assert type(got) is units.Quantity
        assert got.unit == ref.unit
        assert got.dtype == ref.dtype
        assert _same_bits(ref.value, got.value)


# ---------------------------------------------------------------------------
# Bug 7: `from_arrow` sliced/null booleans, sliced/null REE, int32 dictionaries
# ---------------------------------------------------------------------------


class _FakeArrowBuf:
    """Duck-typed Arrow child array exposing `to_numpy` and `null_count` (no `.length`)."""

    def __init__(self, arr: numpy.ndarray, *, null_count: int = 0) -> None:
        """Store backing array and null count.

        Args:
            arr: Underlying NumPy array.
            null_count: Simulated Arrow null count.
        """
        self._arr = arr
        self.null_count = null_count

    def __len__(self) -> int:
        """Return element count, matching `pyarrow.Array.__len__`."""
        return len(self._arr)

    def to_numpy(self, zero_copy_only: bool = True) -> numpy.ndarray:
        """Return the backing array, raising if `zero_copy_only` is requested with nulls.

        Args:
            zero_copy_only: Reject nulls when True, matching pyarrow.

        Returns:
            Backing NumPy array.
        """
        if zero_copy_only and self.null_count > 0:
            raise ValueError("zero_copy_only rejected due to nulls")
        return self._arr


class _FakeArrowBool:
    """Duck-typed Arrow `BooleanArray` with bit-level `offset` and optional `null_count`."""

    type = "bool"

    def __init__(self, values: list[bool | None], *, offset: int = 0, length: int | None = None) -> None:
        """Pack boolean values into an Arrow LSB-first bit buffer.

        Args:
            values: Full un-sliced sequence of booleans (or `None` for nulls).
            offset: Bit offset into the packed buffer.
            length: Slice length; defaults to `len(values) - offset`.
        """
        self._values = values
        self.offset = offset
        self._length = len(values) - offset if length is None else length
        sliced = values[offset : offset + self._length]
        self.null_count = sum(1 for v in sliced if v is None)
        bits = numpy.array([bool(v) for v in values], dtype=numpy.bool_)
        self._packed = numpy.packbits(bits, bitorder="little").tobytes()

    def __len__(self) -> int:
        """Return logical slice length."""
        return self._length

    def buffers(self) -> list[Any]:
        """Return `[validity_or_None, packed_bit_buffer]`."""
        return [None, self._packed]

    def to_numpy(self, zero_copy_only: bool = True) -> numpy.ndarray:
        """Materialize logical slice to NumPy (object array when nulls are present).

        Args:
            zero_copy_only: Raises when True, matching pyarrow boolean conversion.

        Returns:
            NumPy array matching `pyarrow.BooleanArray.to_numpy(zero_copy_only=False)`.
        """
        if zero_copy_only:
            raise ValueError("zero_copy_only rejected for boolean array")
        sliced = self._values[self.offset : self.offset + self._length]
        if self.null_count > 0:
            return numpy.array(sliced, dtype=object)
        return numpy.array(sliced, dtype=numpy.bool_)


class _FakeArrowDict:
    """Duck-typed Arrow `DictionaryArray` mirroring `dictionary_encode()` (`int32` codes, no `.length`)."""

    def __init__(self, codes: numpy.ndarray, palette: numpy.ndarray, *, null_count: int = 0) -> None:
        """Create a fake dictionary array.

        Args:
            codes: Integer code array (for example `int32`).
            palette: 1-D dictionary value array.
            null_count: Simulated null count on the indices.
        """
        self.indices = _FakeArrowBuf(codes, null_count=null_count)
        self.dictionary = _FakeArrowBuf(palette)
        self.null_count = null_count
        self._codes = codes
        self._palette = palette

    def __len__(self) -> int:
        """Return number of elements."""
        return len(self._codes)

    def to_numpy(self, zero_copy_only: bool = True) -> numpy.ndarray:
        """Decode dictionary array with `NaN` for nulls.

        Args:
            zero_copy_only: Rejects when True.

        Returns:
            Decoded dense array.
        """
        if zero_copy_only:
            raise ValueError("zero_copy_only rejected for dictionary array")
        out = self._palette[numpy.maximum(self._codes, 0)].astype(numpy.float64, copy=True)
        if self.null_count > 0:
            out[self._codes < 0] = numpy.nan
        return out


class _FakeArrowREE:
    """Duck-typed Arrow `RunEndEncodedArray` supporting logical slices (`offset`, `len`)."""

    def __init__(
        self,
        run_ends: numpy.ndarray,
        values: numpy.ndarray,
        *,
        offset: int = 0,
        length: int | None = None,
        values_null_count: int = 0,
    ) -> None:
        """Create a fake REE array.

        Args:
            run_ends: Un-sliced cumulative run ends.
            values: Un-sliced run values.
            offset: Logical slice start index.
            length: Logical slice length.
            values_null_count: Null count on the child `values` array.
        """
        self.run_ends = _FakeArrowBuf(run_ends)
        self.values = _FakeArrowBuf(values, null_count=values_null_count)
        self.offset = offset
        total = int(run_ends[-1]) if len(run_ends) else 0
        self._length = total - offset if length is None else length
        self.null_count = 0
        self._run_ends = run_ends
        self._values = values

    def __len__(self) -> int:
        """Return logical slice length."""
        return self._length

    def to_numpy(self, zero_copy_only: bool = True) -> numpy.ndarray:
        """Expand the sliced REE array to a dense NumPy array.

        Args:
            zero_copy_only: Rejects when True.

        Returns:
            Expanded dense array for `[offset : offset + length]`.
        """
        if zero_copy_only:
            raise ValueError("zero_copy_only rejected for REE array")
        counts = numpy.diff(self._run_ends.astype(numpy.int64), prepend=0)
        full = numpy.repeat(self._values, counts)
        return full[self.offset : self.offset + self._length]


def test_bug7_from_arrow_mocks(plain_env: tuple[Any, str]) -> None:
    """`from_arrow` handles sliced/null booleans, sliced/null REE, and `int32` dictionaries without requiring pyarrow."""
    _ = plain_env
    rng = numpy.random.default_rng(5)
    raw_bools = (rng.random(ARROW_BOOL_LEN) < 0.3).tolist()

    # Sliced booleans: byte-aligned, non-byte-aligned, short, cross-word, and empty.
    for offset, length in ((0, ARROW_BOOL_LEN), (8, ARROW_BOOL_LEN - 8), (3, ARROW_BOOL_LEN - 3),
                           (3, 4), (7, 65), (63, 130), (5, 0)):
        fake_b = _FakeArrowBool(raw_bools, offset=offset, length=length)
        got = from_arrow(fake_b)
        assert type(got._node.value) is compressed.Bitmask
        assert got._node.exposed is True
        assert got._node.value.words.flags.writeable is False
        expected = numpy.array(raw_bools[offset : offset + length], dtype=numpy.bool_)
        assert _same_bits(expected, got.gather())

    # Nullable boolean preserves None via dense fallback instead of silently turning nulls into False.
    null_bool = _FakeArrowBool([True, None, True, False, None])
    got_null = from_arrow(null_bool)
    assert got_null._node.rep == compressed.RepKind.DENSE
    assert got_null.gather().dtype == object
    assert got_null.gather().tolist() == [True, None, True, False, None]

    # Dictionary with int32 codes (<= 256 -> uint8, > 256 -> uint16) and no `.length` attribute.
    codes_small = numpy.array([0, 1, 0, 2, 1], dtype=numpy.int32)
    pal_small = numpy.array([1.5, 2.5, 3.5], dtype=numpy.float64)
    got_d1 = from_arrow(_FakeArrowDict(codes_small, pal_small), strict=True)
    assert type(got_d1._node.value) is compressed.Dictionary
    assert got_d1._node.value.codes.dtype == numpy.uint8
    assert got_d1._node.value.codes.flags.writeable is False
    with pytest.raises(NotGathered):
        numpy.asarray(got_d1)
    assert _same_bits(pal_small[codes_small], got_d1.gather())

    pal_wide = numpy.arange(300, dtype=numpy.float64)
    codes_wide = numpy.array([0, 255, 256, 299, 1], dtype=numpy.int32)
    got_d2 = from_arrow(_FakeArrowDict(codes_wide, pal_wide))
    assert type(got_d2._node.value) is compressed.Dictionary
    assert got_d2._node.value.codes.dtype == numpy.uint16
    assert _same_bits(pal_wide[codes_wide], got_d2.gather())

    # Dictionary with nulls falls back to dense conversion.
    got_d_null = from_arrow(_FakeArrowDict(numpy.array([0, -1, 1], dtype=numpy.int32), pal_small, null_count=1))
    assert got_d_null._node.rep == compressed.RepKind.DENSE
    assert numpy.isnan(got_d_null.gather()[1])

    # Sliced REE across run boundaries, single run, tail, empty, and int16 run_ends.
    ends = numpy.array([3, 7, 10], dtype=numpy.int32)
    vals = numpy.array([10.0, 20.0, 30.0], dtype=numpy.float64)
    full_ree = numpy.repeat(vals, [3, 4, 3])
    for offset, length in ((0, 10), (2, 8), (3, 5), (4, 2), (5, 0), (8, 2)):
        got_r = from_arrow(_FakeArrowREE(ends, vals, offset=offset, length=length))
        assert type(got_r._node.value) is compressed.RLE
        assert got_r._node.exposed is True
        assert got_r._node.value.values.flags.writeable is False
        assert _same_bits(full_ree[offset : offset + length], got_r.gather())

    # int16 run_ends are upcast cleanly to int64.
    got_r16 = from_arrow(_FakeArrowREE(ends.astype(numpy.int16), vals, offset=2, length=6))
    assert type(got_r16._node.value) is compressed.RLE
    assert _same_bits(full_ree[2:8], got_r16.gather())

    # REE with nulls in child values falls back to dense conversion.
    vals_with_nan = numpy.array([1.0, numpy.nan, 3.0], dtype=numpy.float64)
    got_r_null = from_arrow(_FakeArrowREE(numpy.array([2, 4, 6], dtype=numpy.int32), vals_with_nan, values_null_count=1))
    assert got_r_null._node.rep == compressed.RepKind.DENSE
    assert numpy.isnan(got_r_null.gather()[2:4]).all()


def test_bug7_from_arrow_real_pyarrow(plain_env: tuple[Any, str]) -> None:
    """Real `pyarrow` boolean slices/nulls, REE slices/nulls, and `dictionary_encode()` match `to_numpy`."""
    pa = pytest.importorskip("pyarrow")
    _ = plain_env
    rng = numpy.random.default_rng(5)
    b = rng.random(ARROW_BOOL_LEN) < 0.3
    pa_b = pa.array(b)

    # Exact issue #687 sliced boolean repro + non-byte-aligned and empty slices.
    for sl in (slice(None), slice(8, None), slice(3, None), slice(3, 7), slice(63, 195), slice(5, 5)):
        got = from_arrow(pa_b[sl])
        assert type(got._node.value) is compressed.Bitmask
        assert _same_bits(b[sl], got.gather())

    # Exact issue #687 nullable boolean repro.
    pa_null_b = pa.array([True, None, True])
    got_null_b = from_arrow(pa_null_b)
    assert got_null_b.gather().dtype == object
    assert got_null_b.gather().tolist() == [True, None, True]

    # Exact issue #687 dictionary_encode() repro + sliced + wide palette + nullable dictionary.
    pa_d = pa.array([1.5, 2.5, 1.5, 3.5, 2.5]).dictionary_encode()
    got_d = from_arrow(pa_d)
    assert type(got_d._node.value) is compressed.Dictionary
    assert _same_bits(pa_d.to_numpy(zero_copy_only=False), got_d.gather())

    got_ds = from_arrow(pa_d[2:])
    assert type(got_ds._node.value) is compressed.Dictionary
    assert _same_bits(pa_d[2:].to_numpy(zero_copy_only=False), got_ds.gather())

    pa_wide = pa.array(numpy.arange(300, dtype=numpy.float64)).dictionary_encode()
    got_wide = from_arrow(pa_wide)
    assert type(got_wide._node.value) is compressed.Dictionary
    assert got_wide._node.value.codes.dtype == numpy.uint16
    assert _same_bits(pa_wide.to_numpy(zero_copy_only=False), got_wide.gather())

    pa_d_null = pa.array([1.5, None, 2.5]).dictionary_encode()
    got_d_null = from_arrow(pa_d_null)
    assert _same_bits(pa_d_null.to_numpy(zero_copy_only=False), got_d_null.gather())

    # Exact issue #687 sliced REE repro + empty + nullable REE.
    pa_ree = pa.RunEndEncodedArray.from_arrays([3, 7, 10], [10.0, 20.0, 30.0])
    for sl in (slice(None), slice(2, None), slice(3, 8), slice(4, 6), slice(5, 5), slice(8, None)):
        got_r = from_arrow(pa_ree[sl])
        assert type(got_r._node.value) is compressed.RLE
        assert _same_bits(pa_ree[sl].to_numpy(zero_copy_only=False), got_r.gather())

    pa_ree_null = pa.RunEndEncodedArray.from_arrays([2, 4, 6], [1.0, None, 3.0])
    got_r_null = from_arrow(pa_ree_null)
    assert _same_bits(pa_ree_null.to_numpy(zero_copy_only=False), got_r_null.gather())
