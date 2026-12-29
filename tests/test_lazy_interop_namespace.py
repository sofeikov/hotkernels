"""Regression tests for issue #687 namespace interop bugs (Bugs 1, 3, and 6).

Covers:
- Bug 1: In-place `shuffle` on 2-D+ arrays via `rng.shuffle` and `np.random.shuffle`
  (lazy arrays, plain `ndarray`s, views, symbolic/pending arrays, 3-D `axis=`).
- Bug 3: `get_lazy().random.default_rng()` returning a `numpy.random.Generator`
  subclass compatible with `default_rng(rng)`, `copy`, `deepcopy`, `pickle`,
  `spawn`, SciPy, and pandas.
- Bug 6: `copy`, `deepcopy`, `pickle`, `functools.partial`, `multiprocessing.Pool`,
  and scikit-learn `clone` on `get_lazy()` functions and proxies.
"""
from __future__ import annotations

import copy
import functools
import gc
import multiprocessing
import pickle
import warnings
from typing import Any, Iterator

import numpy
import pytest

import hotkernels
from hotkernels.lazy import LazyArray, NotGathered, array, fuse, get_lazy, graph, namespace

# Small matrix shape from the issue #687 shuffle reproduction.
SMALL_MAT_SHAPE = (10, 3)
# 3-D tensor shape for multi-axis shuffle checks.
TENSOR_3D_SHAPE = (6, 5, 4)
# Large matrix shape (>= fuse.MIN_ELEMENTS = 32,768) for symbolic and fused paths.
LARGE_MAT_SHAPE = (10_000, 4)
# Large 1-D size (>= fuse.MIN_ELEMENTS) for random draws and pandas sampling.
LARGE_VEC_SIZE = 40_000
# Pool size and timeout in seconds so multiprocessing regressions fail instead of hanging.
POOL_WORKERS = 1
POOL_TIMEOUT_SECONDS = 30
# Seed shared across deterministic reference comparisons.
SEED = 0


def _same_bits(expected: Any, got: Any) -> bool:
    """Return True when two array-like results match in dtype, shape, and raw bytes.

    Args:
        expected: Reference NumPy array or scalar.
        got: Actual result (lazy or dense).

    Returns:
        True when dtype, shape, and raw bytes are identical.
    """
    exp_arr = numpy.asarray(expected)
    got_arr = numpy.asarray(got)
    return (
        exp_arr.dtype == got_arr.dtype
        and exp_arr.shape == got_arr.shape
        and exp_arr.tobytes() == got_arr.tobytes()
    )


@pytest.fixture
def plain_env() -> Iterator[Any]:
    """Provide plain `get_lazy()` without `fuse.enable()` (core mode set by `conftest.lazy_core`).

    Yields:
        A `LazyNumPy` stand-in with fusion disabled.
    """
    fuse.disable()
    try:
        yield get_lazy()
    finally:
        if graph._pending:
            gc.collect()


@pytest.fixture
def fused_env() -> Iterator[Any]:
    """Provide `get_lazy()` with `fuse.enable()` (core mode set by `conftest.lazy_core`).

    Yields:
        A `LazyNumPy` stand-in with fusion enabled.
    """
    fuse._flagged.clear()
    assert fuse.enable()
    try:
        yield get_lazy()
    finally:
        fuse.disable()
        fuse._flagged.clear()
        if graph._pending:
            gc.collect()


def test_bug1_shuffle_2d_lazy_and_plain_generator(plain_env: Any) -> None:
    """Shuffling 2-D lazy and plain arrays via `rng.shuffle` and `np.random.shuffle` matches NumPy with no warnings."""
    lnp = plain_env

    # Issue #687 exact reproduction: 2-D lazy array through default_rng().shuffle.
    ref = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
    numpy.random.default_rng(SEED).shuffle(ref)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lazy_x = lnp.arange(30.0).reshape(SMALL_MAT_SHAPE)
        lnp.random.default_rng(SEED).shuffle(lazy_x)
        assert _same_bits(ref, lazy_x.gather())
        assert sorted(numpy.asarray(lazy_x)[:, 0].tolist()) == [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0]

        # Plain numpy.ndarray passed to lazy rng.shuffle.
        plain_x = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
        lnp.random.default_rng(SEED).shuffle(plain_x)
        assert _same_bits(ref, plain_x)

        # Keyword `x=` argument on Generator.shuffle.
        kw_x = lnp.arange(30.0).reshape(SMALL_MAT_SHAPE)
        lnp.random.default_rng(SEED).shuffle(x=kw_x)
        assert _same_bits(ref, kw_x.gather())

        # Module-level `np.random.shuffle` on both LazyArray and plain ndarray.
        numpy.random.seed(SEED)
        legacy_ref = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
        numpy.random.shuffle(legacy_ref)

        numpy.random.seed(SEED)
        legacy_lazy = lnp.arange(30.0).reshape(SMALL_MAT_SHAPE)
        lnp.random.shuffle(legacy_lazy)
        assert _same_bits(legacy_ref, legacy_lazy.gather())

        numpy.random.seed(SEED)
        legacy_plain = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
        lnp.random.shuffle(legacy_plain)
        assert _same_bits(legacy_ref, legacy_plain)

        numpy.random.seed(SEED)
        legacy_kw = lnp.arange(30.0).reshape(SMALL_MAT_SHAPE)
        lnp.random.shuffle(x=legacy_kw)
        assert _same_bits(legacy_ref, legacy_kw.gather())

        # Legacy `LazyRandom` wrapper around a `RandomState`.
        rs_ref = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
        numpy.random.RandomState(SEED).shuffle(rs_ref)
        rs_lazy = lnp.arange(30.0).reshape(SMALL_MAT_SHAPE)
        namespace.LazyRandom(numpy.random.RandomState(SEED), False).shuffle(rs_lazy)
        assert _same_bits(rs_ref, rs_lazy.gather())

        assert not caught, f"Unexpected warnings during shuffle: {[str(item.message) for item in caught]}"


def test_bug1_shuffle_1d_3d_and_axis(plain_env: Any) -> None:
    """1-D and 3-D shuffles match NumPy bit-for-bit across positional and keyword `axis` values."""
    lnp = plain_env
    total = int(numpy.prod(TENSOR_3D_SHAPE))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # 1-D array.
        ref_1d = numpy.arange(20.0)
        numpy.random.default_rng(SEED).shuffle(ref_1d)
        lazy_1d = lnp.arange(20.0)
        lnp.random.default_rng(SEED).shuffle(lazy_1d)
        assert _same_bits(ref_1d, lazy_1d.gather())

        # 3-D array across all axes (keyword and positional).
        for axis in (0, 1, 2, -1):
            ref_3d = numpy.arange(float(total)).reshape(TENSOR_3D_SHAPE)
            numpy.random.default_rng(SEED).shuffle(ref_3d, axis=axis)

            lazy_kw = lnp.arange(float(total)).reshape(TENSOR_3D_SHAPE)
            lnp.random.default_rng(SEED).shuffle(lazy_kw, axis=axis)
            assert _same_bits(ref_3d, lazy_kw.gather())

            lazy_pos = lnp.arange(float(total)).reshape(TENSOR_3D_SHAPE)
            lnp.random.default_rng(SEED).shuffle(lazy_pos, axis)
            assert _same_bits(ref_3d, lazy_pos.gather())

            plain_3d = numpy.arange(float(total)).reshape(TENSOR_3D_SHAPE)
            lnp.random.default_rng(SEED).shuffle(plain_3d, axis=axis)
            assert _same_bits(ref_3d, plain_3d)

        assert not caught


def test_bug1_shuffle_views_pending_lists_strict_and_errors(plain_env: Any) -> None:
    """Shuffling views, pending expressions, lists, strict arrays, and invalid inputs matches NumPy."""
    lnp = plain_env

    # Non-contiguous slice view mutates its base array in place.
    base_ref = numpy.arange(60.0).reshape(10, 6)
    numpy.random.default_rng(SEED).shuffle(base_ref[2:8, ::2])
    base_lz = lnp.arange(60.0).reshape(10, 6)
    view_lz = base_lz[2:8, ::2]
    lnp.random.default_rng(SEED).shuffle(view_lz)
    assert _same_bits(base_ref, base_lz.gather())
    assert _same_bits(base_ref[2:8, ::2], view_lz.gather())

    # Pending expression reading a lazy array keeps pre-shuffle values.
    x_ref = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE) + 1.0
    y_ref = x_ref * 2.0
    numpy.random.default_rng(SEED).shuffle(x_ref)

    x_lz = (lnp.arange(30.0) + 1.0).reshape(SMALL_MAT_SHAPE)
    y_lz = x_lz * 2.0
    lnp.random.default_rng(SEED).shuffle(x_lz)
    assert _same_bits(y_ref, y_lz.gather())
    assert _same_bits(x_ref, x_lz.gather())

    # Pending expression reading a plain ndarray flushes before in-place shuffle mutates it.
    raw_ref = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
    raw_y_ref = raw_ref * 3.0
    numpy.random.default_rng(SEED).shuffle(raw_ref)

    raw = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
    raw_y_lz = lnp.asarray(raw) * 3.0
    lnp.random.default_rng(SEED).shuffle(raw)
    assert _same_bits(raw_y_ref, raw_y_lz.gather())
    assert _same_bits(raw_ref, raw)

    # Python lists (including lists of ndarrays) are shuffled in place without cloning.
    items_ref = [numpy.array([i, i + 1]) for i in range(6)]
    numpy.random.default_rng(SEED).shuffle(items_ref)
    items_lz = [numpy.array([i, i + 1]) for i in range(6)]
    lnp.random.default_rng(SEED).shuffle(items_lz)
    assert all(_same_bits(a, b) for a, b in zip(items_ref, items_lz))

    # Strict mode allows in-place shuffle without leaking values before `.gather()`.
    strict_np = get_lazy(strict=True)
    strict_x = strict_np.arange(30.0).reshape(SMALL_MAT_SHAPE)
    strict_np.random.default_rng(SEED).shuffle(strict_x)
    ref = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
    numpy.random.default_rng(SEED).shuffle(ref)
    assert _same_bits(ref, strict_x.gather())

    # Read-only and invalid calls raise NumPy's errors.
    ro = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
    ro.flags.writeable = False
    with pytest.raises(ValueError):
        lnp.random.default_rng(SEED).shuffle(lnp.asarray(ro))
    with pytest.raises(TypeError):
        lnp.random.default_rng(SEED).shuffle()
    with pytest.raises(numpy.exceptions.AxisError):
        lnp.random.default_rng(SEED).shuffle(lnp.arange(30.0).reshape(SMALL_MAT_SHAPE), axis=5)


def test_bug1_shuffle_fused_symbolic_and_large_arrays(fused_env: Any) -> None:
    """Shuffling large symbolic and fused 2-D arrays under `fuse.enable()` matches NumPy with no warnings."""
    lnp = fused_env
    total = LARGE_MAT_SHAPE[0] * LARGE_MAT_SHAPE[1]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Symbolic Arange reshaped to 2-D (>= 32,768 elements).
        ref = numpy.arange(float(total)).reshape(LARGE_MAT_SHAPE)
        numpy.random.default_rng(SEED).shuffle(ref)

        base = lnp.arange(float(total))
        mat = base.reshape(LARGE_MAT_SHAPE)
        lnp.random.default_rng(SEED).shuffle(mat)
        assert _same_bits(ref, mat.gather())
        assert _same_bits(ref.ravel(), base.gather())

        # Pending fused expression reshaped to 2-D.
        fused_ref = (numpy.arange(float(total)) * 2.0 + 1.0).reshape(LARGE_MAT_SHAPE)
        numpy.random.default_rng(SEED).shuffle(fused_ref)
        fused_mat = (lnp.arange(float(total)) * 2.0 + 1.0).reshape(LARGE_MAT_SHAPE)
        lnp.random.default_rng(SEED).shuffle(fused_mat)
        assert _same_bits(fused_ref, fused_mat.gather())

        # Small bare ndarray under fuse.enable() also shuffles without corruption.
        small_ref = numpy.arange(30.0).reshape(SMALL_MAT_SHAPE)
        numpy.random.default_rng(SEED).shuffle(small_ref)
        small_x = lnp.arange(30.0).reshape(SMALL_MAT_SHAPE)
        lnp.random.default_rng(SEED).shuffle(small_x)
        assert _same_bits(small_ref, small_x)

        assert not caught


def test_bug3_default_rng_generator_subclass_and_semantics(plain_env: Any) -> None:
    """`get_lazy().random.default_rng()` returns a `Generator` subclass accepting passthrough, spawn, and strict mode."""
    lnp = plain_env
    rng = lnp.random.default_rng(SEED)
    ref = numpy.random.default_rng(SEED)

    assert isinstance(rng, numpy.random.Generator)
    assert lnp.random.default_rng(rng) is rng
    assert numpy.random.default_rng(rng) is rng

    # Issue #687 `simulate(n, rng=None)` idiom.
    def simulate(size: int, gen: Any = None) -> Any:
        """Accept either a seed or an existing generator and draw normal values."""
        chosen = lnp.random.default_rng(gen)
        return chosen.normal(size=size)

    from_seed = simulate(5, gen=SEED)
    from_gen = simulate(5, gen=lnp.random.default_rng(SEED))
    assert type(from_seed) is LazyArray
    assert type(from_gen) is LazyArray
    assert _same_bits(ref.normal(size=5), from_seed.gather())
    assert _same_bits(from_seed.gather(), from_gen.gather())

    # `spawn()` returns LazyGenerators matching NumPy's child streams.
    lazy_children = rng.spawn(2)
    ref_children = ref.spawn(2)
    assert len(lazy_children) == 2
    for lazy_child, ref_child in zip(lazy_children, ref_children):
        assert isinstance(lazy_child, numpy.random.Generator)
        draw = lazy_child.standard_normal(8)
        assert type(draw) is LazyArray
        assert _same_bits(ref_child.standard_normal(8), draw.gather())

    # Non-default BitGenerator works identically.
    sfc_lazy = lnp.random.default_rng(numpy.random.SFC64(7))
    sfc_ref = numpy.random.default_rng(numpy.random.SFC64(7))
    assert isinstance(sfc_lazy, numpy.random.Generator)
    assert _same_bits(sfc_ref.random(6), sfc_lazy.random(6).gather())

    # Strict mode is preserved through draws, passthrough, and spawn.
    strict_np = get_lazy(strict=True)
    strict_rng = strict_np.random.default_rng(SEED)
    assert isinstance(strict_rng, numpy.random.Generator)
    assert strict_np.random.default_rng(strict_rng) is strict_rng
    strict_draw = strict_rng.normal(size=4)
    assert type(strict_draw) is LazyArray
    with pytest.raises(NotGathered):
        float(strict_draw.sum())
    strict_child = strict_rng.spawn(1)[0]
    assert isinstance(strict_child, numpy.random.Generator)
    with pytest.raises(NotGathered):
        float(strict_child.normal(size=4).sum())


def test_bug3_default_rng_copy_deepcopy_pickle(plain_env: Any) -> None:
    """`copy.copy`, `copy.deepcopy`, and `pickle` work on lazy generators and preserve NumPy semantics."""
    lnp = plain_env
    rng = lnp.random.default_rng(SEED)
    rng.random(3)  # Advance state away from initial seed.

    shallow = copy.copy(rng)
    assert isinstance(shallow, numpy.random.Generator)
    assert shallow.bit_generator is rng.bit_generator

    deep = copy.deepcopy(rng)
    assert isinstance(deep, numpy.random.Generator)
    assert deep.bit_generator is not rng.bit_generator

    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(rng, protocol=protocol))
        assert isinstance(restored, numpy.random.Generator)
        expected = copy.deepcopy(rng).normal(size=6).gather()
        got = restored.normal(size=6)
        assert type(got) is LazyArray
        assert _same_bits(expected, got.gather())

    # Deepcopy stream matches rng without mutating rng's state.
    deep_draw = deep.normal(size=6)
    orig_draw = rng.normal(size=6)
    assert type(deep_draw) is LazyArray
    assert _same_bits(orig_draw.gather(), deep_draw.gather())

    # Strictness survives copy, deepcopy, and pickle.
    strict_rng = get_lazy(strict=True).random.default_rng(SEED)
    for clone_fn in (copy.copy, copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))):
        cloned = clone_fn(strict_rng)
        assert isinstance(cloned, numpy.random.Generator)
        with pytest.raises(NotGathered):
            float(cloned.normal(size=4).sum())

    # Bound generator methods (`rng.normal`, `rng.shuffle`) copy and pickle cleanly too.
    for method in (rng.normal, rng.shuffle):
        assert callable(copy.copy(method))
        assert callable(copy.deepcopy(method))
        assert callable(pickle.loads(pickle.dumps(method)))

    # `LazyRandom` wrapper also supports copy, deepcopy, and pickle cleanly.
    lr = namespace.LazyRandom(numpy.random.RandomState(SEED), False)
    lr_deep = copy.deepcopy(lr)
    lr_pickled = pickle.loads(pickle.dumps(lr))
    expected_rs = lr.normal(size=5).gather()
    assert _same_bits(expected_rs, lr_deep.normal(size=5).gather())
    assert _same_bits(expected_rs, lr_pickled.normal(size=5).gather())


def test_bug3_default_rng_with_scipy_and_pandas(fused_env: Any) -> None:
    """SciPy and pandas accept the lazy generator via `rng=` and `random_state=` without error or warnings."""
    scipy_stats = pytest.importorskip("scipy.stats")
    scipy_qmc = pytest.importorskip("scipy.stats.qmc")
    scipy_sparse = pytest.importorskip("scipy.sparse")
    scipy_optimize = pytest.importorskip("scipy.optimize")
    pd = pytest.importorskip("pandas")

    lnp = fused_env

    # SciPy distributions and resampling match plain NumPy's Generator.
    rng_lz = lnp.random.default_rng(SEED)
    rng_ref = numpy.random.default_rng(SEED)
    assert _same_bits(
        scipy_stats.norm.rvs(size=LARGE_VEC_SIZE, random_state=rng_ref),
        scipy_stats.norm.rvs(size=LARGE_VEC_SIZE, random_state=rng_lz),
    )

    boot_data = (numpy.arange(12.0),)
    ci_ref = scipy_stats.bootstrap(boot_data, numpy.mean, n_resamples=10, rng=numpy.random.default_rng(SEED))
    ci_lz = scipy_stats.bootstrap(boot_data, numpy.mean, n_resamples=10, rng=lnp.random.default_rng(SEED))
    assert ci_lz.confidence_interval == ci_ref.confidence_interval

    sobol_ref = scipy_qmc.Sobol(d=2, rng=numpy.random.default_rng(SEED)).random(8)
    sobol_lz = scipy_qmc.Sobol(d=2, rng=lnp.random.default_rng(SEED)).random(8)
    assert _same_bits(sobol_ref, sobol_lz)

    sp_ref = scipy_sparse.random_array((8, 8), density=0.4, rng=numpy.random.default_rng(SEED)).toarray()
    sp_lz = scipy_sparse.random_array((8, 8), density=0.4, rng=lnp.random.default_rng(SEED)).toarray()
    assert _same_bits(sp_ref, sp_lz)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt = scipy_optimize.differential_evolution(
            lambda x: float(numpy.sum(x ** 2)), [(-1.0, 1.0), (-1.0, 1.0)], maxiter=2, rng=lnp.random.default_rng(SEED)
        )
        assert opt.x.shape == (2,)
        assert not caught

    # pandas Series.sample and DataFrame.sample accept the lazy generator (small and large sizes).
    series = pd.Series(numpy.arange(LARGE_VEC_SIZE))
    s_ref = series.sample(n=1000, random_state=numpy.random.default_rng(SEED))
    s_lz = series.sample(n=1000, random_state=lnp.random.default_rng(SEED))
    assert s_lz.tolist() == s_ref.tolist()

    df = pd.DataFrame({"a": numpy.arange(LARGE_VEC_SIZE)})
    df_ref = df.sample(n=LARGE_VEC_SIZE, replace=True, random_state=numpy.random.default_rng(SEED))
    df_lz = df.sample(n=LARGE_VEC_SIZE, replace=True, random_state=lnp.random.default_rng(SEED))
    assert df_lz["a"].tolist() == df_ref["a"].tolist()


def test_bug3_default_rng_with_hotkernels_install(plain_env: Any) -> None:
    """`LazyGenerator` produces NumPy's exact bits when `hotkernels.install()` is active."""
    lnp = plain_env
    was_installed = hotkernels.enabled()
    if not was_installed:
        hotkernels.install()
    try:
        ref = numpy.random.default_rng(SEED).standard_normal(LARGE_VEC_SIZE)
        got = lnp.random.default_rng(SEED).standard_normal(LARGE_VEC_SIZE)
        assert type(got) is LazyArray
        assert _same_bits(ref, got.gather())
    finally:
        if not was_installed:
            hotkernels.uninstall()


def test_bug6_copy_deepcopy_pickle_namespace_objects(plain_env: Any) -> None:
    """All `get_lazy()` functions, ufuncs, converters, symbolic makers, indexers, and stand-ins copy and pickle cleanly."""
    lnp = plain_env

    immutable_callables = [
        lnp.mean,
        lnp.log1p,
        lnp.add,
        lnp.add.reduce,
        lnp.linalg.norm,
        lnp.fft.fft,
        lnp.zeros,
        lnp.ones,
        lnp.full,
        lnp.arange,
        lnp.broadcast_to,
        lnp.repeat,
        lnp.array,
        lnp.asarray,
        lnp.asanyarray,
        lnp.ascontiguousarray,
        lnp.asfortranarray,
        lnp.isscalar,
    ]
    for func in immutable_callables:
        assert copy.copy(func) is func
        assert copy.deepcopy(func) is func
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            restored = pickle.loads(pickle.dumps(func, protocol=protocol))
            assert restored == func

    # Verify behavior after unpickling: still lazy and still honors strict mode.
    unpickled_log1p = pickle.loads(pickle.dumps(lnp.log1p))
    out = unpickled_log1p([0.0, 1.0, 2.0])
    assert type(out) is LazyArray
    assert _same_bits(numpy.log1p([0.0, 1.0, 2.0]), out.gather())

    unpickled_zeros = pickle.loads(pickle.dumps(lnp.zeros))
    assert type(unpickled_zeros(4)) is LazyArray
    assert _same_bits(numpy.zeros(4), unpickled_zeros(4).gather())

    unpickled_asarray = pickle.loads(pickle.dumps(lnp.asarray))
    assert type(unpickled_asarray([1.0, 2.0])) is LazyArray

    unpickled_isscalar = pickle.loads(pickle.dumps(lnp.isscalar))
    assert unpickled_isscalar(lnp.zeros(3)) is False
    assert unpickled_isscalar(3.5) is True

    strict_mean = get_lazy(strict=True).mean
    unpickled_strict = pickle.loads(pickle.dumps(strict_mean))
    with pytest.raises(NotGathered):
        float(unpickled_strict(numpy.array([1.0, 2.0])))

    # Bound methods, partials, indexers, and module stand-ins.
    other_objects = [
        lnp.random.normal,
        lnp.random.shuffle,
        functools.partial(lnp.sum, axis=0),
        functools.partial(lnp.mean),
        lnp.mgrid,
        lnp.ogrid,
        lnp.r_,
        lnp.c_,
        lnp,
        lnp.linalg,
        lnp.random,
    ]
    for obj in other_objects:
        copied = copy.copy(obj)
        deep = copy.deepcopy(obj)
        restored = pickle.loads(pickle.dumps(obj))
        assert copied is not None and deep is not None and restored is not None

    # Unpickled partial executes cleanly.
    p_sum = pickle.loads(pickle.dumps(functools.partial(lnp.sum, axis=0)))
    mat = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    assert _same_bits(numpy.sum(mat, axis=0), p_sum(mat).gather())

    # Unpickled stand-in and indexer still produce lazy arrays.
    restored_np = pickle.loads(pickle.dumps(lnp))
    assert type(restored_np.zeros(4)) is LazyArray
    restored_mgrid = pickle.loads(pickle.dumps(lnp.mgrid))
    assert type(restored_mgrid[0:3, 0:2]) is LazyArray

    # Uninitialized proxy instances raise AttributeError cleanly, never RecursionError.
    uninit_classes: list[type] = [
        namespace.LazyCallable,
        namespace._LazyShuffle,
        namespace._LazyConverter,
        namespace._LazySymbolicMaker,
        namespace._LazyScalarQuestion,
        namespace.LazyIndexer,
        namespace.LazyRandom,
    ]
    if not array.core_in_use():
        uninit_classes.append(namespace.LazyNumPy)
    for cls in uninit_classes:
        bare = cls.__new__(cls)
        with pytest.raises(AttributeError):
            getattr(bare, "nonexistent_attribute")


def test_bug6_multiprocessing_pool_map(plain_env: Any) -> None:
    """`multiprocessing.Pool.map` with `get_lazy()` functions and partials returns without hanging."""
    lnp = plain_env
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(POOL_WORKERS) as pool:
        mean_res = pool.map_async(lnp.mean, [[1.0, 2.0], [3.0, 5.0]]).get(timeout=POOL_TIMEOUT_SECONDS)
        assert [float(v) for v in mean_res] == [1.5, 4.0]

        partial_res = pool.map_async(
            functools.partial(lnp.sum, axis=0),
            [numpy.array([[1.0, 2.0], [3.0, 4.0]]), numpy.array([[5.0, 6.0], [7.0, 8.0]])],
        ).get(timeout=POOL_TIMEOUT_SECONDS)
        assert _same_bits(numpy.array([4.0, 6.0]), partial_res[0])
        assert _same_bits(numpy.array([12.0, 14.0]), partial_res[1])

        log_res = pool.map_async(lnp.log1p, [[0.0, 1.0], [2.0, 3.0]]).get(timeout=POOL_TIMEOUT_SECONDS)
        assert _same_bits(numpy.log1p([0.0, 1.0]), log_res[0])
        assert _same_bits(numpy.log1p([2.0, 3.0]), log_res[1])


def test_bug6_sklearn_clone_function_transformer() -> None:
    """scikit-learn `clone(FunctionTransformer(np.log1p))` works cleanly when scikit-learn is installed."""
    sklearn_base = pytest.importorskip("sklearn.base")
    sklearn_prep = pytest.importorskip("sklearn.preprocessing")
    sklearn_pipe = pytest.importorskip("sklearn.pipeline")

    lnp = get_lazy()
    transformer = sklearn_prep.FunctionTransformer(lnp.log1p)
    cloned = sklearn_base.clone(transformer)
    assert cloned.func is lnp.log1p

    data = numpy.array([[0.0, 1.0], [2.0, 3.0]])
    assert _same_bits(numpy.log1p(data), cloned.transform(data))

    pipe = sklearn_pipe.Pipeline([("log", sklearn_prep.FunctionTransformer(lnp.log1p))])
    cloned_pipe = sklearn_base.clone(pipe)
    assert _same_bits(numpy.log1p(data), cloned_pipe.transform(data))
