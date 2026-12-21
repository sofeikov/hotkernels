"""Tests for L1-tiled inexact math steps in `_fused` and `float32` fused kernels in PEP 523 replay (#632)."""
from __future__ import annotations

import numpy as np
import pytest

import hotkernels
from hotkernels.lazy import array, fuse, get_lazy, replay_ir
from prototypes.lazy.programs import attention

# Array length above `fuse.MIN_ELEMENTS` (32,768) for lazy fusion tests.
LARGE_N = 65_536
# Odd length covering tail blocks inside `_fused` L1 tiles and math wrappers.
LARGE_ODD_N = 40_003
# Small length below `fuse.BLOCK_ELEMENTS` (4,096) for `OP_FUSED_ELEM` replay fast path.
SMALL_N = 513
# Length above `fuse.BLOCK_ELEMENTS` (4,096) for `OP_FUSED_PROGRAM` replay path.
PROG_N = 8_209

# Expected names of all 25 inexact clean-room math step entries in `_fused.kernels()`.
F64_MATH_ENTRIES = frozenset({
    "cos_inexact_f64",
    "sin_inexact_f64",
    "exp_inexact_f64",
    "log_inexact_f64",
    "tanh_inexact_f64",
    "cbrt_inexact_f64",
    "tan_inexact_f64",
    "log1p_inexact_f64",
    "atan2_inexact_f64",
    "fused_atan2_vs_inexact_f64",
    "fused_atan2_sv_inexact_f64",
    "pow_inexact_f64",
    "fused_pow_vs_inexact_f64",
    "fused_pow_sv_inexact_f64",
    "hypot_inexact_f64",
    "fused_hypot_vs_inexact_f64",
    "fused_hypot_sv_inexact_f64",
})
F32_MATH_ENTRIES = frozenset({
    "cos_inexact_f32",
    "sin_inexact_f32",
    "exp_inexact_f32",
    "log_inexact_f32",
    "tanh_inexact_f32",
    "arctan2_inexact_f32",
    "fused_arctan2_vs_inexact_f32",
    "fused_arctan2_sv_inexact_f32",
})
ALL_MATH_ENTRIES = F64_MATH_ENTRIES | F32_MATH_ENTRIES


def _same_bits(left: np.ndarray, right: np.ndarray) -> bool:
    """Return True when two arrays match in shape, dtype, and raw bit pattern."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    view_dt = np.uint32 if left.dtype == np.float32 else np.uint64
    return bool(np.array_equal(left.view(view_dt), right.view(view_dt)))


def _assert_same_bits(got: np.ndarray, want: np.ndarray) -> None:
    """Assert two arrays match in shape, dtype, and exact IEEE bit pattern."""
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    view_dt = np.uint32 if got.dtype == np.float32 else np.uint64
    np.testing.assert_array_equal(got.view(view_dt), want.view(view_dt))


def _kernel_index(name: str) -> int:
    """Return the index of `name` inside `hotkernels._fused.kernels()`."""
    import importlib

    fused_mod = importlib.import_module("hotkernels._fused")
    for idx, row in enumerate(fused_mod.kernels()):
        if row[0] == name:
            return idx
    raise KeyError(f"kernel not found: {name}")


def _skip_if_no_replay() -> None:
    """Skip tests requiring PEP 523 replay on unsupported interpreter builds."""
    if not hotkernels.replay.supported():
        pytest.skip(hotkernels.replay.unsupported_reason() or "replay unsupported")


def _cleanup() -> None:
    """Reset lazy fusion, replay, and package hook state between tests."""
    hotkernels.replay.disable()
    hotkernels.replay.clear()
    fuse.disable()
    hotkernels.uninstall()


def test_default_inexact_false_keeps_math_out_and_gates_c_runtime() -> None:
    """With `inexact=False`, math calls never fuse and `_fused` declines inexact steps directly."""
    _cleanup()
    try:
        assert fuse.enable(install=True, inexact=False)
        import importlib

        fused_mod = importlib.import_module("hotkernels._fused")
        assert fused_mod.get_inexact() is False
        rows = fused_mod.kernels()
        names = {row[0] for row in rows}
        assert ALL_MATH_ENTRIES.issubset(names)
        for row in rows:
            if row[0] in ALL_MATH_ENTRIES:
                assert row[5] == 1
            else:
                assert row[5] == 0

        # Exact libraries must not contain any inexact math step entries.
        assert not ({k.name for k in fuse.LIBRARY.values()} & ALL_MATH_ENTRIES)
        assert not ({k.name for k in fuse.LIBRARY_F32.values()} & ALL_MATH_ENTRIES)
        assert F64_MATH_ENTRIES.issubset({k.name for k in fuse.LIBRARY_INEXACT.values()})
        assert F32_MATH_ENTRIES.issubset({k.name for k in fuse.LIBRARY_F32_INEXACT.values()})

        # Direct C gate rejects inexact math steps (both uncompiled and precompiled) when disabled.
        cos_idx = _kernel_index("cos_inexact_f64")
        x = np.linspace(-2.0, 2.0, 256)
        out = np.empty_like(x)
        assert fused_mod.program(((cos_idx, -1, 0),), 1, (x,), out, fuse.BLOCK_ELEMENTS) == fused_mod.DECLINED
        cp = fused_mod.compile_program(((cos_idx, -1, 0),), 1, 0)
        assert fused_mod.run_compiled(cp, (x,), out, fuse.BLOCK_ELEMENTS) == fused_mod.DECLINED

        # High-level lazy expression with math calls stays strictly bit-identical to plain NumPy.
        rng = np.random.default_rng(11)
        a = rng.uniform(0.2, 2.0, LARGE_N)
        b = rng.uniform(-1.0, 1.0, LARGE_N)
        c = rng.uniform(-1.0, 1.0, LARGE_N)
        want = a * np.cos(b + c * a) + np.exp(b * 0.2)
        lnp = get_lazy()
        fuse.STATS.reset()
        got = (lnp.asarray(a) * lnp.cos(lnp.asarray(b) + lnp.asarray(c) * lnp.asarray(a))
               + lnp.exp(lnp.asarray(b) * 0.2)).gather()
        _assert_same_bits(got, want)
        assert not (set(fuse.STATS.calls) & ALL_MATH_ENTRIES)
    finally:
        _cleanup()


@pytest.mark.parametrize(
    "expr_fn,expected_kernel",
    [
        (lambda m, a, b, c: a * m.cos(b + c * a), "cos_inexact_f64"),
        (lambda m, a, b, c: a * m.sin(b - c), "sin_inexact_f64"),
        (lambda m, a, b, c: m.exp(b * 0.25) + a, "exp_inexact_f64"),
        (lambda m, a, b, c: m.log(a + 1.0) * b, "log_inexact_f64"),
        (lambda m, a, b, c: 0.5 * (1.0 + m.tanh((-m.abs(b) + 0.001) / 0.001)), "tanh_inexact_f64"),
        (lambda m, a, b, c: m.cbrt(a) + b, "cbrt_inexact_f64"),
        (lambda m, a, b, c: m.tan(b * 0.2) + a, "tan_inexact_f64"),
        (lambda m, a, b, c: m.log1p(a * 0.1) + c, "log1p_inexact_f64"),
        (lambda m, a, b, c: m.arctan2(b, c) + a, "atan2_inexact_f64"),
        (lambda m, a, b, c: m.arctan2(b, 1.5) + a, "fused_atan2_vs_inexact_f64"),
        (lambda m, a, b, c: m.arctan2(1.5, c) + a, "fused_atan2_sv_inexact_f64"),
        (lambda m, a, b, c: m.power(a, a * 0.5 + 1.0) + b, "pow_inexact_f64"),
        (lambda m, a, b, c: m.power(a, 3) + b, "fused_pow_vs_inexact_f64"),
        (lambda m, a, b, c: m.power(a, 2.4) + b, "fused_pow_vs_inexact_f64"),
        (lambda m, a, b, c: m.power(1.7, b) + a, "fused_pow_sv_inexact_f64"),
        (lambda m, a, b, c: m.hypot(b, c) + a, "hypot_inexact_f64"),
        (lambda m, a, b, c: m.hypot(b, 1.25) + a, "fused_hypot_vs_inexact_f64"),
        (lambda m, a, b, c: m.hypot(1.25, c) + a, "fused_hypot_sv_inexact_f64"),
    ],
)
def test_f64_inexact_math_steps_fuse_and_match_eager_bit_for_bit(expr_fn, expected_kernel: str) -> None:
    """Every float64 inexact math step fuses inside L1 tiles and matches `install(inexact=True)` bit for bit."""
    _cleanup()
    try:
        rng = np.random.default_rng(17)
        a = rng.uniform(0.2, 2.0, LARGE_ODD_N)
        b = rng.uniform(-1.0, 1.0, LARGE_ODD_N)
        c = rng.uniform(-1.0, 1.0, LARGE_ODD_N)

        hotkernels.install(inexact=True)
        eager = expr_fn(np, a, b, c)
        hotkernels.uninstall()

        assert fuse.enable(install=True, inexact=True)
        lnp = get_lazy()
        fuse.STATS.reset()
        got = expr_fn(lnp, lnp.asarray(a), lnp.asarray(b), lnp.asarray(c)).gather()
        _assert_same_bits(got, eager)
        assert expected_kernel in fuse.STATS.calls, (
            f"expected {expected_kernel} in {fuse.STATS.calls}"
        )
    finally:
        _cleanup()


@pytest.mark.parametrize(
    "expr_fn,expected_kernel",
    [
        (lambda m, a, b, c: a * m.cos(b + c * a), "cos_inexact_f32"),
        (lambda m, a, b, c: a * m.sin(b - c), "sin_inexact_f32"),
        (lambda m, a, b, c: m.exp(b * np.float32(0.25)) + a, "exp_inexact_f32"),
        (lambda m, a, b, c: m.log(a + np.float32(1.0)) * b, "log_inexact_f32"),
        (lambda m, a, b, c: np.float32(0.5) * a * (np.float32(1.0) + m.tanh(b)), "tanh_inexact_f32"),
        (lambda m, a, b, c: m.arctan2(b, c) + a, "arctan2_inexact_f32"),
        (lambda m, a, b, c: m.arctan2(b, np.float32(1.5)) + a, "fused_arctan2_vs_inexact_f32"),
        (lambda m, a, b, c: m.arctan2(np.float32(1.5), c) + a, "fused_arctan2_sv_inexact_f32"),
    ],
)
def test_f32_inexact_math_steps_fuse_and_match_eager_bit_for_bit(expr_fn, expected_kernel: str) -> None:
    """Every float32 inexact math step fuses inside L1 tiles and matches `install(inexact=True)` bit for bit."""
    _cleanup()
    try:
        rng = np.random.default_rng(23)
        a = rng.uniform(0.2, 2.0, LARGE_ODD_N).astype(np.float32)
        b = rng.uniform(-1.0, 1.0, LARGE_ODD_N).astype(np.float32)
        c = rng.uniform(-1.0, 1.0, LARGE_ODD_N).astype(np.float32)

        hotkernels.install(inexact=True)
        eager = expr_fn(np, a, b, c)
        hotkernels.uninstall()

        assert fuse.enable(install=True, inexact=True)
        lnp = get_lazy()
        fuse.STATS.reset()
        got = expr_fn(lnp, lnp.asarray(a), lnp.asarray(b), lnp.asarray(c)).gather()
        _assert_same_bits(got, eager)
        assert expected_kernel in fuse.STATS.calls, (
            f"expected {expected_kernel} in {fuse.STATS.calls}"
        )
    finally:
        _cleanup()


def test_pow_exact_exponents_and_multicore_and_strided_math_steps() -> None:
    """Literal `x ** 2` stays exact `sq`; `{-1, 0, 0.5, 1}` stay out of `Op.POW`; strided & multi-core match eager."""
    _cleanup()
    try:
        rng = np.random.default_rng(31)
        x = rng.uniform(0.2, 2.5, 131_072)
        y = rng.uniform(-2.0, 2.0, 131_072)

        hotkernels.install(inexact=True)
        want_sq = x ** 2 + y
        want_sqrt = x ** 0.5 + y
        want_inv = x ** -1.0 + y
        want_zero = x ** 0.0 + y
        want_one = x ** 1.0 + y
        want_strided = (x[::2] * np.cos(y[::2])) + np.sin(x[::2])
        want_mc = x * np.cos(y + 0.5 * x) + np.exp(-0.1 * x)
        hotkernels.uninstall()

        assert fuse.enable(install=True, inexact=True, threads=4)
        lnp = get_lazy()
        lx, ly = lnp.asarray(x), lnp.asarray(y)

        fuse.STATS.reset()
        _assert_same_bits((lx ** 2 + ly).gather(), want_sq)
        assert "fuse_sq_v_f64" in fuse.STATS.calls or "fuse_add_sq_v_v_f64" in fuse.STATS.calls
        assert "fused_pow_vs_inexact_f64" not in fuse.STATS.calls

        for exp_val, want in ((-1.0, want_inv), (0.0, want_zero), (0.5, want_sqrt), (1.0, want_one)):
            fuse.STATS.reset()
            _assert_same_bits((lx ** exp_val + ly).gather(), want)
            assert "fused_pow_vs_inexact_f64" not in fuse.STATS.calls
            assert "pow_inexact_f64" not in fuse.STATS.calls

        fuse.STATS.reset()
        _assert_same_bits(((lx[::2] * lnp.cos(ly[::2])) + lnp.sin(lx[::2])).gather(), want_strided)
        assert "cos_inexact_f64" in fuse.STATS.calls
        assert "sin_inexact_f64" in fuse.STATS.calls

        fuse.STATS.reset()
        _assert_same_bits((lx * lnp.cos(ly + 0.5 * lx) + lnp.exp(-0.1 * lx)).gather(), want_mc)
        assert "cos_inexact_f64" in fuse.STATS.calls
        assert "exp_inexact_f64" in fuse.STATS.calls
    finally:
        _cleanup()


def test_core_and_python_reader_parity_for_inexact_math() -> None:
    """The C core `_core.c` and Python `_Finder` produce identical expression plans under `inexact=True/False`."""
    _cleanup()
    try:
        a = np.linspace(0.5, 2.0, LARGE_N)
        b = np.linspace(-1.0, 1.0, LARGE_N)
        for inexact in (False, True):
            assert fuse.enable(install=False, inexact=inexact)
            core = array._core
            if core is None:
                pytest.skip("_core not built")
            lnp = get_lazy()
            la, lb = lnp.asarray(a), lnp.asarray(b)
            # Build graph without evaluating.
            res = la * lnp.cos(lb + 0.5) + lnp.exp(la * 0.1)
            from hotkernels.lazy import evaluate

            todo = evaluate._needed([res._node])
            py_exprs, py_inside = fuse._find_python(todo, fuse.MIN_ELEMENTS, inexact=inexact)
            py_sigs = [fuse._signature(pe.term) for pe in py_exprs]
            del py_exprs
            c_exprs, c_inside = core.find(todo, fuse.MIN_ELEMENTS, False)
            c_sigs = [fuse._signature(ce.term) for ce in c_exprs]
            assert py_sigs == c_sigs
            assert py_inside == c_inside
            del res, todo, c_exprs
            fuse.disable()
    finally:
        _cleanup()


def test_inexact_math_fp_flags_and_inplace_guard() -> None:
    """Fused inexact math steps raise `FloatingPointError` under `np.errstate` and preserve target on error."""
    _cleanup()
    try:
        assert fuse.enable(install=True, inexact=True)
        lnp = get_lazy()
        x = np.full(LARGE_N, 1.5)
        x_neg = x.copy()
        x_neg[LARGE_N // 2] = -2.0
        y = np.ones(LARGE_N)
        y_big = np.full(LARGE_N, 1000.0)
        z_inf = np.zeros(LARGE_N)
        z_inf[123] = np.inf

        with np.errstate(all="ignore", invalid="raise"):
            with pytest.raises(FloatingPointError):
                (lnp.log(lnp.asarray(x_neg)) + lnp.asarray(y)).gather()

        with np.errstate(all="ignore", over="raise"):
            with pytest.raises(FloatingPointError):
                (lnp.exp(lnp.asarray(y_big)) + lnp.asarray(y)).gather()

        with np.errstate(all="ignore", invalid="raise"):
            with pytest.raises(FloatingPointError):
                (lnp.cos(lnp.asarray(z_inf)) * lnp.asarray(y)).gather()

        # In-place target stays untouched when a watched exception fires.
        target = np.full(LARGE_N, 7.0)
        snapshot = target.copy()
        lt = lnp.asarray(target)
        lx = lnp.asarray(x_neg)
        with np.errstate(all="ignore", invalid="raise"):
            with pytest.raises(FloatingPointError):
                lt *= lnp.log(lx)
                lt.gather()
        _assert_same_bits(target, snapshot)
    finally:
        _cleanup()


def test_replay_f32_elem_and_program_and_attention_bit_exact() -> None:
    """PEP 523 replay lowers small and large `float32` expressions, `layer_norm`, and `attention.block`."""
    _skip_if_no_replay()
    _cleanup()

    def small_f32(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
        """Small contiguous float32 expression -> `OP_FUSED_ELEM`."""
        return a * s + b * np.float32(0.5)

    def small_f32_dyn_scalar(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Small float32 expression with dynamic `np.float32` scalar from reduction."""
        m = np.mean(b)
        return a - b * m

    def large_f32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Large multi-op float32 expression -> `OP_FUSED_PROGRAM`."""
        return a * b + c * np.float32(0.25)

    def strided_f32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Strided float32 view expression -> `OP_FUSED_PROGRAM`."""
        return a[::2] * b[::2] + c[::2]

    def layernorm_f32(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        """`float32` LayerNorm with per-row `(M, 1)` array-scalars (`scalar_kinds == 2`)."""
        return attention.layer_norm(x, g, b)

    rng = np.random.default_rng(101)
    a_s = rng.standard_normal(SMALL_N).astype(np.float32)
    b_s = rng.standard_normal(SMALL_N).astype(np.float32)
    a_l = rng.standard_normal(PROG_N).astype(np.float32)
    b_l = rng.standard_normal(PROG_N).astype(np.float32)
    c_l = rng.standard_normal(PROG_N).astype(np.float32)
    x_ln = rng.standard_normal((128, 256)).astype(np.float32)
    g_ln = rng.standard_normal(256).astype(np.float32)
    b_ln = rng.standard_normal(256).astype(np.float32)

    # Transformer block fixture matching `corpus.py`'s attention structure.
    tokens, width, heads = 64, 128, 4
    scale = np.float32(1.0 / np.sqrt(width))
    params = {
        name: rng.standard_normal(shape).astype(np.float32) * scale
        for name, shape in {
            "gain_1": (width,), "bias_1": (width,), "gain_2": (width,), "bias_2": (width,),
            "w_qkv": (width, 3 * width), "b_qkv": (3 * width,),
            "w_out": (width, width), "b_out": (width,),
            "w_up": (width, 4 * width), "b_up": (4 * width,),
            "w_down": (4 * width, width), "b_down": (width,),
        }.items()
    }
    x_att = rng.standard_normal((tokens, width)).astype(np.float32)

    seen_opcodes: list[int] = []
    seen_array_scalars: list[bool] = []
    orig_reg = replay_ir._replay.register_tape

    def _spy_register(code, spec):
        for op in spec["ops"]:
            seen_opcodes.append(op["opcode"])
            fp = op.get("fused_prog")
            if fp is not None:
                seen_array_scalars.append(any(k == 2 for k in fp.get("scalar_kinds", ())))
        return orig_reg(code, spec)

    try:
        ref_small = small_f32(a_s, b_s, np.float32(1.75))
        ref_dyn = small_f32_dyn_scalar(a_s, b_s)
        ref_large = large_f32(a_l, b_l, c_l)
        ref_strided = strided_f32(a_l, b_l, c_l)
        ref_ln = layernorm_f32(x_ln, g_ln, b_ln)
        ref_att = attention.block(x_att, params, heads)

        hotkernels.install(inexact=False, replay=True)
        replay_ir._replay.register_tape = _spy_register

        seen_opcodes.clear()
        for _ in range(5):
            _assert_same_bits(small_f32(a_s, b_s, np.float32(1.75)), ref_small)
        assert replay_ir._replay.OP_FUSED_ELEM in seen_opcodes

        seen_opcodes.clear()
        for _ in range(5):
            _assert_same_bits(small_f32_dyn_scalar(a_s, b_s), ref_dyn)
        assert replay_ir._replay.OP_FUSED_ELEM in seen_opcodes

        seen_opcodes.clear()
        for _ in range(5):
            _assert_same_bits(large_f32(a_l, b_l, c_l), ref_large)
        assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes

        seen_opcodes.clear()
        for _ in range(5):
            _assert_same_bits(strided_f32(a_l, b_l, c_l), ref_strided)
        assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes

        seen_opcodes.clear()
        seen_array_scalars.clear()
        for _ in range(5):
            _assert_same_bits(layernorm_f32(x_ln, g_ln, b_ln), ref_ln)
        assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes
        assert any(seen_array_scalars), "expected LayerNorm to lower (M, 1) broadcast array-scalars"

        seen_opcodes.clear()
        for _ in range(5):
            _assert_same_bits(attention.block(x_att, params, heads), ref_att)
        assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes
    finally:
        replay_ir._replay.register_tape = orig_reg
        _cleanup()


def test_replay_inexact_math_fp_rollback_and_mode_switch_clears_tapes() -> None:
    """Inexact replay fuses math steps, rolls back on FP flags, and clears tapes on `inexact` toggle."""
    _skip_if_no_replay()
    _cleanup()

    def expr_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compound float64 math expression."""
        return a * np.cos(b + 0.5) + np.log(a + 1.0)

    def expr_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compound float32 math expression."""
        return np.float32(0.5) * a * (np.float32(1.0) + np.tanh(b))

    rng = np.random.default_rng(77)
    a64 = rng.uniform(0.5, 2.0, PROG_N)
    b64 = rng.uniform(-1.0, 1.0, PROG_N)
    a64_bad = a64.copy()
    a64_bad[PROG_N // 2] = -5.0
    a32 = rng.uniform(0.5, 2.0, PROG_N).astype(np.float32)
    b32 = rng.uniform(-1.0, 1.0, PROG_N).astype(np.float32)

    try:
        ref64_exact = expr_f64(a64, b64)
        ref32_exact = expr_f32(a32, b32)

        hotkernels.install(inexact=True)
        ref64_inexact = expr_f64(a64, b64)
        ref32_inexact = expr_f32(a32, b32)
        hotkernels.uninstall()

        seen_opcodes: list[int] = []
        orig_reg = replay_ir._replay.register_tape

        def _spy_register(code, spec):
            seen_opcodes.extend(op["opcode"] for op in spec["ops"])
            return orig_reg(code, spec)

        hotkernels.install(inexact=True, replay=True)
        replay_ir._replay.register_tape = _spy_register

        seen_opcodes.clear()
        for _ in range(5):
            _assert_same_bits(expr_f64(a64, b64), ref64_inexact)
            _assert_same_bits(expr_f32(a32, b32), ref32_inexact)
        assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes

        # FP flag rollback inside replayed inexact math program.
        fb_before = hotkernels.replay.stats()["fp_fallbacks"]
        with np.errstate(all="ignore", invalid="raise"):
            with pytest.raises(FloatingPointError):
                expr_f64(a64_bad, b64)
        assert hotkernels.replay.stats()["fp_fallbacks"] > fb_before

        # Switching to inexact=False clears compiled inexact tapes and restores NumPy bits.
        hotkernels.install(inexact=False, replay=True)
        for _ in range(5):
            _assert_same_bits(expr_f64(a64, b64), ref64_exact)
            _assert_same_bits(expr_f32(a32, b32), ref32_exact)
    finally:
        if "orig_reg" in locals():
            replay_ir._replay.register_tape = orig_reg
        _cleanup()
