# L1-tiled inexact math steps in `_fused` and `float32` fused kernels in PEP 523 replay

## Problem

Two fusion gaps remain after PRs #623 and #626:

1. Transcendental calls (`cos`, `sin`, `exp`, `log`, `tanh`, `cbrt`, `tan`, `log1p`, `arctan2`, `pow`, `hypot`) split fused expressions at every math operation. Even when `hotkernels.install(inexact=True)` installs clean-room SIMD math kernels, each math call writes its output to DRAM and misses `_fused`'s multi-core worker pool.
2. PEP 523 tape replay (`hotkernels/src/hotkernels/lazy/replay_ir.py` and `replay_opt.py`) skips all 42 `float32` fused kernels that PR #623 added to `_fused` and `fuse.py`.

For example, `a * np.cos(b + c * x)` currently runs `b + c * x` in a fused pass, writes a temporary array to DRAM, calls `np.cos`, writes another temporary array, and then multiplies by `a`. In `float32` code such as `attention.block`, `layer_norm` and `softmax` remain unfused under `hotkernels.install(replay=True)`.

## Exactness boundaries (`inexact=True` only)

Default execution (`inexact=False`) stays strictly bit-identical to NumPy. Inexact math steps are guarded by three independent layers:

1. **Separate planner libraries.** `LIBRARY` and `LIBRARY_F32` contain only exact fused kernels. `LIBRARY_INEXACT` and `LIBRARY_F32_INEXACT` add the math step entries on top of the exact kernels. `fuse.py` selects `_BY_TOP_INEXACT` / `_BY_TOP_F32_INEXACT` only when `inexact=True`.
2. **C runtime gate in `_fused`.** `_fused.c` tracks an atomic `g_inexact_enabled` flag (default `0`), controlled by `_fused.set_inexact(flag)` and read by `_fused.get_inexact()`. Every `fused_kernel` row carries an `is_inexact` flag, and every `compiled_program` records `has_inexact`. `exec_program_raw`, `fused_elementwise`, `fused_reduce_program`, `fused_async_submit_program`, and `fused_async_submit_reduce_program` return `DECLINED` whenever an inexact step is invoked while `g_inexact_enabled == 0`.
3. **Reader and replay tape gating.** `_core.c` gates math operations behind `f_inexact` (default `0`). Recipe caches (`_RECIPES` and `_seconds`) include `inexact` in their key. `hotkernels.install()` and `hotkernels.uninstall()` call `replay.clear()` whenever the `inexact` setting changes, and `replay_opt.py` never emits `OP_FUSED_ELEM` for an inexact step so execution always passes through `_fused`'s C gate.

For example, if a caller holds a `compiled_program` capsule that contains `cos_inexact_f64`, turns `inexact` off, and invokes `_fused.run_compiled`, `_fused` declines the call instead of executing the inexact kernel.

### Bit-for-bit parity with `hotkernels.install(inexact=True)`

When `inexact=True`, fused math steps invoke the exact same clean-room leaf assembly kernels that `hook_loop.c` calls for eager NumPy ufuncs. As a result, `fused + inexact=True` matches eager `hotkernels.install(inexact=True)` bit for bit.

For `np.power` / `**` on `float64`, the planner mirrors `hook_loop.c`:

- Literal exponent `2` / `2.0` lowers to the exact `Op.SQ` (`x * x`).
- Literal scalar exponents in `{-1.0, 0.0, 0.5, 1.0}` stay with NumPy's exact fast paths.
- Integer scalar exponents with `2 <= |k| <= 16` call `pow_int_inexact_f64`.
- All other finite, fractional, large, or array exponents call `pow_inexact_f64`.

## L1-tiled math step architecture

Rather than generating compound fused kernels for every arithmetic-plus-math combination, `_fused` runs existing clean-room SIMD math kernels directly on its 4,096-element L1 tile buffers. A single expression such as `a * np.cos(b + c * x)` compiles to a multi-step `_fused` program:

1. Step 0 computes `tmp = b + c * x` into an L1 tile buffer using `fuse_add_v_mul_v_v_f64`.
2. Step 1 computes `tmp = cos_inexact_f64(tmp)` in place on the same L1 tile buffer (all math kernels declare `alias="x"` or support in-place `out == x` / `out == y`).
3. Step 2 computes `out = a * tmp` using `fuse_mul_v_v_f64`.

Intermediates stay in L1 cache and `_fused`'s existing multi-core pool automatically parallelizes standalone and compound math calls above the parallel threshold.

### Included step entries

All 18 backing assembly kernels already exist and are judged under `kernels/`. Binary operations add thin vector-scalar and scalar-vector C wrappers in `hotkernels/src/hotkernels/_fused/_math_steps.h` so `np.arctan2(y, 1.0)`, `x ** 3`, and `np.hypot(x, s)` fuse without broadcasting scalar buffers.

| Dtype | Backing kernels (`kernels/`) | Step entries in `KERNELS[]` |
|---|---|---|
| `float64` (17 entries) | `cos_inexact_f64`, `sin_inexact_f64`, `exp_inexact_f64`, `log_inexact_f64`, `tanh_inexact_f64`, `cbrt_inexact_f64`, `tan_inexact_f64`, `log1p_inexact_f64` | 8 unary entries |
| `float64` (continued) | `atan2_inexact_f64`, `pow_inexact_f64`, `pow_int_inexact_f64`, `hypot_inexact_f64` | 3 vector-vector + 6 vector-scalar/scalar-vector wrappers (`fused_{atan2,pow,hypot}_{vs,sv}_inexact_f64`) |
| `float32` (8 entries) | `cos_inexact_f32`, `sin_inexact_f32`, `exp_inexact_f32`, `log_inexact_f32`, `tanh_inexact_f32` | 5 unary entries |
| `float32` (continued) | `arctan2_inexact_f32` | 1 vector-vector + 2 vector-scalar/scalar-vector wrappers (`fused_arctan2_{vs,sv}_inexact_f32`) |

`hotkernels/tools/generate.py` copies the 18 math kernel sources into `fused-kernel-set/<arch>/sources/`, appends the 25 entries after the 125 exact kernels (preserving exact indices `0..124`), marks them `"inexact": true` in `fused_kernels.json`, and includes `_math_steps.h` in the generated `_fused_kernels.h`. `prototypes/lazy/build_fused.py` mirrors the same build steps.

`worth_alone` in both `fuse.py` and `_core.c` accepts `INEXACT_OPS` when `inexact=True` so standalone math calls at or above `MIN_ELEMENTS` also run through `_fused` and gain multi-core scaling.

## Floating-point flag checking

Each math operation declares its exact raisable exception set in `_OP_EXCEPTIONS`:

| Operation | Exceptions in `_OP_EXCEPTIONS` |
|---|---|
| `cos`, `sin`, `cbrt`, `tan`, `arctan2` | `invalid`, `under` |
| `exp` | `invalid`, `over`, `under` |
| `log` | `invalid`, `divide` |
| `log1p` | `invalid`, `divide`, `under` |
| `tanh` | none (integer-masked pre-FP, matches NumPy) |
| `pow` | `invalid`, `divide`, `over`, `under` |
| `hypot` | `invalid`, `over`, `under` |

Single-threaded execution checks `hw_flags_read()` after each program or guarded block. Multi-threaded execution OR-reduces hardware FP flags from all workers in `hk_pool_dispatch`. Guarded in-place writes commit block by block and replay the untouched suffix via `_replay_tail` when a watched exception fires. Inside PEP 523 replay, `_replay_exec.c` accumulates `prog_flags` returned by `exec_program_raw` and rolls back the full tape whenever a flag in `err_mask` is set.

For example, `np.log(x) + y` with a negative value in `x` under `np.errstate(invalid="raise")` raises `FloatingPointError` and leaves any in-place destination untouched.

## PEP 523 replay `float32` lowering

Wiring the 42 exact `float32` fused kernels (and the 8 `float32` inexact math entries when `inexact=True`) into replay requires five coordinated changes:

1. **Kernel table (`replay_ir.py`).** `_fused_table()` retains all kernels and stores `(capsule, vectors, scalars, reduces, is_f32, is_inexact)`.
2. **Float scalar ABI (`_replay_internal.h`, `_replay_kernels.c`, `_replay_exec.c`).** `replay_dispatch_fused_elem_f32` invokes `float32` kernels with `float` scalar arguments (`s0..s1` on ARM64, `xmm0..xmm1` on x86-64). Both `OP_FUSED_ELEM` and `OP_FUSED_PROGRAM` read dynamic scalar slots through `scalar_as_double(&scalars[slot])` instead of assuming `.u.d`, so `float32` and integer `ScalarVal` slots convert accurately.
3. **Typed layout and scratch rules (`replay_opt.py`).** `_is_float_buf`, `_is_c_contiguous_typed`, `_is_same_contig_typed`, and `_fused_program_layout_ok` take the element width (`4` for `float32`, `8` for `float64`) instead of hardcoding `8`. Shifted-alias scratch buffers use the output's typenum and byte strides. `OP_FUSED_ELEM` verifies matching `is_f32`, excludes `is_inexact`, and excludes array-scalars (`scalar_kinds == 2`).
4. **Array-scalar operands (`scalar_kinds == 2`).** When `fuse.plan_for_outer` classifies a per-row broadcast input such as `(tokens, 1)` `mean` or `sqrt(variance + eps)` as a scalar source, `replay_opt.py` encodes it as `scalar_kinds = 2` with its tape buffer slot. That slot is appended to `prog_op["in_bufs"]` for DCE/liveness tracking and rewritten by `_remap_op_bufs` during scratch reuse.
5. **Same-shape inlining guard (`replay_opt.py`).** `_can_inline` requires the producer's shape to match the consumer's output shape, preventing a broadcast `(tokens, 1)` intermediate in `layer_norm` or `softmax` from being inlined into a `(tokens, width)` expression.

## Native timings

### ARM64 (Apple M1 Pro, macOS, system allocator, quickest of 5 alternating runs)

Problem sizes: `attention` (256 tokens of width 256, 4 heads, 4 blocks), `veros_isoneutral` (`204 × 204 × 26`), `pvlib_solar` (1,051,200 timestamps), `skimage_delta_e` (two `1,024 × 1,024` images), `astropy_models` (`1,024 × 1,024`, 12 sources).

`fusion_time --size large --inexact` (`threads=1`, PEP 523 replay enabled; fused matches `install(inexact=True)` bit for bit):

| Program | NumPy ms | Installed ms | Lazy ms | Fused ms | vs NumPy | vs Inst. | Lazy MB | Fused MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `attention` | 29.62 | 15.83 | 15.72 | 13.52 | 2.19x | 1.17x | 174.7 | 106.8 |
| `veros_isoneutral` | 224.43 | 220.48 | 222.20 | 172.59 | 1.30x | 1.28x | 3,230.5 | 653.4 |
| `pvlib_solar` | 2,063.78 | 1,582.02 | 1,569.91 | 1,273.14 | 1.62x | 1.24x | 18,532.7 | 987.1 |
| `skimage_delta_e` | 292.29 | 170.59 | 174.19 | 171.30 | 1.71x | 1.00x | 1,129.9 | 270.6 |
| `astropy_models` | 155.04 | 116.40 | 117.09 | 108.54 | 1.43x | 1.07x | 1,543.5 | 67.1 |

Inexact math steps invoked inside L1 tiles across those five runs: `cos_inexact_f64` (276), `sin_inexact_f64` (78), `fused_pow_vs_inexact_f64` (38), `tanh_inexact_f64` (20), `exp_inexact_f64` (13), `atan2_inexact_f64` (4), `tan_inexact_f64` (3), `cbrt_inexact_f64` (2), `hypot_inexact_f64` (2), plus `fuse_add_v_div_mul_v_sub_v_s_s_f32` (1) in `attention`.

`fusion_time --size large --inexact --threads 4` (PEP 523 replay enabled):

| Program | NumPy ms | Installed ms | Lazy ms | Fused ms | vs NumPy | vs Inst. |
|---|---:|---:|---:|---:|---:|---:|
| `attention` | 30.70 | 14.04 | 16.57 | 10.38 | 2.96x | 1.35x |
| `veros_isoneutral` | 229.47 | 191.68 | 213.00 | 106.43 | 2.16x | 1.80x |
| `pvlib_solar` | 2,138.75 | 954.91 | 1,228.23 | 395.89 | 5.40x | 2.41x |
| `skimage_delta_e` | 303.93 | 123.17 | 132.57 | 116.73 | 2.60x | 1.06x |
| `astropy_models` | 152.81 | 71.73 | 82.58 | 46.70 | 3.27x | 1.54x |

Exact `attention` (`inexact=False`, bit-identical to NumPy):
- `fusion_time --size large --program attention`: NumPy 31.39 ms, Installed 30.61 ms, Lazy 31.36 ms, Fused 28.64 ms (1.10x vs NumPy, 1.07x vs Installed; 174.7 MB → 140.3 MB written).
- Eager `hotkernels.install(replay=True)` (quickest of 15 runs): NumPy 29.12 ms, Replay 26.65 ms (1.09x vs NumPy, 69 replay hits, 3 tapes compiled, bit-exact).

### x86-64 (Linux)

Correctness on x86-64 is verified by GitHub Actions CI. Native x86-64 `fusion_time` timings are not yet recorded.
