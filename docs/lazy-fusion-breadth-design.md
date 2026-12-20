# Lazy layer: float32 fusion, strided-channel tiles, and exact `floor` / `x % 1.0`

This note specifies three extensions to the lazy layer's expression fusion prototype (`prototypes/lazy/`) to address the gaps tracked in issue #581:

1. Generate and dispatch `float32` fused kernels alongside `float64`.
2. Accelerate strided and interleaved channel layouts (`lab[..., 0]`, `AB[:, j]`, `Y[::8]`, `arr[..., i, np.newaxis]`) inside 4,096-element L1 tiles in `_fused.c`.
3. Add bit-exact `floor` and `frac` (`x % 1.0` as `x - np.floor(x)`) operations across `laws.py`, `make_kernel.py`, `fuse.py`, and `_core.c`.

All changes stay inside `prototypes/lazy/`, `docs/`, and `tests/`. Every path preserves bit-exact parity with NumPy on both ARM64 (Apple Silicon, NEON) and x86-64 (Linux, AVX2).

## 1. `float32` fused kernels

### Kernel generation (`make_kernel.py` and `build_fused.py`)

Previously, all 81 fused kernels in `prototypes/lazy/kernels/` operated on `float64` only. `make_kernel.py` and its four templates (`kernel_spec.py.j2`, `kernel_naive.c.j2`, `kernel_arm64.s.j2`, `kernel_x86_64.s.j2`) are parameterized by element type:

| Property | `f64` | `f32` |
|---|---|---|
| Name suffix | `_f64` | `_f32` |
| Elements per loop block (`BLOCK`) | 8 (64 bytes) | 16 (64 bytes) |
| Element size / shift | 8 bytes / `lsl #3` | 4 bytes / `lsl #2` |
| C type / NumPy dtype | `double` / `np.float64` | `float` / `np.float32` |
| ARM64 vector / scalar | `vN.2d` / `dN` / `ldp q` | `vN.4s` / `sN` / `ldp q` |
| x86-64 vector / scalar | `ymmN` / `xmmN` / `vmovupd` / `vmovsd` | `ymmN` / `xmmN` / `vmovups` / `vmovss` |
| x86-64 instruction suffix | `*pd` / `*sd` | `*ps` / `*ss` |
| Sign / magnitude masks | `0x8000000000000000` / `0x7fffffffffffffff` | `0x80000000` / `0x7fffffff` |
| Trial `HUGE` / `TINY` | `1e300` / `1e-310` | `1e35` / `1e-40` |

For example, `make_kernel.py "add(V0,mul(S0,V1))" --dtype f32` produces `fuse_add_v_mul_s_v_f32`, which computes 16 `float32` elements per iteration using four NEON `.4s` registers on ARM64 or two AVX `.8s` (`ymm`) registers on x86-64. Every load of a block precedes its store, and remainders of 1 to 15 elements use an overlapping final block (or a scalar tail when length < 16).

`build_fused.py` accepts `ELEMENT_TYPES = ("f64", "f32")` and emits an `is_f32` field in `KERNELS[]` via `fused_kernels.h.j2`. `parse_program_steps` in `_fused.c` requires every step of one program to share the same `is_f32` flag.

### C ABI and runtime dispatch (`_fused.c`)

`float` scalar arguments are passed in the low 32 bits of floating-point registers (`s0..s7` on ARM64, `xmm0..xmm7` on x86-64), distinct from `double`. `_fused.c` adds an `elementwise_kernel_f32` function pointer typedef and dispatches through a helper `call_kernel_step(...)` that casts `double` scalar values to `float` only when `is_f32` is true.

All internal layout helpers (`read_array_raw`, `joins`, `disjoint_columns`, `extent`), scratch indexing (`slot_bytes = block * elem`), flat/spanned/runs/parallel walks, and `async_submit_program` are parameterized by `elem = is_f32 ? 4 : 8` and `kblock = is_f32 ? 16 : 8`. `PyArray_TYPE(arr)` is checked against `NPY_FLOAT` for `f32` programs and `NPY_DOUBLE` for `f64` programs.

### Shape selection

`SHAPES_F32` in `make_kernel.py` includes:
- All 20 single-operation `f32` shapes (`add`, `sub`, `mul`, `div` vector/scalar forms, `neg`, `abs`, `sqrt`, `sq`, `floor`, `frac`, `max`, `min` vector/scalar forms).
- Compound shapes prioritizing ML and attention/LayerNorm/Adam workloads:
  - LayerNorm: `add(V0,div(mul(V1,sub(V2,S0)),S1))`, `div(mul(V0,sub(V1,S0)),S1)`, `div(sub(V0,S0),S1)`
  - Normalization and division: `div(sub(V0,V1),S0)`, `div(sub(V0,V1),V2)`
  - Affine and FMA-like trees (unfused, preserving IEEE rounding): `add(V0,mul(S0,V1))`, `sub(V0,mul(S0,V1))`, `add(V0,mul(V1,V2))`, `sub(V0,mul(V1,V2))`, `add(V0,add(V1,V2))`, `add(mul(S0,V0),mul(S1,V1))`, `add(mul(S0,V0),mul(S1,sq(V1)))`
  - Adam update: `sub(V0,div(mul(S0,V1),add(S1,sqrt(V2))))`
  - Common ML/stencil combinations: `mul(S0,add(V0,V1))`, `mul(V0,add(S0,V1))`, `mul(S0,add(S1,V0))`, `mul(V0,mul(S0,V1))`, `mul(V0,sub(V1,V2))`, `add(S0,mul(S1,V0))`, `add(sq(V0),sq(V1))`, `sqrt(add(sq(V0),sq(V1)))`, `max(S0,min(S1,V0))`

### NEP-50 scalar and dtype rules (`fuse.py`, `_core.c`, `array.py`)

Under NumPy 2 (NEP 50), a `float32` array keeps `float32` only for:
- Python `float` scalars (cast to `float32`; finite values bounded by `FLT_MAX` so no cast overflow occurs inside fusion).
- Python `int` scalars within `[-2^24, 2^24]`.
- `np.float32` scalars.
- Small whole-number scalars `np.bool_`, `np.int8`, `np.uint8`, `np.int16`, `np.uint16` (not `int32`/`int64`/`float64`, which promote `float32` to `float64`).

`fuse.py` keeps `LIBRARY` / `_BY_TOP` for `float64` and adds `LIBRARY_F32` / `_BY_TOP_F32` for `float32`. Recipe cache keys (`_RECIPES`, `_seconds`) include `expression.root.dtype`. `_Group` records `dtype` so `_into_new` allocates `np.empty(shape, dtype=self.dtype)` and `_lendable` checks `memory.dtype == self.dtype`.

`np.radians` and `np.degrees` (`SCALED`) remain `float64`-only because `np.degrees(x)` on `float32` does not match `x * np.float32(180.0 / np.pi)` bit for bit. `selected_by` (`where(le(...))`) remains `float64`-only until `f32` comparison/where kernels exist.

## 2. Strided and interleaved channel layouts

### Squeezing size-1 axes (`_fused.c`)

Expressions like `mpl_hillshade`'s normal-length calculation write `sum_sq += arr[..., i, np.newaxis] ** 2`, producing shape `(2048, 2048, 1)` with strides `(49152, 24, 0)`. Previously, `exec_program_raw` treated the trailing size-1 axis as the row length and declined.

After `walk_order_raw` and `read_array_raw` validate the layout, `exec_program_raw` compacts out axes with `shape[axis] == 1` whenever at least one non-1 axis remains and every scalar-array operand keeps `strides[new_dim - 1] == 0`. `reads[place].stepped` is recomputed for the new innermost axis. If a guarded walk faults after committing earlier blocks, `fault->index` is expanded back to the original dimensionality with `0` at each squeezed axis.

### L1-tiled gather/scatter and channel-group deinterleaving (`_fused.c`)

Inside `program_flat` and `flat_par_job`, non-contiguous operands are gathered into 4,096-element L1 buffers:
- Dedicated `gather_run_f64` / `gather_run_f32` and `scatter_run_f64` / `scatter_run_f32` handle `step == elem` (`memcpy`), `step == 0` (fill), constant strides `2*elem`, `3*elem`, `4*elem`, and general strides (4x-unrolled).
- On ARM64, constant-stride `2*elem`, `3*elem`, and `4*elem` gathers use NEON `vld2q`, `vld3q`, and `vld4q` strictly while `each + 2 < count` (`f64`) or `each + 4 < count` (`f32`), followed by an exact scalar tail so zero bytes past `from + (count - 1) * step` are ever accessed.
- **Channel groups:** when 2 to 4 gathered operands share identical `inner_of`, `width_of`, `strides`, inner stride `k * elem` (`k` in `{2, 3, 4}`), and distinct offsets in `0..k-1` from a common base pointer, one sequential pass deinterleaves all channels of the group into their L1 tile buffers together. For example, `500.0 * (arr[..., 0] - arr[..., 1])` on an RGB image reads each 3-channel pixel once instead of making two separate strided passes.

### Stream counting and disjoint-channel aliasing (`fuse.py`, `_fused.c`)

`_copies(operands, shape)` ignores trailing size-1 axes that match `shape` and counts a co-located group of `k` interleaved channels as one stream rather than `k` streams. This keeps the existing `walk-gathered` profitability threshold intact for unrelated columns (`(t[:, 1] - t[:, 2]) * o[:, 0]` remains 2 streams for 2 operations and is declined) while allowing expressions on interleaved channels of one image (such as `500.0 * (x - y)`).

`disjoint_columns` in both `fuse.py` and `_fused.c` also recognizes disjoint interleaved channels: identical positive strides with inner stride `>= 2 * elem`, all outer strides divisible by that stride, and `(second.data - first.data) mod stride` in `[elem, stride - elem]`. This lets writes like `arr[..., 0] = 500.0 * (arr[..., 1] - arr[..., 2])` execute without false overlap rejection.

## 3. Exact `floor` and `x % 1.0` lowering

`docs/lazy-inexact-design.md` proved over 100 million values that `x % 1.0` and `x - np.floor(x)` agree bit for bit on `float64`. The same holds for `float32`: for finite non-integer values, `fmod(x, 1.0) + (x < 0 ? 1.0 : 0.0)` equals `x - floor(x)` rounded once; integers and signed zeros yield `+0.0`; infinities yield invalid NaN; NaNs propagate.

- **Operations:** `make_kernel.py` adds `floor` (`frintm` on ARM64; `vroundpd`/`vroundsd` or `vroundps`/`vroundss` with imm8=9 on x86-64; `__builtin_floor` / `__builtin_floorf` in C) and `frac` (reserving one scratch register on both architectures to compute `frintm`/`vround*` followed by `fsub`/`vsub*`; `x - __builtin_floor(x)` in C).
- **Laws:** `laws.py` adds `Table.MOD_ONE_DIVISORS` and two `Kind.READING` laws: `mod-one` (`x % 1`) and `mod-one-float` (`x % 1.0`).
- **Lowering:** `fuse.py` and `_core.c` add `Op.FLOOR` and `Op.FRAC`. `operation_of` lowers `np.remainder(x, d)` / `x % d` for `d` in `MOD_ONE_DIVISORS` to `(Op.FRAC, (x,))`. When a program explicitly writes `x - np.floor(x)` on a single-use `floor` node, `_Finder._operation` folds `sub(Leaf, floor(Leaf))` into `Term(Op.FRAC, (x,), node, extra=(floor_node,))` and tracks `term.extra` in group members, covered nodes, and errstate collection.
- **Standalone execution:** `worth_alone` accepts `Op.FRAC` for `Result.ARRAY` so `grid % 1` (such as `perlin_noise`'s transposed `(2048, 2048, 2)` grid) dispatches directly to `fuse_frac_v_f64` instead of falling back to NumPy's `remainder` loop.

## Verification and native timings

### Correctness checks

- All 44 new kernels (`fuse_floor_v_f64`, `fuse_frac_v_f64`, and 42 `fuse_*_f32` kernels) pass `uv run judge check <name> --unlocked` natively on both ARM64 (Apple Silicon, NEON) and x86-64 (Linux, AVX2, including `vroundpd`/`vroundsd`/`vroundps`/`vroundss`).
- All 488 tests in `tests/test_lazy_fusion_breadth.py` pass on ARM64 covering `float32` single and compound ops, NEP-50 scalar boundaries, `np.degrees`/`np.radians` rules, in-place writes, overlap handling, fault replay, 2/3/4-channel interleaved gather/scatter across lengths 1..65 and tile edges, trailing size-1 axis squeezing, disjoint channel aliasing, `floor`/`x % 1.0`/`x - np.floor(x)` lowering, `errstate` preservation, and Python/C reader parity.
- Existing lazy prototype tests pass with `test_other_element_types_are_not_fused` updated to reflect `float32` fusion (integers and mixed `float64`/`float32` stay unfused) and `test_a_kernel_written_from_its_shape_is_called_for_it_and_gives_numpys_bits` updated to allow standalone `frac(V0)`.

### Native codebase workloads (large size, quickest of 5 runs, `hotkernels.install()` active)

**ARM64 (macOS, Apple Silicon, system allocator):**

| Program | NumPy ms | Installed ms | Lazy ms | Fused ms | vs Lazy | vs NumPy | vs Inst. | Given up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `perlin_noise` | 1125.88 | 426.51 | 430.46 | 197.15 | 2.18x | 5.71x | 2.16x | 0 |
| `dlfs_convnet` | 594.91 | 512.83 | 552.23 | 594.08 | 0.93x | 1.00x | 0.86x | 32 |
| `mpl_hillshade` | 201.10 | 185.60 | 190.60 | 183.25 | 1.04x | 1.10x | 1.01x | 0 |
| `pvlib_solar` | 2168.74 | 2111.30 | 2099.80 | 1890.79 | 1.11x | 1.15x | 1.12x | 0 |
| `skimage_delta_e` | 294.03 | 229.39 | 231.71 | 228.06 | 1.02x | 1.29x | 1.01x | 0 |
| `sklearn_mlp` | 136.08 | 122.37 | 170.05 | 139.78 | 1.22x | 0.97x | 0.88x | 2 |
| `salib_sobol` | 366.95 | 287.29 | 324.26 | 284.42 | 1.14x | 1.29x | 1.01x | 15 |
| `prysm_zernike` | 281.32 | 283.11 | 247.30 | 240.98 | 1.03x | 1.17x | 1.17x | 14 |
| `astropy_models` | 156.73 | 153.77 | 152.89 | 139.16 | 1.10x | 1.13x | 1.10x | 0 |
| `speech_mfcc` | 42.56 | 43.44 | 48.50 | 48.49 | 1.00x | 0.88x | 0.90x | 0 |
| `attention` | 29.16 | 29.79 | 29.19 | 26.82 | 1.09x | 1.09x | 1.11x | 0 |

**x86-64 (Linux, pages given back):**

| Program | NumPy ms | Installed ms | Lazy ms | Fused ms | vs Lazy | vs NumPy | vs Inst. | Given up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `perlin_noise` | 2429.66 | 1552.65 | 1379.54 | 363.05 | 3.80x | 6.69x | 4.28x | 0 |
| `dlfs_convnet` | 822.89 | 733.22 | 754.07 | 818.96 | 0.92x | 1.00x | 0.90x | 32 |
| `mpl_hillshade` | 302.99 | 300.11 | 300.52 | 249.26 | 1.21x | 1.22x | 1.20x | 0 |
| `pvlib_solar` | 2881.96 | 2831.91 | 2482.04 | 2229.67 | 1.11x | 1.29x | 1.27x | 0 |
| `skimage_delta_e` | 406.80 | 395.94 | 363.87 | 350.09 | 1.04x | 1.16x | 1.13x | 0 |
| `sklearn_mlp` | 163.18 | 151.62 | 209.45 | 158.63 | 1.32x | 1.03x | 0.96x | 2 |
| `salib_sobol` | 784.69 | 566.61 | 600.76 | 411.51 | 1.46x | 1.91x | 1.38x | 15 |
| `prysm_zernike` | 422.75 | 426.85 | 360.31 | 317.79 | 1.13x | 1.33x | 1.34x | 14 |
| `astropy_models` | 205.24 | 205.17 | 157.46 | 144.69 | 1.09x | 1.42x | 1.42x | 0 |
| `speech_mfcc` | 68.75 | 67.26 | 67.52 | 59.03 | 1.14x | 1.16x | 1.14x | 0 |
| `attention` | 48.07 | 47.63 | 40.26 | 38.89 | 1.04x | 1.24x | 1.22x | 0 |

Key effects measured against `main` on ARM64:
- `perlin_noise` runs `fuse_frac_v_f64` 5 times (once per octave), moving from 228.17 ms (5.08x vs NumPy) to 197.15 ms (5.71x vs NumPy).
- `mpl_hillshade` drops from 1 given-up group to 0 and writes 134.3 MB less (771.8 MB down to 637.5 MB).
- `attention` fires `fuse_add_v_div_mul_v_sub_v_s_s_f32` inside its `float32` LayerNorm block.
- `skimage_delta_e` stays at 0 given-up groups (228.06 ms vs 231.48 ms on `main`).
- `dlfs_convnet`'s 32 given-up groups and `salib_sobol`'s 15 given-up groups are unchanged from `main` (unrelated columns stay declined under `walk-gathered`).

### Native `float32` and `mod 1.0` microbenchmarks (4,000,000 elements, minimum of 15 runs)

| Expression | ARM64 NumPy ms | ARM64 Fused ms | ARM64 Speedup | x86-64 NumPy ms | x86-64 Fused ms | x86-64 Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `f32_layernorm` | 2.00 | 1.44 | 1.39x | 4.66 | 2.29 | 2.04x |
| `f32_adam_step` | 3.18 | 2.09 | 1.52x | 5.52 | 2.70 | 2.05x |
| `f32_adam_v` | 1.95 | 0.78 | 2.49x | 4.81 | 1.47 | 3.26x |
| `f32_affine` | 1.43 | 0.71 | 2.03x | 3.77 | 1.44 | 2.62x |
| `f32_floor` | 0.49 | 0.54 | 0.90x | 0.91 | 1.06 | 0.86x |
| `f32_mod_one` | 46.95 | 0.59 | 79.34x | 44.53 | 1.08 | 41.28x |
| `f64_mod_one` | 48.03 | 0.94 | 51.07x | 44.50 | 2.41 | 18.43x |

`f32_floor` is not marked `worth_alone`, so single-operation `np.floor` calls stay on NumPy; the kernel is used only inside compound expressions.
