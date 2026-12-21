# Routing Bitmask and compressed operations through PEP 523 loop replay

This document defines how `hotkernels._replay` executes 1-bit packed boolean masks (`BUF_BITMASK`) and dynamic-length compaction loops inside the C tape VM ([issue 633](https://github.com/sofeikov/hotkernels/issues/633)). It builds on [lazy-compressed-design.md](lazy-compressed-design.md), [lazy-pep523-replay-design.md](lazy-pep523-replay-design.md), [lazy-loop-design.md](lazy-loop-design.md), and [lazy-replay-packaging-design.md](lazy-replay-packaging-design.md).

## Problem

In [lazy-compressed-design.md](lazy-compressed-design.md), 1-bit `Bitmask` execution speeds up raw range and compress microbenchmarks by 1.6x to 14.3x. On loop-shaped workloads, per-iteration Python graph planning and dispatch eat those gains:

- **`azimint_naive`** (`N = 200,000` elements, `npt = 1,000` bins) runs `res[i] = data[(r1 <= radius) & (radius < r2)].mean()` in a loop. Lazy mode triggers 1,000 per-bin `compute()` calls. Pure C range plus compress takes about 32 ms on Apple M1 Pro, while Python planning and dispatch add about 35 ms. On Intel Core i5-14600KF, the 1.6 MB arrays stay in L2/L3 cache, so Python overhead makes packed `Bitmask` slower than dense `hotkernels` (`66.62 ms` vs `41.02 ms`, `0.62x`).
- **`mandelbrot2`** (`950 x 950`, `itermax = 80`) updates active points with `Z = Z * Z + C`, `I = abs(Z) > horizon`, scatters escaped points into `N_` and `Z_`, inverts `I`, and compacts `Z`, `Xi`, `Yi`, and `C`. Per-step mask planning and repeated allocations cause packed mode to regress (`0.94x` on M1 Pro, `0.86x` on i5-14600KF).

## Design

### Overview

```mermaid
flowchart TD
    F["Python function with mask / compaction loop"] --> H["PEP 523 frame hook (_replay.c)"]
    H --> T["Dual-execution tracer (replay_tracer.py, replay_array.py)"]
    T --> O["Optimizer: _lower_bitmasks (replay_opt.py)"]
    O --> C["C tape VM (_replay_exec.c)"]
    C --> B["Shared SIMD _bitmask.c static library"]
```

1. **Shared SIMD library:** `hotkernels/meson.build` extracts `_bitmask.c` into a PIC static library (`bitmask_kernels`) linked by both `_fused` and `_replay`. `prototypes/lazy/build_replay.py` compiles `_bitmask.c` into `_replay` directly. No mask kernel code is duplicated.
2. **Packed `BUF_BITMASK` buffer slots:** A `BUF_BITMASK` slot holds `ceil(capacity / 64)` `uint64_t` words (64-byte aligned, LSB-first bit order, trailing padding bits always zero). It lives inside `Tape.scratch_arena` and is never promoted to per-call `BUF_LARGE_SCRATCH`.
   - Concrete example: a 200,000-element mask takes `3,125 * 8 = 25,000` bytes (25 KB) instead of 200,000 bytes.
3. **Dynamic active length (`len_dyn_idx`):** A 1D C-contiguous buffer adds `BufSpec.len_dyn_idx` (`-1` for static buffers). When non-negative, `dyn[len_dyn_idx]` holds the runtime element count `L` with `0 <= L <= capacity`.
   - Concrete example: in `mandelbrot2`, `Z` has static capacity `902,500`, and `dyn[len_dyn_idx]` shrinks from `902,500` to `224,360` across iterations. Every ufunc, comparison, compress, and scatter reads only the first `L` elements.

### VM opcodes and specializations

All new opcodes are registered in `replay_ir.py` `OP_SPECS` with `dep_known=False`, so `dependences.py` conservatively classifies bitmask and compaction loops as `unknown` (sequential C replay).

| Opcode | Purpose |
|---|---|
| `OP_DYN_TO_SCALAR` | Evaluate an affine expression over `dyn_ints` and cast to a typed scalar slot (for example, `i + 1` in `N_[Xi[I], Yi[I]] = i + 1`). |
| `OP_COPY_DYN` | Copy one dynamic length slot to another (`dyn[out] = dyn[dyn_idx]`) for loop-carried lengths. |
| `OP_LOOP_BREAK_IF_ZERO` | Exit the enclosing loop when `dyn[dyn_idx] == 0` (`if not len(Z): break`). |
| `OP_MGRID_2D` | Fill a 2D `int64` grid coordinate buffer (`Xi` or `Yi` in `np.mgrid[0:xn, 0:yn]`). |
| `OP_SCATTER_2D` | Write a scalar or 1D array to `dst[row_idx, col_idx]` after bounds-checking all indices. |
| `OP_BM_PACK` / `OP_BM_UNPACK` | Convert between dense `bool` bytes and packed 1-bit `BUF_BITMASK` words. |
| `OP_BM_CMP_SCALAR` | Compare a contiguous `f64`, `f32`, `i64`, or `i32` array against a scalar constant or dynamic scalar slot into `BUF_BITMASK`. |
| `OP_BM_CMP_ARRAY` | Compare two contiguous arrays of the same dtype into `BUF_BITMASK`. |
| `OP_BM_CMP_RANGE` | Fused range compare `(x op1 c1) <combine> (x op2 c2)` directly into `BUF_BITMASK`. |
| `OP_BM_UNARY_PRED` | Pure bit-test `isfinite`, `isnan`, or `isinf` on `f64`/`f32` into `BUF_BITMASK`. |
| `OP_BM_BINOP` / `OP_BM_NOT` | Word-level `&`, `|`, `^`, and `~` (with tail masking) on `BUF_BITMASK`. |
| `OP_BM_REDUCE` | `count_nonzero` (`int64`), `any` (`bool`), or `all` (`bool`) on `BUF_BITMASK`. |
| `OP_BM_NONZERO` | Emit `int64` indices of set bits into a dynamic-length buffer and store count in `dyn[dyn_idx]`. |
| `OP_BM_COMPRESS` | Compact a 1D contiguous buffer by `BUF_BITMASK` (supports in-place compaction `src == dst`) and store count in `dyn[dyn_idx]`. |
| `OP_BM_WHERE` | Select between two arrays/scalars using `BUF_BITMASK` (1, 4, 8, and 16-byte elements). |
| `OP_BM_MASKFILL` | Fill masked slots of a target buffer with a scalar, full array, or compressed array (1, 4, 8, and 16-byte elements). |
| `OP_BM_SCATTER_2D` | Fused masked 2D scatter `dst[row_src[mask], col_src[mask]] = val_or_src[mask]` without materializing compressed index arrays. |

Elementwise `OP_UFUNC_UNARY`, `OP_UFUNC_BINARY`, and `OP_REDUCE` also gain dynamic-length fast kinds (`FAST_UNARY_DYN_CONTIG`, `FAST_BIN_DYN_CONTIG`, `FAST_BIN_DYN_SCALAR_L`, `FAST_BIN_DYN_SCALAR_R`, `FAST_RED_DYN_ALL`) that read `L = buf_active_nelems(t, buf)` per iteration.

### Optimizer pass: `_lower_bitmasks`

`_lower_bitmasks` runs in `replay_opt.py` *after* `_fuse_elementwise_dags`, so register fusion keeps priority on single-use `np.where(x > c, a, b)`. It applies four rewrites:

1. **Bool-to-bitmask lowering:** Eligible contiguous `NPY_BOOL` `BUF_SCRATCH` buffers (not viewed, not input, not output) become `BUF_BITMASK`. Comparisons (including flipped `c <= x` rewritten as `x >= c`), unary FP predicates, bitwise/logical ops, `np.logical_not(I, I)`, bool `sum`/`count_nonzero`, `any`, `all`, `nonzero`/`flatnonzero`, `compress`, `where`, and masked `setitem` lower to `OP_BM_*`. Boundaries insert `OP_BM_PACK` or `OP_BM_UNPACK` only where dense bytes are required.
2. **Range-compare fusion:** Inside straight-line segments, `m1 = (x op1 c1)`, `m2 = (x op2 c2)`, `m3 = m1 <op> m2` (with single-use `m1`/`m2` and no intervening writes to `x`, `c1`, `c2`, `m1`, or `m2`) fuse into a single `OP_BM_CMP_RANGE`.
   - Concrete example: `azimint_naive`'s `(r1 <= radius) & (radius < r2)` becomes one `OP_BM_CMP_RANGE` over `radius` reading dynamic scalar slots `r1` and `r2`.
3. **Masked 2D scatter fusion:** `OP_SCATTER_2D` whose `row_c`, `col_c`, and optional array `val_c` are all `OP_BM_COMPRESS` calls over the same unmodified `BUF_BITMASK` (with no aliasing to `dst`) fuses into `OP_BM_SCATTER_2D`.
   - Concrete example: `mandelbrot2`'s `N_[Xi[I], Yi[I]] = i + 1` and `Z_[Xi[I], Yi[I]] = Z[I]` iterate directly over the set bits of `I` without allocating or writing compressed `Xi[I]`, `Yi[I]`, or `Z[I]`.
4. **In-place loop compaction folding:** Inside a loop body ending with `OP_ROTATE`, a 2-cycle swap `(canon, next)` where `next` is written only by one `OP_BM_COMPRESS(canon, mask -> next)` (with `mask != canon`, no read/write of `canon` after it, no read of `next` before `OP_ROTATE`, and neither viewed or returned) rewrites to in-place `OP_BM_COMPRESS(canon, mask -> canon)` and drops the swap from `OP_ROTATE`.
   - Concrete example: `mandelbrot2` compacts `Z`, `Xi`, `Yi`, and `C` in place over their surviving active prefix, avoiding four extra full-size ping-pong buffers and copying only non-matching words.

### Counted-loop capture for dynamic-length compaction

1. **Peeling iteration 0:** Iteration 0 maps static initial buffers (`capacity = xn * yn`) to dynamic-length buffers (`len_dyn_idx >= 0`). Iteration 1 records the steady-state dynamic-to-dynamic loop body, pairing carried locals as 2-cycle ping-pong rotations (`canon <-> next`) plus `OP_COPY_DYN` for carried active lengths.
2. **Sound early-exit capture (`if not len(Z): break`):** During tracing, `len` is shadowed (when not already in `f_globals`) to return `_TracedLen` for dynamic-length `TracedArray`s. `_TracedLen.__bool__` inspects the caller bytecode at `f_lasti` and emits `OP_LOOP_BREAK_IF_ZERO` only when the false branch jumps directly to the enclosing `FOR_ITER` loop's exit (`END_FOR` or the instruction after it, with only `POP_TOP` cleanup). Any other branch (such as `return`) or a zero length during tracing fails loop capture cleanly.
3. **Same-mask length sharing:** Bool `TracedArray` caches `(mutation_epoch, len_dyn_idx)` so consecutive `Xi[I]`, `Yi[I]`, `Z[I]`, and `C[I]` on the same unmodified mask share one dynamic length slot.

### Bit-exactness and transactional safety

- **In-place `bm_compress`:** When `src == dst` and a full 64-element word has `bits == ~0ULL`, `bm_compress` skips copying if `pos == base` and uses `memmove` otherwise. The generic itemsize tail also uses `memmove`.
- **Empty reductions:** `RED_MEAN`, `RED_MAX`, and `RED_MIN` on `L == 0` trigger `runtime_fallback` before committing any output, so NumPy emits the exact `RuntimeWarning: Mean of empty slice` and returns `nan` (or raises `ValueError` for `min`/`max`).
- **Bounds and aliasing:** `OP_SCATTER_2D` checks all `(r, c)` indices before writing; `OP_BM_SCATTER_2D` checks every set-bit coordinate and rolls back via shadow copies on out-of-bounds. `OP_BM_MASKFILL(BM_VAL_COMPRESSED)` verifies the compressed array's active length equals `bm_count(mask, n)`.
- **FP flags:** Hardware flags (`FPSR` on ARM64, `MXCSR` on x86-64) are checked against the active `np.errstate` mask before commit.
- **Dynamic return arrays:** If a returned `TracedArray` has `len_dyn_idx >= 0`, `build_return_node` allocates an exact-sized 1D `ndarray` of length `dyn[len_dyn_idx]` and copies the active prefix.
- **Zero dense regression:** Register-fused `np.where(x > c, a, b)` runs in `_fuse_elementwise_dags` before `_lower_bitmasks` and keeps using `OP_FUSED_PROGRAM`.
