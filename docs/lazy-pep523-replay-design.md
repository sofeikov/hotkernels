# Zero-friction straight-line tape replay via CPython frame interception (PEP 523)

This design answers [issue 511](https://github.com/sofeikov/hotkernels/issues/511), following up on [docs/lazy-replay-design.md](lazy-replay-design.md) and [issue 405](https://github.com/sofeikov/hotkernels/issues/405). Nothing here is in the shipped `hotkernels` package; it lives in `prototypes/lazy/` as an MVP targeting **CPython 3.12** and **NumPy 2.x** (measured on CPython 3.12.7 / NumPy 2.5.5, Apple M1 Pro) to evaluate what is achievable before deciding whether multi-version CPython support is worth the maintenance cost.

## Problem and motivation

Under `fuse.enable()` and bare small arrays (`fuse.BARE_ARRAYS`, [issue 405](https://github.com/sofeikov/hotkernels/issues/405)), operations producing fewer than `AT_ONCE_BELOW = 32_768` elements execute eagerly as plain `np.ndarray`s. That closed the overhead gap on small-array programs (`perceptron`, `char_rnn`, `make_decision`, `loops`), bringing them to ~1.0x of eager `hotkernels.install()`, but left a hard ceiling at 1.0x: no fusion, no temporary-buffer reuse, and no elimination of per-op Python/NumPy dispatch overhead.

Profiling the two primary targets on Apple M1 Pro (large size, under `hotkernels.install()`):

- **`perceptron`** (~22.7–26.6 ms total): `loss_and_gradients(params, x, y)` accounts for **19.6–20.5 ms (~77–85%)** across 188 batch calls (186 full batches of 128 + 2 tail batches of 96). Only **7.7 ms (39%)** of `loss_and_gradients` is its 5 BLAS matmuls (`@`); the remaining **11.9 ms (61%)** is Python dispatch, NumPy ufunc/reduction/indexing wrappers, and temporary array allocations (163 MB lazily) on 10–12,544 element arrays.
- **`char_rnn`** (~28.5–30.8 ms total): `lossFun(inputs, targets, hprev)` accounts for **25.7 ms (~83–90%)** across 30 calls of 25 fixed time steps (`Wxh` 100×58, `Whh` 100×100, `Why` 58×100). Its 8 `np.dot` calls per step (6,000 calls total) take ~12.7–13.6 ms including NumPy dispatch; the remaining ~12–13 ms is elementwise ops (`tanh`, `exp`, `log`, `clip`, `(1 - h*h) * dh`), one-hot fills, copies, and Python loop overhead.

In both programs, the hot function executes a **fixed straight-line sequence of NumPy operations** (in `char_rnn`, unrolled over a constant `len(inputs) == 25`) with identical array shapes and dtypes on every call. Re-recording a lazy graph every iteration loses because graph construction costs ~1 µs per node; **tracing once and replaying a flat C instruction tape** amortizes tracing over every subsequent call.

## Scope and non-goals

- **Zero friction:** works on plain `import numpy as np` code (or `np = get_lazy()`) with `replay.enable()` — no decorators, no source edits, no annotations.
- **No bytecode compiler, no runtime JIT, no polyhedral loop lifting:** unlike TorchDynamo [[2]](#ref-2) or Numba, we do **not** parse or rewrite Python bytecodes, do **not** generate machine code at runtime, and do **not** lift scalar `for` loops (like `seidel_2d`). We intercept only at Python function entry and replay straight-line sequences of existing NumPy inner loops, BLAS (`np.matmul` gufunc loop), and AOT fused kernels (`_fused.c`).
- **Fixed MVP target:** CPython 3.12 (`PY_VERSION_HEX` 3.12.x) and NumPy 2.x. On unsupported Python versions, `replay.enable()` is a clean no-op with zero risk.
- **Exactness:** bit-identical results, types, warnings, and exceptions to NumPy — or silent, transactional fallback to `_PyEval_EvalFrameDefault`.

## Architecture overview

The MVP consists of three small components in `prototypes/lazy/`:

1. **`_replay.c`** (built by **`build_replay.py`**): the CPython 3.12 PEP 523 frame evaluation hook (`_PyInterpreterState_SetEvalFrameFunc` [[1]](#ref-1)), per-code-object cache (`PyUnstable_Code_GetExtra`), `PyDict_Watch` global/builtin/dict version watchers, fast guard checker, and flat C instruction-tape VM with pre-allocated scratch buffers.
2. **`replay.py`**: the dual-execution tracer (`TracedArray`, `_TracedFloat`, `_TracedInt`), static side-effect checker (`dis.get_instructions` run once at trace time), tape optimizer (dead-buffer reuse, AOT fused kernel matching), and public API (`enable()`, `disable()`, `stats()`, `clear()`).
3. **`_fused.c` capsule export** (small addition): exports a `PyCapsule` table of the existing AOT fused kernel C function pointers (`fuse_sum_squares_f64`, `fuse_add_scaled_f64`, `fuse_max_s_v_f64`, `fuse_sum3_f64`, etc.) so `_replay.c` invokes them directly without Python overhead.

```
Python calls f(args...)
  │
  ▼
replay_eval_frame (PEP 523 hook in _replay.c)
  ├─ throwflag / debugger / profiler / generator / in_trace? ──► _PyEval_EvalFrameDefault
  ├─ code extra == REJECTED_SENTINEL? ─────────────────────────► _PyEval_EvalFrameDefault (~5 ns)
  ├─ code extra == NULL? ──► quick filter + allocate CodeEntry, calls = 1 ──► default
  ├─ calls < WARMUP_CALLS (2)? ──► calls++ ──► default
  ├─ tapes exist?
  │    └─ check guards (globals_ver, builtins_ver, arg shapes/dtypes/strides, list len, errstate)
  │         ├─ HIT  ──► run C tape on pre-allocated scratch buffers
  │         │             ├─ FP flag raised & active in errstate? ──► discard & fallback to default!
  │         │             └─ clean ──► box outputs, clear+pop frame, return result
  │         └─ MISS ──► if n_tapes < MAX_TAPES (4), trace new specialization; else default
  └─ calls == WARMUP_CALLS ──► run Python dual-execution tracer once, compile C tape, return real result
```

## Key design decisions

### 1. CPython 3.12 PEP 523 frame lifecycle (verified)

CPython 3.12 passes a `_PyInterpreterFrame *` to `_PyFrameEvalFunction`. Unlike CPython 3.10, `_PyEval_EvalFrameDefault` itself clears the frame's strong references and pops it from `tstate->datastack` before returning. When our hook short-circuits execution and returns a `PyObject *` directly without calling `_PyEval_EvalFrameDefault`:

- **Eligibility check (`can_pop_fast`):** `frame->owner == FRAME_OWNED_BY_THREAD`, `frame->frame_obj == NULL`, `tstate->datastack_chunk != NULL`, and `(PyObject **)frame > &tstate->datastack_chunk->data[0]` (if `frame` sits at the start of a stack chunk, popping would need private `_PyThreadState_PopFrame` to free the chunk, so we simply fall back to `_PyEval_EvalFrameDefault`).
- **Debugger/profiler safety:** if `tstate->c_tracefunc != NULL || tstate->c_profilefunc != NULL || code->_co_instrumentation_version != 0`, fall back immediately so `pdb`, `cProfile`, `coverage`, and `sys.monitoring` see every frame normally.
- **Cleanup on early return:** `Py_CLEAR` each `frame->localsplus[0..co_nlocalsplus-1]`, set `frame->stacktop = 0`, `Py_CLEAR(frame->f_funcobj)`, `Py_CLEAR(frame->f_locals)`, `Py_DECREF(frame->f_code)`, and set `tstate->datastack_top = (PyObject **)frame`. Because we never link `frame` into `tstate->cframe->current_frame`, the caller's frame chain stays intact.
- **Cold-path cost:** measured at **~5.7 ns/call** on 1,000,000 calls to an empty non-NumPy Python function.

### 2. Dual-execution tracing (no bytecode interpreter)

When a function reaches `WARMUP_CALLS` (default 2, so one-shot functions like `run()` are never traced):

1. **Static purity check (once per `PyCodeObject`):** using stdlib `dis.get_instructions(code)` (and recursively for any pure Python helpers called during tracing, like `forward` inside `loss_and_gradients`), reject if the bytecode contains `STORE_GLOBAL`, `DELETE_GLOBAL`, `STORE_DEREF`, `DELETE_DEREF`, `YIELD_VALUE`, `YIELD_FROM`, `IMPORT_NAME`, or `LOAD_BUILD_CLASS`.
2. **Input wrapping:** inspect `frame->localsplus[0..co_argcount-1]` and global `ndarray`s named in `code->co_names`:
   - `np.ndarray` (float64 or int64, C-contiguous or simple 2D view) → wrapped in `TracedArray(real_value, buf_id)`.
   - `dict` of arrays (e.g., `params` in `perceptron`) → shallow-copied dict with traced leaves; original dict is watched via `PyDict_Watch` so unchanged dict objects validate in O(1).
   - `list[int]` (e.g., `inputs`, `targets` in `char_rnn`) → list of `_TracedInt(val, arg_idx, pos)` (a `int` subclass) so fixed-length loops unroll naturally while dynamic element indices become symbolic tape operands rather than baked constants.
   - `f_globals` NumPy binding (whether plain `numpy` or `LazyNumPy`) → temporarily bound to a tracing `TracedNumPy` proxy for the single tracing call, restored in `finally`.
3. **Dual execution:** every NumPy operation runs eagerly on the real `np.ndarray`s (producing the exact real result for the tracing call itself) **and** appends one IR op to the trace list. Helper functions like `forward(params, x)` inline automatically because Python executes them directly while `in_trace` is set!
4. **Automatic soundness aborts:** tracing aborts and marks the code object `REJECTED` if:
   - `__bool__`, `__int__`, or `__index__` is called on any **computed** `TracedArray` (data-dependent control flow).
   - Any input array or global array is mutated in place (MVP requires pure/non-mutating functions so input aliasing and transactional FP-exception rollback are 100% sound!).
   - An unsupported NumPy op, unsupported dtype/layout, `np.random` call, or untraced side-effecting call occurs.
   - A traced output escapes into an unsupported container or an exception is raised.
5. **Return template:** recursively walks the function's return value (`TracedArray`, `_TracedFloat`, `tuple`, `dict`, `list`, immutable scalar constants) to build a compact C return template. `TracedArray` outputs always allocate fresh `np.ndarray`s on replay (sharing the same `PyArrayObject` if two return slots reference the same `buf_id`), while all non-returned intermediate buffers are pre-allocated scratch memory owned by the tape.

### 3. Guards and bit-exactness

Every replay executes a flat guard block in C before running instruction 0:

1. **Globals & builtins:** `PyDict_Watch` increments a monotonic `uint64_t` counter whenever any watched `f_globals` or `f_builtins` dict is modified. Checking both is 2 integer comparisons.
2. **Global array descriptors:** for each global `ndarray` read by the tape (e.g., `Wxh`, `Whh`, `Why`, `bh`, `by`), verify `PyArray_CheckExact`, `dtype`, `ndim`, `dims`, `strides`, and read the live `PyArray_DATA` pointer (so in-place weight updates like `Wxh += ...` hit the tape without invalidation!).
3. **Argument guards:**
   - Array args: `PyArray_CheckExact`, `dtype`, `ndim`, `dims`, `strides`.
   - Dict-of-array args (like `params`): fast path checks `arg == cached_dict && watched_ver == cached_ver` (skipping hash lookups when `params` is the same dict object with unmodified keys/bindings — note that in-place `params[name] -= ...` does **not** rebind dict entries, and we still verify each leaf array's `dims`/`strides` or pointer!); slow path looks up keys and verifies each leaf array.
   - `list[int]` args (like `inputs`, `targets`): `PyList_CheckExact`, `PyList_GET_SIZE == expected_len`, and each element `PyLong_CheckExact` unpacked into the tape's `dyn_ints[]` array with bounds check (`0 <= v < dim`, handling negative indices).
   - Scalar args (`int`, `float`): exact value match for shape/constant scalars.
4. **Floating-point exceptions & `np.errstate`:**
   - Before running the tape, read NumPy's current `errstate` error-mode bitmask (via NumPy's `_extobj_contextvar` / cached default check) and clear the 4 sticky hardware FP flags (`fpsr` on ARM64, `mxcsr`/`x87` on x86-64).
   - Run the tape. Because the tape never mutates input or global arrays, execution is **100% transactional**.
   - After the tape, read the hardware FP flags (`mrs fpsr` — 1 instruction on ARM64). If `(raised & active_err_mask) != 0`, discard scratch results without allocating outputs and fall back to `_PyEval_EvalFrameDefault`, so NumPy delivers the exact warning/exception on the exact Python line.

### 4. Flat C instruction tape ISA

Each tape holds:
- Pre-allocated 64-byte-aligned scratch buffers `double *scratch[n_scratch]` (with liveness-based reuse so dead intermediates share memory).
- A flat array `TapeOp ops[n_ops]` covering:
  - **`OP_MATMUL`**: invokes NumPy's own `np.matmul` gufunc inner `float64` loop directly on raw pointers and strides (supporting C-contiguous and transposed `.T` 2D operands with zero copy, guaranteed bit-identical to `@` and `np.dot`). For the `N == 1` matrix-vector shapes of `char_rnn`, that loop itself dispatches to the BLAS library's `cblas_dgemv`; a direct GEMV path was evaluated and declined in [Small-GEMV evaluation](#small-gemv-evaluation-issue-530) below.
  - **`OP_UFUNC_UNARY` / `OP_UFUNC_BINARY`**: invokes NumPy's `PyUFuncGenericFunction` loop pointer directly (picking up `hotkernels.install()` replacements automatically), supporting contiguous 1D/2D, scalar broadcast (`stride == 0`), row broadcast `(M, N) op (N,)`, and column broadcast `(M, N) op (M, 1)`.
  - **`OP_FUSED_ELEM` / `OP_FUSED_REDUCE`**: invokes existing AOT fused kernels from `_fused.c` (e.g., `fuse_add_scaled_f64` for `grad + PENALTY * w`, `fuse_sum_squares_f64` for `np.sum(w ** 2)`, `fuse_max_s_v_f64` for `np.maximum(0, z)`, `fuse_sum3_f64` for `a + b + c`).
  - **Bit-exact reductions**: `OP_SUM_ALL` (pairwise sum matching NumPy's `PW_BLOCKSIZE=128` / `hotkernels` bit-exact sum, or NumPy's `add.reduce` loop), `OP_MEAN_ALL`, `OP_SUM_AXIS0` (row-by-row `add` loop, exact match to `np.add.reduce` on axis 0), `OP_SUM_AXIS1` (pairwise/row sum), `OP_MAX_AXIS1` (NaN-propagating row max matching NumPy).
  - **Memory / indexing / neural-net primitives**: `OP_COPY` (`memcpy`), `OP_ZEROS` (`memset`), `OP_FILL_CONST`, `OP_SET_DYN_IDX_CONST` (`dst[dyn_int] = c`), `OP_GET_DYN_IDX_SCALAR` (`scalar = src[dyn_int * stride0 + c_col]`), `OP_ADD_DYN_IDX_CONST` (`dst[dyn_int] += c`), `OP_GATHER_2D_ARANGE` (`dst[i] = src[i, idx[i]]`), `OP_SCATTER_ADD_2D_ARANGE` (`dst[i, idx[i]] += c`), `OP_MASK_ZERO_LE` (`if (cond[i] <= c) dst[i] = 0.0`, NaN-safe matching `cond <= c` false for NaN), `OP_CLIP_INPLACE` (NaN-safe clamp), `OP_SCALAR_ARITH` (`+`, `-`, `*`, `/`, `neg`, `log` on scalar slots).
  - **Buffer aliasing / in-place ops:** internal scratch buffers preserve exact recorded execution order, so patterns like `dscores = probs; dscores[arange(n), y] -= 1; dscores /= n` replay cleanly after `loss` has already read `probs`.

## Risks and CPython version coupling

- **CPython internal headers:** `_replay.c` defines `Py_BUILD_CORE` and includes `<internal/pycore_frame.h>` for `_PyInterpreterFrame` (`f_code`, `f_globals`, `f_builtins`, `f_funcobj`, `f_locals`, `frame_obj`, `owner`, `stacktop`, `localsplus`). This struct changes across CPython minor releases (e.g., `_PyStackRef` tagged pointers in 3.14). Isolating frame access behind 5 small static inline helpers (~40 lines) keeps future porting localized, and gating on `#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000` ensures clean fallback elsewhere.
- **Interaction with `hotkernels.install()` and `fuse.enable()`:** orthogonal and composable. Large arrays (`>= 32_768`) continue to use the lazy graph fusion path; small-array hot functions use PEP 523 tape replay, which calls the same `hotkernels`-installed ufunc loops and `_fused.c` AOT kernels.

## Prototype evaluation results

Measured on Apple M1 Pro (macOS, ARM64, CPython 3.12.7, NumPy 2.5.5, load average ~15.8 during the corpus sweep). Every output array and scalar was verified bit-for-bit identical to plain NumPy (`.view(np.uint64)` on `float64`, exact equality on integers/booleans/types).

### Headline targets (`perceptron` and `char_rnn`, 5 alternating rounds, quickest)

| Program | Plain NumPy | Eager + `install()` | `install()` + PEP 523 replay | vs `install()` | vs plain NumPy | Hits / tapes |
|---|---:|---:|---:|---:|---:|---|
| `perceptron` (large) | 33.83 ms | 22.68 ms | **16.40 ms** | **1.38x** | **2.06x** | 937 hits, 2 tapes (`n=128`, `n=96`) |
| `char_rnn` (large) | 33.58 ms | 29.32 ms | **21.03 ms** | **1.39x** | **1.60x** | 144 hits, 5 tapes (1 per `exec` scope) |

- **`perceptron`** removes **6.3 ms** of the ~11.9 ms non-matmul time in `loss_and_gradients` (isolated 186× `loss_and_gradients` drops from 16.81 ms to 11.49 ms, 1.46x; full training loop including `x[batch]` indexing, parameter updates, and held-out `accuracy` reaches 1.38x vs `install()` and **2.06x** vs plain NumPy).
- **`char_rnn`** removes **8.3 ms** from `lossFun` across 30 iterations of 25 time steps via CSE on the duplicated `np.exp(ys[t])`, fused `fuse_sum3_f64` for `Wxh @ x + Whh @ h + bh`, fused `OP_OUTER_ADD_K1` for the three `dW += u @ v.T` rank-1 updates, and linear-scan scratch buffer reuse across all 25 unrolled steps.

### Guard cost and cold-path overhead

| Microbenchmark | Plain NumPy | Eager + `install()` | PEP 523 replay | Notes |
|---|---:|---:|---:|---|
| `f(x) = x + 1.0` on 16 `float64` (100k calls) | 425.7 ns | 166.9 ns | **130.4 ns** | 1.28x faster than `install()` even for a single op; guard + frame-pop + C dispatch beats Python call overhead |
| `non_np(x) = x + 1` (500k non-NumPy calls) | 34.5 ns | — | 44.2 ns | **+9.7 ns/call** cold-path tax (+5.7 ns/call at low load) once rejected on first call |

### Full lazy corpus (28 programs, large size, 5 alternating rounds, bit-exact)

Every eager program in `prototypes/lazy/programs/corpus.py` was timed across 5 alternating rounds on Apple M1 Pro (CPython 3.12.7, NumPy 2.5.5, quickest of 5, load average 29.6–32.4): plain NumPy, eager `hotkernels.install()`, the **current** lazy state (`get_lazy()` + `fuse.enable()`), and **this PR** (`get_lazy()` + `fuse.enable()` + `replay.enable()`). All 28 programs passed bit-for-bit verification against plain NumPy.

| Program | NumPy (ms) | `install()` (ms) | Current `lazy+fuse` (ms) | PR `lazy+fuse+replay` (ms) | Current vs NumPy | PR vs NumPy | PR vs `install()` | PR vs current | Replay hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `regression` | 41.15 | 39.44 | 33.28 | 32.69 | 1.24x | 1.26x | 1.21x | 1.02x | 0 |
| `attention` | 29.21 | 30.47 | 30.23 | 28.96 | 0.97x | 1.01x | 1.05x | 1.04x | 0 |
| **`perceptron`** | **32.62** | **24.57** | **22.71** | **16.44** | **1.44x** | **1.98x** | **1.49x** | **1.38x** | **937** |
| **`char_rnn`** | **36.51** | **27.79** | **31.41** | **21.32** | **1.16x** | **1.71x** | **1.30x** | **1.47x** | **144** |
| `particle_filter` | 375.84 | 306.18 | 238.57 | 236.39 | 1.58x | 1.59x | 1.30x | 1.01x | 0 |
| `veros_eos` | 136.73 | 141.87 | 81.05 | 75.98 | 1.69x | 1.80x | 1.87x | 1.07x | 0 |
| `veros_isoneutral` | 239.45 | 237.36 | 203.10 | 200.70 | 1.18x | 1.19x | 1.18x | 1.01x | 0 |
| `veros_tke` | 109.37 | 100.70 | 95.20 | 93.88 | 1.15x | 1.16x | 1.07x | 1.01x | 0 |
| `cavity_flow` | 163.71 | 161.21 | 60.46 | 59.24 | 2.71x | 2.76x | 2.72x | 1.02x | 0 |
| `hdiff` | 77.86 | 70.92 | 33.23 | 32.20 | 2.34x | 2.42x | 2.20x | 1.03x | 0 |
| `black_scholes` | 94.20 | 92.42 | 90.57 | 90.94 | 1.04x | 1.04x | 1.02x | 1.00x | 0 |
| `gray_scott` | 109.13 | 107.53 | 75.38 | 73.76 | 1.45x | 1.48x | 1.46x | 1.02x | 0 |
| `wave` | 95.93 | 95.62 | 67.02 | 68.75 | 1.43x | 1.40x | 1.39x | 0.97x | 0 |
| `trimesh_mesh` | 183.45 | 134.68 | 135.74 | 134.88 | 1.35x | 1.36x | 1.00x | 1.01x | 0 |
| `sklearn_metrics` | 1044.21 | 219.45 | 220.60 | 218.50 | 4.73x | 4.78x | 1.00x | 1.01x | 0 |
| `empyrical_stats` | 1338.53 | 290.26 | 280.81 | 280.40 | 4.77x | 4.77x | 1.04x | 1.00x | 0 |
| `skimage_pipeline` | 1251.79 | 1043.28 | 1038.10 | 1056.15 | 1.21x | 1.19x | 0.99x | 0.98x | 0 |
| `pandas_sales` | 504.34 | 369.08 | 370.50 | 370.75 | 1.36x | 1.36x | 1.00x | 1.00x | 0 |
| `astropy_timeseries` | 1641.04 | 1186.78 | 1180.43 | 1165.50 | 1.39x | 1.41x | 1.02x | 1.01x | 0 |
| `example` | 46.40 | 7.55 | 8.11 | 7.92 | 5.72x | 5.86x | 0.95x | 1.02x | 0 |
| `flame` | 147.83 | 78.15 | 79.43 | 80.52 | 1.86x | 1.84x | 0.97x | 0.99x | 0 |
| `azimint_naive` | 186.66 | 59.52 | 62.12 | 60.99 | 3.00x | 3.06x | 0.98x | 1.02x | 0 |
| `azimint_hist` | 127.75 | 57.74 | 58.03 | 59.46 | 2.20x | 2.15x | 0.97x | 0.98x | 0 |
| `mandelbrot1` | 157.72 | 141.96 | 143.00 | 141.97 | 1.10x | 1.11x | 1.00x | 1.01x | 0 |
| `mandelbrot2` | 174.60 | 144.07 | 146.66 | 144.60 | 1.19x | 1.21x | 1.00x | 1.01x | 0 |
| `make_decision` | 144.37 | 87.20 | 70.65 | 70.53 | 2.04x | 2.05x | 1.24x | 1.00x | 0 |
| `pandas_filter` | 181.71 | 23.44 | 24.06 | 23.36 | 7.55x | 7.78x | 1.00x | 1.03x | 0 |
| `equalize_hist` | 146.85 | 131.46 | 131.33 | 131.21 | 1.12x | 1.12x | 1.00x | 1.00x | 0 |

The other 26 programs had 0 replay hits (large arrays above `MAX_TAPE_ELEMS = 65_536`, library calls, `complex128`/`float32`, or top-level loops) and remained at **0.97x–1.07x** of current `lazy+fuse`, confirming negligible overhead when replay does not apply while preserving all existing large-array fusion gains (`cavity_flow` 2.76x, `hdiff` 2.42x, `veros_eos` 1.80x, `particle_filter` 1.59x, `gray_scott` 1.48x, `wave` 1.40x).

### Small-GEMV evaluation (issue 530)

This evaluates whether `char_rnn`'s `(M, K) @ (K, 1)` products justify a direct small-GEMV path in `OP_MATMUL`, either through CBLAS `dgemv` or a bit-exact C micro-kernel. The answer is **no**: NumPy already calls CBLAS `dgemv` for these products, a direct CBLAS call saves less than 1.5% of `char_rnn` end-to-end, and simple C accumulation orders do not reproduce NumPy's bits on either architecture.

**What NumPy already does.** In NumPy 2.5.5's `matmul` gufunc inner loop, `DOUBLE_matmul` takes its `matrix_vector` special case when `dp == 1`, the left operand is C- or F-contiguous in BLAS terms, and the right operand has a valid vector stride ([ref-4](#ref-4)). It calls `DOUBLE_gemv`, which calls `cblas_dgemv` on the active BLAS library (Apple Accelerate on macOS, `scipy-openblas` on x86-64 Linux) with `CblasTrans` and either `CblasColMajor` or `CblasRowMajor`. The current `OP_MATMUL` calls that same `DOUBLE_matmul` loop directly, so `char_rnn`'s `N == 1` matmuls are already running vendor BLAS, not a scalar gufunc inner loop. Degenerate shapes take other NumPy branches (`M == 1` uses `DOUBLE_dot`, `K == 1` uses the non-BLAS scalar-vector loop, non-BLAS-able strides fall back to `DOUBLE_matmul_inner_noblas`), which a direct path would also have to mirror exactly.

**Where the time goes.** The `char_rnn` large program issues 3,750 `N == 1` float64 matmuls per run (30 iterations × 25 steps × 5 forward/backward products). One dead `dhnext = Whh.T @ dhraw` at the final time step is eliminated by tape DCE, leaving 124 per replayed `lossFun`; a timed replay round exercises 3,596 of them across 29 hits. Instrumentation around `OP_MATMUL` measured:

| Architecture (native hardware) | `char_rnn` replay total | `OP_MATMUL` (`N == 1`) | Share |
|---|---:|---:|---:|
| Apple M1 Pro (ARM64, macOS, CPython 3.12.7, NumPy 2.5.5 / Accelerate) | ~21.5–22.4 ms (load average ~23) | ~3.7–4.0 ms | ~17–18% |
| Intel Core i5-14600KF (x86-64, Linux, CPython 3.12.14, NumPy 2.5.5 / OpenBLAS, pinned to one core, single-threaded BLAS) | ~15.3 ms | ~1.8–2.0 ms | ~12–13% |

The ~21 ms figure for `char_rnn` is its whole replay time on the M1 Pro; the `N == 1` `OP_MATMUL` slice is ~4 ms there and ~2 ms on x86-64. Per shape, in a timed round (calls, total time, average per call):

| Shape | Calls | M1 Pro | i5-14600KF |
|---|---:|---:|---:|
| `(100, 100) @ (100, 1)` | 1,421 | 1.98 ms, 1,392 ns | 0.90 ms, 635 ns |
| `(100, 58) @ (58, 1)` | 1,450 | 1.16 ms, 799 ns | 0.68 ms, 466 ns |
| `(58, 100) @ (100, 1)` | 725 | 0.57 ms, 785 ns | 0.25 ms, 338 ns |
| **Total** | **3,596** | **3.71 ms** | **1.82 ms** |

**Direct CBLAS `dgemv`.** Calling the same `cblas_dgemv` directly (resolved with `dlsym`, using the exact `order`/`trans`/`lda`/`inc` arguments NumPy's `DOUBLE_gemv` passes, scoped to `M > 1 && K > 1` and BLAS-able strides) stayed bit-for-bit identical to NumPy on `char_rnn` and on random C-contiguous, transposed, and padded-column cases (`100×100`, `100×58`, `58×100`, `2×2`, `7×5`, plus NaN, infinities, `-0.0`, and denormals) on both machines. The exception proves the scoping requirement: a padded `(1, 5) @ (5, 1)` is handled by NumPy's `scalar_out` `DOUBLE_dot` branch on ARM64 and a direct `dgemv` call gave different bits there, so `M == 1` and `K == 1` must not enter a GEMV path. Timing, 9 alternating rounds after two warm-up runs, quickest of each way:

| Measurement | M1 Pro current `OP_MATMUL` | M1 Pro direct `cblas_dgemv` | i5-14600KF current `OP_MATMUL` | i5-14600KF direct `cblas_dgemv` |
|---|---:|---:|---:|---:|
| `char_rnn` total (ms) | 21.71 | **21.45** | 15.25 | **15.12** |
| `OP_MATMUL` slice (ms) | 3.78 | **3.70** | 1.97 | **1.82** |
| Total saving | — | 0.26 ms (1.2%) | — | 0.13 ms (0.85%) |

The direct call only removes NumPy's stride/blasability dispatch wrapper; the BLAS routine itself still dominates (~90% of the slice), so the end-to-end saving is <1.5% on both architectures and within run-to-run noise on the busy M1 Pro. It also needs fragile per-platform symbol discovery (`cblas_dgemv` on Accelerate vs the hidden ILP64 `scipy_cblas_dgemv64_` in NumPy's OpenBLAS wheel), matching ABI width per BLAS build, and exact mirroring of NumPy's special-case dispatch to stay bit-exact. That is not a material gain.

**Small bit-exact C kernel.** None of the simple candidate accumulation orders matched NumPy's bits on random inputs on either machine. Tested on `100×100`, `100×58`, `58×100`, `5×7`, and `3×2` (compiled with `-ffp-contract=off` so the non-FMA variants round after every multiply):

| Kernel variant | M1 Pro (ARM64) | i5-14600KF (x86-64) |
|---|---|---|
| sequential from `0.0` | fails `100×100`, `100×58`, `58×100`, `5×7`; matches `3×2` | same |
| first product, then add | fails the same four; matches `3×2` | same |
| scalar FMA sequential | fails all five including `3×2` | same |
| 4-lane accumulator, sequential | fails the four larger; matches `3×2` | same |
| 4-lane accumulator, FMA | fails all five including `3×2` | same |

Every candidate that matched `3×2` still failed every `char_rnn` shape on both architectures. NumPy's bits are the vendor BLAS's blocked/vectorized accumulation order, which differs between Accelerate and OpenBLAS; reproducing it would mean reimplementing implementation-specific BLAS internals and would likely also lose to BLAS's vectorization. So a custom kernel cannot be both bit-exact and faster.

**Decision.** Keep `OP_MATMUL` calling NumPy's `matmul` gufunc loop, which already dispatches `N == 1` contiguous matrix-vector products to CBLAS `dgemv`. No direct GEMV op, new runtime flag, or BLAS symbol dependency is added; behavior, warnings, and transactional FP fallback are unchanged, and `char_rnn` remains bit-exact on both architectures.

## What changed in the building (empirical findings)

1. **Per-key global guard re-validation is essential for script-level loops.** In `min-char-rnn.py`, top-level loop variables (`n`, `p`, `smooth_loss`, `inputs`, `targets`) live in the same `f_globals` dict as `lossFun`. Guarding only on the whole-dict `PyDict_Watch` version invalidated the tape on every single iteration (0 hits). Adding a slow-path re-check of only the specific keys referenced by the tape (advancing `globals_ver` when all referenced bindings still match) brought `char_rnn` from 0 hits to 100% hit rate while keeping the untouched-dict fast path at 1 integer comparison.
2. **Branchless NEON for `OP_MASK_ZERO_LE` mattered by 5.4 ms.** A naïve `if (cond[j] <= thr) dst[j] = rep;` in `dhidden[hidden <= 0] = 0` suffered ~760,000 branch mispredictions across real mini-batches (+5.41 ms on Apple M1 Pro, completely erasing the replay win on real data while staying hidden on repeated identical batches!). A branchless `restrict` helper compiles to NEON `fcmge` + `bsl` and eliminates the stall; on quiet NaNs, ARM64 NEON's signaling `fcmge` sets `FPSR.IOC`, which our hardware FP check catches transactionally and falls back cleanly to NumPy.
3. **Trace aborts must release `in_trace` before running the fallback call.** When an outer driver function like `mlp_train.run` hits `_TraceAbort` (e.g., on `np.random.default_rng`), running `func(*args)` inside Python while C's `in_trace == 1` suppressed replay for all nested calls (`loss_and_gradients`) for the entire epoch. Returning a `TRACE_ABORTED` sentinel so C clears `in_trace = 0` before invoking `func(*args)` eliminated that penalty.
4. **CPython 3.12 `code->_co_instrumentation_version` persists after `sys.settrace(None)`.** Checking `code->_co_instrumentation_version != 0` permanently disabled replay after any tracer/debugger attached and detached once in the process. Checking `tstate->c_tracefunc != NULL || tstate->c_profilefunc != NULL || tstate->tracing != 0` preserves full debugger/profiler coexistence while resuming replay immediately after detach.
5. **Dynamic negative indices cannot be pre-normalized per list slot.** The same `list[int]` element can index arrays of different leading dimensions inside one function (`x` of length 8 and `p` of length 16). Storing the raw signed integer and normalizing against each op's own `op->n` keeps negative indices and out-of-bounds checks 100% exact.
6. **`fuse_sum3_f64` operand order.** `fuse_sum3_f64(a, b, c)` computes `a + (b + c)`, so `(a + b) + c` must pass `(c, a, b)` to stay bit-identical to NumPy.
7. **`float(traced_scalar)` subclass stripping.** CPython's `float(...)` coerces a `float` subclass returned by `__float__` back to plain `float`; shadowing `float` in `f_globals` during the single tracing call (after capturing `global_guards`, restored in `finally`) preserves `_TracedFloat` cleanly for the return template.
8. **`N == 1` matmul already reaches CBLAS `dgemv`.** NumPy's `DOUBLE_matmul` gufunc loop dispatches BLAS-able matrix-vector products to `DOUBLE_gemv` → `cblas_dgemv`, so bypassing the gufunc wrapper with a direct CBLAS call saves only ~0.1–0.3 ms (<1.5%) on `char_rnn`, and simple C accumulation loops do not match vendor-BLAS bits on either architecture. Keeping the NumPy loop is bit-exact by construction and avoids BLAS-symbol portability; see [Small-GEMV evaluation](#small-gemv-evaluation-issue-530).

## Recommendation and next steps

The MVP demonstrates that zero-friction PEP 523 function-entry tape replay is **both feasible and high-impact**: **1.38x–1.39x** over eager `hotkernels.install()` (**1.60x–2.06x** over plain NumPy) on both `perceptron` and `char_rnn`, 100% bit-exact, with ~6–10 ns cold-path tax and only ~40 lines of CPython-3.12-specific frame helpers (`frame_can_pop_fast`, `frame_clear_and_pop_fast`, `frame_is_instrumented`).

If we decide to graduate this beyond the CPython 3.12 MVP:
- **CPython 3.13 / 3.14 portability:** port the ~40-line frame-access shim (`_PyStackRef` in 3.14) behind `#if PY_VERSION_HEX` guards and gate CI across supported Python versions.
- **Broader dtype & op coverage:** add `float32` (`attention`) and `complex128` (`make_decision`), plus general slice/reduction shapes so more small-array workloads hit replay automatically.
- **Small-GEMV for `N == 1` matmuls — evaluated and declined ([issue 530](https://github.com/sofeikov/hotkernels/issues/530)):** NumPy's `matmul` gufunc loop already calls CBLAS `dgemv`; a direct CBLAS call saved <1.5% end-to-end and a custom bit-exact kernel did not match NumPy's bits on either architecture. See [Small-GEMV evaluation](#small-gemv-evaluation-issue-530).

## References

1. <a id="ref-1"></a>B. Cannon and D. Viehland. 2016. PEP 523 – Adding a frame evaluation API to CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0523/>. Defines `_PyInterpreterState_SetEvalFrameFunc` and `PyCodeObject` extra storage used to intercept Python frame evaluation without modifying user code.
2. <a id="ref-2"></a>J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, et al. 2024. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '24)*, 929–947. <https://doi.org/10.1145/3620665.3640366>. TorchDynamo's PEP 523 frame interception and guard-based specialization design; this prototype takes the function-entry interception and guards while omitting bytecode rewriting and runtime codegen.
3. <a id="ref-3"></a>A. Gal, B. Eich, M. Shaver, D. Anderson, D. Mandelin, M. R. Haghighat, B. Kaplan, G. Hoare, B. Zbarsky, J. Orendorff, J. Ruderman, E. W. Smith, R. Reitmaier, M. Bebenita, M. Chang and M. Franz. 2009. Trace-based just-in-time type specialization for dynamic languages. In *Programming Language Design and Implementation (PLDI '09)*, 465–478. <https://doi.org/10.1145/1542476.1542528>. Trace-once, guard-and-replay execution with silent fallback on guard failure.
4. <a id="ref-4"></a>NumPy Developers. 2026. NumPy 2.5.5, `numpy/_core/src/umath/matmul.c.src`. Source code, GitHub tag `v2.5.5`. <https://github.com/numpy/numpy/blob/v2.5.5/numpy/_core/src/umath/matmul.c.src>. Shows the `matmul` gufunc inner loop selecting the `matrix_vector` special case and calling `DOUBLE_gemv`/`cblas_dgemv` for `N == 1` BLAS-able operands.
