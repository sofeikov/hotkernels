# Zero-friction straight-line tape replay via CPython frame interception (PEP 523)

This design answers [issue 511](https://github.com/sofeikov/hotkernels/issues/511), following up on [docs/lazy-replay-design.md](lazy-replay-design.md) and [issue 405](https://github.com/sofeikov/hotkernels/issues/405), and its CPython 3.13 and 3.14 port answers [issue 528](https://github.com/sofeikov/hotkernels/issues/528). The package ships it as `hotkernels.replay`, turned on by `hotkernels.install(replay=True)`. Which functions it may replay is in [replay-safety-design.md](replay-safety-design.md). It targets **CPython 3.12, 3.13 and 3.14 GIL builds** (via PEP 523 [[1]](#ref-1)) and **NumPy 2.x** (the original measurements were taken on CPython 3.12.7 / NumPy 2.5.5, Apple M1 Pro). Free-threaded (`Py_GIL_DISABLED`) builds and other CPython versions are a clean no-op.

## Problem and motivation

Under `fuse.enable()` and bare small arrays (`fuse.BARE_ARRAYS`, [issue 405](https://github.com/sofeikov/hotkernels/issues/405)), operations producing fewer than `AT_ONCE_BELOW = 32_768` elements execute eagerly as plain `np.ndarray`s. That closed the overhead gap on small-array programs (`perceptron`, `char_rnn`, `make_decision`, `loops`), bringing them to ~1.0x of eager `hotkernels.install()`, but left a hard ceiling at 1.0x: no fusion, no temporary-buffer reuse, and no elimination of per-op Python/NumPy dispatch overhead.

Profiling the two primary targets on Apple M1 Pro (large size, under `hotkernels.install()`):

- **`perceptron`** (~22.7–26.6 ms total): `loss_and_gradients(params, x, y)` accounts for **19.6–20.5 ms (~77–85%)** across 188 batch calls (186 full batches of 128 + 2 tail batches of 96). Only **7.7 ms (39%)** of `loss_and_gradients` is its 5 BLAS matmuls (`@`); the remaining **11.9 ms (61%)** is Python dispatch, NumPy ufunc/reduction/indexing wrappers, and temporary array allocations (163 MB lazily) on 10–12,544 element arrays.
- **`char_rnn`** (~28.5–30.8 ms total): `lossFun(inputs, targets, hprev)` accounts for **25.7 ms (~83–90%)** across 30 calls of 25 fixed time steps (`Wxh` 100×58, `Whh` 100×100, `Why` 58×100). Its 8 `np.dot` calls per step (6,000 calls total) take ~12.7–13.6 ms including NumPy dispatch; the remaining ~12–13 ms is elementwise ops (`tanh`, `exp`, `log`, `clip`, `(1 - h*h) * dh`), one-hot fills, copies, and Python loop overhead.

In both programs, the hot function executes a **fixed straight-line sequence of NumPy operations** (in `char_rnn`, unrolled over a constant `len(inputs) == 25`) with identical array shapes and dtypes on every call. Re-recording a lazy graph every iteration loses because graph construction costs ~1 µs per node; **tracing once and replaying a flat C instruction tape** [[2]](#ref-2) amortizes tracing over every subsequent call.

## Scope and non-goals

- **Zero friction:** works on plain `import numpy as np` code (or `np = get_lazy()`) with `replay.enable()` — no decorators, no source edits, no annotations.
- **No bytecode compiler, no runtime JIT, no general polyhedral loop lifting:** unlike TorchDynamo [[3]](#ref-3) or Numba, we do **not** parse or rewrite Python bytecodes and do **not** generate machine code at runtime. This document describes the straight-line tape and its measured results; the later loop-aware IR ([lazy-loop-design.md](lazy-loop-design.md)) adds counted-loop capture (`for i in range(...)`) around the same tape VM, the conservative affine dependence classifier of [#544](https://github.com/sofeikov/hotkernels/issues/544), independent-loop batch lowerings of [#545](https://github.com/sofeikov/hotkernels/issues/545), dependent scalar-loop fusion in the C tape VM of [#546](https://github.com/sofeikov/hotkernels/issues/546), and lazy-leaf array inputs above `AT_ONCE_BELOW` ([#535](https://github.com/sofeikov/hotkernels/issues/535), first slice of [#547](https://github.com/sofeikov/hotkernels/issues/547); `fuse.py` outer-loop convergence remains open in #547), while unsupported loops still unroll or fall back. A prototype beside the lazy layer does generate machine code, for programs run with `get_lazy()` and not for replay ([codegen-design.md](codegen-design.md)). We intercept only at Python function entry and replay sequences of existing NumPy inner loops, BLAS (`np.matmul` gufunc loop), and AOT fused kernels (`_fused.c`).
- **Supported targets:** CPython 3.12, 3.13 and 3.14 GIL builds and NumPy 2.x. On free-threaded builds, other Python versions, and platforms without a C compiler, `replay.enable()` is a clean no-op with zero risk.
- **Exactness:** bit-identical results, types, warnings, and exceptions to NumPy — or silent, transactional fallback to `_PyEval_EvalFrameDefault`.

## Architecture overview

The MVP consists of three small components in `prototypes/lazy/`:

1. **`_replay.c`** (built by **`build_replay.py`**): the CPython 3.12–3.14 PEP 523 frame evaluation hook (`_PyInterpreterState_SetEvalFrameFunc` [[1]](#ref-1)) behind a per-version frame shim, per-code-object cache (`PyUnstable_Code_GetExtra`), `PyDict_Watch` global/builtin/dict version watchers, fast guard checker, and flat C instruction-tape VM with pre-allocated scratch buffers.
2. **`replay.py`**: the dual-execution tracer (`TracedArray`, `_TracedFloat`, `_TracedInt`), static check of the bytecode (once for each code object), tape optimizer (dead-buffer reuse, AOT fused kernel matching), and public API (`enable()`, `disable()`, `stats()`, `clear()`).
3. **`_fused.c` capsule export** (small addition): exports a `PyCapsule` table of the existing AOT fused kernel C function pointers (`fuse_sum_squares_f64`, `fuse_add_scaled_f64`, `fuse_max_s_v_f64`, `fuse_sum3_f64`, etc.) so `_replay.c` invokes them directly without Python overhead.

```
Python calls f(args...)
  │
  ▼
replay_eval_frame (PEP 523 hook in _replay.c)
  ├─ throwflag / debugger / profiler / generator / this thread is recording? ──► _PyEval_EvalFrameDefault
  ├─ code extra == REJECTED_SENTINEL? ─────────────────────────► _PyEval_EvalFrameDefault (~5 ns)
  ├─ code extra == NULL? ──► quick filter + allocate CodeEntry, calls = 1 ──► default
  ├─ calls < WARMUP_CALLS (2)? ──► calls++ ──► default
  ├─ tapes exist?
  │    └─ check guards (globals and builtins that the function uses, arg shapes/dtypes/strides, list len, errstate)
  │         ├─ HIT  ──► run C tape on pre-allocated scratch buffers
  │         │             ├─ FP flag raised & active in errstate? ──► discard & fallback to default!
  │         │             └─ clean ──► box outputs, clear+pop frame, return result
  │         └─ MISS ──► if n_tapes < MAX_TAPES (4), trace new specialization; else default
  └─ calls == WARMUP_CALLS ──► run Python dual-execution tracer once on copies, compile C tape, then make the ordinary call
```

## Key design decisions

### 1. CPython 3.12–3.14 PEP 523 frame lifecycle (verified)

CPython 3.12 passes a `_PyInterpreterFrame *` to `_PyFrameEvalFunction`. Unlike CPython 3.10, `_PyEval_EvalFrameDefault` itself clears the frame's strong references and pops it from `tstate->datastack` before returning. When our hook short-circuits execution and returns a `PyObject *` directly without calling `_PyEval_EvalFrameDefault`:

- **Eligibility check (`can_pop_fast`):** `frame->owner == FRAME_OWNED_BY_THREAD`, `frame->frame_obj == NULL`, `tstate->datastack_chunk != NULL`, and `(PyObject **)frame > &tstate->datastack_chunk->data[0]` (if `frame` sits at the start of a stack chunk, popping would need private `_PyThreadState_PopFrame` to free the chunk, so we simply fall back to `_PyEval_EvalFrameDefault`).
- **Debugger/profiler safety:** fall back immediately while `tstate->c_tracefunc != NULL || tstate->c_profilefunc != NULL || tstate->tracing != 0` or a PEP 669 monitoring tool has active global or per-code events, so `pdb`, `cProfile`, `coverage`, and `sys.monitoring` see every frame normally. The check reads live state, not a sticky instrumentation version, so replay resumes after detach (section 2).
- **Cleanup on early return:** `Py_CLEAR` each `frame->localsplus[0..co_nlocalsplus-1]`, set `frame->stacktop = 0`, `Py_CLEAR(frame->f_funcobj)`, `Py_CLEAR(frame->f_locals)`, `Py_DECREF(frame->f_code)`, and set `tstate->datastack_top = (PyObject **)frame`. Because we never link `frame` into `tstate->current_frame`, the caller's frame chain stays intact.
- **Cold-path cost:** measured at **~5.7 ns/call** on 1,000,000 calls to an empty non-NumPy Python function.

### 2. CPython 3.13 and 3.14 frame shim

CPython 3.13 and 3.14 keep the PEP 523 entry point and the per-interpreter frame stack, but replace the fields of `_PyInterpreterFrame` and the code that clears a frame. `_replay.c` therefore compiles one small frame shim per supported version instead of accessing the frame struct directly. The build gate accepts `PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030F0000` and `!defined(Py_GIL_DISABLED)`; a free-threaded build or any other version builds the module with `REPLAY_SUPPORTED == 0`, so `replay.supported()` is false and `replay.enable()` is a no-op.

| CPython | Executable | Function | Locals and stack | Entry stack pointer | Internal headers | Cleanup on fast pop |
|---|---|---|---|---|---|---|
| 3.12 | `PyObject *f_code` (strong) | `PyObject *f_funcobj` (strong) | `PyObject *localsplus[]` | `int stacktop` | `pycore_frame.h`, `pycore_ceval.h` | `Py_CLEAR` locals, `stacktop = 0`, clear `f_funcobj`/`f_locals`, `Py_DECREF(f_code)` |
| 3.13 | `PyObject *f_executable` (strong; code or non-code) | `PyObject *f_funcobj` (strong) | `PyObject *localsplus[]` | `int stacktop` | `pycore_frame.h`, `pycore_ceval.h`, `pycore_interp.h` | capture `stacktop`, set it to 0, `Py_CLEAR` each slot, `Py_CLEAR(f_locals)`, `Py_CLEAR(f_funcobj)`, `Py_DECREF(f_executable)` |
| 3.14 | `_PyStackRef f_executable` (deferred or strong; code or non-code) | `_PyStackRef f_funcobj` | `_PyStackRef localsplus[]` | `_PyStackRef *stackpointer` | `pycore_interpframe.h`, `pycore_stackref.h`, `pycore_ceval.h`, `pycore_interp.h` | save `stackpointer`, point it at `localsplus`, `PyStackRef_XCLOSE` each slot down to the base, `Py_CLEAR(f_locals)`, `PyStackRef_CLEAR(f_funcobj)`, `PyStackRef_CLEAR(f_executable)` |

The shim supplies four operations used by the hook:

- **`frame_get_code`** returns the `PyCodeObject *` or `NULL`. On 3.12 it reads `f_code`; on 3.13 it checks `PyCode_Check(f_executable)` without calling `_PyFrame_GetCode` (which asserts a code object); on 3.14 it rejects a null or tagged-integer `_PyStackRef`, borrows the object with `PyStackRef_AsPyObjectBorrow`, and checks `PyCode_Check`. A non-code frame falls back to `_PyEval_EvalFrameDefault` before the code-extra lookup.
- **`frame_get_func`** returns the `PyObject *` function (borrowed) or `NULL`, using `f_funcobj` directly on 3.12/3.13 and checking null/tagged int then borrowing on 3.14.
- **`frame_local_get`** reads a local slot as a borrowed `PyObject *`. On 3.14 a null or tagged-integer slot does not yield a pointer; the scalar-integer guard decodes `PyStackRef_UntagInt` directly so small integer arguments still specialize, while array/container args simply miss the guard and fall back.
- **`frame_clear_and_pop_fast`** mirrors the version's clear-and-pop for a thread-owned frame with `frame_obj == NULL`. On 3.14 the saved `stackpointer` is the authoritative top, including default arguments and closure cells that `initialize_locals` filled into `localsplus`; every slot up to it is closed with `PyStackRef_XCLOSE`. All three versions finish by setting `tstate->datastack_top = (PyObject **)frame`. Because `_PyFrame_ClearLocals`, `_PyFrame_ClearExceptCode`, `_PyEval_FrameClearAndPop` and `_PyThreadState_PopFrame` are not exported, the cleanup is replicated; it is only used when `frame->owner == FRAME_OWNED_BY_THREAD`, `frame->frame_obj == NULL`, and the frame lies above the first slot of the current datastack chunk and below `tstate->datastack_top`. Frames at the chunk boundary, with a materialized frame object, or owned by a generator/C stack fall back to `_PyEval_EvalFrameDefault`. The frame is never linked into `tstate->current_frame`, so the caller's frame chain remains intact.

**Debugger, profiler and PEP 669 monitoring coexistence.** A sticky per-code check such as `code->_co_instrumentation_version != 0` permanently disables replay after a tracer detaches once. Instead the hook checks live thread state on every entry: `tstate->c_tracefunc != NULL`, `tstate->c_profilefunc != NULL`, `tstate->tracing != 0`, and — on 3.12, 3.13 and 3.14 — whether any PEP 669 tool [[4]](#ref-4) is active. Active monitoring is read from the live tables: any non-zero byte in `tstate->interp->monitors.tools` (global events) or, when `code->_co_monitoring != NULL`, in `code->_co_monitoring->local_monitors.tools` (per-code events). The check does not cache its answer per code object, so `sys.settrace`, `cProfile` and `sys.monitoring` callbacks see every frame while attached, and replay resumes immediately when they detach or clear their events.

**Verification and benchmarks.** `tests/test_lazy_replay_pep523.py` verifies CPython 3.12, 3.13 and 3.14, including `sys.settrace`, `cProfile`, `sys.monitoring` with detach/resume, default arguments, reference-count hygiene and full `perceptron`/`char_rnn` bit-exact runs. The suite passes on Linux x86-64 with CPython 3.12.14, 3.13.15 and 3.14.10; CI runs the same file for the three versions on Linux x86-64 and macOS ARM64. `python -m prototypes.lazy.programs.replay_time` is the reproducible benchmark tool for `perceptron`, `char_rnn` and the corpus; its native Linux x86-64 CPython 3.13 measurements are recorded below.

### 3. Dual-execution tracing (no bytecode interpreter)

Which functions may be traced, and why the traced call has no effect that anyone can see, is in [replay-safety-design.md](replay-safety-design.md). In short:

When a function reaches `WARMUP_CALLS` (default 2, so one-shot functions like `run()` are never traced):

1. **Static check (once per `PyCodeObject`):** using stdlib `dis.get_instructions(code)` (and again for each Python helper called during tracing, like `forward` inside `loss_and_gradients`), refuse code that can have an effect outside the call: it stores a global or a closure variable, sets an attribute other than `shape`, imports, defines a class, catches an exception or opens a `with` block, among others. The hot function itself may not be a generator; a helper may.
2. **Input wrapping:** inspect `frame->localsplus[0..co_argcount-1]` and global `ndarray`s named in `code->co_names`:
   - `np.ndarray` (float64 or int64, C-contiguous or simple 2D view) → copied into a private layout-preserving shadow and wrapped in `TracedArray(shadow, buf_id)`. Nothing is copied back.
   - `dict` of arrays (e.g., `params` in `perceptron`) → a dictionary that can be read and not written, with traced shadow leaves; original dict is watched via `PyDict_Watch` so unchanged dict objects validate in O(1).
   - A NumPy module or `LazyNumPy` argument is guarded by exact identity (`IN_MODULE`) and replaced by the tracing proxy; an `np.float64` argument is guarded by exact value and type (`IN_NP_FLOAT64`).
   - `list[int]` (e.g., `inputs`, `targets` in `char_rnn`) → list of `_TracedInt(val, arg_idx, pos)` (a recording object, and not an `int` subclass, since C code would read the number inside one) so fixed-length loops unroll naturally while dynamic element indices become symbolic tape operands rather than baked constants.
   - `f_globals` NumPy binding (whether plain `numpy` or `LazyNumPy`) → a tracing `TracedNumPy` proxy in a namespace built for the single traced call. The module's own dictionary is never written.
3. **Dual execution:** every NumPy operation runs eagerly on the private copies **and** appends one IR op to the trace list. Helper functions like `forward(params, x)` inline automatically because Python executes them directly while `in_trace` is set!
4. **Automatic soundness aborts:** tracing aborts and marks the code object `REJECTED` if:
   - `__bool__`, `__int__`, or `__index__` is called on any **computed** `TracedArray` (data-dependent control flow).
   - An in-place write cannot be staged exactly: a non-contiguous or read-only input root, aliasing between different input roots, an overlapping in-place operand view inside one root (`a[1:] += a[:-1]`), a transposed shared-buffer write, or an unsupported in-place indexed pattern. Writes to contiguous caller/global roots and static strided/offset views are allowed since #543: they execute on private shadows and commit only after a clean replay (see [lazy-loop-design.md](lazy-loop-design.md#phase-2-transactional-writes-and-writable-views-543)).
   - An unsupported NumPy op, unsupported dtype/layout, `np.random` call, or untraced side-effecting call occurs.
   - A traced output escapes into an unsupported container or an exception is raised. A Python exception raised during tracing discards the shadows and the original call is rerun on untouched inputs, so eager NumPy's partial side effects and exception occur exactly once.
5. **Return template:** recursively walks the function's return value (`TracedArray`, `_TracedFloat`, `tuple`, `dict`, `list`, immutable scalar constants) to build a compact C return template. Non-input `TracedArray` outputs allocate fresh `np.ndarray`s on replay (sharing the same `PyArrayObject` if two return slots reference the same `buf_id`), a directly returned input root returns the caller's original array object after commit (`RET_INPUT_ARRAY`), and all non-returned intermediate buffers are pre-allocated scratch memory owned by the tape.

### 4. Guards and bit-exactness

Every replay executes a flat guard block in C before running instruction 0:

1. **Globals & builtins:** `PyDict_Watch` increments a monotonic `uint64_t` counter whenever any watched `f_globals` or `f_builtins` dict is modified. Checking both is 2 integer comparisons.
2. **Global array descriptors:** for each global `ndarray` read by the tape (e.g., `Wxh`, `Whh`, `Why`, `bh`, `by`), verify `PyArray_CheckExact`, `dtype`, `ndim`, `dims`, `strides`, and read the live `PyArray_DATA` pointer (so in-place weight updates like `Wxh += ...` hit the tape without invalidation!).
3. **Argument guards:**
   - Array args: `PyArray_CheckExact`, `dtype`, `ndim`, `dims`, `strides`.
   - Dict-of-array args (like `params`): fast path checks `arg == cached_dict && watched_ver == cached_ver` (skipping hash lookups when `params` is the same dict object with unmodified keys/bindings — note that in-place `params[name] -= ...` does **not** rebind dict entries, and we still verify each leaf array's `dims`/`strides` or pointer!); slow path looks up keys and verifies each leaf array.
   - `list[int]` args (like `inputs`, `targets`): `PyList_CheckExact`, `PyList_GET_SIZE == expected_len`, and each element `PyLong_CheckExact` unpacked into the tape's `dyn_ints[]` array with bounds check (`0 <= v < dim`, handling negative indices).
   - Scalar args (`int`, `float`, `np.float64`, module/`LazyNumPy`): exact value and/or type match as described in section 3; `np.float64` is a separate guard from Python `float` because it is a strong scalar.
   - Aliased shadowed inputs: every mutated `BUF_INPUT` root's byte span is checked disjoint from every other input root at guard time, so a tape compiled on non-aliased arguments misses and falls back if called with aliasing arrays.
4. **Floating-point exceptions & `np.errstate`:**
   - Before running the tape, read NumPy's current `errstate` error-mode bitmask (via NumPy's `_extobj_contextvar` / cached default check) and clear the 4 sticky hardware FP flags (`fpsr` on ARM64, `mxcsr`/`x87` on x86-64).
   - Run the tape. Each mutated input/global root executes on a shadow copy allocated for this call; execution is **transactional** because the shadow is copied back to the caller only after a clean run succeeds.
   - After the tape, read the hardware FP flags (`mrs fpsr` — 1 instruction on ARM64). If `(raised & active_err_mask) != 0`, discard scratch results and shadows without committing or allocating outputs, and fall back to `_PyEval_EvalFrameDefault`, so NumPy delivers the exact warning/exception on the exact Python line with original inputs untouched.

### 5. Flat C instruction tape ISA

Each tape holds:
- Pre-allocated 64-byte-aligned scratch buffers `double *scratch[n_scratch]` (with liveness-based reuse so dead intermediates share memory).
- A flat array `TapeOp ops[n_ops]` covering:
  - **`OP_MATMUL`**: invokes NumPy's own `np.matmul` gufunc inner `float64` loop directly on raw pointers and strides (supporting C-contiguous and transposed `.T` 2D operands with zero copy, guaranteed bit-identical to `@` and `np.dot`).
  - **`OP_UFUNC_UNARY` / `OP_UFUNC_BINARY`**: invokes NumPy's `PyUFuncGenericFunction` loop pointer directly (picking up `hotkernels.install()` replacements automatically), supporting contiguous 1D/2D, scalar broadcast (`stride == 0`), row broadcast `(M, N) op (N,)`, and column broadcast `(M, N) op (M, 1)`.
  - **`OP_FUSED_ELEM` / `OP_FUSED_REDUCE`**: invokes existing AOT fused kernels from `_fused.c` (e.g., `fuse_add_scaled_f64` for `grad + PENALTY * w`, `fuse_sum_squares_f64` for `np.sum(w ** 2)`, `fuse_max_s_v_f64` for `np.maximum(0, z)`, `fuse_sum3_f64` for `a + b + c`).
  - **Bit-exact reductions**: `OP_SUM_ALL` (pairwise sum matching NumPy's `PW_BLOCKSIZE=128` / `hotkernels` bit-exact sum, or NumPy's `add.reduce` loop), `OP_MEAN_ALL`, `OP_SUM_AXIS0` (row-by-row `add` loop, exact match to `np.add.reduce` on axis 0), `OP_SUM_AXIS1` (pairwise/row sum), `OP_MAX_AXIS1` (NaN-propagating row max matching NumPy).
  - **Memory / indexing / neural-net primitives**: `OP_COPY` (`memcpy`), `OP_ZEROS` (`memset`), `OP_FILL_CONST`, `OP_SET_DYN_IDX_CONST` (`dst[dyn_int] = c`), `OP_GET_DYN_IDX_SCALAR` (`scalar = src[dyn_int * stride0 + c_col]`), `OP_ADD_DYN_IDX_CONST` (`dst[dyn_int] += c`), `OP_GATHER_2D_ARANGE` (`dst[i] = src[i, idx[i]]`), `OP_SCATTER_ADD_2D_ARANGE` (`dst[i, idx[i]] += c`), `OP_MASK_ZERO_LE` (`if (cond[i] <= c) dst[i] = 0.0`, NaN-safe matching `cond <= c` false for NaN), `OP_CLIP_INPLACE` (NaN-safe clamp), `OP_SCALAR_ARITH` (`+`, `-`, `*`, `/`, `neg`, `log` on scalar slots).
  - **Buffer aliasing / in-place ops:** internal scratch buffers preserve exact recorded execution order, so patterns like `dscores = probs; dscores[arange(n), y] -= 1; dscores /= n` replay cleanly after `loss` has already read `probs`.

## Risks and CPython version coupling

- **CPython internal headers:** `_replay.c` defines `Py_BUILD_CORE` and includes the version's internal frame header for `_PyInterpreterFrame`. The fields moved from `f_code` (3.12) to `f_executable` (3.13) and to `_PyStackRef` tagged pointers and a `stackpointer` array (3.14), and frame cleanup is not exported on 3.13/3.14. Isolating frame access behind the per-version helpers in section 2 keeps future porting localized; the build gate covers 3.12–3.14 GIL builds and compiles a no-op elsewhere. Free-threaded builds are deliberately excluded because their tagged-reference and deferred-reference rules differ and cannot be reproduced by the GIL build's field layout.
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

### CPython 3.13 on Linux x86-64

Measured on native hardware with `python -m prototypes.lazy.programs.replay_time --size large --runs 5`: Intel Core i5-14600KF (Linux x86-64), CPython 3.13.15, NumPy 2.5.5, 5 alternating rounds, load average 3.1–5.8. Every program was verified bit-for-bit against plain NumPy before timing; one `get_lazy()` stand-in was reused for all runs of a program, as a caller with `np = get_lazy()` does. `Replay hits` and `tapes` count the five timed replay rounds (the two warm-up runs that compile tapes are before them). macOS ARM64 runs the test suite for all three CPython versions in CI; its native benchmarks were not taken on this Linux host.

| Program | NumPy (ms) | `install()` (ms) | `lazy+fuse` (ms) | `lazy+fuse+replay` (ms) | vs `install()` | vs NumPy | vs `lazy+fuse` | Replay hits | Tapes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `regression` | 37.87 | 37.79 | 31.96 | 30.48 | 1.24x | 1.24x | 1.05x | 0 | 0 |
| `attention` | 46.25 | 46.69 | 46.05 | 44.60 | 1.05x | 1.04x | 1.03x | 0 | 0 |
| **`perceptron`** | **44.18** | **37.23** | **36.04** | **27.65** | **1.35x** | **1.60x** | **1.30x** | **940** | **0** |
| **`char_rnn`** | **22.31** | **19.39** | **19.82** | **14.95** | **1.30x** | **1.49x** | **1.33x** | **145** | **5** |
| `particle_filter` | 388.38 | 323.41 | 295.59 | 296.44 | 1.09x | 1.31x | 1.00x | 0 | 0 |
| `veros_eos` | 263.29 | 257.28 | 99.45 | 99.31 | 2.59x | 2.65x | 1.00x | 0 | 0 |
| `veros_isoneutral` | 428.79 | 427.56 | 292.03 | 292.46 | 1.46x | 1.47x | 1.00x | 0 | 0 |
| `veros_tke` | 220.95 | 207.96 | 146.46 | 146.50 | 1.42x | 1.51x | 1.00x | 0 | 0 |
| `cavity_flow` | 191.90 | 188.52 | 63.94 | 64.24 | 2.93x | 2.99x | 1.00x | 0 | 0 |
| `hdiff` | 222.70 | 222.98 | 62.62 | 62.85 | 3.55x | 3.54x | 1.00x | 0 | 0 |
| `black_scholes` | 100.05 | 99.77 | 71.31 | 71.15 | 1.40x | 1.41x | 1.00x | 0 | 0 |
| `gray_scott` | 96.20 | 96.53 | 72.76 | 73.04 | 1.32x | 1.32x | 1.00x | 0 | 0 |
| `wave` | 80.36 | 81.09 | 63.26 | 63.98 | 1.27x | 1.26x | 0.99x | 0 | 0 |
| `trimesh_mesh` | 151.63 | 119.52 | 114.13 | 112.99 | 1.06x | 1.34x | 1.01x | 0 | 0 |
| `sklearn_metrics` | 1057.00 | 304.97 | 286.44 | 283.26 | 1.08x | 3.73x | 1.01x | 0 | 0 |
| `empyrical_stats` | 1060.27 | 517.85 | 435.47 | 436.68 | 1.19x | 2.43x | 1.00x | 0 | 0 |
| `skimage_pipeline` | 1148.02 | 1050.41 | 1027.65 | 1041.14 | 1.01x | 1.10x | 0.99x | 0 | 0 |
| `pandas_sales` | 449.30 | 383.09 | 360.89 | 365.73 | 1.05x | 1.23x | 0.99x | 0 | 0 |
| `astropy_timeseries` | 1644.86 | 1322.74 | 1159.03 | 1146.04 | 1.15x | 1.44x | 1.01x | 0 | 0 |
| `example` | 37.73 | 14.36 | 14.97 | 14.96 | 0.96x | 2.52x | 1.00x | 0 | 0 |
| `flame` | 115.76 | 69.60 | 70.97 | 70.96 | 0.98x | 1.63x | 1.00x | 0 | 0 |
| `azimint_naive` | 65.12 | 65.90 | 67.92 | 67.48 | 0.98x | 0.96x | 1.01x | 0 | 0 |
| `azimint_hist` | 93.83 | 57.95 | 57.51 | 57.73 | 1.00x | 1.63x | 1.00x | 0 | 0 |
| `mandelbrot1` | 94.46 | 87.87 | 96.53 | 97.20 | 0.90x | 0.97x | 0.99x | 0 | 0 |
| `mandelbrot2` | 145.00 | 136.13 | 143.57 | 143.59 | 0.95x | 1.01x | 1.00x | 0 | 0 |
| `make_decision` | 119.30 | 72.69 | 61.71 | 61.89 | 1.17x | 1.93x | 1.00x | 0 | 0 |
| `pandas_filter` | 162.16 | 67.41 | 49.83 | 49.69 | 1.36x | 3.26x | 1.00x | 0 | 0 |
| `equalize_hist` | 113.97 | 104.30 | 104.38 | 104.27 | 1.00x | 1.09x | 1.00x | 0 | 0 |

On CPython 3.13 `perceptron` drops from 37.23 ms under `install()` to **27.65 ms** with replay (**1.35x**; **1.60x** over NumPy; 940 hits) and `char_rnn` from 19.39 ms to **14.95 ms** (**1.30x**; **1.49x** over NumPy; 145 hits across 5 tapes, one per exec scope). The other 26 programs have 0 hits and stay within **0.99x–1.05x** of `lazy+fuse` (the sub-1.00x figures are run-to-run noise on programs replay never intercepts), preserving the large-array fusion gains: `hdiff` 3.55x, `cavity_flow` 2.93x, `veros_eos` 2.59x over `install()`.

## What changed in the building (empirical findings)

1. **Per-key global guard re-validation is essential for script-level loops.** In `min-char-rnn.py`, top-level loop variables (`n`, `p`, `smooth_loss`, `inputs`, `targets`) live in the same `f_globals` dict as `lossFun`. Guarding only on the whole-dict `PyDict_Watch` version invalidated the tape on every single iteration (0 hits). Adding a slow-path re-check of only the specific keys referenced by the tape (advancing `globals_ver` when all referenced bindings still match) brought `char_rnn` from 0 hits to 100% hit rate while keeping the untouched-dict fast path at 1 integer comparison.
2. **Branchless NEON for `OP_MASK_ZERO_LE` mattered by 5.4 ms.** A naïve `if (cond[j] <= thr) dst[j] = rep;` in `dhidden[hidden <= 0] = 0` suffered ~760,000 branch mispredictions across real mini-batches (+5.41 ms on Apple M1 Pro, completely erasing the replay win on real data while staying hidden on repeated identical batches!). A branchless `restrict` helper compiles to NEON `fcmge` + `bsl` and eliminates the stall; on quiet NaNs, ARM64 NEON's signaling `fcmge` sets `FPSR.IOC`, which our hardware FP check catches transactionally and falls back cleanly to NumPy.
3. **A recording must end before the fallback call runs.** When an outer driver function like `mlp_train.run` hits `_TraceAbort` (e.g., on `np.random.default_rng`), running `func(*args)` inside Python while the hook still took the thread for a recording one suppressed replay for all nested calls (`loss_and_gradients`) for the entire epoch. Returning a `TRACE_ABORTED` sentinel so that the hook ends the recording before it makes the ordinary call eliminated that penalty.
4. **CPython 3.12 `code->_co_instrumentation_version` persists after `sys.settrace(None)`.** Checking `code->_co_instrumentation_version != 0` permanently disabled replay after any tracer/debugger attached and detached once in the process. Checking `tstate->c_tracefunc != NULL || tstate->c_profilefunc != NULL || tstate->tracing != 0` preserves full debugger/profiler coexistence while resuming replay immediately after detach; the 3.13/3.14 port extends the check to live PEP 669 monitoring tables (finding 10).
5. **Dynamic negative indices cannot be pre-normalized per list slot.** The same `list[int]` element can index arrays of different leading dimensions inside one function (`x` of length 8 and `p` of length 16). Storing the raw signed integer and normalizing against each op's own `op->n` keeps negative indices and out-of-bounds checks 100% exact.
6. **`fuse_sum3_f64` operand order.** `fuse_sum3_f64(a, b, c)` computes `a + (b + c)`, so `(a + b) + c` must pass `(c, a, b)` to stay bit-identical to NumPy.
7. **`float(traced_scalar)` would lose the recording object.** CPython's `float(...)` returns a plain `float` whatever `__float__` gives it. The private namespace of the traced call therefore holds a `float` that returns the recording object, and the return template keeps it.
8. **The 3.13/3.14 frame cleanup routines are not exported.** `_PyFrame_ClearLocals`, `_PyFrame_ClearExceptCode`, `_PyEval_FrameClearAndPop` and `_PyThreadState_PopFrame` are internal-only, so the fast pop replicates each version's cleanup. On 3.14 the saved `stackpointer` is authoritative and every `localsplus` stackref up to it must be closed with `PyStackRef_XCLOSE`; default arguments are already filled into those slots by `initialize_locals`, so clearing only `co_nlocalsplus` slots or using raw `Py_DECREF` on tagged refs leaks one reference per replay. The default-argument test runs 5,000 replays and checks `sys.getrefcount` is unchanged on all three versions.
9. **`f_executable` is not always a code object.** CPython 3.13 stores the executable in `f_executable` (with `Py_None` in trampoline/entry frames), and 3.14 stores it as a `_PyStackRef` that can be null, tagged-int, or non-code. `_PyFrame_GetCode` asserts `PyCode_Check`; the shim checks first and falls back to `_PyEval_EvalFrameDefault` instead of passing a non-code pointer to `PyUnstable_Code_GetExtra`. On 3.14 scalar-integer guards decode tagged integers with `PyStackRef_UntagInt`, and `frame_get_func_new_ref` uses `PyStackRef_AsPyObjectNew`.
10. **Active PEP 669 monitoring has to be read live.** Checking only `c_tracefunc`/`c_profilefunc`/`tracing` left `sys.monitoring` callbacks bypassed when a compiled tape short-circuited the frame. Reading the live `interp->monitors.tools` and `code->_co_monitoring->local_monitors.tools` bytes on every intercepted frame makes global `PY_START`/`CALL` and per-code `LINE` events fire while attached, and clears the fallback immediately when events are cleared; tests cover all three on 3.12, 3.13 and 3.14.
11. **Benchmark harnesses must bind one lazy stand-in.** `get_lazy()` returns a new `LazyNumPy` object on every call. A benchmark that calls `get_lazy()` inside each timed run changes the program's global `np` every round, invalidating each tape's globals guard; `MAX_TAPES = 4` then fills with dead specializations and later runs miss every batch. `replay_time` reuses one `get_lazy()` per program, matching `np = get_lazy()` in user code; on CPython 3.13 that restores 940 hits and the 1.30x speedup on `perceptron`.
12. **The permanent-ineligibility path filter must not match the checkout root.** `code_is_permanently_ineligible` skipped any source filename containing `/hotkernels/`. In CI the checkout lives under `/home/runner/work/hotkernels/hotkernels/` and `/Users/runner/.../hotkernels/hotkernels/`, so every test function and corpus program was rejected before entering the hook: all counters stayed at zero while the same tests passed in a worktree whose path did not contain `hotkernels`. Narrowing the package check to `/hotkernels/src/` excludes the package's own modules without rejecting user and test code under a checkout directory of that name; `test_checkout_path_named_hotkernels_still_replays` covers it explicitly.

## Broader dtype and op coverage (issue 529)

The first prototype traced only `float64`/`int64` contiguous buffers and a small op set tailored to `perceptron` and `char_rnn`, so 26 of the 28 corpus programs recorded zero replay hits. The next increment extends the tape model to `float32`, `complex128` and `bool`, strided views, general broadcasting and axis reductions, with the goal of capturing small/medium-array programs such as `attention` (`float32`) and `make_decision` (`complex128`) while leaving non-hitting programs at ~1.00x and cold-path rejection near the current ~6–10 ns.

### Typed buffer and scalar ABI

- **Buffers are typed byte storage.** `BufSpec` records the NumPy typenum, shape, byte strides and an optional `BUF_VIEW` parent/offset. Scratch and output buffers remain contiguous 64-byte-aligned allocations sized in bytes from the typenum itemsize (`float64`/`int64` 8, `float32` 4, `bool` 1, `complex128` 16). A view is a `BUF_VIEW` slot pointing at `parent_ptr + offset` with its own shape/strides; resolving view pointers after input guards and scratch allocation is O(number of buffers) and needs no per-op fixup.
- **Scalar slots and constants are typed.** `ScalarVal` carries a typenum plus a 16-byte payload; `TapeOp.c0v/c1v` are typed constants (the old double `c0/c1` stay for the existing float64 fast paths). `float64` slots keep their existing layout and fast paths; `float32`, `complex128`, `int64` (including `argmin` indices) and `bool` use the same typed slot helpers, and scalar ufunc operations run NumPy's selected loop on scalar-sized buffers. Scalar return nodes carry their NumPy typenum so `np.float32`, `np.complex128`, `np.int64` and `np.bool_` values come back with the exact type and bits of the traced call.
- **Guards stay dtype- and stride-exact.** Array inputs/global arrays/dict leaves continue to verify `PyArray_CheckExact`, typenum, rank, dims and strides; mixed dtype guards fall back cleanly. Integer index slots written by reductions (`argmin`/`argmax`) share `dyn_ints[]` with input list slots and keep per-operation bounds checks, so no untrusted index can read or write outside a buffer.

### Views, broadcasting and reductions

- **Static slices, transpose/swapaxes and reshape views** produce `BUF_VIEW` descriptors (offset + strides), including a strided copy op when NumPy's `reshape` would copy. Static strided/offset views are writable since #543: in-place ufuncs on views go through the generic strided loops, static N-D scalar reads/writes use a one-element view, and writes into an input root stage its shadow transactionally. Mask, gather and dynamic-row writes still require a contiguous target; overlapping in-place operand views (`a[1:] += a[:-1]`) and aliasing between different input roots abort tracing and fall back to preserve exact aliasing semantics.
- **General strided ufunc execution** calls NumPy's own typed `PyUFuncGenericFunction` loop selected by the exact input/output typenums, resolving promotions with `ufunc.resolve_dtypes` and casting operands into scratch buffers when a mixed-type loop requires it. Operands are described by their broadcast byte strides; contiguous cases make one loop call, while broadcast/3D/view cases iterate the outer output dimensions and call the same inner loop on each innermost row. This preserves NumPy's float32/complex128 rounding and NaN/signed-zero semantics without hand-written special cases.
- **Typed matmul** selects the matmul gufunc loop for the operand dtypes and handles both 2D and batched 3D operands over arbitrary view strides (looping over the batch dimensions and invoking NumPy's existing matrix-multiply core).
- **Last-axis reductions** (`sum`, `mean`, `max`, `min`, `var`, `argmin`/`argmax`) operate over contiguous or strided view rows for `float32`/`float64` (and `argmin`/`argmax` on float dtypes), matching NumPy's pairwise-sum accumulation order, pairwise squared-deviation variance, NaN propagation and signed-zero rules. `keepdims` only changes the output shape; scratch outputs are materialized C-contiguous so a reduction over a swapped view cannot inherit a non-standard output layout. Scalar reductions write a typed scalar slot and return a typed NumPy scalar.
- **Constant arrays** (`np.tri`, extended `np.zeros`/`zeros_like` dtypes) are materialized once into scratch by a byte-copy op, so values that depend only on guarded shape/dtype do not turn into per-call Python work. `np.power`/integer exponents needed by elementwise expressions use the selected ufunc loop rather than hand-coded exponentiation.
- **Eligibility filter.** The permanent-ineligibility filter excluded every source file under `/prototypes/lazy/`, which also excluded the corpus's own user-level programs such as `attention.py`. The filter now excludes the layer internals but allows `/prototypes/lazy/programs/`, matching how tests and `delivery/` programs were already treated.

### Corpus findings and limits

- `attention` at the small size uses `float32` arrays and now hits replay for its transformer block (`block` is traced with its helpers inlined). At the large size its input exceeds the bare-array threshold and stays lazy before replay sees an `ndarray`, so it remains at 1.00x of `lazy+fuse` with no hits.
- `make_decision` at the small size reaches replay and records complex128 hits. In the straight-line increment its `for i in range(L)` loop unrolled 8,192 rows into ~49k ops (~0.7 s warm-up); the loop-aware IR of #542 ([lazy-loop-design.md](lazy-loop-design.md)) captures the counted loop as 10 ops (~42 ms warm-up), and replay remains ~2.2 ms (~4.25x over `lazy+fuse`). At the large size, its `LazyArray` leaf inputs above `AT_ONCE_BELOW` now enter the same 10-op replay loop tape via `IN_LAZY_ARRAY` (#535; see [lazy-loop-design.md](lazy-loop-design.md#phase-6-convergence-of-loop-ir-with-lazyfused-path-547)).
- `MAX_TAPE_ELEMS = 65_536` is unchanged; the small corpus targets fit within it, and all remaining non-hitting small programs stay within run-to-run noise of `lazy+fuse`.

### Verification results

`tests/test_lazy_replay_pep523.py` adds bit-exact tests for `float32`, `complex128` and `bool`, strided views, general broadcasts, 3D matmul, last-axis `sum`/`mean`/`max`/`min`/`var`/`argmin`/`argmax`, NaN/Inf/signed-zero/denormal edge values, dtype-mismatch fallbacks, float32/complex FP-exception transactional fallback, view-returning functions, and the small `attention` and `make_decision` corpus programs. The suite passes on CPython 3.12–3.14.

Native ARM64 measurements (Apple M1 Pro, macOS 27.2.1, CPython 3.13.12, NumPy 2.5.5; quickest of 7 rounds at `--size small`; bit-exact verified against plain NumPy):

| Program | NumPy ms | `install()` ms | `lazy+fuse` ms | `replay` ms | vs `install()` | vs NumPy | vs `lazy+fuse` | Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `attention` | 1.23 | 1.26 | 1.19 | **0.89** | 1.41x | 1.38x | **1.33x** | 70 |
| `perceptron` | 4.37 | 3.21 | 3.70 | **2.89** | 1.11x | 1.51x | **1.28x** | 140 |
| `make_decision` | 14.61 | 8.72 | 9.00 | **2.29** | 3.81x | 6.38x | **3.93x** | 7 |

Native x86-64 measurements (Intel Core i5-14600KF, Linux x86-64, CPython 3.14.10, NumPy 2.5.5; quickest of 7 rounds at `--size small`):

| Program | NumPy ms | `install()` ms | `lazy+fuse` ms | `replay` ms | vs `install()` | vs NumPy | vs `lazy+fuse` | Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `attention` | 1.27 | 1.26 | 1.25 | **0.81** | 1.57x | 1.57x | **1.55x** | 70 |
| `perceptron` | 5.65 | 4.97 | 4.90 | **4.00** | 1.24x | 1.41x | **1.22x** | 140 |
| `make_decision` | 11.63 | 6.96 | 7.23 | **1.45** | 4.79x | 8.01x | **4.98x** | 7 |

The remaining non-hitting small programs remained within `0.93x–1.06x` of `lazy+fuse` on ARM64 and `0.96x–1.08x` on x86-64 (the 0.25 ms `black_scholes` case was 1.00x/1.03x over 7 rounds). At large size, `perceptron` and `char_rnn` retained **1.36x/1.28x** (ARM64) and **1.29x/1.13x** (x86-64) over `lazy+fuse`, while `attention` and `make_decision` recorded 0 hits and stayed at 1.00x. Cold-path overhead for rejected non-NumPy calls was unchanged from the branch baseline on the same benchmark loop: **+16.4 ns vs +16.7 ns** on ARM64, and **+12.3 ns** on x86-64.

13. **Ufunc loop types must be resolved, not guessed.** Mixed `float32`/`float64` operands and strong NumPy scalar promotions (e.g. `attention`'s `float32` scores divided by `np.sqrt(width)`, a `float64` scalar) need a `double` loop: passing the `float32` buffer directly to that loop reads wrong bytes. `ufunc.resolve_dtypes` selects the exact loop input/output typenums and the tracer emits `OP_CAST_GEN` scratch casts when an operand's storage type differs from the loop input type.
14. **Reductions over swapped views can return non-standard output strides.** `np.max(w, axis=-1, keepdims=True)` on a `(4, 12, 4)` swapped view returns shape `(4, 12, 1)` with strides `(4, 16, 4)` on NumPy 2.5, not C-order. The tape scratch must normalize reduction outputs to C-contiguous storage before the next strided op reads them; otherwise the write order and the consumer's stride view disagree.
15. **View buffers need parent expansion in liveness.** A read through a `BUF_VIEW` must count as a read of its ancestor buffer in DCE and scratch-reuse tracking. Without this, `attention(...).swapaxes(0, 1).reshape(tokens, width)` copied from a view whose parent scratch had been eliminated as dead, producing garbage outputs despite every individual op passing its own test.
16. **Scalar slots must be typed for ufunc loops.** Reusing the double-only scalar slots for `float32`/`complex128` scalars misread the union payload and returned the wrong bits/types from `x.sum()`/`x.mean()`/`x.imag`-style scalar paths. `OP_UFUNC_SCALAR_GEN` runs the resolved ufunc loop on scalar-sized buffers, and `RET_FLOAT` converts through the scalar's typenum rather than assuming `double`.
17. **NumPy's `var` uses a pairwise sum of squared deviations; sequential accumulation is off by an ulp.** `np.var` on the second (float64) layer norm of `attention` differed by one ulp (4.4e-16) when accumulated sequentially; a pairwise helper matching NumPy's `pairwise_sum` recursion restores bit-exactness for both `float32` and `float64`.
18. **Class and module body code objects need an explicit filter.** After allowing `/prototypes/lazy/programs/`, CPython 3.13's frame hook encountered `_Input`'s class-body frame (co_flags 0) in the small `char_rnn` harness; the trace callback's permanent-reject path returned a result without executing the class body, leaving a class with no `read` method. Permanent ineligibility now requires `CO_OPTIMIZED`, and nested generator-expression/local-cell stores are checked recursively rather than rejected wholesale.

## Op, indexing, view, and dtype parity (#537)

The previous section covered `float32`, `complex128`, `bool`, and static slice views. Common NumPy code still hits silent trace aborts on non-contiguous input mutations, overlapping view updates, boolean masks, `np.where`, typed `np.clip`, bitwise operators, integer-array indexing, and smaller/unsigned/half numeric types. This section specifies the parity additions for non-reduction operations in PEP 523 replay, the ownership contract for returned views, and the cases that remain NumPy fallbacks.

### Views and transactional mutations

- **Strided, offset, and reversed input mutations:** A writable non-contiguous `BUF_INPUT` root (such as `a[::2]` or `a[::-1]`) is now shadowed transactionally when it has no zero-stride broadcast axis (`stride == 0` with `dim > 1`) and its total byte span from minimum to maximum offset does not exceed `MAX_SHADOW_SPAN_BYTES = 64 MiB`. Before execution, `replay_tape_execute` allocates a 64-byte-aligned shadow spanning `[min_off, max_off + itemsize)` and copies only the logical elements of `b` with `replay_copy_strided_same_layout`. After FP-flag checks pass, only those logical elements are copied back to the caller's array, leaving untouched stride gaps intact.
- **Overlapping same-root views:** When an in-place binary ufunc (`a[1:] += a[:-1]`), `ufunc(..., out=view)`, or slice assignment (`a[1:] = a[:-1]`, `a[:] = a[::-1]`) reads and writes overlapping views of the same root buffer (except an identical same-address view such as `a[1:] += a[1:]`), the tracer materializes the overlapping source operand into a fresh scratch buffer via `OP_COPY_STRIDED` before writing. Dynamic-loop views whose runtime address offset changes across iterations still abort if they alias on the same root.
- **View return ownership (`RET_VIEW`):** Returning a view preserves NumPy's ownership, strides, writeability, and memory sharing instead of copying into a new contiguous array:
  - Views whose root is `BUF_INPUT` (`IN_ARG_ARRAY`, `IN_DICT_ARRAY`, `IN_GLOBAL_ARRAY`) materialize with `PyArray_NewFromDescr` and `PyArray_SetBaseObject` pointing to the caller's `cur_arr`. Mutating the returned view mutates the caller's array, and `shares_memory(out, arg)` is `True`.
  - Views whose root is an internal `BUF_SCRATCH` buffer promote that root to `BUF_OUTPUT` and add it to `output_bufs`, so the returned view points into the fresh `out_arrs[root]` with `base is out_arrs[root]`.
  - Views of `IN_LAZY_ARRAY` inputs continue to abort tracing so lazy identity semantics stay unchanged.
  - `arr.T` converts lazily via `_as_view()` into a zero-copy `BUF_VIEW` for all non-`OP_MATMUL` operations and returns, and `arr.real` / `arr.imag` expose zero-copy `BUF_VIEW` views on `complex64` and `complex128` arrays (and on real arrays).
  - Transactional input commits happen after `build_return_node` succeeds, so OOM during view object creation never leaks a partial mutation.

### Indexing

- **Rank and basic indexing:** `MAX_DIMS` increases from `4` to `8`. Basic indexing supports `Ellipsis` (`...`), `np.newaxis` (`None`), negative/stepped slices, scalar view fill (`OP_FILL_VIEW`), and broadcast or type-casting view assignment (`OP_COPY_VIEW`, checking broadcast compatibility instead of equal element counts).
- **Boolean masks:**
  - `_TracedMask` (used for the `OP_MASK_ZERO_LE` fast path on contiguous `float64` `dhidden[hidden <= 0] = 0`) now materializes on demand via `_TracedMask._materialize()` when combined with `&`, `|`, `^`, `~`, or `np.where`.
  - `a[mask]` returns a `_TracedMaskedSlice` proxy that supports `a[mask] = scalar` (`OP_MASK_SET_SCALAR`, accepting `mask.ndim <= a.ndim` matching leading dimensions), `a[mask] = b[mask]` (`OP_WHERE`), and `a[mask] += s` / `-=` / `*=` / `/=` (`OP_MASK_UFUNC_SCALAR`). `OP_MASK_UFUNC_SCALAR` invokes NumPy's typed ufunc loop only on `True` elements so masked-out elements never raise spurious floating-point warnings or exceptions.
  - `np.where(cond)` with one argument and `np.argwhere` abort tracing. `y = a[mask]` and `np.nonzero` are recorded with a length that depends on the data ([lazy-replay-bitmask-design.md](lazy-replay-bitmask-design.md)).
- **Integer-array indexing:**
  - 1-axis gather (`a[idx]`, `a[:, idx]`, `np.take(a, idx, axis=...)`) records `OP_TAKE_AXIS` for `int32` and `int64` N-D index arrays over strided sources.
  - 2-axis paired gather (`a[i_arr, j_arr]`, `a[np.arange(n), idx]`) records `OP_GATHER_2D` across all supported dtypes (preserving the `OP_GATHER_2D_ARANGE` fast path for contiguous `float64`).
  - Axis-0 scatter (`a[idx] = val`, including trailing broadcast or scalar values) records `OP_SCATTER_AXIS` with last-write-wins semantics.
  - All three normalize negative indices against the indexed dimension and trigger `runtime_fallback` if any index is out of bounds. General N-D multi-array broadcast fancy indexing beyond 1D paired gather remains unsupported.
- **Static and dynamic scalar writes:** `OP_SET_STATIC_IDX_SCALAR` and `OP_SET_DYN_ELEM` extend to all 14 dtypes, including complex scalars and 0-D `arr[()] = val`. Variable-extent slice bounds inside loops (such as `syrk`'s `:i+1`) remain uncaptured and fall back to unrolled/plain execution.

### Operations

- **Bitwise and logical operators:** `&`, `|`, `^`, `~`, `&=`, `|=`, `^=`, `<<`, `>>`, `np.logical_and`, `np.logical_or`, `np.logical_xor`, and `np.logical_not` on `TracedArray`, `_TracedMask`, and `_TracedScalar` (all routed through NumPy's typed ufunc loops).
- **Conditional selection:** 3-argument `np.where(cond, x, y)` emits `OP_WHERE` with arbitrary N-D broadcasting, exact `np.result_type` promotion (casting operands when needed via `OP_CAST_GEN`), and raw-byte selection that preserves `-0.0` and NaN bit patterns.
- **Typed `np.clip` and `arr.clip`:** Supports all 14 dtypes (`float32`, `complex128`, `float16`, `complex64`, signed/unsigned integers, `bool`), `None` bounds (lowering one-sided clips to `np.maximum` / `np.minimum`), array bounds, strided views, and distinct `out=`. General `clip` emits `OP_UFUNC_TERNARY_GEN` calling NumPy's exact `np._core.umath.clip` loop (`nin=3`), preserving exact NumPy NaN, signed-zero, complex lexicographical order, and `lo > hi` behavior. Finite-bound contiguous `float64` `np.clip` retains the existing `OP_CLIP_INPLACE` fast path.
- **Expanded ufunc and array-function coverage:** Adds unary `positive`, `fabs`, `sign`, `rint`, `floor`, `ceil`, `trunc`, `exp2`, `expm1`, `log2`, `log10`, `log1p`, `cbrt`, `reciprocal`, `tan`, `arcsin`, `arccos`, `arctan`, `sinh`, `cosh`, `arcsinh`, `arccosh`, `arctanh`, `radians`, `degrees`, `conj`/`conjugate`, `isnan`, `isinf`, `isfinite`, `signbit`; binary `floor_divide`, `remainder`, `fmod`, `copysign`, `hypot`, `arctan2`, `fmax`, `fmin`, `left_shift`, `right_shift`; `out=` on 1-arg and 2-arg `__array_ufunc__` (copying overlapping `out=` operands safely); scalar comparisons (`<`, `<=`, `>`, `>=`) on `_TracedScalar` returning `_TracedScalar(np.bool_)` (still aborting on Python truthiness); and `np.ones`, `np.ones_like`, `np.full`, `np.full_like`, `np.take`, `np.real`, `np.imag`, `np.ndindex`, `arr.astype()`, and `arr.copy()`.

### Element types and cast semantics

- **14 numeric and boolean dtypes:** `bool`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, `float16`, `float32`, `float64`, `complex64`, and `complex128`.
- **Direct bit-exact conversions (`OP_CAST_GEN` and scalar writes):**
  - IEEE-754 binary16 conversions (`replay_half_to_float`, `replay_half_to_double`, `replay_float_to_half`, `replay_double_to_half`) use round-to-nearest-even without double rounding, preserve sign of zero and quiet NaN payloads, and raise hardware `FE_OVERFLOW`/`FE_UNDERFLOW` on narrowing float-to-half conversions.
  - Integer-to-float conversions (`int64`/`uint64` to `float32` or `float16`) convert directly without intermediate `double` rounding.
  - Float-to-integer casts check for `NaN`, `Inf`, and out-of-range values at runtime and trigger `runtime_fallback` (so NumPy emits its exact `RuntimeWarning` and clamped/platform result when enabled).
  - Complex-to-real `astype` aborts tracing so NumPy preserves `ComplexWarning`.
- **Scalar input guards:** `IN_SCALAR_BOOL`, `IN_SCALAR_COMPLEX`, and `IN_NP_SCALAR` guard Python `bool`, `complex`, and any supported `np.generic` scalar argument by exact type and bytes.
- **Explicitly unsupported dtypes:** `longdouble`/`clongdouble` (platform-dependent ABI), `datetime64`/`timedelta64`, `object`, string/bytes, and structured dtypes abort tracing cleanly.

### What changed in the building

- **Volatile FP sinks for software binary16 casts:** `replay_fp_raise_invalid()`, `replay_fp_raise_overflow()`, and `replay_fp_raise_underflow()` store to a `volatile double` sink so `-O3` compilers never optimize away hardware `FPSR`/`MXCSR` flags during inline `float64`/`float32` ↔ `float16` conversions.
- **Zero-op view tapes:** Functions that only slice or transpose an input array (`return x[::2]`, `return x.T`) pass the empty-op gate when `RET_VIEW` return nodes are present and compile as view-returning tapes.
- **Raw `float64` scalar payloads in `loop_transforms.py`:** `_constant_double()` unpacks 8-byte IEEE-754 `bytes` payloads alongside numeric constants emitted by `_cast_scalar()`.
- **Cross-platform fallback test dtype:** Because `np.longdouble` aliases `float64` on macOS ARM64, the cross-platform unsupported-dtype factory fallback test uses `np.timedelta64` alongside `float64`/`float32`/`int64`/`uint8`/`complex128`/`bool`.

### Parity verification and native benchmarks

`tests/test_lazy_replay_parity.py` verifies bit-exact results, dtypes, shapes, strides, memory sharing, writeability, warnings, `errstate(all='raise')` exceptions, refcounts, and fallback cases across 78 test parameterizations (with `tests/test_lazy_replay_pep523.py` and the loop test suites totaling 292 cases locally).

Native single-threaded corpus measurements (`replay_time`, `small` size, quickest of 5 rounds, `OPENBLAS_NUM_THREADS=1`):

| Program | ARM64 NumPy (ms) | ARM64 replay (ms) | ARM64 vs NumPy | x86-64 NumPy (ms) | x86-64 replay (ms) | x86-64 vs NumPy |
|---|---:|---:|---:|---:|---:|---:|
| `attention` | 1.22 | 0.96 | 1.27x | 1.28 | 0.96 | 1.33x |
| `perceptron` | 4.42 | 2.88 | 1.54x | 8.41 | 6.78 | 1.24x |
| `char_rnn` | 6.62 | 18.91 | 0.35x | 6.91 | 23.72 | 0.29x |
| `make_decision` | 13.62 | 2.19 | 6.21x | 20.52 | 1.73 | 11.85x |
| `seidel_2d` | 2.33 | 0.17 | 13.51x | 2.34 | 0.16 | 14.17x |
| `syrk` | 0.68 | 0.25 | 2.66x | 0.66 | 0.24 | 2.71x |
| `local_maxima` | 11.72 | 13.20 | 0.89x | 11.90 | 14.31 | 0.83x |
| `wdist` | 0.67 | 0.06 | 10.57x | 0.60 | 0.11 | 5.31x |

ARM64 was measured on Apple M1 Pro (Python 3.12.7, NumPy 2.5.5); x86-64 on Intel Core i5-14600KF (`taskset -c 0`, Python 3.14.10, NumPy 2.5.5). Every program matched plain NumPy bit-for-bit (`exact = yes`).

Parity feature microbenchmarks (median of 7 rounds x 100 calls, 1024 elements or 256 x 16):

| Case | ARM64 NumPy (µs) | ARM64 replay (µs) | ARM64 speedup | x86-64 NumPy (µs) | x86-64 replay (µs) | x86-64 speedup |
|---|---:|---:|---:|---:|---:|---:|
| Boolean mask + `np.where` (`float64`, 1024) | 7.76 | 5.54 | 1.40x | 6.60 | 3.80 | 1.74x |
| Typed `np.clip` (`float32`, 1024) | 2.43 | 0.97 | 2.50x | 1.49 | 0.28 | 5.41x |
| Typed `np.clip` (`complex128`, 1024) | 4.57 | 3.23 | 1.41x | 2.53 | 1.50 | 1.68x |
| Strided view mutation (`float64`, 1024) | 0.89 | 5.14 | 0.17x | 0.96 | 2.62 | 0.37x |
| `np.take` + 2D gather (`float32`, 256 x 16) | 3.82 | 21.40 | 0.18x | 2.72 | 12.95 | 0.21x |
| Mixed `float16`/`int32`/`complex64` casts (1024) | 4.30 | 13.68 | 0.31x | 10.10 | 15.87 | 0.64x |
| `loop_bench.invariant_if` (small, 64) | 46.70 | 0.32 | 144.25x | 72.45 | 0.47 | 155.22x |
| `loop_bench.invariant_if` (large, 1024) | 407.69 | 1.07 | 380.87x | 622.59 | 1.30 | 480.60x |

Elementwise `np.clip`, masked `np.where`, and `invariant_if` (previously rejected on `bool` scalars and now lowered cleanly) show 1.40x–5.41x and 144x–481x speedups. The three cold-path cases (`strided_view_mut`, `take_gather`, `mixed_f16_i32_c64`) trade single-op throughput for transactional strided-shadow safety and exact generic per-element cast/gather semantics when used standalone, while keeping straight-line multi-op functions eligible for replay.

## Lazy and large-input eligibility (issue 535)

Under `fuse.enable()`, values larger than `AT_ONCE_BELOW = 32_768` arrive as `LazyArray`s rather than bare `ndarray`s. Before this change, two limits blocked large corpus targets from hitting tape replay:

1. `MAX_TAPE_ELEMS = 65_536` rejected intermediates like `attention` large's `(4, 256, 256)` scores (`65_536` elements passed, but `w_up` `(256, 1024)` with `262_144` elements aborted).
2. Replay accepted only top-level concrete `LazyArray` leaves (`IN_LAZY_ARRAY`). Dict arguments (`params` in `attention.block`), module globals, and in-place mutations on concrete `LazyArray` leaves all aborted, while pending `LazyArray` arguments burned warmup calls and `trace_fails`.

### Design choice: concrete-leaf hand-off without forcing pending graphs

We compare two designs for `LazyArray` arguments above `AT_ONCE_BELOW`:

- **Approach A (chosen) — concrete-leaf hand-off with pending-argument warmup skips:** Replay extracts the underlying `ndarray` in C whenever a `LazyArray` is already a computed, non-strict, non-view leaf (`_steps == ()`), across positional arguments (`IN_LAZY_ARRAY`), dict values (`IN_DICT_LAZY_ARRAY`), and module globals (`IN_GLOBAL_LAZY_ARRAY`). Pending `LazyArray` arguments are skipped during warmup (up to `MAX_PENDING_SKIPS = 32` per code object) without incrementing `calls` or `trace_fails` and without forcing graph cuts.
- **Approach B (rejected) — eagerly calling `gather()` on pending `LazyArray` arguments at function entry:** Breaks cross-function fusion in `veros_isoneutral` (`get_drhodT`), `veros_tke` (`_adv_superbee`, `_calc_cr`, `limiter`), and `hdiff`, and risks computing unused, strict, or failing nodes prematurely.

For example, in `attention` at `--size large`, `block` runs four times in a chain. Call 0 receives a concrete `float32` `LazyArray` leaf `x` and a dict of `float32` `LazyArray` weights; block 0 compiles and returns a concrete `float64` `ndarray`. Call 1 promotes `x` to `float64` (because `attention` divides by `np.sqrt(width)`), so calls 1–3 compile and hit a second `float64` `ndarray` tape while `block` 0 reuses its `float32` leaf tape on later runs. Meanwhile, `veros_eos` (`1,081,600` elements) and `veros_tke` (pending helper args) stay on `lazy+fuse` with zero forced graph cuts.

### Size and scratch arena budgets

- **`MAX_TAPE_ELEMS = 262_144`:** Raises the per-array tape element cap from `65_536` to `262_144` (`1 MiB` for `float32`, `2 MiB` for `float64`), fitting large `attention` (`(4, 256, 256)` and `(256, 1024)`) inside L2/L3 cache while excluding `veros_eos` (`1.08M` elements) and `hdiff` (`10.8M` elements) where `lazy+fuse` tiled kernels belong. `MAX_TAPE_BASE_ELEMS = 4_000_000` remains the cap for counted-loop base arrays.
- **Live-range-packed `Tape.scratch_arena`:** `_plan_scratch_arena()` packs `BUF_SCRATCH` slots with non-overlapping loop-aware live ranges into a single 64-byte-aligned allocation (`t->scratch_arena`). A `BUF_SCRATCH` slot whose first access is not a full write keeps the conservative `[0, len(ops)]` span so dirty bytes are never aliased.
- **Memory caps:** Each tape is capped at `MAX_TAPE_SCRATCH_BYTES = 32 MiB`, and total live scratch memory across all compiled tapes is tracked in `replay_total_scratch_bytes` (`stats()["scratch_bytes"]`) and capped at `MAX_TOTAL_SCRATCH_BYTES = 128 MiB`. Exceeding either limit rejects tape registration cleanly and falls back to NumPy / `lazy+fuse`.

### Safety invariants for lazy inputs and fast large-tensor kernels

- **Strictness and view rejection:** Strict `LazyArray`s (`node.strict` or `_seen[1]`) and lazy views (`_steps != ()`) are rejected during both tracing and C guard checking.
- **Exclusive ownership for mutable `LazyArray` leaves:** A `LazyArray` leaf may be mutated in place (for example `seidel_2d` on a large concrete `LazyArray`) only when `graph.observer is None`, the underlying `ndarray` is writeable, `held.doubted` is False and `held.doubtful is None`, and no pending graph node or view holds another reference (`Py_REFCNT(held) == 2` and `Py_REFCNT(node) == 2` in C). If any consumer or view shares the cell, replay rejects and falls back to `lazy+fuse`, preserving pre-mutation values for pending reads.
- **Identity and view returns:** `RET_INPUT_ARRAY` returns `in->cur_obj`, so returning a mutated `LazyArray` leaf preserves object identity (`res is a`). Returning a view of a `LazyArray` input remains aborted (`RET_VIEW`).
- **Large-tensor kernel fast paths:** Profiling large `attention` (`256 × 1024`) showed a bottleneck in a generic C loop: `replay_exec_cast_gen` ran a per-element switch for every N-D contiguous cast. We add N-D contiguous and inner-contiguous typed loops to `replay_exec_cast_gen` for common exact widening/narrowing pairs (`float32 <-> float64`, `int32/int64/bool -> float32/float64`, `float32/float64/complex64 -> complex128`). A maximum or a minimum is made by NumPy's own loop, because the sign of a zero and the NaN that is returned depend on how that loop is built ([replay-safety-design.md](replay-safety-design.md)).

### What changed in the building (issue 535)

- **Immediate tape teardown on `replay.clear()`:** `CodeEntry` nodes are tracked on an intrusive `replay_live_entries` list so `replay.clear()` immediately frees every compiled tape and its `scratch_arena`, returning `stats()["scratch_bytes"]` to `0` instead of waiting for code re-entry or garbage collection.
- **CPython 3.12–3.14 exclusive-ownership calibration:** CPython 3.14 uses borrowed stack references, so `_lazy_input_is_mutable()` calibrates `_UNSHARED_SLOT_RC` at import time (`sys.getrefcount` of an object held by one slot and one local) alongside the C `Py_REFCNT == 2` check on `_Cell` and `Node`.
- **Zero-op and lazy-input post-trace fallback:** The traced call's result is always thrown away, and the ordinary call runs with the caller's original `LazyArray` objects, whether or not a tape came out of the trace.
- **Outer-loop convergence test thresholds:** `tests/test_lazy_loop_convergence.py` raises its large-vector and grid test sizes (`_OUTER_VEC = 270_000`, `_OUTER_GRID = (520, 520)`) to stay above the new `MAX_TAPE_ELEMS = 262_144` limit.

### Native benchmarks (issue 535)

Single-threaded native `replay_time` (`--size large`, quickest of 3 rounds, `OPENBLAS_NUM_THREADS=1`; x86-64 pinned with `taskset -c 0`, all results bit-exact against plain NumPy):

| Program | ARM64 `lazy+fuse` (ms) | ARM64 `replay` (ms) | ARM64 vs `lazy+fuse` | ARM64 vs NumPy | x86-64 `lazy+fuse` (ms) | x86-64 `replay` (ms) | x86-64 vs `lazy+fuse` | x86-64 vs NumPy | `hits` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `attention` | 31.35 | 27.59 | **1.14x** | 1.09x | 69.36 | 63.18 | **1.10x** | 1.07x | 12 |
| `make_decision` | 68.79 | 22.41 | **3.07x** | 6.41x | 103.91 | 16.37 | **6.35x** | 12.04x | 3 |
| `seidel_2d` | 48.57 | 2.50 | **19.39x** | 20.54x | 50.80 | 1.94 | **26.24x** | 27.29x | 3 |
| `wdist` | 4.16 | 0.40 | **10.46x** | 14.54x | 5.70 | 0.51 | **11.24x** | 15.34x | 3 |
| `perceptron` | 24.04 | 16.59 | 1.45x | 2.08x | 39.77 | 36.72 | 1.08x | 1.44x | 570 |
| `cavity_flow` | 62.78 | 41.10 | 1.53x | 3.97x | 74.40 | 44.86 | 1.66x | 5.58x | 3 |
| `gray_scott` | 75.20 | 46.79 | 1.61x | 2.39x | 77.99 | 40.57 | 1.92x | 3.43x | 3 |
| `wave` | 67.21 | 24.25 | 2.77x | 3.96x | 75.77 | 16.52 | 4.59x | 6.69x | 3 |
| `regression` | 33.03 | 33.19 | 1.00x | 1.18x | 72.88 | 74.14 | 0.98x | 1.08x | 0 |
| `veros_eos` | 73.72 | 74.16 | 0.99x | 1.80x | 119.10 | 120.80 | 0.99x | 3.09x | 0 |
| `veros_isoneutral` | 197.60 | 209.04 | 0.95x | 1.10x | 375.66 | 376.67 | 1.00x | 1.53x | 0 |
| `veros_tke` | 104.66 | 110.06 | 0.95x | 1.00x | 170.89 | 174.60 | 0.98x | 1.43x | 0 |
| `hdiff` | 31.57 | 35.08 | 0.90x | 2.21x | 77.65 | 77.57 | 1.00x | 4.10x | 0 |
| `black_scholes` | 93.81 | 92.49 | 1.01x | 1.04x | 95.85 | 95.05 | 1.01x | 1.39x | 0 |

Nightly `fusion_time --size large --runs 3 --replay` (`--memory default` on x86-64, C core + fused kernels + replay enabled, matching `.github/workflows/nightly.yml`):

- **ARM64 (Apple M1 Pro, Python 3.14.6):** `attention` **28.96 ms** vs `32.73 ms` `lazy` (**1.13x** vs `lazy`, **1.06x** vs NumPy, **1.11x** vs `installed`); `make_decision` **22.92 ms** (**6.32x** vs NumPy); `seidel_2d` **2.62 ms** (**19.19x** vs NumPy); `wdist` **0.41 ms** (**14.20x** vs NumPy); `veros_eos` **77.37 ms** (**1.91x** vs NumPy); `veros_isoneutral` **204.54 ms** (**1.14x** vs NumPy); `veros_tke` **96.26 ms** (**1.11x** vs NumPy).
- **x86-64 (Intel Core i5-14600KF, Python 3.14.10):** `attention` **65.83 ms** vs `68.50 ms` `installed` (**1.06x** vs NumPy); `make_decision` **16.09 ms** (**11.99x** vs NumPy); `seidel_2d` **1.63 ms** (**21.32x** vs NumPy); `wdist` **0.54 ms** (**13.65x** vs NumPy); `veros_eos` **115.55 ms** (**3.25x** vs NumPy); `veros_isoneutral` **373.56 ms** (**1.53x** vs NumPy); `veros_tke` **172.65 ms** (**1.60x** vs NumPy).
- **Scratch arena footprint (`attention.block`):** Naive scratch sum of **20,475,904 bytes** packs into **9,967,616 bytes** (**2.05x** reduction; **11,022,336 bytes** total across both `block` and `layer_norm` tapes, under the **32 MiB** per-tape and **128 MiB** global caps).
- **Cold-path rejected-call overhead:** On 200,000 calls to an uneligible Python function, overhead is **+15.19 ns** (`41.64 ns -> 56.83 ns`) on ARM64 and **+33.63 ns** (`41.46 ns -> 75.09 ns`) on x86-64.

## Tape reuse across recreated code objects and exec (issue 538)

Compiled replay tapes live in `PyCodeObject` extra storage (`PyUnstable_Code_GetExtra`). That per-code-object attachment causes two distinct misses during repeated `exec` runs:

1. **Fresh `f_globals` dict on a reused `PyCodeObject`.** Harnesses such as `char_rnn` in `prototypes/lazy/programs/corpus.py` compile the script once and run `exec(compiled, scope)` with a new `scope` dict each time. `lossFun.__code__` is the same object across runs, so `CodeEntry` already holds the compiled 1,472-op tape, but `replay_tape_check_guards` requires `f_globals == t->expected_globals && t->globals_wd->alive`. Every run therefore misses on its first call and re-traces and recompiles the tape (~8–10 ms), leaving small `char_rnn` slower under `replay` (~14.7 ms on ARM64, ~11.5 ms on x86-64) than `lazy+fuse` (~6.5 ms and ~4.55 ms).
2. **Fresh `PyCodeObject` from repeated `compile()` or `exec(source, scope)`.** Recompiling the same source text creates a new `PyCodeObject` whose extra slot is `NULL`. Every run pays full warmup calls and full re-tracing even when the bytecode, constants, names, and signature are identical.

[Issue 538](https://github.com/sofeikov/hotkernels/issues/538) solves both problems in C (`_replay_cache.c`, `_replay_parse.c`, `_replay_exec.c`, `_replay.c`) without touching the Python dual-execution tracer.

### Canonical `CodeKey`

Each cacheable tape is indexed by a canonical `CodeKey` serialized from the immutable structure of a `PyCodeObject`:

- Signature counts and flags (`co_argcount`, `co_posonlyargcount`, `co_kwonlyargcount`, `co_flags`).
- Function identity strings (`co_name`, `co_qualname`).
- Unspecialized bytecode bytes from `PyCode_GetCode(code)` (never `co_code_adaptive`, which mutates during adaptive specialization).
- Name tuples (`co_names`, `PyCode_GetVarnames(code)`, `PyCode_GetCellvars(code)`, `PyCode_GetFreevars(code)`) and `co_exceptiontable`.
- Type-tagged and bit-exact `co_consts`: `None`, `bool` (distinct from `int`), `int` (`int64` fast path or canonical decimal digits for big ints), `float` (64-bit IEEE-754 representation so `+0.0` and `-0.0` stay distinct; a NaN opts out, since `x in (nan,)` depends on the object), `complex` (128-bit representation), `str` (UTF-8 bytes), `bytes`, `Ellipsis`, recursive `tuple`, `frozenset` (elements serialized in the order of iteration, which a `for` over the set shows), and nested `PyCodeObject` up to depth 8. Any unknown constant object or key exceeding 256 KiB returns `NULL` and opts out of cross-code caching cleanly.

`CodeKey` omits `co_filename`, `co_firstlineno`, and `co_linetable` because warnings, exceptions, and tracebacks fall back to the live Python frame (`_PyEval_EvalFrameDefault`). Lookup compares both a 64-bit FNV-1a hash and full byte equality (`memcmp`), so hash collisions never alias distinct code objects.

### Five-kind `GlobalGuard` and atomic `f_globals` rebinding

To validate a tape safely against a new `f_globals` dict (or mutated globals on the same dict), each referenced global entry is classified at registration time into one of five guard kinds:

| Guard kind | Matches | Validation rule | Held reference |
|---|---|---|---|
| `GG_ABSENT` | Name not in `f_globals` | Key absent in `f_globals` | None (`obj == NULL`) |
| `GG_EXACT_REF` | Immutable primitive (`None`, `bool`, `int`, `float`, `complex`, `str`, `bytes`, primitive `tuple` up to depth 4), or non-weakrefable custom object | Type + exact value/bits match (`replay_primitive_equal`) for primitives; pointer identity for non-weakrefable custom objects (`t->cacheable = 0`) | Strong ref to guard value |
| `GG_BOUND` | Any object that the traced call did not look at | The name is bound, and not to `None`, `True`, `False` or `...` | None |
| `GG_WEAKREF` | `numpy`, `LazyNumPy`, and functions and types imported from `numpy` | `PyWeakref_GetRef` (CPython 3.13+) / `PyWeakref_GetObject` (3.12) yields live pointer `== cur` | Weakref only (zero strong ref to user object) |
| `GG_HELPER` | Same-module pure helper `PyFunctionObject` (`__globals__ is f_globals`, the caller's builtins, empty `__closure__`, primitive `__defaults__`/`__kwdefaults__`) | `cur` is a `PyFunctionObject` in the current `f_globals` with empty closure, matching `CodeKey`, and equal defaults/kwdefaults | `CodeKey` + primitive defaults/kwdefaults (zero strong ref to helper or its `__globals__`) |

`IN_MODULE` inputs use the same weakref rule: weakrefable module/namespace objects (including `LazyNumPy`) store a weakref so a cached tape never keeps user namespace instances alive; non-weakrefable stand-ins fall back to a strong ref and set `t->cacheable = 0`.

When `replay_tape_check_guards` sees either `f_globals != t->expected_globals` or a stale `globals_wd->ver`, it runs a **two-pass check**:

1. **Read-only validation:** Verify every `GlobalGuard` against `f_globals` and verify every `IN_GLOBAL_ARRAY` key exists in `f_globals` with matching exact `ndarray` dtype, shape, strides, and writeability. Return `0` immediately on any mismatch without mutating `t`.
2. **Atomic rebind:** Once all checks pass, acquire `WatchedDict` for `f_globals` (replacing `t->globals_wd` when `f_globals` changed and incrementing `globals_rebinds`), update `t->globals_ver`, and refresh each `IN_GLOBAL_ARRAY`'s `cached_arr`.

### Reference-counted `Tape` and bounded LRU code-content cache

`Tape` carries an intrusive reference count (`refs`), `cacheable`, and a reentrancy guard (`in_use`) so the same compiled tape can live in both `CodeEntry.tapes[]` and the global code-content cache (`CODE_CACHE_MAX_ENTRIES = 128`, up to `MAX_TAPES = 4` specializations per key):

- **Cold-path preservation:** `replay_eval_frame` checks `code_is_permanently_ineligible`, `frame_is_instrumented`, `frame_can_pop_fast`, and `args_or_globals_suggest_numpy` before touching the cache. Functions with `co_nfreevars > 0` or `func->__closure__ != NULL` never attach from or insert into the code-content cache.
- **Zero-warmup reuse:** When a fresh `CodeEntry` (or one reset after `replay_generation` bump) passes `args_or_globals_suggest_numpy` and `replay_cache_size() > 0`, `replay_cache_attach` hashes the function's `CodeKey`, prunes any dead tapes (`replay_tape_is_dead`), attaches matching live tapes into `entry->tapes[]` with `replay_tape_incref`, increments `code_cache_hits`, and runs the fast path on call 1.
- **Dead-tape and LRU eviction:** A tape is dead when its builtins dictionary died, when a builtin that it uses was replaced, or when any `GG_WEAKREF` or weakref `IN_MODULE` target was collected. Dead tapes are evicted first on attach or insert; full cache keys are evicted least-recently-used.
- **Lifecycle:** `replay.clear()` clears the code-content cache (`replay_cache_clear()`) and increments `replay_generation`. `replay.disable()` preserves the cache across enable/disable rounds, matching the `replay_time.py` contract.
- **Stats:** `replay.stats()` exposes `code_cache_hits`, `code_cache_entries`, and `globals_rebinds`.

### What changed in the building (issue 538)

1. **Weakrefable `LazyNumPy` stand-ins:** `LazyNumPy` in `prototypes/lazy/namespace.py` used `__slots__` without `"__weakref__"`, which prevented `PyWeakref_NewRef` from referencing `get_lazy()` instances passed into `exec` scopes (such as `char_rnn`). Adding `"__weakref__"` at the end of `LazyNumPy.__slots__` keeps `_core.c`'s name-resolved slot offsets intact and lets `LazyNumPy` namespaces use `GG_WEAKREF` and weakref `IN_MODULE` guards without keeping stand-ins alive.
2. **Helper function attributes:** `GG_HELPER` does not look at the helper's `__dict__`. The traced call can only call the helper, and a look at any attribute of it stops the trace, so attributes cannot bypass the guards.

### Verification and native measurements (issue 538)

`tests/test_lazy_replay_cache.py` (24 cases across Python and C core modes) passes alongside `tests/test_lazy_replay_pep523.py` (56 cases) on macOS ARM64 and Linux x86-64.

**Native ARM64 `replay_time` (Apple M1 Pro, CPython 3.13.12, NumPy 2.5.5, quickest of 5 rounds, `OPENBLAS_NUM_THREADS=1`, bit-exact):**

| Program | Size | NumPy ms | `install()` ms | `lazy+fuse` ms | `replay` ms | vs `install()` | vs NumPy | vs `lazy+fuse` | Hits | Tapes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `char_rnn` | `small` | 7.15 | 5.94 | 6.38 | **4.58** | 1.30x | 1.56x | **1.39x** | 15 | 0 |
| `char_rnn` | `large` | 32.30 | 27.61 | 28.20 | **12.71** | 2.17x | 2.54x | **2.22x** | 150 | 0 |
| `attention` | `small` | 1.29 | 1.32 | 1.30 | **1.27** | 1.04x | 1.02x | **1.02x** | 100 | 0 |
| `perceptron` | `small` | 4.54 | 3.55 | 3.74 | **3.03** | 1.17x | 1.50x | **1.23x** | 100 | 0 |
| `make_decision` | `small` | 14.86 | 8.16 | 8.42 | **2.17** | 3.77x | 6.86x | **3.89x** | 5 | 0 |

**Native x86-64 `replay_time` (Intel Core i5-14600KF, CPython 3.14.10, NumPy 2.5.5, quickest of 5 rounds, `taskset -c 0`, `OPENBLAS_NUM_THREADS=1`, bit-exact):**

| Program | Size | NumPy ms | `install()` ms | `lazy+fuse` ms | `replay` ms | vs `install()` | vs NumPy | vs `lazy+fuse` | Hits | Tapes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `char_rnn` | `small` | 7.08 | 6.04 | 6.18 | **4.74** | 1.27x | 1.49x | **1.30x** | 15 | 0 |
| `char_rnn` | `large` | 30.99 | 25.47 | 25.19 | **12.04** | 2.11x | 2.57x | **2.09x** | 150 | 0 |
| `attention` | `small` | 1.70 | 1.27 | 1.69 | **1.53** | 0.83x | 1.11x | **1.10x** | 100 | 0 |
| `perceptron` | `small` | 8.06 | 7.59 | 7.29 | **6.49** | 1.17x | 1.24x | **1.12x** | 100 | 0 |
| `make_decision` | `small` | 18.24 | 11.44 | 8.63 | **1.83** | 6.26x | 9.97x | **4.72x** | 5 | 0 |

**Repeated `exec(source, fresh_scope)` microbenchmark (3 calls per fresh `PyCodeObject`, mean ms per `exec` round, `OPENBLAS_NUM_THREADS=1`):**

| Workload | ARM64 uncached ms | ARM64 cached ms | ARM64 speedup | x86-64 uncached ms | x86-64 cached ms | x86-64 speedup |
|---|---:|---:|---:|---:|---:|---:|
| 10-step RNN block (straight-line) | 4.70 | **0.42** | **11.3x** | 8.53 | **1.09** | **7.84x** |
| `row_energy` `(128, 64)` (loop IR) | 1.55 | **0.066** | **23.4x** | 3.54 | **0.052** | **68.7x** |

**Cold-path rejected-call overhead (`noop` over 1,000,000 calls, quickest of 5 rounds):**

- **ARM64:** disabled `24.52 ns`, empty cache `39.82 ns` (`+15.30 ns`), 64-entry populated cache `38.63 ns` (`+14.10 ns`); with `np` in `f_globals`: disabled `24.54 ns`, empty cache `41.86 ns` (`+17.32 ns`), populated `38.19 ns` (`+13.65 ns`).
- **x86-64 (`taskset -c 0`):** disabled `19.05 ns`, empty cache `40.69 ns` (`+21.64 ns`), 64-entry populated cache `38.07 ns` (`+19.02 ns`); with `np` in `f_globals`: disabled `17.79 ns`, empty cache `36.59 ns` (`+18.80 ns`), populated `39.16 ns` (`+21.37 ns`).

## Complete typed reduction coverage (issue 539)

This section covers the design for complete typed reduction support in PEP 523 replay across all 14 standard NumPy dtypes (`bool`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`).

### Scope

- Operations: `sum`, `mean`, `max`/`amax`, `min`/`amin`, `var`, `argmin`, and `argmax`.
- Call forms: both `ndarray` methods and `np.*` functions, including positional arguments such as `np.sum(x, 0)` and `np.argmax(x, 1)`.
- Axes: `None`, positive or negative `int`, `tuple[int, ...]`, and empty tuple `()`, with `keepdims=True` or `keepdims=False`.
- Layouts: C-order, F-order / `.T`, strided slices, negative strides, and broadcast (zero-stride) views.
- Keyword arguments: `dtype`, `initial`, `where`, `out`, `ddof`, `mean`, and `correction` (matching NumPy 2.x signatures).

### Existing fast paths preserved

The existing fast paths stay unchanged when default kwargs hold:

- `OP_SUM_ALL` and `OP_MEAN_ALL` for contiguous `float64` `axis=None`, `keepdims=False`.
- `OP_SUM_AXIS0` and `OP_SUM_AXIS1` for 2D contiguous `float64`.
- `OP_MAX_AXIS1` for 2D contiguous `float64` with `axis in (1, -1)`.
- `OP_FUSED_REDUCE` fused kernel matching.
- `OP_REDUCE_LAST` for `float32`/`float64` last-axis or contiguous all-element reductions with default kwargs.
- `OP_ARGMIN_LAST` is extended to all 14 dtypes and strided/transposed views so scalar `_TracedInt` dynamic indexing works uniformly.

### New tape VM opcodes

Three opcodes extend the VM without touching the straight-line fast paths:

1. `OP_REDUCE_GEN` executes general typed `sum`, `max`, and `min`.
   - Calls NumPy's own `PyUFuncGenericFunction` for `np.add`, `np.maximum`, or `np.minimum` on `acc_typenum`.
   - Schedules axes in `NpyIter` `KEEPORDER` order: drop size-1 axes, stable-sort descending by `|in_stride|` (treating zero-stride broadcast axes as outermost), and coalesce adjacent axes that share `is_red` and have contiguous `in`/`out`/`where` strides.
   - Chunks casts in blocks of 8,192 elements (`NPY_BUFSIZE`) when `in_typenum != acc_typenum` using `replay_cast_elem`, matching NumPy's buffered conversion order.
   - Handles `where` masks with maximal contiguous `True` runs along the inner axis, matching `PyUFunc_MaskedStridedLoop` (for example, `np.sum(x, where=mask)` splits at `False` entries). Every boolean byte `!= 0` counts as `True`.
   - Accumulates integer and boolean `RED_SUM` in `uint64_t` and truncates modularly to `acc_typenum` to avoid signed overflow undefined behavior.
   - Supports `RED_FLAG_HAS_INITIAL`, `RED_FLAG_KEEPDIMS`, and `RED_FLAG_WHERE_FALSE`. For `axis=()`, casts each element to `acc_typenum` and combines with the initial value (or copies when `max`/`min` has no `initial`) so `sum([-0.0], axis=())` gives `+0.0` and `initial=-0.0` preserves `-0.0`.
2. `OP_ARGMIN_GEN` executes N-D `argmin` and `argmax` over any single axis or C-order flattened `axis=None`, producing `int64` (`NPY_INTP`) outputs (or casting to `out` when `out` has another dtype).
   - Supports all 14 dtypes, strided/transposed views, `keepdims`, and `out`.
   - Checks `isnan` before `<` or `>` for `float16`, `float32`, `float64`, `complex64`, and `complex128` so quiet NaNs do not raise `FE_INVALID`. The first NaN (in either real or imaginary part for complex) wins immediately.
   - Uses lexicographic `(real, imag)` order for complex values and treats every non-zero byte as `True` for `bool`.
   - Keeps the first index on ties.
3. `OP_CHECK_COUNT` guards dynamic `where` counts for `mean` (`rcount > 0`) and `var` (`rcount > ddof`).
   - Falls back unconditionally to Python/NumPy when any element violates the count condition, so `"Mean of empty slice"` and `"Degrees of freedom <= 0 for slice"` warnings match NumPy even under `np.errstate(all='ignore')`.

### Exact `mean` and `var` composition

`mean` and `var` compose `OP_REDUCE_GEN` with typed ufuncs to match `numpy._core._methods`:

- Both divide by `np.intp(rcount)` (or `np.intp(rcount) - ddof`) so `float16`, `float32`, and `complex64` divide at NumPy's resolved precision (`float64` or `complex128`) before casting back.
- `mean` uses `float64` accumulation for `bool`/integer inputs and `float32` accumulation with a `float16` cast back for `float16` inputs.
- `var` computes squared deviations as `diff.real * diff.real + diff.imag * diff.imag` for complex inputs and `np.square(diff)` for real and integer inputs.
- Concrete scalar `rcount` values are validated at trace time. Dynamic `where` array counts are validated at trace time and guarded at runtime by `OP_CHECK_COUNT`.

### Explicit NumPy-fallback cases

The tracer aborts to plain NumPy (preserving exact results, dtypes, warnings, and exceptions) for:

1. Multi-axis non-contiguous or mixed-sign-stride floating-point or complex `sum`, `mean`, or `var` (neither C-contiguous nor F-contiguous, with more than one reduced axis), where `NpyIter` internal multi-axis buffering controls rounding order.
2. Complex-to-real or complex-to-integer narrowing via `dtype=` or `out=` (emits `ComplexWarning`).
3. Explicit non-inexact `dtype=` (integer or `bool`) on `mean` or `var`.
4. `mean` with `rcount == 0` or `var` with `ddof >= rcount` (emits `RuntimeWarning`; checked at trace time and via `OP_CHECK_COUNT` at runtime for dynamic `where`).
5. Zero-size `max`/`min` without `initial`, `max`/`min` with `where` and no `initial`, zero-size `argmin`/`argmax`, tuple `axis` on `argmin`/`argmax`, or invalid arguments/shapes/axes (raises NumPy `ValueError`, `TypeError`, or `AxisError`).
6. Non-standard dtypes outside the 14 replay dtypes, conflicting `ddof=` and `correction=` kwargs on `var`, or `where` masks with non-bool dtype.
7. Any watched floating-point exception flag via the existing transactional rollback path.

### What changed in the building (issue 539)

1. **`out=` accumulation order for `mean` and `var`:** `numpy._core._methods._mean` and `_var` reduce into `out` first (converting to `out`'s dtype) and then divide `out` in place. Reducing in `float64` and casting afterward differed by 1 ULP on `np.mean(f64, out=f32)`. `_mean_gen` and `_var_gen` now reduce into `out_ta` first when `out` is provided.
2. **F-contiguous `var` order:** NumPy computes `arr - arrmean` preserving F-order (`KEEPORDER`). `_var_gen` transposes F-contiguous rank >= 2 inputs (along with `axis`, `where`, `mean`, and `out`) to C-order views, computes `var`, and copies multi-dimensional results back to C-order via `OP_COPY_STRIDED`.
3. **0-D complex `.real` and `.imag` views:** `np.subtract` on two 0-D `complex128` arrays produces a `np.complex128` scalar (`np.generic`). `TracedArray.real` and `.imag` now construct 0-D `BUF_VIEW` offsets directly over complex scalars so 0-D `np.var` replays without aborting.
4. **Inner-contiguous guard on `OP_REDUCE_LAST`:** `_can_use_legacy_reduce_last` now checks `strides[-1] == dtype.itemsize` for last-axis reductions so F-contiguous inputs route to `OP_REDUCE_GEN` and match NumPy's `KEEPORDER` accumulation order bit-for-bit.
5. **Typed fast loops in `OP_REDUCE_GEN`:** Contiguous integer/bool `RED_SUM` (`bool`/`int32`/`uint32`/`int64`/`uint64` -> `int64`/`uint64`) and contiguous cast chunks (`bool`/`int32`/`int64`/`float32` -> `float64`, `float64` -> `float32`) use direct typed loops plus a 128-element stack cast buffer, turning `bool+int64 sum/mean/var` from `0.43x` (`102.76 us`) into `2.21x` (`19.93 us`) on ARM64.

### Verification and native measurements (issue 539)

`tests/test_lazy_replay_reductions.py` (490 cases across Python and C core modes) passes alongside the full replay and loop test suite (**842 passed, 0 failed**) on both macOS ARM64 (CPython 3.14.6) and Linux x86-64 (CPython 3.14.10).

**Typed reduction microbenchmarks (`OPENBLAS_NUM_THREADS=1`, quickest of 5 rounds, bit-exact):**

| Workload | ARM64 NumPy µs | ARM64 replay µs | ARM64 speedup | x86-64 NumPy µs | x86-64 replay µs | x86-64 speedup |
|---|---:|---:|---:|---:|---:|---:|
| `c128` 3D `sum(0,2)+mean+var` | 37.23 | **33.54** | **1.11x** | 30.35 | **21.97** | **1.38x** |
| `bool+int64` `sum/mean/var` | 43.98 | **19.93** | **2.21x** | 30.38 | **16.15** | **1.88x** |
| `f64` `axis=0` `sum+mean+var(ddof=1)` | 24.19 | **13.26** | **1.82x** | 20.42 | **8.25** | **2.47x** |
| `dlfs` `argmax(1)+sum(pred==t)` | 3.51 | **1.80** | **1.95x** | 2.44 | **1.46** | **1.68x** |
| `f64` `where` `sum+mean` | 66.50 | **49.12** | **1.35x** | 61.34 | **27.32** | **2.25x** |
| `f64` `sum(axis=1, out=o)` | 3.70 | **3.11** | **1.19x** | 3.19 | **1.96** | **1.63x** |

**Native `replay_time --size small --runs 5` regression check (bit-exact, `OPENBLAS_NUM_THREADS=1`, x86-64 with `taskset -c 0`):**

| Program | ARM64 NumPy ms | ARM64 replay ms | ARM64 vs `lazy+fuse` | x86-64 NumPy ms | x86-64 replay ms | x86-64 vs `lazy+fuse` | Hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| `attention` | 1.29 | **0.61** | **1.96x** | 1.25 | **0.64** | **1.96x** | 50 |
| `perceptron` | 4.55 | **2.65** | **1.36x** | 6.73 | **5.24** | **1.17x** | 110 |
| `char_rnn` | 6.55 | **4.34** | **1.37x** | 4.86 | **3.38** | **1.30x** | 15 |
| `veros_eos` | 6.64 | **6.12** | **1.00x** | 18.70 | **6.94** | **0.99x** | 0 |
| `make_decision` | 13.39 | **1.69** | **4.70x** | 11.33 | **1.07** | **6.51x** | 5 |
| `seidel_2d` | 2.24 | **0.18** | **12.15x** | 1.80 | **0.15** | **10.62x** | 5 |
| `wdist` | 0.69 | **0.08** | **6.49x** | 0.57 | **0.07** | **5.91x** | 5 |

**Cold-path rejected-call overhead (`noop` over 500,000 calls, quickest of 5 rounds):**

- **ARM64:** disabled `38.72 ns`, enabled `62.80 ns` (`+24.08 ns`).
- **x86-64 (`taskset -c 0`):** disabled `23.67 ns`, enabled `40.13 ns` (`+16.46 ns`).

### What changed in the building (replay VM unification)

1. **Canonical IR opcodes and `OP_SPECS`:** The replay VM collapsed redundant opcode variants into 28 canonical IR opcodes (`TapeOp.fast_kind` selects the specialized C kernel once at parse time in `_replay_parse.c`), driven by `OpSpec` metadata in `replay_ir.py`.
2. **Direct `fuse.py` DAG planning:** `replay_opt.py` replaced hardcoded elementwise pair peepholes with `fuse.plan_for_outer`, compiling multi-op and strided float64 DAGs into `OP_FUSED_PROGRAM` executed directly in C via `_fused.exec_compiled_ptr()`. `OP_FUSED_PROGRAM` translates `_fused.c` `FE_*` flags to normalized `FP_*` flags so watched exceptions roll back cleanly on ARM64 and x86-64.
3. **Single loop execution engine:** The VM now handles dynamic trip counts (`IN_DYN_INT`), cyclic buffer rotations (`OP_ROTATE`), loop-local array rebinding, and per-call oversized/rotated scratch (`BUF_LARGE_SCRATCH`), replacing the separate `outer_loop.py` tracer and `_fused.compile_loop`/`run_loop` runner.

## Recommendation and next steps

The prototype demonstrates that zero-friction PEP 523 function-entry tape replay is **both feasible and high-impact**: **1.38x–1.39x** over eager `hotkernels.install()` (**1.60x–2.06x** over plain NumPy) on Apple M1 Pro (CPython 3.12), and **1.30x–1.35x** over `install()` (**1.49x–1.60x** over NumPy) on Linux x86-64 (CPython 3.13), on both `perceptron` and `char_rnn`, 100% bit-exact. The frame-access code is isolated behind the per-version shim in section 2, which covers CPython 3.12, 3.13 and 3.14 GIL builds.

Next steps:
- **Direct CBLAS / micro-GEMV for small `N == 1` matmuls:** `char_rnn`'s 3,750 `(100, 100) @ (100, 1)` calls still go through NumPy's `matmul` gufunc loop; evaluating whether direct `cblas_dgemv` or small-matrix kernels stay bit-exact could unlock further headroom.

## References

1. <a id="ref-1"></a>B. Cannon and D. Viehland. 2016. PEP 523 – Adding a frame evaluation API to CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0523/>. Defines `_PyInterpreterState_SetEvalFrameFunc` and `PyCodeObject` extra storage used to intercept Python frame evaluation without modifying user code.
2. <a id="ref-2"></a>A. Gal, B. Eich, M. Shaver, D. Anderson, D. Mandelin, M. R. Haghighat, B. Kaplan, G. Hoare, B. Zbarsky, J. Orendorff, J. Ruderman, E. W. Smith, R. Reitmaier, M. Bebenita, M. Chang and M. Franz. 2009. Trace-based just-in-time type specialization for dynamic languages. In *Proceedings of the 30th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '09)*, 465–478. <https://doi.org/10.1145/1542476.1542528>. Trace-once, guard-and-replay execution with silent fallback on guard failure.
3. <a id="ref-3"></a>J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, et al. 2024. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '24)*, 929–947. <https://doi.org/10.1145/3620665.3640366>. TorchDynamo's PEP 523 frame interception and guard-based specialization design; this prototype takes the function-entry interception and guards while omitting bytecode rewriting and runtime codegen.
4. <a id="ref-4"></a>M. Shannon. 2021. PEP 669 – Low Impact Monitoring for CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0669/>. Defines `sys.monitoring`'s global and per-code event tables and says PEP 523 plugins must respect its semantics; this design checks those live tables before replaying a frame.
