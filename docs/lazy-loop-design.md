# Loop-aware specialization and optimization in the lazy layer

**Status: implemented through Phase 6 ([#541](https://github.com/sofeikov/hotkernels/issues/541)–[#547](https://github.com/sofeikov/hotkernels/issues/547)). Temporal blocking over affine 2D stencils is now implemented in [lazy-temporal-blocking-design.md](lazy-temporal-blocking-design.md); general polyhedral scheduling and speculative runtime conflict checking remain optional future backends.** This is the design for the umbrella issue [#540](https://github.com/sofeikov/hotkernels/issues/540), following [lazy-pep523-replay-design.md](lazy-pep523-replay-design.md), [lazy-replay-design.md](lazy-replay-design.md) and [lazy-fusion-design.md](lazy-fusion-design.md). The package ships it as part of `hotkernels.install(replay=True)`; the lazy graph around it is developed in [`prototypes/lazy/`](../prototypes/lazy/).

## Summary

- **Loops become a first-class structured node in a guarded loop-aware IR, not more unrolling and not a special opcode bolted onto a flat tape.** A counted loop is captured once as a body plus an induction variable, explicit loop-carried state (scalars and buffers), bounds guards and loop-local scratch. Nested loops are loop nodes inside loop nodes.
- **No annotations.** The PEP 523 frame hook still decides which functions are hot and when to trace. During the one tracing call, loop boundaries are detected (with `sys.monitoring`/a temporary trace hook or an instrumented iterator, aided by `dis` as a hint), the body is recorded once, and the next iteration is checked for the same operation/shape pattern before the loop tape is accepted. Anything else falls back to `_PyEval_EvalFrameDefault`.
- **Writes become transactional so real loops can replay.** Reads and writes of caller/global arrays and strided/offset views are staged in a shadow or write set and committed only after a clean replay. A guard miss, watched floating-point flag or exception discards the shadows and runs NumPy's exact path with the inputs untouched.
- **Loops are classified before they are optimized.** Each loop gets a conservative dependence class from affine access summaries: **independent**, **reduction**, **recurrence/scan**, **affine stencil**, or **unknown**. Only transformations that class proves legal are applied, and every output element keeps its exact sequence of IEEE operations.
- **The first wins are small and immediate.** Capturing `for i in range(n)` once removes the unrolled 49k-op tape and ~0.7 s compile for small `make_decision`, bounds tape size and compile time for loop-shaped functions, and allows large base arrays when each iteration touches only a bounded row. Transactional writes make mutating `loops.py` functions eligible. Only then come dependence analysis and the per-class optimizations.
- **Polyhedral compilation supplies the analysis and transformation theory for the affine subset, not the whole architecture.** Simple affine dependence tests (Banerjee-style) and dependence-distance classification come first; a full polyhedral scheduler (tiling, skewing, wavefront) is an optional later backend for affine stencil nests, not a dependency for the first slices.
- **The test set is extended deliberately.** The four `loops.py` programs and the corpus are the real-world suite; a focused microbenchmark suite adds the classes they do not cover. The other 17 programs of issue 298 are not in the tree; a subset worth keeping can be brought back later.

## Problem and motivation

[#529](https://github.com/sofeikov/hotkernels/issues/529) broadened PEP 523 tape replay to `float32`, `complex128`, `bool`, strided views, broadcasts, 3D matmuls and last-axis reductions. At `--size small` on native hardware it moved `attention` from 1.19 ms to 0.89 ms (1.33x over `lazy+fuse`) on Apple M1 Pro and 1.25 ms to 0.81 ms (1.55x) on Intel i5-14600KF, and `make_decision` from 9.00 ms to 2.29 ms (3.93x) and 7.23 ms to 1.45 ms (4.98x). At `--size large`, `perceptron` and `char_rnn` kept 1.36x/1.28x (ARM64) and 1.29x/1.13x (x86-64) over `lazy+fuse`.

Loops are where that stops:

- The tape is straight-line. Small `make_decision` works only because its 8,192-row loop is unrolled into ~49k ops and compiled in ~0.7 s; the large 81,920-row version needs ~491k ops and gets 0 hits. Any real loop-shaped function hits the same wall.
- Before #543, mutating loops and views aborted tracing: replay required pure functions, and views were read-only. All four `loops.py` programs (from issue 298) write into arrays or views and read no replay benefit at parity with eager `hotkernels.install()`. #543 now stages caller and global writes in shadows with transactional fallback and supports writable static views, so the small mutating loops replay (see [Phase 2](#phase-2-transactional-writes-and-writable-views-543)).
- The lazy/fused path handles large-array time loops but has no loop or dependence model: it builds/plans per iteration, and loops over rows or elements below `AT_ONCE_BELOW` are made at once with no graph. There is no notion of an independent iteration, a reduction or a stencil dependence.

Writing a loop down as thousands of unrolled nodes costs compile time, tape memory and code size, and throws away the object an optimizer needs: the loop itself. The same loop body could be executed in C with the induction variable as a slot and the per-iteration operations fused, with loop-invariant guards hoisted once.

## Constraints and principles

- **No user annotations.** No decorators, no `scan`/`fori_loop` rewrites, no source changes. `replay.enable()` / the lazy stand-in detect loops at runtime from ordinary Python code.
- **Bit-exact NumPy semantics.** Results, dtypes, signed zeros, NaNs, ties, warnings and exceptions match NumPy. No operation is reassociated or contracted; any transformation must preserve each output element's exact sequence of operations.
- **Transactional fallback.** A specialized tape or transformed loop commits side effects only on a clean run. Otherwise it falls back to `_PyEval_EvalFrameDefault` with inputs and globals unchanged. Debuggers, profilers and PEP 669 monitoring continue to see every frame normally [[1]](#ref-1)[[2]](#ref-2).
- **Conservative analysis.** Anything not proven is classed unknown and executed safely (sequential replay of the body in C, or plain Python fallback). There are no false-independent classifications.
- **Measured hillclimb.** Every capability lands as a measured, bit-exact change on native ARM64 and x86-64, with no regression on the corpus's existing hits or cold-path overhead. Rejected attempts are recorded in this document, as in the kernel logs.
- **One IR.** The straight-line tape becomes the degenerate single-block case of the loop-aware IR. The later lazy/fused convergence uses the same loop node and dependence model; the two stacks do not grow separate loop dialects.

## Proposed design

### 1. Guarded loop-aware IR

The current tape is a flat array of `TapeOp`s over typed buffers and scalar slots. The proposal keeps the typed values and op set and adds structure:

- **Values**: typed buffers (including strided views) and typed scalars, with explicit loop-local scratch lifetime. Buffers larger than `MAX_TAPE_ELEMS` are allowed when an iteration accesses only bounded views/rows; only the loop-local scratch is sized by a tile or row.
- **State**: explicit loop-carried values (phi/state slots) for scalars and buffers; values used only within an iteration are not carried. This makes loop-carried dataflow visible to the classifier instead of hidden in trace order.
- **Guards**: shape, dtype, stride, alias-range, global-binding and scalar-value guards. Loop-invariant guards are checked once before the loop; only changing values are checked per iteration.
- **Loop node**: induction variable slot, invariant bound, body sub-tape and carried state. Nested loops are nested loop nodes. The first version has no `break`, `continue`, `return` or data-dependent branch in the body.
- **Transaction**: a per-tape read/write set of touched buffers/views. Writes go to shadows; a clean tape commits them, a failed tape discards them.
- **Branch nodes (later)**: a guarded branch for data-dependent `if` inside a loop, trace one path and check its scalar predicate each iteration; a changed path falls back or takes a side-trace. `while` and general CFGs are deliberately outside the first subset.

### 2. Capturing loops without annotations

The PEP 523 hook remains the entry point and the existing dual-execution tracer remains the recorder. When tracing a call:

1. `dis` may identify `FOR_ITER`/back-edge spans as a hint, but the runtime trace is authoritative.
2. During that one tracing call, iteration boundaries are observed (a temporary `sys.monitoring` BRANCH/JUMP or trace hook, or an instrumented range/iterator). The first iteration emits the body ops; the second is checked for the same body shape and op sequence modulo the induction slot.
3. The body is emitted once as a loop node. The induction variable is a dynamic scalar slot; existing dynamic index/gather/scatter ops handle `a[i]` and row views. Nested counted loops recurse.
4. Loop bounds are guarded as loop-invariant integers/values; a bound that changes or is data-dependent rejects the loop capture and falls back.
5. Body and guard shapes are verified before accepting the tape; any unsupported op, side effect or control flow aborts with no change to the program.

This keeps the no-annotation promise: the user writes a normal Python `for` loop; the runtime discovers whether it is a uniform counted loop worth specializing and silently declines otherwise.

### 3. Transactional writes and views

Loops that write their inputs are the common case, so the trace model must allow them:

- For each array or view written, record the exact byte range/indices touched. Small per-call writes use shadow copies; larger writes may use copy-on-write or a block commit with rollback checkpoints. The chosen mechanism and its memory bound are an open design choice for #543.
- A clean replay (all guards hold, no watched floating-point flag, no exception) commits the write set in program order. A failure before commit leaves original memory untouched and falls back to NumPy's exact path.
- Static strided/offset views become writable where the write set is exact. Overlapping read/write views that cannot be staged exactly are declared unknown and fall back; no heuristic aliasing assumptions.
- Floating-point flags are checked as today (`fpsr` on ARM64, `mxcsr`/x87 on x86-64); a watched flag discards the tape before commit so NumPy reports the exact warning/exception on the exact line.

### 4. Dependence classification

Once a loop is captured, each access is summarized as `base + index(i, ...)`, with strides/views folded in:

- affine index expressions over induction variables are kept symbolic; non-affine or indirect accesses are marked unknown;
- alias ranges come from the guarded base pointers and views;
- loop-carried phi values are paired with the accesses that read/write them.

The classifier is a conservative lattice:

| Class | Meaning | Example | Legal direction |
|---|---|---|---|
| **Independent** | No dependence between iterations | `out[i] = f(a[i])`; columns of `wdist` | Batch/tile/vectorize across iterations, fuse body, hoist invariants |
| **Reduction** | Carried scalar/buffer accumulated in fixed order | `s += x[i]` | Keep exact sequential order; compile and fuse the producer |
| **Recurrence / scan** | Carried array at known distance | `a[i] = a[i-1] + x[i]` | Sequential along carried axis; compile body; fuse |
| **Affine stencil** | Multi-dimensional distance vector | `A[i,j]` from `A[i-1,j]`, `A[i,j-1]` | Tile/wavefront/skew along axes dependence allows |
| **Unknown** | Indirect/gather, non-affine, unknown alias, data-dependent | `a[idx[i]] += v[i]` | Conservative sequential or runtime-versioned fallback |

For affine cases the first implementation uses simple Banerjee/GCD-style dependence tests [[3]](#ref-3) and explicit distance vectors. Polyhedral scheduling (Pluto-style affine transforms [[4]](#ref-4)) is the mature theory for the stencil subset, but is not required for the first classifier: it can be a later backend once the IR and tests exist. Indirect loops later may use speculative runtime conflict checks and rollback, the LRPD/TLS idea [[5]](#ref-5).

### 5. Execution and per-class optimizations

- **Compiler/VM:** a loop node executes in the C tape VM without returning to Python. Loop-carried scalars live in typed slots; loop-local scratch is reused across iterations. Array expressions inside an iteration can run block-by-block through the existing `_fused` program machinery so intermediates stay in cache.
- **Independent:** lower multiple iterations into bulk/tiled operations, fuse body elementwise chains across iterations, vectorize across iteration elements where order is unchanged, hoist invariant work. Start with row-wise array ops and independent loops (`wdist`, independent parts of `syrk`, `local_maxima`), measured one transform at a time.
- **Reduction:** preserve NumPy's exact operation order; compile and fuse the body, never reassociate floating-point sums. Integer reductions may parallelize only where semantics agree.
- **Recurrence/scan:** compile the sequential body in C, keep carried scalars in registers/slots, fuse body intermediates; do not reorder across the carried dimension.
- **Affine stencil:** use dependence distance vectors to tile along independent axes and skew/wavefront where legal; each output element's operation sequence is unchanged. Interchange/fusion only by dependence legality.
- **Unknown:** sequential compiled loop if representable, otherwise fallback; speculative transformations are a later issue with rollback.

### 6. Convergence with the lazy/fused path

The lazy path already fuses large-array expressions and the replay path handles small bare arrays. Long term both should share the loop-aware IR:

- an early quick win is caching fused plans/scratch layouts per shape/dtype signature so repeated time-step/epoch/block loops do not replan each iteration;
- outer loops in the lazy/fused path can become loop nodes whose body contains existing fused programs;
- loop-local scratch and bounded views from the replay loop node let large-array inputs avoid whole-intermediate materialization and the `AT_ONCE_BELOW` / `MAX_TAPE_ELEMS` cliff where structurally possible.

This convergence is #547; it depends on the loop IR and classification existing, not on a rewrite of the existing fusion kernels.

## Supported subset for the first slice

Counted `for i in range(bound)` loops (nested), with:

- loop-invariant bounds (constants or guarded scalars);
- whitelisted numeric NumPy ops on typed arrays/scalars/views already supported by the tape, including reductions and matmuls;
- no `break`, `continue`, `return`, or data-dependent branch inside the loop initially;
- writes allowed through the transaction model (phase 2);
- silent fallback for `while`, generators, arbitrary Python objects/lists/dicts, library calls with opaque state, dynamic shapes/bounds and unsupported ops.

The subset excludes exactly the cases where sound symbolic execution without annotations is not yet proven; they remain fallback, not wrong-answer risks.

## Phase 0 contract and baseline (#541)

This section is the semantics contract and starting point for every phase of
[#540](https://github.com/sofeikov/hotkernels/issues/540). The suite is
`prototypes/lazy/programs/loop_bench.py`; the differential harness is
`tests/test_lazy_loop_bench.py`; the timing tool is
`prototypes/lazy/programs/replay_time.py` (now reporting tape ops, warm-up
time and bit-exact status). The expected behavior below is the target of the
full loop-aware layer, not a claim that current straight-line replay already
implements it; the baseline shows what the current unrolling tape actually
does.

### Case matrix: class and expected behavior

| case | class | expected | what it exercises |
|---|---|---|---|
| `independent_elementwise` | independent | transform | elementwise loop with independent iterations |
| `independent_row_reduction` | independent | transform | row loop with an independent per-row reduction |
| `scalar_recurrence` | recurrence | replay | loop-carried scalar recurrence |
| `array_recurrence` | recurrence | replay | carried array recurrence one element behind |
| `stencil_1d` | stencil | replay | 1-D three-point affine stencil |
| `stencil_2d` | stencil | replay | 2-D five-point affine stencil |
| `stencil_3d` | stencil | replay | 3-D seven-point affine stencil |
| `double_buffered_step` | stencil | replay | double-buffered time-stepping stencil |
| `order_sensitive_reduction` | reduction | replay | float reduction whose left-to-right order matters |
| `invariant_if` | independent | transform | loop-invariant branch inside a counted loop |
| `data_dependent_if` | control_flow | fallback | data-dependent branch inside a counted loop |
| `indirect_index` | unknown | fallback | scatter-add through an indirect index array |
| `overlapping_views` | recurrence | replay | recurrence through an overlapping strided view |
| `mid_loop_divide` | independent | replay | in-place loop hitting a watched divide flag mid-way |
| `rejected_while` | control_flow | fallback | rejected `while` loop |
| `rejected_break` | control_flow | fallback | rejected `for` loop with an early `break` |
| `rejected_dynamic_bound` | control_flow | fallback | rejected loop whose bound comes from array data |
| `rejected_list_iteration` | control_flow | fallback | rejected iteration over a Python list of arrays |

### Contract every loop change must keep

- **Supported subset.** Counted `for i in range(bound)` loops (nested) with
  loop-invariant bounds, whitelisted typed numeric ops on arrays/scalars/views
  already supported by the tape, no `break`/`continue`/`return` or
  data-dependent branch inside the loop initially, and writes through the
  transactional model. `while`, list iteration, dynamic/data-derived bounds,
  opaque library calls and unsupported ops fall back silently to Python/NumPy;
  unsupported cases are never assigned a wrong result.
- **Guards and fallback.** Shape, dtype, stride, alias-range, global-binding and
  scalar-value guards are checked before specialization. A guard miss, body
  mismatch or unsupported control flow discards the tape/transform and runs
  `_PyEval_EvalFrameDefault`; the cold path on rejected calls stays within
  noise of the current baseline (~+12–17 ns/call on the native machines).
- **Bit-exact results.** Results match NumPy in type, shape, dtype and every bit
  (including NaN payloads, signed zeros and denormals). No reassociation or
  contraction; each output element keeps its exact sequence of IEEE operations.
  This applies to reductions and recurrences as well as elementwise loops.
- **Warnings and exceptions.** Category, message and whether an operation
  warns or raises match NumPy under the current `np.errstate`. A watched
  floating-point flag discards the specialization before commit and lets
  NumPy report its exact warning/exception on the exact line.
- **Transactional side effects.** Writes to caller/global arrays go to a shadow
  or write set and commit only after a clean replay. A failure or mid-loop
  warning/exception leaves the program in the same state as NumPy and applies
  each in-place update exactly once (no partial or double mutation). The
  `mid_loop_divide` test covers warm/raise rollback on a compiled tape.
- **Output ownership and aliasing.** Returned arrays are owned by the caller,
  view/alias rules match NumPy, and overlapping read/write views are either
  staged exactly or fall back.
- **What counts as a kept optimization.** A change is kept only when
  (1) the loop differential suite and existing replay/corpus tests pass bit-for-bit,
  (2) it shows a measurable speedup over the baseline on at least one named loop
  target at a named size on native hardware (quickest of alternating rounds),
  and (3) no other loop/corpus program slows beyond run-to-run noise and existing
  replay hits and cold-path overhead do not regress. Otherwise it is reverted and
  recorded here with its numbers, as in the kernel attempts logs. Timings are
  reported only from native ARM64/x86-64 hardware, never under emulation.

### Baseline: native Apple M1 Pro (ARM64, macOS 27.2.0)

Commands (Python 3.13.12, NumPy 2.5.5, quickest of 5 alternating rounds; all
four ways verified bit-for-bit before timing):

```bash
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size small --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size large --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loops --program make_decision --program attention --program perceptron --program char_rnn --program wave --program gray_scott --program cavity_flow --program regression --size small --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loops --program make_decision --program attention --program perceptron --program char_rnn --program wave --program gray_scott --program cavity_flow --program regression --size large --runs 5
```

**Loop microbenchmarks, small size**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.12 | 0.14 | 0.16 | 0.16 | 0 | 0 | 1.16 | yes |
| `independent_row_reduction` | 0.09 | 0.06 | 0.09 | 0.08 | 0 | 0 | 0.97 | yes |
| `scalar_recurrence` | 0.10 | 0.09 | 0.10 | 0.09 | 5 | 1535 | 23.28 | yes |
| `array_recurrence` | 0.12 | 0.13 | 0.14 | 0.13 | 0 | 0 | 1.27 | yes |
| `stencil_1d` | 0.19 | 0.18 | 0.19 | 0.12 | 5 | 4081 | 53.51 | yes |
| `stencil_2d` | 0.14 | 0.15 | 0.17 | 0.16 | 0 | 0 | 1.38 | yes |
| `stencil_3d` | 0.12 | 0.10 | 0.11 | 0.12 | 0 | 0 | 1.26 | yes |
| `double_buffered_step` | 0.10 | 0.10 | 0.10 | 0.08 | 0 | 0 | 1.21 | yes |
| `order_sensitive_reduction` | 0.08 | 0.08 | 0.10 | 0.09 | 5 | 1024 | 13.71 | yes |
| `invariant_if` | 0.10 | 0.10 | 0.12 | 0.11 | 0 | 0 | 1.01 | yes |
| `data_dependent_if` | 0.12 | 0.12 | 0.15 | 0.15 | 0 | 0 | 1.35 | yes |
| `indirect_index` | 0.14 | 0.15 | 0.17 | 0.17 | 0 | 0 | 1.26 | yes |
| `overlapping_views` | 0.08 | 0.08 | 0.10 | 0.10 | 0 | 0 | 1.30 | yes |
| `mid_loop_divide` | 0.16 | 0.17 | 0.18 | 0.19 | 0 | 0 | 1.43 | yes |
| `rejected_while` | 0.07 | 0.08 | 0.09 | 0.08 | 5 | 512 | 7.88 | yes |
| `rejected_break` | 0.06 | 0.06 | 0.08 | 0.07 | 0 | 0 | 1.25 | yes |
| `rejected_dynamic_bound` | 0.06 | 0.06 | 0.07 | 0.08 | 0 | 0 | 0.95 | yes |
| `rejected_list_iteration` | 0.06 | 0.06 | 0.07 | 0.08 | 0 | 0 | 0.88 | yes |

**Loop microbenchmarks, large size**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.66 | 0.70 | 0.78 | 0.73 | 0 | 0 | 2.61 | yes |
| `independent_row_reduction` | 0.23 | 0.10 | 0.11 | 0.12 | 0 | 0 | 0.99 | yes |
| `scalar_recurrence` | 0.42 | 0.43 | 0.44 | 0.25 | 5 | 12287 | 177.82 | yes |
| `array_recurrence` | 0.73 | 0.70 | 0.73 | 0.72 | 0 | 0 | 2.48 | yes |
| `stencil_1d` | 1.12 | 1.15 | 1.14 | 0.48 | 5 | 32753 | 430.07 | yes |
| `stencil_2d` | 0.46 | 0.48 | 0.49 | 0.49 | 0 | 0 | 2.02 | yes |
| `stencil_3d` | 0.43 | 0.44 | 0.45 | 0.46 | 0 | 0 | 2.21 | yes |
| `double_buffered_step` | 0.11 | 0.11 | 0.11 | 0.14 | 0 | 0 | 1.28 | yes |
| `order_sensitive_reduction` | 0.33 | 0.33 | 0.35 | 0.17 | 5 | 8192 | 104.17 | yes |
| `invariant_if` | 0.46 | 0.45 | 0.46 | 0.47 | 0 | 0 | 1.91 | yes |
| `data_dependent_if` | 0.63 | 0.65 | 0.67 | 0.68 | 0 | 0 | 2.18 | yes |
| `indirect_index` | 0.84 | 0.88 | 0.91 | 0.88 | 0 | 0 | 2.67 | yes |
| `overlapping_views` | 0.38 | 0.38 | 0.40 | 0.40 | 0 | 0 | 1.63 | yes |
| `mid_loop_divide` | 1.00 | 1.01 | 1.03 | 1.01 | 0 | 0 | 3.48 | yes |
| `rejected_while` | 0.16 | 0.17 | 0.18 | 0.10 | 5 | 2048 | 26.40 | yes |
| `rejected_break` | 0.09 | 0.09 | 0.10 | 0.12 | 0 | 0 | 1.03 | yes |
| `rejected_dynamic_bound` | 0.10 | 0.10 | 0.12 | 0.12 | 0 | 0 | 1.07 | yes |
| `rejected_list_iteration` | 0.11 | 0.07 | 0.13 | 0.13 | 0 | 0 | 1.14 | yes |

**Loops, make_decision, attention, perceptron, char_rnn and outer-loop corpus programs, small size**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `regression` | 0.56 | 0.45 | 0.47 | 0.47 | 0 | 0 | 1.44 | yes |
| `attention` | 1.32 | 1.35 | 1.29 | 0.91 | 50 | 127 | 6.15 | yes |
| `perceptron` | 4.62 | 3.65 | 3.79 | 3.03 | 100 | 29 | 9.09 | yes |
| `char_rnn` | 7.10 | 6.23 | 6.47 | 14.72 | 10 | 1472 | 33.03 | yes |
| `cavity_flow` | 5.70 | 5.47 | 5.39 | 5.36 | 0 | 0 | 13.69 | yes |
| `gray_scott` | 11.01 | 11.53 | 7.75 | 7.75 | 0 | 0 | 17.48 | yes |
| `wave` | 4.04 | 4.07 | 3.16 | 3.20 | 0 | 0 | 8.48 | yes |
| `make_decision` | 15.10 | 9.16 | 9.50 | 2.29 | 5 | 57345 | 721.13 | yes |
| `seidel_2d` | 2.24 | 2.11 | 2.09 | 2.17 | 0 | 0 | 4.96 | yes |
| `syrk` | 0.72 | 0.63 | 0.63 | 0.64 | 0 | 0 | 1.78 | yes |
| `local_maxima` | 11.17 | 11.17 | 11.42 | 13.08 | 0 | 0 | 27.24 | yes |
| `wdist` | 0.71 | 0.55 | 0.53 | 0.53 | 0 | 0 | 1.61 | yes |

**Same corpus programs, large size**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `regression` | 38.79 | 39.21 | 35.74 | 34.92 | 0 | 0 | 78.78 | yes |
| `attention` | 30.55 | 31.14 | 30.11 | 30.70 | 0 | 0 | 66.87 | yes |
| `perceptron` | 33.68 | 22.78 | 22.94 | 16.92 | 940 | 58 | 38.41 | yes |
| `char_rnn` | 33.84 | 29.84 | 30.21 | 23.45 | 145 | 1472 | 50.32 | yes |
| `cavity_flow` | 175.90 | 167.35 | 64.69 | 65.53 | 0 | 0 | 134.10 | yes |
| `gray_scott` | 113.30 | 112.05 | 80.83 | 80.71 | 0 | 0 | 166.98 | yes |
| `wave` | 98.68 | 99.33 | 72.23 | 73.97 | 0 | 0 | 150.69 | yes |
| `make_decision` | 150.31 | 91.17 | 74.47 | 74.87 | 0 | 0 | 150.46 | yes |
| `seidel_2d` | 45.90 | 45.42 | 45.13 | 44.52 | 0 | 0 | 92.90 | yes |
| `syrk` | 23.60 | 20.09 | 19.67 | 19.09 | 0 | 0 | 40.79 | yes |
| `local_maxima` | 101.12 | 101.52 | 100.75 | 116.67 | 0 | 0 | 237.53 | yes |
| `wdist` | 6.14 | 4.47 | 4.37 | 4.35 | 0 | 0 | 9.56 | yes |

`warm ms` is the time spent in the two replay warm-up runs before timing;
for a program that compiles tapes it is dominated by trace/compile work (for
example `make_decision` small compiles a 57,345-op unrolled tape in ~721 ms),
and for a program with no hits or tapes it is simply two full warm-up
executions of the program. `hits` and `tapes` keep their earlier meaning: hits
and tapes compiled during the timed replay rounds, while `tape ops` is the
total ops across tapes compiled in warm-up. All `exact` entries are `yes` (the
tool stops if any way differs from plain NumPy).

Observations that define the work: the straight-line tape already unrolls
`scalar_recurrence`, `stencil_1d`, `order_sensitive_reduction` and
`rejected_while` into 512–32,753 ops (7.9–430 ms warm-up), spending its time
compiling ops instead of being linear in iterations; `make_decision` small is
57,345 ops (`~721 ms`); all four `loops.py` programs have zero replay hits at
both sizes; `attention` and `make_decision` large have zero hits; `char_rnn`
small recompiles per `exec` scope (issue #538) and is 0.44x of `lazy+fuse`.

### Baseline: native Intel Core i5-14600KF (x86-64, Linux)

Commands identical to the ARM64 section, with Python 3.13.15 and NumPy 2.5.5 on
Linux x86-64, pinned to one performance core and with single-threaded BLAS
(`taskset -c 0 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1 uv run --python 3.13 ...`), quickest of 5 alternating
rounds; all ways verified bit-for-bit.

**Loop microbenchmarks, small size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.10 | 0.12 | 0.13 | 0.13 | 0 | 0 | 2.81 | yes |
| `independent_row_reduction` | 0.10 | 0.08 | 0.08 | 0.08 | 0 | 0 | 0.85 | yes |
| `scalar_recurrence` | 0.08 | 0.09 | 0.10 | 0.09 | 5 | 1535 | 17.67 | yes |
| `array_recurrence` | 0.10 | 0.12 | 0.13 | 0.13 | 0 | 0 | 0.94 | yes |
| `stencil_1d` | 0.15 | 0.17 | 0.17 | 0.15 | 5 | 4081 | 41.55 | yes |
| `stencil_2d` | 0.11 | 0.13 | 0.14 | 0.13 | 0 | 0 | 1.05 | yes |
| `stencil_3d` | 0.08 | 0.10 | 0.11 | 0.11 | 0 | 0 | 1.03 | yes |
| `double_buffered_step` | 0.08 | 0.10 | 0.10 | 0.10 | 0 | 0 | 1.04 | yes |
| `order_sensitive_reduction` | 0.07 | 0.08 | 0.09 | 0.08 | 5 | 1024 | 10.57 | yes |
| `invariant_if` | 0.08 | 0.09 | 0.10 | 0.10 | 0 | 0 | 0.93 | yes |
| `data_dependent_if` | 0.09 | 0.11 | 0.12 | 0.12 | 0 | 0 | 0.92 | yes |
| `indirect_index` | 0.12 | 0.13 | 0.15 | 0.15 | 0 | 0 | 1.03 | yes |
| `overlapping_views` | 0.07 | 0.08 | 0.09 | 0.09 | 0 | 0 | 0.93 | yes |
| `mid_loop_divide` | 0.12 | 0.14 | 0.16 | 0.15 | 0 | 0 | 1.03 | yes |
| `rejected_while` | 0.05 | 0.07 | 0.08 | 0.07 | 5 | 512 | 5.73 | yes |
| `rejected_break` | 0.04 | 0.05 | 0.07 | 0.07 | 0 | 0 | 0.87 | yes |
| `rejected_dynamic_bound` | 0.05 | 0.06 | 0.07 | 0.07 | 0 | 0 | 0.84 | yes |
| `rejected_list_iteration` | 0.06 | 0.05 | 0.07 | 0.07 | 0 | 0 | 0.76 | yes |

**Loop microbenchmarks, large size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.54 | 0.57 | 0.58 | 0.58 | 0 | 0 | 3.55 | yes |
| `independent_row_reduction` | 0.22 | 0.11 | 0.11 | 0.11 | 0 | 0 | 0.90 | yes |
| `scalar_recurrence` | 0.36 | 0.38 | 0.39 | 0.28 | 5 | 12287 | 136.18 | yes |
| `array_recurrence` | 0.56 | 0.58 | 0.59 | 0.59 | 0 | 0 | 1.90 | yes |
| `stencil_1d` | 0.89 | 0.91 | 0.92 | 0.73 | 5 | 32753 | 337.68 | yes |
| `stencil_2d` | 0.36 | 0.37 | 0.38 | 0.37 | 0 | 0 | 1.54 | yes |
| `stencil_3d` | 0.32 | 0.33 | 0.34 | 0.34 | 0 | 0 | 1.52 | yes |
| `double_buffered_step` | 0.09 | 0.12 | 0.12 | 0.11 | 0 | 0 | 1.05 | yes |
| `order_sensitive_reduction` | 0.26 | 0.27 | 0.28 | 0.19 | 5 | 8192 | 79.67 | yes |
| `invariant_if` | 0.35 | 0.37 | 0.38 | 0.37 | 0 | 0 | 1.46 | yes |
| `data_dependent_if` | 0.47 | 0.49 | 0.50 | 0.50 | 0 | 0 | 1.72 | yes |
| `indirect_index` | 0.67 | 0.69 | 0.71 | 0.71 | 0 | 0 | 2.13 | yes |
| `overlapping_views` | 0.30 | 0.31 | 0.33 | 0.33 | 0 | 0 | 1.41 | yes |
| `mid_loop_divide` | 0.71 | 0.73 | 0.75 | 0.75 | 0 | 0 | 2.21 | yes |
| `rejected_while` | 0.12 | 0.13 | 0.14 | 0.10 | 5 | 2048 | 20.38 | yes |
| `rejected_break` | 0.06 | 0.08 | 0.09 | 0.09 | 0 | 0 | 0.92 | yes |
| `rejected_dynamic_bound` | 0.08 | 0.09 | 0.10 | 0.10 | 0 | 0 | 0.89 | yes |
| `rejected_list_iteration` | 0.09 | 0.07 | 0.11 | 0.12 | 0 | 0 | 0.82 | yes |

**Loops, make_decision, attention, perceptron, char_rnn and outer-loop corpus programs, small size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `regression` | 0.49 | 0.42 | 0.40 | 0.40 | 0 | 0 | 1.18 | yes |
| `attention` | 1.26 | 1.28 | 1.23 | 0.82 | 50 | 127 | 5.16 | yes |
| `perceptron` | 6.85 | 6.16 | 6.29 | 5.61 | 100 | 29 | 12.94 | yes |
| `char_rnn` | 4.96 | 4.48 | 4.55 | 11.53 | 10 | 1472 | 24.77 | yes |
| `cavity_flow` | 5.55 | 5.28 | 5.25 | 5.26 | 0 | 0 | 12.59 | yes |
| `gray_scott` | 9.91 | 9.94 | 7.57 | 7.69 | 0 | 0 | 15.47 | yes |
| `wave` | 3.71 | 3.72 | 3.16 | 3.19 | 0 | 0 | 7.45 | yes |
| `make_decision` | 12.04 | 7.42 | 7.63 | 1.49 | 5 | 57345 | 579.00 | yes |
| `seidel_2d` | 1.76 | 1.65 | 1.66 | 1.67 | 0 | 0 | 3.74 | yes |
| `syrk` | 0.60 | 0.55 | 0.55 | 0.54 | 0 | 0 | 1.39 | yes |
| `local_maxima` | 8.98 | 8.96 | 9.01 | 10.46 | 0 | 0 | 21.19 | yes |
| `wdist` | 0.59 | 0.47 | 0.48 | 0.48 | 0 | 0 | 1.30 | yes |

**Same corpus programs, large size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `regression` | 63.77 | 63.15 | 61.68 | 61.35 | 0 | 0 | 124.91 | yes |
| `attention` | 53.92 | 53.99 | 53.67 | 53.71 | 0 | 0 | 109.39 | yes |
| `perceptron` | 42.53 | 36.23 | 36.08 | 30.48 | 940 | 58 | 64.42 | yes |
| `char_rnn` | 22.41 | 19.53 | 19.72 | 17.11 | 145 | 1472 | 36.00 | yes |
| `cavity_flow` | 198.55 | 196.59 | 66.77 | 67.17 | 0 | 0 | 133.87 | yes |
| `gray_scott` | 97.41 | 97.57 | 69.53 | 70.04 | 0 | 0 | 140.06 | yes |
| `wave` | 82.44 | 82.73 | 63.17 | 63.74 | 0 | 0 | 128.75 | yes |
| `make_decision` | 119.17 | 73.06 | 62.59 | 62.50 | 0 | 0 | 125.79 | yes |
| `seidel_2d` | 34.25 | 33.39 | 33.50 | 33.49 | 0 | 0 | 67.16 | yes |
| `syrk` | 18.66 | 16.30 | 15.43 | 15.47 | 0 | 0 | 32.53 | yes |
| `local_maxima` | 79.30 | 78.75 | 79.44 | 92.52 | 0 | 0 | 183.51 | yes |
| `wdist` | 4.95 | 3.79 | 3.72 | 3.73 | 0 | 0 | 7.72 | yes |

## Phase 2: transactional writes and writable views (#543)

Implemented in `prototypes/lazy/replay.py`, `prototypes/lazy/_replay.c` and
`tests/test_lazy_loop_writes.py`. This phase landed first, establishing the
transactional shadow and writable-view model over straight-line unrolled tapes
before Phase 1 (`#542`) added structured counted-loop capture on top of it.

### Shadow / commit model

- **Trace-time isolation.** Every `BUF_INPUT` root (array argument, dict leaf,
  module-global array) is copied to a private layout-preserving `_shadow_array`
  before dual execution. Tracing executes on the copies. On a successful trace
  the shadows are thrown away with the traced result, and the ordinary call
  runs on the caller's arrays ([replay-safety-design.md](replay-safety-design.md)). On a trace
  abort or any Python exception, the originals were never touched; the C hook
  reruns the original function on the untouched inputs, so exceptions,
  warnings and partial mutations match eager NumPy exactly once.
- **Replay-time transaction.** A root reached by any write (directly or through
  a view) is marked `mutated` in its buffer spec. `tape_execute` allocates a
  64-byte-aligned shadow buffer for each mutated `BUF_INPUT` root, copies the
  root's bytes in, and points the root and all its `BUF_VIEW`s into the
  shadow. Read-only roots get no shadow. After a clean execution and successful
  return construction, the shadow is copied back to the caller's pointer
  (commit) and freed. On a watched floating-point flag, runtime bounds
  fallback or allocation failure, the shadow is discarded and freed without
  commit, and `_PyEval_EvalFrameDefault` runs NumPy's path on the untouched
  originals.
- **Returning inputs.** `RET_INPUT_ARRAY` returns the exact caller array object
  (`Py_NewRef`) after commit, so `x[0] = ...; return x` returns the same object
  as eager code; returning `None` with in-place updates commits the shadow too.
  Returning a view still materializes a contiguous copy, as before.
- **Writable views.** Static row/slice/index views use the existing
  `BUF_VIEW` offset and strides; in-place strided ops go through the generic
  per-dimension `OP_UFUNC_BINARY_GEN`/unary loops. Static scalar reads and
  writes on N-D arrays and views use a one-element `BUF_VIEW` plus
  `OP_BUF_TO_SCALAR`/`OP_SET_STATIC_IDX_SCALAR` (which also accepts a typed
  constant now). The writeback half of Python's augmented assignment on a
  view (`a[i, 1:-1] += e`) is recognized as a no-op because the in-place op
  already updated that storage and emitted its tape op. Mask, gather and
  dynamic-row writes still require a contiguous target, and writes through a
  transposed shared-buffer flag are rejected.
- **Module and NumPy-scalar arguments.** A NumPy module or `LazyNumPy`
  argument is guarded by exact object identity (`IN_MODULE`) and traced through
  the proxy; an `np.float64` argument is guarded by exact value and type
  (`IN_NP_FLOAT64`, a strong scalar unlike Python `float`). This brings the
  `loops.py` functions with an `np` parameter and `np.float64` weights into
  replay.

### Alias rules

- If two different input roots share memory when one is mutated, tracing aborts
  and the call falls back; a whole-root shadow cannot stage two aliased roots.
- At replay-guard time every shadowed input root's byte span is checked to be
  disjoint from every other input root's span. A tape compiled on non-aliased
  arguments misses its guard and falls back when later called with aliased
  arguments (for example the same array passed twice).
- A non-contiguous input root cannot be mutated and falls back; read-only
  non-contiguous inputs remain supported. A read-only array (`writeable=False`)
  is rejected at trace time so eager NumPy's error is preserved.
- Overlapping in-place operand views inside one root (`a[1:] += a[:-1]`) are
  rejected at trace time and fall back; identical source/destination views
  (`x += x`) and disjoint sibling views are allowed, and the shadow makes their
  read/write order exactly the program's.

### Cost limits

- The shadow is a **whole-root copy in and whole-root commit out for each
  mutated input root per replay call**: two memory passes plus one aligned
  allocation per mutated root. There is no dirty-page or touched-range
  tracking in this increment. Read-only roots pay nothing.
- Work remains bounded by the existing `MAX_TAPE_ELEMS` and `MAX_TAPE_OPS`:
  large unrolled loops still fall back until the loop node of #542.
- When every call raises a watched floating-point flag, the tape runs to the
  flag check, discards its shadow and reruns Python, so the transactional
  check has a visible cost: `mid_loop_divide` takes 0.25 ms replay vs 0.18 ms
  `lazy+fuse` small and 1.48 ms vs 1.00 ms large (0 hits; the tape compiles in
  warm-up, then falls back every timed call). Clean mutating loops win when
  the flag does not fire (next section).

### Measurements

Native Apple M1 Pro (ARM64, macOS 27.2.0, CPython 3.13.12, NumPy 2.5.5),
quickest of 5 alternating rounds, all ways verified bit-for-bit before timing:

```bash
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loops --size small --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loops --size large --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size small --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size large --runs 5
```

**`loops.py`, small size**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `seidel_2d` | 2.25 | 2.08 | 2.13 | 0.75 | 2.84x | 5 | 41496 | 639.17 | yes |
| `syrk` | 0.71 | 0.62 | 0.63 | 0.15 | 4.20x | 5 | 2430 | 54.99 | yes |
| `local_maxima` | 11.19 | 11.35 | 11.32 | 13.08 | 0.87x | 0 | 0 | 27.02 | yes |
| `wdist` | 0.70 | 0.54 | 0.54 | 0.15 | 3.60x | 5 | 2001 | 38.73 | yes |

**`loops.py`, large size**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `seidel_2d` | 45.25 | 44.43 | 44.48 | 43.80 | 1.02x | 0 | 0 | 640.93 | yes |
| `syrk` | 22.33 | 19.26 | 18.92 | 19.09 | 0.99x | 0 | 0 | 42.55 | yes |
| `local_maxima` | 100.93 | 102.62 | 100.55 | 117.42 | 0.86x | 0 | 0 | 236.84 | yes |
| `wdist` | 6.18 | 4.58 | 4.26 | 0.98 | 4.35x | 5 | 18001 | 354.82 | yes |

**Loop microbenchmarks, small size**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.12 | 0.13 | 0.14 | 0.14 | 1.00x | 0 | 0 | 1.17 | yes |
| `independent_row_reduction` | 0.10 | 0.07 | 0.07 | 0.07 | 1.00x | 0 | 0 | 1.02 | yes |
| `scalar_recurrence` | 0.08 | 0.09 | 0.10 | 0.08 | 1.25x | 5 | 1535 | 24.04 | yes |
| `array_recurrence` | 0.12 | 0.13 | 0.14 | 0.13 | 1.08x | 0 | 0 | 1.10 | yes |
| `stencil_1d` | 0.18 | 0.19 | 0.20 | 0.13 | 1.54x | 5 | 4081 | 56.79 | yes |
| `stencil_2d` | 0.14 | 0.14 | 0.16 | 0.09 | 1.78x | 5 | 2157 | 28.86 | yes |
| `stencil_3d` | 0.10 | 0.10 | 0.12 | 0.08 | 1.50x | 5 | 961 | 14.11 | yes |
| `double_buffered_step` | 0.07 | 0.09 | 0.09 | 0.09 | 1.00x | 0 | 0 | 1.20 | yes |
| `order_sensitive_reduction` | 0.06 | 0.08 | 0.09 | 0.07 | 1.29x | 5 | 1024 | 13.86 | yes |
| `invariant_if` | 0.08 | 0.09 | 0.11 | 0.10 | 1.10x | 0 | 0 | 1.10 | yes |
| `data_dependent_if` | 0.11 | 0.12 | 0.14 | 0.14 | 1.00x | 0 | 0 | 1.09 | yes |
| `indirect_index` | 0.14 | 0.15 | 0.16 | 0.16 | 1.00x | 0 | 0 | 1.29 | yes |
| `overlapping_views` | 0.07 | 0.08 | 0.09 | 0.08 | 1.12x | 5 | 1275 | 18.04 | yes |
| `mid_loop_divide` | 0.15 | 0.16 | 0.18 | 0.25 | 0.72x | 0 | 3584 | 44.51 | yes |
| `rejected_while` | 0.06 | 0.07 | 0.08 | 0.07 | 1.14x | 5 | 512 | 7.98 | yes |
| `rejected_break` | 0.04 | 0.05 | 0.06 | 0.07 | 0.86x | 0 | 0 | 1.17 | yes |
| `rejected_dynamic_bound` | 0.05 | 0.06 | 0.07 | 0.07 | 1.00x | 0 | 0 | 0.97 | yes |
| `rejected_list_iteration` | 0.05 | 0.04 | 0.06 | 0.07 | 0.86x | 0 | 0 | 0.88 | yes |

**Loop microbenchmarks, large size**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.65 | 0.72 | 0.74 | 0.73 | 1.01x | 0 | 0 | 2.49 | yes |
| `independent_row_reduction` | 0.22 | 0.10 | 0.10 | 0.10 | 1.00x | 0 | 0 | 1.15 | yes |
| `scalar_recurrence` | 0.41 | 0.43 | 0.43 | 0.24 | 1.79x | 5 | 12287 | 185.48 | yes |
| `array_recurrence` | 0.69 | 0.70 | 0.72 | 0.72 | 1.00x | 0 | 0 | 2.43 | yes |
| `stencil_1d` | 1.17 | 1.16 | 1.17 | 0.58 | 2.02x | 5 | 32753 | 462.75 | yes |
| `stencil_2d` | 0.49 | 0.49 | 0.53 | 0.24 | 2.21x | 5 | 9901 | 140.25 | yes |
| `stencil_3d` | 0.44 | 0.45 | 0.47 | 0.20 | 2.35x | 5 | 7681 | 112.25 | yes |
| `double_buffered_step` | 0.10 | 0.12 | 0.12 | 0.11 | 1.09x | 0 | 0 | 1.29 | yes |
| `order_sensitive_reduction` | 0.31 | 0.32 | 0.33 | 0.18 | 1.83x | 5 | 8192 | 109.39 | yes |
| `invariant_if` | 0.43 | 0.45 | 0.46 | 0.46 | 1.00x | 0 | 0 | 1.87 | yes |
| `data_dependent_if` | 0.61 | 0.65 | 0.66 | 0.65 | 1.02x | 0 | 0 | 2.28 | yes |
| `indirect_index` | 0.85 | 0.86 | 0.87 | 0.87 | 1.00x | 0 | 0 | 2.80 | yes |
| `overlapping_views` | 0.36 | 0.37 | 0.38 | 0.26 | 1.46x | 5 | 10235 | 137.77 | yes |
| `mid_loop_divide` | 0.97 | 1.00 | 1.00 | 1.48 | 0.68x | 0 | 28672 | 369.70 | yes |
| `rejected_while` | 0.15 | 0.16 | 0.17 | 0.09 | 1.89x | 5 | 2048 | 26.86 | yes |
| `rejected_break` | 0.07 | 0.09 | 0.10 | 0.09 | 1.11x | 0 | 0 | 1.08 | yes |
| `rejected_dynamic_bound` | 0.09 | 0.10 | 0.11 | 0.10 | 1.10x | 0 | 0 | 1.07 | yes |
| `rejected_list_iteration` | 0.08 | 0.05 | 0.11 | 0.11 | 1.00x | 0 | 0 | 1.01 | yes |

`seidel_2d`, `syrk` and `wdist` at the small size now replay in 2.84x, 4.20x
and 3.60x faster than `lazy+fuse` (tape ops 41,496, 2,430 and 2,001; warm-up
639 ms, 55 ms and 39 ms respectively). `wdist` large also fits (18,001 ops,
4.35x over `lazy+fuse`); `seidel_2d` and `syrk` large still exceed the
unrolled op cap and need the loop node. `stencil_2d`, `stencil_3d` and
`overlapping_views` now hit replay at both sizes (up to 2.35x over
`lazy+fuse` for `stencil_3d` large and 1.46x for `overlapping_views` large)
where the Phase 0 baseline had zero hits for the stencils and overlapping
views. `local_maxima` still falls back on unsupported ops before the loop
node (`np.ones`, `np.ndindex`, boolean bitwise scalar update).

**Native Intel Core i5-14600KF (x86-64, Linux, CPython 3.13.15, NumPy 2.5.5).**
The four commands above were run on the native x86-64 machine with the process
pinned to one performance core and single-threaded BLAS
(`taskset -c 0 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1 uv run --python 3.13 ...`), quickest of 5 alternating
rounds, every way verified bit-for-bit.

**`loops.py`, small size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `seidel_2d` | 1.76 | 1.64 | 1.67 | 1.08 | 1.55x | 5 | 41496 | 516.83 | yes |
| `syrk` | 0.63 | 0.55 | 0.53 | 0.14 | 3.79x | 5 | 2430 | 43.51 | yes |
| `local_maxima` | 9.01 | 9.01 | 8.97 | 10.54 | 0.85x | 0 | 0 | 21.43 | yes |
| `wdist` | 0.59 | 0.49 | 0.45 | 0.13 | 3.46x | 5 | 2001 | 31.43 | yes |

**`loops.py`, large size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `seidel_2d` | 34.16 | 33.23 | 33.09 | 33.12 | 1.00x | 0 | 0 | 550.48 | yes |
| `syrk` | 18.45 | 16.31 | 15.52 | 15.63 | 0.99x | 0 | 0 | 32.62 | yes |
| `local_maxima` | 77.81 | 78.12 | 78.97 | 91.65 | 0.86x | 0 | 0 | 183.49 | yes |
| `wdist` | 4.95 | 3.77 | 3.62 | 0.96 | 3.77x | 5 | 18001 | 289.22 | yes |

**Loop microbenchmarks, small size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.10 | 0.12 | 0.13 | 0.13 | 1.00x | 0 | 0 | 1.08 | yes |
| `independent_row_reduction` | 0.11 | 0.08 | 0.08 | 0.08 | 1.00x | 0 | 0 | 0.89 | yes |
| `scalar_recurrence` | 0.08 | 0.09 | 0.10 | 0.09 | 1.11x | 5 | 1535 | 18.79 | yes |
| `array_recurrence` | 0.11 | 0.12 | 0.13 | 0.13 | 1.00x | 0 | 0 | 1.00 | yes |
| `stencil_1d` | 0.15 | 0.16 | 0.18 | 0.14 | 1.29x | 5 | 4081 | 47.55 | yes |
| `stencil_2d` | 0.12 | 0.13 | 0.14 | 0.11 | 1.27x | 5 | 2157 | 24.85 | yes |
| `stencil_3d` | 0.09 | 0.10 | 0.11 | 0.09 | 1.22x | 5 | 961 | 11.64 | yes |
| `double_buffered_step` | 0.08 | 0.11 | 0.10 | 0.10 | 1.00x | 0 | 0 | 1.08 | yes |
| `order_sensitive_reduction` | 0.06 | 0.08 | 0.09 | 0.08 | 1.12x | 5 | 1024 | 11.21 | yes |
| `invariant_if` | 0.08 | 0.09 | 0.10 | 0.10 | 1.00x | 0 | 0 | 0.93 | yes |
| `data_dependent_if` | 0.09 | 0.11 | 0.12 | 0.12 | 1.00x | 0 | 0 | 0.97 | yes |
| `indirect_index` | 0.12 | 0.13 | 0.15 | 0.15 | 1.00x | 0 | 0 | 1.05 | yes |
| `overlapping_views` | 0.07 | 0.08 | 0.09 | 0.09 | 1.00x | 5 | 1275 | 14.89 | yes |
| `mid_loop_divide` | 0.13 | 0.14 | 0.16 | 0.24 | 0.67x | 0 | 3584 | 37.80 | yes |
| `rejected_while` | 0.05 | 0.06 | 0.08 | 0.08 | 1.00x | 5 | 512 | 6.02 | yes |
| `rejected_break` | 0.04 | 0.05 | 0.07 | 0.07 | 1.00x | 0 | 0 | 0.91 | yes |
| `rejected_dynamic_bound` | 0.05 | 0.06 | 0.07 | 0.07 | 1.00x | 0 | 0 | 0.90 | yes |
| `rejected_list_iteration` | 0.06 | 0.05 | 0.08 | 0.07 | 1.14x | 0 | 0 | 0.76 | yes |

**Loop microbenchmarks, large size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.55 | 0.56 | 0.59 | 0.57 | 1.04x | 0 | 0 | 1.94 | yes |
| `independent_row_reduction` | 0.22 | 0.11 | 0.12 | 0.11 | 1.09x | 0 | 0 | 0.92 | yes |
| `scalar_recurrence` | 0.36 | 0.37 | 0.39 | 0.30 | 1.30x | 5 | 12287 | 142.33 | yes |
| `array_recurrence` | 0.56 | 0.58 | 0.60 | 0.60 | 1.00x | 0 | 0 | 1.91 | yes |
| `stencil_1d` | 0.89 | 0.91 | 0.93 | 0.76 | 1.22x | 5 | 32753 | 378.05 | yes |
| `stencil_2d` | 0.35 | 0.36 | 0.38 | 0.26 | 1.46x | 5 | 9901 | 111.59 | yes |
| `stencil_3d` | 0.32 | 0.33 | 0.34 | 0.21 | 1.62x | 5 | 7681 | 86.55 | yes |
| `double_buffered_step` | 0.10 | 0.12 | 0.11 | 0.12 | 0.92x | 0 | 0 | 1.11 | yes |
| `order_sensitive_reduction` | 0.26 | 0.27 | 0.28 | 0.20 | 1.40x | 5 | 8192 | 83.29 | yes |
| `invariant_if` | 0.35 | 0.37 | 0.38 | 0.38 | 1.00x | 0 | 0 | 1.46 | yes |
| `data_dependent_if` | 0.47 | 0.49 | 0.51 | 0.50 | 1.02x | 0 | 0 | 1.78 | yes |
| `indirect_index` | 0.67 | 0.68 | 0.72 | 0.70 | 1.03x | 0 | 0 | 2.23 | yes |
| `overlapping_views` | 0.31 | 0.32 | 0.33 | 0.28 | 1.18x | 5 | 10235 | 114.96 | yes |
| `mid_loop_divide` | 0.72 | 0.75 | 0.76 | 1.45 | 0.52x | 0 | 28672 | 302.70 | yes |
| `rejected_while` | 0.11 | 0.13 | 0.14 | 0.10 | 1.40x | 5 | 2048 | 21.46 | yes |
| `rejected_break` | 0.06 | 0.08 | 0.09 | 0.09 | 1.00x | 0 | 0 | 0.97 | yes |
| `rejected_dynamic_bound` | 0.08 | 0.09 | 0.10 | 0.10 | 1.00x | 0 | 0 | 0.92 | yes |
| `rejected_list_iteration` | 0.08 | 0.07 | 0.11 | 0.11 | 1.00x | 0 | 0 | 0.83 | yes |

The x86-64 results show the same Phase 2 pattern: small `seidel_2d` replays in
1.55x, `syrk` in 3.76x and `wdist` in 3.33x faster than `lazy+fuse` (tape ops
41,496, 2,430 and 2,001), `wdist` large hits at 18,001 ops (3.77x over
`lazy+fuse`), and `stencil_2d`/`stencil_3d`/`overlapping_views` now hit
replay where they had zero hits in Phase 0. `mid_loop_divide` shows the same
transactional flag-fallback cost (0.24 vs 0.16 ms small, 1.44 vs 0.75 ms
large; 0 hits because every timed call hits the watched divide flag).

## Phase 1: loop-aware IR and counted-loop capture (#542)

Implemented in `prototypes/lazy/replay.py`, `prototypes/lazy/_replay.c` and
`tests/test_lazy_loop_ir.py`. The straight-line tape remains the degenerate
case of the same IR; straight-line tapes still take the original fast path
and optimizer.

### Loop node and dynamic indexing

- **Structured loop markers.** `OP_LOOP_BEGIN`/`OP_LOOP_END` wrap a recorded
  body with a dynamic induction slot, an invariant `start` and trip count `n`,
  and a jump index `k`. The C tape VM executes the body in a flat program
  counter with bounded jumps, so nested loops are nested marker spans with
  independent induction slots and no return to Python. `OP_SET_DYN_CONST`
  initializes an induction slot for peeled prologue ops.
- **Explicit carried state.** Loop-carried array state is either in-place
  input/output buffers or dynamic indexed elements; loop-carried scalar locals
  are detected by comparing the caller frame's locals between iterations.  When
  iteration 0 promotes a Python scalar into a traced scalar, the loop is
  peeled: iteration 0 stays as a prologue, iteration 1 becomes the template,
  the carried scalar's input and output slots are unified into one canonical
  loop-carried slot, iteration 2 validates the template, and later iterations
  run plain. At loop exit carried scalar locals are re-wrapped to the canonical
  slot. Array variable rebinding (as opposed to indexed/in-place state) is
  rejected and falls back unrolled.
- **Dynamic indexing and views.** `_TracedInt` represents affine expressions
  over loop induction/input-list slots (`i`, `i-1`, `2*i+1`). Full N-D element
  reads and writes use `OP_GET_DYN_ELEM`/`OP_SET_DYN_ELEM`, whose index
  descriptors have up to `MAX_DIMS` axes and `MAX_DIM_TERMS` affine terms per
  axis; capture proves index bounds over the active loop ranges and the C VM
  also bounds-checks at runtime before falling back. Mixed integer/slice
  indexing creates a `BUF_VIEW` with constant offset plus dynamic byte-offset
  terms (`dyn_terms`); the VM refreshes all view pointers at every loop
  iteration start so rows/columns/strided slices follow the induction slots.
  Row/view assignments use `OP_COPY_VIEW`. Dynamic slice bounds (for example a
  triangular `:i+1` slice) are outside this increment and cancel loop capture.
- **Loop-local scratch and large bases.** Buffers allocated inside the body
  template are allocated once and reused every iteration; loop-local scratch
  is still capped by `MAX_TAPE_ELEMS` (65,536 elements). Base input/output
  buffers only touched through bounded views/rows may be much larger, up to
  `MAX_TAPE_BASE_ELEMS` (4,000,000 elements), because the first and last
  iteration do not materialize whole intermediates. Other large scratch arrays
  still abort tracing.

### Capture, validation and fallback invariants

- **Instrumented `range`.** During tracing only, `range` is replaced in the
  private namespace that the traced copy of the function runs in, and yields affine `_TracedInt` induction values for counted
  loops with step 1 and at least two iterations. Iteration 0 is recorded as a
  template (ops, canonical buffers, scalar slots and dynamic slots), iteration
  1 is validated against the template with the exact same canonical IDs and
  op structure, and later iterations execute plain NumPy operations through the
  same wrappers without allocating/emitting tape ops. Nested loops use recursive
  template validation spans attached to their `OP_LOOP_BEGIN` markers.
- **Uniformity and fallback.** Loop bounds are specialized into the tape and
  protected by the existing shape/scalar/global guards. A body that changes
  shape, op sequence, allocation count or carried scalar structure in the
  validated iteration cancels loop capture (`_LoopCaptureFailed`); the trace
  callback then retries once with loop capture disabled and records the
  existing unrolled tape, so prior replay hits (for example `syrk` and
  `char_rnn`) do not regress. Data-dependent branches on loop indices,
  dynamic slice bounds, Python container indexing with a loop index,
  `break`/`continue`/`return` exiting a loop, and `while` loops all fall back.
- **Liveness and optimizer.** Loop tapes resolve marker jump indices after
  tracing; the CSE/AOT-fusion optimizer is skipped for tapes containing loop
  nodes in this increment (the straight-line optimizer is untouched), while
  buffer liveness keeps all template buffers referenced by the loop markers.
  Transactions, FP-flag fallback and input shadowing from Phase 2 apply inside
  loop bodies unchanged: a watched flag discards the whole shadow and reruns
  Python.

### Measurements

Native Apple M1 Pro (ARM64, macOS 27.2.0, CPython 3.13.12, NumPy 2.5.5),
quickest of 5 alternating rounds; all four ways bit-exact. Commands:

```bash
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size small --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size large --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loops --program make_decision --size small --runs 5
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loops --program make_decision --size large --runs 5
```

**Loop microbenchmarks, small size (ARM64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.13 | 0.14 | 0.17 | 0.16 | 1.06x | 0 | 0 | 1.29 | yes |
| `independent_row_reduction` | 0.10 | 0.09 | 0.09 | 0.08 | 1.12x | 0 | 0 | 1.10 | yes |
| `scalar_recurrence` | 0.10 | 0.09 | 0.11 | 0.09 | 1.22x | 5 | 8 | 1.69 | yes |
| `array_recurrence` | 0.13 | 0.14 | 0.15 | 0.15 | 1.00x | 0 | 0 | 1.14 | yes |
| `stencil_1d` | 0.19 | 0.19 | 0.22 | 0.13 | 1.69x | 5 | 11 | 2.61 | yes |
| `stencil_2d` | 0.15 | 0.16 | 0.16 | 0.10 | 1.60x | 5 | 16 | 3.11 | yes |
| `stencil_3d` | 0.10 | 0.11 | 0.11 | 0.08 | 1.38x | 5 | 22 | 3.98 | yes |
| `double_buffered_step` | 0.08 | 0.10 | 0.11 | 0.09 | 1.22x | 5 | 21 | 2.14 | yes |
| `order_sensitive_reduction` | 0.07 | 0.08 | 0.09 | 0.07 | 1.29x | 5 | 7 | 1.44 | yes |
| `invariant_if` | 0.09 | 0.09 | 0.11 | 0.10 | 1.10x | 0 | 0 | 1.11 | yes |
| `data_dependent_if` | 0.11 | 0.12 | 0.14 | 0.13 | 1.08x | 0 | 0 | 1.10 | yes |
| `indirect_index` | 0.14 | 0.15 | 0.16 | 0.15 | 1.07x | 0 | 0 | 1.30 | yes |
| `overlapping_views` | 0.07 | 0.08 | 0.09 | 0.07 | 1.29x | 5 | 7 | 1.60 | yes |
| `mid_loop_divide` | 0.15 | 0.16 | 0.18 | 0.22 | 0.82x | 0 | 9 | 2.59 | yes |
| `rejected_while` | 0.06 | 0.07 | 0.08 | 0.08 | 1.00x | 5 | 512 | 8.18 | yes |
| `rejected_break` | 0.04 | 0.05 | 0.06 | 0.06 | 1.00x | 0 | 0 | 1.10 | yes |
| `rejected_dynamic_bound` | 0.05 | 0.05 | 0.07 | 0.07 | 1.00x | 0 | 0 | 0.97 | yes |
| `rejected_list_iteration` | 0.06 | 0.04 | 0.07 | 0.06 | 1.17x | 0 | 0 | 0.87 | yes |

**Loop microbenchmarks, large size (ARM64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.65 | 0.72 | 0.73 | 0.73 | 1.00x | 0 | 0 | 2.66 | yes |
| `independent_row_reduction` | 0.21 | 0.10 | 0.10 | 0.10 | 1.00x | 0 | 0 | 1.03 | yes |
| `scalar_recurrence` | 0.42 | 0.43 | 0.43 | 0.22 | 1.95x | 5 | 8 | 4.03 | yes |
| `array_recurrence` | 0.69 | 0.75 | 0.73 | 0.74 | 0.99x | 0 | 0 | 2.26 | yes |
| `stencil_1d` | 1.12 | 1.15 | 1.15 | 0.45 | 2.56x | 5 | 11 | 10.60 | yes |
| `stencil_2d` | 0.47 | 0.47 | 0.49 | 0.18 | 2.72x | 5 | 16 | 7.86 | yes |
| `stencil_3d` | 0.42 | 0.43 | 0.44 | 0.16 | 2.75x | 5 | 22 | 8.59 | yes |
| `double_buffered_step` | 0.08 | 0.10 | 0.10 | 0.07 | 1.43x | 5 | 31 | 2.22 | yes |
| `order_sensitive_reduction` | 0.30 | 0.31 | 0.32 | 0.15 | 2.13x | 5 | 7 | 3.66 | yes |
| `invariant_if` | 0.42 | 0.44 | 0.45 | 0.45 | 1.00x | 0 | 0 | 2.19 | yes |
| `data_dependent_if` | 0.62 | 0.64 | 0.66 | 0.65 | 1.02x | 0 | 0 | 2.31 | yes |
| `indirect_index` | 0.84 | 0.85 | 0.87 | 0.87 | 1.00x | 0 | 0 | 2.65 | yes |
| `overlapping_views` | 0.36 | 0.37 | 0.38 | 0.19 | 2.00x | 5 | 7 | 4.70 | yes |
| `mid_loop_divide` | 0.97 | 0.99 | 0.99 | 1.28 | 0.77x | 0 | 9 | 12.73 | yes |
| `rejected_while` | 0.15 | 0.15 | 0.17 | 0.17 | 1.00x | 5 | 2048 | 29.45 | yes |
| `rejected_break` | 0.07 | 0.08 | 0.09 | 0.09 | 1.00x | 0 | 0 | 1.06 | yes |
| `rejected_dynamic_bound` | 0.08 | 0.09 | 0.11 | 0.10 | 1.10x | 0 | 0 | 1.05 | yes |
| `rejected_list_iteration` | 0.08 | 0.06 | 0.10 | 0.11 | 0.91x | 0 | 0 | 0.97 | yes |

**`loops.py` and `make_decision`, small size (ARM64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `make_decision` | 15.02 | 9.00 | 9.25 | 2.18 | 4.24x | 5 | 10 | 42.27 | yes |
| `seidel_2d` | 2.21 | 2.09 | 2.11 | 0.60 | 3.52x | 5 | 20 | 38.06 | yes |
| `syrk` | 0.71 | 0.60 | 0.60 | 0.15 | 4.00x | 5 | 2430 | 59.49 | yes |
| `local_maxima` | 11.07 | 11.13 | 11.13 | 12.80 | 0.87x | 0 | 0 | 28.58 | yes |
| `wdist` | 0.70 | 0.53 | 0.53 | 0.12 | 4.42x | 5 | 11 | 5.34 | yes |

**`loops.py` and `make_decision`, large size (ARM64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `make_decision` | 151.48 | 89.00 | 75.57 | 74.52 | 1.01x | 0 | 0 | 158.19 | yes |
| `seidel_2d` | 45.04 | 43.48 | 44.13 | 12.45 | 3.54x | 5 | 20 | 834.52 | yes |
| `syrk` | 22.40 | 19.40 | 19.23 | 19.49 | 0.99x | 0 | 0 | 41.10 | yes |
| `local_maxima` | 101.49 | 101.37 | 102.65 | 118.81 | 0.86x | 0 | 0 | 236.72 | yes |
| `wdist` | 6.14 | 4.79 | 4.45 | 0.93 | 4.78x | 5 | 11 | 33.03 | yes |

Small `make_decision` falls from 57,345 ops and ~806 ms warm-up in Phase 0
to **10 tape ops and ~42 ms warm-up**, while staying at 2.18 ms replay
(4.25x over `lazy+fuse`). `stencil_1d`/`stencil_2d`/`stencil_3d` shrink to
11/16/22 ops and 2.6/3.1/4.0 ms warm-up; `scalar_recurrence` (8 ops),
`order_sensitive_reduction` (7 ops), `overlapping_views` (7 ops) and
`double_buffered_step` (21 ops) all hit with scalar peeling and dynamic views.
`seidel_2d` is captured at 20 ops (small and large) and is 3.49x small / 3.54x
large over `lazy+fuse`; `wdist` is 11 ops and 4.35x small / 4.80x large.
`syrk` still cancels loop capture on its variable-length `:i+1` slice and
falls back to the unrolled tape (2,430 ops small, 4.14x; large exceeds the
unrolled cap and needs dynamic slice support). `local_maxima` still falls back
on unsupported ops. The nested large `seidel_2d` warm-up is ~834 ms because
the tracing call executes the remaining plain iterations through wrapper
objects; tape ops stay 20.

Measured on the native Intel Core i5-14600KF (Linux x86-64, CPython 3.13.15, NumPy
2.5.5), pinned to one performance core with single-threaded BLAS
(`taskset -c 0 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1 uv run --python 3.13 ...`), quickest of 5 alternating
rounds, every way bit-exact. The same four commands above were used.

**Loop microbenchmarks, small size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.09 | 0.11 | 0.11 | 0.11 | 1.00x | 0 | 0 | 1.04 | yes |
| `independent_row_reduction` | 0.09 | 0.06 | 0.07 | 0.06 | 1.17x | 0 | 0 | 0.87 | yes |
| `scalar_recurrence` | 0.07 | 0.08 | 0.09 | 0.07 | 1.29x | 5 | 8 | 1.34 | yes |
| `array_recurrence` | 0.09 | 0.11 | 0.12 | 0.11 | 1.09x | 0 | 0 | 0.96 | yes |
| `stencil_1d` | 0.14 | 0.15 | 0.16 | 0.09 | 1.78x | 5 | 11 | 1.96 | yes |
| `stencil_2d` | 0.10 | 0.11 | 0.12 | 0.07 | 1.71x | 5 | 16 | 2.55 | yes |
| `stencil_3d` | 0.07 | 0.08 | 0.10 | 0.06 | 1.67x | 5 | 22 | 3.10 | yes |
| `double_buffered_step` | 0.06 | 0.09 | 0.08 | 0.06 | 1.33x | 5 | 21 | 1.71 | yes |
| `order_sensitive_reduction` | 0.06 | 0.07 | 0.07 | 0.06 | 1.17x | 5 | 7 | 1.18 | yes |
| `invariant_if` | 0.07 | 0.08 | 0.09 | 0.08 | 1.12x | 0 | 0 | 0.92 | yes |
| `data_dependent_if` | 0.08 | 0.10 | 0.10 | 0.10 | 1.00x | 0 | 0 | 0.99 | yes |
| `indirect_index` | 0.11 | 0.12 | 0.14 | 0.13 | 1.08x | 0 | 0 | 1.07 | yes |
| `overlapping_views` | 0.06 | 0.07 | 0.08 | 0.06 | 1.33x | 5 | 7 | 1.32 | yes |
| `mid_loop_divide` | 0.11 | 0.13 | 0.14 | 0.17 | 0.82x | 0 | 9 | 1.92 | yes |
| `rejected_while` | 0.04 | 0.06 | 0.06 | 0.06 | 1.00x | 5 | 512 | 6.42 | yes |
| `rejected_break` | 0.03 | 0.04 | 0.05 | 0.05 | 1.00x | 0 | 0 | 0.88 | yes |
| `rejected_dynamic_bound` | 0.03 | 0.05 | 0.06 | 0.06 | 1.00x | 0 | 0 | 0.83 | yes |
| `rejected_list_iteration` | 0.04 | 0.04 | 0.06 | 0.06 | 1.00x | 0 | 0 | 0.74 | yes |

**Loop microbenchmarks, large size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | 0.53 | 0.54 | 0.56 | 0.56 | 1.00x | 0 | 0 | 1.90 | yes |
| `independent_row_reduction` | 0.20 | 0.10 | 0.10 | 0.10 | 1.00x | 0 | 0 | 0.90 | yes |
| `scalar_recurrence` | 0.35 | 0.36 | 0.38 | 0.19 | 2.00x | 5 | 8 | 3.15 | yes |
| `array_recurrence` | 0.55 | 0.57 | 0.58 | 0.57 | 1.02x | 0 | 0 | 1.90 | yes |
| `stencil_1d` | 0.88 | 0.91 | 0.90 | 0.35 | 2.57x | 5 | 11 | 7.30 | yes |
| `stencil_2d` | 0.34 | 0.35 | 0.36 | 0.15 | 2.40x | 5 | 16 | 5.47 | yes |
| `stencil_3d` | 0.31 | 0.32 | 0.32 | 0.13 | 2.46x | 5 | 22 | 6.38 | yes |
| `double_buffered_step` | 0.08 | 0.10 | 0.09 | 0.07 | 1.29x | 5 | 31 | 1.93 | yes |
| `order_sensitive_reduction` | 0.25 | 0.26 | 0.28 | 0.13 | 2.15x | 5 | 7 | 2.67 | yes |
| `invariant_if` | 0.34 | 0.36 | 0.37 | 0.37 | 1.00x | 0 | 0 | 1.48 | yes |
| `data_dependent_if` | 0.46 | 0.48 | 0.49 | 0.49 | 1.00x | 0 | 0 | 1.74 | yes |
| `indirect_index` | 0.67 | 0.69 | 0.71 | 0.70 | 1.01x | 0 | 0 | 2.17 | yes |
| `overlapping_views` | 0.29 | 0.31 | 0.31 | 0.15 | 2.07x | 5 | 7 | 3.31 | yes |
| `mid_loop_divide` | 0.71 | 0.72 | 0.74 | 0.99 | 0.75x | 0 | 9 | 7.94 | yes |
| `rejected_while` | 0.11 | 0.12 | 0.13 | 0.10 | 1.30x | 5 | 2048 | 23.76 | yes |
| `rejected_break` | 0.06 | 0.07 | 0.08 | 0.07 | 1.14x | 0 | 0 | 0.96 | yes |
| `rejected_dynamic_bound` | 0.07 | 0.08 | 0.09 | 0.08 | 1.12x | 0 | 0 | 0.90 | yes |
| `rejected_list_iteration` | 0.08 | 0.05 | 0.10 | 0.10 | 1.00x | 0 | 0 | 0.83 | yes |

**`loops.py` and `make_decision`, small size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `make_decision` | 11.80 | 7.24 | 7.39 | 1.24 | 5.96x | 5 | 10 | 30.37 | yes |
| `seidel_2d` | 1.75 | 1.62 | 1.65 | 0.49 | 3.37x | 5 | 20 | 24.80 | yes |
| `syrk` | 0.65 | 0.54 | 0.53 | 0.15 | 3.53x | 5 | 2430 | 49.31 | yes |
| `local_maxima` | 8.90 | 8.93 | 8.90 | 10.36 | 0.86x | 0 | 0 | 21.37 | yes |
| `wdist` | 0.57 | 0.45 | 0.44 | 0.09 | 4.89x | 5 | 11 | 3.46 | yes |

**`loops.py` and `make_decision`, large size (x86-64)**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | hits | tape ops | warm ms | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `make_decision` | 117.67 | 72.78 | 62.55 | 62.28 | 1.00x | 0 | 0 | 125.47 | yes |
| `seidel_2d` | 34.09 | 33.15 | 33.30 | 9.49 | 3.51x | 5 | 20 | 494.03 | yes |
| `syrk` | 18.29 | 16.01 | 15.84 | 15.44 | 1.03x | 0 | 0 | 32.45 | yes |
| `local_maxima` | 77.83 | 78.08 | 77.85 | 90.75 | 0.86x | 0 | 0 | 181.16 | yes |
| `wdist` | 4.89 | 3.76 | 3.62 | 0.48 | 7.54x | 5 | 11 | 23.19 | yes |

The x86-64 run mirrors ARM64: small `make_decision` is 10 ops / ~30 ms warm-up
(1.24 ms replay, 5.93x over `lazy+fuse`); `seidel_2d` is 20 ops and 3.35x
small / 3.51x large; `wdist` is 11 ops and 4.71x small / 7.52x large; the
scalar-carried, nested-stencil and overlapping-view microbenchmarks all hit
with single- to double-digit op counts.

## Phase 3: conservative affine dependence classifier (#544)

Implemented in `prototypes/lazy/dependences.py`, integrated into the loop tape
compile in `prototypes/lazy/replay.py` and tested by
`tests/test_lazy_dependences.py`.  The classifier runs once per captured tape
before the C tape is registered.  It changes no execution path and no bits;
it records the class on each loop marker and exposes full classifications
through `replay.loop_classifications(code)` (and class names through
`replay.loop_classes(code)`).

### Access summaries

Every buffer operation in a loop body is summarized relative to its **root**
buffer, with static views folded through their parent chain:

```text
byte_offset = const + sum(coeff[k] * induction_value[k])
```

An exact element access (`OP_GET_DYN_ELEM`, `OP_SET_DYN_ELEM`,
`OP_GET_DYN_IDX_SCALAR`, `OP_SET_DYN_IDX_SCALAR`, `OP_SET_DYN_IDX_CONST`,
`OP_ADD_DYN_IDX_CONST`, static scalar read/write) records its itemsize width,
constant byte offset and affine byte coefficients per dynamic slot.
A whole-view or strided operation is summarized as a conservative contiguous
byte interval `[min_offset, max_offset + itemsize)` covering the view's span;
its stride gaps are included so an interval test can only over-approximate
overlap.  `Access` also carries the accessed buffer id, its root id, the
operation order, neighbour offsets in iteration units and an `unknown` flag.

The classifier rejects an access as non-affine when an index expression uses a
dynamic slot that is not a loop induction variable (for example an `argmin`
slot or an input-list slot), when an index descriptor is malformed, or when
an opcode is `OP_GATHER_2D_ARANGE` / `OP_SCATTER_ADD_2D_ARANGE` /
`OP_ARGMIN_LAST` or otherwise unknown.  Loop-invariant ancestor induction
slots remain affine and cancel in comparisons when both accesses share their
coefficient; differing ancestor/outer coefficients conservatively imply a
possible dependence.

Scalar state is tracked separately from buffers.  A scalar slot is
**carried** when an operation reads it before its first write in the body (or
reads and writes it in the same combine operation) and the body writes it
somewhere.  Read-only invariant scalars are not carried.  The carried slots
and their reduction/recurrence classification are reported in
`LoopClassification`.

### Loop-local scratch and alias rules

A root buffer of kind `BUF_SCRATCH` is classified **private** only when its
first body access is a write of the whole root span from the root buffer
itself with no dynamic terms, and the root is not live-out (read after the
loop exits).  Such a scratch root is overwritten before any read every
iteration and never observed outside the loop, so no value flows between
iterations; it is listed in `LoopClassification.private_buffers` so a later
transformation that parallelises iterations can privatise it explicitly.  Any
other scratch (including a first partial write, a first read, or a live-out
scratch buffer) is analysed like an ordinary buffer.  Views resolve to their
root, so overlapping views on the same input/output buffer are compared in the
same root address space, including same-root self-WAW checks on loop-invariant
or aliased write addresses.  Distinct input roots are assumed disjoint; the
replay runtime already rejects a mutated input root that overlaps another input
root at call time.

### Classifier lattice and rules

Classes are assigned conservatively in this order:

1. **Unknown** if any access/op is non-affine or indirect, or if a bounded
   dependence test exhausts its search budget.
2. If there is cross-iteration buffer dependence, **stencil** when neighbour
   offsets are present and either the access uses more than one induction slot
   in scope or neighbour offsets span multiple sides; otherwise **recurrence**.
3. If there is no buffer dependence but a carried scalar exists, **reduction**
   when every carried slot is a single fixed-order `add`, `multiply`,
   `maximum` or `minimum` combine that reads and writes the slot once;
   otherwise **recurrence**.
4. If there is no dependence and a non-private access has nonzero affine
   neighbour offsets, **stencil** (out-of-place stencils have neighbour reads
   without a cross-iteration dependence).
5. Otherwise **independent**.

For each class the classification also records deduplicated reasons, the
symbolic `Access` list, carried scalar slots, witness `Dependence` records
(with sink-minus-source distance vectors when solved), neighbour offsets,
scope slots and private buffers.

### Affine dependence tests

The dependence tests follow Banerjee's bounded affine test family [[3]](#ref-3)
with two safeguards beyond the simple test:

- For each pair of same-root write and read/write accesses, equal affine
  slopes on every induction slot reduce the equality (exact accesses, equal
  width) or byte-interval overlap (range accesses) to one bounded integer
  linear constraint `low <= const + sum(coeff[k] * delta[k]) <= high` over
  `delta[k] = sink_iteration[k] - source_iteration[k]` with
  `-(count[k] - 1) <= delta[k] <= count[k] - 1`, requiring
  `delta[target] != 0`.  Exact equality applies a GCD divisibility rejection
  before search; the bounded solver enumerates near-zero candidates with
  interval pruning and returns a witness distance vector.
- Access pairs with different affine slopes are conservatively treated as
  possibly dependent (witness distance `None`) rather than solved or called
  independent.  Root/dynamic-slot misuse, unequal exact widths, or solver
  step-budget exhaustion also stay conservative (`Unknown`).

This proves no false-independent classification while keeping the solved
affine cases exact for all iteration bounds of the current tape.

### Property tests and coverage

`tests/test_lazy_dependences.py` checks:

- `_solve_interval` against exhaustive bounded enumeration on random generated
  linear systems: no false negative/positive, every witness is in bounds and
  satisfies the interval with `delta[target] != 0` (Hypothesis);
- random access pairs: a false `_access_dependence` result means no concrete
  overlap exists under exhaustive iteration enumeration, and every witness
  reproduces an actual overlap with `delta[target] != 0`;
- independent affine-scatter loops (Hypothesis over trip count, stride, scale
  and input seed) survive a shuffled/tiled oracle execution bit-for-bit;
  dependent recurrence/reduction loops are not independent and reversal
  changes bits;
- private scratch needs a full first write; invariant scalars are not
  carried; solver budget exhaustion / unproven tests yield `unknown`;
- capture coverage and classes for `loop_bench`, `loops.py` and
  `make_decision`.

Coverage over the loop microbenchmarks and corpus at the small size (native
runs on ARM64 and x86-64 agree; the classification is architecture
independent):

| Class | Captured loop nodes |
|---|---|
| **independent** | `loop_bench`: `independent_elementwise`, `independent_row_reduction`, `mid_loop_divide`; `loops.py`: `wdist` (2 nodes, each with loop-local private scratch); `corpus`: none |
| **reduction** | `loop_bench`: `order_sensitive_reduction`; `loops.py`: none; `corpus`: none |
| **recurrence** | `loop_bench`: `scalar_recurrence`, `array_recurrence`, `overlapping_views`; `loops.py`: `seidel_2d` inner `j` loop; `corpus`: none |
| **stencil** | `loop_bench`: `stencil_1d` (1), `stencil_2d` (2), `stencil_3d` (3); `loops.py`: `seidel_2d` time and row loops; `corpus`: none |
| **unknown** | `loop_bench`: none captured; `loops.py`: none; `corpus`: `make_decision` |

`independent_elementwise`, `independent_row_reduction` and `array_recurrence`
became capturable in Phase 4 with `np.empty`/`np.empty_like` support.  The
remaining eight `loop_bench` cases have no captured loop node
(`double_buffered_step` and `rejected_while` execute as unrolled straight-line
tapes; `invariant_if`, `data_dependent_if`, `indirect_index`,
`rejected_break`, `rejected_dynamic_bound` and `rejected_list_iteration` are
rejected before classification).  The other 28 corpus programs likewise
compile straight-line or unrolled tapes without loop nodes.  In `loops.py`,
`syrk` falls back to an unrolled tape and `local_maxima` is rejected before
replay; `seidel_2d` and `wdist` are classified.  This is the classifier
coverage at the loop-aware IR boundary; classifying those currently uncaptured
shapes is work for later phases.

### Measurements

Classification is compile-time analysis; runtime results, warnings,
exceptions, tape ops and replay hits are unchanged from Phase 1/2.  Native
wall time of one `classify_tape_loops` call during tape compile, median of 7
fresh traces on Apple M1 Pro (ARM64, macOS 27.2.0, CPython 3.13.12, NumPy
2.5.5) and Intel Core i5-14600KF (x86-64 Linux, CPython 3.13.15, pinned with
`taskset -c 0` and single-threaded BLAS):

| Tape | Classes | ARM64 ms | x86-64 ms |
|---|---|---:|---:|
| `seidel_2d` small | stencil, stencil, recurrence | 0.82 | 0.75 |
| `seidel_2d` large | stencil, stencil, recurrence | 1.32 | 1.02 |
| `wdist` small | independent, independent | 0.14 | 0.15 |
| `wdist` large | independent, independent | 0.14 | 0.17 |
| `make_decision` small | unknown | 0.08 | 0.08 |
| `stencil_2d` | stencil, stencil | 0.12 | 0.13 |
| `stencil_3d` | stencil, stencil, stencil | 0.22 | 0.23 |
| `scalar_recurrence` | recurrence | 0.03 | 0.03 |
| `order_sensitive_reduction` | reduction | 0.02 | 0.03 |
| `overlapping_views` | recurrence | 0.05 | 0.06 |
| `mid_loop_divide` | independent | 0.06 | 0.07 |

The largest classification in the measured set is under 1.5 ms per compiled
tape on both architectures.  The loop/replay/dependence tests pass natively on
ARM64 and x86-64.



## Phase 4: independent-loop batching lowerings (#545)

Implemented in `prototypes/lazy/loop_transforms.py`, wired into the loop-tape
compile in `prototypes/lazy/replay.py` and tested by
`tests/test_lazy_loop_transforms.py`.  The classifier runs first, records each
loop's class, and then dependence-proven independent loops are lowered before
their markers' jump indices are finalized.  `replay.loop_transforms(code)`
reports the lowerings applied to each code object.  Every lowering preserves
each output element's exact sequence of typed NumPy ufunc calls; no
reassociation is introduced and no new C arithmetic kernel was needed.

### Capturing empty allocations

`np.empty(shape, dtype=...)` and `np.empty_like(array)` are now recorded as
scratch buffers with no tape op.  A loop that fills such an array before
returning it gets a normal `BUF_OUTPUT` allocation in the C tape VM, matching
NumPy's uninitialized-buffer semantics while making the independent loop
microbenchmarks capturable.  This is what brings `independent_elementwise`,
`independent_row_reduction` and `array_recurrence` into the loop IR.

### Lowered transformations

The transformations are attempted bottom-up on independent loop nodes only;
a nested loop already lowered inside an outer loop skips further lowering of
that outer loop in this increment.  Each recognizes a narrow body shape and
falls back to the original sequential loop when anything does not match.

1. **`scalar-elementwise-batch`** (`OP_GET_DYN_IDX_SCALAR` loads from
   1-D contiguous roots, an `OP_UFUNC_SCALAR_GEN` DAG, and a single affine
   `OP_SET_DYN_ELEM` store).  It replaces the loop with static batch views of
   shape `(count,)` over the input and output buffers, lowers the scalar DAG
   to typed `OP_UFUNC_UNARY_GEN` / `OP_UFUNC_BINARY_GEN` over those views, and
   writes the result view with `OP_COPY_VIEW`.  Positive output stride
   coefficient and non-zero `range()` start are supported; invariant scalar
   slots stay scalar operands and repeated input loads share one batch view.
   Example: `out[i] = x[i] * 2.0 + y[i]` becomes 3 tape ops instead of 7 ops
   executed per iteration.
2. **`row-reduction-batch`** (a dynamic 1-D row view over a parent array, one
   or more typed elementwise ufuncs, one `OP_SUM_ALL`, and an affine vector
   store).  It widens the dynamic row view with a leading batch dimension
   `(count, row_len)`, computes the elementwise chain into one batch scratch,
   lowers the reduction to `OP_SUM_AXIS1` (pairwise row sums matching NumPy's
   `OP_SUM_ALL` order), and copies the result vector with `OP_COPY_VIEW`.
   Example: `out[i] = np.sum(row * row)` becomes 3 tape ops.
3. **`vector-inner-batch`** (an independent inner nested loop over a dynamic
   1-D view with typed array ufuncs, `OP_SUM_ALL`, scalar ufuncs such as
   `np.sqrt`, and a final N-D affine `OP_SET_DYN_ELEM` store).  It widens the
   target-dependent view to a leading batch dimension, keeps residual outer
   induction terms as dynamic view terms, broadcasts loop-invariant views,
   turns the elementwise chain into bulk typed ufuncs, lowers the reduction to
   `OP_SUM_AXIS1`, lowers scalar ufuncs to vector unary/binary ops, and
   writes the batch outputs into an N-D view that retains the outer loop's
   dynamic terms.  Example: `wdist`'s inner `jj` loop is replaced by one
   vectorized column batch per outer `ii`.

### Measurements

Native measurements use the same four `replay_time` commands as Phase 1
(single-threaded BLAS; x86-64 pinned to one core with `taskset -c 0`,
quickest of 5 rounds, all ways bit-exact).  The targeted independent loop
programs after Phase 4:

**ARM64 (Apple M1 Pro, macOS 27.2.0, CPython 3.13.12, NumPy 2.5.5)**

| program | size | NumPy ms | lazy+fuse ms | replay ms | vs lazy | tape ops | exact |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | small | 0.11 | 0.15 | 0.07 | 2.07x | 3 | yes |
| `independent_elementwise` | large | 0.67 | 0.73 | 0.08 | 9.15x | 3 | yes |
| `independent_row_reduction` | small | 0.09 | 0.06 | 0.07 | 0.93x | 3 | yes |
| `independent_row_reduction` | large | 0.22 | 0.11 | 0.07 | 1.62x | 3 | yes |
| `wdist` | small | 0.72 | 0.52 | 0.07 | 7.24x | 9 | yes |
| `wdist` | large | 6.29 | 4.20 | 0.39 | 10.80x | 9 | yes |

**x86-64 (Intel Core i5-14600KF, Linux, CPython 3.13.15, NumPy 2.5.5, pinned)**

| program | size | NumPy ms | lazy+fuse ms | replay ms | vs lazy | tape ops | exact |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `independent_elementwise` | small | 0.09 | 0.11 | 0.06 | 1.93x | 3 | yes |
| `independent_elementwise` | large | 0.53 | 0.56 | 0.07 | 8.18x | 3 | yes |
| `independent_row_reduction` | small | 0.09 | 0.07 | 0.05 | 1.22x | 3 | yes |
| `independent_row_reduction` | large | 0.19 | 0.09 | 0.06 | 1.49x | 3 | yes |
| `wdist` | small | 0.57 | 0.43 | 0.07 | 6.48x | 9 | yes |
| `wdist` | large | 4.93 | 3.57 | 0.37 | 9.66x | 9 | yes |

Gains over the prior replay tapes, at the same sizes and commands:

| attempt | target | baseline replay ms | after replay ms | gain |
|---|---|---|---:|---:|---:|
| `scalar-elementwise-batch` | `independent_elementwise` small/large ARM | 0.16 / 0.73 | 0.07 / 0.08 | 2.3x / 9.1x |
| `scalar-elementwise-batch` | `independent_elementwise` small/large x86 | 0.11 / 0.56 | 0.06 / 0.07 | 1.8x / 8.0x |
| `row-reduction-batch` | `independent_row_reduction` small/large ARM | 0.08 / 0.10 | 0.07 / 0.07 | 1.1x / 1.4x |
| `row-reduction-batch` | `independent_row_reduction` small/large x86 | 0.06 / 0.10 | 0.05 / 0.06 | 1.2x / 1.7x |
| `vector-inner-batch` | `wdist` small/large ARM | 0.12 / 0.93 | 0.07 / 0.39 | 1.7x / 2.4x |
| `vector-inner-batch` | `wdist` small/large x86 | 0.09 / 0.48 | 0.07 / 0.37 | 1.3x / 1.3x |

The scalar elementwise and row-reduction tape gains are larger on the C tape
alone (direct calls without the lazy wrapper: `independent_elementwise` large
0.211 ms -> 0.0024 ms; `independent_row_reduction` large 0.0048 ms ->
0.0012 ms); `wdist` direct tape calls fall 0.063 ms -> 0.012 ms small and
0.856 ms -> 0.330 ms large on ARM64.  The small ARM64
`independent_row_reduction` case is at parity because the fixed lazy/replay
wrapper cost dominates its 32-row tape.

Capture support also makes `array_recurrence` replay (recurrence, not
transformed) go from 0.15 ms / 0.74 ms (ARM64) and 0.11 ms / 0.57 ms (x86-64)
to 0.09 ms / 0.31 ms and 0.07 ms / 0.25 ms.

Rejected / unlowered shapes in this increment:

- `mid_loop_divide` is classified independent but has two ordered stores per
  iteration and is normally in the FP-flag fallback path; it stays on the
  sequential tape.
- `invariant_if` is still rejected before loop capture because its `bool`
  argument is not guarded by the current scalar input spec.
- `syrk` still cancels loop capture on its dynamic `:i+1` slice (small size is
  unchanged at 2,430 unrolled ops / 3.46x-4.14x over `lazy+fuse`; large size
  stays on the unrolled fallback) and `local_maxima` still falls back on
  unsupported `np.ndindex`/`np.ones`/tuple operations.  Those need new capture
  shapes or masked-view support and are left for a later increment; no
  regression was introduced in their results or timings.
- No new C arithmetic kernel was added: the existing typed ufunc,
  pairwise-axis-sum and copy-view tape ops were sufficient for the measured
  targets, so there was no custom-kernel candidate to keep.

No corpus program with a captured loop changed: the corpus's only loop node is
`make_decision`'s `unknown` loop, and the loop/replay/transform tests pass
natively on both ARM64 and x86-64 with identical outputs, warnings and
exceptions.



## Phase 5: dependent-loop compiled execution, reductions, recurrences and affine stencils (#546)

Implemented in the C tape VM (`prototypes/lazy/_replay.c`) with the lowering
pass in `prototypes/lazy/loop_transforms.py` and tests in
`tests/test_lazy_loop_transforms.py` and the differential loop tests.

### Legal transformations per dependent class

The transformations below are proved legal by the dependence classifier and
by preserving the exact sequential order of every operation:

- **Reduction** (`order_sensitive_reduction`, scalar reductions): keep the
  carried scalar in a double register for the duration of the loop and execute
  the same `add`/`multiply`/`maximum`/`minimum` combine order left to right.
  No reassociation, pairwise tree or vector accumulator is introduced; the
  result keeps NumPy's bits for NaN, signed zero and rounding.
- **Recurrence / scan** (`scalar_recurrence`, `array_recurrence`,
  `overlapping_views`, `seidel_2d` inner scan): preserve the sequential order
  along the carried axis.  Carried scalars live in registers across the internal
  loop, and carried array elements use one base pointer per affine access that
  advances by the element's affine byte stride each iteration.  No iteration is
  reordered or tiled across a proven carried distance.
- **Affine stencil** (`stencil_1d`, `stencil_2d`, `stencil_3d`, `seidel_2d`
  outer/row loops): lower innermost scalar element loops whose affine
  neighbour loads and output store are all expressible as base pointer plus
  constant byte stride per iteration.  Each iteration executes the identical
  sequence of scalar operations and loads/stores, so every output element keeps
  its exact operation sequence; outer loops and their dependence order stay in
  place.  In Phase 5, multi-axis tiling/skewing/wavefront scheduling was left to
  a later backend; affine 2D outer stencil loops are now handled by
  [lazy-temporal-blocking-design.md](lazy-temporal-blocking-design.md).
- **Unknown**: no transformation; stays on the conservative sequential VM or
  fallback.

### Implementation

The lowering recognizes a loop whose entire body is a closed scalar element
program over `NPY_DOUBLE` buffers and scalar slots:

- `OP_GET_DYN_ELEM` / `OP_GET_DYN_IDX_SCALAR` loads,
- `OP_UFUNC_SCALAR_GEN` unary/binary `add`, `subtract`, `multiply`,
  `true_divide` (with `NPY_DOUBLE` loop types and typed constants),
- `OP_SET_DYN_ELEM` / `OP_SET_DYN_IDX_SCALAR` stores,

with no nested loop markers or vector operations.  The pass replaces the loop
markers and body with one `OP_FUSED_SCALAR_LOOP` tape op referencing a
`FlapProgram` in the tape.  The program stores the target induction slot,
start/count, one register per referenced scalar slot, and steps for loads,
stores, binary and unary scalar operations.  Each memory access carries a
constant byte offset (with the target slot's start folded in), residual affine
terms for outer induction slots, and a per-iteration byte stride.  At execution
the C VM computes each access base pointer once, initializes each register from
its starting scalar slot with `scalar_as_double`, runs the iteration loop
executing the steps in source order (advancing each load/store pointer by its
stride per iteration), then writes back only the registers modified by the loop
(`reg_written`, so non-`float64` invariant scalar slots are neither misread nor
clobbered) and leaves the induction slot at the last iteration value.  The C
build uses `-ffp-contract=off`, so no contraction changes the
rounding or operand order; hardware FP flags are still checked at the end of
the tape for transactional fallback with exact NumPy warnings and exceptions.

### Measurements

Native measurements use the same `replay_time` commands as Phase 1/4
(quickest of 5 rounds, single-threaded BLAS, x86-64 pinned with `taskset -c 0`,
all ways bit-exact).  The kept transformation is `fused-scalar-loop`; prior
replay times are the Phase 4 baselines on the same machines.

**ARM64 (Apple M1 Pro, macOS 27.2.0, CPython 3.13.12, NumPy 2.5.5)**

| program | size | lazy+fuse ms | replay ms | vs lazy | before replay -> after | tape ops | exact |
|---|---:|---:|---:|---:|---|---:|---:|
| `scalar_recurrence` | small | 0.12 | 0.07 | 1.65x | 0.09 -> 0.07 | 4 | yes |
| `scalar_recurrence` | large | 0.50 | 0.11 | 4.40x | 0.24 -> 0.11 | 4 | yes |
| `array_recurrence` | small | 0.17 | 0.07 | 2.35x | 0.09 -> 0.07 | 3 | yes |
| `array_recurrence` | large | 0.75 | 0.12 | 6.31x | 0.31 -> 0.12 | 3 | yes |
| `order_sensitive_reduction` | small | 0.10 | 0.08 | 1.31x | 0.08 -> 0.08 | 4 | yes |
| `order_sensitive_reduction` | large | 0.34 | 0.09 | 3.84x | 0.16 -> 0.09 | 4 | yes |
| `stencil_1d` | small | 0.21 | 0.07 | 3.05x | 0.11 -> 0.07 | 2 | yes |
| `stencil_1d` | large | 1.20 | 0.13 | 9.14x | 0.47 -> 0.13 | 2 | yes |
| `stencil_2d` | small | 0.17 | 0.07 | 2.42x | 0.08 -> 0.07 | 4 | yes |
| `stencil_2d` | large | 0.49 | 0.08 | 6.03x | 0.19 -> 0.08 | 4 | yes |
| `stencil_3d` | small | 0.12 | 0.08 | 1.51x | 0.07 -> 0.08 | 6 | yes |
| `stencil_3d` | large | 0.44 | 0.08 | 5.49x | 0.16 -> 0.08 | 6 | yes |
| `overlapping_views` | small | 0.11 | 0.07 | 1.54x | 0.08 -> 0.07 | 1 | yes |
| `overlapping_views` | large | 0.39 | 0.09 | 4.35x | 0.21 -> 0.09 | 1 | yes |
| `seidel_2d` | small | 2.14 | 0.18 | 11.85x | 0.62 -> 0.18 | 12 | yes |
| `seidel_2d` | large | 45.82 | 2.52 | 18.21x | 12.94 -> 2.52 | 12 | yes |

**x86-64 (Intel Core i5-14600KF, Linux, CPython 3.13.15, NumPy 2.5.5, pinned)**

| program | size | lazy+fuse ms | replay ms | vs lazy | before replay -> after | tape ops | exact |
|---|---:|---:|---:|---:|---|---:|---:|
| `scalar_recurrence` | small | 0.09 | 0.05 | 1.82x | 0.07 -> 0.05 | 4 | yes |
| `scalar_recurrence` | large | 0.37 | 0.06 | 5.91x | 0.20 -> 0.06 | 4 | yes |
| `array_recurrence` | small | 0.11 | 0.05 | 2.14x | 0.07 -> 0.05 | 3 | yes |
| `array_recurrence` | large | 0.58 | 0.08 | 6.90x | 0.25 -> 0.08 | 3 | yes |
| `order_sensitive_reduction` | small | 0.07 | 0.05 | 1.40x | 0.06 -> 0.05 | 4 | yes |
| `order_sensitive_reduction` | large | 0.27 | 0.06 | 4.63x | 0.14 -> 0.06 | 4 | yes |
| `stencil_1d` | small | 0.16 | 0.05 | 2.93x | 0.10 -> 0.05 | 2 | yes |
| `stencil_1d` | large | 0.90 | 0.09 | 9.89x | 0.36 -> 0.09 | 2 | yes |
| `stencil_2d` | small | 0.12 | 0.05 | 2.46x | 0.07 -> 0.05 | 4 | yes |
| `stencil_2d` | large | 0.36 | 0.06 | 6.05x | 0.16 -> 0.06 | 4 | yes |
| `stencil_3d` | small | 0.08 | 0.05 | 1.71x | 0.07 -> 0.05 | 6 | yes |
| `stencil_3d` | large | 0.32 | 0.06 | 5.06x | 0.15 -> 0.06 | 6 | yes |
| `overlapping_views` | small | 0.07 | 0.05 | 1.63x | 0.07 -> 0.05 | 1 | yes |
| `overlapping_views` | large | 0.31 | 0.06 | 4.80x | 0.16 -> 0.06 | 1 | yes |
| `seidel_2d` | small | 1.63 | 0.14 | 11.57x | 0.48 -> 0.14 | 12 | yes |
| `seidel_2d` | large | 33.20 | 1.57 | 21.09x | 18.85 -> 1.57 | 12 | yes |

Capture/transformation coverage: all scalar-dependent loop microbenchmarks
(`scalar_recurrence`, `order_sensitive_reduction`, `array_recurrence`,
`stencil_1d`, `stencil_2d`, `stencil_3d`, `overlapping_views`) lower to one
`OP_FUSED_SCALAR_LOOP` plus their surrounding setup ops; `seidel_2d` replaces
its inner recurrence loop only (12 ops total) while the two outer loops stay
sequential in the VM.  `wdist` remains on the Phase 4 `vector-inner-batch`
lowering; `independent_elementwise`/`independent_row_reduction` remain on
their Phase 4 lowerings.  Corpus programs are unchanged: the only corpus loop
node is `make_decision`'s `unknown` loop, so no corpus tape is rewritten.

Rejected attempts / deferred directions:

- **Reassociating reductions or vectorizing recurrences/scans** was rejected:
  `order_sensitive_reduction` and `seidel_2d`'s inner `A[i,j] += A[i,j-1]`
  depend on exact left-to-right floating-point order; pairwise or prefix
  vector forms change bits.  They keep the sequential order and are fused only
  at the scalar-operation/pointer-advance level.
- **A full polyhedral tiling/skewing/wavefront scheduler** was deferred in Phase 5:
  the measured stencil inner extents are short (6–32 cells) and the fused scalar
  loop already gives 5–9x over prior replay on large microbenchmarks and
  ~5x on `seidel_2d` large. Temporal blocking over larger outer 2D affine
  stencil loops was later added in
  [lazy-temporal-blocking-design.md](lazy-temporal-blocking-design.md); general
  polyhedral scheduling remains an optional backend.
- **Fusing dependent array-op bodies in `syrk`/`local_maxima`** is not
  possible without their capture shapes (dynamic slices, `np.ndindex`/tuple
  ops); they stay on their existing unrolled/fallback paths with no regression.



## Phase 6: convergence of loop IR with lazy/fused path (#547)

This phase completes the convergence between the loop IR and the lazy/fused execution path in two parts: the lazy-leaf input boundary (`IN_LAZY_ARRAY`) plus C-level fused program plan/layout caching and explicit `OuterLoopNode` compilation/execution (`prototypes/lazy/outer_loop.py` + `_fused.run_loop`).

### Convergence architecture and boundary

- **One loop/dependence model, two execution backends.** The loop node model
  and dependence classes of Phases 1–5 (`dependences.py`: `INDEPENDENT`,
  `REDUCTION`, `RECURRENCE`, `STENCIL`, `UNKNOWN`) remain the shared vocabulary.
  PEP 523 scalar/row replay (`replay.py` / `_replay.c`) owns counted
  scalar/row/column loops and their proven tape lowerings; `outer_loop.py`
  owns explicit counted outer array-loop nodes whose bodies contain
  `fuse.py`-planned `_fused.CompiledProgram` expressions, strided slice
  copies/fills, and cyclic buffer rotations; `fuse.py` owns graph
  construction, expression finding, tiler/laws, and `_fused` execution.
- **Large lazy array leaves do not materialize to enter replay or outer loops.**
  A lazy input above `AT_ONCE_BELOW` that already denotes a concrete `ndarray`
  leaf can enter both `replay.py` and `outer_loop.py` directly without forcing
  any pending graph work. Pending lazy arrays are never gathered by the guard:
  tracing declines and the lazy/fused path evaluates them normally.
- **C-level `CompiledProgram` plan & scratch-layout cache (`_fused.c` + `fuse.py`).**
  Repeated expressions in `fuse.py` and `outer_loop.py` pre-parse their kernel
  steps once into a `CompiledProgram` capsule (`_fused.compile_program`), cache
  the last walk-order/blocking layout across calls with matching shapes and
  strides, and reuse a single 64-byte-aligned block scratch buffer. Pointer
  aliasing/overlap checks still run on every call because buffer base addresses
  rotate across loop iterations. `_copies` skips set/dict allocation when no
  operand steps across elements.
- **Explicit `OuterLoopNode` IR (`prototypes/lazy/outer_loop.py` + `_fused.run_loop`).**
  When `replay.py` declines a function containing a Python `for` loop and
  `fuse` is active, `outer_loop.try_compile` traces the function on shadow
  buffers with an unindexed `_OuterRange` iterator:
  - Captures nested `LoopStep` nodes (`FOR` up to depth 8) containing
    `FusedProgramStep` (compiled via `fuse.py`), `CopyStep` (strided view
    copy), `FillStep` (strided scalar fill), and `RotateStep` (cyclic buffer
    pointer permutation detected automatically across iterations 0, 1, 2).
  - Enforces a mutation-invalidation rule before every write (materializing any
    live unmaterialized intermediate other than the RHS root whose expression
    reads the written buffer, e.g., `uvv` before `u += ...` in `gray_scott`) and
    stages shifted self-aliased writes through a loop-local scratch buffer.
  - Classifies each captured `LoopStep` conservatively using
    `dependences.LoopClassification` (`STENCIL`, `INDEPENDENT`, `RECURRENCE`,
    `REDUCTION`, `UNKNOWN`) and identifies loop-local private scratch buffers.
  - Executes the full loop nest in C (`_fused.run_loop`) with zero Python
    per-iteration graph construction, planning, or `ndarray` allocations.
- **Shared legality and transactional fallback.** Both `CompiledProgram` and
  `outer_loop.py` preserve bit-exact NumPy operation order, check `watched`
  floating-point flags (`fpsr` / `mxcsr`), shadow mutated caller arrays, commit
  only on a clean exit (`status == 0`), discard shadows and fall back cleanly to
  Python/NumPy on any guard miss or watched flag, and release all input
  references immediately after each call.

### Lazy leaf inputs in replay

`prototypes/lazy/replay.py` and `prototypes/lazy/_replay.c` add a read-only
replay input kind `IN_LAZY_ARRAY`:

- `_replay_input_array(arg)` returns the underlying `ndarray` only for an
  exact `ndarray`, a valued `LazyArray`, or a `LazyArray` cell whose node is a
  computed leaf (`operation is None`, no failure, value is an `ndarray`).  It
  does not call `gather()` or compute pending nodes; anything else returns
  None and trace aborts to the safe lazy path.
- `args_or_globals_suggest_numpy` in `_replay.c` recognises `LazyArray`
  arguments/globals so the frame hook offers lazy-leaf calls to the tracer.
- The compiled tape's input guard calls the extraction callback each replay
  call, verifies the exact dtype, shape and strides against the traced input,
  points the tape buffer at that ndarray, and keeps a strong reference to the
  extracted array only for the duration of the call (`tape_release_lazy_refs`
  clears all `IN_LAZY_ARRAY` references on guard failure, output discard, and
  clean tape exit so inputs are never retained past a call).  No lazy
  intermediate is materialized.
- Writing through a lazy input and returning a lazy input unchanged are
  rejected during tracing and fall back to the lazy path, preserving the
  identity and writability semantics of the caller's lazy arrays.  Outputs are
  fresh ndarrays as on the existing replay path.
- The tape still runs the counted loop as a bounded C loop node with the
  existing dependence classification and lowerings; only the input/guard
  boundary changed.

Attempted and rejected in this increment: a whole-computation plan-template
cache in `prototypes/lazy/fuse.py` keyed by the graph structure.  Building a
full structural blueprint costs about the same as planning, and Python
validation of the repeated blueprint cost ~12 ms for `wave`'s ~250 plans
against ~9.4 ms of actual planning there, so the attempt made `wave` slower
and was reverted.  The existing expression-level recipe cache (`_RECIPES`)
remains; whole-computation layout caching needs a lower-level or explicit
outer-loop-node implementation.

### Measurements

Native `replay_time --size large --runs 3` measurements (single-threaded BLAS,
x86-64 pinned with `taskset -c 0`, every way bit-exact):

**Outer-loop targets and `make_decision` large (ARM64 Apple M1 Pro, CPython 3.13.12, NumPy 2.5.5):**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | vs NumPy | hits | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cavity_flow` | 169.05 | 160.79 | 56.86 | 39.68 | 1.43x | 4.26x | 3 | yes |
| `gray_scott` | 109.97 | 110.91 | 71.41 | 45.19 | 1.58x | 2.43x | 3 | yes |
| `wave` | 98.27 | 95.63 | 68.78 | 24.20 | 2.84x | 4.06x | 3 | yes |
| `make_decision` | 150.56 | 84.26 | 72.01 | 21.21 | 3.39x | 7.10x | 3 | yes |

**Outer-loop targets and `make_decision` large (x86-64 Intel Core i5-14600KF, CPython 3.14.10, NumPy 2.5.5, pinned):**

| program | NumPy ms | installed | lazy+fuse | replay | vs lazy | vs NumPy | hits | exact |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cavity_flow` | 250.30 | 249.24 | 74.90 | 46.53 | 1.61x | 5.38x | 3 | yes |
| `gray_scott` | 131.38 | 131.20 | 80.49 | 37.14 | 2.17x | 3.54x | 3 | yes |
| `wave` | 108.66 | 110.69 | 78.66 | 16.46 | 4.78x | 6.60x | 3 | yes |
| `make_decision` | 192.05 | 112.53 | 81.79 | 16.51 | 4.95x | 11.63x | 3 | yes |

**Other large fusion targets (non-hitting, `hits = 0`, all bit-exact):**

| program | ARM64 lazy+fuse ms | ARM64 replay ms | vs lazy | x86-64 lazy+fuse ms | x86-64 replay ms | vs lazy | exact |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `regression` | 37.04 | 33.63 | 1.10x | 78.84 | 78.98 | 1.00x | yes |
| `attention` | 30.19 | 30.28 | 1.00x | 69.35 | 67.90 | 1.02x | yes |
| `veros_eos` | 80.37 | 76.85 | 1.05x | 122.69 | 124.33 | 0.99x | yes |
| `veros_isoneutral` | 203.58 | 203.96 | 1.00x | 378.86 | 380.37 | 1.00x | yes |
| `veros_tke` | 96.92 | 92.27 | 1.05x | 172.74 | 171.91 | 1.00x | yes |

Pure `fusion_time --size large --runs 3 --no-replay` runs confirm that C-level `CompiledProgram` caching in `_fused.c` keeps non-replay fusion at `76.63 ms` on `veros_eos`, `59.19 ms` on `cavity_flow`, `76.91 ms` on `gray_scott`, and `65.44 ms` on `wave` on ARM64 (`119.37 ms`, `75.28 ms`, `80.73 ms`, and `76.49 ms` under `--memory default` on pinned x86-64). Small `make_decision` stays on its 10-op loop tape, and non-hitting fusion targets remain within measurement noise. All 24 tests in `tests/test_lazy_loop_convergence.py` pass on both ARM64 (Python 3.13) and x86-64 (Python 3.14).



## Staged plan and subtasks

Each phase is an issue under [#540](https://github.com/sofeikov/hotkernels/issues/540). The first three are quick wins; then we hillclimb with measurements.

| Phase | Issue | Deliverable | Exit criterion |
|---|---|---|---|
| 0 | [#541](https://github.com/sofeikov/hotkernels/issues/541) | Loop microbenchmark suite, differential harness, baseline table, semantics contract | Baseline recorded on ARM64/x86-64; every benchmark has expected class/behavior |
| 1 | [#542](https://github.com/sofeikov/hotkernels/issues/542) | Loop-aware IR, counted-loop capture, C loop execution, loop-local scratch, large-base bounded views | Pure counted loops replay bit-exactly with bounded tape/compile time (e.g. small `make_decision`) |
| 2 | [#543](https://github.com/sofeikov/hotkernels/issues/543) | Transactional writes, writable views, alias rules | Mutating loops/views replay bit-exactly; failure leaves inputs untouched; `loops.py` eligible |
| 3 | [#544](https://github.com/sofeikov/hotkernels/issues/544) | Access summaries and conservative dependence classifier + property tests | Zero false-independent results; coverage table by class |
| 4 | [#545](https://github.com/sofeikov/hotkernels/issues/545) | Independent-loop batching/tiling/fusion transforms | Measured bit-exact speedups on independent loop targets, no corpus regression |
| 5 | [#546](https://github.com/sofeikov/hotkernels/issues/546) | Dependent-loop compiled execution, reductions, recurrences, affine stencils | Measured bit-exact speedups on dependent targets, no corpus regression |
| 6 | [#547](https://github.com/sofeikov/hotkernels/issues/547) | Plan caching and loop-node convergence with lazy/fused path, large/outer loops | At least one large/outer loop target improves with existing fusion gains preserved |

Existing narrower issues remain relevant: #536 (loop support in the tape VM), #535 (lazy/large-input eligibility), #537 (remaining op/view parity), #538 (tape reuse across recreated code objects) and #539 (typed reductions). Phase 1 builds on the shape of #536; phases 2/6 coordinate with #537/#535.

### Test and measurement plan

- **Microbenchmarks** cover each class and failure mode: independent elementwise, row loop with reduction, scalar/array recurrence, 1D/2D/3D stencil, double-buffered time step, order-sensitive float reduction, invariant/data-dependent `if`, indirect index, alias/overlap, mid-loop warning/exception rollback, and rejected shapes (`while`, `break`, dynamic bounds, list iteration).
- **Differential property tests** compare bit-for-bit results, dtypes, warnings, exceptions, output ownership and input immutability against plain NumPy. For independent loops, an oracle executes iterations in tiled/shuffled order and asserts bit-identical output; for dependent loops it asserts no reordering/reassociation is applied.
- **Real-world suite**: the 29-program corpus, 10 codebase programs and four `loops.py` programs, with the other 17 issue-298 programs re-added only if they add a class the microbenchmarks miss. Native ARM64 and x86-64 timings are reported with sizes and machine names; non-hitting programs stay within noise and cold-path overhead stays unchanged.

## Relationship to polyhedral compilation and other approaches

- **Polyhedral compilation** is the theory of affine static-control loop nests: polytope iteration domains, dependence distance vectors, legal tiling/skewing/fusion/vectorization, as in Pluto [[4]](#ref-4) and its descendants. It is directly useful for the affine stencil subset and for classifying dependences, but cannot ingest arbitrary Python control flow, opaque NumPy/library calls or dynamic shapes directly. Guarded specialization fixes shapes/bounds per tape, making a useful affine subset available; full polyhedral scheduling is an optional later backend, not a prerequisite.
- **Tracing JITs** (Gal et al. [[6]](#ref-6)) and **TorchDynamo** [[7]](#ref-7) motivate trace-once/guard-and-replay with speculative paths, but they generally rely on Python-level bytecode rewriting or unrolling loops; this design keeps the frame-entry tracer and adds a structured loop node so loops are not unrolled. No runtime machine-code generation is proposed initially; the C tape/loop interpreter plus fused kernels is the backend.
- **Why not annotations (JAX `scan`, Numba decorators, Cython):** they require changing user code. The runtime trace + guards gives the same loop IR without them; the price is conservative fallback whenever a loop is not uniform.
- **Alternatives rejected initially:** raising `MAX_TAPE_OPS`/unrolling (already shows the 0.7 s / 491k-op wall); a flat `OP_LOOP` without explicit carried state/transaction (cannot express reductions, recurrences or rollback); full bytecode CFG immediately (large semantics/portability risk before the affine subset proves its value).

## What changed in the building

1. **Loop detection mechanism:** instrumented `range` yielding affine `_TracedInt` induction values during the single trace call was chosen over `sys.monitoring`/bytecode CFG rewriting, preserving zero cold-path cost while validating the first iteration body before accepting a loop node.
2. **Transaction cost:** whole-root 64-byte-aligned shadow buffers in `#543` (shadow alloc/copy/commit in `tape_execute`) gave exact NumPy mutation and FP-flag rollback semantics with net speedups on `loops.py`; touched-range checkpoints were not needed.
3. **Loop-classification scope:** Phases 1–5 cover single and nested counted scalar/row/stencil loops in the replay VM, leaving explicit outer-loop nodes inside `fuse.py` open in `#547`.
4. **Reduction bit-exactness:** dependent reductions compile to `OP_FUSED_SCALAR_LOOP` executing in strict left-to-right Python source order with `-ffp-contract=off`, preserving NaNs, signed zeros, and NumPy rounding bits.
5. **Convergence boundary:** Phase 6 initially added a separate `outer_loop.py` tracer and `_fused.compile_loop`/`run_loop` runner (`#547`). Those were later unified into the single PEP 523 `_replay` VM using `OP_FUSED_PROGRAM` (calling `_fused.c`'s `exec_program_raw` via a C capsule), `OP_ROTATE`, `IN_DYN_INT`, `BUF_LARGE_SCRATCH`, and loop-local array rebinding in `replay_tracer.py`. `outer_loop.py` and `_fused.compile_loop`/`run_loop` were deleted.
6. **Speculation:** LRPD-style runtime independence speculation and data-dependent intra-loop branches remain deferred; non-affine or branching loops fall back silently.

## References

1. <a id="ref-1"></a>B. Cannon and D. Viehland. 2016. PEP 523 – Adding a frame evaluation API to CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0523/>. Defines `_PyInterpreterState_SetEvalFrameFunc` and code-object extra storage used to intercept frame evaluation without modifying user code.
2. <a id="ref-2"></a>M. Shannon. 2021. PEP 669 – Low Impact Monitoring for CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0669/>. Defines `sys.monitoring` events considered here as a trace-time loop-boundary detector and whose live state replay respects.
3. <a id="ref-3"></a>U. Banerjee. 1988. *Dependence Analysis for Supercomputing*. Kluwer Academic Publishers, Boston. <https://doi.org/10.1007/978-1-4684-6894-6>. Classical dependence tests for affine array subscripts used as the basis for the simple classifier.
4. <a id="ref-4"></a>U. Bondhugula, A. Hartono, J. Ramanujam and P. Sadayappan. 2008. A practical automatic polyhedral parallelizer and locality optimizer. In *Proceedings of the 29th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '08)*, 101–113. <https://doi.org/10.1145/1375581.1375595>. Pluto, the reference point for affine loop dependence analysis and tiling/skewing transformations of static control parts.
5. <a id="ref-5"></a>L. Rauchwerger and D. Padua. 1995. The LRPD test: speculative run-time parallelization of loops with privatization and reduction parallelization. In *Proceedings of the ACM SIGPLAN 1995 Conference on Programming Language Design and Implementation (PLDI '95)*, ACM SIGPLAN Notices 30(6), 218–232. <https://doi.org/10.1145/223428.207148>. Speculative runtime dependence/conflict checking with fallback for loops whose independence cannot be proven statically.
6. <a id="ref-6"></a>A. Gal, B. Eich, M. Shaver, D. Anderson, M. Mandelin, M. R. Haghighat, B. Kaplan, G. Hoare, B. Zbarsky, J. Orendorff, J. Ruderman, E. W. Smith, R. Reitmaier, M. Bebenita, M. Chang and M. Franz. 2009. Trace-based just-in-time type specialization for dynamic languages. In *Proceedings of the 30th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '09)*, 465–478. <https://doi.org/10.1145/1542476.1542528>. Trace-once, guard-and-replay execution with silent fallback on guard failure.
7. <a id="ref-7"></a>J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, et al. 2024. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '24)*, 929–947. <https://doi.org/10.1145/3620665.3640366>. TorchDynamo's PEP 523 interception and guard-based specialization; this proposal takes the interception/guards and avoids unrolling loops.
