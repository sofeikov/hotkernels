# Loop-aware specialization and optimization in the lazy layer

**Status: proposal for review. Nothing described here is built.** This is the design for the umbrella issue [#540](https://github.com/sofeikov/hotkernels/issues/540), following [lazy-pep523-replay-design.md](lazy-pep523-replay-design.md), [lazy-replay-design.md](lazy-replay-design.md) and [lazy-fusion-design.md](lazy-fusion-design.md). It stays inside the prototype in [`prototypes/lazy/`](../prototypes/lazy/) and adds nothing to the shipped `hotkernels` package.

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
- Mutating loops and views generally abort tracing: replay requires pure functions, and views are read-only in the current increment. All four `loops.py` programs (from issue 298) write into arrays or views and still read no replay benefit; they sit at parity with eager `hotkernels.install()`.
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

For affine cases the first implementation uses simple Banerjee/GCD-style dependence tests [[7]](#ref-7) and explicit distance vectors. Polyhedral scheduling (Pluto-style affine transforms [[5]](#ref-5)) is the mature theory for the stencil subset, but is not required for the first classifier: it can be a later backend once the IR and tests exist. Indirect loops later may use speculative runtime conflict checks and rollback, the LRPD/TLS idea [[6]](#ref-6).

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

- **Polyhedral compilation** is the theory of affine static-control loop nests: polytope iteration domains, dependence distance vectors, legal tiling/skewing/fusion/vectorization, as in Pluto [[5]](#ref-5) and its descendants. It is directly useful for the affine stencil subset and for classifying dependences, but cannot ingest arbitrary Python control flow, opaque NumPy/library calls or dynamic shapes directly. Guarded specialization fixes shapes/bounds per tape, making a useful affine subset available; full polyhedral scheduling is an optional later backend, not a prerequisite.
- **Tracing JITs** (Gal et al. [[3]](#ref-3)) and **TorchDynamo** [[4]](#ref-4) motivate trace-once/guard-and-replay with speculative paths, but they generally rely on Python-level bytecode rewriting or unrolling loops; this design keeps the frame-entry tracer and adds a structured loop node so loops are not unrolled. No runtime machine-code generation is proposed initially; the C tape/loop interpreter plus fused kernels is the backend.
- **Why not annotations (JAX `scan`, Numba decorators, Cython):** they require changing user code. The runtime trace + guards gives the same loop IR without them; the price is conservative fallback whenever a loop is not uniform.
- **Alternatives rejected initially:** raising `MAX_TAPE_OPS`/unrolling (already shows the 0.7 s / 491k-op wall); a flat `OP_LOOP` without explicit carried state/transaction (cannot express reductions, recurrences or rollback); full bytecode CFG immediately (large semantics/portability risk before the affine subset proves its value).

## Risks and open questions for review

1. **Loop detection mechanism:** runtime monitoring/temporary trace hook during one tracing call versus instrumented `range`/iterator versus static `dis` bytecode spans. Which is reliable across CPython 3.12–3.14 without slowing normal calls?
2. **Transaction cost:** whole-array shadow copies can cost as much as the work saved for large arrays. Per-block commit/rollback with checkpoints or copy-on-write for written ranges needs measurement in #543.
3. **Loop-classification scope:** do we start with single-level scalar/row loops and simple 2D affine stencils, or include outer loops over bulk array operations in the same first IR? The plan builds the same node for both but phases 4/5 focus on the scalar/row loops, phase 6 on outer loops.
4. **Reduction bit-exactness:** NumPy reductions sometimes use pairwise/tree orders; a Python loop accumulates in its own left-to-right order. The IR must preserve the Python loop's order, not switch to a kernel's NumPy-reduction order.
5. **Convergence boundary:** whether large lazy arrays should become replay inputs (gather/hand-off) or whether the loop node lives in the lazy planner is the main choice left to #547.
6. **Speculation:** runtime independence checks and data-dependent branches are deliberately later; we should only add them if measured fallback/unknown cases matter on real code.

## References

1. <a id="ref-1"></a>B. Cannon and D. Viehland. 2016. PEP 523 – Adding a frame evaluation API to CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0523/>. Defines `_PyInterpreterState_SetEvalFrameFunc` and code-object extra storage used to intercept frame evaluation without modifying user code.
2. <a id="ref-2"></a>M. Shannon. 2021. PEP 669 – Low Impact Monitoring for CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0669/>. Defines `sys.monitoring` events also used here as a possible trace-time loop-boundary detector and whose live state replay must respect.
3. <a id="ref-3"></a>A. Gal, B. Eich, M. Shaver, D. Anderson, M. Mandelin, M. R. Haghighat, B. Kaplan, G. Hoare, D. Zbarsky, J. Orendorff, J. Ruderman, E. W. Smith, R. Reitmaier, M. Bebenita, M. Chang and M. Franz. 2009. Trace-based just-in-time type specialization for dynamic languages. In *Proceedings of the 34th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '09)*, 465–478. <https://doi.org/10.1145/1542476.1542528>. Trace-once, guard-and-replay execution with silent fallback on guard failure.
4. <a id="ref-4"></a>J. Ansel, E. Yang, H. He, Z. Gimelshein, A. Jain, M. Voznesensky, et al. 2024. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '24)*, 929–947. <https://doi.org/10.1145/3620665.3640366>. TorchDynamo's PEP 523 interception and guard-based specialization; this proposal takes the interception/guards and avoids unrolling loops.
5. <a id="ref-5"></a>U. Bondhugula, A. Hartono, J. Ramanujam and P. Sadayappan. 2008. A practical automatic polyhedral parallelizer and locality optimizer. In *Proceedings of the 29th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '08)*, 101–113. <https://doi.org/10.1145/1375581.1375595>. Pluto, the reference point for affine loop dependence analysis and tiling/skewing transformations of static control parts.
6. <a id="ref-6"></a>L. Rauchwerger and D. Padua. 1995. The LRPD test: speculative run-time parallelization of loops with privatization and reduction parallelization. In *Proceedings of the ACM SIGPLAN 1995 Conference on Programming Language Design and Implementation (PLDI '95)*, ACM SIGPLAN Notices 30(6), 218–232. <https://doi.org/10.1145/223428.207148>. Speculative runtime dependence/conflict checking with fallback for loops whose independence cannot be proven statically.
7. <a id="ref-7"></a>U. Banerjee. 1988. *Dependence Analysis for Supercomputing*. Kluwer Academic Publishers, Boston. <https://doi.org/10.1007/978-1-4684-6894-6>. Classical dependence tests for affine array subscripts used as the basis for the simple classifier.
