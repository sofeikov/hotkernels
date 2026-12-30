# Opt-in async background dispatch of closed fused groups

This document describes the opt-in background execution path for `prototypes/lazy/`. When enabled, provably closed fused groups run on a dedicated GIL-free POSIX worker thread while the caller executes non-NumPy host work.

## Why opt-in and not default

On pure-NumPy workloads above `AT_ONCE_BELOW = 32,768` elements, graph building and planning take only 1% to 5% of runtime (`docs/lazy-fusion-design.md`). Overlapping compute with graph building alone cannot exceed that ceiling, while speculative execution of incomplete expressions fights refcount-based L1 fusion and wastes memory bandwidth.

Async dispatch targets a different shape of program: callers that run substantial non-NumPy host work between large closed fused expressions. Examples include pure-Python orchestration holding the GIL, checkpoint compression, serialization, and batch decoding.

For example, when a loop runs a 1,000,000-element fused loss reduction (`np.sum(...)`) followed by a pure-Python bookkeeping loop holding the GIL, the background worker computes the reduction while Python executes the loop. On an Apple M1 Pro, total time drops from 55.85 ms to 29.82 ms (**1.87x** over synchronous `threads=1`, **2.14x** over NumPy).

Async dispatch stays disabled by default (`DEFAULT_ASYNC_DISPATCH = False`). When disabled, `graph.on_deferred` is `None`. In `_core.c`, the check is one predicted-not-taken `NULL` branch on a dict-watched pointer.

## Closed-group eligibility rules

`fuse._on_deferred(node)` inspects each newly created pending node (after `cell.node` replacement for writes so refcounts on the old contents are exact). It never cuts mid-expression and only considers four provably closed boundaries:

1. **Non-fusable boundary:** A deferred call whose kind is not `VIEW` or `WRITE`, that is not a fusable elementwise op, and that is not a full float64 `sum`/`mean` (for example, `np.exp`, `np.tanh`, `np.log`, `np.sin`, or `np.sum(x, axis=0)`). Each unique pending float64 elementwise operand meeting `min_elements` is submitted as a `Result.ARRAY` candidate.
2. **Full scalar reduction:** A float64 `sum` or `mean` with one array operand, no kwargs, and at least `min_elements` elements. Submitted as a reduction kernel or `reduce_program` job. If the reduction itself cannot fuse, its operand is tried as `Result.ARRAY`.
3. **Completed `Result.STORE` write:** A deferred partial-slice or `_Assign` write (`bool(operation.steps)` or `type(perform) is array._Assign`) on a float64 array meeting `min_elements`. Whole-array writes (`x += a`, `x *= b`) are never dispatched early, so consecutive whole-array writes continue to fuse into one pass.
4. **Fusion depth cut:** When an elementwise operand reaches `MOST_DEPTH = 200`, that operand is submitted as a closed group before the chain grows past the planner's depth limit.

Every candidate is also filtered by these rules:

- **Zero speculation:** All array sources must already be computed, plain `ndarray`s, plain views of computed/in-flight arrays, or in-flight async jobs with a ready `result_array`. If any source is pending and not in-flight, the candidate is skipped.
- **Held-intermediate conservatism:** For a direct expression under `np.sum(expr)` or `u[sl] = expr`, the caller's temporary `LazyArray` holds extra stack references while `_on_deferred` runs. `_try_submit_async` relaxes `held` for that single direct child during background planning, and `_plan_nodes` re-checks real `held` and transitive `readers` at `gather()` time before absorbing any inner node. Deeper user-held intermediates (such as `expr = ...; out = np.exp(expr * 0.05)`) keep their `held` status and are not speculated on.
- **Recording mode bypass:** When `graph.observer is not None` (`record_graphs()`), `_on_deferred` returns immediately so graph snapshots stay faithful.
- **Queue cap:** At most `ASYNC_MAX_INFLIGHT = 64` live jobs may be in flight at once.

Concrete example: `u[1:-1, 1:-1] = 0.25 * (a[:-2, 1:-1] + b[2:, 1:-1] + c[1:-1, :-2] + d[1:-1, 2:])` triggers boundary 3 immediately when `setitem` finishes, while `a + b` followed by `c * d` stays unsubmitted until a boundary closes it.

## Worker thread and GIL-free architecture

`prototypes/lazy/_fused.c` hosts a single persistent POSIX worker (`g_async`) guarded by `#if !defined(_WIN32)`:

- **FIFO ordering and chaining:** Jobs execute in submission order. Each job holds capsule references to its upstream dependency jobs (`dep_capsules`). If an upstream job faults, declines, or hits OOM, the worker skips downstream dependents and sets `dep_faulted = 1`.
- **No Python API calls on the worker:** `dims`, `strides`, `program_step` arrays, and layout metadata are copied by value on the main thread. The worker uses its own 64-byte-aligned `malloc`-backed scratch buffer and never touches `PyMem_*`, `cp->cache`, `cp->scratch`, or any `PyObject`.
- **Main-thread-only refcount teardown and non-blocking reaping:** `kept_refs` (holding strong references to `operands`, `out`, `commit_view`, and `commit_base`) and `dep_capsules` are freed strictly on the main thread once `done == 1`. `_reap_done_async_jobs()` calls `async_reap_done(capsule)` non-blockingly on submit, before watermark audits, and in `async_sync()`, dropping `kept_refs`, `dep_capsules`, input guards, and committed `Result.STORE` temp `out` buffers immediately instead of pinning them until `gather()`. `async_job_destructor` cleans up any remaining references if a capsule is collected first.
- **Multi-core composition and core budget:** When `fuse.enable(threads=N, async_dispatch=True)` is active with `N > 1`, `async_exec_program`, `async_exec_reduce`, `async_exec_reduce_program`, and `async_copy_rows_maybe_parallel` call `pool_dispatch_nogil` without holding `g_async.lock`. The async worker participates as `tid == 0` alongside workers from `g_pool`, and `async_thread_budget()` caps `use_threads` to `max(1, min(configured_threads, cpu_count - 1))` to leave headroom for the main thread during host overlap.
- **Fork safety and cleanup:** `pool_atfork_prepare` drains and locks `g_async`, `g_pool`, and `pool_lock` (registered once via `pthread_once`); `pool_atfork_child` resets their state cleanly. `Py_AtExit(pool_shutdown)` joins the async worker and frees its scratch buffer before tearing down `g_pool`.
- **Zero-overhead hook in `_core.c`:** `graph.on_deferred` is cached via `PyDict_Watch` as `cached_on_deferred`. `CORE_VERSION` is `52`.

## Aliasing and safety contract

Plain `ndarray` operands entered through `np.asarray(a)` are held by reference (`docs/lazy-design.md`). To prevent data races without copying:

- **Input write guards on exposed arrays:** Before enqueueing a job, `_guard_inputs` clears `NPY_ARRAY_WRITEABLE` on each unique writable exposed `np.ndarray` operand (`node.exposed == True`) and its `.base` chain (excluding an exclusively owned `commit_base`) and increments its per-array guard count. Direct mutation (`a[:] = 0.0`) raises `ValueError: assignment destination is read-only` while the worker reads `a`. Already-read-only arrays are not touched and remain read-only.
- **Unexposed internal buffers and reader tracking:** Unexposed internal `LazyArray` buffers (`u = np.array(...)`, `node.exposed == False`) keep `NPY_ARRAY_WRITEABLE` intact so lazy slices (`u[0]`, `u[1:-1]`) never inherit a spurious read-only flag. All buffers read by in-flight jobs (both exposed and unexposed) are tracked in `_async_read_bases`, which blocks in-place reuse (`evaluate.reusable`, `_async_check_commit`) and drains active readers before any eager write or exposure (`gather()`).
- **Guard restoration:** `_release_guards` decrements guard counts and restores `NPY_ARRAY_WRITEABLE` (and releases `_async_read_bases`) when the last reader finishes—during non-blocking reaping (`async_reap_done`), on `gather()`, `fuse.async_sync()`, `fuse.disable()`, or weakref GC of an abandoned root node.
- **Lazy views and writes synchronize transparently:** While `async_dispatch=True`, `_core.c` defers views (`u[0]`, `u[1:-1]`, `u.T`) of temporarily write-guarded arrays instead of snapping a read-only `ndarray` view. Any eager write (`_write`, `_in_place_now`) or `VIEW` evaluation over a guarded array drains in-flight readers first, so `u[0] *= 0.5` and `u[1:-1] += 1.0` succeed cleanly on both unexposed (`np.array(...)`) and exposed (`np.asarray(a)`) lazy arrays, while genuinely read-only arrays still raise `ValueError`.
- **Raw NumPy views of exposed arrays:** Because `async_dispatch=True` clears `NPY_ARRAY_WRITEABLE` on an exposed plain `ndarray` `a` while a background job reads it, taking a raw NumPy slice directly on `a` (`head = a[:10]`) *before* `gather()` or `fuse.async_sync()` copies `writeable=False` onto `head` permanently (NumPy views are not tracked by Python's GC and do not inherit later flag restoration on `a`). Call `gather()` or `fuse.async_sync()` first if you need a writable raw NumPy view of `a`.
- **Thread safety:** Process-wide async state (`_async_inflight`, `_async_depth`, `_guarded_inputs`, `_async_read_bases`, `ASYNC_STATS`) is serialized under `_ASYNC_LOCK` (strictly ordered after `graph.LOCK`, never held across blocking `async_wait` / `async_drain`, and reset safely on `os.fork()`), and the `_on_deferred` re-entrancy flag is thread-local.
- **Safe `Result.STORE` commits:** When `(group.watched & group.can_raise) == 0` (for example under `np.errstate(all="ignore")`), `commit_base` is exclusively owned, `commit_view` is writable, and no operand shares `commit_base`, the worker writes directly into `commit_view` without allocating a temporary buffer or copying back. Otherwise `Result.STORE` computes into a fresh temporary `out`, checks `(raised & watched) == 0`, and copies into `commit_view` (parallelized via `pool_dispatch_nogil` when `use_threads > 1`). If `async_can_copy_rows` declines a `commit_view` layout, submission falls back to `has_commit = 0` (copy on `gather()`) instead of declining the job. Non-exclusive stores always leave the base untouched and copy on `gather()`.

## Deferred FP flags, warnings, exceptions, and cleanup

- **Hardware FP status capture:** The worker clears its thread-local sticky FP register (`fpsr` on ARM64, `mxcsr` on x86-64) before each job and reads it back afterward, saving `FE_*` flags in `job->raised`. When `pool_dispatch_nogil` runs, worker flags are OR-reduced.
- **Exact replay at `gather()`:** No warning fires and no exception raises during graph building. If `(raised & watched) != 0`, the worker sets `faulted = 1` and skips any `Result.STORE` commit. At `gather()`, `_AsyncGroup.run` discards the background buffer, calls `_leave_to_numpy(node.origin)` (only on the faulting job, never on `dep_faulted` dependents), and returns `False`. `evaluate._planned` then replays `members` and `node` through NumPy under `_Quiet`, preserving exact `errstate` actions (`warn`, `raise`, `ignore`, `call`), warning messages, thread execution of `call` callbacks, and user line attribution.
- **Exception-before-gather rollback:** `_async_inflight` holds no strong reference to any `Node` (only a `weakref.ref` with a cleanup callback). If Python raises before `gather()`, GC finalizes `_AsyncJob`, waits for the worker if still running, restores input write guards, drops temporary buffers, and increments `ASYNC_STATS.discarded_abandoned`.

## Python API

- `fuse.enable(async_dispatch=True, async_min_elements=32_768)` enables async dispatch (or set `HOTKERNELS_ASYNC=1` when `async_dispatch=None`).
- `fuse.set_async_dispatch(enabled, min_elements=None)` toggles it at runtime.
- `fuse.get_async_dispatch()` returns whether it is active.
- `fuse.async_sync()` drains the worker queue and restores guards for completed jobs.
- `fuse.async_stats()` and `fuse.reset_async_stats()` inspect and reset `AsyncStats` (`submitted`, `completed`, `waited_ns`, `discarded_fp`, `discarded_abandoned`, `declined_layout`, `dep_faulted`, `chained`).
- `fuse.disable()` drains the worker, restores all guards, clears state, and sets `graph.on_deferred = None`.

## Native benchmarks

Measured with `uv run python -m prototypes.lazy.programs.async_bench` (best of 5 rounds, every row verified bit-identical to eager NumPy).

### Apple M1 Pro (ARM64, Python 3.13)

| Workload | NumPy ms | `t=1` sync ms | `t=4` sync ms | `t=1` async ms | `t=4` async ms | `t=1` gain | `t=4` gain | Best vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stencil_ckpt (STORE+zlib 12k)` | 50.85 | 34.11 | 32.75 | 25.15 | 25.14 | 1.36x | 1.30x | 2.02x |
| `stencil_ckpt_sm (STORE+zlib 4k)` | 32.28 | 16.12 | 14.67 | 14.10 | 12.03 | 1.14x | 1.22x | 2.68x |
| `pipeline_decode (exp+json)` | 98.46 | 83.89 | 61.18 | 68.72 | 47.90 | 1.22x | 1.28x | 2.06x |
| `py_orchestration (sum+GIL loop)` | 63.70 | 55.85 | 54.57 | 29.82 | 31.07 | 1.87x | 1.76x | 2.14x |

Zero-overhead check (`async_dispatch=False`): `veros_eos` 75.04 ms (`submitted=0`), `cavity_flow` 56.55 ms (`submitted=0`).

### Intel Core i5-14600KF (x86-64 Linux, Python 3.14)

| Workload | NumPy ms | `t=1` sync ms | `t=4` sync ms | `t=1` async ms | `t=4` async ms | `t=1` gain | `t=4` gain | Best vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stencil_ckpt (STORE+zlib 12k)` | 89.36 | 39.10 | 27.07 | 27.53 | 23.48 | 1.42x | 1.15x | 3.81x |
| `stencil_ckpt_sm (STORE+zlib 4k)` | 59.86 | 20.32 | 12.32 | 23.62 | 15.83 | 0.86x | 0.78x | 4.86x (sync) |
| `pipeline_decode (exp+json)` | 149.49 | 76.64 | 53.52 | 68.13 | 42.25 | 1.12x | 1.27x | 3.54x |
| `py_orchestration (sum+GIL loop)` | 112.96 | 32.27 | 32.44 | 19.03 | 18.80 | 1.70x | 1.73x | 6.01x |

Zero-overhead check (`async_dispatch=False`): `veros_eos` 96.16 ms (`submitted=0`), `cavity_flow` 61.45 ms (`submitted=0`).

### Crossover note for `Result.STORE`

On `stencil_ckpt_sm` on x86-64, host work (`zlib.compress` of 4,000 floats) takes only 5.3 ms across 12 steps while the stencil compute takes 14.3 ms. Under default `errstate`, `Result.STORE` writes into a fresh 8 MiB temporary and copies back into `commit_base` to guarantee rollback safety on FP faults. That extra 16 MiB DRAM pass per step exceeds the 5.3 ms overlap window, making async slower (`0.86x` at `t=1`, `0.78x` at `t=4`). When host work grows to 12,000 floats (~18 ms), async wins on both architectures (**1.36x / 1.30x** on M1 Pro, **1.42x / 1.15x** on i5-14600KF).
