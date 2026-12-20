# Multi-core execution of fused groups at gather time

This document describes the gather-time multi-core execution design for `prototypes/lazy/`, how it preserves NumPy's bit-identical results and floating-point exception behavior, and the measured scaling on native ARM64 and x86-64 hardware.

## Why gather-time data parallelism

Above `AT_ONCE_BELOW = 32,768` elements, graph building and planning take only 1% to 5% of runtime (`docs/lazy-fusion-design.md`). Overlapping background execution with Python graph building therefore hits a 1% to 5% Amdahl ceiling, while introducing GIL contention, aliasing races on `np.asarray` references, and interference with refcount-based fusion.

Running fused groups in parallel after a `Plan` is fixed avoids speculation entirely. Every caller (`_fused.program`, `_fused.run_compiled`, and PEP 523 replay's `fused_exec_compiled_c`) funnels through `exec_program_raw()` in `prototypes/lazy/_fused.c`, so parallelizing inside `_fused.c` accelerates both normal lazy fusion and replayed loops.

For example, when `veros_eos` executes its 87-operand equation-of-state expression on a `(204, 204, 26)` grid (1,082,016 float64 elements), `exec_program_raw()` splits the 265 blocks of 4,096 elements across worker threads and drops that single call from 38.54 ms to 8.11 ms on an Apple M1 Pro.

## Worker thread pool design

`prototypes/lazy/_fused.c` contains a persistent POSIX thread pool (`g_pool`, up to `POOL_MAX_THREADS = 32` threads) guarded by `#if !defined(_WIN32)`.

- **Zero-overhead baseline:** When `configured_threads <= 1` (the default), every entry point takes the existing single-threaded code path without spawning threads or releasing the GIL.
- **Spin-then-park wakeup:** Workers spin for up to `POOL_SPIN_ITERS = 4000` pause/yield iterations on back-to-back calls before parking on a condition variable. Idle workers consume 0% CPU.
- **Race-free generation packing:** Each dispatch packs `(generation << 8) | active_threads` into a single `_Atomic uint64_t` (`gen_and_threads`) with `memory_order_seq_cst` Dekker ordering against `sleeping` and `main_waiting`. A worker that sees `tid < active_threads` always belongs to that exact generation.
- **GIL-free workers and lock ordering:** Callers release the GIL (`Py_BEGIN_ALLOW_THREADS`) before acquiring `dispatch_lock`. Lock order is always GIL-released -> `dispatch_lock` -> `work_lock`, preventing deadlocks under concurrent Python threads.
- **Thread-local scratch memory:** Each `worker_slot` is 64-byte aligned (`_Alignas(64)`) and owns plain `malloc`-backed, 64-byte-aligned scratch buffers and a `resolved_step` buffer. Workers never call Python C APIs or `PyMem_*`.
- **Main thread participates:** The calling thread executes chunk `tid == 0`; workers execute `tid == 1..n_threads-1`.
- **Fork safety and cleanup:** `pthread_atfork` reinitializes mutexes, condition variables, and worker state in a forked child so new workers spawn safely on demand. `Py_AtExit(pool_shutdown)` joins workers and frees scratch buffers at interpreter exit. Calling `fuse.disable()` resets `configured_threads` to `1` without tearing down idle workers.

Concrete example: when `fuse.enable(threads=4)` runs on a 2,000,000-element contiguous expression, the main thread releases the GIL, wakes workers 1–3 with a single atomic store, all four threads process 500,000 elements each in parallel, and the main thread OR-reduces their FP status bits at the barrier.

## Parallelized paths

All hot paths parallelize when `guarded_hw == 0` and `choose_threads(total, units) > 1`:

1. **Contiguous and multi-run `exec_program_raw`:**
   - When `outer == 0` (or `outer_count == 1`), multi-step and periodic-broadcast programs split along `block`-aligned boundaries (with read-only periodic tiles pre-filled once on the main thread). Single-step non-periodic programs split along `BLOCK = 8` boundaries so `block = run` does not prevent parallelizing 1-step kernels such as `black_scholes`.
   - When `outer > 0` and `outer_count >= 2`, outer slices split across threads using `seek_outer_pos()`.
2. **`program_runs`:** Splits outer runs across threads with per-worker `resolved_step` arrays and scratch buffers.
3. **`program_spanned`:** Splits outer slices when `outer_count >= T`; otherwise splits `axis = first` rows (`split_first = 1`) with periodic tiles pre-filled once per outer slice.
4. **`program_flat`:** Splits `block`-sized chunks across threads using `seek_row_walk()` to initialize each worker's gather/scatter walkers.
5. **`program_stored`:** Splits flattened `(outer, row)` pairs across threads and returns OR-reduced hardware FP flags.
6. **`fused_elementwise`:** Splits outer slices (`outer_count >= 2`) or `BLOCK`-aligned inner chunks (`outer == 0`).
7. **`fused_row_sums` and `fused_stacked_row_sums`:** Splits outer slices or rows (`fused_row_sums`) and `shape[0]` lines (`fused_stacked_row_sums`, preserving per-line NaN row redo on ARM64).

The `compiled_program` layout cache (`cp->cache`) is read and populated strictly before releasing the GIL, so workers never touch `cp->cache` or `cp->scratch`.

## Bit-exactness, FP flags, and rollback

- **Bit-identical outputs:** Every parallelized kernel is elementwise, a fixed-order per-row reduction along the last axis, or a full reduction (`fused_reduce`, `fused_reduce_program`, `async_exec_reduce`, `async_exec_reduce_program`) split at the top levels of NumPy's deterministic pairwise summation tree (`half = (len / 2) - (len / 2) % 8`) and folded left-to-right. Partitioning work across blocks, rows, outer slices, or top pairwise subtrees produces identical IEEE-754 bits to single-threaded execution and eager NumPy, including `-0.0` and NaN payloads.
- **Per-worker FP flags:** Each thread clears its hardware FP status register (`fpsr` on ARM64, `mxcsr` on x86-64) before its chunk and saves the resulting sticky bits into `slots[tid].hw_flags`. After the barrier, the main thread OR-reduces all workers' bits and returns the combined `FE_*` mask.
- **Guarded in-place writes and rollback:** Walks with `guarded_hw != 0` stay strictly single-threaded so block-by-block L1 commits and `_Group._replay_tail` keep exact rollback behavior. On Linux (`GUARD_WHOLE = True`), when `threads > 1`, a watched whole-array group (`self.result != Result.STORE`) meets `min_elements`, `_Group._may_overwrite` uses `Overwrite.THROUGH` and `_Group._lendable` returns `None`. The group writes in parallel into a fresh pooled buffer with `guarded_hw == 0`; if a watched flag fires, the buffer is discarded and NumPy replays cleanly.
- **Hard `errstate` actions:** `raise`, `call`, `print`, and `log` continue to write to temporary buffers and leave source inputs untouched.

## Opt-in control and BLAS safety

Multi-core execution is opt-in and defaults to `1` thread:

- `fuse.enable(threads=4)` sets 4 worker threads explicitly.
- `fuse.enable(threads=0)` or `HOTKERNELS_THREADS=auto` picks automatically up to `AUTO_MAX_THREADS = 4`, capped by `os.cpu_count()` and any positive integer set in `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, or `MKL_NUM_THREADS` to avoid oversubscribing beside BLAS or OpenMP.
- `HOTKERNELS_THREADS=<n>` configures the default thread count when `threads=None`.
- `fuse.set_threads(n)` and `fuse.get_threads()` read and update the active thread count at runtime.
- `prototypes.lazy.programs.fusion_time --threads <n>` forwards the thread count into benchmark runs.

## Data parallelism vs task parallelism

We evaluated running independent fused groups concurrently across a `Plan` wave against data-parallel execution inside `_fused.c`.

On Apple M1 Pro (micro-benchmark of 4 independent 3-input, 2-step fused groups):

| Workload shape | Sequential (`t=1`) | Data-parallel `t=4` (`min=32k`) | Data-parallel `t=4` (`min=128k`) | Python task pool (`t=4`) |
|---|---:|---:|---:|---:|
| `gray_scott` `(256, 256)` × 4 × 200 | 46.05 ms | 37.05 ms (1.24x) | 46.21 ms (1.00x) | 57.85 ms (0.80x) |
| `eos`-like `(204, 204, 26)` × 4 × 20 | 86.15 ms | 35.78 ms (2.41x) | 36.71 ms (2.35x) | 86.01 ms (1.00x) |
| Large 2M `(2,000,000,)` × 4 × 10 | 84.13 ms | 32.25 ms (2.61x) | 32.01 ms (2.63x) | 78.58 ms (1.07x) |

DAG profiling of the real workloads confirms why data parallelism captures nearly all available headroom:

- In `veros_eos`, one 87-operand group accounts for half of all `run_compiled` time and scales 4.75x with data parallelism (`38.54 ms -> 8.11 ms` on M1 Pro). Remaining non-fused time is mostly `log` (7.3 ms), `sqrt` (2.3 ms), and `power` (0.9 ms).
- In `veros_isoneutral`, 56.2 ms at `t=8` sits in 16 NumPy `tanh` calls and 16.4 ms in guarded `setitem` stores.
- In `black_scholes`, only 5.7 ms sits in `run_compiled`; 59.1 ms is `erf`, 11.4 ms is `log`, and 5.1 ms is `exp`.
- In `hdiff`, all four groups exceed 10.4M elements and saturate DRAM bandwidth with 2–4 threads.
- In `perlin_noise`, all 26 groups exceed 4M elements and scale 2.92x in compute time on M1 Pro.

Task parallelism across fused groups was therefore left out in favor of simpler, lower-overhead data parallelism inside `_fused.c`.

## Native benchmarks

All runs below are large-size corpus workloads, best of 5 runs, verified bit-identical to NumPy at `threads=4`, with `DEFAULT_PARALLEL_MIN_ELEMENTS = 131,072`.

### Apple M1 Pro (ARM64, 8P + 2E cores, Python 3.13)

No replay (`--no-replay`):

| Program | NumPy ms | `t=1` ms | `t=2` ms | `t=4` ms | `t=6` ms | `t=8` ms | `t=4 / t=1` | `t=8 / t=1` | Best vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `veros_eos` | 123.64 | 71.94 | 54.74 | 41.55 | 38.23 | 37.77 | 1.73x | 1.90x | 3.27x |
| `veros_isoneutral` | 223.82 | 188.44 | 168.95 | 151.24 | 147.10 | 145.06 | 1.25x | 1.30x | 1.54x |
| `cavity_flow` | 159.22 | 56.60 | 62.87 | 57.82 | 57.68 | 55.42 | 0.98x | 1.02x | 2.87x |
| `hdiff` | 73.94 | 29.92 | 23.94 | 22.37 | 22.56 | 22.34 | 1.34x | 1.34x | 3.31x |
| `black_scholes` | 89.00 | 86.67 | 85.09 | 83.43 | 83.12 | 82.72 | 1.04x | 1.05x | 1.08x |
| `gray_scott` | 105.99 | 70.83 | 71.18 | 70.86 | 70.78 | 71.01 | 1.00x | 1.00x | 1.50x |
| `wave` | 94.20 | 64.60 | 64.83 | 64.42 | 64.60 | 64.34 | 1.00x | 1.00x | 1.46x |
| `perlin_noise` | 1119.04 | 229.16 | 156.91 | 136.91 | 131.73 | 126.85 | 1.67x | 1.81x | 8.82x |

With PEP 523 replay (`--replay`):

| Program | NumPy ms | `t=1` ms | `t=2` ms | `t=4` ms | `t=6` ms | `t=8` ms | `t=4 / t=1` | `t=8 / t=1` | Best vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `veros_eos` | 124.36 | 73.02 | 55.68 | 43.92 | 40.27 | 38.12 | 1.66x | 1.92x | 3.26x |
| `veros_isoneutral` | 226.81 | 194.66 | 172.34 | 154.24 | 147.81 | 146.21 | 1.26x | 1.33x | 1.55x |
| `cavity_flow` | 159.69 | 39.33 | 40.89 | 34.64 | 32.20 | 30.93 | 1.14x | 1.27x | 5.16x |
| `hdiff` | 71.89 | 30.51 | 23.29 | 23.02 | 22.83 | 23.10 | 1.33x | 1.32x | 3.15x |
| `black_scholes` | 89.15 | 86.99 | 86.44 | 84.05 | 83.31 | 83.69 | 1.03x | 1.04x | 1.07x |
| `gray_scott` | 106.09 | 43.95 | 43.87 | 43.96 | 43.95 | 43.81 | 1.00x | 1.00x | 2.42x |
| `wave` | 93.96 | 24.18 | 24.22 | 24.19 | 24.19 | 24.15 | 1.00x | 1.00x | 3.89x |
| `perlin_noise` | 1125.41 | 228.72 | 159.22 | 139.15 | 127.25 | 121.83 | 1.64x | 1.88x | 9.24x |

`cavity_flow` scales under replay because `_replay_exec.c` uses full-tape rollback and passes `watched=0` to `fused_exec_compiled_c`, unlocking parallel execution for all 240 inner stencil calls. Under `--no-replay`, those 240 `Result.STORE` calls stay guarded and single-threaded.

### Intel Core i5-14600KF (x86-64 Linux, 6P + 8E cores, Python 3.14)

No replay (`--no-replay`):

| Program | NumPy ms | `t=1` ms | `t=2` ms | `t=4` ms | `t=6` ms | `t=8` ms | `t=4 / t=1` | `t=6 / t=1` | Best vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `veros_eos` | 266.46 | 97.23 | 74.92 | 59.89 | 55.17 | 59.57 | 1.62x | 1.76x | 4.83x |
| `veros_isoneutral` | 440.66 | 284.16 | 255.53 | 229.68 | 222.18 | 239.71 | 1.24x | 1.28x | 1.98x |
| `cavity_flow` | 209.69 | 58.85 | 46.95 | 46.56 | 42.49 | 53.10 | 1.26x | 1.38x | 4.94x |
| `hdiff` | 259.25 | 61.75 | 54.13 | 46.71 | 48.34 | 48.01 | 1.32x | 1.28x | 5.55x |
| `black_scholes` | 101.27 | 71.33 | 68.92 | 66.88 | 66.27 | 67.32 | 1.07x | 1.08x | 1.53x |
| `gray_scott` | 121.17 | 65.49 | 65.95 | 65.99 | 68.80 | 68.76 | 0.99x | 0.95x | 1.85x |
| `wave` | 96.79 | 58.50 | 59.33 | 59.64 | 59.34 | 59.45 | 0.98x | 0.98x | 1.65x |
| `perlin_noise` | 2448.66 | 426.45 | 353.38 | 305.41 | 284.12 | 313.05 | 1.40x | 1.50x | 8.62x |

With PEP 523 replay (`--replay`):

| Program | NumPy ms | `t=1` ms | `t=2` ms | `t=4` ms | `t=6` ms | `t=8` ms | `t=4 / t=1` | `t=6 / t=1` | Best vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `veros_eos` | 250.58 | 96.60 | 71.97 | 61.34 | 55.74 | 63.50 | 1.57x | 1.73x | 4.50x |
| `veros_isoneutral` | 444.81 | 289.55 | 250.58 | 229.22 | 222.34 | 251.28 | 1.26x | 1.30x | 2.00x |
| `cavity_flow` | 207.98 | 38.40 | 25.98 | 21.75 | 21.37 | 33.06 | 1.77x | 1.80x | 9.73x |
| `hdiff` | 260.80 | 61.69 | 54.30 | 46.53 | 45.22 | 50.25 | 1.33x | 1.36x | 5.77x |
| `black_scholes` | 97.69 | 70.99 | 68.85 | 66.65 | 68.10 | 67.57 | 1.07x | 1.04x | 1.47x |
| `gray_scott` | 118.93 | 21.16 | 21.14 | 21.16 | 21.15 | 21.16 | 1.00x | 1.00x | 5.62x |
| `wave` | 94.39 | 12.57 | 12.57 | 12.59 | 12.58 | 12.57 | 1.00x | 1.00x | 7.51x |
| `perlin_noise` | 2457.44 | 413.23 | 336.10 | 303.06 | 313.00 | 312.65 | 1.36x | 1.32x | 8.11x |

On the i5-14600KF, scaling peaks at 6 threads (matching its 6 performance cores) and drops at 8 threads when two workers spill onto efficiency cores or SMT siblings (`cavity_flow` replay goes from 21.37 ms at `t=6` to 33.06 ms at `t=8`).

### Threshold sweep (`min_elements`)

Measured under replay across `cavity_flow` (159,201 elements), `gray_scott` (65,536 elements), and `wave` (39,204 elements):

| Platform | Program | `t=1` ms | `min=32,768` (`t=2 / t=4`) | `min=65,536` (`t=2 / t=4`) | `min=131,072` (`t=2 / t=4`) | `min=262,144` (`t=2 / t=4`) |
|---|---|---:|---:|---:|---:|---:|
| M1 Pro | `cavity_flow` | 39.43 | 1.33x / 1.42x | 1.00x / 1.20x | 0.99x–1.34x / 1.21x | 1.00x / 0.99x |
| M1 Pro | `gray_scott` | 43.98 | 0.73x / 0.89x | 0.75x / 0.86x | 1.00x / 1.00x | 1.00x / 1.00x |
| M1 Pro | `wave` | 24.11 | 0.65x / 0.65x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x |
| i5-14600KF | `cavity_flow` | 41.71 | 1.59x / 1.91x | 1.59x / 1.91x | 1.59x / 1.89x | 1.08x / 1.08x |
| i5-14600KF | `gray_scott` | 21.04 | 1.25x / 1.33x | 0.70x / 0.91x | 0.99x / 0.99x | 1.00x / 1.00x |
| i5-14600KF | `wave` | 12.52 | 0.80x / 0.80x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x |

`DEFAULT_PARALLEL_MIN_ELEMENTS = 131,072` prevents regressions on `wave` and `gray_scott` across both architectures while keeping full gains on `cavity_flow` and all larger workloads. `AUTO_MAX_THREADS = 4` stays safely below both hybrid P-core limits (8 on M1 Pro, 6 on i5-14600KF) and avoids DRAM bandwidth saturation.

## Compute-only scaling

Total wall time includes non-fused work (`log`, `erf`, `tanh`, array creation). Inside `evaluate.CLOCK` (`--no-replay`, `min_elements=131,072`):

| Program | M1 Pro compute (`t=1 -> t=4 -> t=8`) | i5-14600KF compute (`t=1 -> t=4 -> t=8`) |
|---|---|---|
| `veros_eos` | 71.99 -> 42.48 -> 39.20 ms (1.84x) | 95.43 -> 58.90 -> 59.74 ms (1.60x) |
| `veros_isoneutral` | 170.05 -> 129.43 -> 122.21 ms (1.39x) | 251.83 -> 195.27 -> 208.77 ms (1.21x) |
| `hdiff` | 24.13 -> 15.74 -> 16.58 ms (1.46x) | 49.36 -> 34.94 -> 35.96 ms (1.37x) |
| `perlin_noise` | 159.91 -> 64.00 -> 54.69 ms (2.92x) | 248.07 -> 131.22 -> 145.79 ms (1.70x) |
| `black_scholes` | 84.63 -> 82.06 -> 81.46 ms (1.04x) | 67.23 -> 63.16 -> 63.74 ms (1.05x) |
