# Multi-core execution for compute-bound eager calls

This document describes opt-in multi-core execution for eager `hotkernels` calls in `hotkernels/src/hotkernels/_binding/`, the shared thread pool boundary with `hotkernels._fused`, and native scaling results on ARM64 and x86-64.

## Why share one persistent worker pool

`hotkernels._fused` already used a persistent, spin-then-park, fork-safe POSIX worker pool (`docs/lazy-multicore-design.md`). Eager kernels in `hotkernels._binding` ran on one thread, leaving multi-core headroom unused in compute-bound math ufuncs, 2D reductions, radix sorts, batched FFTs, binary searches, and linear interpolation.

Keeping two separate worker pools in one process wastes threads and increases wake latency when a program mixes eager and fused calls. Moving the pool into its own C extension (`hotkernels._pool`) lets both `_binding` and `_fused` share one set of idle-at-0%-CPU worker threads with no cross-extension link dependency.

For example, when a script calls `hotkernels.install(inexact=True, threads=4)` and runs `np.cos` followed by a fused expression, both calls reuse the same three worker threads.

## Shared `hotkernels._pool` boundary

`hotkernels/src/hotkernels/_pool/` builds the extension module `hotkernels._pool`. It exports a versioned C API table (`hk_pool_api`, ABI version `2`) as a `PyCapsule` named `hotkernels._pool._C_API`:

- `version`: ABI version (`HK_POOL_API_VERSION = 2`).
- `max_threads`: maximum participating threads including the calling thread (`HK_POOL_MAX_THREADS = 32`).
- `dispatch_nogil(n_threads, fn, ctx, out_hw)`: runs `fn(tid, actual_threads, ctx)` across up to `n_threads` threads while the caller does not hold the GIL. The calling thread runs `tid == 0` and workers run `1 <= tid < actual_threads`. If worker threads cannot be started, `actual_threads` is clamped to the threads available (`1 <= actual_threads <= n_threads`), so every callback must partition work using `actual_threads`. If `out_hw != NULL`, the pool OR-reduces hardware floating-point status flags from all participating threads into `*out_hw`.
- `set_error()`: records an error flag for the current dispatch. `dispatch_nogil` returns `-1` when any thread sets it.
- `try_dispatch_nogil(n_threads, fn, ctx, out_hw)`: the same as `dispatch_nogil`, but when another caller has the pool it returns `HK_POOL_BUSY` at once and runs nothing. The random draws use it and then do the work on the calling thread. Programs often draw in several Python threads at once, and those would otherwise take turns ([random-design.md](random-design.md#python-threads-that-draw-at-the-same-time)).

Both `hotkernels._binding` (`module.c`) and `hotkernels._fused` (`_fused.c`) import `hotkernels._pool` with `PyImport_ImportModule("hotkernels._pool")`, fetch `_C_API`, and validate `HK_POOL_API_VERSION`. If the capsule is unavailable, `_binding` falls back cleanly to one thread.

### Wakeup, locking, and fork safety

- **Spin-then-park wakeup:** Workers spin for up to `HK_POOL_SPIN_ITERS = 4000` pause/yield iterations on back-to-back calls before sleeping on a condition variable. Idle workers consume 0% CPU.
- **Race-free generation packing:** Each dispatch packs `(generation << 8) | active_threads` into a single `_Atomic uint64_t` (`gen_and_threads`).
- **Lock order:** Callers always release the GIL before calling `dispatch_nogil`, so lock order is strictly GIL-free -> `dispatch_lock` -> `work_lock`. Helpers that may run with or without the GIL (`hk_pool_dispatch_auto` in `binding.h`) check `PyThreadState_GetUnchecked() != NULL` (`_PyThreadState_UncheckedGet() != NULL` on Python < 3.13) and release the GIL only when the thread holds a Python thread state. They do not call `PyGILState_Check()`, which CPython permanently forces to return `1` once any sub-interpreter has been created in the process.
- **Fork and shutdown order:** `PyInit__pool` registers `pthread_atfork` and `Py_AtExit(hk_pool_shutdown)`. Because `_fused` imports `hotkernels._pool` before registering its own handlers, LIFO `prepare` and `Py_AtExit` ordering drains and joins `_fused`'s async thread before `_pool` locks or joins pool workers. In a forked child, both extensions reset their mutexes, condition variables, and worker counts so new workers spawn safely on demand.
- **Zero overhead at `threads=1`:** `_binding` stores `_Atomic int hk_threads` in BSS (default `1`). Every dispatch check starts with `if (__builtin_expect(cfg <= 1, 1)) return 1;`, which is one relaxed load and zero function calls.

## Opt-in API and BLAS safety

`hotkernels/src/hotkernels/_threads.py` holds the shared thread resolution logic for both `hotkernels.install(threads=...)` and `hotkernels.fuse.enable(threads=...)`:

| Interface | Behavior |
|---|---|
| `hotkernels.install(threads=N)` | Sets the active worker count (`1` default, `>= 1` explicit, `0` auto, `None` reads `HOTKERNELS_THREADS`). Changing only `threads` keeps hooks installed and `report()` counters intact |
| `with hotkernels.enabled(threads=N):` | Applies `threads` for the block and restores the prior installation (including thread count) on exit |
| `hotkernels.set_threads(N)` / `get_threads()` | Updates or reads the active worker count on `_binding` (and `_fused` when replay is owned by `install()`) |
| `HOTKERNELS_THREADS` | Default thread count when `threads=None`: positive integer, `0`, or `auto` |
| `python -m hotkernels --threads N` | Passes `threads` to `hotkernels.install()` (accepts positive integer, `0`, or `auto`) |
| `hotkernels.report().threads` | Active thread count. The formatted report header appends `, N threads` only when `threads > 1` |

`uninstall()` resets `_binding` to `1` thread (and restores `_fused`'s previous thread count if replay was owned by `install()`). Booleans and negative integers raise `ValueError`.

When `threads=0` or `HOTKERNELS_THREADS=auto`, `auto_threads()` picks `min(os.cpu_count() or 1, AUTO_MAX_THREADS)` with `AUTO_MAX_THREADS = 4`. It then caps that count by any positive integer set in `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, or `MKL_NUM_THREADS` to prevent oversubscription beside BLAS or OpenMP.

For example, on a 10-core machine with `OPENBLAS_NUM_THREADS=2`, `hotkernels.install(threads=0)` selects `2` threads.

## Parallelized eager families

Every parallelized path keeps the same IEEE-754 output bits, FP exception flags, and rollback behavior as `threads=1`:

| Family | File | Split strategy | Minimum elements | Minimum chunk |
|---|---|---|---|---|
| Math ufuncs (`float64`: `cos`, `sin`, `exp`, `cbrt`, `tanh`, `log`, `log1p`, `tan`, `arctan2`, `hypot`, `power`) | `hook_loop.c` | Elementwise contiguous or strided chunks | `16,384` | `4,096` |
| Math ufuncs (`float32`: `cos`, `sin`, `exp`, `log`, `tanh`, `arctan2`) | `hook_loop.c` | Elementwise contiguous or strided chunks | `32,768` | `8,192` |
| 2D `bottleneck` reductions (`nanmean`, `nanstd`, `nanmin`, `nanmax`) | `hook_bottleneck.c` | Independent rows (`axis=1`) or columns (`axis=0`) | `65,536` | `16,384` |
| Axis reductions (`sum`, `mean`, `var`, `std`) | `reduce_axis.c` | Independent outer slices (`inner == 1`) or columns (`inner > 1`, at least `64` `float64` or `128` `float32` columns per thread) | `65,536` | `16,384` |
| 1D whole-array reductions (`sum`, `mean`, `var`, `std`) | `reduce_axis.c` | Power-of-2 top subtrees (`P = 2/4/8`) matching `half = len/2 - (len/2)%8` | `262,144` | `16,384` |
| Radix `argsort`, `sort`, `lexsort`, `unique` (all 6 key types + datetime/timedelta) | `sort_stable.c` | Parallel range scan, per-thread LSD histograms, prefix sum, scatter, gather, and tie check (capped at `HK_PAR_SORT_MAX_THREADS = 16`) | `262,144` | `8,192` |
| Batched FFT (`fft`, `ifft`, `rfft`, `irfft`, `outer >= 2`) | `fft.c` | Outer slice split using each worker's `_Thread_local` scratch buffer | `32,768` | `8,192` |
| `searchsorted` / `digitize` (including `float32` needles on `float64`) | `hook_method.c` | Needle chunks with atomic signalling-NaN flag | `32,768` | `8,192` |
| `interp` | `hook_function.c` | Query chunks | `32,768` | `8,192` |
| `Generator.random` (`float64`, `float32`) and `Generator.uniform` on PCG64 | `hook_random.c` | Blocks of `8,192` words that threads claim, each started by a jump of the generator | `262,144` words: one per `float64`, one per two `float32` | `65,536` words |

### Key implementation details

- **FP exception flag preservation:** In `hook_loop.c`, NumPy checks the calling thread's `fpsr`/`mxcsr` after the inner loop returns. Before dispatching, the calling thread saves `pre_hw = hk_hw_flags_read()`. Each worker clears its own status register before its chunk and saves sticky bits at exit. After the barrier, the calling thread calls `hk_hw_flags_raise(pre_hw | all_hw)` to preserve both prior flags and any worker's flags.
- **Exact rollback parity:** In `reduce_axis.c`, if any worker hits a non-finite value or raises a reported FP flag, it sets a shared atomic `bad` flag and the call rolls back to NumPy exactly as at `threads=1`.
- **Parallel LSD radix sort:** `sort_stable.c` uses an 11-bit digit width (`HK_PAR_DIGIT_BITS = 11`, `2,048` buckets, 8 KiB stack-local histogram per thread) and hoists key-type dispatch outside per-element inner loops. All buffers live inside the caller's existing `3n`/`2n` memory allocation, plus one transient histogram array.
- **Fewer workers than requested:** When `pthread_create` fails (for example under `RLIMIT_NPROC` or a large `ulimit -s` with `ulimit -v`), `dispatch_nogil` runs the job with `actual_threads < n_threads` and passes `actual_threads` to the callback. Every callback partitions work by `actual_threads`: `red_1d_par_job` in `reduce_axis.c` loops `part = tid; part < parts; part += n_threads`, and `stable_argsort_parallel` in `sort_stable.c` records `actual_threads` from pass 0, clamps `nt` to it for all remaining passes, and falls back to the single-threaded assembly kernel if `actual_threads < 2`.
- **Zero-contention FFT scratch:** `fft.c` reuses its existing `_Thread_local` scratch arrays (`alloc_work_c128`, `alloc_work_c64`), giving every worker a disjoint 64-byte-aligned buffer with no per-call allocation.
- **Random draws keep one stream:** a thread that starts at word `k` of a draw jumps the PCG64 state `k` steps ahead, so the elements and the state afterwards are NumPy's for every thread count. The calling thread writes the state once, after the barrier. See [One draw on several cores](random-design.md#one-draw-on-several-cores), with its figures.
- **Intentional exclusions:** The Ziggurat draws (`Generator.standard_normal`, `normal`, `standard_exponential`, `exponential`) and `Generator.integers` on most ranges stay single-threaded because data-dependent rejections prevent stream-identical chunk splitting. Ranges of `integers` that reject nothing (a whole element type, a power of two, `bool`) could be split, and stay on one thread for the reason given in [random-design.md](random-design.md#considered-and-left-out-of-the-split). `np.argsort` default kind stays unhooked on x86-64 because NumPy's `x86-simd-sort` is already faster there.

## Native benchmarks

All timings below are the best of 5 runs in milliseconds (except small-array checks in microseconds). Every parallel result was verified byte-identical to `threads=1`.

### Apple M1 Pro (ARM64, 8P + 2E cores, Python 3.13.12, NumPy 2.5.5)

| Operation | NumPy ms | `t=1` ms | `t=2` ms | `t=4` ms | `t=6` ms | `t=8` ms | `t=4/t=1` | `t=8/t=1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `np.tanh(f64, 1M)` | 3.32 | 3.48 | 1.77 | 0.94 | 0.65 | 0.51 | 3.70x | 6.82x |
| `np.exp(f64, 1M)` | 2.45 | 1.12 | 0.61 | 0.34 | 0.24 | 0.20 | 3.28x | 5.48x |
| `np.log(f64, 1M)` | 4.96 | 2.00 | 1.04 | 0.56 | 0.40 | 0.31 | 3.57x | 6.45x |
| `np.cos(f64, 1M)` | 5.84 | 2.47 | 1.28 | 0.68 | 0.48 | 0.39 | 3.63x | 6.31x |
| `np.power(f64, 2.3, 1M)` | 7.82 | 6.36 | 3.23 | 1.70 | 1.16 | 0.90 | 3.74x | 7.06x |
| `np.arctan2(f64, 1M)` | 22.87 | 3.07 | 1.60 | 0.87 | 0.61 | 0.48 | 3.54x | 6.39x |
| `np.tanh(f32, 1M)` | 1.18 | 0.99 | 0.56 | 0.30 | 0.23 | 0.19 | 3.29x | 5.37x |
| `np.exp(f32, 1M)` | 1.71 | 0.35 | 0.23 | 0.13 | 0.11 | 0.10 | 2.65x | 3.35x |
| `np.argsort(f64, stable, 262k)` | 26.06 | 2.32 | 2.61 | 1.69 | 1.52 | 1.36 | 1.37x | 1.70x |
| `np.argsort(f64, stable, 1M)` | 122.42 | 9.33 | 6.57 | 4.06 | 3.31 | 2.90 | 2.29x | 3.22x |
| `np.argsort(f64, default, 1M)` | 89.81 | 10.05 | 6.68 | 4.11 | 3.21 | 2.66 | 2.45x | 3.77x |
| `np.sort(i64, stable, 1M)` | 53.97 | 14.07 | 11.11 | 6.57 | 4.98 | 4.17 | 2.14x | 3.37x |
| `np.unique(i64, wide, ret_idx, 1M)` | 116.07 | 7.59 | 6.18 | 4.96 | 4.67 | 4.39 | 1.53x | 1.73x |
| `bn.nanstd(f64, 1024x1024, ax=0)` | 3.54 | 0.65 | 0.36 | 0.21 | 0.18 | 0.14 | 3.08x | 4.67x |
| `bn.nanstd(f64, 1024x1024, ax=1)` | 3.51 | 0.42 | 0.26 | 0.15 | 0.12 | 0.11 | 2.81x | 3.69x |
| `bn.nanmean(f64, 1024x1024, ax=0)` | 2.01 | 0.34 | 0.22 | 0.14 | 0.12 | 0.10 | 2.39x | 3.43x |
| `np.std(f64, 1024x1024, ax=0)` | 0.91 | 0.29 | 0.24 | 0.15 | 0.11 | 0.10 | 1.96x | 2.82x |
| `np.std(f64, 1024x1024, ax=1)` | 0.87 | 0.34 | 0.23 | 0.13 | 0.11 | 0.10 | 2.59x | 3.30x |
| `np.mean(f64, 1024x1024, ax=0)` | 0.18 | 0.13 | 0.12 | 0.09 | 0.07 | 0.07 | 1.53x | 1.80x |
| `np.fft.fft(c64, 1024x1024, ax=-1)` | 4.00 | 1.63 | 0.88 | 0.55 | 0.46 | 0.35 | 2.98x | 4.66x |
| `np.fft.rfft(f32, 1024x1024, ax=-1)` | 1.91 | 1.17 | 0.63 | 0.35 | 0.25 | 0.21 | 3.35x | 5.56x |
| `np.fft.fft(c128, 32x256x128, ax=1)` | 3.22 | 2.48 | 1.27 | 0.72 | 0.63 | 0.46 | 3.45x | 5.37x |
| `np.searchsorted(f64, 4k, 1M)` | 71.39 | 3.37 | 1.76 | 0.94 | 0.67 | 0.51 | 3.60x | 6.62x |
| `np.interp(f64, 4k, 1M)` | 64.26 | 3.30 | 1.71 | 0.91 | 0.63 | 0.50 | 3.63x | 6.60x |

Moving `HK_PAR_MIN_SORT` from `32,768` to `262,144` keeps `np.argsort(f64, stable, 131k)` on the faster single-threaded assembly kernel (`1.15 ms` instead of `1.65 ms` at `t=2`).

### Intel Core i5-14600KF (x86-64 Linux, 6P + 8E cores, Python 3.14.10, NumPy 2.5.5)

| Operation | NumPy ms | `t=1` ms | `t=2` ms | `t=4` ms | `t=6` ms | `t=8` ms | `t=4/t=1` | `t=8/t=1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `np.tanh(f64, 1M)` | 5.68 | 1.80 | 1.03 | 0.57 | 1.46 | 1.03 | 3.12x | 1.74x |
| `np.exp(f64, 1M)` | 2.40 | 0.58 | 0.89 | 0.43 | 0.40 | 0.29 | 1.34x | 2.00x |
| `np.log(f64, 1M)` | 2.65 | 1.28 | 0.64 | 1.42 | 0.56 | 0.71 | 0.90x | 1.79x |
| `np.cos(f64, 1M)` | 7.78 | 1.71 | 0.86 | 0.43 | 0.74 | 0.75 | 3.97x | 2.28x |
| `np.power(f64, 2.3, 1M)` | 7.04 | 3.53 | 1.78 | 1.60 | 1.32 | 1.23 | 2.21x | 2.87x |
| `np.arctan2(f64, 1M)` | 10.71 | 1.81 | 1.12 | 0.92 | 1.14 | 0.83 | 1.96x | 2.18x |
| `np.tanh(f32, 1M)` | 1.38 | 0.60 | 0.31 | 0.15 | 0.10 | 0.39 | 3.97x | 1.54x |
| `np.exp(f32, 1M)` | 0.64 | 0.22 | 0.11 | 0.20 | 0.13 | 0.10 | 1.11x | 2.24x |
| `np.argsort(f64, stable, 262k)` | 15.58 | 4.92 | 3.26 | 2.16 | 1.69 | 1.38 | 2.28x | 3.57x |
| `np.argsort(f64, stable, 1M)` | 72.13 | 22.36 | 14.73 | 13.02 | 10.29 | 9.43 | 1.72x | 2.37x |
| `np.argsort(f64, default, 1M)` | 20.77 | 20.74 | 20.74 | 20.75 | 20.76 | 20.72 | 1.00x | 1.00x |
| `np.sort(i64, stable, 1M)` | 52.05 | 19.34 | 14.78 | 11.73 | 9.35 | 8.56 | 1.65x | 2.26x |
| `np.unique(i64, wide, ret_idx, 1M)` | 76.50 | 20.23 | 16.61 | 12.42 | 11.20 | 10.67 | 1.63x | 1.90x |
| `bn.nanstd(f64, 1024x1024, ax=0)` | 3.76 | 0.81 | 0.46 | 0.22 | 0.16 | 0.19 | 3.66x | 4.29x |
| `bn.nanstd(f64, 1024x1024, ax=1)` | 0.99 | 0.27 | 0.14 | 0.07 | 0.04 | 0.10 | 4.06x | 2.63x |
| `bn.nanmean(f64, 1024x1024, ax=0)` | 1.80 | 0.17 | 0.10 | 0.05 | 0.04 | 0.05 | 3.12x | 3.32x |
| `np.std(f64, 1024x1024, ax=0)` | 1.12 | 0.22 | 0.14 | 0.08 | 0.07 | 0.10 | 2.68x | 2.12x |
| `np.std(f64, 1024x1024, ax=1)` | 1.20 | 0.46 | 0.24 | 0.11 | 0.07 | 0.11 | 4.22x | 4.35x |
| `np.mean(f64, 1024x1024, ax=0)` | 0.14 | 0.10 | 0.06 | 0.03 | 0.03 | 0.04 | 2.87x | 2.26x |
| `np.fft.fft(c64, 1024x1024, ax=-1)` | 8.34 | 0.75 | 0.41 | 0.20 | 0.13 | 0.28 | 3.77x | 2.66x |
| `np.fft.rfft(f32, 1024x1024, ax=-1)` | 2.10 | 0.55 | 0.29 | 0.14 | 0.09 | 0.22 | 4.01x | 2.54x |
| `np.fft.fft(c128, 32x256x128, ax=1)` | 3.82 | 2.59 | 1.62 | 0.68 | 0.55 | 0.39 | 3.80x | 6.67x |
| `np.searchsorted(f64, 4k, 1M)` | 52.47 | 2.23 | 1.24 | 0.62 | 0.74 | 2.67 | 3.61x | 0.83x |
| `np.interp(f64, 4k, 1M)` | 53.32 | 3.32 | 1.70 | 0.86 | 0.57 | 1.29 | 3.86x | 2.57x |

On the 6P + 8E Intel Core i5-14600KF, `t=4` and `t=6` scale nearly linearly on the P-cores while `t=8` incurs E-core straggler latency on short sub-millisecond calls. This matches the `AUTO_MAX_THREADS = 4` default.

### Below-threshold overhead check

With `threads=4` enabled, calls below each family's minimum size stay on one thread with negligible overhead:

| Operation | Machine | NumPy µs | `t=1` µs | `t=4` µs | `t=4 / t=1` |
|---|---|---:|---:|---:|---:|
| `np.exp(f64, 1024)` | Apple M1 Pro | 2.68 | 1.30 | 1.30 | 0.999 |
| `np.std(f64, 64x64, ax=0)` | Apple M1 Pro | 9.87 | 1.03 | 1.03 | 1.002 |
| `np.searchsorted(64, 256)` | Apple M1 Pro | 1.89 | 0.78 | 0.78 | 1.000 |
| `np.argsort(f64, stable, 131k)` | Apple M1 Pro | 12,022.37 | 1,150.69 | 1,149.89 | 0.999 |
| `np.exp(f64, 1024)` | Intel Core i5-14600KF | 2.65 | 0.65 | 0.65 | 1.001 |
| `np.std(f64, 64x64, ax=0)` | Intel Core i5-14600KF | 8.40 | 0.75 | 0.75 | 1.002 |
| `np.searchsorted(64, 256)` | Intel Core i5-14600KF | 1.69 | 0.70 | 0.70 | 1.001 |
| `np.argsort(f64, stable, 131k)` | Intel Core i5-14600KF | 7,281.14 | 1,782.82 | 1,773.70 | 0.995 |

## Verification

- `uv run --group dev pytest tests/test_eager_parallel.py tests/test_lazy_parallel.py tests/test_lazy_async.py tests/test_hotkernels_fusion.py tests/test_hotkernels_replay.py tests/test_build_fused.py` covers bit-exact parity, FP exception flag OR-reduction and pre-existing flag preservation, rollback parity, capsule sharing between `_binding` and `_fused`, concurrent Python threads, `os.fork()` safety, PCG64 draws and their state at every thread count, `install(threads=...)` / `HOTKERNELS_THREADS` / BLAS caps, `Report.threads`, and `python -m hotkernels --threads`.
- `uv run delivery check --threads 4` and `uv run delivery numpy-tests --threads 4` verify full differential and NumPy test-suite parity under multi-core dispatch.
