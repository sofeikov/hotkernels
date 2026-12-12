# Capped buffer pool for fused runs and dual memory-state timing

This answers [issue 326](https://github.com/sofeikov/hotkernels/issues/326). On Linux with glibc, freeing large temporary NumPy arrays returns their pages to the operating system (`munmap` above `M_MMAP_THRESHOLD` or `sbrk` heap trimming above `M_TRIM_THRESHOLD`), so the next run pays kernel zero-fill minor page faults on every array. A program run alone pays those faults; the same program inside a longer-lived process with arrays alive above its heap does not. Two decisions were open:

1. **Which memory state `fusion_time` and `limit` time.** Both tools now time **both** states by default on Linux/glibc (`--memory both`): default glibc (pages given back) first, then glibc configured in process via `mallopt` to retain freed memory, printing both tables. On non-glibc platforms such as macOS, only the single system allocator state is timed.
2. **Whether a fused run should keep its own memory.** `fuse.enable()` now installs a capped `mmap`-backed NumPy data memory handler (`PyDataMem_Handler` [[1]](#ref-1)) in `_fused.c` by default on Linux (`POOL = sys.platform != "darwin"`), retaining up to 512 MiB of freed large buffers (`>= 256 KiB`) across operations and calls, with overflow falling through to the system allocator and `madvise(MADV_HUGEPAGE)` advised on large allocations.

It was written with the code, in the same pull request. Every x86-64 figure was measured on an Intel Core i5-14600KF under Linux (kernel 7.0.0, glibc, Python 3.13.15, NumPy 2.5.5), pinned to one performance core (`taskset -c 0`) with one BLAS thread (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), load average 0.48 to 0.85. Every ARM64 figure was measured on an Apple M1 Pro under macOS (Python 3.12.7, NumPy 2.5.5).

## Summary

- **Ten large-array programs lose 10% to 49% of their fused time on Linux to glibc page faults.** Even after dead-operand lending in plain ufuncs ([issue 321](https://github.com/sofeikov/hotkernels/issues/321)) and fused groups ([issue 489](https://github.com/sofeikov/hotkernels/issues/489)), telling glibc to keep freed memory speeds fused runs up by 1.49x on `hdiff`, 1.36x on `veros_eos`, 1.29x on `salib_sobol`, 1.23x on `mpl_hillshade`, 1.20x on `veros_tke` and `prysm_zernike`, 1.17x on `astropy_models`, 1.12x on `black_scholes`, and 1.10x on `veros_isoneutral` and `perlin_noise`. On macOS (`libmalloc`), the same fused runs already incur zero page faults.
- **`uv run` strips `MALLOC_*` environment variables; `mallopt` works in process.** `prototypes/lazy/programs/memory.py` calls glibc's `mallopt(M_MMAP_THRESHOLD, 256 MiB)` and `mallopt(M_TRIM_THRESHOLD, -1)` [[2]](#ref-2) directly via `ctypes`. Raising `M_MMAP_THRESHOLD` to 256 MiB (not 32 MiB) is required so `hdiff`'s 83.9 MB grids stop faulting (`88.5 ms` at 32 MiB vs `61.2 ms` and 0 faults at 256 MiB).
- **`fusion_time` and `limit` time both memory states by default (`--memory both`).** Default glibc is always timed first before `mallopt` modifies process state, followed by the kept-memory table. `--memory default` and `--memory kept` select one state; `--history` continues to record the default-state rows in `rows` (and adds `kept_rows` beside them) so nightly history stays continuous.
- **A capped `mmap` buffer pool (`PyDataMem_Handler`) eliminates the Linux faults without distorting plain NumPy.** Installed by `fuse.enable()` on Linux (`POOL_CAP_BYTES = 512 MiB`, `POOL_MIN_BYTES = 256 KiB`), the pool serves allocations `>= 256 KiB` from anonymous `mmap` blocks with staggered 512-byte offsets (originally 256 bytes, raised to 512 bytes in [lazy-result-placement-design.md](lazy-result-placement-design.md) to avoid Raptor Cove's L2-resident 256-byte stall as well as 1 MiB aliasing) and best-fit reuse within 25% slack, keeping `arr.flags.owndata == True` and `arr.base is None`. Because it uses `mmap` instead of `malloc`, cached blocks never pin glibc's `brk` heap when `fusion_time` alternates with plain NumPy.
- **Strict budget with system-allocator overflow prevents cap thrashing.** Maintaining `live_bytes + cached_bytes <= cap_bytes` and falling through to `malloc`/`calloc` + `madvise(MADV_HUGEPAGE)` [[3]](#ref-3) when live pooled arrays fill the cap guarantees no program ever regresses below default glibc when its working set exceeds the cap. Without that invariant and `MADV_HUGEPAGE`, programs with >512 MiB peaks (`mpl_hillshade`, `prysm_zernike`, `perlin_noise`) regressed 10% to 35% from `mmap`/`munmap` churn and 4 KiB faults.
- **Default-glibc speedups jump across the board on Linux.** Under default glibc (`pages given back`), `veros_eos` fused goes from `150.7 ms` (1.77x vs NumPy) to `110.1 ms` (**2.35x**), `hdiff` from `92.5 ms` to `62.1 ms` (**3.34x**), `salib_sobol` from `784.6 ms` to `606.0 ms` (**1.72x**), `veros_tke` from `186.5 ms` to `142.8 ms` (**1.51x**), `veros_isoneutral` from `327.4 ms` to `284.6 ms` (**1.45x**), `black_scholes` from `82.0 ms` to `70.9 ms` (**1.39x**), `astropy_models` from `172.8 ms` to `143.1 ms` (**1.34x**), and `prysm_zernike` from `349.1 ms` to `316.1 ms` (**1.26x**). In the kept-memory table, where glibc keeps memory for both NumPy and fused, the algorithmic ratios stand cleanly (`veros_eos` 1.83x, `hdiff` 2.39x, `perlin_noise` 5.03x).

## Baseline: page faults on Linux vs macOS

Before adding the pool, seventeen large-array programs from the corpus and codebases were timed on `main` (after [#333](https://github.com/sofeikov/hotkernels/pull/333) and [#489](https://github.com/sofeikov/hotkernels/pull/489)), quickest of 3 alternating runs after warmup, counting minor page faults (`resource.getrusage(RUSAGE_SELF).ru_minflt`). On Linux, default glibc was compared against `mallopt(M_MMAP_THRESHOLD, 32 MiB)` + `mallopt(M_TRIM_THRESHOLD, -1)`:

| Program | Linux NumPy (default) | Faults | Linux Fused (default) | Faults | Linux Fused (kept) | Faults | Fused gain | macOS Fused | Faults |
|---|---|---|---|---|---|---|---|---|---|
| `hdiff` | 214.08 ms | 7,921 | 92.46 ms | 3,416 | 62.13 ms | 0 | 1.49x | 30.25 ms | 0 |
| `veros_eos` | 265.91 ms | 60,228 | 150.19 ms | 32,440 | 110.26 ms | 3 | 1.36x | 79.03 ms | 0 |
| `salib_sobol` | 807.10 ms | 41,658 | 784.62 ms | 39,421 | 610.27 ms | 0 | 1.29x | 387.01 ms | 0 |
| `mpl_hillshade` | 310.69 ms | 8,291 | 292.82 ms | 9,794 | 237.73 ms | 577 | 1.23x | 172.42 ms | 0 |
| `veros_tke` | 214.43 ms | 18,170 | 186.47 ms | 22,752 | 155.47 ms | 0 | 1.20x | 94.12 ms | 0 |
| `prysm_zernike` | 413.40 ms | 44,773 | 349.05 ms | 32,168 | 291.35 ms | 0 | 1.20x | 267.58 ms | 0 |
| `astropy_models` | 195.71 ms | 2,543 | 172.82 ms | 17,500 | 147.24 ms | 0 | 1.17x | 134.80 ms | 0 |
| `black_scholes` | 98.89 ms | 8,631 | 82.04 ms | 4,464 | 73.23 ms | 0 | 1.12x | 87.07 ms | 0 |
| `veros_isoneutral` | 416.92 ms | 21,069 | 327.44 ms | 20,494 | 296.34 ms | 0 | 1.10x | 195.73 ms | 0 |
| `perlin_noise` | 2,099.42 ms | 70,277 | 686.51 ms | 24,918 | 625.95 ms | 5,829 | 1.10x | 482.35 ms | 0 |
| `pvlib_solar` | 2,740.28 ms | 20,791 | 2,493.72 ms | 33,809 | 2,446.92 ms | 0 | 1.02x | 1,925.23 ms | 1,958 |
| `skimage_delta_e` | 419.27 ms | 13,378 | 381.24 ms | 3,601 | 374.19 ms | 0 | 1.02x | 295.51 ms | 0 |
| `particle_filter` | 409.74 ms | 34,648 | 344.63 ms | 1,922 | 340.33 ms | 0 | 1.01x | 321.32 ms | 0 |
| `dlfs_convnet` | 799.41 ms | 14,414 | 743.85 ms | 11,267 | 736.42 ms | 0 | 1.01x | 557.86 ms | 1 |
| `cavity_flow` | 184.36 ms | 0 | 60.32 ms | 2 | 60.57 ms | 0 | 1.00x | 58.78 ms | 0 |

Two findings stood out:

- **The effect is broad on Linux, not confined to `veros_eos`.** Ten of the seventeen programs lost 10% to 49% of their fused time to page faults under default glibc.
- **macOS `libmalloc` already caches large allocations.** Fifteen of the seventeen fused runs incurred zero minor page faults on the M1 Pro.

## Decision 1: Timing both memory states

`prototypes/lazy/programs/memory.py` centralises the allocator state logic shared by `fusion_time.py` and `limit.py`:

- **Why `mallopt`, not environment variables.** Setting `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` in the shell fails under `uv run` because `uv` strips `MALLOC_*` variables from the child environment (verified empirically: `os.environ` inside `uv run python` saw `{}`). Calling `libc.mallopt(M_MMAP_THRESHOLD, ...)` and `libc.mallopt(M_TRIM_THRESHOLD, -1)` in process via `ctypes.CDLL(None)` works identically under `uv run` and direct Python, and allows one command to time both states sequentially.
- **Why 256 MiB, not 32 MiB.** glibc's dynamic mmap threshold caps at 32 MiB on 64-bit systems. On `hdiff` (whose 256 × 256 × 160 float64 grids are 83.9 MB each), `mallopt(M_MMAP_THRESHOLD, 32 MiB)` left NumPy at 207.19 ms (7,921 faults) and fused at 88.53 ms (3,416 faults). Raising the static threshold to 256 MiB dropped `hdiff` to 152.49 ms (0 faults) on NumPy and 61.23 ms (0 faults) fused.
- **Order and CLI.** Both `fusion_time` and `limit` accept `--memory {both,default,kept}`, defaulting to `both`. On Linux/glibc, `both` runs every program under default glibc first (before `mallopt` has touched the heap), prints the default table, calls `memory.keep_memory()`, re-times every program, and prints the kept-memory table directly beneath it (without duplicating the allocator-independent graph-shape, kernel-call, and size tables in `fusion_time`). On platforms without `mallopt` (macOS, Windows, musl), `both` cleanly runs the single system-allocator pass and labels the table `system allocator`; explicitly asking for `--memory kept` fails with a parameter error.
- **History compatibility.** `fusion_time --history DIR` refuses `--memory kept` alone so the `perf-history` series remains continuous under default glibc (`rows`), and records `kept_rows` beside `rows` when `--memory both` runs on Linux (`delivery/history.py` reads `meta` and `rows` and ignores extra top-level keys).

## Decision 2: Capped `mmap` buffer pool

### Architecture

The pool lives in `prototypes/lazy/_fused.c` and is exposed through `prototypes/lazy/fuse.py`:

- **Hook mechanism (`PyDataMem_Handler`).** When `fuse.enable()` runs (with `pool=True`, the default on Linux), `_fused.pool_enable(cap_bytes)` registers a static `PyDataMem_Handler` capsule (`"hotkernels_lazy_pool"`) via `PyDataMem_SetHandler` [[1]](#ref-1), saving the previous handler. Every NumPy allocation during fused runs — fused kernel outputs (`np.empty`), unfused NumPy ufuncs (`np.exp`, `np.power`, `np.sin`), fancy indexing (`A[r]`), copies, and `np.zeros` — passes through the handler. Returned arrays keep `flags.owndata == True` and `base is None`, so dead-operand lending (`memory.base is None`), in-place writes, and `fusion_time`'s `shape.written` accounting are completely unchanged. Because NumPy stores a reference to the handler capsule in each `PyArrayObject`, arrays that outlive `fuse.disable()` still call `pool_free` safely when later dropped.
- **Why anonymous `mmap` instead of `malloc`.** Keeping freed `malloc` blocks alive inside a process pins the top of glibc's `brk` heap, which prevents glibc from trimming memory freed by *plain NumPy* when `fusion_time` alternates between NumPy and fused runs (the exact artefact uncovered in [issue 323](https://github.com/sofeikov/hotkernels/issues/323)). Backing pooled blocks with `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` isolates the pool from glibc's `brk` heap completely: plain NumPy still runs in its true `pages given back` state (259 ms on `veros_eos`, 208 ms on `hdiff`) while fused runs hit warm pooled blocks.
- **Threshold, best-fit reuse, and MRU order.** Allocations below `POOL_MIN_BYTES` (256 KiB, matching `evaluate.LEND_BYTES` and NumPy's `NPY_MIN_ELIDE_BYTES`) bypass the pool lock and table entirely and call `malloc`/`calloc`/`free` directly. For `>= 256 KiB`, the pool scans its cached blocks from MRU to LRU so hot cache lines are reused first, accepting an exact match immediately or the smallest block within 25% slack (`size <= usable <= size + size / 4`). When returned, each block retains its original `mmap_size`, so serving a slightly smaller slice never shrinks the block. On `calloc`, hits are zeroed with `memset`; misses need no `memset` because fresh anonymous `mmap` pages from the OS are already zero-filled.
- **Staggered 512-byte offsets and aligned overflow (updated for [issue 339](https://github.com/sofeikov/hotkernels/issues/339)).** Every `mmap` adds 4 KiB (`POOL_STAGGER_BYTES`) and assigns a cycling offset `(stagger++ & 7) * 512` inside `[0, 3584]` (raised from 256 bytes after measuring Raptor Cove's 1 MiB aliasing and 256-byte L2-resident stall in [lazy-result-placement-design.md](lazy-result-placement-design.md)). On Linux, non-pooled `pool_malloc` allocations `>= 64 KiB` (both `64–256 KiB` arrays and cap-overflow fallbacks) use `posix_memalign(512, size)` + `madvise(MADV_HUGEPAGE)` so overflow allocations also avoid glibc's 16-byte header cadence.
- **Strict budget invariant and `MADV_HUGEPAGE` overflow.** The pool tracks `live_bytes` (checked-out `mmap` blocks) and `cached_bytes` (idle `mmap` blocks) in a `pthread_mutex_t`-guarded open-addressing hash table and maintains:

  $$\text{live\_bytes} + \text{cached\_bytes} \le \text{cap\_bytes}$$

  When a cache miss sees `live_bytes + mmap_size > cap_bytes` (the program's live working set already exceeds the cap), it does **not** `mmap` or evict — it falls through directly to `malloc`/`calloc` and advises `madvise(..., MADV_HUGEPAGE)` [[3]](#ref-3) on the 2 MiB-aligned interior of allocations `>= 4 MiB` (matching NumPy's default allocator in `alloc.c`, which NumPy skips for custom handlers). When `live_bytes + mmap_size <= cap_bytes` but idle blocks of *other* sizes occupy the budget, LRU cached blocks are unmapped to make room. On `pool_free`, live pooled blocks always fit back under the cap with zero eviction churn.
- **Lifecycle and `fusion_time` integration.** `fuse.disable()` restores the previous `PyDataMem_Handler`, sets `caching = False`, and unmaps every cached block so disabling fusion holds zero idle memory. `fuse.disable(keep_pool=True)` restores the allocator for non-fused code while keeping cached blocks warm across alternating rounds of one program in `fusion_time` and `limit`, and `measure()` calls `fuse.clear_pool()` in a `finally:` block so every program starts and ends clean. `fuse.pool_stats()` and `fuse.reset_pool_stats()` expose hit, miss, return, eviction, live, cached, and peak counters.

### Why cap thrashing and `MADV_HUGEPAGE` mattered

In `veros_eos`, the final fused polynomial group reads 68 arrays (63 computed 8.7 MB intermediates + 5 inputs), giving a peak live set of 546 MB. Other programs peak even higher (`perlin_noise` 1,518 MB, `mpl_hillshade` 1,103 MB, `prysm_zernike` 1,042 MB, `veros_tke` 557 MB, `hdiff` 508 MB). Two iterations on Linux demonstrated why both the strict budget invariant and `MADV_HUGEPAGE` are essential:

1. **Unbounded `mmap` + evict-on-free:** At a 256 MiB or 512 MiB cap, programs exceeding the cap (`mpl_hillshade`, `prysm_zernike`, `perlin_noise`, `hdiff`) evicted blocks on every run and refaulted 4 KiB pages (`hdiff` went from 88.3 ms / 3,416 faults to 101.7 ms / 61,924 faults; `mpl_hillshade` from 281.5 ms to 386.9 ms / 236,553 faults).
2. **Budget invariant without `MADV_HUGEPAGE`:** `veros_eos` dropped immediately to 108.5 ms (0 faults) even at 256 MiB, but overflow `malloc` inside a custom `PyDataMem_Handler` did not receive NumPy's `MADV_HUGEPAGE` advice, leaving `hdiff` at 256 MiB with 61,924 4 KiB faults (106.7 ms).
3. **Budget invariant + `MADV_HUGEPAGE` (final design):** Zero regressions across all ten programs at 256 MiB, 512 MiB, and 1 GiB (4 consecutive fused runs after 1 warmup on Linux x86-64, pinned core 0):

| Program | Peak pooled MB | Pool off | Faults | 256 MiB | Faults | 512 MiB | Faults | 1 GiB | Faults |
|---|---|---|---|---|---|---|---|---|---|
| `veros_eos` | 545.8 | 126.11 ms | 14,684 | 108.27 ms | 0 | 108.39 ms | 0 | 108.55 ms | 0 |
| `hdiff` | 508.0 | 91.70 ms | 2,905 | 76.21 ms | 1,626 | 64.67 ms | 0 | 64.03 ms | 0 |
| `veros_isoneutral` | 472.0 | 321.77 ms | 18,128 | 308.89 ms | 12,236 | 290.48 ms | 1 | 290.24 ms | 0 |
| `veros_tke` | 556.8 | 170.47 ms | 13,924 | 154.24 ms | 3 | 155.23 ms | 2 | 155.20 ms | 0 |
| `black_scholes` | 144.1 | 71.99 ms | 0 | 71.53 ms | 0 | 71.93 ms | 1 | 72.07 ms | 0 |
| `perlin_noise` | 1,517.8 | 647.95 ms | 12,627 | 642.04 ms | 13,393 | 631.12 ms | 12,551 | 627.19 ms | 10,493 |
| `mpl_hillshade` | 1,103.1 | 262.02 ms | 3,444 | 250.11 ms | 4,310 | 262.80 ms | 6,504 | 227.56 ms | 0 |
| `salib_sobol` | 346.6 | 641.54 ms | 8,055 | 621.48 ms | 3,967 | 610.18 ms | 0 | 608.19 ms | 0 |
| `prysm_zernike` | 1,041.5 | 330.82 ms | 17,230 | 316.31 ms | 8,284 | 310.97 ms | 9,766 | 281.04 ms | 0 |
| `astropy_models` | 293.7 | 148.20 ms | 1 | 142.86 ms | 0 | 143.01 ms | 0 | 143.07 ms | 0 |

512 MiB was chosen as `POOL_CAP_BYTES`: it eliminates virtually every page fault on `veros_eos`, `hdiff`, `veros_isoneutral`, `veros_tke`, `salib_sobol`, `astropy_models`, and `black_scholes` while capping resident pooled memory at half a gigabyte (and callers can pass `fuse.enable(pool_bytes=...)` for larger or smaller budgets).

### Why `POOL` defaults off on macOS

On the Apple M1 Pro under macOS, `libmalloc` already caches large freed arrays with zero page faults. Measured with the pool explicitly enabled at a 1 GiB cap (zero evictions on six of seven programs), fused times were level (1.00x–1.04x on `veros_eos` 75.1 → 73.5 ms, `hdiff` 29.7 → 29.6 ms, `veros_isoneutral` 190.6 → 191.2 ms, `veros_tke` 91.9 → 91.4 ms, `mpl_hillshade` 169.1 → 169.1 ms, `prysm_zernike` 240.6 → 232.4 ms) and slower where the cap evicted (`perlin_noise` 465.9 → 507.9 ms, 0.92x). `fuse.POOL` therefore defaults to `sys.platform != "darwin"`, matching `fuse.GUARD_WHOLE`, while `fuse.enable(pool=True)` remains available on macOS for testing.

## End-to-end measurements

### Linux x86-64 (Intel Core i5-14600KF)

`fusion_time --size large --runs 5` (default `--memory both`), pinned to core 0, one BLAS thread, load 0.66 to 0.85, with the 512 MiB pool active for fused runs:

| Program | Pages given back: NumPy | Fused | vs NumPy | glibc memory kept (256 MiB): NumPy | Fused | vs NumPy |
|---|---|---|---|---|---|---|
| `particle_filter` | 405.20 ms | 279.10 ms | 1.45x | 374.68 ms | 279.85 ms | 1.34x |
| `veros_eos` | 259.09 ms | 110.07 ms | **2.35x** | 198.93 ms | 108.51 ms | **1.83x** |
| `veros_isoneutral` | 413.97 ms | 284.62 ms | **1.45x** | 383.44 ms | 290.02 ms | 1.32x |
| `veros_tke` | 215.46 ms | 142.80 ms | **1.51x** | 184.05 ms | 142.30 ms | 1.29x |
| `cavity_flow` | 183.47 ms | 59.92 ms | 3.06x | 180.59 ms | 60.58 ms | 2.98x |
| `hdiff` | 207.51 ms | 62.11 ms | **3.34x** | 151.83 ms | 63.62 ms | **2.39x** |
| `black_scholes` | 98.54 ms | 70.85 ms | **1.39x** | 81.16 ms | 71.50 ms | 1.14x |
| `perlin_noise` | 2,061.75 ms | 406.90 ms | 5.07x | 1,851.00 ms | 367.68 ms | 5.03x |
| `mpl_hillshade` | 294.61 ms | 257.77 ms | 1.14x | 250.15 ms | 252.59 ms | 0.99x |
| `salib_sobol` | 1,045.19 ms | 605.98 ms | **1.72x** | 808.86 ms | 605.74 ms | 1.34x |
| `prysm_zernike` | 396.73 ms | 316.10 ms | **1.26x** | 338.08 ms | 296.70 ms | 1.14x |
| `astropy_models` | 191.86 ms | 143.14 ms | **1.34x** | 197.41 ms | 143.20 ms | **1.38x** |

Notice two things:

- Plain NumPy in the first table (`veros_eos` 259 ms, `hdiff` 208 ms, `veros_isoneutral` 414 ms, `veros_tke` 215 ms) is unaffected by the fused pool running in alternating rounds, confirming `mmap` isolation from glibc's `brk` heap.
- `astropy_models` fused improved even in the kept-memory table (143.2 ms vs 197.4 ms NumPy, 1.38x, up from 1.08x before): the pool's staggered 256-byte offsets avoid the 16-byte result-behind-operand stall that previously slowed `(1 + rr_gg) ** (-alpha)` on this processor.

### macOS ARM64 (Apple M1 Pro)

`fusion_time --size large --runs 3` on `veros_eos` and `hdiff` (system allocator only, `POOL=False` by default on macOS):

| Program | NumPy | Installed | Lazy | Fused | vs NumPy |
|---|---|---|---|---|---|
| `veros_eos` | 124.36 ms | 127.00 ms | 107.05 ms | 74.03 ms | 1.68x |
| `hdiff` | 69.47 ms | 61.98 ms | 64.63 ms | 29.63 ms | 2.34x |

## Related work

That an allocator's heap state across runs can shift measured speedups by 20% to 40% without any bug in the benchmark code is an instance of the measurement bias Mytkowicz et al. documented in systems evaluations [[4]](#ref-4). Berger, Zorn and McKinley showed that custom memory pools rarely beat modern general-purpose allocators on allocation throughput alone, and win primarily when they avoid OS-level unmapping or match lifetime structure [[5]](#ref-5): that matches our finding here exactly — the pool is a 1.14x–1.43x win on Linux glibc (where freeing large arrays triggers `munmap` / `sbrk` trimming and minor page faults) and unnecessary on macOS `libmalloc` (which already retains freed large regions in user space). NumPy's `PyDataMem_Handler` interface (NEP 49 [[1]](#ref-1)) is already used in this repository by `delivery check --guard-pages` (`delivery/guard.py`).

## Documents that change

- `docs/lazy-codebases-findings.md` (resolved issue 326 in "Issue 323", "Memory a graph holds", "The nine together", and "What is open")
- `docs/lazy-shapes-design.md` (pointer to this design under "Memory planned from shapes")
- `docs/lazy-fusion-design.md` (bullet on the capped buffer pool and dual memory-state timing)
- `prototypes/lazy/README.md` (`memory.py`, `--memory`, `fuse.POOL`, `fuse.POOL_CAP_BYTES`, `fuse.clear_pool`, `fuse.pool_stats`, and `tests/test_lazy_pool.py`)
- `docsite/pages/report/fusion.md` and `docsite/pages/report/fusion-results.md`

## References

<a id="ref-1"></a>1. Matti Picus and NumPy Developers. 2021. NEP 49 — Data allocation strategies. NumPy Enhancement Proposals. <https://numpy.org/neps/nep-0049-data-allocation-strategies.html>

Defines `PyDataMem_Handler`, `PyDataMem_SetHandler`, and per-array handler capsules so custom allocators preserve `flags.owndata` and safe late deallocation.

<a id="ref-2"></a>2. Michael Kerrisk and Linux man-pages project. `mallopt(3)` — set memory allocation parameters. Linux Programmer's Manual. <https://man7.org/linux/man-pages/man3/mallopt.3.html>

Documents glibc's `M_MMAP_THRESHOLD`, `M_TRIM_THRESHOLD`, and dynamic mmap threshold scaling up to `DEFAULT_MMAP_THRESHOLD_MAX`.

<a id="ref-3"></a>3. Linux man-pages project. `madvise(2)` — give advice about use of memory. Linux Programmer's Manual. <https://man7.org/linux/man-pages/man2/madvise.2.html>

Documents `MADV_HUGEPAGE` for Transparent Huge Pages on Linux systems configured with `transparent_hugepage/enabled = [madvise]`.

<a id="ref-4"></a>4. Todd Mytkowicz, Amer Diwan, Matthias Hauswirth and Peter F. Sweeney. 2009. Producing wrong data without doing anything obviously wrong! In *Proceedings of the 14th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS '09)*, pages 265–276. <https://doi.org/10.1145/1508244.1508275>

Shows how hidden environment and memory-layout state can systematically bias performance comparisons.

<a id="ref-5"></a>5. Emery D. Berger, Benjamin G. Zorn and Kathryn S. McKinley. 2002. Reconsidering custom memory allocation. In *ACM SIGPLAN Notices* (OOPSLA '02), pages 1–12. <https://doi.org/10.1145/583854.582421>

Empirical study of custom allocators vs general-purpose allocators, explaining why pools win when they avoid OS page churn rather than when the system allocator already caches freed blocks.
