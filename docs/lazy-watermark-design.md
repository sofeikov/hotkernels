# Memory-watermarked armed flushing of closed subgraphs

This document describes memory-watermarked flushing for `prototypes/lazy/` ([issue 588](https://github.com/sofeikov/hotkernels/issues/588)). It defines the byte accounting, the two-tier armed flush rule, the invariants that preserve NumPy semantics, and native measurements on ARM64 macOS and x86-64 Linux.

## Problem

Above `AT_ONCE_BELOW = 32_768` elements, `_core.c` records a node in 0.25–0.70 µs (`build_time`). Graph building and planning take a small share of runtime on large workloads, so speculative execution during graph building wastes DRAM bandwidth and interferes with refcount-based L1 fusion.

The real cost during graph building is unbounded live memory. Before this change, pending graphs grew until `gather()`, an eager cut, or `PENDING_LIMIT = 100_000` nodes. Long deferred loops and multi-branch programs pinned large intermediate working sets at once. That raised peak memory, triggered minor page faults, and evicted cached blocks from the 512 MiB Linux buffer pool (`fuse.POOL_CAP_BYTES` in `prototypes/lazy/_fused.c`).

For example, `perlin_noise` at 2048 × 2048 with 5 octaves held 1,109.5 MB at its peak when deferred into one graph, versus ~541 MB eagerly. Under Linux glibc with the 512 MiB pool, that single un-flushed graph caused 79 pool evictions and 20,603 minor page faults.

## Design

### Two-level byte accounting

Tracking exact deduplicated live bytes on every node creation would require walking the graph per operation. The layer instead keeps two cheap levels in `prototypes/lazy/graph.py` and `prototypes/lazy/_core.c`:

1. **O(1) approximate upper-bound counters** (plain integers only, zero object references):
   - `pending_leaf_ref_bytes` (`_approx_leaf_bytes` in Python) adds the backing allocation size (`base.nbytes`) of each `ndarray` operand at or above `WATERMARK_MIN_BYTES` (256 KiB, matching `evaluate.LEND_BYTES` and `_fused.c`'s `POOL_MIN_BYTES`).
   - `pending_boundary_bytes` (`_approx_boundary_bytes` in Python) adds the estimated output size of each pending write or non-fusable operation at or above `WATERMARK_MIN_BYTES`. Views and `rules.STACK` (`np.dstack`) are excluded because they do not allocate a materialized boundary buffer when fused.
   - `watermark_cooldown_bytes` (`_audit_cooldown_bytes` in Python) prevents repeated audits when an audit decides not to flush.

   For example, when `perlin_noise` builds four `dstack` calls feeding `_StackedRowSum`, those `dstack` nodes add 0 bytes to `pending_boundary_bytes` because fusion reads their two source arrays directly without allocating the stacked array.

2. **Exact deduplicated audit** (`graph.pending_memory_audit()`):
   - Runs only when the approximate sum crosses the active threshold and cooldown.
   - Walks live pending nodes in `list(_pending)` and deduplicates backing allocations by `id(base)`.
   - Deduplicates chained in-place writes (counting only the latest write in an unexposed single-reader chain) and skips already-committed reaped async `Result.STORE` nodes so repeated updates to one array do not inflate `boundary_bytes`.
   - Reaps finished async jobs first and accounts for remaining async references and eager `Result.ARRAY` outputs via `graph.async_audit_hook`.
   - Returns `(pinned_bytes, unheld_bytes, boundary_bytes)`.
   - Separates **unheld** pinned leaves (held solely by the pending graph) from **user-held** input arrays using a calibrated reference-count baseline (`_DICT_ALONE`), counting both `Node.value` views and raw `ndarray` views via `id(view)`.
   - Releases all temporary references before returning so nothing stays alive past the audit.

   For example, in `A * 2.0 + B * 3.0` where `A` and `B` stay bound in local variables, `pending_memory_audit()` reports `unheld_bytes == 0`, so the layer does not flush mid-expression even if `A` and `B` exceed the watermark.

### Two-tier armed flush policy

Let `wm = graph.MEMORY_WATERMARK` (default `256 * 1024 * 1024`, half of `fuse.POOL_CAP_BYTES = 512 MiB`; `0` disables flushing), `hard = WATERMARK_HARD_MULTIPLIER * wm` (default `512 MiB`), and `reclaimable = unheld_bytes + boundary_bytes`:

- **Tier 1 (`is_write=True`, after a deferred write updates `cell.node`):** arm a flush when `reclaimable >= wm`.
- **Tier 2 (`is_boundary=True, is_write=False`, non-fusable boundary such as `exp` or `matmul`):** arm a flush when `reclaimable >= hard`.
- **Tier 3 (elementwise or view node):** arm a flush when `unheld_bytes >= hard`, or when `len(_pending) >= WATERMARK_DEPTH_CUT` (200, matching `fuse.MOST_DEPTH`) and `reclaimable >= hard`.

When an audit decides not to flush, it syncs the C and Python counters to `(unheld_bytes, boundary_bytes)` and sets the next cooldown to `reclaimable + max(wm // 2, WATERMARK_MIN_BYTES)`.

#### Why non-fusable-only flushing fails on `perlin_noise`

In `perlin_noise`, each octave creates 67.1 MB of `grid`, 69–105 MB of `gradients`, four `n00..n11` row-sum outputs (`4 × 33.6 MB = 134.2 MB`), and an interpolant output (67.1 MB). Flushing only the non-fusable boundaries without flushing the completed `noise += ...` write materializes 201 MB of intermediates per octave while keeping the 136–172 MB inputs alive. That raised peak memory from 1,109.5 MB to 4,060.2 MB and slowed the run by 2.6x (`248.8 ms -> 649.5 ms` on Apple M1 Pro) in early measurements. Flushing at the completed write boundary after each octave drops peak memory to 406.9 MB and runs faster than un-flushed execution on both architectures.

#### Why the flush is armed rather than synchronous inside the write

While Python executes `acc += rhs`, `a[sl] = rhs`, or `np.add(x, y, out=a)`, CPython's evaluation stack still holds a reference to `rhs`, and `_core.c`'s write helpers still hold local references to operands. If `compute_pending()` ran inside `__iadd__`, `fuse.held_among()` would see that spare reference on `rhs` and refuse to fuse `rhs` directly into the write, adding an extra DRAM pass.

Instead, `maybe_flush_watermark()` sets `graph._flush_armed = True` (mirrored to `_core.c`'s `watermark_flush_armed`). The next lazy entry — `standin_getattr` / `LazyNumPy.__getattr__`, `_try_defer`, `_defer_write`, `_deferred_index`, `_plain_item`, or `_at_once` — calls `graph.run_armed_flush()` after the triggering statement has returned. For example, in `perlin_noise`, octave `k`'s `noise += ...` arms the flush, and octave `k + 1`'s first `np.mgrid` lookup runs `compute_pending()` before allocating the next octave's `grid` and `gradients`.

If `gather()` runs immediately after the statement that armed the flush, `release_pending()` calls `reset_pending_bytes()` and clears `_flush_armed` with no extra work.

### Semantics and invariants

- **Exact warning and exception order:** `run_armed_flush()` calls `evaluate.compute_pending(Trigger(graph.LIMIT, "the memory watermark"))`, which evaluates pending nodes in ascending `node.number` order under each node's recorded `np.errstate` and `Origin` line. Warnings and exceptions match eager NumPy in order and source location.
- **`strict=True`:** Watermark flushes compute nodes into `Node.value` just like `PENDING_LIMIT` flushes. They never expose values or bypass `NotGathered`; implicit reads (`float(x)`, `bool(x)`, `np.asarray(x)`) still raise `NotGathered`.
- **`record_graphs()`:** Every watermark flush is emitted through the normal observer path with `trigger == graph.LIMIT` and `call == "the memory watermark"`.
- **Zero reference retention:** Byte counters hold only integers. After `run_armed_flush()` settles nodes and `release_pending()` clears an empty pending set, both Python and C counters reset to `0`.
- **Pool and placement coordination:** Default `MEMORY_WATERMARK = 256 MiB` is half of `fuse.POOL_CAP_BYTES = 512 MiB`, leaving headroom for transient fused outputs and overflow allocations without evicting cached pool blocks. Non-pooled Linux allocations continue to use `evaluate.PLACE` (512-byte alignment) unchanged.
- **Configuration:** Callers can set `graph.MEMORY_WATERMARK` directly or pass `fuse.enable(memory_watermark=...)` (0 disables flushing; `fuse.disable()` restores the previous value). `graph.watermark_stats()` and `graph.reset_watermark_stats()` inspect and reset flush and audit counters.

## Native measurements

Every figure compares `MEMORY_WATERMARK = 0` (`off`) against the default `256 MiB` (`256M`) under `fuse.enable()`, verified bit-identical to eager NumPy. Timing runs execute without `tracemalloc` (best of 5 runs; best of 3 for `pvlib_solar` and `stress_*`). Peak memory (`peak_MB`) comes from a separate `tracemalloc` pass.

### x86-64 Linux (Intel Core i5-14600KF)

Python 3.14.10, NumPy 2.5.5, pinned to one performance core (`taskset -c 0`), one BLAS thread (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), 512 MiB buffer pool enabled (`fuse.POOL = True`).

Default glibc (pages given back):

| Program | `off` ms | `256M` ms | Speedup | Peak `off` MB | Peak `256M` MB | Flushes | Audits | Evictions (`off -> 256M`) | Faults (`off -> 256M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perlin_noise` | 432.41 | 361.98 | **1.19x** | 1,109.5 | **406.9** | 4 | 15 | 79 -> 4 | 20,603 -> 0 |
| `pvlib_solar` | 2,362.07 | 2,252.29 | **1.05x** | 564.8 | **302.9** | 18 | 51 | 0 -> 0 | 0 -> 0 |
| `veros_tke` | 142.72 | 141.78 | 1.01x | 464.9 | 464.9 | 1 | 4 | 6 -> 7 | 1 -> 0 |
| `astropy_models` | 144.50 | 148.81 | 0.97x | 293.7 | **243.4** | 1 | 2 | 0 -> 0 | 0 -> 0 |
| `veros_isoneutral` | 290.31 | 290.25 | 1.00x | 469.9 | 469.9 | 0 | 2 | 6 -> 0 | 0 -> 0 |
| `veros_eos` | 96.26 | 96.28 | 1.00x | 476.3 | 476.3 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `hdiff` | 66.59 | 66.46 | 1.00x | 508.0 | 508.0 | 0 | 2 | 4 -> 3 | 632 -> 632 |
| `cavity_flow` | 59.22 | 59.38 | 1.00x | 10.4 | 10.4 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `black_scholes` | 71.18 | 72.55 | 0.98x | 144.0 | 144.0 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `gray_scott` | 66.11 | 66.35 | 1.00x | 3.3 | 3.3 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `wave` | 57.41 | 58.01 | 0.99x | 2.3 | 2.3 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `stress_write_20x32M` | 85.93 | 89.73 | 0.96x | 704.7 | **201.3** | 4 | 5 | 0 -> 0 | 528 -> 0 |
| `stress_func_20x32M` | 85.35 | 88.17 | 0.97x | 704.7 | 671.1 | 1 | 2 | 0 -> 0 | 528 -> 0 |

Kept memory (`mallopt` 256 MiB threshold) + 512 MiB buffer pool:

| Program | `off` ms | `256M` ms | Speedup | Peak `off` MB | Peak `256M` MB | Flushes | Audits | Evictions (`off -> 256M`) | Faults (`off -> 256M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perlin_noise` | 384.02 | 362.59 | **1.06x** | 1,109.5 | **406.9** | 4 | 15 | 81 -> 4 | 7,250 -> 0 |
| `pvlib_solar` | 2,350.69 | 2,247.30 | **1.05x** | 564.8 | **302.9** | 18 | 51 | 0 -> 0 | 0 -> 0 |
| `veros_tke` | 143.78 | 141.84 | 1.01x | 464.9 | 464.9 | 1 | 4 | 6 -> 7 | 0 -> 0 |
| `astropy_models` | 144.56 | 145.82 | 0.99x | 293.7 | **243.4** | 1 | 2 | 0 -> 0 | 0 -> 0 |
| `veros_isoneutral` | 289.94 | 290.53 | 1.00x | 469.9 | 469.9 | 0 | 2 | 6 -> 0 | 0 -> 0 |
| `veros_eos` | 96.95 | 96.80 | 1.00x | 476.3 | 476.3 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `hdiff` | 62.70 | 62.58 | 1.00x | 508.0 | 508.0 | 0 | 2 | 4 -> 3 | 0 -> 0 |
| `cavity_flow` | 59.38 | 59.65 | 1.00x | 10.4 | 10.4 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `black_scholes` | 71.91 | 71.37 | 1.01x | 144.0 | 144.0 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `gray_scott` | 65.93 | 66.33 | 0.99x | 3.3 | 3.3 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `wave` | 57.31 | 58.30 | 0.98x | 2.3 | 2.3 | 0 | 0 | 0 -> 0 | 0 -> 0 |
| `stress_write_20x32M` | 84.18 | 91.18 | 0.92x | 704.7 | **201.3** | 4 | 5 | 0 -> 0 | 0 -> 0 |
| `stress_func_20x32M` | 84.23 | 87.85 | 0.96x | 704.7 | 671.1 | 1 | 2 | 0 -> 0 | 0 -> 0 |

### ARM64 macOS (Apple M1 Pro)

Python 3.13.12, NumPy 2.5.5, system allocator (`fuse.POOL = False`).

| Program | `off` ms | `256M` ms | Speedup | Peak `off` MB | Peak `256M` MB | Flushes | Audits | Faults (`off -> 256M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `perlin_noise` | 225.42 | 218.68 | **1.03x** | 1,109.5 | **406.9** | 4 | 15 | 0 -> 0 |
| `pvlib_solar` | 1,911.43 | 1,826.81 | **1.05x** | 573.2 | **311.3** | 18 | 51 | 2,234 -> 0 |
| `astropy_models` | 130.34 | 130.31 | 1.00x | 293.7 | **251.7** | 1 | 2 | 0 -> 0 |
| `veros_tke` | 90.82 | 90.91 | 1.00x | 464.9 | 464.9 | 1 | 4 | 0 -> 0 |
| `veros_isoneutral` | 200.69 | 200.39 | 1.00x | 469.9 | 469.9 | 0 | 2 | 0 -> 0 |
| `veros_eos` | 72.94 | 72.97 | 1.00x | 484.9 | 484.9 | 0 | 0 | 0 -> 0 |
| `hdiff` | 30.36 | 30.24 | 1.00x | 508.0 | 508.0 | 0 | 2 | 0 -> 0 |
| `cavity_flow` | 56.13 | 56.20 | 1.00x | 10.4 | 10.4 | 0 | 0 | 0 -> 0 |
| `black_scholes` | 87.09 | 87.77 | 0.99x | 160.0 | 160.0 | 0 | 0 | 0 -> 0 |
| `gray_scott` | 71.80 | 71.66 | 1.00x | 3.3 | 3.3 | 0 | 0 | 0 -> 0 |
| `wave` | 64.44 | 64.57 | 1.00x | 2.3 | 2.3 | 0 | 0 | 0 -> 0 |
| `stress_write_20x32M` | 47.74 | 41.34 | **1.15x** | 738.2 | **234.9** | 4 | 5 | 0 -> 0 |
| `stress_func_20x32M` | 47.41 | 47.76 | 0.99x | 738.2 | 704.7 | 1 | 2 | 0 -> 0 |

### Graph build overhead

`uv run python -m prototypes.lazy.programs.build_time` on Apple M1 Pro shows zero regression in node construction: linear regression builds in 0.27 ms (0.29 µs/op), transformer block in 0.34 ms (0.62 µs/op), writes loop in 0.14 ms (0.35 µs/op), and single lines in 253–302 ns (`a * b` = 270 ns, `a * 2.0` = 258 ns, `-a` = 253 ns).

### Why `stress_write_20x32M` is faster on ARM64 and slightly slower on x86-64

`stress_write_20x32M` runs 20 iterations of `acc += chunk * 1.5 + 0.5` on 32 MiB float64 arrays. With the watermark on, peak memory drops over 3x on both platforms (`738.2 -> 234.9 MB` on ARM64, `704.7 -> 201.3 MB` on x86-64) and Linux minor faults drop from 528 to 0. On Apple M1 Pro, reusing warm pages beats allocating 20 distinct 32 MiB arrays (47.74 ms -> 41.34 ms, 1.15x). On Linux x86-64, 4 separate `compute_pending()` planning passes add ~4–7 ms over one pass on this tiny synthetic kernel body. Real workloads with larger expressions (`perlin_noise`, `pvlib_solar`) are faster on both architectures.

## Related work

- [docs/lazy-memory-pool-design.md](lazy-memory-pool-design.md) describes the 512 MiB `mmap` buffer pool (`fuse.POOL_CAP_BYTES`) that this watermark coordinates with so pending graphs stop evicting cached blocks.
- [docs/lazy-codebases-findings.md](lazy-codebases-findings.md) (`#321`) documented `perlin_noise`'s high pending working set as an open item left out of dead-operand lending because lowering it required flushing pending graphs before `gather()`.
- [docs/lazy-multicore-design.md](lazy-multicore-design.md) explains why gather-time parallelism replaced speculative execution during graph building; watermark flushing replaces speculative execution for memory control.
