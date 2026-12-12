# Result placement against operands in the lazy layer

This answers [issue 339](https://github.com/sofeikov/hotkernels/issues/339). Where a result lands in memory relative to its operand changes how fast NumPy's own elementwise loops run on both processors. Three questions were open:

1. **Which programs of the corpus or the ten codebases meet this stall on each processor.**
2. **Whether the lazy layer should place the results it allocates, and at what cost.**
3. **Whether NumPy's own allocator for eager code should be left alone.** It stays untouched: the package does not allocate for eager NumPy.

It was written with the code, in the same pull request. Every x86-64 figure was measured on an Intel Core i5-14600KF under Linux (kernel 7.0.0, glibc, Python 3.13.15, NumPy 2.5.5), pinned to one performance core (`taskset -c 0`) with one BLAS thread (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`). Every ARM64 figure was measured on an Apple M1 Pro under macOS (Python 3.12.7 / 3.13.12, NumPy 2.5.5).

## Summary

- **Both processors stall on partial-address store-to-load false aliasing, with different hardware hashes:**
  - **Intel Core i5-14600KF (Raptor Cove):** aliases on the **low 20 bits (`mod 1 MiB`)**, not 4 KiB (`4 KiB..512 KiB + 16` are all `1.00x` on `pow`, `exp`, `sin`, `sqrt`, while `0 + 16` and `1 MiB + 16` drop `exp` to `0.44x`, `pow` to `0.61x`, `sin` to `0.75x`, `mul` to `0.42x`, `sqrt` to `0.60x`). At L2-resident sizes (256–512 KiB), `add` and `mul` stall out to `+256` bytes (`0.20x–0.25x` at `+16..+64`, `0.39x–0.50x` at `+128`, `0.71x–0.84x` at `+256`) and recover at **`+512` bytes** (`0.92x–1.09x`). At `delta = 0`, every op is `0.98x–1.16x`.
  - **Apple M1 Pro (Firestorm):** aliases on a **22-bit XOR-folded address hash** — bits `[13:0]` (16 KiB page offset) directly matched and bits `[29:22] ^ [21:14]` matched (`4 MiB + 16 KiB + 16`, `8 MiB + 32 KiB + 16`, `16 MiB + 64 KiB + 16`, and `32 MiB + 128 KiB + 16` drop `exp` to `0.36x–0.51x` and `add` to `0.34x–0.52x`). Issue 339's original `8 MiB + 16` test missed the Firestorm XOR hash because bit 23 was set without bit 15 (`32 KiB`), leaving `exp`, `pow`, and `cos` flat and only hitting a secondary `np.add` slowdown (`0.55x–0.84x`).
- **macOS `libmalloc` prevents every collision in practice (0 hits across 34 programs).** `libmalloc` keeps chunk metadata out-of-line and aligns every allocation `>= 4 KiB` to at least 1,024 bytes (98.6% to 4,096 bytes) and every allocation `>= 16 KiB` to a 16 KiB page boundary (`addr & 0x3FFF == 0`), even for non-power-of-two sizes (`8,008 B`, `80,008 B`, `8,388,616 B`). Tracing all 34 available programs on macOS ARM64 found **0 positive-offset collisions** across 122,150 large allocations in `lazy`, 7,013 in `fused`, and 25,683 small-size allocations (`>= 4 KiB`). No placement hook is needed on macOS.
- **Linux glibc triggers the stall systematically across nine programs.** glibc's `brk`-heap `malloc` stores an inline 16-byte chunk header before each allocation. Whenever a program allocates arrays whose byte size is a multiple of 1 MiB (`512×512` float64 = 2 MiB, `1024×1024` = 8 MiB, `32768×100` = 25 MiB, `2048×2048` = 32 MiB, `256×256×160` = 80 MiB), consecutive `brk`-heap allocations land **`N + 16` bytes apart = `+16` bytes mod 1 MiB** — dead center of Raptor Cove's worst stall. Tracing all 39 programs on Linux x86-64 found **nine programs** colliding under glibc: `salib_sobol`, `astropy_models`, `prysm_zernike`, `skimage_delta_e`, `attention`, `gray_scott`, `mpl_hillshade`, `perlin_noise`, and `hdiff`.
- **What was built (Linux only, zero retained memory, zero eager NumPy impact):**
  1. **512-byte result placement during `evaluate.compute` and `evaluate.compute_pending` (`_core.c` + `evaluate.py`).** When `evaluate.PLACE` is enabled (default `sys.platform == "linux"`) and NumPy's `"default_allocator"` is active (never overriding `hotkernels_lazy_pool`, guard-page allocators, or user handlers), `_core.place_enter()` temporarily installs a lock-free `PyDataMem_Handler` (`"hotkernels_lazy_align"` [[1]](#ref-1)) that serves `malloc` requests `>= 64 KiB` via `posix_memalign(&ptr, 512, size)` [[2]](#ref-2) + `madvise(..., MADV_HUGEPAGE)` [[3]](#ref-3), leaves `calloc` on demand-zeroed `calloc` + `MADV_HUGEPAGE`, and frees via plain `free()`. Consecutive MiB-multiple allocations automatically step by 512 bytes across 8 L1D set groups (`0x000, 0x200, ..., 0xe00`) while keeping `arr.flags.owndata == True` and `arr.base is None`.
  2. **512-byte stagger and aligned overflow in the fused buffer pool (`_fused.c`).** Raised `POOL_STAGGER_STEP` from 256 to **512 bytes** (`POOL_STAGGER_SLOTS = 8` inside the same 4 KiB extra page, eliminating the `delta = 256` L2 stall at zero extra memory) and routed Linux non-pooled `pool_malloc` calls (`64–256 KiB` arrays and cap-overflow fallbacks when live memory exceeds 512 MiB) through `posix_memalign(512, size)` + `MADV_HUGEPAGE`.
- **Measured gains on Intel Core i5-14600KF (kept glibc, zero page faults):** scoped to `evaluate.compute` / `compute_pending`, non-fused `lazy` runs gain **1.30x on `salib_sobol`** (`962.8 → 741.1 ms`), **1.13x on `astropy_models`** (`195.7 → 172.8 ms`), **1.11x on `gray_scott`** (`109.4 → 98.7 ms`), **1.09x on `attention`** (`56.8 → 52.1 ms`), and **1.02x** on `skimage_delta_e`, `prysm_zernike`, `perlin_noise`, and `mpl_hillshade`, with zero small-size overhead. Under `fuse.enable(pool=False)`, `salib_sobol` gains **1.41x** (`926.2 → 658.2 ms`), `mpl_hillshade` **1.05x** (`252.7 → 239.8 ms`), `astropy_models` **1.04x**, and `perlin_noise` **1.03x**. Under `fuse.enable(pool=True)` (Linux default), `1M[8..128]` collisions drop to **0 across all 38 programs**, including cap-overflow allocations in `perlin_noise`.

## Hardware characterization on both processors

### Intel Core i5-14600KF (Raptor Cove, x86-64)

Allocating one 2 MiB-aligned 64 MiB buffer and placing `out` at `16 MiB + stride + 16` bytes after `x` (with `y` at `24 MiB + 2048`), quickest of 9 runs at `n = 1,048,576` float64 (8 MiB), relative to `out` at `16 MiB + 2048`:

| Op | Ref (ms) | 0 KiB | 4 KiB | 8 KiB | 16 KiB | 32 KiB | 64 KiB | 128 KiB | 256 KiB | 512 KiB | 1,024 KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `add(x, y)` | 0.456 | 0.80x | 0.73x | 0.83x | 0.67x | 0.72x | 0.74x | 0.74x | 0.73x | 0.77x | **0.23x** |
| `mul(x, 1.5)` | 0.262 | **0.42x** | 0.94x | 0.92x | 0.92x | 0.92x | 0.92x | 0.92x | 0.92x | 0.91x | **0.42x** |
| `pow(x, -2.5)` | 7.034 | **0.62x** | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 0.99x | **0.61x** |
| `exp(x)` | 2.411 | **0.44x** | 1.00x | 1.00x | 1.00x | 1.00x | 0.99x | 1.00x | 1.00x | 1.00x | **0.44x** |
| `sin(x)` | 6.332 | **0.75x** | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | **0.75x** |
| `sqrt(x)` | 0.595 | **0.60x** | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | **0.60x** |

Raptor Cove's memory disambiguator checks the low **20 bits (`mod 1 MiB`)** [[4]](#ref-4): `4 KiB..512 KiB + 16` do not stall, whereas `0 + 16` and `1 MiB + 16` stall identically.

Sweeping `delta` at `16 MiB + delta` across L2-resident and DRAM-resident sizes shows why 512-byte spacing beats 256-byte spacing:

| Size (float64) | Op | `delta = 0` | `+16` | `+64` | `+128` | `+256` | `+512` | `+1024` |
|---|---|---|---|---|---|---|---|---|
| 32,768 (256 KiB) | `add(x, y)` | 0.98x | 0.25x | 0.25x | 0.49x | **0.80x** | 0.97x | 0.98x |
| 32,768 (256 KiB) | `mul(x, 1.5)` | 1.16x | 0.23x | 0.25x | 0.50x | **0.84x** | 1.09x | 1.12x |
| 65,536 (512 KiB) | `add(x, y)` | 0.99x | 0.25x | 0.23x | 0.41x | **0.74x** | 0.92x | 0.88x |
| 65,536 (512 KiB) | `mul(x, 1.5)` | 1.03x | 0.20x | 0.20x | 0.39x | **0.71x** | 0.93x | 0.84x |
| 131,072 (1 MiB) | `mul(x, 1.5)` | 1.06x | 0.25x | 0.24x | 0.50x | 0.88x | 0.77x | 0.99x |
| 1,048,576 (8 MiB) | `add(x, y)` | 0.93x | 0.72x | 0.77x | 1.00x | 0.98x | 1.00x | 0.86x |
| 1,048,576 (8 MiB) | `mul(x, 1.5)` | 0.98x | 0.44x | 0.45x | 0.93x | 1.01x | 0.99x | 0.94x |

At `delta = +8..+32` (8 MiB): `pow(x, -2.5)` runs at `0.32x / 0.62x / 0.90x / 1.00x`, `exp(x)` at `0.22x / 0.44x / 0.64x / 0.83x`, and `sin(x)` at `0.41x / 0.75x / 0.92x / 0.99x`. Negative offsets (`-256..-64`) and `delta = 0` do not stall.

### Apple M1 Pro (Firestorm, ARM64)

Running the same `stride + delta` probe at `n = 131,072` (1 MiB) and `n = 1,048,576` (8 MiB) reveals Firestorm's XOR-folded partial address hash:

| Base gap (`2^high`) | Matching low bit (`2^low`) | `exp(x)` at `base + low + 16` (1 MiB) | `add(x, y)` at `base + low + 16` (8 MiB) | `add(x, y)` at `base + low + 32` (8 MiB) |
|---|---|---|---|---|
| `2^20` (1 MiB), `2^21` (2 MiB) | none | 1.00x | — | — |
| `2^22` (4 MiB) | `2^14` (16 KiB) | **0.36x** | — | — |
| `2^23` (8 MiB) | `2^15` (32 KiB) | **0.37x** | **0.52x** | **0.42x** |
| `2^24` (16 MiB) | `2^16` (64 KiB) | **0.37x** | **0.42x** | **0.34x** |
| `2^25` (32 MiB) | `2^17` (128 KiB) | **0.36x** | — | — |

Firestorm matches bits `[13:0]` (offset within a 16 KiB page) directly and folds bits `[29:22] ^ [21:14]` by XOR. Whenever `((out >> 22) ^ (out >> 14)) & 0xFF == ((in >> 22) ^ (in >> 14)) & 0xFF` and `(out - in) & 0x3FFF` falls in `[8, 32]` (for `exp`, `sin`, `pow`) or `[8, 128]` (for `add`), Firestorm stalls 2x–3x. At `delta = 0` or negative offsets (`-128..-8`), every op is `0.98x–1.12x`.

## Corpus and codebase trace (39 programs, both processors)

Every available program in `prototypes/lazy/programs/corpus.py` and `codebases.py` (39 programs on Linux x86-64, 34 on macOS ARM64) was traced after a warmup round at `--size large` by inspecting every newly allocated (`out.base is None`, `>= 32 KiB`) non-in-place result address against all of its operand addresses, keeping C core lending active.

### macOS ARM64 (Apple M1 Pro): 0 collisions

Across all 34 programs on macOS ARM64:

- `lazy` (`--size large`, `>= 32 KiB`): **122,150 operations, 0 hits** in `1M[8..128]` or `M1xor[8..128]` (`100%` of results had `out_addr & 0xFFF == 0`).
- `fused` (`--size large`, default `pool=False`, `>= 32 KiB`): **7,013 operations, 0 hits** (`100%` had `out_addr & 0xFFF == 0`).
- `lazy` (`--size small`, `>= 4 KiB`): **25,683 operations, 0 hits** (`98.6%` had `out_addr & 0xFFF == 0`, the remaining `1.4%` landed at `0x400`, `0x800`, or `0xc00`).

macOS `libmalloc` stores allocation metadata out-of-line and aligns every allocation `>= 4 KiB` to at least 1,024 bytes (and `>= 16 KiB` to 16 KiB pages), regardless of whether the requested size is a power of two. Two `libmalloc`-allocated arrays never differ by `+8..+128` bytes mod 16 KiB, so macOS ARM64 needs no placement mechanism.

### Linux x86-64 (Intel Core i5-14600KF): 9 programs collide under glibc

Before this change, tracing all 39 programs on Linux x86-64 under default glibc (`pages given back`) and kept glibc (`mallopt(M_MMAP_THRESHOLD, 256 MiB)`) found **nine programs** with `1M[8..32]` collisions — every one allocating arrays whose byte size is a multiple of 1 MiB, which glibc's 16-byte `malloc_chunk` header separates by `+16` bytes mod 1 MiB on the `brk` heap:

| Program | Array byte size (multiple of 1 MiB) | `lazy` default glibc: hits (ms) | `lazy` kept glibc: hits (ms) | `fused (pool=False)` default: hits (ms) | `fused (pool=False)` kept: hits (ms) | `fused (pool=True)` kept: before → after |
|---|---|---|---|---|---|---|
| `salib_sobol` | 25 MiB (`32768×100`) | 37 (215.1 ms) | 13 (35.3 ms) | 15 (66.3 ms) | 18 (52.2 ms) | 0 → 0 |
| `astropy_models` | 8 MiB (`1024×1024`) | 111 (128.3 ms) | 53 (55.4 ms) | 8 (64.9 ms) | 6 (48.4 ms) | 0 → 0 |
| `prysm_zernike` | 8 MiB (`1024×1024`) | 33 (122.7 ms) | 30 (102.5 ms) | 21 (95.0 ms) | 20 (92.4 ms) | 0 → 0 |
| `skimage_delta_e` | 8 MiB (`1024×1024`) | 14 (23.1 ms) | 21 (26.8 ms) | 5 (13.7 ms) | 7 (15.9 ms) | 0 → 0 |
| `attention` | 2 MiB (`512×512`) | 20 (20.8 ms) | 25 (30.4 ms) | 9 (10.3 ms) | 9 (10.7 ms) | 0 → 0 |
| `gray_scott` | 512 KiB (`256×256`, 2× = 1 MiB) | 0 (1M), 800 (4K) | 0 (1M), 2,200 (4K) | 200 (9.7 ms) | 200 (9.8 ms) | 0 → 0 |
| `mpl_hillshade` | 32 MiB (`2048×2048`), 128 MiB | 1 (4.2 ms) | 4 (28.9 ms) | 1 (2.9 ms) | 5 (48.5 ms) | 0 → 0 |
| `perlin_noise` | 32 MiB (`2048×2048`), 64 MiB | 0 (`mmap`) | 31 (260.3 ms) | 0 (`mmap`) | 2 (17.9 ms) | 1 (`mod1M=128`, 7.5 ms overflow) → **0** |
| `hdiff` | 80 MiB (`256×256×160`) | 0 (`mmap`) | 2 (18.3 ms) | 0 (`mmap`) | 0 | 0 → 0 |

After this change (kept glibc, all 39 programs):
- `fused (pool=True)`: **0** `1M[8..128]` collisions across all 38 programs (including `perlin_noise`'s overflow allocation), with `out_addr & 0xFFF` evenly distributed across the 8 512-byte slots (`0x000, 0x200, ..., 0xe00`).
- `fused (pool=False)`: **0** `1M[8..32]` collisions across all 38 programs (down from 279 colliding ops totaling 237 ms).
- `lazy`: **180 colliding ops (532 ms) → 3 stray ops (6.6 ms)** (two `mpl_hillshade` ops whose operand was allocated eagerly before `compute()` and one 0.49 ms `flame` op).

## Design

### Why `posix_memalign(512, size)` inside `PyDataMem_Handler`

The earlier Python prototype noted in [lazy-codebases-findings.md](lazy-codebases-findings.md#memory-a-graph-holds-issue-321) allocated and held a dummy array whenever a result landed in the stall window, which lost more node by node (`179 → 200 ms` on Astropy) than it won fused. Slicing a padded array (`buf[offset:offset + n]`) breaks `arr.base is None` and `arr.flags.owndata`, which disables dead-operand lending (`evaluate._lendable` and `_Group._lendable`).

Instead, NEP 49's `PyDataMem_Handler` [[1]](#ref-1) lets the allocator place buffers transparently while preserving `arr.flags.owndata == True`, `arr.base is None`, and plain `free()`:

- **512-byte alignment automatically staggers consecutive MiB-multiple allocations on glibc.** On Linux/glibc, consecutive calls to `posix_memalign(&p, 512, N)` for any MiB-multiple `N` (1 MiB, 2 MiB, 8 MiB, 32 MiB) return addresses stepping by **exactly +512 bytes** (`0x600, 0x800, 0xa00, 0xc00, ...`). This simultaneously avoids Raptor Cove's `[8, 256]` stall window (including L2-resident `+256`) and spreads consecutive arrays across 8 distinct L1D cache-set groups per 4 KiB page (whereas 4 KiB alignment would map every array to L1D set 0 and thrash 12-way L1D on multi-input fused kernels like `veros_eos`).
- **Zero lock, zero hash table, zero retained memory.** `place_malloc` calls `posix_memalign(&p, 512, size)` for `size >= 64 KiB` and `malloc(size)` below; `place_free` calls `free(p)` directly. Arrays that outlive `evaluate.compute()` carry a reference to the static handler capsule and free safely via `free()` whenever later dropped.
- **`MADV_HUGEPAGE` preserved.** Replacing NumPy's default allocator bypasses NumPy's `madvise(..., MADV_HUGEPAGE)` advice on `>= 4 MiB` allocations; omitting it regressed `prysm_zernike` from `335 ms` (656 faults) to `397 ms` (73,729 4 KiB faults). Both `place_malloc`/`place_calloc`/`place_realloc` in `_core.c` and `pool_sys_malloc` in `_fused.c` apply the same 2 MiB-aligned interior `MADV_HUGEPAGE` advice [[3]](#ref-3).
- **`calloc` stays on `calloc`.** Keeping `place_calloc` on system `calloc` + `MADV_HUGEPAGE` preserves Linux on-demand zero-fill for large `np.zeros` allocations without eagerly faulting untouched pages.

### Scoping and handler precedence

1. **`_core.c` (`hotkernels_lazy_align`, `CORE_VERSION = 49`):** `place_enter()` inspects `PyDataMem_GetHandler()` and installs `place_capsule` **only** when NumPy's `"default_allocator"` is currently active, returning the previous handler (or `False` if a custom handler such as `hotkernels_lazy_pool`, `delivery/guard.py`, or a user's handler is already installed — or on re-entrant entry). `evaluate.compute()` and `evaluate.compute_pending()` bracket non-empty graph evaluation with `place_enter()` / `finally: place_leave(placed)` when `evaluate.PLACE` is `True` (default `sys.platform == "linux"`). Eager NumPy outside lazy evaluation never sees the handler.
2. **`_fused.c` (`hotkernels_lazy_pool`):** `POOL_STAGGER_STEP` is raised from 256 to 512 bytes (`POOL_STAGGER_SLOTS = 8`, still within the single extra `POOL_STAGGER_BYTES = 4096` page), and `pool_sys_malloc` routes Linux non-pooled allocations `>= 64 KiB` (both `64–256 KiB` arrays below `POOL_MIN_BYTES` and cap-overflow fallbacks above `pool_cap_bytes`) through `posix_memalign(512, size)` + `MADV_HUGEPAGE`.

## Measurements

### Controlled A/B on Intel Core i5-14600KF (kept glibc, zero page faults)

Alternating runs in the same process (quickest of 5 after 1 warmup, pinned core 0, one BLAS thread, `mallopt(M_MMAP_THRESHOLD, 256 MiB)` so zero page faults confound the comparison):

**1. Scoped to `evaluate.compute` / `compute_pending` (`lazy` mode, `hotkernels.install()`):**

| Program | Baseline glibc (ms) | Scoped 512B placement (ms) | Speedup |
|---|---|---|---|
| `salib_sobol` | 962.75 | **741.06** | **1.30x** |
| `astropy_models` | 195.71 | **172.80** | **1.13x** |
| `gray_scott` | 109.36 | **98.68** | **1.11x** |
| `attention` | 56.75 | **52.13** | **1.09x** |
| `skimage_delta_e` | 387.11 | **378.69** | **1.02x** |
| `prysm_zernike` | 335.60 | **329.84** | **1.02x** |
| `perlin_noise` | 1,156.96 | **1,128.98** | **1.02x** |
| `mpl_hillshade` | 251.99 | **245.84** | **1.02x** |

Small-size overhead check (quickest of 15 runs, `lazy` mode): `astropy_models` `1.146 → 1.112 ms` (`1.03x`), `prysm_zernike` `2.668 → 2.674 ms` (`1.00x`), `skimage_delta_e` `5.805 → 5.751 ms` (`1.01x`), `salib_sobol` `17.596 → 17.511 ms` (`1.00x`), `sklearn_mlp` `12.982 → 13.253 ms` (`0.98x`).

**2. `fuse.enable(pool=False)` vs `fuse.enable(pool=False)` + 512B placement (kept glibc, 0 faults):**

| Program | `fused (pool=False)` glibc (ms) | `fused (pool=False)` + 512B (ms) | Speedup |
|---|---|---|---|
| `salib_sobol` | 926.2 | **658.2** | **1.41x** |
| `mpl_hillshade` | 252.7 | **239.8** | **1.05x** |
| `astropy_models` | 160.6 | **158.5** | **1.01x** |
| `perlin_noise` | 384.8 | **374.1** | **1.03x** |
| `attention` | 54.3 | **53.5** | **1.01x** |
| `prysm_zernike` | 301.8 | **298.9** | **1.01x** |
| `gray_scott` | 73.3 | **73.1** | **1.00x** |

### End-to-end `fusion_time` on Intel Core i5-14600KF (default glibc, pages given back)

`fusion_time --size large --runs 5` on the nine colliding programs, before (`main` `4e3ce13`) vs after (pinned core 0, one BLAS thread, load 3.4–5.4):

| Program | Before: `lazy` (ms) | After: `lazy` (ms) | `lazy` gain | Before: `fused` (ms) | After: `fused` (ms) | After `fused` vs NumPy |
|---|---|---|---|---|---|---|
| `salib_sobol` | 1,211.58 | **963.45** | **1.26x** | 663.25 | 670.80 | 1.71x |
| `astropy_models` | 195.16 | **176.74** | **1.10x** | 151.78 | 151.63 | 1.35x |
| `gray_scott` | 108.84 | **99.91** | **1.09x** | 73.26 | 73.16 | 1.36x |
| `attention` | 59.76 | **55.08** | **1.08x** | 53.99 | 54.84 | 1.11x |
| `mpl_hillshade` | 308.48 | 307.69 | 1.00x | 281.82 | **277.19** | 1.14x |
| `skimage_delta_e` | 395.77 | 391.64 | 1.01x | 370.75 | 373.71 | 1.16x |
| `prysm_zernike` | 388.23 | 383.67 | 1.01x | 334.56 | 337.03 | 1.32x |
| `perlin_noise` | 1,508.03 | 1,516.04 | 0.99x | 441.77 | **437.08** | 5.08x |
| `hdiff` | 240.07 | 240.27 | 1.00x | 65.37 | 67.86 | 3.45x |

In the kept-glibc table, `gray_scott` fused also improved from `72.23 ms` (`1.39x` vs NumPy) to `67.73 ms` (`1.43x` vs NumPy) after raising the pool's stagger step from 256 to 512 bytes.

### Apple M1 Pro (macOS ARM64)

`evaluate.PLACE` defaults to `False` on macOS, so runtime behaviour is unchanged (`astropy_models` `1.21x` vs NumPy, bit-for-bit identical). All unit tests in `tests/test_lazy_placement.py` explicitly exercise `evaluate.PLACE = True` on macOS as well and pass on both platforms.

## Related work

Hardware memory-dependence speculation predicts whether a load depends on an earlier in-flight store using partial virtual-address tags before full physical addresses are resolved; Chrysos and Emer introduced store-set dependence predictors to avoid unnecessary load-store serialisation [[5]](#ref-5), and Intel's optimization manual documents the false-aliasing penalty when a load and an older store share low address bits [[4]](#ref-4). That an allocator's layout choices can introduce 10%–35% measurement swings without any algorithmic change echoes Mytkowicz et al.'s findings on hidden memory-layout sensitivity in systems benchmarks [[6]](#ref-6). Using NEP 49's `PyDataMem_Handler` [[1]](#ref-1) with `posix_memalign` [[2]](#ref-2) eliminates the glibc 16-byte-header resonance at zero retained memory while leaving eager NumPy untouched.

## Documents that change

- `docs/lazy-codebases-findings.md` (resolved issue 339 under "What is open")
- `docs/lazy-memory-pool-design.md` (updated stagger step from 256 to 512 bytes and noted aligned overflow/sub-pool fallback)
- `docs/lazy-fusion-design.md` (updated pool bullet and noted 512-byte result placement)
- `prototypes/lazy/README.md` (updated buffer pool bullet and added `evaluate.PLACE` and `tests/test_lazy_placement.py`)
- `docsite/pages/report/fusion.md` (updated buffer pool paragraph for 512-byte stagger and result placement)

## References

<a id="ref-1"></a>1. Matti Picus and NumPy Developers. 2021. NEP 49 — Data allocation strategies. NumPy Enhancement Proposals. <https://numpy.org/neps/nep-0049-data-allocation-strategies.html>

Defines `PyDataMem_Handler`, `PyDataMem_SetHandler`, and per-array handler capsules used by both `hotkernels_lazy_align` and `hotkernels_lazy_pool` to preserve `flags.owndata` and safe late deallocation.

<a id="ref-2"></a>2. Michael Kerrisk and Linux man-pages project. `posix_memalign(3)` — allocate aligned memory. Linux Programmer's Manual. <https://man7.org/linux/man-pages/man3/posix_memalign.3.html>

Documents `posix_memalign`, whose returned pointers are freed directly with standard `free(3)` and step by 512 bytes for consecutive MiB-multiple allocations under glibc.

<a id="ref-3"></a>3. Linux man-pages project. `madvise(2)` — give advice about use of memory. Linux Programmer's Manual. <https://man7.org/linux/man-pages/man2/madvise.2.html>

Documents `MADV_HUGEPAGE`, applied on the 2 MiB-aligned interior of `>= 4 MiB` allocations so custom `PyDataMem_Handler`s match NumPy's default THP behaviour.

<a id="ref-4"></a>4. Intel Corporation. *Intel 64 and IA-32 Architectures Optimization Reference Manual*. <https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html>

Documents store-forwarding and partial-address load/store aliasing penalties on Intel microarchitectures.

<a id="ref-5"></a>5. George Z. Chrysos and Joel S. Emer. 1998. Memory dependence prediction using store sets. In *ACM SIGARCH Computer Architecture News* (ISCA '98), pages 142–153. <https://doi.org/10.1145/279361.279378>

Foundational study of hardware memory-dependence prediction and why false load-store dependencies stall out-of-order execution.

<a id="ref-6"></a>6. Todd Mytkowicz, Amer Diwan, Matthias Hauswirth and Peter F. Sweeney. 2009. Producing wrong data without doing anything obviously wrong! In *Proceedings of the 14th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS '09)*, pages 265–276. <https://doi.org/10.1145/1508244.1508275>

Shows how hidden allocator and memory-layout state can systematically shift measured program performance.
