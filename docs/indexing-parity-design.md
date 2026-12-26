# Indexing and masking parity: `np.take_along_axis`, `x[mask] = array_v`, ARM64 parity kernels, and x86-64 `azimint_naive`

This document covers the four indexing and masking items from issue 578:

1. `np.take_along_axis` on contiguous arrays of 4- and 8-byte integers and floats with integer index arrays of any width.
2. `x[mask] = v` when `v` is a 1D array of selected values rather than a scalar.
3. ARM64 NEON assembly parity for `compress_u8`, `compress_i16`, `maskfill_f32`, and `isin_i32`.
4. Root cause and fix for the x86-64 `azimint_naive` regression under `hotkernels.install()`.

## `np.take_along_axis`

In `skimage_pipeline`, CLAHE calls `np.take_along_axis(edge_maps, blocks, axis=-1)` 16 times with `edge_maps` of shape `(81, 256)` (`int64`) and `blocks` of shape `(81, 16384)` (`uint16`). `np.take_along_axis` builds a tuple of index arrays and indexes `arr` with it, which goes through NumPy's general fancy-indexing iterator (`mapiter_get`).

For example, in a 2D last-axis call, output element `(r, j)` is `arr[r, indices[r, j]]`. The existing `a[idx]` and `np.take` hooks only handle a single index array along axis 0 or flattened.

### Hook and counters

- Hook: `function.take_along_axis` on `numpy.take_along_axis` in `hotkernels/src/hotkernels/_binding/hook_function.c`.
- Builtin counters: `take_along_axis_32` and `take_along_axis_64` (by element width of `arr`), counted under a new operation `take_along_axis`.
- `prepare_take_along_axis` checks `take_along_axis._implementation.__defaults__` at install time and confirms that the default for `axis` is the 1-tuple `(-1,)` before accepting calls with `axis` omitted.

### Conditions

The loop serves the call when all of these hold; any other call goes to NumPy untouched:

- `arr` is a plain `ndarray` (not a subclass), C-contiguous, native byte order, `ndim >= 1`, `size >= 1`, with 4- or 8-byte integer or floating-point elements (`int32`, `uint32`, `float32`, `int64`, `uint64`, `float64`, and C `long`/`long long` variants of those widths).
- `indices` is a plain `ndarray`, C-contiguous, native byte order, `ndim >= 1`, `size >= 1`, with an integer dtype (`int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`). Boolean arrays are declined.
- When `axis` is `None`, `indices.ndim == 1` and `arr` is read as a flattened 1D array of length `arr.size`.
- When `axis` is given as an exact Python `int` (or omitted when the default `-1` was verified), it is normalized into `0 .. arr.ndim - 1`. `indices.ndim == arr.ndim`, and every dimension except `axis` must match `arr.shape[d] == indices.shape[d]` (no broadcasting).
- Every index is checked to be in `0 .. M - 1` (where `M` is the length along `axis`) as it is read.

For example, `np.take_along_axis(edge_maps, blocks, axis=-1)` with shapes `(81, 256)` (`int64`) and `(81, 16384)` (`uint16`) produces an output of shape `(81, 16384)` (`int64`). Here `outer = 81`, `M = 256`, `J = 16384`, and `inner = 1`.

### Gather loop and safety

Every call splits into three sizes: `outer` (product of dims before `axis`), `M` (dim of `arr` along `axis`), `J` (dim of `indices` along `axis`), and `inner` (product of dims after `axis`).

- **Last axis / 1D / `axis=None` (`inner == 1`):** for each outer slice `o` and index `j`, read `idx` once into a local register, test `(uint64_t)idx >= (uint64_t)M` (for signed types, cast through `int64_t` first so negative values become huge unsigned values), and copy the 4- or 8-byte element from `src[o * M + idx]` to `dst[o * J + j]`.
- **Axis 0 and middle axes (`inner > 1`):** for each outer slice `o`, output index `j`, and inner position `k`, read `idx` once into a local register, check bounds against `M`, and copy `src[(o * M + idx) * inner + k]` to `dst[(o * J + j) * inner + k]`.

Each index is read once into a local variable so another thread writing `indices` while the GIL is released cannot cause an out-of-bounds read. On the first negative or out-of-range index, the fresh output array is discarded and the call falls through to NumPy, which wraps negative indices or raises `IndexError`. All accesses use `aligned(1)` types (`hk_any_*`) so odd-byte offset views have no undefined behavior. The GIL is released when `result.size >= HK_NOGIL_MIN_N`.

## `x[mask] = array_v`

When `v` is a 1D array of selected values, `x[mask] = v` writes `v[0], v[1], ...` into the elements of `x` where `mask` is non-zero. NumPy runs this through general fancy assignment (`mapiter_set`), which left 1,320 calls to NumPy in `skimage_pipeline` and 13 in `skimage_delta_e`.

For example, if `x = np.array([10.0, 20.0, 30.0, 40.0])`, `mask = np.array([True, False, True, False])`, and `v = np.array([1.0, 3.0])`, the result is `x == [1.0, 20.0, 3.0, 40.0]`.

### Why only `index.set`

This path runs only inside `set_by_mask` (`index.set` in `hotkernels/src/hotkernels/_binding/hook_index.c`). It does not run inside `hk_try_maskfill`, because `np.putmask(x, mask, v)` repeats `v` cyclically across `mask`, and `np.copyto(x, v, where=mask)` indexes `v[i]` at element `i` rather than packing values into the True slots.

### Counters and conditions

- Builtin counters: `maskscatter_32` and `maskscatter_64`, counted under the existing `maskfill` operation.
- `x` is a plain, writable, C-contiguous, native byte-order `ndarray` of a 4- or 8-byte numeric type (`float64`, `int64`, `uint64`, `float32`, `int32`, `uint32`).
- `mask` is a plain, C-contiguous `bool` `ndarray` of the exact same shape as `x`.
- `v` is a plain, 1D, C-contiguous, native byte-order `ndarray` with the exact same `type_num` as `x`.
- `x` must not share memory with either `mask` or `v`.

### Two-pass scatter loop

1. Inside `HK_BEGIN_NOGIL(n)`, count `count = hk_mask_count_nonzero(mask, n)`.
2. If `count != len(v)`, decline cleanly without writing anything to `x`. NumPy then handles length-1 broadcasting or raises `ValueError` with its own message.
3. Otherwise scatter in order into `x`, skipping 8-byte mask chunks where all bytes are zero (`w == 0`). When a chunk is `0x0101010101010101` (all eight bytes are `1`) and `k + 8 <= m`, copy 8 elements with `memcpy`. Otherwise test each byte `!= 0`, guard `k < m` on every write (so a concurrent thread mutating `mask` cannot read past `v`), and stop as soon as `k == m`.

All reads and writes use `hk_any_u64` / `hk_any_u32` so odd-byte offset views are safe.

## ARM64 assembly parity

Four kernels still ship as naive C on ARM64 while having AVX2 assembly on x86-64:

- `compress_u8` (`uint8`/`int8`/`bool`): NEON sparse path over 64-byte blocks (skip zero blocks with no data access, extract up to 6 or 12 indices with `rbit` + `clz`) plus a dense 8-byte `tbl` lookup path (256-entry 8-byte table in `__TEXT,__const`). Mask bytes are normalized with `umin #1` so any byte `1..255` counts as True.
- `compress_i16` (`int16`/`uint16`): same sparse/dense layout for 2-byte elements (`ldrh`/`strh` sparse, 256-entry 16-byte `tbl` table for 8 elements per step dense). Mask bytes are normalized with `umin #1`.
- `maskfill_f32` (`float32`/`int32`): adaptive port of `maskfill_f64/arm64/kernel.s` to 16-element (64-byte) blocks. `Lscan` skips all-zero 16-byte blocks; sparse halves (`<= 1` or `<= 2` set bits) store `s0` directly via `clz & ~7` shifted right by 1 (`lsr #1`); dense blocks blended with `cmtst`, four `tbl`s, and four `bsl`s, which rewrote unselected elements with their own bits. Since [issue 674](https://github.com/sofeikov/hotkernels/issues/674) the kernel is written another way: it finds the selected positions first and stores to those alone, each once. The binding holds the GIL on ARM64 for `maskfill_f32` (as it already did).
- `isin_i32` (`int32` membership in 8 test values): port of `isin_i64/arm64/kernel.s` to 16-element (64-byte) blocks. Uses base-0 or biased `min`-subtracted 16-bit saturating narrowing (`uqxtn`/`uqxtn2`) with 3- or 4-table nibble lookups (`tbl`), an 8-compare narrow loop for small `n`, and a `4s` compare loop when the test span exceeds `0xFFFE`.

Each assembly file is kept only if `uv run judge check <kernel>` passes and `uv run judge compare <kernel> --against HEAD` reports `significantly faster` (and clears the principle-4 bar over naive C).

## x86-64 `azimint_naive` and `mandelbrot2` investigation

In `docs/benchmarks.md`, pinned runs on the Intel Core i5-14600KF reported `azimint_naive` at 0.85x (`60.97 ms` plain vs `71.51 ms` installed) and `mandelbrot2` at 0.94x (`146.62 ms` plain vs `155.72 ms` installed).

### Root cause 1 (already resolved by PR #499)

Those figures were measured before PR #499 (issue #482), when every sparse `data[mask]` call ran a full `hk_mask_count_nonzero` pass over `mask` before selecting elements. On the current tree on `sofeikov-mp` (Intel Core i5-14600KF, pinned with `taskset -c 0`):

- `mandelbrot2` (M, 950 × 950) recovered from 0.94x to ~1.04x (`149.84 ms` plain vs `143.97 ms` installed).
- `azimint_naive` (M, 200,000 elements, 1,000 radial bins, ~200 elements/bin = 0.1% density) recovered from 0.85x to ~0.98–0.99x (`60.29 ms` plain vs `61.13–61.68 ms` installed).

### Root cause 2 (remaining gap on `azimint_naive`)

Per-phase timing of `azimint_naive` on `sofeikov-mp` (`taskset -c 0`) isolates the remaining slowdown to `index.get` (`compress_f64`), which makes `r1 <= radius` slower even though `compress_f64` itself is faster than NumPy:

- Plain NumPy: `mask = 41.1 ms`, `data[mask] = 18.85 ms`, `mean = 1.76 ms` (total `61.71 ms`).
- Only `index.get` enabled: `mask = 43.9 ms` (`+2.8 ms`), `data[mask] = 16.05 ms` (`-2.8 ms`), `mean = 2.16 ms` (`+0.4 ms`) (total `62.13 ms`).

In `kernels/compress_f64/x86_64/kernel.s`, when a 32-element block has zero selected elements (`eax == 0`, about 97% of all blocks at 0.1% density), `.Lblock` still takes the sparse path and runs four dummy `vmovsd` loads from `data[31]` (`[rdi + 248]`) and four dummy stores to `out`:

- Direct `x[mask]` timing at `n = 200,000`, `p = 0.0` (0 elements selected): plain NumPy `5.2 µs`, `compress_f64` `11.4 µs` (**0.46x**).
- Touching one element in every 256-byte chunk pulls ~400 KB of `data` cache lines per bin into the core's 2 MB L2 cache alongside `radius` (1.6 MB) and `mask` (0.2 MB). The total 2.2 MB exceeds L2 capacity, evicts `radius`, and slows down the following `r1 <= radius` scan by ~2.8 ms across 1,000 bins.

### Fix

Add a zero-block fast path (`test eax, eax; jz .Lnext_block`) immediately after `not eax` in `kernels/compress_f64/x86_64/kernel.s`, gated by `uv run judge check` and `uv run judge compare` on `sofeikov-mp`.

## Measured results

### ARM64 parity kernels (Apple M1 Pro, NumPy 2.5.5)

| Kernel | Judge check | vs naive C (overall) | vs NumPy (overall) | Distribution highlights |
|---|---:|---:|---:|---|
| `compress_u8` | PASS (22,379 cases) | 4.02x [4.02 – 4.03] | 35.0x [34.63 – 35.45] | `half_selected` 3.22x / 54.1x; `few_selected` 5.03x / 22.7x |
| `compress_i16` | PASS (22,379 cases) | 3.73x [3.69 – 3.77] | 33.4x [32.93 – 33.80] | `half_selected` 2.93x / 51.5x; `few_selected` 4.76x / 21.6x |
| `maskfill_f32`, before [issue 674](https://github.com/sofeikov/hotkernels/issues/674) | PASS (103,706 cases) | 6.38x [6.30 – 6.47] | 31.7x [31.53 – 31.79] | `half_selected` 13.0x (37.6x at 1M) / 61.0x; `few_selected` 3.13x / 16.4x. The kernel that replaced it is in [kernel-findings.md](kernel-findings.md) |
| `isin_i32` | PASS (22,125 cases) | 1.85x [1.84 – 1.87] | 53.3x [51.32 – 55.28] | `mostly_misses` 3.50x / 188x; `wide_values` 0.98x / 15.1x |

### `np.take_along_axis` and `x[mask] = array_v` (Apple M1 Pro, NumPy 2.5.5)

| Call | Plain NumPy | `hotkernels.install()` | Speedup |
|---|---:|---:|---:|
| `np.take_along_axis((81, 256), (81, 16384), axis=-1)` (`int64` × `uint16`) | 4.579 ms | 0.423 ms | 10.82x |
| `x[mask] = array_v` (200,000 `float64`, `p = 0.2`) | 0.551 ms | 0.306 ms | 1.80x |
| `skimage_pipeline` small (4 × 256 × 256) | 102.95 ms | 81.99 ms | 1.26x |
| `skimage_pipeline` large (4 × 1,024 × 1,024) | 1,237.60 ms | 976.51 ms | 1.27x |

### x86-64 `compress_f64` zero-block fix (Intel Core i5-14600KF, pinned `taskset -c 0`)

- `uv run judge check compress_f64`: PASS (50,327 cases)
- `uv run judge compare compress_f64 --against HEAD`: **significantly faster, 1.054x [1.049 – 1.059]** (`few_selected` 1.12x overall, 1.14x–1.26x at 64..262,144; `half_selected` 0.99x)
- `uv run judge run compress_f64`: 1.96x [1.89 – 2.03] over naive C, 19.4x [19.08 – 19.77] over NumPy
- `azimint_naive` (M, 200,000 elements): 60.85 ms plain → **47.04 ms (1.29x)**; `data[mask]` fell from 19.27 ms to 4.58 ms (4.21x) and `mask` returned to 39.90 ms vs 40.00 ms plain
- `mandelbrot2` (M, 950 × 950): 138.64 ms plain → **123.48 ms (1.12x)**
- Direct `x[mask]` (`n = 200,000`, `float64`): `p = 0.0` went from 11.4 µs (0.46x) to **2.2 µs (2.34x)**; `p = 0.001` from 11.2 µs (1.53x) to **3.6 µs (4.81x)**

The same zero-block skip was tested on `compress_f32` (`x86_64`) and reverted (`no significant difference, 1.009x [0.997 – 1.021]`).
