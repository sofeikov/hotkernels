# Compressed array representations in the lazy layer

This document defines compressed physical representations for `prototypes/lazy/` under [issue 592](https://github.com/sofeikov/hotkernels/issues/592) and closes [issue 593](https://github.com/sofeikov/hotkernels/issues/593). It builds on [lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md), and [lazy-laws-design.md](lazy-laws-design.md). The residual models that follow frame of reference and first differences, and the ones decided against, are in [compression-models-design.md](compression-models-design.md). This document specifies the `Node` representation contract, materialization boundaries, dispatch and verification rules, the cost model, and a native workload survey on Apple Silicon (ARM64) and x86-64 with target benchmarks and go/no-go thresholds for [issue 594](https://github.com/sofeikov/hotkernels/issues/594), [issue 595](https://github.com/sofeikov/hotkernels/issues/595), [issue 596](https://github.com/sofeikov/hotkernels/issues/596), and [issue 597](https://github.com/sofeikov/hotkernels/issues/597).

## Summary

- **Zero-overhead dense path:** `Node` adds one integer slot, `rep`, defaulting to `RepKind.DENSE` (`0`). Dense nodes continue to store a plain `np.ndarray` or `np.generic` in `Node.value`. `_core.c` checks dense versus compressed with a single pointer comparison (`CORE_VERSION` moves from `51` to `52`).
- **Six physical representations:** `DENSE`, `BITMASK` ([issue 594](https://github.com/sofeikov/hotkernels/issues/594)), `SYMBOLIC` ([issue 595](https://github.com/sofeikov/hotkernels/issues/595)), `DICTIONARY` and `RLE` ([issue 596](https://github.com/sofeikov/hotkernels/issues/596)), `BITPACKED_INT` ([issue 597](https://github.com/sofeikov/hotkernels/issues/597)), and `ALP_FLOAT` conditional on a time-boxed spike ([issue 597](https://github.com/sofeikov/hotkernels/issues/597)).
- **Strict materialization boundaries:** `.gather()` and every escaping value materialize a bit-exact dense `np.ndarray`. Internal NumPy fallbacks materialize transiently without destroying a compressed node that other consumers still hold. `strict=True`, `errstate`, warnings, and `Origin` line attribution match eager NumPy.
- **Bit-exactness rules out naive float shortcuts:** `prototypes/lazy/laws.py` registers compressed laws alongside explicit rejected equations. Verified counterexamples show that `n * c` (`symbolic-sum-const-f64`) and `bincount(codes) @ palette` (`dict-sum-f64`, `rle-sum-f64`) differ from NumPy's pairwise `float64` sum. They remain rejected under default bit-exact mode.
- **No blind compression tax:** Only arrays born compressed (comparisons, `zeros`/`full`/`arange`/`broadcast_to`/`repeat`, `unique(return_inverse=True)`) or arriving compressed (Arrow/Parquet zero-copy ingestion) stay compressed by default. Compress-on-the-fly from dense `ndarray`s stays off by default.
- **Survey findings:** Across the 42 existing scientific programs in `prototypes/lazy/programs/`, boolean masks dominate `azimint_naive` (600.0 MB, 98.2%, 0.0 MB fused away) and remain unfused in `mandelbrot2` (43.7 MB, reused 7 times per step), `dlfs_convnet` (33.0 MB ReLU masks), `skimage_delta_e` (32.5 MB), and `mpl_hillshade` (16.8 MB). Symbolic constructors and repeats account for 751.8 MB in `dlfs_convnet`, 559.2 MB in `perlin_noise` (`mgrid`, `.repeat()`, and `zeros`), 134.2 MB in `prysm_zernike`, and 115.2 MB (22.1%) in `speech_mfcc`. Categorical, RLE, narrow-`int64`, and ALP decimal columns are rare in the PDE corpus, so follow-up benchmarks must also include a tabular suite modeled on `delivery/apps/pandas_sales.py`.

## Physical representation contract on `Node`

### Representation tag and `CompressedValue`

Every `Node` in `prototypes/lazy/graph.py` gains one integer slot:

```python
class RepKind(enum.IntEnum):
    DENSE = 0
    BITMASK = 1
    SYMBOLIC = 2
    DICTIONARY = 3
    RLE = 4
    BITPACKED_INT = 5
    ALP_FLOAT = 6
```

Dense nodes are not wrapped. A computed dense node keeps `node.rep == RepKind.DENSE` and stores an unwrapped `np.ndarray` or `np.generic` directly in `node.value`. This preserves zero allocation overhead and keeps all existing dense invariants intact.

A pending node uses `node.rep` as an expected representation hint (`RepKind.BITMASK` for eligible comparisons, `RepKind.SYMBOLIC` for deferred constructors). `fuse.py` and `graph.note_pending_bytes()` read that hint in O(1) without inspecting operands or building temporary objects.

In `prototypes/lazy/_core.c`, `N_REP` joins `NODE_FIELDS`, bumping `CORE_VERSION` from `51` to `52`. Fast paths (`compute_plain`, `made_now`, `value_node`, and `run_nodes`) compare `SLOT(node, node_at[N_REP]) == rep_dense` against a cached singleton `PyLong` `0` and fall back to Python or compressed dispatch for any non-dense node.

Non-dense computed nodes store a slotted, immutable object conforming to the `CompressedValue` protocol:

- `rep: RepKind` — physical tag matching `node.rep`.
- `shape: tuple[int, ...]` — logical array shape.
- `dtype: np.dtype` — logical NumPy element type.
- `physical_nbytes: int` — actual backing bytes owned or referenced (0 for pure descriptors).
- `materialize() -> np.ndarray` — returns a contiguous, bit-exact dense `np.ndarray` matching NumPy's logical layout and values.

Concrete example: evaluating `m = x > 0.0` on a 16,000,000-element `float64` array sets `m._node.rep = RepKind.BITMASK` while pending. After execution, `m._node.value` holds `Bitmask(words=<2 MB uint64 buffer>, shape=(16_000_000,))` with `physical_nbytes = 2_000_000`, compared with 16,000,000 logical bytes.

```mermaid
flowchart LR
    P["Pending Node (rep hint)"] -->|"compressed path"| C["Computed Node (rep != DENSE, CompressedValue)"]
    P -->|"dense path or fallback"| D["Computed Node (rep = DENSE, ndarray)"]
    C -->|"transient fallback"| T["Temporary ndarray (CompressedValue kept)"]
    C -->|".gather() or escape"| E["Materialized Node (rep = DENSE, exposed = True)"]
    D -->|".gather() or escape"| E
```

### Payload schemas and invariants

| `RepKind` | Issue | Payload fields | Alignment and invariants |
|---|---|---|---|
| `DENSE (0)` | — | Plain `np.ndarray` or `np.generic` | Existing `lazy-design.md` contract unchanged. |
| `BITMASK (1)` | #594 | `words` (`uint64` buffer), `shape`, `dtype = np.bool_` | 64-byte-aligned buffer of `ceil(N / 64)` words, LSB-first bit order (matches Arrow/Polars and CTZ `tzcnt`/`rbit+clz`). Trailing padding bits beyond `N` are always 0. Logical C-order `shape`. |
| `SYMBOLIC (2)` | #595 | `Constant(fill_value, shape, dtype)`, `Arange(start, stop, step, shape, dtype)`, `Broadcast(source, shape, strides)`, or `Repeat(source, repeats, axis, shape)` | `physical_nbytes = 0` for `Constant` and `Arange`; `source.nbytes` for `Broadcast` and `Repeat`. Immutable descriptors with no mutation through views. |
| `DICTIONARY (3)` | #596 | `codes` (`uint8` for `\|D\| <= 256`, `uint16` for `\|D\| <= 65,536`), 1D `palette` (`dtype`, length `\|D\|`), `shape`, `palette_exact: bool`, `sorted_palette: bool` | Every code satisfies `0 <= code < len(palette)`. `palette_exact` is `True` only when every palette slot appears at least once in `codes`. `sorted_palette` is `True` for `unique(return_inverse=True)` output. |
| `RLE (4)` | #596 | 1D `values` (length `R`, `dtype`), 1D `run_ends` (`int32`/`int64`), `shape` | Strictly increasing cumulative end offsets with `run_ends[-1] == N`, matching Apache Arrow Run-End Encoding for zero-copy ingestion and O(log R) random access via `searchsorted`. Run length `run_ends[i] - run_ends[i - 1]` takes one register subtraction. |
| `BITPACKED_INT (5)` | #597 | Fixed 1,024-element blocks (FastLanes [[1]](#ref-1)): per-block header (`base: int64`, `bit_width: uint8` in `0..64`, `mode: FOR \| DELTA`) and 64-byte-aligned packed payload (`1024 * bit_width / 8` bytes) | One unpacked `int64` block is 8 KiB and fits inside L1 cache (1–2.5 KiB packed). Outliers stay isolated to one block. Block boundaries support multi-core dispatch (`fuse.enable(threads=N)`). |
| `ALP_FLOAT (6)` | #597 spike | 1,024-element blocks with decimal exponent/factor pair `(e, f)`, bitpacked integer mantissas, and sparse exception list `(position, raw_f64_bits)` [[2]](#ref-2) | Implemented only if the time-boxed spike meets its go/no-go threshold below. Preserves exact IEEE-754 bits, including `-0.0`, subnormals, infinities, and NaN payloads. |

Concrete example: a 1,000,000-element categorical column with 30 product categories stores a 1,000,000-byte `uint8` `codes` array and a 240-byte `float64` or string `palette`, for `physical_nbytes = 1_000_240` instead of 8,000,000 dense `float64` bytes.

## Materialization boundaries and semantics

`LazyArray` keeps compressed payloads strictly internal. No caller ever receives a `CompressedValue` object directly.

| Boundary | Behavior | Semantics preserved |
|---|---|---|
| `.gather()` (`array.py:gather`, `LazyArray.gather`) | Calls `materialize(node)`, replaces `node.value` with the dense `np.ndarray`, sets `node.rep = RepKind.DENSE`, sets `node.exposed = True`, and returns that `ndarray`. | Bit-exact NumPy output and object identity (`x.gather() is x.gather()`). |
| Implicit escapes (`__array__`, `__dlpack__`, `pickle`, `VALUE_METHODS`, `SENDING_FUNCTIONS`, `float()`/`int()`/`bool()`) | Under `strict=True`, raises `NotGathered` before any materialization. Under `strict=False`, computes and materializes. Scalar-only escapes on 0-d `Symbolic` or `RLE` nodes may extract the scalar without allocating a dense buffer. | Matches `lazy-design.md` strictness, logging, and trigger rules. |
| Internal NumPy fallbacks (`_at_once`, unsupported ops in `_compute_one`) | Calls `value.materialize()` transiently to pass a dense `ndarray` to NumPy without overwriting `node.value` while other consumers hold the node. If the fallback is the sole remaining reader (by refcount check), it may drop or replace the payload immediately. | Prevents both premature decompression of reused compressed inputs and avoidable peak-memory doubling. |
| Views (`_Step`) and writes (`_Cell`, `_Write`) | `CompressedValue` payloads are immutable. Shape-preserving views (`reshape`, `squeeze`, `expand_dims`, and `T` on `Symbolic`) may stay compressed. Incompatible views materialize on demand. Whole-array writes replace `_Cell.node`. Partial or exposed writes materialize the target to dense first. | `evaluate.reusable()` and `evaluate._lendable()` already check `type(memory) is np.ndarray`, so a `CompressedValue` is never mutated in place or lent as an `out=` buffer. |
| `record_graphs()` and `explain()` (`record.py`) | `GraphNode` gains plain-data `rep: str = "dense"` and `physical_nbytes: int = 0`. `FusedGroup` and `FusionSummary` gain `rep_out: str = "dense"` and `materializations: int = 0`. | Zero live array or `CompressedValue` references in recorded `Graph` objects. |
| Errors, warnings, and `np.errstate` | Constructors validate eagerly before creating `Symbolic` nodes (`np.arange(0, 10, 0)` raises `ZeroDivisionError`; negative shapes raise `ValueError`). Fused compressed kernels check sticky hardware FP flags (`fpsr` on ARM64, `mxcsr` on x86-64) and replay dense NumPy under `_Quiet` at `node.origin` if `(raised & watched) != 0`. | Matches eager NumPy exception types, `errstate` actions, warning counts, and line attribution. |
| Dictionary palette warnings | If `palette_exact=False`, an unused palette entry (such as `-1.0` passed to `np.log`) must not emit a spurious warning. Run palette ufuncs only on verified used entries, or trap FP flags and replay dense if an unused slot flags. | Because NumPy emits at most one warning per ufunc call, a used invalid entry emits the exact same single warning at `node.origin`. |
| Refcount, GC lifetime, watermark, and async | `CompressedValue` classes use `__slots__`, contain only flat `ndarray`s and scalars, and hold no `Node` or `LazyArray` references. `graph.note_pending_bytes()` and `graph.pending_memory_audit()` count `physical_nbytes`. Zero-copy external buffers (Arrow/Parquet) enter with `exposed = True` and `NPY_ARRAY_WRITEABLE = 0`. | Immediate buffer release with zero reference cycles; avoids false `MEMORY_WATERMARK` (256 MiB) flushes. `fuse.enable(async_dispatch=True)` skips non-dense nodes in `_on_deferred` until each representation has a GIL-free worker path. |

Concrete example: if a user writes `m = x > 0.0; n = np.count_nonzero(m); y = np.exp(m.astype(np.float64))` and calls `gather(n, y)`, `m` stays a `BITMASK` for `count_nonzero`, and the fallback `astype` materializes a transient dense buffer only for that call without turning `m` dense for other readers.

## Dispatch across `evaluate`, `fuse`, and `laws`

```mermaid
flowchart TD
    G["Pending Graph (Node.rep hints)"] --> L["laws.py (Kind.COMPRESSED and Kind.REJECTED)"]
    L --> F["fuse.py (register fusion > bitmask > symbolic/compressed leaves)"]
    F -->|"fused compressed group"| K["C/ASM compressed kernel + FP flag check"]
    F -->|"single compressed op"| E["evaluate._COMPRESSED_DISPATCH"]
    E -->|"precondition fails or missing"| M["Transient materialize + dense NumPy under _Quiet"]
    K -->|"FP flag raised"| M
    E -->|"all args DENSE and rep == DENSE"| D["Existing compute_plain / NumPy fast path"]
```

### Compressed laws and rejected equations in `laws.py`

`prototypes/lazy/laws.py` adds `Kind.COMPRESSED` and a `representation: RepKind` field on `Law`. Every compressed shortcut is a named, machine-checked record alongside explicit `Kind.REJECTED` counterexamples.

| Law name | Kind | Representation | Statement and condition |
|---|---|---|---|
| `bitmask-bitwise` | `COMPRESSED` | `BITMASK` | `&`, `\|`, `^`, and `~` operate on `uint64` words directly; `~` masks trailing padding bits to 0. |
| `bitmask-reduce` | `COMPRESSED` | `BITMASK` | `any`, `all`, `count_nonzero`, and `bool` `sum` run on `uint64` words via word-OR/AND and `popcnt`. |
| `bitmask-select` | `COMPRESSED` | `BITMASK` | `nonzero`, `flatnonzero`, `x[mask]`, `where`, and masked `setitem` read packed mask words directly. |
| `symbolic-const-reduce` | `COMPRESSED` | `SYMBOLIC` | `min`, `max`, `any`, `all`, and `count_nonzero` on non-empty `Constant` run in O(1). `sum` runs in O(1) only for exact `0.0`, `-0.0` (empty returns `+0.0`), `±inf`, `NaN`, or integer and exact power-of-two values where partial sums stay exact. |
| `symbolic-arange-sum-int` | `COMPRESSED` | `SYMBOLIC` | Closed-form integer `sum` on `Arange` when intermediate arithmetic cannot overflow. |
| `dict-palette-ufunc` | `COMPRESSED` | `DICTIONARY` | Unary and scalar elementwise ufuncs apply to `palette` in O(`\|D\|`). Bit-exact for all dtypes including NaN payloads and `-0.0`; guarded by `palette_exact` for FP warnings. |
| `dict-set-ops` | `COMPRESSED` | `DICTIONARY` | `unique`, `isin`, `min`, `max`, `any`, and `all` run in O(`\|D\|`) when `palette_exact=True`. |
| `dict-sum-int` | `COMPRESSED` | `DICTIONARY` | `bincount(codes) @ palette`, or one byte-shuffle pass for a small palette, for integer dtypes only; exact because integer addition is associative (modulo width). |
| `rle-elementwise` | `COMPRESSED` | `RLE` | Unary and scalar elementwise ufuncs apply to `values` in O(`R`). |
| `rle-reduce-exact` | `COMPRESSED` | `RLE` | `min`, `max`, `any`, `all`, `count_nonzero`, `unique`, and integer `sum`/`cumsum` run in O(`R`). |
| `bitpacked-fused-scan` | `COMPRESSED` | `BITPACKED_INT` | In-register unpack fused with `sum`, `argmin`, `argmax`, comparisons (emitting `BITMASK`), `clip`, and `searchsorted` matches dense bits exactly. |
| `symbolic-sum-const-f64` | `REJECTED` | `SYMBOLIC` | `n * c` differs from NumPy's pairwise `float64` sum. Counterexample: at `n = 1000`, `c = 0.1`, `np.sum(np.full(1000, 0.1))` gives `100.00000000000001` (`0x1.9000000000001p+6`), while `1000 * 0.1` gives `100.0` (`0x1.9000000000000p+6`). |
| `dict-sum-f64` | `REJECTED` | `DICTIONARY` | `bincount(codes) @ palette` differs from NumPy's pairwise `float64` sum. Counterexample: for `palette = [1.0, 1e-16, -1.0]` and `codes = [0, 2, 1, 1, 1, 1, 1, 1]`, `np.sum(palette[codes])` gives `6e-16` (`0x1.59e05f1e2674dp-51`), while `bincount @ palette` gives `6.661338147750939e-16` (`0x1.8000000000000p-51`). |
| `rle-sum-f64` | `REJECTED` | `RLE` | `np.dot(values, lengths)` differs from NumPy's pairwise `float64` sum for the same order-of-addition reason. Allowed only under explicit `inexact=True`. |
| `symbolic-min-max-empty` | `REJECTED` | `SYMBOLIC` | Empty `Constant` or `Arange` must raise `ValueError`, not return `fill_value`. |
| `alp-sum-direct` | `REJECTED` | `ALP_FLOAT` | Summing scaled integer mantissas directly instead of decoding to `float64` pairwise sum breaks bit-exactness. |

### Planner rules in `fuse.py`

1. **Register fusion beats bitpacked masks:** When a comparison feeds a single register-fused `np.where(x > c, a, b)` in one `float64` pass (0 mask bytes written), `fuse.py` keeps it register-fused. It emits `RepKind.BITMASK` only when the comparison feeds mask-accepting consumers (`&`, `|`, `^`, `~`, `any`, `all`, `count_nonzero`, `nonzero`, `x[mask]`, masked `setitem`) or is read more than once.
2. **Symbolic leaves generate values in registers:** `Constant` lowers to `LeafKind.SCALAR`, `Arange` lowers to an induction pair `(start, step)`, and `Broadcast` lowers to a stride-0 read inside `_fused.c`. No intermediate array is allocated.
3. **Compressed block leaves:** `BITPACKED_INT` operands enter fused unpack-and-compute kernels without materializing an unpacked buffer in memory.

### Evaluator dispatch in `evaluate.py`

In `_compute_one`, if `node.rep == RepKind.DENSE` and every `Node` operand has `rep == RepKind.DENSE`, execution takes the existing `compute_plain` or NumPy path unchanged. Otherwise, `_compute_one` looks up `_COMPRESSED_DISPATCH[(operation, rep_signature)]`. If no handler exists or a precondition fails (for example, `palette_exact=False` on `dict-set-ops`), it transiently materializes the non-dense operands and calls NumPy under `_Quiet`.

### Bit-exactness verification

Every compressed law is verified by `tests/test_lazy_laws.py` against plain NumPy [[3]](#ref-3). Every C or assembly kernel passes through the `judge` harness on adversarial values: quiet NaNs with payloads, signalling NaNs, `-0.0`, subnormals, infinities, empty shapes, boundary lengths (`1, 7, 8, 63, 64, 65, 1023, 1024, 1025, 4096, 4097`), and guarded/unaligned buffers.

## Cost model: avoiding the compression tax

A compressed representation pays off only when total encode and decode cost stays below the runtime saved across the $k$ consumers that read it:

$$T_{\text{enc}} + \mathbf{1}_{\text{escapes}} \cdot T_{\text{dec}} < \sum_{j=1}^{k} \left( T_{\text{dense}, j} - T_{\text{comp}, j} \right)$$

Three entry regimes determine whether the representation is used:

1. **Born compressed ($T_{\text{enc}} \le 0$):** Comparisons emitting `BITMASK`, constructors emitting `SYMBOLIC`, and `unique(return_inverse=True)` emitting `DICTIONARY` avoid writing a dense buffer. They win at $k = 1$ whenever consumers stay in the compressed domain. If the result escapes dense, it wins once saved reads exceed $T_{\text{dec}}$. At 16M elements, `np.unpackbits` takes 0.80 ms on Apple M1 Pro and 0.40 ms on Intel Core i5-14600KF, while one packed `&` saves 0.79 ms on M1 Pro and 1.21 ms on i5-14600KF. That breaks even at $k \ge 1$ on x86-64 and $k \ge 2$ on ARM64.
2. **Arrives compressed ($T_{\text{enc}} = 0$):** Zero-copy ingestion from Arrow or Parquet buffers (`from_arrow` / `from_compressed`) pays no encode tax and stays compressed until an unsupported operation or `.gather()`.
3. **Compress-on-the-fly from dense ($T_{\text{enc}} > 0$):** **Disabled by default.** The layer never speculatively compresses a single-read dense `ndarray`. Opt-in encoding (or planner-triggered encoding with reuse $k \ge k^*$) uses a fast prefix probe over the first 1,024–4,096 elements (<5 µs), as in BtrBlocks [[4]](#ref-4), before touching the rest of the array.

| Representation | Size floor | Distribution threshold | Minimum reuse $k^*$ (if $T_{\text{enc}} > 0$) |
|---|---|---|---|
| `BITMASK` | `N >= 32_768` (matches `AT_ONCE_BELOW`) | Any boolean array | Born compressed only; do not pack dense masks for 1 read |
| `SYMBOLIC` | `nbytes >= 32_768` (4,096 `float64`s) | Constructor or broadcast | Born compressed ($T_{\text{enc}} \le 0$) |
| `DICTIONARY` | `N >= 32_768` | `\|D\| <= 65_536` (prefer `<= 256` for `uint8`), `\|D\| / N <= 0.05` | Opt-in, or $k \ge 3$ (or 1 transcendental ufunc such as `exp`/`log`) |
| `RLE` | `N >= 32_768` | `R / N <= 0.10` (mean run length >= 10) | Opt-in, or $k \ge 2$ |
| `BITPACKED_INT` | `N >= 32_768` | Bit width `w <= 24` (ratio >= 2.67x) | Opt-in, or $k \ge 3$ scans |
| `ALP_FLOAT` | `N >= 32_768` | Exception rate <= 5%, ratio >= 2.5x | Opt-in, or $k \ge 4$ scans (never on 1-read scientific floats) |

Concrete example (winning): in `(x > lo) & (x < hi) -> np.count_nonzero`, the comparisons emit 2 MB `BITMASK`s instead of 16 MB byte arrays ($T_{\text{enc}} \le 0$), the result is a scalar ($T_{\text{dec}} = 0$), and every step saves 8x memory traffic.

Concrete example (rejected): calling `np.sum(a)` once on a freshly loaded dense 16M `int64` array must stay dense. Scanning 128 MB to bitpack `a` before summing it reads and writes more bytes than a single streaming `sum`.

## Workload survey and native hardware ceilings

### Native hardware baselines

Both machines were measured natively with NumPy 2.5.5 on a single core (x86-64 pinned with `taskset -c 0`):

| Metric | Apple M1 Pro (ARM64, macOS, Py 3.13) | Intel Core i5-14600KF (x86-64, Linux, Py 3.14) |
|---|---:|---:|
| Cache hierarchy (L1d / L2 / L3) | 128 KiB / 12 MiB / — | 48 KiB / 2 MiB / 24 MiB |
| 128 MiB `f64` `hotkernels sum_f64` (read) | 2.20 ms (**58.2 GB/s**) | 4.32 ms (**29.6 GB/s**) |
| 128 MiB `f64` NumPy `sum` (read) | 3.07 ms (43.7 GB/s) | 5.46 ms (24.6 GB/s) |
| 128 MiB `f64` copy (256 MiB R+W) | 3.03 ms (**88.7 GB/s**) | 6.14 ms (**43.7 GB/s**) |
| 128 MiB `f64` add (384 MiB 2R+W) | 5.81 ms (**69.3 GB/s**) | 10.00 ms (**40.2 GB/s**) |
| L2 copy (2 MiB ARM64 / 1 MiB x86-64) | 34.9 µs (**120.1 GB/s**) | 20.3 µs (**103.5 GB/s**) |

Single-core DRAM read bandwidth on the Apple M1 Pro (58.2 GB/s) is about 2.0x that of one i5-14600KF P-core (29.6 GB/s). DRAM-bandwidth-bound compression wins therefore have more headroom on x86-64 single-core. Both architectures also gain sharply when a compressed array shrinks into L2 (12 MiB on M1 Pro) or L3 (24 MiB on i5-14600KF).

### Existing scientific corpus (`prototypes/lazy/programs/`, `large` size)

All 42 available programs (32 eager corpus + 10 codebase programs) were traced through `graph.observer` with `fuse.enable()` and `array.at_once_below(0)`. Programs with no meaningful mask, symbolic, repeat, or narrow-`int64` traffic are omitted from the table below.

| Program | Total MB | Bool MB (unfused) | Symbolic MB (main sources) | Narrow `int64` MB | Notes and M1 Pro baseline (eager / lazy+fuse) |
|---|---:|---:|---:|---:|---|
| `azimint_naive` | 611.2 | **600.0** (600.0) | 0.01 | 0.0 | 98.2% bool: 200 bins × 1M `(r1 <= r) & (r < r2)` + `data[mask]` at ~0.5% selectivity (72.6% of 64-bit words zero). 179.36 ms / 58.75 ms. |
| `local_maxima` | 48.1 | 47.05 (47.05) | 0.0 | 0.0 | **Not a target:** 360-element `(3, 4, 5, 6)` array inside 129,600 scalar `setitem` calls (below `AT_ONCE_BELOW`). |
| `mandelbrot2` | 1,319.0 | **43.7** (43.7) | **50.6** (`zeros` 36.1, `mgrid` 14.4) | **51.4 / 51.4** | Mask `I` and `~I` reused **7 times** per step in `Xi[I]`, `Yi[I]`, `Z[I]`, `C[I]`; 11-bit coordinates. 165.75 ms / 145.59 ms. |
| `mandelbrot1` | 1,106.9 | **33.4** (33.4) | 5.3 (`zeros`) | 1.8 / 1.8 | `less` feeding masked `setitem`. |
| `dlfs_convnet` | 14,157.5 | **33.0** (33.0) | **751.8** (`zeros` 717.1, `arange` 27.7, `zeros_like` 6.9) | 13.8 / 13.8 | ReLU `less_equal` masks feeding `setitem`; 5.3% symbolic. 610.43 ms / 528.17 ms. |
| `perlin_noise` | 14,033.9 | 0.0 | **369.1** (`mgrid` 335.5, `zeros` 33.6) + **190.1** `.repeat()` | 0.0 | 559.2 MB combined symbolic + constant-run 2D gradient repeat. 1,123.66 ms / 214.81 ms. |
| `speech_mfcc` | 522.3 | 0.3 | **115.4** (`np.tile` 115.2) | 38.4 / 115.2 | **22.1%** symbolic (`np.tile`). 43.28 ms / 43.12 ms. |
| `prysm_zernike` | 2,291.2 | 1.05 (1.05) | **134.2** (`ones_like` 67.1, `zeros` 67.1) | 0.0 | 5.9% symbolic. 266.16 ms / 241.64 ms. |
| `veros_tke` | 2,919.9 | 11.5 (11.5) | **121.8** (`zeros_like` 93.5, `zeros` 28.3) | 0.0 | 4.2% symbolic; unfused `where`/`multiply`/`bitwise_and` masks. |
| `veros_isoneutral` | 6,132.9 | 0.0 | **103.9** (`zeros_like` 95.2, `ones_like` 8.7) | 0.0 | 1.7% symbolic. |
| `mpl_hillshade` | 2,986.5 | 33.6 (16.8) | 100.7 (`np.empty`) | 33.6 / 33.6 | Half of bool traffic already fused into `where`; remaining 16.8 MB feeds `setitem`. |
| `skimage_delta_e` | 1,680.7 | **32.5** (32.5) | 0.0 | 0.0 | `invert`, `greater`, `less` feeding `setitem` and `where`. |
| `hdiff` | 3,481.4 | 21.1 (**0.0**) | 0.0 | 0.0 | **100% of bool bytes already fused away** into `where`. Validates register-fusion priority. |
| `flame` | 552.3 | 12.6 (12.6) | 20.7 (`zeros_like`/`zeros`) | 6.3 / 6.3 | Mixed masks and symbolic constructors. |
| `astropy_models` | 1,686.1 | 0.0 | 25.2 (`mgrid` 16.8, `zeros` 8.4) | 33.6 / 33.6 | Modest symbolic grid and coordinate arrays. |
| `particle_filter` | 2,342.7 | 4.0 (4.0) | 31.2 (`zeros` 16.0, `arange` 15.2) | 0.8 / 0.8 | Small symbolic and mask share. |
| `pvlib_solar` | 21,190.1 | 6.3 (6.3) | 16.8 (`np.empty`) | 0.0 | Overwhelmingly dense transcendental `float64`; serves as dense regression guard. |

Library-delegated programs (`pandas_sales`, `pandas_filter`, and `skimage_pipeline`) record 0 MB inside `LazyArray` because pandas and scikit-image call real NumPy internally. The PDE and scientific corpus contains almost no true categorical/dictionary columns or decimal-rounded `float64` columns. Follow-up subtasks #596 and #597 therefore need standalone lazy tabular benchmarks.

### Representative tabular benchmark schema and native rooflines ($N = 16\text{M}$)

`delivery/apps/pandas_sales.py` defines seven realistic columns that map directly onto every compressed representation:

- `time` (sorted seconds since epoch) → ~8-bit delta `BITPACKED_INT`
- `store` (200 stores) → 8-bit FOR `BITPACKED_INT` or `uint8` `DICTIONARY`
- `category` (30 categories) → `uint8` `DICTIONARY`
- `customer` (`0..400K`) → 19-bit FOR `BITPACKED_INT`
- `quantity` (`-1..7`) → 4-bit FOR `BITPACKED_INT` or `uint8` `DICTIONARY`
- `discount` (71 values, 2 decimals) → `uint8` `DICTIONARY` or 7-bit `ALP_FLOAT`
- `price` (2-decimal `float64`) → ~16-bit `ALP_FLOAT`
- Filter `(quantity > 0) & (price <= 900.0)` → 1-bit `BITMASK`

The table below measures $N = 16\text{M}$ elements (128 MB `float64`/`int64`, 16 MB dense `bool`, 2 MB packed `BITMASK`) natively on both architectures, comparing plain NumPy, `hotkernels.install()` (where hooked), and the compressed proxy or DRAM roofline:

| Operation ($N = 16\text{M}$) | M1 Pro NumPy | M1 Pro `install()` | M1 Pro compressed / roofline | i5-14600KF NumPy | i5-14600KF `install()` | i5-14600KF compressed / roofline |
|---|---:|---:|---:|---:|---:|---:|
| `m1 & m2` (16 MB → 2 MB) | 0.86 ms | — | 0.07 ms (**12.3x**) | 1.29 ms | — | 0.08 ms (**16.1x**) |
| `any(all-False)` | 0.24 ms | — | 0.03 ms (**8.0x**) | 0.15 ms | — | 0.03 ms (**5.0x**) |
| `count_nonzero(m50)` / `sum(m50)` | 0.57 / 3.29 ms | — | ~0.03–0.04 ms (**14x–100x**) | 0.40 / 3.34 ms | — | ~0.03–0.04 ms (**10x–110x**) |
| `flatnonzero(m5)` (5% sel) | 13.67 ms | 1.09 ms | ~0.35–0.45 ms (~**2.5x–3.1x** vs `hk`) | 10.85 ms | 0.90 ms | ~0.26–0.36 ms (~**2.5x–3.5x** vs `hk`) |
| `x[m5]` (5% sel, uniform) | 14.27 ms | 2.75 ms | ~2.0–2.5 ms (~**1.1x–1.4x** vs `hk`) | 15.06 ms | 5.11 ms | ~3.6–4.6 ms (~**1.1x–1.4x** vs `hk`) |
| `np.packbits` / `np.unpackbits` cost | 0.49 / 0.80 ms | — | — | 0.33 / 0.40 ms | — | — |
| `x + np.arange(N, f64)` | 9.58 ms | — | ~3.03 ms (**3.2x**) | 32.57 ms | — | ~6.14 ms (**5.3x**) |
| `np.zeros(N).sum()` | 4.08 ms | — | <0.005 ms (**>800x**) | 2.23 ms | — | <0.005 ms (**>400x**) |
| Dict `exp(x) * 2 + 1` (`\|D\| = 64`) | 101.98 ms | — | 1.3 µs (**>78,000x**); 19.05 ms mat. (**5.4x**) | 76.05 ms | — | 1.1 µs (**>69,000x**); 32.49 ms mat. (**2.3x**) |
| Dict `unique` (`\|D\| = 64`) | 200.54 ms | — | <10 µs (**>20,000x**) | 64.45 ms | — | <10 µs (**>6,000x**) |
| Dict `bincount(u8) @ pal` (non-exact `f64`) | 3.06 ms | 2.20 ms (`sum_f64`) | 3.70 ms (**0.59x vs `hk`!**) | 5.29 ms | 4.32 ms (`sum_f64`) | 3.39 ms (**1.27x vs `hk`**) |
| RLE `sum` (`R = 16K`, `int64`) | 2.96 ms | — | 9.3 µs (**318x**) | 5.17 ms | — | 5.7 µs (**907x**) |
| RLE `cumsum` (`R = 16K`) | 56.25 ms | — | <0.1 ms (**>560x**) | 35.11 ms | — | <0.1 ms (**>350x**) |
| Narrow `i64` `sum` (128 MB) | 2.15 ms | — | `sum_u8`: 0.27 ms (**8.0x**) | 5.02 ms | — | `sum_u8`: 0.16 ms (**31.4x**, in L3) |
| Narrow `i64` `argmax` / `> c` | 2.70 / 2.34 ms | 2.03 ms (`cnz`) | 8/12/16/20-bit: **8.0x/5.3x/4.0x/3.2x** DRAM | 5.68 / 5.36 ms | 4.55 ms (`cnz`) | 8/12/16/20-bit: **8.0x/5.3x/4.0x/3.2x** DRAM |

Key findings from the measurements:

- **Uniform 5% `x[m5]` vs sparse masks:** At uniform 5% selectivity, packed `compress` reads 8x less mask but still reads almost every 64-byte cache line of `x`, capping gains around 1.1x–1.4x over `hotkernels` (consistent with [polars-design.md](polars-design.md)). At <= 0.5% selectivity (like `azimint_naive`, where 72.6% of 64-bit mask words are zero) or clustered masks, skipping zero words skips cache lines of `x` and opens 2x–8x gains.
- **Negative finding on `bincount(u8) @ pal`:** On Apple M1 Pro, `hotkernels bincount_u8 @ pal` takes 3.70 ms while `hotkernels sum_f64` takes 2.20 ms (**0.59x — slower**). Random 256-bin scatter-add runs around 4.3 GB/s versus 58.2 GB/s streaming `fadd`. On x86-64 it is only 1.27x vs `sum_f64` and 1.48x vs dense `int64` `sum`. Combined with the `dict-sum-f64` bit-exactness counterexample, #596 should not use `bincount @ pal` for default `float64` sums; for `int64` sums it should cache counts across reused queries or use register-only accumulators when `|D| <= 16`.
- **NumPy widens narrow integers:** Plain NumPy `sum(u16)` (2.94 ms) and `sum(u8)` (3.05 ms) are slower than `sum(i64)` (2.15 ms) on M1 Pro because NumPy widens elements. `hotkernels sum_u8` reaches 0.27 ms on M1 Pro and 0.16 ms on i5-14600KF (where 16 MB fits inside the 24 MiB L3 cache). That confirms fused in-register assembly kernels are required for #597.
- **ALP float headroom:** A 16-bit ALP block with 1% exceptions shrinks 128 MB `float64` to ~34 MB (3.76x DRAM roofline). Single-core decode stays below DRAM read bandwidth on both CPUs, but multi-core M1 Pro bandwidth saturation and exception patching can erase the margin, justifying a strict time-boxed spike.

## Target benchmarks and go/no-go thresholds

| Subtask | Target benchmarks | Go threshold (both ARM64 and x86-64) | No-go / fallback rule |
|---|---|---|---|
| **#594 `BITMASK`** | `azimint_naive`, `mandelbrot2`, `dlfs_convnet` (ReLU), plus 16M predicate chain `(x > lo) & (x < hi) & (y > 0) -> count_nonzero / nonzero / x[m]` at 0.5%, 5%, 50% selectivity | >= 1.5x on `azimint_naive` over `fuse.enable()`, >= 4.0x on 16M chained bitwise/count pipelines, >= 2.0x on sparse `nonzero` (<= 5%), <= 2% regression on dense mask-free workloads (`veros_eos`, `pvlib_solar`, `hdiff`), 100% bit-exact `.gather()`. | Keep register fusion for single-use `where(cmp, a, b)` (like `hdiff`). |
| **#595 `SYMBOLIC`** | `perlin_noise`, `speech_mfcc`, `dlfs_convnet`, `prysm_zernike`, `veros_tke`, plus 16M `x + np.arange(N)` and `np.full` / `np.broadcast_to` pipelines | >= 2.0x on 16M `x + np.arange(N)`, >= 1.10x runtime and >= 15% peak-RSS reduction on at least two corpus programs, zero dense regression, all shortcuts registered in `laws.py`. | Exclude `symbolic-sum-const-f64` from default bit-exact mode. |
| **#596 `DICTIONARY` and `RLE`** | New lazy tabular suite mirroring `delivery/apps/pandas_sales.py` (2M–16M rows) plus `perlin_noise` `.repeat()` | >= 5.0x on dictionary palette ufuncs (even including materialization for transcendental chains) and `unique`/`isin`; >= 10.0x on RLE reductions/scans at `R / N <= 0.01`; < 5% fallback overhead when `\|D\| / N > 0.05` or `R / N > 0.10`. | Drop `bincount @ pal` for `sum` where it is < 1.2x vs dense `hotkernels`, unless counts are reused or `\|D\| <= 16` register accumulation wins. |
| **#597a `BITPACKED_INT`** | 16M narrow `int64` (`8, 12, 16, 20` bits) `sum`, `argmin`, `argmax`, comparison emitting `BITMASK`, `clip`, `searchsorted` (modeling `pandas_sales` and `mandelbrot2`) | Fused bitpacked kernels beat dense `hotkernels` by >= 2.0x at 8–16 bits and >= 1.5x at 20 bits at 16M DRAM-resident elements, 100% bit-exact. | Fall back to dense when block bit width `w > 24`. |
| **#597b `ALP_FLOAT` spike** | 16M decimal `float64` (`price` 2-decimal, sensor 3-decimal, 0% and 2% exceptions) fused unpack + `sum`/`argmax`/comparison, 1-thread and 4-thread | >= 1.5x single-core AND >= 1.3x at `threads=4` over dense `hotkernels` on **both** ARM64 and x86-64, bit-exact pairwise `float64` output. | If exception patching or multi-core M1 Pro bandwidth drops fused ALP below 1.3x, close as **No-Go** and keep `float64` dense (or `DICTIONARY`/`RLE` when low-cardinality). |

## Native measurements: bitpacked boolean masks (#594)

All numbers below come from `uv run --group apps --group codebases python -m prototypes.lazy.programs.bitmask_bench` on two native hosts (best of 5 rounds). Every workload checks bit-exact equality against eager NumPy before timing:

- **ARM64:** Apple M1 Pro, Python 3.13.12, NumPy 2.5.5 (`hotkernels`: 112 of 112 hooks).
- **x86-64:** Intel Core i5-14600KF pinned to one P-core (`taskset -c 0`), Python 3.14.10 (`hotkernels`: 106 of 106 hooks).

`Dense ms` runs `fuse.enable(bitmasks=False)`, which installs `hotkernels`. `Packed ms` runs `fuse.enable(bitmasks=True)` with 1-bit `Bitmask` intermediates and native SIMD kernels (ARM64 NEON or x86-64 AVX2/BMI2/POPCNT).

### Microbenchmarks at 16,000,000 elements

| Workload | M1 Pro NumPy ms | M1 Pro Dense ms | M1 Pro Packed ms | M1 Pro vs Dense | i5-14600KF NumPy ms | i5-14600KF Dense ms | i5-14600KF Packed ms | i5-14600KF vs Dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `range_and_count` | 18.378 | 9.348 | 5.179 | **1.80x** | 21.939 | 18.453 | 9.394 | **1.96x** |
| `bit_chain_count` | 26.234 | 15.288 | 10.427 | **1.47x** | 38.067 | 29.794 | 18.849 | **1.58x** |
| `mask_chain_count` (pre-built masks) | 4.544 | 4.909 | 0.546 | **9.00x** | 12.290 | 9.403 | 0.656 | **14.32x** |
| `chain_any` | 11.684 | 5.779 | 4.706 | **1.23x** | 14.935 | 11.775 | 9.107 | **1.29x** |
| `cmp_sum` | 14.727 | 5.984 | 2.879 | **2.08x** | 18.409 | 11.820 | 4.801 | **2.46x** |
| `nonzero_0p5` (0.5% sel.) | 9.493 | 3.005 | 2.707 | **1.11x** | 6.952 | 5.622 | 4.664 | **1.21x** |
| `nonzero_5` (5% sel.) | 19.173 | 3.470 | 3.519 | 0.99x | 15.556 | 5.875 | 5.263 | **1.12x** |
| `nonzero_50` (50% sel.) | 16.604 | 4.898 | 4.414 | **1.11x** | 16.664 | 9.500 | 8.870 | **1.07x** |
| `mask_nonzero_0p5` (pre-built mask) | 4.043 | 0.672 | 0.368 | **1.83x** | 2.169 | 0.533 | 0.284 | **1.88x** |
| `mask_nonzero_5` (pre-built mask) | 13.665 | 1.088 | 1.188 | 0.92x | 10.677 | 0.960 | 0.818 | **1.17x** |
| `compress_0p5` (0.5% sel.) | 12.594 | 5.773 | 3.546 | **1.63x** | 9.459 | 6.513 | 5.410 | **1.20x** |
| `compress_5` (5% sel.) | 19.727 | 5.295 | 4.700 | **1.13x** | 19.852 | 9.888 | 9.085 | **1.09x** |
| `compress_50` (50% sel.) | 80.271 | 6.690 | 8.175 | 0.82x | 63.844 | 12.810 | 13.723 | 0.93x |
| `mask_compress_0p5` (pre-built mask) | 7.362 | 3.466 | 0.884 | **3.92x** | 3.357 | 1.735 | 0.843 | **2.06x** |
| `where_f64` | 19.073 | 11.505 | 9.867 | **1.17x** | 57.536 | 21.183 | 18.139 | **1.17x** |
| `maskfill_f64` | 21.436 | 8.122 | 10.889 | 0.75x | 30.974 | 15.614 | 22.116 | 0.71x |

### Corpus targets and dense mask-free guards (`large` size)

| Program | Role | M1 Pro NumPy ms | M1 Pro Dense ms | M1 Pro Packed ms | M1 Pro vs Dense | i5-14600KF NumPy ms | i5-14600KF Dense ms | i5-14600KF Packed ms | i5-14600KF vs Dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `azimint_naive` | target | 174.41 | 105.44 | 77.78 | **1.36x** | 56.44 | 41.02 | 66.62 | 0.62x |
| `mandelbrot2` | target | 166.31 | 142.12 | 151.03 | 0.94x | 135.96 | 127.17 | 147.66 | 0.86x |
| `dlfs_convnet` | target | 622.29 | 603.66 | 560.19 | **1.08x** | 822.56 | 695.66 | 696.95 | 1.00x |
| `veros_eos` | guard | 124.06 | 74.99 | 74.27 | 1.01x | 250.18 | 95.70 | 95.95 | 1.00x |
| `pvlib_solar` | guard | 2033.76 | 1813.59 | 1847.23 | 0.98x | 2881.47 | 2237.15 | 2237.62 | 1.00x |
| `hdiff` | guard | 73.53 | 33.68 | 31.19 | **1.08x** | 260.55 | 62.68 | 65.69 | 0.95x |
| `cavity_flow` | guard | 176.41 | 62.23 | 64.49 | 0.97x | 210.82 | 60.05 | 60.52 | 0.99x |

### What changed in the building

- **Chained bitwise/count pipeline (`mask_chain_count`):** 0.546 ms on M1 Pro (**9.00x** vs `hotkernels`, **8.33x** vs NumPy) and 0.656 ms on i5-14600KF (**14.32x** vs `hotkernels`, **18.72x** vs NumPy), well above the 4.0x threshold on both architectures.
- **Sparse `nonzero`:** Pre-built `mask_nonzero_0p5` reaches **11.00x** vs NumPy (**1.83x** vs `hotkernels`) on M1 Pro and **7.64x** vs NumPy (**1.88x** vs `hotkernels`) on i5-14600KF. Pre-built `mask_nonzero_5` reaches **11.50x** vs NumPy (**0.92x** vs `hotkernels`) on M1 Pro and **13.05x** vs NumPy (**1.17x** vs `hotkernels`) on i5-14600KF.
- **Sparse `compress`:** Pre-built `mask_compress_0p5` reaches **3.92x** vs `hotkernels` on M1 Pro and **2.06x** vs `hotkernels` on i5-14600KF; end-to-end `compress_0p5` reaches **1.63x** and **1.20x** vs `hotkernels`.
- **Unsigned IEEE-754 interval fast path:** For strictly positive finite `float64` bounds, ARM64 NEON `bm_cmp_range_f64` uses 2-op integer range math (`sub` + unsigned compare), which is bit-exact for all $2^{64}$ IEEE-754 bit patterns including `-0.0`, `±inf`, and NaNs. On 1,000 × 200K `f64` positive bins this runs at 61.9 GB/s (25.86 ms vs 35.82 ms with FP compares).
- **`bm_compress` tail-zero bounds fix:** Linux glibc malloc caught a buffer overflow in `DEFINE_COMPRESS` when a word with more than 16 set bits ended in zero bits. Stopping the loop at `64 - __builtin_clzll(bits)` prevents any write past the output array on all architectures.
- **`azimint_naive` overhead:** At `corpus.LARGE` (`N = 200,000 × 1,000` bins), `res[i] = values_r12.mean()` triggers 1,000 per-bin `compute()` calls. Pure C range+compress takes ~32 ms on M1 Pro versus ~58 ms in `hotkernels`, while Python planning and dispatch add ~35 ms fixed overhead. On i5-14600KF, 1.6 MB arrays stay inside L2/L3 cache so that fixed per-bin Python overhead dominates (`66.62 ms` packed vs `41.02 ms` dense). Routing `Bitmask` and dynamic-length compaction loops through PEP 523 loop replay removes that per-bin Python overhead; see [lazy-replay-bitmask-design.md](lazy-replay-bitmask-design.md).
- **Dense mask-free guards:** `_plan_bitmasks` exits on the first pass when a graph has no boolean or `BITMASK` node. All guards stay flat on i5-14600KF (`veros_eos` 1.00x, `pvlib_solar` 1.00x, `cavity_flow` 0.99x, `hdiff` 0.95x) and M1 Pro (`1.01x`, `0.98x`, `0.97x`, `1.08x`).

## Native measurements: symbolic arrays (#595)

All numbers below come from `uv run --group apps --group codebases python -m prototypes.lazy.programs.symbolic_bench` on the same two native hosts (best of 5 rounds). Every microbenchmark checks bit-exact equality against eager NumPy before timing, and every corpus `(program, mode)` runs in its own subprocess for isolated peak RSS:

- **ARM64:** Apple M1 Pro, Python 3.13.12, NumPy 2.5.5 (`hotkernels`: 112 of 112 hooks).
- **x86-64:** Intel Core i5-14600KF pinned to one P-core (`taskset -c 0`), Python 3.14.10 (`hotkernels`: 106 of 106 hooks).

`Dense ms` runs `fuse.enable(symbolic=False, bitmasks=True)`. `Sym ms` runs `fuse.enable(symbolic=True, bitmasks=True)`.

### Microbenchmarks at 16,000,000 elements

| Workload | M1 Pro NumPy ms | M1 Pro Dense ms | M1 Pro Sym ms | M1 Pro vs Dense | M1 Pro vs NumPy | i5-14600KF NumPy ms | i5-14600KF Dense ms | i5-14600KF Sym ms | i5-14600KF vs Dense | i5-14600KF vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `x + arange(N, f64)` | 11.610 | 9.805 | 8.653 | **1.13x** | **1.34x** | 32.088 | 16.874 | 10.355 | **1.63x** | **3.10x** |
| `x * full(N, 0.5) + y` | 11.237 | 10.696 | 5.113 | **2.09x** | **2.20x** | 49.026 | 21.252 | 12.737 | **1.67x** | **3.85x** |
| `zeros(N).sum()` | 4.106 | 3.622 | 0.015 | **241.47x** | **273.73x** | 2.205 | 6.531 | 0.017 | **391.29x** | **132.13x** |
| `arange(N, i64).sum()` | 4.893 | 4.436 | 0.015 | **287.74x** | **317.38x** | 16.496 | 11.962 | 0.019 | **637.15x** | **878.64x** |
| `x + broadcast_to(1K)` | 8.880 | 7.758 | 7.442 | **1.04x** | **1.19x** | 29.633 | 20.446 | 20.236 | 1.01x | **1.46x** |
| `x + repeat(1K, 16K)` | 9.942 | 10.265 | 3.313 | **3.10x** | **3.00x** | 29.837 | 20.661 | 10.068 | **2.05x** | **2.96x** |

### Corpus targets and dense guards (`large` size)

| Program | Role | M1 Pro NumPy ms | M1 Pro Dense ms | M1 Pro Sym ms | M1 Pro vs Dense | M1 Pro RSS (MB) | i5-14600KF NumPy ms | i5-14600KF Dense ms | i5-14600KF Sym ms | i5-14600KF vs Dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perlin_noise` | target | 1176.61 | 228.49 | 226.67 | 1.01x | 1424.7 → 1424.8 | 2429.10 | 360.79 | 361.44 | 1.00x |
| `speech_mfcc` | target | 43.33 | 49.08 | 50.49 | 0.97x | 334.4 → 334.7 | 72.71 | 55.77 | 59.51 | 0.94x |
| `dlfs_convnet` | target | 697.43 | 555.70 | 605.07 | 0.92x | 230.8 → 234.8 | 818.73 | 695.32 | 762.45 | 0.91x |
| `prysm_zernike` | target | 286.11 | 257.41 | 248.51 | **1.04x** | 1113.1 → 1088.1 | 424.11 | 317.53 | 313.70 | 1.01x |
| `veros_tke` | target | 105.24 | 94.39 | 103.63 | 0.91x | 822.3 → 841.6 | 212.71 | 153.75 | 156.44 | 0.98x |
| `veros_eos` | guard | 144.63 | 80.34 | 73.52 | **1.09x** | 555.6 → 554.2 | 328.96 | 96.10 | 96.07 | 1.00x |
| `pvlib_solar` | guard | 2209.81 | 1895.09 | 1910.37 | 0.99x | 559.4 → 560.4 | 2894.84 | 2229.21 | 2230.82 | 1.00x |
| `hdiff` | guard | 77.78 | 30.71 | 30.42 | 1.01x | 800.0 → 800.3 | 525.36 | 126.26 | 124.76 | 1.01x |

### What changed in the building (symbolic arrays)

- **Zero-byte `Constant` scalar fusion and O(1) reductions:** `x * full(N, 0.5) + y` lowers `Constant` to `LeafKind.SCALAR` inside `fuse_add_scaled_f64`, cutting runtime by **2.09x** on M1 Pro (**2.20x** vs NumPy) and **1.67x** on i5-14600KF (**3.85x** vs NumPy). Exact O(1) reductions reach **241.5x / 391.3x** on `zeros(N).sum()` and **287.7x / 637.2x** on `arange(N, i64).sum()`.
- **Zero-alloc `repeat` and `arange` SIMD kernels:** `x + repeat(1K, 16K)` reaches **3.10x** on M1 Pro and **2.05x** on i5-14600KF. `x + arange(N, f64)` reaches **1.63x** vs dense fusion (**3.10x** vs NumPy) on i5-14600KF and **1.13x** (**1.34x** vs NumPy) on M1 Pro; the M1 Pro gap vs the 3.0 ms copy roofline comes from `PyArray_SimpleNew` page-faulting a fresh 128 MiB buffer on each call (`raw _fused` runs ~9.5 ms single-threaded).
- **Exact `np.arange` float64 rounding guard:** On non-power-of-two decimal steps (e.g., `step=0.1`), NumPy's `np.arange` computes `delta = (start + step) - start` (`0.09999999999999998`), which differs from `step` (`0.1`) at index 3+. `Arange` caches `f64_delta` and runs the SIMD kernel only when `f64_delta == step`, falling back to NumPy's exact bits otherwise.
- **Dense regression guards:** `veros_eos` (`1.09x` / `1.00x`), `pvlib_solar` (`0.99x` / `1.00x`), and `hdiff` (`1.01x` / `1.01x`) remain flat on both architectures. On `dlfs_convnet` (`0.92x` / `0.91x`), calling `_has_symbolic_operand` + Python `_find_python` fallback for nodes holding `zeros` adds planning overhead because `zeros` buffers are written into in place and immediately materialize.
- **Refcount safety in `fuse.find()`:** Scanning `todo` directly inside `find()` left `Node` loop variables alive when `held_among` ran `sys.getrefcount`. Moving the check into `_has_symbolic_operand(todo)` restored all 1,862 lazy tests to green.

## Native measurements: dictionary and RLE (#596)

All numbers below come from `uv run python -m prototypes.lazy.programs.tabular_bench` on the same two native hosts at `N = 16,000,000` (best of 5 rounds), modeling `delivery/apps/pandas_sales.py` columns (`category` `|D|=30`, `store` `|D|=200`, `quantity` `|D|=9`) plus RLE (`R = 16,000`, `R / N = 0.001`) and high-cardinality/run-count fallback probes. The `dict isin` and first `dict int64 sum` rows were measured again when their kernels were replaced, best of 3 rounds:

- **ARM64:** Apple M1 Pro, Python 3.13.12, NumPy 2.5.5 (`hotkernels`: 112 of 112 hooks).
- **x86-64:** Intel Core i5-14600KF pinned to one P-core (`taskset -c 0`), Python 3.14.10 (`hotkernels`: 106 of 106 hooks).

| Workload (`N = 16M`) | M1 Pro NumPy ms | M1 Pro Comp ms | M1 Pro Speedup | i5-14600KF NumPy ms | i5-14600KF Comp ms | i5-14600KF Speedup | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `dict exp(x)*2+1` (unmat, `\|D\|=30`) | 43.598 | 0.001 | **40,257x** | 57.016 | 0.001 | **48,483x** | palette only |
| `dict exp(x)*2+1` (mat, `\|D\|=30`) | 43.603 | 4.018 | **10.85x** | 57.261 | 8.138 | **7.04x** | includes materialize |
| `dict unique` (`\|D\|=30`) | 171.232 | 0.007 | **24,033x** | 49.095 | 0.008 | **6,285x** | O(`\|D\|`) sorted |
| `dict isin` (`\|D\|=30`, → bitmask) | 17.913 | 0.492 | **36.40x** | 39.096 | 0.611 | **64.03x** | palette + bitmask |
| `dict int64 sum` (`\|D\|=9`, first) | 3.256 | 0.416 | **7.82x** | 6.213 | 0.319 | **19.45x** | byte shuffle |
| `dict int64 sum` (`\|D\|=200`, cached) | 2.910 | 0.014 | **210.36x** | 4.925 | 0.016 | **301.79x** | cached bincount |
| `rle sum` (`int64`, `R/N=0.001`) | 2.279 | 0.035 | **65.27x** | 4.977 | 0.037 | **133.37x** | O(`R`) |
| `rle min+max` (`R/N=0.001`) | 4.604 | 0.025 | **181.74x** | 9.460 | 0.026 | **370.89x** | O(`R`) |
| `rle unique` (`R/N=0.001`) | 6.876 | 0.013 | **520.62x** | 10.286 | 0.012 | **872.40x** | O(`R log R`) |
| `rle cumsum` (unmat, `R/N=0.001`) | 3.188 | 0.001 | **5,881x** | 7.647 | 0.001 | **14,678x** | `RLELinear` O(`R`) |
| `rle cumsum` (mat, `R/N=0.001`) | 3.168 | 2.368 | **1.34x** | 7.639 | 7.895 | 0.97x | includes linear fill |
| `encode_dictionary` (high card) | — | 0.004 | — | — | 0.003 | — | prefix probe reject |
| `encode_rle` (high runs) | — | 0.003 | — | — | 0.003 | — | prefix probe reject |

### What changed in the building (dictionary and RLE)

- **Palette ufuncs and set ops beat the 5.0x threshold on both CPUs:** Materialized `dict exp(x)*2+1` hits **10.85x** on M1 Pro and **7.04x** on i5-14600KF (unmaterialized **>40,000x**). `dict unique` hits **24,033x / 6,285x**, and `dict isin` emitting a `Bitmask` hits **36.4x / 64.0x** with the SIMD mask kernels of [compression-models-design.md](compression-models-design.md#1-simd-kernels-on-dictionary-codes).
- **RLE reductions clear 10x by a wide margin:** At `R/N = 0.001`, `rle sum` hits **65.3x / 133.4x**, `rle min+max` **181.7x / 370.9x**, `rle unique` **520.6x / 872.4x**, and unmaterialized `RLELinear` `cumsum` **5,881x / 14,678x**.
- **`dict int64 sum` is one pass or none:** With `uint8` codes and at most 16 `int64` palette entries that span at most 255, a byte shuffle sums the codes in one pass, **7.8x** NumPy on Apple M1 Pro and **19.5x** on i5-14600KF. Any other palette counts its codes once (4.8 ms and 4.1 ms, against 2.8 ms and 5.8 ms for the dense sum), and every later `sum` uses the cached counts (**210.4x / 301.8x**). Float64 dictionary and RLE sums stay rejected under default bit-exact mode (`dict-sum-f64`, `rle-sum-f64`).
- **Prefix probe rejection takes 3–4 µs:** Scaling the `encode_dictionary` probe cap by `probe_n * max_ratio` (with a 4x margin for sampling variance) rejects 16M high-cardinality `float64` arrays in **0.003–0.004 ms** with zero full-array pass.
- **Bit-exact `np.unique` signed-zero guard:** NumPy's `np.unique` retains the sign of the first `-0.0`/`+0.0` encountered in sort order. Unsorted float dictionary palettes fall back to dense NumPy on `np.unique` to preserve exact `-0.0` sign bits.

## Native measurements: bitpacked integers and ALP spike (#597)

All numbers below come from `prototypes/lazy/programs/bitpacked_bench.py` and `prototypes/lazy/programs/alp_spike.py` at `N = 16,000,000` (best of 5 rounds) on the same two native hosts:

- **ARM64:** Apple M1 Pro, Python 3.13.12, NumPy 2.5.5 (`hotkernels`: 112 of 112 hooks).
- **x86-64:** Intel Core i5-14600KF pinned to one P-core (`taskset -c 0`) for single-core runs and `taskset -c 0-3` for 4-thread ALP runs, Python 3.14.10 (`hotkernels`: 106 of 106 hooks).

### Bitpacked `int64` (`FOR` / `DELTA`, `N = 16,000,000`)

| Case (`N = 16M`) | Ratio | M1 Pro `hk` ms | M1 Pro `bp` ms | M1 Pro vs `hk` | i5-14600KF `hk` ms | i5-14600KF `bp` ms | i5-14600KF vs `hk` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `for/sum w=8` | 7.9x | 2.672 | 0.407 | **6.56x** | 4.966 | 0.268 | **18.51x** |
| `for/argmin w=8` | 7.9x | 3.323 | 0.028 | **120.82x** | 5.658 | 0.041 | **136.86x** |
| `for/argmax w=8` | 7.9x | 2.657 | 0.051 | **52.23x** | 5.698 | 0.063 | **90.06x** |
| `for/cmp w=8` | 7.9x | 2.967 | 0.799 | **3.71x** | 6.045 | 0.486 | **12.43x** |
| `for/clip w=8` | 7.9x | 3.173 | 6.245 | 0.51x | 16.029 | 18.174 | 0.88x |
| `delta/sum w=8` | 7.9x | 2.222 | 1.977 | **1.12x** | 5.018 | 3.286 | **1.53x** |
| `delta/search w=8` | 7.9x | 0.450 | 7.585 | 0.06x | 0.120 | 3.703 | 0.03x |
| `for/sum w=12` | 5.3x | 2.320 | 1.060 | **2.19x** | 4.976 | 1.105 | **4.50x** |
| `for/argmin w=12` | 5.3x | 3.285 | 0.029 | **113.12x** | 5.660 | 0.040 | **142.01x** |
| `for/argmax w=12` | 5.3x | 2.628 | 0.865 | **3.04x** | 5.697 | 2.916 | **1.95x** |
| `for/cmp w=12` | 5.3x | 3.500 | 2.152 | **1.63x** | 6.055 | 6.484 | 0.93x |
| `for/clip w=12` | 5.3x | 3.606 | 6.347 | 0.57x | 16.088 | 19.369 | 0.83x |
| `delta/sum w=12` | 5.3x | 2.839 | 6.437 | 0.44x | 4.970 | 4.181 | **1.19x** |
| `delta/search w=12` | 5.3x | 0.367 | 6.816 | 0.05x | 0.115 | 5.068 | 0.02x |
| `for/sum w=16` | 4.0x | 2.233 | 0.607 | **3.68x** | 4.977 | 1.128 | **4.41x** |
| `for/argmin w=16` | 4.0x | 3.530 | 0.030 | **119.51x** | 5.628 | 0.041 | **138.07x** |
| `for/argmax w=16` | 4.0x | 2.639 | 0.995 | **2.65x** | 5.679 | 1.326 | **4.28x** |
| `for/cmp w=16` | 4.0x | 2.870 | 1.120 | **2.56x** | 6.056 | 1.436 | **4.22x** |
| `for/clip w=16` | 4.0x | 3.708 | 5.772 | 0.64x | 15.910 | 18.021 | 0.88x |
| `delta/sum w=16` | 4.0x | 2.230 | 1.870 | **1.19x** | 4.976 | 3.521 | **1.41x** |
| `delta/search w=16` | 4.0x | 0.452 | 6.657 | 0.07x | 0.117 | 3.968 | 0.03x |
| `for/sum w=20` | 3.2x | 2.203 | 1.480 | **1.49x** | 4.986 | 2.302 | **2.17x** |
| `for/argmin w=20` | 3.2x | 3.202 | 0.034 | **93.03x** | 5.658 | 0.044 | **129.72x** |
| `for/argmax w=20` | 3.2x | 2.719 | 1.499 | **1.81x** | 5.695 | 3.971 | **1.43x** |
| `for/cmp w=20` | 3.2x | 2.876 | 5.461 | 0.53x | 6.036 | 6.471 | 0.93x |
| `for/clip w=20` | 3.2x | 4.205 | 6.580 | 0.64x | 16.049 | 18.940 | 0.85x |
| `delta/sum w=20` | 3.2x | 3.066 | 7.404 | 0.41x | 4.976 | 4.282 | **1.16x** |
| `delta/search w=20` | 3.2x | 0.488 | 7.683 | 0.06x | 0.117 | 5.324 | 0.02x |

### ALP lossless `float64` spike (`N = 16,000,000`)

All four datasets round-trip bit-exactly (`roundtrip_bit_exact=True`), including `-0.0`, subnormals, infinities, and NaN payloads. `argmax` and `cmp_bitmask` match NumPy exactly. `sum` uses pairwise 8-lane block accumulation and is not bit-exact against NumPy's block tree (`exact=False` on every dataset on both CPUs).

| Dataset | Ratio | M1 Pro enc ms | M1 Pro 1T vs `hk` (sum / argmax / cmp) | M1 Pro 4T vs `hk` (sum / argmax / cmp) | i5-14600KF enc ms | i5-14600KF 1T vs `hk` (sum / argmax / cmp) | i5-14600KF 4T vs `hk` (sum / argmax / cmp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `price_2dec_0exc` | 2.17x | 166.9 | 0.43x / 0.10x / 0.05x | 1.48x / 0.35x / 0.24x | 135.5 | 0.46x / 0.24x / 0.11x | 1.04x / 0.64x / 0.32x |
| `price_2dec_2exc` | 2.07x | 180.7 | 0.44x / 0.12x / 0.05x | 1.44x / 0.36x / 0.20x | 141.4 | 0.46x / 0.24x / 0.11x | 1.04x / 0.63x / 0.32x |
| `sensor_3dec_0exc` | 2.06x | 192.7 | 0.16x / 0.07x / 0.03x | 0.54x / 0.36x / 0.11x | 139.1 | 0.32x / 0.20x / 0.08x | 0.70x / 0.47x / 0.21x |
| `sensor_3dec_2exc` | 1.97x | 208.3 | 0.16x / 0.07x / 0.03x | 0.54x / 0.23x / 0.14x | 140.5 | 0.32x / 0.20x / 0.07x | 0.70x / 0.47x / 0.21x |

**ALP verdict: No-Go.** The spike misses the Go/No-Go threshold (`>= 1.5x` single-core and `>= 1.3x` at `threads=4` over dense `hotkernels` on both ARM64 and x86-64 with bit-exact output) on every operation and dataset. Single-core `sum` peaks at **0.44x** on M1 Pro and **0.46x** on i5-14600KF; 4-thread `sum` reaches at most **1.48x** on M1 Pro and **1.04x** on i5-14600KF; encoding takes **135–208 ms** for ~2x compression; and pairwise `sum` is not bit-exact. `ALP_FLOAT` stays spike-only in `_alp_spike.{h,c}` and is not wired into lazy dispatch.

### What changed in the building (bitpacked integers and ALP spike)

- **FOR reductions clear or match targets on both CPUs:** On `for/sum`, `w=8` reaches **6.56x / 18.51x**, `w=12` reaches **2.19x / 4.50x**, `w=16` reaches **3.68x / 4.41x**, and `w=20` reaches **1.49x / 2.17x** (ARM64 sits 0.01x below the 1.5x mark at `w=20`). Zone-map-pruned `for/argmin` hits **93x–121x / 130x–142x**, and SIMD `for/argmax` hits **1.81x–52.2x / 1.43x–90.1x**.
- **Fused comparisons emit packed `Bitmask` directly:** NEON `w=8/12/16` hits **3.71x / 1.63x / 2.56x**, and AVX2 `w=8/16` hits **12.43x / 4.22x** (fixing an initial 0.11x scalar `w=16` path on x86-64). Unvectorized `w=12/20` comparison loops run near dense speed on x86-64 (**0.93x**) and below dense on ARM64 `w=20` (**0.53x**).
- **Documented trade-offs (`for/clip` and `delta/search`):** `for/clip` materializes a dense 128 MB `int64` output array, so it is dominated by DRAM write bandwidth (**0.51x–0.64x** on M1 Pro, **0.83x–0.88x** on i5-14600KF). `delta/search` with 10,000 random unsorted needles unpacks one full 1,024-element DELTA prefix-sum block per needle (**0.02x–0.07x** vs dense `np.searchsorted`), which performs ~24 cache reads per needle.
- **Exact wrapping `delta/sum` and NEON/AVX2 kernels:** `_bitpacked.c` uses `vld3q_u8` (`w=12`) and `vqtbl1q_u8` (`w=20`) on ARM64, runtime-guarded `__attribute__((target("avx2")))` paths on x86-64, and the exact wrapping identity `count * base + sum((m - j) * delta[j])` for DELTA sums without a prefix-sum buffer.
- **Linux C11 portability:** Both `_bitpacked.c` and `_alp_spike.c` define `_POSIX_C_SOURCE 200809L` so `posix_memalign` is declared under glibc `-std=c11`.
- **ALP earliest-NaN tie fix:** `_alp_spike.c` preserves the earliest worker's NaN in multi-threaded `alp_argmax_f64`.

## Related work

- **Column-oriented compressed execution:** C-Store [[5]](#ref-5) showed that running predicates and aggregations directly over RLE and dictionary-encoded columns avoids decompression traffic. MonetDB/X100 introduced PFOR and PFOR-DELTA [[6]](#ref-6) to trade a small CPU unpack cost for large RAM-to-cache bandwidth reductions.
- **Bit-level and SIMD decoding:** BitWeaving [[7]](#ref-7) evaluates predicates directly on packed bit vectors. SIMD-BP128 [[8]](#ref-8) and FastLanes [[1]](#ref-1) organize bitpacked integers in transposed, branchless block layouts (1,024 elements in FastLanes) that decode faster than DRAM read bandwidth.
- **Adaptive encoding and floats:** BtrBlocks [[4]](#ref-4) uses cheap sampling to pick lightweight encodings (dictionary, RLE, FOR) without compressing full columns blindly. ALP [[2]](#ref-2) encodes decimal-rounded IEEE-754 floats as bitpacked integers plus sparse exceptions.
- **NumPy and Polars:** NumPy [[3]](#ref-3) fixes `ndarray` storage to strided dense bytes, which is why `hotkernels.install()` cannot change buffer layouts. Polars uses Arrow bitpacked masks and already beats dense byte masks on sparse `filter` ([polars-design.md](polars-design.md)).

What carries over to `prototypes/lazy/` is the set of lightweight, SIMD-friendly layouts: 1-bit masks, zero-byte descriptors, Arrow-compatible RLE `run_ends`, 1,024-element L1-resident blocks, and O(1) prefix sampling. What does not carry over is database engines' tolerance for non-associative float sums or opaque storage formats: `LazyArray` must preserve NumPy's bit-exact IEEE-754 results at `.gather()` and keep the dense path unchanged.

## References

1. <a id="ref-1"></a>Azim Afroozeh, Peter Boncz. 2023. The FastLanes Compression Layout: Decoding > 100 Billion Integers per Second with Scalar Code. *Proceedings of the VLDB Endowment*, 16(9), 2132–2144. <https://doi.org/10.14778/3598581.3598587>. Defines the 1,024-element transposed block layout that `BITPACKED_INT` adopts for L1-resident SIMD unpacking.
2. <a id="ref-2"></a>Azim Afroozeh, Leonardo X. Kuffo, Peter Boncz. 2023. ALP: Adaptive Lossless floating-Point Compression. *Proceedings of the ACM on Management of Data*, 1(4), 1–26. <https://doi.org/10.1145/3626717>. Defines the decimal-rounded integer plus exception encoding tested in the `ALP_FLOAT` spike.
3. <a id="ref-3"></a>Charles R. Harris, K. Jarrod Millman, Stéfan J. van der Walt, Ralf Gommers, Pauli Virtanen, David Cournapeau et al. 2020. Array programming with NumPy. *Nature*, 585(7825), 357–362. <https://doi.org/10.1038/s41586-020-2649-2>. Defines the strided `ndarray` model and evaluation semantics that `.gather()` matches bit for bit.
4. <a id="ref-4"></a>Maximilian Kuschewski, David Sauerwein, Adnan Alhomssi, Viktor Leis. 2023. BtrBlocks: Efficient Columnar Compression for Data Lakes. *Proceedings of the ACM on Management of Data*, 1(2), 1–26. <https://doi.org/10.1145/3589263>. Motivates fast prefix sampling before choosing a lightweight columnar encoding.
5. <a id="ref-5"></a>Daniel Abadi, Samuel Madden, Miguel Ferreira. 2006. Integrating compression and execution in column-oriented database systems. *Proceedings of the 2006 ACM SIGMOD international conference on Management of data*, 671–682. <https://doi.org/10.1145/1142473.1142548>. Introduces direct compressed-domain execution over dictionary and RLE columns.
6. <a id="ref-6"></a>M. Zukowski, S. Heman, N. Nes, P. Boncz. 2006. Super-Scalar RAM-CPU Cache Compression. *22nd International Conference on Data Engineering (ICDE'06)*, 59. <https://doi.org/10.1109/icde.2006.150>. Introduces PFOR and PFOR-DELTA patched frame-of-reference compression for RAM-bandwidth-bound scans.
7. <a id="ref-7"></a>Yinan Li, Jignesh M. Patel. 2013. BitWeaving. *Proceedings of the 2013 ACM SIGMOD International Conference on Management of Data*, 289–300. <https://doi.org/10.1145/2463676.2465322>. Demonstrates word-parallel predicate evaluation directly on bit-packed vectors.
8. <a id="ref-8"></a>D. Lemire, L. Boytsov. 2015. Decoding billions of integers per second through vectorization. *Software: Practice and Experience*, 45(1), 1–29. <https://doi.org/10.1002/spe.2203>. Establishes SIMD-BP128 vectorized integer bitpacking and unpack throughput analysis.
