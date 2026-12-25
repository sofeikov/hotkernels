# Residual models for compressed integer and decimal columns

This document decides which compression models the lazy layer gains after frame of reference and first differences, and which it does not. It answers [issue 654](https://github.com/sofeikov/hotkernels/issues/654) and its children [655](https://github.com/sofeikov/hotkernels/issues/655) to [659](https://github.com/sofeikov/hotkernels/issues/659). It extends [lazy-compressed-design.md](lazy-compressed-design.md), which defines the representations, the rules for materializing them and the cost model.

Every model here has the same shape. Predict each value of a block with a cheap rule, store the exact difference from the prediction in few bits, and keep the values the rule misses in a short list.

Example: the block `[100, 102, 105, 99999999, 103]` is a base of 100, the differences `[0, 2, 5, 0, 3]` in 3 bits each, and one patch: position 3 holds 99999999.

## Decisions

Candidates were built as stand-alone C programs and timed on an Apple M1 Pro (ARM64) and an Intel Core i5-14600KF (x86-64). A second, independent pass then tried to refute each result. Its corrections are included below.

| Candidate | Decision | Reason |
|---|---|---|
| SIMD kernels on plain dictionary codes | **Build** | 4 to 28 times faster than the scalar kernels they replace, in every case but one, with no change of format |
| A block layout with SIMD code at every width | **Build** | Only widths 8, 12, 16 and 20 had it. Every other width was slower than the dense array |
| Patches on frame of reference (issue 655) | **Build** | One outlier or sentinel no longer sets the width of 1,024 values |
| First differences above the block's smallest difference | **Build** | Replaces differences stored as they are. It is what issue 656 needs |
| Second differences (issue 656) | Discard | Wider than the row above on every jittered stride, and the slowest to scan |
| Linear model (issue 657) | Discard | No real column chose it, and its search does not beat `np.searchsorted` on both machines |
| `int32` and `uint32` (issue 658) | **Build**, narrow widths | The dense array is half as large, so the width at which packing stops paying is lower |
| `float32` decimals (issue 658) | Discard | Half the ratio of `float64`, and slower than dense on ARM64 from 18 bits |
| `float64` decimals, comparisons only | **Build**, opt-in | `encode_decimal` compares without decoding; 1.8x to 3.4x faster per scan than dense lazy on `lognormal_sales` and prices up to 500, and pays for itself end-to-end when scanned repeatedly |
| `float64` decimals, sum and decode | Discard | 2.3 to 2.8 times slower than dense on ARM64 |
| Bit-packed dictionary codes, packed run ends (issue 659) | Discard | Slower than the new kernels on plain codes on ARM64, and a small gain on x86-64 |
| Cross-column residuals (issue 659) | Discard | Reading one column then costs reading two |
| A columnar file format (issue 659) | Not in this package | It does not make a NumPy call faster |

## What is built

### 1. SIMD kernels on dictionary codes

A comparison or `isin` on a dictionary array first computes the answer for each palette entry. It then has to turn 16 million codes into 16 million bits. The kernel for that step was a scalar loop, slower than comparing the dense array.

- **Contiguous answers.** If the palette entries that match are one run `lo..hi`, a code matches when `code - lo <= hi - lo`, unsigned. Every ordered comparison on a sorted palette is this case.
- **Any other set, `uint8` codes.** The 256 answers are a 32-byte bit set. A byte shuffle fetches the byte `code >> 3`, and a second one the bit `code & 7`.
- **Any other set, `uint16` codes.** The same on a larger table: a gather on x86-64, a table lookup of up to 1,024 entries on ARM64. Larger dictionaries keep a scalar loop on ARM64.
- **Small integer sums.** When the codes are `uint8` and the palette is `int64`, has at most 16 entries and spans at most 255, `sum = n * min + sum(table[code])` is a byte shuffle and a byte sum. In every other case the counts of the codes are computed once and kept, so that a repeated sum costs O(`|D|`).

The kernel that is replaced also read 256 palette entries whatever the palette's length, past the end of a shorter one. The new one takes the length.

| 16,000,000 codes to a bit mask, ms | ARM64 before | ARM64 new | x86-64 before | x86-64 new |
|---|---:|---:|---:|---:|
| `uint8`, any set | 5.03 | 0.65 | 6.26 | 0.74 |
| `uint8`, contiguous | 5.03 | 0.34 | 6.26 | 0.53 |
| `uint16`, any set of 1,000 | 7.03 | 1.36 | 7.73 | 2.17 |
| `uint16`, contiguous | 7.03 | 0.58 | 7.73 | 1.21 |

A comparison of the dense `int64` array takes 2.7 ms and 5.0 ms.

Through the lazy layer, `np.count_nonzero` of the mask included, against the same NumPy calls on the dense `int64` array (`uv run python -m prototypes.lazy.programs.tabular_bench --rounds 3`):

| 16,000,000 values, ms | ARM64 NumPy | ARM64 before | ARM64 new | x86-64 NumPy | x86-64 before | x86-64 new |
|---|---:|---:|---:|---:|---:|---:|
| `x > c`, 200 entries | 3.22 | 5.09 | 0.48 | 8.12 | 6.34 | 0.62 |
| `x != c`, 200 entries | 3.44 | 5.08 | 0.49 | 8.96 | 6.39 | 1.05 |
| `x > c`, 1,000 entries | 4.04 | 7.07 | 0.85 | 8.28 | 53.5 | 1.94 |
| `isin`, a third of 1,000 entries | 38.2 | 7.15 | 1.69 | 61.2 | 45.4 | 3.28 |
| `isin`, a third of 5,000 entries | 36.9 | 7.48 | 8.01 | 60.6 | 45.3 | 3.56 |
| sum, 9 entries, counts not known | 3.26 | 6.91 | 0.42 | 6.21 | 4.23 | 0.32 |

- **The one case without a gain** is a scattered set in a dictionary of more than 1,024 entries on ARM64. It has no gather, and keeps a scalar loop.
- **On x86-64 the old `uint16` kernel branched on every code,** and random codes made it mispredict. That is the 45 to 53 ms.
- **A gather is slow on some other x86-64 processors.** Only a scattered set of `uint16` codes uses it.

### 2. A block layout with SIMD code at every width

Blocks stay at 1,024 values with one base and one width `w`. What changes is where the bits go.

- The lane type `T` is the smallest of 8, 16, 32 and 64 bits that holds `w` bits.
- A row is 256 bits, so it has `L = 256 / T` lanes. Value `i` of a group is in row `i / L`, lane `i % L`.
- Each lane packs its rows, least significant bit first, into words of `T` bits. Word `k` of all lanes is stored together, as 32 bytes.
- `T` rows are always 256 values. This is a group. It takes `32 * w` bytes and can be decoded alone. A full block is four groups. The last block stores as many groups as it needs, padded with zeros.

Example: at `w = 12`, `T` is 16 and `L` is 16. Value 300 of a block is value 44 of group 1, so row 2 and lane 12. Its field starts at bit 24 of that lane, which is bit 8 of word 1, and its last four bits are in word 2.

One row costs one or two shifts, an OR and an AND, the same for all lanes, and rows come out in the order of the array. That order is the difference from FastLanes [[1]](#ref-1). Its layout permutes the values so that differences decode in parallel. Here the order is needed: `argmax` returns the first of equal values, and a mask has one bit for each position. The compiler generates the code for each width up to 32 from one template. Wider fields share one loop whose shifts are set at run time. At widths 8, 16 and 32 the residuals are a plain array of that type.

Each block also stores its true minimum and maximum. They decide most blocks of a comparison without reading the payload, and they name the block that holds `argmin` or `argmax`, so only that block is read. This costs 16 bytes for 1,024 values.

`sum` and `x > c` run on the row while it is in registers. All other operations unpack a block into a small buffer first. `searchsorted` reads single fields and steps 16 searches together. Before, it decoded a whole block for each value.

Through the lazy layer, with the Python call included (`prototypes/lazy/programs/bitpacked_bench.py`):

| 16,000,000 `int64`, ms | ARM64 NumPy | before | new | x86-64 NumPy | before | new |
|---|---:|---:|---:|---:|---:|---:|
| sum, `w = 8` | 2.15 | 0.35 | 0.33 | 5.18 | 0.27 | 0.20 |
| sum, `w = 13` | 2.13 | 13.85 | 0.67 | 5.17 | 9.58 | 0.69 |
| sum, `w = 16` | 2.13 | 0.60 | 0.60 | 5.17 | 1.24 | 0.87 |
| sum, `w = 20` | 2.13 | 1.46 | 1.13 | 5.17 | 2.51 | 1.53 |
| `x > c`, counted, `w = 8` | 2.77 | 0.78 | 0.45 | 6.27 | 0.46 | 0.36 |
| `x > c`, counted, `w = 13` | 2.76 | 72.11 | 1.01 | 6.31 | 53.25 | 0.83 |
| `x > c`, counted, `w = 16` | 2.75 | 0.99 | 0.69 | 6.33 | 1.21 | 1.02 |
| `x > c`, counted, `w = 20` | 2.76 | 5.32 | 1.66 | 6.31 | 5.08 | 1.56 |
| `argmax`, `w = 8` | 2.61 | 0.05 | 0.04 | 5.91 | 0.05 | 0.02 |
| `argmax`, `w = 13` | 2.61 | 22.17 | 0.04 | 5.92 | 11.27 | 0.01 |
| `argmax`, `w = 20` | 2.61 | 1.49 | 0.04 | 5.90 | 3.51 | 0.02 |
| decode, against a copy, `w = 8` | 2.86 | 2.29 | 2.79 | 13.53 | 7.28 | 7.33 |
| decode, against a copy, `w = 13` | 2.96 | 14.70 | 3.05 | 13.54 | 10.21 | 8.01 |
| decode, against a copy, `w = 16` | 2.86 | 2.59 | 2.98 | 13.59 | 7.49 | 7.55 |
| decode, against a copy, `w = 20` | 2.86 | 3.41 | 3.55 | 13.51 | 8.24 | 8.41 |
| `clip`, `w = 8` | 3.03 | 5.42 | 5.97 | 16.43 | 18.39 | 17.99 |
| `clip`, `w = 13` | 3.04 | 17.51 | 6.68 | 16.46 | 21.01 | 19.11 |
| `clip`, `w = 20` | 3.02 | 7.25 | 6.72 | 16.35 | 18.96 | 19.00 |
| `searchsorted`, 10,000 values, `w = 8` | 0.40 | 1.99 | 0.62 | 0.21 | 1.75 | 1.21 |
| `searchsorted`, 10,000 values, `w = 13` | 0.39 | 10.31 | 0.64 | 0.20 | 7.14 | 1.21 |
| `searchsorted`, 10,000 values, `w = 20` | 0.40 | 3.66 | 0.65 | 0.20 | 3.23 | 1.23 |

`sum` and comparisons now beat the dense array at every width measured, on both machines. What a user must know:

- **Decoding at widths 8 and 16, which had SIMD code before, costs up to 1.2 times what it did on ARM64,** and `clip`, which decodes, up to 1.1 times. Widths that had no SIMD code gain a factor of 2.6 to 5 there.
- **`clip` and `searchsorted` stay slower than on the dense array.** `clip` writes a dense result, so memory limits it.
- **Reading single values at random positions** costs 1.1 to 1.7 times what it did in the C prototype, because a field can lie in two words 32 bytes apart. The lazy layer has no such operation today.

### 3. Patches

A block may leave out values that do not fit its window. The window is chosen on both sides, because a sentinel such as -1 or `INT64_MIN` is as common as a large outlier.

- The base is the smallest value inside the window. The packed field of a value outside it holds 0.
- Every value below the base is outside, also one so far below it that the distance wraps modulo 2^64 to a number that fits the width.
- The patch list of a block holds positions (`uint16`) and the exact differences from the base (`uint64`, modulo 2^64), so a patch takes 10 bytes whatever its value.
- The base no longer bounds the block, so the stored minimum and maximum do. They include the values left out.
- At most one value in eight may be left out, because a scan visits patches one by one.

Example: `[7, 5, -1, 6]` can be stored with base 5, the residuals `[2, 0, 0, 1]` in two bits, and one patch of value -6 at position 2.

The window is found from a sample. In a full block, one value in eight is sorted by its distance from a pivot, the median of nine values, and the distances are counted by bit length on each side. Each pair of a length below and a length above is a window whose cost the counts give. Only lengths that occur in the sample can be the best, so few pairs are tried. A pass over the whole block then makes the best one exact.

The scans run the same code as on a clean block and then apply the list:

- **Sum:** the packed sum plus the sum of the patches. No position is read.
- **Comparisons:** the packed mask, then one bit rewritten for each patch. The mask is updated by bytes. Updates of whole words wait for each other.
- **`argmin` and `argmax`:** the stored minimum and maximum name the block. The block is then compared with the extreme, as above.
- **Decode:** the packed values, then one store for each patch. A patched difference moves every value after it, so its value is added to the rest of the block.
- **`searchsorted`:** a block with patches is decoded, because its fields cannot be read one at a time.

This is PFOR [[2]](#ref-2), with the exceptions applied after the loop and not tested inside it. The positions are an explicit list. The linked list of the original forces extra exceptions at small widths [[3]](#ref-3).

Bits for each value, metadata included, for small integers with outliers:

| Outliers | | 0.1% | 1% | 5% |
|---|---|---:|---:|---:|
| 99999999 | without patches | 20.2 | 27.3 | 27.3 |
| | with patches | 7.5 | 8.2 | 11.4 |
| `INT64_MIN` | without patches | 44.1 | 64.3 | 64.3 |
| | with patches | 7.5 | 8.2 | 11.4 |

Times through the lazy layer. The outliers of the 7-bit values are `INT64_MIN`, and those of the clock are steps 60,000 times longer than the others:

| 16,000,000 `int64`, ms | ARM64 NumPy | no patches | patches | x86-64 NumPy | no patches | patches |
|---|---:|---:|---:|---:|---:|---:|
| 7-bit values, sum, 0.1% outliers | 2.12 | 3.92 | 0.50 | 4.95 | 3.75 | 0.33 |
| 7-bit values, sum, 1.0% outliers | 2.12 | 5.78 | 0.57 | 4.94 | 5.47 | 0.40 |
| 7-bit values, sum, 5.0% outliers | 2.20 | 5.85 | 0.63 | 4.96 | 5.48 | 0.52 |
| 7-bit values, `x > c` counted, 0.1% outliers | 2.74 | 4.72 | 0.82 | 6.04 | 4.20 | 0.50 |
| 7-bit values, `x > c` counted, 1.0% outliers | 2.74 | 6.94 | 1.01 | 6.11 | 6.14 | 0.67 |
| 7-bit values, `x > c` counted, 5.0% outliers | 2.73 | 7.05 | 1.78 | 6.08 | 6.14 | 1.25 |
| 7-bit values, decode against a copy, 1.0% outliers | 2.81 | 5.82 | 2.91 | 13.34 | 10.26 | 7.75 |
| clock, sum, 0.1% outliers | 2.12 | 1.29 | 0.81 | 4.92 | 1.61 | 0.56 |
| clock, sum, 1.0% outliers | 2.12 | 3.03 | 0.87 | 4.94 | 2.97 | 0.62 |
| clock, sum, 5.0% outliers | 2.12 | 3.04 | 1.31 | 4.95 | 2.99 | 0.80 |
| clock, decode against a copy, 1.0% outliers | 2.81 | 13.39 | 7.60 | 13.27 | 9.87 | 9.03 |
| clock, decode against a copy, 5.0% outliers | 2.83 | 13.35 | 14.52 | 13.31 | 9.91 | 14.97 |
| 7-bit values, encode against a copy, 0.0% outliers | 2.81 | 11.43 | 23.67 | 13.23 | 16.28 | 28.67 |
| 7-bit values, encode against a copy, 1.0% outliers | 2.81 | 17.34 | 43.25 | 13.34 | 22.23 | 44.53 |
| 7-bit values, encode against a copy, 5.0% outliers | 2.85 | 17.18 | 48.55 | 13.33 | 22.09 | 49.98 |
| clock, encode against a copy, 0.0% outliers | 2.83 | 12.38 | 25.77 | 13.31 | 15.97 | 28.32 |
| clock, encode against a copy, 1.0% outliers | 2.81 | 14.51 | 49.97 | 13.24 | 17.75 | 46.81 |
| clock, encode against a copy, 5.0% outliers | 2.81 | 14.44 | 55.19 | 13.28 | 17.82 | 52.27 |

At 1% the 7-bit column is 7.8 times smaller than the dense array, where it saved nothing before, and the clock 15 times against 2.4. Encoding takes about twice as long on clean data, and up to four times as long with outliers, because each block is tried with patches in both forms.

### 4. Differences above the smallest difference

Differences stored as they are need 20 bits for a clock that ticks every 1,000,000 ± 5, and a block that falls anywhere cannot use them. This form stores the block's smallest difference once and packs what is left. Parquet does the same [[4]](#ref-4).

With `x[0]` the first value, `s` the smallest difference and `r[k] = x[k] - x[k-1] - s`:

- **Decode:** `x[k] = x[k-1] + s + r[k]`, modulo 2^64.
- **Sum:** `n * x[0] + s * n * (n - 1) / 2 + sum((n - k) * r[k])`, modulo 2^64. No running sum over the values is needed.
- **Comparisons:** a block that its bounds do not decide is decoded as distances from its minimum. These are unsigned numbers in the order of the values, so one comparison without sign serves every input.

All of this wraps as `int64` does, so any input decodes exactly. Differences take patches too. A dropped tick is one patch and not a wider block.

Example: `[100, 110, 121, 130]` is stored as the first value 100, the smallest difference 9 and the residuals `[0, 1, 2, 0]`.

**Why not second differences.** Issue 656 asks for them because the first differences of a clock are large. Subtracting the smallest one removes that cost. When the stride has noise, a second difference adds two noise terms and needs one more bit.

| Bits for each value | Smallest difference removed | Second differences | Linear |
|---|---:|---:|---:|
| clock, 1,000,000 with noise ± 5 on each stamp | 5.2 | 6.2 | **4.2** |
| clock, noise ± 5 on each step | **4.2** | 5.2 | 7.5 |
| stride that drifts by ± 2 | 6.7 | **3.2** | 13.2 |
| git commit times | **18.7** | 19.7 | 19.2 |
| line offsets in CPython's sources | **7.3** | 8.2 | 11.3 |

The sizes come from the prototype. The header that was built is larger, and adds 0.2 bits for each value to the first column.

Gorilla [[5]](#ref-5) stores most timestamps in one bit with second differences. It uses codes of variable length, which a fixed width cannot do, and decodes one value at a time.

**The cost.** Decoding needs a running sum. On ARM64 that makes a comparison slower than on the dense array: 4.2 ms against 2.2 at 16 million elements. The stored minimum and maximum avoid most of it, because on a sorted column nearly every block is decided without decoding.

Through the lazy layer, on sorted data whose differences take `w` bits:

| 16,000,000 `int64`, ms | ARM64 NumPy | before | new | x86-64 NumPy | before | new |
|---|---:|---:|---:|---:|---:|---:|
| sum, `w = 8` | 2.14 | 1.98 | 0.90 | 5.16 | 3.13 | 0.45 |
| sum, `w = 13` | 2.13 | 20.87 | 1.46 | 5.16 | 14.33 | 1.00 |
| sum, `w = 20` | 2.13 | 6.92 | 2.92 | 5.16 | 4.22 | 2.29 |
| `x > c`, counted, `w = 8` | 2.75 | 21.75 | 0.10 | 6.31 | 11.77 | 0.21 |
| `x > c`, counted, `w = 13` | 2.75 | 34.26 | 0.10 | 6.31 | 20.05 | 0.21 |
| `x > c`, counted, `w = 20` | 2.76 | 22.80 | 0.10 | 6.31 | 13.60 | 0.21 |
| decode, against a copy, `w = 8` | 2.86 | 10.51 | 7.36 | 13.55 | 8.60 | 7.68 |
| decode, against a copy, `w = 13` | 2.85 | 22.98 | 7.74 | 13.48 | 16.88 | 7.92 |
| decode, against a copy, `w = 20` | 2.85 | 11.83 | 7.79 | 13.59 | 10.91 | 8.83 |
| `searchsorted`, 10,000 values, `w = 8` | 0.41 | 5.55 | 3.68 | 0.20 | 3.87 | 2.78 |
| `searchsorted`, 10,000 values, `w = 13` | 0.40 | 13.50 | 4.29 | 0.20 | 9.19 | 3.05 |
| `searchsorted`, 10,000 values, `w = 20` | 0.40 | 6.57 | 4.75 | 0.20 | 5.21 | 3.58 |

The sum of differences is slower than the dense sum on ARM64 from about 20 bits.

### 5. 32-bit integers

`int32` and `uint32` arrays are packed as the `int64` values they stand for. A block is widened when it is packed and narrowed when it is decoded, and only the column's `dtype` remembers the type. The payload, the scans and the search are the same code. `sum` returns `int64` or `uint64`, as NumPy's does, and the bits of the two are equal modulo 2^64.

Example: `np.array([5, 7, 6], dtype=np.uint32)` has base 5 and the residuals `[0, 2, 1]` in two bits, exactly as the `int64` array of the same values.

The dense array moves half the bytes, so there is less to win:

| 16,000,000 `int32`, ms | times smaller | ARM64 NumPy | packed | x86-64 NumPy | packed |
|---|---:|---:|---:|---:|---:|
| sum, `w = 4` | 7.3 | 3.15 | 0.23 | 4.46 | 0.14 |
| sum, `w = 8` | 3.8 | 3.15 | 0.32 | 4.53 | 0.19 |
| sum, `w = 12` | 2.6 | 3.15 | 0.55 | 4.56 | 0.58 |
| sum, `w = 16` | 1.9 | 3.16 | 0.60 | 4.56 | 0.88 |
| sum, `w = 20` | 1.6 | 3.15 | 1.11 | 4.62 | 1.51 |
| sum, `w = 24` | 1.3 | 3.16 | 1.01 | 4.60 | 1.80 |
| `x > c`, counted, `w = 4` | 7.3 | 1.68 | 0.56 | 3.82 | 0.28 |
| `x > c`, counted, `w = 8` | 3.8 | 1.68 | 0.50 | 3.84 | 0.34 |
| `x > c`, counted, `w = 12` | 2.6 | 1.68 | 0.96 | 3.81 | 0.75 |
| `x > c`, counted, `w = 16` | 1.9 | 1.68 | 0.74 | 3.81 | 1.05 |
| `x > c`, counted, `w = 20` | 1.6 | 1.68 | 1.71 | 3.86 | 1.64 |
| `x > c`, counted, `w = 24` | 1.3 | 1.68 | 1.64 | 3.82 | 1.95 |
| `argmax`, `w = 8` | 3.8 | 1.14 | 0.04 | 2.63 | 0.02 |
| `argmax`, `w = 16` | 1.9 | 1.14 | 0.04 | 2.65 | 0.02 |
| decode, against a copy, `w = 8` | 3.8 | 1.39 | 3.68 | 7.05 | 4.29 |
| decode, against a copy, `w = 16` | 1.9 | 1.39 | 3.62 | 7.05 | 5.28 |
| 0 to 999 again and again, sum | 68.1 | 3.15 | 0.05 | 4.39 | 0.04 |
| 0 to 999 again and again, `x > c`, counted | 68.1 | 1.69 | 7.20 | 3.70 | 4.69 |

At 20 bits a comparison gains nothing on ARM64, and the column is only 1.6 times smaller. An `int32` or `uint32` array is therefore packed by default when 16 bits for each value are enough, against 24 for `int64`. Decoding is 2.6 times slower than a copy on ARM64, because a block is decoded as `int64` and then narrowed.

The last two rows are the case to know about. The encoder stores a short repeating sequence as differences, because that makes it far smaller, and then no block's bounds decide a comparison. The comparison decodes every block and is slower than on the dense array, by more than for `int64`, whose dense array takes longer to read. A user who mostly compares such an array packs it with `mode="for"`: it is then 3.1 times smaller, and the comparison takes about 1.0 ms on ARM64 and 1.5 ms on x86-64.

`float32` stays dense. Its decimal form is described under [Decimal floats](#decimal-floats).

## Choosing the model for a column

`encode_bitpacked_int` tries 16 blocks spread evenly over the array and packs it if they need at most `max_bit_width` bits for each value, patches included. It used to look at the first 4,096 values. A header that differs from the rest, or one early outlier, then decided for the whole array. In a model of that rule on 15 test columns, the codecs it chose used 20.1 bits for each value, and the best ones 9.4. Sixteen spread blocks also gave 9.4. BtrBlocks samples in the same way, for the same reason [[6]](#ref-6). `encode_dictionary` and `encode_rle` still look at the first values.

For each block the encoder takes the smallest of the allowed forms, with two rules:

1. Patches must save at least 5% of the block. A clean block then has none, and runs the plain code.
2. Differences must earn their slower scan. A block that never falls uses them when they save two bits for each value, because its bounds decide most comparisons. Any other block uses them only when they halve its size.

The second rule comes from a measurement. On a sine wave, choosing by size alone shrank the column from 14.2 to 8.2 bits and made `x > c` five times slower on ARM64.

## What is not built

### Linear model

LeCo [[7]](#ref-7) predicts `a + m * i` and stores the residual. Any element is then read without a running sum. The model can be exact in integers. Store `a`, a whole slope `M` and a fraction `F` in 1/1024, and predict `a + M * i + (F * i >> 10)` modulo 2^64. The encoder and the decoder compute the same integer, so the residual restores the value exactly for any slope. A poor slope only widens the residuals.

It was discarded for three reasons:

- **Size:** adding it to patches and differences changed the total by less than 0.1% on 17 columns that were real, or modelled on sales tables and sparse matrices.
- **Scans:** on ARM64, decoding and `x > c` are slower than on the dense array.
- **Search:** it was expected to win here. It takes 46 ns for each value on random identifiers on ARM64 and 100 ns on x86-64, where `np.searchsorted` takes 65 and 50.

What a later attempt would need is a workload that reads single elements of evenly spaced columns.

### Decimal floats

ALP [[8]](#ref-8) stores a decimal `float64` as an integer and a power of ten. [lazy-compressed-design.md](lazy-compressed-design.md) rejected it, because the earlier prototype turned every value back into a `float64` before using it.

Comparisons do not need that. Decoding never decreases as the integer grows, so `x > c` is the same as `q >= t` for one integer `t`, found by binary search with the decoder itself. The comparison then runs on packed `_bp256` integers (`_decimal.c`, `DecimalFloat`, `RepKind.ALP_FLOAT`), exposed through opt-in `encode_decimal(arr, max_bit_width=20.0)`:

- **Three exact decoders:** `DEC_MODE_DIV` (`q / 10^s`, zero exceptions on `np.round`), `DEC_MODE_MUL` (`q * 10^-s`, zero exceptions on `ints * 0.01`), and `DEC_MODE_INT` (`q * 10^s`). Non-decimals, `-0.0`, NaNs with payloads (including signalling NaNs), infinities, and subnormals are kept as raw 64-bit IEEE-754 exceptions and patched byte-by-byte after the packed scan.
- **Outlier promotion (PFOR):** skewed blocks such as lognormal sales prices promote outlier values into the exception list when doing so saves at least 5% of block bytes.
- **Fused range comparisons:** `(x >= lo) & (x < hi)` and similar pairs compile to a single `BP_RANGE` pass over packed residuals.
- **Probe rejection:** non-decimal `float64` arrays fail a 64-element filter across 16 sampled blocks and stay dense in 0.005–0.006 ms.
- **Compile flags:** `_decimal.c` uses `#pragma STDC FP_CONTRACT OFF` and `-ffp-contract=off`, and normalizes `isinf(v) != 0` because glibc returns `-1` for `-inf`.

Native timings through the lazy layer (`prototypes/lazy/programs/decimal_bench.py --rounds 5`, 16,000,000 `float64`, one thread, best of 5; `np` = plain NumPy, `hk` = eager `hotkernels`, `lz` = dense lazy with fused bitmasks, `dec` = `DecimalFloat`):

| 16,000,000 `float64`, ms | Ratio | ARM64 enc | ARM64 `lz` / `dec` (cmp) | ARM64 `lz` / `dec` (range) | ARM64 be (`lz`) | x86-64 enc | x86-64 `lz` / `dec` (cmp) | x86-64 `lz` / `dec` (range) | x86-64 be (`lz`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `price_500_2dec` (16 bits) | 3.93x | 19.49 | 2.47 / **1.03** | 2.32 / **0.90** | 14 | 30.19 | 4.90 / **1.53** | 5.18 / **1.31** | 8–9 |
| `price_5000_2dec` (19 bits) | 3.32x | 24.64 | 2.92 / **2.11** | 2.36 / **2.18** | 31 / 144 | 20.26 | 4.89 / **1.87** | 5.97 / **1.81** | 5–7 |
| `price_5000_2dec_2exc` (opt-in) | 3.07x | 39.00 | 2.76 / 2.79 | 2.33 / 2.96 | — | 32.23 | 5.93 / **2.35** | 6.54 / **2.50** | 8–10 |
| `lognormal_sales_2dec` | 4.12x | 43.61 | 2.30 / **1.31** | 2.52 / **1.43** | 40–44 | 36.08 | 5.96 / **1.78** | 6.16 / **1.92** | 9 |
| `sensor_3dec` | 4.12x | 43.09 | 3.05 / **1.42** | 2.37 / **1.32** | 27–41 | 35.66 | 6.14 / **1.89** | 5.40 / **1.48** | 9–10 |

End-to-end multi-comparison programs with `encode_decimal` **included** in `dec` (ms):

| Program (encoding included) | Scans | ARM64 `np` / `hk` / `lz` / `dec` | ARM64 vs `lz` | x86-64 `np` / `hk` / `lz` / `dec` | x86-64 vs `lz` |
|---|---:|---:|---:|---:|---:|
| `lognormal_sales` bands + thresholds | 30 | 320.06 / 167.83 / **78.37** / 84.16 | 0.93x (1.99x `hk`) | 319.84 / 310.30 / 142.51 / **76.02** | **1.87x** (4.08x `hk`) |
| `price_500_2dec` threshold sweep | 10 | 62.05 / 29.30 / **23.76** / 29.79 | 0.80x | 56.64 / 57.35 / 48.58 / **28.82** | **1.69x** |
| `price_500_2dec` threshold sweep | 20 | 125.82 / 61.71 / 48.43 / **39.45** | **1.23x** | 113.30 / 112.77 / 89.83 / **38.93** | **2.31x** |
| `price_500_2dec` threshold sweep | 32 | 202.74 / 103.47 / 78.48 / **54.72** | **1.43x** | 190.65 / 190.90 / 148.79 / **51.46** | **2.89x** |
| `price_500_2dec` threshold sweep | 50 | 315.51 / 162.26 / 131.75 / **75.87** | **1.74x** | 292.51 / 288.28 / 227.03 / **72.44** | **3.13x** |
| `price_5000_2dec_2exc` sweep (opt-in) | 50 | 314.62 / 160.70 / **127.78** / 178.54 | 0.72x | 311.46 / 285.70 / 225.80 / **131.26** | **1.72x** |

What a user must know:

- **Default cutoff is 20 bits per value** (`DEC_MAX_BITS = 20.0`). `price_5000_2dec_2exc` (20.9 bits) stays dense by default because it is slower than dense lazy on M1 Pro; callers on x86-64 or trading speed for memory can pass `max_bit_width=24` or `64`.
- **Decode is slower than a copy** on ARM64 (0.29x to 0.48x), and on x86-64 `dec` decode (13.8–15.4 ms) is comparable to NumPy `copy` (15.0–18.0 ms) but slower than dense lazy's pooled `copy` (6.2–7.4 ms).
- **Repeated scans pay back encoding:** roughly 5 to 10 scans on x86-64 and 14 to 44 scans on M1 Pro against dense lazy (fewer against eager NumPy/`hotkernels`). On `lognormal_sales`, PFOR raises M1 Pro encoding to 43.6 ms, keeping the 30-scan program at 0.93x vs dense lazy there (1.99x vs eager `hotkernels`, 3.80x vs NumPy) while reaching 1.87x vs dense lazy on x86-64.
- **`float32` decimals and `sum` stay discarded.** `float32` is slower than dense on ARM64 from 18 bits, and `sum` must decode every value to match NumPy's bits.

### Cascades and cross-column residuals

- **Packed dictionary codes** are at most twice as small as `uint8` codes, except for a palette of two. On ARM64 a scan of them is slower in nearly every case (`isin` with 30 entries: 0.86 ms against 0.65). On x86-64 they save up to 0.4 ms for each scan of 16 million.
- **Packed run ends** shrink a payload that is already 0.2% of the column when runs average 1,000 elements.
- **Cross-column residuals** store `b` as `c * a + d + r`. They save 7 to 20 bits for pairs such as order date and ship date, but nothing when the table is sorted by `a`. A comparison on `b` then takes 4.0 ms on ARM64, against 0.9 for `b` packed alone and 2.2 dense. A user who compares `b - a` can already pack that difference as an array of its own. Corra reports the same trade [[9]](#ref-9).

### A file format

A prototype container over these blocks was compared with pyarrow 27 on the sales table of `delivery/apps/pandas_sales.py`: 16 million rows, seven columns, one thread, files in the page cache.

| | Prototype, ARM64 | Parquet, ARM64 | Prototype, x86-64 | Parquet, x86-64 |
|---|---:|---:|---:|---:|
| Size, MB | 146 | **134** | 146 | **134** |
| Write, ms | **109** | 1,318 | **156** | 670 |
| Read all columns, ms | **41** | 149 | **81** | 173 |
| Sum of one column where another equals a value, ms | **4.2** | 32.5 | **2.6** | 51.2 |
| Read one row | **5.8 µs** | 7.0 ms | **4.0 µs** | 6.5 ms |

The Parquet column is uncompressed pages with dictionary and delta encodings, the best of the variants tried for size and speed together. The comparison favours the prototype, which has no nulls, strings, checksums or versions.

It does not belong in this package. hotkernels makes NumPy calls faster, and a file format brings obligations that have nothing to do with that. As a separate project it would compete with Parquet, Vortex [[10]](#ref-10) and the FastLanes file format [[11]](#ref-11), and needs a user who cannot use those. The Arrow C Data Interface has no layout for packed integers, so a column would have to be decoded before it is shared, and `gather()` already returns an array that Arrow can wrap.

## How the measurements were made

- The timed code is C compiled with clang at `-O3`, on one thread. On x86-64 it is pinned to one performance core. Other jobs were running on that machine, so differences below 15% there are not evidence.
- Every result is compared with a scalar or NumPy reference before it is timed.
- The table of section 1 has 128 MB of other data read before each call, or was repeated that way with the same outcome, so it does not describe a payload that stays in the last-level cache.
- The tables of sections 2 and 4 are the best of five calls in a row on the same column. On the x86-64 machine a payload of 16 MB, which is `w = 8`, stays in the last-level cache between the calls, so its first scan is slower than the table says.
- Sizes in bits are computed for the best choice in each block and include headers and patches.
- Times through the lazy layer include the Python call and, for a mask, `np.count_nonzero` of it.

## References

1. <a id="ref-1"></a>Azim Afroozeh, Peter Boncz. 2023. The FastLanes Compression Layout: Decoding > 100 Billion Integers per Second with Scalar Code. *Proceedings of the VLDB Endowment*, 16(9), 2132–2144. <https://doi.org/10.14778/3598581.3598587>. Defines the interleaved block of 1,024 values and the permuted order that this layout does without.
2. <a id="ref-2"></a>M. Zukowski, S. Heman, N. Nes, P. Boncz. 2006. Super-Scalar RAM-CPU Cache Compression. *22nd International Conference on Data Engineering (ICDE'06)*, 59. <https://doi.org/10.1109/icde.2006.150>. Introduces patched frame of reference, and shows why exceptions are applied after the loop.
3. <a id="ref-3"></a>D. Lemire, L. Boytsov. 2015. Decoding billions of integers per second through vectorization. *Software: Practice and Experience*, 45(1), 1–29. <https://doi.org/10.1002/spe.2203>. Compares the patched schemes with plain SIMD packing, and describes the extra exceptions of a linked list.
4. <a id="ref-4"></a>Apache Parquet. Parquet encoding definitions, Delta Encoding (`DELTA_BINARY_PACKED`). <https://github.com/apache/parquet-format/blob/master/Encodings.md>. Specifies first differences packed above the smallest difference of a block, with wrapping arithmetic.
5. <a id="ref-5"></a>Tuomas Pelkonen, Scott Franklin, Justin Teller, Paul Cavallaro, Qi Huang, Justin Meza et al. 2015. Gorilla: a fast, scalable, in-memory time series database. *Proceedings of the VLDB Endowment*, 8(12), 1816–1827. <https://doi.org/10.14778/2824032.2824078>. The best-known use of second differences for timestamps, with codes of variable length.
6. <a id="ref-6"></a>Maximilian Kuschewski, David Sauerwein, Adnan Alhomssi, Viktor Leis. 2023. BtrBlocks: Efficient Columnar Compression for Data Lakes. *Proceedings of the ACM on Management of Data*, 1(2), 1–26. <https://doi.org/10.1145/3589263>. Measures how well a small sample of short runs chooses an encoding. The source to read on cascades.
7. <a id="ref-7"></a>Yihao Liu, Xinyu Zeng, Huanchen Zhang. 2024. LeCo: Lightweight Compression via Learning Serial Correlations. *Proceedings of the ACM on Management of Data*, 2(1), 1–28. <https://doi.org/10.1145/3639320>. Defines the linear model with packed residuals. It uses floating-point parameters, which this document avoids.
8. <a id="ref-8"></a>Azim Afroozeh, Leonardo X. Kuffo, Peter Boncz. 2023. ALP: Adaptive Lossless floating-Point Compression. *Proceedings of the ACM on Management of Data*, 1(4), 1–26. <https://doi.org/10.1145/3626717>. Defines the decimal encoding of floats with exceptions.
9. <a id="ref-9"></a>Hanwen Liu, Mihail Stoian, Alexander van Renen, Andreas Kipf. 2024. Corra: Correlation-Aware Column Compression. *arXiv*. <https://doi.org/10.48550/arXiv.2403.17229>. Measures the size and the query time of a column stored as a difference from another.
10. <a id="ref-10"></a>Vortex contributors. Vortex, source repository. <https://github.com/vortex-data/vortex>. A columnar format with nested encodings that compares packed and decimal arrays without decoding them.
11. <a id="ref-11"></a>Azim Afroozeh, Peter Boncz. 2025. The FastLanes File Format. *Proceedings of the VLDB Endowment*, 18(11), 4629–4643. <https://doi.org/10.14778/3749646.3749718>. Measures what each encoding adds to size and to decoding speed in a file.
