# compress_i16 attempts (arm64)

Siblings: `compress_u8`, `compress_f32`, `compress_f64`.

All runs on an Apple M1 Pro (macOS, ARM64), NumPy 2.5.5.

## 1. Baseline: sparse `rbit`+`clz` (64 elements) and dense 16-byte `tbl` (32 elements)

- **Idea:** same sparse/dense layout as `compress_u8`, for 2-byte elements. Sparse blocks copy `ldrh`/`strh`; dense 8-element blocks look up a 16-byte `tbl` permutation in a 4 KB table and advance `out` by `popcount * 2`.
- **check:** pass (22,379 cases)
- **compare:** not run (first version; `naive.c` baseline). `run`: **3.73x [3.69 – 3.77] over naive C**, **33.4x [32.93 – 33.80] over NumPy**.
- **Kept:** yes
- **Notes:** `half_selected`: 2.93x [2.90 – 2.97] over naive C, 51.5x over NumPy. `few_selected`: 4.76x [4.70 – 4.82] over naive C (up to 6.42x at 16,384), 21.6x over NumPy. Close placement (16 bytes behind input): 1.00x vs apart, 3.04x vs naive C. Machine load was 44.76 -> 41.85 during timing.
