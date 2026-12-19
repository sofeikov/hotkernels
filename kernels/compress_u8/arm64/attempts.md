# compress_u8 attempts (arm64)

Siblings: `compress_i16`, `compress_f32`, `compress_f64`.

All runs on an Apple M1 Pro (macOS, ARM64), NumPy 2.5.5.

## 1. Baseline: sparse `rbit`+`clz` (64 elements) and dense 8-byte `tbl` (32 elements)

- **Idea:** normalize mask bytes with `umin #1` so any non-zero byte counts as True. For sparse 64-element blocks (while at least 65 remain), pack into a 64-bit word via `ushl` + `addp`, skip zero blocks without touching `x` or `out`, and extract up to 6 or 12 bytes via `clz` + `bic`. For dense stretches (32 elements as four 8-element blocks), pack each 8 normalized mask bytes into an 8-bit index via `mul`, look up an 8-byte `tbl` permutation in a 2 KB table, store 8 bytes, and advance by popcount.
- **check:** pass (22,379 cases)
- **compare:** not run (first version; `naive.c` baseline). `run`: **4.02x [4.02 – 4.03] over naive C**, **35.0x [34.63 – 35.45] over NumPy**.
- **Kept:** yes
- **Notes:** `half_selected`: 3.22x [3.22 – 3.22] over naive C (3.13x–3.80x across sizes), 54.1x over NumPy. `few_selected`: 5.03x [5.02 – 5.03] over naive C (up to 6.44x at 16,384), 22.7x over NumPy. Close placement (16 bytes behind input): 1.00x vs apart, 3.20x vs naive C. Machine load was 45.57 -> 44.65 during timing.
