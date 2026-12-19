# isin_i32 attempts (arm64)

Siblings: `isin_i64`.

All runs on an Apple M1 Pro (macOS, ARM64), NumPy 2.5.5.

## 1. Baseline: port of `isin_i64` nibble-table and narrow/wide compare paths

- **Idea:** port `isin_i64/arm64/kernel.s` to 32-bit elements (16 elements = 64 bytes per step). Narrowing from 32 to 16 bits uses two `uqxtn`/`uqxtn2` pairs. Base-0 or signed-min-biased keys use 3-table nibble lookup (max key <= 4095, `n >= 64`), 4-table nibble lookup (span <= 65,534, `n >= 96`), or an 8-compare narrow loop for smaller `n`. Larger spans use `cmeq .4s` against all 8 broadcast test values.
- **check:** pass (22,125 cases)
- **compare:** not run (first version; `naive.c` baseline). `run`: **1.85x [1.84 – 1.87] over naive C**, **53.3x [51.32 – 55.28] over NumPy**.
- **Kept:** yes
- **Notes:** `mostly_misses`: **3.50x [3.46 – 3.54]** over naive C (3.91x–4.51x from 1,024 up), 188x over NumPy. `wide_values`: 0.98x [0.98 – 0.99] over naive C (matches clang's vectorized `cmeq .4s` loop from 256 up), 15.1x over NumPy. Close placement (16 bytes behind input): 1.01x vs apart, 4.24x vs naive C. Machine load was 40.78 -> 47.54 during timing.
