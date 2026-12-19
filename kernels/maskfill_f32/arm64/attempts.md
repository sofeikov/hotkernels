# maskfill_f32 attempts (arm64)

Siblings: `maskfill_f64`.

All runs on an Apple M1 Pro (macOS, ARM64), NumPy 2.5.5.

## 1. Baseline: adaptive port of `maskfill_f64` to 16-element (64-byte) blocks

- **Idea:** port `maskfill_f64/arm64/kernel.s` to 32-bit elements. `Lscan` skips all-zero 16-byte mask blocks without touching `x`. Sparse halves (`<= 1` or `<= 2` set bits) store `s0` directly using `(clz & ~7) >> 1`. Dense runs blend four `q` registers using `cmtst`, four `tbl`s, and four `bsl`s (rewriting unselected elements with their own bits, so the binding continues to hold the GIL on ARM64).
- **check:** pass (103,706 cases)
- **compare:** not run (first version; `naive.c` baseline). `run`: **6.38x [6.30 – 6.47] over naive C**, **31.7x [31.53 – 31.79] over NumPy**.
- **Kept:** yes
- **Notes:** `half_selected`: **13.0x [12.49 – 13.55]** over naive C (30.3x–37.6x from 65,536 to 16,777,216), 61.0x over NumPy. `few_selected`: 3.13x [3.09 – 3.17] over naive C (4.28x–5.16x from 262,144 up), 16.4x over NumPy. Machine load was 40.82 -> 40.07 during timing.
