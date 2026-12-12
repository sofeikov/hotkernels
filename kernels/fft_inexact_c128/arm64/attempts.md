# fft_inexact_c128 (arm64)

## 1. Initial NEON Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4 with trailing radix-2 for odd `log2(n)`, stage-packed unit-stride twiddles, `ld2`/`st2` hardware deinterleave/reinterleave (2 complex128 per iteration), separate intermediate (unscaled) and final (scaled + optional conjugate) loops, and branchless Stage-0 integer exponent check (`and` + `umax.4s`) declining on biased exponent `>= 0x700` without touching FP flags.
- **check:** pass (4,434 cases)
- **bench (Apple M1 Pro, load ~4):** 1.34x over `-O3` naive C overall (1.28x–1.40x across sizes), 4.59x over NumPy overall (1.76x–2.38x at 1,024–1,048,576, 5.63x–156x at 16–256). Close placement: 0.99x overall.
- **Kept:** yes
- **Notes:** Zero callee-saved FP registers touched; 80-byte integer save frame.

## 2. Batch all twiddle ld2 loads upfront into v2-v7

- **Idea:** Preload `w1`, `w2`, `w3` into `v2..v7` before the three complex multiplies in `Lradix4_mid_j` and `Lradix4_final_j` to eliminate the `v24, v25` reuse chain.
- **check:** pass (`4,434 cases`)
- **compare vs HEAD (ARM64 M1 Pro):** `0.970x` (`[0.967, 0.974]`) — significantly slower (`0.95x–0.98x` across sizes). Grouping 7 `ld2` loads upfront stalled Firestorm's load-to-use scheduling vs interleaving each `ld2` right before its multiply.
- **Kept:** no

## 3. Specialized unrolled m = 4 stage with resident twiddles and post-index stride

- **Idea:** When `n >= 32` (`4 * 4 < n`), specialize `m = 4` right after Stage 0: keep `w1[0..1]`, `w2[0..1]`, `w3[0..1]` in `v2..v7` and `w1[2..3]` in `v0..v1` (stashing scalar `scale` in dead `x19`), unroll `j = 0,1` and `j = 2,3` in `Lradix4_m4_k`, and step read/write pointers directly (`#224` dst post-index) with zero inner branch or per-`k` pointer recomputation.
- **check:** pass (`4,434 cases`)
- **compare vs HEAD (ARM64 M1 Pro):** `1.022x` (`[1.021, 1.023]`) — significantly faster (`1.03x–1.04x` at `64–4,096`, `1.02x` at `16,384–65,536`, `1.01x` at `262,144`).
- **Kept:** yes
