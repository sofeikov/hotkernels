# fft_inexact_c128 (x86_64)

## 1. Initial AVX2+FMA Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4 with trailing radix-2 for odd `log2(n)`, stage-packed unit-stride twiddles, two interleaved `complex128` elements per YMM register (`vpermilpd` + `vmulpd` + `vfmaddsub231pd` complex multiply, `vpermilpd` + `vxorpd` `-i` rotation), separate intermediate and final scaled loops, and Stage-0 integer AVX2 exponent check (`vpand` + `vpmaxud`) declining on biased exponent `>= 0x700` without touching FP flags.
- **check:** pass (4,434 cases, native Intel Core i5-14600KF)
- **bench (Intel Core i5-14600KF, load ~5):** 1.61x over `-O3` naive C overall (2.11x–2.25x at 16–1,024, 1.72x at 16,384, 1.40x at 65,536, 1.13x at 1,048,576), 6.52x over NumPy overall (4.62x at 1,024, 2.23x at 16,384, 3.03x at 65,536, 2.56x at 262,144, 1.95x at 1,048,576). Close placement: 0.97x overall (0.69x at 65,536 due to power-of-two L1D cache set aliasing at +16B offset: 357.6 us vs 247.4 us apart; 0.99x–1.23x at all other sizes).
- **Kept:** yes

## 2. Specialized unrolled m = 4 stage with resident twiddles in ymm9-ymm13

- **Idea:** When `n >= 32`, specialize `m = 4` right after Stage 0 with `w1_lo..w2_hi` cached in `ymm9..ymm13`, unrolled `j=0,1` and `j=2,3`, and fixed `[r12 + disp]` stores to cut inner loop overhead and pointer adds.
- **check:** pass (`4,434 cases`, Intel Core i5-14600KF)
- **compare vs HEAD (x86_64 i5-14600KF):** `0.999x` (`[0.997, 1.001]`) — no significant difference (`1.01x` at `64`, `1.00x` at all larger sizes; Raptor Cove already hides L1D twiddle loads and integer `add` uops).
- **Kept:** no
