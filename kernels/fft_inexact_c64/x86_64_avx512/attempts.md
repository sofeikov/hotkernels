# fft_inexact_c64 (x86_64_avx512)

## 1. Initial AVX-512 Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4 with trailing radix-2 for odd `log2(n)`, 8 interleaved `complex64` elements per 512-bit `zmm` register (`vmovsldup`/`vmovshdup` + `vpermilps` + `vmulps` + `vfmaddsub231ps`, `vunpcklpd`/`vunpckhpd` + `vshuff64x2` 8x4 Stage-0 transpose, `vpandd`/`vpmaxud` Stage-0 decline check), specialized `m = 4` stage broadcasting `w1..w3` via `vbroadcastf64x4` and pairing two `k` blocks per `zmm` via `vinsertf64x4`/`vextractf64x4`, and 2x unrolled general radix-4 / radix-2 loops using `zmm0..zmm8` and `zmm16..zmm24` with zero spills.
- **check:** pass (`4,434` cases, native AMD EPYC 9B45 Zen 5 `c4d-standard-8`, `clang 21.1.8`).
- **compare vs x86_64 (Zen 5, load 10.49 -> 9.89, 5 rounds):** `1.178x` (`[1.172, 1.183]`) — **significantly faster** (`1.16x` at `16`, `1.16x` at `64`, `1.36x` at `256`, `1.52x` at `1,024`, `1.23x` at `4,096`, `1.11x` at `16,384`, `1.01x` at `65,536`, `1.02x` at `262,144`, `1.10x` at `1,048,576`).
- **Kept:** yes
