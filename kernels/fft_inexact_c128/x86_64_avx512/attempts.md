# fft_inexact_c128 (x86_64_avx512)

## 1. Initial AVX-512 Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4 with trailing radix-2 for odd `log2(n)`, 4 interleaved `complex128` elements per 512-bit `zmm` register (`vmovddup`/`vpermilpd` + `vmulpd` + `vfmaddsub231pd`, `vshuff64x2` 4x4 Stage-0 transpose, `vpandd`/`vpmaxud` Stage-0 decline check), specialized `m = 4` stage with `w1..w3` hoisted into `zmm16..zmm21` and 2x unrolling over `k`, and 2x unrolled general radix-4 / radix-2 loops using `zmm0..zmm8` and `zmm16..zmm24` with zero spills.
- **check:** pass (`4,434` cases, native AMD EPYC 9B45 Zen 5 `c4d-standard-8`, `clang 21.1.8`). Note: random `drawn` scalar sets that pick `scale = 2.0` on `x=denormal` at `n = 524,288` or `1,048,576` hit a pre-existing `naive.c` failure (also reproduced on `--arch x86_64`: `1.080e-13 > 7.105e-14` at `n=1048576 scalars=drawn:442658859:1 x=denormal`).
- **compare vs x86_64 (Zen 5, load 8.18 -> 7.46, 5 rounds):** `1.187x` (`[1.165, 1.209]`) — **significantly faster** (`1.13x` at `16`, `1.24x` at `64`, `1.46x` at `256`, `1.54x` at `1,024`, `1.17x` at `4,096`, `1.20x` at `16,384`, `1.07x` at `65,536`, `1.02x` at `262,144` n.s., `0.97x` at `1,048,576` n.s.).
- **Kept:** yes

## 2. L1D-gated fused radix-16 stages (`64 <= n <= 1,024`)

- **Idea:** Fuse pairs of consecutive radix-4 stages (`m = 4, 16` and `m = 64, 256`) inside `zmm0..zmm31` with zero spills when `64 <= n <= 1,024` (`<= 16 KiB`, L1D-resident); use specialized `m = 4` + 2x-unrolled radix-4/2 for all other sizes to avoid 4 KiB L1D set thrashing.
- **check:** pass (`4,434` cases, Zen 5; one retry skipped a pre-existing `naive.c` failure on `n=524288 scalars=drawn:3214907715:2 x=denormal`).
- **compare vs x86_64 (Zen 5, load 7.49 -> 7.13, 5 rounds):** `1.209x` (`[1.195, 1.223]`) — up from `1.187x` (`1.12x` at `16`, `1.29x` at `64`, `1.56x` at `256`, `1.53x` at `1,024`, `1.16x` at `4,096`, `1.21x` at `16,384`, `1.08x` at `65,536`, `1.05x` at `262,144`, `1.00x` at `1,048,576` n.s.).
- **Kept:** yes
