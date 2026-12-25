# fft_inexact_c64 (x86_64_avx512)

## 1. Initial AVX-512 Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4 with trailing radix-2 for odd `log2(n)`, 8 interleaved `complex64` elements per 512-bit `zmm` register (`vmovsldup`/`vmovshdup` + `vpermilps` + `vmulps` + `vfmaddsub231ps`, `vunpcklpd`/`vunpckhpd` + `vshuff64x2` 8x4 Stage-0 transpose, `vpandd`/`vpmaxud` Stage-0 decline check), specialized `m = 4` stage broadcasting `w1..w3` via `vbroadcastf64x4` and pairing two `k` blocks per `zmm` via `vinsertf64x4`/`vextractf64x4`, and 2x unrolled general radix-4 / radix-2 loops using `zmm0..zmm8` and `zmm16..zmm24` with zero spills.
- **check:** pass (`4,434` cases, native AMD EPYC 9B45 Zen 5 `c4d-standard-8`, `clang 21.1.8`).
- **compare vs x86_64 (Zen 5, load 10.49 -> 9.89, 5 rounds):** `1.178x` (`[1.172, 1.183]`) — **significantly faster** (`1.16x` at `16`, `1.16x` at `64`, `1.36x` at `256`, `1.52x` at `1,024`, `1.23x` at `4,096`, `1.11x` at `16,384`, `1.01x` at `65,536`, `1.02x` at `262,144`, `1.10x` at `1,048,576`).
- **Kept:** yes

## 2. Fused radix-16 stages (all `m >= 16`)

- **Idea:** Fuse pairs of consecutive radix-4 stages (`16 * m <= n`) completely inside `zmm0..zmm31` with zero intermediate memory pass and zero spills (4 Stage-A butterflies sharing one twiddle load into `zmm0..zmm15`, then 4 Stage-B butterflies straight to `dst`; `zmm30 = conj`, `zmm31 = scale * conj`).
- **check:** pass (`4,434` cases, Zen 5).
- **compare vs x86_64 (Zen 5, load 8.48 -> 7.96, 5 rounds):** `1.117x` (`[1.109, 1.125]`) — huge L1D wins (`1.47x` at `256`, `1.64x` at `1,024`, `1.35x` at `4,096`), but regressed above L1D (`0.76x` at `65,536`, `0.82x` at `262,144`, `0.93x` at `1,048,576`) because 16 reads at 4 KiB-multiple strides exceed Zen 5's 12-way L1D associativity.
- **Kept:** no (replaced by L1D-gated version below)

## 3. L1D-gated fused radix-16 stages (`n <= 4,096`)

- **Idea:** Gate fused radix-16 to `n <= 4,096` (`<= 32 KiB`, fits inside Zen 5's 48 KiB L1D) and use 2x-unrolled radix-4/2 for `n > 4,096`.
- **check:** pass (`4,434` cases, Zen 5; note random `drawn` scalar `scale = 2.0` on `x=denormal` at `n = 1,048,576` hit the same pre-existing `naive.c` quirk).
- **compare vs x86_64 (Zen 5, load 6.77 -> 6.31, 5 rounds):** `1.200x` (`[1.194, 1.206]`) — up from `1.178x` (`1.16x` at `16`, `1.15x` at `64`, `1.47x` at `256`, `1.61x` at `1,024`, `1.33x` at `4,096`, `1.10x` at `16,384`, `1.01x` at `65,536`, `1.01x` at `262,144` n.s., `1.09x` at `1,048,576`).
- **Kept:** yes
