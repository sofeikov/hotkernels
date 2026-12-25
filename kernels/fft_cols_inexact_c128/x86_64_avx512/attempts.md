# fft_cols_inexact_c128 (x86_64_avx512)

## 1. Initial AVX-512 cross-column Stockham radix-4 / radix-2 kernel

- **Idea:** Zero-transpose cross-column Stockham radix-4/2 broadcasting twiddles across 4 columns per 512-bit `zmm` register (`vbroadcastsd zmm`) with `ymm` 2-col and `xmm` 1-col tails, keeping `w1..w3`, conjugation mask, and scale resident in `zmm24..zmm31` across the row loop.
- **check:** pass (`8,090` cases, native AMD EPYC 9B45 Zen 5 `c4d-standard-8`, `clang 21.1.8`).
- **compare vs x86_64 (Zen 5, load 8.15 -> 7.19, 5 rounds):** `1.113x` (`[1.105, 1.122]`) — **significantly faster** (`random`: `1.10x`, `cols_4`: `1.09x`, `cols_16`: `1.13x`, `ifft_forward`: `1.12x`; up to `1.36x` at `n=64 cols_16`).
- **Kept:** yes

## 2. Specialized zero-branch loops for `b = 4`, `b = 8`, and `b = 16`

- **Idea:** Add `COL_R4_QUAD` macro and specialized branch-free inner row loops for `b = 4` (1 `zmm`), `b = 8` (2 `zmm`s in parallel), and `b = 16` (4 `zmm`s in 2 parallel pairs) in intermediate and final radix-4 stages, removing inner column loop branches, tail checks, and gap additions across all timed column widths and tiled strips.
- **check:** pass (`8,090` cases, Zen 5).
- **compare vs x86_64 (Zen 5, load 6.24 -> 5.44, 5 rounds):** `1.156x` (`[1.149, 1.164]`) — up from `1.113x` (`random`: `1.12x`, `cols_4`: `1.17x` up to `1.45x` at `256`, `cols_16`: `1.16x` up to `1.39x` at `64`, `ifft_forward`: `1.17x` up to `1.36x` at `64`).
- **Kept:** yes
