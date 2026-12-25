# nonzero_bool (x86_64_avx512) attempts

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare nonzero_bool --arch x86_64_avx512 --against x86_64`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 64-element block, `vpcmpneqb` -> 64-bit `k`, `SPARSE_MAX=4`, `zmm10..17` updated via `vpaddq` on both paths, 8x `vpcompressq` | 10.49 -> 8.53 | `1.244x` `[1.223, 1.266]` | kept | `half_selected` `1.17x`, `few_selected` `1.32x` |
| v2 | `SPARSE_MAX=6` and skip `vpaddq` on sparse/zero blocks (build `zmm10..17` from `r11` on dense entry) | 6.33 -> 5.59 | `1.258x` `[1.231, 1.285]` | kept | `half_selected` `1.20x` (65K `1.55x`), `few_selected` 4M `1.45x`, 16M `1.16x` |
| v3 | Keep zero-`vpaddq` sparse path with `SPARSE_MAX=4` | 1.38 -> 1.29 | `1.262x` `[1.220, 1.307]` | **kept** | Clean run; `half_selected` `1.20x` (256–65K `1.47x–1.55x`), `few_selected` `1.33x` (64–1M `1.47x–1.62x`) |
