# compress_i16 (x86_64_avx512) attempts

Requires `avx512_requires=("avx512vbmi2",)` (in `kernels/compress_i16/spec.py`) for `vpcompressw`.

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare compress_i16 --arch x86_64_avx512 --against x86_64 --unlocked`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 64-element block via `vpcmpneqb` + 2x register-form `vpcompressw zmm` + 64B stores; `zmm`/`ymm`/`xmm`/scalar tail | 9.92 -> 9.74 | `1.427x` `[1.358, 1.499]` | kept | Initial draft |
| v1 (clean) | Re-measured v1 on idle VM | 1.39 -> 1.30 | `1.297x` `[1.259, 1.336]` | **kept** | Clean run; `half_selected` `1.22x` (4K `2.71x`, 4M `1.47x`, 16M `1.32x`), `few_selected` `1.38x` (16K `2.28x`, 65K `1.55x`, 4M `1.46x`) |

## Note on 4 KiB store-to-load aliasing (`judge run`)

Under `uv run judge run compress_i16 --arch x86_64_avx512 --unlocked` (`load 1.24 -> 1.15`):
- Overall vs naive C: `5.19x` `[4.74, 5.68]` (`60.8x` vs NumPy; `193x` vs NumPy at 1K).
- When `out` is 16 bytes behind `x` (`half_selected`), false 4 KiB aliasing replay hits `n=16,384` (`1.7 us` vs `375.3 ns` apart, `0.22x`) and `n=262,144` (`24.3 us` vs `10.4 us` apart, `0.43x`), overall `0.80x` vs `apart` (`4.04x` vs naive C). The `apart` table also caught the same transient replay at `n=65,536` (`6.4 us` apart vs `4.3 us` at 16B behind, `1.48x`), explaining the isolated `0.68x–0.75x` dips at 16K–262K in `judge compare` while 4K hit `2.71x` and unaliased 16K/65K ran in `375 ns`/`1.5 us`.
