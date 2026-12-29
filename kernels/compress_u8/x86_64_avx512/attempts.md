# compress_u8 (x86_64_avx512) attempts

Requires `avx512_requires=("avx512vbmi2",)` (in `kernels/compress_u8/spec.py`) for `vpcompressb`.

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare compress_u8 --arch x86_64_avx512 --against x86_64 --unlocked`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 64-element block via `vpcmpneqb` + register-form `vpcompressb zmm` + 64B store; `ymm`/`xmm`/scalar tail | 8.58 -> 9.05 | `2.275x` `[2.224, 2.326]` | kept | Initial draft |
| v1 (clean) | Re-measured v1 on idle VM | 1.43 -> 1.34 | `2.236x` `[2.172, 2.302]` | **kept** | Clean run (no noisy warning); `half_selected` `2.24x` (16K `2.84x`, 65K `2.82x`), `few_selected` `2.23x` (256 `2.88x`, 16K `2.76x`) |
