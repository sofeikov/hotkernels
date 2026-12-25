# compress_f32 (x86_64_avx512) attempts

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare compress_f32 --arch x86_64_avx512 --against x86_64`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 64-element block, `vpcmpneqb` -> 64-bit `k`, `SPARSE_MAX=4` scalar `tzcnt`/`blsr`, 4x register-form `vpcompressd` + full 64B stores | 10.44 -> 9.06 | `1.412x` `[1.385, 1.440]` | kept | Initial draft |
| v2 | Bump `SPARSE_MAX` from 4 to 6 on 64-element blocks | 7.19 -> 7.27 | `1.279x` `[1.271, 1.287]` | reverted | Two extra serial `bts`/`tzcnt`/`blsr` steps hurt `few_selected` (`1.50x` -> `1.21x`) |
| v1 (clean) | Re-measured v1 (`SPARSE_MAX=4`) on idle VM | 1.40 -> 1.31 | `1.404x` `[1.378, 1.431]` | **kept** | Clean run (no noisy warning); `half_selected` `1.33x` (4K `1.93x`), `few_selected` `1.48x` (1K `1.82x`, 65K `1.84x`, 262K `1.64x`) |
