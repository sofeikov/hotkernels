# compress_f64 (x86_64_avx512) attempts

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare compress_f64 --arch x86_64_avx512 --against x86_64`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 32-element block, `vpcmpneqb` -> 32-bit `k`, `SPARSE_MAX=4` scalar `tzcnt`/`blsr`, 4x register-form `vpcompressq` | 9.63 -> 10.97 | `1.207x` `[1.201, 1.214]` | kept | `half_selected` `1.49x` (4K `2.12x`), `few_selected` `0.98x` (6% slower than AVX2 on sparse path) |
| v2 | 64-element block, `SPARSE_MAX=6` scalar `tzcnt`/`blsr`, 8x register-form `vpcompressq` | 7.85 -> 6.62 | `1.245x` `[1.227, 1.264]` | **kept** | Fixed `few_selected` from `0.98x` to `1.05x` (4K `1.07x`, 1M `1.06x`) |
| v2 (clean) | Re-measured v2 on idle VM | 1.42 -> 1.33 | `1.238x` `[1.226, 1.249]` | **kept** | `half_selected` `1.46x` (1K `1.91x`, 4K `2.03x`, 16K `2.04x`, 4M `1.23x`), `few_selected` `1.05x` |
