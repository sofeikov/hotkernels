# maskfill_f64 (x86_64_avx512) attempts

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare maskfill_f64 --arch x86_64_avx512 --against x86_64`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 64-byte alignment, 64-element block, `vpcmpneqb` -> 64-bit `k`, `SPARSE_MAX=4` stackless scalar `tzcnt`/`blsr`, 8x masked `vmovupd [dst]{k}, zmm0`, `prefetcht0` | 8.46 -> 9.02 | `1.435x` `[1.423, 1.448]` | kept | Initial draft |
| v2 | Bump `SPARSE_MAX` from 4 to 6 on 64-element blocks | 4.46 -> 5.22 | `1.337x` `[1.327, 1.347]` | reverted | Two extra serial `tzcnt`/`blsr` steps hurt `few_selected` (`1.42x` -> `1.24x`) |
| v1 (clean) | Re-measured v1 (`SPARSE_MAX=4`) on idle VM | 1.50 -> 1.39 | `1.425x` `[1.399, 1.452]` | **kept** | Clean run (no noisy warning); `half_selected` `1.44x` (256–4K `2.05x–2.07x`, 65K `2.00x`), `few_selected` `1.41x` (4K `1.99x`, 16K `1.80x`) |
