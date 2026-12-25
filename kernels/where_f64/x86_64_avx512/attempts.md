# where_f64 (x86_64_avx512) attempts

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare where_f64 --arch x86_64_avx512 --against x86_64`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 64-element block, `vpcmpneqb` -> 64-bit `k`, mem-operand `vblendmpd`, `ALIGN_MIN=80`, `prefetcht0` on `a`/`b` | 10.05 -> 10.24 | `1.007x` `[0.977, 1.038]` | n.s. | 16 `prefetcht0` instructions per block hurt small/L2 sizes; missing `out` prefetch |
| v2 | Remove `prefetcht0`, bump `ALIGN_MIN=256`, keep mem-operand `vblendmpd` | 8.78 -> 6.89 | `1.007x` `[0.999, 1.016]` | n.s. | Improved 4K–16K (`1.04x–1.26x`) and 1M (`1.15x–1.21x`); regressed 4M–16M (`0.84x–0.89x`) |
| v3 | Reg-reg `vblendmpd` (4 `b` loads + 4 `a` loads + 4 blends + 4 stores), no prefetch | 5.44 -> 4.46 | `1.022x` `[1.016, 1.029]` | kept | Earlier run under load 4.13->5.36 hit `1.037x` `[1.024, 1.051]`; 1M `1.17x`, 4M `1.13x` |
| v4 | Interleave single-vector `load b, load a, blend, store` | 5.05 -> 6.17 | `1.007x` `[0.972, 1.044]` | reverted | Lost load overlap vs grouped v3 |
| v5 | Add L2/L3-gated `prefetcht0` (`PREFETCH_MIN_N=32768`) on `a`, `b`, `out` over v3 | 2.00 -> 1.78 | `1.018x` `[1.012, 1.024]` | reverted | Below 1.02x keep margin; Zen 5 stride prefetcher beat software prefetch at 1M |
| v6 | Switch v3 to integer-domain `vmovdqu64` + `vpblendmq` + `vmovntdq` (no prefetch) | 1.44 -> 1.34 | `1.046x` `[1.036, 1.057]` | **kept** | Clean run (no noisy warning); `half_true` `1.06x` (16K `1.20x`, 1M `1.50x`, 4M `1.12x`, 16M `1.09x`), `mostly_true` `1.04x` (1M `1.44x`, 4M `1.12x`) |
