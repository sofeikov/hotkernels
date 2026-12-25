# where_f32 (x86_64_avx512) attempts

Measured natively on `c4d-standard-8` (`AMD EPYC 9B45`, Zen 5, `threads_per_core=1`, `clang 21.1.8`) via `uv run judge compare where_f32 --arch x86_64_avx512 --against x86_64`.

| Version | Change | Load | Overall vs `x86_64` | Verdict | Notes |
|---|---|---|---|---|---|
| v1 | 64-element block, `vpcmpneqb` -> 64-bit `k`, mem-operand `vblendmps`, `ALIGN_MIN=80`, `prefetcht0` on `a`/`b` | 9.71 -> 8.64 | `1.037x` `[1.029, 1.044]` | kept | High load noise (32.8% ref drift) |
| v2 | Remove `prefetcht0`, bump `ALIGN_MIN=256`, keep mem-operand `vblendmps` | 6.45 -> 6.80 | `1.016x` `[0.999, 1.032]` | n.s. | 4K `1.18x`, 4M `1.12x–1.13x`, 262K `0.87x–0.89x` |
| v3 | Reg-reg `vblendmps` (4 `b` loads + 4 `a` loads + 4 blends + 4 stores), no prefetch | 3.91 -> 3.27 | `1.037x` `[1.032, 1.043]` | kept | 4K `1.16x–1.21x`, 65K `1.07x–1.14x`, 4M `1.51x`, 16M `1.07x–1.08x`; 262K `0.83x–0.84x` |
| v4 | Interleave single-vector `load b, load a, blend, store` | 6.76 -> 7.16 | `1.008x` `[0.998, 1.018]` | reverted | Lost load overlap vs grouped v3 |
| v5 | Add L2/L3-gated `prefetcht0` (`PREFETCH_MIN_N=65536`) on `a`, `b`, `out` over v3 | 1.86 -> 1.61 | `1.024x` `[1.005, 1.043]` | reverted | 4M dropped from `785 us` (`1.51x`) to `1.02 ms` (`1.25x`) |
| v6 | Switch v3 to integer-domain `vmovdqu32` + `vpblendmd` + `vmovntdq` (no prefetch) | 1.52 -> 1.41 | `1.028x` `[1.017, 1.038]` | **kept** | Clean run (no noisy warning); `half_true` `1.03x` (4K `1.18x`, 65K `1.21x`, 4M `1.36x`, 16M `1.06x`), `mostly_true` `1.02x` (4K `1.19x`, 4M `1.31x`, 16M `1.05x`) |
