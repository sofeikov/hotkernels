# atan2_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Ubuntu, glibc 2.43), with `--unlocked` since the kernel is new (`docs/atan2-design.md`). Clean-room IEEE-754 double-precision `atan2` within 1 ULP of NumPy, no lookup table, no dependency on glibc or SVML.

## 1. Baseline: clean-room AVX2+FMA 4-element minimax polynomial

- **Idea:** 4-element `ymm` AVX2+FMA loop using the same clean-room algorithm as ARM64: integer `vpcmpgtq` on `|y|` and `|x|` (bit 63 clear, so signed compare is unsigned `>` and NaN always lands in `u`), domain check before any FP op with `(0, 0)` kept on the vector path (`den = (u == 0) ? 1.0 : den` via `vblendvpd`), reduction at `tan(pi/8)`, single `vdivpd` (`1.0 / den`) plus FMA residual `r_lo`, degree-10 minimax polynomial `P(r^2)` (2-way Horner, 11 constants in `.rodata`), `q * pi/4` split via `vfmsub213pd` + `vfmadd231pd`, and a clean-room scalar fallback (raising `FE_UNDERFLOW` on subnormal `y / x` to match glibc).
- **check:** pass, 88,797 cases.
- **compare:** n/a (first version). `run` (load average 4.4): 7.89x [7.87 – 7.90] over naive C overall, 9.70x [9.69 – 9.71] over NumPy. Random at 1,048,576: 1.94 ms vs 17.02 ms NumPy (8.76x; 10.3x overall). Gradients at 1,048,576: 2.01 ms vs 15.26 ms NumPy (7.58x; 9.17x overall). Close placement (output 16 bytes behind input): 0.99x.
- **Kept:** yes
- **Notes:** 20M-pair check against glibc 2.43 `libm` confirmed 0 elements > 1 ULP, 0 special-value mismatches, and 0 reported-flag mismatches.
