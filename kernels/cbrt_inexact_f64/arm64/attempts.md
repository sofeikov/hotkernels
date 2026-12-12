# cbrt_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `cbrt` within 0.51 ULP of exact `cbrt(x)` (within 1 ULP of macOS `libm`), no lookup table, no dependency on any C library.

## 1. Baseline: 2-vector NEON exponent division by 3 + degree-5 poly + TwoProd Halley step

- **Idea:** two independent 2-lane NEON vectors (4 elements) per iteration, interleaved to hide `fdiv` latency. For normal nonzero `x`, exact exponent division by 3 via `u = e + 2046`, `q = (u * 0x5556) >> 16`, `rem = u - 3*q`, degree-5 minimax polynomial on `[1, 2)` (2-way Horner), scale by `{1, cbrt(2), cbrt(4)}`, then one TwoProd-residual Halley step `y1 = y - y * r / (2*y^3 + m_scaled)`. Scalar fallback handles subnormals (scaled by `2^54`, adjusted by `-18`), `±0.0`, `±inf`, and NaNs with no spurious FP flags.
- **check:** pass, 35,780 cases.
- **compare:** n/a (first version). `run`: 1.35x [1.34 – 1.35] over naive C overall, 1.94x [1.93 – 1.94] over NumPy. Random at 1,048,576: 1.92 ms vs 2.73 ms NumPy (1.43x); at 16,777,216: 30.56 ms vs 43.66 ms NumPy (1.43x). Lab at 1,048,576: 1.90 ms vs 2.72 ms NumPy (1.43x); at 16,777,216: 30.48 ms vs 43.53 ms NumPy (1.43x). Close placement: 1.00x.
- **Kept:** yes
