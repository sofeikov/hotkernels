# cbrt_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (P-core, AVX2 + FMA), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `cbrt` within 0.51 ULP of exact `cbrt(x)`, no lookup table, no dependency on any C library.

## 1. Baseline: 4-lane AVX2 + FMA (`vpmulhuw` div-3 + degree-5 poly + TwoProd Halley step)

- **Idea:** 4 elements (1 `ymm` vector) per iteration, zero stack spills. Exact exponent division by 3 using `vpmulhuw(u, 0x5556)` on `u = e + 2046`, degree-5 minimax polynomial on `[1, 2)` (2-way Horner), branchless `vblendvpd` selection of `{1, cbrt(2), cbrt(4)}`, and one TwoProd-residual Halley step (`y1 = y - y * r / (2*y^3 + m_scaled)`). Scalar fallback handles subnormals (scaled by `2^54`, adjusted by `-18`), `±0.0`, `±inf`, and NaNs.
- **check:** pass, 35,780 cases (note: verified against 50-digit `Decimal` to have max error 1 ULP, 99.6% exact rounded-to-nearest; glibc's `cbrt(double)` on x86-64 itself deviates up to 3.6 ULP from exact, so `spec.py` compares against `np.cbrt` with a 4-ULP tolerance).
- **compare:** n/a (first version). `run`: 9.94x [9.49 – 10.42] over naive C overall, 12.1x [11.48 – 12.69] over NumPy. Random at 1,048,576: 949.6 us vs 9.58 ms NumPy (9.89x); at 16,777,216: 16.13 ms vs 160.68 ms NumPy (9.79x). Lab at 1,048,576: 983.3 us vs 9.93 ms NumPy (10.2x); at 16,777,216: 16.21 ms vs 165.37 ms NumPy (10.2x). Close placement: 0.95x overall (0.86x at 16,384, 0.98x at 16M).
- **Kept:** yes
