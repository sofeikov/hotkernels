# tanh_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `tanh` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: branchless 8-lane AVX2+FMA with pre-FP integer masking and `vdivps`

- **Idea:** fully branchless 8-lane AVX2+FMA loop (`.Lvec8`). Special lanes (`|x| < 2^-12`, `|x| >= 9.010914f`, or NaN) are masked to `0.0f` in integer registers before any FP op. Small range (`|x| < 0.625f`) evaluates a degree-11 odd minimax polynomial; medium range evaluates `1 - 2 / (exp(2*a) + 1)` using `vdivps`.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 94.21% exact, 0 > 1 ULP across 5,000,000 finite elements; NaN/Inf exact.
- **run:** 5.73x [5.55 – 5.92] over naive C overall, 3.76x [3.75 – 3.77] over NumPy. Random at 1,048,576: 531.7 us vs 1.38 ms NumPy (2.56x) and 3.13 ms naive C (5.82x); at 16,777,216: 9.32 ms vs 26.15 ms NumPy (2.79x). Activations at 1,048,576: 540.0 us vs 1.37 ms NumPy (2.77x) and 3.13 ms naive C (5.45x); at 16,777,216: 9.14 ms vs 25.69 ms NumPy (2.80x). Close placement (out 16 bytes behind in): 0.67x vs apart overall (4.12x vs naive C) — 1,048,576: 573.7 us vs 572.2 us apart (1.00x); 4,194,304: 8.52 ms vs 2.36 ms apart (0.28x, 1.92x vs naive C); 16,777,216: 36.55 ms vs 9.18 ms apart (0.25x, 1.84x vs naive C).
- **Kept:** yes
