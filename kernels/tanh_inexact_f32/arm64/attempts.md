# tanh_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `tanh` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: branchless 4-lane NEON with pre-FP integer masking and `fdiv.4s`

- **Idea:** fully branchless 4-element loop with zero constant loads for the `exp` polynomial (`v8..v15, v22..v30`). Special lanes (`|x| < 2^-12`, `|x| >= 9.010914f`, or NaN) are masked to `0.0f` in integer registers before any FP op. Small range (`|x| < 0.625f`) evaluates a degree-11 odd minimax polynomial (`t1..t5`); medium range evaluates `1 - 2 / (exp(2*a) + 1)` with `fdiv.4s`.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 99.04% exact, 0 > 1 ULP.
- **run:** 3.39x over naive C overall, 1.93x over NumPy. Random at 1,048,576: 1.02 ms vs 1.22 ms NumPy (1.20x) and 3.84 ms naive C (3.76x). Activations at 1,048,576: 1.03 ms vs 1.26 ms NumPy (1.21x) and 5.39 ms naive C (5.21x). Close placement: 1.00x.
- **Kept:** yes

## 2. 8-element unroll (`Lvec8`) with `frecpe` + two Newton-Raphson `frecps` steps

- **Idea:** unroll to two independent 4-lane vectors and replace `fdiv.4s` with `frecpe` + 2 `frecps` NR iterations. Requires reloading `c2..c6` and recomputing integer masks at the blend due to register pressure.
- **check:** pass, 35,780 cases.
- **run:** regressed (noisy machine load ~64): 3.05x [3.00 – 3.10] over naive C overall, 1.73x [1.69 – 1.78] over NumPy. Random at 1,048,576: 1.18 ms vs 1.28 ms NumPy (1.08x) and 3.96 ms naive C (3.35x).
- **Kept:** no (reverted)

## 3. `Lvec4` with `frecpe` + two Newton-Raphson `frecps` steps overlapped with small poly

- **Idea:** keep `Lvec4` with zero constant reloads and no mask recomputation, replacing only `fdiv.4s` with `frecpe` + 2 `frecps` NR steps interleaved with the small polynomial.
- **check:** pass, 35,780 cases.
- **run:** regressed (noisy machine load ~85): 2.96x [2.90 – 3.01] over naive C overall, 1.67x [1.64 – 1.71] over NumPy. Random at 1,048,576: 1.23 ms vs 1.28 ms NumPy (1.04x) and 3.97 ms naive C (3.22x). On M1 Pro, the single `fdiv.4s` outperforms the 6-instruction NR sequence.
- **Kept:** no (reverted to attempt 1)
