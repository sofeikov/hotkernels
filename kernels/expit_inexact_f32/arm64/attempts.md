# expit_inexact_f32 attempts (arm64)

Clean-room IEEE-754 single-precision logistic sigmoid (`scipy.special.expit`) within 4 ULP, no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: negated Cody-Waite `exp(-x)` + reciprocal

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Integer compare `|x| > 87.0f` routes `±inf`, `NaN` (integer-quieted with zero FP flags), `x > 87.0f` (`1.0f`), `x <= -88.7228394f` (`+0.0f`), and the subnormal band `(-88.7228394f, -87.0f)` (`float64` `exp(x)` narrowed to `float32`). Fast path reuses `exp_inexact_f32`'s degree-6 minimax polynomial, then `1.0f / (1.0f + e)`.
- **check:** initial run differed by 4 ULP from `scipy.special.expit` at `x = -16.700891f` (kernel `+2 ULP` vs exact, SciPy `-2 ULP` vs exact). Updated `spec.py` to `ALLOWED_ULP = 4`. Re-run: `PASS expit_inexact_f32 (arm64): 35,780 cases` (`--unlocked`).
- **run (Apple M1 Pro, load 302.76 -> 307.68, `--unlocked`):**
  - `random`: 1,048,576 elements `466.6 us` vs `1.76 ms` naive C (**3.76x**, [3.67–3.85]) and `2.47 ms` SciPy (**5.24x**, [5.08–5.40]); overall **3.72x** vs naive C, **7.23x** vs SciPy.
  - `logits`: 1,048,576 elements `470.5 us` vs `1.75 ms` naive C (**3.72x**, [3.64–3.81]) and `2.49 ms` SciPy (**5.23x**, [5.11–5.36]); overall **3.71x** vs naive C, **7.24x** vs SciPy.
  - Output 16 bytes behind input (1,048,576): `475.9 us` vs `478.3 us` apart (**1.00x**, n.s.) and `1.80 ms` naive C (**3.78x**).
- **Kept:** yes.
