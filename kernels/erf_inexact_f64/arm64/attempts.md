# erf_inexact_f64 attempts (arm64)

Clean-room IEEE-754 double-precision error function (`scipy.special.erf`) within 6 ULP of SciPy (`<= 1-2 ULP` from exact), no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: odd-symmetry deg-11 polynomial + `[6/7]` `erfcx` tail

- **Idea:** two 2-lane NEON vectors (4 elements) with homogeneous fast paths for all-small (`[2^-28, 1.0)`) and all-tail (`[1.0, 5.9215871957945083)`), plus a masked blend for mixed/special quads. Pre-FP integer classification quiets NaNs with zero FP flags. Tail uses exact `TwoProd(a, a)` and `exp_inexact_f64`'s Cody-Waite degree-12 `exp` with `FastTwoSum(1.0, r)`.
- **check:** `PASS erf_inexact_f64 (arm64): 35,780 cases` (`--unlocked`, new spec on PR branch).
- **run (Apple M1 Pro, load 279.85 -> 284.43, `--unlocked`):**
  - `random`: 1,048,576 elements `4.74 ms` vs `11.92 ms` naive C (**2.55x**, [2.48–2.63]) and `16.21 ms` SciPy (**3.46x**, [3.36–3.57]); overall **2.93x** vs naive C, **4.37x** vs SciPy.
  - `black_scholes`: 1,048,576 elements `4.04 ms` vs `11.85 ms` naive C (**2.94x**, [2.91–2.97]) and `14.16 ms` SciPy (**3.52x**, [3.48–3.56]); overall **3.24x** vs naive C, **4.34x** vs SciPy.
  - Output 16 bytes behind input (1,048,576): `4.48 ms` vs `4.52 ms` apart (**1.01x**, n.s.) and `11.49 ms` naive C (**2.56x**).
- **Kept:** yes.
