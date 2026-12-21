# erf_inexact_f32 attempts (arm64)

Clean-room IEEE-754 single-precision error function (`scipy.special.erf`) within 2 ULP of SciPy, no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: odd-symmetry deg-5 polynomial + `[3/4]` `erfcx` tail

- **Idea:** two 4-lane NEON vectors (8 elements) with homogeneous fast paths for all-small (`[2^-12, 1.0f)`) and all-tail (`[1.0f, 3.9192059f)`), plus a masked blend for mixed/special vectors. Pre-FP integer classification quiets NaNs with zero FP flags. Tail uses exact `TwoProd(a, a)` and degree-6 Cody-Waite `exp`.
- **check:** `PASS erf_inexact_f32 (arm64): 35,780 cases` (`--unlocked`, new spec on PR branch).
- **run (Apple M1 Pro, load 280.92 -> 269.53, ref drift 6.5%, `--unlocked`):**
  - `random`: 1,048,576 elements `1.70 ms` vs `3.26 ms` naive C (**1.92x**, [1.89–1.94]) and `16.80 ms` SciPy (**10.0x**, [9.41–10.71]); overall **2.14x** vs naive C, **12.4x** vs SciPy.
  - `black_scholes`: 1,048,576 elements `1.46 ms` vs `4.08 ms` naive C (**2.80x**, [2.63–2.98]) and `16.10 ms` SciPy (**11.0x**, [9.98–12.09]); overall **2.63x** vs naive C, **12.2x** vs SciPy.
  - Output 16 bytes behind input (1,048,576): `1.70 ms` vs `1.70 ms` apart (**1.00x**, n.s.) and `3.24 ms` naive C (**1.90x**).
- **Kept:** yes.
