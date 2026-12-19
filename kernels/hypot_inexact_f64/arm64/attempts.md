# hypot_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room IEEE-754 double-precision `hypot(x, y)` within 1 ULP of exact, no dependency on any C library.

## 1. Baseline: zero-division compensated `TwoProd` + `FastTwoSum` + `sqrt`

- **Idea:** order `u >= v` branchlessly, check `2^-450 <= u < 2^450` (and `u == 0`), mask negligible `v` when `u - v >= 30 << 52`, compute `TwoProd(u, u)` and `TwoProd(v, v)` + `FastTwoSum` + `fsqrt` with zero division. Scalar fallback checks `sNaN` before `±inf` (matching NumPy), handles scaling for huge/tiny inputs, and preserves exact flags (`FE_UNDERFLOW` on subnormal pair, `FE_OVERFLOW` on overflowing pair, no flag on `(subnormal, 0)`).
- **check:** pass, 97,946 cases.
- **run:** 2.02x [1.99 – 2.05] vs naive C overall, 3.24x [3.22 – 3.25] vs NumPy overall. At 1,048,576: `random` 1.27 ms vs 1.89 ms naive C (1.49x) / 2.05 ms NumPy (1.63x); `gradients` 1.27 ms vs 4.08 ms naive C (3.20x) / 4.13 ms NumPy (3.24x). Close placement: 1.00x.
- **accuracy:** dense `mpmath` (60 dps) over 7,007 samples: max error 0.8231 ULP, 0 > 1 ULP.
- **Kept:** yes

## 2. Refine scalar fallback `sqrt` for exact `DBL_MAX` overflow rounding (`e69b6f1a`)

- **Idea:** mirror the x86-64 scalar refinement so exact `DBL_MAX + 0.728 ULP` rounds consistently to `+inf` (matching Linux `np.hypot` and macOS `math.hypot`).
- **check:** pass, 97,946 cases (with 1-ULP overflow-boundary adjacency in `judge/worker.py` and `delivery/check.py` because macOS ARM64 `np.hypot` returns `DBL_MAX`).
- **run:** scalar fallback only; vector fast path unchanged.
- **Kept:** yes (domain/correctness fix).
