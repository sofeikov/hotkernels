# searchsorted_f32 attempts (arm64)

**Spec.** The spec and the naive C are new in this run's pull request, which also adds the binding: they were committed before the first line of assembly and not changed after. They are `searchsorted_f64`'s with float32 elements and needles, and more untimed boundary sets (either side of every power of two to 512). Because they are not on `main` to lock against, every judge command in this log was run with `--unlocked`.

All runs on an Apple M1 Pro, while other agents were running and timing on the same machine: the one-minute load average is given with each figure, which are indicative.

What the compiler does with `naive.c`: one search at a time with a branch per step, as for float64. NumPy's float32 search is faster than its float64 one: 88 us for 1,000 needles against 1,048,576 elements from Python, where the naive C takes 121 us.

## 1. Baseline: branchless lower bound, blocks of up to 256 needles swept once per step

- **Idea:** the power-of-two lower bound of `searchsorted_f64` and `searchsorted_i64`, with the bases of a block of needles kept as 32-bit integers in the block's own part of `out` (eight bytes per needle, so half of it is enough) and one sweep over the block per step, four needles to a vector register. A step for four needles is two `ldp` of their bases into general registers, four `ldr s` of the probes and three `ins` to gather them, one `fcmgt` against the four keys, an `and` with h and an `add`. The first step needs no gather. A NaN key compares false everywhere and is given its answer in the last sweep, which widens the bases to 64 bits in place from the end of the block down: the index of the first NaN of `a`, found once per call (a single load of `a[n - 1]` when `a` holds no NaN). Fewer than four needles go one at a time with `fcmp` and `csel`.
- **check:** pass, 226,574 cases
- **compare:** not applicable (first version). `run` at a load average of 5.5: 8.51x [8.47 – 8.54] over the naive C and 6.44x over NumPy; 64 needles 8.05x and 4.55x, 1,000 needles 8.98x and 9.13x.
- **Kept:** yes
- **Notes:** with 1,000 needles, 2.9 ns per needle at 1,024 elements, 11.8 ns at 1,048,576 and 27.4 ns at 16,777,216. The close-placement table is level (1.00x).
