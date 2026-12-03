# nanmean_f64 attempts (x86-64)

All runs on the Intel Core i5-14600KF (performance core), Linux, native. The kernel was first written on an Apple M1 Pro and shipped on x86-64 as its naive C (attempt 1); the assembly from attempt 2 on takes the ARM64 kernel's idea (`kernels/nanmean_f64/arm64/`) and `sum_f64`'s x86-64 tree walk, with instructions chosen for this core. Other agents ran judges on the machine at the same time, so the load average is given with each figure.

## 1. The naive C: NumPy's pairwise tree, a NaN read as +0.0

- **Idea:** the additions `np.sum` makes on NumPy's NaN-free copy, by recursion over NumPy's tree, and a count of the numbers; the compiler makes vector code of the eight running sums of a leaf.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked `np.nanmean` with NumPy's
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure when it was written. `uv run judge run nanmean_f64` before attempt 2, load average 0.9: 4.2 ns at 16, 706.2 ns at 4,096, 300.3 us at 1,048,576, 11.02 ms at 16,777,216.

## 2. Assembly: the tree walked one leaf at a time, NaNs masked and counted

- **Idea:** `sum_f64`'s explicit stack walk without its pairs, quads and rotations, one leaf at a time. Each vector of four is `vcmpunordpd` with itself (a NaN mask), `vandnpd` (the NaN becomes +0.0), `vpsubq` of the mask from a counter (the NaNs; the count is n less them) and `vaddpd`: four vector instructions on this core's three vector ports, against the naive C's two passes. A leaf's running sums start at +0.0 rather than at its first block, which changes only the sign of a zero.
- **check:** pass
- **compare:** n/a (first assembly; `compare --against HEAD` has no `kernel.s` at HEAD to time)
- **Kept:** yes
- **Notes:** `judge run`, load average 6.4: 1.89x [1.88 – 1.90] over the naive C overall, 1.48x at 16, 2.27x at 4,096 (310.8 ns), 1.50x at 1,048,576 (182.4 us), 1.77x at 16,777,216 (6.43 ms); 43.2x over NumPy. At 4,096 that is about 1.6 cycles a vector of four, against the 1.33 of four instructions on three ports.
