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

## 3. Leaves in pairs, side by side

- **Idea:** `sum_f64`'s pair: a node whose two halves are leaves summed in one loop with four running sums, half the steps of the walk, the shorter leaf padded with a block of +0.0 (no NaN, so the count is untouched).
- **check:** pass
- **compare:** no significant difference, 0.993x [0.977 – 1.010]
- **Kept:** no
- **Notes:** load average 5.7. 0.94x to 1.06x by size. One leaf at a time is not held back by its chains of additions here: four vector instructions a vector take 1.33 cycles, and two chains have a block each 2.67 cycles.

## 4. `prefetcht0` 2 KB ahead in every leaf

- **Idea:** from memory the kernel reads about 22 GB/s; `sum_f64` gained from prefetching.
- **check:** pass
- **compare:** significantly slower, 0.885x [0.859 – 0.911]
- **Kept:** no
- **Notes:** load average 11. 1.11x and 1.16x at 16,777,216 and 4,194,304, but 0.76x to 0.90x up to 262,144.

## 5. The prefetch only from 1,048,576 elements, in a second copy of the leaf loop

- **Idea:** attempt 4 where it helps only; the leaf picks its loop on n.
- **check:** pass
- **compare:** significantly slower, 0.900x [0.868 – 0.934]
- **Kept:** no
- **Notes:** load average 11. 1.11x to 1.14x from 1,048,576, and still 0.79x to 0.91x below, where the new loop never runs: the branch moved the old loop.

## 6. Attempt 5 with both loops aligned to 32 bytes

- **Idea:** `.p2align 5` before each leaf loop, to take the placement out of attempt 5.
- **check:** pass
- **compare:** significantly faster, 1.032x [1.027 – 1.037]
- **Kept:** yes
- **Notes:** load average 9.4. 0.98x to 1.00x up to 262,144 (n.s. at most sizes), 1.08x at 1,048,576, 1.20x at 4,194,304 (1.04 ms), 1.15x at 16,777,216 (5.57 ms).

## 7. Two blocks a step in the leaf loop without the prefetch

- **Idea:** halve the loop's own instructions and give the out-of-order core two blocks' loads at once; a leaf with an odd number of blocks adds one block alone first. The running sums are the same two registers, so the order of the additions is unchanged.
- **check:** pass
- **compare:** significantly faster, 1.037x [1.034 – 1.039]
- **Kept:** yes
- **Notes:** load average 5.2. 1.00x to 1.02x up to 16,384, 1.16x at 65,536 and 1.18x at 262,144 (23.2 us), where the array is in the second-level cache; n.s. from 1,048,576, where the prefetching loop runs. At 4,096: 294.1 ns, about 1.5 cycles a vector of four.
