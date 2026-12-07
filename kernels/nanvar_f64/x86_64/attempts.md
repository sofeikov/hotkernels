# nanvar_f64 attempts (x86-64)

All runs on the Intel Core i5-14600KF (performance core), Linux, native. The kernel was first written on an Apple M1 Pro and shipped on x86-64 as its naive C (attempt 1); the assembly from attempt 2 on is `nanmean_f64`'s x86-64 kernel walked twice (`kernels/nanmean_f64/x86_64/`), with the ARM64 kernel's second attempt (`kernels/nanvar_f64/arm64/attempts.md`) for the second walk. Other agents ran judges on the machine at the same time, so the load average is given with each figure.

## 1. The naive C: two walks of NumPy's pairwise tree, a NaN read as +0.0

- **Idea:** the operations `np.nanvar` makes on its NaN-free copy, by recursion over NumPy's tree: the sum and the count of the numbers, then the sum of the squared deviations, each square rounded before it is added (`FP_CONTRACT OFF`; `-std=c11` keeps GCC from fusing too). The compiler makes vector code of the eight running sums of a leaf.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked `np.nanvar` and `np.nanstd` with NumPy's
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure when it was written. In `uv run judge run nanvar_f64` with attempt 2, load average 10.7: 12.8 ns at 16, 1.8 us at 4,096, 550.0 us at 1,048,576, 18.84 ms at 16,777,216.

## 2. Assembly: nanmean_f64's walk twice, the second without masks for a finite mean

- **Idea:** the first walk is `nanmean_f64`'s kernel (attempt 6 there: one leaf at a time, `vcmpunordpd`, `vandnpd`, `vpsubq` into NaN counters, `vaddpd`; a prefetching copy of the leaf loop from 1,048,576 elements; both loops aligned to 32 bytes). The second walk, with a finite mean, is `vsubpd` of the vector from the mean with the load folded in, `vmulpd`, `vmaxpd` with +0.0 (which returns its second operand for a NaN, so a NaN's square becomes +0.0 and every other square stays), `vaddpd`: four vector instructions, no mask. `mean - x` squares to the same bits as `x - mean`. A mean that is not finite takes a masked second walk.
- **check:** pass
- **compare:** n/a (first assembly; `compare --against HEAD` has no `kernel.s` at HEAD to time)
- **Kept:** yes
- **Notes:** `judge run`, load average 10.7: 2.26x [2.25 – 2.28] over the naive C overall, 1.85x at 16, 2.93x at 4,096 (616.1 ns), 1.89x at 1,048,576 (290.9 us), 1.80x at 16,777,216 (10.45 ms); 40.4x over NumPy.

## 3. One of the second walk's two additions as `vfmadd231pd` with 1.0

- **Idea:** `sum_f64`'s attempt 6: `s + q * 1.0` rounded once is the addition `s + q`, and runs on the multiply ports instead of the adders, which the second walk's `vsubpd` and `vaddpd` share.
- **check:** pass
- **compare:** no significant difference, 0.996x [0.985 – 1.007]
- **Kept:** no
- **Notes:** load average 6.5. 0.97x to 1.02x by size.

## 4. Two blocks a step in the leaf loop without the prefetch, both walks

- **Idea:** `nanmean_f64`'s attempt 7: two blocks a step into the same two running sums, after one block alone for an odd number.
- **check:** pass
- **compare:** significantly faster, 1.059x [1.025 – 1.095]
- **Kept:** yes
- **Notes:** load average 3.2. 1.02x to 1.08x up to 16,384, 1.16x at 65,536 and 262,144 (47.1 us), where the array is in the second-level cache; 1.00x from 1,048,576, where the prefetching loop runs. At 4,096: 597.6 ns, about 1.5 cycles a vector of four in each walk.

## 5. The second walk's NaNs masked by a quiet compare of the square, not by `vmaxpd`

- **Idea:** a fix. `uv run delivery check` failed every `np.nanvar` and `np.nanstd` case, and the hooks removed themselves at install: `vmaxpd` raises the invalid-operation flag when an operand is a quiet NaN (`fmaxnm` on ARM64 does not), and the binding hands a call that raised a flag NumPy does not raise back to NumPy, so the self-test saw NumPy answer. The judge does not look at the flags. The finite walk now takes `vcmpunordpd` of the square with itself and `vandnpd`, five vector instructions a vector, the load still folded into `vsubpd`; the test for a finite mean is on its bits instead of `vsubsd` of the mean from itself, which raised invalid for an infinite mean.
- **check:** pass; `uv run delivery check --only nanvar`: 12,920 cases, 0 failed, the kernel took 4,846
- **compare:** significantly slower, 0.931x [0.928 – 0.935]
- **Kept:** yes, as a fix: the kernel at HEAD was not usable by the binding.
- **Notes:** load average 7.4. 0.89x at 4,096 (657.9 ns), 1.00x from 1,048,576. `judge run` after it: 2.11x [2.09 – 2.14] over the naive C.

## 6. No mask in the second walk for an array without NaNs

- **Idea:** the first walk counts the NaNs. With none, and a finite mean, no square is NaN, so the second walk is `vsubpd` (load folded), `vmulpd`, `vaddpd`: three vector instructions a vector. An array with NaNs keeps attempt 5's walk. The judge's timed arrays have no NaNs, so the figures are this path's; `np.nanvar` on an array with NaNs runs at attempt 5's speed.
- **check:** pass
- **compare:** significantly faster, 1.152x [1.149 – 1.155]
- **Kept:** yes
- **Notes:** load average 4.3. 1.16x at 16, 1.42x at 64, 1.25x at 4,096 (529.2 ns), 1.13x at 65,536, 1.00x to 1.02x from 1,048,576, where memory sets the pace.
