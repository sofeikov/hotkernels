# unique_inverse_i64 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro. The one attempt is the C itself.

## 1. The naive C: one lookup per element

- **Idea:** `out[i] = table[x[i] - lo]` when the difference, as an unsigned number, is below `span`, and -1 otherwise. The ARM64 kernel's identity path (no lookup when the table is 0, 1, 2 and on) is the obvious first attempt in assembly, with AVX2's 64-bit compare in place of NEON's.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked `np.unique(x, return_inverse=True)` and the other flagged calls with NumPy's
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.
