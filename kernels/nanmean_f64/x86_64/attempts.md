# nanmean_f64 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro. The one attempt is the C itself.

## 1. The naive C: NumPy's pairwise tree, a NaN read as +0.0

- **Idea:** the additions `np.sum` makes on NumPy's NaN-free copy, by recursion over NumPy's tree, and a count of the numbers; the compiler makes vector code of the eight running sums of a leaf.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked `np.nanmean` with NumPy's
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.
