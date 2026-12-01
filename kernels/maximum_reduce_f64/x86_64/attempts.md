# maximum_reduce_f64 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro ([issue 235](https://github.com/sofeikov/hotkernels/issues/235)), and x86-64 assembly that could not be run there was not written. `fmax_reduce_f64` has x86-64 assembly to start from.

## 1. The naive C

- **Idea:** the scalar loop of `naive.c`, which on the spec's domain gives NumPy's bits in any order.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked calls with NumPy
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.
