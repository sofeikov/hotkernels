# minimum_reduce_f64 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `maximum_reduce_f64` (the other direction). After a kept change, check whether it carries to each.

The kernel is `kernel.s` beside this log, written on the Intel Core i5-14600KF. Entry 1 is the naive C it shipped as before, written on an Apple M1 Pro ([issue 235](https://github.com/sofeikov/hotkernels/issues/235)) without an x86-64 figure.

## 1. The naive C

- **Idea:** the scalar loop of `naive.c`, which on the spec's domain gives NumPy's bits in any order.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked calls with NumPy
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Vectors: the NaN-ignoring loop of `fmin_reduce_f64`, and a test for a NaN in every block

- **Idea:** `vminpd m, v, m` ignores a NaN at one instruction per vector, as in the x86-64 `fmin_reduce_f64`, and beside it each pair of vectors gets one `vcmpunordpd`, or-ed over the block and tested with `vptest`: at the first block that holds a NaN the kernel stops and finds the first NaN again from x, a vector at a time. Within the domain every NaN has one bit pattern, so that NaN is the result. Same paths by n as `fmin_reduce_f64`.
- **check:** pass
- **compare:** n/a (first assembly). `run`: 16: 4.94x, 1,024: 11.4x, 65,536: 11.5x, 1,048,576: 3.79x, 16,777,216: 2.07x; overall 6.41x [6.34 – 6.51] over naive C on `random`; on `some_nan` 2.08x [2.07 – 2.08], where both stop at the first NaN, some twenty elements in.
- **Kept:** yes
- **Notes:** the run was taken with other judges running. In the quieter `compare` of entry 3 of `maximum_reduce_f64`, the same loop with `vmaxpd` takes 42 ns at 1,024 elements, where `fmin_reduce_f64` takes 29: the compares share the two ports of `vminpd`.

### Domain change (issue 273): decline on signalling NaNs

Changed signature to `size_t minimum_reduce_f64(const double *x, double *result, size_t n)` returning `HK_KERNEL_DECLINED` (`-1`) on a signalling NaN. Since every vector path already branches to `.Lnan` / `.Lnansmall` on any NaN, checking the quiet bit (bit 51) there and in `.Lone` adds zero instructions to the hot loops. Lint and cross-assembly checked on macOS; native x86-64 verification in Linux CI.
