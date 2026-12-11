# fmin_reduce_f32 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `fmax_reduce_f32` (the other direction). After a kept change, check whether it carries to each.

The kernel is `kernel.s` beside this log, written on the Intel Core i5-14600KF. Entry 1 is the naive C it shipped as before, written on an Apple M1 Pro ([issue 235](https://github.com/sofeikov/hotkernels/issues/235)) without an x86-64 figure.

## 1. The naive C

- **Idea:** the scalar loop of `naive.c`, which on the spec's domain gives NumPy's bits in any order.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked calls with NumPy
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Vectors: `fmax_reduce_f64`'s quick way on eight lanes, with `vminps`

- **Idea:** within the spec's domain any order of the elements gives NumPy's bits, so `fmax_reduce_f64`'s exact path (NumPy's lanes, for the sign of a zero) is not needed, nor its or-ed sign bits: only its quick way. `vminps m, v, m` is m when v is a NaN, so with the running values starting at plus infinity a NaN costs nothing. Four vectors up to 32 elements, blocks of four vectors up to 255, blocks of eight from there with the loop's loads at multiples of 32 bytes; the last block overlaps the one before it. Below a vector, two overlapping 8- or 16-byte loads. A result of plus infinity sends the array through once more for a number; without one every element is a NaN, and x[0] is returned.
- **check:** pass
- **compare:** n/a (first assembly). `run`: 16: 4.00x, 1,024: 24.5x, 65,536: 22.8x, 1,048,576: 8.86x, 16,777,216: 2.43x; overall 11.4x [11.09 – 11.49] over naive C on `random`, 11.1x on `some_nan`; 8.83x over NumPy in all.
- **Kept:** yes
- **Notes:** from about a million elements the loop is bound by memory.

### Domain change (issue 273): decline on signalling NaNs

Changed signature to `size_t fmin_reduce_f32(const float *x, float *result, size_t n)` returning `HK_KERNEL_DECLINED` (`-1`) on a signalling NaN so the binding drops `has_signalling_nan_f32` / `check_ahead_f32`. Accumulates `~v & is_nan(v)` into `ymm15` via `SNAN4` and tests bit 22 once in `.Lfinish` (with 16-byte / 32-bit integer tests for `n < 8`). Lint and cross-assembly checked on macOS; native x86-64 verification in Linux CI.
