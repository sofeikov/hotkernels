# cummax_f64 attempts (x86-64)

The kernel is `kernel.s` beside this log, written on the Intel Core i5-14600KF. Entry 1 is the naive C it shipped as before, written on an Apple M1 Pro ([issue 235](https://github.com/sofeikov/hotkernels/issues/235)) without an x86-64 figure.

## 1. The naive C

- **Idea:** the scalar loop of `naive.c`, which on the spec's domain gives NumPy's bits in any order.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked calls with NumPy
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. `cumfmax_f64`'s kernel, with a test for a NaN in every block and a fill from the first NaN

- **Idea:** on the domain (no -0.0, one NaN pattern) the order of the maxima does not matter, so `cumfmax_f64`'s x86-64 loop serves as it is up to the first NaN, without its step that turns a NaN into minus infinity. Each block of eight gets one `vcmpunordpd` of its two vectors and a `vptest`; a block that holds a NaN is done one element at a time up to it, and from the NaN on the output is that NaN, stored a vector at a time with the last vector ending with the array. x[0] a NaN fills the whole output. The head that brings the output to a multiple of 32 bytes, the prefetch and the stores past the caches from 24 MB are `cumfmax_f64`'s.
- **check:** pass. The judge's cases do not reach the stores past the caches, so that path was tested outside the judge against `np.maximum.accumulate`, bit for bit: every size from 0 to 139 and five around 3,145,728 elements (24 MB), random and rising data, no NaN or two NaNs from 13 to 16 places (at the start, in the head, in the blocks, in the last pair, in the last three), `x` at two placements and `out` at four, eight guard elements either side of `out`, and `x` compared with what it held: 29,566 runs, no failure.
- **compare:** n/a (first assembly). `run`: 16: 2.08x, 1,024: 9.58x, 65,536: 10.0x, 1,048,576: 3.32x, 16,777,216: 2.66x on `random`, overall 5.22x [5.08 – 5.25]; `rising` 5.31x; `late_nan` 4.46x; 4.98x over naive C and 15.2x over NumPy in all.
- **Kept:** yes
- **Notes:** with the output 16 bytes behind the input, `run`'s second table is level with the output apart (1.10x overall, within 5% at every size but 1,048,576, where the placed-apart figure was the slower, 825 against 496 us).

### Domain change (issue 273): decline on signalling NaNs

Changed return type to `size_t` returning `HK_KERNEL_DECLINED` (`-1`) on a signalling NaN. Since every path already branches to `.Lnanat` on the first NaN, testing its quiet bit (bit 51) there and in `.Lone_check` adds zero instructions to the hot loops. Lint and cross-assembly checked on macOS; native x86-64 verification in Linux CI.
