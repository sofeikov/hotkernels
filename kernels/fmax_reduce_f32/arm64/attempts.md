# fmax_reduce_f32 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `fmax_reduce_f64` (the other element width). After a kept change, check whether it carries to each.

All runs on an Apple M1 Pro (performance core), macOS, native, in the run for [issue 235](https://github.com/sofeikov/hotkernels/issues/235). **Every judge command in this run takes `--unlocked`**: the kernel is new, so its `spec.py` and `naive.c` arrive in the same pull request as its assembly and are not on `main`. They were written before the assembly and not changed by it, and `judge/` was not edited. The machine was busy throughout (load averages of 10 to 17, other kernel runs and builds sharing it), so every figure here is rough, and sizes from about 100,000 elements up the roughest.

**Where the order of the elements is relied on.** The spec's domain is the one `fmax_reduce_f64` was narrowed to ([docs/fmax-references-design.md](../../../docs/fmax-references-design.md)), and on it any order of `fmaxnm` gives NumPy's bits: of two zeros of different sign the domain leaves only `+0.0` where a zero is the result, NaNs are of one bit pattern (two quiet NaNs give one of them; `FPCR.DN` is clear on macOS), and no NaN is signalling. Every attempt after the first reorders the elements on that ground.

## 1. Baseline: the scalar chain

- **Idea:** one `fmaxnm` per element from `x[0]`, as `fmax_reduce_f64` began.
- **check:** pass (20,313 cases)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** starting point; the chain is one `fmaxnm` latency per element.

## 2. Vectors: `fmax_reduce_f64`'s kernel on four lanes

- **Idea:** the order does not matter within the domain (see above), so the shape of `fmax_reduce_f64`'s kernel with four lanes to a vector: up to 64 elements no loop, the first and the last 2 (8-byte loads), 4, 8, 16 or 32 elements as vectors that overlap in the middle, folded as a tree of `fmaxnm` and one `fmaxnmv` (the reduction across four lanes, where the float64 kernel has a pairwise one); from 65 elements eight four-lane accumulators, 32 elements per step, the last step the last 32 elements. The class is found from the bits of n - 1, one more test than the float64 kernel.
- **check:** pass (20,313 cases)
- **compare:** significantly faster, 12.87x [12.73 – 13.01] (load average 4 to 11)
- **Kept:** yes
- **Notes:** 1.3 ns at 16 (5.2x), 114 ns at 4,096 (0.028 ns per element, 22.7x), 51 us at 1,048,576 (13.1x): the float64 kernel's time per vector, with twice the elements in a vector.

### Domain change (issue 273): decline on signalling NaNs

Changed signature to `size_t fmax_reduce_f32(const float *x, float *result, size_t n)` returning `HK_KERNEL_DECLINED` (`-1`) on a signalling NaN so the binding drops `has_signalling_nan_f32` / `check_ahead_f32`. Hybrid: direct 32-bit test at `n = 1`, NEON top-halfword screen `(top16 << 1) + 0x0100 < 0x0080` for `n = 2..256` with cold scalar scan on hit, and `FPSR.IOC` for `n >= 257` (zero extra instructions in `Lloop`). Passed all cases.
