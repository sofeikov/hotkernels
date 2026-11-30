# maximum_reduce_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance core), macOS, native, in the run for [issue 235](https://github.com/sofeikov/hotkernels/issues/235). **Every judge command in this run takes `--unlocked`**: the kernel is new, so its `spec.py` and `naive.c` arrive in the same pull request as its assembly and are not on `main`. They were written before the assembly and not changed by it, and `judge/` was not edited. The machine was busy throughout (load averages of 10 to 17, other kernel runs and builds sharing it), so every figure here is rough, and sizes from about 100,000 elements up the roughest.

**Where the order of the elements is relied on.** The spec's domain is the one `fmax_reduce_f64` was narrowed to ([docs/fmax-references-design.md](../../../docs/fmax-references-design.md)), and on it any order of `fmax` gives NumPy's bits: of two zeros of different sign the domain leaves only `+0.0` where a zero is the result, NaNs are of one bit pattern (two quiet NaNs give one of them; `FPCR.DN` is clear on macOS), and no NaN is signalling. Every attempt after the first reorders the elements on that ground.

## 1. Baseline: the scalar chain

- **Idea:** NumPy's own ARM64 loop, one `fmax` per element from `x[0]`; `fmax` propagates a NaN operand.
- **check:** pass (20,313 cases)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** starting point; the chain is one `fmax` latency per element.

## 2. Vectors: `fmax_reduce_f64`'s kernel with `fmax`

- **Idea:** the order does not matter within the domain (see above), so the tuned kernel of `fmax_reduce_f64` with `fmax` for `fmaxnm` and `fmaxp` for `fmaxnmp`: up to 32 elements no loop, the first and the last 2, 4, 8 or 16 elements as vectors that overlap in the middle; from 33 elements eight two-lane accumulators, 16 elements per step, the last step the last 16 elements. What `fmax_reduce_f64`'s log found about this loop (bound by its loads, no gain from `ldnp`, prefetch, a wider step or a branch-free dispatch) was not tried again: the instruction changed, and `fmax` has the latency and throughput of `fmaxnm` on this core.
- **check:** pass (20,313 cases)
- **compare:** significantly faster, 6.93x [6.73 – 7.14] (load average 4 to 10)
- **Kept:** yes
- **Notes:** 1.3 ns at 16 (5.1x), 219 ns at 4,096 (11.7x), 104 us at 1,048,576 (6.4x), the same on `some_nan`: `fmax` takes no longer on a NaN. A run that holds a NaN could stop at it; not tried, since the binding's runs are about 16 elements and the loop is bound by its loads.
