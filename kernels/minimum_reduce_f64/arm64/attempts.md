# minimum_reduce_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance core), macOS, native, in the run for [issue 235](https://github.com/sofeikov/hotkernels/issues/235). **Every judge command in this run takes `--unlocked`**: the kernel is new, so its `spec.py` and `naive.c` arrive in the same pull request as its assembly and are not on `main`. They were written before the assembly and not changed by it, and `judge/` was not edited. The machine was busy throughout (load averages of 10 to 17, other kernel runs and builds sharing it), so every figure here is rough, and sizes from about 100,000 elements up the roughest.

**Where the order of the elements is relied on.** The spec's domain is the one `fmax_reduce_f64` was narrowed to ([docs/fmax-references-design.md](../../../docs/fmax-references-design.md)), and on it any order of `fmin` gives NumPy's bits: of two zeros of different sign the domain leaves only `+0.0` where a zero is the result, NaNs are of one bit pattern (two quiet NaNs give one of them; `FPCR.DN` is clear on macOS), and no NaN is signalling. Every attempt after the first reorders the elements on that ground.

## 1. Baseline: the scalar chain

- **Idea:** NumPy's own ARM64 loop, one `fmin` per element from `x[0]`; `fmin` propagates a NaN operand.
- **check:** pass (20,313 cases)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** starting point; the chain is one `fmin` latency per element.
