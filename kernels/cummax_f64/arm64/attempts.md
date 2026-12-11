# cummax_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance core), macOS, native, in the run for [issue 235](https://github.com/sofeikov/hotkernels/issues/235). **Every judge command in this run takes `--unlocked`**: the kernel is new, so its `spec.py` and `naive.c` arrive in the same pull request as its assembly and are not on `main`. They were written before the assembly and not changed by it, and `judge/` was not edited. The machine was busy throughout (load averages of 10 to 17, other kernel runs and builds sharing it), so every figure here is rough, and sizes from about 100,000 elements up the roughest.

**Where the order of the elements is relied on.** The spec's domain is the one `cumfmax_f64` was narrowed to ([docs/fmax-references-design.md](../../../docs/fmax-references-design.md)), and on it any order of `fmax` gives NumPy's bits: the domain has no `-0.0`, NaNs are of one bit pattern (two quiet NaNs give one of them; `FPCR.DN` is clear on macOS), and no NaN is signalling. Every attempt after the first reorders the elements on that ground.

## 1. Baseline: the scalar chain

- **Idea:** NumPy's own ARM64 loop, one `fmax` per element from `x[0]`, each result stored.
- **check:** pass (20,368 cases)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** starting point; the chain is one `fmax` latency per element.

## 2. `cumfmax_f64`'s kernel with `fmax`, and a fill once M is NaN

- **Idea:** the order does not matter within the domain, so the tuned kernel of `cumfmax_f64` with `fmax` for `fmaxnm`: blocks of 16 from `x[0]`, each flat (the block's maximum does not change M), rising (a copy) or general (a prefix maximum by Sklansky steps, then M brought in). One path more: a NaN fails the flat and the rising tests, so after the block that holds the first NaN every block would go the general way; when the flat test fails and M is a NaN, every output from there on is M, and a fill loop stores it with `stnp`. `cumfmax_f64`'s log was not repeated: its attempts 3 to 11 are in the kernel as ported.
- **check:** pass (20,368 cases)
- **compare:** significantly faster, 3.77x [3.69 – 3.85] (load average 8.8 to 10.4; the judge flagged the machine as noisy, its reference loop changing by 10.5%)
- **Kept:** yes
- **Notes:** `random` 3.78x, `rising` 3.65x, `late_nan` 3.89x. 3.3 ns at 16 (2.1x), 0.11 ns per element at 4,096 (5.8x), 0.21 ns at 1,048,576 (3.3x). `late_nan` is as fast as `random`: from its NaN on the fill stores M sixteen elements at a time, as the flat loop does. The fill was not timed apart from the port.

### Domain change (issue 273): decline on signalling NaNs

Changed return type to `size_t` returning `HK_KERNEL_DECLINED` (`-1`) on a signalling NaN. Direct bit test at `n = 1`; `FPSR.IOC` checked on entry/exit (including `Lfill` and before `Lrising`, clearing false `IOC` from `fcmge` on `Lrising_fail` before `GENERAL` runs `fmax`), adding zero instructions to the hot loops. Passed all 29,817 cases.
