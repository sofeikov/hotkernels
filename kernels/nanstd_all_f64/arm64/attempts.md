# nanstd_all_f64 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C, which already runs at the latencies of its two chains. Attempt 1 is the naive C. `judge check` runs with `--unlocked` throughout, because the spec and the naive C are new and not yet on `main`.

## 1. The naive C: one chain, the NaN test off it

- **Idea:** one chain of additions in bottleneck's order, with the NaN test off the chain: a NaN adds +0.0 where bottleneck branches. The chain itself is the order, so nothing else can be taken off it.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** `run` at a load average of 8 to 14: 2.3 ns per element from 1,024 elements on (9.5 us at 4,096), which is 7.4 cycles: three for the `fadd` of the first pass and four for the `fmadd` of the second, each waiting on the one before in bottleneck's order. No assembly was written: the instructions besides the two chains already run beside them, and the assembly of `nanmean_all_f64`, the first pass alone, was no faster than its C (that log's attempt 2).
