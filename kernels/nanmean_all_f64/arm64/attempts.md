# nanmean_all_f64 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C, which runs at the latency of one `fadd` per element and so cannot be beaten bit for bit (attempt 2). Attempt 1 is the naive C. The attempts after it are assembly, on the Apple M1 Pro (macOS), native, with other jobs on the machine (other agents, CI runners): the load average is given with each figure. `judge check` runs with `--unlocked` throughout, because the spec and the naive C are new and not yet on `main`.

## 1. The naive C: one chain, the NaN test off it

- **Idea:** one chain of additions in bottleneck's order, with the NaN test off the chain: a NaN adds +0.0 where bottleneck branches. The chain itself is the order, so nothing else can be taken off it.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** the reference the assembly is judged against.

## 2. Assembly: pairs, the NaN test and the count off the chain

- **Idea:** load two elements, `fcmeq` and `and` to make a NaN +0.0, subtract the mask from a count of two lanes, and add the low lane and then the high one to the sum: every instruction but the two `fadd` is off the chain.
- **check:** pass (after a first try failed at n=3: a scalar `sub` on the count's low lane cleared its high lane, so the lanes are now added before an odd last element)
- **compare:** n/a (first assembly). `run` at a load average of 8 to 14: 1.01x [1.00 – 1.01] over the naive C; 1.10x at 16 elements, 1.00x from 1,024 on, both 0.9 ns per element.
- **Kept:** no: no faster than the C. The naive C already keeps the test off the chain (`fcmp`, `fcsel`, `fadd`), and 0.9 ns per element is three cycles, the latency of one `fadd`, on which each addition of bottleneck's order waits. Nothing that keeps that order can be faster. bottleneck's own loop has the branch on the chain and takes about 1.55 ns per element.
