# nanmean_all_f64 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro. The one attempt is the C itself.

## 1. The naive C: one chain, the NaN test off it

- **Idea:** as on ARM64: one chain of additions in bottleneck's order, with the NaN test off the chain: a NaN adds +0.0 where bottleneck branches. The chain itself is the order, so nothing else can be taken off it.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.
