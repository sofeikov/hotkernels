# nanmean_all_f64 attempts (x86-64)

Attempt 1 is the naive C. The attempts after it are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine: the load average is given with each figure.

## 1. The naive C: one chain, the NaN test off it

- **Idea:** as on ARM64: one chain of additions in bottleneck's order, with the NaN test off the chain: a NaN adds +0.0 where bottleneck branches. The chain itself is the order, so nothing else can be taken off it.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Assembly: four elements loaded at a time, the NaN test and the count off the chain

- **Idea:** the ARM64 log's attempt 2 on this processor: load four elements, `vcmpunordpd` and `vandnpd` make a NaN +0.0, the mask is added to a vector count of NaN, and the four lanes are moved down (`vpermilpd`, `vextractf128`) to be added one after another by `vaddsd`; only the four `vaddsd` are on the chain. The elements left after the fours one at a time. clang makes of the naive C an unrolled loop that branches on each element's NaN test, with spills.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 6.4: 1.28x [1.27 – 1.28] over the naive C across the two timed tables. Random values: 2.44x at 16 (9.4 ns to 3.8), 2.29x at 64, 1.36x at 256, 1.06x at 1,024 and nothing from 4,096 on, where both run at the chain's two cycles an element (0.37 ns). With a NaN in one element of 1,000: 1.96x at 16, 1.70x at 64, 1.27x at 256, then 1.0x to 1.04x up to 4,096, and 1.15x to 1.49x from 65,536, where the naive C's branch on NaN mispredicts.
- **Kept:** yes
- **Notes:** the chain of `vaddsd` in bottleneck's order is two cycles an element on this processor and nothing that keeps the order can be faster; the gain is all in the work around it, which counts at small sizes, and in the branch the C takes on NaN.
