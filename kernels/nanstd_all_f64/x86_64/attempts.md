# nanstd_all_f64 attempts (x86-64)

Attempt 1 is the naive C. The attempts after it are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine: the load average is given with each figure.

## 1. The naive C: one chain, the NaN test off it

- **Idea:** as on ARM64: one chain of additions in bottleneck's order, with the NaN test off the chain: a NaN adds +0.0 where bottleneck branches. The chain itself is the order, so nothing else can be taken off it.
- **check:** not run on x86-64 here; `judge check nanstd_all_f64 --unlocked` runs in the Linux CI job, and `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Assembly: nanmean_all_f64's loop for each pass, the tests off the chains

- **Idea:** both passes as `nanmean_all_f64`'s x86-64 kernel takes its one: four elements loaded at a time, `vcmpunordpd` and `vandnpd` make a NaN +0.0 (in the second pass after `vsubpd` of the broadcast mean, and `vmulpd` squares it after, rounded as bottleneck's x86-64 build rounds it), and the four lanes moved down and added one after another by `vaddsd`. The first pass counts the NaN in a vector.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 3.9: 1.09x [1.09 – 1.10] over the naive C across the four timed tables. Every table alike: 1.34x at 16 (13.2 ns to 9.9), 1.2x at 64, 1.11x at 256, 1.02x at 1,024 and nothing from 4,096 to 1,048,576; 1.06x to 1.16x at 16,777,216. With a NaN in one element of 1,000, 1.08x at 65,536.
- **Kept:** yes
- **Notes:** from 1,024 elements both run at the two chains' latencies, two cycles an element each (0.75 ns an element in all): the second pass cannot start before the first has given the mean. The gain is the work around the chains at small sizes.

## 3. The second pass one element at a time, no shuffle beside the chain

- **Idea:** a later `run` had attempt 2 at 0.87x and 0.95x of the naive C at 1,048,576 elements on random values (intervals 0.81 – 0.95 and 0.94 – 0.97), where the data comes from the third-level cache. The guess was the three shuffles per four elements of the second pass competing with the chain's `vaddsd` for a port; this takes the second pass as clang does, one `vmovsd`, `vcmpunordsd`, `vsubsd`, `vandnpd`, `vmulsd` and `vaddsd` per element.
- **check:** pass
- **compare:** significantly slower, 0.942x [0.941 – 0.943]
- **Kept:** no: significantly slower.
- **Notes:** 0.72x at 16 elements (9.7 ns to 13.5) and 0.91x at 256, the same from 4,096 to 1,048,576 in every table, 0.97x at 16,777,216. At 1,048,576 attempt 2 took 796 us here, as this did: the loss in that `run` was the noise of the shared cache, not the kernel.
