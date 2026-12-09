# nanmax_all_f64 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `nanmin_all_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C. The attempts after it are assembly, on the Apple M1 Pro (macOS), native, with other jobs on the machine (other agents, CI runners): the load average is given with each figure. `judge check` runs with `--unlocked` throughout, because the spec and the naive C are new and not yet on `main`.

## 1. The naive C: eight lanes, then the sign of a zero

- **Idea:** every result but a zero has one bit pattern among the elements equal to it, so the array can be taken eight elements at a time, each lane keeping bottleneck's test, and the lanes combined by value; a zero result then takes the sign of the last zero, and a result of the starting infinity is kept only if a number is present.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** the reference the assembly is judged against.

## 2. Assembly: eight accumulators of two lanes, `fcmle` and `bit`, then the sign of a zero

- **Idea:** bottleneck's test per vector of two elements, `fcmle` and `bit`, into eight accumulators, 16 elements per pass with the leftover elements one more block ending at the last element; pairs under 16 elements. The accumulators hold no NaN, so they are combined by value, and the two cases where that is not bottleneck's bits are fixed after: a zero takes the sign of the last zero, found from the end, and the starting infinity is NaN when no element is a number. The naive C's lanes are scalar code where this is two instructions per two elements.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 50 to 65: 1.68x [1.66 – 1.70] over the naive C overall; 1.6x to 2.1x up to 1,048,576 elements, 1.1x at 4,194,304 and no difference at 16,777,216, where both wait on memory.
- **Kept:** yes
- **Notes:** in the first-level cache about 0.085 ns per element, two instructions per vector of two on four vector pipes, which is that limit. A signalling NaN is never taken (`fcmle` is false for it), as with bottleneck's comparison.
