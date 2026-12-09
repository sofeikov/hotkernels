# nanmax_all_f64 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `nanmin_all_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C. The attempts after it are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine: the load average is given with each figure.

## 1. The naive C: eight lanes, then the sign of a zero

- **Idea:** as on ARM64: every result but a zero has one bit pattern among the elements equal to it, so the array can be taken eight elements at a time, each lane keeping bottleneck's test, and the lanes combined by value; a zero result then takes the sign of the last zero, and a result of the starting infinity is kept only if a number is present.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Assembly: eight `vmaxpd` accumulators, blocks of 32 overlapping at the end, then the sign of a zero

- **Idea:** `vmaxpd m, v, m` is bottleneck's test on four elements in one instruction: it gives m when v is a NaN, and of two equal values keeps the earlier, which differs from bottleneck only for a zero. Eight accumulators from the starting infinity cover the latency of four cycles at two per cycle; blocks of 32 elements, the leftover elements one more block ending at the last element. Under 32 elements, the first and last 16, 8 or 4 elements as eight, four or two vectors, and one element at a time under 4. The accumulators hold no NaN and are combined by value; a zero result then takes the sign of the last zero, found from the end, and the starting infinity becomes NaN when no element is a number.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 5.1: 3.00x [2.98 – 3.12] over the naive C overall; 1.9x at 16, 5.5x at 1,024, 7.0x at 4,096 (123 ns, 0.03 ns per element), 2.8x at 262,144, 1.3x to 1.6x from 1,048,576, where both wait on memory.
- **Kept:** yes
- **Notes:** the naive C's eight lanes come out of clang as compare-and-blend code at about 0.21 ns per element in the first-level cache; this is four cycles per 32 elements, the two ports `vmaxpd` has. A zero result, or one of the starting infinity, costs a second, scalar look at the array: from the end to the last zero, or from the start to the first number.
