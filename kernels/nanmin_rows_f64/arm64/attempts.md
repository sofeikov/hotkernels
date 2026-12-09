# nanmin_rows_f64 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `nanmax_rows_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C. The attempts after it are assembly, on the Apple M1 Pro (macOS), native, with other jobs on the machine (other agents, CI runners): the load average is given with each figure. `judge check` runs with `--unlocked` throughout, because the spec and the naive C are new and not yet on `main`.

## 1. The naive C: eight lanes per row, then the sign of a zero

- **Idea:** every result but a zero has one bit pattern among the elements equal to it, so a row can be taken eight elements at a time, each lane keeping bottleneck's test, and the lanes combined by value; a zero result then takes the sign of the row's last zero, and a result of the starting infinity is kept only if the row holds a number.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** the reference the assembly is judged against.

## 2. Assembly: each row by bottleneck's test in vectors, then the sign of a zero

- **Idea:** each row on its own, by one of three loops chosen once per call by the width: from 16 columns, eight accumulators of two lanes with `fcmge` and `bit` per vector, the leftover elements one more block ending at the row's last element; from 2 columns, one accumulator over pairs, the last pair ending at the row's end; one column, a copy with NaN for NaN. The lanes hold no NaN and are combined by value; a zero result then takes the sign of the row's last zero, found from its end, and the starting infinity becomes NaN when the row holds no number.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 58 to 90: 2.46x [2.45 – 2.46] over the naive C across the three timed sets: default (37 columns) 1.66x, rows of 4 5.49x, rows of 252 1.63x (1.04x from 4,194,304 elements, where both wait on memory).
- **Kept:** yes
- **Notes:** rows of 4 gain most: the naive C's eight lanes are all leftover there and run one element at a time. With the output 16 bytes behind the input the speed is the same.
