# searchsorted_right_f32 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `searchsorted_f32` (the other side). After a kept change, check whether it carries to each.

**Spec.** As for [`searchsorted_f32`](../../searchsorted_f32/arm64/attempts.md): new in this run's pull request, committed before the first line of assembly and not changed after, so every judge command in this log was run with `--unlocked`.

All runs on an Apple M1 Pro, while other agents were running and timing on the same machine: the one-minute load average is given with each figure, which are indicative.

This kernel is `searchsorted_f32` with the comparison turned round: the search moves right where `a[i] <= key`, so `fcmgt` with the key first becomes `fcmge`, and `mi` after `fcmp` becomes `ls`. Both are false when either side is NaN, which keeps a NaN in `a` after every key; a NaN key's answer is n, which needs no search. Both kernels are written by one generator, so every attempt was made on both; the attempts are numbered for this kernel, and the left side's log describes the idea and the measurements.

## 1. Baseline: branchless upper bound, blocks of up to 256 needles swept once per step (left attempt 1)

- **Idea:** as on the left, with `fcmge` and `ls`.
- **check:** pass, 226,574 cases
- **compare:** not applicable (first version). `run` at a load average of 8.4: 9.57x [9.52 – 9.63] over the naive C and 7.30x over NumPy; 64 needles 5.42x and 4.84x, 1,000 needles 16.9x and 11.0x.
- **Kept:** yes
- **Notes:** the naive C is slower on this side with 1,000 needles than on the left, which is where the higher figure over it comes from.

## 2. The last three steps replaced by a count over four elements (left attempt 2)

- **Idea:** as on the left, counting the elements `<= key` with `fcmge`.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.160x [1.154 – 1.166] (load average 12.0)
- **Kept:** yes

## 3. The first sweep takes the second step too, without a gather (left attempt 3)

- **Idea:** as on the left.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.094x [1.093 – 1.095] (load average 5.8)
- **Kept:** yes

## 4. And the third step, from one of four elements (left attempt 4)

- **Idea:** as on the left.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.064x [1.062 – 1.066] (load average rising from 10 to 45 during the run)
- **Kept:** yes

## 5. One `mls` in place of `and` and `add` in a step (left attempt 6)

- **Idea:** as on the left. (The left side's attempt 5 was rejected there and not tried here.)
- **check:** pass, 226,574 cases
- **compare:** no significant difference, 1.001x [0.998 – 1.004] (load average 60)
- **Kept:** no. The two kernels differ in this one instruction from here on: the generator writes `mls` on the left and `and` with `add` on the right.

## 6. A count over eight elements in place of the step h = 4 and the count over four (left attempt 8)

- **Idea:** as on the left. (The left side's attempt 7 was rejected there and not tried here.)
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.016x [1.015 – 1.017] (load average 34)
- **Kept:** yes

## 7. Two steps in one sweep while the array is in the cache (left attempt 9)

- **Idea:** as on the left, up to 131,072 elements.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.026x [1.022 – 1.029] (load average 36)
- **Kept:** yes
- **Notes:** 1.07x to 1.09x at 1,024 elements, level at 262,144.

## Where the kernel stands

Recorded with `uv run judge run searchsorted_right_f32 --unlocked --record` on 30 November 2026 at a load average of 25 to 43, flagged by the judge as noisy (`results/searchsorted_right_f32/arm64-apple-m1-pro.json`): 13.2x [12.91 – 13.52] over the naive C and 9.50x over NumPy across both needle counts. With 64 needles 7.54x and 6.76x, with 1,000 needles 23.2x and 13.3x. Faster than the C and than NumPy at every size. The naive C of this side has a branch per probe, which the judge's 64 repeated needles teach the predictor from 1,024 elements; that is why the figure over it with 64 needles falls from 36x at 64 elements to 5.7x at 1,024.
