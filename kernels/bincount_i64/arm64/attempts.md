# bincount_i64 attempts (arm64)

All runs on an Apple M1 Pro (macOS, native), locked, while other kernel runs were timing on the same machine, so timings from about 100,000 elements up are noisier than usual.

This kernel was written straight after `bincount_i16` on the same machine, whose log beside its `kernel.s` has the reasoning and the dead ends. Each idea kept there was tried again here and judged on its own.

What the naive C costs here (Apple clang, `-O3`): on codes uniform in [0, 64) 0.35 ns per element from 4,096 up; on four distinct values 0.93 ns per element, where an increment waits for the store of the previous increment of the same counter.

## 1. Baseline: clear 64 bytes per step, eight elements per step

- **Idea:** `bincount_i16` as it stood after its attempt 2, with 8-byte elements read by `ldp`: each compared with `bins` as an unsigned number (a negative one is a huge one), a branch, and a load, add and store of its counter. The counters are cleared with `stp q0, q0`, 64 bytes per step, the last step ending exactly at the end of `counts`.
- **check:** pass
- **compare:** n/a (first version). `run`: 1.03x [1.03 – 1.04] over the naive C overall, 4.01x over NumPy.
- **Kept:** yes
- **Notes:** uniform codes 1.10x–1.13x from 1,024 up (0.31 ns per element against 0.35); four values 0.97x from 1,024 up (0.95 ns against 0.93), where both wait for the counters; 0.89x at 16 elements with 64 counters (18.9 ns against 16.8).

## 2. Four tables of 32-bit counters on the stack, from 8 elements per counter

- **Idea:** attempt 3 of `bincount_i16`: element k of each group of four is counted in table k of `bins` 32-bit counters below the stack pointer (at most 16 KB, 4 to 1,024 counters), the four summed and widened over `counts` at the end. Each element keeps its own test against `bins`. n < 2^32.
- **check:** pass
- **compare:** significantly faster, 1.343x [1.342 – 1.345]
- **Kept:** yes
- **Notes:** four values 2.24x–2.36x with 64 counters from 1,024 up (0.42 ns per element against 0.95), 2.33x–2.53x with 1,000 counters from 16,384 up. Uniform codes 1.07x–1.10x from 65,536 up (0.28 ns per element), but 0.98x at 1,024 with 64 counters and 0.95x at 16,384 with 1,000, where the set-up is not repaid.

## 3. A table of pairs for at most 64 counters, from 8,192 elements

- **Idea:** attempt 4 of `bincount_i16`, for 8-byte elements: four elements from two `ldp`, or'ed together and compared with 64 once (the or is below 64 as an unsigned number only if each is, so a negative element and one with any high bit set both fail), and each pair index one `orr x, a0, a1, lsl #6`. Four that are not all pair codes go one at a time into `counts`; the totals are taken as in `bincount_i16`. First from 4,096 elements, as `bincount_i16` has it: 0.89x at 4,096 uniform codes, so from 8,192.
- **check:** pass
- **compare:** significantly faster, 1.072x [1.071 – 1.072]
- **Kept:** yes
- **Notes:** uniform codes with 64 counters 1.09x at 16,384, 1.25x–1.26x from 1,048,576 up (0.228 ns per element against 0.288); four values 1.23x at 16,384, 1.39x–1.40x from 65,536 up (0.304 ns against 0.423). Less than `bincount_i16` gets (0.139 ns per element there): twice the loads of input and three `orr` for the test.

## 4. Four-table path: one test per four elements

- **Idea:** the counterpart of `bincount_i16` attempt 6. A vector test buys less with 8-byte elements (two per vector, and `umaxv` has no 64-bit form), so the four elements of each two `ldp` are tested with one `cmp` and three `ccmp` (each against `bins`, unsigned, the carry kept set once one fails) and one branch; four that pass are counted with no test of their own, four that do not go one at a time, out of line.
- **check:** pass
- **compare:** significantly faster, 1.003x [1.003 – 1.004]
- **Kept:** yes
- **Notes:** uniform codes with 64 counters 1.05x at 1,024 and 4,096; with 1,000 counters 1.01x from 16,384 up (0.287 ns per element at 1,048,576); four values unchanged. The `bincount_i16` loop gained 12% with 1,000 counters from its vector test, which also replaced a sign extension per element; here the compare per element was already the only test.

## 5. Eight tables where a sample of the data repeats, from 8,192 elements

- **Idea:** attempt 8 of `bincount_i16`: a separate loop with eight tables (up to 32 KB), taken from 8,192 elements when at least 4 of the first 32 elements equal the element four places on (uniform codes over 64 values have about 0.5 such, four values about 8). The sample is 18 vector loads and 16 `cmeq` on 64-bit lanes, no loop. Every free integer register holds a table base; the frame size is kept in `d30`.
- **check:** pass
- **compare:** significantly faster, 1.027x [1.026 – 1.028]
- **Kept:** yes
- **Notes:** four values with 1,000 counters 1.13x at 16,384, 1.22x–1.24x from 65,536 up (0.29 ns per element at 1,048,576 against 0.36). Every other point 1.00x.

## 6. The tables from 2 elements per counter where the data repeats

- **Idea:** attempt 9 of `bincount_i16`: with 2 to 8 elements per counter, take the sample (from 40 elements) and use the four tables if the data repeats; the sample is taken only where its answer is used.
- **check:** pass
- **compare:** significantly faster, 1.030x [1.029 – 1.031]
- **Kept:** yes
- **Notes:** four values with 64 counters 1.68x at 256 (139 ns against 234); with 1,000 counters 2.12x at 4,096 (1.8 us against 3.8). Every other point 0.99x–1.04x.

## 7. A second pair table where the data repeats, from 32,768 elements

- **Idea:** attempt 11 of `bincount_i16`: the second pair of each four goes to a second 16 KB table when the sample repeats; same loop either way, through a base register that aliases the first table otherwise. Both tables' space (32 KB and 256 bytes) is always taken. First from 16,384 elements, as `bincount_i16` has it: four values 0.94x [0.92 – 0.96] there, so from 32,768.
- **check:** pass
- **compare:** significantly faster, 1.014x [1.013 – 1.016]
- **Kept:** yes
- **Notes:** four values with 64 counters 1.10x at 65,536 and 1.14x from 262,144 up (0.261 ns per element at 1,048,576 against 0.299). Every other point 1.00x.

## 8. The single table: one test per four elements

- **Idea:** attempt 4 for the path that counts straight into `counts` (the counterpart of `bincount_i16` attempt 13).
- **check:** pass
- **compare:** significantly faster, 1.003x [1.002 – 1.003]
- **Kept:** no: 1.04x at 16 and 64 elements with 64 counters, 0.99x to 1.02x everywhere else; too small to tell from drift between runs
- **Notes:** in `bincount_i16` the same change also removed a sign extension per element and gained 8% to 13% at small sizes; here only the branch per element goes.

## 9. Lower the stack for the tables a page at a time

- **Idea:** the counterpart of `bincount_i16` attempt 14. The four-table, eight-table and pair-table paths lowered the stack by more than a page in one step, which the stack rule (docs/stack-probe-design.md) fails. They now lower it by a `PROBE` macro, one 4 KB page per step with a store into each page, with run-time sizes rounded up to whole pages.
- **check:** pass, 24,087 cases
- **compare:** no significant difference, 1.001x [0.998 – 1.004]
- **Kept:** yes: the stack rule requires it, and the exemption for a change a lint rule requires keeps it when `check` passes and `compare` is not significantly slower
- **Notes:** the timed paths run as fast as before, because one store per page costs nothing beside the clearing of the tables. `check` and `compare` ran with `--unlocked`, because this change also adds the rule to the judge and the judge then differs from `main`. The version at `HEAD` fails the new rule and was timed all the same. The 1-minute load average was 61 at the start and 79 at the end during `compare`, after a 20-minute wait for it to fall below 8, so the interval is wider than on a quiet machine.
