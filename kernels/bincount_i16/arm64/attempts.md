# bincount_i16 attempts (arm64)

All runs on an Apple M1 Pro (macOS, native), locked, while other kernel runs were timing on the same machine, so timings from about 100,000 elements up are noisier than usual.

What the naive C costs here (Apple clang, `-O3`): on codes uniform in [0, 64) 0.41 ns per element from 4,096 up; on four distinct values 1.35 ns per element, about 4.3 cycles: an increment waits for the store of the previous increment of the same counter, and with four values that is most elements. With 1,000 counters the call costs 97 ns at 16 elements, nearly all of it clearing 8 KB of counters.

## 1. Baseline: one element per step

- **Idea:** the reference by hand. Clear the counters one 8-byte store at a time; per element a sign-extending load, an unsigned compare with `bins` (a negative element is a huge one), a branch, and a load, add and store of its counter.
- **check:** pass
- **compare:** n/a (first version). `run`: 0.87x [0.87 – 0.87] of the naive C overall, 3.01x over NumPy.
- **Kept:** yes
- **Notes:** 1.09x–1.10x over the C on uniform codes from 4,096 up (0.38 ns per element against 0.41), 1.01x on four values (both wait for the counters). Slow where clearing counts: 1,000 counters at 16 elements 349 ns against 97 (one store per counter), 0.28x.

## 2. Clear with 64-byte steps; eight elements per step from two 8-byte loads

- **Idea:** the two things attempt 1 lost: clear the counters with `stp q0, q0` 64 bytes per step, the last step ending exactly at the end of `counts` (one store each below eight counters); and read eight elements per step with one `ldp` of two words, each element taken out with `sxth`/`sbfx`/`asr`, then compared and counted with its own branch.
- **check:** pass
- **compare:** significantly faster, 1.588x [1.585 – 1.591]
- **Kept:** yes
- **Notes:** uniform codes 1.35x from 4,096 up (0.28 ns per element), four values 1.41x (0.96 ns per element: the wait for the counters is less, but still more than three times the uniform cost), 1,000 counters at 16 elements 3.76x (91 ns, level with the C's `memset`).

## 3. Four tables of 32-bit counters on the stack, from 8 elements per counter

- **Idea:** as `bincount_u8`: element k of each group of four is counted in table k, so neighbouring equal elements do not wait for each other's store. A table is `bins` 32-bit counters rounded up to 16 bytes, all four below the stack pointer (at most 16 KB, for 4 to 1,024 counters); `counts` is not cleared on this path, the sum of the four tables, widened, is stored over it four counters per step with the last step overlapping. Taken when n >= 8 * bins and n < 2^32, so no 32-bit counter can overflow.
- **check:** pass
- **compare:** significantly faster, 1.381x [1.381 – 1.382]
- **Kept:** yes
- **Notes:** four values 2.43x–2.65x from 1,024 up with 64 counters (0.35 ns per element against 0.94), 2.81x–2.94x from 65,536 up with 1,000 counters (0.32 ns). Uniform codes 1.03x–1.04x from 4,096 up, but 0.95x at 1,024 with 64 counters, where clearing and summing the tables is not repaid.

## 4. A table of pairs for at most 64 counters, from 8,192 elements

- **Idea:** from the x86-64 kernel: with codes of six bits, count two elements with one increment, in a table of 64 x 64 32-bit counters (16 KB) below the stack pointer. One `tst` of each 8-byte word against `0xffc0` in every element says whether all four are in 0..63; `orr x, w, w, lsr #10` puts both pair indexes in the register, `and`/`ubfx` take them out. A word with an element outside 0..63 goes one element at a time into `counts` (cleared first on this path), each with its own test against `bins`. At the end one pass over the table gives the 64 column totals in sixteen vector accumulators and each row total by `addv`; `counts[v]` gets both for v < bins, so a pair code at or above `bins` is dropped there. n < 2^32 keeps the counters from overflowing.
- **check:** pass
- **compare:** significantly faster, 1.159x [1.158 – 1.160]
- **Kept:** yes
- **Notes:** uniform codes, 64 counters: 1.66x at 16,384, 1.93x at 1,048,576 (0.139 ns per element against 0.27). Four values: 1.49x–1.64x (0.216 ns per element against 0.36): with four values there are sixteen pairs, and consecutive increments of the same pair still wait for each other. 1,000 counters unchanged.

## 5. Two pair tables, the second pair of each word in the second

- **Idea:** with four values, consecutive pairs hit the same counter one time in sixteen; give the two pairs of each word tables of their own (32 KB), the second added into the first before the totals are taken.
- **check:** pass
- **compare:** significantly faster, 1.011x [1.010 – 1.011]
- **Kept:** no: it wins one table by losing another
- **Notes:** four values 1.16x from 1,048,576 up (0.195 ns per element against 0.225), but uniform codes 0.87x at 16,384 and 0.96x at 65,536: clearing 32 KB and adding 16 KB more costs about 0.4 us a call, and uniform codes gain nothing from the second table.

## 6. Four-table path: one vector test per sixteen elements

- **Idea:** the four-table loop spent a compare and a branch on every element. Load sixteen elements also as two vectors, `cmhs` against `bins` as unsigned 16-bit numbers (a negative element is at least 32,768, `bins` at most 1,024 here), `orr`, `umaxv`, one branch; when all sixteen are inside, each is taken out of its word with `and`/`ubfx`/`lsr` and counted with no test. Sixteen with any element outside go one at a time with the full test, out of line.
- **check:** pass
- **compare:** significantly faster, 1.030x [1.021 – 1.039]
- **Kept:** yes
- **Notes:** uniform codes with 1,000 counters 1.10x–1.13x from 16,384 up (0.246 ns per element against 0.276); 64 counters 1.14x–1.15x at 1,024 and 4,096 (below the pair path). Four values unchanged within noise: there the wait for the counters, not the instructions, sets the speed.

## 7. Eight tables instead of four on the table path

- **Idea:** with four values, element k and element k + 4 share a table and often a counter; eight tables put the same counter eight elements apart. Up to 32 KB of stack for 1,024 counters. Eight table bases need every free integer register, so `bins` lives in `v31` during the loop and the stack frame size in `d30`.
- **check:** pass
- **compare:** significantly faster, 1.014x [1.013 – 1.015]
- **Kept:** no: it wins one table by losing another
- **Notes:** four values with 1,000 counters 1.11x–1.17x from 16,384 up (0.27 ns per element against 0.31), but uniform codes with 1,000 counters 0.95x–0.98x and 64 counters 0.95x at 1,024 (clearing and summing twice as much).

## 8. Eight tables only where a sample of the data repeats

- **Idea:** attempt 7 only when at least 32 of the first 256 elements equal the element four places on (the one that shares their table of four), from 8,192 elements: uniform codes over 64 values have about 4 such in 256, four values about 64. Taken from the x86-64 kernel's sample. First written as one loop for both, with tables 4 to 7 the same memory as 0 to 3 on data that does not repeat: uniform codes lost 3% with 1,000 counters and 4% at 1,024 elements with 64 (0.97x and 0.96x), from the loop's changed registers alone. Kept as a separate loop, the four-table loop exactly as before.
- **check:** pass
- **compare:** significantly faster, 1.019x [1.016 – 1.022]
- **Kept:** yes
- **Notes:** four values with 1,000 counters 1.11x–1.17x from 16,384 up (0.27 ns per element at 1,048,576 against 0.31); every other table 1.00x.

## 9. The tables from 2 elements per counter where the data repeats

- **Idea:** below 8 elements per counter the single table runs four values at 0.93 ns per element, where the tables take 0.35 even with their set-up. Take the sample of attempt 8 whenever there are 2 to 8 elements per counter (and when the eight tables are possible), and use the four tables there if it shows repeats. First with a sample of 256 elements in a loop (needs 264), taken also where it was not needed: 0.94x at 1,024 uniform codes with 64 counters (about 19 ns for the sample), and 256 elements too few to sample. Then the sample cut to 64 elements against the one four places on (threshold 8: uniform over 64 values has about 1, four values about 16), unrolled into eight `cmeq` with no loop, and taken only where its answer is used.
- **check:** pass
- **compare:** significantly faster, 1.036x [1.034 – 1.037]
- **Kept:** yes
- **Notes:** four values with 64 counters 1.96x at 256 (121 ns against 238); with 1,000 counters 2.28x at 4,096 (1.7 us against 4.0). Every other point 0.99x–1.04x.

## 10. The pair table from 4,096 elements instead of 8,192

- **Idea:** at 4,096 elements the pair table's fixed cost (clearing 16 KB and taking the totals, about 0.4 us) may already be repaid against 0.25 ns per element in the four tables.
- **check:** pass
- **compare:** significantly faster, 1.003x [1.002 – 1.004]
- **Kept:** yes
- **Notes:** only 4,096 elements with 64 counters moves: uniform 1.04x (994 ns against 1.03 us), four values 1.09x [1.05 – 1.14]. Nothing else changes. Not tried lower: at 1,024 the fixed cost is more than the whole call.

## 11. A second pair table only where the data repeats, from 16,384 elements

- **Idea:** attempt 5 with the sample of attempt 9: the second pair of each word goes to a second table only when the first 64 elements repeat. The loop is the same instructions either way: the second pairs are counted through a base register that is the first table's on data that does not repeat. Both tables' space (32 KB, and the 256 bytes of row totals) is always taken from the stack; only what is used is cleared.
- **check:** pass
- **compare:** significantly faster, 1.016x [1.015 – 1.016]
- **Kept:** yes
- **Notes:** four values with 64 counters 1.02x at 16,384, 1.08x at 65,536, 1.15x–1.16x from 262,144 up (0.193 ns per element at 1,048,576 against 0.222). Uniform codes 1.00x at every size: the sample and the alias cost nothing measurable.

## 12. Clear `counts` with `stp xzr, xzr` instead of `stp q0, q0`

- **Idea:** at 16 elements with 64 counters the kernel was 0.92x of the C; perhaps the counter loads wait on the 32-byte stores of the clear before them and would forward from 16-byte ones.
- **check:** pass
- **compare:** significantly faster, 1.001x [1.000 – 1.001]
- **Kept:** no: no point moved by more than 1%, within run-to-run drift
- **Notes:** 16 elements 19.0 ns against 19.1.

## 13. The single table: one vector test per sixteen elements

- **Idea:** attempt 6 for the path that counts straight into `counts` (below 2 elements per counter, more than 1,024 counters, or data that does not repeat below 8 per counter). The test is against min(bins, 32768) as unsigned 16-bit numbers: every non-negative element is below 32,768, every negative one at or above, so it is right for any `bins`.
- **check:** pass
- **compare:** significantly faster, 1.013x [1.012 – 1.015]
- **Kept:** yes
- **Notes:** uniform codes with 64 counters 1.08x at 16 and 1.13x at 64; with 1,000 counters 1.03x–1.05x at 1,024 and 4,096; four values with 1,000 counters 1.06x–1.08x at 256 and 1,024. 0.99x at 256 four values with 64 counters (tables path, untouched code).

## 14. Lower the stack for the tables a page at a time

- **Idea:** the paths with four and eight tables lowered the stack by the tables' size, which is held in a register and can reach many pages, in one step. The stack rule (docs/stack-probe-design.md) fails that. The size is now rounded up to whole 4 KB pages and the stack lowered by a `PROBE` macro, one page per step with a store into each page. The restore adds back the rounded size.
- **check:** pass, 22,844 cases
- **compare:** no significant difference, 0.989x [0.970 – 1.009]
- **Kept:** yes: the stack rule requires it, and the exemption for a change a lint rule requires keeps it when `check` passes and `compare` is not significantly slower
- **Notes:** the timed paths run as fast as before, because one store per page costs nothing beside the clearing of the tables. `check` and `compare` ran with `--unlocked`, because this change also adds the rule to the judge and the judge then differs from `main`. The version at `HEAD` fails the new rule and was timed all the same. The 1-minute load average was 219 at the start and 151 at the end during `compare`, after a 20-minute wait for it to fall below 8, so the interval is wider than on a quiet machine.

## 15. Take the counted words from the vectors that were tested

- **Idea:** required by [issue 674](https://github.com/sofeikov/hotkernels/issues/674): all three loops tested sixteen elements in vectors and then loaded them again to index the counters. Another thread that wrote larger values in between sent the kernel outside its tables, and the process crashed. Here the words come out of the tested vectors, with `fmov` and `mov x, v.d[1]`.
- **check:** pass (23,980 cases)
- **compare:** significantly slower, 0.934x [0.933 – 0.934]. 0.85x to 0.89x for 1,000 counters on uniform codes from 1,024 elements up, 0.78x to 0.80x for 1,000 counters on four values from 65,536 up; level for 64 counters.
- **Kept:** no: attempt 16 is as safe and costs less
- **Notes:** four moves from vector to general registers per sixteen elements are what it costs. Through the stack (`stp` of the vectors, `ldp` of the words) was slower still in a private timing.

## 16. Test and count from one load, and bound the index in the tables

- **Idea:** the same requirement as attempt 15, without the moves. The single table loads sixteen elements into four general registers and tests them there: adding 32768 - min(bins, 32768) to each element sets its top bit when it is `bins` or more, and an element of 32768 or more has it set already. The four and eight tables keep the vector test and the second load, and cut each index to 10 bits; the frame is 4 KB larger, so any such index is inside it. An element changed during the call can count in the wrong place, never outside the frame.
- **check:** pass (23,980 cases)
- **compare:** significantly slower, 0.983x [0.982 – 0.984]: 0.97x for 1,000 counters on uniform codes, 0.98x to 0.99x for the rest.
- **Kept:** yes, for correctness, although the exemption for a required change asks for "not significantly slower"; the maintainer decides on the pull request
- **Notes:** the 1-minute load average was 58, so these figures are to be read as ratios. Compared again at 3 to 4: 0.984x [0.982 – 0.985], the same 0.97x for 1,000 counters on uniform codes. The sibling `bincount_i64` indexes with the registers it tested, and `bincount_u8` cannot leave its 256 counters, so neither needs the change.
