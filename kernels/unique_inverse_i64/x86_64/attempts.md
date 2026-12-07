# unique_inverse_i64 attempts (x86-64)

The kernel was written on an Apple M1 Pro and shipped on x86-64 as its naive C (attempt 1). From attempt 2 it is assembly. Runs from attempt 2 on an Intel Core i5-14600KF (Raptor Lake, performance core), Linux, locked against `main`. Up to three judges were running on other cores at the same time (load average 6 to 8), so figures from about a million elements up are noisy; the ratios at 4,096 and 65,536 are the ones to read.

What the compiler does with `naive.c` (clang, `-O3 -march=native`): a load, a subtraction, a compare, a load of the entry and a store per element, no vector code: 0.215 ns per element at 4,096 elements (882 ns) and 0.22 at 65,536, on every table.

## 1. The naive C: one lookup per element

- **Idea:** `out[i] = table[x[i] - lo]` when the difference, as an unsigned number, is below `span`, and -1 otherwise. The ARM64 kernel's identity path (no lookup when the table is 0, 1, 2 and on) is the obvious first attempt in assembly, with AVX2's 64-bit compare in place of NEON's.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked `np.unique(x, return_inverse=True)` and the other flagged calls with NumPy's
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. AVX2: the identity table without lookups, a masked gather otherwise

- **Idea:** the ARM64 kernel's identity path in AVX2. AVX2 has no unsigned 64-bit compare, so the difference and `span` both have their sign bit flipped and are compared signed; `(x - lo) ^ 2^63` is `x - (lo ^ 2^63)`, one subtraction. When `span <= n` and the table is 0, 1, 2 and on (tested four entries per compare), `out` is `x - lo` or'ed with the compare "outside the range": four instructions per four elements, no load of the table. Otherwise `vpgatherqq` of four entries, masked by the compare "inside the range", into a destination of all ones, so a lane outside the range reads nothing and keeps -1. Four vectors per step, all loaded before any is stored; then one vector at a time, and a last one ending exactly at `n`. Fewer than four elements one at a time with two `cmov`. The gather is named here as AGENTS.md asks: it is fast on this processor (Golden Cove core, not affected by the Gather Data Sampling mitigation) and slower on some other x86-64 processors.
- **check:** pass. The first try failed it: after the main loop the count of elements left is negative, and the test before the one-vector loop used the carry (`jb`), which an addition to a negative count sets; it skipped that loop for n = 5. `js` is right.
- **compare:** n/a (first assembly). `run`: 1.21x [1.20 – 1.22] over the naive C across the six timed cases, 67x over NumPy; load average 7.5.
- **Kept:** yes
- **Notes:** the identity path (binary labels, ten classes): 1.38x to 1.81x at 4,096 elements (488 to 638 ns, 0.12 to 0.16 ns per element, the speed of a copy beyond the first-level cache: 64 KB of input and output), 1.71x to 2.8x at 65,536 (7.9 to 8.5 µs). The gather (seven of ten classes, a table with holes): 1.19x to 1.21x at 4,096 (742 ns, about 0.18 ns per element), 1.21x to 1.22x at 65,536. At 16 elements 0.97x to 1.28x, the fixed cost of the constants and of the table test. At 1,048,576 elements and up 0.73x to 1.04x inside wide intervals, both at the speed of memory, with other judges running. With the output 16 bytes behind the input: 1.04x [1.04 – 1.05] of the placement apart overall, 1.00x at 4,096 and 1.04x at 65,536, 1.48x to 1.77x over the naive C at those sizes; no stall.

## 3. Load the next step before storing this one, on the identity path

- **Idea:** the locked `run` after attempt 2 had the identity path slower with the output 16 bytes behind the input: 0.80x of the placement apart at 4,096 elements (637 ns against 507) and 0.92x at 65,536. There the store to `out[i]` has the low twelve bits of `x[i + 2]`, and the loads of a step came after the stores of the step before, two of whose addresses they share within a page. Carry the step's four vectors in registers: compute the results into other registers, load the next step's four vectors, then store. The gather path was left as it was: it has no registers to spare for a second set, and its gathers take longer than the stall.
- **check:** pass
- **compare:** significantly slower, 0.999x [0.999 – 0.999]: level, every case within 1.00x and 1.03x. The change is aimed at the table `compare` does not see, so `run` judges it.
- **Kept:** yes
- **Notes:** `run`, output 16 bytes behind the input: 1.03x and 1.05x of the placement apart at 4,096 and 65,536 elements (505 ns, 8.1 µs), 1.11x [1.10 – 1.12] overall, from 0.99x n.s. after attempt 2 with 0.80x at 4,096. The main table unchanged: 1.20x [1.19 – 1.20] over the naive C overall.

## Where it stands

Locked `judge run --record` after attempt 3, load average 4.4 to 5.4 with other judges running: 1.17x [1.16 – 1.17] over the naive C across the six timed cases and 66.1x over NumPy. The identity table 1.33x to 1.79x at 4,096 and 65,536 elements, the gather 1.17x to 1.23x. From 1,048,576 elements 0.77x to 1.05x inside wide intervals: both read and write memory at its speed, and a benchmark outside the judge with the buffers warm, pinned to one core, had the kernel at 304 to 322 µs against the C's 357 to 366 at 1,048,576 ten classes, and level at 262,144. With the output 16 bytes behind the input: 1.05x [1.04 – 1.05] of the placement apart overall.
