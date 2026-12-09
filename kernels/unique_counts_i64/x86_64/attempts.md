# unique_counts_i64 attempts (x86-64)

The kernel was written on an Apple M1 Pro and shipped on x86-64 as its naive C (attempt 1). From attempt 2 it is assembly. Runs from attempt 2 on an Intel Core i5-14600KF (Raptor Lake, performance core), Linux, locked against `main`. Up to three judges were running on other cores at the same time (load average 5 to 8), so figures from about a million elements up are noisy; the ratios at 256 to 65,536 elements are the ones to read.

What the compiler does with `naive.c` (clang 21, `-O3 -march=native`): `memset`, then a loop unrolled four times of a load, a subtraction, a compare, a branch and an `inc` on memory. On binary labels 0.66 ns per element from 4,096 elements up (2.7 µs at 4,096): neighbouring elements share a counter half the time, and each waits for the other's store. On ten classes 0.27 to 0.30 ns (1.1 to 1.2 µs at 4,096). NumPy sorts: 7.5 µs at 4,096 binary labels, 11.4 µs on ten classes.

## 1. The naive C: one int64 counter per value of the range

- **Idea:** clear `span` counters, then add one to `counts[x - lo]` for each element whose difference, as an unsigned number, is below `span`. `bincount_i64`'s x86-64 kernel is the model for assembly: the same counting with `lo` subtracted.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked `np.unique(x, return_counts=True)` and the other flagged calls with NumPy's
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. A window of sixteen values counted in byte counters with `vpsllvq`; bincount_i64's tables behind it

- **Idea:** the ARM64 kernel compares each element with the two values when there are at most two (its attempt 2). On this processor a shift does it for up to sixteen values with no compare per value: for e = x - lo - base, `vpsllvq` of 1 by 8e adds one to byte e of a 64-bit lane, eight byte counters per lane, and a second accumulator takes 1 << 8(e - 8). AVX2's variable shift gives zero for a count of 64 or more, so e from 8 up adds nothing to the first accumulator and e below 8 (a huge e - 8) nothing to the second. Eight vector instructions per four elements (load, subtract, or into the chunk's test, shift by 3, two variable shifts, a subtraction of 64, two adds), two vectors per step. Every 64 vectors the bytes go to 32-bit counters (bytes to words, the two lanes of each half added, words to doublewords) and the or of the chunk's e is tested: from 16 up an element was outside the window (and 8e may have wrapped), so the chunk's bytes are dropped, the chunk is counted again element by element into `counts`, and the rest of the array takes the path it would have taken with no window. The window starts at 0 when `span <= 16`; with a wider range it is placed on the smallest of the first 32 elements if all 32 are inside the range and less than 16 apart, and moved down to end inside the range. From 64 elements, for n below 2^32. Without the window, `bincount_i64`'s x86-64 paths with `lo` subtracted after each load: one counter per element, or a second table on the stack when a sample of the data repeats. `bincount_i64`'s pair table is left out: a range of up to 64 values whose data fits no window of sixteen is not timed.
- **check:** pass. Outside the judge, 20,000 random calls against the C, n up to 20,000, seventeen ranges from 1 to 2,000, `lo` near zero and near the largest int64, seven shapes of data, among them one element below the range, one with 2^61 added (the wrap of 8e) and data that leaves the window halfway: none wrong.
- **compare:** n/a (first assembly). `run`: 2.32x [2.28 – 2.35] over the naive C across the six timed cases, 26.4x over NumPy; load average 5.5, rising during the run.
- **Kept:** yes
- **Notes:** binary labels, every range: 4.4x to 4.9x from 256 to 65,536 elements (546 to 578 ns at 4,096, 0.135 ns per element, against 2.7 µs), 1.6x to 2.1x from 1,048,576 up, where the input comes from memory. Ten classes: 1.9x to 2.9x from 256 to 65,536 (555 ns at 4,096 against 1.3 µs); with a range of two, which ignores eight in ten elements, the first chunk misses the window and the rest takes the one-counter path, 1.7x at 4,096 and 8.6x at 65,536, where the C stalls on the counters of the two values. At 16 elements with the range of 256, 0.76x and 0.83x (20.8 against 15.9 ns, 36.8 against 30.5): clearing 2 KB of counters with two unaligned 32-byte stores per step is slower than `memset`. With the output 16 bytes behind the input: 1.00x and 1.01x of the placement apart at 4,096 and 65,536.

## 3. Clear the counters two stores to a cache line

- **Idea:** with the range of 256, 16 elements take 20.8 ns against the C's 15.9, most of it clearing 2 KB of counters. Two 32-byte stores to the same cache line go in one cycle, to two lines in two, and `counts` is not aligned: store the first 64 bytes unaligned, then whole lines from the first line boundary, then the last 64 bytes.
- **check:** pass
- **compare:** significantly slower, 0.993x [0.990 – 0.996]
- **Kept:** no
- **Notes:** 16 elements with the range of 256 unchanged inside wide intervals (0.98x and 1.06x, n.s.); 64 elements 0.94x and 0.95x.

## 4. Clear 2 KB and more with `rep stosb`

- **Idea:** what `memset` does at that size: `rep stosb` from 256 counters (2 KB) rather than 512, where the kernel took `rep stosq` from.
- **check:** pass
- **compare:** significantly slower, 0.997x [0.995 – 0.999]
- **Kept:** no
- **Notes:** the 16 elements with the range of 256 gained, 1.22x and 1.08x (17.1 ns against 20.5 for binary labels), and 64 and 256 elements lost more, 0.87x to 0.95x, for a reason not looked into.

## 5. Place the window on 16 elements, centred on them

- **Idea:** with the range of 256, the window is placed by finding the smallest and largest of the first 32 elements with `cmov`, two chains of 32 dependent steps, about 64 cycles at 64 elements. Read 16 instead, and centre the window on them (the smallest less half the free values of the window, kept inside 0 .. span - 16) rather than starting it at the smallest, so that a value of the data the sample happened not to hold still falls inside it: ten classes from a sample whose smallest is 1 used to start the window above 0, and the first chunk with a 0 dropped the window for the rest of the array.
- **check:** pass. Outside the judge, the 20,000 random calls of attempt 2 again, none wrong.
- **compare:** significantly faster, 1.008x [1.006 – 1.010]
- **Kept:** yes
- **Notes:** all of it on the range of 256: 1.18x and 1.20x at 64 elements (30 ns against 36), 1.12x and 1.21x at 256; the other cases unchanged.

## 6. A narrow window of eight values, one accumulator

- **Idea:** binary labels need only the first accumulator: a window of eight values is five vector instructions per four elements where sixteen take eight. The narrow window is taken when `span <= 8` (base 0) or when the sample is less than eight apart (centred in eight). A first try that gave the rest of the array to the one-counter path when a chunk missed the narrow window lost badly where the wide one would have held: 0.41x at 4,096 elements for ten classes with the range of two (values 8 and 9 outside the range, inside the wide window), 0.46x for ten classes with the range of 256 when the sixteen sampled elements happened to be less than eight apart; `compare` 0.875x [0.873 – 0.876]. Kept form: a chunk that misses the narrow window is counted again in the wide one, which holds it and four values either side where the range allows (for a range above 16 the narrow counters are first added to `counts`, since base moves), and only a miss of the wide window leaves the window paths.
- **check:** pass. Outside the judge, the 20,000 random calls again, with an eighth shape of data that is three values for a stretch and twelve after it (narrow, then wide), none wrong; the first version of the move to the wide window, which kept the narrow counters while moving base, failed there and was fixed.
- **compare:** significantly faster, 1.072x [1.065 – 1.079]
- **Kept:** yes
- **Notes:** binary labels with the ranges of two and of 256: 1.56x to 1.62x at 4,096 and 65,536 elements (339 ns at 4,096, 0.083 ns per element), 1.36x and 1.15x at 64. Binary labels with the default range of ten unchanged: their sample is 1 apart, but the range is above eight and not above sixteen, so base is 0 and the wide window is used. Costs: ten classes with the range of two 0.68x and 0.63x at 64 and 256 elements (one chunk, counted twice), 0.96x at 4,096; ten classes with the range of 256 0.95x at 4,096, from samples less than eight apart.

## 7. Choose the narrow window from the data, not from the range

- **Idea:** with a range of at most sixteen the narrow window was chosen by `span <= 8`, so binary labels with the default range of ten took the wide one, and ten classes with the range of two took the narrow one and missed it. Choose it instead when the differences of the first sixteen elements are all below eight: their or is, four subtractions, three ors and a `vptest`. With a wider range, take the narrow window only for a sample less than four apart, not eight: ten classes are less than eight apart in about one sample of sixteen in thirteen, and those calls missed the narrow window.
- **check:** pass. Outside the judge, the 20,000 random calls again, none wrong.
- **compare:** significantly faster, 1.060x [1.057 – 1.064]
- **Kept:** yes
- **Notes:** binary labels with the range of ten 1.62x at 4,096 and 65,536 elements (342 ns against 553), 1.40x at 256; ten classes with the range of two 1.39x and 1.44x at 64 and 256 elements, the cost of attempt 6 there gone; ten classes with the range of 256 1.04x from 16 to 4,096. Ten classes with the range of ten 0.94x and 0.91x at 64 and 256 elements (13.8 ns against 12.9, 41.6 against 37.4): the sample's test is new work for them and changes nothing.

## 8. No subtraction when the window starts at 0

- **Idea:** labels from zero (binary labels 0 and 1, classes 0 to 9) reach the kernel with `lo = 0`, and the window then starts at 0: e is the element itself. A copy of each window's loop without the subtraction, chosen when `lo + base` is 0 (on entry, and again when a narrow window gives way to the wide one): seven vector instructions per four elements in the wide window and four in the narrow one, where both loops are bound by the three vector ports.
- **check:** pass. Outside the judge, the 20,000 random calls again with `lo = 0` in a third of them, none wrong.
- **compare:** significantly faster, 1.030x [1.026 – 1.033]
- **Kept:** yes
- **Notes:** ten classes from 0, 1.10x to 1.11x at 4,096 and 65,536 elements (502 ns at 4,096 against 555, 0.123 ns per element); binary labels from 0 1.12x and 1.19x at 4,096 (285 to 310 ns, 0.07 ns per element) but 0.92x and 0.93x at 65,536 (6.3 µs against 5.8), where the input comes from the second-level cache and the shorter loop does not gain from it. The range of 256 (`lo = -8`) unchanged.

## 9. Lower the stack a page at a time

- **Idea:** `bincount_i64`'s second table, taken over in attempt 1, lowered the stack by 12,296 bytes in one step, which the stack rule (docs/stack-probe-design.md, issue 453) fails. It is now lowered by a `LOWER_STACK` macro, as in `bincount_i64` attempt 4: three steps of a page, each followed by a store of zero at the new stack pointer, then 8 bytes. The window's totals stay in the red zone, 64 bytes below a stack pointer that has not moved, which the rule allows.
- **check:** pass, 33,722 cases
- **compare:** no significant difference, 1.000x [0.999 – 1.001]
- **Kept:** yes: the stack rule requires it, and the exemption for a change a lint rule requires keeps it when `check` passes and `compare` is not significantly slower
- **Notes:** three stores on a path taken from 8,192 elements on data that repeats, which clears its table anyway. `compare` timed against a `HEAD` that fails the rule, with the judge's warning. One-minute load average about 2.4, with a second agent's Python timings running.

## Where it stands

Locked `judge run --record`, load average 4.4 to 6.4 with other judges running: 2.64x [2.63 – 2.66] over the naive C across the six timed cases and 29.0x over NumPy. Binary labels 5.6x to 8.8x over the C at 4,096 elements (308 to 542 ns) and 3.4x to 3.7x at 1,048,576; ten classes 1.9x to 2.4x at 4,096, 0.95x to 3.1x at 1,048,576 inside wide intervals. At 16 elements 0.87x to 1.15x: with the range of 256, 2 KB of counters to clear. With the output 16 bytes behind the input the table reads 0.99x n.s. of the placement apart overall, 0.93x at 4,096 and 0.72x at 65,536 binary labels (6.4 µs against 4.6): the kernel writes `counts` only when it clears them and at the end, so a stall on stores cannot be the cause; the main table had the same call at 8.6 µs in the same run, and figures at this size moved by that much between runs on the loaded machine. Not looked into further.
