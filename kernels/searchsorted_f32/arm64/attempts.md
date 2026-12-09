# searchsorted_f32 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `searchsorted_right_f32` (the other side). After a kept change, check whether it carries to each.

**Spec.** The spec and the naive C are new in this run's pull request, which also adds the binding: they were committed before the first line of assembly and not changed after. They are `searchsorted_f64`'s with float32 elements and needles, and more untimed boundary sets (either side of every power of two to 512). Because they are not on `main` to lock against, every judge command in this log was run with `--unlocked`.

All runs on an Apple M1 Pro, while other agents were running and timing on the same machine: the one-minute load average is given with each figure, which are indicative.

What the compiler does with `naive.c`: one search at a time with a branch per step, as for float64. NumPy's float32 search is faster than its float64 one: 88 us for 1,000 needles against 1,048,576 elements from Python, where the naive C takes 121 us.

## 1. Baseline: branchless lower bound, blocks of up to 256 needles swept once per step

- **Idea:** the power-of-two lower bound of `searchsorted_f64` and `searchsorted_i64`, with the bases of a block of needles kept as 32-bit integers in the block's own part of `out` (eight bytes per needle, so half of it is enough) and one sweep over the block per step, four needles to a vector register. A step for four needles is two `ldp` of their bases into general registers, four `ldr s` of the probes and three `ins` to gather them, one `fcmgt` against the four keys, an `and` with h and an `add`. The first step needs no gather. A NaN key compares false everywhere and is given its answer in the last sweep, which widens the bases to 64 bits in place from the end of the block down: the index of the first NaN of `a`, found once per call (a single load of `a[n - 1]` when `a` holds no NaN). Fewer than four needles go one at a time with `fcmp` and `csel`.
- **check:** pass, 226,574 cases
- **compare:** not applicable (first version). `run` at a load average of 5.5: 8.51x [8.47 – 8.54] over the naive C and 6.44x over NumPy; 64 needles 8.05x and 4.55x, 1,000 needles 8.98x and 9.13x.
- **Kept:** yes
- **Notes:** with 1,000 needles, 2.9 ns per needle at 1,024 elements, 11.8 ns at 1,048,576 and 27.4 ns at 16,777,216. The close-placement table is level (1.00x).

## 2. The last three steps replaced by a count over four elements

- **Idea:** once a search's window is four elements (after the step h = 4), load all four with one `ldr q` and count how many are below the key: base plus that count is the answer. Three sweeps (h = 2, h = 1 and the last probe) become one. Per four needles the count is four `ldr q`, four `dup` of the keys, four compares and three `addp`, which add the masks of each needle into one lane. A `ldr q` with a register offset scales it by 16 or not at all, so the bases are now kept as byte offsets (`ldr s` takes them unscaled too) and shifted back to elements in the last sweep; arrays of 2^30 elements or more, whose byte offsets do not fit 32 bits, go one needle at a time. Arrays shorter than eight elements keep a sweep per step.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.161x [1.149 – 1.172] (load average 9.4)
- **Kept:** yes
- **Notes:** 1.67x at 16 elements with 1,000 needles, where three of five sweeps became one, 1.19x at 1,024, 1.05x at 262,144 and 1.02x to 1.05x from 1,048,576, where the last steps hit the cache that the earlier ones missed.

## 3. The first sweep takes the second step too, without a gather

- **Idea:** the second step's probe is one of two elements, `a[q/2 - 1]` from base 0 and `a[r + q/2 - 1]` from base r, both known before the first sweep. The first step's mask chooses between them with one `bsl`, so the first sweep takes two steps for three more instructions per four needles and a whole gather sweep goes. From q = 8; below that the next step is the window.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.097x [1.091 – 1.103] (load average 8.1)
- **Kept:** yes
- **Notes:** 1.37x at 16 elements, 1.19x to 1.21x at 64, 1.10x at 1,024 and 1.02x at 1,048,576, for both needle counts.

## 4. And the third step, from one of four elements

- **Idea:** from q = 16 the first sweep also takes the third step: its probe is one of `a[q/4 - 1]`, `a[q/2 + q/4 - 1]`, `a[r + q/4 - 1]` and `a[r + q/2 + q/4 - 1]`, chosen with three `bsl` on the masks of the first two steps (and two `mov`, since `bsl` overwrites its mask). Eight more instructions per four needles take the place of a gather sweep of fifteen. The window count's temporaries moved to free four registers for the candidates.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.066x [1.062 – 1.069] (load average 10.2)
- **Kept:** yes
- **Notes:** 1.13x at 64 elements, 1.09x to 1.10x at 1,024, 1.03x to 1.04x at 1,048,576; nothing at 16, where q is 8.

## 5. The bases of a sweep taken from the vector, not loaded twice

- **Idea:** a step for four needles loads their bases twice, once as a vector and once with two `ldp` into general registers, which makes eight loads to the probes' four; this core issues three loads a cycle. Taking them from the vector (`fmov`, `mov` from `d[1]` and two `lsr`) leaves six loads for four more instructions.
- **check:** pass, 226,574 cases
- **compare:** significantly slower, 0.969x [0.960 – 0.977] (load average 104)
- **Kept:** no
- **Notes:** 1.02x to 1.03x at 1,024 elements, and 0.79x to 0.95x from 1,048,576, where the transfers out of the vector unit lengthen the path from one step's bases to the next step's probes. The machine was at its busiest during this run, but the slowdown at the largest sizes is far outside its noise. Not tried on the right side.

## 6. One `mls` in place of `and` and `add` in a step

- **Idea:** the compare's mask is -1 where the search moves, so base - mask * h is base + h there; `mls` does it in one instruction, as in `searchsorted_f64`. One fewer instruction per four probes is more probes in the window of the processor beyond the cache.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.003x [1.001 – 1.005] (load average 84)
- **Kept:** yes, under the rule; the gain is within what a busier or quieter machine could move.
- **Notes:** no single size is significant; 1.01x at 1,048,576 and 16,777,216 with 64 needles.

## 7. Eight needles per iteration of a sweep

- **Idea:** two groups of four in each iteration, with their own vector registers, so the loop's two instructions are paid once per eight needles: seventeen instructions per four needles become sixteen.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.002x [1.001 – 1.004] (load average 59)
- **Kept:** no. No size moved, and the code is longer by a second copy of the step; a gain of 0.2% is not worth it. The core's renaming already overlaps the iterations.

## 8. A count over eight elements in place of the step h = 4 and the count over four

- **Idea:** from q = 32, where the first sweep leaves a window of eight or more, the step h = 4 and the count over four become one count over eight: per needle one `add` for the address and one `ldp` of two vectors, and per four needles eight compares, four adds and the three `addp`. About 33 instructions and 8 loads per four needles in place of 40 and 12. Arrays with q of 16 or less keep the count over four after their first sweep.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.013x [1.008 – 1.017] (load average 24)
- **Kept:** yes
- **Notes:** 1.02x to 1.05x from 64 to 1,024 elements, 1.01x to 1.02x at 65,536, nothing from 1,048,576. Tried first with the count over eight wherever the window could be eight, which at 16 elements meant one step in the first sweep and a count over eight instead of two steps and a count over four: 0.989x [0.983 – 0.994] overall and 0.76x to 0.80x at 16 elements. A step taken in the first sweep with `bsl` costs a few instructions; a wider count only pays where it replaces a gather sweep.

## 9. Two steps in one sweep while the array is in the cache

- **Idea:** a step for four needles loads their bases, keys and the stored bases again in the next sweep: four loads and a store that do not depend on how many steps the sweep takes. Two steps in a sweep pay them once; the second step takes the new bases from the vector register (`fmov`, `mov` from `d[1]` and two `lsr`, as in attempt 5) and probes with its own h. About 28 instructions and 12 loads per four needles for two steps, in place of 34 and 16. Attempt 5 showed the transfer out of the vector unit costing at large sizes, so this is limited to arrays of up to 131,072 elements.
- **check:** pass, 226,574 cases
- **compare:** significantly faster, 1.031x [1.030 – 1.033] (load average 39)
- **Kept:** yes
- **Notes:** 1.03x to 1.04x at 256 elements, 1.08x to 1.11x from 1,024 to 16,384, 1.04x to 1.09x at 65,536, nothing elsewhere. First tried up to 262,144 elements: 1.026x [1.023 – 1.029], with 0.95x to 0.97x at 262,144 (1 MB of float32) and the same gains below.

## Where the kernel stands

Recorded with `uv run judge run searchsorted_f32 --unlocked --record` on 30 November 2026 at a load average of 24 (`results/searchsorted_f32/arm64-apple-m1-pro.json`): 11.5x [11.40 – 11.56] over the naive C and 9.41x over NumPy across both needle counts. With 64 needles 11.1x and 6.80x, with 1,000 needles 11.8x and 13.0x. Faster than the C and than NumPy at every size; the close-placement table is level (0.96x to 1.03x, none significant but the largest size at 1.03x). The machine was busy throughout, so the figures are indicative.

Not tried: a count over sixteen elements (two more loads and compares per needle in place of a sweep, which costs about as much), blocks of 512 needles for arrays beyond the cache (the window of the core, not the block, bounds the probes in flight), and the transfer of the second step's bases through memory rather than out of the vector unit, which might extend attempt 9 past 131,072 elements.
