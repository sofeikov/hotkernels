# searchsorted_f32 attempts (x86-64)

All runs on an Intel Core i5-14600KF (Raptor Lake, performance core, 48 KB first-level and 2 MB second-level cache per core, 24 MB third-level cache shared), Linux, locked, pinned to one performance core by the judge. The kernel was first written on an Apple M1 Pro ([its log](../arm64/attempts.md)); the x86-64 assembly starts from this processor's `searchsorted_f64` ([its log](../../searchsorted_f64/x86_64/attempts.md)).

## 1. The naive C: one search at a time

- **Idea:** `naive.c`, a binary search per needle with NumPy's ordering of floats, as the float64 kernel's reference.
- **check:** not run on x86-64 here; the C passes `judge check` on ARM64 (226,574 cases), and the Linux CI job runs `delivery check`, which calls it through the binding
- **compare:** n/a (first version)
- **Kept:** shipped until attempt 2
- **Notes:** no figure was taken then. Timed by attempt 2's `run`: with 64 needles 490 ns at 4,096 elements and 3.0 us at 16,777,216; with 1,000 needles 33 us at 1,024 and 373 us at 16,777,216.

## 2. The float64 kernel's plan, eight searches to a `vgatherdps`, 32-bit positions

- **Idea:** the x86-64 `searchsorted_f64` with float32: up to 64 searches in step (512 from 524,288 elements, 2 MB), their positions kept in `out`. A float32 position fits 32 bits, so a vector holds eight searches and one `vgatherdps` makes eight probes, where the float64 kernel's `vgatherqpd` makes four: half the loads, compares, adds and stores per search. The positions of a chunk are packed into the first half of its part of `out` and widened to 64-bit answers in place when the chunk is done, from its end down, so that no store lands on a position not yet read (`vpmovzxdq`). Four to seven needles are one vector in registers, the first four and the last four; a count that is not a multiple of eight ends with one such vector over its last eight needles. An `a` of 2^31 elements or more, whose positions would not fit the gather's signed 32-bit indices, and fewer than four needles take one search at a time. `vgatherdps` is fast on this processor and slow on some others.
- **check:** pass (226,574 cases)
- **compare:** n/a (first assembly; `compare` needs a `kernel.s` at HEAD). `run`: 6.66x [6.61 – 6.69] over naive C overall (64 needles 4.04x, 1,000 needles 11.0x), 9.40x over NumPy.
- **Kept:** yes
- **Notes:** with 1,000 needles 1.6 us at 1,024 elements (20.7x) and 44.8 us at 16,777,216 (8.31x); with 64 needles 118 ns at 4,096 and 1.9 us at 16,777,216 (1.60x). Output 16 bytes behind its input: 0.99x overall, 0.84x at 4,096 (140 ns against 117 ns), 0.89x at 4,194,304, 1.18x at 1,048,576; the positions are stored where they were loaded, a step before, so the stall is small.

## 3. 128 searches in step while `a` fits the second-level cache

- **Idea:** with eight searches to a vector, a chunk of 64 needles has only eight gathers in flight per step, half what the float64 kernel has. 128 needles give sixteen.
- **check:** pass
- **compare:** significantly faster, 1.063x [1.059 – 1.066]
- **Kept:** yes
- **Notes:** only calls with more than 64 needles change. With 1,000: 1.14x to 1.28x from 16 to 16,384 elements, 1.08x at 262,144, nothing from 1,048,576 up, where the chunk is already 512.

## 4. 256 searches in step while `a` fits the second-level cache

- **Idea:** more gathers in flight again.
- **check:** pass
- **compare:** significantly slower, 0.994x [0.991 – 0.998]
- **Kept:** no
- **Notes:** 0.96x to 0.98x with 1,000 needles from 256 to 262,144 elements; 128 is where the gathers in flight stop paying for the longer walk over the positions.

## 5. 1,024 searches in step when `a` does not fit the second-level cache

- **Idea:** when the probes miss the caches, more searches in step are more misses in flight. 1,024 in place of 512.
- **check:** pass
- **compare:** significantly faster, 1.008x [1.007 – 1.009]
- **Kept:** yes
- **Notes:** with 1,000 needles (now one chunk) 1.04x at 1,048,576, 1.02x at 4,194,304, 1.10x at 16,777,216; nothing else changes.

## 6. The widening done by the last step

- **Idea:** the pass that widens a chunk's positions to 64-bit answers reads and writes the chunk once more. The last step goes from the top of the chunk down instead and stores the answers itself.
- **check:** pass
- **compare:** significantly faster, 1.008x [1.006 – 1.010]
- **Kept:** yes
- **Notes:** 1.02x to 1.03x with 1,000 needles at most sizes; 0.98x to 0.99x with 64 needles at 1,024 and 4,096 elements.

## 7. The second step without a gather

- **Idea:** after the first step every search's second probe is one of two elements, a[h2 - 1] or a[h1 + h2 - 1], both known before the sweep: one `vblendvps` by the first compare's mask picks it. The idea of the ARM64 kernel's first sweep.
- **check:** pass
- **compare:** significantly faster, 1.066x [1.060 – 1.072]
- **Kept:** yes
- **Notes:** largest where the searches are short: 1.20x at 16 elements with 64 needles, 1.08x at 4,096, 1.04x at 1,048,576; with 1,000 needles 1.15x at 16 and 1.02x at 1,048,576.

## 8. The third step without a gather

- **Idea:** the third probe is one of four elements, also known before the sweep: three `vblendvps` by the two masks before it pick it.
- **check:** pass
- **compare:** significantly faster, 1.030x [1.024 – 1.035]
- **Kept:** yes
- **Notes:** 1.04x with 64 needles from 1,024 to 1,048,576 elements and 1.09x at 16; 1.01x to 1.02x with 1,000 needles. A fourth step this way would take seven blends for one gather; not tried.
