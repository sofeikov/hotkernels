# where_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), macOS. **Every run is `--unlocked`:** `spec.py` and `naive.c` are new and were written in the same pull request as this kernel, so they are not on `main` for the judge to lock them against, and the judge marks these results as not trustworthy for an agent run for that reason alone. The machine was busy throughout (other agents and CI on the same desktop, load averages of 8 to 16 on ten cores), so the sizes from about 16,384 elements up are noisier than usual. Each entry gives the load average at the time.

Every element is 9 bytes read and 4 written. The naive C is left scalar by clang on this machine (about 0.36 ns per element in the first-level cache).

## 1. Baseline: half blocks of 16 elements, cmtst and tbl to lane masks, bsl, blocks of 32, overlapping last block

- **Idea:** the `where_f64` kernel at the 4-byte width. Sixteen bytes of c are loaded once and made 0xff or 0x00 by `cmtst`; four `tbl` spread each byte over the four bytes of a 32-bit lane, and `bsl` takes each lane from a or b. A block is two such halves, 32 elements, so 128 bytes (one cache line of this core) of each of a, b and out, read with `ldnp` as `where_f64` attempt 2 found best. The elements left after the whole blocks are done by one more block that ends at the end of the buffers; 16 to 31 elements by two half blocks, the second ending at the end; under 16 a scalar loop with `csel`.
- **check:** pass
- **compare:** n/a (first version). `run` (load 11.2): 3.18x [3.17 – 3.18] over naive C overall (half_true 3.25x, mostly_true 3.11x), 9.65x over NumPy.
- **Kept:** yes
- **Notes:** 2.1x at 16, 4.0x at 64, 4.9x to 5.0x from 256 to 4,096 (0.073 ns per element), 2.9x to 3.3x from 16,384 to 1,048,576, 1.7x to 2.3x from 4,194,304 up. Close placement: 1.00x [0.96 – 1.03] of the clear placement overall, the two sizes below 1 (16,384 and 65,536) within the noise of a loaded machine.

## 2. `ldp` in place of `ldnp` for a and b

- **Idea:** check that `where_f64`'s finding (its attempt 2) holds at this width: the same loads without the non-temporal hint.
- **check:** pass
- **compare:** significantly slower, 0.981x [0.977 – 0.985] (load 38.6, the machine at its busiest)
- **Kept:** no
- **Notes:** every size up to 262,144 1.00x to 1.02x; 0.88x to 0.91x at 1,048,576 and 4,194,304, 0.97x at 16,777,216. The hint is worth about as much here as for float64.

## 3. Two blocks (64 elements) per loop iteration

- **Idea:** as `where_f64` attempt 4, which was slower there for reasons not understood: half the loop overhead per element. A 64-element loop, then at most one 32-element block, then the overlapping last block. Offsets in each `ldnp` up to 224 bytes.
- **check:** pass
- **compare:** significantly slower, 0.835x [0.830 – 0.840] (load 19.3)
- **Kept:** no
- **Notes:** 0.69x at 64 (one more branch before the only block) and 0.90x at 256; **0.75x to 0.85x at every size from 16,384 up**, both distributions: the same loss beyond the first-level cache as `where_f64` attempt 4. On this core a loop body that reads two cache lines of each stream with `ldnp` is slower than one that reads one; not understood.

## 4. One half block (16 elements) per loop iteration

- **Idea:** the other direction: a loop over half blocks, 64 bytes of each stream, the last block still a whole one.
- **check:** pass
- **compare:** significantly slower, 0.993x [0.989 – 0.997] (load 11.9)
- **Kept:** no
- **Notes:** 0.97x to 0.98x from 1,024 to 4,096 (the loop's overhead per element doubles), nothing elsewhere. One cache line of each stream per iteration, attempt 1's shape, is the best of the three.

## Where it stands

Final `judge run --unlocked --record`, kernel as of attempt 1, at a load average of 9 to 11 (the judge warned of a noisy machine): 3.15x [3.14 – 3.16] over naive C over both distributions (half_true 3.16x [3.14 – 3.18], mostly_true 3.14x [3.13 – 3.15]), 9.62x [9.58 – 9.65] over NumPy. 2.1x at 16, 4.0x at 64, 4.9x to 5.0x from 256 to 4,096, 2.6x to 3.3x from 16,384 to 1,048,576, 1.8x to 2.1x at 4,194,304 and 16,777,216.

The close placement (out 16 bytes behind its input) costs nothing: 1.05x [1.04 – 1.05] of the clear placement overall, 0.95x at 65,536 and 1.15x to 1.24x at 262,144 and 1,048,576, within what the busy machine moves.

What the kernel requires of its caller:

- out does not overlap c, a or b: the last block reads the inputs again for up to 31 elements already written.
- A byte of c is true when it is not zero (`cmtst`, and `cmp`/`csel` under 16 elements); the judge sends only 0 and 1.
- No buffer needs any alignment.

Not tried:

- **Sign extension (`sxtl`, `sxtl2`) in place of `tbl` for the lane masks.** Six instructions per sixteen elements where `tbl` takes four, but no table to load; it could only help the smallest sizes.
- **A quiet machine.** Every figure here was taken with other work running; the gains from 16,384 elements up should be measured again when the machine is idle.
