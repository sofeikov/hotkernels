# atan2_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), macOS 27.2.1; attempt 1 with `--unlocked`, since the kernel was new, the later ones locked. The machine was busy: the one-minute load average during each timing is given with it, and the intervals are tighter than the machine's state deserves.

The kernel must give the bits of macOS's C library `atan2`, which NumPy's loop calls, so it is the library's algorithm, read from its instructions, computed on two elements at a time (`docs/atan2-design.md`). Its time is 5.2 to 5.4 ns an element at every size and on every kind of data since attempt 7, 6.2 to 6.5 before attempt 2. The library's ranges from about 6 ns, where its branches are predicted (the same few points timed over and over, or points all in one direction), to 25 ns on random points.

## 1. Baseline: the library's steps for both lanes, masked; a scalar transcription for the rest

- **Idea:** compute every step of the library for both lanes of a vector with `|y|`, masking a step to +0 in a lane where the library would not take it, and put y's sign back with `eor`. Lanes whose result is `lo + hi` (ties, `v` = 0) stay on the vector path. Lanes the vector path does not cover (NaN; `u` outside [2^-511, 2^512) unless a tie; exponents more than 30 apart with `v` not 0) send both elements of the vector to a scalar routine that is the library's 187 instructions transcribed, entered with `b` and left with `br x16`. Comparisons of magnitudes on the bits as integers, so no spurious flag. FPCR not round to nearest, or flushing denormals: everything to the scalar routine. `d8` to `d15` saved below `sp`; fourteen constants in registers.
- **check:** pass, 62,419 cases.
- **compare:** n/a (first version). `run`: 2.85x [2.84 – 2.86] over naive C overall, 3.40x [3.38 – 3.40] over NumPy. Random: 1.03x at 16, 2.9x at 64, 3.0x at 1,024, 4.1x from 65,536 up (6.49 ms against 26.5 ms at 1,048,576). Gradients of an 8-bit image: 0.95x at 16, 2.2x to 2.4x from 64 to 4,096, 3.2x to 3.3x from 16,384 up.
- **Kept:** yes
- **Notes:** besides the judge, a program outside the repository assembled this file beside the library's `atan2` and compared bits and reported flags on 129 million elements of every class, at offsets of 0 and 8 bytes, a third with `out` equal to `y`: 0 differ. At 16 elements the judge times the same points repeatedly and the library's branch predictor learns them; with a different matrix on every call, from Python, the binding is 1.45x faster at 8 elements and 1.78x at 16. Close placement (output 16 bytes behind the input): 1.00x of the clear placement at every size.

## 2. Two vectors per iteration, in lockstep

- **Idea:** a loop of four elements, two independent vectors A and B, each instruction of A followed by the same instruction of B, so that two chains are in flight within the window the core can reorder. Registers: only 1.0 stays in a register (`v31`); every other constant is loaded in the iteration where it is used, once for both vectors (the loads go to the load units, not the vector ones). `y`'s sign is no longer kept through the iteration: `y` is loaded again before the store and its sign put on the result with `ushr` and `sli` (the result for `|y|` has a clear sign bit). The sign-bit constant is gone too: `s` and its negation take the sign from a mask with `shl #63`. One slow-lane test for both vectors, so a slow lane sends four elements to the scalar routine. Registers allocated by a script that interleaves the two vectors and runs a linear scan: 24 at the peak, 245 instructions for four elements against 262 for two iterations of the old loop. The old loop takes the last two or three elements.
- **check:** pass, 62,419 cases.
- **compare:** significantly faster, 1.12x [1.10 – 1.14]; 1.12x at every size from 64 up on both distributions, 1.09x at 16 on gradients. Load 26 rising to 50 during the run.
- **Kept:** yes
- **Notes:** 5.8 ns an element at 1,024, from 6.5.

## 3. The rotations' test on the bits

- **Idea:** each rotation tests `v >= u k` with an `fmul` and an `fcmge`, four and three cycles in the chain of every element. `k` is 2^-1, 2^-2 or 2^-3 and `u` is normal there (in [2^-511, 2^512), or 1), so `u k` is `u`'s bits less 1, 2 or 3 times 2^52, exactly, and with `v >= 0` the comparison is `cmhs` on the bits: two integer operations of two cycles each, which raise nothing, as the `fcmge` on these operands did not.
- **check:** pass, 62,419 cases.
- **compare:** significantly faster, 1.04x [1.04 – 1.04], at every size of both distributions. Load 15.
- **Kept:** yes
- **Notes:** the loop is bound by latency as much as by the vector units: a shorter chain helps although the instruction count grew by two (constants loaded).

## 4. Three instructions fewer per vector before the rotations

- **Idea:** `hi` and `lo` start as `pi` or 0 by an `and` of `x`'s sign mask with `pi`'s halves, loaded as whole vectors, instead of an `and` with 1.0 and two `fmul`. The tie is `fcmeq` of `|y|` and `|x|`, which is false for a NaN, so the separate test for a NaN `|y|` and its `orr` go: a NaN in either argument makes `u` a NaN, whose bits are outside the range the vector path takes, and a tie can no longer hide it. `fcmeq` raises invalid only for a signalling NaN, as `fmax` beside it already does, and such a vector goes to the scalar routine, which raises the library's flags itself. 241 instructions for four elements.
- **check:** pass, 62,419 cases.
- **compare:** significantly faster: 1.03x [1.00 – 1.06] at load 82, then 1.016x [1.013 – 1.018] at load 39 to 56; 1.01x to 1.02x at every size.
- **Kept:** yes

## 5. Vector B a few instructions behind A

- **Idea:** in each block of the iteration (before the rotations, each rotation, the exponent test, the series) start B four instructions after A, so that the two vectors do not reach the same unit, the divider above all, in the same cycle.
- **check:** pass, 62,419 cases.
- **compare:** significantly slower, 0.990x [0.989 – 0.991]. Load 47 to 60.
- **Kept:** no
- **Notes:** the core reorders within a window far larger than four instructions; the static order only lengthens B's chain.

## 6. `s v` before the far-apart mask

- **Idea:** `sv = s v` was computed after `v` was masked to 0 where the exponents are more than 30 apart, so the `fmul` waited for the exponent test. Multiply first and mask `sv` instead: the product of `v` and ±1 raises nothing, the two differ only in the sign of a zero in a lane whose result is `lo + hi`, and the multiply runs beside the test, about four cycles off the chain before the first division.
- **check:** pass, 62,419 cases.
- **compare:** significantly faster, 1.007x [1.005 – 1.008]. Load 26 to 46.
- **Kept:** yes

## 7. The rotations' multiply-adds as adds

- **Idea:** where a rotation applies, `u k` and `v k` are exact and are `u`'s and `v`'s bits less `sh` times 2^52 (`v >= u k >= 2^-514` there, so `v k` is normal too). Each of the library's `fma` with `k` is then the `fadd` or `fsub` of that exact product, which rounds once as the `fma` does: `u' = u + (v k)_m`, `e = (u - u') + (v k)_m`, `v = v - (u k)_m`. Where the step does not apply the masked products are +0, as `v_m` and `u_m` were. No `mov` of `u` before the `fma`, and no `k` constants; the same 241 instructions.
- **check:** pass, 62,419 cases.
- **compare:** significantly faster, 1.004x [1.003 – 1.005]. Load 51 to 105.
- **Kept:** yes
- **Notes:** a fraction of a percent; the loop is now close to the vector units' throughput, about 58 cycles of 232 vector instructions for four elements at four a cycle, against about 68 measured.

## What to try next

The run that made attempts 2 to 7 (issue 438) ended at 1.19x [1.191 – 1.195] over attempt 1 by `compare` against `main`, at load 17 to 57, with the last attempts each worth under 1%. What is left:

- **Fewer vector instructions.** The loop is near the vector units' throughput (232 vector instructions, about 58 cycles of the 68 measured for four elements), so only fewer instructions would help much. The candidates are small: `fneg` and `fmla` for `t p - tp` (two, where the library has one `fnmsub`, which has no vector form), the three masks of each rotation, the two instructions that put `y`'s sign on the result.
- **Three vectors per iteration.** Two vectors peak at 24 registers; a third would need about 35, so it would need constants or intermediate values moved through memory, and the loop is no longer bound by latency alone.
- **Not worth repeating:** starting B a few instructions behind A (attempt 5, slower).
