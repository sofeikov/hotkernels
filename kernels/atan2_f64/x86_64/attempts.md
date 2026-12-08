# atan2_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF, Linux, glibc 2.43 (Ubuntu 2.43-2ubuntu2.7), NumPy 2.5.5, locked, pinned to one performance core by the judge. Other sessions were running on the machine at times; the load average is given where it was high.

The kernel must give the bits of glibc's `atan2`, which NumPy's float64 loop calls on a processor without AVX-512, so it is glibc's algorithm: `__ieee754_atan2` of `sysdeps/ieee754/dbl-64/e_atan2.c`, in the form GCC compiled it for the ifunc variant glibc picks on a processor with FMA and AVX2 (`e_atan2-fma.c`, `-mfma -mavx2`). Which operations are fused is read from the disassembly of this machine's `libm.so.6` (the variant at offset 0x9f190, reached through the resolver of `__atan2_finite`); the C source does not say. `docs/atan2-design.md` has the algorithm and how the kernel was checked.

Besides the judge, a program outside the repository (a C harness linked with `kernel.o` and `-lm`) compares the kernel with glibc's `atan2` call by call, bits and the four flags NumPy reports, on arrays of 0 to 4,099 elements, at offsets of 0 and 8 bytes, a third of the calls with `out` equal to `y` and a third equal to `x`, with twelve classes of point mixed element by element or one or two classes per call: standard normal, image gradients with zeros, random bit patterns, every exponent, ratios a few units in the last place from 1/16, (k + 1/2)/256, k/256 and 1 and their reciprocals, exponents 52 to 61 apart, magnitudes beside 2^-500 and 2^500, exponents within 60 of each other, small whole numbers, eighteen special values (zeros, infinities, quiet and signalling NaNs with payloads, denormals, the extremes, the scaling thresholds and their neighbours) against each other and against normal values, any exponent with the other within 60, and ratios from 1/256 to 1. Before the assembly, a C model of the vector path's per-lane arithmetic was checked against the library on 17.5 million points the vector path takes: 0 differ.

## 1. Baseline: every path of the main algorithm in four lanes, blended; glibc's own instructions for the rest

- **Idea:** classify a vector of four on the exponent fields (both in [523, 1522], at most 56 apart: the main path). Compute u and du with two `vdivpd`, then both paths for every lane: the series for u < 1/16, and the table row, gathered with seven `vgatherqpd` at round(256 max(u, 1/16)) - 16. The four cases share one sequence through an exclusive or of the sign (s), C = m pi/2 and C1 = m hpi1 with m = 0, 1, 1, 2, and case (i)'s du added inside the series' last fused multiply-add; the table's case (i), whose sum is different, is computed beside the others and chosen by blend. A vector with a lane off the main path is computed with 1.0 there, then those lanes take their constant (y = 0, x = 0, exponents 57 or more apart), or, for a NaN, an infinity, a magnitude glibc scales or a quotient that may underflow, the four elements go to a scalar routine that is glibc's `__ieee754_atan2_fma` transcribed instruction for instruction from the disassembly (no frame, its MXCSR words in the red zone, entered with `jmp` and left with `jmp r11`). The last n % 4 elements, and every element under a non-default MXCSR, go there too. Gathers: `vgatherqpd`, seven per vector.
- **check:** pass, first time, 62,419 cases.
- **compare:** n/a (first version). `run` (load average 4 to 12 during it): 4.00x [4.00 – 4.01] over naive C overall, 4.52x [4.51 – 4.53] over NumPy. Random: 5.7x over NumPy from 16,384 elements up (3.02 ms against 16.9 ms at 1,048,576). Gradients of an 8-bit image: 2.9x to 3.4x (4.77 ms against 15.2 ms at 1,048,576).
- **Kept:** yes
- **Notes:** the harness: 128,623,628 elements, 0 differ in bits, 0 calls differ in a reported flag. The kernel takes 2.9 ns an element on random points and 4.5 on gradients, whose vectors nearly all hold a zero and take the special-lane block. Close placement (output 16 bytes behind the input): 0.98x of the clear placement overall, 0.91x at 16,384.

## 2. The table's rows loaded as pairs instead of gathered

- **Idea:** knock-out variants with a timing loop outside the judge (1,024 standard normal points, repeated) showed where the time goes: with plain loads in place of the seven `vgatherqpd` the kernel took 1.99 ns an element instead of 2.72; with both divisions replaced by a multiply, 2.58. So the gathers cost about 15 cycles a vector, the divider little. Each lane's row offset goes to a general register (`vmovq`, `vpextrq`, `vextracti128`), and each pair of coefficients is two 16-byte loads joined by `vinsertf128` per two lanes, then `vunpcklpd` and `vunpckhpd`: sixteen loads, eight inserts and seven unpacks for the seven coefficients. rbx, rbp and r12 hold the offsets, pushed and popped; `c1` waits in the red zone.
- **check:** pass
- **compare:** significantly faster, 1.047x [1.044 – 1.050]; random 1.05x, gradients 1.04x.
- **Kept:** yes
- **Notes:** the outside timing loop: 2.55 ns an element against 2.72. The harness: 9.5 million elements, 0 differ.

## 3. Skip the series when no lane needs it, and the table when no lane needs it

- **Idea:** about 85% of vectors of standard normal points have u >= 1/16 in all four lanes; branch on `vmovmskpd` of u < 1/16 around the series (and around the table when all four lanes take the series), saving some twenty operations on those vectors.
- **check:** pass
- **compare:** significantly faster overall, 1.061x [1.056 – 1.065], but not where it matters: random 1.11x up to 16,384 elements and 0.94x from 262,144 up; gradients 1.14x small, 1.02x large.
- **Kept:** no
- **Notes:** the gain is the branch predictor learning the judge's repeated small arrays. On a large array, or on new data each call, the branch is mispredicted on about one vector in six and costs more than it saves. Rejected despite the overall figure.

## 4. Constant lanes as operands of the main path instead of a block of their own

- **Idea:** a lane glibc answers with a constant (y = 0; x = 0; exponents 57 or more apart, but for x > 0 with y the smaller) went through the main path on (1, 1) and then a block that reloaded y and x, sorted the lanes again and blended the constants in. Instead, give such a lane operands on which the main path computes the constant itself: (|y|, |x|) = (0, 1) gives 0 or pi by x's sign bit, (1, 0) gives pi/2. With u = 0 the series leaves C + C1, which rounds to C (C1 is below half a unit in the last place of C), and the four cases choose C by x's sign as glibc's tests do; (0, 0), both zero, becomes (0, 1). The lanes are sorted once, before the main path, and a lane that is none of these sends the vector to the scalar routine before any arithmetic. The image gradients put a zero in nearly every vector.
- **check:** pass
- **compare:** significantly faster, 1.043x [1.042 – 1.044]; random 1.00x, gradients 1.09x.
- **Kept:** yes
- **Notes:** the outside timing loop: gradients 3.54 ns an element against 3.84, random unchanged at 2.57. The harness: 32 million elements, 0 differ.

## 5. Row offsets through the red zone, and x's sign as a mask

- **Idea:** llvm-mca (`-mcpu=alderlake`) puts the loop at about 40 cycles a vector on each of ports 0, 1 and 5, with nothing else close: it is bound by its vector instructions, so the lever is fewer of them. Taking the four row offsets out of a vector register costs seven (`vmovq` twice, `vpextrq` twice at two each, `vextracti128`); a store to the red zone and four scalar loads cost none, the loads using the load ports, and the store forwards to them. Two `vblendvpd` on x's sign (case (i)'s mask, and the 1 that x < 0 adds to m) become one `vpcmpgtq` and an `and` each.
- **check:** pass
- **compare:** significantly faster, 1.070x [1.070 – 1.071]; random 1.06x, gradients 1.08x, the same at every size.
- **Kept:** yes
- **Notes:** the outside timing loop: random 2.39 ns an element against 2.57, gradients 3.24 against 3.53. The harness: 646 million elements in two million calls, 0 differ.

## 6. The table's exact sum without its branch

- **Idea:** case (i) of the table path forms `v = (u - c0) + du` with its rounding error, by glibc's `EADD`: Dekker's sum, whose order depends on which operand is the larger, so the kernel computed both orders and blended (two `and`, a compare, four sums and a `vblendvpd`). Both orders give the exact error of the rounded sum, and so does the sum without a branch (2Sum: `bb = v - t3`, `(t3 - (v - bb)) + (du - bb)`), which is the same number in five operations. Where the error is zero the sign of the zero may differ, which cannot reach the result: it is multiplied by `c2` and added to terms that end in `c1`, which is not zero.
- **check:** pass
- **compare:** significantly faster, 1.045x [1.045 – 1.045]; random 1.05x, gradients 1.04x.
- **Kept:** yes
- **Notes:** the outside timing loop: random 2.27 ns an element against 2.39, gradients 3.12 against 3.24. The harness: 323 million elements in a million calls, 0 differ.

## The run recorded

`uv run judge run atan2_f64 --record` after attempt 6, load average 1.5 to 2.4: 6.01x [6.00 – 6.02] over naive C and 7.12x [7.11 – 7.13] over NumPy on random points, 4.01x [4.00 – 4.01] and 4.45x [4.44 – 4.45] on image gradients. At 1,048,576 elements: random 2.55 ms against 17.28 ms for NumPy (6.77x), gradients 3.74 ms against 15.48 ms (4.14x).

With the output 16 bytes behind the input: 0.98x [0.98 – 0.99] of the clear placement overall, from 0.94x at 1,048,576 elements to 1.05x at 262,144. The loop loads `y` and `x` at the top and stores at the bottom of some 150 instructions, so a store waits on nothing a later load needs; the 6% at a million is within what the large sizes vary by from run to run here. Not pursued.
