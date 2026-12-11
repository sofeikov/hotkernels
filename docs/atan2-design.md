# `np.arctan2` on float64: macOS's atan2, two elements at a time

This answers [issue 221](https://github.com/sofeikov/hotkernels/issues/221) on ARM64. `np.arctan2(y, x)` on float64 calls the C library's `atan2` once per element, 25 ns each on an Apple M1 Pro, against 1.9 ns for `np.hypot` and 5.9 ns for `np.exp` on the same data. That is 9.1% of `skimage_pipeline` (`skimage.feature.hog` takes the angle of every pixel's gradient) and 6.4% of `particle_filter` (the bearing of every particle) in the profiles the issue quotes, and 9.5% and 7.3% in the record of the second applications study ([applications-second-findings.md](applications-second-findings.md)).

The kernel `atan2_f64` computes the `atan2` of macOS's C library, operation for operation, on two elements per instruction, and raises the same floating-point flags. A binding loop replaces NumPy's inner loop of `arctan2` on float64 with it, on ARM64 only, and `install()` keeps that loop only after comparing it with NumPy's own on the machine.

On an Apple M1 Pro the kernel takes 5.2 to 5.4 ns an element whatever the data, against 26 ns for the library on random points and 20 ns on the gradients of an image: about 4.9x and 3.9x faster than NumPy at a million elements (judge), and 4.9x to 5.0x from Python. `skimage_pipeline` spends 27 ms in `np.arctan2` instead of 108 ms, about 7% of the run. `particle_filter` gains little: its points all lie in one direction, the library's branches are predicted and it takes 7 ns an element there, against about 6 for the kernel with the gather of a column, so the run's 71 ms of `np.arctan2` become 61 ([Speed](#speed)).

## What NumPy computes

The float64 loop of the `arctan2` ufunc calls `npy_atan2`, which is the C library's `atan2`, for each element; on ARM64 NumPy 2.5 has no vector loop of its own for it, which the judge confirms: it compares the kernel, which is the library's operations, with `np.arctan2` at every size, and they agree bit for bit. The result is therefore whatever the C library returns, bit for bit, and the floating-point flags it raises are those NumPy turns into warnings, or errors under `np.errstate`. On x86-64 NumPy calls its own vector `atan2` (Intel's SVML) on processors with AVX-512, and the C library's elsewhere.

`atan2` is not correctly rounded, and C libraries differ in which of two neighbouring doubles they return. So the kernel cannot be any accurate `atan2`: it is exact only if it computes the same sequence of operations as the library NumPy calls. That is the approach the `hypot` kernels took ([second-shortlist-design.md](second-shortlist-design.md), decision 1), with the same consequence: the kernel is right only beside one library, and the machine it runs on must confirm that before it is used.

## macOS's atan2

Read from its instructions on macOS 27.2.1 (Darwin 27.2.0, build 26B131), Apple M1 Pro, as the `hypot` kernel's author read `hypot`: a program looked `atan2` up with `dlsym`, wrote its first 1,500 words out as `.word` directives after `.space` padding that puts them at the same offset within a page, and `objdump -d` disassembled them, so that each `adrp` names the right constant. The function is 187 instructions, and its constants are 20 doubles read at those addresses.

With `y` and `x` the arguments, and `hi`, `lo` a sum of two doubles accumulating the angle:

1. **NaN.** If either is a NaN, return `y + x`.
2. **Signs.** `s = 1`, `hi = lo = +0` when `y`'s sign bit is clear; `s = -1`, `hi = lo = -0` when it is set. If `x`'s sign bit is set: `hi = fma(s, pi_hi, lo)`, `lo = fma(s, pi_lo, lo)`, `s = -s`, `x = |x|`. Then `ay = |y|`.
3. **A tie**, `x == ay`: return `lo + hi` if both are zero, and otherwise `hi = fma(s, pi/4_hi, hi)`, `lo = fma(s, pi/4_lo, lo)`, return `lo + hi`. This includes two infinities.
4. **Order.** If `x < ay`: `hi`, `lo` take `s` times pi/2 the same way, `s = -s`, `u = ay`, `v = x`. Otherwise `u = x`, `v = ay`. Now `v < u`.
5. **Scaling.** With `e(u)` the exponent field of `u`: when `e(u)` is from 0x200 to 0x5fe (`2^-511 <= u < 2^512`) nothing. Below, `u` and `v` are multiplied by `2^768`. Above, they are multiplied by `2^-768` if `e(v) >= 0x5fb`; otherwise step 6 is skipped.
6. **Three rotations.** `ul = 0`, the low part of `u`. For `k` = 1/2, 1/4, 1/8 in turn, if `v >= u * k` (as `!(v < u * k)`): `u' = fma(v, k, u)`, `ul += fma(v, k, u - u')` (the first time `ul = that + 0`), `v = fma(u, -k, v)`, `hi = fma(s, atan(k)_hi, hi)`, `lo = fma(s, atan(k)_lo, lo)`, `u = u'`. Each rotates the point by `-atan(k)`: `atan(v/u) = atan(k) + atan((v - k u) / (u + k v))`.
7. **Far apart.** If `e(u) - e(v) > 30`: when the difference is at least 61 and `hi != 0`, return `lo + hi`. Otherwise `t = (s v / u) * 2^128`, and if `t != 0`, `lo = fma(fma(t, -2^-64, t), 2^-128, lo)`; return `lo + hi`.
8. **The series.** Otherwise, with `C1 = -1/3` as a sum of two doubles and four further coefficients `C2`, `Q0`, `Q1`, `R0`, `R1`:

   ```
   sv = s * v;  t = sv / u;  t2 = t * t
   tl = fma(-ul, t, fma(-t, u, sv)) / u                 the low part of the quotient
   c = t2 * C1_hi;  p = c + 1;  c = (c + (1 - p)) + C1_lo     1 + C1 t2 as p + c
   tp = t * p;  tl = fma(tl, p, fma(t, c, fma(t, p, -tp)))   t (1 + C1 t2) as tp + tl
   k = t * C2 * ((R1 + (t2 + Q1) t2) t2) * ((R0 + (t2 + Q0) t2) t2)   the rest of the series
   S = hi + tp;  h = tp + (hi - S)
   return S + (h + ((lo + k) + tl))
   ```

   The two products in `k` are computed as one two-lane vector in the library, which gives the same bits per lane as two scalar computations.

Every operation is rounded to nearest by FPCR, and a fused multiply-add rounds once.

**Checked against the library.** A C model of exactly those operations (compiled with `-ffp-contract=off`, the fused operations written as `fma`) against the library's `atan2`, called through a pointer so that the compiler cannot fold it, on 220,000,000 pairs drawn from ten classes: standard normal; random bit patterns; magnitudes over the whole range of either sign; special values (zeros of both signs, infinities, quiet and signalling NaNs with payloads, the smallest denormal, the largest double); magnitudes from 2^-60 to 2^60; one coordinate a few units in the last place from the other times 1/8, 1/4, 1/2, 1, 2, 4, 8, 3/4, 6/7, 0.4 and 1/3; small whole numbers; magnitudes either side of 2^511 and of 2^-511; small ratios. **0 differ.**

## The kernel

### Odd in y

The library's result for `-y` is the negation of its result for `y`, bit for bit, in round to nearest: step 2 starts from `s = -1` and `-0`, and every later operation is a product with `s` or a sum of terms that all change sign, which rounding to nearest preserves. The one exception would be a sum that is exactly zero, which rounding to nearest makes `+0` whatever the signs; but an intermediate zero only reaches the result if the result is zero, and the result is zero only where `hi` and `lo` stay `±0`, where the library returns `-0 + -0` for `y = -0`, which the negation also gives. So the kernel computes every element with `|y|`, as if `s` started at 1, and puts `y`'s sign bit on the result with one exclusive or. NaNs are not computed this way: they go to the scalar routine (below).

With `y >= 0`, `hi` and `lo` are never `-0`, which the rotations need.

### Two elements per vector

For each vector of two elements the kernel computes every step of the library for both, and keeps per element the result of the path the library would take:

- **Before the rotations.** `hi`, `lo` start at `pi` or 0 by `x`'s sign. `u = fmax(|x|, |y|)`, `v = fmin(|x|, |y|)`. Where `|y| > |x|`, compared as integers on the bits, `hi`, `lo` take `s` times pi/2 and `s` changes sign; where `|y| == |x|` and is not 0, they take `s` times pi/4. These are `fmla` by `s` masked to 0 where the step does not apply: `hi + 0 * c` is `hi` because `hi` is not `-0`.
- **The rotations,** each masked the same way: `u_m`, `v_m` and `s_m` are `u`, `v` and `s` where `v >= u k` and 0 elsewhere, and the step computes `u' = fma(v_m, k, u)`, `e = fma(v_m, k, u - u')`, `v = fma(u_m, -k, v)`, `ul += e`, `hi = fma(s_m, atan(k)_hi, hi)`, `lo` likewise. Where the step does not apply these give `u' = u`, `e = +0`, `v - 0 = v`, `ul + 0 = ul` and `hi + 0 = hi`: `ul` is never `-0`, since `e` is the exact error of a sum rounded to nearest, which is `+0` when it is zero.
- **The series,** on `v` where the exponents of `u` and `v` are at most 30 apart and on 0 elsewhere.
- **The result:** the series where the exponents are at most 30 apart, `lo + hi` elsewhere.

Three kinds of element leave the vector path. Before the rotations, those where `u` is outside `[2^-511, 2^512)` and `|x| != |y|` (a NaN's bits are above that range, as are an infinity's): the library scales them or skips the rotations. And a tie where `|y|` is a NaN. After them, those whose exponents are more than 30 apart and whose `v` is not 0: the library's step 7 there needs `hi != 0` and a difference of 61 or more, or takes the tiny path. Elements whose `v` is 0, which every `y = 0` or `x = 0` gives, and ties, which images give often, stay on the vector path with `lo + hi`, which is what the library returns for them: with `v = 0` either `hi != 0` and the difference is at least 61, or `t = 0` and `lo` is left alone. Before the rotations the elements that leave, and the ties, have `u` set to 1 and `v` to 0, so that no operation sees a NaN, an infinity or a magnitude that could overflow or underflow.

If any element of a vector leaves, the vector's two elements go to the scalar routine, which is the library's 187 instructions transcribed with their constants read from the kernel's own. A vector is tested after it is computed and before anything is stored, so `out` may be `y` or `x`. The last element of an odd `n` goes to the scalar routine, and so does every element when FPCR is not in round to nearest or flushes denormals to zero: there the identities above need not hold.

### Floating-point flags

NumPy reports four flags: invalid, divide by zero, overflow and underflow. The kernel raises each of them exactly where the library does:

- On an element of the series it computes the library's operations, so it raises the library's flags.
- On an element whose result is `lo + hi` it computes the library's operations up to that sum, and the rest of the vector path's operations on `v = 0` or on `u = 1, v = 0`: products and sums of zeros and of ordinary numbers, and `0 / u` with `u` normal, which raise nothing.
- The masked rotations raise nothing where they do not apply, since their operands are 0 or `u`. Where they do apply, `v >= u / 8` and `u` is in `[2^-511, 2^512)`, so no operand or result is near the limits of the format.
- `fmax` and `fmin` raise invalid for a signalling NaN, as the library's first comparison does on that element. Comparisons of magnitudes are integer comparisons of the bits, which raise nothing; the one floating-point comparison, `v >= u k`, never sees a NaN.
- The scalar routine is the library's own instructions.

So the binding needs no second pass over a call that raised a flag, unlike the `hypot` kernel of [#158](https://github.com/sofeikov/hotkernels/pull/158), whose x86-64 path raised one the library did not. NumPy turns the kernel's flags into warnings as it would the library's.

### Two vectors per iteration

One vector's computation is some 120 instructions that mostly wait on one another, two divisions among them, and on its own it leaves the vector units idle while it waits. The main loop therefore takes two independent vectors, four elements, per iteration, each instruction of one beside the same instruction of the other, so that two chains are in flight at once ([issue 438](https://github.com/sofeikov/hotkernels/issues/438)). It differs from one vector's loop in four ways, none of which changes a result:

- **Registers.** Two vectors need twice the registers, so the loop keeps only 1.0 in a register and loads every other constant in the iteration that uses it, once for both vectors; loads go to the load units, which the loop leaves mostly idle. `y`'s sign is not carried through the iteration: `y` is loaded again before the store, and its sign bit is inserted into the result, whose sign bit is clear since the result for `|y|` lies in [+0, pi]. A script interleaves the two vectors and allocates the registers: 24 at the peak, of `v0` to `v31`, for 241 instructions.
- **The rotations on the bits.** `k` is 2^-1, 2^-2 or 2^-3, and where a rotation applies `u` is normal and `v >= u k >= 2^-514`, so `u k` and `v k` are exact, and are `u`'s and `v`'s bits less 1, 2 or 3 times 2^52. The test `v >= u k` is then an integer comparison on the bits, and each of the library's multiply-adds with `k` is an addition of the exact product, which rounds once as the multiply-add does: `u' = u + (v k)_m`, `e = (u - u') + (v k)_m`, `v = v - (u k)_m`, with the products masked to +0 where the step does not apply.
- **Fewer operations before the rotations.** `hi` and `lo` start as `pi`'s halves masked by `x`'s sign. The tie is a floating-point comparison of `|y|` and `|x|`, false for a NaN, so a NaN can no longer hide behind a tie and needs no test of its own: it makes `u` a NaN, whose bits are outside the range the vector path takes. That comparison raises invalid only for a signalling NaN, as `fmax` beside it does, and the iteration then goes to the scalar routine, which raises the library's flags.
- **One test for both vectors.** A lane the vector path does not cover sends all four elements to the scalar routine.

The last two or three elements go through the one-vector loop of the first version, the last of an odd `n` to the scalar routine.

### Registers and constants

In the one-vector loop, which the main loop leaves the last two or three elements, fourteen constants stay in registers, in `v8` to `v15` and `v18` to `v23`; `d8` to `d15` are saved on the stack on entry and restored before the tail, since that loop needs every vector register. Pairs of constants used by one multiply-add each (`pi`, `pi/2`, `pi/4`, the three `atan(k)`, the three `k` and `C1_hi`, `C2`) sit in the two halves of one register and are used by element. The polynomial's `Q0`, `Q1`, `R0`, `R1` and `C1_lo` are loaded from memory in every iteration, into the registers their sums accumulate into.

## How it was checked

**The kernel against the library**, by a program that assembles `kernel.s` beside the library's `atan2` (outside the repository) and compares bits and flags call by call: arrays of 0 to 4,095 elements, `y`, `x` and `out` at offsets of 0 or 8 bytes, a third of the calls with `out` equal to `y`, the classes of the model's check mixed element by element or one pair of classes per array, FPSR cleared before each side and compared after. On 129 million elements: **0 differ in bits, 0 calls differ in a reported flag.**

**The judge** compares the kernel with `np.arctan2`, which on this machine is the library, at every size and memory placement, on its general float classes crossed with each other (zeros of both signs, denormals, infinities, NaNs, extremes, ties, every quadrant) and on three classes the spec adds to both arguments: random bit patterns, so every exponent and NaN payload; every exponent of either sign; and points a few units in the last place from the ratios where the algorithm changes path, at ordinary magnitudes and next to the scaling thresholds. With `--unlocked`, as for any new kernel, that is **62,419 cases, all passed.**

**`install()`** compares `np.arctan2` with and without the hook on 7,232 points before it keeps the hook: 1,024 standard normal points first, on the vector path; then, shuffled together, points beside the path ratios, magnitudes from 2^-200 to 2^200, small whole numbers with zeros and ties, magnitudes above 2^505 and below 2^-505 and a mix of the two; then every ordered pair of eight special values (zeros, infinities, two quiet NaNs, 1 and -1.5); the same points' every other `y` against the `x` between them and the reversed `y` against the number 1.0, which reach the binding's gathering path ([The binding](#the-binding)); and the first call again with `out=y`. No point gives a denormal result, so the probe raises no flag under any `np.errstate`.

**What the checks catch.** Three changes to one constant each, the package rebuilt after each:

| Change | Results changed (of 2 million normal points) | `install()` | `judge check` |
|---|---|---|---|
| `C1_lo`, the low half of -1/3, by one unit in its last place | 0 | keeps the hook, rightly | - |
| `C2` by one unit in its last place | 2 | keeps the hook | fails: `out[29]` one unit in the last place off, at 61 elements |
| `C2` by 2^16 units in its last place | - | removes the hook: its self-test failed | - |
| `R0`, in the scalar routine's copy only, by 2^16 units | 0 on the vector path | removes the hook | fails at one element of the `pairs` class |

The probe is a guard against a library that computes differently, and catches that on its few thousand points, on the scalar path too. A change that alters one result in a million is beyond any probe a call to `install()` can afford; the judge and the whole-range comparison above are what show the kernel exact.

**`delivery check`** runs `np.arctan2` with and without hotkernels on every value class of either argument against random data at every size of the sweep, every pair of classes at 1, 7 and 64 elements, every ordered pair of 32 edge values, points of every magnitude, points beside the path ratios at five magnitudes and signalling NaNs, each under `np.errstate(all=...)` set to raise, warn and ignore, and every spelling on every layout, `np.arctan2.reduce` and `np.arctan2.accumulate` included: **8,339 cases, 6,311 of them taken by the kernel, 0 differ** in results, exceptions or warnings. The whole `delivery check` is 690,857 cases, all passed.

## Where it is exact, and the guard

The kernel matches the library it was read from: macOS 27.2.1 on Apple silicon. Another macOS version may have another `atan2`. The `install()` probe is the guard: on a machine where the two differ on any of its points, the hook is removed and the call is NumPy's, as `report()` says. A version that changed only the last bits of a few results would pass a probe that happens not to meet them; the probe's points are those on which a change of algorithm would show first, and the judge's whole-range check, run on a new macOS, would show the rest.

## The binding

On ARM64 the inner loop of `arctan2` for `dd->d` is replaced through `PyUFunc_ReplaceLoopBySignature`, as for `remainder` and the comparisons (`hook_loop.c`). The kernel takes a call when the output does not step by zero and each input is the output itself, the same address and the same step, or spans no byte the output spans. When the three operands step by one element the kernel runs over them directly: `np.arctan2(y, x)`, `np.arctan2(y, x, out=y)`, rows of a C-ordered matrix. Otherwise the binding gathers blocks of 256 elements of `y` and `x` into arrays on the stack, runs the kernel on them, and stores or scatters the results: a column of a matrix, as `particle_filter`'s `np.arctan2(particles[:, 1], particles[:, 0])` takes, a reversed view, a number for `y` or `x`, which NumPy passes as a step of zero. Each result depends on its own `y` and `x` alone, so blocks give the bits one pass would. The gather costs well under a nanosecond an element beside the kernel's 6.5.

NumPy keeps an output that overlaps an input in part, as `np.arctan2.accumulate` makes (its `y` is the output one element behind), and the accumulator of a one-dimensional `np.arctan2.reduce`, which steps by zero and is each next element's `y`. Over the rows of a matrix, `np.arctan2.reduce` hands the loop a whole row as both output and `y`, which the kernel takes. float32 has a loop of its own, which is NumPy's. Integer operands reach the loop once NumPy has converted them. Calls left to NumPy are not counted, as for `remainder`: every float64 `arctan2` reaches the hook.

The hook is not built on x86-64: the kernel reproduces macOS's library, and there NumPy calls glibc's `atan2` or SVML's. The kernel ships there as its naive C, which nothing calls.

## Clean-room inexact kernel (`atan2_inexact_f64`, ARM64 and x86-64)

Matching glibc's `atan2` bit for bit on x86-64 was tried in PR #447 and closed without merging: glibc's algorithm relies on 1,210 LGPL-2.1+ table and polynomial doubles (`uatan.tbl` and `atnat2.h`) that came from an unpublished numerical fit and cannot be regenerated from definitions, and a bit-exact kernel only activates on glibc 2.34–2.43 without AVX-512 ([issue 437](https://github.com/sofeikov/hotkernels/issues/437)).

Instead, `atan2_inexact_f64` provides a **clean-room, table-free, 100% MIT** `atan2` on **both ARM64 and x86-64**, installed under `hotkernels.install(inexact=True)`:

- **Algorithm.** For `u = max(|x|, |y|)` and `v = min(|x|, |y|)` with `u == 0` or `u ∈ [2^-500, 2^500)` and `v == 0` or `exp(u) - exp(v) < 240`:
  - If `v > u * tan(pi/8)` (where `tan(pi/8) = sqrt(2) - 1`), reduce via `r = (v - u) / (v + u)` and shift the octant multiple `q ∈ {0, 1, 2, 3, 4}` by `±1`; otherwise `r = v / u`. Thus `|r| <= tan(pi/8)` everywhere.
  - Compute `inv_den = 1.0 / den` (one division per vector), `r = num * inv_den`, and one FMA division residual `r_lo = ((num - r * den) + (num_lo - r * den_lo)) * inv_den`.
  - Evaluate a clean-room degree-10 minimax polynomial `P(r^2)` (11 coefficients fitted on `[0, tan(pi/8)]`, 0.045 ULP max error, evaluated by 2-way Horner in 5 FMA latencies) and combine `q * pi/4` (split into `PI4_HI` + `PI4_LO`) with `s * (r + r^3 * P(r^2) + r_lo * (1 - r^2 + r^4))`, then restore `y`'s sign bit.
  - `(0, 0)` stays on the vector path by substituting `den = 1.0` where `u == 0`, so flat image gradients never trigger scalar fallbacks.
  - Any lane with a NaN, infinity, extreme exponent, or tiny nonzero ratio (`exp(u) - exp(v) >= 240`) is caught by integer bit comparisons before any floating-point operation and routed to a clean-room scalar fallback that handles NaN (`y + x`), zeros, infinities, `y / x` for tiny ratios (raising `FE_UNDERFLOW` on subnormals on x86-64 to match glibc), and `2^±600` scaling for extreme exponents.
- **Accuracy & flags.** Checked against `libm`'s `atan2` on 20 million pairs on both macOS ARM64 and Linux x86-64 (0 elements > 1 ULP, 0 special-value mismatches, 0 flag mismatches), by `judge check atan2_inexact_f64` (88,797 cases, `tolerance_ulp=1`, pass on both architectures), and by `delivery check --only arctan2` (8,339 inexact cases, 6,311 taken by `atan2_inexact_f64`, 0 failed on both architectures).
- **Binding & probes.** Under default `install()`, ARM64 keeps bit-identical `atan2_f64` and x86-64 leaves `loop.arctan2.f64` unapplied (zero overhead). Under `install(inexact=True)`, both ARM64 and x86-64 install `atan2_inexact_f64`, verified on the same 7,232 probe points within 1 ULP (with exact bits on zeros, infinities, and NaNs).
- **Speed (`judge run`, 1,048,576 elements):**
  - **Apple M1 Pro (ARM64):** random **3.21 ms vs 27.06 ms NumPy (8.42x; 9.03x overall)**, gradients **3.24 ms vs 21.45 ms (6.62x; 7.21x overall)** — ~1.7x faster than exact `atan2_f64` (5.48 ms). From Python (`delivery time`): **8.47x** on random, **8.80x** on gradients, **7.30x** on columns.
  - **Intel Core i5-14600KF (x86-64, load 4.4):** random **1.94 ms vs 17.02 ms NumPy (8.76x; 10.3x overall)**, gradients **2.01 ms vs 15.26 ms (7.58x; 9.17x overall)**, output 16 bytes behind input **0.99x** of clear placement. From Python (`delivery time`): **8.82x** on gradients at 1M, **8.14x** on random at 4,096, **5.04x** on columns at 1M.

## Relation to `hypot`

Decision 1 of the second shortlist settled `np.hypot` as not built, for three reasons: it was 2% of the recorded time, its calls were on tens of elements, where the exact kernels gained nothing from Python, and an exact kernel serves only the C library it reproduces. For `np.arctan2` the first two do not hold: 9.1% and 6.4% of two applications, on 65,536 to a million elements per call. The third holds as it did, and the `install()` probe is the answer to it on ARM64. Whether a kernel may differ from NumPy where NumPy's result is the C library's is [issue 272](https://github.com/sofeikov/hotkernels/issues/272); this kernel does not need it.

## Speed

Measured on an Apple M1 Pro with other work running: the one-minute load average was 17 to 84 during these timings. The intervals of `judge run` are narrow; the figures from Python are rough.

**`judge run`**, the kernel against the naive C loop, which calls the library, and against `np.arctan2`:

| Elements | Random: kernel | naive C | NumPy | Gradients: kernel | naive C | NumPy |
|---|---|---|---|---|---|---|
| 16 | 84 ns | 102 ns (1.21x) | 433 ns | 85 ns | 95 ns (1.11x) | 426 ns |
| 64 | 333 ns | 1.27 µs (3.8x) | 1.68 µs | 333 ns | 904 ns (2.7x) | 1.29 µs |
| 1,024 | 5.3 µs | 19.4 µs (3.7x) | 22.6 µs | 5.3 µs | 14.8 µs (2.8x) | 14.6 µs |
| 65,536 | 338 µs | 1.66 ms (4.9x) | 1.67 ms | 341 µs | 1.32 ms (3.9x) | 1.33 ms |
| 1,048,576 | 5.48 ms | 26.9 ms (4.9x) | 27.0 ms | 5.44 ms | 21.1 ms (3.9x) | 21.2 ms |
| 16,777,216 | 89.9 ms | 436 ms (4.9x) | 439 ms | 88.4 ms | 345 ms (3.9x) | 344 ms |

Over every size, 3.44x [3.43 – 3.45] faster than the naive C and 4.18x [4.16 – 4.19] than NumPy. With the output 16 bytes behind the input it is 1.00x of the clear placement at every size.

The kernel's time is the same, 5.2 to 5.4 ns an element, at every size and on both kinds of data: it computes every step for every element. The library's varies, 6 to 26 ns, with how well its branches are predicted: which octant, whether a rotation applies, which path. At 16 elements the judge times the same 16 points over and over, the predictor learns them, and the library comes within 1.1x to 1.2x of the kernel. With different points on every call, as a program has, the binding is faster at every size: on two columns of an (n, 4) matrix, a new matrix for each of 4,096 calls, from Python, timed with the first, one-vector loop at 6.5 ns an element:

| Elements | NumPy | hotkernels | |
|---|---|---|---|
| 8 | 473 ns | 326 ns | 1.45x |
| 16 | 677 ns | 380 ns | 1.78x |
| 64 | 1.83 µs | 681 ns | 2.68x |
| 1,024 | 25.8 µs | 7.11 µs | 3.63x |

**`delivery time`**, from Python on one array repeated:

| Statement | Elements | NumPy | hotkernels | |
|---|---|---|---|---|
| `np.arctan2(y, x)`, standard normal | 16 | 349 ns | 222 ns | 1.57x |
| | 4,096 | 78.9 µs | 21.6 µs | 3.65x |
| | 1,048,576 | 27.3 ms | 5.56 ms | 4.91x |
| `np.arctan2(y, x)`, image gradients | 1,048,576 | 27.8 ms | 5.53 ms | 5.02x |
| `np.arctan2(m[:, 1], m[:, 0])`, columns | 16 | 341 ns | 351 ns | 0.97x |
| | 4,096 | 76.6 µs | 23.8 µs | 3.21x |
| | 1,048,576 | 27.3 ms | 6.2 ms | 4.41x |

The columns at 16 elements are the case above: one array repeated, which the library's predictor learns, and the gather on top of a tie.

**The applications.** The `np.arctan2` calls of each, timed inside one run of the large size with and without hotkernels:

| Application | Calls | Elements | NumPy | hotkernels | The run |
|---|---|---|---|---|---|
| `skimage_pipeline` | 4 | 4,194,304 | 106 to 110 ms | 27 ms, with the one-vector loop | 1,250 to 1,540 ms without, 1,050 to 1,060 ms with; the arctan2 saving is about 80 ms of it |
| `particle_filter` | 100 | 10,000,000 | 70.0 to 72.6 ms | 59.1 to 63.1 ms; 69.2 to 70.8 ms with the one-vector loop | 946 to 988 ms without, 791 to 803 ms with, the same as before: the 10 ms are within the run's spread |

`skimage.feature.hog` takes the angle of every pixel's gradient, whose directions are as varied as the image. The particle filter's particles all lie near one target, in nearly one direction from the sensor, so the library predicts every branch and costs 7 ns an element there, a little more than the kernel's 5.3 ns and the gather of the column, about 6 in all. The issue's share holds, 70 ms of a 950 ms run is 7.4%, but its estimate assumed the 25 ns measured on random data.

**Two vectors per iteration** ([issue 438](https://github.com/sofeikov/hotkernels/issues/438)) took the kernel from 6.2 to 6.5 ns an element to 5.2 to 5.4: `judge compare` against the one-vector loop gives 1.19x [1.191 – 1.195], 1.15x at 16 elements and 1.19x to 1.20x from 64 up on both kinds of data. Most of it is the interleaving itself (1.12x); the rotations' test on the bits added 1.04x, the shorter front 1.016x, and two smaller changes less than 1% each (`kernels/atan2_f64/arm64/attempts.md`). The loop is now near the vector units' throughput: 232 vector instructions for four elements take 58 cycles at four a cycle, against about 68 measured. Starting the second vector a few instructions behind the first was slower. What is left on predictable data is small: at 7 ns for the library and 6 for the kernel with its gather, `particle_filter` gains 10 ms of its 950.
