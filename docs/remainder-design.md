# `x % c` on float64: NumPy's bits without fmod

This answers [issue 222](https://github.com/sofeikov/hotkernels/issues/222). Python's modulo by a number, `x % 180.0`, `x % 1.0`, `(e + np.pi) % (2 * np.pi) - np.pi`, is how programs wrap angles and take the fractional part of coordinates: 15% of `perlin_noise` and 2% of `pvlib_solar` in the lazy layer's study of other projects' code. NumPy computes it one element at a time through the C library's `fmod`. On ARM64 and x86-64 the binding now replaces the inner loop of `remainder` on float64 with one that gives the same bits and raises the same floating-point flags, with two elements per instruction on ARM64 and four on x86-64.

## What NumPy computes

The float64 loop of the `remainder` ufunc is `DOUBLE_remainder` in `numpy/_core/src/umath/loops.c.src`, a scalar loop with no SIMD dispatch, which calls `npy_remainder` from `numpy/_core/src/npymath/npy_math_internal.h.src` for each element. Both are the same from NumPy 2.3, the oldest the package supports, to 2.5.5:

```c
npy_remainder(a, b):
    if (!b || (IS_ARM64_CLANG && sizeof(double) == sizeof(long double) && (isnan(a) || isnan(b))))
        return fmod(a, b);
    npy_divmod(a, b, &mod);
    return mod;

npy_divmod(a, b, *modulus):
    mod = fmod(a, b);
    div = (a - mod) / b;
    if (mod) { if (isless(b, 0) != isless(mod, 0)) { mod += b; div -= 1; } }
    else mod = copysign(0, b);
    if (div) { floordiv = floor(div); if (isgreater(div - floordiv, 0.5)) floordiv += 1; }
    else floordiv = copysign(0, a / b);
    *modulus = mod;
    return floordiv;
```

On macOS ARM64, built with clang, a long double is a double, so a NaN operand returns `fmod` at once. The quotient `floordiv` is thrown away by `npy_remainder`, but NumPy's build computes it, and the flags it raises reach the user as warnings: `1e300 % 1e-300` warns of an overflow and an invalid value, and `1e-310 % 1e10` of an underflow under `np.errstate(under="warn")`. A zero divisor gives NaN with no flag, `inf % 3.0` gives NaN with no flag, and a signalling NaN raises invalid: these come from the C library's `fmod`.

## The loop

For each element the loop takes, with `c` the divisor:

1. `q = x / c`, rounded once. When `|c|` is a power of two whose reciprocal is a normal double, `q = x * (1 / c)` instead: the same real number rounded the same way, so the same bits, and a multiplication is cheaper than a division.
2. `t = trunc(q)`.
3. `r = x - t * c` in one fused multiply-add.
4. The result is `r` when `r` and `c` have the same sign or `r` is zero, and `r + c` otherwise, the addition rounded once.

A negative `c` is served as `-((-x) % |c|)`: `fmod(-x, |c|) = -fmod(x, c)`, NumPy's sign fix makes the same test on both, `copysign(0, c)` is `-copysign(0, |c|)`, and rounding to nearest is symmetric. So below `c > 0`.

The loop works on blocks of eight elements. A block with an element it does not take (below) goes whole through `hk_remainder_numpy`, a copy of NumPy's `npy_remainder` and `npy_divmod` above that calls the same `fmod`, and so gives NumPy's bits and flags. Elements after the last whole block are taken one at a time, by the same instructions or by that copy.

## Why it is exact

An element is taken when `x` is zero or `|c| * 2^-1022 <= |x| < |c| * 2^52` (for `|c| < 1` the lower bound is raised to `2^-1022`, which only sends more elements to NumPy's code). The bounds are worked out once per call, exactly: `|c| * 2^52` is at most the largest double while `|c| < 2^972`, and from `2^972` up the limit is infinity, since then every finite `x` has `|x / c| < 2^1024 / 2^972 = 2^52`. The test is on the bits of `|x|`, with integer instructions, so a NaN, which fails it, raises no flag.

Let `Q = x / c` be the true quotient, `n = trunc(Q)`, and `f = x - n c = fmod(x, c)`. `f` is a double: `fmod` is always exact.

**The rounded quotient is `n` or one more in magnitude.** For a taken element `|Q| < 2^52`. Every integer up to `2^52` is a double, and rounding is monotone, so for `Q >= 0`, `n <= Q` gives `n <= fl(Q)`, and `fl(Q) <= 2^52`. The error of `fl(Q)` is at most half a unit in the last place, at most `1/4` below `2^52`, so `trunc(fl(Q))` is `n` or `n + 1`; `n + 1` only when `Q` is within a rounding of the next integer, and then `Q` is not an integer, so `f > 0`. For `Q < 0` the same holds with signs reversed.

**The fused multiply-add is exact.** `t * c` is not rounded inside the instruction, so `r` is `x - t c` rounded once, and it is a double in both cases:

- `t = n`: `r = f`.
- `t = n + 1` (for `x > 0`): `r = f - c`, with `0 < f < c`. If `|x| >= |c|`, `x` is a multiple of the unit in the last place of `c`, `2^e`, so `x - (n + 1) c` is too, and `|r| < c = C 2^e` with `C < 2^53`: it has at most 53 significant bits. If `|x| < |c|`, `n = 0` and `fl(x / c) >= 1` needs `x / c >= 1 - 2^-54`, so `c / 2 <= x <= 2c` and Sterbenz's lemma makes `x - c` exact.

**The sign fix is NumPy's.** For `c > 0`:

| Case | `r` | Loop's result | NumPy's result |
|---|---|---|---|
| `x >= 0`, `t = n` | `f >= 0` | `f` | `f`, or `copysign(0, c) = +0` when `f = 0` |
| `x > 0`, `t = n + 1` | `f - c < 0` | `fl(f - c + c) = f`, exact since `f` is a double | `f`, which is not 0 |
| `x < 0`, `t = n` | `f <= 0` | `fl(f + c)`, or `+0` | `fl(f + c)`, the same operands; `+0` when `f = 0` |
| `x < 0`, `t = n - 1` | `f + c > 0`, exactly | `r` | `fl(f + c) = r`, since `f + c` is the double `r` |

A zero `r` is always `+0`: a fused multiply-add whose exact result is zero gives `+0` under rounding to nearest unless both addends are `-0`, and `-t c` is `+0` when `x = -0` (`q = -0`, `t = -0`, `-t c = +0`). So the sign bit of `r` says whether `r < 0`, and the loop adds `c` where it is set and `+0` elsewhere. Adding zero rather than choosing between `r` and `r + c` matters: `r + c` for a positive `r` overflows when `c` is near the largest double, a flag NumPy never raises.

**The flags are NumPy's.** For a taken element neither computation raises one the user can see. In NumPy's: `fmod` is exact; `(a - mod) / b` is zero or at least about 1 in magnitude, and below `2^52 + 1`; the sign fix is an addition of numbers of opposite signs, smaller in magnitude than `c` and exact when its result is subnormal; `floor` and the comparison with 0.5 work on finite numbers; and `a / b`, computed only when the quotient is zero, is at least `2^-1022` in magnitude above the lower bound and zero for `x = 0`. In the loop's: `q` is between `2^-1022` and `2^52` or zero, `trunc` raises nothing, the fused multiply-add is exact, and the last addition adds zero or is the exact or NumPy's own sum. The inexact flag, which NumPy does not report, is not compared.

Every element outside the bounds, an infinity, a NaN, a quotient of `2^52` or more, one that may underflow, goes through the copy of NumPy's code, which raises what NumPy's raises because it makes the same operations. The copy is compiled with `#pragma STDC FENV_ACCESS ON`, and so is the function that works out the bounds: without it clang computed `1 / |c|` before the test that guards it, which overflows for a subnormal `c`, and might drop the discarded quotient. The loop itself is compiled without it, for speed, so each lane the loop does not take is replaced by zero before the arithmetic: whatever the compiler computes early, it computes on numbers that raise nothing.

## `x % 1.0` and `x - np.floor(x)`

The issue's comment found `x - np.floor(x)` equal to `x % 1.0` on data. It is: for `c = 1`, `q = x` and `t = trunc(x)`, so `r = x - trunc(x)` exactly, and for `x < 0` the result is `fl(r + 1)`, which is `x - floor(x)` rounded once. On 1,310,822 values, normal and of every magnitude, with the edge values, the two agree bit for bit. The loop needs no special case for it: 1 is a power of two, so the quotient is a multiplication by 1.

## What is served

The hook is the inner loop of `remainder` for float64 (`loop.remainder.f64`), so every spelling that reaches the ufunc is served: `x % c`, `x %= c`, `np.remainder(x, c)`, `np.mod(x, c)`, with `out=` the dividend or an array that shares no memory with it, and the ufunc lane's calls on small arrays. It takes a call when:

- the dividend and the output step by one element, which a contiguous array of any number of dimensions gives;
- the divisor steps by zero: a Python float or int, an `np.float64`, a NumPy number NumPy casts to float64, or a column broadcast along each row, which NumPy hands the loop one row at a time;
- the divisor is finite and not zero, tested on its bits;
- the output is the dividend or shares no byte with it, and shares no byte with the divisor.

Everything else is NumPy's: an array of divisors, strided or reversed operands, a zero, infinite or NaN divisor (NumPy's code for those is `fmod` alone), other element types, and `np.fmod`, `divmod` and `//`, which are other ufuncs. As with the in-place loops, calls left to NumPy are not counted, since every float64 remainder reaches the hook.

## x86-64

Built there too, as an AVX2 and FMA version of the same loop: the same steps on four elements per instruction, in blocks of sixteen, and the same proof. A negation is a flip of the sign bit; the rounding to an integer is `vroundpd` toward zero with the precision exception suppressed; `x - t * |c|` is one `vfnmadd`; and `vblendvpd`, which reads only the sign bit of `r`, chooses between `|c|` and `+0` to add. AVX2 has no unsigned 64-bit compare, so the test on the bits of `|x|` flips the sign bit of both sides of a signed one. Like the binding's other AVX2 code these functions are compiled for the x86-64-v3 level that `install()` requires, and the rest of the binding for any x86-64.

**NumPy's code is not the same there.** NumPy's x86-64 loop is the same scalar C, built with GCC for the Linux wheels, where `IS_ARM64_CLANG` is 0, so a NaN goes through `npy_divmod`, and GCC drops the quotient that `npy_remainder` throws away. On NumPy 2.3.0 and 2.5.5, Intel Core i5-14600KF, `1e300 % 1e-300` raises no flag, where the quotient overflows, nor does `1e-310 % 1e10` under `np.errstate(under="warn")`, where it underflows; `inf % 3.0` and `5.0 % 0.0` raise invalid, from the C library's `fmod`; a NaN dividend gives its own bits back for either sign of the divisor. What is left of `npy_remainder` is `fmod` and the sign fix, and that is what the copy of NumPy's code for x86-64, `hk_remainder_numpy` in `remainder_f64.h`, computes. The fast path is unchanged by this: for a taken element neither NumPy's code nor the loop raises a flag NumPy reports (above), with or without the quotient.

**The pragma.** GCC, which builds the binding on Linux unless `CC` names clang, does not implement `#pragma STDC FENV_ACCESS` and warns of it, so the pragma is given to clang only. GCC's default `-ftrapping-math` already keeps it from computing a floating-point operation before the test that guards it, and on x86-64 there is no discarded quotient to keep. `delivery check` passes on this machine with the binding built by GCC and by clang.

## Checked

- Before the loop was wired in, compiled alone (`remainder_f64.h` holds no Python) and compared with `np.remainder` on 25 million elements: every pair of 51 edge values (zeros, infinities, NaNs of several payloads, subnormal, tiny, huge and largest numbers, multiples of common divisors, numbers around `2^51` to `2^53`) and their negations with 39 divisors, alone and inside a block; random dividends of every exponent and of exponents near the divisor's, by those divisors and 3,420 random ones; the multiples of each divisor by integers up to `2^53` and the doubles either side; large arrays in place and not. Results bit for bit, and the four reported flags per call of 64 elements or fewer. The one difference found, the overflow of `r + c` for `c` near the largest double, is what the add of zero above fixes.
- `uv run delivery check` has 10,905 cases for it: every value class at every size of the sweep by six divisors; the edge values, NaNs of unusual payloads, dividends of every magnitude, quotients across both bounds and neighbours of multiples by 21 divisors, each under `np.errstate` set to raise, warn and ignore; zero, infinite and NaN divisors, which stay with NumPy; the timed sizes; and fifteen spellings on every layout of four element types.

## Speed

Measured from Python on the Apple M1 Pro, NumPy 2.5.5, best of repeated calls, plain against installed. The machine was busy (load averages are given with the figures).

| Statement | Elements | NumPy | Installed | Faster |
|---|---|---|---|---|
| `x % 180.0` | 100,000 | 2,042.7 µs | 74.6 µs | 27.4x |
| `x % 1.0` | 100,000 | 3,321.4 µs | 69.0 µs | 48.1x |
| `(e + np.pi) % (2 * np.pi) - np.pi` | 100,000 | 3,042.1 µs | 105.6 µs | 28.8x |
| `x % 180.0` | 1,048,576 | 21,682.0 µs | 779.2 µs | 27.8x |
| `x % 1.0` | 1,048,576 | 35,585.4 µs | 724.9 µs | 49.1x |
| `(e + np.pi) % (2 * np.pi) - np.pi` | 1,048,576 | 32,772.5 µs | 1,157.4 µs | 28.3x |

`x` and `e` are normal with a standard deviation of 1,000; load averages 18.6 before and 18.1 after. NumPy's time per element depends on the quotient, since the C library's `fmod` on Apple Silicon takes longer the more bits the quotient has: 20 to 34 ns here, 17 ns for `x % 1.0` on values between -4 and 4, where the loop took 704 µs for 1,048,576 elements against NumPy's 18,127 µs (25.7x, load 19.2). The loop's own time does not depend on it: about 0.7 ns per element with a division and a little less with the multiplication by 1, its third term in `(e + np.pi) % (2 * np.pi) - np.pi` being NumPy's own add and subtract. Issue 222's 3.7 ns per element for NumPy was measured on an Intel Core i5-14600KF, whose C library's `fmod` is faster.

On x86-64, measured from Python on the Intel Core i5-14600KF, NumPy 2.5.5, best of seven runs of ten calls, plain against installed, the binding built by GCC, load average 3 to 6 from other work on the machine:

| Statement | Elements | NumPy | Installed | Faster |
|---|---|---|---|---|
| `x % 180.0` | 100,000 | 1,100.3 µs | 39.3 µs | 28.0x |
| `x % 1.0` | 100,000 | 1,106.0 µs | 26.7 µs | 41.5x |
| `(e + np.pi) % (2 * np.pi) - np.pi` | 100,000 | 1,143.5 µs | 73.1 µs | 15.6x |
| `x % 180.0` | 1,048,576 | 11,747.7 µs | 414.0 µs | 28.4x |
| `x % 1.0` | 1,048,576 | 11,657.2 µs | 289.4 µs | 40.3x |
| `(e + np.pi) % (2 * np.pi) - np.pi` | 1,048,576 | 13,046.0 µs | 1,054.6 µs | 12.4x |

NumPy takes about 11 ns per element there whatever the divisor. The loop takes about 0.4 ns with a division, held by `vdivpd`, and less with the multiplication by 1; the angle wrap gains less because its add and subtract are NumPy's own. `uv run delivery time --only remainder` gives 3.4x at 16 elements, 14.9x and 20.8x at 4,096, and 27.7x and 19.2x at 1,048,576 for `x % 180.0` and `x % 1.0`. Built by clang the loop was a little slower, 25.2x and 27.2x at 100,000.
