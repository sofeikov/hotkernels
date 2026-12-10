# Selection from Python: the pass over the mask

[Issue 20](https://github.com/sofeikov/hotkernels/issues/20) asks that `x[mask]` and `np.nonzero(mask)` from Python come within about 10% of the judge's figures at 1,048,576 elements. It named three costs the judge does not time: a pass over the mask before the kernel, a scratch buffer of `n` elements, and a copy of the selected elements out of it. It offered three options: kernels that normalise the mask, a strict-tail kernel that runs into a result of exact size, and a scratch buffer reused per thread.

Two pull requests have answered most of it. [Pull request 386](https://github.com/sofeikov/hotkernels/pull/386) took out the buffer and the copy: the mask is counted, the result allocated at its final size, and the kernel run into it in pieces that fit the room left ([delivery-design.md](delivery-design.md#selection-into-the-result)). [Pull request 444](https://github.com/sofeikov/hotkernels/pull/444) made the count NEON on ARM64 and gave `np.nonzero` a kernel that writes the array's indices, so that it needs no second pass over them ([nonzero-from-design.md](nonzero-from-design.md)).

This document measures what is left, weighs the issue's three options against it and decides. Everything was measured on the Apple M1 Pro. Nothing was run on x86-64.

## Where it stands

`uv run delivery time --only compress` and `--only nonzero`, then `uv run judge run` of each kernel, in the same four minutes at a load average of 7.1 to 7.8, on `main` at `b966f4a`, 1,048,576 elements:

| Statement | From Python | Kernel alone (judge) | Share by time | Share by speedup |
|---|---|---|---|---|
| `x[mask]`, float32, half selected | 138 µs | 125.7 µs | 91% | 93% (38.6x / 41.4x) |
| `x[mask]`, int32 (the float32 kernel), half selected | 143 µs | 125.7 µs | 88% | 90% (37.1x / 41.4x) |
| `x[mask]`, int32, few selected | 74.1 µs | 62.9 µs | 85% | 84% (14.3x / 17.1x) |
| `x[mask]`, float64, half selected | 228 µs | 263.8 µs | 116% | 118% (22.8x / 19.3x) |
| `x[mask]`, float64, few selected | 95 µs | 103.4 µs | 109% | 105% (9.95x / 9.47x) |
| `x[mask]`, uint8, half selected | 354 µs | 351.9 µs | 99% | 96% (13.3x / 13.8x) |
| `x[mask]`, uint8, few selected | 361 µs | 351.0 µs | 97% | 96% (2.60x / 2.71x) |
| `x[mask]`, int16, half selected | 351 µs | 353.2 µs | 101% | 96% (14.1x / 14.7x) |
| `x[mask]`, int16, few selected | 356 µs | 351.6 µs | 99% | 100% (2.76x / 2.77x) |
| `np.nonzero(mask)`, half selected | 153 µs | 145.4 µs | 95% | 81% (4.86x / 5.99x) |
| `np.where(mask)`, half selected | 155 µs | 145.4 µs | 94% | 79% (4.75x / 5.99x) |
| `np.nonzero(mask)`, few selected | 60.3 µs | 47.4 µs | 79% | 74% (15.1x / 20.3x) |

The kernels of `x[mask]` on uint8 and int16 are their naive C on ARM64, 350 µs at either density, and the pass is lost in them. Two statements are short of 90%, both with 5% selected: `x[mask]` on 32-bit elements at 85%, and `np.nonzero` at 79%.

**The share is taken by time.** The issue states its target as the ratio of two speedups over NumPy. The two tools time NumPy differently: the judge runs NumPy's `nonzero` on its pool of fresh inputs, and `delivery time` on the one mask it times hotkernels on, which is in the cache. NumPy took 871 µs in the judge and 743 µs from Python with half True, so the ratio of speedups puts `np.nonzero` at 81% where the two kernels' paths differ by 5%. Comparing the time from Python with the kernel's time leaves NumPy out of it. Both columns are given above; the rest of this document uses time.

## Where the rest goes

Each path was rebuilt in C around the real ARM64 kernels (`compress_f32`, `compress_f64` and `nonzero_from_bool` as assembled, `compress_u8` and `compress_i16` as their naive C at `-O3`), on a random mask of a million bytes, best of 300 runs, every column of a row interleaved in the same runs, at a load average of 7.0 to 7.2. "Today's path" is the binding's: the NEON pass that checks and counts the mask, an allocation of the result's size, the pieces, and a free.

| µs, 5% selected | Kernel alone | Today's path | The same without the pass |
|---|---|---|---|
| `compress_f32` | 57.9 | 69.4 | 57.0 |
| `compress_f64` | 85.0 | 98.9 | 85.6 |
| `compress_u8` | 335.1 | 348.8 | 336.9 |
| `compress_i16` | 334.2 | 347.5 | 335.3 |
| `nonzero_from_bool` | 45.5 | 59.4 | 46.7 |

| µs, half selected | Kernel alone | Today's path | The same without the pass |
|---|---|---|---|
| `compress_f32` | 125.2 | 137.3 | 124.2 |
| `compress_f64` | 199.2 | 221.5 | 207.8 |
| `nonzero_from_bool` | 138.2 | 152.9 | 141.5 |

The last column is given the count it would have had. Allocating the result, running the kernel into it in pieces and freeing it costs nothing next to the kernel; the pass is the difference, 12 to 14 µs in every row. From Python the statements add about a microsecond to the C path: 74.1 against 69.4 µs for the float32 kernel, few selected, and 60.3 against 59.4 for `nonzero`.

**The pass is the read of the mask, not the check.** The same pass in four forms, on a mask of a million bytes and on one of 64 KB that stays in the first-level cache, best of 400 and 6,400 runs:

| Pass, µs per million bytes | 1,048,576 bytes | 65,536 bytes |
|---|---|---|
| Check and count, four byte-lane sums (the binding's) | 12.1 | 10.0 |
| Check and count, eight byte-lane sums | 13.0 | 12.0 |
| Count only, eight byte-lane sums, no check | 12.1 | 9.3 |
| Count with `udot`, check by the sum of squares | 15.6 | 14.7 |

On the million bytes the sum without any check costs what the binding's pass costs, 12.1 µs: 87 GB a second, the rate at which one core reads the second-level cache. Only on 64 KB in the first-level cache does leaving out the check show, by 0.7 µs a million bytes. A cheaper pass is not to be had; only not reading the mask a second time is.

## The three options

**1. Kernels that normalise the mask** ([issue 8](https://github.com/sofeikov/hotkernels/issues/8), its second option). The check could go, but the count could not: it is what sizes the result. A count without the check is the third row of the table above, and costs the same. On its own this option saves nothing at a million elements. It matters only as what makes the third option possible.

It is also not a change to make without a person. On ARM64 `compress_f32`, `compress_f64`, `nonzero_bool` and `nonzero_from_bool` advance their write position by a mask byte's value, and every spec says a mask byte is 0 or 1. Taking any non-zero byte as True would remove that caveat from four kernels, which `AGENTS.md` leaves to a person, and [issue 273](https://github.com/sofeikov/hotkernels/issues/273) asks for that decision for every such screen. What it would cost the kernels is not measured: the sparse paths would take one more vector instruction per 16 mask bytes, but the dense paths pack eight mask bytes with a multiplication that is right only for 0 and 1, and would need several more. The x86-64 kernels already take any non-zero byte as True ([kernel-findings.md](kernel-findings.md#mask-selection-compress-and-nonzero), its x86-64 part).

**2. A strict-tail kernel per type: count, allocate exactly, never write past the count.** This is what the binding does, without a second kernel per type. A kernel given `b` elements stores inside room for `b`, so a piece no longer than the room left in the result is a strict tail by construction ([delivery-design.md](delivery-design.md#selection-into-the-result)); `nonzero_from_bool` exists so that the pieces of `np.nonzero` need no second pass over the indices. The table shows the result: without the count this path is the kernel's own time. What it cannot do without is the count.

**3. A scratch buffer reused per thread, and a copy out.** It needs no count. It does need the check, while the ARM64 kernels take only 0 and 1. Measured in C the same way, with the buffer reused and the result allocated at the count the kernel returned:

| µs | Kernel alone | Today's path | Buffer and copy, with the check | Buffer and copy, no pass |
|---|---|---|---|---|
| `compress_f32`, 5% | 57.9 | 69.4 | 81.8 | 61.3 |
| `compress_f64`, 5% | 85.0 | 98.9 | 112.8 | 93.6 |
| `nonzero_from_bool`, 5% | 45.5 | 59.4 | 72.8 | 51.8 |
| `compress_f32`, half | 125.2 | 137.3 | 175.0 | 155.6 |
| `nonzero_from_bool`, half | 138.2 | 152.9 | 216.9 | 198.0 |

The check here is a loop of its own, slower than the binding's pass (20.6 µs a million bytes, held by the dependence between its steps), so the fourth column overstates it by about 8 µs; corrected, it is still behind today's path in every row. Without any pass, the last column, few selected comes to 94% of the kernel for `compress_f32`, 91% for `compress_f64` and 88% for `nonzero_from_bool`, before the microsecond Python adds. With half selected the copy costs more than the pass ever did, so the path would need a switch: a buffer of bounded size, the kernel in pieces that fit the room left in it, and when it fills, the rest of the mask counted and today's path taken for it, with the buffer's elements copied to the front of the result.

## Decision

**Nothing in the binding or the kernels changes.** Today's path, one pass that checks and counts the mask and the kernel in pieces straight into the result, is the fastest of the three options with the kernels as they are. It costs the 12 µs of the pass and about a microsecond more, which is within about 10% of every kernel that takes 120 µs or longer: every statement with half selected, and the slow kernels at either density.

**Few selected stays where it is on ARM64**: 85% of the kernel's time for `x[mask]` on 32-bit elements and 79% for `np.nonzero`. The only path that closes it is the third option without any pass, and that path needs the first option, which is a person's to decide (issue 273). Even then its ceiling for `np.nonzero` with few selected is about 88% in C, short of the target, and it costs half selected a switch and a buffer per thread. This is [issue 482](https://github.com/sofeikov/hotkernels/issues/482), with these figures.

**Issue 20 is closed by this document.** The buffer and the copy it named are gone; with half selected every statement is within about 10% of the kernel; the last cost, the pass, is shown to be a read of the mask that no form of the pass makes cheaper, and the one way past it waits on a decision of its own.

## x86-64

Nothing here was measured on x86-64. Two things are open there ([issue 483](https://github.com/sofeikov/hotkernels/issues/483)): `nonzero_from_bool` has no x86-64 kernel, so the binding runs `nonzero_bool` there and offsets each piece's indices in a second pass; and the x86-64 mask kernels already take any non-zero byte as True, so the third option without a pass needs no kernel change there, only the binding's and the decision of issue 273 on screens per architecture.
