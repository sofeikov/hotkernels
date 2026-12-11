# Selection from Python: the pass over the mask

[Issue 20](https://github.com/sofeikov/hotkernels/issues/20) asks that `x[mask]` and `np.nonzero(mask)` from Python come within about 10% of the judge's figures at 1,048,576 elements. It named three costs the judge does not time: a pass over the mask before the kernel, a scratch buffer of `n` elements, and a copy of the selected elements out of it. It offered three options: kernels that normalise the mask, a strict-tail kernel that runs into a result of exact size, and a scratch buffer reused per thread.

Two pull requests have answered most of it. [Pull request 386](https://github.com/sofeikov/hotkernels/pull/386) took out the buffer and the copy: the mask is counted, the result allocated at its final size, and the kernel run into it in pieces that fit the room left ([delivery-design.md](delivery-design.md#selection-into-the-result)). [Pull request 444](https://github.com/sofeikov/hotkernels/pull/444) made the count NEON on ARM64 and gave `np.nonzero` a kernel that writes the array's indices, so that it needs no second pass over them ([nonzero-from-design.md](nonzero-from-design.md)).

This document measures what is left, weighs the issue's three options against it and decides. Everything was measured on the Apple M1 Pro, except the section [x86-64](#x86-64), measured on the Intel Core i5-14600KF.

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

[Issue 483](https://github.com/sofeikov/hotkernels/issues/483) measured the same on the Intel Core i5-14600KF. It first gave `nonzero_from_bool` an x86-64 kernel, so that `np.nonzero` there lost its second pass over the indices as it had on ARM64 ([nonzero-from-design.md](nonzero-from-design.md#on-x86-64)). The figures below are with that kernel.

### Where it stands

`uv run delivery time --only compress` and `--only nonzero`, pinned to one performance core, then `uv run judge run` of each kernel, in the same six minutes at a load average of 2.5 to 3.0 with the desktop running, 1,048,576 elements. The share is by time, as above.

| Statement | From Python | Kernel alone (judge) | Share by time |
|---|---|---|---|
| `x[mask]`, float32, half selected | 122 µs | 111.2 µs | 91% |
| `x[mask]`, int32 (the float32 kernel), half selected | 120 µs | 111.2 µs | 93% |
| `x[mask]`, int32, few selected | 80.9 µs | 70.7 µs | 87% |
| `x[mask]`, float64, half selected | 215 µs | 200.2 µs | 93% |
| `x[mask]`, int64 (the float64 kernel), half selected | 213 µs | 200.2 µs | 94% |
| `x[mask]`, float64, few selected | 112 µs | 94.2 to 147 µs | 84% to 130% |
| `np.compress(mask, x)`, float64, half selected | 211 µs | 200.2 µs | 95% |
| `np.extract(mask, x)`, float64, half selected | 210 µs | 200.2 µs | 95% |
| `x[mask]`, float64, two-dimensional, half selected | 213 µs | 200.2 µs | 94% |
| `x[mask]`, uint8, half selected | 55.5 µs | 45.0 µs | 81% |
| `x[mask]`, bool (the uint8 kernel), half selected | 54.0 µs | 45.0 µs | 83% |
| `x[mask]`, uint8, few selected | 52.8 µs | 42.6 µs | 81% |
| `x[mask]`, int16, half selected | 72.6 µs | 73.9 µs | 102% |
| `x[mask]`, int16, few selected | 61.4 µs | 55.2 µs | 90% |
| `np.nonzero(mask)`, half selected | 155 µs | 143.3 µs | 92% |
| `np.where(mask)`, half selected | 155 µs | 143.3 µs | 92% |
| `np.nonzero(mask)`, few selected | 48.0 µs | 37.0 µs | 77% |

The judge's figure for `compress_f64` with few selected moved between runs taken minutes apart, 147.1, 94.2 and 146.0 µs, where every other kernel's held within a few percent; the C below gives that kernel 94.0 µs alone and 105.7 µs on the binding's path, 89%. Two earlier runs of the float32 kernel under the same load, while the binding was being rebuilt beside them, gave 134.4 µs and 100.6 µs where these give 111.2 µs and 70.7 µs, so a single judge run here is good to a few percent at best.

Three statements are short of 90% by more than the noise: `np.nonzero` with few selected at 77%, and the uint8 kernel at either density, 81% to 83%. The uint8 kernel is the fastest of all, 45 µs whatever the share, so the pass is a fifth of its time even with half selected.

### Where the rest goes

The paths rebuilt in C around the x86-64 kernels as the judge assembles them, on one random mask of a million bytes, best of 400 runs, every column of a row interleaved, pinned to one performance core at a load average of about 2.5. "Today's path" is the binding's: the pass that checks and counts the mask, an allocation of the result's size, the pieces, and a free. "Buffer and copy" is the third option without any pass: the kernel run whole into a buffer of `n` elements that is reused, the result allocated at the count it returned, and the selected elements copied into it.

| µs | Kernel alone | Today's path | The same without the pass | Buffer and copy, no pass |
|---|---|---|---|---|
| `compress_f32`, 5% | 65.6 | 77.4 | 65.0 | 69.5 |
| `compress_f64`, 5% | 94.0 | 105.7 | 92.5 | 101.4 |
| `compress_i16`, 5% | 46.6 | 59.5 | 47.6 | 48.5 |
| `compress_u8`, 5% | 39.9 | 52.7 | 41.5 | 40.8 |
| `nonzero_from_bool`, 5% | 35.8 | 48.1 | 37.4 | 42.5 |
| `compress_f32`, half | 106.9 | 116.0 | 104.0 | 161.9 |
| `compress_f64`, half | 213.0 | 223.0 | 198.5 | 339.1 |
| `compress_i16`, half | 58.7 | 68.1 | 56.2 | 82.8 |
| `compress_u8`, half | 40.6 | 52.9 | 41.0 | 51.0 |
| `nonzero_from_bool`, half | 136.6 | 148.2 | 136.5 | 262.1 |

As on ARM64, the pass is the whole difference: 10 to 13 µs in every row, and without it the pieces run at the kernel's own time. **The pass is the read of the mask here too.** The binding's check and count, which is C on 64-bit words compiled for AVX2, takes 10.6 µs a million bytes; the same check and count written with `vpsadbw` and `vpor`, 10.6 µs; a count of the non-zero bytes with no check at all, `vpcmpeqb`, `vpmovmskb` and `popcnt`, 10.2 µs. On 64 KB, which stays in the second-level cache, the three take 10.5, 10.2 and 10.1 µs a million bytes. No form of the pass is cheaper.

### What would close it

The x86-64 mask kernels already take any non-zero byte as True ([kernel-findings.md](kernel-findings.md#mask-selection-compress-and-nonzero), its x86-64 part), so the third option needs no kernel change there. With few selected it comes to 94% of the kernel for `compress_f32`, 93% for `compress_f64`, 96% for `compress_i16`, 98% for `compress_u8` and 84% for `nonzero_from_bool`, before the microsecond Python adds. With half selected the copy costs more than the pass, by up to 116 µs, so the binding would need what the ARM64 section describes: a buffer of bounded size, the kernel in pieces that fit the room left in it, and when it fills, the rest of the mask counted and today's path taken for the rest.

It also needs a decision that is not this document's. Without the pass the binding no longer reads the mask for bytes above 1, which it does today on both architectures; the x86-64 kernels give NumPy's answer for such a mask, but the screen would then apply on one architecture and not the other, which is point 4 of [issue 273](https://github.com/sofeikov/hotkernels/issues/273), for a person to decide.

### Decision on x86-64

**Nothing in the binding changes for few selected.** With half selected every statement is within about 10% of the kernel but the uint8 kernel's two (81% and 83%); with few selected `x[mask]` on int32 is at 87% and on int16 at 90%, and `np.nonzero` (77%) and `x[mask]` on uint8 (81%) are not. The one path past the pass waits on issue 273, point 4, and even then `np.nonzero` with few selected would reach about 84% of the kernel in C, short of the target: what is left there is the copy of the indices out of the buffer, 8 bytes for every True byte, against a kernel that writes them in 36 µs. Issue 483 records these figures.

## What changed in the building

Once [issue 273](https://github.com/sofeikov/hotkernels/issues/273) made every mask kernel safe against dirty bytes without a binding pre-scan (`compress_u8`, `compress_i16` and the x86-64 kernels accept any non-zero byte; ARM64 `compress_f32`, `compress_f64` and `nonzero_from_bool` decline with `HK_KERNEL_DECLINED`), the bounded-buffer sparse path described above was built for both `hk_try_compress` (`hook_index.c`) and `nonzero_indices` (`hook_method.c`) ([issue 482](https://github.com/sofeikov/hotkernels/issues/482)):

1. **Piece 0 probes density on the stack.** The first piece of up to 2,048 elements runs into a 16 KB stack buffer (`COMPRESS_BLOCK` / `NONZERO_BLOCK`). Arrays of up to 2,048 elements finish in that single call without touching the per-thread buffer or counting the mask.
2. **Sparse prefixes skip `hk_mask_count_nonzero`.** When piece 0 selects at most 12.5% of its elements (`COMPRESS_SPARSE_LIMIT` = 256, or any density for 1-byte elements where copying beats counting), the kernel continues in pieces straight into a reusable 1 MB per-thread scratch buffer (`hk_select_buffer`, freed on thread exit via `pthread_key_create`). If the whole array fits, the result is allocated at the exact count and copied out — `hk_mask_count_nonzero` is never called.
3. **Dense prefixes and buffer overflows switch cleanly.** If piece 0 selects more than 12.5%, or if the 1 MB buffer fills mid-mask, only the remaining tail `[done, n)` is counted with `hk_mask_count_nonzero`, the final array is allocated at `placed + rest_count`, the prefix is copied to its front, and `compress_into` / `nonzero_into` finishes the tail directly into the result.

Measured on the Apple M1 Pro with `uv run delivery time --only compress` / `--only nonzero` and `uv run judge run` in the same minutes (load average ~32, 1,048,576 elements):

| Statement | From Python | Kernel alone (judge) | Share by time | Before ([Where it stands](#where-it-stands)) |
|---|---|---|---|---|
| `x[mask]`, int32 (`compress_f32`), few selected | 63.4 µs | 59.9 µs | **94.5%** | 85% (74.1 µs) |
| `np.nonzero(mask)`, few selected (`nonzero_from_bool`) | 54.7 µs | 48.6 µs | **88.8%** | 79% (60.3 µs) |
| `x[mask]`, float32, half selected | 136 µs | 127.0 µs | **93.4%** | 91% (138 µs) |
| `x[mask]`, int32, half selected | 137 µs | 127.0 µs | **92.7%** | 88% (143 µs) |
| `np.nonzero(mask)`, half selected | 153 µs | 141.4 µs | **92.4%** | 95% (153 µs) |

Measured on the Intel Core i5-14600KF pinned to P-core 0 (`taskset -c 0`, load average 1.3–1.4, 1,048,576 elements, [issue 483](https://github.com/sofeikov/hotkernels/issues/483)):

| Statement | From Python | Kernel alone (judge) | Share by time | Before ([x86-64](#x86-64)) |
|---|---|---|---|---|
| `x[mask]`, uint8, few selected | 44.0 µs (20.1x) | 43.1 µs | **98.0%** | 81% (52.8 µs) |
| `x[mask]`, int32 (`compress_f32`), few selected | 78.4 µs (11.0x) | 74.2 µs | **94.6%** | 87% (80.9 µs) |
| `x[mask]`, int16, few selected | 55.3 µs (15.7x) | 52.0 µs | **94.0%** | 90% (61.4 µs) |
| `x[mask]`, float64, few selected | 121 µs (7.16x) | 111.4 µs | **92.1%** | 89% (112 µs) |
| `np.nonzero(mask)`, few selected | 44.4 µs (16.3x) | 36.3 µs | **81.8%** | 77% (48.0 µs) |
| `x[mask]`, uint8, half selected | 54.5 µs (68.3x) | 45.6 µs | **83.7%** | 81% (55.5 µs) |
| `x[mask]`, float32, half selected | 122 µs (29.5x) | 110.8 µs | **90.8%** | 91% (122 µs) |
| `x[mask]`, float64, half selected | 215 µs (16.5x) | 211.0 µs | **98.1%** | 93% (215 µs) |
| `np.nonzero(mask)`, half selected | 154 µs (2.83x) | 141.2 µs | **91.7%** | 92% (155 µs) |

Every sparse `x[mask]` statement on both architectures is now at 92%–98% of the kernel's judge speed, and sparse `np.nonzero(mask)` reaches 88.8% on ARM64 and 81.8% on x86-64 (the ~84% C ceiling predicted above, where the remaining difference is copying 420 KB of int64 indices out of the buffer), with zero regression on half-selected calls. Both [issue 482](https://github.com/sofeikov/hotkernels/issues/482) and [issue 483](https://github.com/sofeikov/hotkernels/issues/483) are closed.
