# Selection from Python: the rest of issue 20

[Issue 20](https://github.com/sofeikov/hotkernels/issues/20) asks that `x[mask]` and `np.nonzero(mask)` from Python come within about 10% of the judge's figures at 1,048,576 elements. [Pull request 386](https://github.com/sofeikov/hotkernels/pull/386) took most of the way: the mask is counted first and the kernel runs straight into a result of the final size, in pieces that fit the room left ([delivery-design.md](delivery-design.md#selection-into-the-result)). This document is about what that left: `np.nonzero`, and every selection with few elements selected. Everything here was measured on the Apple M1 Pro, except the section [On x86-64](#on-x86-64), which was measured on the Intel Core i5-14600KF.

## Where it stood

`uv run delivery time` against `uv run judge run` taken right after it, on `main` at a load average of 6.4 to 7.4:

| Statement | From Python | Kernel alone (judge) | Share |
|---|---|---|---|
| `x[mask]`, float32, half selected | 35.7x | 40.5x | 88% |
| `x[mask]`, int32 (the float32 kernel), few selected | 14.3x | 17.3x | 83% |
| `x[mask]`, float64, half selected | 21.9x | 22.7x | 96% |
| `x[mask]`, float64, few selected | 9.35x | 9.21x | 101% |
| `np.nonzero(mask)`, half selected | 3.77x | 5.18x | 73% |
| `np.nonzero(mask)`, few selected | 12.9x | 19.4x | 66% |

## Where the time goes

Each path was rebuilt in C around the real kernels and timed at a million elements, the best of 300 to 400 runs, with a mask of half or 5% True. The machine was busy (load average 15 to 77), so the figures are good to a few microseconds; every column of a row was taken in the same runs, interleaved.

| Path, µs | Kernel alone, into a buffer already in use | As the binding ran it | The C count replaced by NEON | Run whole into the result, NEON count |
|---|---|---|---|---|
| `compress_f32`, half | 131 | 149 | 145 | 145 |
| `compress_f32`, few | 61 | 77 | 74 | 75 |
| `compress_f64`, half | 212 to 233 | 234 to 243 | 226 to 232 | 227 to 231 |
| `compress_f64`, few | 91 | 106 to 109 | 103 to 104 | 105 |
| `nonzero_bool`, half | 143 | 200 | 199 | 158 |
| `nonzero_bool`, few | 48 | 70 | 67 to 68 | 60 |

Two costs are in the binding's path and not in the kernel's:

- **The count.** The result is allocated at its final size, so the mask is counted before the kernel runs; the same pass checks that every byte is 0 or 1, which the kernels need ([issue 8](https://github.com/sofeikov/hotkernels/issues/8)). In C on 64-bit words, which the compiler makes vectors of two words, it took 15.5 µs a million bytes, and 15 µs on 64 KB already in the first-level cache: it is bound by its instructions, not by memory. Written with NEON, four vectors a step and eight vector instructions per 64 bytes, it takes 12.6 µs on a million bytes and 11.3 µs from the first-level cache; with four vector units the floor for those eight instructions is about 10 µs.
- **For `nonzero` only, the offsets.** The kernel's indices count from the start of the bytes it is given. The binding gives it the first `count` bytes whole, whose indices are already the array's, and the rest in pieces whose indices it then adds the piece's start to. With half True that is a second pass of stores over a quarter of a million indices, 2 MB: 38 µs of the 192, measured by leaving the additions out. With few True the pieces are many and short, and the same measurement gives 6 µs.

Running the compress kernels whole instead of in pieces of 2,048 changed nothing. For `nonzero` the pieces cost nothing either once the offsets are gone: pieces as long as the room left, with no additions, took 153 µs half True and 60 µs few, against 154 and 63 run whole.

## What was considered

**A bound on how far past its count a kernel stores, and the kernel run whole into the result.** The ARM64 `nonzero_bool` stores at most 12 indices from its write position, which never passes its final count, and the x86-64 one at most 8; a spec could promise that, the judge could check it with its fill pattern from `count + 12` on, and the binding could allocate 12 more indices and run the kernel on the whole mask. It is fast (the last column above), and it is unsafe. The binding releases the interpreter lock around the kernel, as NumPy does, and another thread may set mask bytes between the count and the kernel: the kernel would then store past the result, into whatever the allocator put after it. The pieces exist to prevent that, since a piece of `b` mask bytes stores inside room for `b` indices whatever it holds. A copy of the mask taken while it is counted would make the run safe, at a second stream of stores over the mask in every call.

**One buffer per thread, reused, and a copy out** (the issue's third option). No count is needed to size the buffer, but the check still is, and the copy is back. With half selected the copy cost more than everything it saved: 163 µs against 145 for `compress_f32`, and 205 against 158 for `nonzero_bool`. With few selected and the check left out, which the kernels do not allow, it came closest of all: 66, 100 and 54 µs, 88% to 94% of the kernel alone.

**Allocating `n` elements and shrinking the result in place.** macOS does shrink a large block in place, in about 4 µs, by giving back the pages past the new end. But a block shrunk that way and then freed is not reused by the next allocation of the large size: an 8 MB allocation, written up to half and shrunk to 4 MB, took 375 to 500 µs a cycle, where the same cycle without the shrink took 140 to 160 µs. NumPy's own loop of allocations and frees would pay those page faults on every call.

**Kernels that take any non-zero byte as True** (issue 8, its second option). The check could then go, and with few selected the check is most of the gap. The count stays: it is what sizes the result. A path without it is the copy out of a buffer of the thread's, above, which loses with half selected, and which path a call should take is not known until the mask has been counted. It also changes five kernels on two architectures. Left as the way to close the few-selected rows ([What remains](#what-remains)).

**A kernel that is given the index of its first byte.** `nonzero_from_bool(mask, out, n, start)` writes `start` plus the index of each True byte. The binding gives it pieces as it gives the compress kernels pieces, each as long as the room left in the result, and the indices are the array's as they are written: no second pass, and no change to what a piece may store, so it stays safe against a writer. This is the one change that removes the offset pass, and it is the issue's second option in its narrowest form: one kernel, judged like the others.

## Decision

1. **The count is NEON on ARM64** (`hk_mask_count_clean` in `hook_index.c`). x86-64 keeps the C, compiled there for AVX2.
2. **A new kernel, `nonzero_from_bool`**, with a spec, a naive C reference and an ARM64 kernel. Its scalar `start` is checked at 0, 1, a mixed bit pattern, past 2^32, near the top of its domain (`start + n <= 2^63`) and at four drawn values a run; its time does not depend on `start`, so only the default is timed. The ARM64 kernel is `nonzero_bool`'s: that kernel keeps the index of the next mask byte in `x3`, sets it to 0 on entry and adds it to every index it writes, and `x3` is where the fourth argument arrives. Leaving out that one instruction, and starting the short-array path's index vector from `x3`, is the whole change.
3. **One-dimensional `np.nonzero`, `np.where(mask)` and `np.flatnonzero` run `nonzero_from_bool` on ARM64.** The first piece is `count` mask bytes long, each after it as long as the room the pieces before left; once less room is left than 2,048 indices, pieces of 2,048 go through a buffer on the stack and their indices are copied in. At a million elements with half True the room halves from piece to piece: ten calls, the last two through the stack. With 5% True it shrinks by a twentieth a piece: 84 calls, the last 20 through the stack.
4. **`report()` names the kernel that serves the call.** The `nonzero_from_bool` row counts the calls and `nonzero_bool` is shown as not installed, with the reason. On x86-64 this was the other way round until `nonzero_from_bool` had an x86-64 kernel ([On x86-64](#on-x86-64)). Either way 69 kernels are installed, and there are 72.

`nonzero_bool` stays. It serves no call, and the judge keeps it as the reference point it has been for the kernels after it.

## Results

`uv run delivery time` against `uv run judge run` taken right after it, at 1,048,576 elements. The machine never came below a load average of 8 in twenty minutes of waiting, and the run was made at about 57, so these figures are noisier than the ones before; the judge ran in the same minutes. For `np.nonzero` the judge column is `nonzero_bool`'s, whose kernel time and NumPy time were taken together: `nonzero_from_bool`'s own run, beside it, timed the same kernel at 143.6 µs and 46.7 µs against 144.9 µs and 47.8 µs, but timed NumPy at 850 µs where every other run that day gave 735 to 760 µs.

| Statement | Before: Python / judge | Now: Python / judge | Share before | Share now |
|---|---|---|---|---|
| `x[mask]`, float32, half selected | 35.7x / 40.5x | 37.6x / 41.2x | 88% | 91% |
| `x[mask]`, int32 (the float32 kernel), few selected | 14.3x / 17.3x | 14.6x / 17.0x | 83% | 86% |
| `x[mask]`, float64, half selected | 21.9x / 22.7x | 21.9x / 22.5x | 96% | 97% |
| `x[mask]`, float64, few selected | 9.35x / 9.21x | 9.85x / 9.77x | 101% | 101% |
| `np.nonzero(mask)`, half selected | 3.77x / 5.18x | 4.64x / 5.22x | 73% | 89% |
| `np.nonzero(mask)`, few selected | 12.9x / 19.4x | 14.8x / 19.5x | 66% | 76% |

In time: `np.nonzero` from Python went from 195 µs to 159 µs with half selected and from 70.5 µs to 60.7 µs with few, against a kernel of 144 µs and 47 µs; `x[mask]` on float32 with half selected from 150 µs to 141 µs, against 139 µs.

With half selected every row is now within about 10% of the kernel alone. With few selected two are not: there the count, 12 µs, is a fifth to a quarter of the kernel's time.

## What remains

- **Few selected.** What is left is the count, about 12 µs a million bytes against kernels of 48 to 91 µs. Measured since, the check costs nothing at a million bytes: the pass is the read of the mask, and a count without the check costs the same. Only a path with no pass at all closes it, which needs the check gone first (issue 8, second option): [selection-count-design.md](selection-count-design.md) and [issue 482](https://github.com/sofeikov/hotkernels/issues/482).

## On x86-64

[Issue 483](https://github.com/sofeikov/hotkernels/issues/483) asked for the same on the Intel Core i5-14600KF. Until then `nonzero_from_bool` was its C reference there, and the binding ran `nonzero_bool` with the second pass of offsets.

**The kernel** is that machine's `nonzero_bool` with its indices counted from `start`. The x86-64 `nonzero_bool` keeps the index of a block's first element in `r11`, which also addresses the block's mask bytes, so the mask pointer is moved back by `start` on entry and `r11` starts at `start`; the lanes of the index vector start at `start` too, and the one-element path adds it. No instruction is added to a loop ([kernels/nonzero_from_bool/x86_64/attempts.md](../kernels/nonzero_from_bool/x86_64/attempts.md)). `uv run judge check nonzero_from_bool`: pass, 17,533 cases. `uv run judge run nonzero_from_bool`: 2.81x over the naive C, 142.1 µs half selected and 37.0 µs few at a million, against 142.1 µs and 36.0 µs for `nonzero_bool` in the same minutes.

**The binding** drops its x86-64 path: `nonzero_into` in `hook_method.c` is the one above on both architectures, and `NONZERO_1D` in `hooks.py` is `nonzero_from_bool` on both.

**Results.** `uv run delivery time --only nonzero`, pinned to one performance core, before and after, against the judge's kernel time; the load average was 1.5 to 1.8 with the desktop running, so the figures are good to a few percent. The share is the kernel's time over the time from Python, as in [selection-count-design.md](selection-count-design.md).

| Statement, 1,048,576 elements | Before | After | Kernel alone (judge) | Share before | Share after |
|---|---|---|---|---|---|
| `np.nonzero(mask)`, half selected | 186 µs | 155 µs | 142.1 µs | 76% | 92% |
| `np.where(mask)`, half selected | 187 µs | 154 µs | 142.1 µs | 76% | 92% |
| `np.nonzero(mask)`, few selected | 57.4 µs | 48.9 µs | 37.0 µs | 64% | 76% |

The same paths rebuilt in C around the x86-64 kernels, on one random mask of a million bytes, best of 400 runs, each column interleaved: the old path, `nonzero_bool` and the offsets, took 168.5 µs with half True and 53.2 µs with 5%; the new one 148.2 µs and 48.1 µs, against the kernel alone at 136.6 µs and 35.8 µs. The offsets were 20 µs of the call with half True, an eighth of it, a smaller share than the M1 Pro's fifth. What is left is the pass over the mask, 10.4 µs a million bytes here, and with few selected that is still a fifth of the kernel's time: [selection-count-design.md](selection-count-design.md#x86-64).

## Checks

- `uv run judge check nonzero_from_bool --unlocked`: pass, 16,708 cases, the C reference and the ARM64 kernel.
- `uv run judge check nonzero_from_bool` on the Intel Core i5-14600KF: pass, 17,533 cases, the x86-64 kernel.
- `uv run delivery check`: 690,884 calls, 0 failed. Its `np.nonzero` cases around the pieces gained random masks with 0.1%, 5% and 50% True at each size around a block's edge, which make runs of pieces that shrink with the room; the cases that expected `nonzero_bool` expect the kernel that serves the call on the machine.
