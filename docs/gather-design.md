# Gathering by an integer index: `a[idx]` and `np.take`

This answers [issue 224](https://github.com/sofeikov/hotkernels/issues/224): `a[idx]`, `np.take(a, idx)`, `np.take(a, idx, axis=0)` on the rows of a matrix, and SALib's `A[r]`, a vector taken by a two-dimensional table of positions. It was written with the code, in the same pull request.

Every figure here is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5 and CPython 3.13, from Python, while other agents were working on the same machine; the load average is given with each table, and it was high. Each figure is the best of 21 calls or more, taken three times in turn with and without `install()`. The ratios are what to read.

## Summary

- **`a[idx]`, `np.take(a, idx)`, `a.take(idx)` and `np.take(a, idx, axis=0)` are served** by one loop of the binding's own, counted as `take_32` and `take_64` by the width of the elements, at the indexing hook `x[mask]` already has and at a new method hook on `ndarray.take`, which `np.take` calls.
- **The result is NumPy's bit for bit by construction:** the loop moves bytes and never computes with them, for any integer or float type of 4 or 8 bytes, and takes whole rows of a C-ordered array of any number of dimensions.
- **The gain is NumPy's indexing machinery, not the copy.** NumPy checks each index and copies each element or row through a loop that does not know the row's size; `np.take` calls `memmove` once per element. On rows of two to four float64 `m[idx]` is 8x to 12x faster, `np.take(a, idx)` on a million float64 3.5x to 5x, and `a[idx]` there 1.3x to 1.6x. SALib's `A[r]` is about 1.4x.
- **Indices NumPy wraps or rejects are NumPy's.** Each index is compared with the row count as an unsigned number as it is read. At the first negative or out-of-range index the loop's result, which no caller has seen, is dropped and the call goes on to NumPy, which wraps it or raises `IndexError` with its own message.
- **Not served:** an index of another type than `np.intp` (int32 among them, and lists); a subscript of more than one part (`AB[r, j]`, `a[idx, :]`); `np.take_along_axis`; `np.take` with `mode='wrap'` or `'clip'`, or with `out=`; arrays of bool, one- or two-byte integers, float16, complex numbers, dates, strings or objects; and any array or index that is not a plain C-ordered `ndarray`.

## What NumPy does

`a[idx]` with an integer array as the only subscript reaches NumPy's `array_subscript`, which builds a map iterator over the index. For a one-dimensional array and a one-dimensional index it takes `mapiter_trivial_get`, a loop that checks each index and copies one element; otherwise `mapiter_get`, which goes through the general iterator and copies a row of the subspace at a time with a copy function chosen for the element type, not the row's size. `np.take` is a Python function that calls `a.take(...)`, NumPy's `PyArray_TakeFrom`, which copies each chunk, an element or a row, with `memmove`.

Both check every index, wrap a negative one once, and raise `IndexError` for one out of range (`take`'s default `mode='raise'`). Both return a new C-ordered array of the index's shape followed by the shape of a row, with the array's own type descriptor.

## What was measured first

A plain C loop, compiled with `-O3 -mcpu=native` and called through `ctypes` on an array allocated each call as NumPy's result is, against NumPy, at a load average of 61 to 80. In milliseconds:

| Call | NumPy | `np.take` | C loop | `a.copy()` |
|---|---|---|---|---|
| `f64[idx]`, a million, sorted index | 0.81 | 2.45 | 0.48 | 0.18 |
| `f64[idx]`, a million, random index | 1.98 | 5.44 | 1.24 | 0.16 |
| `f32[idx]`, a million, sorted index | 0.79 | 4.16 | 0.38 | 0.09 |
| `f32[idx]`, a million, random index | 1.16 | 5.13 | 0.93 | 0.09 |
| `m[idx]`, 100,000 x 2 float64, sorted | 0.76 | 0.32 | 0.05 | 0.02 |
| `m[idx]`, 100,000 x 4 float64, sorted | 0.79 | 0.38 | 0.08 | 0.05 |
| `m[idx]`, 100,000 x 8 float64, random | 3.07 | 1.19 | 0.18 | 0.11 |
| `m[idx]`, 100,000 x 32 float64, sorted | 1.48 | 0.64 | 0.63 | 0.51 |
| SALib `A[r]`, 32,768 by 32,768 x 100 | 2.43 | 7.28 | 1.88 | 0.54 (`r.copy()`) |

Every form gains, so every form was built. Two findings shaped the loop:

- **A copy of a size the compiler knows is a load and a store; one of a size it does not is a call to the C library.** Copying each row with `memcpy(to, from, row)` was no faster than `np.take`'s `memmove` on rows of 12 to 64 bytes. Copies of a fixed 8, 16 or 32 bytes were 2x to 4x faster. So rows are copied in fixed pieces, the last ending at the row's end and overlapping the one before when the row is not a multiple of the piece: the output is a fresh array apart from the source, so the overlap writes the same bytes twice.
- **On wide rows neither is best everywhere.** With 100,000 rows of 96 to 1,024 bytes, `memcpy` per row was 2x to 4x slower than the pieces with a random index and level to 25% faster with a sorted one. Prefetching the row eight ahead made the pieces 1.5x to 2x faster with a random index and changed little with a sorted one; on rows of 48 and 64 bytes it made the sorted case slower. So rows of more than 64 bytes are prefetched, and rows of 96 bytes or more go to `memcpy` when the index never decreases, which is read once to find out (at most a twelfth of the bytes moved).

## The conditions

The loop takes the call when all of these hold; any other call goes on to NumPy with the caller's own arguments.

- **The array** is a plain `ndarray` (not a subclass), C-ordered, in native byte order, with at least one dimension, and its elements are integers or floats of 4 or 8 bytes: float32, float64, int32, int64, uint32, uint64, and C's `long long` types, which are NumPy types of their own. `np.longdouble` is a float of 8 bytes on macOS on ARM64, and is taken there; it is 16 bytes on x86-64 and is not. Alignment is not required: the loop reads the array with `memcpy`.
- **The index** is a plain `ndarray` of `np.intp` (int64 on both architectures), in native byte order, C-ordered and aligned, of at least one dimension and one element. A zero-dimensional index picks one row and gives a view or a scalar, and an empty one an empty result; both are NumPy's.
- **`a[idx]`**: the index is the whole subscript. `a[idx, j]` and `a[idx, :]` arrive as a tuple and are passed on at the hook's first test. The rows are taken along the first axis; a row may be of any width but zero.
- **`np.take(a, idx)` and `a.take(idx)`**: `axis` absent or None, which reads the array flattened, or the Python int 0 or `-a.ndim`, which takes rows as `a[idx]` does; `out` absent or None; `mode` absent or the string `'raise'`. `mode=None`, which NumPy also reads as `'raise'`, is passed on, as are `np.int64(0)` and `True` for an axis.
- **Every index from 0 to the row count less one**, tested as the loop reads it.

The result is a new C-ordered array, with the array's own type descriptor, of the index's shape followed by the shape of a row, as NumPy's is; it owns its memory and is writable. The interpreter lock is released from 8,192 elements of the result. Each index is read once, into a register, so another thread that writes the index array meanwhile cannot make the loop read outside the array; the sortedness test reads the index once more, but only to choose a loop, which tests each index again.

A call on a plain array whose index is a plain integer array, at the indexing hook, and every call on a plain array at the method hook, that is not taken is counted as left to NumPy, as its own operation, `take`.

## The hook

`a[idx]` reaches the same pointer as `x[mask]`, `tp_as_mapping->mp_subscript` of `ndarray`'s type. Its first test changes from "is the index a boolean array" to "is the index an array": a call with any other index, `x[3]` or `x[1:5]`, leaves after the same nine instructions as before, and the time of those two calls with and without the hook is the same to the nanosecond (41 ns and 83 ns). An array index is then told apart by its element type: bool goes on to the mask kernels, an integer type to the gather, anything else to NumPy.

`np.take` is a Python function that calls `a.take(indices, axis=axis, out=out, mode=mode)`, so a method hook on `ndarray.take` (`METH_FASTCALL | METH_KEYWORDS`) serves both. A function hook on `np.take` would save the Python call, about 0.4 µs; it was not added, since the gain is in the copy at the sizes where the call is a cost.

## What it gains

`install()` against plain NumPy, from Python, at a load average of 87 to 89. In milliseconds unless marked:

| Call | NumPy | hotkernels | Speed-up |
|---|---|---|---|
| `float64[idx]`, a million, sorted index | 0.794 | 0.489 | 1.62x |
| `float64[idx]`, a million, random index | 1.547 | 1.160 | 1.33x |
| `np.take(float64, idx)`, a million, sorted | 2.431 | 0.490 | 4.96x |
| `np.take(float64, idx)`, a million, random | 4.344 | 1.154 | 3.76x |
| `float32[idx]`, a million, sorted index | 0.794 | 0.486 | 1.63x |
| `float32[idx]`, a million, random index | 0.877 | 0.827 | 1.06x |
| `np.take(float32, idx)`, a million, random | 4.379 | 0.834 | 5.25x |
| `m[idx]`, 100,000 x 2 float64, random | 0.759 | 0.093 | 8.13x |
| `m[idx]`, 100,000 x 3 float64, random | 0.793 | 0.129 | 6.14x |
| `m[idx]`, 100,000 x 4 float64, sorted | 0.829 | 0.077 | 10.75x |
| `m[idx]`, 100,000 x 4 float64, random | 0.874 | 0.098 | 8.89x |
| `np.take(m, idx, axis=0)`, 100,000 x 4 float64, random | 0.396 | 0.116 | 3.42x |
| `m[idx]`, 100,000 x 8 float64, random | 2.501 | 0.190 | 13.13x |
| `m[idx]`, 100,000 x 32 float64, random | 6.104 | 1.199 | 5.09x |
| `np.take(m, idx, axis=0)`, 100,000 x 32 float64, sorted | 0.697 | 0.701 | 0.99x |
| `np.take(m, idx, axis=0)`, 100,000 x 32 float64, random | 4.119 | 1.196 | 3.44x |
| `m[idx]`, 100,000 x 3 float32, random | 0.858 | 0.108 | 7.94x |
| SALib `A[r]`, 32,768 by 32,768 x 100 | 2.562 | 1.795 | 1.43x |
| `f64[idx]`, 16 elements | 0.125 µs | 0.084 µs | 1.49x |
| `np.take(f64, idx)`, 1,000 elements | 2.875 µs | 0.916 µs | 3.14x |

`uv run delivery time --only take`, whose statements this change adds, at a load average of 54, best of nine rounds; "1,048,576" is the elements of the array, which for `m` is 262,144 rows of four:

| Statement | Data | 16 | 4,096 | 1,048,576 |
|---|---|---|---|---|
| `a[idx]` | float64, sorted index | 1.23x | 1.81x | 1.60x |
| `a[idx]` | float64, random index | 1.25x | 1.73x | 1.75x |
| `a[idx]` | float32, sorted index | 1.22x | 1.67x | 1.54x |
| `a[idx]` | float32, random index | 1.26x | 1.75x | 1.07x |
| `np.take(a, idx)` | float64, sorted index | 1.37x | 4.85x | 5.15x |
| `np.take(a, idx)` | float64, random index | 1.36x | 4.31x | 5.86x |
| `m[idx]` | float64, 4 columns, sorted index | 5.09x | 12.83x | 9.92x |
| `m[idx]` | float64, 4 columns, random index | 4.94x | 13.28x | 12.53x |
| `np.take(m, idx, axis=0)` | float64, 4 columns, random index | 1.27x | 4.33x | 5.03x |

Two forms are level, and are taken all the same, since they lose nothing: `float32[idx]` with a random index, where the misses on the array are the cost on both sides, and `np.take(m, idx, axis=0)` on rows of 96 bytes or more with a sorted index, where both call `memmove` or `memcpy` once a row. With the pieces, before the sorted index went to `memcpy`, the second was 0.82x to 0.94x of NumPy's.

**x86-64 is not measured.** The loop is plain C and is compiled for both architectures. The first survey on the Intel Core i5-14600KF found `a[idx]` on one dimension level with a naive C loop at two million elements and 1.5x behind it at 131,072 ([second-shortlist-design.md](second-shortlist-design.md#where-the-time-went)), and the issue's own figures there are NumPy 0.67 ms for a sorted million against 0.29 ms for a copy: the one-dimensional gain is likely smaller there, the rows' and `np.take`'s likely similar. Timing it there is left to a session on that machine.

## Testing

`delivery check` has a new operation, `take`, of 14,729 cases: every element type the loop takes at twelve sizes from 1 to 20,000, with two value classes each and six kinds of index (random with repeats, sorted, descending, one position throughout, the two ends in turn, a permutation) of three lengths; rows of 16 widths from 1 to 64 elements, which reach every way the loop copies a row, in four element types, by eight spellings, and in Fortran order; cubes and two-dimensional indices; the SALib table at its size; an index of -1, -n, -n - 1, n, n + 1, 2^62 and -2^63 first, in the middle and last, on one dimension and on rows taken by `memcpy` and with a prefetch; empty arrays and empty indices; every layout and kind of array and of index the other operations are checked with; every spelling the hook must leave alone; the declined element types and index types; and an index that is the array itself. A case states whether the loop must take the call, and the counters are checked against it.

## What is left

- **`np.take_along_axis`**, which `skimage`'s CLAHE spends 87 ms of a 1,200 ms run in, builds a tuple of index arrays and calls `arr[...]` with it: a subscript of more than one part, which this hook passes on. It is now served by its own function hook (`function.take_along_axis`; see [indexing-parity-design.md](indexing-parity-design.md)).
- **`AB[r, j]`**, the other half of SALib's resampling, is such a subscript too.
- **An int32 index**, and bool and one-byte columns (the second comment on the issue). A narrower index would need a loop per index type; one-byte rows a piece of one byte.
- **x86-64's figures**, above.
