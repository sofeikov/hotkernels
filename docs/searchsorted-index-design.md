# A pandas `Index` as the needles of `np.searchsorted`

This answers part (1) of [issue 225](https://github.com/sofeikov/hotkernels/issues/225). Part (2), counting a few bin edges instead of searching them, was built earlier ([search-edges-design.md](search-edges-design.md)). The maintainer chose the first of the issue's three options for part (1): a narrow exception to the rule that the binding never converts an argument, for `searchsorted` only. This note is that exception: what it takes, why its answer is NumPy's, and what it costs. The design and the code are in one pull request.

Every figure here is ARM64's, measured on an Apple M1 Pro. x86-64 was not measured; the code is the same there.

## The gap

`pd.cut(x, bins)` and `pd.qcut(x, q)` compute the bin edges as a float64 ndarray, wrap the data in a pandas `Index`, and search the edges for it (`_bins_to_cuts` in `pandas/core/reshape/tile.py`):

```python
ids = bins.searchsorted(x_idx, side=side)
```

`bins` is itself an `Index`, whose `searchsorted` calls `ndarray.searchsorted` on its values with `x_idx` passed on unchanged. So the method hook of [delivery-design.md](delivery-design.md#which-hook-serves-which-kernel) sees a float64 array of six edges and, as the needles, a pandas `Index`. The hook took only an ndarray or a number, so it counted the call as left to NumPy: "Left to NumPy: `np.searchsorted` 2" in `pandas_sales` of the second applications study, where `binsearch<double>` was 9.0% of the profile ([applications-second-findings.md](applications-second-findings.md)).

## What NumPy does with an `Index`

NumPy's `searchsorted` turns the needles into an array of the common type of the two arguments: `PyArray_DescrFromObject` finds the type, and `PyArray_CheckFromAny` makes the array. Both ask the object through `__array__`, the array protocol. On NumPy 2.5.5 and pandas 3.1.1, logging the calls of a float64 `Index` shows two per search: `__array__(copy=True)`, to find the type, then `__array__(dtype('float64'))`. pandas' own method is

```python
def __array__(self, dtype=None, copy=None):
    if copy is None:
        return np.asarray(self._data, dtype=dtype)
    return np.array(self._data, dtype=dtype, copy=copy)
```

and `_data`, for an `Index` backed by NumPy, is the ndarray of its values. The second call returns `_data` itself, and NumPy searches it.

## The exception

`try_searchsorted` in `hook_method.c`, for a float64 sorted array whose needles are not an ndarray, calls `index_needles`, which returns an ndarray of the needles only when all of these hold, and otherwise nothing, leaving the call to go on as before:

1. **The object is exactly `pandas.Index`.** Not a subclass, whose `__array__` could be anyone's code, and not another library's object. The type is compared with `pandas.Index` looked up in `sys.modules`: pandas is never imported, and an object can only be a pandas `Index` once pandas is. The type's name is compared first, so every other object costs one string comparison.
2. **Its `_data` is a one-dimensional contiguous float64 ndarray**, exactly an ndarray, in native byte order. An `Index` of another type, one over a strided view (`pd.cut(x[::2], 6)` makes one), and one backed by an extension array (nullable `Float64`, Arrow's `double[pyarrow]`), whose `_data` is not an ndarray, stop here.
3. **`__array__()` returns an exact contiguous float64 ndarray over the same memory:** the same address of its first element and the same length as `_data`. This is the identity check. It is what makes the exception exact: the ndarray searched is the one NumPy's conversion returns, not a copy of it, so the values are the same values.

The ndarray is then searched as any ndarray of needles is: by the count over a short array up to 15 float64 edges on ARM64 (20 on x86-64), by `searchsorted_f64` or `searchsorted_right_f64` above that, and counted under the same counters. The result is a new int64 (`np.intp`) ndarray of the `Index`'s length, as NumPy's is.

Only float64 is taken, the type the maintainer approved and the one `pd.cut` and `pd.qcut` give on float data. An `Index` of float32 against float64 edges, which the float32 needles path could serve, and an `Index` of int64 against int64 edges, are left to NumPy. The reasoning below holds for them as well; they are not built because nothing has been seen to need them.

## Why the answer is NumPy's

The points the issue asked to think through, one by one.

- **An `__array__` with side effects, or slow.** The binding calls `__array__` of exactly one type, pandas' `Index`, whose method is the five lines above: `np.asarray` of an ndarray, which returns that ndarray. It computes nothing, writes nothing and takes about 0.1 µs. A subclass of `Index`, or any other class with an `__array__`, is never called by the binding, whatever its method does; it goes to NumPy, which calls it as it always did.
- **An `__array__` that returns a copy, or another type.** Check 3 refuses both: a copy lies at another address, and another element type fails the type test. The call goes to NumPy, with the copy dropped. A copy could hold the same values, so taking it would be right in fact, but it would no longer be the same values by construction, and it is not what pandas returns.
- **`copy=False` in NumPy 2.** NumPy 2 lets a caller ask `__array__(copy=False)` for the object's data without a copy, and an object that cannot give one should raise `ValueError`. The binding does not rely on it. An `__array__` written for NumPy 1 does not accept the keyword, and one that accepts it may still return a new array; the promise is the object's to keep, and nothing checks it. The binding instead calls `__array__()` with no arguments, as `np.asarray(index)` does, and checks the address itself. For pandas' `Index` the two agree: `copy=False` also returns `_data` itself.
- **The interpreter lock.** `_data` and `__array__` are read with the lock held, as every Python object is. The binding keeps its own reference to the ndarray `__array__` returned until the search ends, so the buffer stays alive while the lock is released for a large search (`HK_BEGIN_NOGIL`). Another thread writing into that ndarray during the search is the same race as for an ndarray passed directly, and NumPy releases the lock for its search too.
- **Two calls of `__array__`.** When the binding declines after calling `__array__`, NumPy calls it again, twice. For a pandas `Index` the extra call has no effect, so NumPy's answer is the one it would have given alone. When the binding takes the call, it searches the result of its own call where NumPy would have searched the result of its second; both are `_data`. Neither case calls the `__array__` of any other class, so no object sees its method called a different number of times than without hotkernels.
- **Errors.** An error from the lookup of pandas, of `_data`, or from `__array__` is cleared and the call is declined; NumPy then makes its own calls and raises whatever they raise. The binding raises nothing of its own, as before.

## Considered and not taken

- **Any object whose `__array__` returns a contiguous float64 ndarray.** The issue's option 2, and the wider reading of option 1. There is nothing to check the address against for an object the binding does not know: the protocol says nothing about where the data lives. Calling `__array__` twice and comparing the two results would call user code a different number of times than NumPy does, and still accept an `__array__` that returns cached memory with new contents.
- **Reading `_data` alone, without calling `__array__`.** Cheaper by about 0.1 µs, and right for every pandas release so far. But it trusts that `_data` is what pandas gives NumPy, which is pandas' choice to change; the call to `__array__` and the address check make the binding follow what pandas does, not what it did.
- **Taking `copy=False` at its word**, above.

## What it costs

The calls the binding declined before and still declines pay for the test of the needles. An ndarray of needles, or a Python number, never reaches it: the test runs only for a float64 sorted array whose needles are not an ndarray. A list or tuple of needles costs one string comparison of its type's name. An object whose type is named `Index` costs the lookup of pandas in `sys.modules`, and a pandas `Index` that fails checks 2 or 3 the read of `_data` and the call of `__array__`.

Measured with `timeit` on four needles, best of fifteen repeats of 20,000 calls, at a load average of 65, so these are rough. The figure is what the call costs with hotkernels installed minus what it costs on plain NumPy:

| Needles | NumPy | Installed | Difference |
|---|---:|---:|---:|
| `pd.Index(v)`, float64, 6 edges (taken) | 726 ns | 219 ns | -507 ns |
| `pd.Index(v)`, float64, 1,000 elements (taken) | 760 ns | 243 ns | -517 ns |
| A list of floats | 496 ns | 547 ns | +51 ns |
| `pd.Index(v.astype(np.float32))` | 970 ns | 1,041 ns | +72 ns |
| `pd.Index(v[::2], copy=False)` | 883 ns | 944 ns | +60 ns |
| A subclass of `Index` | 754 ns | 787 ns | +32 ns |
| `pd.Series(v)` | 6,236 ns | 6,304 ns | +68 ns |

A list never reached the new test before this change either, and pays only the hook's binding of the arguments and the type's name compared. A refused `Index` pays the lookup of pandas, of `pandas.Index` and of `_data`, a few tens of nanoseconds on a call NumPy takes about a microsecond over. `idx.__array__()` itself takes 70 ns. The first version looked pandas up with `PyImport_GetModule` and a new string for each name. That function also asks the module whether it is still being imported, and the version cost about 250 ns on every refused `Index`. Interned names and a plain lookup in `sys.modules` brought the cost down to the figures above.

## Measured

`pd.cut` and `pd.qcut` with and without hotkernels, timed as `delivery time` times searches: each call on the next array of a pool of up to 1,024 arrays, each from its own seed, so that the processor's branch predictor does not learn one array's search ([pool-timing-design.md](pool-timing-design.md)). The best of nine alternating batches on each side. Apple M1 Pro, NumPy 2.5.5, pandas 3.1.1, normally distributed float64 data; the machine was shared, at the load average given.

| Statement | Elements | NumPy | hotkernels | Faster |
|---|---:|---:|---:|---:|
| `a.searchsorted(pd.Index(v), side='right')`, 6 edges | 1,000 | 20.1 µs | 5.0 µs | 4.01x |
| | 10,000 | 156 µs | 11.5 µs | 13.6x |
| | 100,000 | 1.39 ms | 68.4 µs | 20.3x |
| | 1,000,000 | 13.1 ms | 0.64 ms | 20.5x |
| `pd.cut(x, 6)` | 1,000 | 236 µs | 188 µs | 1.26x |
| | 10,000 | 396 µs | 210 µs | 1.89x |
| | 100,000 | 1.92 ms | 0.41 ms | 4.72x |
| | 1,000,000 | 17.3 ms | 2.75 ms | 6.29x |
| `pd.cut(x, 6, labels=False)` | 1,000 | 52.8 µs | 35.8 µs | 1.47x |
| | 10,000 | 203 µs | 51.3 µs | 3.95x |
| | 100,000 | 1.64 ms | 0.20 ms | 8.27x |
| | 1,000,000 | 16.0 ms | 1.83 ms | 8.73x |
| `pd.qcut(x, 4)` | 1,000 | 403 µs | 312 µs | 1.29x |
| | 10,000 | 707 µs | 364 µs | 1.94x |
| | 100,000 | 3.36 ms | 0.83 ms | 4.06x |
| | 1,000,000 | 31.7 ms | 5.74 ms | 5.53x |

Load average 7.2 to 7.8. These were taken with the first version's lookup of pandas, about 0.2 µs slower per call than the one built (see [What it costs](#what-it-costs)), which matters only in the first row.

The search alone gains what the count gains on an ndarray, 20x from 100,000 values, less the `Index`'s construction, which both sides pay. `pd.cut` and `pd.qcut` gain less, because the rest of each, the edges, the categories and the labels, is pandas' own. `labels=False`, which skips building the categories, gains most.

How much of that is this change: the same statements with hotkernels installed but every `Index` refused. The Index pandas searches for was made a do-nothing subclass of `Index` (by wrapping pandas' `_bins_to_cuts`), which NumPy converts exactly as an `Index` and the binding refuses by its type, as it refused every `Index` before. Load average 30.7 to 37.4, so rough:

| Statement | Elements | NumPy | Installed, `Index` refused | Faster | Installed, `Index` taken (above) |
|---|---:|---:|---:|---:|---:|
| `pd.cut(x, 6)` | 1,000 | 240 µs | 207 µs | 1.16x | 1.26x |
| | 10,000 | 399 µs | 339 µs | 1.18x | 1.89x |
| | 100,000 | 1.94 ms | 1.69 ms | 1.15x | 4.72x |
| | 1,000,000 | 17.1 ms | 14.5 ms | 1.18x | 6.29x |
| `pd.cut(x, 6, labels=False)` | 1,000 | 53.5 µs | 49.5 µs | 1.08x | 1.47x |
| | 10,000 | 202 µs | 178 µs | 1.14x | 3.95x |
| | 100,000 | 1.61 ms | 1.38 ms | 1.16x | 8.27x |
| | 1,000,000 | 15.9 ms | 13.7 ms | 1.16x | 8.73x |
| `pd.qcut(x, 4)` | 1,000 | 403 µs | 327 µs | 1.23x | 1.29x |
| | 10,000 | 707 µs | 498 µs | 1.42x | 1.94x |
| | 100,000 | 3.30 ms | 1.94 ms | 1.70x | 4.06x |
| | 1,000,000 | 31.1 ms | 17.6 ms | 1.77x | 5.53x |

Without this change the other hooks `pd.cut` reaches gave it 1.15x, and `pd.qcut`, whose quantiles go to the `np.quantile` hook, up to 1.77x. Taking the `Index` brings them to 6.3x and 5.5x at a million values. The search was most of what was left.

The cost table above was measured twice, at load averages of 65 and 37. The second gave +27 ns for a list, +89 ns for a float32 `Index`, +67 ns for a strided one, +33 ns for a subclass and -39 ns for a Series, and -486 and -505 ns for the two that are taken.

## Testing

`delivery check` runs every case once on plain NumPy and once with hotkernels and compares results, warnings and the arguments afterwards ([delivery-design.md](delivery-design.md#testing-the-binding)). pandas is a dependency of the development project for this, as bottleneck is. The new cases, in `searchsorted_index_cases` of `delivery/cases.py`:

- A float64 `Index` as the needles, `a.searchsorted(pd.Index(v))` on either side and `np.searchsorted(a, pd.Index(v))`, against 7 edges (the count) and 1,000 elements (the kernels), with one needle and with 100, of random values, needles that are elements, NaNs among needles and edges, and zeros of both signs. Each must be taken.
- What must go to NumPy, against both lengths: an `Index` of float32, int64 or objects; an `Index` over a strided view, `pd.Index(v[::2], copy=False)`; a subclass of `Index` with pandas' `__array__`; a subclass whose `__array__` returns a copy; an object of another class whose `__array__` returns a copy; a Series; and a float64 `Index` against float32 and int64 sorted arrays.
- `pd.cut(x, 6, labels=False, retbins=True)`, the same with `right=False`, and `pd.qcut(x, 4, labels=False, retbins=True)`, on random data, data with NaNs and data with ties, which must be counted; on one value, and `pd.qcut` on ties, which raise in pandas before any search, the binding may do either; and the three on a strided view, which must go to NumPy.

## What changed in the building

Nothing departs from the option the maintainer chose. One detail was settled while building: a subclass of `Index` is refused by its type, before its `__array__` is called, rather than by the address check after it, so that no subclass's method is ever called by the binding.
