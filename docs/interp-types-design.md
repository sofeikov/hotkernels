# `np.interp` on integers and float32: converted as NumPy converts them

This closes [issue 236](https://github.com/sofeikov/kernel-arena/issues/236). `interp_f64` took `np.interp(x, xp, fp)` only when all three arrays were float64. With integer or float32 arguments the call went to NumPy, which converts all three to float64 itself and then interpolates in float64. Integer sample positions with float32 samples are the usual shape of a resampling call: the issue found 456 such calls in a tabular workload and none taken.

The binding now makes the same conversion and gives the converted arrays to the kernel. The kernel, its spec and the judge are unchanged.

## The rule this narrows

[delivery-design.md](delivery-design.md#what-the-user-gets) set a rule for every hook: the binding never converts an argument. A call meets a kernel's conditions as it stands or goes to NumPy with the caller's own arguments. The rule is what makes every result, error and warning NumPy's.

`np.interp` is a case the rule did not need to exclude. Its Python function does nothing to `x` and `xp` and calls `np.asarray(fp)`; it then calls `arr_interp` in NumPy's `compiled_base.c`, whose first act is to convert all three:

```c
afp = (PyArrayObject *)PyArray_ContiguousFromAny(fp, NPY_DOUBLE, 1, 1);
axp = (PyArrayObject *)PyArray_ContiguousFromAny(xp, NPY_DOUBLE, 1, 1);
ax = (PyArrayObject *)PyArray_ContiguousFromAny(x, NPY_DOUBLE, 0, 0);
```

([NumPy 2.5.5, lines 612 to 620](https://github.com/numpy/numpy/blob/v2.5.5/numpy/_core/src/multiarray/compiled_base.c#L612-L620)). Everything after that works on the float64 copies. So when the binding converts with the same call, the kernel reads exactly the float64 values NumPy's loop would have read, and since the kernel is bit-identical to NumPy on float64, the result is NumPy's.

The rule now reads: **the binding never converts an argument, except an ndarray that NumPy's own code for the call converts unconditionally, before anything else; the binding then makes that same conversion with NumPy's own function, which runs only NumPy's cast loop.** `np.interp` is the one call that uses the exception. The rest of the rule is unchanged: the binding still raises no error of its own. A conversion can raise or warn, when memory runs out or when a float32 or float16 argument holds a signalling NaN, which sets the invalid flag. It is NumPy's own function that does so, with NumPy's message and the caller's `np.errstate`; the binding passes an exception on and does not start the call again.

This is not the step [search-edges-design.md](search-edges-design.md) declined, taking a pandas `Index` as the needles of `np.searchsorted`. NumPy converts an `Index` too, but through the `Index`'s own `__array__`: pandas code, with whatever it computes and raises. The exception covers an ndarray only, whose conversion is NumPy's cast loop and nothing else, so the `Index` stays outside it. The `Index` was later given an exception of its own, narrower than this one: exactly `pandas.Index`, whose own `__array__` returns the ndarray it holds, checked by its address, so that no conversion is made at all ([searchsorted-index-design.md](searchsorted-index-design.md)).

## Which arguments

Each of `x`, `xp` and `fp` is taken when it is exactly an ndarray, not a subclass, in native byte order, laid out as one C-contiguous run, with at least one dimension (`xp` and `fp` exactly one), and its element type is one of:

| Element type | Converted | Why |
|---|---|---|
| float64 | No, given to the kernel as it is | As before |
| float32, float16 | Yes | Every value is a float64, NaNs and infinities included |
| int8, int16, int32, uint8, uint16, uint32 | Yes | Every value is a float64 |
| int64, uint64 | Yes, with no check of the range | See below |
| bool, long double, object | No: left to NumPy | Not a numeric type a resampling call uses (bool), or one whose conversion this note does not argue for (long double, objects) |
| complex `fp` | No: left to NumPy | NumPy then interpolates complex numbers, with a routine of its own |

The types are tested independently: `np.interp(x_int64, xp_int64, fp_float32)` converts all three, `np.interp(x_float64, xp_int32, fp_float64)` only `xp`. A float64 argument is never copied, even when it is not aligned; the kernel does not need it to be, so a call that was taken before is taken exactly as before. Everything else in the old conditions stands: `left`, `right` and `period` absent or None, `xp` and `fp` of the same length and not empty, at most 64 sample points per query, and no NaN in `xp`.

### int64 and uint64

The issue offered two choices for int64: check that no value is beyond 2^53, beyond which not every integer is a float64, or leave int64 to NumPy. Neither is needed, because what makes the result NumPy's is not that the conversion is exact but that it is the same conversion. An int64 beyond 2^53 is rounded to a float64 by NumPy's cast before `arr_interp` interpolates; the binding calls the same function, which runs the same cast loop, and gets the same float64. From there the kernel sees the very input NumPy's loop sees.

Two properties of the rounded values matter, and both hold:

- **Sorted stays sorted.** Rounding to the nearest float64 never reverses two values, so sample points in order are still in order. Distinct integers can become equal, which gives the converted sample points ties.
- **The kernel matches NumPy on ties.** Repeated sample points, and queries that fall exactly on them, are among the inputs the judge checks `interp_f64` on (`_sample_points` and `draws_from="xp"` in `kernels/interp_f64/spec.py`).

A check of the range would cost a pass over the data and protect nothing, so int64 and uint64 are taken as the other integers are. `delivery check` has cases of both beyond 2^53 whose sample points convert to ties.

### NaN in the sample points

A NaN among the sample points still sends the call to NumPy ([delivery-design.md](delivery-design.md#inputs-outside-the-kernels-contracts)): the kernel reads before its buffers with one at `xp[0]`. Sample points of a float type are read once after conversion, as float64 ones were. Integers hold no NaN, so integer sample points are not read; that pass is saved. NaNs in `x` and `fp` are the kernel's business and it matches NumPy on them, whatever type they came from.

## Order of the tests

The binding tests the cheap things first and converts last: the keywords, the types and layouts of the three arrays, the lengths, and the number of sample points per query. Only a call that passes all of them is converted, `fp`, `xp` and `x` in that order, as `arr_interp` does. The order matters when a conversion runs Python code, the handler of a floating-point error, and that code changes another argument ([issue 674](https://github.com/sofeikov/hotkernels/issues/674)). A change reaches an argument that is not converted yet. Of one that is, `arr_interp` uses only the memory and the number of elements, both read after the last conversion, and the binding does the same: a type or a shape given to it meanwhile makes no difference. NumPy also copies an `xp` or `fp` that is read-only or not aligned, float64 or not, so the binding does too: a change made to the original afterwards then reaches neither. An exception that a conversion raises is the call's. Then `xp` is read for a NaN if it is of a float type, and the kernel runs, with the interpreter lock released from the usual size. A call converted and then found to hold a NaN in `xp`, or to have lengths that no longer fit, goes to NumPy with the arrays as converted, so that nothing is converted twice and no handler runs a second time.

The limit of 64 sample points per query stays as it was set for the NaN pass. Converting `xp` and `fp` costs a pass of about the same price, and NumPy makes it too, so the limit still keeps the binding's extra work under a third of what NumPy would spend.

## What it costs and gains

The conversion is the cost NumPy pays itself, so the call is faster by what the kernel saves on the float64 copies. Measured from Python on the Apple M1 Pro, `xp` of 50,000 sorted integer positions, `fp` float32, sorted queries, each figure the best of 41 single calls with plain NumPy and with hotkernels installed, alternating:

| `x` and `xp` | Queries | NumPy | hotkernels | Faster |
|---|---|---|---|---|
| int64 | 160,000 | 1.29 ms | 0.73 ms | 1.78x |
| int32 | 160,000 | 1.29 ms | 0.73 ms | 1.78x |
| int64 | 1,048,576 | 5.14 ms | 4.57 ms | 1.12x |
| int32 | 1,048,576 | 5.13 ms | 4.57 ms | 1.12x |

The figures were taken while two other sessions ran benchmarks on the same machine (load average 26 to 37; a second run at 58 to 62 gave the same figures within 2%), so they are rough; the ratios held across repeated runs.

## What it does not do

- **The conversion is not fused into the kernel.** Converting while interpolating would save writing and reading one copy of each array, about a tenth of the call at a million queries, but needs a kernel for each element type or one with a conversion in its loads. The kernel is locked here; that is work for a kernel run, not for the binding.
- **Lists, scalars and other sequences stay with NumPy.** `np.interp(x.tolist(), xp, fp)` and `np.interp(0.25, xp, fp)` would need the binding to build arrays from Python objects, which is outside the exception.

## What `report()` shows

The calls are counted on the `np.interp` row of `interp_f64`, whose element type the report gives as float64: the type the kernel works in. Calls with an argument of another type that is not converted are counted as left to NumPy, as before.
