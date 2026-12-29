<p class="lede">The kernels of the last two chapters, 72 of them, are native functions, each proven correct on a flat buffer and none reachable from Python. The remaining problem sounds like plumbing and is closer to half the project: make <code>x[mask]</code> in somebody's existing notebook run a kernel, without that person changing a character, and without breaking anything on the day their array is strided, or a subclass, or of a type no kernel handles.</p>

## What "no friction" rules out

The promise is two lines:

```python
import hotkernels
hotkernels.install()
```

That rules out the easy designs. A wrapper type (`hk.array(x)`) or a decorator would reach anything, but only in code the user has rewritten. Offering faster functions under new names (`hk.argmax`) is the same thing. The kernels have to be reached by the NumPy calls people already write, in their own code and inside pandas or scikit-learn.

The obvious way to do that is to replace names: assign a new function to `np.argmax`. It is also the wrong way, and it is worth seeing why, because the alternative shapes everything else.

| | Replace the name `np.argmax` | Change one pointer inside the existing function object |
|---|---|---|
| `np.argmax(x)` | Reached | Reached |
| `from numpy import argmax`, done before `install()` | Not reached | Reached |
| NumPy calling its own function, as `np.nanargmax` does | Not reached | Reached |
| `np.argmax` is still the same object, pickles, keeps its signature | No | Yes |
| A library that uses `np.argmax` as a dictionary key | Breaks if imported afterwards | Works |

Replacing a name only affects code that looks the name up afterwards. Changing the object affects every reference to it that exists. So the binding never replaces anything. It keeps NumPy's objects and changes a function pointer inside them, and `uninstall()` puts the pointer back.

## Where the hooks sit

No single hook reaches everything. `np.clip` is a function backed by a "ufunc", NumPy's machinery for elementwise operations. `x.argmax()` is a method. `x[mask]` is neither: it is syntax, which Python turns into a call through a pointer stored in the array's type. And `a + b` is an operator, which `ndarray` turns into a call of the ufunc object `np.add`. An early version of the design recorded indexing as a known gap that might never be reachable.

It turned out that everything can be reached, with five kinds of hook at five depths. A sixth, on the ufunc objects themselves, came later, for the cost of NumPy's call path on small arrays: see [The other fixed cost](#the-other-fixed-cost-numpys-own). A seventh is the function hook again, set in bottleneck's function objects instead of NumPy's.

```mermaid Where the hooks in NumPy sit. A deeper hook is reached by more ways of writing the same operation and needs fewer checks, because NumPy has already done its own. A shallower hook can skip NumPy's fixed costs.
flowchart TD
  code["Your code"]
  code --> f["np.argmax(x), np.clip(x, lo, hi),<br/>np.histogram(...), np.where(mask)"]
  code --> m["x.argmax(), x.clip(lo, hi),<br/>x.cumsum(), mask.nonzero()"]
  code --> i["x[mask], x[mask] = v, a[idx],<br/>x[idx] = v"]
  code --> o["a + b, a > 0, np.exp(a),<br/>x += y"]

  f --> hf["<b>Function hook</b><br/>the call pointer inside<br/>the NumPy function object"]
  m --> hm["<b>Method hook</b><br/>the C function pointer in<br/>the type's method table"]
  i --> hi["<b>Indexing hook</b><br/>the two pointers behind a[i] and a[i] = v<br/>in ndarray's type"]
  o --> hu["<b>Ufunc call hook</b><br/>the call pointer inside<br/>each ufunc object"]
  hf -.->|"where no kernel applies"| inner["NumPy's own code"]
  hm -.-> inner
  hu -.->|"where the lane does not apply"| wrap
  inner --> wrap["a ufunc's<br/>machinery"]
  wrap --> hl["<b>Inner-loop hook</b><br/>the ufunc's loop for one element type"]
  inner --> hs["<b>Type-slot hook</b><br/>the argmax / argmin and stable argsort<br/>routines an element type carries"]

  class hf,hm,hi,hl,hs,hu hot
```

| Hook | What is changed | Does the owner offer this for the purpose? |
|---|---|---|
| **Inner loop** | A ufunc's loop for one element type | Yes: a public C API exists for exactly this |
| **Type slot** | The `argmax` and `argmin` entries each element type holds, and its stable `argsort` entry | The accessor is public; writing through it is not a documented use |
| **Function** | The call pointer inside a NumPy function object | No |
| **Method** | The C function pointer in `ndarray`'s method table, and in the ufunc type's for `accumulate` and `reduceat` | No |
| **Indexing** | The two pointers behind `a[i]` and `a[i] = v` in `ndarray`'s type | No |
| **Ufunc call** | The call pointer inside each of NumPy's ufunc objects | No. The loops it then calls are fetched through an interface NumPy does offer, to compilers such as numba |
| **bottleneck** | The call pointer inside five of bottleneck's function objects | No |

The honest reading of the last column: one hook is sanctioned, one is a grey area, and the others reach into objects in ways their owners never invited. With the two sanctioned-or-nearly hooks alone, 3 of the first design's 15 operations could be served. The project decided to use them all, and built the defences described below to make that safe.

The rule for choosing is: **use the deepest hook that exists for an operation**, because it is reached by the most spellings and arrives after NumPy has already validated everything; **add the function or method hook on top where the fixed cost of the call is worth removing**.

One library is reached without NumPy at all. pandas and empyrical send NaN-aware reductions to bottleneck, whose `nanmean`, `nanstd`, `nanmin`, `nanmax` and `nanmedian` are C function objects of CPython's own type (Astropy's sigma clipping calls `nanmedian`). The function hook works on them unchanged: their call pointer is set, so every holder of the object reaches the binding, and a call no kernel takes goes on to bottleneck as CPython would have sent it. Twelve kernels, checked against bottleneck rather than NumPy, serve the first four in three forms: down the columns of a two-dimensional array (empyrical's rolling statistics), along its rows (pandas' `DataFrame.std()`), and over every element of a contiguous array (pandas' `Series.std()`, Astropy's `sigma_clip`) ([the design](https://github.com/sofeikov/hotkernels/blob/main/docs/bottleneck-design.md)), and `np.median`'s selection by bits serves `nanmedian` of a whole array ([the design](https://github.com/sofeikov/hotkernels/blob/main/docs/quantile-design.md)). hotkernels never imports bottleneck; it hooks it when it is imported.

The syntax and its function forms meet different hooks. `x[mask]` and `x[mask] = v` reach the indexing hook; `np.compress(mask, x)`, `np.extract(mask, x)`, `np.putmask(x, mask, v)` and `np.copyto(x, v, where=mask)` are function objects, and each has a function hook in front of the same kernel. `np.where(mask)` needs one too: it calls NumPy's C code for `nonzero` directly and never reaches the method `np.nonzero` calls. The method and `np.where(mask)` also take a C-ordered boolean matrix, for the `nonzero_2d_bool` kernel, and return what NumPy returns for one: two views of the columns of a single array of (row, column) pairs, with the same strides and base. The function forms flatten their arrays, so they take a contiguous `x` of any shape, as the syntax does. Gathering by an integer index is the same pair: `a[idx]` reaches the indexing hook, and `np.take(a, idx)`, a Python function that calls `a.take`, reaches a method hook in front of the same loop of the binding's ([the design](https://github.com/sofeikov/hotkernels/blob/main/docs/gather-design.md)).

## Each hook, exactly

What each kind of hook changes, in the terms of CPython and NumPy, how `install()` finds it, and which spellings reach it. The code is in [`hotkernels/src/hotkernels/_binding/`](https://github.com/sofeikov/hotkernels/tree/main/hotkernels/src/hotkernels/_binding), one file per kind. Every kind is applied the same way: read the pointer, keep it, write the binding's function in its place, and prove with calls through NumPy that the kernel is reached and answers exactly as NumPy does ([Installing is a test](#installing-is-a-test)). Every kind is removed the same way: put the kept pointer back, but only if the place still holds the binding's function.

**Function hook** (`hook_function.c`). NumPy's functions, `np.argmax`, `np.where`, `np.median` and the rest, are objects of one C type, `numpy._ArrayFunctionDispatcher`. Each wraps NumPy's implementation and runs the `__array_function__` protocol, through which other array libraries take over NumPy's functions, before calling it. CPython calls such an object through a function pointer stored in the object itself, its *vectorcall* pointer, at an offset its type publishes as `tp_vectorcall_offset`. The binding looks the function up in the `numpy` module, checks that its type has a pointer there and that it is set, keeps it and writes the binding's own function in its place. `np.argmax` stays the same object, with its name, signature and docstring, and every reference to it, from before `install()` or after, now calls through the new pointer.

The binding's function receives exactly what the caller wrote: the positional arguments, then the values of the keyword arguments, and a tuple of the keywords' names. It matches them against the function's parameter names itself, without building a dictionary, and takes a kernel only if every argument already is what the kernel needs. Otherwise it calls the pointer it kept with the same arguments, and NumPy runs as if the hook were not there. Because the hook runs before `__array_function__`, an array of another library (dask, CuPy, a pandas object) fails the first test, an exact `ndarray`, and NumPy dispatches it as before. Thirty of NumPy's top-level functions are hooked this way: `argmax`, `argmin`, `any`, `bincount`, `clip`, `compress`, `copyto`, `count_nonzero`, `extract`, `flatnonzero`, `histogram`, `interp`, `isin`, `ix_`, `mean`, `median`, `nanargmax`, `nanmean`, `nanstd`, `nanvar`, `percentile`, `putmask`, `quantile`, `round` and `around`, `sort`, `sum`, `take_along_axis`, `unique` and `where`.

**Random hooks** (`hook_random.c`) are function hooks on the methods of `numpy.random`. Those are written in Cython, whose method objects have a *vectorcall* pointer too, so the binding sets it in the same way: in seven methods of `Generator`, and in `random_sample` and `standard_normal` of `RandomState`, the class behind `np.random.rand` and `np.random.randn`. NumPy's own methods call each other through these objects, so `np.random.rand` reaches the hook of `random_sample`, and `rng.choice` that of `integers`. A hook takes only the exact class on the exact bit generator it was written for, PCG64 or MT19937. PCG64's state is reached through an interface that NumPy offers. A `RandomState` also keeps every second normal value for the next draw, in a field without such an interface. The binding reads it from the object, and `install()` first tests on a new `RandomState` that the field is where the binding expects it.

**Method hook** (`hook_method.c`). A method of a C type, `ndarray.argmax` for instance, is described by an entry in a table inside NumPy, a `PyMethodDef`: the method's name, its C function (`ml_meth`), and flags that say how that function is called (`ml_flags`). The attribute `np.ndarray.argmax` is a *method descriptor* that points to the entry. The binding fetches the descriptor, follows it to the entry and replaces the C function in it. Every way of calling the method reads that field at the time of the call: `x.argmax()`, `np.ndarray.argmax(x)`, and a bound method `f = x.argmax` saved before `install()`.

The flags matter. A method declared `METH_FASTCALL | METH_KEYWORDS` is called with an array of arguments and a tuple of keyword names, one declared `METH_VARARGS | METH_KEYWORDS` with a tuple and a dictionary, one declared `METH_NOARGS` with no arguments, and the binding's function must have the shape the flags say. So the hook is applied only when the flags in NumPy's entry are the ones the binding's function was written for; a NumPy that changed them gets the hook left off, and `report()` says why. Methods whose calling convention changed across NumPy releases (`nonzero`, `cumsum`, `round`, and `put` in NumPy 2.6) carry wrappers for both conventions. NumPy's own Python functions often do nothing but call the method: `np.cumsum(x)`, `np.nonzero(x)`, `np.searchsorted(a, v)`, `np.argsort(x)`, `np.sort(x)` (on a copy), `np.round(x)`, `np.take(a, idx)` and `np.put(x, idx, v)` end in `x.cumsum()`, `x.nonzero()` and the rest, and `np.argwhere` and `np.digitize` call two of those, so all of them reach the method hook. Fourteen methods of `ndarray` are hooked: `any`, `argmax`, `argmin`, `argsort`, `astype`, `clip`, `cumsum`, `nonzero`, `put`, `round`, `searchsorted`, `sort`, `sum` and `take`. Two more are the ufunc type's, `accumulate` and `reduceat`. Every ufunc shares those two entries, so `np.fmax.accumulate(x)` and `np.add.accumulate(x)` reach the same function, which tells them apart by the object it is called on and lets any other ufunc's call go on after a pointer comparison or two.

**Indexing hook** (`hook_index.c`). CPython runs `a[i]` by calling a pointer in the type of `a`, `tp_as_mapping->mp_subscript`, and `a[i] = v` by calling its neighbour, `mp_ass_subscript`. For `ndarray` both point into NumPy, and the binding replaces the two in `ndarray`'s type object itself. CPython reads them from the type on every index operation and keeps nothing derived from them, so nothing has to be told of the change. `PyType_Modified`, the usual call after a type is changed, is deliberately not made: it would throw away the type's cache of attribute lookups, and CPython stops keeping that cache for a type modified a thousand times. Every index operation on every plain array now passes through the hook, so its first test is the only one most calls see: is the index an exact `ndarray`? For `x[3]` or `x[1:5]` it fails at once, and the call goes to NumPy ([What a detour costs](#what-a-detour-costs)). An array index is then told apart by its element type: booleans go on to the mask kernels; `np.intp` positions to the gather loop for `a[idx]` and to the scatter loop for `x[idx] = v`; anything else to NumPy. `operator.getitem(x, mask)` reaches the hook as the syntax does. `x.__getitem__(mask)`, written out, does not: that attribute is a wrapper CPython made when NumPy created the type, and it holds NumPy's original function and calls it directly.

**Type-slot hook** (`hook_slot.c`). NumPy keeps, for each element type, a table of C functions, `PyArray_ArrFuncs`, which the binding reaches through the type's descriptor (`PyDataType_GetArrFuncs`). Its `argmax` and `argmin` entries are where every route to `argmax` ends: `np.argmax(x)`, `x.argmax()`, `axis=` (one call per row or column) and `np.nanargmax`. NumPy calls the entry with one contiguous run of elements in native byte order, having copied the data first if the array was laid out any other way, so the hook checks nothing but the length. The binding replaces the float32 and float64 entries. The same table holds an `argsort` entry per sort kind, and the stable kind's is where `np.lexsort` sorts each key: NumPy hands it the key's elements, contiguous and native as before, and an array of indices to sort stably by the elements they point at, `0, 1, 2, ...` for the first key and the order the keys before it left for each later one. NumPy 2.5 sorts `np.argsort` and `np.sort` through method objects of its own and reads that entry for `np.lexsort` alone. The binding replaces it for float64 and the 64-bit integers, five types counting C's `long` and `long long` apart, with the `argsort` kernels ([the design](https://github.com/sofeikov/hotkernels/blob/main/docs/sort-design.md#nplexsort)).

**Inner-loop hook** (`hook_loop.c`). A ufunc holds, for each combination of element types it supports, a C loop that NumPy calls with a pointer per operand, an element count, and a step in bytes per operand. `PyUFunc_ReplaceLoopBySignature`, in NumPy's C API for exactly this, swaps the loop for one combination and returns the old one. The binding replaces the float32 and float64 loops of `clip`, the float64 and float32 loops of `subtract` and `add` and the float64 loops of `multiply` and `divide`, the float64 loop of `remainder`, the float64 loop of `arctan2` (on Apple Silicon by default, and on both platforms under `install(inexact=True)`), under `install(inexact=True)` the float64 loops of `cos`, `sin`, `exp` and `cbrt` on both platforms, and on Apple Silicon the loops of the six comparisons, `less`, `less_equal`, `greater`, `greater_equal`, `equal` and `not_equal`, for two float64 inputs and a bool output. A comparison's signature is not one type throughout, so each hooked loop names the type of its inputs and of its output. When NumPy calls a loop it has already converted the arguments, settled the element type and allocated the output, so the hook sees memory only: a strided operand shows up as a step that is not the element size, and goes to NumPy's loop. A loop the binding replaces costs about 0.6 ns more per call when it passes the call on, which no call notices except `reduceat`, which calls the loop once per run: `np.add.reduceat` on runs of 16 was 7% to 9% slower with hotkernels installed ([issue 471](https://github.com/sofeikov/hotkernels/issues/471)). So the `reduceat` method hook passes the runs of a ufunc whose loop it replaced straight to NumPy's own loop, the one the replacement keeps, with the arguments NumPy's `reduceat` would have given it.

**Ufunc call hook** (`hook_ufunc.c`). `np.add`, `np.exp` and every other ufunc are objects of type `np.ufunc`, and like NumPy's functions they are called through a pointer inside the object (the `vectorcall` field of NumPy's `PyUFuncObject`). `ndarray`'s operators call the same objects: `a + b` calls `np.add`, `a > 0` `np.greater`, `x += y` `np.add` with `out=x`. The binding walks the `numpy` module's dictionary, not `dir()`, which would import NumPy's lazily loaded submodules, and points every ufunc with one or two inputs, one output and no core dimensions at its own function, provided the ufunc's pointer is still NumPy's. Ufuncs of other libraries, such as `scipy.special.expit`, and ufuncs made after `install()` are not touched. First it checks that NumPy's interface for fetching loops answers in the form the binding reads (a capsule named `numpy_1.24_ufunc_call_info`), and leaves the hook off if not.

The binding's function, the *lane*, takes a call whose operands are exact, contiguous, aligned arrays of one shape, a matrix and a row of it, or an array and a number, with at most 16,384 elements in the result. It asks NumPy once for each ufunc and kinds of operand which inner loop NumPy would run, through `ufunc._resolve_dtypes_and_context` and `ufunc._get_strided_loop`, the route numba takes, and keeps the answer in a table of 2,048 entries; a combination that finds no room takes the place of an older one, which is asked for again when next needed. From then on the lane allocates the output, or takes the one it was given, and calls that loop with the counts and strides NumPy would pass. A row against a matrix is repeated into a buffer, as NumPy's buffered iterator does, and only when NumPy too would make a single call of its loop. A floating-point flag raised by the loop goes to NumPy's own handler, `PyUFunc_GiveFloatingpointErrors`, so warnings and `np.errstate` behave as before. If a loop is replaced with `PyUFunc_ReplaceLoopBySignature` after the lane fetched it, by hotkernels' inner-loop hook or by anyone else, the lane sees on the next call that the ufunc's table holds another function, and asks NumPy again. Every other call goes to NumPy's pointer with its arguments untouched.

**bottleneck hook** (`hook_bottleneck.c`). bottleneck's `nanmean`, `nanstd`, `nanmin`, `nanmax` and `nanmedian` are C functions of its module `bottleneck.reduce`, objects of CPython's type `builtin_function_or_method`. For their calling convention (`METH_VARARGS | METH_KEYWORDS`) CPython leaves the object's call pointer empty and calls the type's `tp_call` with a tuple and a dictionary. The binding sets the pointer, so every call of the object, however a library found it, comes to the binding, and a call no kernel takes goes on to `tp_call` with the caller's arguments, which does not come back through the pointer. hotkernels never imports bottleneck. If `bottleneck.reduce` is already imported when `install()` runs, the hooks are applied then. If not, `install()` puts a finder at the front of `sys.meta_path` that finds nothing itself: when `bottleneck.reduce` is imported, it wraps the loader the other finders return, and the moment the module has run, it applies the five hooks, each with its self-test. Until then `report()` shows their rows as waiting.

## One call, several hooks

A call passed on by one hook can meet another below it, and the deeper hook makes its own checks. `np.argmax(x[::2])` is strided, so the function hook passes it on; NumPy's `np.argmax` copies the run and calls the type slot, which takes it at any length. `np.clip(x, lo, hi, out=y)` with `y` another array is passed on by the function hook, and by the method hook on `x.clip` that `np.clip` calls; NumPy then runs the `clip` ufunc, whose float32 or float64 loop takes it if `y` does not overlap `x`. `w -= b` on float64 meets the ufunc call hook, which takes it up to 16,384 elements; above that NumPy's `subtract` runs and calls its float64 loop, which on Apple Silicon is the inner-loop hook. `np.add.reduceat(x, starts)` on float64 meets the `reduceat` method hook, which finds that the binding replaced `add`'s float64 loop and calls NumPy's own loop once per run; no kernel serves it, so it is not counted, and a call whose additions raise a floating-point exception NumPy reports goes to NumPy, which warns.

| You write | Hooks it meets, in order | What serves it when the conditions hold |
|---|---|---|
| `np.argmax(x)`, `np.argmin(x)` | Function, then type slot | The `argmax` and `argmin` kernels |
| `x.argmax()`, `x.argmin()` | Method, then type slot | The same kernels |
| `np.argmax(m, axis=1)`, `m.argmax(axis=1)`, and `argmin` | Function or method, then type slot once per row | The kernels once per row, or a loop of the binding's for rows under 6 float64 or 9 float32 elements |
| `np.argmax(x, axis=0)`, `x.argmax(axis=0)` | Function or method, which pass it on, then type slot once per column | The same kernels, on columns of any length |
| `np.clip(x, lo, hi)`, `x.clip(lo, hi)` | Function or method, then the `clip` ufunc's inner loop | The `clip` kernels; on int64, a loop of the binding's |
| `np.round(x, d)`, `np.around(x, d)`, `x.round(d)` | Function, then method; or method | A loop of the binding's, `round_f64` |
| `np.median(x)` | Function | A loop of the binding's, `median_f64` |
| `np.nanmean(x)`, `np.nanvar(x)`, `np.nanstd(x)` | Function. A call of `np.nanstd` passed on meets the function hook of `np.nanvar`, which NumPy's `nanstd` calls, and NumPy's own code then meets the `sum` hook | `nanmean_f64`; `nanvar_f64`, and for `np.nanstd` its square root |
| `np.quantile(x, q)`, `np.percentile(x, q)` | Function | Loops of the binding's, `quantile_f64` and `percentile_f64`, the median's selection for many ranks |
| `np.nanargmax(x)` | Function. A call passed on, an array with a NaN, meets the `argmax` hooks, which NumPy's `nanargmax` calls on its copy | The `argmax` kernels, counted as `nanargmax_f32` and `nanargmax_f64` |
| `np.mean(x)` | Function | `sum_f64` and NumPy's division by the count, counted as `mean_f64` |
| `np.flatnonzero(m)` | Function. A call passed on meets the method hook of `nonzero`, which NumPy's `flatnonzero` calls on the raveled mask | The one-dimensional `nonzero` kernel, counted as `flatnonzero_bool` |
| `np.ix_(rows, cols)` | Function | A loop of the binding's, `ix_i64`, that reads the lists, and NumPy's own reshape |
| `x[mask]`, `x[mask] = v` | Indexing | The `compress` and `maskfill` kernels |
| `a[idx]`; `np.take(a, idx)`, `a.take(idx)` with an int64 index, on integers or floats of 4 or 8 bytes | Indexing; method | A loop of the binding's, `take_32` or `take_64` |
| `np.compress`, `np.extract`, `np.putmask`, `np.copyto(x, v, where=mask)` | Function | The same kernels |
| `x[idx] = v`, `x[idx] = s` | Indexing | Loops of the binding's, `scatter_f64` and `scatter_f32` |
| `np.put(x, idx, v)`, `x.put(idx, v)` | Method | The same loops |
| `np.nonzero(m)`, `m.nonzero()`, `np.argwhere(m)` | Method | `nonzero_from_bool`; `nonzero_2d_bool` |
| `np.where(mask)`, `np.where(mask, a, b)` | Function | The `nonzero` kernels; `where_f64`, `where_f32` |
| `m.any(axis=1)`, `m.any(axis=0)`; `np.any(m, axis=...)` | Method; function | `any_rows_bool`, `any_cols_bool` |
| `np.sum(x)`; `x.sum()` | Function; method | The `sum` kernels; on int64 arrays of up to 4,096 elements (65,536 on x86-64) a loop of the binding's, `sum_i64` |
| `np.sum(x, axis=...)`; `x.sum(axis=...)` on aligned C-ordered float32 or float64 arrays | Function; method | Loops of the binding's, `sum_rows_f64` and `sum_rows_f32` (reusing `sum_f64`/`sum_f32` for `inner == 1, mid >= 8`) |
| `np.mean(x, ...)`, `x.mean(...)`, `np.var(x, ...)`, `x.var(...)`, `np.std(x, ...)`, `x.std(...)` | Function; method | Loops of the binding's, `mean_f64`, `mean_f32`, `var_f64`, `var_f32`, `std_f64`, `std_f32` |
| `np.count_nonzero`, `np.bincount`, `np.histogram`, `np.isin`, `np.interp`, `np.unique` | Function | Each its own kernels |
| `np.cumsum(x)`, `x.cumsum()`, and with `out=` an array clear of `x` or, on int64, `x` itself | Method | The `cumsum` kernels |
| `x.astype(np.float32)` | Method | `cast_u8_f32`; from float64, on arrays of up to 1,024 elements (131,072 on x86-64), a loop of the binding's, `cast_f64_f32` |
| `x.astype(np.int64)` from int16, on arrays of up to 1,024 elements | Method | A loop of the binding's, `cast_i16_i64` |
| `np.searchsorted(a, v)`, `a.searchsorted(v)`, `np.digitize(x, bins)`, `pd.cut(x, bins)`, `pd.qcut(x, q)` | Method | The `searchsorted` kernels, one per side for each of float64, float32 and int64; for an array of at most 15 float64, 10 float32 or 12 int64 elements on Apple Silicon, or 20, 24 or 10 on x86-64, such as bin edges, loops of the binding's, `searchsorted_edges_f64`, `_f32` and `_i64`, which count the elements below each needle. A pandas `Index` of float64 as the needles, as `pd.cut` and `pd.qcut` pass it, is searched as the ndarray it holds |
| `np.argsort(x, kind="stable")`, `x.argsort(kind="stable")` | Method | The `argsort` kernels; for `datetime64` and `timedelta64` the `int64` one, counted as `argsort_datetime` and `argsort_timedelta` |
| `np.argsort(x)`, `x.argsort()`, `x.argsort(kind="quicksort")`, when no two elements of `x` are equal, on ARM64 | Method | The `argsort` kernels; counted as `argsort_default_f64` and the like, and `argsort_default_datetime` and `argsort_default_timedelta`. On x86-64 NumPy's |
| `np.sort(m, axis=1)` | Function; if it passes the call on, NumPy copies `m` and calls the copy's `sort`: method | Loops of the binding's, `sort_rows_f64` and `sort_rows_i64`, for rows of 1 to 16 elements |
| `m.sort(axis=1)`; `np.argsort(m, axis=1)`, `m.argsort(axis=1)` | Method | The same loops; `argsort_rows_f64` and `argsort_rows_i64` |
| `np.sort(x, kind="stable")` on a one-dimensional `x` | Function; if it passes the call on, NumPy copies `x` and calls the copy's `sort`: method | The `argsort` kernels, the elements moved through their answer; counted as `sort_stable_f64` and the like |
| `x.sort(kind="stable")`; `np.sort(m, axis=None, kind="stable")`, which NumPy flattens into a copy first | Method | The same |
| `np.lexsort(keys)` | Type slot, once per key | The `argsort` kernels, on each key gathered through the order the keys before it left; counted as `lexsort_f64` and the like |
| `np.maximum.accumulate(x)`, `np.fmax.accumulate(x)`, `np.fmax.reduceat(x, starts)`, `np.fmin.reduceat(x, starts)`, `np.maximum.reduceat(x, starts)`, `np.minimum.reduceat(x, starts)` | Method of the ufunc type | `cummax_i64`, `cummax_f64`, `cumfmax_f64`, `fmax_reduce_f64`, `fmax_reduce_f32`, `fmin_reduce_f64`, `fmin_reduce_f32`, `maximum_reduce_f64`, `minimum_reduce_f64` |
| `np.add.reduceat(x, starts)`, and `subtract`, `multiply`, `divide` and `remainder` | Method of the ufunc type | NumPy's own loop of the ufunc, which the inner-loop hook replaced, called once per run; not counted |
| `a.cumsum(axis=0)`, `a.cumprod(axis=0)`, `np.add.accumulate(a)` and the rest down the columns of a matrix | Method: `cumsum`'s, or the ufunc type's `accumulate` | Loops of the binding's, `cumsum_rows_f64` and three more |
| `a + b`, `a * 2.0`, `a > 0`, `-a`, `np.exp(a)`, `x += y`, every NumPy ufunc with one or two inputs | Ufunc call | NumPy's own inner loop, called directly |
| `w -= b`, `w += b` on float64 or float32 | Ufunc call, then the inner loop of `subtract` or `add` | NumPy's loop up to 16,384 elements; from 131,072 float64 or 65,536 float32 elements, a loop of the binding's |
| `x % 180.0`, `np.remainder(x, c)`, `np.mod(x, c)`, `x %= c` on float64 | Ufunc call, then the inner loop of `remainder` | The binding's loop `remainder_f64` at every size: called by the lane as NumPy's float64 loop up to 16,384 elements, and by NumPy above |
| `np.arctan2(y, x)` and `out=` spellings on float64 | Ufunc call, then the inner loop of `arctan2` (Apple Silicon by default; both platforms with `inexact=True`) | The `atan2_f64` kernel (or `atan2_inexact_f64` with `inexact=True`) at every size, when the output is an input or shares no byte with them: called by the lane as NumPy's float64 loop up to 16,384 elements, and by NumPy above; strided operands and a number for `y` or `x` are gathered into blocks of 256 first |
| `np.cos(x)`, `np.sin(x)`, `np.exp(x)`, `np.cbrt(x)` and `out=` spellings on float64 | Ufunc call, then the inner loop of `cos`, `sin`, `exp` or `cbrt` (`inexact=True` only) | The `cos_inexact_f64`, `sin_inexact_f64`, `exp_inexact_f64` or `cbrt_inexact_f64` kernel at every size, when the output is `x` or shares no byte with it: called by the lane up to 16,384 elements, and by NumPy above; strided inputs and broadcast scalars are gathered into blocks of 256 first |
| `np.power(x, y)`, `x ** y` and `out=` spellings on float64 | Ufunc call, then the inner loop of `power` (`inexact=True` only) | `pow_int_inexact_f64` for exact scalar integer exponents in `[-16, -2]` and `[2, 16]`, or `pow_inexact_f64` for other scalar or array exponents (`-1`, `0`, `0.5`, `1` stay with NumPy), when the output is an input or shares no byte with them; strided and broadcast operands are gathered into blocks of 256 |
| `w *= 0.9`, `w /= s`, `w *= b`, `w /= b` on float64 | Ufunc call, then the inner loop of `multiply` or `divide` | NumPy's loop up to 16,384 elements; from 131,072, a loop of the binding's |
| `x < y`, `x < 0.5`, `x == y`, `x != 0.5` and the other comparisons on float64 | Ufunc call, then the inner loop of `less`, `greater`, `equal` or the rest (Apple Silicon) | A loop of the binding's at every size, `less_f64` and five more: up to 16,384 elements the lane calls it as the loop NumPy would, above that NumPy does |
| `bn.nanmean`, `bn.nanstd`, `bn.nanmin`, `bn.nanmax` | bottleneck | A `*_cols_f64` kernel when the kept axis is contiguous, a `*_rows_f64` kernel when the reduced one is, a `*_all_f64` kernel for `axis=None` or a one-dimensional array |
| `bn.nanmedian(a)` | bottleneck | A loop of the binding's, `nanmedian_f64`: the median's selection over the numbers |
| `rng.standard_normal(size)` | function (`hook_random.c`) | Loops of the binding's, `standard_normal_f64` and `standard_normal_f32`: fused 4-way jump-ahead PCG64 + SIMD Ziggurat, exact bit stream and state |
| `rng.normal(loc, scale, size)` | function (`hook_random.c`) | A loop of the binding's, `normal_f64`: fused 4-way jump-ahead PCG64 + SIMD Ziggurat + affine transform, exact bit stream and state |
| `rng.uniform(low, high, size)` | function (`hook_random.c`) | A loop of the binding's, `uniform_f64`: 4-way jump-ahead PCG64 uniform + affine transform, exact bit stream and state |
| `rng.standard_exponential(size)` | function (`hook_random.c`) | Loops of the binding's, `standard_exponential_f64` and `standard_exponential_f32`: 4-way jump-ahead PCG64 + SIMD exponential Ziggurat, exact bit stream and state |
| `rng.exponential(scale, size)` | function (`hook_random.c`) | A loop of the binding's, `exponential_f64`: the same, times the scale, exact bit stream and state |
| `rng.integers(low, high, size)`, and `rng.choice(a, size)` through it | function (`hook_random.c`) | Loops of the binding's, `integers_i64` to `integers_i8`, `integers_u64` to `integers_u8` and `integers_bool`: 4-way jump-ahead PCG64 + SIMD multiplication with rejection, NumPy's values and state |
| `rng.random(size)` | function (`hook_random.c`) | Loops of the binding's, `random_f64` and `random_f32`: 4-way jump-ahead PCG64 uniform `[0, 1)`, exact bit stream and state |
| `np.random.rand(n)`, and `np.random.random(size)` | function (`hook_random.c`) | A loop of the binding's, `legacy_random_sample_f64`: vector MT19937, NumPy's values and `get_state()` |
| `np.random.randn(n)`, and `np.random.standard_normal(size)` | function (`hook_random.c`) | A loop of the binding's, `legacy_standard_normal_f64`: vector MT19937 and polar method, with the C library's own `log`, NumPy's values and `get_state()` |

Which element types and arguments each one takes is in [the table of Get started]([[ root ]]start/#what-gets-faster), and with every condition the binding tests in [Which hook serves which kernel](https://github.com/sofeikov/hotkernels/blob/main/docs/delivery-design.md#which-hook-serves-which-kernel), in the design of the binding. Try it here. The figure below encodes the binding's rules: the hooks a call meets, the checks each one makes, and what serves it.

<figure class="widget">
<div data-widget="router"></div>
<figcaption>Pick a NumPy statement and describe the array. The figure shows each hook the call reaches, the checks it makes, and whether a kernel, a loop of the binding's, NumPy's own loop called directly, or NumPy's own code runs. Try a strided array, another element type, a subclass, or 16 elements instead of a million.</figcaption>
</figure>

## The rule that keeps it safe

A hook has one job: decide, very quickly, whether this exact call is one a kernel handles. The binding follows a rule that makes the decision easy to reason about:

> The binding never converts an argument, except exactly as NumPy's own code for the call converts it, and never raises an error of its own. A call either meets a kernel's conditions exactly as it stands, or goes to NumPy with the caller's own arguments (`np.interp`, whose arguments may be converted by then, passes on the converted ones).

So there is no "close enough". An array of float32 where the kernel wants float64 is not converted; it goes to NumPy. There are two exceptions. The first is NumPy's own: `np.interp` converts all three of its arguments to float64 before it does anything else, so the binding makes that same conversion, with the same NumPy function, and gives the kernel exactly the float64 values NumPy's loop would have read. That conversion can run Python code, the handler of a floating-point error, which may change another argument; so the binding converts them in NumPy's order, and then uses of each what NumPy uses, its memory and its number of elements as they are after the last conversion. Integer positions with float32 samples, the usual resampling call, are served that way ([interp-types-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/interp-types-design.md)). A second exception is one object of one library: `pd.cut` and `pd.qcut` pass the values to `np.searchsorted` as a pandas `Index`. When the object is exactly `pandas.Index` and its own `__array__` returns the contiguous float64 ndarray it holds, over the same memory, the binding searches that ndarray. Nothing is converted or copied: it is the ndarray NumPy's own conversion of the `Index` would find. Every other object, a subclass of `Index` or an `__array__` that copies included, goes to NumPy ([searchsorted-index-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/searchsorted-index-design.md)). An unusual keyword is not interpreted; it goes to NumPy. Every error message and warning a user ever sees is NumPy's own, because every call that could produce one was passed along untouched. The conditions, shared by the function, method, indexing, ufunc call and bottleneck hooks:

- The array's type is exactly `ndarray`, not a subclass.
- Its element type is exactly the kernel's, in native byte order.
- It is contiguous. Alignment is not required, except by the ufunc call hook, which calls the loops NumPy itself uses for aligned data.
- It has at least the kernel's minimum length.
- Every argument the kernel does not implement is absent or at its default.
- Scalars are inside the domain the kernel was verified on: for `clip`, `lo <= hi`.
- An output the caller supplies is writable and does not overlap an input.

The two deep hooks need almost none of this. By the time NumPy calls an inner loop or a type slot, it has settled the element type and described the memory layout in the arguments. A strided call simply shows up with a step that is not the element size, and is handed back.

## What a detour costs

The indexing hook sits on *every* index operation on *every* array in the process: `x[3]`, `x[1:5]`, all of them. If it cost 20 ns, hotkernels would make most NumPy programs slower. So this is the number the whole delivery design is judged by:

| Call that reaches a hook and is left to NumPy | Plain NumPy | With hotkernels | Difference |
|---|---|---|---|
| `x[3]` | 60.3 ns | 60.8 ns | +0.5 ns |
| `x[1:5]` | 88.8 ns | 89.4 ns | +0.6 ns |
| `x.astype(np.float64)`, uint8, 16 elements | 198 ns | 201 ns | +3 ns |
| `np.clip(x[::2], -0.5, 0.5)`, 16 elements | 1.24 µs | 1.26 µs | within noise |
| `np.sum(x)`, int32, 16 elements | 1.24 µs | 1.25 µs | +1% |

**About a nanosecond.** The ufunc call hook's detour is longer, 3 to 4 ns, because its first tests look at every operand; it is paid on calls of 250 ns and more. Getting there took the same kind of measured iteration as the kernels, and three findings from it are instructive:

- **Keep the rare work out of line.** The compiler had folded the code for *taking* a kernel into the hook, so every index operation saved twelve registers and reserved a scratch buffer before its first test: 2 to 4 ns on every `x[3]`. Forcing that code into a separate function leaves the indexing hook at nine instructions: is the index an array? No: jump to NumPy.
- **An atomic counter was too expensive.** `report()` counts calls. A properly atomic increment cost more than the rest of a fallback put together. The counters are updated with a plain load and store; two threads counting at the same instant can lose a count, which is acceptable for statistics.
- **Test the cheap, decisive thing first.** `np.cumsum` on a float array once spent about 60 ns comparing keyword names before discovering it had no kernel for that element type. Checking the array first fixed it.

## The other fixed cost: NumPy's own

A deep hook delivers the kernel but does nothing about what happens above it. Through the type slot alone, `np.argmax` on 16 elements still costs about 560 ns, nearly all of it NumPy's Python-level wrapper. That is why `argmax` has three hooks: the type slot for everything, and the function and method hooks, which can answer a simple call before the wrapper runs.

| `np.argmax(x)`, 16 float32 elements | Time |
|---|---|
| Plain NumPy | 527 ns |
| With hotkernels | 37.0 ns |

A 14x speedup on 16 elements has almost nothing to do with assembly: the loop is 2 ns either way. It is the wrapper being skipped. The same effect makes `np.sum` on 16 bytes 32x faster.

`np.clip` shows both halves. Its kernel was first reached only through the clip ufunc's inner loop, beneath `np.clip`'s Python wrapper, `x.clip`, NumPy's `_methods._clip` and the ufunc machinery: on 16 elements it gained nothing (1.00x), at a million elements 5x to 11x. A function hook on `np.clip` and a method hook on `x.clip` now call the kernel before any of that runs, and 16 elements take about 140 ns instead of 1.5 µs. They take only the calls whose result they can reproduce without the machinery: bounds that are plain numbers, or NumPy scalars of the array's own type, so that the result keeps the element type NumPy would give it, and no `out`. Anything else goes on to the ufunc, where the loop hook still serves it. The gradient-clipping idiom, `np.clip(g, -5, 5, out=g)`, was at first left to NumPy, because the ARM64 kernels are wrong when their output is their input; on x86-64 the kernels are checked in place and run directly on the array at every size, and on ARM64 the function, method and loop hooks clip through a buffer of the binding's so the kernel never sees overlapping buffers. On int64, which has no kernel, the same two hooks run a plain C loop of the binding's own for arrays of up to 4,096 elements: on 16 elements 117 ns instead of 1.8 µs, measured on x86-64. Above that size NumPy's own loop is as good, and the call is NumPy's. `np.round` on float64 is served the same way, by function hooks on `np.round` and `np.around` and a method hook on `x.round`: a loop that multiplies, rounds and divides as NumPy's three passes do, on arrays of up to 4,096 elements. `np.median`, a Python function in NumPy that partitions a copy and takes a mean, is answered on float64 arrays of up to 64 elements by sorting a copy on the stack, and on longer ones by finding the middle elements from the bits of the numbers ([Get started]([[ root ]]start/#things-worth-knowing)); `np.quantile` and `np.percentile`, Python functions too, are answered by the same selection for every quantile at once, followed by NumPy's own interpolation in NumPy's order, and bottleneck's `nanmedian` of a whole array by the same selection over its numbers. One more family of loops is there for another reason: an accumulation down the columns of a float64 matrix (`a.cumprod(axis=0)`, `np.fmax.accumulate(a, axis=0)`) reaches the ufunc's `accumulate` method, where NumPy walks one column at a time with a row between elements. A loop of the binding computes the same operation on the same operands a row at a time, about 7x to 10x faster at 253 × 4,789 on an Apple M1 Pro, and hands a sum or product to NumPy at the row where it first meets a NaN or a floating-point flag, so that every warning stays NumPy's. One loop of the binding's own is there for a different reason: on Apple Silicon, `w -= b` and `w += b` on float64 arrays of 131,072 elements (1 MB) or more go through the inner loops of `subtract` and `add` to a loop that prefetches the output for a store. After Accelerate has multiplied by a large matrix on several cores, updating that matrix in place costs NumPy's loop up to 15 times its usual time, and this loop removes the cost; everywhere else it runs at NumPy's speed. [The gradient-step findings](https://github.com/sofeikov/hotkernels/blob/main/docs/gradient-step-findings.md) have the measurements.

The same is true of everything that is not a hooked function: `a + b` on 16 float64 elements costs about 250 ns, `a * 2.0` 400 ns and `a > 0` 500 ns, while the loops take a few. The ufunc call hook, on the call pointer inside each of NumPy's ufunc objects, which every operator of an array calls through, takes that out without a kernel of its own: it calls the inner loop NumPy would have run, directly ([Each hook, exactly](#each-hook-exactly)). The result is NumPy's by construction, and floating-point flags go to NumPy's own handler, so warnings and `np.errstate` are unchanged. It makes small elementwise calls 1.6x to 3.8x faster ([ufunc-lane-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/ufunc-lane-design.md)). What it cannot remove is NumPy's allocation of the result: 83 ns of the lane's 125 ns on 16 elements, spent on the memory handler's context variable, a capsule lookup and `tracemalloc`, none of which a binding can skip without bypassing a handler the user may have set.

There was a mirror-image case. The type slot used to take the interpreter lock (see below), which cost about 40 ns per call, more than the kernel saved on a short array, so that hook left runs under 128 elements to NumPy. Since the kernels became safe against a concurrent writer it runs without the lock and takes runs of any length, 1.2x to 2.9x faster than NumPy's own loop on runs of 4 to 256 elements. `x.argmax()` on a short contiguous array is still served by the method hook above it: 55 ns against NumPy's 172 ns at 16 elements. Where a hook cannot win, it stands aside: the exit criterion was that no entry point is slower than NumPy at any size measured.

## Scratch output and the cost of allocation

Chapter 5 left a debt. The mask kernels store more than they keep, so they need an output buffer with room for all $n$ elements, of which the tail ends up holding rubbish. NumPy, by contrast, counts the selected elements first and allocates exactly that many.

The binding pays the debt like this:

```mermaid What happens on x[mask] once hotkernels is installed. The kernel never sees memory the caller owns, and the caller never sees the scratch tail.
sequenceDiagram
  participant P as Python
  participant H as Indexing hook
  participant K as compress_f64
  participant N as NumPy
  P->>H: x[mask]
  H->>H: is the index a boolean ndarray?
  alt not a mask, or conditions not met
    H->>N: original function, same arguments
    N-->>P: result
  else plain contiguous float64 and a mask of the same shape
    H->>H: count the non-zero bytes in the mask
    H->>N: new array of exactly count elements
    loop pieces of 2,048 elements
      H->>K: x and mask of the piece, the room left in the result
      K-->>H: count of the piece (or HK_KERNEL_DECLINED on a byte > 1)
    end
    Note over H,K: near the end, where less room is left than a piece, the piece goes to a buffer on the stack and its few elements are copied in
    H-->>P: result
  end
```

The kernel's spec lets it store anywhere in room for all $n$ elements, so it can never be handed the result for the whole array: its last stores would run past the end. It can be handed a piece of the array whose room fits what is left of the result, and whatever it stores past the piece's own count is overwritten by the next piece. `np.nonzero` works the same way, with each piece as long as the room the pieces before it left: half the mask first when half of it is True, then a quarter, and so on. Its indices must be the array's, not the piece's. The kernel that serves it, `nonzero_from_bool`, is told where its piece starts and writes them so, with no second pass over them ([nonzero-from-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/nonzero-from-design.md)).

The binding did not always work like this. It used to give the kernel a buffer of $n$ elements and copy the selected ones into a new array; shrinking the big buffer in place was slower still (555 µs against 301 µs at a million elements, half selected). The buffer, the copy and the mask scan then took about a third of the gain: from Python `x[mask]` on float32 was 31.0x faster than NumPy where the kernel alone is 41.7x ([issue 20](https://github.com/sofeikov/hotkernels/issues/20)). Counting into the result keeps most of it. On the Apple M1 Pro at a million elements, under load (load average 18 to 32, so the judge was run beside it):

| Statement | From Python, before | From Python, now | Kernel alone (judge) |
|---|---|---|---|
| `x[mask]`, float32, half selected | 30.3x | 36.9x | 40.4x |
| `x[mask]`, int32 (the float32 kernel), few selected | 13.8x | 13.9x | 16.3x |
| `x[mask]`, float64, half selected | 16.6x | 21.2x | 19.8x |
| `x[mask]`, float64, few selected | 9.0x | 9.5x | 9.3x |
| `np.nonzero(mask)`, half selected | 3.30x | 3.74x | 5.19x |
| `np.nonzero(mask)`, few selected | 13.2x | 12.6x | 19.2x |

Two things were taken further later ([nonzero-from-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/nonzero-from-design.md)). The scan of the mask, which checks it and counts it in one pass, is NEON on ARM64: 12 µs a million bytes, where the C took 16. And `np.nonzero` lost its second pass over the indices, about a fifth of its time with half True on ARM64 and an eighth on x86-64, to a kernel that is told where its piece starts. Measured the same way, at a load average of about 57, `np.nonzero(mask)` on ARM64 went to 4.64x against the kernel's 5.22x with half selected and to 14.8x against 19.5x with few, and `x[mask]` on float32 to 37.6x against 41.2x. On the Intel Core i5-14600KF `np.nonzero(mask)` on a million bytes went from 186 µs to 155 µs with half True, against the kernel's 142 µs, and from 57.4 µs to 48.9 µs with 5%, against 37.0 µs.

What remains is the scan. Against a kernel of 48 to 100 µs, as with few elements selected, it is the gap: at a load average of about 7.5, `x[mask]` on 32-bit elements with few selected kept 85% of the kernel's speed and `np.nonzero` 79%, where with half selected every statement is within about 10%. It is the read of a million mask bytes from the second-level cache, not the check: a count with no check costs the same 12 µs ([selection-count-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/selection-count-design.md)). The count is what sizes the result, so it stays even where the check could go: without it the result would be allocated at $n$ and shrunk, and a large block shrunk on macOS makes the next allocation of that size pay its page faults again. NumPy counts first too, but the judge times the kernel alone. Running a kernel whole into an exact result, with a promise from the kernel to store only a few elements past its count, was as fast as the pieces and is not safe: the lock is released around the kernel, and another thread setting mask bytes after the count would make it store past the end of the result.

The mask count used to double as a cleanliness check for a reason nobody expected. A NumPy boolean array is supposed to hold bytes of 0 or 1, but nothing stops one holding a 2 (through a view of other data, for instance). The ARM64 selection kernels advance their output pointer by the mask bytes as numbers; a 2 would make them count past the buffer's capacity and write outside it. The judge now generates `dirty_*` masks for every boolean input: `maskfill_*`, `where_*`, `cumsum_bool`, `any_rows_bool`, `compress_u8` and `compress_i16` accept any non-zero byte as True directly, while `compress_f32`, `compress_f64` and the `nonzero_*` kernels detect any byte above 1 inside their own pass on ARM64 and return `HK_KERNEL_DECLINED` so the binding hands the call to NumPy without a separate cleanliness pre-pass (or its TOCTTOU window).

## The contract gaps

That mask byte issue is one of several places where binding the kernels to real calls exposed an input on which a kernel is wrong or unsafe and its spec did not say so. The judge now covers mask bytes above 1, signalling NaNs, non-finite sums, and in-place aliasing directly ([decline-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/decline-design.md)), so most of these are handled inside the kernels themselves; the remaining binding checks are for what a kernel does not read or cannot unwind.

| Input | What the kernel would do | How it is handled |
|---|---|---|
| A mask byte other than 0 or 1 | On ARM64, `compress_f32`/`f64` and `nonzero_*` used to count past the buffer | Judge tests `dirty_*` on every bool input. `maskfill_*`, `where_*`, `cumsum_bool`, `any_rows_bool`, `compress_u8` and `compress_i16` accept any non-zero byte; `compress_f32`/`f64` and `nonzero_*` decline inside the kernel on ARM64 (accept on x86-64) |
| `np.clip(x, 0, 1, out=x)`: output is the input | Wrong on ARM64 on some data: a `-0.0` or a signalling NaN is changed before it is read again | On x86-64, `clip_f32` and `clip_f64` declare `alias="x"` and run directly in place at every size; on ARM64, the binding copies 4 KB at a time to a stack buffer and clips the copy back into place |
| `np.cumsum(x, out=o)` where `o` is `x`, or overlaps it in part | Float: wrong on some data, a stretch of `x` is summed again after its outputs were stored over it; and an output dropped for a floating-point flag could not be computed again from `x`. int64: right when `o` is exactly `x`, since each element is loaded before the store that overwrites it | Takes `o` that is clear of `x`, and for int64 `x` itself; sends float `out=x` and every partial overlap to NumPy |
| Another thread writes the array during `argmax` | Reads it twice; used to risk reading past the end | Both passes are now bounded on both architectures; the type-slot hook runs without the lock |
| A histogram range whose bin edges are not strictly increasing | Returns counts where NumPy raises an error | Builds the edges first, as NumPy does; sends the call to NumPy if they are not increasing |
| `clip` bounds that are arrays, reversed, or NaN | Matches only NumPy's scalar, ordered case | Takes the kernel for ordered scalar bounds only |
| Another thread or process writes the array during a call | On ARM64, `bincount_i16` checked its elements and then read them again as indices, `interp_f64` could look before the start of its tables, and `maskfill_*` undid writes to unselected elements | Nothing to do: each kernel now stays inside its buffers whatever is written meanwhile, and no unselected element is written ([issue 674](https://github.com/sofeikov/hotkernels/issues/674)) |
| A floating-point error handler (`np.seterrcall`) resizes the array, or changes its type, while `np.histogram` works out its edges or `np.interp` converts its arguments | Read past the end of the array, or read it as another type | `np.histogram` takes the range and the counts from a view made first, as NumPy does, and sends the call to NumPy if the array no longer has that memory; `np.interp` converts in NumPy's order and reads the lengths after the last conversion ([issue 674](https://github.com/sofeikov/hotkernels/issues/674)) |
| A NaN among the sample points of `np.interp` | Read before the start of its buffers, or return something other than NumPy | Reads the sample points once (the kernel's binary search reads only a few dozen points and cannot see the rest); sends the call to NumPy. Only worth doing up to 64 sample points per query |
| Floating-point status flags left set by a kernel | NumPy would turn them into spurious warnings | Clears them after `clip`, `accumulate` and `reduceat`; for float `cumsum`, discards the kernel's output if any flag was raised and lets NumPy compute and warn |
| A float32 or float64 sum whose array is not aligned to its elements' size | Add in NumPy's pairwise order, where NumPy copies such an array in blocks of 8,192 elements and adds the blocks' sums one after another | Sends the call to NumPy |
| A float32 or float64 sum that is not finite | Return a NaN whose bits depend on which operand of an addition came first, and no overflow warning | `sum_f32` and `sum_f64` declare `Declines` on non-finite sums and return `HK_KERNEL_DECLINED`; the binding lets NumPy compute and warn |
| A signalling NaN in `fmax`/`fmin`/`maximum`/`minimum` reduce or accumulate | NumPy's answer depends on the loop and position | All eight kernels declare `Declines` on signalling NaNs and detect them in-pass (`FPSR.IOC`/NEON on ARM64, AVX2 on x86-64), returning `HK_KERNEL_DECLINED` with no pre-pass |

The lesson generalises: a function verified in isolation is verified *on the inputs its tests can express*. Integrating it into NumPy exposed the gaps, and widening the specs and adding `Declines` brought those cases back under the judge where they belong.

## Threads

NumPy releases Python's interpreter lock around long loops so that other threads can run. The binding follows NumPy's lead, with one exception that a kernel property described earlier calls for:

- **Inner loop** (`clip`, `add`, `subtract`, `multiply`, `divide`, `remainder`, `arctan2`, and under `inexact=True` `cos`, `sin`, `exp` and `cbrt`, plus on Apple Silicon the six float64 comparisons): the loop runs wherever NumPy's loop ran, lock held or released as NumPy decided.
- **Function, method, indexing and bottleneck hooks**: release the lock above 8,192 elements, as a kernel is a pure function touching no Python object.
- **Random hooks**: hold the lock of the bit generator during the draw, as NumPy does, so that threads can share a generator, and release the interpreter lock for every draw of 256 elements or more.
- **Ufunc call hook**: releases the lock around NumPy's loop above 500 elements, the threshold NumPy itself uses. A loop that needs the Python API is not taken at all.
- **Type slot (`argmax`)**: runs where NumPy's loop ran, without the lock. It used to take the lock back, while the kernels, which read the array twice, were not safe against a concurrent writer. Both looks are bounded now, on both architectures.
- **Type slot (`argsort`, for `np.lexsort`)**: runs without the lock too, which NumPy released around the sorts. It gathers each key into memory of its own before the kernel reads it, so a thread writing the key meanwhile cannot send the kernel outside its buffers.
- **Scattering**, `x[idx] = v` and `np.put`, releases the lock above 8,192 positions too, and so tests each position again as it writes it: another thread could change the index after it was read whole. A position out of range then stops the loop and sends the call to NumPy; nothing is ever written outside the array.
- **Masked assignment on ARM64**, the exception, written as `x[mask] = v`, `np.putmask` or `np.copyto(..., where=mask)`: keeps the lock. The kernels there once [wrote unselected elements back]([[ root ]]report/selection/#masked-assignment-write-only-what-you-change) with their own bits, and the lock kept other Python threads out meanwhile. They no longer do, so the lock is not needed for that any more; it is still held. That blocks other Python threads for about 0.2 ms per million elements. On x86-64 masked assignment releases the lock above 8,192 elements, as the other hooks do. No kernel on either architecture writes an element the mask does not select.

When `threads > 1` is enabled via `install(threads=...)`, `HOTKERNELS_THREADS`, or `set_threads(...)`, compute-bound eager hooks dispatch independent chunks across the shared persistent POSIX worker pool in `hotkernels._pool`, the same pool used by `hotkernels._fused`. Each worker runs without the interpreter lock, clears and records its own hardware floating-point status flags (`fpsr` on ARM64, `mxcsr` on x86-64), and the calling thread OR-reduces those flags back with any pre-existing status bits. At `threads=1`, the dispatch check is one relaxed atomic load with no pool call. `rng.random` and `rng.uniform` are split too, although each number follows from the one before it: PCG64 can jump any number of steps ahead in about 0.1 µs, so each thread starts at its own place in the one stream, and the draw and the generator's state afterwards do not depend on `threads`. See [eager-multicore-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/eager-multicore-design.md).

Free-threaded Python, which has no such lock, is not supported: `install()` does nothing there and says why.

## Installing is a test

Five of the seven kinds of hook depend on the layout of objects that NumPy, CPython or bottleneck never promised to keep: the function, method, indexing, ufunc call and bottleneck hooks. A future release could route a call differently, and a hook would silently stop firing, or worse, fire for something else. So installation does not trust itself.

```mermaid How install() applies one hook. A hook that cannot demonstrate that it works is removed again, and NumPy is left as it was for that operation.
sequenceDiagram
  participant U as install()
  participant B as Binding
  participant N as NumPy
  U->>N: small public calls, before any hook is applied
  N-->>U: NumPy's own answers
  U->>B: apply hook, remember the pointer it replaced
  U->>N: the same calls again
  N->>B: (the call reaches the hook, if the hook works)
  B-->>U: result
  alt the kernel's counter moved and every answer is NumPy's, in every detail
    U->>U: keep the hook
  else counter did not move, or an answer differs
    U->>B: put the original pointer back
    U->>U: record why, for report()
  end
```

Each hook goes in one at a time and proves itself with real calls through NumPy's public interface, made once before any hook is applied and once after. If the kernel's counter did not move, or an answer differs from NumPy's own, the hook is removed and `report()` says so. The answers are compared as the differential test below compares them: Python type, element type, shape, flags and bytes, so a result that is a Python `int` where NumPy's is `np.intp`, or `+0.0` where NumPy's is `-0.0`, counts as different. The probes' inputs hold a negative zero wherever the operation can return one. The failure mode of a NumPy that routes a call differently, or answers it differently in such a detail, is therefore "that operation is not accelerated", never "that operation is wrong". It costs about 0.6 ms of the 6.4 ms `install()` takes on an Apple M1 Pro.

The self-test did not always compare in full. NumPy 2.0 makes every zero `np.clip` returns +0.0, where later releases and the kernel keep its sign; before 2.3, `np.count_nonzero(x)` returns a Python `int` where later releases and the binding return `np.intp`. On those releases every hook passed the self-test of the time, which compared values alone, and stayed in place. The differential test below found both, run against each NumPy 2 release, and the package now requires NumPy 2.3 and refuses an older one. Continuous integration runs that test against the oldest NumPy the package claims and the newest on PyPI. A probe sees only its own inputs, so the differential test remains the wider guard.

One self-test checks the machine as well as the routing. The `np.arctan2` kernel reproduces macOS's C library `atan2`, which NumPy's loop calls, and is exact only beside that library; another macOS could ship another `atan2`. Its self-test is 7,232 points chosen where a change of algorithm would show first: the bounds of the library's paths and scalings, every magnitude, zeros, infinities and NaNs. Changing one of the kernel's constants by 2^16 units in its last place, in the vector path or only in its scalar routine, makes the hook fail its self-test and leaves `np.arctan2` to NumPy; a change in the last bit of one result in a million is beyond it, and is what the judge's comparison over the whole float range is for ([atan2-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/atan2-design.md)).

`uninstall()` restores the pointers in reverse order, and only a pointer that is still the one hotkernels put there. If something else has patched the same place since, it is left alone and reported. When `install(replay=True)` enabled PEP 523 replay, `uninstall()` also restores CPython's previous frame evaluator.

A hook that fails to apply or to prove itself is logged as a warning on the `hotkernels` logger and listed under the hooks that are not in place in `report()`. Calling `install()` again with the same arguments does nothing. With other arguments, `install(inexact=True)` after `install()` for instance, it removes every hook and applies them all again, and the counts in `report()` start again. Each hook's self-test runs once per process, and `ufunc.call` retains its calibrated call sites across `uninstall()` and `install()`, so re-entering `enabled()` only re-applies pointers. Overlapping `with hotkernels.enabled(...)` blocks (across threads, asyncio tasks, or generators) keep hotkernels installed until every open block leaves, then restore the top-level `install()` configuration or uninstall.

`report()` counts what the hooks did. `hotkernels.profile()` says why. Every place where a hook declines a call is written `HK_DECLINE(...)` in the binding's source, and while a profile runs it notes its file and line on the calling thread; when the hook then counts the call, the places go with it. A ufunc call that the lane hands on to NumPy, whose loop for the type is hooked as `np.arctan2`'s is, gets that loop's outcome: taken, if its kernel ran. The build turns each place into the condition written there, so a call left to NumPy is reported with the test it failed, such as `try_interp: points / INTERP_MAX_POINTS_PER_QUERY > queries`, whatever spelling reached the hook: `x[mask]` and `a + b` too. Python's `sys.monitoring` supplies the calls that reach no hook. When no profile runs, the note is one load and a branch not taken; the [profile's design](https://github.com/sofeikov/hotkernels/blob/main/docs/profile-design.md) has the measurements.

## Testing the binding

The judge proves a kernel right as a native function. It says nothing about the code between NumPy and the kernel, and that code decides, on every call, whether a kernel's conditions hold. A wrong check there is a wrong answer in someone's program. It has its own test.

**A differential test of calls, not of kernels.** Each case is a Python statement. It is run on plain NumPy and again with hotkernels installed, and the two must agree in result type, element type, shape and bytes; in the exception raised; in the warnings issued; and in leaving the inputs unchanged. The cases are a cross product per entry point:

| Dimension | Values |
|---|---|
| Element types | The kernel's, and its neighbours |
| Shapes | 0-d, empty, one element, 1-D, 2-D |
| Layouts | Contiguous, strided, reversed, misaligned, read-only, Fortran order, other byte order |
| Array kinds | `ndarray`, a subclass, a masked array, a memory map, a list |
| Spellings | Positional, keyword, `out=`, `axis=`, method and function forms |
| Values | The judge's value classes: NaN, infinities, signed zeros, ties |

That is **781,633 calls over the 70 hooked NumPy operations, bottleneck's five functions and three of `scipy.special`** on ARM64, and 781,780 on x86-64, where two of the binding's short-array loops take larger arrays and are checked either side of their limits (96,734 over 15 when the first kernels were bound), and all agree. About an eighth of them, 102,317, are elementwise ufunc calls for the ufunc call hook.

**Each case also states whether a kernel should have run**, and the counters are checked against it. Without that, a check that quietly stopped matching would pass every comparison, since NumPy's fallback is always right, while delivering nothing.

**NumPy's own test suite**, run once on plain NumPy and once with the kernels installed, gives the same outcome for each of its **48,659 tests** (NumPy 2.5.5 on x86-64, with every exact kernel and loop installed). This is the broadest evidence available for "never break anything", and it cost nothing to write. CI runs it on both platforms for every pull request that changes more than documentation, and for every release wheel.

The test earned its keep while it was being written. It found two defects in the binding: `np.count_nonzero` returned a Python `int` where NumPy returns `np.intp`, and `np.histogram` issued NumPy's overflow warnings twice for a range wider than a double can hold. Neither was a wrong number. Both were differences a user's code could have observed.

**Memory, checked twice.** The differential test sees results only: a wrong length passed to a correct kernel, or a loop of the binding that reads past an array, would pass it whenever the result came out right. So the same cases run twice more in continuous integration, on the x86-64 runner:

- **With guard pages**, as the judge runs a kernel. `delivery check --guard-pages` replaces NumPy's allocator for array data (NumPy allows it: NEP 49) with one that ends every array exactly at an inaccessible page. A kernel, assembly or C, or a loop of the binding that touches one byte past an array crashes the run. This is the one test that catches a wrong length handed to a correct assembly kernel.
- **Under AddressSanitizer and UndefinedBehaviorSanitizer.** `delivery sanitize` builds the binding and the kernels that ship as C with both, and runs every case on that build. They see every buffer the C code touches, including the binding's own scratch memory, which the guard pages do not, and the rest of what C leaves undefined. They do not see inside the assembly.

The first sanitizer run found no access outside a buffer. It found loads of misaligned elements, in 13 loops of the binding: NumPy allows an array at an odd byte offset, most hooks take one since the kernels read any address, and the loops read it through a `double *`, which C leaves undefined and a compiler may turn into vector loads that need the alignment. None gave a wrong answer; the loops now say the alignment is one byte, and the ARM64 machine code is unchanged. Seven kernels that ship as C read such arrays the same way; they too now read through a type aligned to one byte, with the same machine code, and the judge places every kernel's buffers at an odd byte as well, so each kernel's contract covers such an array. The sanitizer lets no finding pass. A run with guard pages on the Apple M1 Pro found no access past an array.

**The descriptions are checked against the binding too.** Which call takes which kernel is written by hand in several places besides the C: this site's [Get started]([[ root ]]start/) and its router figure, the package's README, the design document's hook table, and the limits the test cases copy. `delivery copies` reads each of them and compares it with the kernels, hooks and limits of the package and its C, in about a second, on every change: a kernel a page forgets, an element type the figure does not offer, a limit that moved in the C and not in a page. It checks names, element types, counts and numbers, not the conditions written as prose ([the design](https://github.com/sofeikov/hotkernels/blob/main/docs/delivery-design.md#copies-of-the-bindings-rules) says exactly what).

::: note What this test does not cover
The guard pages sit after each array, not before it, and do not cover the binding's own buffers; the sanitizers cover those for the C code but not for an assembly kernel writing into them. A thread that changes an array while a kernel reads it is not tested.
:::

## Where that leaves things

Of the 106 kernels, 75 are installed by `install()`, 30 with `install(inexact=True)`, and one is not installed: one-dimensional `np.nonzero` has two kernels, and `nonzero_from_bool` serves it on both architectures ([nonzero-from-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/nonzero-from-design.md)). 12 of the 75 serve bottleneck's functions, and are applied once bottleneck is imported. `searchsorted` and `interp` were bound late: they were written with one length for the sorted array and the needles, which no real call has, and had to be given a second before a hook could hand them anything. The newest kernels are six clean-room `scipy.special` kernels — `erf_inexact_f64`, `erf_inexact_f32`, `erfc_inexact_f64`, `erfc_inexact_f32`, `expit_inexact_f64`, and `expit_inexact_f32` — installed lazily under `install(inexact=True)` on both ARM64 and x86-64 without importing `scipy` ([scipy-special-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/scipy-special-design.md)). Before them came five clean-room `float64` math kernels — `tanh_inexact_f64`, `log_inexact_f64`, `log1p_inexact_f64`, `tan_inexact_f64`, and `hypot_inexact_f64` — installed under `install(inexact=True)` on both ARM64 and x86-64 ([float64-math-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/float64-math-design.md)). Before them came six clean-room `float32` math kernels — `cos_inexact_f32`, `sin_inexact_f32`, `exp_inexact_f32`, `log_inexact_f32`, `tanh_inexact_f32`, and `arctan2_inexact_f32` — installed under `install(inexact=True)` on both ARM64 and x86-64 ([float32-math-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/float32-math-design.md)), alongside six exact 32-bit coverage C kernels for `sort`/`argsort`, `median`/`quantile`/`percentile`, `unique`, and weighted `bincount`. Before them came the inexact FFT family (`fft_inexact_c128`, `fft_cols_inexact_c128`, `fft_smooth_inexact_c128`, and `fft_inexact_c64`), serving `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, `np.fft.irfft`, `np.fft.fft2`, `np.fft.ifft2`, `np.fft.rfft2`, and `np.fft.irfft2` across power-of-two, 2-3-5 smooth composite (2D smooth on x86-64), non-last-axis `axis=0`, `n=`/`s=` padded/truncated, and `complex64`/`float32` transforms under `install(inexact=True)` on both ARM64 and x86-64 ([fft-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/fft-design.md)). Before them came four clean-room unary `float64` math kernels — `cos_inexact_f64`, `sin_inexact_f64`, `exp_inexact_f64` and `cbrt_inexact_f64` — installed under `install(inexact=True)` on both ARM64 and x86-64 ([lazy-inexact-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/lazy-inexact-design.md)), following `atan2_inexact_f64` (a clean-room minimax polynomial `np.arctan2` within 1 ULP on both ARM64 and x86-64 under `install(inexact=True)`) and `nonzero_from_bool`, `nonzero_bool` given the index of the first byte it reads, so that the binding can run it into the result in pieces with no second pass over the indices. Before them came `atan2_f64` on float64, which reproduces the C library's `atan2` on macOS bit for bit and is therefore bound on Apple Silicon only under default `install()`; `install()` compares it with the library on 7,232 pairs before keeping its hook ([atan2-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/atan2-design.md)). The stable `argsort` kernels came from a study of whole applications, where sorting was the largest cost no kernel touched; they are reached through a hook on the `argsort` method, because NumPy 2.5 no longer sorts through the per-type table that `argmax` is hooked into. The search on int64 came from a production pipeline, whose calls with one `np.int64` needle all reached the hook and went to NumPy ([issue 160](https://github.com/sofeikov/hotkernels/issues/160)). An ordinary NumPy program that uses eleven of these operations on two million elements runs in 45 ms on plain NumPy and 8.4 ms with the one line added, with the same results bit for bit.

The last chapter collects every number, and is candid about which of them mean less than they appear to.
