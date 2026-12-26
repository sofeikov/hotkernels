# Loops on small arrays in the lazy layer: trace and replay, and what was built in its place

This is a design for the prototype of the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md), [`prototypes/lazy/`](../prototypes/lazy)), and the account of building it. Nothing here is in the package. It was written as a proposal for trace and replay with the loop's index lifted, and built in pull requests stacked on it; the measurements taken on the way changed what was worth building, and [What changed in the building](#what-changed-in-the-building) says how.

Fusion gains where a program is expressions on large arrays. Where a program is a loop on small arrays or on single elements, the fused run was behind the eager program with the same kernels, at 0.48x in the worst case ([lazy-fusion-design.md](lazy-fusion-design.md#small-arrays-the-graph-costs-more-than-the-program)). This design is about those programs.

## Summary

- **A program on small arrays writes no graph, so there is no graph to remember.** With fusion on, a call that gives fewer than 32,768 elements is made at once by the C core. What such a program was behind by is not the cost of writing nodes: it is the layer's own way to NumPy's call for every operation, NumPy's way to its loop, and a lazy array around each result. See [Where the time goes](#where-the-time-goes).
- **A trace has nothing to replay faster than the program already runs,** once each operation is cheap. What a tape of small calls could still take is the array made for a result nobody keeps: about 45 ns of a 140 ns call on 16 elements, and a tape would spend part of that on itself. It was not built. See [The tape](#the-tape-proposed-and-not-built).
- **What was built is the operations themselves, made by the shortest road that is still NumPy's answer,** in four steps:
  1. a small call of a ufunc made by the loop NumPy would run for it;
  2. one element read and written by the core, arithmetic on two numbers in C, and a number that is known handed to the program as NumPy's own scalar;
  3. a row taken as a view, updated in place by its loop, and left where it is when it is assigned to itself;
  4. fresh arrays with fewer than 32,768 elements handed to the program as NumPy's own `ndarray` (`fuse.BARE_ARRAYS`), with small plain arrays entering a pending graph snapshotted and stand-in module lookups answered directly from `_answers` ([issue 405](https://github.com/sofeikov/hotkernels/issues/405)).
- **With all four in place, every small-array program is at parity or ahead of eager `hotkernels.install()` on both architectures:** on the Apple M1 Pro, `perceptron` went from 0.83x to 0.98x–1.00x, `char_rnn` from 0.84x to 0.99x, `make_decision` from 0.72x to 1.18x, and the four loop programs to 1.00x–1.02x (on the Intel Core i5-14600KF: `perceptron` 0.98x, `char_rnn` 0.97x, `make_decision` 1.15x, and the four loop programs 1.00x–1.03x). All three small statements of issue 405 and `np.float64 * a` on small arrays are 1.00x–1.13x of NumPy on both machines. See [What it gave](#what-it-gave).
- **Every road gives NumPy's bits, types, warnings and errors,** because each either calls NumPy's own loop or does one IEEE operation NumPy also does, and gives the call back to NumPy wherever NumPy might have something to say. The test suite in [`tests/test_lazy_replay.py`](../tests/test_lazy_replay.py) holds them to that, with the package's kernels installed and without, including mutation-snapshot, scalar-left, and randomized mixed small/large tests. A NumPy scalar written on the left of a lazy array (`s * row`, `s < row`, `s * large`) is intercepted directly at NumPy's scalar type slots ([issue 404](https://github.com/sofeikov/hotkernels/issues/404)).
- **The package already makes a float64 call by its loop.** `hotkernels.install()` puts a road of its own in front of every ufunc ([ufunc-lane-design.md](ufunc-lane-design.md)), so the first of the three gains only where that road declines: complex128, and columns. The proposal's cost model was measured without the package installed, and was wrong by that much. See [What changed in the building](#what-changed-in-the-building).
- **Lifting a loop's index into one C loop cannot be done from where the layer stands.** The interpreter runs the loop and calls the layer once for every operation of every turn. The Gauss-Seidel statement pair costs 57 ns a turn on a Python list of Python floats, with no NumPy at all, 281 ns through the layer and 312 ns in NumPy; a loop in C would take a few. See [Lifting the index](#lifting-the-index).
- **Polyhedral compilation is not the next step.** It reorders a loop nest that is already compiled. The loss here was that each operation of an interpreted loop cost too much. See [Related work](#related-work).

## Where the time goes

### No graph on small arrays

With `fuse.enable()`, "what is small is done as the program writes it" ([lazy-fusion-design.md](lazy-fusion-design.md#as-the-graph-is-built)): a call that gives fewer than 32,768 elements, on arrays that have their values, is made there and then, and its result is a lazy array that holds the value. No node is written, nothing is planned, and nothing is computed later. That was decided because a node costs about a microsecond through its life and NumPy's whole call on a hundred elements a third of one.

So the first idea one has for a loop, to remember the graph of its body and not write it again on the next turn, has nothing to work on. The fused run of `make_decision`, of the recurrent network or of the Gauss-Seidel stencil is the eager program with a lazy array around each value.

### What one small call is made of

Timed on the Apple M1 Pro, a loop of 200,000 calls, the quickest of 7, on float64 arrays of 16 elements, with load averages near 3. The loop itself, 11 ns a turn, is in every figure.

| ns a call | NumPy, nothing installed | NumPy under `hotkernels.install()` | Lazy, the call NumPy's | Lazy, the call by its loop |
|---|---|---|---|---|
| `a + b` | 267 | 140 | 175 | 159 |
| `a * 2.0` | 434 | 149 | 164 | 150 |
| `(a + b) * a - b` | 831 | 420 | 551 | 489 |
| `np.tanh(a)` | 292 | 205 | 272 | 261 |
| `abs(z - s) ** 2`, complex128 | 1,000 | 848 | 973 | 490 |

The two lazy columns are under `install()`. The first column was taken at a load of 6.

- **Under `install()` NumPy's own call is already short.** The package's ufunc lane ([ufunc-lane-design.md](ufunc-lane-design.md)) takes a call of a ufunc on plain arrays of one shape, or an array and a number, up to 16,384 elements, and calls NumPy's inner loop itself: 140 ns for NumPy's 267. The layer is always run with the package installed, so 140 ns is what it is measured against.
- **The lazy layer added about 35 ns to it,** for looking at the operands and for the lazy array around the result, and up to 130 ns on a statement of three operators.
- **What is left in a call of 150 ns** was profiled on a sum of two rows of 38 elements: 40% is the new array for the result, 28% was the C library's two calls that clear and read the floating-point flags, 5% is the arithmetic, and the rest is the interpreter and the layer.
- **The lane declines complex128 and anything not in C order.** A column of a matrix, `a[:, k]`, has a step between its elements, and went NumPy's long way.

### What the programs behind are made of

| Program | A turn of its loop | Fused against the eager program with the kernels, before |
|---|---|---|
| `make_decision` | `np.argmin(abs(E[i] - symbols) ** 2)` and one element stored: three operations on 32 complex numbers, a reduction, two elements | 0.72x |
| `char_rnn` | Matrix products, sums, `tanh` and `exp` on 100 to 10,000 elements, and in-place updates | 0.84x |
| `perceptron` | Matrix products and arithmetic on 8,000 elements | 0.82x |
| `seidel_2d` ([issue 298](https://github.com/sofeikov/hotkernels/issues/298)) | `A[i, j] += A[i, j - 1]; A[i, j] /= 9.0`: four elements read, two operators on numbers, two elements written | 0.48x |
| `syrk` | A row scaled in place, then for each column a product of a number and a column added to the row | 0.61x |
| `local_maxima` | One element compared with one neighbour, and a boolean written | 0.78x |
| `wdist` | A difference and a quotient of columns, a square, a sum and a square root | 0.72x |

The last four are a collection of their own, [`prototypes/lazy/programs/loops.py`](../prototypes/lazy/programs/loops.py), written after the programs of issue 298: the first two after NPBench [[6]](#ref-6), the other two after numpy-benchmarks. The timing tools run them by name, or all four as `loops`.

Three kinds of statement are in that table: arithmetic on small arrays, rows and columns; arithmetic on numbers taken out of arrays; and calls that are not element by element (a matrix product, a reduction, a selection). The three things built are for the first, the second, and the first again where it writes. The third kind is left where it is.

## What "trace and replay" means here

A tracing compiler [[1]](#ref-1) [[2]](#ref-2) watches a loop run once, records the operations it performed as a straight line with a guard wherever the program could have gone another way, compiles that line, and from then on runs the compiled line in place of the interpreter until a guard fails. Two things in that sentence are not available to the layer.

- **The layer does not run the loop.** It is a library the interpreter calls. It sees `a + b` when the interpreter reaches it, and has no say over whether the interpreter reaches the next operation. A tracing compiler replaces the interpreter for the length of the trace; the layer cannot.
- **The layer generates no code,** and this design does not change that. What it has in place of a compiler is loops that already exist: NumPy's own for each ufunc and element type, and the kernels of `hotkernels` where they are installed.

What is left of the idea is three things.

- **The trace** would be the list of small calls the program made since the last time a value was needed, written down as loops and operands and not made: [the tape](#the-tape-proposed-and-not-built).
- **Replay** would be running that list, in order, by calling each loop.
- **A guard** is what makes a remembered answer safe to use again. The one that was built is the oldest kind there is, the inline cache [[3]](#ref-3): the answer to "which loop does this call run" is kept with the question's key, the ufunc and the element type of its operands, and CPython's own interpreter does the same for its bytecodes [[4]](#ref-4).

## What was built

All of it is in the C core ([`_core.c`](../prototypes/lazy/_core.c)), is in effect only for calls made at once, and is switched on by `fuse.enable()`. Each part has a switch of its own for measuring: `fuse.CALL_LOOPS`, `fuse.QUICK_NUMBERS`, `fuse.BARE_NUMBERS`, `fuse.BARE_ARRAYS`.

### A small call made by its loop

- **What is taken.** A ufunc of `array.BY_LOOP`, 62 element-by-element ufuncs of one output, and the operators that stand for them; `x ** 2` with the Python whole number 2, which NumPy's operator makes as `np.square`. Operands: arrays of one shape and one type, float64, complex128 or float32, each in C order or of one dimension with whatever step; and at most one number the loop's type holds exactly (a Python `float`, a whole number up to 2⁵³, NumPy's float64, a complex number beside complex128; nothing beside float32, whose result NumPy decides from the value).
- **How the loop is found.** A ufunc keeps its loops in a table of its own with the element types each takes (`PyUFuncObject.functions` and `.types`). For inputs all of one built-in type NumPy runs the first row every input can be cast to safely; the core walks the table for that row and takes it only when no cast is needed, which declines where NumPy would have promoted. The row is remembered by ufunc and type. The function is read from the table at each call, so a kernel that `hotkernels.install()` put there (`PyUFunc_ReplaceLoopBySignature`) is what is called, and one put there later is too.
- **How it is called.** As NumPy calls it for such operands: once, with the count of elements, each array's step, and a step of zero for a number, into a new array in C order.
- **Floating-point exceptions.** The flags are read after the loop. If overflow, division by zero, an invalid operation or underflow is raised, the result is dropped and NumPy makes the call again: the warning or the error, its words and its line are then NumPy's, under whatever `np.errstate` is in effect. On ARM64 the flags are read from `fpsr` by one instruction, and are not cleared first: a flag something else left costs one call given to NumPy for nothing. On x86-64 both MXCSR (`stmxcsr`) and the x87 status word (`fnstsw`) are read, because NumPy's vectorised `float32` `exp` calls glibc's `feraiseexcept`, which sets overflow and underflow in the x87 status word rather than MXCSR; each register is cleared (`ldmxcsr` / `fnclex`) only when one of the four reported bits is set, avoiding serialising writes and glibc's `feclearexcept` (`fnstenv`/`fldenv`, ~47 ns on the i5-14600KF) on the clean path.
- **What it gave.** Under `install()`, nothing on float64 in C order, where the package's lane was already doing it (159 ns for 175 through the layer, against the lane's own 140). On complex128, 490 ns for 973. On columns of 70 elements, `a[:, i] - a[:, j]` went from 612 ns to 476 ns, for NumPy's 484 ns.

### Elements and numbers

- **An element is read by the core.** `a[i, j]` on a float64 or bool array, for an index of one Python whole number for each dimension, is an address worked out, a bounds check, and the element made into NumPy's scalar. A negative index counts from the end. Any other index, an index outside the array (which NumPy raises for), and any other element type are NumPy's.
- **An element is written by the core.** `a[i, j] = v` the same way, for a float64 element and a float64, a Python `float` or a whole number a double holds; and for a bool element and NumPy's bool or Python's. The array must be writeable.
- **Arithmetic on two numbers is C's.** `+`, `-`, `*`, `/` and the six comparisons on two doubles, one at least NumPy's float64, and `&`, `|`, `^` on two truth values. NumPy's scalar does the same one IEEE operation on the same two doubles, so the bits are its bits. NumPy also reports overflow, division by zero, an invalid operation and underflow, so a result that is not finite, or is smaller than the smallest normal number without being an exact zero, is left to NumPy's scalar, and so is a comparison with a NaN. That leaves a little more than it must, and never less.
- **A number that is known is handed over as NumPy's scalar.** An element read, the result of arithmetic on numbers, and a float64 or bool that a call made at once gives (`x.sum()`, `x @ y`) reach the program as `np.float64` or `np.bool_`, not inside a lazy array. That is what the eager program has there. The number is known, so nothing can wait on it, and the next operator on it is NumPy's own, with no call of the layer's at all. A number of a strict array, which is to give no value before `gather()`, stays a lazy array; so does every number while a recording is made, which is told of each.
- **Why that is right now and was not before.** Handing out an element as NumPy's scalar was tried and reverted ([lazy-fusion-design.md](lazy-fusion-design.md#what-a-call-made-at-once-costs)): it took the stencil from 0.43x to 0.56x and `make_decision` from 0.72x to 0.61x, because `E[i] - symbols`, a NumPy scalar's operator with a lazy array, goes NumPy's long way round through `__array_ufunc__`. Here only float64 and bool are handed over, so `make_decision`, whose elements are complex, is as it was; and with the elements read and written by the core the stencil goes to 1.08x and not 0.56x. Initially, the long way round remained for a float64 beside a lazy array: on a row of 38 elements `s * row` with `s` handed over cost 427 ns (201 ns in ufunc override dispatch, 76 ns in the scalar operator, and the rest in `__array_ufunc__`), where it cost 181 ns with `s` in a lazy array and 179 ns in NumPy (`row * s` was 162 ns either way, as was a Python `float` on either side). Wrapping NumPy's concrete scalar `tp_as_number` and `tp_richcompare` slots in `_core.c` ([What changed in the building](#what-changed-in-the-building)) removes that detour completely on both small views and large deferred arrays.
- **What type a number is now depends on whether it is known.** `a[i, j]` of an array that has its values is an `np.float64`; of an array still pending it is a lazy array, as before. That was the second thing said against handing the scalar over. A lazy array around a number answers every operator, `float()`, a comparison and a format as the scalar does, so a program sees the difference only if it asks for the type (`isinstance(x, np.floating)`, `type(x) is np.float64`), and there the scalar is the answer the eager program gets. The stand-in's functions already gave a scalar back as it was (`_made_lazy` in [`namespace.py`](../prototypes/lazy/namespace.py)): `np.sqrt(2.0)` is an `np.float64` there.
- **`np.sqrt` of one number** that is not negative and is finite is the processor's square root, which is correctly rounded and so is NumPy's. A ufunc called through the stand-in on NumPy scalars alone is called as the eager program calls it, and its scalar result leaves as it is, without a call into Python to say so.

### Rows

- **A view is made directly.** `a[i, 1:-1]`, `a[:n, k]`, `a[2:]`: an index of Python whole numbers and slices into a float64 or bool array. The core works out where the part starts, its lengths and its steps, and makes NumPy's view of it with NumPy's own constructor and the array as its base. What it leaves out is NumPy finding out what kind of index it was given. The view has the flags NumPy gives it, which a test compares one by one.
- **A row is updated in place by its loop.** `row += other`, `row -= other`, `row *= s`, `row /= s`, on what the first road takes, with the row as first operand and as output. Taken only when the operand's memory is the row's own, element for element, or no part of it: NumPy copies an operand that overlaps the output in any other way, and that is left to it.
- **What the loop raised is reported by NumPy's function.** Nothing can be made again once the row is written over, so the flags are cleared before the loop, read after, and given to `PyUFunc_GiveFloatingpointErrors` under the ufunc's name: a warning, an error or nothing, as `np.errstate` has it, with NumPy's words. The package's lane does the same ([ufunc-lane-design.md](ufunc-lane-design.md#what-changed-in-the-building)). It is in NumPy's C API from 2.0, which the core now needs.
- **A row assigned to where it is copies nothing.** `a[i, 1:-1] += v` is three statements to the interpreter: take the row, update it, and assign it back to `a[i, 1:-1]`. The last is the row copied onto itself, which NumPy makes by way of a second array because the two overlap; the eager program pays for it too. The core sees that what is assigned is the very part the index names, the same memory laid out the same way, and does nothing.

### Bare small arrays

- **Fresh small arrays are handed over as plain `ndarray`s (`array.bare_arrays(True)`).** Under `fuse.enable()`, any operation producing fewer than 32,768 elements already ran eagerly — its `LazyArray` was an empty shell around a computed `ndarray`. Handing fresh small arrays directly to the program as NumPy's `ndarray` (the array counterpart of `BARE_NUMBERS` for scalars) lets every operator, slice, view, method, and `plain_ndarray[small_index]` run natively in NumPy and `hotkernels.install()` with no wrapper overhead.
- **Views of large lazy arrays stay lazy.** A small slice of a large `LazyArray` (such as a row of `C` in `syrk`, where `C` has 40,000 elements) keeps its `LazyArray` handle and `_Cell` so taking a slice never silently exposes the large array's memory or breaks deferred writes into it. Strict stand-ins (`get_lazy(strict=True)`) and active recordings (`record_graphs()`) also keep every array lazy.
- **Small-to-large growth re-enters lazy automatically through the stand-in.** When a stand-in call (`np.outer`, `np.concatenate`, `np.add`, `np.zeros`, etc.) produces an `ndarray` of at least 32,768 elements, it is wrapped in a `LazyArray` so subsequent operations defer and fuse. Pure operator growth from two `< 32,768` bare arrays (`dxt[:, None] * cost[None, :]` in `veros_tke`) stays eager until a stand-in call or large `LazyArray` meets it; `veros_tke` remains at 1.07x of eager `install()`.
- **Mutation safety via snapshots on defer.** Because the program can mutate a bare small `ndarray` in place (`b += 1`, `idx += 1`) while a pending large graph reads it, whenever a pending node is created (`deferred`, `_Assign`, `_Select`, `_AssignThrough`, in both `_core.c` and `array.py`) any plain `ndarray` argument with fewer than `small_limit` elements is copied. That happens only when a small array actually crosses into a pending large graph, so it costs nothing on small-array loops and guarantees bit-for-bit NumPy semantics under in-place mutation.
- **Stand-in attribute lookup and bare-argument call dispatch.** `LazyNumPy.tp_getattro` (`quick_standin_getattro`) checks `_answers` directly before falling back to `slot_tp_getattr_hook`, avoiding the failed `PyObject_GenericGetAttr` + `AttributeError` round-trip on every `np.dot`, `np.exp`, `np.tanh`, and `np.sum` call (~45 ns saved per lookup). And `STANDIN_CALL` forwards calls whose arguments are all plain values or bare small `ndarray`s (including `range(...)` and `out=small_arr`, covering `np.random.choice(range(n), p=...)` and `np.clip(..., out=dparam)`) straight to NumPy via `PyObject_Vectorcall`.

## What it gave

### Statements

Each statement in a loop of 200,000, the quickest of 7 loops, in ns a turn with the loop's own 11 ns in it, under `hotkernels.install()`, on the Apple M1 Pro at a load of 4.7. "Before" is the layer with the three switches off; the next three columns add a call by its loop, then elements, numbers and rows with a number still held in a lazy array, then the number handed over.

| Statement | NumPy | Before | By its loop | Elements, numbers, rows | A number handed over | Against NumPy, before | now |
|---|---|---|---|---|---|---|---|
| `A[i, j]` | 65 | 106 | 110 | 72 | 60 | 0.62x | 1.09x |
| `x + y`, two float64 numbers | 33 | 94 | 92 | 59 | 34 | 0.35x | 0.95x |
| `x / 9.0` | 37 | 89 | 90 | 55 | 37 | 0.42x | 1.00x |
| `x <= y` | 22 | 70 | 69 | 46 | 22 | 0.31x | 0.99x |
| `A[i, j] = x` | 57 | 91 | 92 | 55 | 50 | 0.63x | 1.14x |
| `A[i, j] += A[i, j - 1]` | 178 | 372 | 388 | 224 | 169 | 0.48x | 1.05x |
| `A[i, j] /= 9.0` | 126 | 262 | 259 | 162 | 121 | 0.48x | 1.04x |
| `D[pos]`, four dimensions, the index a tuple | 72 | 111 | 114 | 69 | 57 | 0.65x | 1.26x |
| `R[pos] &= (D[nb] <= x)` | 187 | 392 | 398 | 208 | 131 | 0.48x | 1.42x |
| `A[i - 1, :-2]`, a view of 38 elements | 99 | 139 | 141 | 119 | 118 | 0.71x | 0.84x |
| `A[i - 1, :-2] + A[i - 1, 1:-1]` | 354 | 492 | 459 | 412 | 411 | 0.72x | 0.86x |
| `A[i, 1:-1] += v` | 256 | 362 | 360 | 236 | 237 | 0.71x | 1.08x |
| `C[i, :i + 1] *= 1.0` | 260 | 359 | 358 | 205 | 203 | 0.73x | 1.29x |
| `C[i, :i + 1] += alpha * F[i, k] * F[:i + 1, k]` | 934 | 1,519 | 1,190 | 968 | 908 | 0.62x | 1.03x |
| `W[:, i] - W[:, j]`, columns of 70 | 484 | 612 | 476 | 418 | 405 | 0.79x | 1.19x |
| `np.sqrt((d ** 2).sum())`, 70 elements | 300 | 536 | 476 | 408 | 363 | 0.56x | 0.83x |

- **A statement on numbers alone is now the eager program's,** within what a run moves by: there is no lazy array in it.
- **The layer is ahead of NumPy where it skips something NumPy does:** the copy of a row onto itself, the long way to a column's loop, working out what kind of index a tuple of whole numbers is.
- **With bare small arrays (`fuse.BARE_ARRAYS`), the three small statements previously behind — and `np.float64 * a` on small arrays ([issue 404](https://github.com/sofeikov/hotkernels/issues/404)) — are at parity or ahead of NumPy on both architectures** (50,000-call loops, quickest of 3–5 runs, under `hotkernels.install()`, with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6` on the i5-14600KF):

| Statement | M1 Pro NumPy (ns) | M1 Pro Layer (ns) | M1 Pro | i5-14600KF NumPy (ns) | i5-14600KF Layer (ns) | i5-14600KF |
|---|---|---|---|---|---|---|
| `A[i - 1, :-2]`, a view of 38 elements | 127.0 | 126.7 | 1.00x | 98.1 | 98.4 | 1.00x |
| `A[i - 1, :-2] + A[i - 1, 1:-1]` | 401.7 | 392.5 | 1.02x | 316.5 | 308.3 | 1.03x |
| `np.sqrt((d ** 2).sum())`, 70 elements | 314.7 | 293.4 | 1.07x | 269.8 | 238.9 | 1.13x |
| `np.float64(2.5) * d`, 70 elements | 216.3 | 216.4 | 1.00x | 197.0 | 197.7 | 1.00x |

### Programs

The fused run against the eager program under `hotkernels.install()`, at the large size, the quickest of 5–7 runs with the ways in turn. The first six columns are the stack on the Apple M1 Pro: before, after each of the first three stages, after bare small arrays (`Bare`), and against plain NumPy at the end. The last four columns are the Intel Core i5-14600KF under Linux (pinned to one performance core, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6`, loads 0.80–1.15): before, after the first three stages (`Rows`), after bare small arrays (`Bare`), and against plain NumPy.

| Program | M1 Pro Before | By its loop | Elements & numbers | M1 Pro Rows | M1 Pro Bare | M1 Pro vs NumPy | i5-14600KF Before | i5-14600KF Rows | i5-14600KF Bare | i5-14600KF vs NumPy |
|---|---|---|---|---|---|---|---|---|---|---|
| `seidel_2d` | 0.48x | 0.49x | 1.05x | 1.08x | 1.01x | 1.03x | 0.45x | 1.11x | 1.00x | 1.02x |
| `syrk` | 0.61x | 0.61x | 0.83x | 1.02x | 1.02x | 1.18x | 0.63x | 1.04x | 1.02x | 1.16x |
| `local_maxima` | 0.78x | 0.78x | 1.09x | 1.08x | 1.00x | 1.00x | 0.71x | 1.10x | 1.00x | 1.00x |
| `wdist` | 0.72x | 0.74x | 0.89x | 1.08x | 1.01x | 1.40x | 0.72x | 1.24x | 1.03x | 1.34x |
| `make_decision` | 0.72x | 1.03x | 1.05x | 1.13x | 1.18x | 1.98x | 0.76x | 1.18x | 1.15x | 1.86x |
| `char_rnn` | 0.84x | 0.87x | 0.87x | 0.91x | 0.99x | 1.12x | 0.85x | 0.88x | 0.97x | 1.11x |
| `perceptron` | 0.82x | 0.78x | 0.83x | 0.83x | 0.98x | 1.45x | 0.94x | 0.94x | 0.98x | 1.15x |

- **`perceptron` and `char_rnn` closed their gaps on both architectures.** On the M1 Pro, `perceptron` went from 0.83x to 0.98x–1.00x (23.00 ms for 22.59 ms; 23.35 for 23.35 ms in a second 7-run round) and `char_rnn` from 0.91x to 0.99x (29.89 ms for 29.52 ms); on the i5-14600KF, `perceptron` went from 0.94x to 0.98x (35.69 ms for 35.02 ms) and `char_rnn` from 0.88x to 0.97x (19.89 ms for 19.34 ms, the remaining 0.55 ms being ~40 ns per call across ~13,500 `np.*` stand-in calls).
- **`make_decision` reached 1.18x on the M1 Pro (74.98 ms for 88.31 ms) and 1.15x on the i5-14600KF (62.65 ms for 71.88 ms),** because `E` has 81,920 elements so `abs(E[i] - symbols) ** 2` keeps the complex128 loop bypass while `np.argmin` benefits from direct stand-in lookup and bare returns.
- **The four loop programs trade their 3%–13% dispatch-bypass lead for exact parity (1.00x–1.03x of eager `install()`):** because their small arrays are now plain `ndarray`s, they run natively through NumPy and `hotkernels.install()` instead of `_core.c`'s own row/scalar bypasses (`syrk`'s 40,000-element `C` stays a `LazyArray`, keeping its 1.02x row update).
- **In milliseconds, fused for eager under `install()` (with `BARE_ARRAYS`):**
  - *M1 Pro:* `perceptron` 23.00 ms for 22.59 ms, `char_rnn` 29.89 for 29.52, `make_decision` 74.98 for 88.31, `seidel_2d` 42.86 for 43.12, `syrk` 18.86 for 19.16, `local_maxima` 97.00 for 97.28, `wdist` 4.34 for 4.40, `veros_tke` 92.20 for 99.00 (1.07x).
  - *i5-14600KF:* `perceptron` 35.69 ms for 35.02 ms, `char_rnn` 19.89 for 19.34, `make_decision` 62.65 for 71.88, `seidel_2d` 33.39 for 33.30, `syrk` 15.57 for 15.91, `local_maxima` 77.11 for 77.48, `wdist` 3.68 for 3.78.
- **Floating-point flags on x86-64.** Measured in a loop of 300,000 turns (quickest of 11, P-core 6) on non-exact float64 arrays of 38 elements: `A[i, 1:-1] += v` (which clears flags before the loop and reads them after) took 244.1 ns with glibc's `feclearexcept`/`fetestexcept`, 215.2 ns with unconditional `ldmxcsr` and `fetestexcept` in `flags_taken`, and 197.2 ns with inline MXCSR + x87 (`stmxcsr` + `fnstsw`, writing `ldmxcsr`/`fnclex` only when a reported bit is set, and `flags_taken` inline) — 47 ns (19%) saved over glibc. For `a + b` (which only reads flags on the clean path), glibc's `fetestexcept` is within 2 ns of inline `stmxcsr` + `fnstsw` (124.9 ns vs 126.6 ns), unlike macOS ARM64 where `fetestexcept` was 28% of the call.

### The rest of the corpus

The 28 programs of the corpus were timed whole before and after, at the large size. Apart from the three above, none moved by more than a run does: the largest changes either way were the regression, 1.19x to 1.25x, and the horizontal diffusion, 2.13x to 2.08x, on runs taken at different loads. One program read as slower, the example at 0.96x for 1.21x; timed again with the three switches off and on in turn it is 0.96x either way, and the earlier 1.21x was one slow eager run. A program on large arrays makes few small calls, and the roads are not on its path.

## The tape, proposed and not built

### What it was to be

A small call would be written down and not made: a step of a tape, holding the loop's place in its ufunc's table, the element count and where each operand is. The result would be a lazy array that holds a slot of the tape. The tape would be replayed, in order and to its end, before any value on it was needed, before any write made through the layer, and before the error settings changed. On replay a step's result would go to a new array if a lazy array still held its slot, and to a buffer of the tape's own if nothing did: `abs(E[i] - symbols) ** 2` is three steps whose first two results the interpreter drops at once, and no array would be made for them. A step that raised a floating-point flag, a strict array or a recording would turn the steps not yet replayed into the nodes the layer would have written, for its existing rules to compute.

### Why it was not built

- **What it could save is one thing: the array of a result nobody keeps.** Replaying a call later is not faster than making it now; the loop called is the same. Measured on float64 under `install()`: `a + b` into a new array costs the layer 162 ns on 16 elements and 177 ns on 100, and the same sum into an array that exists, `c += b`, 88 ns and 100 ns. So a result that needs no array is worth 75 ns at most, and less than that by whatever a step costs to write, keep and replay. In `(a + b) * a - b`, 506 ns, two of the three results are dropped: 150 ns of 506 at the very best.
- **It would bring back a difference the layer does not have for small arrays.** A step reads its operands when the tape is replayed, not when it is written. An `ndarray` the program holds and writes directly, between the two, would be read after the write ([what differs from NumPy](lazy-design.md#what-differs-from-numpy), the third point). Under fusion small arrays are computed on the line today, and that difference does not exist for them.
- **It needs every road to a value to replay first.** One function in the core and one property in Python are the way to a lazy array's value, but some twenty places in the core read the slot a value is held in directly. Each would have to learn of a third kind of thing held there. The roads built here add no kind of value: an element is NumPy's scalar and a row is NumPy's view, as before.
- **The saving has a cheaper form,** which is in [Open questions](#open-questions): writing the next result into the memory of an operand that is about to be dropped.

## Lifting the index

### What it would be

The body of `for j in range(1, N - 1): A[i, j] += A[i, j - 1]; A[i, j] /= 9.0` is the same operations on every turn, with `j` one larger. Lifted, it is one loop in C over `j`. That loop takes a few nanoseconds a turn where the interpreted one takes a few hundred: it is where a compiler for NumPy code gets a hundredfold [[5]](#ref-5).

### Why the layer cannot do it

**The interpreter makes its calls into the layer on every turn whatever the layer does.** The layer could recognise the body after two turns, see that each index is the loop's variable plus a constant, and know exactly what the remaining turns will ask. It still cannot make them not be asked. It could answer each call more cheaply and compute all the turns in one loop of its own at the end; but the calls are the cost.

**So the floor is the interpreter's own loop.** One turn of the stencil's inner loop, the two statements above, timed on the Apple M1 Pro at a load of 4.7:

| The two statements on | ns a turn |
|---|---|
| Nothing: the `for` alone | 5 |
| A Python list of Python floats, `L[j] += L[j - 1]; L[j] /= 9.0` | 57 |
| The layer's array, as built here | 281 |
| NumPy's array | 312 |

The second row is what the interpreter needs for two subscripts read, two written and two operators with no library under them at all: a layer that answered every call in no time would be there, a fifth of where it is. The layer was at 0.48x of NumPy on this loop and is now ahead of it; what is left between 281 ns and 57 ns is NumPy's scalar made for each element and the calls into the core, and none of it is the index. A loop in C would do the turn in a few nanoseconds, the time of one addition and one division that wait on each other; that was not measured here. That gain is on the far side of the interpreter.

### What it would take to go past the floor

The layer would have to run the loop. Three ways, none proposed here:

- **Read the function.** A decorator that takes a function's source, finds its loops, and runs them compiled, as Numba [[5]](#ref-5) and the frameworks NPBench compares [[6]](#ref-6) do. It is the only one of the three that is sound, and it is another product: the user marks a function, and the layer needs a compiler. [lazy-design.md](lazy-design.md#a-decorator-on-one-function) has a decorator as another way in, for another purpose.
- **Run ahead.** After a few turns, compute the turns to come before the interpreter asks for them, and answer each call from what was computed. The layer does not know how many turns are left, so it would have to undo the ones the loop never reached. The calls are still made.
- **Reach into the interpreter:** read the loop's iterator off the frame and advance it. It rests on structures CPython does not publish and changes between versions, and it changes what the loop's variable holds after the loop.

## Related work

- **Tracing compilers** [[1]](#ref-1) [[2]](#ref-2) are where the words come from, and [What "trace and replay" means here](#what-trace-and-replay-means-here) says what of them carries over: the guard, and not the record, the compiled code or the control of the loop.
- **Inline caches** [[3]](#ref-3) [[4]](#ref-4) are the first road: the answer to a dynamic question kept at the place that asks it, with the key that makes it valid.
- **Polyhedral compilation** [[7]](#ref-7) models a nest of loops whose bounds and subscripts are affine in the loop variables as integer points in a polyhedron, and finds reorderings that keep every dependence: interchange, skewing, tiling, fusion of loops, parallel execution. Two of the loop programs are PolyBench kernels as NPBench carries them [[6]](#ref-6), so the question is fair. It is the third of three steps, and the layer is at the first: the loop has to be captured, then run without the interpreter, and only then is its order worth changing. A legal reordering keeps each element's operations in their order, so it would keep NumPy's bits, reductions apart; that is in its favour if the layer ever runs loops.
- **To go further** one would study how a tracing compiler decides where a trace starts and how it leaves one [[1]](#ref-1), and Pluto's cost model for tiling [[7]](#ref-7).

## What is measured, and what was kept

- **The programs.** The corpus at its large size ([`corpus.py`](../prototypes/lazy/programs/corpus.py)) and the four programs of `loops.py`.
- **The figure a road is judged by** is the fused run under `hotkernels.install()` against the eager program under `install()`, with the program on plain NumPy beside it, the ways in turn, the quickest of 5 runs, on the Apple M1 Pro, with the load said. The machine also runs this repository's CI, so a figure taken at a load above 5 is said to be.
- **A road was kept** if every test of the layer passed with it, every program gave the eager program's bits, and the statements it is for were faster.
- **Each road has tests of its own exactness,** in [`tests/test_lazy_replay.py`](../tests/test_lazy_replay.py), run on both Apple M1 Pro (ARM64) and Intel Core i5-14600KF (x86-64), with the package's kernels installed and without, each against what NumPy gives for the same line, bit for bit and type for type, with the warnings compared under `np.errstate(all="warn")` and the errors under `all="raise"`: every ufunc of `array.BY_LOOP` on float64, complex128 and float32 and on two types it declines, on arrays, columns, and each of eleven numbers, with NaN, infinities, signed zeros, a denormal and the largest number among the elements, plus vectorised float32 `exp` overflow and underflow (which glibc raises in the x87 status word on x86-64); an element read and written by fifteen kinds of index; every operator on a number at each of those values with each of twenty-eight others; a view by twenty-one kinds of index, with its flags and its steps; the four updates in place with arrays, with parts that overlap the row, with all four floating-point exceptions, and with twelve numbers; the four loop programs; and bare small arrays (handoff, small-to-large growth, views of large lazy arrays staying lazy, strict/recorded preservation, mutation snapshots on both the C and Python defer paths, `errstate`, and randomized mixed small/large programs).

## What changed in the building

- **The cost model.** The proposal measured NumPy's `a + b` on 16 elements at 259 ns, with nothing installed and the machine loaded, and expected the first road to take a third of it. Under `install()`, which is how the layer runs, the package's lane has NumPy's call at 140 ns by the same means. The first road was kept for what the lane declines.
- **The order.** The proposal had a call by its loop, then the tape, then numbers. Numbers came second, because two of the four loop programs are nothing else, and the profile of `x + y` on two numbers showed nearly all of it in the layer's road to NumPy's scalar operator and almost none in the addition.
- **A number is NumPy's scalar, not a Python `float` inside a lazy array.** The proposal kept the lazy array and changed what it held. Measured, the lazy array itself was most of what was left: an element read cost 72 ns with it and 60 without, an addition 59 ns and 34. So the number is handed over, with the two exceptions [Elements and numbers](#elements-and-numbers) gives.
- **The tape was not built,** for the reasons under [The tape](#the-tape-proposed-and-not-built).
- **Rows were not in the proposal.** A view, an update in place and the assignment of a row to itself came from profiling the two row programs after the first two roads: the statement `C[i, :i + 1] += alpha * A[i, k] * A[:i + 1, k]` went from 0.62x of NumPy's to 1.03x with them.
- **A cache that two ufuncs shared.** The table that remembers a ufunc's loop was first indexed by the low bits of the ufunc's address, and `np.add` and `np.multiply` fell in one slot: a statement that used both looked each up afresh on every call, 150 ns. It is indexed by a mixed address now and tries four slots.
- **Two older differences from NumPy were found by the new tests and are not of these roads:** `x ** y` with a lazy number on the right warns of "power" where NumPy's scalar warns of "scalar power", and `1j == x` for a lazy float64 number gives NumPy's bool where Python's complex gives its own. They were [issue 407](https://github.com/sofeikov/hotkernels/issues/407), which made an operator on two numbers the scalar's own on every road, the graph's included ([lazy-design.md](lazy-design.md#the-deferred-set)). What is left of both, a NumPy scalar on the left and `1j == x`, the layer is handed as another spelling's call, and [lazy-design.md](lazy-design.md#what-differs-from-numpy) lists it.

- **Floating-point flags on x86-64 ([issue 406](https://github.com/sofeikov/hotkernels/issues/406)).** An earlier inline MXCSR change checked only MXCSR and cleared all sticky bits unconditionally while leaving `flags_taken` on glibc's `fetestexcept`. On Linux x86-64, NumPy's vectorised `float32` `exp` raises overflow and underflow through glibc's `feraiseexcept`, which sets them in the x87 status word rather than MXCSR, so checking MXCSR alone dropped those warnings and errors. Reading both `stmxcsr` and `fnstsw` in `flags_raised` and `flags_taken`, and guarding `ldmxcsr` and `fnclex` behind the four reported bits (`0x1d`), keeps exact parity with NumPy and removes both glibc's `feclearexcept` (~47 ns) and unconditional `ldmxcsr` (~18 ns) from in-place row updates.
- **Bare small arrays ([issue 405](https://github.com/sofeikov/hotkernels/issues/405)).** Profiling `perceptron` and `char_rnn` showed that ~92% of `perceptron`'s 3.98 ms gap (+3.65 ms) was `x[batch], y[batch]` indexing a plain `np.ndarray` with a 128-element `LazyArray` (which misses NumPy's `PyArray_Check` fast path and cannot be fixed inside `LazyArray`), while ~48% of `char_rnn`'s gap was `np.random.choice(range(n), p=pr.ravel())` and `np.clip(dparam, -5, 5, out=dparam)` falling back to Python plus stand-in `np.<attr>` lookups raising and clearing `AttributeError` before `__getattr__`. Returning fresh arrays smaller than 32,768 elements directly as plain `np.ndarray`s (`fuse.BARE_ARRAYS`), snapshotting small plain arrays when they enter a pending graph, and answering remembered `LazyNumPy` attributes directly in `tp_getattro` brought `perceptron`, `char_rnn`, and all three small statements to parity on both architectures without adding per-spelling C fast paths.
- **NumPy scalar type-slot hooks ([issue 404](https://github.com/sofeikov/hotkernels/issues/404)).** Each of NumPy's 18 concrete numeric and boolean scalar types (`PyDoubleArrType_Type`, `PyBoolArrType_Type`, `PyFloatArrType_Type`, integer and complex scalar types) has its own `PyNumberMethods` struct and `tp_richcompare` slot. While `_core` is enabled, `quick_slots()` wraps each non-NULL binary number slot (`+`, `-`, `*`, `/`, `//`, `%`, `&`, `|`, `^`), `nb_power`, and `tp_richcompare` with a single exact-type check (`Py_TYPE(right) == Lazy`): ordinary NumPy scalar calls (`s * s2`, `s * ndarray`, subclasses) tail-call NumPy's original slot directly (+0.2–0.5 ns), while `s <op> lazy` enters `_core.c`'s direct C road (numbers, small-array loop, or direct deferred node) and falls back to NumPy's original slot on `Miss`, non-numeric `==`/`!=`, three-argument `pow`, or active graph observers; `enable(False)` restores every slot cleanly. Measured in 200,000-call loops (quickest of 7, under `hotkernels.install()`, 50,000 calls for 40,000-element deferred nodes) on a 38-element `LazyArray` row view of a 200×200 `LazyArray`: on the Apple M1 Pro, `s * row` dropped from 406.7 ns to 122.6 ns (vs `row * s` 127.1 ns, NumPy 156.4 ns), `s - row` from 400.7 ns to 123.1 ns (NumPy 153.4 ns), `s < row` from 645.6 ns to 121.4 ns (NumPy 360.2 ns), `b & mrow` from 422.8 ns to 165.3 ns (NumPy 171.9 ns), and deferred `s * large` from 601.1 ns to 343.6 ns (vs `large * s` 363.9 ns); on the Intel Core i5-14600KF (`taskset -c 6`, Python 3.13), `s * row` dropped from 318.2 ns to 109.0 ns (vs `row * s` 112.7 ns, NumPy 137.0 ns), `s - row` from 318.7 ns to 116.4 ns (NumPy 135.2 ns), `s < row` from 514.7 ns to 104.7 ns (NumPy 302.6 ns), `b & mrow` from 327.2 ns to 145.3 ns (NumPy 129.3 ns), and deferred `s * large` from 489.0 ns to 285.4 ns (vs `large * s` 297.9 ns). `ARRAY_UFUNC` also skips the scalar-pair probe when an operand is a non-scalar `LazyArray`.
- **Small temporary-array elision ([issue 403](https://github.com/sofeikov/hotkernels/issues/403)).** Compound small-array statements such as `(a + b) * a - b`, `seidel_2d`'s seven-way row sum, and `make_decision`'s `abs(E[i] - symbols) ** 2` now reuse a refcount-1 temporary operand instead of calling `PyArray_NewFromDescr` and `array_dealloc` on each intermediate, in both `hotkernels`'s ufunc lane (`hook_ufunc.c`, serving plain `ndarray`s including `fuse.BARE_ARRAYS`) and the lazy core (`_core.c`'s `made_by_its_loop`, serving `LazyArray`s). Rather than calling `backtrace()` per operation (which limits NumPy's `temp_elide.c` to `>= 256 KiB`), each side calibrates the exact return-address chains from its entry point up to the bytecode evaluator once at init time across two call depths (locating the evaluator's caller PC via `PyNumber_Add` + `PyEval_EvalCode` so both standard `_PyEval_EvalFrameDefault` and CPython 3.14 tail-call / BOLT-split builds calibrate cleanly) and runs negative self-tests for live function locals (`LOAD_FAST_BORROW`), object arrays (`obj + 1`), and direct C `PyNumber_Add` callers. At runtime, when a writable, `OWNDATA`, `base is None`, C-contiguous input of matching shape and dtype has `Py_REFCNT == 1` (and on CPython 3.14+, `PyUnstable_Object_IsUniqueReferencedTemporary` to exclude borrowed locals) and no weak reference to it exists, each return address is verified before dereferencing the next frame pointer (~5 ns, safe even if an unrelated C extension omits frame pointers). On Linux x86-64, where NumPy's `array_*` slots omit `%rbp`, `hook_ufunc.c` bridges the single NumPy frame with compile-time offsets verified across two call depths and also handles tail-called `PyObject_CallFunctionObjArgs` paths (`array_negative`, `array_absolute`, `array_power`, `array_remainder`). Measured natively: on Apple M1 Pro (CPython 3.12/3.13, NumPy 2.5.5), `(a + b) * a - b` on 38 float64 elements drops from 427.6 to 319.1 ns (1.34x) under `install()` and from 491.1 to 304.7 ns (1.61x) on `LazyArray`s (`BARE_ARRAYS=False`), the 7-way 98-element sum drops from 807.1 to 614.0 ns (1.31x), and `make_decision` drops from 85.31 to 78.50 ms installed and from 69.98 to 64.90 ms fused (2.11x vs plain NumPy); on Intel Core i5-14600KF under Linux (CPython 3.13.15, pinned single core), `(a + b) * a - b` drops from 638.0 to 488.2 ns (1.31x) under `install()` and from 723.1 to 502.4 ns (1.44x) on `LazyArray`s, the 7-way 98-element sum drops from 1,318.0 to 784.8 ns (1.68x), and `make_decision` drops from 71.46 to 67.64 ms installed and from 61.33 to 58.24 ms fused (2.04x vs plain NumPy).

## Considered and not built

- **Remembering a turn's steps and checking the next turn against them.** A step's answers (which loop, what shape) come from the operands in a few nanoseconds once the loop is kept by ufunc and type; there is little left for a memory of the turn to save.
- **Fusing a statement's steps into one pass,** as kernels do for large arrays. On 38 elements every operand is in the first-level cache and the arithmetic is 5% of a call.
- **A subclass of `np.float64` for a number handed over,** whose operators would look for a lazy array on the other side first, to spare NumPy's long way round. It would change the type the program sees, and NumPy's own arithmetic on a subclass of its scalar takes a longer road.
- **Reductions by their loop.** NumPy's sum adds in pairs over blocks whose size depends on how the array is walked, and the loop called once is not sure to add in the same order.

## Open questions

- **The array of a result nobody keeps** ([issue 403](https://github.com/sofeikov/hotkernels/issues/403)): built in both `hotkernels`'s ufunc lane (`hook_ufunc.c`) and the lazy core (`_core.c`) via init-calibrated, return-address-verified caller proofs (see [What changed in the building](#what-changed-in-the-building)).
- **Going past parity on small/medium-array loops** ([issue 511](https://github.com/sofeikov/hotkernels/issues/511)): `BARE_ARRAYS` closes [issue 405](https://github.com/sofeikov/hotkernels/issues/405) at ~1.00x of eager `hotkernels.install()`, but cannot fuse operations on 100–12,000 element arrays repeated in a loop (`perceptron`, `char_rnn`). Zero-friction straight-line tape replay via CPython frame interception (PEP 523) is tracked separately in issue 511, and a decorator that compiles a function's loops remains a design of its own.

## References

Numbered in the order they are first cited. The authors, title, year and pages of each were checked against the record its DOI resolves to.

1. <a id="ref-1"></a>A. Gal, B. Eich, M. Shaver, D. Anderson, D. Mandelin, M. R. Haghighat, B. Kaplan, G. Hoare, B. Zbarsky, J. Orendorff, J. Ruderman, E. W. Smith, R. Reitmaier, M. Bebenita, M. Chang and M. Franz. 2009. Trace-based just-in-time type specialization for dynamic languages. In *Programming Language Design and Implementation (PLDI '09)*, 465–478. <https://doi.org/10.1145/1542476.1542528>. TraceMonkey: a loop recorded as a straight line with guards, and how a trace is entered and left.
2. <a id="ref-2"></a>C. F. Bolz, A. Cuni, M. Fijalkowski and A. Rigo. 2009. Tracing the meta-level: PyPy's tracing JIT compiler. In *Implementation, Compilation, Optimization of Object-Oriented Languages and Programming Systems (ICOOOLPS '09)*, 18–25. <https://doi.org/10.1145/1565824.1565827>. A tracing compiler for Python, which traces the interpreter and so must own it.
3. <a id="ref-3"></a>L. P. Deutsch and A. M. Schiffman. 1984. Efficient implementation of the Smalltalk-80 system. In *Principles of Programming Languages (POPL '84)*, 297–302. <https://doi.org/10.1145/800017.800542>. The inline cache: the answer to a dynamic lookup kept where the call is made.
4. <a id="ref-4"></a>S. Brunthaler. 2010. Inline caching meets quickening. In *ECOOP 2010 – Object-Oriented Programming*, Lecture Notes in Computer Science, 429–451. <https://doi.org/10.1007/978-3-642-14107-2_21>. Inline caches in an interpreter that generates no code, by rewriting an instruction to a specialised one; CPython's interpreter does this now.
5. <a id="ref-5"></a>S. K. Lam, A. Pitrou and S. Seibert. 2015. Numba: a LLVM-based Python JIT compiler. In *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC*, 1–6. <https://doi.org/10.1145/2833157.2833162>. A function's loops compiled from its bytecode, on a decorator.
6. <a id="ref-6"></a>A. N. Ziogas, T. Ben-Nun, T. Schneider and T. Hoefler. 2021. NPBench: a benchmarking suite for high-performance NumPy. In *International Conference on Supercomputing (ICS '21)*, 63–74. <https://doi.org/10.1145/3447818.3460360>. The suite two of the loop programs come from, and what compilers for NumPy code gain on them.
7. <a id="ref-7"></a>U. Bondhugula, A. Hartono, J. Ramanujam and P. Sadayappan. 2008. A practical automatic polyhedral parallelizer and locality optimizer. In *Programming Language Design and Implementation (PLDI '08)*, 101–113. <https://doi.org/10.1145/1375581.1375595>. Pluto: affine loop nests reordered and tiled under a cost model.
