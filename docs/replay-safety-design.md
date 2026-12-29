# When replay may stand in for a call

`hotkernels.install(replay=True)` runs a hot function once more with recording objects in place of its arrays, compiles what it recorded into a tape, and runs the tape on later calls. A tape is a list of NumPy operations with no Python in it. This document says when a tape may replace the function, and how the package makes sure of it. The mechanism itself is in [lazy-pep523-replay-design.md](lazy-pep523-replay-design.md).

The rule is one sentence: **a function is replayed only when everything it does is on the tape or fixed by a guard; every other function runs as plain NumPy.** A function that is refused costs a little time. A function that is wrongly accepted gives a wrong number without a message, so each check below refuses when it cannot decide.

For example, `def f(x): return x * x.sum()` is replayed: the sum and the product are both on the tape. `def g(x): log.append(x.sum()); return x` is not: the append is neither on the tape nor fixed by a guard.

## What can go wrong

A tape differs from its function in one of four ways.

1. **An effect is missing.** The function appends to a list, draws a random number or changes a dictionary, and the tape does not.
2. **A value is frozen.** The function computes a Python number from its data, and the tape holds the number of the traced call.
3. **A loop is summarised wrongly.** The recorder looks at the first iterations of a loop and assumes that the others are the same.
4. **An operation is computed wrongly.** The tape holds the right operation, and the engine runs it on the wrong bytes, in the wrong type or in the wrong order.

The first three are closed by limits on what is accepted. The fourth is closed by fixes in the engine.

## Effects: the traced call runs in a namespace of its own

The traced call does not run in the module's globals. It runs as a copy of the function whose globals are a new dictionary, built for this one call. The dictionary holds only the names that the function and its helpers use, and each is one of these:

| The name refers to | The traced call gets |
|---|---|
| The `numpy` module, or a function imported from it | The recording form |
| An array, or a concrete lazy array | A recording array over a private copy |
| A number, a string, `None`, or a tuple of those; a NumPy scalar, a dtype, a scalar type | The object itself, fixed by a guard |
| A Python function of the same module, without a closure | A copy that runs in the same private namespace, checked by the same rules |
| `range`, `len`, `float`, `int`, `bool`, `isinstance` and `abs`, `min`, `max`, `sum` and similar | The recording form, or the builtin itself when it has no effect and keeps nothing |
| Anything else: a list, a generator object, a class, `print`, another module | A stand-in that stops the trace at the first use |

The stand-in stops the trace **before** the object is touched. The recorder looks at the type and the identity of an unknown object and never reads an attribute of it, because an attribute can run Python code: a module may be imported when it is first used. `rng.standard_normal()` stops at the attribute, so the generator is not advanced. The original call then runs as usual. A name that is only used in a branch that is not taken, such as the class in `raise ShapeError(...)`, costs nothing.

**The result of the traced call is thrown away.** The caller always gets the result of the ordinary call, which runs after the trace whether or not a tape came out of it. Nothing is copied from the private arrays back to the real ones. So the ordinary call is the only run that anyone can see, and its effects happen once. The price is one more run of the body, on copies, for each tape, and a second one when a loop has to be unrolled.

**Functions as values.** The copy of a helper can be called, is true, and can be tested for `None`, so `act = act or relu` is recorded. Any other use, such as `ACTIVATION == relu`, a look-up in a dictionary or `str`, stops the trace, since the copy is not the function itself. NumPy's own functions compare and hash as themselves. Of the ufuncs, only those that NumPy defines are called in a trace. A ufunc of `np.frompyfunc` or of another library may run any code.

**Warnings.** A trace gives no warning. An operation that would give one stops the trace, and the ordinary call gives the warning with the user's line. To notice a warning, the recorder puts one entry at the front of Python's list of warning filters. The entry matches only a warning that the trace's own code gives on the tracing thread. `warnings.catch_warnings` is not used: it replaces the filters of every thread for as long as the trace takes, and makes Python show again what it has already shown. An example is `x.shape = s`, of which NumPy warns from version 2.5 on. It replays on earlier versions, and `reshape` replays on every version.

**Exceptions from outside.** A signal handler can raise an exception to end a call after some time. If that happens during a trace, the exception goes to the caller, and the function is not called again. The recorder knows such an exception by a frame that belongs neither to the traced call nor to NumPy, hotkernels or the standard library, by a class of another module, or by being an `OSError`.

**After the trace** the recorder drops everything it refers to, so the caller can resize or free its arguments at once.

An argument may be an array, a Python number, a NumPy scalar, `numpy` itself, a dictionary of names to arrays, or a list of integers. An array is a recording array over a private copy, which keeps its gaps. So a view that spans more than 64 MiB, such as a few columns of a very large table, is left to NumPy. A dictionary or a list is a recording container that can be read, and that stops the trace when it is changed. Any other argument, such as `None`, a string, a tuple or a list of arrays, leaves the function to NumPy, also when the function does not use it. So does a parameter that is keyword-only, or `*args`. For example, `def f(x, mask=None)` is not replayed for a call without `mask`.

The module's own dictionary is never written, so other threads that run code of the same module see their own globals throughout.

The bytecode is checked before the call as well. A function is refused when it stores a global or a closure variable, imports, defines a class, sets an attribute other than `shape`, reads an attribute whose name starts with an underscore, catches an exception, or tests identity with anything but a constant. A test with `is` is refused as well when another path of the function can jump to it, as in `x is (y if flag else None)`. A function that catches exceptions is refused because the handler may run on one call and not on the next, and a tape has no branches. A `with` statement is refused for the same reason, since its object decides what happens to an exception. That includes `with np.errstate(...)` inside the function; around the call it is honoured.

## Values: a recording object never turns into a plain number

A Python number that depends on the data must stay a recording object until it is used in an operation on the tape. Each recording type therefore defines every operation that Python can ask of it, and each one either records or stops the trace. None of them is a subclass of `int` or `float`, because C code reads the number inside such a subclass without asking it. `math.sqrt(x.sum())` stops the trace, and so does `prices[int(x.argmax())]` where `prices` is a list. Where it is an array, the look-up is an operation of the tape.

These are recorded, since they are common and exact:

- `float(s)` of a `float64` result, then `+`, `-` and `*` with an array or another number, and `/` where the divisor cannot be a Python number that is zero, since Python raises an error there and NumPy does not. `x / float(x.sum())` is replayed, and `1.0 / float(x.sum())` is not.
- `int(i)` of an integer result such as `x.argmax()`, used as an index of an array.
- `len(p)` and `p.size` of a selection such as `p = x[x > 0]`, used in arithmetic with a `float64` result.

`float()` of a `float32` or an integer result stops the trace, and so does a function that returns `int(s)`. The exact form exists, a cast to `float64`, but nothing records it yet. A function that returns the result itself, `x.sum()`, is replayed for each of these types.

An `int` argument that is used only as `range(n)` may change between calls. The bytecode decides this before the trace: every load of the name must be the single bound of a `range` call. Any other `int` argument is an ordinary `int` in the traced call, and its value is a guard. A replayed trip count is at least one, since a name that only the loop binds is unbound after none. It may be smaller than the traced one and not larger, because only the traced iterations have been checked against the bounds of the arrays. Temporal-blocked 2D stencils are the exception: their grid bounds are fixed and independent of the trip count, so a trip count used only by a temporal stencil is not capped by the traced value.

A NaN shows which object it is only in a container: `a in (b,)` is true for one NaN and false for two with the same bits. A function that makes or searches containers, or that hands the NaN back to a caller who may, is therefore guarded by the NaN object, and any other by its being a NaN. A function that gets `float("nan")` anew on each call keeps its tape if it only computes with it. A NaN that the function made itself, such as `-fill`, is another object on each call, so returning it stops the trace.

An array or a dtype with metadata is left to NumPy. Views and copies keep the metadata, and the results of a tape have none.

Two arguments may be the same array. The function cannot ask, since `is` between two objects is refused, and the engine gives the call back to Python if arguments that share memory are written to.

## Loops: the later iterations are proved, not assumed

A counted loop is recorded once and run many times. The recorder checks that this is right by induction. It takes the state of the function after one recorded iteration and after the next, and accepts the loop only if

1. both iterations recorded the same operations, and
2. the state after them is the same.

The state is every local variable, followed into its containers. Recording objects are compared by the slot they stand for, and plain values by type and bits. A NaN is compared by its identity too, since the body can see it. A loop beside a `set` is always unrolled: `todo.pop()` goes on from a place inside the set that nothing shows, so two sets that look equal may give different elements next. If both conditions hold, the next iteration starts from the same state, does the same operations and ends in the same state, and so does each one after it. The loop index is a recording object, and any use of it other than an affine index into an array stops the recording of the loop.

For example, in

```python
for t in range(6):
    if t in milestones:
        lr *= 0.1
    w -= lr * g
```

the test `t in milestones` asks the index for its hash, and that ends the loop's recording. In `for i in range(n): out.append(x[i].sum())` the list has one more element after each iteration, so the states differ.

Some state is not in the local variables. A comprehension keeps its list on the interpreter's stack, and `zip(range(n), rates)` keeps an iterator there. Only a `for` statement directly over `range(...)`, with no comprehension of its own around it, is recorded as a loop.

A loop that is not accepted is unrolled: the trace starts again on new copies, and each iteration is recorded by itself, which is exact. The trip count is then a guard. A loop that is too long for that runs as plain NumPy. A loop with a running scalar needs three iterations for the comparison, since its first one starts from a value that was set outside the loop, so one of two iterations is unrolled.

**Running scalars.** A variable such as `s` in `s += x[i].sum()` keeps one slot for its old and its new value. This is right only when the old value is not read after the new one is written. In `ratio = new / old; old = new` it is, so that loop is unrolled.

**Values kept from an earlier iteration.** A recording object names slots of the tape, and each iteration fills the loop's slots anew. An index, a view or a temporary array that is kept for a later iteration would therefore be read there as that of the later one: with `prev = i` at the end of the body, `x[prev]` would be `x[i]`. Before each iteration the recorder takes such objects out of the variables that still hold them. A variable that the body sets first is not affected. If the body reads what an earlier iteration left, the recording of the loop ends and it is unrolled.

**After the loop.** A variable that was set in the loop refers to the slot of the last iteration when the recorder can name that slot. Otherwise it is replaced by an object that stops the loop's recording if it is used.

## Guards: what a tape compares before it runs

A tape compares the arguments as described above, and four other things.

- **Helpers.** The code object, the defaults and the keyword defaults of each helper are compared by pointer, and in full only when one of them differs. Assigning `h.__defaults__` takes effect at the next call. The constants of the code include sets, which are compared in the order of iteration: `for k in {16, 8, 0}` and `for k in {0, 8, 16}` are two programs. A helper with other builtins than its caller is not traced.
- **Tools.** No tape runs while a profiler, a trace function or a tool of `sys.monitoring` is active, for the whole program or for the function, a helper or a function nested in one of them.
- **NumPy.** Each name that the function read from `numpy` is guarded. The dictionary of `numpy` is watched, so an unchanged one costs one comparison. A trace does not start while a function of `numpy` is replaced, because the recorder calls NumPy itself. Functions that it never calls, such as `np.save` and `np.set_printoptions`, do not count. Names of types that old programs assign to, as in `np.bool = bool`, do not count.
- **Globals.** For a global that the traced call did not look at, the guard checks only that the name is bound, and not to `None`, `True`, `False` or `...`. It keeps no reference, not even a weak one, since `ndarray.resize` refuses an array that has one.
- **Floating-point errors and the buffer.** A tape remembers which floating-point flags its trace raised while the caller ignored them, also in operations between constants that leave nothing on the tape. It does not run for a caller that does not ignore them. For example, `x * np.divide(1.0, 0.0)` that was traced under `np.errstate(divide="ignore")` runs as plain NumPy under `divide="raise"`. No tape runs while `np.setbufsize` has set another size than the default, since NumPy divides a sum that converts its elements by that size.

## Arithmetic between scalars

Arithmetic between NumPy scalars is code of its own in NumPy, and a tape runs the loop of the ufunc. The trace stops where the two can differ:

- `+`, `-`, `*`, `//`, `%`, `**`, negation and `abs` of integers, which check for overflow;
- `**` of a `float64` is recorded as `np.float_power`, whose loop calls the C library as the operator does. Any other `**` stops with the exponent -1, 0.5 or 2, with an exponent that depends on the data, and on a processor where NumPy has a vector loop for `np.power`;
- `*`, `//`, `%`, `**`, `abs` and the orderings of complex scalars. The product rounds differently on x86-64, and on ARM64 warns in other cases;
- `%` and `//` of `float16`.

The same holds with a NumPy scalar on the left, as in `np.int64(3) * x.max()`. NumPy passes this to the recorder in the same form as `np.multiply(np.int64(3), x.max())`, so that call runs as plain NumPy too. A Python `complex` on the left of a `float64` scalar stops the trace, because Python computes `1j * x.sum()` itself and returns a Python `complex`. `==` and `!=` stop in either order.

## Reductions

A sum of floating-point numbers depends on the order of the additions, so the tape must add as NumPy does.

- The axes are visited in the order that NumPy's iterator takes from the input, the mask and `out` together. C order wins where they disagree.
- A reduction into an `out` of another type than NumPy's loop stops the trace, except a sum of integers into integers. NumPy keeps the running value in the type of `out`.
- A sum stops the trace where its pairwise runs depend on NumPy's buffer: over several axes with gaps in memory, or with a mask whose memory order is not that of the array. A maximum depends on the order only and is still replayed.
- A floating-point or complex reduction into `out` stops the trace when a reduced axis is reversed, and a masked one stops when it converts its elements to a type that may not hold them.
- An `initial` value whose type the elements' type may not hold stops the trace, since NumPy tells of the overflow. So does `var(mean=m)` where the type of `m` widens the result.

## The engine

| Limit or fix | What it prevents |
|---|---|
| A fused kernel whose output is also an input is called twice, for the whole blocks and for the few elements left over, so that its last block does not overlap the one before | An update applied twice to the last elements |
| A scalar is converted to the type of the loop before the loop reads it | An integer read as the bits of a double |
| Setting a loop index recomputes the views that depend on it | The first iteration reading the last row |
| A result has the memory order that NumPy chose for it: the engine computes it in place as a view of a block in C order, and a returned array is made with the recorded strides | Scrambled elements, and sums that differ in the last bits |
| A bit mask that is needed across a loop keeps its memory for the whole loop | A mask overwritten by another one |
| A selection by bit mask is used only when both branches have the shape and the element type of the result | A read past a row that should be repeated |
| An operation that can raise a floating-point flag, or fail on an index, is kept even if nothing reads its result | A lost warning, `FloatingPointError` or `IndexError` |
| A loop is turned into array operations only when no scalar of its last iteration is read after it | A value left over from before the loop |
| A selection whose length is known only at run time keeps its memory to the end of the tape | A returned selection overwritten by a later temporary |
| `**` is recorded as the operation that NumPy's operator chooses, and stops the trace where that is not known; `**=` writes in place | A different type or last bit, or a lost update |
| The guards compare byte order, alignment and, for an array that is written, the writeable flag | A misread array, or a write to a read-only one |
| The guards compare the builtins that the function uses, not the whole dictionary | A new trace for each result that a prompt displays |
| A running tape is held by the thread that runs it, with the arrays it reads | A crash when another thread clears or evicts the tape |
| A tape works on a copy of an array that it changes. If the process has another thread, only the elements that the tape changed are copied back, since NumPy releases the interpreter lock in its loops and the other thread may be filling another row at that moment | Writes of other threads undone |
| The floating-point flags are read before each operation, not only at the end, since some of NumPy's loops clear them | A lost warning or `FloatingPointError` |
| The floating-point flags of converting a number to the element type are kept, also for a comparison or a minimum, whose own flags NumPy does not report | A lost `overflow encountered in cast` |
| `np.logical_and`, `np.logical_or` and `np.logical_xor` stop the trace beside a number of another type, since NumPy takes its truth value before it converts it | `1e-320` taken for zero beside a `float32` array |
| A flag that an operation sets in the processor but NumPy never reports, such as "invalid" of a comparison or of `np.clip` on x86-64, is dropped | A call that falls back to NumPy for each array with a NaN |
| Elements are divided into runs as NumPy divides them. A loop of NumPy may round one way with vector instructions and another way in the elements left over, and it may pick another of two equal zeros. Arrays of one memory order are given to it as one run. For the rest, if the result can depend on it, NumPy's own iterator makes the runs | A complex product that differs in the last digit, or a zero with the wrong sign |
| A run of one element gets the steps NumPy gives it: zero where NumPy uses its iterator, which it does when the result goes over an operand | Other last digits of a complex product of one element on x86-64 |
| After each operation the engine asks whether the loop set a Python exception, and if so drops the call before anything is written back | A `SystemError` in place of the `ValueError` for an integer to a negative power |
| The product of a column and a row is handed back to Python when it underflows, since BLAS may round `0 + a * b` once | `0.0` in place of `-0.0` |
| A result whose length depends on the data is copied out at its own length, also after a loop has rotated its buffers | Memory left over behind the result |
| A maximum or minimum along an axis is made by NumPy's loop and not by one of the engine | A zero with the wrong sign |
| A dictionary argument must have the keys of the traced call in the same order | A key that a loop over the dictionary never sees |
| An element type is recognised by its type number and not by equality, since `np.longlong` equals `np.int64` | Elements of another scalar type |
| Where NumPy returns a view of an array that nobody else sees (`np.linspace`, `a[:, idx]`, `a.T.reshape(-1)`, `np.mgrid`, `np.nonzero`), the tape makes that array and returns a view of it. A slice of an array without elements is a view too | A result that owns its data where NumPy's does not |
| An assignment that puts a view back in its own place, such as the last step of `a[0] += 1`, is left out only if the key is the same on every call, and the writeable flag is still guarded | A row copied to a computed position and lost |
| A copy within one array goes through a temporary, as in NumPy. NumPy makes none for a one-dimensional target whose source runs in the same direction with another stride, nor for a mask that shares memory with its target. The trace stops there if an element would be read after it was written. `x[:5] = x[::2]` reads ahead of its writes and is replayed | Other values than NumPy's in `x[::2] = x[:5]` |
| A slice of a view that a loop index moves counts as moved by it when the recorder looks for overlaps | A temporary copy that only a later iteration needs |
| An integer scalar that the type of its target cannot hold gives the call back to NumPy | A wrapped number stored without an `OverflowError` |
| A returned array has NumPy's strides also for axes of length one | Another value of `x.strides` |
| Two strided arrays are read together, as columns of one table, only if they lie within one row of each other. The distance is compared in full before it is cut to an `int` | A read from a wrong address when the arrays lie more than 8 GiB apart |
| An array whose own elements share memory, such as a sliding window, is not written by a tape. NumPy computes all of its elements before it stores the first | An element updated once for each window it is in |
| `np.clip` with an array as a bound goes through NumPy's iterator where the memory orders differ, as the other operations do. It stops the trace for a single element, and where NumPy would convert a bound and repeat it | A zero with the wrong sign |
| A selection such as `t = x[m]` is an array of its own on the tape if `x` and `m` are contiguous. Of any other `x`, only `x[m] *= s` is recorded, and `t *= s` stops the trace unless `t` is assigned back | A lost `TypeError` or overflow warning |
| A mask and the array it selects from must have the same length by construction, not only in the traced call | A lost `IndexError` |
| The indices of a gather are checked also when it has no elements to copy | A lost `IndexError` |
| A call with arguments that NumPy refuses, such as `x.max(axis=0, keepdims=None)`, stops the trace | A result where NumPy raises `TypeError` |
| A loop on a tape looks at each step whether a signal or an exception from another thread has come. If so it drops the call, which then starts again as plain Python with the arrays as they were | A Ctrl-C or a time limit that waits until the loop is over |
| At most 64 operations are planned as one expression, 8 for arrays of fewer than 32 elements | A recording that takes seconds for a loop of some hundred steps, since the time grew with the square of the length |
| The product of one column and one row starts from +0, as `@` does. Where BLAS stores `a * b` for `np.dot`, the tape does too, and where it does one for some elements and the other for the rest, the trace stops | A zero with the wrong sign |

## Limits that remain

- **Code that counts the references to an argument.** CPython runs a Python call in another way while a frame evaluation function is installed, and the caller keeps one more reference to each argument for as long as the call lasts. pandas counts those references to find a chained assignment, so while replay is on it does not give its `ChainedAssignmentError` warning for a method that works in place on a selection, such as `df["a"].fillna(0, inplace=True)`. An assignment such as `df["a"][0] = 5` still gives it. The data are the same. `x.resize(n)` refuses an array that something else refers to, so in a function that was called with a temporary array, as in `grow(np.arange(4.0))`, it raises `ValueError`, as it does in plain CPython when the function is called from C. Replay needs the frame evaluation function, so this cannot be put right in it.
- **A call that warns is not recorded.** If an operation of the trace raises a floating-point flag that the caller does not ignore, the trace stops. The ordinary call gives the warning, once, and names the user's line. A function that warns on every call therefore never gets a tape.
- **An operator on a large temporary of another memory order** stops the trace. From 256 KiB on, NumPy computes `a.T * 2.0 - b` in the memory of the product `a.T * 2.0`, which nothing else refers to, and the result has the order of that product. With a name for the product, `t - b` has another order. The recorder refers to every array itself, so it cannot tell the two apart. On some builds of CPython 3.14 NumPy reuses such a temporary only while a frame evaluation function is installed, so there the order of an ordinary call depends on whether replay is on. The elements are the same.
- **One object in two places of the result.** The engine makes a view, a scalar, a list or a dictionary anew for each place, so `return t, t` is recorded only for an array that owns its data. An array whose `shape` was set in place cannot be returned from a tape, because it still owns its data and the tape has a view of it.
- **A builtin exception that C code puts into the thread during a trace** has no frame and is taken for the end of the trace. The ordinary call then runs. A signal handler that computes with NumPy during a trace does so under the error state of the trace.
- **A function of NumPy that was replaced before hotkernels is imported** is noticed only if the module that defines it still has the original.
- **Other threads wait for the whole call.** A tape holds the interpreter lock from its start to its end, as many C extensions do. It works on copies of the arrays that it changes and stores them at the end. If another thread ran in between, what it wrote would be overwritten. For example, `total[0] += 1.0` before a long loop would undo each addition that another thread makes to `total[0]` during the loop. To the other threads a replayed call is one step.
- **A signal handler waits for one operation,** as it does for a call of NumPy. A loop that was turned into array operations is one such operation for each batch.
- **Which NaN comes of two.** When an operation meets two NaNs of different sign or payload, such as `np.nan + -np.nan`, the result is a NaN, but it may be the other one. Which operand comes first is the choice of the compiler that made the loop. The fused kernels of the lazy layer have the same limit, for the same reason ([lazy-fusion-design.md](lazy-fusion-design.md#why-the-bits-are-numpys)). A function that meets only one kind of NaN gets NumPy's bits.

## How it is checked

The tests are in `tests/`, one file for each part:

| File | What it holds |
|---|---|
| `test_replay_safety.py` | Each way of going wrong that is listed at the start |
| `test_replay_guard_safety.py` | What replay admits, what the guards compare, and what a trace may do to the program around it |
| `test_replay_array_safety.py` | Assignments, views, ownership and element types |
| `test_replay_scalar_safety.py` | Scalar arithmetic and reductions |
| `test_replay_engine_safety.py` | The engine |
| `test_replay_optimiser_safety.py` | The optimiser and the fused kernels |

Each runs a function several times on changing data, with replay and without, and compares the values bit for bit, with their types, their memory order, the arguments after the call and the state of the objects the function can reach. A second set asks that the functions which should be replayed still are, so that a limit cannot quietly refuse everything.

A generator of random functions, `tests/replay_programs.py`, does the same for combinations that nobody wrote down. It draws a body from array operations, reductions, in-place updates, selections and loops, and compares each call with plain NumPy.
