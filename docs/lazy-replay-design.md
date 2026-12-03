# Trace and replay in the lazy layer: what a small call costs, and what a loop can be

This is a design for the prototype of the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md), [`prototypes/lazy/`](../prototypes/lazy)). Nothing here is in the package, and nothing here is built yet: the stages below are built in pull requests stacked on this one, and each brings its figures back to this document.

Fusion gains where a program is expressions on large arrays. Where a program is a loop on small arrays or on single elements, the fused run is behind the eager program with the same kernels, at 0.43x in the worst case ([lazy-fusion-design.md](lazy-fusion-design.md#small-arrays-the-graph-costs-more-than-the-program)). This design is about those programs. It asks what a small call costs and who is paid for it, and proposes three things in order: a small call made by the loop NumPy would run, without NumPy's way to it; small calls that wait on a tape and are replayed together, so that an intermediate nobody holds is never an array; and a number kept as a number. It then says what lifting a loop's index would take, and what it could give.

## Summary

- **A program on small arrays writes no graph, so there is no graph to remember.** With fusion on, a call that gives fewer than 32,768 elements is made at once by the C core. What such a program is behind by is not the cost of writing nodes: it is NumPy's own call, which the layer makes for every operation, and a lazy array around each result. See [Where the time goes](#where-the-time-goes).
- **NumPy's call on sixteen elements is 259 ns, of which the arithmetic is under 20.** About 145 ns is NumPy finding the loop to run and 80 ns is the new array. The interpreter's call into C is 20 ns. Those three are what any design can take from, in that order of difficulty.
- **Stage 1: a small call is made by its loop.** For an element-by-element ufunc on arrays of one element type, the loop NumPy would run is in the ufunc's own table. The core finds it once and calls it on the operands' memory. The result has NumPy's bits because it is NumPy's loop, or the kernel `hotkernels.install()` put in its place. Measured on a throwaway module: 163 ns for NumPy's 259. See [A call made by its loop](#stage-1-a-call-made-by-its-loop).
- **Stage 2: small calls wait on a tape and are replayed together.** The trace is a tape of steps, each one loop and where its operands are. It is replayed when a value is needed or a write is made. A result nobody holds by then was never an array: it is a buffer the next step reads. Estimated at 85 ns a step for today's 291. See [The tape](#stage-2-the-tape).
- **Whatever the tape cannot do exactly, it gives back as nodes.** A step that raises a floating-point flag, a strict array, a recording: the steps not yet replayed become the nodes the layer would have written, with their lines and their error settings, and the layer's existing rules compute them. The tape adds no rule about a value, a warning or an error.
- **Stage 3: a number is a number.** One element of a float64 array is held as a C double's worth of object, and arithmetic on two such numbers is the processor's, checked for the cases NumPy warns about. This is what a loop over single elements needs; the tape does nothing for it. See [Numbers](#stage-3-numbers).
- **Lifting a loop's index into one C loop cannot be done from where the layer stands.** The interpreter runs the loop and calls the layer once for every operation of every turn; nothing the layer does when called makes the next call not happen. The floor is the interpreter's call, about 20 ns an operation. Past it the layer would have to run the loop itself, which means reading the function's source. What that would give is measured first and decided on the figure. See [Lifting the index](#lifting-the-index).
- **Polyhedral compilation is not the next step, and may never be one.** It reorders a loop nest that is already compiled. The loss here is that the loop is interpreted. See [Related work](#related-work).

## Where the time goes

### No graph on small arrays

With `fuse.enable()`, "what is small is done as the program writes it" ([lazy-fusion-design.md](lazy-fusion-design.md#as-the-graph-is-built)): a call that gives fewer than 32,768 elements, on arrays that have their values, is NumPy's call, there and then, and its result is a lazy array that holds the value. No node is written, nothing is planned, and nothing is computed later. That was decided because a node costs about a microsecond through its life and NumPy's whole call on a hundred elements a third of one.

So the first idea one has for a loop, to remember the graph of its body and not write it again on the next turn, has nothing to work on. The fused run of `make_decision`, of the recurrent network or of the Gauss-Seidel stencil is the eager program with a lazy array around each value.

### What one small call is made of

Timed on the Apple M1 Pro, a loop of 200,000 calls, the quickest of 7, on two float64 arrays of 16 elements. Other work ran on the machine (load averages of 14 to 18), so read the differences and not the last digit.

| | ns a call |
|---|---|
| The interpreter calling a C function that does nothing | 20 |
| The same, and a new array of 16 elements made and freed | 100 |
| The same, and `add`'s float64 loop called on the two arrays, with the floating-point flags cleared before and read after | 163 |
| `np.add(a, b)` | 259 |
| `a + b` on two lazy arrays, today ([lazy-fusion-design.md](lazy-fusion-design.md#as-the-graph-is-built)) | 291 |

At 1,000 elements the direct call is 328 ns for NumPy's 497, and at 8,000 it is 1,657 ns for 1,901: the difference stays near 100 to 250 ns while the arithmetic grows, so what follows matters below a few thousand elements and not above.

- **About 145 ns of NumPy's call is the way to the loop:** parsing the arguments, finding the element types, choosing the loop, deciding how to walk the operands, reading the error settings. For two contiguous arrays of one type and one shape every one of those answers is the same on every turn of a loop.
- **About 80 ns is the result:** an `ndarray` object and its memory, made and, for an intermediate, freed one call later.
- **About 20 ns is the interpreter's call into C,** and under 20 ns is the arithmetic.
- **The layer adds 15 to 116 ns to NumPy's call** ([what a call made at once costs](lazy-fusion-design.md#what-a-call-made-at-once-costs)), which is all that issue 310 could work on. It is the smaller part.

A number costs less to begin with: NumPy reads `a[3]` in 48 ns and adds two of its scalars in 51 ns, against 79 ns and 98 ns on lazy arrays.

### What the programs behind are made of

Counted with every call a node, on the corpus's large size:

| Program | A turn of its loop | Fused against the eager program with the kernels |
|---|---|---|
| `make_decision` | `np.argmin(abs(E[i] - symbols) ** 2)` and one element stored: three operations on 32 complex numbers, none of whose results the program holds; a reduction; two elements | 0.72x |
| `char_rnn` | Matrix products, sums, `tanh` and `exp` on 100 to 10,000 elements, and in-place updates | 0.87x |
| `perceptron` | Matrix products and arithmetic on 8,000 elements | 0.94x |
| `seidel_2d` ([issue 298](https://github.com/sofeikov/hotkernels/issues/298)) | `A[i, j] += A[i, j - 1]; A[i, j] /= 9.0`: four elements read, two operators on numbers, two elements written | 0.43x to 0.48x |
| `syrk` | A row scaled in place, then for each column a product of a number and a column added to the row | 0.59x to 0.61x |
| `local_maxima` | One element compared with one neighbour, and a boolean written | 0.74x to 0.75x |

And at each corpus program's small size nine programs are behind the eager program with the kernels, at 0.72x to 0.94x ([lazy-fusion-design.md](lazy-fusion-design.md#small-sizes)), by the same cost.

Three kinds of work are in that table: arithmetic on small arrays whose results are read once and dropped; arithmetic on numbers taken out of arrays; and calls that are not element by element (a matrix product, a reduction, a selection). The three stages are for the first, the first again, and the second. The third kind is left where it is.

## What "trace and replay" means here

A tracing compiler [[1]](#ref-1) [[2]](#ref-2) watches a loop run once, records the operations it performed as a straight line with a guard wherever the program could have gone another way, compiles that line, and from then on runs the compiled line in place of the interpreter until a guard fails. Two things in that sentence are not available to the layer.

- **The layer does not run the loop.** It is a library the interpreter calls. It sees `a + b` when the interpreter reaches it, and has no say over whether the interpreter reaches the next operation. A tracing compiler replaces the interpreter for the length of the trace; the layer cannot.
- **The layer generates no code,** and this design does not change that. What it has in place of a compiler is loops that already exist: NumPy's own for each ufunc and element type, and the kernels of `hotkernels` where they are installed.

What is left of the idea is what this design builds.

- **The trace** is the list of small calls the program made since the last time a value was needed, written down as loops and operands and not made. It is the tape of [stage 2](#stage-2-the-tape).
- **Replay** is running that list, in order, by calling each loop.
- **A guard** is what makes a remembered answer safe to use again. Stage 1's is the oldest kind there is, the inline cache [[3]](#ref-3): the answer to "which loop does this call run" is kept with the question's key, the ufunc and the element type of its operands, and CPython's own interpreter does the same for its bytecodes [[4]](#ref-4).

## Stage 1: a call made by its loop

### What is taken

A call the core would make at once today ([`ufunc_on`](../prototypes/lazy/_core.c)), when all of this holds:

| | |
|---|---|
| The callable | A ufunc on a list in the core, with one output: the arithmetic operators, the comparisons, `negative`, `absolute`, `square`, `sqrt`, `reciprocal`, `maximum`, `minimum`, `exp`, `log`, `tanh` and the others that are element by element. A ufunc not on the list is NumPy's call as before |
| The operands | Arrays of one element type among float64, complex128 and float32, in native byte order, aligned, C-contiguous, of one shape with at least one dimension; and at most one number in place of an array: a Python `float`, a Python `int` a double holds exactly, a Python `complex` beside complex128, or a NumPy scalar of the arrays' type. A number beside float32 is left to NumPy, whose rule for it reads the value |
| The result | Fewer than 32,768 elements, as for any call made at once |
| The layer | Nothing observes it, as for the other quick roads |

Everything else goes where it goes today.

### How the loop is found, and why it is NumPy's answer

A ufunc keeps its loops in a table of its own, with the element types each takes (`PyUFuncObject.functions` and `.types`). For operands that are all of one built-in type NumPy runs the first loop of the table whose inputs those operands can be given without loss, and the core finds it the same way: the first entry each input can be safely cast to, taken only if its inputs are then exactly the operands' type. If the first such entry would cast, the call is NumPy's. The answer is kept by ufunc and element type.

- **It is the loop NumPy calls, at the address NumPy reads it from.** `hotkernels.install()` replaces loops through `PyUFunc_ReplaceLoopBySignature`, which writes into the same table ([`hook_loop.c`](../hotkernels/src/hotkernels/_binding/hook_loop.c)). The core reads the table at each call, so an installed kernel is what it calls, and `uninstall()` is seen at once. What is remembered is where in the table the loop is, not the loop.
- **It is called as NumPy calls it for these operands.** For arrays NumPy can walk as one run it calls the loop once with the count of elements and each operand's step, and a step of zero for a number. The conditions above are the ones under which NumPy does that. The result is new memory in C order, as NumPy's is for operands in C order.
- **A number is given as NumPy gives it:** converted to the loop's type and read with a step of zero. A Python `float` beside float64 or complex128 converts exactly.

### Floating-point exceptions

The core clears the processor's flags before the loop and reads them after. If overflow, division by zero, an invalid operation or underflow is raised, the result is dropped and NumPy's call is made on the same operands: the warning or the error, its words and its line are NumPy's, under whatever `np.errstate` is in effect. That is what a fused kernel does already ([lazy-fusion-design.md](lazy-fusion-design.md#floating-point-exceptions)). A comparison of a NaN raises a flag NumPy does not report; it is computed twice and reported by neither.

### What it should give

163 ns for 259 on sixteen elements, before the lazy array: a small call that is today 12% dearer than NumPy's would be a quarter cheaper. `make_decision` has three such calls a turn of about 1,400 ns.

## Stage 2: the tape

### What it is

A call stage 1 would make is, with the tape, written down and not made.

- **A step** is the loop's place in its ufunc's table, the element count, and where each operand is: an array that has its values, by a reference to the `ndarray`; a number, by its value; or the result of an earlier step, by that step's number.
- **The result is a lazy array that holds a slot of the tape** where today it holds a value. Its shape and element type are known, as a lazy array's always are.
- **The tape is one array of steps in the core,** a few hundred long. It is not a graph: a step has no object, and nothing but the handles the program holds refers into it.

### When it is replayed

Before anything else happens. The tape is replayed, in order and to its end, when

- a value on it is needed, by anything: a call that is not a step, `float()`, an index, a truth test, `gather()`, a view;
- **any write is made through the layer,** to any array, or any call is made that the layer does not know to be free of writes;
- a lazy array that has its values is handed out as an `ndarray`;
- the error settings change, a recording starts, or the tape is full.

One function is the way to a lazy array's value in the core (`value_of`), and one property in Python (`LazyArray._cell`). Both replay the tape before they answer. So do the roads that write. The only code that reads memory with the tape not empty is a step being written down, and a step only reads.

- **So every write the program makes finds the memory as the eager program would have it,** and every step reads what the eager program would have read, with one exception that the layer already has: an `ndarray` the program holds, written directly and not through the layer, between a step being written and the tape being replayed ([what differs from NumPy](lazy-design.md#what-differs-from-numpy), the third point). Today that difference does not exist for small arrays under fusion, since they are computed on the line. With the tape it does, until the next replay. It is the price of this stage.

### What is never an array

When the tape is replayed, each step's result goes to one of two places.

- **A new array,** if a lazy array still holds the slot. The array is the lazy array's value from then on, exactly as if the call had been made at once.
- **A buffer of the tape's own,** if nothing does. `abs(E[i] - symbols) ** 2` is three steps whose first two results the interpreter dropped as soon as the next step was written: they are read once, from the buffer, and no `ndarray` is made for them.

A slot is a small object the lazy array refers to and the tape refers to. Whether anything holds it is its count of references, which CPython keeps exactly. A count that is too high costs an array and never a value.

### What the tape gives back

The tape is the quick road of something the layer already defines: a deferred call is a node ([lazy-design.md](lazy-design.md#the-node)), and the node's rules say what its value, its warning, its error and its line are. Wherever the tape cannot be sure it is giving exactly that, the steps not yet replayed are made into those nodes, and the layer goes on as if it had written them in the first place.

- **A step that raises a floating-point flag.** Its result is dropped, and it and every step after it become nodes, with the line each was written on and the error settings each was written under. `evaluate` computes them when they are needed: the warning names the line that wrote the operation, an error under `np.errstate(over="raise")` is raised by the gather that needs it and stays raised, and a later step that reads a failed one fails with it. All of that is `evaluate`'s today.
- **A strict array, a recording, a tool that meters calls.** The same.

For that the tape keeps, with each step, the code object and the instruction the program was at, and with the whole tape the error settings it was written under: a change of settings replays the tape first.

### What it should give

A step written down is the interpreter's call, a look at the operands, a slot, a lazy array and the line: estimated at 70 ns. Replayed, it is the loop and a look at the flags: about 15 ns. Against 291 ns today for a result nobody holds, and against 195 ns after stage 1. A result that is held still costs its array, 80 ns.

### What it does not take

A reduction, a matrix product, a selection, an index by arrays, a write: each replays the tape and is made as today. A reduction is not a step because NumPy's sum adds in pairs over blocks whose size depends on how the array is walked, and the loop called once is not sure to add in the same order.

## Stage 3: numbers

`A[i, j]` of a float64 array that has its values is today a lazy array that holds an `np.float64`, and `x + y` on two such is the NumPy scalar's own operator, called on the two objects. Handing out the `np.float64` itself was tried and reverted ([lazy-fusion-design.md](lazy-fusion-design.md#what-a-call-made-at-once-costs)): a NumPy scalar beside a lazy array is NumPy's road, 250 ns longer.

- **The lazy array holds a Python `float`** in place of the `np.float64`. It is the same eight bytes, made from a list the interpreter keeps where NumPy's scalar is allocated, and it is still inside a lazy array: the type of `A[i, j]` does not change.
- **It becomes an `np.float64` when something asks for the value.** A Python `float` and an `np.float64` are not the same to NumPy: beside a float32 array the first gives float32 and the second float64. So the value the layer hands on, to NumPy or to a node, is always the `np.float64`, made at that moment.
- **Arithmetic on two such numbers is the processor's.** `+`, `-`, `*` and `/` on two doubles give the bits NumPy's scalar gives, since both are one IEEE operation. Where NumPy would warn, the scalar's own operator is called on two `np.float64` objects, and the warning is NumPy's: a result that is not finite, or one below the smallest normal number from a product or a quotient.
- **An element is read and written without NumPy.** `A[i, j]` with two Python integers on a two-dimensional float64 array is a bounds check and a load; `A[i, j] = x` with such a number is a store. Anything else about the index is NumPy's, as today.

The Gauss-Seidel stencil's inner statement is seven calls from the interpreter: four elements read, two operators, and two stores (a third store is the one Python makes after `/=`, which the core already answers without work). The estimate is 35 to 45 ns each for NumPy's 40 to 51 and today's 56 to 98.

## Lifting the index

### What it would be

The body of `for j in range(1, N - 1): A[i, j] += A[i, j - 1]; A[i, j] /= 9.0` is the same seven operations on every turn, with `j` one larger. Lifted, it is one loop in C over `j`. That loop takes a few nanoseconds a turn where the interpreted one takes several hundred: it is where a compiler for NumPy code gets a hundredfold [[5]](#ref-5).

### Why the layer cannot do it

**The interpreter makes seven calls into the layer on every turn whatever the layer does.** The layer could recognise the body after two turns, see that each index is the loop's variable plus a constant, and know exactly what the remaining turns will ask. It still cannot make them not be asked. It could answer each call more cheaply, by checking that it is the call it expected and doing nothing else, and compute all the turns in one loop of its own at the end. But the calls are the cost: 20 ns each for the interpreter to get into C and back, and about as much again to hand back a lazy array, against a few nanoseconds for the arithmetic. With stage 3 a turn is already within a small factor of that floor, and with stage 2 a step is.

So lifting, from where the layer stands, can take what replaying a tape costs per step, about 15 ns, and no more. **It is measured before anything is built:** once stages 2 and 3 are in, the time spent replaying is counted for each loop program, and that share is the most that lifting could remove. If it is under a tenth of any program's run, lifting is not built, and this section says so with the figures.

### What it would take to go past the floor

The layer would have to run the loop. Three ways, none proposed here:

- **Read the function.** A decorator that takes a function's source, finds its loops, and runs them compiled, as Numba [[5]](#ref-5) and the frameworks NPBench compares [[6]](#ref-6) do. It is the only one of the three that is sound, and it is another product: the user marks a function, and the layer needs a compiler. [lazy-design.md](lazy-design.md#a-decorator-on-one-function) has a decorator as another way in, for another purpose.
- **Run ahead.** After a few turns, compute the turns to come before the interpreter asks for them, and answer each call from what was computed. The layer does not know how many turns are left, so it would have to undo the ones the loop never reached. The calls are still made.
- **Reach into the interpreter:** read the loop's iterator off the frame and advance it. It rests on structures CPython does not publish and changes between versions, and it changes what the loop's variable holds after the loop.

## Related work

- **Tracing compilers** [[1]](#ref-1) [[2]](#ref-2) are where the words come from, and [What "trace and replay" means here](#what-trace-and-replay-means-here) says what of them carries over: the record and the guard, not the compiled code and not the control of the loop.
- **Inline caches** [[3]](#ref-3) [[4]](#ref-4) are stage 1: the answer to a dynamic question kept at the place that asks it, with the key that makes it valid.
- **Polyhedral compilation** [[7]](#ref-7) models a nest of loops whose bounds and subscripts are affine in the loop variables as integer points in a polyhedron, and finds reorderings that keep every dependence: interchange, skewing, tiling, fusion of loops, parallel execution. Five of the programs of issue 298 are PolyBench kernels as NPBench carries them [[6]](#ref-6), so the question is fair. It is the third of three steps, and the layer is at the first: the loop has to be captured, then run without the interpreter, and only then is its order worth changing. A legal reordering keeps each element's operations in their order, so it would keep NumPy's bits, reductions apart; that is in its favour if the layer ever runs loops.
- **To go further** one would study how a tracing compiler decides where a trace starts and how it leaves one [[1]](#ref-1), and Pluto's cost model for tiling [[7]](#ref-7).

## What is measured, and what is kept

- **The programs.** The corpus at both sizes ([`corpus.py`](../prototypes/lazy/programs/corpus.py)), the ten programs of other codebases, and a new collection of loops, `prototypes/lazy/programs/loops.py`, written after the programs of issue 298 that the fused run is furthest behind on: the Gauss-Seidel stencil, the symmetric rank update, the search for local maxima and the weighted distance. The timing tools run them by name.
- **The figure a stage is judged by** is the fused run under `hotkernels.install()` against the program on plain NumPy, with the eager program under `install()` beside it, the ways in turn, on native hardware, with the load said.
- **A stage is kept** if every test of the layer passes with it, every program gives the eager program's bits, no program of the corpus at its large size is slower by more than a run moves, and the programs it is for are faster. Otherwise it is reverted and this document says what was found.
- **Each stage has a test of its own exactness:** every ufunc and element type on its list against NumPy's call, bit for bit, on random values and on NaN, infinities, signed zeros and denormals, with the warnings compared; and for the tape, the same programs with the tape and without.

## The stages as pull requests

| | Builds | Stacked on |
|---|---|---|
| 1 | This document | `main` |
| 2 | Stage 1, the loop programs and their place in the timing tools | 1 |
| 3 | Stage 2 | 2 |
| 4 | Stage 3 | 3 |

Each brings its figures and what it changed of this design back to this document, in a section "What changed in the building".

## Considered and not proposed

- **Remembering a turn's steps and checking the next turn against them.** A step's answers (which loop, what shape) come from the operands in a few nanoseconds once stage 1 keeps the loop by ufunc and type; there is little left for a memory of the turn to save. It would be needed for lifting, and is not built without it.
- **Fusing a tape's steps into one pass,** as kernels do for large arrays. On 32 elements every operand is in the first-level cache and a pass costs a few nanoseconds. Between a few thousand elements and the limit of 32,768 it may gain, and [Open questions](#open-questions) has it.
- **A write as a step.** `x += y` and `x[i] = v` on the tape would let a whole loop body wait. A write is where the layer's rules are longest ([lazy-design.md](lazy-design.md#writes)): who else sees the memory, which views are alive. The tape stays out of that by replaying before every write.
- **Reductions as steps,** for the reason given under [What it does not take](#what-it-does-not-take).

## Open questions

- **Whether the tape's steps on arrays of a few thousand elements should be handed to the kernel programs.** Fusion stops at 32,768 elements because a computation costs about 6 µs whatever is in it. A tape's replay costs nothing to start. What a kernel program over a tape's steps would cost and gain between 2,000 and 32,768 elements is not known.
- **Whether a difference the layer has for large arrays should exist for small ones.** The tape reads an `ndarray` when it is replayed, not when the step is written. [lazy-design.md](lazy-design.md#open-questions) already asks whether inputs should be copied instead.
- **Reductions.** `x.sum()` ends most expressions on small arrays. What it would take to call NumPy's loop for a sum in NumPy's order is not looked at.

## References

Numbered in the order they are first cited. The authors, title, year and pages of each were checked against the record its DOI resolves to.

1. <a id="ref-1"></a>A. Gal, B. Eich, M. Shaver, D. Anderson, D. Mandelin, M. R. Haghighat, B. Kaplan, G. Hoare, B. Zbarsky, J. Orendorff, J. Ruderman, E. W. Smith, R. Reitmaier, M. Bebenita, M. Chang and M. Franz. 2009. Trace-based just-in-time type specialization for dynamic languages. In *Programming Language Design and Implementation (PLDI '09)*, 465–478. <https://doi.org/10.1145/1542476.1542528>. TraceMonkey: a loop recorded as a straight line with guards, and how a trace is entered and left.
2. <a id="ref-2"></a>C. F. Bolz, A. Cuni, M. Fijalkowski and A. Rigo. 2009. Tracing the meta-level: PyPy's tracing JIT compiler. In *Implementation, Compilation, Optimization of Object-Oriented Languages and Programming Systems (ICOOOLPS '09)*, 18–25. <https://doi.org/10.1145/1565824.1565827>. A tracing compiler for Python, which traces the interpreter and so must own it.
3. <a id="ref-3"></a>L. P. Deutsch and A. M. Schiffman. 1984. Efficient implementation of the Smalltalk-80 system. In *Principles of Programming Languages (POPL '84)*, 297–302. <https://doi.org/10.1145/800017.800542>. The inline cache: the answer to a dynamic lookup kept where the call is made.
4. <a id="ref-4"></a>S. Brunthaler. 2010. Inline caching meets quickening. In *ECOOP 2010 – Object-Oriented Programming*, Lecture Notes in Computer Science, 429–451. <https://doi.org/10.1007/978-3-642-14107-2_21>. Inline caches in an interpreter that generates no code, by rewriting an instruction to a specialised one; CPython's interpreter does this now.
5. <a id="ref-5"></a>S. K. Lam, A. Pitrou and S. Seibert. 2015. Numba: a LLVM-based Python JIT compiler. In *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC*, 1–6. <https://doi.org/10.1145/2833157.2833162>. A function's loops compiled from its bytecode, on a decorator.
6. <a id="ref-6"></a>A. N. Ziogas, T. Ben-Nun, T. Schneider and T. Hoefler. 2021. NPBench: a benchmarking suite for high-performance NumPy. In *International Conference on Supercomputing (ICS '21)*, 63–74. <https://doi.org/10.1145/3447818.3460360>. The suite several of the loop programs come from, and what compilers for NumPy code gain on them.
7. <a id="ref-7"></a>U. Bondhugula, A. Hartono, J. Ramanujam and P. Sadayappan. 2008. A practical automatic polyhedral parallelizer and locality optimizer. In *Programming Language Design and Implementation (PLDI '08)*, 101–113. <https://doi.org/10.1145/1375581.1375595>. Pluto: affine loop nests reordered and tiled under a cost model.
