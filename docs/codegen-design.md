# One compiled loop for a region of the graph

This is a design for a prototype beside the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md)), in `prototypes/codegen/`. Nothing here is in the package.

The layer computes an expression with kernels written beforehand. This design asks what is gained by writing the loop when the program runs instead: take a part of the graph, write one loop for all of it, compile it, and keep it for the next time.

It would reverse a decision. [lazy-pep523-replay-design.md](lazy-pep523-replay-design.md#scope-and-non-goals) says that replay does not generate machine code at run time, and [lazy-laws-design.md](lazy-laws-design.md#what-is-not-proposed) says that a loop for each expression is not proposed. The prototype was written to find out whether reversing it is worth what it costs. It had a bar to pass, set before anything was measured, and [it passed](#the-bar): `veros_eos` runs 4.8 times faster than with today's kernels on one thread and 6.8 times on four. No other program of the corpus gains more than 1.5 times, and most gain nothing.

## Summary

- **The unit is a region, not an expression.** A region is a result and everything that only that result needs, including intermediates that are read many times. Loops for single expressions were tried before and did not gain. See [What was tried before](#what-was-tried-before).
- **Few programs have such regions.** Of the corpus's programs, six have a region that today's kernels compute in more than one pass over memory. The equation of state is the extreme: 363 operations in one region, 64 passes. See [Where regions are](#where-regions-are).
- **It pays only where it saves passes.** A loop for a region the kernels compute in one pass was as slow as 0.6 times the kernels. See [What was measured](#what-was-measured).
- **LLVM compiles the loop,** through `llvmlite`, which has wheels for the platforms of the package. It is 60 MB on Linux and 40 MB on macOS, so it could only ever be an optional extra.
- **The results have to be NumPy's bits.** Every operation is written as one that LLVM may not merge, reorder or drop. `np.log` and its like are NumPy's own loops, called on a block at a time. See [Why the bits are NumPy's](#why-the-bits-are-numpys).
- **When anything is unusual, nothing changes.** What the generator does not take goes to the kernels, as today.
- **The judge cannot check these loops,** since they do not exist until a program runs. The generator is checked instead, with random graphs. See [How it is checked](#how-it-is-checked).

## What was tried before

[lazy-fusion-design.md](lazy-fusion-design.md#the-best-a-kernel-for-it-could-do) timed one C loop for each whole expression in place of a program of kernels. On the equation of state's 35 expressions it was slower, 29.2 ms against 25.9 ms on an Apple M1 Pro. The reason given there is right: each loop reads a dozen arrays from memory at once.

Those arrays are the point. An expression in the layer is a tree, and an intermediate that several expressions read is written to memory by one and read back by the others. The equation of state has only three inputs. The dozen arrays are its own intermediates.

A loop for the whole region reads the three inputs, keeps the intermediates in registers or in a small buffer, and writes one result.

```mermaid
flowchart TB
    subgraph now["Today: a pass for each expression"]
        direction LR
        i1[("3 inputs")] --> e1["kernels: expression 1"] --> t1[("intermediate array")] --> e2["kernels: expression 2"] --> t2[("intermediate array")] --> e3["... 64 passes"] --> r1[("result")]
        i1 --> e2
        i1 --> e3
        t1 --> e3
    end
    subgraph then["One loop for the region"]
        direction LR
        i2[("3 inputs")] --> l["one loop: 363 operations"] --> r2[("result")]
    end
    now ~~~ then
```

Choosing what to put in one loop is a known problem. Bohrium [[1]](#ref-1) states it as cutting a graph of array operations into parts under a cost model, and Weld [[2]](#ref-2) fuses across the calls of several libraries before it generates code. This design takes the simplest useful cut, one result at a time, and leaves the cost model out until there is something to weigh.

## Where regions are

Counted over the corpus at its large size, with the graph each program really makes. A pass is one group of kernels or one NumPy call. The last column counts the regions the prototype gives a loop.

| Program | Operations in its largest region | Passes today | Regions given a loop, of those found |
|---|---|---|---|
| `veros_eos` | 363 | 64 | 1 of 1 |
| `veros_tke` | 34 | 11 | 5 of 23 |
| `veros_isoneutral` | 7 | 3 | 17 of 93 |
| `attention` | 7 | 3 | 8 of 8 |
| `hdiff` | 5 | 2 | 2 of 4 |
| `black_scholes` | 2 | 2 | 2 of 7 |

In every other program each region is one pass already or there are no regions, so there is no memory traffic left for a generated loop to remove.

Three things end a region, and each hides some of what a fuller version could reach: a write into an array, a view of an intermediate such as `flux[1:] - flux[:-1]`, and a reduction.

## How it works

```mermaid
flowchart LR
    g["pending graph"] --> f["fuse.plan: today's groups"]
    g --> r["find regions"]
    f --> c{"does a region need<br/>more than one pass?"}
    r --> c
    c -- no --> k["kernels, as today"]
    c -- yes --> s["write the loop"] --> l["compile, or take it<br/>from the cache"] --> p["run on the worker pool"]
    p -- "floating-point warning" --> n["NumPy, call by call"]
```

The layer asks `evaluate.planner` for a plan before each computation. The prototype puts its own planner there. It asks `fuse.plan` first, then replaces the groups inside a region by one group of its own. A group has the interface it has today, so `evaluate` does not change.

**Finding a region.** The nodes are walked once from the newest. A node joins a region when every reader of it is in that region, the program holds no name for it, and it is element by element on float64 or a mask. Any other node that qualifies starts a region of its own. No path can leave a region and come back, so one loop can always compute it.

**Writing the loop.** Each operation becomes one instruction on four elements, with a loop of single elements for what is left over. An operand is read along the innermost axis in one of three ways, which are part of the code: next to each other, one value for the whole row, or at a step. Lengths, the other strides, addresses and numbers are arguments, so one loop serves every size.

**Mathematics functions.** `np.log` cannot be one instruction. The row is cut into blocks of 1,024 elements and the body into stages. One stage computes what the function needs into a buffer, the function is called on the buffer, and the next stage goes on from there. The function called is NumPy's own inner loop, taken from its ufunc.

**Running.** The outermost axis is divided among the threads of `hotkernels._pool`. The compiled function has the signature the pool calls, so no C is added.

**Keeping it.** A compiled loop is remembered by the region's operations and by how its arrays lie. The first computation of a region pays for the compiler. A cache on disk is left out of the prototype.

**Not looking twice.** A graph in which no region was worth a loop is remembered by its length, two of its lines and its shape, and one like it is searched again only the second, fourth, eighth time and so on. Such a description can be wrong about a graph, which costs a loop that could have been used and never a result.

## Why the bits are NumPy's

LLVM assumes by default that nobody looks at the floating-point flags and that one rounding is as good as another nearby. Both are wrong here. The loop is written with LLVM's constrained floating-point operations [[3]](#ref-3), with the rounding given and exceptions strict: the compiler may not merge a product and a sum, compute something the program did not, or drop something it did.

- **Order.** Operations are written in the program's order, on its operands. Nothing is regrouped.
- **Vectors.** The loop is written on vectors of four. LLVM is not asked to find them, which also makes compiling quicker.
- **Maxima and minima.** On x86-64 NumPy gives the first operand when it is NaN and the second of two zeros. The loop spells that out.
- **Functions.** They are NumPy's loops, so they have NumPy's bits without `inexact=True`.
- **Warnings.** The pool clears the processor's flags before a job and collects them after. NumPy's loop for `np.tanh` clears them too, so the loop keeps them over each call. If an operation raised a flag that the program's `np.errstate` does not ignore, the result is dropped and NumPy computes the region call by call, which gives its warnings and errors at the right lines. The loop always writes to new memory, so there is nothing to undo.
- **One exception.** When an operation meets two NaNs of different bits, which one comes out is not promised. The kernels do not promise it either ([lazy-fusion-design.md](lazy-fusion-design.md)).

## How it is checked

A kernel meets the judge before a program meets the kernel. A generated loop cannot, so the generator is what gets tested. Csmith [[4]](#ref-4) tests C compilers with random programs, and the same is done here, with an easier reference: NumPy itself.

- **Random graphs.** Operations, sharing, shapes, broadcasting, strides and values are drawn at random, with NaN, infinities, both zeros and subnormal numbers among the values. Each graph is computed by NumPy and by the generated loop and compared bit for bit.
- **It has to have run.** Each test asserts that a generated loop computed the graph. Falling back to NumPy would otherwise pass every test.
- **Warnings.** The same warnings have to be issued, and `np.errstate(all="raise")` has to raise.
- **Programs.** Each corpus program with a region is compared with NumPy at both sizes.

What this does not give is the judge's guard pages: a test cannot show that a loop never reads one element too far. The prototype places arrays against an inaccessible page in one test. A shipped version would need the judge's harness for generated code.

## The bar

Set before the prototype was written. All on native hardware, against today's fusion with the same threads. If any of the three had failed, code generation would not have been worth its dependency and its risk.

| | Bar | Measured |
|---|---|---|
| 1 | `veros_eos` at least 3x faster once its loop is compiled | 4.8x on one thread, 6.8x on four |
| 2 | Every result has NumPy's bits | Yes, in the tests, in the random graphs and in every program of the corpus that was timed |
| 3 | Compiling pays for itself within 10 runs of that program | Within one |

It passed. What that does not say is that the package should have it: see [What the numbers say](#what-the-numbers-say).

## What was measured

On an Intel Core i5-14600KF, Linux, with the corpus's large inputs, by [prototypes/codegen/measure.py](../prototypes/codegen/measure.py): the quickest of 15 runs of each way, timed in turn. "Kernels" is the lazy run with fusion and `hotkernels.install()`, "loops" the same with generated loops added.

| Program | NumPy, ms | Kernels, 1 thread | Loops, 1 thread | | Kernels, 4 threads | Loops, 4 threads | |
|---|---|---|---|---|---|---|---|
| `veros_eos` | 338.9 | 99.9 | 20.8 | **4.81x** | 60.2 | 8.8 | **6.83x** |
| `veros_tke` | 224.1 | 148.2 | 111.6 | 1.33x | 127.0 | 95.8 | 1.33x |
| `hdiff` | 265.2 | 63.8 | 50.7 | 1.26x | 46.9 | 32.8 | 1.43x |
| `veros_isoneutral` | 452.4 | 283.7 | 281.1 | 1.01x | 234.4 | 165.1 | 1.42x |
| `black_scholes` | 104.2 | 71.7 | 73.3 | 0.98x | 67.1 | 58.3 | 1.15x |
| `attention` | 46.5 | 35.1 | 35.7 | 0.98x | 37.4 | 32.5 | 1.15x |

- **Programs without such regions** are level with the kernels. The five that spend the most on planning, `cavity_flow`, `gray_scott`, `wave`, `azimint_naive` and `pandas_sales`, were within 2% either way. Before the planner learned not to look twice, four of them were 13% to 17% slower.
- **A loop for every region,** whether or not it saves a pass, is worse: 0.59x on `gray_scott`, 0.60x on `cavity_flow` and 0.62x on `wave` with four threads. `veros_tke` is the one program it helps, 1.43x in place of 1.33x.
- **The first run** of `veros_eos` takes 68 ms on one thread, compiling included, which is less than the kernels take. Where a loop saves less it takes longer to earn: 2 to 3 runs on `veros_tke`, and never on one thread for the two programs that gain nothing there.
- **With freed memory kept** by the C library in place of being given back, which could have favoured the kernels' many temporaries, `veros_eos` is 4.05x on one thread and 6.7x on four.
- **The kernels' times are today's.** The repository's own `fusion_time.py`, with replay on, gives 100.5, 149.4, 63.1 and 282.7 ms on one thread for the first four programs.

### What the numbers say

The gain is real where a program computes one result through many shared intermediates, and there it is far beyond what more kernels could give. One program of the corpus is like that. For the others the package would take on a compiler of 60 MB, and code the judge cannot see, for between nothing and 1.4 times.

So the prototype answers whether it can be done and not whether it should be. What would settle that is how common programs like the equation of state are among users: codes of physics with long formulas on whole arrays, and that is a question to ask of programs outside this corpus before more is built.

## What a user would see

These names are proposals, and the prototype has none of them.

```bash
pip install "hotkernels[codegen]"
```

```python
hotkernels.install(replay=True, codegen=True)
```

The program does not change. Without the extra, `codegen=True` does nothing and `report()` says why, as it does for replay on a Python it does not support.

## What the prototype leaves out

- float32, integers and complex numbers.
- Writes, reductions and views inside a region, and regions with several results.
- ARM64. The generated code is general apart from maxima, minima and the width of a vector, but nothing was run there, so the generator declines.
- `install(replay=True)`. The prototype works for programs run with `get_lazy()`.
- A cache on disk, compiling in the background, and any limit on the memory compiled code takes.

## Open

- **Whether a dependency of 60 MB is acceptable** as an extra, for a package of 0.4 MB.
- **Which regions pay.** Saving a pass is the rule here, and the measurements bear it out, but it counts every pass as one whatever it costs. The regions of two operations in `black_scholes` and `attention` gain nothing on one thread. A cost model like Bohrium's would weigh them.
- **How a generated loop meets the judge.** The judge's memory and register checks work on a symbol in a library, and generated code could be written out as one.
- **Compiling while the program waits.** The kernels could serve a region until its loop is ready.

## What changed in the building

- **Regions reach across functions.** The first count of regions, 296 operations and 34 passes for the equation of state, ended a region at each `np.log`. A loop can call one, so its regions are larger, and three more programs have some. The tables above are the prototype's.
- **An inner operation has the shape of its region.** One of fewer elements would be computed again for each element it is spread over. The design did not say so.
- **Masks are taken from their own groups.** Fusion computes comparisons as packed masks in groups of their own, which a region may replace as it does the kernels'.
- **The flags are kept over calls.** NumPy's loop for `np.tanh` clears the processor's flags, so a division by zero before it was lost.
- **The planner remembers where there is nothing.** Looking for regions took 33 to 80 µs a computation, on programs that make the same small graph hundreds of times.
- **Warnings come in another order.** As with fusion, the layer makes some calls while the graph is still being written, and those warn first. The set of warnings is NumPy's.
- **A limit on calls.** A region that needs more than 64 blocks of memory is left to the kernels.
- **`strict` is not seen by the tests.** With exceptions declared ignored in place of strict, LLVM wrote other machine code for 34 of 60 random graphs, and every test still passed. The setting is kept for what LLVM promises by it, and not because a test needed it.

## References

1. <a id="ref-1"></a>M. R. B. Kristensen, S. A. F. Lund, T. Blum and J. Avery. 2016. Fusion of parallel array operations. In *Parallel Architectures and Compilation (PACT '16)*, 71–85. <https://doi.org/10.1145/2967938.2967945>. Which operations of a NumPy program to fuse, as a problem of partitioning a graph.
2. <a id="ref-2"></a>S. Palkar, J. Thomas, D. Narayanan, P. Thaker, R. Palamuttam, P. Negi, A. Shanbhag, M. Schwarzkopf, H. Pirk, S. Amarasinghe, S. Madden and M. Zaharia. 2018. Evaluating end-to-end optimization for data analytics applications in Weld. *Proceedings of the VLDB Endowment*, 1002–1015. <https://doi.org/10.14778/3213880.3213890>. Fusing across library calls and generating the code, and which optimisations paid.
3. <a id="ref-3"></a>LLVM Project. LLVM Language Reference Manual, "Constrained Floating-Point Intrinsics". <https://llvm.org/docs/LangRef.html#constrained-floating-point-intrinsics>. What the compiler may and may not do with such an operation.
4. <a id="ref-4"></a>X. Yang, Y. Chen, E. Eide and J. Regehr. 2011. Finding and understanding bugs in C compilers. In *Programming Language Design and Implementation (PLDI '11)*, 283–294. <https://doi.org/10.1145/1993498.1993532>. Testing a compiler with random programs.
