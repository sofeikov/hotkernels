# One compiled loop for a region of the graph

This is a design for a prototype beside the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md)), in `prototypes/codegen/`. Nothing here is in the package.

The layer computes an expression with kernels written beforehand. This design asks what is gained by writing the loop when the program runs instead: take a part of the graph, write one loop for all of it, compile it, and keep it for the next time.

It would reverse a decision. [lazy-pep523-replay-design.md](lazy-pep523-replay-design.md#scope-and-non-goals) says that replay does not generate machine code at run time, and [lazy-laws-design.md](lazy-laws-design.md#what-is-not-proposed) says that a loop for each expression is not proposed. The prototype is there to find out whether reversing it is worth what it costs. It has a bar to pass, [set before anything was measured](#the-bar).

## Summary

- **The unit is a region, not an expression.** A region is a result and everything that only that result needs, including intermediates that are read many times. Loops for single expressions were tried before and did not gain. See [What was tried before](#what-was-tried-before).
- **Few programs have such regions.** Of the corpus's programs, four have a region that today's kernels compute in more than one pass over memory. The equation of state is the extreme: 296 operations in one region, 34 passes. See [Where regions are](#where-regions-are).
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
        i1[("3 inputs")] --> e1["kernels: expression 1"] --> t1[("intermediate array")] --> e2["kernels: expression 2"] --> t2[("intermediate array")] --> e3["... 34 passes"] --> r1[("result")]
        i1 --> e2
        i1 --> e3
        t1 --> e3
    end
    subgraph then["One loop for the region"]
        direction LR
        i2[("3 inputs")] --> l["one loop: 296 operations"] --> r2[("result")]
    end
    now ~~~ then
```

Choosing what to put in one loop is a known problem. Bohrium [[1]](#ref-1) states it as cutting a graph of array operations into parts under a cost model, and Weld [[2]](#ref-2) fuses across the calls of several libraries before it generates code. This design takes the simplest useful cut, one result at a time, and leaves the cost model out until there is something to weigh.

## Where regions are

Counted over the corpus at its large size, with the graph each program really makes. A pass is one group of kernels or one NumPy call.

| Program | Operations in its largest region | Passes today | Regions of more than one pass |
|---|---|---|---|
| `veros_eos` | 296 | 34 | 1 of 29 |
| `veros_tke` | 34 | 10 | 6 of 30 |
| `hdiff` | 5 | 2 | 2 of 4 |
| `veros_isoneutral` | 10 | 1 | 1 of 111 |

In every other program each region is one pass already or there are no regions, so there is no memory traffic left for a generated loop to remove. A loop could still beat the kernels inside one pass, and the prototype measures that too.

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

**Keeping it.** A plan is remembered by the structure of the region, and a compiled loop by its text. The first computation of a region pays for the compiler. A cache on disk is left out of the prototype.

## Why the bits are NumPy's

LLVM assumes by default that nobody looks at the floating-point flags and that one rounding is as good as another nearby. Both are wrong here. The loop is written with LLVM's constrained floating-point operations [[3]](#ref-3), with the rounding given and exceptions strict: the compiler may not merge a product and a sum, compute something the program did not, or drop something it did.

- **Order.** Operations are written in the program's order, on its operands. Nothing is regrouped.
- **Vectors.** The loop is written on vectors of four. LLVM is not asked to find them, which also makes compiling quicker.
- **Maxima and minima.** On x86-64 NumPy gives the first operand when it is NaN and the second of two zeros. The loop spells that out.
- **Functions.** They are NumPy's loops, so they have NumPy's bits without `inexact=True`.
- **Warnings.** The pool clears the processor's flags before a job and collects them after. If an operation raised a flag that the program's `np.errstate` does not ignore, the result is dropped and NumPy computes the region call by call, which gives its warnings and errors at the right lines. The loop always writes to new memory, so there is nothing to undo.
- **One exception.** When an operation meets two NaNs of different bits, which one comes out is not promised. The kernels do not promise it either ([lazy-fusion-design.md](lazy-fusion-design.md)).

## How it is checked

A kernel meets the judge before a program meets the kernel. A generated loop cannot, so the generator is what gets tested. Csmith [[4]](#ref-4) tests C compilers with random programs, and the same is done here, with an easier reference: NumPy itself.

- **Random graphs.** Operations, sharing, shapes, broadcasting, strides and values are drawn at random, with NaN, infinities, both zeros and subnormal numbers among the values. Each graph is computed by NumPy and by the generated loop and compared bit for bit.
- **It has to have run.** Each test asserts that a generated loop computed the graph. Falling back to NumPy would otherwise pass every test.
- **Warnings.** The same warnings have to be issued, and `np.errstate(all="raise")` has to raise.
- **Programs.** Each corpus program with a region is compared with NumPy at both sizes.

What this does not give is the judge's guard pages: a test cannot show that a loop never reads one element too far. The prototype places arrays against an inaccessible page in one test. A shipped version would need the judge's harness for generated code.

## The bar

Set before the prototype was written. All on native hardware, against today's fusion with the same threads:

1. **`veros_eos` is at least 3x faster** once its loop is compiled.
2. **Every result has NumPy's bits.**
3. **Compiling pays for itself within 10 runs** of that program.

If any of the three fails, code generation is not worth its dependency and its risk, and this document will say so.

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
- **Which regions pay.** A loop that reads many arrays at once loses to kernels that read two or three. The rule here, more than one pass today, is a guess to be tested.
- **How a generated loop meets the judge.** The judge's memory and register checks work on a symbol in a library, and generated code could be written out as one.
- **Compiling while the program waits.** The kernels could serve a region until its loop is ready.

## References

1. <a id="ref-1"></a>M. R. B. Kristensen, S. A. F. Lund, T. Blum and J. Avery. 2016. Fusion of parallel array operations. In *Parallel Architectures and Compilation (PACT '16)*, 71–85. <https://doi.org/10.1145/2967938.2967945>. Which operations of a NumPy program to fuse, as a problem of partitioning a graph.
2. <a id="ref-2"></a>S. Palkar, J. Thomas, D. Narayanan, P. Thaker, R. Palamuttam, P. Negi, A. Shanbhag, M. Schwarzkopf, H. Pirk, S. Amarasinghe, S. Madden and M. Zaharia. 2018. Evaluating end-to-end optimization for data analytics applications in Weld. *Proceedings of the VLDB Endowment*, 1002–1015. <https://doi.org/10.14778/3213880.3213890>. Fusing across library calls and generating the code, and which optimisations paid.
3. <a id="ref-3"></a>LLVM Project. LLVM Language Reference Manual, "Constrained Floating-Point Intrinsics". <https://llvm.org/docs/LangRef.html#constrained-floating-point-intrinsics>. What the compiler may and may not do with such an operation.
4. <a id="ref-4"></a>X. Yang, Y. Chen, E. Eide and J. Regehr. 2011. Finding and understanding bugs in C compilers. In *Programming Language Design and Implementation (PLDI '11)*, 283–294. <https://doi.org/10.1145/1993498.1993532>. Testing a compiler with random programs.
