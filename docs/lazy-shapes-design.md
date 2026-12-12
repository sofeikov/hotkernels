# Shapes as formulas in the lazy layer

This is a design for the prototype of the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md), [`prototypes/lazy/`](../prototypes/lazy)). It asks what the layer can gain from [shaperules](https://github.com/sofeikov/shaperules), a library that holds NumPy's shape and element-type rules and answers them for sizes that are integers or formulas over names. Three parts are built: a length that is not known has a formula, in [`sizes.py`](../prototypes/lazy/sizes.py), with the tool that holds the two projects to each other, [`shadow.py`](../prototypes/lazy/programs/shadow.py); `np.dstack` is deferred, so that a sum of a product with it reads the stacked arrays themselves; and, with shaperules 0.9.0, the layer takes the shape of the calls it defers from shaperules instead of from rules of its own. The rest is designed and not built. Nothing here is in the package.

The layer works out the shape and element type of every call it defers. It does so with rules of its own and with NumPy: a probe for the element type, a ghost for the error ([`rules.py`](../prototypes/lazy/rules.py)). shaperules names the layer as its intended run-time client. This document measures what that would give, describes the parts that were worth building, and designs two more. It was written against shaperules 0.5.1; [shaperules 0.6.0](#shaperules-060) answers every requirement it filed there, and what that changes is in its own section. [shaperules 0.9.0](#shaperules-090-the-shapes-are-shaperules) is where the layer's own shape rules were given up for those of shaperules.

## Summary

- **shaperules agrees with the layer wherever it has a rule.** Thirty-nine programs were run with every first-time question of `rules._plan` also asked of shaperules: with 0.5.1 it proved 3,094 shapes and 3,053 element types of 3,514 deferred calls, and with 0.6.0 every shape and 3,490 element types. No answer differed. See [What was measured](#what-was-measured).
- **It is not proposed in place of the probe and the ghost.** In 0.5.1 a question cost 1.4 to 5.8 µs there and 0.3 to 0.8 µs by the layer's present route; in 0.6.0 most cost what the layer's route does. But all the first-time questions of the thirty-nine programs together cost 35 ms, so there is still nothing to gain. See [What is not proposed](#what-is-not-proposed).
- **Built with 0.9.0: the shapes are shaperules'.** The shape of every call of seven kinds the layer defers, element by element, matrix products, reductions, running totals, searches, stacks and views, comes from shaperules. The rules of the layer's own for those kinds, and the three functions that decided when a stand-in could be trusted, are gone: 272 lines of `rules.py`. The same calls are deferred, kind for kind, in the twenty-nine programs. What is gained is one set of shape rules, which shaperules is extending to torch and JAX. The element type still comes from NumPy. See [shaperules 0.9.0](#shaperules-090-the-shapes-are-shaperules).
- **Built with 0.10.0: partitions too, and `np.dot` of any arrays.** A partition's shape is shaperules', so one of what a mask selected is deferred along an axis whose length is known, and `np.dot` is deferred whatever the dimensions of its arrays. The layer's conversion of NumPy integer axes and its partition rule are gone. The corpus defers what it did. See [shaperules 0.10.0](#shaperules-0100-partitions-axes-and-products).
- **What it has and NumPy has not is a size that is not an integer.** NumPy answers for the shapes it is handed. shaperules answers for `k`, `3*k` and `n - k`, and says whether the answer holds for every value of the names.
- **Built: a length that is not known has a formula.** It was an integer stand-in that could not be multiplied and could not occur twice in a shape. Now `x[mask].ravel()`, a reshape with `-1`, a running total of every element and a table of two selections are deferred, with NumPy's result for any number selected. As first built, shaperules was asked only for the calls the present rules gave up on; since 0.9.0 it is asked for every shape of the seven kinds. Fusion still declines an unknown shape when planning before a computation starts, and [replanning after a selection is computed](#replanning-after-a-selection-is-computed) now closes the gap for expressions on a pending mask's selections. See [A length that is not known is a name](#a-length-that-is-not-known-has-a-formula).
- **Measured and not built: fusing an expression on what one mask selected.** The names prove that the selections have one length, which is the condition a kernel needs. But half or more of such an expression's time is the selections, which the package's kernel already makes; a prototype in C that packs inside the block ran at 0.75x to 1.38x of NumPy with the package installed; and the pattern is 159 expressions in 2,585 files of thirteen libraries. See [An expression on what a mask selected](#an-expression-on-what-a-mask-selected).
- **Built: `np.dstack` is a node, and a sum of a product with it is one pass.** The tool's list of calls the layer does not defer, weighed by what each costs, had one that fusion could take: `np.sum(np.dstack((a, b)) * g, 2)`, the dot product of two-vectors at each pixel that perlin-numpy writes twenty times. Deferred, the stack need never be written: the pass reads `a` and `b` where they are. That line is 1.8 to 2.6 times as fast as the layer had it, with NumPy's bits. A column that is an array and a number, `x - 1`, is made as the pass reads it, and the program's fused run is 230 ms where it was 249. See [Arrays side by side, summed along the new axis](#arrays-side-by-side-summed-along-the-new-axis).
- **Looked for and not found: anything else.** Memory planned from shapes is not measurable on macOS, and no other call the layer makes at once would let fusion take more if it waited. See [What else was looked for](#what-else-was-looked-for).
- **Designed and not built: what a program will fuse to, found without running it.** With the shapes of a function's arguments given as formulas, the layer's own graph can be written with no values in it and read by the reader of expressions. See [Fusion before the run](#fusion-before-the-run).
- **Measured and not built: the layout of a pending array.** shaperules 0.6.0 follows layouts through views and `reshape`. In the thirty-nine programs nothing the layer decides at run time about a layout would come out otherwise if decided at plan time. See [Layout at plan time](#layout-at-plan-time).
- **The kernels of the package gain nothing from this.** A hook is handed arrays that exist; a branch on `n` costs less than any proof.
- **Nine requirements were filed in shaperules, and 0.6.0 meets them all.** The parts that are built needed none of them. They widen what the tool checks, and they move no figure of the layer's speed. See [shaperules 0.6.0](#shaperules-060).

## What shaperules is

A pure-Python package with no dependencies. A size is an integer, a formula over names (`n`, `2*n + 1`, `(n + 1) // 2`, `h*w`) or unknown. A rule takes shapes or element types and gives one of three answers:

| Answer | Means |
|---|---|
| `Known(value)` | The result, for every value the names can take |
| `Refused(refusal)` | NumPy raises, for every value the names can take |
| `Unknown(reason, likely)` | It depends on sizes the rule was not told |

It has rules for broadcasting, the matrix product, the reductions, the functions that move, add and remove axes, `reshape`, `concatenate`, `stack`, basic indexing, and the element type of every ufunc of one or two inputs and of sixteen reductions. Its tests hold each `Known` and `Refused` to the NumPy call for every assignment of the sizes 0 to 3 to the names.

A caller that must agree with NumPy acts on `Known` and `Refused`, which are proofs, and asks NumPy for the rest. That is the layer's rule already: "when in doubt the answer is None; no shape or type is ever guessed".

## What was measured

On an Apple M1 Pro.

### Every question, asked twice

```bash
uv run --group apps --group workloads --group codebases --group dev python -m prototypes.lazy.programs.shadow
uv run --group apps --group workloads --group codebases --group dev python -m prototypes.lazy.programs.shadow --program codebases
```

[`shadow.py`](../prototypes/lazy/programs/shadow.py) wraps `rules._plan`. For each call the layer is asked to plan, its answer is kept and the same question is put to shaperules: first 0.5.1, then 0.6.0. The programs are the twenty-nine of the corpus and the ten of `codebases.py`, at the small size, each set in a run of its own. They are run in Python without the C core, which answers the first call of a ufunc, a reduction or a view function itself and would hide those from the tool. The two runs asked 3,797 first-time questions; the rest were remembered.

| Kind of call | Deferred | Shape proven and agreed, 0.5.1 | 0.6.0 | Element type proven and agreed, 0.5.1 | 0.6.0 |
|---|---|---|---|---|---|
| Element by element | 2,894 | 2,894 | 2,894 | 2,876 | 2,878 |
| Reduction | 90 | 90 | 90 | 90 | 90 |
| View | 82 | 82 | 82 | 82 | 82 |
| Matrix product, `@` | 20 | 20 | 20 | 0 | 20 |
| Matrix product, `np.dot` | 18 | 0 | 18 | 0 | 18 |
| Running total | 3 | 3 | 3 | not asked | not asked |
| `np.dstack` | 5 | 5 | 5 | 5 | 5 |
| Indexing by arrays | 397 | 0 | 397 | 0 | 397 |
| `np.searchsorted` | 4 | 0 | 4 | not asked | not asked |
| `np.nonzero` | 1 | 0 | 1 | not asked | not asked |
| All | 3,514 | 3,094 | 3,514 | 3,053 | 3,490 |

No answer of shaperules differed from the layer's, in either version. The sixteen element-by-element calls without an element type are `np.copy`, `np.round` and `astype`, whose type needs no rule. Two more were ufuncs of SciPy (`erf`, `xlogy`), which 0.6.0 answers from a table it builds from the live ufunc. The tool hands a Python number to the rules by its value and a NumPy scalar by its element type, as NumPy promotes them; 0.6.0 answers `Unknown` for a Python integer given by its type alone, since some values of it overflow.

The other 283 questions were calls the layer does not defer. By how often they were asked, in the corpus: `np.zeros_like` 80, `np.bincount` 13, `np.broadcast_arrays` 10, `np.histogram` and `np.interp` 4 each. In the ten codebases: `np.pad` 40, `np.ptp` 33, `np.clip` 29, `np.average` 25, `np.std` 9, `np.concatenate` 6. `np.dstack` was among them, asked about 20 times, until [it was deferred](#arrays-side-by-side-summed-along-the-new-axis).

Fourteen of the 3,514 deferred calls had an operand with a length that is not known. The programs hold almost none that compute on what a mask selected.

### What a question costs

Best of five runs of 20,000 calls:

| Question | shaperules 0.5.1 | shaperules 0.6.0 | The layer's route |
|---|---|---|---|
| Broadcast `(1000, 500)` with `(500,)` | 6.1 µs | 0.75 µs | `np.broadcast_shapes`, 0.81 µs |
| Element type of `add` of float64 and int16 | 1.7 µs | 0.28 µs | `np.add.resolve_dtypes`, 0.29 µs |
| Shape of `x[1:-1, :]` | 3.2 µs | 0.99 µs | `rules.basic_shape`, 0.62 µs |
| Shape of a sum along one axis | 1.5 µs | 1.6 µs | |
| Shape of a matrix product | 5.5 µs | 0.57 µs | |
| Broadcast `(n, 500)` with `(n, 1)`, `n` a name | 7.5 µs | 8.3 µs | none |

0.6.0 has a path for shapes that are all integers ([issue 9](https://github.com/sofeikov/shaperules/issues/9)), and on it a question costs what the layer's route costs. A shape with a name costs what it did.

Over the two runs with 0.5.1, the layer's route took 35 ms for the 3,797 questions and shaperules 45 ms for the 3,094 it had a rule for. With 0.6.0 the tool's own time grows, since it builds an index's masks and a ufunc's table before it asks, so the run's totals are no measure of a question's cost; the table above is.

### A masked expression today

`a[m] * 0.5 + b[m] * c[m]` on float64 arrays of 4,000,000 elements, `m = a < f`, with `fuse.enable()`, quickest of seven runs. Every way gave NumPy's bits.

| Selected | NumPy | Lazy, mask computed before | Lazy, mask pending | The whole expression fused, then one selection |
|---|---|---|---|---|
| 10% | 3.10 ms | 3.18 ms, 0.98x | 3.68 ms, 0.84x | 4.90 ms, 0.63x |
| 50% | 5.45 ms | 5.96 ms, 0.91x | 6.42 ms, 0.85x | 5.26 ms, 1.04x |
| 90% | 7.94 ms | 6.63 ms, 1.20x | 7.29 ms, 1.09x | 5.33 ms, 1.49x |

With the mask pending the three selections have a length that is not known and fusion declines them. The last column is not what a program wrote and is not proposed as it stands ([its condition](#an-expression-on-what-a-mask-selected)); it shows what three selections cost beside one.

## What is not proposed

**shaperules in place of the probe and the ghost.** It would remove a call to NumPy from each first-time question, and it is the use its own documentation sketches. The figures are against it. Since 0.9.0 the layer's own shape rules are shaperules' ([shaperules 0.9.0](#shaperules-090-the-shapes-are-shaperules)), for another reason than speed; the probe, which gives the element type, and the ghost, which gives NumPy's exception, stay, for the reasons below:

- In 0.5.1 a question cost four to seven times what the layer's route costs. In 0.6.0 one on integer shapes costs about the same.
- The questions are asked once each. Everything they cost in thirty-nine programs is 35 ms.
- A node is written in 1.4 to 2.5 µs in Python and 0.3 to 0.7 µs with the C core ([`prototypes/lazy/README.md`](../prototypes/lazy/README.md)). One broadcast by shaperules costs more than the node.
- The ghost gives NumPy's own exception with NumPy's message. A `Refused` gives the class and a message of shaperules' own.

The faster shaperules of 0.6.0 ([issue 9](https://github.com/sofeikov/shaperules/issues/9)) makes this harmless and still gains nothing, since the 35 ms are the most there is to remove.

**shaperules for the package's kernels.** A hook of `hotkernels/` is called with arrays that exist. Which kernel takes them is a comparison of integers.

## A length that is not known has a formula

### What the layer did

How many elements a pending mask selects is not known until the mask is computed. [`graph.py`](../prototypes/lazy/graph.py) stands it in, inside a shape, as an integer no array can have: `UNKNOWN_FLOOR` (2**40) plus the mask's node number. NumPy's own shape arithmetic then carries it through broadcasting and reductions, and two selections by one mask have the same length. Its comment says that "the package is to have a type of its own for it". What the stand-in alone could not do was written into three functions of `rules.py`:

| Function | What it turns down |
|---|---|
| `_is_sound` | A shape with two such lengths, "whose stand-ins NumPy cannot multiply", and "a length that came out of arithmetic on a stand-in and stands for nothing" |
| `_holds_for_any_length` | `np.reshape` and `np.ravel` of such an array, an index that takes part of that axis, `np.squeeze` without an axis |
| `_plan` | Any failure of a shape rule on such an operand: "the real length may be one the call is right for" |

Each of those calls was made at once, which computes the mask and everything it was computed from. And `fuse.py` declines a node whose shape has a stand-in at eight places (`graph.is_known`), which this part does not change.

### What is built

A stand-in keeps its place in `Node.shape`, which stays a tuple of integers: the C core, the memory of plans and the numbering of shapes read it as they did. What is new is that a stand-in can stand for a formula.

- **Each stand-in is a size of shaperules.** The stand-in of a mask is a name, `k` and the mask's node number. [`sizes.py`](../prototypes/lazy/sizes.py) writes a shape that way, asks the rule of shaperules that stands for the call, and writes the answer back.
- **A formula has a stand-in of its own.** When the answer has a size that is not an integer and not one mask's name, such as `3*k` for `x[m].ravel()` on rows of three, `graph.derived_length` gives it an integer above those of the masks and keeps the formula beside it. Two results with the same formula get the same integer, so NumPy's arithmetic and the layer's comparisons of shapes go on treating equal lengths as equal.
- **shaperules was asked only where the present rules gave up.** `rules._plan` was as it had been for a call whose shape its rules and NumPy's arithmetic carried. Where they did not (`_holds_for_any_length` said no, the rule raised on the stand-ins, or the shape it gave stood for nothing), `_plan_by_formulas` asked. In the two runs above that was at most 14 calls of 3,514. Since 0.9.0 shaperules is asked first and alone, and those three functions are gone: [shaperules 0.9.0](#shaperules-090-the-shapes-are-shaperules).
- **Only a proof is acted on.** `Known`: the call is deferred with that shape. `Unknown` and `Refused`: the call is made at once, as before, so that NumPy answers or raises its own exception with its own message. `likely` is never read.
- **When a node is computed its shape becomes the real one,** as before. Nothing is substituted: each node that held a stand-in gets the shape of its value.
- **An answer for a formula is not remembered for another.** The memory of plans keeps an answer for a mask's stand-in under a placeholder, since it holds for any length. An answer for `k + 2` may hold for that formula alone, so a call that brings a formula's stand-in is worked out each time.
- **At most 4,096 formulas are kept.** Past that all are forgotten. A stand-in whose formula is gone is still a length equal to itself and to no other, since no integer is given out twice: `sizes.py` writes it as a name of its own, `f` and its place among the stand-ins. What only its formula could prove is lost, and such a call is made at once.

`_is_sound` no longer turned down a shape with two stand-ins; since 0.9.0 it is gone.

### What became deferred

Each line is held to NumPy by [`tests/test_lazy_sizes.py`](../tests/test_lazy_sizes.py) for masks that select nothing, one row, some rows and all, in Python and with the C core:

| The program writes | Its shape | Before |
|---|---|---|
| `x[m].ravel()`, `x[m].reshape(-1)` on rows of three | `(3*k,)` | At once |
| `x[m, 0].reshape(-1, 1)` | `(k, 1)` | At once |
| `x[m].ravel().reshape(-1, 3)` | `(k, 3)`: the mask's own length again | At once |
| `x[m].cumsum()` | `(3*k,)` | At once: a product of a stand-in |
| `x[m, 0][:, None] * x[m2, 1]`, and its transpose, its sum along an axis, its `ravel()` | `(k, j)`, then `(j, k)`, `(j,)`, `(j*k,)` | At once: two stand-ins |
| A sum of two columns as wide as the limit of NumPy's sizes allows | The operands' | At once: NumPy refused the product of the stand-in and the width |

Two arrays made from one mask's selection by the same formula have one stand-in, so `x[m].ravel() + (x[m] * 2).ravel()` is a node.

### What stays at once

- `x[m].ravel()[:4]` and `x[m].ravel()[0]`. The first has four elements only when there are that many, and the second raises when there are none; shaperules answers `Unknown` to both, rightly. shaperules 0.6.0 proves both for a name stated to be large enough ([issue 11](https://github.com/sofeikov/shaperules/issues/11)), but the layer has no such fact to state: how many a pending mask selects is what is not known.
- `np.squeeze(x[m])` without an axis: the length may be 1.
- `x[m].reshape(-1, 2)` on rows of three, which NumPy accepts only for an even number of rows, and `x[m].ravel() + x[m2].ravel()`: NumPy raises, with its message.
- A reshape with `order=` or `copy=`, until 0.9.0. Neither changes the shape, and the rule of shaperules is asked for the shape alone, so such a reshape is deferred now, as it was for lengths that are known.
- `np.concatenate([x[m], x[~m]])`. shaperules 0.6.0 gives `x[~m]` the length `n - k` itself and proves `(n,)`, but the layer has no rule for `np.concatenate`, and its `~m` is a mask of its own with a stand-in of its own. See [Open](#open).

### The dependency

shaperules is pure Python and installs nothing else. Version 0.9.0 or later is a dependency of the repository's tools in `pyproject.toml`, since the layer takes its shapes from it ([shaperules 0.9.0](#shaperules-090-the-shapes-are-shaperules)). Until then it was optional, in the `dev` group, and without it the layer did what it had done. The `hotkernels` package is not touched.

## An expression on what a mask selected

This part was designed, then measured, and is not built: [What was found](#what-was-found).

### The law

For a mask `m` and an operation applied element by element:

```
f(a[m], b[m]) == f(a, b)[m]
```

Both sides apply `f` to the same pairs of elements in the same order, so the values have the same bits. The condition is that every array operand of the expression is a selection by the same mask from arrays of one shape, or a number. That is what a shared name proves: each leaf has the shape `(k,)` with the same `k`, and the table of stand-ins says which mask `k` belongs to.

The two sides do not raise the same floating-point exceptions. The right side computes `f` on the elements the mask leaves out, and a division by zero among those warns where NumPy's call does not. So the right side as written is not how the layer may compute the left. The last column of [A masked expression today](#a-masked-expression-today) is that, and is shown for its time only.

### How it is computed

Block by block, as an expression is now ([lazy-fusion-design.md](lazy-fusion-design.md#an-expression-block-by-block)), with one step in front:

1. Take the next 4,096 elements of the mask and of each leaf's array.
2. Pack each leaf's selected elements into a buffer of the block.
3. Run the expression's kernel calls on the packed buffers, for as many elements as the mask's block selected.
4. Write the result after what earlier blocks wrote.

Only selected elements are computed, so the floating-point exceptions are NumPy's. The result needs its length before it is allocated: the mask is computed first, as it is today, and its count is one pass over one byte an element.

What this saves is the three arrays of `k` elements that NumPy writes and reads again, and the passes over them. What it cannot save is reading each leaf once and packing it.

### The limit

It is a law that changes the passes over memory, so by the rule of [lazy-laws-design.md](lazy-laws-design.md#limits) its record names a limit, found by measurement: the number of leaves, the size, and perhaps the share selected, below which the layer leaves the expression to NumPy. The table above suggests the gain grows with the share selected. If no limit makes it faster on the programs it applies to, the record stays in `laws.py` as true and not applied, as seven do now.

### What was found

Three things were measured before building it, on an Apple M1 Pro. Each is against it.

**Where the time is.** `a[m] * 0.5 + b[m] * c[m]` at 4,000,000 elements with `hotkernels.install()` in effect, as the layer runs, quickest of nine runs:

| Selected | The whole line | Three selections | The arithmetic | The arithmetic fused | The line with its arithmetic fused |
|---|---|---|---|---|---|
| 10% | 3.09 ms | 2.65 ms | 0.36 ms | 0.40 ms | 0.99x |
| 50% | 5.38 ms | 4.05 ms | 2.11 ms | 1.75 ms | 1.06x |
| 90% | 8.10 ms | 4.09 ms | 3.73 ms | 3.33 ms | 1.05x |

Half to six sevenths of the line is the three selections, which the package's kernel for `x[mask]` makes: plain NumPy takes 20.7, 59.2 and 26.5 ms for the same line. Fusing what comes after them is worth at most 6% of the line. To gain more, a kernel has to select faster than three calls of that kernel do.

**A prototype that does.** Two loops in C, built with `clang -O3`, each a block of 4,096 elements at a time, each with NumPy's bits, against NumPy with the package installed:

| Selected | Pack the three leaves in one walk of the mask, then compute | Compute every element, keep the selected |
|---|---|---|
| 10%, 4,000,000 elements | 0.75x | 0.75x |
| 50% | 1.22x | 1.31x |
| 90% | 1.38x | 2.00x |
| 10%, 100,000 elements | 0.54x | 0.60x |
| 50% | 0.98x | 1.18x |
| 90% | 1.07x | 1.63x |

The first is the design above. It gains only where half or more is selected and the arrays are past the cache, and loses below that, where the package's kernel skips what a sparse mask leaves out. The second is quicker and is not the layer's to use as it stands: it computes the elements the mask leaves out, and their floating-point exceptions are not the program's. A kernel written by hand would do better than the compiler's loop at packing; the selections' share of the line says by how much at most.

**How often it is written.** Every Python file outside the tests of thirteen installed libraries (NumPy, SciPy, pandas, Matplotlib, scikit-image, scikit-learn, Astropy, pvlib, trimesh, SALib, prysm, empyrical, python_speech_features) was read for an arithmetic expression with two or more different arrays indexed by one mask: a name assigned from a comparison or a logical operation in the same function, a name with "mask" in it, or a comparison written in the index.

| | Expressions | Files |
|---|---|---|
| Read | | 2,585 |
| Found | 159 | 47 |
| in SciPy | 108 | 28 |
| in Astropy, trimesh, pvlib, scikit-image | 14, 13, 11, 9 | 4, 4, 2, 6 |
| in scikit-learn, Matplotlib | 3, 1 | 2, 1 |
| in the other six | 0 | 0 |

Of the 159, 40 call a function or raise to a power other than two (`np.log`, `np.expm1`), which no kernel of the layer computes. 55 divide by a selection, `x[nonzero] / y[nonzero]`: the mask is there to keep the division from the zeros, which is the case the quicker loop cannot serve. 64 are arithmetic alone. And the thirty-nine programs the layer is measured on hold fourteen calls on a length that is not known, in 3,514.

**So it is not built.** The gain is at most 1.4x of one line, for half or more selected, on arrays past the cache, in a pattern that is rare where it was looked for, and the line loses a quarter where little is selected. No record is added to `laws.py`, since nothing of it is in the code. What would bring it back is a program whose time is in such lines.

### Replanning after a selection is computed

Built ([issue 402](https://github.com/sofeikov/hotkernels/issues/402)). Before this change, the same line was slower when its mask was pending than when the mask was computed before the line was written. From [A masked expression today](#a-masked-expression-today), against NumPy without the layer:

| Selected | Mask computed before | Mask pending (before) | What the pending mask cost |
|---|---|---|---|
| 10% | 3.18 ms, 0.98x | 3.68 ms, 0.84x | 0.50 ms |
| 50% | 5.96 ms, 0.91x | 6.42 ms, 0.85x | 0.46 ms |
| 90% | 6.63 ms, 1.20x | 7.29 ms, 1.09x | 0.66 ms |

**Why.** A computation was planned once, before its first node was computed (`evaluate.compute` asked `planner(todo)` and then walked the nodes). With the mask pending, the selections and the arithmetic reading them carried a stand-in for a length when that plan was made, and the reader of expressions passes over any node whose shape is not known (`read_expression` of `_core.c`, `_Finder.expression` of `fuse.py`). So the arithmetic after the selections ran call by call, with a temporary for each. With the mask computed before, the selections had concrete lengths when the line was planned, and the arithmetic was one fused expression.

**What is built.**

- **Zero overhead when every shape is known.** `_rewrite_writes` in `fuse.py` already walks every node of `todo` once; it now also notes whether any node has a length at or above `graph.UNKNOWN_FLOOR` (`Plan.has_unknown`). When none does, `fuse.plan` and `evaluate` take the exact path they took before.
- **Learning lengths and substituting formulas as soon as the first selection runs.** Because `_core.c`'s `plain_now` leaves any node with an unknown shape to Python, the first selection of a pending mask (such as `a[m]` or `np.flatnonzero(m)`) always runs through `evaluate._taker` / `_pending_taker`. Once it finishes and `_compute_one` gives it its concrete shape, `_learn_lengths` records each newly-known stand-in (both primary mask stand-ins and any derived stand-in observed directly) and `_resolve_pending` substitutes them into the remaining nodes of `todo` via `sizes.resolve_shape` — using `shaperules.substitute` for derived formulas such as `3*k` (`a[m].ravel()`) or `k1 * k2` (two masks) and caching each resolved derived stand-in for later nodes in the same computation.
- **Replanning in place inside the active walk.** When at least one remaining node's shape becomes fully known, `Plan.replan(todo)` plans the remaining unplanned nodes and merges `inner`, `groups`, `direct_stores`, `unfused_hints` and observer snapshots into the active `Plan` in place. Because `_core.run_nodes` checks `plan.inner` and `plan.groups` on every iteration of its `while` loop, it sees the newly-planned groups immediately on the next node with no changes to `_core.c`. Because `a[m]` resolves `k` before `a[m] * 0.5`, `b[m]` and `c[m]` run, the whole `a[m] * 0.5 + b[m] * c[m]` expression is planned once per mask, and `b[m]` and `c[m]` even take the C `plain_now` fast path once their shapes are concrete. When earlier known-shape groups still sit unrun in `todo`, `Plan.replan` passes their node numbers as `skip` to Python's `_find_python`, `_short_row_sums` and `_rewrite_writes` so existing groups and direct stores are left untouched; otherwise it takes the C `_core.find` fast path.
- **Same coverage as known shapes.** Element-by-element expressions, whole-array reductions, derived-formula shapes (`ravel()`), short-row sums, stacked-row sums, deferred whole-array writes, two-mask and nested-mask computations, `compute_pending`, exception/warning replay, and `record.Recording()` graph snapshots all work after replanning, and respect `fuse.MIN_ELEMENTS` once the real selected length is known.

**What it gives.** Measured on 4,000,000 float64 elements with `fuse.enable()` (`hotkernels.install()` active), including `m = a <= f` in every column, interleaved quickest of 9 runs, comparing the same pending mask without replanning (`Pending before`) and with replanning (`Pending after`):

Apple M1 Pro (macOS ARM64):

| Expression & selected | NumPy + `install()` | Mask computed before | Pending before | Pending after | Replanning speedup |
|---|---|---|---|---|---|
| `a[m] * 0.5 + b[m] * c[m]`, 10% | 2.99 ms | 3.19 ms | 3.15 ms | 3.20 ms | 0.98x |
| `a[m] * 0.5 + b[m] * c[m]`, 50% | 4.75 ms | 5.08 ms | 5.24 ms | 5.07 ms | 1.03x |
| `a[m] * 0.5 + b[m] * c[m]`, 90% | 6.73 ms | 7.32 ms | 7.50 ms | 7.29 ms | 1.03x |
| `(x * 0.5 + y * z) * (x - y) + z`, 10% | 3.45 ms | 3.58 ms | 3.59 ms | 3.58 ms | 1.00x |
| `(x * 0.5 + y * z) * (x - y) + z`, 50% | 6.81 ms | 6.93 ms | 7.23 ms | 6.94 ms | 1.04x |
| `(x * 0.5 + y * z) * (x - y) + z`, 90% | 10.52 ms | 10.34 ms | 11.35 ms | 10.50 ms | 1.08x |

Intel Core i5-14600KF (Linux x86-64, pinned to one performance core, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6`):

| Expression & selected | NumPy + `install()` | Mask computed before | Pending before | Pending after | Replanning speedup |
|---|---|---|---|---|---|
| `a[m] * 0.5 + b[m] * c[m]`, 10% | 8.45 ms | 8.00 ms | 8.06 ms | 7.44 ms | 1.08x |
| `a[m] * 0.5 + b[m] * c[m]`, 50% | 13.50 ms | 10.85 ms | 13.76 ms | 11.37 ms | 1.21x |
| `a[m] * 0.5 + b[m] * c[m]`, 90% | 20.12 ms | 15.16 ms | 19.35 ms | 16.69 ms | 1.16x |
| `(x * 0.5 + y * z) * (x - y) + z`, 10% | 9.25 ms | 8.07 ms | 9.21 ms | 7.47 ms | 1.23x |
| `(x * 0.5 + y * z) * (x - y) + z`, 50% | 16.77 ms | 10.94 ms | 19.09 ms | 11.25 ms | 1.70x |
| `(x * 0.5 + y * z) * (x - y) + z`, 90% | 26.79 ms | 15.53 ms | 29.25 ms | 15.61 ms | 1.87x |

On both architectures, pending-mask expressions now match mask-computed-before fusion (`fused_nodes` and kernel calls are identical), and on Linux x86-64 eliminating the unfused intermediate allocations saves 2.4 to 13.6 ms (1.16x to 1.87x at 50%–90% selected).

## Arrays side by side, summed along the new axis

Built. This part is not about a length that is not known. It came out of the same tool, by another column of it.

### How it was found

[`shadow.py`](../prototypes/lazy/programs/shadow.py) lists the calls the layer does not defer. A call that is not deferred ends whatever expression its operands were, and fusion cannot reach across it. So each function of that list was timed in the thirty-nine programs run eagerly with plain NumPy at the large size, on an Apple M1 Pro, to see which costs enough to matter and what reads its result:

| Program | The call | Its share of the program | What reads the result |
|---|---|---|---|
| `sklearn_metrics` | `np.unique` | 26% | Not arithmetic |
| `trimesh_mesh` | `np.unique` | 20% | Not arithmetic |
| `salib_sobol` | `np.ptp` | 9.6%, 32 ms | A division by it: one value for a column |
| `perlin_noise` | `np.dstack` | 6.6%, 73 ms in 25 calls | A product, then a sum along the new axis |
| `speech_mfcc` | `np.tile` | 4.4% | An index |
| `mpl_hillshade` | `np.gradient` | 4.2% | Arithmetic, on what a stencil would give |
| `dlfs_convnet` | `np.pad` | 1.6% | A loop of slices |
| Any | `np.concatenate` | 1.2% at most | |

`np.unique`, `np.histogram`, `np.interp` and `np.bincount` are not operations on elements in place and are no part of an expression. `np.dstack` is the one whose result is read by arithmetic the layer already fuses, and the stack is then written only to be read once.

### The line

perlin-numpy writes the dot product of two two-vectors at each pixel as

```python
n10 = np.sum(np.dstack((grid[:,:,0]-1, grid[:,:,1])) * g10, 2)
```

four times an octave. `np.dstack` writes its arrays side by side into a new array of `(rows, columns, 2)`, the product writes another, and the sum reads it. The layer made the sum and the product one pass since [a sum along a short last axis](lazy-codebases-findings.md#a-sum-along-a-short-last-axis) was built; the stack was NumPy's call, made at once.

### The law

`np.dstack((c0, c1, ...))[i, j, k]` is `ck[i, j]`: that is what the function is. So the product's element `[i, j, k]` is `ck[i, j] * g[i, j, k]`, one multiplication of the same two operands whether `ck[i, j]` is read from the stack or from `ck`. The order of the additions is that of `row-fold`: NumPy adds a row of two to seven from left to right, starting from 0.0.

```
np.sum(np.dstack((c0, c1)) * g, 2)[i, j] == (0.0 + c0[i, j] * g[i, j, 0]) + c1[i, j] * g[i, j, 1]
```

A column may itself be an array and a number added or subtracted, `x - 1` in the line above. NumPy makes `x - 1` with one rounded subtraction at each element, and IEEE 754 defines `x - s` as `x + (-s)`: the same rounding, the same exceptions, the same zeros of either sign. So the pass can read `x`, add `-1.0` as it reads, and multiply:

```
np.sum(np.dstack((x - s, y)) * g, 2)[i, j] == (0.0 + (x[i, j] + (-s)) * g[i, j, 0]) + y[i, j] * g[i, j, 1]
```

and `x + s` and `s + x` are `x + s`. The two sides differ only in a NaN: of two NaN operands an operation returns one, and `-s` for a NaN `s` is another NaN than `s`.

It is the record `stack-fold` of [`laws.py`](../prototypes/lazy/laws.py), held as the others are. Its conditions:

- **Two to seven arrays,** each of float64 and of two dimensions. From eight NumPy adds in pairs, as for `row-fold`.
- **Each array and the other side of the product are walked in C order.** NumPy lays out the stack, the product and the sum by how their operands lie, and a result laid out otherwise is another result to whatever reads it next. Arrays that are not, such as two transposes, are left to NumPy's three calls.
- **The stack is read by the product alone,** and the program holds no lazy array of it. One that is read twice, or held, is computed as NumPy computes it, and the sum adds the product's rows as before.
- **A column made as it is read is `a - s`, `a + s` or `s + a`,** of a float64 array `a` of the column's shape, walked in C order, and a number `s` that is not NaN: a Python number, `np.float64`, or a NumPy whole number, converted as NumPy converts it. Nothing but the stack reads the column and the program holds no lazy array of it; one that is read twice, or held, is made by its own call first, as any column is. `s - a` is not taken: it is `s + (-a)`, and `-a` of a NaN has the other sign.
- **The product multiplies in the order written.** Of two NaNs with different bits a multiplication returns its first operand's, so `stack * g` and `g * stack` are two loops. On ARM64 a test holds both to NumPy. On x86-64 which of two NaNs a result has is not specified, for the layer's kernels as for NumPy's own loops ([kernels/README.md](../prototypes/lazy/kernels/README.md#what-is-not-specified)).
- **A floating-point exception NumPy would report drops the pass,** as everywhere in the layer: the three calls are then NumPy's, which warn at the line or raise. A column made inside the pass is watched with the product: an overflow in `x - s` is reported as NumPy's subtraction reports it.

It names no limit of its own, for the reason `row-fold` gives: the bound of two to seven is a condition of its truth.

### What is built

- **`np.dstack` of arrays of two dimensions and one shape is a node.** Its arrays arrive in one sequence, and a node reads its operands as its arguments, so the node calls `rules.stack_last`, which takes an argument for each array and makes NumPy's call. Its kind is `rules.STACK`, its shape the arrays' and then their count, its element type NumPy's for a probe of each. Arrays of other than two dimensions, where `np.dstack` adds a first axis, are NumPy's call, made at once, and so is anything but a tuple or a list.
- **It waits under fusion.** With `fuse.enable()` a call no kernel could make is made at once whatever its size. `np.dstack` is now among the calls that wait.
- **The planner looks through the product to the stack.** `fuse._stacked_side` finds a side of the product a sum along rows adds that is a pending stack; `_StackedRowSum` puts the stack and the product inside the sum's group; `_fused.stacked_row_sums` walks the arrays where they are, at any strides. The arrays themselves are computed before it, by whatever the layer computes them with, but for a column that is an array and a number (next).
- **A column that is an array and a number is made inside the pass.** `fuse._folded_column` reads each array of the stack; for `a - s`, `a + s` or `s + a` that meets the conditions it gives `a` and the number to add, `-s` or `s`, and the column joins the stack and the product inside the sum's group. `_fused.stacked_row_sums` takes the numbers as a sixth argument, one for each column or None for a column read as it is, and adds each as it reads the element, before the product.
- **The products keep the program's order, on ARM64 by the instructions themselves.** To the compiler a multiplication and an addition are commutative, and it swapped the operands of `g * stack` in the loop for arrays at any strides. That changes nothing but which of two NaNs a result has: on ARM64 the first operand's, a signalling NaN before a quiet one. That loop is not made into vectors, so it is now written with the `fmul` and `fadd` instructions in the order written, at no cost. The loop for adjacent elements is made into vectors, where the compiler may still swap them; it notes whether any sum of a line is NaN, which the vectors do for nothing, and `redo_not_a_number_rows` makes such a row again with the instructions in order. With numbers added, the scalar loop adds -0.0 to a column read as it is, which gives back every float64 but a signalling NaN, made quiet before the product; it notes a NaN sum then too, and the row is made again without that addition. A result that is not NaN is the same either way, and so are the exceptions. A second pass over each line to find a NaN cost the line half as much again, and a test in the scalar loop a tenth, so neither is made where it is not needed. The loop for any strides had this fault before a column was made inside it: no test multiplied two NaNs at strides other than one element.
- **`fuse.STACKED` switches it off,** and the tests run it both ways.

**What the formulas add.** As first built, for lengths that are known the shape rule was a comparison of tuples, and shaperules was asked only for a length that is not known; since 0.9.0 its rule `dstack` gives every stack's shape. For a length that is not known: `np.dstack((a[m], b[m]))` is a node of shape `(k, 3, 2)` because the two selections carry one name, and of two masks it is NumPy's call, which raises unless they select as many. shaperules' `stack` proved all five first-time questions of the programs, and the tool now holds it to the layer.

### What it gives

On an Apple M1 Pro. One line on arrays of 2,048 × 2,048, the quickest of nine runs, every way with NumPy's bits:

| The line | NumPy | NumPy, `install()` | The layer, the law off | The layer |
|---|---|---|---|---|
| `np.sum(np.dstack((x, y)) * g, 2)` | 33.6 ms | 9.9 ms | 7.35 ms | 2.78 ms |
| `np.sum(np.dstack((x - 1, y)) * g, 2)` | 35.1 ms | 11.2 ms | 8.62 ms | 4.85 ms |

`x` and `y` are the two columns of one array of `(2048, 2048, 2)`, as the program has them, and `g` a slice of a larger one. The second line's `x - 1` is a kernel call of 1.7 ms and an array of its own, which the pass then reads.

With the column made inside the pass, the three kinds of line the program has, `grid` laid out as the program makes it, transposed out of `np.mgrid`, so that each column's elements are adjacent. The layer as above and with the column inside, each timed in turn twice, the quickest of nine runs of each, with a load average near 30 from other work on the machine:

| The line | The layer, the column a call of its own | The layer, the column inside |
|---|---|---|
| `np.sum(np.dstack((x, y)) * g, 2)` | 3.08 to 3.48 ms | 2.70 to 3.13 ms |
| `np.sum(np.dstack((x - 1, y)) * g, 2)` | 3.51 to 4.00 ms | 2.78 to 3.13 ms |
| `np.sum(np.dstack((x - 1, y - 1)) * g, 2)` | 4.30 to 5.22 ms | 2.73 to 2.80 ms |

A line with a column inside now costs what a line without one does. Columns at a step, two of one array of `(2048, 2048, 2)` in C order, go by the loop for any strides, which is not made into vectors: `_fused.stacked_row_sums` by itself takes 2.7 ms on two such columns, as before the change, and 4.1 to 4.4 ms with one of them `x - 1`, where the layer took 5.0 to 5.8 ms for the line with the column a call of its own.

The program, `perlin_noise` of `codebases.py` at the large size, an image of 2,048 × 2,048 in five octaves, by `fusion_time`, the quickest of seven rounds, the ways timed in turn:

| | NumPy | Eager under `install()` | Fused | Against NumPy | Against `install()` | New arrays written, the stacks counted |
|---|---|---|---|---|---|---|
| Before, `np.dstack` at once | 1,111.5 ms | 410.2 ms | 315.7 ms | 3.52x | 1.30x | 3,020 MB |
| `np.dstack` a node, `stack-fold` | 1,150.8 ms | 442.0 ms | 250.3 ms | 4.60x | 1.77x | 1,678 MB |
| The same, timed again beside the next row | 1,129.8 ms | 424.0 ms | 248.6 ms | 4.54x | 1.71x | 1,678 MB |
| A column `x - 1` made inside the pass | 1,126.3 ms | 423.3 ms | 230.2 ms | 4.89x | 1.84x | 1,007 MB |

The fused run is 65 ms shorter: twenty stacks of 67 MB not written, and twenty products read from where their operands are. The last two rows are two builds timed in turn, twice each, with load averages of 31 to 38: the fused run took 252.9 and 248.6 ms before the change and 230.7 and 230.2 ms after it, the computing alone 179 and 181 ms before and 159 and 158 ms after. Twenty columns of 33 MB are not written. The issue estimated 35 ms from the 1.7 ms of one call of `x - 1` on a quiet machine; 18 to 22 ms were measured. No other program of the thirty-nine calls `np.dstack`.

**On x86-64** (Intel Core i5-14600KF under Linux, pinned to one performance core, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6`, load averages 0.43–0.47, quickest of seven rounds in turn, [issue 412](https://github.com/sofeikov/hotkernels/issues/412)):

| Intel Core i5-14600KF | NumPy | Eager under `install()` | Fused | Against NumPy | Against `install()` | New arrays written, the stacks counted |
|---|---|---|---|---|---|---|
| Before (`fuse.STACKED = False`) | 2,102.4 ms | 1,192.6 ms | 756.7 ms | 2.78x | 1.58x | 3,020 MB |
| `np.dstack` a node, `stack-fold` | 2,098.6 ms | 1,191.8 ms | 517.4 ms | 4.06x | 2.30x | 1,678 MB |
| A column `x - 1` made inside the pass | 2,078.0 ms | 1,196.3 ms | 430.8 ms | 4.82x | 2.78x | 1,007 MB |

On Linux with glibc the saving is larger still: `stack-fold` cuts 239 ms (1,342 MB of stacks and their page faults) and folding the `x - 1` columns cuts another 87 ms (671 MB), taking the fused run from 756.7 ms to 430.8 ms (4.82x of plain NumPy and 2.78x of `install()`). One 2,048 × 2,048 line on the same core (quickest of nine): `np.sum(np.dstack((x, y)) * g, 2)` takes 7.34 ms fused (56.05 ms NumPy, 24.14 ms `install()`, 21.22 ms with `STACKED = False`), and `np.sum(np.dstack((x - 1, y)) * g, 2)` takes 7.69 ms fused (61.10 ms NumPy, 29.24 ms `install()`, 26.00 ms with `STACKED = False`).

### What it does not take

- **Any other expression in a column.** `x * 2`, `x - y`, `1 - x` and a longer expression are made into an array before the pass, by the calls the layer makes them with. perlin-numpy has none: each of its fifteen lines with a column has one or two that are a column of `grid` less one.
- **`np.stack(..., axis=-1)`, `np.column_stack`, `np.concatenate`.** The same law with other shapes. No program of the thirty-nine sums a product with one of them, so none is deferred.
- **A sum of the stack with no product,** `np.sum(np.dstack((a, b)), 2)`, which is `(0.0 + a) + b`.
- **A stack of selections.** It is a node, and the sum along its rows is NumPy's: fusion declines a length that is not known, here as everywhere.

## What else was looked for

Two more things were measured for this document, and neither is proposed.

**Memory planned from shapes.** With every shape of a graph known before it is computed, the layer could hand a node the memory of an operand that nothing reads again, or one buffer for every temporary of a size ([issue 326](https://github.com/sofeikov/hotkernels/issues/326)). On the M1 Pro under macOS, `a + b` on float64 arrays of 0.25 MB to 32 MB into memory NumPy allocates for the call takes the same time as into memory held from the call before: 1.00x at every size. The system allocator returns the pages a freed array had, already mapped. Where a new array costs page faults is Linux with glibc, which [lazy-memory-pool-design.md](lazy-memory-pool-design.md) now addresses with a 512 MiB-capped `mmap` `PyDataMem_Handler` pool enabled by default on Linux (`fuse.POOL = sys.platform != "darwin"`).

**The other calls made at once.** The table of [How it was found](#how-it-was-found) is all of them above 1% of a program. Beside `np.dstack`, `np.ptp` in `salib_sobol` is the only one arithmetic reads, and it gives one number for a column: deferring it would join two expressions that a reduction separates either way.

## Fusion before the run

Designed and not built.

The layer finds what to fuse by running the program: [`mine.py`](../prototypes/lazy/programs/mine.py) ranks the shapes of expression in the corpus, and `make_kernel.py` writes a kernel from the name of a shape. Both need inputs and a run.

A graph needs no values. A node holds an operation, its operands, a shape and an element type. If the arguments of a function are lazy arrays with no values, whose shapes are formulas, the stand-in for `numpy` writes the graph of the function as it does now, and the reader of expressions of `fuse.py` reads it. What comes out, for every size the names can take:

- which expressions the function holds, and which kernels of the library cover them;
- which shapes of expression have no kernel, as input to `make_kernel.py`;
- where the graph is cut: a line that needs a value (`float(x)`, `if x > 0:`), which is where the dry run stops, as `get_lazy(strict=True)` stops a real one.

Whether an operand of an expression is a vector, a number or a row depends on which sizes are equal and which are 1. With formulas that is a question shaperules answers: `(n, m)` with `(m,)` is `Known((n, m))`, a row beside a matrix for every `n` and `m`; `(n,)` with `(m,)` is `Unknown`, and the dry run reports that the line broadcasts only if the two names are one.

It needs more than the first part does: every length of every shape may be a formula, so the stand-ins of the part that is built would carry all of them, and the limits that are counts of elements (`fuse.MIN_ELEMENTS`) have no answer for a name. What it needed of shaperules, indexing by arrays ([issue 10](https://github.com/sofeikov/shaperules/issues/10)) and the products ([issue 13](https://github.com/sofeikov/shaperules/issues/13)), is in 0.6.0, and with it shaperules proves the shape of every call the thirty-nine programs defer. What is left is the layer's own work, and its gain is to the people who write kernels, not to a program's speed.

## Layout at plan time

Measured and not built.

Whether a sum along rows may be walked in C order, whether an index gives a view or a copy, and whether a write overlaps what it reads are questions about strides and offsets. The layer answers them on arrays that have their values, at eighteen places in its Python and throughout `_fused.c`. For a pending array it cannot:

- `fuse._may_be_in_c_order` answers True for a pending node, "whose layout `_RowSum.run` looks at once it is computed".
- `rules.is_doubtful_view` exists because whether `x[i]` is a view is not known until `i` is.
- `np.reshape` and `np.ravel` are left out of `rules.SURE_VIEWS` because they sometimes copy.

shaperules 0.6.0 has the rules ([issue 12](https://github.com/sofeikov/shaperules/issues/12)): a `Layout` is a shape, strides and an offset, followed through basic indexing and the functions that move axes, and its `reshape` and `ravel` say whether NumPy keeps the buffer or copies. So before building it, the thirty-nine programs were run at the large size with fusion on, counting each place where a layout known at plan time could have changed what happened:

| What was counted | Times | Programs | Where an answer at plan time would change it |
|---|---|---|---|
| A reshape whose result may share its operand's memory, noted as doubtful | 474 | 6 | 0: no write ever met a doubtful array still alive |
| A planned group given up at run time for how its arrays lie | 40 | 5 | 0: given up at plan time instead, NumPy's calls make the nodes either way |
| A planned group given up for a floating-point exception | 0 | | |

Of the 40 groups given up, 39 read arrays at a step, in `salib_sobol` (15), `veros_tke` (11), `veros_isoneutral` (9) and `skimage_delta_e` (4): each would be copied into a block first, and the copies cost as much as the passes the program saves, so the group leaves the nodes to NumPy. The fortieth, in `mpl_hillshade`, is a layout the kernel's call declined. Kernels that read at a step are what [lazy-codebases-findings.md](lazy-codebases-findings.md#what-is-open) parks. A layout at plan time would know these groups sooner, and would make no such kernel. Nothing is built.

## shaperules 0.6.0

Each requirement below was filed in shaperules with the figures of this document. Version 0.6.0 closes all of them. The layer was moved to it: `sizes.py` reads a mask's name with `forms.as_name`, since the formulas of 0.6.0 are of one kind, `PolyForm`, where 0.5.1 had three, and asks `dstack` for a stack. The tests pass on it as on 0.5.1.

| Issue | Requirement | In 0.6.0 | What it changes here |
|---|---|---|---|
| [9](https://github.com/sofeikov/shaperules/issues/9) | A fast path for integer sizes | A question on integers costs what the layer's route costs | Nothing: [the probe and the ghost](#what-is-not-proposed) stay, as there is nothing to gain |
| [10](https://github.com/sofeikov/shaperules/issues/10) | Indexing by arrays and masks, one name per mask, the complement | `IntArray`, `Mask`, `~mask`, `nonzero` and the like | The tool proves the shapes of 397 indexings by arrays and of `np.nonzero`. `x[~m]` has the length `n - k` there, which [the open question on `np.concatenate`](#open) would use |
| [11](https://github.com/sofeikov/shaperules/issues/11) | Facts about a name | `Facts`, taken by every rule | Nothing: the layer knows no bound on what a pending mask selects |
| [12](https://github.com/sofeikov/shaperules/issues/12) | Layout rules | `shaperules.layout` | Nothing in these programs: [Layout at plan time](#layout-at-plan-time) |
| [13](https://github.com/sofeikov/shaperules/issues/13) | `np.dot`, and the element type of the products | `dot`, `inner`, `outer`, `tensordot`, `vecdot`, `product_dtype` | The tool proves the shapes and types of every matrix product, 38 |
| [14](https://github.com/sofeikov/shaperules/issues/14) | Rules for `np.pad`, `np.clip`, the stacks, `np.searchsorted` and others | All of them | The tool proves `np.searchsorted` and `np.dstack`. The others are calls the layer does not defer |
| [15](https://github.com/sofeikov/shaperules/issues/15) | Python integers by value | Refused where NumPy raises for the value; `Unknown` for the type alone | The tool hands a number by its value |
| [16](https://github.com/sofeikov/shaperules/issues/16) | Element types of ufuncs outside NumPy | A table built from the live ufunc, registered by name | The tool registers SciPy's `erf` and `xlogy` and proves their types |
| [8](https://github.com/sofeikov/shaperules/issues/8) | Sums of products in the formula algebra | `PolyForm` | A reshape of `(n + 1, m)` has a formula; no program of the thirty-nine makes one |

So 0.6.0 completes the check: every shape the layer works out in the thirty-nine programs is now proven by a second, independent set of rules. It changes no figure of the layer's speed, because what it adds is answers the layer already had or questions about lengths the layer does not know at run time.

## shaperules 0.9.0: the shapes are shaperules'

Built. Until 0.9.0 the layer worked out every shape with rules of its own and asked shaperules only where those gave up on a length that is not known. Since 0.9.0 it asks shaperules first, and for everything it has a rule for.

### Why now

The layer's own rules were NumPy's rules written again, and the probe and the ghost are NumPy's calls. Neither carries over to another library. shaperules is being extended to torch and JAX ([issue 31](https://github.com/sofeikov/shaperules/issues/31)): 0.9.0 measures where they differ from NumPy and lays down the contract a library fills in, with NumPy's profile as the first, though no rule reads the profile yet. A layer whose shapes are shaperules' answers gets those libraries' shapes from the same calls once it does. Keeping a second set of rules beside it would be keeping NumPy's twice.

### What is built

- **`sizes.shape_of_call` gives the shape of every call of seven kinds:** element by element (`broadcast`), the matrix products (`matmul`, `dot`), the reductions (`reduce`), the running totals (`cumulative`), the searches (`searchsorted`), the stacks (`dstack`) and the views (`index` for a basic index, `reshape`, `transpose`, `swapaxes`, `expand_dims`, `squeeze`). A view's arguments are read by the NumPy function's own signature, so an axis or a shape given by keyword is the rule's argument of the same name.
- **Every length of every operand is a size of shaperules:** an integer, a mask's name, a formula, or the name of a formula forgotten. The answer is written back the same way, so a length that is known and one that is not take one road.
- **What shaperules answers is acted on as before.** `Known`: the call is deferred with that shape. `Refused`, or arguments no rule reads (an axis that is a float): where every length is known, the call is made on ghosts so that NumPy raises its own exception with its own message, and made at once if NumPy accepts it. `Unknown`: made at once.
- **A reduction is asked for its shape alone.** shaperules' `reduce` without `needs_elements` proves `()` for `np.max(x[mask])`, which the layer defers and whose error for an empty selection it raises when the graph is computed. `reduce_shape("max", ...)` would answer `Unknown`, and the call would be made at once. This is what [The present rules stay in front](#what-changed-in-the-building) kept the old rules for.
- **Three kinds keep a rule of the layer's.** An index of arrays: its shape needs what its positions are, which are values, checked against the bounds, with a path of its own for large tables. A partition: shaperules has no rule for it ([issue 66](https://github.com/sofeikov/shaperules/issues/66)), until [0.10.0](#shaperules-0100-partitions-axes-and-products). The positions of what is not zero: their length is a stand-in the layer makes. With an operand whose length is not known, the three are made at once, as they were.
- **The plain index of every call keeps `rules.basic_shape`.** It is asked on every call, not once, since the index differs on every turn of a loop. It takes 0.16 µs for `x[3]` and 0.55 µs for `x[1:-1, :]` on `(1000, 500)` where shaperules' `index` takes 0.61 µs and 0.86 µs, on an Apple M1 Pro.
- **The C core keeps its rules** for the first call of a ufunc, a reduction and a view, written in C beside the Python. A test holds what it answers to what `rules._plan` answers, which is now shaperules'.
- **An axis given as a NumPy integer is converted** with `operator.index` before it is handed over: shaperules 0.9.0 does not read one, and refuses `argmax` with one where NumPy accepts it ([issue 65](https://github.com/sofeikov/shaperules/issues/65)). The conversion went with [0.10.0](#shaperules-0100-partitions-axes-and-products).

### What is gone

From `rules.py`, 272 of its 1,810 lines: the rules `_elementwise_shape`, `_matmul_shape`, `_reduced_shape`, `_scanned_shape`, `_searched_shape`, `_stacked_shape` and `_view_shape`, and the three functions that decided when the stand-ins could be relied on and when to ask shaperules instead, `_holds_for_any_length`, `_takes_whole` and `_is_sound`, with `_plan_by_formulas`. From `sizes.py`, the switch that made shaperules optional, and the test that ran without it. In all the code and tests have 501 lines fewer and 233 more.

### What it gives

The tool was run on the twenty-nine programs of the corpus at the small size, in Python without the C core, before and after, both on shaperules 0.9.0:

| Kind of call | Deferred before | After |
|---|---|---|
| Element by element | 2,074 | 2,074 |
| Indexing by arrays | 297 | 297 |
| Reduction | 61 | 61 |
| Matrix product | 26 | 26 |
| View | 22 | 22 |
| Running total | 3 | 3 |
| Search | 1 | 1 |
| Positions of what is not zero | 1 | 1 |

Of the 2,607 first-time questions, the same calls were deferred, kind for kind, and the same eleven functions were not. `rules._plan` took 42.1 ms for all of them before and 32.1 ms after, one run each, on an Apple M1 Pro. One thing more is deferred: a reshape of what a mask selected with `order=` or `copy=`, whose shape neither changes.

### What it does not take

- **The element type.** It still comes from NumPy: from NumPy's resolver for a ufunc, which the C core asks as well, and from a probe otherwise. shaperules answers 2,470 of the 2,485 deferred calls' element types and agrees on all of them; the rest are a copy, a rounding and a cast, whose type is the operand's or the one asked for, and the running totals, searches and positions, which the tool does not ask of it. Its tables describe NumPy 2.1 and later, and the resolver is the NumPy that is installed. For torch and JAX the element type would have to come from shaperules as well, once its rules read the library they answer for.
- **The ghost.** A `Refused` names the exception NumPy raises but not NumPy's message, so the ghost still makes NumPy raise.

## shaperules 0.10.0: partitions, axes and products

Built. 0.10.0 answers the two issues the move to 0.9.0 filed: an axis given as a NumPy integer is read as NumPy reads it ([issue 65](https://github.com/sofeikov/shaperules/issues/65)), and `partition` has a rule ([issue 66](https://github.com/sofeikov/shaperules/issues/66)). The rest of the release moves its rules for joins, axes, indexing and reductions onto the library profile of 0.9.0, with no answer changed; the layer takes those as they are, and with them the readings for torch and JAX when it comes to ask for them.

### What is built

- **A partition's shape is shaperules'.** `np.partition` is read by its signature, as a view function is, and handed to `shaperules.partition` with its `kth` and its axis; `kind=` and `order=`, which the layer defers at NumPy's defaults only, choose how the elements are moved and not the shape, and are left out. A `kth` out of bounds, one that is not a whole number, an axis the array lacks: shaperules refuses them, and the ghost has NumPy raise its own message on the line, as before.
- **An axis is handed over as it is written.** `sizes._axis`, which turned a NumPy integer into a Python one, is gone, with the list of argument names it was applied to.
- **`np.dot` of arrays is a matrix product whatever their dimensions.** The layer deferred it for arrays of one or two dimensions, where it is `@`, and made it at once otherwise. shaperules' `dot` has NumPy's rule for every number of dimensions: no broadcasting from three, and a multiplication where an operand has none. The node is computed by `np.dot` itself, so nothing else had to know. A Python number as an operand is still made at once. The two products are a table of rules, `sizes.PRODUCT_RULES`.
- **The fused sum along short rows reads its axis with `shaperules.normalize_axes`,** in place of NumPy's `normalize_axis_tuple`, so the layer no longer imports NumPy's helper for axes.

### What is gone

From `rules.py`, `_ordered_shape`, which made the partition on an array of no size to have NumPy give the shape, and `DOT_DIMENSIONS`. From `sizes.py`, `_axis` and `AXIS_NAMES`. In all the code and tests have 91 lines fewer and 54 more.

### What it gives

- **A partition of what a mask selected is deferred along an axis whose length is known.** `np.partition(x[mask], 1)` on rows of five is `(k, 5)` for every `k`, and shaperules proves it. Along the axis the mask selects, `kth` has to fit a length that is not known: shaperules answers `Unknown`, and the call is made at once, as every partition of such a selection was before.
- **`np.dot` of three dimensions or more, and of an array with none,** is deferred with NumPy's shape, and raises NumPy's message on the line where the shapes do not fit.
- **The corpus is unchanged.** The tool was run on the twenty-nine programs at the small size before and after: the same 2,607 first-time questions, the same calls deferred, kind for kind, and the same eleven functions not deferred. None of the programs partitions what a mask selected or takes a product of three dimensions.

## shaperules 0.19.0: preconditions and matching measured, dependency bumped

The dependency is now `shaperules>=0.19.0`. No code in `prototypes/lazy/` had to change (`UnsupportedArgument` subclasses `TypeError`, which `sizes.shape_of_call` already catches as `REFUSED`). Running `shadow.py` on the 21 corpus programs that need no extra libraries asks 2,384 first-time questions and gets 0 differing answers.

Versions 0.11.0 to 0.19.0 add library dialects (`torch`, `jax`, `mlx`), sharper facts and layout rules, `sr.requires(..., no_copy=True)` for chain preconditions, and `sr.match_shapes` for matching symbolic shapes against concrete ones. Neither `sr.requires` nor `sr.match_shapes` is added to the runtime path, measured on Apple Silicon:

- **Unseen concrete shapes already stay in C.** `_core.c` computes unseen shapes for ufuncs, `reshape`, slicing, `transpose`, `expand_dims`, `matmul` and `sum` in 0.7 to 4.2 µs (+0.4 to +3.7 µs over fixed shapes) without calling `shaperules`, and `fuse.py`'s `_RECIPES` cache is already shape-independent. Across 6-op and 16-op expressions at 36k to 524k elements, varying shapes every iteration adds 1 to 4 µs to total wall time.
- **Matching or proving at run time costs more than what is left to save.** `sr.match_shapes` takes 9 to 17 µs per call in Python, and `sr.requires(..., no_copy=True)` takes 0.23 to 1.36 ms cold. Those belong to static tools and ahead-of-time fusion discovery, not the per-call runtime path.

## How it is checked

- **The shadow is a tool and a test.** `prototypes/lazy/programs/shadow.py` printed the tables of [Every question, asked twice](#every-question-asked-twice). Since 0.9.0 the shapes it would compare are mostly shaperules' own, so it compares what the layer still works out without it: the element type of every call, and the shape of an index of arrays and of the positions of what is not zero. A test runs it at the small size on the programs of the corpus that need no library and fails on any answer of shaperules that differs from the layer's. It holds the two projects to each other on real programs, which neither's own tests do.
- **Each call that became deferred is held to NumPy,** in [`tests/test_lazy_sizes.py`](../tests/test_lazy_sizes.py): the lines are run with the stand-in and with `numpy`, for masks that select nothing, one row, some and all, and the arrays and the exceptions compared.
- **The stacked sum is held to NumPy's bits and layout,** in [`tests/test_lazy_fusion.py`](../tests/test_lazy_fusion.py): one to nine arrays side by side, on either side of the product, with NaNs, infinities and signed zeros among them; columns of a larger array, slices that step, results of the same computation and plain `ndarray`s; arrays out of C order, which are left to NumPy; two NaNs of different bits multiplied in both orders, on ARM64, with columns read as they are and made inside, by the loop for adjacent elements and the one for any strides; an overflow, warned of at the line and raised; and the law switched off. A column made inside the pass is held the same way: `x - s`, `x + s` and `s + x` in any column, on either side of the product, for whole and fractional numbers of Python's and NumPy's types, both zeros, an infinity and a whole number beyond 2**53, with NaNs, infinities and signed zeros among the elements; the four ramps of perlin-numpy's octave; a column the program holds, one read twice, `s - x`, a NaN for the number and other expressions, each made by its own call; and an overflow or an invalid subtraction or addition, warned of as NumPy's, raised, and left alone where the column ignores it and the product does not. `np.dstack` as a node is held in [`tests/test_lazy_prototype.py`](../tests/test_lazy_prototype.py), with a write into an array after it was stacked, and the record `stack-fold` by [`tests/test_lazy_laws.py`](../tests/test_lazy_laws.py).
- **Sixty random programs** of views, new shapes, running totals and arithmetic on what a mask selected, each compared with NumPy after the gather.
- **The random programs of `tests/test_lazy_building.py`,** which are written with and without the layer's memories and compared node by node, now meet formulas, and write each by its text with a place for each mask.
- **Replanning after a pending mask's selection is held to NumPy and to mask-computed-before fusion,** in [`tests/test_lazy_fusion.py`](../tests/test_lazy_fusion.py) and [`tests/test_lazy_graphs.py`](../tests/test_lazy_graphs.py), both in Python and with the C core: `a[m] * 0.5 + b[m] * c[m]` across 0%, 1 element, 10%, 50%, 90% and 100% selected and across `MIN_ELEMENTS`; whole reductions, `np.flatnonzero(m)` indexing, derived formulas (`ravel()`), short-row sums and stacked-row sums; two independent masks and nested masks; mixed computations with earlier and later known-shape groups, direct stores, deferred whole-array writes, held intermediates and `compute_pending`; divide-by-zero warnings and exceptions; forgotten derived formulas; and `record.Recording()` graph snapshots.

## What changed in the building

- **The present rules stayed in front, until 0.9.0.** The design had `_holds_for_any_length` replaced by what shaperules answers `Known` for. The layer defers calls shaperules cannot prove, such as `np.max(x[mask])`, whose error for an empty selection it raises when the graph is computed. Asking shaperules first would have made those calls at once. So shaperules was asked only where the present rules gave up, and nothing that was deferred stopped being so. With 0.9.0 shaperules is asked first after all: a reduction is asked of `reduce`, which proves the shape alone, and no call stopped being deferred ([shaperules 0.9.0](#shaperules-090-the-shapes-are-shaperules)).
- **Nothing is substituted when a mask is computed.** The design had `sr.substitute_shape` turn formulas into integers. Each node already takes the shape of its value when it is computed, and that serves a formula as it serves a mask's stand-in.
- **A mask's name is made from its node number,** not with `sr.fresh`, so that the name of a stand-in can be written again from the integer alone, with no table for the masks.
- **A forgotten formula leaves a length, not nothing.** See [What is built](#what-is-built).
- **A call NumPy's arithmetic refused for the size of its stand-ins is deferred.** A sum of two selections about 2**23 wide was made at once for some masks and not for others, because the product of the stand-in and the width passes NumPy's limit on sizes for some node numbers. The formula has no such limit. `tests/test_lazy_building.py` held the old answer and now holds the new one.
- **The second part was measured before it was built, and is not built.** The design left it open whether programs exist that it serves. [What was found](#what-was-found) answers that, with what a prototype of it gains.
- **A second part was built that the design did not have.** [Arrays side by side, summed along the new axis](#arrays-side-by-side-summed-along-the-new-axis) came from the tool's list of calls that are not deferred, after the masked expression was measured and set aside. It needs shaperules only for a stack of selections.
- **A column that is an array and a number came after,** as part 2 of [issue 412](https://github.com/sofeikov/hotkernels/issues/412): the section above first left `x - 1` to a call of its own before the pass. Making it inside the pass found that the loop for arrays at any strides gave `g * np.dstack(...)` of two NaNs the other NaN on ARM64, which the rows made again in the program's order now put right; both `stack-fold` and column folding were then timed and verified on the Intel Core i5-14600KF as well.
- **The layer moved to shaperules 0.6.0.** Its formulas are one kind now, and `sizes.py` reads a mask's name with `forms.as_name`. The tool asks the rules 0.6.0 added (indexing by arrays, the products, `np.searchsorted`, the positions of what is not zero, ufuncs outside NumPy), and hands a NumPy scalar by its element type, since `np.float64` is a subclass of `float` and 0.6.0 reads a Python number by its value. The figures for 0.5.1 are kept beside those for 0.6.0.
- **The layer moved to shaperules 0.9.0, and its shape rules to shaperules.** That was not in the design, which kept the layer's own rules in front; [shaperules 0.9.0](#shaperules-090-the-shapes-are-shaperules) says why it changed and what it measured.
- **The layer moved to shaperules 0.10.0,** which closed the two issues 0.9.0 filed; [shaperules 0.10.0](#shaperules-0100-partitions-axes-and-products) says what that took and what it widened.
- **The layer moved to shaperules 0.19.0,** with no code changes required; [shaperules 0.19.0](#shaperules-0190-preconditions-and-matching-measured-dependency-bumped) records the varying-shape measurements showing why `sr.requires` and `sr.match_shapes` stay off the runtime path.
- **Pending-mask replanning was built ([issue 402](https://github.com/sofeikov/hotkernels/issues/402)).** When a node with an unknown shape finishes computing, `evaluate` learns its concrete length, substitutes primary and derived stand-ins into remaining pending nodes via `sizes.resolve_shape` (`shaperules.substitute`), and calls `Plan.replan` in place so both Python and `_core.run_nodes` pick up the new groups without modifying `_core.c`. See [Replanning after a selection is computed](#replanning-after-a-selection-is-computed).
- **The figures of this document were taken again with the tool,** in Python without the C core. They are a little larger than those the requirements filed in shaperules quote, which came from one run of thirty-seven programs, and were taken once more when `np.dstack` became a node.

## Open

> **Open.** Should `np.concatenate` be deferred?
>
> It is what makes `np.concatenate([x[m], x[~m]])` a shape the layer knows. It is also six calls in thirty-nine programs. Not built; noted because the part that is built makes it possible.

> **Open.** Is fusion before the run wanted?
>
> It is the use that is new, and the one with no figure behind it. It would say of a codebase which kernels to write before any input exists. What it needed of shaperules, issues 10, 13 and 14, is in 0.6.0.
