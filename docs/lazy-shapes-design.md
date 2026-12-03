# Shapes as formulas in the lazy layer

This is a design for the prototype of the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md), [`prototypes/lazy/`](../prototypes/lazy)). It asks what the layer can gain from [shaperules](https://github.com/sofeikov/shaperules), a library that holds NumPy's shape and element-type rules and answers them for sizes that are integers or formulas over names. Nothing here is built, and nothing here is in the package.

The layer works out the shape and element type of every call it defers. It does so with rules of its own and with NumPy: a probe for the element type, a ghost for the error ([`rules.py`](../prototypes/lazy/rules.py)). shaperules names the layer as its intended run-time client. This document measures what that would give, proposes the one part worth building first, and designs two more that wait on shaperules.

## Summary

- **shaperules agrees with the layer wherever it has a rule.** Thirty-seven programs were run with every first-time question of `rules._plan` also asked of shaperules 0.5.1: 2,848 shapes and 2,808 element types, and no disagreement. See [What was measured](#what-was-measured).
- **It is not proposed in place of the probe and the ghost.** A question costs 1.4 to 5.8 µs there and 0.3 to 0.8 µs by the layer's present route, and all the first-time questions of the thirty-seven programs together cost 30 ms. There is nothing to gain and something to lose. See [What is not proposed](#what-is-not-proposed).
- **What it has and NumPy has not is a size that is not an integer.** NumPy answers for the shapes it is handed. shaperules answers for `k`, `3*k` and `n - k`, and says whether the answer holds for every value of the names.
- **Proposed first: a length that is not known becomes a name.** Today it is an integer stand-in that cannot be multiplied, cannot occur twice in a shape, and stops fusion. As a name it can, and shaperules is asked only for the calls that carry one, which are few, so its speed does not matter. See [A length that is not known is a name](#a-length-that-is-not-known-is-a-name).
- **Then, if programs are found that need it: an expression on what one mask selected is fused.** `a[m] * 0.5 + b[m] * c[m]` with the mask pending runs at 0.84x to 1.09x of NumPy today. The names prove that the three selections have one length, which is the condition a kernel needs. Whether it gains is not known; the measurements here bound it loosely. See [An expression on what a mask selected](#an-expression-on-what-a-mask-selected).
- **Designed and not built: what a program will fuse to, found without running it.** With the shapes of a function's arguments given as formulas, the layer's own graph can be written with no values in it and read by the reader of expressions. See [Fusion before the run](#fusion-before-the-run).
- **Waiting on shaperules: the layout of a pending array.** The layer guesses it today. See [Layout at plan time](#layout-at-plan-time).
- **The kernels of the package gain nothing from this.** A hook is handed arrays that exist; a branch on `n` costs less than any proof.
- **Eight requirements are filed in shaperules,** [issues 9 to 16](https://github.com/sofeikov/shaperules/issues). The first part of this design needs none of them. See [What shaperules lacks](#what-shaperules-lacks).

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

On an Apple M1 Pro, with a script written for this document that the building adds to the repository ([How it is checked](#how-it-is-checked)).

### Every question, asked twice

`rules._plan` was wrapped. For each call it was asked to plan, the layer's answer was kept and the same question was put to shaperules 0.5.1. The programs were the twenty-seven of the corpus that run on this machine and the ten of `codebases.py`, at the small size, in Python without the C core. They wrote 91,982 nodes and asked 3,483 first-time questions; the rest were remembered.

| Kind of call | Deferred | Shape: rule, and agreed | Element type: rule, and agreed |
|---|---|---|---|
| Element by element | 2,659 | 2,659 | 2,641 |
| Reduction | 86 | 86 | 86 |
| View | 81 | 81 | 81 |
| Matrix product, `@` | 20 | 20 | 0 |
| Matrix product, `np.dot` | 18 | 0 | 0 |
| Running total | 2 | 2 | not asked |
| Indexing by arrays | 369 | 0 | 0 |
| `np.searchsorted` | 4 | 0 | 0 |
| All | 3,239 | 2,848 | 2,808 |

No answer of shaperules differed from the layer's. Of the eighteen element-by-element calls without an element type, sixteen were `np.copy`, `np.round` and `astype`, whose type needs no rule, and two were ufuncs of SciPy (`erf`, `xlogy`).

The other 244 questions were calls the layer does not defer. By how often they were asked: `np.pad` and `np.zeros_like` 40 each, `np.ptp` 33, `np.clip` 30, `np.average` 25, `np.dstack` 20, `np.broadcast_arrays` 10, `np.std` 9, `np.concatenate` 6.

Nine of the 3,239 deferred calls had an operand with a length that is not known, and no call was made at once because of one. The corpus holds almost no program that computes on what a mask selected.

### What a question costs

Best of five runs of 20,000 calls:

| Question | shaperules | The layer's route |
|---|---|---|
| Broadcast `(1000, 500)` with `(500,)` | 5.8 µs | `np.broadcast_shapes`, 0.77 µs |
| Element type of `add` of float64 and int16 | 1.7 µs | `np.add.resolve_dtypes`, 0.28 µs |
| Shape of `x[1:-1, :]` | 3.2 µs | `rules.basic_shape`, 0.56 µs |
| Shape of a sum along one axis | 1.4 µs | |
| Shape of a matrix product | 5.0 µs | |
| Broadcast `(n, 500)` with `(n, 1)`, `n` a name | 7.3 µs | none |

Over the experiment, the layer's route took 30 ms for the 3,483 questions and shaperules 39 ms for its 2,848.

### A masked expression today

`a[m] * 0.5 + b[m] * c[m]` on float64 arrays of 4,000,000 elements, `m = a < f`, with `fuse.enable()`, quickest of seven runs. Every way gave NumPy's bits.

| Selected | NumPy | Lazy, mask computed before | Lazy, mask pending | The whole expression fused, then one selection |
|---|---|---|---|---|
| 10% | 3.10 ms | 3.18 ms, 0.98x | 3.68 ms, 0.84x | 4.90 ms, 0.63x |
| 50% | 5.45 ms | 5.96 ms, 0.91x | 6.42 ms, 0.85x | 5.26 ms, 1.04x |
| 90% | 7.94 ms | 6.63 ms, 1.20x | 7.29 ms, 1.09x | 5.33 ms, 1.49x |

With the mask pending the three selections have a length that is not known and fusion declines them. The last column is not what a program wrote and is not proposed as it stands ([its condition](#an-expression-on-what-a-mask-selected)); it shows what three selections cost beside one.

## What is not proposed

**shaperules in place of the probe and the ghost.** It would remove a call to NumPy from each first-time question, and it is the use its own documentation sketches. The figures are against it:

- A question costs four to seven times what the layer's route costs.
- The questions are asked once each. Everything they cost in thirty-seven programs is 30 ms.
- A node is written in 1.4 to 2.5 µs in Python and 0.3 to 0.7 µs with the C core ([`prototypes/lazy/README.md`](../prototypes/lazy/README.md)). One broadcast by shaperules costs more than the node.
- The ghost gives NumPy's own exception with NumPy's message. A `Refused` gives the class and a message of shaperules' own.

A faster shaperules ([issue 9](https://github.com/sofeikov/shaperules/issues/9)) would make this harmless and would still gain nothing, since the 30 ms are the most there is to remove.

**shaperules for the package's kernels.** A hook of `hotkernels/` is called with arrays that exist. Which kernel takes them is a comparison of integers.

## A length that is not known is a name

### What the layer does now

How many elements a pending mask selects is not known until the mask is computed. [`graph.py`](../prototypes/lazy/graph.py) stands it in, inside a shape, as an integer no array can have: `UNKNOWN_FLOOR` (2**40) plus the mask's node number. NumPy's own shape arithmetic then carries it through broadcasting and reductions, and two selections by one mask have the same length. Its comment says that "the package is to have a type of its own for it". What the stand-in cannot do is written into three functions of `rules.py`:

| Function | What it turns down |
|---|---|
| `_is_sound` | A shape with two such lengths, "whose stand-ins NumPy cannot multiply", and "a length that came out of arithmetic on a stand-in and stands for nothing" |
| `_holds_for_any_length` | `np.reshape` and `np.ravel` of such an array, an index that takes part of that axis, `np.squeeze` without an axis |
| `_plan` | Any failure of a shape rule on such an operand: "the real length may be one the call is right for" |

Each of those calls is made at once, which computes the mask and everything it was computed from. And `fuse.py` declines a node whose shape has a stand-in at eight places (`graph.is_known`).

### What changes

A stand-in keeps its place in `Node.shape`, which stays a tuple of integers: the C core, the memory of plans and the numbering of shapes read it as they do now. What changes is what a stand-in stands for.

- **A table gives each stand-in a size of shaperules.** The stand-in of a mask is a name made with `sr.fresh`. `graph.unknown_length` writes the entry.
- **A stand-in can stand for a formula.** When a rule answers with a size that is not an integer and not an issued stand-in, such as `3*k` for `x[m].reshape(-1)` on rows of three, the layer issues a new stand-in and enters the formula for it. Two results with the same formula get the same stand-in, so NumPy's arithmetic and the layer's comparisons of shapes go on treating equal lengths as equal.
- **shaperules is asked only when an operand has a stand-in.** For every other call `_plan` is as it is. In the experiment that is 9 questions of 3,239, so the cost of a question does not enter.
- **The three answers are acted on as the layer acts now.** `Known`: the call is deferred with that shape. `Unknown`: the call is made at once. `Refused`: the call is made at once, so that NumPy raises its own exception with its own message. `likely` is never read.
- **When the mask is computed the names get their values.** `sr.substitute_shape` turns each shape that held a stand-in into integers, where the layer now replaces one integer by another.

`_is_sound` then turns down nothing that has an entry in the table, and `_holds_for_any_length` is what shaperules answers `Known` for.

### What becomes deferred

Checked against shaperules 0.5.1, with `k` a fresh name and `n` the length of the axis the mask is of:

| The program writes | shaperules answers | Today |
|---|---|---|
| `x[m].reshape(-1)`, `x[m].ravel()` on `(k, 3)` | `Known((3*k,))` | At once |
| `x[m].reshape(-1, 3)` on `(3*k,)` | `Known((k, 3))` | At once |
| A broadcast of `x[m]` with `y[m2]` along different axes, `(k, 1)` with `(j,)` | `Known((k, j))` | At once: two stand-ins |
| `np.concatenate([x[m], x[~m]])` | `Known((n,))`, once `x[~m]` has the length `n - k` | `np.concatenate` is not deferred at all |

The last row needs two things outside this part: the layer has no rule for `np.concatenate`, and the length of `x[~m]` has to be written as `n - k` when `~m` is the negation of a mask whose selection has a stand-in. The table of stand-ins makes the second a lookup. It is listed under [Open](#open).

### What stays at once

`x[m][:5]` and `np.max(x[m])`. The first has five elements only when `k` is at least 5, and the second raises when `k` is 0; shaperules answers `Unknown` to both, rightly. They need a bound on a name ([issue 11](https://github.com/sofeikov/shaperules/issues/11)).

### The dependency

shaperules is pure Python and installs nothing else. The prototype takes it as a dependency of a group in `pyproject.toml`, imported where `rules.py` first meets a stand-in. Without it the layer behaves as it does now. The `hotkernels` package is not touched.

## An expression on what a mask selected

This part is built only if the first part is, and only if programs are found that it serves ([Open](#open)).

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

## Fusion before the run

Designed, not built, and not proposed for building until the first part exists.

The layer finds what to fuse by running the program: [`mine.py`](../prototypes/lazy/programs/mine.py) ranks the shapes of expression in the corpus, and `make_kernel.py` writes a kernel from the name of a shape. Both need inputs and a run.

A graph needs no values. A node holds an operation, its operands, a shape and an element type. If the arguments of a function are lazy arrays with no values, whose shapes are formulas, the stand-in for `numpy` writes the graph of the function as it does now, and the reader of expressions of `fuse.py` reads it. What comes out, for every size the names can take:

- which expressions the function holds, and which kernels of the library cover them;
- which shapes of expression have no kernel, as input to `make_kernel.py`;
- where the graph is cut: a line that needs a value (`float(x)`, `if x > 0:`), which is where the dry run stops, as `get_lazy(strict=True)` stops a real one.

Whether an operand of an expression is a vector, a number or a row depends on which sizes are equal and which are 1. With formulas that is a question shaperules answers: `(n, m)` with `(m,)` is `Known((n, m))`, a row beside a matrix for every `n` and `m`; `(n,)` with `(m,)` is `Unknown`, and the dry run reports that the line broadcasts only if the two names are one.

It needs more than the first part does: every length of every shape may be a formula, so the stand-ins of the first part would carry all of them, and the limits that are counts of elements (`fuse.MIN_ELEMENTS`) have no answer for a name. It needs an integer fast path less than it needs rules: indexing by arrays ([issue 10](https://github.com/sofeikov/shaperules/issues/10)) and the products ([issue 13](https://github.com/sofeikov/shaperules/issues/13)) are in most of the programs of the corpus.

## Layout at plan time

Waiting on [issue 12](https://github.com/sofeikov/shaperules/issues/12).

Whether a sum along rows may be walked in C order, whether an index gives a view or a copy, and whether a write overlaps what it reads are questions about strides and offsets. The layer answers them on arrays that have their values, at eighteen places in its Python and throughout `_fused.c`. For a pending array it cannot:

- `fuse._may_be_in_c_order` answers True for a pending node, "whose layout `_RowSum.run` looks at once it is computed".
- `rules.is_doubtful_view` exists because whether `x[i]` is a view is not known until `i` is.
- `np.reshape` and `np.ravel` are left out of `rules.SURE_VIEWS` because they sometimes copy.

A layout carried beside a shape, with rules that say how each view changes it, would turn the first into an answer at plan time and would let the plan of a write be made before its operands are computed. shaperules has no such rules. Nothing is designed here beyond the requirement.

## What shaperules lacks

Filed there, each with the figures above:

| Issue | Requirement | Needed by |
|---|---|---|
| [9](https://github.com/sofeikov/shaperules/issues/9) | A fast path for integer sizes | Nothing proposed here; any client that asks for every call |
| [10](https://github.com/sofeikov/shaperules/issues/10) | Indexing by arrays and masks, one name per mask, the complement | The length of `x[~m]`; fusion before the run |
| [11](https://github.com/sofeikov/shaperules/issues/11) | Facts about a name: at least, at most, at most another size | `x[m][:5]`, `np.max(x[m])` |
| [12](https://github.com/sofeikov/shaperules/issues/12) | Layout rules | Layout at plan time |
| [13](https://github.com/sofeikov/shaperules/issues/13) | `np.dot`, and the element type of the products | Fusion before the run |
| [14](https://github.com/sofeikov/shaperules/issues/14) | Rules for `np.pad`, `np.clip`, the stacks, `np.searchsorted` and others | Fusion before the run |
| [15](https://github.com/sofeikov/shaperules/issues/15) | Python integers by value | Element types without a probe, which is not proposed |
| [16](https://github.com/sofeikov/shaperules/issues/16) | Element types of ufuncs outside NumPy | The same |
| [8](https://github.com/sofeikov/shaperules/issues/8) | Sums of products in the formula algebra | A reshape of `(n + 1, m)`; equal sizes of two buffers |

[A length that is not known is a name](#a-length-that-is-not-known-is-a-name) needs none of them.

## How it is checked

- **The shadow becomes a tool and a test.** `prototypes/lazy/programs/shadow.py` runs programs of the corpus with `rules._plan` wrapped and prints the tables of [Every question, asked twice](#every-question-asked-twice). A test runs it at the small size and fails on any answer of shaperules that differs from the layer's. It holds the two projects to each other on real programs, which neither's own tests do.
- **Each call that becomes deferred is held to NumPy.** As the tests of `tests/test_lazy_prototype.py` do: the lines are run with the stand-in and with `numpy`, for masks that select nothing, one element, some and all, and the arrays and exceptions compared.
- **A random test of shapes with stand-ins.** Views, reshapes and broadcasts drawn at random on what masks selected, each compared with NumPy after the gather.
- **The law of the masked expression is a record of `laws.py`,** checked as every record is: its two sides to the same bits on the judge's values, and the layer to applying it where it holds and not where it does not.
- **Every timing is taken with `fusion_time`** on native hardware, on programs added to the corpus for it.

## Open

> **Open.** Are there programs that compute on what a pending mask selected?
>
> The corpus has nine such calls in 3,239. Before the second part is built, programs that filter and then compute are looked for in the libraries `codebases.py` already draws on and added to the corpus. If none is found in code of other projects, the second part is not built and the first stands as a removal of three restrictions.

> **Open.** Should `np.concatenate` be deferred?
>
> It is what makes `np.concatenate([x[m], x[~m]])` a shape the layer knows. It is also six calls in thirty-seven programs. Not proposed in this design; noted because the first part makes it possible.

> **Open.** Is fusion before the run wanted?
>
> It is the use that is new, and the one with no figure behind it. It would say of a codebase which kernels to write before any input exists. It needs shaperules' issues 10, 13 and 14 first.
