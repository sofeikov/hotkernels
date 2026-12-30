# Fusion laws in the lazy layer

This is a design for the prototype of the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md), [`prototypes/lazy/`](../prototypes/lazy)). The registry, its tests and the function that names a node's laws are built; rewriting a whole tree is designed here and not built. Nothing here is in the package.

The layer fuses by pattern: where the graph holds a tree of operations a kernel was written for, the kernel computes it in one pass. Every time it does so it relies on an equation, "what the program wrote has the bits of what the kernel computes". Those equations were true and checked before this design, but none had a name. They were constants and branches of [`fuse.py`](../prototypes/lazy/fuse.py), mirrored by hand in [`_core.c`](../prototypes/lazy/_core.c), each held to NumPy by a test written for it alone, and the equations the layer must not apply were recorded only as sentences in two documents.

This design gives each equation a name and one record, checks every record the same way, and has the readers of expressions take their tables from the records. It is the discipline of deforestation without its machinery.

## Summary

- **The layer already does what deforestation does, by another mechanism.** An intermediate that is read once is never written to memory: it is a register inside a kernel, or a buffer of one block between two kernels. Deforestation gets there by rewriting the program; the layer gets there by choosing a kernel. See [What deforestation is, and what of it applies](#what-deforestation-is-and-what-of-it-applies).
- **Seventeen laws are applied.** Six say how a node is read as an operation, two say when two trees are one pattern, and nine say when a result need not be written. They are thirty-three records, since a law with several cases has a record for each. See [The laws the layer applies](#the-laws-the-layer-applies).
- **A law is one record in a registry,** [`prototypes/lazy/laws.py`](../prototypes/lazy/laws.py): its name, its two sides as NumPy expressions, the condition it holds under, the architectures it holds on, and the limits that say when applying it pays. `uv run python -m prototypes.lazy.laws` lists them. See [The registry](#the-registry).
- **The readers' tables are made from the records.** `SCALED`, `SQUARE_EXPONENTS`, `IN_PLACE`, `COMMUTATIVE` and `WHOLE_SCALARS` of `fuse.py` keep their names and their form, so the C core is handed what it is handed now and does not change.
- **Every law is checked one way, on the architecture the tests run on.** Its two sides are run on the real NumPy and compared bit for bit on the judge's values; then the layer is held to apply it where it holds and not to apply it where it does not. See [How a law is checked](#how-a-law-is-checked).
- **The equations that are false are records too.** Each has the operands on which its two sides differ, and a test holds that they still differ. Thirteen are listed, and eleven of them were run for this document on an Apple M1 Pro: seven differ in a value and four only in the sign of a NaN. See [The laws it must not apply](#the-laws-it-must-not-apply).
- **A law that changes an instruction or a pass over memory names its limit.** A law that computes the same instruction NumPy does needs none. This is the one thing deforestation in GHC lacks and the layer has, and the registry makes it a rule. See [Limits](#limits).
- **No speed is expected from this.** What any further fusion could remove is under half a percent of the run for twenty-one of the corpus's twenty-six programs ([lazy-fusion-design.md](lazy-fusion-design.md#how-far-any-fusion-could-go)). What this gives is one place where the layer's claim to NumPy's bits is stated and checked, and a way to add a law without touching three files.
- **Rewriting a tree is designed and not built.** Three new equations had NumPy's bits on the M1 Pro. The one that could gain time, a division by a power of two made as a product, would be the first law to compute another instruction than NumPy's, and whether the layer may do that is the user's decision. See [Laws on a whole tree](#laws-on-a-whole-tree) and [Open](#open).
- **Seven laws the literature has and the layer did not have were tried, and one is now applied.** A tool counts what each could take of thirty-seven programs at most: two occur in none, four are under 5% of one program, and the one worth building — an intermediate read twice computed inside the expression that reads it (`two-readers`) — is now applied in C inside `_core.find` (mirrored in Python `find`), cutting 121 MB of temporaries on `veros_eos` for a 1.02x speedup on Apple Silicon and 1.15x on x86-64 with zero planning overhead on computations that have nothing to share. The other six stay as `candidate` records held to NumPy's bits. See [The seven, tried](#the-seven-tried).
- **A loop generated for each expression is not proposed.** It is what stream fusion would be here, and it was measured: slower than the kernels' programs on the equation of state, level elsewhere. See [What is not proposed](#what-is-not-proposed).

## What deforestation is, and what of it applies

In a pure functional language `map f (map g xs)` builds a list that is read once and thrown away. Three lines of work remove it, and all three are equations applied by a compiler wherever their left side is found.

- **Deforestation** [[1]](#ref-1) rewrites a composition of functions so that the tree between them is never built.
- **Short-cut fusion** [[2]](#ref-2) does it with one law, `foldr c n (build g) = g c n`: a producer written with `build` and a consumer written with `foldr` cancel. The law is true because of the type `build` demands of its argument, by the free theorem of that type [[3]](#ref-3).
- **Stream fusion** [[4]](#ref-4) turns each list function into a step function over a state, so that a chain of them is one loop, and it fuses functions the short-cut law cannot, such as a `zip` of two producers [[5]](#ref-5).

The same idea was carried to arrays. Repa [[6]](#ref-6) and Accelerate [[7]](#ref-7) keep an array as a function from index to element until it is forced, Futhark [[8]](#ref-8) fuses its array combinators by rewriting a graph of them [[9]](#ref-9), and Bohrium [[10]](#ref-10), which runs NumPy programs, poses the choice of which array operations to fuse as a partitioning of their graph under a cost model.

```mermaid
flowchart TB
    subgraph eager["NumPy: two passes"]
        direction LR
        b1["b"] --> m1["pass 1: s * b"] --> t1[("temporary array")] --> a1["pass 2: a + temporary"] --> r1["result"]
        a0["a"] --> a1
    end
    subgraph fused["The layer: one pass"]
        direction LR
        b2["b"] --> k["one kernel: a + s * b"] --> r2["result"]
        a2["a"] --> k
    end
    eager ~~~ fused
```

| In deforestation | In the lazy layer |
|---|---|
| A producer and its one consumer | A node read by one other node of the computation and held by nothing else |
| The rule fires, and the list is gone | A shape of the library covers both nodes, and the intermediate is a register or a block's buffer |
| The compiler refuses where the intermediate is shared | `held_among` and `count_uses`: an intermediate read twice, or that the program has a name for, is an operand |
| The laws assume no mutation and no aliasing | A write is a node defined as a copy with the write made into it; it goes into the array's own memory only when nothing reads what the array held |
| No rule says when a rewrite pays | Every fusion has a limit that was measured: a floor on the elements, operations for each array copied, a row's length |
| Bit-exact floating point is not a goal | It is the layer's one rule: every operation is the instruction NumPy's loop executes, in the program's order, each rounded by itself |

Two things do not carry over.

- **A stream is one element at a time, in order.** A kernel computes eight elements a step and a program of kernels 4,096 a block. The laws below say why that is the same result. Generalized stream fusion [[11]](#ref-11) answers this for Haskell's vector library, by having a stream carry more than one representation of itself, one of them in chunks a vector instruction takes; it is the nearest published work to what the kernels do, and it generates its loops where the layer chooses them.
- **A rewrite makes new code; the layer chooses code written beforehand.** Each kernel is checked by the judge on 20,000 to 370,000 cases before a program meets it. A loop written at run time for an expression would be checked by nothing.

Floating point is why the second matters. IEEE 754 [[12]](#ref-12) fixes the result of each operation and nothing about a sequence of them: addition is not associative [[13]](#ref-13), a sum's value depends on the order it is added in, which for NumPy is pairwise [[14]](#ref-14), and a compiler that contracts or regroups changes bits without being wrong by its own rules [[15]](#ref-15). A fusion that is to give NumPy's [[16]](#ref-16) bits has to keep the order of operations NumPy has, which the literature on fusion does not ask of itself.

So what is taken from deforestation is its discipline: name each law, give its condition, check it once, and let the machinery that already exists apply it.

```mermaid
flowchart TD
    P["The program's lines"] --> G["Graph of pending nodes"]
    G -->|"reading laws: x ** 2 is one multiplication"| E["Expressions: trees of operations"]
    E -->|"matching laws: operands in either order"| T["Tiles: one kernel for each shape found"]
    T -->|"fusion laws: nothing written between the steps"| R["A program of kernel calls, run a block at a time"]
    R --> O["The result, with NumPy's bits"]
    X["Rejected equations"] -.->|"never applied"| E
```

## The laws the layer applies

Each was in the code before the registry, and each is held to NumPy by a test of its own in [`tests/test_lazy_fusion.py`](../tests/test_lazy_fusion.py) or by the judge's check of a kernel.

### How a node is read

A reading law says that a call the program wrote is one operation of a pattern.

| Law | The program writes | It is read as | Holds because | Where |
|---|---|---|---|---|
| `square` | `x ** 2`, `x ** 2.0`, `x ** np.int64(2)` | `sq(x)`, as `np.square(x)` is: one multiplication | NumPy's loop for a power of 2 multiplies | `SQUARE_EXPONENTS`, `operation_of` |
| `square-product` | `x * x`, both operands the same array | `sq(x)` | It is that multiplication | `_Finder._operation` |
| `scale` | `np.radians(x)`, `np.deg2rad(x)`, `np.degrees(x)`, `np.rad2deg(x)` | `mul(x, c)` with `c` the constant NumPy folds | NumPy's loop is one multiplication by that float64 | `SCALED`, `operation_of` |
| `whole-number` | `np.int64(k) * x` on a float64 `x`, and any other whole number of NumPy's | The operation with the number `float(k)` | NumPy converts such a scalar to float64 once, by C's conversion, and runs the float64 loop | `WHOLE_SCALARS`, `_is_number` |
| `operator-write` | `x += y` on the whole of a float64 array | `add(old x, y)` laid out as `x` | The same loop adds the same operands, and nothing is cast on the way in | `IN_PLACE`, `rewrite_write` |
| `out-write` | `np.add(a, b, out=x)` | `add(a, b)` into the memory `x` had | The call leaves nothing of what `x` held | `call_of` |

### When two trees are one pattern

| Law | Statement | Holds on | Where |
|---|---|---|---|
| `commute` | The two operands of `add` and of `mul` may be in either order; so may those of `max` and `min` | `add`, `mul`: both architectures. `max`, `min`: ARM64 alone. On x86-64 NumPy's maximum of two zeros is its second operand | `COMMUTATIVE`, `_fits`, `_structure` |
| `twice-read` | An array read in two places is two leaves: `a + s * a` is `add(V0,mul(S0,V1))` given one pointer twice | Both. A kernel only reads its inputs | `_Finder._operand` |

`commute` holds for inputs with one kind of NaN. Of two NaNs with different bits an operation returns its first operand's, so the order shows; that is the one thing the kernels leave unspecified ([kernels/README.md](../prototypes/lazy/kernels/README.md#what-is-not-specified)).

### When a result need not be written

These are the fusion laws proper. Each has an argument, given once here, and the argument is about the order of floating-point operations.

| Law | Statement | Condition |
|---|---|---|
| `map-map` | `f(g(x), y)` computed element by element, `g` then `f` at each, has the bits of NumPy's pass for `g` followed by its pass for `f` | Every operation is one IEEE operation, the instruction NumPy's loop executes. All of one shape and float64 |
| `blocks` | A program of kernels run 4,096 elements at a time, each step into a buffer, has the bits of each kernel run over the whole array | The same |
| `fold-map` | `np.sum(f(x))` computed with no array of `f(x)` has NumPy's bits | The additions are NumPy's pairwise additions, in its order, for that length. The arrays lie in one run |
| `row-fold` | `np.sum(a * b, axis=-1)` on rows of two to seven is `(0.0 + a0 * b0) + a1 * b1 ...` at each row | NumPy's result is in C order. `np.max` and `np.min` are not taken |
| `stack-fold` | `np.sum(np.dstack((c0, c1)) * g, 2)` is `(0.0 + c0 * g0) + c1 * g1` at each element, read from `c0` and `c1` where they are; a column `x - s` is `x + (-s)`, made as it is read | Two to seven float64 arrays of two dimensions. Each, and the other side of the product, is walked in C order. Nothing else reads the stack, nor a column made as it is read, whose number is not NaN ([lazy-shapes-design.md](lazy-shapes-design.md#arrays-side-by-side-summed-along-the-new-axis)) |
| `store-map` | `u[part] = e` computed straight into the part has the bits of `e` computed and then assigned | Float64 into float64. A kernel is never asked to write memory it reads, other than element for element |
| `in-place` | A kernel's result may be written over one of its operands, element for element | Every load of a step comes before its store; the module calls only lengths for which that holds |
| `two-readers` | An intermediate read twice by one expression is computed inside it | Every reader in the one expression; nothing else holds the intermediate; one shape; operands in one run |
| The walks | An expression's elements may be visited in any order and in any grouping | The result is laid out as NumPy lays it out, so that a later sum adds in NumPy's order |

The walks are one law with one argument, and seven records, since each walk has a condition and limits of its own:

| Record | The walk | Its condition |
|---|---|---|
| `walk-rows` | An expression on slices is a run of its kernels for each row | Strides positive. Rows of fewer than sixteen elements all at one pitch |
| `walk-through` | Short rows at one pitch are walked straight through, and what lies between them is computed and dropped | Every array has the same elements between its rows |
| `walk-repeated` | An array the same along an outer axis is read from a buffer that repeats it | The array has the length of the innermost axis |
| `walk-gathered` | An array that steps over elements is copied into a block for the kernels | More operations than arrays to copy |
| `walk-row-values` | One value for each row is a number for the row's run, or is filled into a block | The other arrays lie one row after the other |
| `walk-out-of-order` | Arrays that all lie in one other order are walked in that order | Every array in the same order, and no axis of length one |
| `walk-alone` | One operation that NumPy would make a short row at a time is a kernel's | Rows shorter than sixteen, and an operand that does not lie in one run with the others |

**Why `map-map` and `blocks` hold.** The result of an element-by-element operation at one element depends on its operands at that element and on the rounding mode, and on nothing else. NumPy applies `g` to every element and then `f` to every element. A kernel applies `g` and then `f` to each element in turn. Either way element `i` goes through the same two instructions on the same bits, and each rounds by itself, so the bits are the same. Nothing in the argument depends on how many elements are done between `g` and `f`, which is why eight at a step and 4,096 at a block are the same law. It fails the moment two operations become one instruction that rounds once, which is why no kernel has a multiply-add.

**Why the floating-point flags do not break it.** The flags are sticky, so after all the operations the same set is raised in either order. What is lost is which operation raised one, and NumPy names the operation in its warning. So a flag NumPy would report drops the kernel's result and NumPy's calls are made ([lazy-fusion-design.md](lazy-fusion-design.md#floating-point-exceptions)). A walk that computes elements nobody asked for can raise a flag NumPy would not; that drops the result too.

**Why `fold-map` needs NumPy's tree.** Floating-point addition is not associative. `sum(f(x))` is a number that depends on the order of the additions, and NumPy's order is pairwise in a tree whose shape depends on the length. The law is true for that one order and for no other, so the kernel walks NumPy's tree ([lazy-fusion-design.md](lazy-fusion-design.md#reductions)).

**The condition that is not about truth.** "Read once and held by nothing else" is deforestation's sharing condition, and here as there it is about cost. Fusing past an intermediate that something else reads would still give the right bits; it would compute the intermediate twice. So a wrong count of readers costs time and never a result, which [lazy-fusion-design.md](lazy-fusion-design.md#planning) already relies on.

## The laws it must not apply

Each of these is an equation a compiler or a person would reach for. All but the first and the last were run for this document on an Apple M1 Pro with NumPy 2.5.5: both sides in plain NumPy, on every pair of 123 float64 values (zeros of both signs, infinities, one NaN, the largest and smallest numbers, denormals, and a hundred random values of ordinary, huge and tiny size), 15,129 pairs, compared bit for bit. The script is not in the repository. Each row is now a record with operands on which its two sides differ, and a test holds that they still do: the first by a multiply-add made in exact arithmetic, and the last, which is the law `commute-max` on the architecture it does not hold on, when the tests run on x86-64.

| Equation | Verdict | Where the two sides differ |
|---|---|---|
| `a * b + c` as one multiply-add | Rejected | It rounds once where NumPy rounds twice ([lazy-fusion-design.md](lazy-fusion-design.md#why-the-bits-are-numpys)) |
| `x / s = x * (1 / s)` | Rejected | For `s` of 3.0, 32 of the 123 values: the largest float64 divided by 3.0 is 5.992310449541053e+307, and its product with `1 / 3.0` is 5.992310449541052e+307 |
| `x / y = x * (1 / y)` | Rejected | 3,061 pairs; `0.0 / 5e-324` is 0.0 and the product is NaN |
| `s0 * (s1 * x) = (s0 * s1) * x` | Rejected | With 0.1 and 3.0, 50 of the 123 values: at `x` of 3.0, 0.9 and 0.9000000000000001 |
| `(x / s0) / s1 = x / (s0 * s1)` | Rejected | With 3.0 and 7.0, 25 of the 123 values |
| `x + 0.0 = x` | Rejected | `-0.0 + 0.0` is `0.0` |
| `-(a - b) = b - a` | Rejected | Where `a` equals `b`, 120 pairs: `-0.0` and `0.0` |
| `np.sqrt(x * x) = np.abs(x)` | Rejected | The square overflows, underflows or rounds, 69 of the 123 values: `inf` for 1e308 |
| `a + (-b) = a - b` | Rejected | Every value is the same. Where `b` is NaN the result's sign differs, 122 pairs |
| `a - (-b) = a + b` | Rejected | The same |
| `(-a) * b = -(a * b)` | Rejected | The same, 130 pairs |
| `(-x) ** 2 = x ** 2` | Rejected | The same, 123 pairs |
| `np.maximum(a, b) = np.maximum(b, a)` on x86-64 | Rejected there | Two zeros of different sign give the second operand ([kernels/README.md](../prototypes/lazy/kernels/README.md)); not run again for this document |

The four that differ only in a NaN's sign are the ones worth having in a registry. A negation flips the sign of a NaN, so the program itself makes a second kind of NaN from one, and then the order of operands shows. clang made the first of them in a kernel's C reference, and the judge found it: `s0 + (-|a|)` became `s0 - |a|` ([kernels/README.md](../prototypes/lazy/kernels/README.md)). That finding is a sentence in a README today.

## The registry

One module, [`prototypes/lazy/laws.py`](../prototypes/lazy/laws.py), that imports NumPy and nothing of the layer. `fuse.py` imports it.

```python
@dataclass(frozen=True)
class Law:
    """One equation the layer computes by, one it could, or one it must not: what a program writes, and what is
    computed for it."""

    # The law's name, as tests, listings and the documentation give it.
    name: str
    # Whether it is a law the layer applies, and of which kind, one it does not apply, or an equation it must not.
    kind: Kind
    # The law in one line, for the listing.
    statement: str
    # What has to be true of the operands, in words.
    condition: str
    # The architectures the law holds on. Empty for a rejected equation.
    holds_on: frozenset[Architecture] = BOTH
    # The left side as a program writes it, a function of arrays and then numbers, run on the real NumPy and on
    # lazy arrays. None for a fusion law, whose sides are one expression.
    written: Callable[..., Any] | None = None
    # The right side in the same terms: the operations the layer computes for it.
    computed: Callable[..., Any] | None = None
    # How many arrays the two sides take, and how many numbers after them.
    arrays: int = 0
    numbers: int = 0
    # The table of `fuse.py` this law gives entries to, and the entries as (key, value); None and empty for a
    # law the readers apply by other code.
    table: Table | None = None
    entries: tuple[tuple[Any, Any], ...] = ()
    # The constants of `fuse.py` that say when applying the law pays.
    limits: tuple[Limit, ...] = ()
    # Why the law needs no limit, where it has none.
    unlimited: str = ""
    # Operands on which the two sides differ: for a rejected equation, and for a law that holds on one
    # architecture, where it is what shows on the other.
    counterexample: Counterexample | None = None
    # The programs of a fusion law: `fused` says whether the layer applies the law to the program.
    programs: tuple[Program, ...] = ()
    # Operands on which the left side raises a floating-point flag and the right side none, as a counterexample
    # is written: for a candidate whose values are NumPy's and whose warnings are not, which could be applied
    # only where nothing is reported.
    flagged: Counterexample | None = None
```

```python
Law(name="scale-radians", kind=Kind.READING,
    statement="np.radians(x) is x * (pi / 180)",
    condition="float64",
    written=lambda x, y: np.radians(x) + y, computed=lambda x, y: x * RADIANS + y, arrays=2,
    table=Table.SCALED, entries=((np.radians, RADIANS),), unlimited=SAME_INSTRUCTION),
```

- **What a record may be is an enumeration,** not a string: its `Kind`, the `Architecture`s it holds on, the `Table` it gives entries to, and the `Limit`s it names. Each is a string enumeration whose values are made from its members' names, so nothing is written twice; a limit's name is the name of its constant in `fuse.py`, and a table's the name of the table there.
- **The two sides are NumPy expressions,** as a kernel's oracle is one. The pattern is not written down a second time: run on lazy arrays, each side writes a graph, and its shape is its pattern, read as a kernel's is ([lazy-fusion-design.md](lazy-fusion-design.md#the-library)).
- **Each side has a second operation,** `+ y` in the record above. One operation by itself is NumPy's call, so with it alone the layer would compute nothing of a law. With a second, a kernel computes what the law reads, and the check is of the kernel's bits.
- **The readers' tables are built from the records.** `fuse.SCALED` is `laws.mapping(laws.Table.SCALED)`, and the same for `IN_PLACE`; `SQUARE_EXPONENTS` and `WHOLE_SCALARS` are `laws.members` of their tables, and `COMMUTATIVE` is the pattern's names of the ufuncs the laws give. Each keeps its name and its form, and each was compared with what it was before, entry for entry and in order. `_Finder` reads them as before, and `find_setup` hands the C core the same dictionaries, so nothing the core does changes and the tests that hold the two readers to each other stand as they are.
- **A table entry with no record cannot exist,** since the tables have no other source.
- **A record that cannot be checked is refused when the module is loaded:** a rejected equation with no counterexample, a law that holds on one architecture with nothing to show on the other, a fusion law with no program the layer fuses, a law with neither a limit nor a reason for none, a name or a table's key used twice.
- **The operations themselves stay where they are.** `ARITHMETIC`, `UNARY` and `COMPARISONS` are the vocabulary of a pattern, not laws between two ways of writing something. Their names are the members of `fuse.Op`. That `np.add` is one IEEE addition is held by the kernel of that one operation, which the judge checks against NumPy's call.
- **A law of the tables above may be several records.** `scale` is four, one for each of NumPy's names, `square` is one for the exponent 2 and one for 2.0, `operator-write` is one for each operator, `commute` one for each operation, and the walks one for each walk: thirteen reading records, five matching ones and fifteen fusion ones, each checked by itself.
- **`holds_on` replaces the test of the machine's name** that `COMMUTATIVE` was built with. The laws for `max` and `min` hold on ARM64 alone, and on x86-64 the same records are checked as laws that are not applied. On a machine that is neither architecture no law holds, as no kernel exists there.
- **A fusion law has programs in place of sides.** Both sides of `map-map` are the same NumPy expression; what differs is how it is computed. Its record holds programs the layer fuses, and one for each way the condition can fail: the intermediate read twice, the intermediate held by a name, an operand of another shape. A `Program` has its lines as a function, the shapes it is run at, and whether the layer computes it with kernels.
- **A law that is true and not applied is a record too,** of the kind `candidate`. It has two sides and no table, limit or counterexample, since nothing computes by it. The six unapplied laws of [The seven, tried](#the-seven-tried) are such records, under the names `programs/candidates.py` measures them by; the seventh, `two-readers`, is now an applied fusion law.
- **A new law of a form the readers have is one record.** Another ufunc that is one multiplication by a constant, say. A law of a new form needs both readers changed, as before.

## How a law is checked

One test module, `tests/test_lazy_laws.py`, with one parametrised case for each record, checked against the architecture it runs on. CI runs `pytest tests` on x86-64, and its Apple Silicon job runs this module by itself.

```mermaid
flowchart LR
    L["A record: written and computed"] --> Q1{"On NumPy: the same bits?"}
    Q1 -->|"no"| N["A rejected equation: the layer must give the bits of what was written"]
    Q1 -->|"yes"| Q2{"On lazy arrays: read as one pattern?"}
    Q2 -->|"yes"| Q3{"Computed by kernels, to NumPy's bits?"}
    Q3 -->|"yes"| A["A law the layer applies"]
```

| Kind | What is held |
|---|---|
| Reading, matching | 1. **The equation is true:** `written` and `computed`, in plain NumPy, give the same bits. 2. **The layer applies it:** on lazy arrays the two write graphs of one pattern, with either reader. 3. **And computes it:** the layer's run of `written` has NumPy's bits, and kernels computed it. 4. **A reading law is named:** `fuse.laws_of` gives its name on a node of what `written` writes, and on none of `computed`'s |
| Fusion | The layer's run of each of the record's programs has NumPy's bits, on ordinary and on special values, at every length around a step of eight and a block of 4,096 or at the program's own shapes. `fuse.STATS` says nodes were fused for a program the layer fuses, and that none was for a program whose condition fails |
| Rejected | 1. **The counterexample still is one:** the two sides differ on it in plain NumPy. 2. **The layer does not apply it:** its run of `written` on the counterexample has the bits of `written`, which are not `computed`'s |
| A law on an architecture outside `holds_on` | As a rejected one, and its two sides are read as two patterns |
| Candidate | 1. **The equation is true:** its two sides give the same bits in plain NumPy, on the same operands as a law's. Nothing of the layer is asked. 2. **Where its warnings are not NumPy's, they still are not:** on the record's `flagged` operands the left side raises a flag and the right side none, with the same values |

- **The operands are the judge's.** Every float64 value class of [`judge/cases.py`](../judge/cases.py) at every length to 65, each array of a case of another class, and arrays that hold between them every tuple of ten special values. A number is tried as zero of both signs, a huge and a tiny value, both infinities and a NaN, as `make_kernel.py` tries a kernel's numbers.
- **The operands would have caught every rejected equation.** Each of the eleven with two sides in NumPy, tried as if it were a law, differs on 128 to 998 of these cases.
- **The domain is the kernels' domain:** every NaN of an input has the bits of this processor's invalid operations, as each fused kernel's spec arranges with `one_nan`. A result's NaN is compared bit for bit.
- **Lengths to 65 are not for the arithmetic.** An element-by-element equation is true at one element or at none. They are for NumPy: on x86-64 its loop for `a + b` returns one operand's NaN in blocks of eight and the other's in the elements left over, and a law has to be true of the loop NumPy runs.
- **A rejected law that starts to hold is a failure of the test.** Then NumPy or the compiler has changed, and somebody should look.
- **This is a check and an argument, not a machine-checked proof.** The fusion laws have the argument above. The reading laws rest on what NumPy's loop for a call is, which is a fact about NumPy's source that only a comparison with NumPy can hold. An identity of IEEE arithmetic alone could be proved by a solver; none of the laws applied today is one.

The tests that hold each of these laws now stay. Most say more than the law: `test_a_whole_number_of_numpys_is_a_number_as_its_float_is` tries twenty-three scalars in twenty-seven expressions. The registry's case is the one that is the same for every law.

## Limits

Deforestation in GHC fires wherever its rule matches, on the assumption that removing an intermediate is always good. The layer never assumed that, and its limits are constants with a measurement behind each. The registry ties each to the law it limits.

| Law | Its limits | Set by |
|---|---|---|
| `map-map`, `fold-map` | `MIN_ELEMENTS`, 32,768 elements: below it nothing is written down | A node costs about a microsecond; [lazy-fusion-design.md](lazy-fusion-design.md#planning) |
| | `MOST_OPERATIONS`, 6 to a shape, and `MOST_DEPTH`, 200 operations deep | A kernel's registers; Python's limit on calls within calls |
| | A line whose kernel raised a flag NumPy reports is left to NumPy from then on | The expression is computed twice |
| `blocks` | `BLOCK_ELEMENTS`, 4,096 | The sweep from 256 to 32,768 on the corpus |
| `walk-gathered` | `OPERATIONS_A_COPY`, three operations for each array copied or filled | A copy costs a pass: 458 µs for a million elements three apart |
| `walk-rows`, `walk-through` | `SHORT_ROW`, 16 | The tables of [lazy-fusion-design.md](lazy-fusion-design.md#computing-a-group) |
| `walk-alone` | `SHORT_ROW`, 16, and `SLIGHT_ROW`, 8 | The table of one operation by itself in [lazy-fusion-design.md](lazy-fusion-design.md#an-expression-block-by-block) |
| `walk-row-values` | `ROW_VALUES_BELOW`, 32, and `SHORT_ROW` | [lazy-fusion-design.md](lazy-fusion-design.md#planning) |
| `walk-repeated`, `walk-out-of-order` | None: nothing is copied but the repeated array's own elements, and no pass is added | |
| `store-map`, `in-place` | `MIN_ELEMENTS`, as for any expression | Whether the result goes into the array itself is a condition and not a limit: a kernel's result is dropped when it raised a flag NumPy reports, which needs the operands to be what they were |
| `two-readers` | `MIN_ELEMENTS`, `MOST_SHARED_PATHS` (2,000), `FEW_SHARED_PATHS` (256), `MOST_SHARED_READS` (16), `MOST_DEPTH` (200), and `SHARE_IN_ONE_RUN` (True) | [How large an expression may grow](#how-large-an-expression-may-grow); restricted to contiguous operands because longer programs on slices slowed `veros_tke` and `hdiff` |

The rule for the registry:

- **A law that computes the instruction NumPy computes, in the pass NumPy makes, needs no limit.** All six reading laws and both matching laws are of that kind. `np.radians(x)` read as a product is the same multiplication.
- **Any other law names a limit, and the limit's comment names its measurement.** A limit is a member of `Limit`, each of which a test holds to name a constant of `fuse.py`. A record with no limit and no reason for having none is refused when the registry is loaded. Four fusion records have a reason: the two walks above, `row-fold`, whose bound of two to seven elements is where NumPy's order of addition changes, a condition of its truth, and `stack-fold`, whose bound is that one.
- **A law is adopted with three things:** its check, its share of the corpus's time by [`programs/mine.py`](../prototypes/lazy/programs/mine.py), and the layer timed with it and without it on native hardware. A law with no share of any program is not written, however true it is.

## What a run reports

Nothing is counted on the way through the readers; a counter there would cost every program for the sake of a report.

- **The fusion laws are counted already.** `fuse.STATS` has the nodes fused, the writes made as one call, the calls declined for a layout and those dropped for a flag, and it is what the laws' tests read to say that a program was fused. The counters keep their names.
- **The reading laws are named on request.** `fuse.laws_of(node)` says which laws read a node as an operation: `("operator-write-add",)` for `x += y`, `("square",)` for `x ** 2`, nothing for `a + b`. It asks the readers' own `call_of` and `operation_of`, so it cannot disagree with them about which nodes are read. It is what the graph page would show of fusion ([issue 312](https://github.com/sofeikov/hotkernels/issues/312)), and nothing that plans or computes calls it.
- **The registry is listed by** `uv run python -m prototypes.lazy.laws`: each record's name, its kind, whether the layer applies it on this machine, and what it says.
- **The site shows the registry.** The fusion chapter has a figure, [`docsite/static/widgets/fuselaws.js`](../docsite/static/widgets/fuselaws.js), in which a reader picks a line and sees NumPy's passes over memory beside the layer's one, the laws that take the one to the other, and for a rejected equation the operands on which its two sides differ, with the bits of each side. Nothing of a law is typed into the figure but its name: the site's build (`laws` of [`docsite/data.py`](../docsite/data.py)) reads every record from the registry, with the value of each limit from `fuse.py`, and runs the two sides of every counterexample with NumPy on the machine that builds the site, which the figure names. A rejected equation whose sides agree there fails the build, as it fails its test. What the layer does with each of the figure's lines is recorded in the figure, from a run of the prototype on the M1 Pro.

## Laws on a whole tree

Every law above is applied at one node or between a node and its operand. An equation between two trees needs a rewrite of the tree, which the layer does not have. This section says where one would go and what it would be for. It is not built.

- **Where.** Both readers give Python the same `Expression`, a tree of `Term` and `Leaf`. A rewrite of that tree, after `find` and before `tile`, is Python alone and needs nothing of the C core.
- **What it costs.** A plan is remembered by the shape of its tree, so a tree is rewritten the first time its shape is seen and looked up afterwards.
- **A condition on a number's value is decided when the program runs.** A number may be a pending sum when the plan is made. So such a law gives the plan a second program and a question about one number, and the question is asked when the group is computed. The layer does this already for an expression with one value for each row, which keeps a second program beside the first ([lazy-fusion-design.md](lazy-fusion-design.md#planning)).

Three equations of this kind were run with the rejected ones above, on the same pairs, and had NumPy's bits:

| Equation | Condition | Verdict on the M1 Pro | What it could be for |
|---|---|---|---|
| `x / s = x * (1 / s)` | `s` is a power of two, of either sign, whose reciprocal a float64 holds: tried at 2 to the power -1023, -1022, -600, -52, -3, -1, 0, 1, 2, 10, 52, 600, 1022 and 1023 | Identical. At 2 to the power -1074 the reciprocal is infinite and the equation fails | A product for a division. NumPy's own loops, nothing installed: `x / 2.0` takes 0.266 ns an element on 4,096 and `x * 0.5` 0.219 ns; on a million, 0.198 and 0.187. The quickest of seven, on a machine not known to be idle |
| `a - s * b = a + (-s) * b` | `s` is not NaN | Identical for thirteen numbers, zeros and infinities among them. For a NaN `s` the result's sign differs | One kernel for two shapes. No time |
| `-(-x) = x`, `abs(-x) = abs(x)`, `abs(abs(x)) = abs(x)`, `x * 1.0 = x`, `x / 1.0 = x`, `x - 0.0 = x`, `x + x = 2.0 * x` | None on the judge's values. A signalling NaN, which the judge does not generate, is made quiet by an operation and not by its absence | Identical | An operation fewer, where a program writes one of these |

None of the three is proposed. Whether a program of the corpus writes any of them is not known, and by the rule above that is asked first. They have not been run on x86-64.

## Laws the theory has and the layer does not

The laws above are the ones the layer needed. The literature has more, and this is the answer to which of them would be worth having, by the theory alone. Each was then put through the rule of [Limits](#limits), its check, its share of the programs' time and a timing, and none is applied: [The seven, tried](#the-seven-tried).

| Law | In the literature | Here | The bits | What it needs |
|---|---|---|---|---|
| **Two readers of one producer.** A producer read twice is computed once, in the loop that serves both readers | Fusion of a producer that has several readers, on a graph [[9]](#ref-9); the tupling of two folds into one, the banana-split law [[17]](#ref-17) | An intermediate read twice ends an expression today. With this it would be a buffer of one block that two steps read. `x.min()` and `x.max()` would be one pass | NumPy's: no operation changes | A program with two results, and a planner that covers a graph and not a tree. It is the one case deforestation refuses, so it is the largest gap by the theory |
| **A constant array is a number.** `a * np.full(n, s)` is `a * s` | A producer that is never built: `build` [[2]](#ref-2), a delayed array [[6]](#ref-6) | `np.zeros`, `np.ones` and `np.full` pending beside an array are a number to a kernel | NumPy's: the same instruction on the same value | A reading law of a new form, in both readers |
| **An index is a producer.** `np.arange(n) * dx` with no array of indices | The same: an array given as a function of its index [[6]](#ref-6)[[7]](#ref-7) | A kernel that counts | NumPy's for `arange` below 2 to the power 53. `np.linspace` has a formula of its own, which would have to be NumPy's | Kernels with an index for an operand |
| **Only what is asked for is computed.** `f(x)[i] = f(x[i])`, and the same for a slice and for a mask | Fusion with a permutation of indices in Repa and Accelerate [[6]](#ref-6)[[7]](#ref-7); a stream that skips [[4]](#ref-4) | `t = a + b; t[0]` computes all of `t` today | The values are NumPy's. The warnings are not: NumPy computes every element and reports a flag any of them raises | To be applied only where nothing is reported under the line's `np.errstate` |
| **A map into a scan.** `np.cumsum(f(x))` with no array of `f(x)` | The fold's law with an accumulation in the fold's place: a scan is a fold that keeps every partial result [[18]](#ref-18) | One pass for a running sum of an expression | NumPy's if the kernel adds from left to right, as `np.cumsum` does | A kernel for each shape that ends in a scan |
| **A fold along an axis.** `np.sum(f(x), axis=0)` | The same law as `fold-map` | The layer has it for every element, and for a last axis of two to seven | NumPy's order along an axis is another one again, and would have to be reproduced | A kernel for each order |
| **A selection made first.** `np.where(c, f(a), f(b)) = f(np.where(c, a, b))` | True of any function that is applied to one element at a time | One call of `f` in place of two | The values are NumPy's; the warnings are not, as above | The same condition |

Three laws of the theory are false in floating point and belong with the rejected ones: a sum of sums regrouped, `sum(a + b) = sum(a) + sum(b)`; a factor taken out of a sum, `s * sum(x) = sum(s * x)`; and any other of the promotion laws that let a reduction be split and regrouped [[18]](#ref-18). They are what makes fusion of reductions powerful on integers and unusable here.

## The seven, tried

Each of the seven laws above was taken through the rule of [Limits](#limits): its check, its share of the programs' time, and a timing of the layer with it where the share warranted building it. One was built and timed. None is applied. Everything here is from an Apple M1 Pro with NumPy 2.5.5, and the programs are the twenty-seven of the corpus and the ten of other codebases, at their large size.

### What each could take at most

[`programs/candidates.py`](../prototypes/lazy/programs/candidates.py) runs each program lazily, one node at a time with every call timed, and looks at the nodes of each computation for the shape each law applies to. The time NumPy spends on the passes a law would fuse or leave out is counted under the law. It is a ceiling: the whole of each such pass, as if removing it cost nothing.

`uv run --group apps --group workloads --group codebases python -m prototypes.lazy.programs.candidates --size large`, and the same with `--program codebases`:

| Law | Where it is met most, as a share of the program's computing time | In how many of the 37 programs it is over 1% |
|---|---|---|
| Two readers of one producer | `veros_eos` 24.4%, the particle filter 7.9%, `hdiff` 5.6%, `veros_tke` 4.3%, Black-Scholes 4.1%, the transformer block 3.9%, Astropy's models 3.3% | 11 |
| A constant array is a number | prysm's Zernike polynomials 4.7%, the recurrent network 1.8%, the fractal flame 1.2% | 3 |
| An index is a producer | The particle filter 0.6% | 0 |
| Only what is asked for is computed | Matplotlib's hillshade 3.2%, the perceptron 1.4% | 2 |
| A map into a scan | Nowhere | 0 |
| A fold along an axis | SALib's Sobol analysis 4.7% | 1 |
| A selection made first | Nowhere | 0 |

- **Two of the seven occur in no program.** No program takes a running total of an expression, and none selects between two results of one function.
- **Four have a ceiling under 5% of one program.** A ceiling is not a gain: a constant read as a number saves the reading of one of an operation's two arrays, not the operation.
- **One is worth building by this table,** a producer with two readers.

The corpus has gained two loops of stencils since the table was taken, `gray_scott` and `wave`. The tool run on those two alone, on the M1 Pro, finds one law in one of them: two readers of one producer, 4.9% of `gray_scott` as a ceiling, and nothing in `wave`. They are not in the counts of the table.

### Whether each would give NumPy's bits

Each equation was run in plain NumPy on arrays of 1 to 100,000 elements, a tenth of them zeros of both signs, infinities, NaN, the largest numbers and denormals, and compared bit for bit. That was a script outside the repository; what it found is now held by the records of [What is kept](#what-is-kept-and-what-would-bring-a-law-back), on the operands every law is held on.

| Law | What was compared | Result |
|---|---|---|
| A constant array is a number | `a * np.full(n, s)`, `a + np.full(n, s)` and `np.full(n, s) / a` with the same on the number `s`, at six values of `s` | The same bits, 48 of 48 |
| An index is a producer | `np.arange(n) * dx` and `np.arange(n) + a` with the index made a float one at a time; `np.linspace` with `np.arange(n) * step + start` and its last element set to the stop | The same bits. `np.linspace` is that formula, on the lengths tried |
| Only what is asked for is computed | `(a + b * a)[i]` with `a[i] + b[i] * a[i]`, for positions, a mask and a slice with a step | The same bits. The warnings differ: `(a * 10.0)[1]` warns of an overflow at another element, and `a[1] * 10.0` does not |
| A map into a scan | `np.cumsum(a * b)` with the products added one at a time from the left | The same bits |
| A fold along an axis | `x.sum(axis=0)` with the rows added in turn; `x.sum(axis=-1)` with each row's own `sum()`, and with each row added from the left | Along axis 0, the rows added in turn. Along the last axis, each row's own sum, which is pairwise: adding from the left differs for rows of 200 and more |
| A selection made first | `np.where(c, np.sqrt(a), np.sqrt(b))` with `np.sqrt(np.where(c, a, b))`, and the same for a product | The same bits. The warnings differ, as above |

So all six equations hold for the values, and two of them only where nothing is reported under the line's `np.errstate`, as the table of the section above said.

### Two readers of one producer, built and timed

It was built as a pass in Python after the expressions are read, so for both readers.

- **What it did.** An expression that reads an array made by another expression, or by one operation, of the same shape, more than once and with no other reader, took the other inside it: its term under each place it was read. The tree is then no tree, and the tiling and the program were made to take that: a tile that several tiles read was written once, into a buffer kept until the last step that reads it.
- **What it needed beside.** A count of the nodes read twice and held by nothing, taken before the expressions are read. A bound on the tree's length along its paths, since whatever walks a tree walks a shared term once for each reader. And a rule that a shared term a NumPy call reads stays an array.
- **It was right.** The whole of `tests/` passed with it on, with both readers and the corpus's programs. Applied to slices as well, one test that counts kernel calls had one more.

Fused under `hotkernels.install()`, the law off and on in turn, the quickest of 21 runs, milliseconds:

| Program | Off | On | On, only where every array lies in one run | Intermediates put inside |
|---|---|---|---|---|
| `veros_eos` | 74.2 | 80.2, 0.93x | 79.3, 0.94x | 14 |
| `veros_tke` | 86.5 | 97.7, 0.89x | 87.3, with 2 of the 9 | 9 |
| `hdiff` | 29.7 | 38.3, 0.78x | 29.8, with none | 2 |

- **On the equation of state the computing is 3% sooner and the run 7% later.** Computing takes 71.6 ms where it took 73.7 ms. The pass takes 7 ms a run, in Python, and unlike a plan it is not remembered by the shape of what it read.
- **On slices it loses.** The two stencil programs read slices of grids, which are walked a row at a time or gathered. A longer program makes each such walk longer, and the pass saved less than that cost. Limited to arrays that lie in one run, the law leaves them as they were, and then applies to one program.
- **It costs every program.** Counting the nodes read twice is a walk of the computation in Python, where the readers' own count is in C: planning the cavity flow went from 2.8 ms to 4.7 ms a run, with nothing to share.
- **The ceiling was far from the gain.** 24% of the equation of state's time is in passes that write an array read twice, and fusing the ones the pass could reach took 3% off its computing. The ceiling counts the whole of each such pass, of which only the writing of the array and the reading of it back are saved; it counts an intermediate that two expressions read, which would need a program with two results and was not tried; and the particle filter's 7.9% is one array whose second reader is a matrix product, for which it has to be an array.

It was first built as a pass in Python after the expressions were read, which ran slower because of the Python walk to find shared nodes and the repeated Python rewriting pass (7.4 ms on `veros_eos`, and +1.6 to +2.9 ms on `cavity_flow`, `gray_scott` and `wave` with nothing to share). Moving the pass into the C core's `find` (reusing its `uses`/`held` table directly so computations with no shared intermediates pay zero extra work, zero-copy preserving unchanged subtrees on merge, and computing DAG-aware signatures and deduplicated `nodes`/`errstates` in one C pass in `note_tree` so `_RECIPES` hits without walking the DAG in Python) eliminated both costs ([issue 389](https://github.com/sofeikov/hotkernels/issues/389)).

Measured fused under `hotkernels.install()`, `fuse.SHARE` off and on in turn, quickest of 21 alternating rounds (milliseconds, large size):

| Program | Architecture | Off (total / plan) | On (total / plan) | Speedup | Intermediates shared | Bytes written |
|---|---|---|---|---|---|---|
| `veros_eos` | Apple Silicon (ARM64) | 74.50 / 0.43 | 73.08 / 0.89 | 1.019x (-1.42 ms) | 14 | 675.2 MB → 554.0 MB |
| `veros_tke` | Apple Silicon (ARM64) | 89.39 / 0.55 | 89.20 / 0.65 | 1.002x (-0.19 ms) | 2 | 590.5 MB → 573.8 MB |
| `cavity_flow` | Apple Silicon (ARM64) | 56.61 / 3.15 | 56.34 / 3.13 | 1.005x (-0.28 ms) | 0 | unchanged |
| `hdiff` | Apple Silicon (ARM64) | 30.02 / 0.04 | 29.87 / 0.04 | 1.005x (-0.15 ms) | 0 | unchanged |
| `gray_scott` | Apple Silicon (ARM64) | 73.69 / 3.75 | 74.02 / 3.79 | 0.996x (+0.32 ms) | 0 | unchanged |
| `wave` | Apple Silicon (ARM64) | 66.84 / 6.56 | 66.97 / 6.60 | 0.998x (+0.12 ms) | 0 | unchanged |
| `veros_eos` | Intel Core i5-14600KF (x86-64, pinned P-core) | 112.32 / 0.37 | 97.68 / 0.76 | 1.150x (-14.63 ms) | 14 | 675.2 MB → 554.0 MB |
| `veros_tke` | Intel Core i5-14600KF (x86-64, pinned P-core) | 148.13 / 0.62 | 147.58 / 0.75 | 1.004x (-0.55 ms) | 2 | 590.5 MB → 573.8 MB |
| `cavity_flow` | Intel Core i5-14600KF (x86-64, pinned P-core) | 64.05 / 2.92 | 64.10 / 2.94 | 0.999x (+0.05 ms) | 0 | unchanged |
| `hdiff` | Intel Core i5-14600KF (x86-64, pinned P-core) | 63.25 / 0.04 | 63.34 / 0.05 | 0.999x (+0.09 ms) | 0 | unchanged |
| `gray_scott` | Intel Core i5-14600KF (x86-64, pinned P-core) | 67.01 / 4.97 | 67.05 / 4.99 | 0.999x (+0.04 ms) | 0 | unchanged |
| `wave` | Intel Core i5-14600KF (x86-64, pinned P-core) | 60.36 / 7.61 | 60.70 / 7.05 | 0.994x (+0.34 ms) | 0 | unchanged |

- **On `veros_eos` the 121 MB saved is 1.9% on Apple Silicon and 15.0% on x86-64.** Planning overhead fell from 7.0 ms to 0.46 ms (ARM64) and 0.39 ms (x86-64). On x86-64, where main-memory bandwidth is tighter than on Apple Silicon, avoiding 14 large intermediate writes and reads cuts 14.6 ms off the run.
- **On `veros_tke` the 16.7 MB saved is slightly faster on both architectures** (`-0.19 ms` ARM64, `-0.55 ms` x86-64).
- **Programs with nothing to share pay nothing.** Because `_core.find` checks `taken->uses >= 2 && !taken->held` inside its existing table loop, `cavity_flow`, `gray_scott`, `wave`, `hdiff`, `black_scholes`, and `particle_filter` see zero extra planning time.
- **DAG signatures distinguish shared terms from identical unshared subtrees.** Both `fuse._signature` and `_core.c`'s `walk_tree` record repeated `Term` identities as `(None, first_visit_index)`, staying linear in unique terms and preventing `_RECIPES` collisions between a shared DAG and two unshared subtrees of the same shape.
- **It is now enabled by default (`fuse.SHARE = True`, `fuse.SHARE_IN_ONE_RUN = True`) and promoted to `Kind.FUSION`.** An intermediate that two separate expressions read (which would require a multi-output program) remains unimplemented and is still counted by `programs/candidates.py`.

#### How large an expression may grow

An intermediate put inside its reader is under each place that reads it, and one shared under another that is shared is under four. `fuse._paths` counts the operations along every path from the top, and `MOST_SHARED_PATHS` limits the count. It was 256, because a walk of the tree was thought to go down every path. One did: `fuse._collect`, which gathers a tiling. Twenty-five levels, each read twice by the next, took it ten seconds. It now visits each term once, and the same expression is planned in under 4 ms with no limit at all.

So the limit is now 2,000, about twice the longest expression of the corpus: `veros_eos`'s, at 1,086. On the i5-14600KF, large size, the higher limit by itself:

| `veros_eos` | 256 | 2,000 |
|---|---|---|
| Intermediates put inside | 14 | 47 |
| Passes over memory | 64 | 31 |
| One thread | 99.4 ms | 75.4 ms, 1.32x |
| Four threads | 59.1 ms | 38.0 ms, 1.56x |
| Planning, once its programs are remembered | 0.9 ms | 2.0 ms |

The finished change, timed in turn with the version before it while other work ran on the machine, was 1.38 to 1.45 times as fast on one thread and 1.53 to 1.66 times on four. It is the only program of the corpus whose plan changes. The other thirty-one that run were planned at both limits, at both sizes, and fuse the same operations by the same calls. Not measured on Apple Silicon, where the same law gained less.

Two things went wrong with the higher limit alone, and each has a rule:

- **A program can outgrow what `_fused` takes,** 512 steps, 128 arrays or 64 buffers. It is then not run at all: ninety intermediates that all wait for a second reader fused 288 operations at 256, and none at 2,000. `fuse._too_large` plans such an expression once for its shape, and where it is too large the computation is read again with `FEW_SHARED_PATHS`, the old limit. That costs the second reading each time, about 2 ms on that graph of 450 operations.
- **An intermediate read very often is better left an array.** Putting it inside saves the pass that writes it, once, and at each read a kernel that would have taken an array may fit less well. Read up to 32 times it was mostly level or faster, though on 100,000 elements a few cases lost 5% to 11%. A polynomial in two variables that reads each 45 times or more took 6% to 13% longer. So past `FEW_SHARED_PATHS` only an intermediate read at most `MOST_SHARED_READS` times is put inside, 16, the most `veros_eos` has. Up to 256 paths nothing changed.

### Applied or not

One law of the seven (`two-readers`, for one-expression readers) is now applied; six remain unapplied. "Not built" below is a law that has its record and no code.

| Law | Verdict | Why |
|---|---|---|
| Two readers of one producer | Applied (`Kind.FUSION`, `fuse.SHARE = True`) | In-C sharing pass inside `_core.find` removes 121 MB of temporaries on `veros_eos` (1.02x ARM64, 1.15x x86-64) with zero planning overhead elsewhere. Multi-output programs (two separate expressions reading one producer) remain unbuilt |
| A constant array is a number | Not built | At most 4.7% of one program as a ceiling, and half of that at best: `x * np.full(n, s)` takes 2.05 times `x * s` on a million elements and 0.88 times on 4,096, where both are in the cache. It needs the layer to know that an array is still constant after every write into it |
| An index is a producer | Not built | Under 1% of any program. It needs kernels that count |
| Only what is asked for is computed | Not built | Over 1% of two programs, and usable only where nothing is reported, since NumPy's warnings are for every element |
| A map into a scan | Not built | No program writes it |
| A fold along an axis | Not built | One program, 4.7% as a ceiling. NumPy's order along the last axis is pairwise for each row, so it would need a kernel that walks NumPy's tree for every row |
| A selection made first | Not built | No program writes it, and NumPy's warnings are for both results |

The tool stays, since it is what says whether a law is worth writing, and it is what a new program would be run through first.

### What is kept, and what would bring a law back

Thirty-seven programs do not show that a law is useless. Two of the seven are met in none of them, which says nothing of a program that is not among them, and none was measured on x86-64. So what was learned is kept where it is checked, and a law is one step from being built when a program asks for it.

| Kept | Where | What holds it |
|---|---|---|
| The six unapplied equations | A record of the kind `candidate` in [`laws.py`](../prototypes/lazy/laws.py), under the name the tool gives the law | Their two sides have the same bits in NumPy on the operands every law is held on, on both architectures in CI |
| That two of them change what NumPy warns of | The `flagged` operands of `on-demand` and `select-first` | The side the program wrote raises a flag there, and the side the law would compute raises none |
| `two-readers` (one-expression readers) | Promoted to `Kind.FUSION` (`fuse.SHARE = True`, `fuse.SHARE_IN_ONE_RUN = True`) | Its record's programs, run on every test run with both C and Python readers, plus tests of `fuse.SHARE = False`, `SHARE_IN_ONE_RUN = False`, and DAG `_RECIPES` signatures |
| How to find a law's shape in a program | [`programs/candidates.py`](../prototypes/lazy/programs/candidates.py) | A test with one line for each law |

What is not kept is the code of the six that were not built. For a constant array that is a reading law in both readers. For an index, a scan and a fold along an axis it is new kernels, written and judged on each architecture.

What would bring a law back:

- **A program in which the tool gives a law 10% of the computing time.** That is where a law is built and timed, and not where it gains: the one ceiling that was followed to a timing, 24% of the equation of state, came to 3% of its computing. The figure is a choice, and it is the first thing to change if it proves wrong either way.
- **For two readers, the planner's work moving out of Python.** The 7 ms that cost it the equation of state are the pass, not the law ([issue 389](https://github.com/sofeikov/hotkernels/issues/389)).
- **A program with two results.** That is the half of two readers that was not built: an intermediate that two expressions read. It is part of every figure of the law's row in the table of ceilings.
- **x86-64.** The ceilings and the timings are the M1 Pro's. The tool run there may give other shares.

## What is not proposed

- **A loop written for each expression.** This is what stream fusion would be for arrays: fuse the whole tree into one loop, with no library of shapes. It was measured with a C loop for each whole expression in place of a program of kernels: 29.2 ms against 25.9 ms on the equation of state's 35 expressions, level on the regression, and within what a run moves by on Black-Scholes and isoneutral mixing ([lazy-fusion-design.md](lazy-fusion-design.md#the-best-a-kernel-for-it-could-do)). A loop over a dozen arrays reads them all from memory at once, where a program reads two or three at a step. And such a loop would be code the judge never saw.
- **Any law that regroups or contracts.** They are in the registry as rejected, with their counterexamples.
- **A kind that is not bit-identical.** That question was asked and answered in [lazy-inexact-design.md](lazy-inexact-design.md).

## What changed in the building

The registry, its tests, `fuse.laws_of` and the listing are built as designed above, and the layer computes what it computed before: the five tables are equal to what they were, and the tests of the repository pass on the M1 Pro and, in CI, on x86-64, the lazy ones with both readers. This document says what was built; what follows is where the building departed from the design as it was first written.

- **A sixteenth law came with another design.** `stack-fold`, a sum of a product with arrays put side by side, was found and built for [lazy-shapes-design.md](lazy-shapes-design.md#arrays-side-by-side-summed-along-the-new-axis), with its switch `fuse.STACKED`, which is on.
- **A fifteenth law was found by writing the records.** `x * x` on one array is read as the square, by a line of `_Finder._operation` and its twin in the C core. It is the record `square-product`, with no table.
- **A rejected equation is held by the layer's bits and not by its patterns.** The design had the two sides write graphs of different patterns. A multiply-add has no NumPy expression to write a graph with, and a division by a number is one operation, which is no expression. What holds for every rejected record is that the layer's run of the left side has the left side's bits where the right side's differ.
- **The multiply-add is run after all.** Its right side is computed in exact arithmetic and rounded once, which is what the instruction does.
- **The maximum on x86-64 is not a rejected record.** It is the counterexample of `commute-max`, and `commute-min` has its own. So there are twelve rejected records, and forty-four records of laws applied and equations rejected.
- **`laws.applied(node)` is `fuse.laws_of(node)`.** Naming a node's laws needs the readers' functions, and the registry imports nothing of the layer.
- **The walks are a record each,** seven of them, where the design had one record for all. Each has programs that take that walk and, where its condition can fail, one in which it does. One operation by itself is a kernel's call with no node inside it, so what the tests read is that a kernel was called at all.
- **CI's Apple Silicon job runs the laws' tests,** since two of the laws hold on ARM64 alone and `pytest tests` runs on x86-64.
- **A store that overlaps what it reads is fused, and is right.** The record of `store-map` was written with `u[1:] = u[:-1] * s + a[1:]` as a program the layer would leave to NumPy. The layer computes it with a kernel into other memory than it reads, to NumPy's bits at every length tried, so the program stands in the record as one that is fused.
- **A program of several kernels is not run on a handful of elements.** On fewer than sixteen the module leaves it to NumPy, which is a limit and no failure. The check of a reading law therefore holds that kernels computed some of its cases, and the program of `blocks` starts at 64 elements.
- **The counters of `fuse.STATS` were not renamed.**
- **`fuse.py`'s closed sets of names are enumerations too:** `Op` for the operations of a pattern, `LeafKind` for what a leaf reads, `Result` for what an expression gives and `Overwrite` for how a result gets into an array written into. Each is a string enumeration, so a member is the word it was: a pattern's text, a kernel's name and `make_kernel.py` read as before, and the C core is handed the same objects in the same places and changes in one comment. What is left as plain strings is what is not a closed set of this module's: the kinds and names of nodes, which `rules.py` and `array.py` give and the C core compares as exact strings; the names of laws, programs and kernels; and the two names the counters give `_fused.row_sums`.
- **The site reads the registry,** which the design did not have: a figure of the fusion chapter, built from the records ([What a run reports](#what-a-run-reports)). It is a second reader of the registry beside `fuse.py`, and it reads only what a record says.
- **The seven laws that were tried are records, and `two-readers` is now applied.** The registry holds six unapplied `candidate` records alongside thirty-three applied records and twelve rejected records (fifty-one in all). `two-readers` was originally parked behind `fuse.SHARE = False` in PR 390 and promoted to `Kind.FUSION` with `fuse.SHARE = True` after moving the sharing pass and DAG `note_tree` into `_core.c` ([issue 389](https://github.com/sofeikov/hotkernels/issues/389)); the `Switch` enum and `--two-readers` pytest flag were removed once the law turned on by default.
- **Arrays the layer owns.** The tests give each side copies made with the stand-in's `array`, as a program's own arrays are. A write into memory the program handed in is made at once, and no law about writes would have been tried.

No release note is needed: the prototype is not in the package.

## Open

> **Open. May the layer compute another instruction than NumPy's, where the result is provably the same?**
>
> Every law applied computes the instruction NumPy's loop executes, and [kernels/README.md](../prototypes/lazy/kernels/README.md#what-every-fused-kernel-is-held-to) says so in as many words: "a division is never a product with a reciprocal". A division by a power of two made as a product has the same bits and the same flags, by IEEE arithmetic and by the check above, and is the first candidate that would break that sentence. The argument for the bits would then be of two kinds.
>
> **Recommended: no, until mining shows a program it matters to.** The gain measured is 1.2x on one operation in the cache and 1.06x out of it, and the layer's programs are bound by memory more often than by arithmetic.

- **The three candidates for a whole tree on x86-64,** and their share of the corpus. The registry's own tests pass there, in CI. `programs/mine.py` counts shapes and not the values of numbers; it would need to say how many divisions are by a power of two.
- **What the fusion design says of a store that overlaps what it reads.** [lazy-fusion-design.md](lazy-fusion-design.md#writes) says such a result "is declined before a kernel runs, and NumPy computes it", with `u[1:] = u[:-1] + 1` as its example. On the M1 Pro that line is computed by a kernel, to NumPy's bits, with nothing declined. The module's refusal of overlapping memory stands; it seems the layer no longer asks it. That sentence was not changed here, since which of the layer's rules sends the result to other memory was not traced.

## References

Numbered in the order they are first cited. The authors, title, year and pages of each were checked against the record its DOI resolves to.

1. <a id="ref-1"></a>P. Wadler. 1990. Deforestation: transforming programs to eliminate trees. *Theoretical Computer Science* 73(2), 231–248. <https://doi.org/10.1016/0304-3975(90)90147-A>. The original: intermediate trees removed by rewriting compositions.
2. <a id="ref-2"></a>A. Gill, J. Launchbury and S. L. Peyton Jones. 1993. A short cut to deforestation. In *Functional Programming Languages and Computer Architecture (FPCA '93)*, 223–232. <https://doi.org/10.1145/165180.165214>. The `foldr`/`build` law, which GHC applies to its list functions.
3. <a id="ref-3"></a>P. Wadler. 1989. Theorems for free! In *Functional Programming Languages and Computer Architecture (FPCA '89)*, 347–359. <https://doi.org/10.1145/99370.99404>. Why a law can follow from a type alone, which is how the short-cut law is proved.
4. <a id="ref-4"></a>D. Coutts, R. Leshchinskiy and D. Stewart. 2007. Stream fusion: from lists to streams to nothing at all. In *International Conference on Functional Programming (ICFP '07)*, 315–326. <https://doi.org/10.1145/1291151.1291199>. Lists as step functions over a state, fused to one loop by a compiler's ordinary optimisations.
5. <a id="ref-5"></a>J. Svenningsson. 2002. Shortcut fusion for accumulating parameters & zip-like functions. In *International Conference on Functional Programming (ICFP '02)*, 124–132. <https://doi.org/10.1145/581478.581491>. What the short-cut law cannot fuse, and a dual law that can.
6. <a id="ref-6"></a>G. Keller, M. M. T. Chakravarty, R. Leshchinskiy, S. Peyton Jones and B. Lippmeier. 2010. Regular, shape-polymorphic, parallel arrays in Haskell. In *International Conference on Functional Programming (ICFP '10)*, 261–272. <https://doi.org/10.1145/1863543.1863582>. Repa: an array kept as a function from index to element until it is forced.
7. <a id="ref-7"></a>T. L. McDonell, M. M. T. Chakravarty, G. Keller and B. Lippmeier. 2013. Optimising purely functional GPU programs. In *International Conference on Functional Programming (ICFP '13)*, 49–60. <https://doi.org/10.1145/2500365.2500595>. Fusion in Accelerate, with sharing recovered first so that fusing does not duplicate work.
8. <a id="ref-8"></a>T. Henriksen, N. G. W. Serup, M. Elsman, F. Henglein and C. E. Oancea. 2017. Futhark: purely functional GPU-programming with nested parallelism and in-place array updates. In *Programming Language Design and Implementation (PLDI '17)*, 556–571. <https://doi.org/10.1145/3062341.3062354>. An array language whose compiler fuses, and whose types make an update in place safe.
9. <a id="ref-9"></a>T. Henriksen and C. E. Oancea. 2013. A T2 graph-reduction approach to fusion. In *Functional High-Performance Computing (FHPC '13)*, 47–58. <https://doi.org/10.1145/2502323.2502328>. Fusion on a graph of array combinators, including a producer with more than one reader.
10. <a id="ref-10"></a>M. R. B. Kristensen, S. A. F. Lund, T. Blum and J. Avery. 2016. Fusion of parallel array operations. In *Parallel Architectures and Compilation (PACT '16)*, 71–85. <https://doi.org/10.1145/2967938.2967945>. Bohrium: which operations of a NumPy program to fuse, as a problem of partitioning a graph under a cost model.
11. <a id="ref-11"></a>G. Mainland, R. Leshchinskiy and S. Peyton Jones. 2013. Exploiting vector instructions with generalized stream fusion. In *International Conference on Functional Programming (ICFP '13)*, 37–48. <https://doi.org/10.1145/2500365.2500601>. Stream fusion that reaches SIMD instructions; the nearest published work to fused kernels.
12. <a id="ref-12"></a>IEEE. 2019. *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019. <https://doi.org/10.1109/IEEESTD.2019.8766229>. What one operation must return, which is all the laws here rest on.
13. <a id="ref-13"></a>D. Goldberg. 1991. What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys* 23(1), 5–48. <https://doi.org/10.1145/103162.103163>. Why the algebra of the reals does not hold, with the examples.
14. <a id="ref-14"></a>N. J. Higham. 2002. *Accuracy and Stability of Numerical Algorithms*, 2nd edition. SIAM. <https://doi.org/10.1137/1.9780898718027>. Chapter 4 is on summation and its orders, pairwise among them.
15. <a id="ref-15"></a>D. Monniaux. 2008. The pitfalls of verifying floating-point computations. *ACM Transactions on Programming Languages and Systems* 30(3), 1–41. <https://doi.org/10.1145/1353445.1353446>. How compilers and processors change the bits of a program that looks fixed.
16. <a id="ref-16"></a>C. R. Harris, K. J. Millman, S. J. van der Walt et al. 2020. Array programming with NumPy. *Nature* 585, 357–362. <https://doi.org/10.1038/s41586-020-2649-2>. The library whose bits the layer keeps.
17. <a id="ref-17"></a>E. Meijer, M. Fokkinga and R. Paterson. 1991. Functional programming with bananas, lenses, envelopes and barbed wire. In J. Hughes (ed.), *Functional Programming Languages and Computer Architecture (FPCA '91)*, Lecture Notes in Computer Science, Springer, 124–144. <https://doi.org/10.1007/3540543961_7>. Folds and their laws in general, the fusion law and the banana-split law among them.
18. <a id="ref-18"></a>R. S. Bird. 1987. An introduction to the theory of lists. In M. Broy (ed.), *Logic of Programming and Calculi of Discrete Design*, Springer, 5–42. <https://doi.org/10.1007/978-3-642-87374-4_1>. The calculus of `map`, `reduce` and accumulations, with their promotion laws; the others descend from it.
