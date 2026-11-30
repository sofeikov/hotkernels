# Fusion laws in the lazy layer

This is a design for the prototype of the lazy layer ([lazy-design.md](lazy-design.md), [lazy-fusion-design.md](lazy-fusion-design.md), [`prototypes/lazy/`](../prototypes/lazy)). The registry, its tests and the function that names a node's laws are built; rewriting a whole tree is designed here and not built. Nothing here is in the package.

The layer fuses by pattern: where the graph holds a tree of operations a kernel was written for, the kernel computes it in one pass. Every time it does so it relies on an equation, "what the program wrote has the bits of what the kernel computes". Those equations were true and checked before this design, but none had a name. They were constants and branches of [`fuse.py`](../prototypes/lazy/fuse.py), mirrored by hand in [`_core.c`](../prototypes/lazy/_core.c), each held to NumPy by a test written for it alone, and the equations the layer must not apply were recorded only as sentences in two documents.

This design gives each equation a name and one record, checks every record the same way, and has the readers of expressions take their tables from the records. It is the discipline of deforestation without its machinery.

## Summary

- **The layer already does what deforestation does, by another mechanism.** An intermediate that is read once is never written to memory: it is a register inside a kernel, or a buffer of one block between two kernels. Deforestation gets there by rewriting the program; the layer gets there by choosing a kernel. See [What deforestation is, and what of it applies](#what-deforestation-is-and-what-of-it-applies).
- **Fifteen laws are applied.** Six say how a node is read as an operation, two say when two trees are one pattern, and seven say when a result need not be written. See [The laws the layer applies](#the-laws-the-layer-applies).
- **A law is one record in a registry,** [`prototypes/lazy/laws.py`](../prototypes/lazy/laws.py): its name, its two sides as NumPy expressions, the condition it holds under, the architectures it holds on, and the limits that say when applying it pays. `uv run python -m prototypes.lazy.laws` lists them. See [The registry](#the-registry).
- **The readers' tables are made from the records.** `SCALED`, `SQUARE_EXPONENTS`, `IN_PLACE`, `COMMUTATIVE` and `WHOLE_SCALARS` of `fuse.py` keep their names and their form, so the C core is handed what it is handed now and does not change.
- **Every law is checked one way, on the architecture the tests run on.** Its two sides are run on the real NumPy and compared bit for bit on the judge's values; then the layer is held to apply it where it holds and not to apply it where it does not. See [How a law is checked](#how-a-law-is-checked).
- **The equations that are false are records too.** Each has the operands on which its two sides differ, and a test holds that they still differ. Thirteen are listed, and eleven of them were run for this document on an Apple M1 Pro: seven differ in a value and four only in the sign of a NaN. See [The laws it must not apply](#the-laws-it-must-not-apply).
- **A law that changes an instruction or a pass over memory names its limit.** A law that computes the same instruction NumPy does needs none. This is the one thing deforestation in GHC lacks and the layer has, and the registry makes it a rule. See [Limits](#limits).
- **No speed is expected from this.** What any further fusion could remove is under half a percent of the run for twenty-one of the corpus's twenty-six programs ([lazy-fusion-design.md](lazy-fusion-design.md#how-far-any-fusion-could-go)). What this gives is one place where the layer's claim to NumPy's bits is stated and checked, and a way to add a law without touching three files.
- **Rewriting a tree is designed and not built.** Three new equations had NumPy's bits on the M1 Pro. The one that could gain time, a division by a power of two made as a product, would be the first law to compute another instruction than NumPy's, and whether the layer may do that is the user's decision. See [Laws on a whole tree](#laws-on-a-whole-tree) and [Open](#open).
- **A loop generated for each expression is not proposed.** It is what stream fusion would be here, and it was measured: slower than the kernels' programs on the equation of state, level elsewhere. See [What is not proposed](#what-is-not-proposed).

## What deforestation is, and what of it applies

In a pure functional language `map f (map g xs)` builds a list that is read once and thrown away. Deforestation (Wadler, 1990) rewrites the composition so that the list is never built. Short-cut fusion (Gill, Launchbury and Peyton Jones, 1993) does it with one law, `foldr c n (build g) = g c n`: a producer written with `build` and a consumer written with `foldr` cancel. Stream fusion (Coutts, Leshchinskiy and Stewart, 2007) does it by turning each list function into a step function over a state, so that a chain of them is one loop. All three are equations applied by a compiler wherever their left side is found.

| In deforestation | In the lazy layer |
|---|---|
| A producer and its one consumer | A node read by one other node of the computation and held by nothing else |
| The rule fires, and the list is gone | A shape of the library covers both nodes, and the intermediate is a register or a block's buffer |
| The compiler refuses where the intermediate is shared | `held_among` and `count_uses`: an intermediate read twice, or that the program has a name for, is an operand |
| The laws assume no mutation and no aliasing | A write is a node defined as a copy with the write made into it; it goes into the array's own memory only when nothing reads what the array held |
| No rule says when a rewrite pays | Every fusion has a limit that was measured: a floor on the elements, operations for each array copied, a row's length |
| Bit-exact floating point is not a goal | It is the layer's one rule: every operation is the instruction NumPy's loop executes, in the program's order, each rounded by itself |

Two things do not carry over.

- **A stream is one element at a time, in order.** A kernel computes eight elements a step and a program of kernels 4,096 a block. The laws below say why that is the same result; a step function per element would give up the vector instructions that are the kernels' whole speed.
- **A rewrite makes new code; the layer chooses code written beforehand.** Each kernel is checked by the judge on 20,000 to 370,000 cases before a program meets it. A loop written at run time for an expression would be checked by nothing.

So what is taken from deforestation is its discipline: name each law, give its condition, check it once, and let the machinery that already exists apply it.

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
| `store-map` | `u[part] = e` computed straight into the part has the bits of `e` computed and then assigned | Float64 into float64. A kernel is never asked to write memory it reads, other than element for element |
| `in-place` | A kernel's result may be written over one of its operands, element for element | Every load of a step comes before its store; the module calls only lengths for which that holds |
| `walks` | An expression's elements may be visited in any order and in any grouping: a run for each row, an array repeated in a buffer, an array gathered, the elements between rows computed and thrown away | The result is laid out as NumPy lays it out, so that a later sum adds in NumPy's order |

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
    """One equation the layer computes by, or one it must not: what a program writes, and what is computed for it."""

    # The law's name, as tests, listings and the documentation give it.
    name: str
    # READING, MATCHING or FUSION for a law the layer applies; REJECTED for an equation it must not.
    kind: str
    # The law in one line, for the listing.
    statement: str
    # What has to be true of the operands, in words.
    condition: str
    # The architectures the law holds on, by this module's names for them. Empty for a rejected equation.
    holds_on: frozenset[str] = BOTH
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
    table: str | None = None
    entries: tuple[tuple[Any, Any], ...] = ()
    # The names of the constants of `fuse.py` that say when applying the law pays.
    limits: tuple[str, ...] = ()
    # Why the law needs no limit, where it has none.
    unlimited: str = ""
    # Operands on which the two sides differ: for a rejected equation, and for a law that holds on one
    # architecture, where it is what shows on the other.
    counterexample: tuple[Any, ...] | None = None
    # The programs of a fusion law.
    programs: tuple[Program, ...] = ()
```

```python
Law(name="scale-radians", kind=READING,
    statement="np.radians(x) is x * (pi / 180)",
    condition="float64",
    written=lambda x, y: np.radians(x) + y, computed=lambda x, y: x * RADIANS + y, arrays=2,
    table=SCALED, entries=((np.radians, RADIANS),), unlimited=SAME_INSTRUCTION),
```

- **The two sides are NumPy expressions,** as a kernel's oracle is one. The pattern is not written down a second time: run on lazy arrays, each side writes a graph, and its shape is its pattern, read as a kernel's is ([lazy-fusion-design.md](lazy-fusion-design.md#the-library)).
- **Each side has a second operation,** `+ y` in the record above. One operation by itself is NumPy's call, so with it alone the layer would compute nothing of a law. With a second, a kernel computes what the law reads, and the check is of the kernel's bits.
- **The readers' tables are built from the records.** `fuse.SCALED` is `laws.mapping(laws.SCALED)`, and the same for `IN_PLACE`; `SQUARE_EXPONENTS`, `COMMUTATIVE` and `WHOLE_SCALARS` are `laws.members` of their tables. Each keeps its name and its form, and each was compared with what it was before, entry for entry and in order. `_Finder` reads them as before, and `find_setup` hands the C core the same dictionaries, so `_core.c` is not touched and the tests that hold the two readers to each other stand as they are.
- **A table entry with no record cannot exist,** since the tables have no other source.
- **A record that cannot be checked is refused when the module is loaded:** a rejected equation with no counterexample, a law that holds on one architecture with nothing to show on the other, a fusion law with no program the layer fuses, a law with neither a limit nor a reason for none, a name or a table's key used twice.
- **The operations themselves stay where they are.** `ARITHMETIC`, `UNARY` and `COMPARISONS` are the vocabulary of a pattern, not laws between two ways of writing something. That `np.add` is one IEEE addition is held by the kernel of that one operation, which the judge checks against NumPy's call.
- **A law of the tables above may be several records.** `scale` is four, one for each of NumPy's names, `square` is one for the exponent 2 and one for 2.0, `operator-write` is one for each operator and `commute` one for each operation: thirteen reading records and five matching ones, each with an entry of its own that the check exercises.
- **`holds_on` replaces the test of the machine's name** that `COMMUTATIVE` was built with. The laws for `max` and `min` hold on ARM64 alone, and on x86-64 the same records are checked as laws that are not applied. On a machine that is neither architecture no law holds, as no kernel exists there.
- **A fusion law has programs in place of sides.** Both sides of `map-map` are the same NumPy expression; what differs is how it is computed. Its record holds programs the layer fuses, and one for each way the condition can fail: the intermediate read twice, the intermediate held by a name, an operand of another shape. A `Program` has its lines as a function, the shapes it is run at, and whether the layer computes it with kernels.
- **A new law of a form the readers have is one record.** Another ufunc that is one multiplication by a constant, say. A law of a new form needs both readers changed, as before.

## How a law is checked

One test module, `tests/test_lazy_laws.py`, with one parametrised case for each record, checked against the architecture it runs on. CI runs `pytest tests` on x86-64 alone, so on ARM64 the module is held when the tests are run on such a machine ([Open](#open)).

| Kind | What is held |
|---|---|
| Reading, matching | 1. **The equation is true:** `written` and `computed`, in plain NumPy, give the same bits. 2. **The layer applies it:** on lazy arrays the two write graphs of one pattern, with either reader. 3. **And computes it:** the layer's run of `written` has NumPy's bits, and kernels computed it. 4. **A reading law is named:** `fuse.laws_of` gives its name on a node of what `written` writes, and on none of `computed`'s |
| Fusion | The layer's run of each of the record's programs has NumPy's bits, on ordinary and on special values, at every length around a step of eight and a block of 4,096 or at the program's own shapes. `fuse.STATS` says nodes were fused for a program the layer fuses, and that none was for a program whose condition fails |
| Rejected | 1. **The counterexample still is one:** the two sides differ on it in plain NumPy. 2. **The layer does not apply it:** its run of `written` on the counterexample has the bits of `written`, which are not `computed`'s |
| A law on an architecture outside `holds_on` | As a rejected one, and its two sides are read as two patterns |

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
| `walks` | `OPERATIONS_A_COPY`, three operations for each array copied or filled | A copy costs a pass: 458 µs for a million elements three apart |
| | `SHORT_ROW`, 16, `SLIGHT_ROW`, 8, and `ROW_VALUES_BELOW`, 32 | The tables of [lazy-fusion-design.md](lazy-fusion-design.md#computing-a-group) |
| `store-map`, `in-place` | `MIN_ELEMENTS`, as for any expression | Whether the result goes into the array itself is a condition and not a limit: a kernel's result is dropped when it raised a flag NumPy reports, which needs the operands to be what they were |

The rule for the registry:

- **A law that computes the instruction NumPy computes, in the pass NumPy makes, needs no limit.** All six reading laws and both matching laws are of that kind. `np.radians(x)` read as a product is the same multiplication.
- **Any other law names a limit, and the limit's comment names its measurement.** A limit is the name of a constant of `fuse.py`, which a test holds to exist. A record with no limit and no reason for having none is refused when the registry is loaded. `row-fold` is the one fusion law with a reason: its bound of two to seven elements is where NumPy's order of addition changes, a condition of its truth.
- **A law is adopted with three things:** its check, its share of the corpus's time by [`programs/mine.py`](../prototypes/lazy/programs/mine.py), and the layer timed with it and without it on native hardware. A law with no share of any program is not written, however true it is.

## What a run reports

Nothing is counted on the way through the readers; a counter there would cost every program for the sake of a report.

- **The fusion laws are counted already.** `fuse.STATS` has the nodes fused, the writes made as one call, the calls declined for a layout and those dropped for a flag, and it is what the laws' tests read to say that a program was fused. The counters keep their names.
- **The reading laws are named on request.** `fuse.laws_of(node)` says which laws read a node as an operation: `("operator-write-add",)` for `x += y`, `("square",)` for `x ** 2`, nothing for `a + b`. It asks the readers' own `call_of` and `operation_of`, so it cannot disagree with them about which nodes are read. It is what the graph page would show of fusion ([issue 312](https://github.com/sofeikov/hotkernels/issues/312)), and nothing that plans or computes calls it.
- **The registry is listed by** `uv run python -m prototypes.lazy.laws`: each record's name, its kind, whether the layer applies it on this machine, and what it says.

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

## What is not proposed

- **A loop written for each expression.** This is what stream fusion would be for arrays: fuse the whole tree into one loop, with no library of shapes. It was measured with a C loop for each whole expression in place of a program of kernels: 29.2 ms against 25.9 ms on the equation of state's 35 expressions, level on the regression, and within what a run moves by on Black-Scholes and isoneutral mixing ([lazy-fusion-design.md](lazy-fusion-design.md#the-best-a-kernel-for-it-could-do)). A loop over a dozen arrays reads them all from memory at once, where a program reads two or three at a step. And such a loop would be code the judge never saw.
- **Any law that regroups or contracts.** They are in the registry as rejected, with their counterexamples.
- **A kind that is not bit-identical.** That question was asked and answered in [lazy-inexact-design.md](lazy-inexact-design.md).

## What changed in the building

The registry, its tests, `fuse.laws_of` and the listing are built as designed above, and the layer computes what it computed before: the five tables are equal to what they were, and the 1,640 tests of the repository pass on the M1 Pro, the lazy ones with both readers. This document says what was built; what follows is where the building departed from the design as it was first written.

- **A fifteenth law was found by writing the records.** `x * x` on one array is read as the square, by a line of `_Finder._operation` and its twin in the C core. It is the record `square-product`, with no table.
- **A rejected equation is held by the layer's bits and not by its patterns.** The design had the two sides write graphs of different patterns. A multiply-add has no NumPy expression to write a graph with, and a division by a number is one operation, which is no expression. What holds for every rejected record is that the layer's run of the left side has the left side's bits where the right side's differ.
- **The multiply-add is run after all.** Its right side is computed in exact arithmetic and rounded once, which is what the instruction does.
- **The maximum on x86-64 is not a rejected record.** It is the counterexample of `commute-max`, and `commute-min` has its own. So there are twelve rejected records, and thirty-seven records in all.
- **`laws.applied(node)` is `fuse.laws_of(node)`.** Naming a node's laws needs the readers' functions, and the registry imports nothing of the layer.
- **A store that overlaps what it reads is fused, and is right.** The record of `store-map` was written with `u[1:] = u[:-1] * s + a[1:]` as a program the layer would leave to NumPy. The layer computes it with a kernel into other memory than it reads, to NumPy's bits at every length tried, so the program stands in the record as one that is fused.
- **A program of several kernels is not run on a handful of elements.** On fewer than sixteen the module leaves it to NumPy, which is a limit and no failure. The check of a reading law therefore holds that kernels computed some of its cases, and the program of `blocks` starts at 64 elements.
- **The counters of `fuse.STATS` were not renamed.**
- **Arrays the layer owns.** The tests give each side copies made with the stand-in's `array`, as a program's own arrays are. A write into memory the program handed in is made at once, and no law about writes would have been tried.

No release note is needed: the prototype is not in the package.

## Open

> **Open. May the layer compute another instruction than NumPy's, where the result is provably the same?**
>
> Every law applied computes the instruction NumPy's loop executes, and [kernels/README.md](../prototypes/lazy/kernels/README.md#what-every-fused-kernel-is-held-to) says so in as many words: "a division is never a product with a reciprocal". A division by a power of two made as a product has the same bits and the same flags, by IEEE arithmetic and by the check above, and is the first candidate that would break that sentence. The argument for the bits would then be of two kinds.
>
> **Recommended: no, until mining shows a program it matters to.** The gain measured is 1.2x on one operation in the cache and 1.06x out of it, and the layer's programs are bound by memory more often than by arithmetic.

- **The registry on x86-64.** Its tests were run on the M1 Pro. CI runs `pytest tests` on x86-64, which is where the two laws that hold on ARM64 alone are checked as laws not applied, and the twelve rejected equations are run on that processor.
- **Whether CI's Apple Silicon job runs the laws' tests.** It runs the judge's self-test and the delivery check, and `pytest tests` runs on x86-64 alone. A law that holds on ARM64 alone, as `commute-max` does, is otherwise held only by whoever runs the tests on such a machine.
- **The three candidates for a whole tree on x86-64,** and their share of the corpus. `programs/mine.py` counts shapes and not the values of numbers; it would need to say how many divisions are by a power of two.
- **What the fusion design says of a store that overlaps what it reads.** [lazy-fusion-design.md](lazy-fusion-design.md#writes) says such a result "is declined before a kernel runs, and NumPy computes it", with `u[1:] = u[:-1] + 1` as its example. On the M1 Pro that line is computed by a kernel, to NumPy's bits, with nothing declined. The module's refusal of overlapping memory stands; it seems the layer no longer asks it. That sentence was not changed here, since which of the layer's rules sends the result to other memory was not traced.
