# A prototype of the lazy NumPy layer

The design in [docs/lazy-design.md](../../docs/lazy-design.md), written out so it can be read and tried. It is not part of the `hotkernels` package and nothing imports it.

```python
from prototypes.lazy import get_lazy

np = get_lazy()                 # where `import numpy as np` stood
x = np.arange(6.0) * 2 + 1      # written down, not computed
print(x)                        # LazyArray(float64, shape=(6,), pending)
x.gather()                      # array([ 1.,  3.,  5.,  7.,  9., 11.])
```

Try it from the repository's root with `uv run python`.

## What it does

- Defers a narrow set of NumPy operations into a graph: element-by-element operations, the matrix product, the common reductions with `argmax` and `argmin`, running totals, `np.searchsorted`, views, indexing by arrays, `np.partition`, and `np.dstack` of arrays of two dimensions.
- Defers `x[mask]` for a mask not yet computed, and `np.flatnonzero`, `np.nonzero` and `np.argwhere`: the result has one length that is not known, `shape=(?, 4)`, and what is computed from it stays deferred where the shape of the result does not depend on that length. With the `shaperules` package installed (it is in the `dev` group), a result whose length is a formula of it is deferred too: `x[mask].ravel()`, `x[mask].reshape(-1, 1)`, a running total of every element, a column of one selection against a row of another. See [docs/lazy-shapes-design.md](../../docs/lazy-shapes-design.md).
- Makes every other NumPy call at once, on gathered operands, and returns a lazy array that has its values.
- Reads one element of an array that has its values on the spot, `x[i]` or `x[r, c]`, as a lazy array that has its value: a Python loop over such an array adds no node and no graph per element.
- Makes a write into an array (`w -= step`, `x[i] = v`, `out=x`) a node of the graph, so a loop that updates its arrays in place is one graph. A write into memory the user also holds is made at once. When a write is computed it goes into the array's own memory, as NumPy's does, unless something still reads what the array held; then into a copy.
- Answers what a library asks an array where the question reaches it: `x.view(type(x))`, as in `np.empty(shape).view(type(x))`, is `x.view()`, a deferred view of the same memory, and `np.isscalar(x)` of the stand-in says what NumPy says of the value.
- Gives values through `gather()`, and computes on the spot where something else needs them (`float(x)`, `if x > 0:`, `np.asarray(x)`), saying so in the log once per line and counting every time for `lazy_report()`. A number read from an array that has its values computes nothing and is not counted. `get_lazy(strict=True)` gives arrays that raise `NotGathered` there instead.
- Computes the graph one node at a time, each with the call the user wrote, spelled the same way, so results are NumPy's. `x ** 2` is NumPy's operator, which squares, not `np.power`. With `hotkernels.install()` in effect those calls reach the kernels as the eager program's do. As NumPy reuses a temporary's memory, a call element by element writes its result into an operand of 256 KiB or more that nothing else reads.
- With `fuse.enable()`, computes an expression the graph holds, such as `a + s * b`, a whole stencil or a polynomial of 153 operations, by kernel calls made block by block in one pass over memory, with NumPy's bits; and makes a call on a small array at once instead of writing a node for it. See [Fusion](#fusion).
- Writes a node in 1.4 to 2.5 µs in Python, and in 0.3 to 0.7 µs with its C core built. What a node needs and a loop repeats is remembered: the shape and element type of a call, the line that wrote it, the error settings in effect. Each memory gives the answer that asking again would give. The core is the quick road of the Python: it finds a remembered answer, and for the first call of a ufunc, a reduction or a view function it asks NumPy for the element type as the Python does and works the shape out by a rule it holds beside Python's. A program built once in a fresh process takes 0.17 ms for 23 operations and 0.33 ms for the 55 of a transformer block, where NumPy's first run of the same programs takes 0.08 ms and 0.27 ms.
- Patches nothing: `get_lazy()` returns an object, and the `numpy` module and other modules' imports are as they were. An `ndarray` that exists enters with `np.asarray(a)`.

## Reading it

| File | Holds |
|---|---|
| [graph.py](graph.py) | The node, and the list of nodes not computed yet |
| [rules.py](rules.py) | Which calls are deferred, and their shape and element type without computing |
| [sizes.py](sizes.py) | The shape of each deferred call, from the rules of the `shaperules` package: a length that is known as an integer, one that is not as a name, and a length that is a formula of it with a stand-in of its own |
| [evaluate.py](evaluate.py) | Computing nodes |
| [array.py](array.py) | `LazyArray`: operators, NumPy's two protocols, the refusals, `gather()` |
| [namespace.py](namespace.py) | The stand-in for the `numpy` module |
| [_core.c](_core.c), [build_core.py](build_core.py) | The layer's hot path in C: writing a node, making a small call where the program wrote it, reading the expressions for fusion; and the command that builds it. Optional |
| [explain.py](explain.py) | The text of a pending graph |
| [record.py](record.py) | The graph as an object, and the mode that records the graphs a block of code produced |
| [report.py](report.py) | What was computed without being asked, ranked: `lazy_report()` |
| [view.py](view.py), [templates/](templates) | The page: the program's code and its graphs. `graph.html.j2`, `graph.js`, `graph.css` |
| [fuse.py](fuse.py) | Fusion: reading expressions off the graph, the library of shapes, covering an expression with kernel calls, and computing a group. Optional: nothing imports it until `fuse.enable()` |
| [laws.py](laws.py) | The laws fusion computes by, one record each: what a program writes, what is computed for it, the condition, and the limits; the laws that are true and that it does not apply, each held to NumPy's bits all the same; and the equations it must not apply, each with operands that show why. `fuse.py` builds five of its tables from it |
| [_fused.c](_fused.c), [build_fused.py](build_fused.py) | The run of an expression's kernel calls, block by block, on arrays of any shape, in C, and the command that builds it with the kernels |
| [replay.py](replay.py), [_replay.c](_replay.c), [build_replay.py](build_replay.py) | Zero-friction straight-line tape replay via CPython 3.12–3.14 GIL PEP 523 frame interception ([docs/lazy-pep523-replay-design.md](../../docs/lazy-pep523-replay-design.md)): dual-execution tracer, AOT kernel fusion, scratch-buffer reuse, transactional writes to caller/global arrays through shadows with rollback, writable static strided/offset views, and a flat C tape VM over `float64`, `float32`, `complex128`, `int64` and `bool` arrays with strided views, broadcasts, 2D/3D matmuls and last-axis reductions. At the small corpus size `attention` and `make_decision` hit replay (1.33x–1.55x and 3.93x–4.98x over `lazy+fuse` on ARM64/x86-64), and the small `loops.py` programs `seidel_2d`, `syrk` and `wdist` hit replay transactionally (2.84x, 4.20x and 3.60x over `lazy+fuse` on ARM64; see [docs/lazy-loop-design.md](../../docs/lazy-loop-design.md#phase-2-transactional-writes-and-writable-views-543)). Optional (`replay.enable()`) |
| [kernels/](kernels) | The fused kernels, one directory each, checked by the judge as the kernels of `kernels/` are |
| [make_kernel.py](make_kernel.py) | Writes a kernel from the name of its shape: the spec, the C reference, and the NEON and AVX2 assembly |
| [programs/](programs) | A linear regression and a transformer block, each run both ways by the tests; a regression that gathers as it goes; `pages.py`, which writes the page of all three; and `build_time.py`, which times how long their graphs take to write. For fusion: `corpus.py`, twenty-nine programs that run with NumPy or with the stand-in (all but `monitor`, which gathers as it goes, run both ways and are timed), three of them copied into `vendor/`, two loops of stencils written here after published code (`gray_scott.py`, `wave.py`), and the rest the examples here and the applications and workloads of `delivery/`; `mine.py`, which ranks the shapes of expression in them; `candidates.py`, which counts for each law the layer does not have the time of the passes it could remove; `fusion_time.py`, which times each four ways; and `limit.py`, which measures what part of each program's time no fusion could remove, what the fused run leaves above it by kind of operation, and what the calls NumPy still makes in the fused run could at most lose. `shadow.py`, which asks the `shaperules` package what the layer works out without it, the element type of each call and the shape of an index of arrays, and counts where the two agree. `codebases.py`, ten more programs that are the NumPy code of other projects (Matplotlib, pvlib, scikit-image, scikit-learn, SALib, prysm, Astropy, python_speech_features, and two copied into `vendor/`), which the same tools run by name. `loops.py`, four programs written here after NPBench and numpy-benchmarks whose loops work on a row, a column or one element at a time (`seidel_2d`, `syrk`, `local_maxima`, `wdist`), run by name or all four as `loops`: what [docs/lazy-replay-design.md](../../docs/lazy-replay-design.md) is measured by. `loop_bench.py`, eighteen small loop microbenchmarks, each with an expected dependence class and expected loop-aware behavior (transform, replay or fallback), run by name or all as `loop_bench`: the Phase 0 contract and baseline of [docs/lazy-loop-design.md](../../docs/lazy-loop-design.md) |

## Looking at its graphs

```bash
uv run python -m prototypes.lazy.programs.pages --out lazy-graphs.html --show
uv run python -m prototypes.lazy.programs.pages --program fusion --fuse --out lazy-fusion.html --show
uv run python -m prototypes.lazy.programs.pages --program veros_eos --fuse --out veros-eos.html --show
```

Runs the three example programs in one recorded block (`--program examples`, default), the fusion debugging showcase (`--program fusion --fuse`), or any corpus/codebase/loop program by name (`--program <name> --fuse`) and opens the page of its graphs. With `fuse.enable()` active, the page shows fused kernel groups (`By fusion` and `By code`), eliminated L1 intermediates, given-up groups and their reasons, why unfused operations were left to NumPy, pending-graph previews, and counts of small-array operations that ran at once below `AT_ONCE_BELOW`. The page loads its layout library from a CDN, so it needs a network connection. In your own code:

```python
from prototypes.lazy import get_lazy, record_graphs

np = get_lazy()
with record_graphs() as recording:
    ...                       # NumPy code on lazy arrays
recording.show()              # or recording.save("graphs.html"), recording.to_json()
print(recording.report())     # what NumPy had to compute at once, and where graphs were cut, ranked
```

The page opens on your code. `record_graphs(source="lines")` or `source="none"` makes pages that carry less of it.

To see as it runs what the layer could not defer, turn its logger on: `logging.getLogger("prototypes.lazy").setLevel(logging.INFO)`. `DEBUG` adds the places where a graph was computed early.

The design of the two is in [docs/lazy-recording-design.md](../../docs/lazy-recording-design.md) and [docs/lazy-graph-page-design.md](../../docs/lazy-graph-page-design.md).

## Building the C core

```bash
uv run python -m prototypes.lazy.build_core
```

Compiles `_core.c` with clang into this directory; it needs the headers of NumPy 2.0 or later, which the installed NumPy brings. The layer takes the core when it is there and gives the same results without it, only slower: every graph is then written and read by Python, and no call is made at once. `prototypes.lazy.array.core_in_use()` says which. Build it again after changing `_core.c`.

## Timing it

```bash
uv run python -m prototypes.lazy.programs.build_time
```

Writes each example program's graph down and drops it without a gather, and prints the time for the graph and per operation, beside the time NumPy takes to compute the same program on the small arrays used. A second table times single lines, each made and dropped. `--no-core` times Python alone. Run it on a machine that is doing nothing else.

## Fusion

The design and what was measured are in [docs/lazy-fusion-design.md](../../docs/lazy-fusion-design.md). Fused with `hotkernels.install()` in effect, against the same programs on plain NumPy, the twenty-six programs of the corpus's tables run within 2% of NumPy's speed or faster on an Apple M1 Pro, up to 5.1x: a cavity flow 2.80x, a horizontal diffusion 2.34x, an ocean model's equation of state 1.68x. The two added since, the wave equation and the Gray-Scott model on arrays of 39,204 and 65,536 elements, run at 1.36x and 1.43x. The eager program under `install()` stands beside each in [The tables taken again in turn](../../docs/lazy-fusion-design.md#the-tables-taken-again-in-turn).

```bash
uv run python -m prototypes.lazy.build_fused      # assemble the fused kernels into the module that calls them
```

```python
from prototypes.lazy import fuse, get_lazy

fuse.enable()                   # False, and nothing changes, if the module is not built; installs hotkernels too
np = get_lazy()
w = np.asarray(weights) - 0.1 * np.asarray(gradient)
w.gather()                      # one kernel call, one pass, NumPy's bits
fuse.STATS                      # what was planned, which kernels ran, what was left to NumPy
fuse.disable()
```

- **What is fused** is an expression of additions, subtractions, multiplications, divisions, maxima, minima, square roots, comparisons under `np.where`, `np.radians` and `np.degrees` (each a multiplication by a constant) and a few more on float64 arrays, whose intermediates nothing else reads. Everything else is computed by NumPy's own calls, as before.
- **An expression is a program of kernel calls,** run a block of 4,096 elements at a time, so that what one kernel gives the next stays in the cache and only the result is written to memory.
- **Rows of a few elements are walked as one run,** where NumPy's loop is called for each row: `table - row` on rows of 2 to 15 elements is one kernel call, 1.8 to 9 times as fast as NumPy's; a slice with elements between its rows is walked straight through them; and one operation of arithmetic on such rows, at any pitch or with a value for each row, is a loop of the module's own, 1.1 to 5.4 times NumPy's call. A program of several steps on rows with a value for each row, `1 - weight * (1 - rgb)` on an image with one weight for each pixel, spreads each value over its row inside a block and is 1.7 to 3.1 times NumPy's passes. A product of three arrays stored into short rows of a result that steps over elements, `Ai[..., ip, kr] = a * b * mask[...]`, is such a loop too, 1.5 times NumPy's.
- **A sum or a mean along a last axis of two to seven elements is one pass,** of an array computed before it or of a product `a * b` made as it adds, with no array of products: NumPy adds a row that short from left to right from 0.0, and calls its loop for each row. `np.sum(a * b, -1)` on 8.4 million elements is 5 to 7 times NumPy's two calls. Where NumPy's result would not be in C order, and for `np.max` and `np.min`, it is NumPy's. Where one side of the product is `np.dstack((a, b))`, the dot product of two-vectors that `np.sum(np.dstack((a, b)) * g, 2)` writes, the pass reads `a` and `b` where they are and the stack is not written either: 1.8 to 2.6 times as fast as with the stack written first, on arrays of 2,048 × 2,048 on an Apple M1 Pro ([docs/lazy-shapes-design.md](../../docs/lazy-shapes-design.md#arrays-side-by-side-summed-along-the-new-axis)).
- **Arrays left out of order are walked as they lie in memory.** `a.T * (b.T - c.T)`, or an expression on `np.mgrid[...].transpose(1, 2, 0) % 1`, is run by its kernels when every array lies in the same order, and the result has the layout NumPy gives it. Arrays in two orders, a row or a column beside them, an axis of length one and a reversed array are left to NumPy.
- **`hotkernels.install()` is in effect with it.** `fuse.enable()` installs the package's single-operation kernels unless told not to (`install=False`), so a program gains from both, and `fuse.disable()` takes them out again if it was what installed them.
- **Eighty-one kernels** in [kernels/](kernels/README.md), all eighty-one NEON for ARM64: fifteen written by hand, and sixty-six that `make_kernel.py` wrote from the names of their shapes, the single operations among them. On x86-64 three are AVX2 (`np.sqrt(a)`, `s / np.sqrt(a)` and `np.where(a <= s, b, c)`) and the rest are built from their C references, which clang vectorises as well as the assembly the tool writes there; each kernel's `x86_64/attempts.md` has the figures. On another architecture each is built from its C reference.
- **A write is part of its expression, and dead operands are reused:** `u[1:-1, 1:-1] = e`, `w -= s * g`, and `particles[:, :2] += particles[:, 2:] * dt` are computed straight into the target array under default `errstate` (checking hardware FP flags per 32 KiB L1 block before committing, and replaying only an untouched suffix through NumPy if a watched flag fires); an expression whose output would otherwise be a new array reuses a dead `>= 256 KiB` operand's buffer the same way.
- **Capped `mmap` buffer pool and 512-byte result placement on Linux:** `fuse.enable()` installs a 512 MiB-capped `PyDataMem_Handler` pool in `_fused.c` by default on Linux (`fuse.POOL = sys.platform != "darwin"`, `fuse.POOL_CAP_BYTES = 512 MiB`, override with `fuse.enable(pool=..., pool_bytes=...)`), caching freed large arrays (`>= 256 KiB`) with staggered 512-byte offsets and best-fit reuse within 25% slack, aligning non-pooled Linux allocations `>= 64 KiB` (both `64–256 KiB` arrays and cap-overflow fallbacks) via `posix_memalign(512, size)` + `MADV_HUGEPAGE`, and draining on `fuse.disable()` or `fuse.clear_pool()`. `fuse.pool_stats()` inspects hit/miss/residency counters. Outside the pool (non-fused `lazy` runs or `pool=False`), `evaluate.compute` and `evaluate.compute_pending` temporarily install `_core`'s lock-free 512-byte placement handler (`evaluate.PLACE = sys.platform == "linux"`) when NumPy's default allocator is active, avoiding glibc's +16-byte mod 1 MiB stall without retaining memory or touching eager NumPy (`tests/test_lazy_placement.py`, `tests/test_lazy_pool.py`). On macOS `libmalloc` already caches large allocations with zero page faults and aligns allocations `>= 4 KiB` to at least 1,024 bytes (`>= 16 KiB` to 16 KiB pages). See [docs/lazy-memory-pool-design.md](../../docs/lazy-memory-pool-design.md) and [docs/lazy-result-placement-design.md](../../docs/lazy-result-placement-design.md).
- **Small arrays are not planned for, and not written down either.** With fusion on, a call that gives fewer than 32,768 elements on arrays that have their values is made at once (a small array still pending is computed for it), and so is a call of any size that no kernel could make (a comparison, a matrix product, `np.exp`, anything complex or float32), and a write when nothing is pending. One comparison waits: `x <= s` of a large float64 array and a number, which a kernel selects by, so that `np.where(x <= s, a, b)` is computed with what it selects between. `fuse.MIN_ELEMENTS` and `fuse.AT_ONCE_BELOW` are the two limits; `array.at_once_below(n)` is the second by itself. The corpus's two loops of stencils, with arrays of 39,204 and 65,536 elements, are what keeps them there: either limit raised above a program's arrays takes its 1.38x or 1.41x away ([the figures](../../docs/lazy-fusion-design.md#planning)). A call made at once costs 15 to 115 ns over NumPy's own, and needs the C core.
- **A small call of a ufunc is made by the loop NumPy would run for it, and reuses dead temporaries.** For the element-by-element ufuncs of `array.BY_LOOP`, on arrays of one shape and one type (float64, complex128 or float32), in C order or of one dimension with a step, and beside one number at most, the C core finds the ufunc's loop for that type and calls it on the arrays' memory; when an operator operand has refcount 1 and is proven to sit on CPython's evaluation stack, its writable C-contiguous buffer is overwritten in place instead of calling `PyArray_NewFromDescr` (reporting any floating-point flag through `PyUFunc_GiveFloatingpointErrors`). `hotkernels.install()` makes a ufunc's call and elides refcount-1 temporaries the same way for float64, float32, integers and bool in C order ([docs/ufunc-lane-design.md](../../docs/ufunc-lane-design.md)), so under it this adds complex128, columns, and `LazyArray` intermediates. `fuse.CALL_LOOPS` switches it off for measuring; `array.loop_count()` and `_core.elide_count()` count the calls and reused temporaries. The design and what it gave are in [docs/lazy-replay-design.md](../../docs/lazy-replay-design.md).
- **One element is read and written by the core, and a known number is NumPy's own scalar.** With fusion on, `a[i, j]` and `a[i, j] = v` on a float64 or bool array, for an index of one whole number for each dimension, are an address worked out and eight bytes or one read or written; arithmetic and comparisons on two numbers that are doubles are C's, unless the result is one NumPy might report on, which its scalar then makes. The number such a statement gives is handed to the program as NumPy's scalar (`np.float64`, `np.bool_`), which is what the eager program has, and not inside a lazy array: it is known, nothing waits on it, and the next operator on it is NumPy's own. A number read from a strict array stays a lazy array, as does every number while a recording is made. `fuse.QUICK_NUMBERS` and `fuse.BARE_NUMBERS` switch the two off for measuring; `array.quick_counts()` counts. This is what brought the two element-at-a-time programs of `loops.py` from half the eager program's speed to above it ([docs/lazy-replay-design.md](../../docs/lazy-replay-design.md)).
- **A row is taken, updated and left where it is by the core.** With fusion on, `a[i, 1:-1]` and any other index of whole numbers and slices into a float64 or bool array is NumPy's view made directly, without NumPy first working out what kind of index it has; `row += other` and `row *= s` are the ufunc's loop into the row's own memory, when the operand is the row itself or no part of it, with what the loop raised reported by NumPy's own function; and the assignment that ends `a[i, 1:-1] += v`, of the row to where it already is, copies nothing. A float64 that a call made at once gives (`x.sum()`) is handed over as NumPy's scalar like an element, and `np.sqrt` of one number is the processor's square root. `array.quick_counts()` counts each.
- **A library's calls on its own arrays are made at once the same way:** a ufunc that names its output (`np.maximum(x, 0, out=x)`) when nothing is pending, a plain `ndarray` updated in place by a lazy array (`a += x`), a function or a ufunc of the stand-in on plain `ndarray`s, and `np.clip` and `np.average`, which the layer has no rule for (`array.NEVER_DEFERRED`). On 20,000 elements they cost 0.1 to 0.3 µs over NumPy's own call, and `np.clip` 0.9 µs.

- **Every equation fusion relies on is a named law,** in [laws.py](laws.py): that `x ** 2` is one multiplication, that the operands of a sum may change places, that an intermediate read once (or read twice within one expression, `two-readers`, `fuse.SHARE = True`) need not be written. `fuse.laws_of(node)` names the laws a node is read by, and `uv run python -m prototypes.lazy.laws` lists them all with which hold on this machine. The equations that would not give NumPy's bits are records there too, and so are six laws that are true and not applied ([docs/lazy-laws-design.md](../../docs/lazy-laws-design.md#the-seven-tried)).

Tools, needing `--group apps --group workloads` for the programs that call a library:

```bash
uv run --group apps --group workloads python -m prototypes.lazy.programs.mine --size large          # which shapes occur, and what they cost
uv run --group apps --group workloads python -m prototypes.lazy.programs.fusion_time --size large   # each program: NumPy, and with hotkernels installed eagerly, lazily and fused
uv run --group apps --group workloads python -m prototypes.lazy.programs.fusion_time --plain        # adds a secondary table: the lazy runs with nothing installed
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --size large   # each program: NumPy, installed, lazy+fuse, and lazy+fuse+PEP 523 replay, with hits, tape ops, warm-up and exactness
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size small   # the loop microbenchmark suite four ways
uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --program loop_bench --size large   # the same at the larger sizes
uv run --group apps --group workloads python -m prototypes.lazy.programs.limit --size large         # each program: what no fusion could remove, what is left, and what of the fused run could still go
uv run python -m prototypes.lazy.make_kernel "sub(V0,mul(S0,V1))"                                   # write the kernel of a shape
uv run python -m prototypes.lazy.laws                                                               # the laws of fusion, and which hold on this machine
uv run --group apps --group workloads python -m prototypes.lazy.programs.candidates --size large    # what each law the layer does not have could take of each program, at most
uv run --group apps --group codebases python -m prototypes.lazy.programs.fusion_time --program codebases   # the ten programs of other codebases
uv run --group apps --group workloads python -m prototypes.lazy.programs.shadow                      # what the layer works out without shaperules, asked of it too
```

`--program` takes a program's name, several times if wanted, `codebases` for the ten of `codebases.py`, which need `--group codebases`, `loops` for the four of `loops.py`, and `loop_bench` for the loop microbenchmarks of `loop_bench.py`; none of these sets is among the programs run by default. What they showed is in [docs/lazy-codebases-findings.md](../../docs/lazy-codebases-findings.md).

`fusion_time --history DIR` also writes the run to `DIR/fusion-history/<machine>/`, one file per run, for the `perf-history` branch. The nightly workflow does so after the workloads, and the site's [Over time](https://sofeikov.github.io/hotkernels/report/history/) page draws the runs; `uv run delivery history --fusion` prints them. It runs at the large size only, refuses a tree with changes to tracked files, and records a program whose results differ instead of stopping. The design is in [docs/fusion-history-design.md](../../docs/fusion-history-design.md).

`fusion_time` and `limit` time their ways in turn: each round runs the program once every way, and the quickest run of each way counts. Timed one way after another, a slow stretch of the machine or a state of the process falls on all the runs of one way; the way timed first, NumPy's, was the slowest by 5% to 14% for it on some programs of large temporaries. `--one-after-another` asks either tool for that order. Neither tool keeps a result of a program while it times: on Linux one array left alive keeps the C library from giving the memory under it back to the system, and a program of large temporaries then runs a fifth to a quarter quicker ([the figures](../../docs/lazy-codebases-findings.md#issue-323-the-ways-timed-in-turn-by-default)). On Linux/glibc both tools default to `--memory both` (via `programs/memory.py`), timing default glibc (pages given back) first and then glibc keeping freed memory via in-process `mallopt` (256 MiB threshold), printing both tables; `--memory default` and `--memory kept` select one state, and non-glibc platforms such as macOS time only the system allocator ([docs/lazy-memory-pool-design.md](../../docs/lazy-memory-pool-design.md)).

The timing tools run the lazy layer with `hotkernels.install()` in effect, since that is how the package is used, and measure against the program on plain NumPy.

Run them on a machine that is doing nothing else.

## Testing it

```bash
uv run --group apps --group workloads --group dev pytest tests/test_lazy_prototype.py tests/test_lazy_graphs.py tests/test_lazy_building.py tests/test_lazy_fusion.py tests/test_lazy_laws.py tests/test_lazy_at_once.py tests/test_lazy_timing.py tests/test_lazy_sizes.py tests/test_lazy_pool.py tests/test_lazy_replay_pep523.py
```

Each test holds one rule of the design to what the real `numpy` module gives for the same lines. Those of `test_lazy_building.py` hold what the layer remembers while it writes a graph to what it would work out from nothing, and what the C core answers for a first call to what the rules answer. Those of `test_lazy_fusion.py` hold every fused result, warning and error to NumPy's, and run the programs of the corpus with fusion on; they build the fused kernels for the run and are skipped where clang is missing. Those of `test_lazy_laws.py` hold every record of `laws.py` the same way: a law's two sides to the same bits in NumPy on the judge's values, the layer to reading them as one pattern and computing them with kernels, a rejected equation's two sides to differing still, and a law that is not applied to being true in NumPy. Those of `test_lazy_at_once.py` hold writes made in place, calls made at once, the calls of a library on plain arrays, and random programs of views and writes and of such calls, to NumPy's arrays, and run the corpus as the timing tool runs it. Those of `test_lazy_replay.py` hold the quick roads for loops on small arrays to NumPy's bits, types, warnings and errors, with the package's kernels installed and without: every ufunc the core calls by its loop, on each element type and kind of operand; an element read and written by every kind of index, and arithmetic on numbers at every edge; a view by every kind of index, laid out and flagged as NumPy's, and a row updated in place by every kind of operand; and they run the four programs of `loops.py`. Those of `test_lazy_replay_pep523.py` hold PEP 523 tape replay to NumPy's bits, types, warnings and exceptions on CPython 3.12, 3.13 and 3.14 GIL builds: guards, errstate fallbacks, soundness aborts, output ownership and reference counts, coalescing with `sys.settrace`, `cProfile` and `sys.monitoring` (including resuming replay after detach), and full `perceptron`/`char_rnn` plus small `attention`/`make_decision` runs. Those of `test_lazy_loop_bench.py` hold every case of `loop_bench.py` four ways to NumPy's bits, dtypes, warnings, exceptions and mutated inputs, and check mid-loop floating-point warning/exception rollback on a compiled tape. Those of `test_lazy_loop_writes.py` hold transactional input/global writes, writable strided/offset and N-D scalar views, aliased and overlapping fallback, compiled-tape warn/raise rollback, exception-during-tracing safety, reference counts, and the eligible small `loops.py` programs to NumPy's bits and inputs. Those of `test_lazy_timing.py` hold the order and memory-state handling of the two timing tools. Those of `test_lazy_pool.py` hold the capped `mmap` buffer pool's `PyDataMem_Handler` lifecycle, reuse, zeroing, best-fit slack, cap overflow, `realloc`, late frees after `disable()`, and thread safety. Those of `test_lazy_sizes.py` hold the calls deferred by a shape's formula to NumPy's arrays and exceptions, for masks that select nothing, one row, some and all, and hold every element type `shaperules` proves for a call of the corpus, and the shape of every index of arrays, to the one the layer works out. The fusion and at-once tests run the ten programs of `codebases.py` as well, each skipped where its library is not installed (`--group codebases`). Every test runs twice, in Python alone and with the C core, which is built for the run; the second is skipped where clang is missing.
