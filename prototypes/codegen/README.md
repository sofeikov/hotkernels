# A prototype that compiles a loop for a region of the lazy graph

The design in [docs/codegen-design.md](../../docs/codegen-design.md), written out so it can be read and tried. It is not part of the `hotkernels` package and nothing imports it.

```python
import numpy as np
from hotkernels.lazy import get_lazy
from prototypes.codegen import planner

lnp = get_lazy()
x = np.linspace(1.0, 2.0, 1_000_000)
with planner.enabled(threads=4):
    a = lnp.asarray(x) * 2.0 + 1.0          # read twice below, so today's fusion writes it to memory
    np.asarray((a + x) * (a - x) / (a * a + 1.0))
print(planner.STATS)
```

It runs on x86-64 Linux with AVX2, and needs `llvmlite`, which is in the `codegen` group. Try it from the repository's root with `uv run --group codegen python`.

## What it does

- Finds **regions** of a pending graph: a result and every operation that only that result needs, on float64 and masks. Intermediates that are read many times are inside, which is what today's fusion cannot do in one pass.
- Writes one loop for a region as LLVM code, compiles it, and runs it on the package's worker pool. The loop is kept and serves arrays of any size that lie the same way.
- Does so where it makes fewer passes over memory than the kernels do, and leaves everything else to `fuse.plan`.
- Gives NumPy's bits, with one exception: where two NaNs of different bits meet, which of them comes out is not promised. The kernels do not promise it either.
- Gives NumPy's warnings and errors. A loop that raises a floating-point exception the program does not ignore is thrown away, NumPy computes the region call by call, and that line is left to the kernels from then on. As with fusion, warnings can come in another order.
- Calls NumPy's own loops for `np.log`, `np.exp`, the trigonometric functions and their like, a block of 1,024 elements at a time.

It does not take float32, integers, complex numbers, writes, reductions, views inside a region, or a region of more than one result.

## Reading it

| File | Holds |
|---|---|
| [regions.py](regions.py) | Which operations a loop can make, and finding the regions of a graph |
| [emit.py](emit.py) | Writing the loop, with LLVM's constrained floating-point operations |
| [compiler.py](compiler.py) | Compiling it, calling it on the worker pool, and finding the inner loop of a ufunc |
| [planner.py](planner.py) | Choosing regions over the groups of `fuse.plan`, laying out the arrays, the cache of loops, and `enabled()` |
| [measure.py](measure.py) | Timing programs of the lazy layer's corpus with and without generated loops |

## Checking and timing it

```bash
uv run --group codegen pytest -n auto tests/test_codegen.py
```

```bash
uv run --group codegen python -m prototypes.codegen.measure veros_eos hdiff --threads 4
```

Without `llvmlite` the tests are skipped, and that is what CI does with them.
