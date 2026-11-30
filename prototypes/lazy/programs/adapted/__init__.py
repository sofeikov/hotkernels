"""Programs of the corpus adapted a little for the lazy layer, with NumPy's bits kept.

The corpus and the ten programs of other codebases are timed as they were
published. This package asks a second question: what does a user gain who
changes a few lines of such a program so the layer can fuse more of it,
without changing what it computes? Each module here is one program of
`corpus.by_name`, its code copied and changed where the change helps, and
held to these rules:

- **The same results, bit for bit,** as the original program on plain NumPy,
  and as the original under `hotkernels.install()`. `adapted_time` checks it
  before it times anything.
- **No change of algorithm.** The same operations on the same values in the
  same order of rounding; what moves is logistics: a cast that changes no
  value taken out, a temporary named once and not twice, a loop written so
  its arrays are large enough to defer, a write put where the layer can see
  it.
- **Low cost.** A change a user could make in minutes, reading the program.

A module of this package defines:

- `PROGRAM`, the name of the program it adapts, as `corpus.by_name` takes it.
- `CHANGES`, a tuple of one line per change: what was changed, and why the
  layer gains from it.
- `run(np, inputs)`, which runs the adapted program with `np` the `numpy`
  module or the lazy stand-in, on what the original's `make` returned, and
  returns what the original's `run` returns.

    uv run --group apps --group workloads --group codebases python -m prototypes.lazy.programs.adapted_time
"""
from __future__ import annotations

import dataclasses
import importlib
import pkgutil
from dataclasses import dataclass
from types import ModuleType

from prototypes.lazy.programs import corpus

# The mark put after a program's name for its adapted version, in a table.
MARK = "*"


@dataclass(frozen=True)
class Adaptation:
    """One program and its adapted version."""

    # The program as published.
    original: corpus.Program
    # The same program run by the adapted code: the original's inputs, sizes and libraries.
    adapted: corpus.Program
    # One line per change made.
    changes: tuple[str, ...]


def _modules() -> list[ModuleType]:
    """Import every module of this package, in the order of their names.

    Returns:
        The modules.
    """
    return [importlib.import_module(f"{__name__}.{info.name}")
            for info in sorted(pkgutil.iter_modules(__path__), key=lambda info: info.name)]


def adaptations(names: list[str] | None = None) -> list[Adaptation]:
    """Return the adapted programs, in the order of the corpus.

    Args:
        names: The names of the original programs wanted, or None for all of them.

    Returns:
        One `Adaptation` per module of this package whose program is wanted.

    Raises:
        KeyError: For a name no module adapts.
    """
    modules = {module.PROGRAM: module for module in _modules()}
    wanted = list(modules) if not names else names
    for name in wanted:
        if name not in modules:
            raise KeyError(f"no adapted program for {name!r}; there are {', '.join(sorted(modules))}")
    found = []
    for program in corpus.by_name(wanted):
        module = modules[program.name]
        adapted = dataclasses.replace(program, name=program.name + MARK, run=module.run,
                                      source=module.__name__.replace(".", "/") + ".py")
        found.append(Adaptation(program, adapted, tuple(module.CHANGES)))
    return found
