"""Random small NumPy functions, for comparing replay with the plain call.

A program is Python source for one function `f`. The generator writes only
programs that Python accepts, but does not avoid any that NumPy refuses: an
exception is a result like any other, and replay has to give the same one.
"""
from __future__ import annotations

import collections
import random
from typing import Any

import numpy as np

# Rows and columns of the arrays a program works on.
ROWS, COLS = 4, 5
# Element types of the array arguments, the common one first.
DTYPES = ("float64", "float64", "float64", "float32", "int64", "complex128", "int32", "bool")
# Values that make arithmetic behave unusually.
EDGES = (0.0, -0.0, 1.0, -1.0, 2.0, 0.5, -3.0)
# Python numbers that a program may contain.
CONSTANTS = ("0", "1", "2", "3", "-1", "0.5", "2.0", "-0.0", "1.5", "True", "1e-3", "np.float32(0.1)", "np.int64(2)")
# What a loop may keep for a later iteration: its index or a row, from the iteration before or from the first one.
KEPT_FORMS = ("index", "row", "first index", "first row")
# Record type that a program may return.
Pair = collections.namedtuple("Pair", "a b")


class ProgramWriter:
    """Writes one random function."""

    def __init__(self, seed: int) -> None:
        """Start a writer.

        Args:
            seed: Number of the program; the same seed gives the same program.
        """
        self.random = random.Random(seed)
        # Names of the variables that hold arrays of `ROWS` by `COLS`, rows, and numbers.
        self.names: dict[str, list[str]] = {"m": ["a", "b"], "r": ["u"], "s": ["k"]}
        self.lines: list[str] = []
        self._count = 0

    def pick(self, *options: str) -> str:
        """Choose one of several strings."""
        return self.random.choice(options)

    def matrix(self, depth: int = 0) -> str:
        """Write an expression whose value has `ROWS` rows and `COLS` columns.

        Args:
            depth: Number of expressions around this one.

        Returns:
            Python source.
        """
        old = self.pick(*self.names["m"])
        if depth > 1:
            return old
        one, two = self.matrix(depth + 1), self.matrix(depth + 1)
        return self.pick(
            old,
            f"({one} {self.operator()} {two})",
            f"({one} {self.operator()} {self.number(depth + 1)})",
            f"({self.number(depth + 1)} {self.operator()} {one})",
            f"({one} {self.operator()} {self.row(depth + 1)})",
            f"({one} ** {self.pick('2', '3', '0.5', '-1', '2.0')})",
            f"np.{self.pick('sqrt', 'exp', 'abs', 'square', 'tanh', 'negative', 'sin')}({one})",
            f"np.where({one} {self.comparison()} {self.number(depth + 1)}, {two}, {self.number(depth + 1)})",
            f"np.clip({one}, -1.0, {self.number(depth + 1)})",
            f"{self.pick('np.zeros_like', 'np.ones_like', 'np.copy')}({one})",
            f"{one}.copy()",
            f"({one}.T + 1).T",
            f"{one}.astype(np.{self.pick('float32', 'float64', 'int64', 'bool')})",
            f"({one} {self.comparison()} {two})",
            f"-{one}",
        )

    def row(self, depth: int = 0) -> str:
        """Write an expression for a row of `COLS` numbers.

        Args:
            depth: Number of expressions around this one.

        Returns:
            Python source.
        """
        old = self.pick(*self.names["r"])
        if depth > 1:
            return old
        return self.pick(
            old,
            f"{self.pick(*self.names['m'])}[{self.random.randrange(-ROWS, ROWS)}]",
            f"{self.matrix(depth + 1)}.{self.pick('sum', 'mean', 'max', 'min')}(axis=0)",
            f"({self.row(depth + 1)} {self.operator()} {self.number(depth + 1)})",
            f"np.{self.pick('sum', 'mean')}({self.matrix(depth + 1)}, axis=0)",
        )

    def number(self, depth: int = 0) -> str:
        """Write an expression for one number.

        Args:
            depth: Number of expressions around this one.

        Returns:
            Python source.
        """
        plain = self.pick(*CONSTANTS, *self.names["s"], *self.names["s"], *self.names["s"])
        if depth > 1:
            return plain
        array = self.matrix(depth + 1)
        return self.pick(
            plain,
            plain,
            f"{array}.{self.pick('sum', 'mean', 'max', 'min')}()",
            f"float({array}.sum())",
            f"{self.pick(*self.names['m'])}[{self.random.randrange(ROWS)}, {self.random.randrange(COLS)}]",
            f"({self.number(depth + 1)} {self.operator()} {self.number(depth + 1)})",
            f"len({self.pick(*self.names['m'])})",
            f"{self.pick(*self.names['m'])}[{array} > 0].{self.pick('size', 'shape[0]')}",
            f"np.argmin({self.row(depth + 1)})",
        )

    def operator(self) -> str:
        """Choose an arithmetic operator."""
        return self.pick("+", "+", "-", "-", "*", "*", "/")

    def comparison(self) -> str:
        """Choose a comparison."""
        return self.pick("<", "<=", ">", ">=", "==", "!=")

    def new_name(self, kind: str) -> str:
        """Make up a variable, or choose one to be bound again.

        Args:
            kind: `m`, `r` or `s`.

        Returns:
            Its name. It counts as set only after the caller has added it.
        """
        if self.random.random() < 0.3:
            return self.pick(*self.names[kind])
        self._count += 1
        return f"{kind}{self._count}"

    def statement(self, indent: str, depth: int) -> None:
        """Write one statement.

        Args:
            indent: White space before it.
            depth: Number of loops around it.
        """
        kind = self.random.choice("mmmmrrssssIIIMSSWGXL" if depth < 2 else "mmrsssIMSW")
        old = self.pick(*self.names["m"])
        if kind in "mrs":
            name = self.new_name(kind)
            value = {"m": self.matrix, "r": self.row, "s": self.number}[kind]()
            self.lines.append(f"{indent}{name} = {value}")
            if name not in self.names[kind]:
                self.names[kind].append(name)
        elif kind == "I":
            target = self.pick(old, old, *self.names["r"], *self.names["s"])
            value = self.number() if target not in self.names["m"] else self.pick(self.matrix(), self.number(), self.row())
            self.lines.append(f"{indent}{target} {self.pick('+=', '-=', '*=', '/=')} {value}")
        elif kind == "M":
            mask = f"{old} {self.comparison()} {self.number(1)}"
            self.lines.append(f"{indent}{old}[{mask}] {self.pick('=', '+=', '*=')} {self.number(1)}")
        elif kind == "S":
            key = self.pick("1", "-1", "1:3", ":, 0", ":, 1:3", "::2", "2, 3", "..., -1")
            self.lines.append(f"{indent}{old}[{key}] {self.pick('=', '=', '+=', '-=')} {self.number(1)}")
        elif kind == "W":
            rows = f"{old}[{self.random.randrange(ROWS)}]"
            self.lines.append(f"{indent}{rows} = {self.row()}")
        elif kind == "G":
            self.lines.append(f"{indent}g = {old}[np.arange({ROWS}), i]")
            self.lines.append(f"{indent}g {self.pick('-=', '+=')} {self.number(1)}")
            self.lines.append(f"{indent}{old}[np.arange({ROWS}), i] = g")
        elif kind == "X":
            one, two = self.pick(*self.names["m"]), self.pick(*self.names["m"])
            self.lines.append(f"{indent}{one}, {two} = {two}, {one}")
        else:
            self.loop(indent, depth)

    def loop(self, indent: str, depth: int) -> None:
        """Write a counted loop.

        Args:
            indent: White space before it.
            depth: Number of loops around it.
        """
        index = "ij"[depth]
        inside = indent + "    "
        count = self.pick("n", str(ROWS), "3", f"{self.pick(*self.names['m'])}.shape[0]")
        before = {kind: list(names) for kind, names in self.names.items()}
        keep = self.random.choice(KEPT_FORMS) if self.random.random() < 0.4 else None
        self._count += keep is not None
        kept, target = f"p{self._count}", self.pick(*self.names["m"])
        value = f"{index}{index}" if keep in ("index", "first index") else self.pick(
            f"{target}[{index}{index}]", f"{self.pick(*self.names['m'])}[{index}{index}] * 2.0")
        read = f"{self.pick(*self.names['m'])}[{kept}]" if keep in ("index", "first index") else kept
        if keep is not None:
            start = "None" if keep.startswith("first") else "0" if keep == "index" else self.pick(*self.names["r"])
            self.lines.append(f"{indent}{kept} = {start}")
        self.lines.append(f"{indent}for {index}{index} in range({count}):")
        if keep is not None:
            if keep.startswith("first"):
                self.lines += [f"{inside}if {kept} is None:", f"{inside}    {kept} = {value}"]
            self.lines.append(f"{inside}{target}[{index}{index}] {self.pick('=', '+=')} {read} {self.operator()} 1.5")
        for _ in range(self.random.randrange(1, 4)):
            matrix = self.pick(*self.names["m"])
            form = self.random.choice("arsx")
            if form == "a":
                self.lines.append(f"{inside}{matrix}[{index}{index}] {self.pick('=', '+=')} {self.row(1)}")
            elif form == "r":
                target = self.pick(*self.names["s"])
                self.lines.append(f"{inside}{target} = {target} {self.pick('+', '*')} {matrix}[{index}{index}, 1]")
            elif form == "s":
                self.lines.append(f"{inside}{matrix}[{index}{index}, 2] = {self.number(1)}")
            else:
                self.statement(inside, depth + 1)
        if keep in ("index", "row"):
            self.lines.append(f"{inside}{kept} = {value}")
        if self.random.random() < 0.6:
            # A variable that only the loop sets may be unset, which Python reports by itself.
            self.names = before

    def write(self) -> str:
        """Write the whole function.

        Returns:
            Source that defines `f(a, b, u, i, k, n)`.
        """
        for _ in range(self.random.randrange(1, 6)):
            self.statement("    ", 0)
        parts = [self.pick(*self.names[self.random.choice("mmrs")]) for _ in range(self.random.randrange(1, 4))]
        form = self.pick("({},)", "[{}]", "one", "one", "pair")
        if form == "one":
            result = parts[0]
        elif form == "pair":
            result = f"Pair({parts[0]}, {parts[-1]})"
        else:
            result = form.format(", ".join(parts))
        body = "\n".join(self.lines)
        return f"def f(a, b, u, i, k, n):\n{body}\n    return {result}\n"


def make_array(rng: np.random.Generator, shape: tuple[int, ...], dtype: str, layout: str) -> np.ndarray:
    """Make an array argument.

    Args:
        rng: Source of the numbers.
        shape: Its shape.
        dtype: Its element type.
        layout: `C`, `F`, or `S` for a view with a stride.

    Returns:
        An array with ordinary numbers and some of `EDGES`.
    """
    values = np.where(rng.random(shape) < 0.3, rng.choice(EDGES, shape), rng.standard_normal(shape) * 3)
    if dtype == "bool":
        values = values > 0
    elif dtype == "complex128":
        values = values + 1j * rng.standard_normal(shape)
    array = np.array(values, dtype=dtype, order="F" if layout == "F" else "C")
    if layout == "S":
        wide = np.zeros((*shape[:-1], shape[-1] * 2), dtype=dtype)
        wide[..., ::2] = array
        return wide[..., ::2]
    return array


def make_arguments(seed: int, call: int) -> tuple[Any, ...]:
    """Make the arguments of one call.

    Args:
        seed: Number of the program, which fixes the types and the layouts.
        call: Number of the call, which changes the values.

    Returns:
        `(a, b, u, i, k, n)`: two matrices, a row, a column number for each
        row, a number, and a count that some programs change between calls.
    """
    fixed = random.Random(seed ^ 0x5EED)
    kinds = [(fixed.choice(DTYPES), fixed.choice("CCCFS")) for _ in range(3)]
    number = fixed.choice((1.5, 2, True, np.float64(0.7), np.float32(0.3)))
    counts = fixed.choice(((3, 3, 3, 3, 3, 3), (3, 3, 4, 2, 0, 1), (4, 4, 4, 5, 3, 4)))
    rng = np.random.default_rng((seed, call))
    a = make_array(rng, (ROWS, COLS), *kinds[0])
    b = a if fixed.random() < 0.1 else make_array(rng, (ROWS, COLS), *kinds[1])
    u = make_array(rng, (COLS,), *kinds[2])
    return a, b, u, rng.integers(0, COLS, ROWS), number, counts[call % len(counts)]


def describe(value: Any) -> Any:
    """Turn a result into something that is equal only for results a caller cannot tell apart.

    Args:
        value: A result, or a part of it.

    Returns:
        Its type and bits, with the memory order of an array and whether it owns its memory.
    """
    if isinstance(value, np.ndarray):
        flags = value.flags
        return ("array", type(value), value.dtype.str, value.shape, value.tobytes(), flags.writeable,
                flags.c_contiguous, flags.f_contiguous, flags.owndata)
    if isinstance(value, np.generic):
        return ("scalar", value.dtype.str, value.tobytes())
    if isinstance(value, (tuple, list)):
        return (type(value), *(describe(item) for item in value))
    return (type(value), repr(value))
