"""Build-time generator: the table of places where the binding declines a call.

A hook of the binding leaves a call to NumPy by returning through
`HK_DECLINE(...)` (`_binding/binding.h`), and counts it with `hk_pass(...)`.
While `hotkernels.profile()` runs, each such return notes its file and line,
and so does a count that no decline came before; the profile reports them. A line
number means nothing to a reader without the source of the release, so this
script reads the binding's sources and writes, for every `HK_DECLINE` and
`hk_pass`, the function it is in and the condition it stands under, as written:

    {"hook_function.c": {"1157": {"function": "try_interp",
                                  "condition": "points / INTERP_MAX_POINTS_PER_QUERY > queries"}}}

The condition is the `if` the return belongs to: on its own line
(`if (n < 1) HK_DECLINE(NULL);`), or the `if` whose block the return is in.
A return under no `if` of its own, such as the last line of a helper that
declines, gets an empty condition: the function's name then says where it is.

Run by `meson.build` at build time, as a source distribution carries the
binding's sources:

    python declines.py OUT_FILE SOURCE ...
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import typer

log = logging.getLogger(__name__)

# What a decline looks like in the source, and a call left to NumPy: a hook
# whose own test sends a call to NumPy before any decline is known in a
# profile by the place of its `hk_pass`.
DECLINE = "HK_DECLINE("
PASS = "hk_pass("
PLACES = (DECLINE, PASS)
# The start of a function's definition: a line at the left margin with one
# word or more, a type and its qualifiers, before the function's name.
DEFINITION = re.compile(r"^(?:[A-Za-z_]\w*[\s*]+)+([A-Za-z_]\w*)\s*\(")
# Words at the left margin that start something other than a definition.
NOT_DEFINITIONS = ("typedef", "return", "struct", "enum")
# A compiler attribute in a definition, such as `__attribute__((always_inline))`,
# which would otherwise be taken for the function's name.
ATTRIBUTE = re.compile(r"__attribute__\(\(.*?\)\)")
# The start of an `if`, with or without a preceding `} else`.
IF_START = re.compile(r"\bif\s*\(")
# Lines looked at above a decline for the `if` whose block it is in. A block
# that declines is a few lines long in the binding's files.
LOOK_BACK = 12
# A comment to the end of the line.
LINE_COMMENT = re.compile(r"//.*$")

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class Decline:
    """One place where the binding declines a call."""

    # The function the return is in.
    function: str
    # The condition of the `if` the return stands under, without the `if` and
    # its parentheses, whitespace collapsed; empty when there is none.
    condition: str


def _clean(line: str) -> str:
    """Return a line of C without its comment and the indentation.

    Args:
        line: One line of a source file.

    Returns:
        The code on it, stripped.
    """
    return LINE_COMMENT.sub("", line).strip()


def _condition_text(statement: str) -> str:
    """Take the condition out of an `if` statement's text.

    Args:
        statement: The code from `if (` onwards, on one line: the condition,
            and after it the start of the statement or block it governs.

    Returns:
        What is between the `if`'s parentheses, whitespace collapsed; empty
        when they do not close.
    """
    start = IF_START.search(statement)
    if start is None:
        return ""
    depth = 0
    for position in range(start.end() - 1, len(statement)):
        if statement[position] == "(":
            depth += 1
        elif statement[position] == ")":
            depth -= 1
            if depth == 0:
                return " ".join(statement[start.end():position].split())
    return ""


def _condition(lines: list[str], index: int) -> str:
    """Find the condition a decline stands under.

    Args:
        lines: The file's lines.
        index: The index in `lines` of the line with the decline.

    Returns:
        The condition's text, or empty when the decline is under no `if` of
        its own within LOOK_BACK lines.
    """
    here = _clean(lines[index])
    place = DECLINE if DECLINE in here else PASS
    if IF_START.search(here.split(place)[0]):
        return _condition_text(here)
    # A decline alone on its line is in a block: find the line that opens it,
    # then the `if` that block belongs to, which may span lines above it.
    for opener in range(index - 1, max(index - LOOK_BACK, -1), -1):
        code = _clean(lines[opener])
        if code.startswith("}") and not code.endswith("{"):
            return ""  # Another block ended first: the decline is under none of these.
        if not code.endswith("{"):
            continue
        for start in range(opener, max(opener - LOOK_BACK, -1), -1):
            if IF_START.search(_clean(lines[start])):
                return _condition_text(" ".join(_clean(line) for line in lines[start:opener + 1]))
            if _clean(lines[start]).endswith((";", "}")) and start != opener:
                return ""
        return ""
    return ""


def declines_in(source: Path) -> dict[str, Decline]:
    """Find every decline in one source file.

    Args:
        source: A C file of the binding.

    Returns:
        Line number, as a string, as JSON keys are -> the decline there.
    """
    lines = source.read_text().splitlines()
    found, function = {}, ""
    for index, line in enumerate(lines):
        definition = DEFINITION.match(ATTRIBUTE.sub("", line))
        if definition and not line.startswith(NOT_DEFINITIONS) and not line.rstrip().endswith(";"):
            function = definition.group(1)
        # A place inside a macro's definition reports the line the macro is
        # used on, which is not this one, and is left out.
        in_macro = line.rstrip().endswith("\\")
        if any(place in line for place in PLACES) and not in_macro and not line.lstrip().startswith(("//", "#", "*")):
            found[str(index + 1)] = Decline(function, _condition(lines, index))
    return found


@app.command()
def write(out_file: Path, sources: list[Path]) -> None:
    """Write the table of declines of the given sources to OUT_FILE.

    Args:
        out_file: Where to write the JSON table.
        sources: The binding's C files.
    """
    table = {source.name: {line: asdict(decline) for line, decline in declines_in(source).items()}
             for source in sources}
    out_file.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    log.info("%d declines in %d files", sum(len(v) for v in table.values()), len(table))


if __name__ == "__main__":
    app()
