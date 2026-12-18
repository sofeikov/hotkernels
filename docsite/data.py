"""Numbers and logs the site shows, read from the repository at build time.

Nothing here is typed in by hand. Every figure on the site that comes from a
measurement is parsed out of the file that records it: the kernels' attempts
logs, the results tables in docs/benchmarks.md and docs/kernel-findings.md, and the
recorded Python timings. A file whose layout has changed fails the build
instead of producing a page with holes in it.

The laws of the lazy layer's fusion are read the same way, from the registry
itself, `prototypes/lazy/laws.py`: each record's name, statement and
condition as it is written there, and for an equation the layer must not
apply, its two sides run on the registry's own operands.
"""
from __future__ import annotations

import importlib
import inspect
import json
import logging
import platform
import re
from pathlib import Path
from typing import Callable

import numpy as np

from delivery import history as H
from prototypes.lazy import fuse
from prototypes.lazy import laws as L

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "kernels"
BENCHMARKS = ROOT / "docs" / "benchmarks.md"
FINDINGS = ROOT / "docs" / "kernel-findings.md"
PYTHON_TIMINGS = ROOT / "delivery" / "results" / "apple-m1-pro.json"
PYTHON_TIMINGS_X86_64 = ROOT / "delivery" / "results" / "intel-r-core-tm-i5-14600kf.json"
# Where the workloads' history is read from, in order: the data branch as
# fetched from GitHub, then a local branch of the same name, for a build on a
# machine that records runs and has not pushed them.
HISTORY_REFS = (H.DEFAULT_REF, H.DATA_BRANCH)
# The registry of the lazy layer's fusion laws, which `laws` reads.
LAWS_REGISTRY = ROOT / "prototypes" / "lazy" / "laws.py"

# The architectures kernels are written for, by the name of their directory
# under kernels/<name>/. Each holds that architecture's kernel.s and attempts.md.
ARM64, X86_64 = "arm64", "x86_64"
# The heading in kernel-findings.md whose table holds the x86-64 results. The
# ARM64 table is the first in the file; this one is found by its heading.
_X86_64_HEADING = "### x86-64"
# The size of the one single-size column the x86-64 table and the x86-64
# chapter quote.
X86_64_SIZE = 1048576

# "## 7. Unroll the main loop": the heading that opens one attempt in an attempts log.
_ATTEMPT_HEADING = re.compile(r"^## (\d+)\. (.+)$")
# "- **Idea:** text": one field of an attempt.
_FIELD = re.compile(r"^- \*\*([^:*]+):\*\* ?(.*)$")
# "1.21x [1.19 – 1.23]": a speedup with its 95% interval, as the judge prints it.
_RATIO = re.compile(r"(\d+(?:\.\d+)?)x \[(\d+(?:\.\d+)?) – (\d+(?:\.\d+)?)\]")
# "23.4x": a speedup on its own.
_SPEEDUP = re.compile(r"(\d+(?:\.\d+)?)x")

# A heading appended to a log while parsing, so its last attempt is closed like the others.
_END_OF_LOG = "## end"
# Fields every attempt carries, by the name the site uses for them.
_ATTEMPT_FIELDS = {"Idea": "idea", "check": "check", "compare": "compare", "Kept": "kept", "Notes": "notes"}

# What `judge compare` said about an attempt.
FASTER, SLOWER, SAME, NOT_COMPARED = "faster", "slower", "same", "none"
# Phrases that mark a compare line as "no significant difference". They are
# tested first, because "not significantly faster" contains "significantly faster".
_SAME_PHRASES = ("no significant", "not significant")
# How a compare line starts when the attempt was never timed against its
# predecessor. Any ratio on such a line is against something else, such as naive C.
_NOT_COMPARED_PREFIXES = ("n/a", "not run", "not applicable")
# The first attempt of a log has no predecessor to be compared with.
_FIRST_ATTEMPT = 1

# Header cells that identify the two results tables.
_FINDINGS_HEADER = "| Kernel | Input | vs naive C |"
_BENCHMARKS_HEADER = "| NumPy call | Elements | M1 Pro: vs NumPy |"
# Marks a difference the judge did not find statistically significant.
_NOT_SIGNIFICANT = "n.s."
# Sizes of the four single-size columns of the findings table, in order.
FINDINGS_SIZES = [16, 4096, 1048576, 16777216]

# How often a counterexample's values are repeated in the arrays its two sides are run on, as
# tests/test_lazy_laws.py repeats them: past a block of NumPy's loops and into the elements left over, so that the
# sides are compared whichever of its loops NumPy runs.
_COUNTEREXAMPLE_REPEATS = 17
# The bit of a float64 that holds its sign, and the hexadecimal digits its 64 bits are written with.
_SIGN_BIT, _FLOAT64_HEX_DIGITS = 63, 16


def _verdict(number: int, compare: str) -> str:
    """Classify what `judge compare` said about an attempt.

    Args:
        number: The attempt's number in its log.
        compare: The text of the attempt's compare field.

    Returns:
        FASTER, SLOWER, SAME, or NOT_COMPARED when the attempt was never timed
        against its predecessor.
    """
    text = compare.lower().lstrip()
    if number == _FIRST_ATTEMPT or text.startswith(_NOT_COMPARED_PREFIXES):
        return NOT_COMPARED
    if any(phrase in text for phrase in _SAME_PHRASES):
        return SAME
    if "significantly faster" in text:
        return FASTER
    if "significantly slower" in text:
        return SLOWER
    return NOT_COMPARED


def _attempt(number: int, title: str, fields: dict[str, str], inline: Callable[[str], str]) -> dict:
    """Build the record of one attempt.

    Args:
        number: The attempt's number in its log.
        title: The attempt's heading, as Markdown.
        fields: The attempt's fields by site name, each as Markdown.
        inline: Renders a line of Markdown to HTML.

    Returns:
        The attempt, with its text as HTML and its compare line broken down
        into a verdict and, where one was printed, a speedup with its interval.
    """
    compare = fields.get("compare", "")
    verdict = _verdict(number, compare)
    # A ratio is only the attempt's own when compare ran against its predecessor.
    ratio = _RATIO.search(compare) if verdict != NOT_COMPARED else None
    return {
        "n": number,
        "title": inline(title),
        "idea": inline(fields.get("idea", "")),
        "check": inline(fields.get("check", "")),
        "compare": inline(compare),
        "notes": inline(fields.get("notes", "")),
        "kept": fields.get("kept", "").lower().startswith("yes"),
        "verdict": verdict,
        "speedup": float(ratio.group(1)) if ratio else None,
        "lo": float(ratio.group(2)) if ratio else None,
        "hi": float(ratio.group(3)) if ratio else None,
    }


def _parse_attempts(text: str, inline: Callable[[str], str]) -> list[dict]:
    """Read every numbered attempt out of one attempts log.

    Args:
        text: The contents of an attempts.md.
        inline: Renders a line of Markdown to HTML.

    Returns:
        The attempts in the order they were made. Sections of the log that are
        not numbered attempts (final results, notes) are skipped.
    """
    attempts: list[dict] = []
    number, title, fields, last = None, "", {}, None
    for line in text.splitlines() + [_END_OF_LOG]:
        heading = _ATTEMPT_HEADING.match(line)
        if line.startswith("## "):
            if number is not None:
                attempts.append(_attempt(number, title, fields, inline))
            number, title, fields, last = (int(heading.group(1)), heading.group(2), {}, None) if heading else (None, "", {}, None)
            continue
        if number is None:
            continue
        field = _FIELD.match(line)
        if field:
            last = _ATTEMPT_FIELDS.get(field.group(1).strip())
            if last:
                fields[last] = field.group(2)
        elif last and line.strip() and not line.startswith("- "):
            # A field that wraps onto a second line.
            fields[last] += " " + line.strip()
    return attempts


def attempts(inline: Callable[[str], str], arch: str = ARM64) -> dict:
    """Collect the attempts log of every kernel on one architecture.

    Args:
        inline: Renders a line of Markdown to HTML.
        arch: ARM64 or X86_64: which `kernels/<name>/<arch>/attempts.md` to read.

    Returns:
        `kernels`, one entry per kernel with its attempts and whether it has
        assembly on that architecture, and the totals over all of them:
        `total`, `kept`, `reverted`, and how many attempts got each verdict
        from `judge compare`.
    """
    kernels = []
    for log_path in sorted(KERNELS.glob(f"*/{arch}/attempts.md")):
        tried = _parse_attempts(log_path.read_text(), inline)
        if not tried:
            raise ValueError(f"{log_path}: no numbered attempts found")
        kernels.append({
            # kernels/<name>/<arch>/attempts.md
            "name": log_path.parent.parent.name,
            "assembly": (log_path.parent / "kernel.s").exists(),
            "attempts": tried,
        })
    everything = [a for k in kernels for a in k["attempts"]]
    kept = sum(a["kept"] for a in everything)
    return {
        "kernels": kernels,
        "total": len(everything),
        "kept": kept,
        "reverted": len(everything) - kept,
        "verdicts": {v: sum(a["verdict"] == v for a in everything) for v in (FASTER, SLOWER, SAME, NOT_COMPARED)},
    }


def _table(path: Path, header: str) -> list[list[str]]:
    """Read the rows of one Markdown table.

    Args:
        path: The Markdown file.
        header: How the table's header line starts.

    Returns:
        The cells of every body row, stripped of surrounding spaces.
    """
    lines = path.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(header)]
    if not starts:
        raise ValueError(f"{path}: no table starting with {header!r}")
    rows = []
    # Skip the header and the |---|---| line under it.
    for line in lines[starts[0] + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def _speedup_cell(cell: str) -> dict | None:
    """Read one cell of the findings table.

    Args:
        cell: A cell such as "23.4x [23.39 – 23.41]", "1.00x n.s." or "".

    Returns:
        The speedup, its interval where the cell has one and whether it is
        significant; None for an empty cell or one without a number. `text`
        and `interval` hold the figures as the source prints them, with the
        precision the judge chose.
    """
    value = _SPEEDUP.search(cell)
    if not value:
        return None
    ratio = _RATIO.search(cell)
    return {
        "x": float(value.group(1)),
        "lo": float(ratio.group(2)) if ratio else None,
        "hi": float(ratio.group(3)) if ratio else None,
        "text": value.group(0),
        "interval": f"[{ratio.group(2)} – {ratio.group(3)}]" if ratio else None,
        "significant": _NOT_SIGNIFICANT not in cell,
    }


def findings() -> list[dict]:
    """The judge's results per kernel and input, from docs/kernel-findings.md.

    Returns:
        One entry per row of the summary table: the kernel, the input it was
        timed on, its speedup over naive C overall and at four sizes, and over
        NumPy overall and at 1,048,576 elements.
    """
    rows = []
    for cells in _table(FINDINGS, _FINDINGS_HEADER):
        kernel, kind, overall_c, *at_sizes, overall_numpy, numpy_1m = cells
        rows.append({
            "kernel": kernel.strip("`"),
            "input": kind,
            "vs_c": _speedup_cell(overall_c),
            "vs_c_at": [_speedup_cell(c) for c in at_sizes],
            "vs_numpy": _speedup_cell(overall_numpy),
            "vs_numpy_1m": _speedup_cell(numpy_1m),
            "c_kernel": "C kernel" in overall_c,
        })
    return rows


def _range_cell(cell: str) -> dict | None:
    """Read one cell of the benchmarks results table.

    Args:
        cell: A cell holding one speedup ("29.0x"), two ("8.82x, 8.86x" or
            "17.3x – 41.7x"), or words.

    Returns:
        The lowest and highest speedup in the cell, or None if it has none.
    """
    values = [float(v) for v in _SPEEDUP.findall(cell)]
    return {"lo": min(values), "hi": max(values)} if values else None


def headline() -> list[dict]:
    """The headline results per NumPy call, from docs/benchmarks.md.

    Returns:
        One entry per row of the kernel table in docs/benchmarks.md that has a
        figure for the Apple M1 Pro: the call, its element type, and its speedup
        over NumPy and over `clang -O3` at 1,048,576 elements on that machine,
        each as a range.
    """
    rows = []
    # The table also has a column for the Apple M4 Max and one for the Intel
    # Core i5-14600KF; the site's chart is of the Apple M1 Pro alone.
    for call, elements, vs_numpy, vs_c, _m4_max, _x86_64 in _table(BENCHMARKS, _BENCHMARKS_HEADER):
        if _range_cell(vs_numpy) is None:
            # A kernel that ships as its C on ARM64 and was timed on x86-64 only.
            continue
        rows.append({
            "call": call.replace("`", ""),
            "elements": elements,
            "vs_numpy": _range_cell(vs_numpy),
            "vs_c": _range_cell(vs_c),
            "vs_c_text": vs_c.replace("`", ""),
        })
    return rows


def python_timings(path: Path = PYTHON_TIMINGS) -> dict:
    """The recorded timings of Python statements, with and without hotkernels.

    Args:
        path: The delivery tool's recorded result for one machine.

    Returns:
        Its contents: `meta` describes the machine and `rows` holds one
        statement at one size each.
    """
    return json.loads(path.read_text())


def findings_x86_64() -> list[dict]:
    """The x86-64 results table of docs/kernel-findings.md.

    Returns:
        One entry per row, with the cells as written: `kernel` (without its
        backticks, and with any footnote mark kept in `mark`), `input`,
        `vs_c`, `vs_numpy` and `vs_numpy_1m`. A kernel timed on two kinds of
        input has both figures in one cell, separated by a slash.
    """
    lines = FINDINGS.read_text().splitlines()
    headings = [i for i, line in enumerate(lines) if line == _X86_64_HEADING]
    if not headings:
        raise ValueError(f"{FINDINGS}: no heading {_X86_64_HEADING!r}")
    starts = [i for i in range(headings[0], len(lines)) if lines[i].startswith(_FINDINGS_HEADER)]
    if not starts:
        raise ValueError(f"{FINDINGS}: no results table under {_X86_64_HEADING!r}")
    rows = []
    # Skip the header and the |---|---| line under it.
    for line in lines[starts[0] + 2:]:
        if not line.startswith("|"):
            break
        kernel, kind, vs_c, vs_numpy, vs_numpy_1m = (cell.strip() for cell in line.strip().strip("|").split("|"))
        name, _, mark = kernel.partition("` ")
        rows.append({"kernel": name.strip("`"), "mark": mark, "input": kind, "vs_c": vs_c,
                     "vs_numpy": vs_numpy, "vs_numpy_1m": vs_numpy_1m})
    if not rows:
        raise ValueError(f"{FINDINGS}: the x86-64 results table is empty")
    return rows


def python_at(timings: dict, n: int) -> list[dict]:
    """The statements a kernel took at one size, from a recorded timing run.

    Args:
        timings: What `python_timings` returned.
        n: The element count to keep.

    Returns:
        One entry per statement timed at `n` elements and served by a kernel:
        `statement`, `data`, and `speedup`, NumPy's time over hotkernels'.
    """
    return [{"statement": row["statement"], "data": row["data"], "speedup": row["numpy_ns"] / row["hotkernels_ns"]}
            for row in timings["rows"] if row["kernel"] and row["n"] == n]


def _run_meta(index: int, run: H.Run) -> dict:
    """Describe what any recorded run, of the workloads or of the fusion corpus, says about itself.

    Args:
        index: The run's position in time order, by which the series refer to it.
        run: The run.

    Returns:
        The run's id, machine, commit, dates, versions and load, and placed_at: where it sits on the time axis.
    """
    meta = run.meta
    return {
        "id": index, "machine": run.machine, "commit": run.commit[:H.SHORT_COMMIT],
        "commit_date": meta["commit_date"], "recorded_at": meta["recorded_at"],
        "placed_at": run.placed_at.isoformat(), "source": meta["source"],
        "numpy": meta["numpy"], "python": meta["python"], "hotkernels": meta["hotkernels"],
        "load_average": meta.get("load_average"), "load_average_end": meta.get("load_average_end"), "busy": run.busy,
    }


def _fused_of(row: dict, fusion: H.Run | None) -> dict:
    """Give a workloads row the fused figures of its workload from the fusion run made after it, if any.

    Args:
        row: A row of a workloads run, as the history file has it.
        fusion: The fusion run the workloads run is paired with, or None.

    Returns:
        fused_ns, the fused time, and fused_speedup, NumPy's time over it, both from the fusion run; None for a
        row at another size than the corpus runs a workload at, or with no fusion run that timed it.
    """
    timed = fusion.program(row["workload"]) if fusion and row["size"] == H.HEADLINE_SIZE else None
    return {"fused_ns": timed["fused_ns"] if timed else None,
            "fused_speedup": H.fusion_speedup(timed, H.FUSED) if timed else None}


def _history_run(index: int, run: H.Run, fusion: H.Run | None = None) -> dict:
    """Describe one recorded run for the history figure.

    Args:
        index: The run's position in time order, by which the series refer to it.
        run: The run.
        fusion: The fusion run made after it the same night, if any, for the fused column of its table.

    Returns:
        What the night's table shows, with the run's versions and load, and
        placed_at: where the run sits on the time axis.
    """
    return {**_run_meta(index, run), "fusion_commit": fusion.commit[:H.SHORT_COMMIT] if fusion else None,
            "rows": [{"workload": r["workload"], "size": r["size"], "identical": r["identical"],
                      "numpy_ns": r["numpy_ns"], "hotkernels_ns": r["hotkernels_ns"], "speedup": r["speedup"],
                      "calls": sum(c["calls"] for c in r["counts"]),
                      "left": sum(c["left_to_numpy"] for c in r["counts"]), **_fused_of(r, fusion)} for r in run.rows]}


def _fusion_run(index: int, run: H.Run) -> dict:
    """Describe one recorded run of the fusion corpus for the history figure.

    Args:
        index: The run's position in time order, by which the series refer to it.
        run: The run.

    Returns:
        What the night's table shows: per program its four times, whether its results were identical, and the
        speedups installed and fused; with the run's versions and load.
    """
    def speedup(row: dict, way: str) -> float | None:
        """Return NumPy's time over the time one way, or None for a program not timed."""
        return H.fusion_speedup(row, way) if row["identical"] and row[f"{way}_ns"] else None

    return {**_run_meta(index, run), "core": run.meta.get("core"), "fused_kernels": run.meta.get("fused_kernels"),
            "rows": [{"program": r["program"], "identical": r["identical"], "numpy_ns": r["numpy_ns"],
                      "installed_ns": r["installed_ns"], "fused_ns": r["fused_ns"],
                      "installed": speedup(r, H.INSTALLED), "fused": speedup(r, H.FUSED),
                      "gain": r["installed_ns"] / r["fused_ns"] if r["identical"] and r["fused_ns"] else None}
                     for r in run.rows]}


def _history_series(series: H.Series, ids: dict[str, int]) -> dict:
    """Describe one series for the history figure.

    Args:
        series: The series.
        ids: Each run's id, by the path of its file.

    Returns:
        The machine, workload or program (None for a headline), size and way
        (installed or fused), and per group of runs of one commit: its date,
        the median speedup, whether it follows a break, and (run id, speedup)
        for each run.
    """
    return {
        "machine": series.machine, "workload": series.workload, "size": series.size, "way": series.way,
        "groups": [{"commit": g.commit[:H.SHORT_COMMIT], "date": g.commit_date.isoformat(), "value": g.value,
                    "break": g.break_before, "runs": [[ids[run.path], speedup] for run, speedup in g.points]}
                   for g in series.groups],
    }


def _changes(changes: list[H.Change], inline: Callable[[str], str]) -> list[dict]:
    """Describe the merges marked on a chart.

    Args:
        changes: The merges, as `history.changes` finds them.
        inline: Renders one line of Markdown to HTML, for the release notes and the titles.

    Returns:
        Per merge: the short commit, its date, the pull request's number, the kind and the note as HTML.
    """
    return [{"commit": c.commit[:H.SHORT_COMMIT], "date": c.date.isoformat(), "pull_request": c.pull_request,
             "kind": c.kind, "note": inline(c.note)} for c in changes]


def _fusion(runs: list[H.Run], machines: list[str], inline: Callable[[str], str]) -> dict:
    """Describe the fusion corpus's runs for the second chart of the history page.

    Args:
        runs: The fusion runs, in time order.
        machines: Every machine with a run of either kind, in the order of their colours.
        inline: Renders one line of Markdown to HTML.

    Returns:
        The runs, the programs, the series (per machine a headline installed and one fused, and the same per
        program), and the merges that changed the package or the lazy layer.
    """
    ids = {run.path: index for index, run in enumerate(runs)}
    programs = {r["program"]: (r["title"], r["described"]) for run in runs for r in run.rows}
    series = [H.fusion_headline_series(runs, m, way) for m in machines for way in (H.INSTALLED, H.FUSED)]
    series += [H.program_series(runs, m, name, way) for m in machines for name in programs
               for way in (H.INSTALLED, H.FUSED)]
    return {
        "programs": [{"name": name, "title": title, "described": described}
                     for name, (title, described) in programs.items()],
        "runs": [_fusion_run(index, run) for index, run in enumerate(runs)],
        "series": [_history_series(s, ids) for s in series if s.groups],
        "changes": _changes(H.changes(runs, layer=True), inline),
    }


def history(inline: Callable[[str], str]) -> dict:
    """Read the recorded runs and the merges between them, for the history page.

    Args:
        inline: Renders one line of Markdown to HTML, for the release notes.

    Returns:
        The ref read (None if no history is available, and everything else
        empty), the machines, the workloads' runs, the workloads, the series
        (a headline per machine, installed and fused, and the same per
        workload and size), the changes, and under `fusion` the same for the
        lazy layer's fusion corpus.
    """
    ref = next((r for r in HISTORY_REFS if H.ref_exists(r)), None)
    if ref is None:
        log.warning("no workloads history: fetch it with `git fetch origin %s`", H.DATA_BRANCH)
        runs, fusion_runs = [], []
    else:
        runs, fusion_runs = H.load_runs(ref), H.load_runs(ref, kind=H.FUSION_DIR)
    ids = {run.path: index for index, run in enumerate(runs)}
    paired = H.partners(runs, fusion_runs)
    machines = H.machines(runs + fusion_runs)
    titles = {r["workload"]: (r["title"], r["ours"]) for run in runs for r in run.rows}
    sizes = [size for size in H.SIZE_ORDER if any(r["size"] == size for run in runs for r in run.rows)]
    series = [H.headline_series(runs, machine) for machine in machines]
    series += [H.fused_workload_series(runs, paired, machine) for machine in machines]
    series += [H.workload_series(runs, machine, name, size) for machine in machines for name in titles for size in sizes]
    series += [H.fused_workload_series(runs, paired, machine, name) for machine in machines for name in titles]
    return {
        "ref": ref, "busy_load": H.BUSY_LOAD, "headline_size": H.HEADLINE_SIZE,
        "machines": [{"slug": m, "cpu": next(r.meta["cpu"] for r in runs + fusion_runs if r.machine == m)}
                     for m in machines],
        "workloads": [{"name": name, "title": title, "ours": ours} for name, (title, ours) in titles.items()],
        "runs": [_history_run(index, run, paired.get(run.path)) for index, run in enumerate(runs)],
        "series": [_history_series(s, ids) for s in series if s.groups],
        "changes": _changes(H.changes(runs), inline),
        "fusion": _fusion(fusion_runs, machines, inline),
    }


def _float64(values: np.ndarray, place: int = 0) -> dict:
    """Describe one float64 so that a figure can show its value and its bits.

    JSON has no NaN, no infinity and no sign for a NaN, so the value is text
    and the bits are text beside it.

    Args:
        values: A float64 array.
        place: Which of its elements.

    Returns:
        `text`, the shortest decimal that reads back as the value, as Python
        prints it, with "-nan" for a NaN whose sign bit is set; and `bits`,
        its 64 bits as sixteen hexadecimal digits, the sign first.
    """
    bits = int(values.view(np.uint64)[place])
    value = float(values[place])
    text = ("-nan" if bits >> _SIGN_BIT else "nan") if np.isnan(value) else repr(value)
    return {"text": text, "bits": f"{bits:0{_FLOAT64_HEX_DIGITS}x}"}


def _counterexample(law: L.Law) -> dict | None:
    """Run the two sides of a record on the operands the registry gives as its counterexample.

    Args:
        law: A record of the registry.

    Returns:
        None for a record with no counterexample. Otherwise `operands`, each
        with the `name` the record's left side gives it and its `value`;
        `written` and `computed`, what NumPy on this machine gives for the
        two sides; and `differ`, whether their bits differ. A law that
        holds on one architecture has a counterexample that shows on the
        other, so its sides may agree here.

    Raises:
        ValueError: When the sides of an equation the layer must not apply
            have the same bits here: the page would show a difference that
            is not there.
    """
    if law.counterexample is None:
        return None
    names = list(inspect.signature(law.written).parameters)
    # The registry gives an array as a tuple of its values and a number as one float; each is an array here.
    given = [np.array(one if place < law.arrays else [one], dtype=np.float64)
             for place, one in enumerate(law.counterexample)]
    if any(len(one) != 1 for one in given):
        raise ValueError(f"{law.name}: a counterexample of several elements; the figure shows one")
    arrays = [np.tile(one, _COUNTEREXAMPLE_REPEATS) for one in given[:law.arrays]]
    numbers = [float(one[0]) for one in given[law.arrays:]]
    # An operand of a counterexample overflows or divides by zero on purpose; the warning is not the finding.
    with np.errstate(all="ignore"):
        written = np.asarray(law.written(*(one.copy() for one in arrays), *numbers), dtype=np.float64)
        computed = np.asarray(law.computed(*(one.copy() for one in arrays), *numbers), dtype=np.float64)
    apart = np.flatnonzero(written.view(np.uint64) != computed.view(np.uint64))
    if law.kind is L.Kind.REJECTED and not len(apart):
        raise ValueError(f"{law.name}: the two sides have the same bits on its counterexample")
    place = int(apart[0]) if len(apart) else 0
    return {
        "operands": [{"name": name, "value": _float64(one)} for name, one in zip(names, given)],
        "written": _float64(written, place),
        "computed": _float64(computed, place),
        "differ": bool(len(apart)),
    }


def laws() -> dict:
    """The laws the lazy layer's fusion computes by and the equations it must not apply, from the registry.

    Returns:
        `numpy` and `architecture`: the NumPy and the machine the build ran
        on, which computed the counterexamples. `records`: one entry for
        each record of `prototypes/lazy/laws.py`, in its order, with the
        `name`, `kind`, `statement` and `condition` written there; `holds_on`,
        the architectures it holds on; `limits`, each constant of `fuse.py`
        that says when applying it pays, by `name` and `value`; `unlimited`,
        why it needs none; and `counterexample`, as `_counterexample` gives it.
    """
    # `docsite serve` builds again in one process when the registry changes, and has to read what it now says.
    importlib.reload(L)
    here = L.architecture()
    return {
        "numpy": np.__version__,
        "architecture": here.value if here is not None else platform.machine().lower(),
        "records": [{
            "name": str(law.name),
            "kind": law.kind.value,
            "statement": law.statement,
            "condition": law.condition,
            "holds_on": sorted(architecture.value for architecture in law.holds_on),
            # A limit's name is the name of its constant in `fuse.py`.
            "limits": [{"name": limit.name, "value": getattr(fuse, limit.name)} for limit in law.limits],
            "unlimited": law.unlimited,
            "counterexample": _counterexample(law),
        } for law in L.LAWS],
    }
