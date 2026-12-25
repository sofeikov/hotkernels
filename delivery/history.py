"""Workload runs kept over time, and the series read back from them.

`delivery workloads --history DIR` writes one file per run under
`DIR/history/<machine>/`, and the lazy layer's `fusion_time --history DIR`
one under `DIR/fusion-history/<machine>/`. The files live on the orphan
branch `perf-history`, are never edited, and are read back through git with
no checkout: `delivery history` prints them, and the documentation site
draws them. The designs are in docs/workloads-history-design.md and
docs/fusion-history-design.md.

This module needs only the standard library and git, so that the site can be
built on a machine where hotkernels has no kernels.
"""
from __future__ import annotations

import json
import logging
import math
import re
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from statistics import median

log = logging.getLogger(__name__)

# The repository: the tools run from a checkout of it.
ROOT = Path(__file__).resolve().parent.parent
# Directory of the workloads' history files, at the top of the data branch and
# of the directory given to --history.
HISTORY_DIR = "history"
# Directory of the fusion corpus's history files, beside it. It is not under
# HISTORY_DIR, since load_runs reads every file under the directory it is given.
FUSION_DIR = "fusion-history"
# The ways a fusion run times each program beside plain NumPy, as its rows name
# their times (`<way>_ns`): eagerly under hotkernels.install(), lazily node by
# node, and lazily with fusion. The last two are under install() as well.
INSTALLED, LAZY, FUSED = "installed", "lazy", "fused"
# A fusion run is the partner of a workloads run of the same machine and commit
# that started at most this long before it: the nightly workflow runs the two
# one after the other.
PAIR_WINDOW = timedelta(hours=3)
# The lazy layer's directories: a merge that changed a file under any of them
# is marked on the fusion corpus's chart and listed as a suspect change by
# `delivery history-check`.
LAZY_LAYER = "prototypes/lazy"
LAZY_PATHS = (LAZY_LAYER, "hotkernels/src/hotkernels/lazy", "hotkernels/src/hotkernels/_fused")
# The subject git gives the merge of a pull request on GitHub, and the kind a
# merge into the lazy layer is marked with.
_MERGE_SUBJECT = re.compile(r"^Merge pull request #(\d+)")
LAZY_KIND = "lazy"
# Default number of prior comparable commits used to build a regression baseline.
DEFAULT_BASELINE_COMMITS = 5
# Planning time multiplier above which a jump counts as a regression when it also
# reaches PLANNING_FLOOR_NS.
PLANNING_JUMP_RATIO = 2.0
# Minimum current planning time (0.5 ms) before a planning jump trips an alert.
PLANNING_FLOOR_NS = 500_000
# On a quiet machine, a speedup drop strictly larger than this fraction and
# NOISE_SPREAD_MULTIPLIER times the same-commit spread trips a collapse alert.
SEVERE_DROP_FRACTION = 0.25
NOISE_SPREAD_MULTIPLIER = 2.0
# Maximum rows shown in the informational top-movers summary table.
TOP_MOVERS_LIMIT = 10
# Finding kinds returned by check_fusion_runs.
FINDING_CORRECTNESS = "correctness"
FINDING_REPLAY = "replay"
FINDING_PLANNING = "planning"
FINDING_COLLAPSE = "collapse"
# Nanoseconds in a millisecond, for human-readable planning times.
_NS_PER_MS = 1_000_000
# Where the history is read from: the data branch as fetched from GitHub. A
# reader runs `git fetch origin perf-history` first.
DATA_BRANCH = "perf-history"
DEFAULT_REF = f"origin/{DATA_BRANCH}"
# Load average above which a run is marked as taken on a busy machine.
BUSY_LOAD = 1.0
# The sizes, smallest first, as delivery/workloads/ names them. Repeated
# here so that reading the history imports no workload.
SIZE_ORDER = ("S", "M", "L")
# The size the headline is the geometric mean over.
HEADLINE_SIZE = "M"
# What started a run: the nightly workflow, a person, or a one-off run of a past commit.
NIGHTLY, MANUAL, BACKFILL = "nightly", "manual", "backfill"
SOURCES = (NIGHTLY, MANUAL, BACKFILL)
# A run's file name: the UTC minute it started, then the short commit.
# Colons are left out, as some file systems do not allow them.
_STAMP_FORMAT = "%Y-%m-%dT%H%MZ"
# Characters of the commit hash in a file name.
SHORT_COMMIT = 7
# Where the release notes of the pull requests since the last release are kept,
# and the name of one: <pull request number>.<type>.md (AGENTS.md, "Release notes").
UPCOMING_NOTES = "release-notes/upcoming"
_NOTE_NAME = re.compile(r"(\d+)\.([a-z]+)\.md$")
# Separates the fields of a `git log` line asked for below; a tab never occurs in a hash or a date.
_FIELD_SEP = "\t"


class HistoryError(Exception):
    """The history cannot be written or read: a dirty tree, or a missing ref."""


def _git(*args: str, cwd: Path = ROOT, stdin: str | None = None) -> str:
    """Run git and return its standard output.

    Args:
        *args: The git command and its arguments.
        cwd: The repository to run it in.
        stdin: Text fed to the command, if any.

    Returns:
        The output, with the trailing newline left in.

    Raises:
        subprocess.CalledProcessError: If git fails.
    """
    return subprocess.run(["git", *args], cwd=cwd, input=stdin, capture_output=True, text=True, check=True).stdout


def is_dirty(cwd: Path = ROOT) -> bool:
    """Return whether tracked files differ from the commit checked out. Untracked files do not count."""
    return bool(_git("status", "--porcelain", "--untracked-files=no", cwd=cwd).strip())


def head_commit(cwd: Path = ROOT) -> tuple[str, str]:
    """Return the full hash of the commit checked out and its committer date, in ISO 8601."""
    commit, date = _git("log", "-1", f"--format=%H{_FIELD_SEP}%cI", cwd=cwd).strip().split(_FIELD_SEP)
    return commit, date


def now_utc() -> datetime:
    """Return the current time in UTC, to the second."""
    return datetime.now(UTC).replace(microsecond=0)


def run_meta(meta: dict, sizes: list[str], source: str, started: datetime, hotkernels_version: str) -> dict:
    """Add what a history file records beyond the report of `--record`.

    Args:
        meta: The run's description from `workload_timing.describe_run()`.
        sizes: The size names the run covered.
        source: One of SOURCES.
        started: When the run started, in UTC.
        hotkernels_version: The version of the package that was timed.

    Returns:
        A new dictionary: `meta` with commit, commit_date, recorded_at, dirty,
        sizes, hotkernels and source added. load_average_end is added once the
        run has finished.
    """
    commit, commit_date = head_commit()
    return {**meta, "commit": commit, "commit_date": commit_date, "recorded_at": started.isoformat(),
            "dirty": is_dirty(), "sizes": list(sizes), "hotkernels": hotkernels_version, "source": source}


def slug(text: str) -> str:
    """Turn a processor name into a file name: lower case, words joined by hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def run_path(directory: Path, machine: str, started: datetime, commit: str, kind: str = HISTORY_DIR) -> Path:
    """Return where a run's file goes.

    Args:
        directory: The directory given to --history.
        machine: The machine's slug, as --record names its files.
        started: When the run started, in UTC.
        commit: The full hash of the commit timed.
        kind: HISTORY_DIR for a workloads run, FUSION_DIR for a run of the fusion corpus.

    Returns:
        DIR/<kind>/<machine>/<UTC date and time>-<short commit>.json.
    """
    return directory / kind / machine / f"{started.strftime(_STAMP_FORMAT)}-{commit[:SHORT_COMMIT]}.json"


@dataclass(frozen=True)
class Run:
    """One recorded run of the workloads, as read from the data branch."""

    # Path of the file on the data branch: history/<machine>/<name>.json.
    path: str
    # The machine's slug: the directory the file is in.
    machine: str
    # The run's description: the fields of `--record` and those run_meta adds.
    meta: dict
    # One row per workload and size, as `workload_timing.as_rows` writes them;
    # in a fusion run, one row per program, as `fusion_time` writes them.
    rows: tuple[dict, ...]

    @property
    def commit(self) -> str:
        """Return the full hash of the commit timed."""
        return self.meta["commit"]

    @property
    def commit_date(self) -> datetime:
        """Return the date of the commit timed."""
        return datetime.fromisoformat(self.meta["commit_date"])

    @property
    def recorded_at(self) -> datetime:
        """Return when the run started."""
        return datetime.fromisoformat(self.meta["recorded_at"])

    @property
    def placed_at(self) -> datetime:
        """Return where the run sits on the time axis.

        A run sits at the time it started. A backfill run times a past commit,
        so it sits at that commit's date, among the runs it would have had.
        """
        return self.commit_date if self.meta["source"] == BACKFILL else self.recorded_at

    @property
    def busy(self) -> bool:
        """Return whether the machine was in use at the start or at the end of the run."""
        loads = (self.meta.get("load_average"), self.meta.get("load_average_end"))
        return any(load is not None and load > BUSY_LOAD for load in loads)

    def row(self, workload: str, size: str) -> dict | None:
        """Return the row of one workload at one size, or None if the run did not time it.

        Args:
            workload: The workload's name.
            size: The size's name.

        Returns:
            The row, only if its results were identical both ways and it was timed.
        """
        for row in self.rows:
            if row["workload"] == workload and row["size"] == size and row["identical"] and row["hotkernels_ns"]:
                return row
        return None

    def program(self, name: str) -> dict | None:
        """Return the row of one program of a fusion run, or None if the run did not time it.

        Args:
            name: The program's name, as the corpus names it. A workload's is the workload's.

        Returns:
            The row, only if the lazy and fused results were the eager program's and it was timed.
        """
        for row in self.rows:
            if row["program"] == name and row["identical"] and row["fused_ns"]:
                return row
        return None

    def versions(self, libraries: tuple[str, ...]) -> tuple:
        """Return what has to stay the same for this run to be compared with another.

        Args:
            libraries: Distribution names of the libraries that matter beyond NumPy.

        Returns:
            Python's version, NumPy's, and those of the given libraries.
        """
        installed = self.meta.get("libraries", {})
        return (self.meta["python"], self.meta["numpy"], *(installed.get(name) for name in sorted(libraries)))


def ref_exists(ref: str = DEFAULT_REF, cwd: Path = ROOT) -> bool:
    """Return whether the ref the history is read from exists in the repository."""
    try:
        _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", cwd=cwd)
    except subprocess.CalledProcessError:
        return False
    return True


def _read_blobs(ref: str, paths: list[str], cwd: Path) -> list[str]:
    """Read several files of a ref through one `git cat-file --batch`.

    Args:
        ref: The branch or commit.
        paths: Paths of files in it.
        cwd: The repository.

    Returns:
        The text of each file, in the order of `paths`.
    """
    # The batch output is, per file, a header "<hash> blob <size>", the
    # content, and a newline. Sizes are in bytes, so the output is read as bytes.
    out = subprocess.run(["git", "cat-file", "--batch"], cwd=cwd, check=True, capture_output=True,
                         input="".join(f"{ref}:{p}\n" for p in paths).encode()).stdout
    texts, at = [], 0
    for path in paths:
        end = out.index(b"\n", at)
        header = out[at:end].decode().split()
        if len(header) != 3 or header[1] != "blob":
            raise HistoryError(f"{ref}:{path}: git cat-file said {' '.join(header)}")
        size = int(header[2])
        texts.append(out[end + 1:end + 1 + size].decode())
        at = end + 1 + size + 1
    return texts


def load_runs(ref: str = DEFAULT_REF, cwd: Path = ROOT, kind: str = HISTORY_DIR) -> list[Run]:
    """Read every run of one kind on the data branch.

    Args:
        ref: The branch to read, usually DEFAULT_REF.
        cwd: The repository.
        kind: HISTORY_DIR for the workloads' runs, FUSION_DIR for the fusion corpus's.

    Returns:
        The runs, ordered by where they sit on the time axis (Run.placed_at)
        and, at the same place, by when they ran.

    Raises:
        HistoryError: If the ref does not exist.
    """
    if not ref_exists(ref, cwd):
        raise HistoryError(f"{ref} not found. Fetch it first: git fetch origin {DATA_BRANCH}")
    paths = [p for p in _git("ls-tree", "-r", "--name-only", ref, "--", kind, cwd=cwd).splitlines()
             if p.endswith(".json")]
    runs = []
    for path, text in zip(paths, _read_blobs(ref, paths, cwd)):
        data = json.loads(text)
        runs.append(Run(path, Path(path).parent.name, data["meta"], tuple(data["rows"])))
    return sorted(runs, key=lambda r: (r.placed_at, r.recorded_at))


@dataclass(frozen=True)
class Group:
    """Consecutive runs of one series that timed the same commit under the same versions.

    Their spread is how far the figure moves by chance; the chart draws it as a band.
    """

    # The commit timed.
    commit: str
    # The date of the commit timed.
    commit_date: datetime
    # (run, speedup) for each run in the group, in the order they ran.
    points: tuple[tuple[Run, float], ...]
    # Whether the versions differ from the group before, so the two must not be joined.
    break_before: bool

    @property
    def value(self) -> float:
        """Return the median speedup of the group's runs."""
        return median(speedup for _, speedup in self.points)


@dataclass(frozen=True)
class Series:
    """The runs of one workload at one size on one machine, or the headline when workload is None."""

    # The machine's slug.
    machine: str
    # The workload's name, or None for the headline.
    workload: str | None
    # The size's name.
    size: str
    # The groups, in time order.
    groups: tuple[Group, ...] = field(default=())
    # The way the speedup is NumPy's time over: INSTALLED or FUSED.
    way: str = INSTALLED


def _group(machine: str, workload: str | None, size: str, values: list[tuple[Run, float, tuple]],
           way: str = INSTALLED) -> Series:
    """Split one series' runs into groups of one commit under one set of versions.

    Args:
        machine: The machine's slug.
        workload: The workload's or program's name, or None for a headline.
        size: The size's name.
        values: (run, speedup, what must not change) per run, in time order.
        way: The way the speedup is NumPy's time over: INSTALLED or FUSED.

    Returns:
        The series. Consecutive runs fall into the same group while the commit
        and the versions stay the same.
    """
    groups: list[Group] = []
    previous = None
    for run, speedup, key in values:
        last = groups[-1] if groups else None
        if last and last.commit == run.commit and previous == key:
            groups[-1] = Group(last.commit, last.commit_date, (*last.points, (run, speedup)), last.break_before)
        else:
            groups.append(Group(run.commit, run.commit_date, ((run, speedup),), previous is not None and previous != key))
        previous = key
    return Series(machine, workload, size, tuple(groups), way)


def workload_series(runs: list[Run], machine: str, workload: str, size: str) -> Series:
    """Build the series of one workload at one size on one machine.

    Args:
        runs: Every run, in time order (as load_runs returns them).
        machine: The machine's slug.
        workload: The workload's name.
        size: The size's name.

    Returns:
        The series; empty if no run timed it. A change of Python, NumPy or a
        library the workload needs is a break.
    """
    values = []
    for run in runs:
        row = run.row(workload, size) if run.machine == machine else None
        if row:
            values.append((run, row["speedup"], run.versions(tuple(row.get("requires", ())))))
    return _group(machine, workload, size, values)


def headline_series(runs: list[Run], machine: str, size: str = HEADLINE_SIZE) -> Series:
    """Build the headline of one machine: the geometric mean of the workloads' speedups per run.

    Args:
        runs: Every run, in time order (as load_runs returns them).
        machine: The machine's slug.
        size: The size the mean is over.

    Returns:
        The series. A change of the set of workloads, or of a version any of
        them depends on, is a break.
    """
    values = []
    for run in runs:
        if run.machine != machine:
            continue
        rows = [run.row(r["workload"], size) for r in run.rows if r["size"] == size]
        rows = [r for r in rows if r]
        if not rows:
            continue
        mean = _geomean([r["speedup"] for r in rows])
        libraries = tuple(sorted({name for r in rows for name in r.get("requires", ())}))
        key = (tuple(sorted(r["workload"] for r in rows)), run.versions(libraries))
        values.append((run, mean, key))
    return _group(machine, None, size, values)


def _geomean(values: list[float]) -> float:
    """Return the geometric mean of positive numbers; at least one is needed."""
    return math.exp(sum(math.log(value) for value in values) / len(values))


def fusion_speedup(row: dict, way: str) -> float:
    """Return how many times faster than plain NumPy one way ran a program of a fusion run.

    Args:
        row: The program's row, as Run.program returns it.
        way: INSTALLED, LAZY or FUSED.

    Returns:
        The program's NumPy time over its time that way, both from the same run.
    """
    return row["numpy_ns"] / row[f"{way}_ns"]


def program_series(runs: list[Run], machine: str, program: str, way: str) -> Series:
    """Build the series of one program of the fusion corpus, one way, on one machine.

    Args:
        runs: Every fusion run, in time order (as load_runs returns them).
        machine: The machine's slug.
        program: The program's name.
        way: INSTALLED or FUSED.

    Returns:
        The series, at the corpus's size of the runs; empty if no run timed it.
        A change of Python, NumPy or a library the program needs is a break.
    """
    values = []
    for run in runs:
        row = run.program(program) if run.machine == machine else None
        if row:
            values.append((run, fusion_speedup(row, way), run.versions(tuple(row.get("requires", ())))))
    return _group(machine, program, values[0][0].meta["sizes"][0] if values else "", values, way)


def _fusion_mean(run: Run, names: list[str] | None, way: str) -> tuple[float, tuple] | None:
    """Take the geometric mean of a fusion run's speedups one way, over some of its programs.

    Args:
        run: A fusion run.
        names: The programs to take the mean over, or None for every program the run timed.
        way: INSTALLED or FUSED.

    Returns:
        (the mean, what must not change for it to be compared with another run's): the names of the programs it
        is over and the versions they depend on. None if the run timed none of them.
    """
    wanted = [row["program"] for row in run.rows] if names is None else names
    rows = [row for row in (run.program(name) for name in wanted) if row]
    if not rows:
        return None
    libraries = tuple(sorted({name for row in rows for name in row.get("requires", ())}))
    return _geomean([fusion_speedup(row, way) for row in rows]), (tuple(sorted(row["program"] for row in rows)),
                                                                  run.versions(libraries))


def fusion_headline_series(runs: list[Run], machine: str, way: str) -> Series:
    """Build the fusion corpus's headline of one machine, one way: the geometric mean over its programs per run.

    Args:
        runs: Every fusion run, in time order (as load_runs returns them).
        machine: The machine's slug.
        way: INSTALLED or FUSED.

    Returns:
        The series. A change of the set of programs, or of a version any of them depends on, is a break.
    """
    values = []
    for run in runs:
        mean = _fusion_mean(run, None, way) if run.machine == machine else None
        if mean:
            values.append((run, *mean))
    return _group(machine, None, values[0][0].meta["sizes"][0] if values else "", values, way)


def partners(runs: list[Run], fusion_runs: list[Run]) -> dict[str, Run]:
    """Match each workloads run with the fusion run the same night's workflow made after it.

    Args:
        runs: The workloads' runs.
        fusion_runs: The fusion corpus's runs.

    Returns:
        The fusion run of the same machine and commit that started first within PAIR_WINDOW after the workloads
        run, by the path of the workloads run's file. A workloads run with none is left out.
    """
    found = {}
    for run in runs:
        later = [f for f in fusion_runs if f.machine == run.machine and f.commit == run.commit
                 and timedelta(0) <= f.recorded_at - run.recorded_at <= PAIR_WINDOW]
        if later:
            found[run.path] = min(later, key=lambda f: f.recorded_at)
    return found


def fused_workload_series(runs: list[Run], paired: dict[str, Run], machine: str,
                          workload: str | None = None) -> Series:
    """Build the fused line of the workloads' charts: the fused times of the workloads, from the fusion runs.

    The corpus runs each workload at its size M, the headline's size. Each point is placed on the workloads run
    the fusion run is the partner of, so that the two lines share their dots' dates and a run's table shows both.

    Args:
        runs: The workloads' runs, in time order.
        paired: The fusion run of each workloads run, as `partners` returns them.
        machine: The machine's slug.
        workload: One workload, or None for the geometric mean over the workloads the workloads run timed at M.

    Returns:
        The series at size M, its speedups NumPy's time over the fused time, both from the fusion run.
    """
    values = []
    for run in runs:
        fusion = paired.get(run.path) if run.machine == machine else None
        if fusion is None:
            continue
        if workload is None:
            names = [r["workload"] for r in run.rows if r["size"] == HEADLINE_SIZE and run.row(r["workload"], HEADLINE_SIZE)]
        else:
            names = [workload]
        mean = _fusion_mean(fusion, names, FUSED)
        if mean:
            values.append((run, *mean))
    return _group(machine, workload, HEADLINE_SIZE, values, FUSED)


def machines(runs: list[Run]) -> list[str]:
    """Return the slugs of the machines with runs, in the order they first appear."""
    return list(dict.fromkeys(run.machine for run in runs))


@dataclass(frozen=True)
class Change:
    """A merge to main that changed what a user gets, by adding a release note, or that changed the lazy layer."""

    # The merge commit's full hash.
    commit: str
    # Its committer date: where the marker sits on the time axis.
    date: datetime
    # The pull request's number, from the note's file name or the merge's subject.
    pull_request: int
    # The note's type: kernel, speed, fix, compat or change; LAZY_KIND for a merge into the lazy layer.
    kind: str
    # The note, in Markdown; for a merge into the lazy layer, the pull request's title.
    note: str


def _has_commit(commit: str, cwd: Path) -> bool:
    """Return whether the repository has the given commit."""
    try:
        _git("cat-file", "-e", f"{commit}^{{commit}}", cwd=cwd)
    except subprocess.CalledProcessError:
        return False
    return True


def _changes_between(earlier: str, later: str, cwd: Path) -> list[Change]:
    """Find the merges that added a release note between two commits.

    Args:
        earlier: The commit of the earlier run.
        later: The commit of the later run.
        cwd: The repository, with the full history of main.

    Returns:
        One change per note added, oldest first.
    """
    # With --first-parent, a merge's files are those it brought into main
    # (git >= 2.31 implies --diff-merges=first-parent), and the branch's own
    # commits are not listed. The format line comes first, then the files it added.
    text = _git("log", "--first-parent", "--reverse", "--diff-filter=A", "--name-only",
                f"--format=@{_FIELD_SEP}%H{_FIELD_SEP}%cI", f"{earlier}..{later}", "--", UPCOMING_NOTES, cwd=cwd)
    changes, commit, date = [], None, None
    for line in text.splitlines():
        if line.startswith("@" + _FIELD_SEP):
            _, commit, iso = line.split(_FIELD_SEP)
            date = datetime.fromisoformat(iso)
            continue
        match = _NOTE_NAME.search(line)
        if match and commit:
            note = _git("show", f"{commit}:{line}", cwd=cwd).strip()
            changes.append(Change(commit, date, int(match.group(1)), match.group(2), note))
    return changes


def _layer_changes_between(earlier: str, later: str, cwd: Path) -> list[Change]:
    """Find the merged pull requests that changed the lazy layer between two commits.

    Args:
        earlier: The commit of the earlier run.
        later: The commit of the later run.
        cwd: The repository, with the full history of main.

    Returns:
        One change per merge of a pull request into main that changed a file under LAZY_PATHS, oldest first,
        with the pull request's title as its note. A commit made on main itself, with no pull request, is left out.
    """
    # A pull request merged on GitHub has the subject "Merge pull request #N from ..." and its title as the body.
    text = _git("log", "--first-parent", "--reverse", f"--format=%H{_FIELD_SEP}%cI{_FIELD_SEP}%s{_FIELD_SEP}%b%x00",
                f"{earlier}..{later}", "--", *LAZY_PATHS, cwd=cwd)
    changes = []
    for entry in text.split("\0"):
        if not entry.strip():
            continue
        commit, iso, subject, body = entry.strip("\n").split(_FIELD_SEP, 3)
        match = _MERGE_SUBJECT.match(subject)
        if match:
            title = body.strip().splitlines()[0] if body.strip() else subject
            changes.append(Change(commit, datetime.fromisoformat(iso), int(match.group(1)), LAZY_KIND, title))
    return changes


@dataclass(frozen=True)
class Finding:
    """One hard regression alert raised by check_fusion_runs."""

    # Alert category: FINDING_CORRECTNESS, FINDING_REPLAY, FINDING_PLANNING or FINDING_COLLAPSE.
    kind: str
    # The corpus program or workload name that triggered the alert.
    program: str
    # Baseline value formatted for display, or "-" when not applicable.
    baseline: str
    # Current value formatted for display.
    current: str
    # Short explanation of why this signal fired.
    detail: str


@dataclass(frozen=True)
class GroupSummary:
    """Geometric mean speedup summary for one group of programs (workloads or corpus)."""

    # Group name: "workloads" or "corpus".
    name: str
    # Number of programs present in both baseline and current runs.
    count: int
    # Geometric mean fused speedup over the baseline commits.
    baseline: float
    # Geometric mean fused speedup in the current run.
    current: float
    # Relative change: (current - baseline) / baseline.
    delta: float


@dataclass(frozen=True)
class TimingMover:
    """Informational fused-speedup change for one program between baseline and current."""

    # The program or workload name.
    program: str
    # Group label: "workload" or "corpus".
    group: str
    # Baseline median fused speedup.
    baseline: float
    # Current fused speedup.
    current: float
    # Relative change: (current - baseline) / baseline.
    delta: float
    # Maximum relative spread (max - min) / median from multi-run commits, or None.
    noise_spread: float | None


@dataclass(frozen=True)
class CheckResult:
    """Full result of checking the latest fusion run against recent comparable history."""

    # Machine slug checked.
    machine: str
    # Full commit hash of the latest run, or empty string if the machine has no runs.
    current_commit: str
    # Full commit hash of the most recent prior comparable commit, or None when skipped.
    baseline_commit: str | None
    # Full commit hashes of the prior comparable commits included in the baseline median.
    baseline_commits: tuple[str, ...]
    # Start timestamp (UTC) of the latest run, or None if the machine has no runs.
    current_recorded_at: datetime | None
    # Whether the machine was busy at the start or end of the latest run.
    busy: bool
    # Load average at the start of the latest run, if recorded.
    load_average: float | None
    # Load average at the end of the latest run, if recorded.
    load_average_end: float | None
    # Separate geometric mean summary for workload programs, or None.
    workloads: GroupSummary | None
    # Separate geometric mean summary for non-workload corpus programs, or None.
    corpus: GroupSummary | None
    # Hard regression alerts that should fail the check and open/update an issue.
    findings: tuple[Finding, ...]
    # Largest timing changes (informational; does not trigger alerts by itself).
    movers: tuple[TimingMover, ...]
    # Merged pull requests touching release notes or LAZY_PATHS between baseline and current.
    suspects: tuple[Change, ...]
    # Reason the check was skipped cleanly (exit 0), or None if it ran.
    skipped_reason: str | None


def _base_versions(run: Run) -> tuple:
    """Return the runtime versions that must match across all programs in a baseline."""
    return (run.meta["python"], run.meta["numpy"], run.meta.get("hotkernels"))


def _prior_comparable_commits(machine_runs: list[Run], current: Run, limit: int) -> list[list[Run]]:
    """Collect up to `limit` prior commits contiguous with `current`'s base versions.

    Args:
        machine_runs: Runs for one machine, ordered oldest to newest.
        current: The latest run being checked.
        limit: Maximum number of distinct prior commits to include.

    Returns:
        Groups of runs, one list per distinct commit, ordered newest commit first.
        Stops at the first change in Python, NumPy or hotkernels version.
    """
    current_base = _base_versions(current)
    by_commit: dict[str, list[Run]] = {}
    order: list[str] = []
    for run in reversed(machine_runs[:-1]):
        if run.commit == current.commit:
            continue
        if _base_versions(run) != current_base:
            break
        if run.commit not in by_commit:
            if len(order) >= limit:
                break
            order.append(run.commit)
            by_commit[run.commit] = []
        by_commit[run.commit].append(run)
    return [by_commit[commit] for commit in order]


def _noise_spread(series: Series, requires: tuple[str, ...], version_key: tuple) -> float | None:
    """Compute the largest same-commit relative speedup spread for matching versions.

    Args:
        series: Program fused-speedup series grouped by consecutive commit and versions.
        requires: Library distribution names required by the program.
        version_key: `Run.versions(requires)` required for a group to be comparable.

    Returns:
        Maximum `(max - min) / median` over multi-run groups with matching versions,
        or None if no such multi-run group exists.
    """
    spreads = []
    for group in series.groups:
        if len(group.points) < 2:
            continue
        if group.points[0][0].versions(requires) != version_key:
            continue
        values = [speedup for _, speedup in group.points]
        med = median(values)
        if med > 0:
            spreads.append((max(values) - min(values)) / med)
    return max(spreads) if spreads else None


def _group_summary(name: str, pairs: list[tuple[float, float]]) -> GroupSummary | None:
    """Build a geometric-mean summary for one group of (baseline, current) speedups.

    Args:
        name: Group label, e.g. "workloads" or "corpus".
        pairs: Pairs of positive (baseline_speedup, current_speedup) over the same programs.

    Returns:
        A GroupSummary, or None if `pairs` is empty.
    """
    if not pairs:
        return None
    baseline = _geomean([base for base, _ in pairs])
    current = _geomean([curr for _, curr in pairs])
    return GroupSummary(name, len(pairs), baseline, current, (current - baseline) / baseline)


def _format_ms(ns: float) -> str:
    """Format nanoseconds as milliseconds with two decimal places."""
    return f"{ns / _NS_PER_MS:.2f} ms"


def _suspects_between(earlier: str, later: str, cwd: Path) -> tuple[Change, ...]:
    """Return merged PRs touching release notes or LAZY_PATHS between two commits.

    Args:
        earlier: Baseline commit hash.
        later: Current commit hash.
        cwd: Repository containing git history.

    Returns:
        Deduplicated changes sorted by commit date, or empty tuple if either commit is missing.
    """
    if not (_has_commit(earlier, cwd) and _has_commit(later, cwd)):
        log.warning("history: commit %s or %s is not in this repository; omitting suspect PRs",
                    earlier[:SHORT_COMMIT], later[:SHORT_COMMIT])
        return ()
    found: dict[tuple[str, int], Change] = {}
    for change in _changes_between(earlier, later, cwd):
        found.setdefault((change.commit, change.pull_request), change)
    for change in _layer_changes_between(earlier, later, cwd):
        found.setdefault((change.commit, change.pull_request), change)
    return tuple(sorted(found.values(), key=lambda c: c.date))


def check_fusion_runs(
    runs: list[Run],
    machine: str,
    *,
    workload_names: frozenset[str],
    cwd: Path = ROOT,
    baseline_commits: int = DEFAULT_BASELINE_COMMITS,
) -> CheckResult:
    """Check the latest fusion run on one machine against recent comparable commits.

    Wall-clock jitter (such as 5-15% swings) never triggers an alert. Only
    deterministic structural signals (correctness failure, replay_hits drop,
    planning-time spike above 2x and 0.5 ms) always alert; on a quiet machine,
    a severe collapse (> 25% drop and > 2x same-commit noise spread) also alerts.

    Args:
        runs: Fusion runs as returned by `load_runs(..., kind=FUSION_DIR)`.
        machine: Machine slug to inspect.
        workload_names: Names of workload programs so workloads and corpus are summarized separately.
        cwd: Repository used to resolve suspect merged pull requests.
        baseline_commits: Maximum number of prior comparable commits used in the baseline median.

    Returns:
        A CheckResult containing group summaries, hard findings, top movers and suspect PRs.
    """
    machine_runs = sorted(
        (run for run in runs if run.machine == machine),
        key=lambda r: (r.placed_at, r.recorded_at),
    )
    if not machine_runs:
        return CheckResult(machine, "", None, (), None, False, None, None, None, None, (), (), (),
                           f"no fusion runs recorded for {machine}")

    current = machine_runs[-1]
    distinct_commits = {run.commit for run in machine_runs}
    if len(distinct_commits) < 2:
        return CheckResult(machine, current.commit, None, (), current.recorded_at, current.busy,
                           current.meta.get("load_average"), current.meta.get("load_average_end"),
                           None, None, (), (), (),
                           f"fewer than two distinct commits recorded for {machine}")

    prior_groups = _prior_comparable_commits(machine_runs, current, baseline_commits)
    if not prior_groups:
        return CheckResult(machine, current.commit, None, (), current.recorded_at, current.busy,
                           current.meta.get("load_average"), current.meta.get("load_average_end"),
                           None, None, (), (), (),
                           f"version change immediately before {current.commit[:SHORT_COMMIT]}; no comparable baseline")

    prior_runs = machine_runs[:-1]
    baseline_commit = prior_groups[0][0].commit
    baseline_commit_list = tuple(group[0].commit for group in prior_groups)
    current_replay_enabled = bool(current.meta.get("replay"))

    findings: list[Finding] = []
    movers: list[TimingMover] = []
    workload_pairs: list[tuple[float, float]] = []
    corpus_pairs: list[tuple[float, float]] = []

    for row in current.rows:
        name = row["program"]
        is_workload = name in workload_names
        if not row.get("identical"):
            findings.append(Finding(FINDING_CORRECTNESS, name, "identical", "not identical",
                                    "lazy or fused output differed from eager NumPy"))
            continue
        if not row.get("fused_ns"):
            continue

        requires = tuple(row.get("requires", ()))
        version_key = current.versions(requires)
        comparable_commits: list[list[tuple[Run, dict]]] = []
        for commit_runs in prior_groups:
            matching = []
            for run in commit_runs:
                if run.versions(requires) != version_key:
                    continue
                prior_row = run.program(name)
                if prior_row is not None:
                    matching.append((run, prior_row))
            if matching:
                comparable_commits.append(matching)
        if not comparable_commits:
            continue

        # Aggregate per commit first so a commit with several runs does not dominate the median.
        commit_speedups = [median(fusion_speedup(r, FUSED) for _, r in matches) for matches in comparable_commits]
        base_speedup = median(commit_speedups)
        curr_speedup = fusion_speedup(row, FUSED)
        delta = (curr_speedup - base_speedup) / base_speedup

        if is_workload:
            workload_pairs.append((base_speedup, curr_speedup))
        else:
            corpus_pairs.append((base_speedup, curr_speedup))

        spread = _noise_spread(program_series(prior_runs, machine, name, FUSED), requires, version_key)
        movers.append(TimingMover(name, "workload" if is_workload else "corpus",
                                  base_speedup, curr_speedup, delta, spread))

        if current_replay_enabled and row.get("replay_hits") is not None:
            commit_replays = []
            for matches in comparable_commits:
                hits = [r["replay_hits"] for run, r in matches
                        if bool(run.meta.get("replay")) == current_replay_enabled and r.get("replay_hits") is not None]
                if hits:
                    commit_replays.append(median(hits))
            if commit_replays:
                base_replay = median(commit_replays)
                curr_replay = row["replay_hits"]
                if base_replay > 0 and curr_replay < base_replay:
                    findings.append(Finding(FINDING_REPLAY, name, f"{base_replay:g}", f"{curr_replay:g}",
                                            "replay_hits dropped below baseline"))

        curr_planning = row.get("fused_planning_ns")
        if curr_planning is not None:
            commit_planning = []
            for matches in comparable_commits:
                plans = [r["fused_planning_ns"] for _, r in matches if r.get("fused_planning_ns") is not None]
                if plans:
                    commit_planning.append(median(plans))
            if commit_planning:
                base_planning = median(commit_planning)
                if curr_planning >= PLANNING_FLOOR_NS and curr_planning > PLANNING_JUMP_RATIO * base_planning:
                    ratio_text = (f"{curr_planning / base_planning:.1f}x baseline"
                                  if base_planning > 0 else "jumped from 0 ms")
                    findings.append(Finding(FINDING_PLANNING, name, _format_ms(base_planning),
                                            _format_ms(curr_planning), f"planning time {ratio_text}"))

        if not current.busy:
            threshold = max(SEVERE_DROP_FRACTION, NOISE_SPREAD_MULTIPLIER * (spread or 0.0))
            if -delta > threshold:
                findings.append(Finding(FINDING_COLLAPSE, name, f"{base_speedup:.2f}x", f"{curr_speedup:.2f}x",
                                        f"quiet-run speedup dropped {-delta:.1%} (limit {threshold:.1%})"))

    movers.sort(key=lambda m: abs(m.delta), reverse=True)
    suspects = _suspects_between(baseline_commit, current.commit, cwd)
    return CheckResult(
        machine=machine,
        current_commit=current.commit,
        baseline_commit=baseline_commit,
        baseline_commits=baseline_commit_list,
        current_recorded_at=current.recorded_at,
        busy=current.busy,
        load_average=current.meta.get("load_average"),
        load_average_end=current.meta.get("load_average_end"),
        workloads=_group_summary("workloads", workload_pairs),
        corpus=_group_summary("corpus", corpus_pairs),
        findings=tuple(findings),
        movers=tuple(movers[:TOP_MOVERS_LIMIT]),
        suspects=suspects,
        skipped_reason=None,
    )


def changes(runs: list[Run], cwd: Path = ROOT, layer: bool = False) -> list[Change]:
    """Find the merges that changed the package between consecutive commits that were timed.

    Built from git each time, not stored with the runs, so that the markers
    can be improved without running anything again.

    Args:
        runs: Every run, in any order.
        cwd: The repository, with the full history of main.
        layer: Whether to find the merges that changed the lazy layer as well, for the fusion corpus.

    Returns:
        The changes, oldest first. A commit the repository does not have is
        skipped with a warning, as are the changes on either side of it. A
        merge that left a release note and changed the layer is given once,
        as the release note.
    """
    # The merges between two commits are found in commit order, whatever order the runs were taken in.
    commits = list(dict.fromkeys(run.commit for run in sorted(runs, key=lambda r: r.commit_date)))
    present = []
    for commit in commits:
        if _has_commit(commit, cwd):
            present.append(commit)
        else:
            log.warning("history: commit %s is not in this repository; fetch main with its full history", commit[:SHORT_COMMIT])
    found: dict[tuple[str, int], Change] = {}
    for earlier, later in pairwise(present):
        for change in _changes_between(earlier, later, cwd):
            found.setdefault((change.commit, change.pull_request), change)
        for change in _layer_changes_between(earlier, later, cwd) if layer else ():
            found.setdefault((change.commit, change.pull_request), change)
    return sorted(found.values(), key=lambda c: c.date)
