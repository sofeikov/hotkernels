"""Tests of how delivery/history.py reads the fusion corpus's runs beside the workloads' runs.

The runs are made here, as the history files would hold them, so that no git
ref and no timing is needed.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest

from delivery import history as H
from delivery.render import render

# The commit both kinds of run timed, and another one.
COMMIT, OTHER = "a" * 40, "b" * 40
# The machine both kinds of run were made on.
MACHINE = "apple-m4-max"


def _meta(commit: str, recorded_at: str, numpy: str = "2.5.5") -> dict:
    """Return the part of a run's meta the reading needs.

    Args:
        commit: The full hash timed.
        recorded_at: When the run started, in ISO 8601.
        numpy: NumPy's version.

    Returns:
        The meta of a nightly run on a quiet machine.
    """
    return {"commit": commit, "commit_date": "2026-12-01T00:00:00+00:00", "recorded_at": recorded_at,
            "source": H.NIGHTLY, "python": "3.14.0", "numpy": numpy, "libraries": {}, "sizes": ["M"],
            "load_average": 0.5, "load_average_end": 0.5}


def _workloads_run(commit: str, recorded_at: str, numpy: str = "2.5.5") -> H.Run:
    """Return a workloads run that timed two workloads at size M.

    Args:
        commit: The full hash timed.
        recorded_at: When the run started.
        numpy: NumPy's version.

    Returns:
        The run.
    """
    rows = tuple({"workload": name, "size": "M", "identical": True, "numpy_ns": 100.0, "hotkernels_ns": 50.0,
                  "speedup": 2.0, "requires": []} for name in ("flame", "mandelbrot1"))
    return H.Run(f"history/{MACHINE}/{recorded_at}.json", MACHINE, _meta(commit, recorded_at, numpy), rows)


def _fusion_run(commit: str, recorded_at: str, numpy: str = "2.5.5") -> H.Run:
    """Return a fusion run of three programs, two of them the workloads above.

    flame runs 4x faster than NumPy fused, mandelbrot1 1x, and the cavity flow 3x; installed, all 2x.

    Args:
        commit: The full hash timed.
        recorded_at: When the run started.
        numpy: NumPy's version.

    Returns:
        The run.
    """
    fused = {"flame": 25, "mandelbrot1": 100, "cavity_flow": 100 / 3}
    rows = tuple({"program": name, "identical": True, "numpy_ns": 100, "installed_ns": 50, "lazy_ns": 60,
                  "fused_ns": ns, "requires": []} for name, ns in fused.items())
    meta = {**_meta(commit, recorded_at, numpy), "sizes": ["large"]}
    return H.Run(f"{H.FUSION_DIR}/{MACHINE}/{recorded_at}.json", MACHINE, meta, rows)


def test_a_fusion_run_is_paired_with_the_workloads_run_it_followed():
    """Same machine and commit, within the window after it: paired. Before it, or another commit: not."""
    runs = [_workloads_run(COMMIT, "2026-12-01T02:00:00+00:00"), _workloads_run(OTHER, "2026-12-02T02:00:00+00:00")]
    fusion = [_fusion_run(COMMIT, "2026-12-01T01:00:00+00:00"), _fusion_run(COMMIT, "2026-12-01T02:20:00+00:00"),
              _fusion_run(COMMIT, "2026-12-02T02:20:00+00:00")]
    paired = H.partners(runs, fusion)
    assert paired == {runs[0].path: fusion[1]}


def test_the_fused_line_is_the_mean_over_the_workloads_the_workloads_run_timed():
    """The cavity flow is in the fusion run but is no workload, so the fused headline leaves it out."""
    runs = [_workloads_run(COMMIT, "2026-12-01T02:00:00+00:00")]
    paired = H.partners(runs, [_fusion_run(COMMIT, "2026-12-01T02:20:00+00:00")])
    series = H.fused_workload_series(runs, paired, MACHINE)
    assert series.way == H.FUSED
    [group] = series.groups
    assert group.value == pytest.approx(math.sqrt(4 * 1))
    assert group.points[0][0] is runs[0]


def test_the_corpus_headline_is_over_every_program_and_breaks_at_a_new_numpy():
    """Installed and fused are two series of the same runs; a change of NumPy's version breaks both."""
    fusion = [_fusion_run(COMMIT, "2026-12-01T02:20:00+00:00"),
              _fusion_run(OTHER, "2026-12-02T02:20:00+00:00", numpy="2.6.0")]
    fused = H.fusion_headline_series(fusion, MACHINE, H.FUSED)
    installed = H.fusion_headline_series(fusion, MACHINE, H.INSTALLED)
    assert fused.groups[0].value == pytest.approx((4 * 1 * 3) ** (1 / 3))
    assert installed.groups[0].value == pytest.approx(2.0)
    assert [g.break_before for g in fused.groups] == [False, True]


def test_a_program_whose_results_differed_is_left_out():
    """A row recorded as not identical has no times and is in no series."""
    run = _fusion_run(COMMIT, "2026-12-01T02:20:00+00:00")
    rows = ({**run.rows[0], "identical": False, "fused_ns": 0, "installed_ns": 0, "numpy_ns": 0}, *run.rows[1:])
    run = H.Run(run.path, run.machine, run.meta, rows)
    assert not H.program_series([run], MACHINE, "flame", H.FUSED).groups
    assert H.fusion_headline_series([run], MACHINE, H.FUSED).groups[0].value == pytest.approx(math.sqrt(1 * 3))


# Workloads subset for regression-check tests.
_WORKLOADS = frozenset({"flame", "mandelbrot1"})
# Third commit hash for multi-commit baseline and noise-band tests.
THIRD = "c" * 40
FOURTH = "d" * 40


def _make_fusion_run(
    commit: str,
    recorded_at: str,
    rows: list[dict],
    *,
    numpy: str = "2.5.5",
    python: str = "3.14.0",
    hotkernels: str = "0.5.0",
    load: float = 0.5,
    load_end: float = 0.5,
    replay: bool | None = True,
) -> H.Run:
    """Build a synthetic fusion run for check_fusion_runs tests.

    Args:
        commit: Full commit hash timed.
        recorded_at: ISO 8601 UTC start timestamp.
        rows: Program result dictionaries.
        numpy: NumPy version string.
        python: Python version string.
        hotkernels: hotkernels package version string.
        load: Load average at start of run.
        load_end: Load average at end of run.
        replay: Whether replay was enabled, or None to omit the key like pre-replay runs.

    Returns:
        A Run instance under FUSION_DIR/MACHINE.
    """
    meta = {
        **_meta(commit, recorded_at, numpy),
        "python": python,
        "hotkernels": hotkernels,
        "sizes": ["large"],
        "load_average": load,
        "load_average_end": load_end,
    }
    if replay is not None:
        meta["replay"] = replay
    return H.Run(f"{H.FUSION_DIR}/{MACHINE}/{recorded_at}.json", MACHINE, meta, tuple(rows))


def _row(
    program: str,
    *,
    speedup: float = 2.0,
    identical: bool = True,
    planning_ns: int = 100_000,
    replay_hits: int | None = 5,
) -> dict:
    """Build one program row for check_fusion_runs tests.

    Args:
        program: Program name.
        speedup: Desired numpy_ns / fused_ns ratio.
        identical: Whether lazy/fused matched eager NumPy.
        planning_ns: Recorded fused_planning_ns value.
        replay_hits: Recorded replay_hits count, or None to omit the key like older JSONs.

    Returns:
        A fusion row dictionary.
    """
    row = {
        "program": program,
        "identical": identical,
        "numpy_ns": 1_000_000,
        "installed_ns": 500_000,
        "lazy_ns": 600_000,
        "fused_ns": 1_000_000 / speedup if identical else 0,
        "fused_planning_ns": planning_ns,
        "requires": [],
    }
    if replay_hits is not None:
        row["replay_hits"] = replay_hits
    return row


def test_history_check_skips_with_fewer_than_two_commits_or_version_break(tmp_path: Path):
    """Fewer than two distinct commits or a version break before latest skips cleanly."""
    one = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("flame")])
    res_one = H.check_fusion_runs([one], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert res_one.skipped_reason is not None
    assert res_one.findings == ()

    newer = _make_fusion_run(OTHER, "2026-12-02T02:00:00+00:00", [_row("flame")], numpy="2.6.0")
    res_break = H.check_fusion_runs([one, newer], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert res_break.skipped_reason is not None
    assert res_break.findings == ()


def test_history_check_alerts_on_correctness_failure(tmp_path: Path):
    """Any program with identical == False trips a correctness alert even on a busy run."""
    base = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("flame"), _row("cavity_flow")])
    curr = _make_fusion_run(
        OTHER, "2026-12-02T02:00:00+00:00",
        [_row("flame", identical=False), _row("cavity_flow")],
        load=12.0, load_end=9.0,
    )
    res = H.check_fusion_runs([base, curr], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert [(f.kind, f.program) for f in res.findings] == [(H.FINDING_CORRECTNESS, "flame")]


def test_history_check_replay_drop_and_pre_replay_compatibility(tmp_path: Path):
    """replay_hits drop alerts when both recorded replay; older missing fields do not false-alarm."""
    base = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("wdist", replay_hits=5)])
    curr = _make_fusion_run(
        OTHER, "2026-12-02T02:00:00+00:00", [_row("wdist", replay_hits=0)],
        load=8.0, load_end=6.0,
    )
    res = H.check_fusion_runs([base, curr], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert [(f.kind, f.program) for f in res.findings] == [(H.FINDING_REPLAY, "wdist")]

    # Pre-replay baseline (no meta["replay"], no replay_hits field) must not alert.
    old_base = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("wdist", replay_hits=None)], replay=None)
    curr_enabled = _make_fusion_run(OTHER, "2026-12-02T02:00:00+00:00", [_row("wdist", replay_hits=0)], replay=True)
    res_old = H.check_fusion_runs([old_base, curr_enabled], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert res_old.findings == ()

    # Replay disabled in baseline must not compare against replay enabled in current.
    disabled_base = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("wdist", replay_hits=5)], replay=False)
    res_dis = H.check_fusion_runs([disabled_base, curr_enabled], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert res_dis.findings == ()


def test_history_check_planning_spike_and_floor(tmp_path: Path):
    """Planning jump > 2x alerts only when current >= 0.5 ms (including jumps from 0 ms)."""
    base = _make_fusion_run(
        COMMIT, "2026-12-01T02:00:00+00:00",
        [_row("flame", planning_ns=100_000), _row("azimint_naive", planning_ns=0), _row("veros_tke", planning_ns=800_000)],
    )
    curr = _make_fusion_run(
        OTHER, "2026-12-02T02:00:00+00:00",
        [
            # 4x jump, but 400_000 ns < 500_000 ns floor -> suppressed.
            _row("flame", planning_ns=400_000),
            # Jump from 0 -> 1.5 ms -> alerts!
            _row("azimint_naive", planning_ns=1_500_000),
            # Jump 0.8 ms -> 2.0 ms (2.5x, >= 0.5 ms) -> alerts even on busy run!
            _row("veros_tke", planning_ns=2_000_000),
        ],
        load=10.0, load_end=10.0,
    )
    res = H.check_fusion_runs([base, curr], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert [(f.kind, f.program) for f in res.findings] == [
        (H.FINDING_PLANNING, "azimint_naive"),
        (H.FINDING_PLANNING, "veros_tke"),
    ]


def test_history_check_ignores_small_timing_swings_and_suppresses_busy_collapse(tmp_path: Path):
    """5-15% swings never alert; busy runs suppress even large timing drops."""
    base = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("flame", speedup=2.0)])
    swing = _make_fusion_run(OTHER, "2026-12-02T02:00:00+00:00", [_row("flame", speedup=1.70)])  # -15%
    assert H.check_fusion_runs([base, swing], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path).findings == ()

    busy_drop = _make_fusion_run(
        OTHER, "2026-12-02T02:00:00+00:00", [_row("flame", speedup=0.8)], load=7.5, load_end=5.3
    )  # -60%, busy
    res_busy = H.check_fusion_runs([base, busy_drop], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert res_busy.busy is True
    assert res_busy.findings == ()
    assert len(res_busy.movers) == 1


def test_history_check_quiet_severe_collapse_respects_noise_spread(tmp_path: Path):
    """Quiet run alerts on > 25% drop only when it also exceeds 2x same-commit noise spread."""
    # Same-commit spread: (2.2 - 1.8) / 2.0 = 0.20 -> 2x spread = 0.40 (40%).
    r1 = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("flame", speedup=1.8)])
    r2 = _make_fusion_run(COMMIT, "2026-12-01T04:00:00+00:00", [_row("flame", speedup=2.2)])
    # -30% drop (> 25% floor, but <= 40% noise limit) -> suppressed.
    within_noise = _make_fusion_run(OTHER, "2026-12-02T02:00:00+00:00", [_row("flame", speedup=1.4)])
    assert H.check_fusion_runs([r1, r2, within_noise], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path).findings == ()

    # -45% drop (> 25% and > 40%) -> collapse alert!
    collapse = _make_fusion_run(THIRD, "2026-12-03T02:00:00+00:00", [_row("flame", speedup=1.1)])
    res = H.check_fusion_runs([r1, r2, collapse], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert [(f.kind, f.program) for f in res.findings] == [(H.FINDING_COLLAPSE, "flame")]

    # A quiet rerun collapse on the same commit must not inflate its own noise spread.
    prev_commit = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("flame", speedup=2.0)])
    good_same = _make_fusion_run(OTHER, "2026-12-02T02:00:00+00:00", [_row("flame", speedup=2.0)])
    bad_rerun = _make_fusion_run(OTHER, "2026-12-02T04:00:00+00:00", [_row("flame", speedup=1.0)])
    res_rerun = H.check_fusion_runs([prev_commit, good_same, bad_rerun], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert [(f.kind, f.program) for f in res_rerun.findings] == [(H.FINDING_COLLAPSE, "flame")]
    assert res_rerun.movers[0].noise_spread is None


def test_history_check_separates_workloads_and_corpus_geomeans(tmp_path: Path):
    """A large gain in corpus programs cannot mask a drop in workload programs."""
    base = _make_fusion_run(
        COMMIT, "2026-12-01T02:00:00+00:00",
        [_row("flame", speedup=2.0), _row("mandelbrot1", speedup=2.0), _row("cavity_flow", speedup=1.0)],
    )
    curr = _make_fusion_run(
        OTHER, "2026-12-02T02:00:00+00:00",
        [_row("flame", speedup=1.8), _row("mandelbrot1", speedup=1.8), _row("cavity_flow", speedup=10.0)],
    )
    res = H.check_fusion_runs([base, curr], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path)
    assert res.workloads is not None and res.corpus is not None
    assert res.workloads.count == 2
    assert res.workloads.delta == pytest.approx(-0.10)
    assert res.corpus.count == 1
    assert res.corpus.delta == pytest.approx(9.0)


def _git_cmd(cwd: Path, *args: str) -> str:
    """Run git in a temporary repository for tests."""
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _merge_pr_file(repo: Path, pr: int, rel_path: str, title: str) -> str:
    """Create a branch modifying `rel_path` and merge it into main with a GitHub merge subject."""
    branch = f"pr-{pr}"
    _git_cmd(repo, "checkout", "-b", branch)
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"change {pr}\n")
    _git_cmd(repo, "add", rel_path)
    _git_cmd(repo, "commit", "-m", f"Edit {rel_path}")
    _git_cmd(repo, "checkout", "main")
    _git_cmd(repo, "merge", "--no-ff", branch, "-m", f"Merge pull request #{pr} from user/{branch}\n\n{title}")
    return _git_cmd(repo, "rev-parse", "HEAD")


def test_layer_changes_between_covers_all_three_lazy_paths(tmp_path: Path):
    """_layer_changes_between detects merges in prototypes/lazy, hotkernels/lazy, and hotkernels/_fused."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_cmd(repo, "init", "-b", "main")
    _git_cmd(repo, "config", "user.name", "Test")
    _git_cmd(repo, "config", "user.email", "test@example.com")
    (repo / "README.md").write_text("init\n")
    _git_cmd(repo, "add", "README.md")
    _git_cmd(repo, "commit", "-m", "init")
    start = _git_cmd(repo, "rev-parse", "HEAD")

    _merge_pr_file(repo, 10, "prototypes/lazy/fuse.py", "Proto change")
    _merge_pr_file(repo, 11, "hotkernels/src/hotkernels/lazy/array.py", "Package lazy change")
    _merge_pr_file(repo, 12, "hotkernels/src/hotkernels/_fused/foo.c", "Package fused change")
    _merge_pr_file(repo, 13, "docs/unrelated.md", "Unrelated doc change")
    end = _git_cmd(repo, "rev-parse", "HEAD")

    found = H._layer_changes_between(start, end, repo)
    assert [(c.pull_request, c.note) for c in found] == [
        (10, "Proto change"),
        (11, "Package lazy change"),
        (12, "Package fused change"),
    ]


def test_history_check_template_renders_alert_clean_and_skipped(tmp_path: Path):
    """history_check.md.j2 renders without undefined variables for alert, clean, and skipped results."""
    base = _make_fusion_run(COMMIT, "2026-12-01T02:00:00+00:00", [_row("flame"), _row("wdist", replay_hits=5)])
    alert_run = _make_fusion_run(
        OTHER, "2026-12-02T02:00:00+00:00",
        [_row("flame", speedup=1.9), _row("wdist", replay_hits=0)],
        load=5.0, load_end=4.0,
    )
    clean_run = _make_fusion_run(FOURTH, "2026-12-03T02:00:00+00:00", [_row("flame"), _row("wdist", replay_hits=5)])

    for result, expected in (
        (H.check_fusion_runs([base, alert_run], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path), "Alerts triggered:"),
        (H.check_fusion_runs([base, clean_run], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path), "No hard regression alerts."),
        (H.check_fusion_runs([base], MACHINE, workload_names=_WORKLOADS, cwd=tmp_path), "No alert:"),
    ):
        rendered = render("history_check.md.j2", result=result, short_commit=H.SHORT_COMMIT)
        assert expected in rendered
