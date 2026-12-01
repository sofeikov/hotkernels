"""Tests of how delivery/history.py reads the fusion corpus's runs beside the workloads' runs.

The runs are made here, as the history files would hold them, so that no git
ref and no timing is needed.
"""
from __future__ import annotations

import math

import pytest

from delivery import history as H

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
