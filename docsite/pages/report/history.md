<p class="lede">A speedup recorded once says how fast the package was on one day. This page keeps every run of the workloads: programs and library calls not written for hotkernels, timed on plain NumPy and after <code>hotkernels.install()</code>. It shows whether a change to the package made them faster, slower, or neither, and when.</p>

## The workloads, run by run

<figure class="widget">
<div data-widget="history" data-repo="[[ site.repo ]]"></div>
<figcaption>The headline is the geometric mean, over the workloads, of how many times faster each runs with hotkernels at size M. The dashed line with square dots is the same mean with the workloads run lazily and fused by the lazy layer, from the run of the fusion corpus that followed. Each dot is one run, placed at the date it ran. A dashed vertical line is a merge to <code>main</code> that left a release note; choose it to read the note. Choose a dot to see that run's workloads in the table, and below it one chart per workload at sizes M and L, with the fused line at M.</figcaption>
</figure>

## The lazy layer, run by run

The lazy layer of [`prototypes/lazy/`]([[ site.repo ]]/blob/main/prototypes/lazy/README.md) defers NumPy calls into a graph and computes expressions of it with fused kernels, one pass over memory each, with PEP 523 tape replay enabled for hot functions and loops. The package ships its replay as an option, `hotkernels.install(replay=True)`; `hotkernels.install()` alone does not turn it on. Each night, after the workloads, the same machine times its corpus of programs four ways: on plain NumPy, eagerly after `hotkernels.install()`, lazily, and lazily with fusion and replay. The corpus holds the nine workloads, the applications of `delivery/apps/`, the four loop programs of `loops.py` (`seidel_2d`, `syrk`, `local_maxima`, `wdist`), and the programs fusion was designed on, such as a cavity flow and a weather model's stencil. [How fusion works]([[ root ]]report/fusion/) and [what it measured]([[ root ]]report/fusion-results/) have their own chapters.

<figure class="widget">
<div data-widget="history" data-set="fusion" data-repo="[[ site.repo ]]"></div>
<figcaption>The geometric mean, over the programs of the corpus, of how many times faster than NumPy each runs: eagerly after <code>hotkernels.install()</code>, the solid line, and fused, the dashed line with square dots. The gap between the two is what the layer adds to the package. A dashed vertical line is a merge that left a release note or changed the layer. Choose a dot to see that run's programs, and below it one chart per program.</figcaption>
</figure>

## How to read it

**A gap in a line** means that Python, NumPy or a library a workload calls changed between two runs. A speedup that moves at a gap is the new version's doing until shown otherwise. Adding or removing a workload is also a gap in the headline, so the charts per workload carry the history across it.

**A band** encloses consecutive runs of one commit: its width is the nights they ran on, its height their spread. A night with no new commit runs the same code again, so the band shows how far a figure moves by chance. Until the bands are known, a step smaller than them is not a change.

**The fused line on the workloads' chart** comes from a second run, of the fusion corpus, made a few minutes after the workloads with its own NumPy times. The corpus runs each workload at size M. A night whose fusion run failed to build or did not finish has no fused dot.

**A hollow dot** is a run taken while the machine was in use: a load average above 1.0 when the run started or when it finished. The speedup is a ratio of two times taken in the same run, and moves less with the load than either time does.

## What a run is

- **Where:** the maintainer's Apple M4 Max, the self-hosted runner `hotkernels-mac`, and only there. A night the Mac is offline or busy with CI has no run. A hosted runner never stands in, since its figures would move with the host.
- **When:** every night at 02:00 UTC, timing `main` as it stands then. A person can also record a run by hand; it is marked as such.
- **What:** `delivery workloads` at sizes M and L, with `--history`. Each workload runs both ways, results are compared bit for bit, and the times are the best of alternating runs. The workloads are listed in [docs/workloads-design.md]([[ site.repo ]]/blob/main/docs/workloads-design.md). Then the lazy layer's `fusion_time` at its large size, with `--replay` and `--history`: each program four ways in turn, the lazy and fused+replay results compared bit for bit with the eager program's, the times the best of five rounds.
- **Where it is kept:** one file per run on the branch [`perf-history`]([[ site.repo ]]/tree/perf-history), never edited once written: the workloads under `history/`, the fusion corpus under `fusion-history/`. `uv run delivery history` prints the same runs in a terminal after `git fetch origin perf-history`, and `uv run delivery history --fusion` the fusion corpus's.

The designs are in [docs/workloads-history-design.md]([[ site.repo ]]/blob/main/docs/workloads-history-design.md) and [docs/fusion-history-design.md]([[ site.repo ]]/blob/main/docs/fusion-history-design.md).
