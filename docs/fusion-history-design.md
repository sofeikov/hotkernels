# The lazy layer over time: fused runs on the nightly chart

This is the design of a change built in the same pull request. It extends [workloads-history-design.md](workloads-history-design.md). The nightly run times the workloads on plain NumPy and after `hotkernels.install()`, and the site's [Over time](https://sofeikov.github.io/hotkernels/report/history/) page draws the speedup night by night. The lazy layer of [prototypes/lazy/](../prototypes/lazy/README.md) has a third way to run the same programs: deferred and fused ([lazy-fusion-design.md](lazy-fusion-design.md)). Nothing times it after each change, so nothing shows whether a change to the layer or to the package made it faster or slower.

## Summary

- **Proposed: each night, after the workloads, the Mac also times the fusion corpus** with `fusion_time`, the tool that made the tables of [lazy-fusion-design.md](lazy-fusion-design.md#the-tables-taken-again-in-turn). It runs the 26 programs of `prototypes/lazy/programs/corpus.py` four ways in turn: NumPy, installed, lazy and fused. The nine workloads are among them.
- **`fusion_time` gains `--history DIR`** and writes one file per run, `fusion-history/<machine>/<UTC date and time>-<commit>.json`, on the `perf-history` branch beside the workloads' files.
- **The workloads' headline chart gets a second line per machine: fused.** It is the geometric mean over the nine workloads of NumPy's time over the fused time, from the same night's fusion run.
- **A new chart on the same page for the whole corpus:** two lines per machine, installed and fused, each against NumPy. The gap between them is what the layer adds to the package. A table per night and one small chart per program, as for the workloads.
- **Markers on the corpus chart are the merges that changed `prototypes/lazy/`.** The layer is not installed by the package and leaves no release notes, so the workloads' markers would not show its changes.
- **Not proposed:** a third way inside `delivery workloads`, fused runs at size L, and an x86-64 series. See [Considered and not proposed](#considered-and-not-proposed).

## What the corpus shows that the workloads do not

On the nine workloads, the fused run is within 4% of the eager program under `install()` on eight, and behind it on `make_decision`, at 0.73x (Apple M1 Pro, [The programs, four ways](lazy-fusion-design.md#the-programs-four-ways)). A fused line on the workloads' chart alone would sit on the installed line or a little under it. The layer's gains are on programs the nightly run does not time: on the same machine the cavity flow is 2.80x faster than NumPy fused, against 1.01x installed, the horizontal diffusion 2.36x against 1.05x, and the Veros equation of state 1.74x against 1.04x. Both views are needed: the workloads' line says what fusion does to code not written for it, and the corpus chart says where it gains.

## Design

### The run

`fusion_time --history DIR` times the corpus as it does now, at `--size large`, and also writes the run to `DIR/fusion-history/<machine>/<stamp>-<commit>.json`. The machine slug, the stamp and the short commit are those of `delivery/history.py`, from the same functions. `--source` says what started the run, as for `delivery workloads`. `--history` refuses to write from a dirty tree, as `delivery workloads --history` does.

The corpus's large size of a workload is its size M (`corpus.WORKLOAD_SIZES`), the size of the workloads' headline. So the nine fused figures and the headline are of the same inputs.

Today a program whose lazy or fused results differ from the eager program stops the run with an `AssertionError`. With `--history`, such a program is recorded as not identical and not timed, and the run goes on. The tool then exits with an error after the file is written, as `delivery workloads` does.

### What a run records

`meta` has the fields of a workloads history file: the machine, Python, NumPy and library versions, `commit`, `commit_date`, `recorded_at`, `dirty`, `hotkernels`, `source`, `load_average` and `load_average_end`. Added:

| Field | Is |
|---|---|
| `sizes` | `["large"]`, the corpus's size the programs ran at, under the name the workloads' files use |
| `runs` | The rounds each time is the quickest of |
| `core` | Whether the layer's C core was built, `array.core_in_use()` |
| `fused_kernels` | The number of fused kernels in the library |
| `libraries` | The version of each library a program needs, by the name it is imported by, as `requires` names them |

One row per program:

| Field | Is |
|---|---|
| `program`, `title`, `described` | The program's name, title and the line on its size |
| `requires` | The libraries it needs beyond NumPy, so a break is decided per program |
| `identical` | Whether the lazy and fused results were the eager program's, bit for bit |
| `numpy_ns`, `installed_ns`, `lazy_ns`, `fused_ns` | The quickest run each way, in nanoseconds; 0 if not timed |
| `fused_building_ns`, `fused_planning_ns` | Of the fused time, the part outside the computing functions and the planning |
| `kernel_nodes`, `at_once` | Nodes computed inside a fused kernel's call, and calls made at once, from the run that is not timed |

The other columns of `fusion_time`'s tables are left out. They explain one run, and the tool prints them.

### The nightly workflow

`nightly.yml` gains three steps after "Run the workloads", so that the workloads' run is the same as now:

| Step | Does |
|---|---|
| Build the lazy layer | `uv run python -m prototypes.lazy.build_core` and `uv run python -m prototypes.lazy.build_fused`. Both need clang, which the Mac has |
| Run the fusion corpus | `uv run --group apps --group workloads python -m prototypes.lazy.programs.fusion_time --size large --history "$HISTORY" --source nightly`. `continue-on-error`, as the workloads' step is |
| Fail if a program's results differed | As for the workloads |

`uv sync` takes `--group apps` as well, since eight programs of the corpus call pandas, scikit-learn, scikit-image, Astropy, trimesh or empyrical. If the build fails, the fusion step does not run and the night has a workloads file only. The push step commits `history` and `fusion-history` together.

On the M1 Pro, one round of the 26 programs four ways takes about 30 seconds, so five rounds, the tool's default, add about three minutes to a run.

### Series and breaks

The rules of [workloads-history-design.md](workloads-history-design.md#series-and-breaks) hold, with a program where they say a workload. A program's series breaks where Python, NumPy or a library it requires changes version. The corpus headline breaks where the set of programs changes, which happens often while the layer is a prototype. The charts per program carry the history across.

The fused line on the workloads' chart is a series of its own. It breaks where the workloads' headline breaks, and also where the fusion run's set of workloads differs from the workloads run's.

### Changes on the time axis

The corpus chart marks each first-parent merge to `main` between the commits of two consecutive runs that changed a file under `prototypes/lazy/`. The marker shows the pull request's number and its title, read from the merge commit. The merges that left a release note are marked as well, since a kernel of the package changes the installed line and the fused line both. As for the workloads, the markers are found from git when the site is built, and nothing is stored with the run.

### The page

The [Over time](https://sofeikov.github.io/hotkernels/report/history/) page changes as follows:

1. **The workloads' headline** gets a fused line per machine, dashed, in the machine's colour. Each fused dot sits on the workloads run that the fusion run followed: same machine, same commit, started at most three hours later. The night's table gets a fused time and a fused speedup at size M. The charts per workload get a fused line at size M.
2. **A new section, "The lazy layer"**, under the workloads' charts: the corpus headline, with the installed and the fused geometric means per machine against NumPy, and the merges to the layer marked. Choosing a dot fills a table of that night's programs: the four times, fused against NumPy and against installed, and whether the results were identical. Under it, one small chart per program.
3. **What a run is** says that the fusion corpus is timed after the workloads, and links to `prototypes/lazy/README.md`.

`history.js` draws both. The corpus chart is the headline chart with a second set of series, so the widget takes the series and their labels from its data, not from fixed names.

`delivery history` gains `--fusion`, which prints the corpus's series the same way.

## Considered and not proposed

| Option | Why not |
|---|---|
| A third way inside `delivery workloads` | The nine workloads would be timed twice each night, once there and once in the corpus. `delivery/` would import the prototype, which nothing in `delivery/` does now. `fusion_time` already times the four ways in turn, which [issue 323](https://github.com/sofeikov/hotkernels/issues/323) found necessary |
| The fused line on the workloads' chart from the workloads run | Needs the third way above. From the fusion run, the fused and the installed figure of a workload come from two runs a few minutes apart, each against its own NumPy time. A ratio moves less with the load than a time does, and the bands show how far |
| Fused runs at size L | `corpus.py` has two sizes, and its large is the workloads' M. A third size for every program is a change to the corpus, not to the history |
| A run of the ten programs of `codebases.py` | They need `--group codebases`, more libraries whose versions would break their series. Later, if the layer's findings start to depend on them |
| An x86-64 series | The same objection as in [workloads-history-design.md](workloads-history-design.md#considered-and-not-proposed): no quiet x86-64 machine runs nightly |
| A separate page for the layer | The point is the comparison with the installed line, which the workloads' page already draws |

## Documents that change

| Document | Change |
|---|---|
| `docs/workloads-history-design.md` | A link here |
| `prototypes/lazy/README.md` | `--history` under "Fusion"; a link to the page |
| `README.md` | The nightly paragraph says that the fusion corpus is timed too; `delivery history --fusion`; a link here |
| `docsite/pages/report/history.md` | The new section and the fused line, in "How to read it" and "What a run is" |
| `docsite/pages/report/fusion-results.md` | A link to the page |
| `docsite/pages/index.md`, `docsite/pages/report/index.md` | The page's summary names the fusion corpus |

No release note: nothing under `hotkernels/` changes.

## Exit criterion

- `fusion_time --history DIR` writes a file, refuses to from a dirty tree, and records a program whose results differ without stopping.
- The nightly workflow pushes a workloads file and a fusion file for the same commit, and a workloads file alone when the layer does not build.
- The page draws the fused line on the workloads' headline, and the corpus chart with its markers and a night's table.

## Decisions still open

1. **Which line is the corpus headline.** Proposed: installed and fused, both against NumPy. The alternative is one line, fused against installed, which is the layer's own contribution but hides a change in the package that moves both.
2. **The `lazy` time.** It is recorded but not drawn. Proposed: in the night's table only.
3. **Rounds.** Five, the tool's default, or as many as `delivery workloads` would choose for about a second a side. To be set from the first week's bands.

## What changed in the building

- **PEP 523 tape replay in `fusion_time` and `nightly.yml`.** `nightly.yml` also builds `_replay` (`prototypes.lazy.build_replay`), and `fusion_time` enables `replay.enable()` during the fused run by default (`--replay/--no-replay`) when the Python build supports it. Warm-up calls reach `DEFAULT_WARMUP` before timing starts so compiled tapes are verified bit-exact and timed. The history JSON records `replay` in `meta` and `replay_hits` per row.
- **`loops.py` in the default corpus and backfill inputs in `nightly.yml`.** The four loop programs (`seidel_2d`, `syrk`, `local_maxima`, `wdist`) joined `corpus.programs()` (32 timed programs total), and `nightly.yml` gained `workflow_dispatch` inputs (`ref`, `fusion_only`, `fusion_programs`, `skip_wait`) to record clean backfill points on `hotkernels-mac`.
- **Hard-signal regression checks (`delivery history-check`).** `nightly.yml` runs an `alert` job on `ubuntu-latest` after each recorded run. It compares the latest fusion run against the median of up to five prior comparable commits (no version break) and writes a Markdown summary showing `workloads` and `corpus` geometric means separately, top timing changes (informational only), and suspect merged pull requests touching release notes, `prototypes/lazy`, `hotkernels/src/hotkernels/lazy`, or `hotkernels/src/hotkernels/_fused`.
  - **No 5% timing trigger.** Recent `apple-m1-pro` runs on identical commit `40d1433` had load averages from 7.5 to 129.8 and swung 10–31% in wall-clock speedup. A 5% timing alert would fire on noise alone.
  - **Hard signals that fail the check and open or comment on one `perf-regression` issue:** (1) any program with `identical == False`; (2) any program whose `replay_hits` drops below baseline when both runs recorded replay; (3) any program whose `fused_planning_ns` exceeds 2x baseline and is at least 0.5 ms; and (4) on a quiet run only (`load_average` and `load_average_end` at or below `1.0`), a speedup drop larger than 25% and larger than 2x the program's same-commit noise spread. Busy runs never alert on wall-clock speedup.
