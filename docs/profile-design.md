# The usage profile: which NumPy calls a program makes, and what hotkernels does with them

[Issue 89](https://github.com/sofeikov/kernel-arena/issues/89) asks for a report a user can make of their own program and attach to an issue: which NumPy calls it makes, how often, on what, how long they take, and for each hooked call whether a kernel took it and, if not, why. It is the user's side of the counts in [workloads-design.md](workloads-design.md), which a maintainer gets by running other people's code here. Reports sent in would rank kernel and binding work by real use.

The issue left three questions open. They were settled by measuring before the design was fixed, and the answers shape it:

1. How to see the calls that reach no hook: `sys.monitoring`, `sys.setprofile`, or wrapping the `numpy` namespace.
2. What the profiler costs per call.
3. Whether the binding can record why it left a call without slowing the fallback path when no profile runs.

## Summary

- **`with hotkernels.profile() as p:`** records the block; `p.save("numpy-usage.json")` writes it, `print(p)` shows it. `python -m hotkernels --profile FILE script.py` does both for a whole script.
- **Calls are seen with `sys.monitoring`** ([PEP 669](#ref-1)), on Python 3.12 and later. It is the only one of the three ways that sees ufunc calls, NumPy's functions written in C and the methods of arrays, and it lets the profiler switch off, for good, every call site whose call is not NumPy's, so the rest of the program runs at its own speed. Neither it nor the others sees operators and indexing, `a + b` and `x[mask]`: those are no calls to Python.
- **The binding says why it left a call.** Every place in its source where a hook declines a call is written `HK_DECLINE(...)`, which, while a profile runs, notes its file and line. A call left to NumPy is reported with the places it declined at and the condition written there, such as `try_interp: points / INTERP_MAX_POINTS_PER_QUERY > queries`. This covers operators and indexing too, since the binding sees them.
- **When no profile runs, that costs nothing measurable.** One relaxed load and an untaken branch on paths that already return or count; the binding before and after differ by less than the noise, under 1.5% either way: [What it costs the binding](#what-it-costs-the-binding).
- **A watched call costs 1.0 to 1.2 µs more**; a call that is not NumPy's costs nothing more once its site is switched off, against 0.2 to 0.7 µs more under `sys.setprofile` or without the switch: [What the profiler costs](#what-the-profiler-costs).
- **On Python 3.11** there is no `sys.monitoring`, and the profile holds only what the binding records: the hooked calls, kernels taken, and why the rest were left. It says so.
- **The file holds no array values, no file name and no name from the user's code**, so it can be attached as it is.

## What the user gets

```python
import hotkernels
hotkernels.install()

with hotkernels.profile() as p:
    run_my_code()
p.save("numpy-usage.json")
print(p)
```

or, for a script, unchanged:

```bash
python -m hotkernels --profile numpy-usage.json my_script.py
```

`profile()` does not install hotkernels: a profile of NumPy alone says which calls a program makes, and one with `install()` in force says what hotkernels did with them. The command line installs, as it always does, and prints the profile to standard error at the end.

For each NumPy function, ufunc and method called from Python code, one row per callable, caller and kind of first argument:

| Field | Holds |
|---|---|
| `name` | The call as written: `np.cumsum`, `np.add`, `ndarray.sum`, `Generator.random` |
| `kind` | `function`, `ufunc` or `method` |
| `caller` | `your code`, the top-level name of the installed package that made the call (`pandas`, `skimage`), or `Python` for the standard library. Never a path |
| `argument` | The first argument, or for a method the object: its type, element type, size bucket, layout (`C`, `F`, `strided`, `0-d`) and number of dimensions. Size buckets are powers of four, `1,024-4,095`, which put the binding's thresholds, powers of two, at or near an edge |
| `outcome` | `kernel`, `left to NumPy`, or empty when no hook counted the call |
| `served_by` | The kernel that took it, or the operation whose hook left it |
| `declined_at` | For a call left to NumPy, the places in the binding where it declined, each with the function and the condition there |
| `calls`, `seconds` | How many, and their time from call to return |

Then, from the binding, every hooked call left to NumPy by operation and places, `x[mask]` and `a + b` among them, and the calls each kernel took. Printing renders a table of the forty rows that took the most time, and the left calls under it:

```text
     Calls      Time  NumPy call              Called from   First argument                    hotkernels
        10   10.0 ms  np.histogram            your code     float64 65,536-262,143 C 1-d      left to NumPy
                        at hook_function.c:698 try_histogram: !hk_is_absent(bound[DENSITY]) || !hk_is_absent(bound[WEIGHTS])
        10    1.9 ms  np.cumsum               your code     float64 16,384-65,535 strided 1-d left to NumPy
                        at hook_method.c:572 method_cumsum
        10  230.3 us  np.cumsum               your code     int64 65,536-262,143 C 1-d        kernel cumsum_i64
```

## How calls are seen

### The three ways, measured

A probe ran ten statements once under each way and listed what it recorded: `np.cumsum(x)` (a NumPy function whose body is Python), `np.where(mask)` (one whose body is C), `x.sum()`, `np.add(x, y)`, `x + y`, `x[mask]`, `x[idx]`, `np.concatenate((x, y))`, a Python function of the program's own, and `len(x)`. CPython 3.13.12 and 3.11.10, NumPy 2.5.5 and 2.4.6, Apple M1 Pro.

| Statement | `sys.monitoring` (3.12+) | `sys.setprofile` | Wrapping `numpy.*` |
|---|---|---|---|
| `np.cumsum(x)` | yes, with `x` | yes, as its Python body, with every argument | yes, with every argument |
| `np.where(mask)`, `np.concatenate(...)` | yes, with the first argument | yes, through the Python dispatcher NumPy runs first | yes |
| `x.sum()` | yes, with `x` | on 3.11 as a C call without arguments; on 3.13 only through NumPy's Python `_sum` | no: `ndarray` is a static type and its methods cannot be replaced from Python |
| `np.add(x, y)` | yes, with `x` | no: a ufunc is not a C function to it | yes |
| `x + y`, `x[mask]`, `x[idx]` | no | no | no |
| A name imported before the profile (`from numpy import cumsum`) | yes | yes | no |
| The time of a call | from CALL to C_RETURN | from `call` to `return` | inside the wrapper |

Only `sys.monitoring` sees all three kinds of call a program makes, functions, methods and ufuncs, and it sees them however they are named. Its one gap against the others is the arguments: an event gives the callable and the first argument only ([PEP 669](#ref-1)). Keyword arguments such as `axis=` or `weights=` are therefore not in the row. They are not lost for the calls that matter most: for a hooked call the binding sees every argument, and the condition it reports names the one that failed (`!hk_is_absent(bound[WEIGHTS])`).

Wrapping was also the most intrusive: it replaces NumPy's objects, so `np.cumsum is cumsum` stops holding for code that imported the name earlier, and wrapping every name of the namespace broke `numpy.ma`'s import in the probe, which reads the docstrings of the functions it wraps.

### What `sys.monitoring` costs, and the switch that keeps it low

`sys.monitoring` calls the tool on every call made from Python code, in every module. The tool may answer `DISABLE`, and the event is not raised at that place again until `restart_events()` ([PEP 669](#ref-1)). The profiler answers `DISABLE` at every site whose call is not NumPy's, and at every site inside NumPy's and hotkernels' own code, so after its first call a site that is not NumPy's costs the program nothing.

The price is that a site is judged by its first call. A site that first calls something else and later NumPy, such as `op(a, b)` in a library that dispatches on `op`, is not seen. Without the switch every call of the program would go through the tool, Python functions and builtins included ([What the profiler costs](#what-the-profiler-costs) has the figures); a profile meant to be run around a whole program cannot pay that.

Calls made inside NumPy are not the program's: `np.median` calls `np.partition` and `np.mean`, and `np.histogram` a dozen more. They are switched off, and the time of the call the program made includes them.

### The binding's events, for operators and indexing

`x[mask]`, `x[mask] = v` and `a + b` reach the binding's hooks (the indexing hook and the ufunc call hook) without passing through anything Python reports. The binding counts them anyway, so the profile takes its record of the calls it left, by operation and place, from the binding, and the calls each kernel took from its counters. Those cover every hooked call whatever its spelling, but carry no element type, size or time: the hook has them, and recording them would be work on the hook's path.

## How the binding says why

### Every decline is a place

A hook declines a call by returning `NULL` or `false` from the function that tried a kernel, and then counts it with `hk_pass(op)` and calls NumPy. Before this change there were 273 `return NULL;` and 150 `return false;` in the hook files. Each is now `HK_DECLINE(NULL)` or `HK_DECLINE(false)`:

```c
#define HK_DECLINE(value)                                                   \
    do {                                                                    \
        if (HK_PROFILING()) hk_note_decline(HK_FILE_NAME, __LINE__);        \
        return value;                                                       \
    } while (0)
```

`HK_PROFILING()` is a relaxed load of one atomic flag, marked unlikely. While a profile runs, `hk_note_decline`, out of line in `profile.c`, keeps the file and line in a short trail of the calling thread. `hk_take` and `hk_pass` test the same flag and, while it is set, end the trail: a kernel took the call, or the call was left, with these places. `hk_pass` became a macro that passes its own file and line, so that a hook whose own test sends a call to NumPy before any decline, as `x.cumsum()` does on a strided array, is known by the place of its count.

Every `return NULL;` and `return false;` of the hook files was converted, by a script, rather than chosen one by one. A few of them are not declines: an error path at install time, a helper that returns `false` as an answer. The macro returns the same value in every case, so the conversion changes nothing but the note, and a note that is not a decline is either dropped when the call is taken or kept as one more place before the one that decided.

The trail keeps the last four places. A hook that tries two kernels in turn declines in each; four holds two declines of each of two tries. The places are oldest first in the report, which reads as the order the binding tested them.

### From a place to a condition

A line number means nothing without the source of the release, so the build writes a table of places, `declines.json`, installed with the package. [tools/declines.py](../hotkernels/tools/declines.py) reads the binding's sources and gives each `HK_DECLINE` and `hk_pass` the function it is in and the condition of the `if` it stands under, on its own line or the one whose block it is in:

```json
"1159": {"function": "try_interp", "condition": "points / INTERP_MAX_POINTS_PER_QUERY > queries"}
```

A condition is the binding's test as written. One that joins several parts with `||` says that at least one of them held, not which; the function's name and the file and line are enough to find it in the source of the release the profile names. Of the 476 places in the table, 423 declines, 50 counts and 3 places where a ufunc loop's hook leaves a call (below), 56 stand under no `if` of their own, such as the last line of a helper that declines or a hook's count after its own test; their function says what failed. A place inside a macro's definition, such as the count of the `np.clip` loop's hook, would report the line the macro is used on and is not in the table; the report gives its file and line without a condition.

### Which call a place belongs to

The watcher of Python calls and the binding are joined by a stack of watched calls per thread, kept in the binding. Before a watched call the profiler opens one (`profile_mark()`); the first call a hook counts after that, taken or left, is given to every open call that has none yet; when the call returns the profiler closes it (`profile_outcome()`) and gets that first outcome. The first is the hook the call itself reached: `np.histogram(x, 20, weights=w)` is left to NumPy by its own hook, after which NumPy runs `np.bincount`, comparisons and `x[mask]`, some of them through kernels. A ring of recent outcomes, tried first, lost the first one on exactly that call: NumPy's histogram counted more than the ring held.

### A call handed on to a loop's hook

A ufunc call can meet two hooks. The ufunc lane (`hook_ufunc.c`) sees the call first; when it declines, it hands the call to NumPy, and NumPy's loop for the element type may itself be hooked (`hook_loop.c`): `np.arctan2` and `np.remainder` on `float64`, `np.clip`, comparisons, `w -= b`. The lane declines any call longer than it takes, so every large `np.arctan2(y, x)` reaches the arctan2 loop's hook this way, and its kernel runs. Had the lane counted its pass as `hk_pass` does, the call's first outcome would have been "left to NumPy", and a profile would have said so of every call that `atan2_f64` served.

The lane counts with `hk_pass_through(op, call)` instead. While a profile runs, it sets its trail aside and notes the thread's count of outcomes, makes NumPy's call, and when that returns looks at the count again. If a hook further in counted the call, taken or left, that outcome is the call's and the lane's places, which only routed it, are dropped. If none did, the call is left with the lane's places and then whatever a loop's hook noted. `report()` counts the lane's pass either way, as before.

A loop's hook that leaves a call without counting it, as the arctan2 and remainder hooks do (every call of the type reaches them, so a count would say nothing), notes its place with `HK_LEAVE()`. Its condition in the table is the negation of the `if` whose block takes the call, just above: `!(n > 0 && out_step != 0 && ...)`. The place is noted only inside a call a hook has handed on. `np.arctan2.reduce(x)` reaches the loop's hook past no other, so nothing counts it, and a place noted then would join the trail of the next call the thread makes. The in-place loops' hooks (`w -= b`) are macros and note nothing; a call they leave shows the lane's places only.

Calls left to NumPy are also added, whoever made them, to a table of the process: one entry per operation and trail, with a count, under a spin lock, since some hooks run without the interpreter lock. That table is where `x[mask]` and `a + b` come from.

### What it costs the binding

Measured on the fallback and kernel paths with profiling off, the binding before this change against the binding after it, each loaded into its own process, the two alternating. In each process a figure is the quickest of 15 rounds of 20,000 calls, less the cost of the empty loop. Apple M1 Pro, CPython 3.13.12, NumPy 2.5.5, `install()` in force, at a load average of 27 to 47 (the machine is shared and was never quiet). Median of six rounds, with the lowest and highest round:

| Call | Path | Before | After | Difference |
|---|---|---|---|---|
| `np.sum(x)`, int32, 16 elements | left to NumPy | 1,237 ns (1,205-1,312) | 1,251 ns (1,221-1,269) | +14 ns |
| `np.cumsum(x[::2])`, float64, 32 | left to NumPy | 892 ns (882-943) | 892 ns (875-913) | 0 ns |
| `np.interp(x, xp, fp)`, 1 query, 300 points | left to NumPy | 571 ns (550-591) | 586 ns (552-610) | +15 ns |
| `np.argmax(x[::2])`, float64, 32 | left to NumPy | 779 ns (770-786) | 775 ns (754-798) | -4 ns |
| `c[mask]`, complex128, 64 | left to NumPy | 398 ns (381-410) | 392 ns (387-408) | -6 ns |
| `np.cumsum(x)`, int64, 16 | kernel | 398 ns (389-417) | 396 ns (389-404) | -1 ns |
| `x + y`, float64, 64 | ufunc lane | 140 ns (134-144) | 136 ns (134-143) | -4 ns |
| `x[mask]`, float64, 64 | kernel | 116 ns (111-117) | 117 ns (112-119) | +2 ns |

The two rows that came out 14 and 15 ns slower were timed again, in 16 alternating rounds at a load average of 17 to 23: `np.sum` 1,277 ns before and 1,282 after (lowest rounds 1,249 and 1,236), `np.interp` 566 and 566 (550 and 555), `np.argmax` beside them 772 and 780 (726 and 725). The differences change sign from run to run and are under 1.5% of the call: no cost the measurement can resolve. What the change adds is one load and one branch per decline the call goes through, a handful per call, which would be a few nanoseconds at most.

That answers the issue's third question: the binding records why it left a call, and when no profile runs, the fallback path costs what it did.

## What the profiler costs

Per call, with and without a profile running, on the same arrays; hotkernels installed. Each figure is the median over six processes of the quickest of 15 rounds of 20,000 calls, less the empty loop; same machine and load as above. `sys.setprofile` and wrapping are the probe's own watchers, which record less (wrapping sees no method, `setprofile` no ufunc call), so they are a floor for those ways rather than a like-for-like.

| Call | No profile | `profile()` | `profile()` without `DISABLE` | `sys.setprofile` | Wrapping `numpy.*` |
|---|---|---|---|---|---|
| `np.cumsum(x)`, int64, 16, kernel | 402 ns | 1,573 ns | 3,021 ns | 2,624 ns | 776 ns |
| `np.add(x, y)`, float64, 64 | 146 ns | 1,299 ns | 1,346 ns | 159 ns (not seen) | 506 ns |
| `x.sum()`, float64, 64 | 36 ns | 1,136 ns | 1,178 ns | 406 ns | 37 ns (not seen) |
| `np.concatenate((x, y))`, no hook | 417 ns | 1,465 ns | 1,513 ns | 1,111 ns | 735 ns |
| `x + y`, operator | 140 ns | 148 ns | 155 ns | 131 ns | 140 ns |
| `f(x)`, a Python function of the program's | 17 ns | 16 ns | 473 ns | 242 ns | 17 ns |
| `len(x)` | 8 ns | 7 ns | 720 ns | 278 ns | 8 ns |

Switching sites off is what makes the profiler usable on a whole program: without it a call of the program's own Python function costs 28 times as much and `len(x)` 90 times, which `sys.setprofile` cannot avoid either.

A watched call costs 1.0 to 1.2 µs more: two callbacks into Python, the description of the first argument, and two calls into the binding. That is more than the call itself on a small array, so the times in a profile of a program dominated by small calls are inflated, by about that much per call; their ranking by count is not. Code that is not NumPy's runs at its own speed once its sites are switched off.

The description of the argument was the largest part at first. `dtype.name` took NumPy 1.1 µs to make on this machine at the time, more than the rest of the description, so the watcher keeps the dtype object and the bit length of the element count, and names and buckets them when the profile ends. A `threading.local` read costs several times a dictionary keyed by `threading.get_ident()`, which holds the per-thread stacks instead.

## What is in the file

The saved file is JSON with a `format` number, 1 here, raised when a field changes meaning. It holds the hotkernels, NumPy and Python versions, the operating system and processor, whether hotkernels was installed, and the tables above. It holds no array element, no file name or directory, no name of a function or module of the user's own code (their calls are all `your code`), and no argument but the first, described by type, element type, size bucket, layout and dimensions. An installed package's top-level name is kept, since which library spells a call how is what the report is for.

## Python 3.11

The package supports Python 3.11, which has no `sys.monitoring`. `sys.setprofile` was not taken as a fallback: it does not see ufunc calls, it sees methods only on 3.11 and without their arguments, and it cannot switch a site off, so it would slow every call of the program. On 3.11 the profile holds what the binding records, and its printed form says that the program's calls were not watched and why.

## Limits

- **The first argument only.** Keywords and later arguments are not recorded for calls that reach no hook. For hooked calls the condition names them.
- **Sites judged by their first call.** See above.
- **Calls made from compiled code are not seen.** A library whose Cython or C code calls NumPy's C API, as pandas does in places, makes no call Python reports. Its hooked calls are in the binding's table.
- **Times include the profiler's share**, 1.0 to 1.2 µs per watched call.
- **Threads.** Calls are watched on every thread. The binding's trails, open calls and outcomes are per thread. Two threads counting the same kernel at once can lose one count, as `report()` can ([delivery-design.md](delivery-design.md#counting)).
- **`install()` inside the block** starts the kernels' counts again; install before the profile.
- **One profile at a time.** A second `profile()` while one runs raises `RuntimeError`. The profiler takes the first `sys.monitoring` tool identifier no other tool holds, trying the two Python leaves unnamed first, so it runs beside a debugger, coverage, or `cProfile`.
- **`restart_events()` is called on starting**, so that sites switched off by an earlier profile are seen again. It also switches back on the sites other tools had switched off; they switch them off again at their next call.

## Related work

The profiler is built on [PEP 669](#ref-1), whose aim is monitoring at low cost: events can be switched off per place, and a tool pays only for the events it keeps. The design follows that: everything that is not NumPy's is switched off at its first call.

General profilers, `cProfile` among them, answer where a program's time goes by function. They do not answer the question here, which is what NumPy was asked to do: element types, sizes and layouts, and why a call missed a kernel. The usage counts of [python-api-inspect](https://github.com/scientific-python/python-api-inspect), considered in [workloads-design.md](workloads-design.md#considered-and-not-proposed), count calls in published code statically and have no arguments at all.

## What changed in the building

This document was written with the code, and describes what was built. Three things were tried and replaced during the building, and are described above where they matter: a ring of recent outcomes, which lost the first outcome of calls that make many hooked calls inside NumPy; passes with no place, which `hk_pass` now gives its own; and the lane's pass counted as final, which reported every large `np.arctan2` call as left to NumPy once the arctan2 loop's hook was added, and which `hk_pass_through` replaced.

## References

<a id="ref-1"></a>[1] Mark Shannon. 2021. *PEP 669 – Low Impact Monitoring for CPython*. Python Enhancement Proposal, Final, Python 3.12. <https://peps.python.org/pep-0669/>

The source for what `sys.monitoring` reports, its events' arguments (the callable and the first argument of a call), `DISABLE` and `restart_events()`, and that C_RETURN and C_RAISE are raised only where CALL is monitored.
