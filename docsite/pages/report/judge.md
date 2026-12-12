<p class="lede">The kernels in this project are several hundred lines of assembly each, written by a coding agent, and no person has reviewed them line by line. That is only defensible if something else stands between a subtly wrong kernel and a user's data. That something is a command-line tool called the judge, and it is the most important piece of the project.</p>

The judge takes one kernel and answers two questions. **Is it correct?** Does it return what NumPy returns on every input that can be thrown at it, without touching memory it does not own? That is an automatic pass or fail. **Is it faster?** By how much, compared with naive C and with NumPy, and is the difference real or noise? That is a measurement with an interval around it.

An agent runs the judge after every edit. So the correctness side has to be strict enough that passing means something, and the timing side has to know the limits of its own precision, because an agent told to make a number go up will happily climb noise.

Its design is in [docs/judge-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/judge-design.md).

## What the judge is given

Each kernel comes with a small Python file that states its contract: how to call it, and what the right answer is.

```python
import numpy as np
from judge.spec import In, Kernel, Size

def oracle(x):
    """Index of the maximum, as NumPy defines it."""
    return np.argmax(x)

KERNEL = Kernel(
    name="argmax_f32",
    returns="i64",
    args=[In("x", "f32"), Size("n")],
    oracle=oracle,
    min_n=1,  # np.argmax raises on empty input; the kernel is never called with n = 0
)
```

The **oracle** is the key idea. Correctness is not defined by a written description of what `argmax` should do with NaNs and ties. It is defined by calling NumPy. Whatever NumPy returns for an input is, by definition, the right answer for that input, including every corner case nobody thought to write down.

A kernel that writes a variable amount of output declares that too:

```python
KERNEL = Kernel(
    name="compress_f32",
    returns="usize",   # number of elements written
    args=[
        In("x", "f32"),
        In("mask", "bool"),
        Out("out", "f32", capacity="n", used="return", scratch=True),
        Size("n"),
    ],
    oracle=lambda x, mask: x[mask],
)
```

From the signature the judge generates the C glue to call the kernel. The author of a kernel never writes test code, and so cannot write test code that is too kind.

```mermaid What the judge's check and compare commands do with a kernel. Each stage runs only if the one before passed.
flowchart TD
  src["kernel.s"] --> lint["<b>Lint</b><br/>no calls, no system calls,<br/>no writable data,<br/>no reserved registers,<br/>the stack a page at a time"]
  lint --> build["<b>Build</b><br/>assemble the kernel,<br/>compile naive.c"]
  build --> correct["<b>Correctness</b><br/>thousands of generated cases,<br/>each on guarded memory,<br/>against the NumPy oracle"]
  correct --> time["<b>Timing</b><br/>interleaved samples per size,<br/>bootstrap interval"]
  time --> verdict["significantly faster /<br/>no significant difference /<br/>significantly slower"]
  lint -.->|"fail"| stop["FAIL<br/>first failure only,<br/>with a command to rerun it"]
  build -.->|"fail"| stop
  correct -.->|"fail"| stop
  class correct,verdict hot
  class stop bad
```

## Lint: a kernel is a pure function

Before anything runs, the source is checked against a few static rules. A kernel may not call another function, make a system call, declare writable data, export any symbol but itself, or use the one register the platform reserves. These rules make a kernel a **pure leaf function** over the buffers it is given: it cannot have side effects, keep state between calls, or reach anything outside its arguments. Everything the later stages test is then everything the kernel can do.

One rule is about the stack. A thread's stack ends in a guard page that is never mapped, so that a stack that grows too far faults. A kernel that keeps tables on the stack and lowers its stack pointer by the whole frame at once can make its first store below that page, in whatever memory lies beyond, without a fault. So a frame larger than a page must be lowered one page at a time, with a store into each page before the next, as a compiler's stack-clash protection does for C. Running the kernel cannot show this, since the judge's thread has plenty of stack, so the judge disassembles the assembled kernel and follows the stack pointer along every path. A kernel that ships as C is kept to the rule by its compiler: Apple's clang probes a large frame without being asked, and on Linux the judge and the package compile C with `-fstack-clash-protection`. The judge checks that it does, by reading the assembly the compiler prints for the C and following the stack pointer through that the same way, jump tables and Apple's probe call included. A change a lint rule requires is kept when it is not slower; it does not have to be faster.

## Generating the inputs

A vector kernel has more ways to be wrong than a scalar loop. It can be right for lengths that are a multiple of its block size and wrong for the rest. It can be right in three of its four lanes. It can be right until the interesting element lands on a block boundary. The cases are built to hit all of these on purpose, and every one comes from a fixed seed so that a failure can be reproduced exactly.

| Dimension | What is tried | What it catches |
|---|---|---|
| **Size** | Every length from the minimum to 65, then every power of two from 128 to 4,194,304 with the lengths one below and one above it, and five lengths far from any power, from 200,003 to 3,000,001 | Leftover handling; block boundaries; paths that only exist for long arrays |
| **Values** | Random; all equal; ascending; descending; few distinct values. For floats also NaN, both infinities, both zeros, denormals, extremes. For integers the minimum and maximum. Above 65,536 elements, where arrays are slow to build, random data and one more kind in turn at each length, so that every kind meets the long arrays | Special values and ties |
| **Position** | For lengths up to 65, the one interesting element (the maximum, a NaN, a lone negative zero, the only `True`) is placed at *every* index in turn; for longer arrays at the start, middle and end | A kernel that is right except in one lane of one vector |
| **Placement in memory** | Six arrangements per case: flush against the end of accessible memory, flush against the start, three deliberately misaligned, and one at an odd byte, where no element is aligned to its size | Reads and writes outside the buffer; hidden reliance on alignment |
| **Scalars** | Every combination of scalar arguments the spec lists, such as twelve pairs of bounds for `clip`, and four more drawn at random on every run, from the ordinary to the extremes of each scalar's type; a drawn set is named by its seed so that a failure reruns | A path chosen by a scalar that the default value never takes, and a combination nobody thought to list |
| **NaN bits** | On every float input by default (opt-out only where NumPy has no single answer): quiet NaNs with a payload, negative NaNs and signalling NaNs, scattered and at each position, one pattern to an array | A kernel that quiets a signalling NaN or drops a payload, which `np.nan`, the only NaN otherwise made, never shows |
| **Dirty masks** | On every `bool` input: bytes from 2 to 255 (including 2, 128, 255 and drawn bytes), scattered, everywhere, and at each position | A kernel that adds mask bytes or tests only bit 0 instead of `!= 0` (or declining cleanly) |
| **Aliased output** | Where a spec declares `Out(..., alias="x")` for the architecture: both `x` and `out` point at the same writable guarded buffer (`alias=true`) | A kernel that clobbers unread input elements when called in place (`out=x`) |
| **Edges** | For a kernel whose answer changes at values the scalars give, such as a histogram's bin edges or `clip`'s bounds: data on those values and up to four floating-point steps either side, in every scalar set | A wrong rule for an element on or next to an edge, which random data almost never reaches |
| **Above a size cap** | For a kernel whose full sweep stops at a size, such as `interp` at 65,537 sample points: a thin sweep above it, either side of each power of two up to 4,194,305 and at the lengths far from a power, compared as any other case | A large-array path that gives a wrong value |
| **Outside the domain** | For an input a caller can send outside what the spec prepares, such as an unsorted array to a search: the data as generated, at every length up to 17 and either side of each power of two, checked for memory safety and not compared | A kernel that stays inside its buffers only because the data are sorted |
| **Fresh cases** | 400 more, from a new random seed on every run; the seed is printed | A kernel fitted to the fixed cases |

For `argmax_f32` that comes to 20,696 cases, and they run in about five seconds. The naive C reference is put through the same cases: if the reference were wrong, every speed comparison against it would be meaningless.

## Memory safety, by construction

This is the part of the judge that makes hand-written assembly acceptable at all. A kernel that reads sixteen bytes past the end of an array returns the right answer and passes every comparison. It will also, one day, crash someone's program, when their array happens to end at the edge of the memory the process owns.

So the judge does not hope to notice. It arranges for the mistake to be fatal every time. Kernel arguments are not ordinary allocations. Each one is placed in an **arena**: a run of normal memory pages with a page on each side that the process is forbidden to touch. A buffer is positioned so that its last byte is the last accessible byte, and in a second arrangement so that its first byte is the first accessible one. Any access outside the buffer, in either direction, by even one byte, is a hardware fault and the check fails.

<figure class="widget">
<div data-widget="lanes" data-n="37" data-mode="tail"></div>
<figcaption>The same figure as in the previous chapter, as the judge sees it. With the array pressed against an inaccessible page, "read past the end" is no longer a harmless shortcut: the first over-long load faults. The other two strategies never leave the buffer.</figcaption>
</figure>

Three further rules are enforced the same way:

- **Inputs are read-only.** For the duration of the call, input buffers are mapped without write permission. A kernel that scribbles on its input faults.
- **Output beyond what was reported is checked.** If a kernel says it wrote *k* elements, the rest of the output buffer must still hold the pattern the judge filled it with.
- **Each kernel runs in its own process.** A crash is caught, reported with the case that caused it, and counted as a failure.

::: aside The one relaxation: scratch output
The fast way to do `x[mask]` stores more than it keeps: every block is written whole, and the write position then advances only by the number of selected elements, so the surplus is overwritten by the next store. The last store leaves a few stray elements just past the result. A spec can permit this for one buffer by declaring it `scratch=True`. The kernel may then write anywhere inside the buffer's capacity, and only the reported elements are compared with NumPy. Writing one byte past the capacity is still a fault.

The same declaration lends a kernel working memory. A capacity can be a multiple of `n` (`capacity=Times(3)`), and the stable `argsort` kernels report `n` indices at the start of such a buffer and move their elements about in the rest of it.

This has a price, paid in the binding: the buffer has to be large enough for all `n` elements, the user must only ever be handed the reported part, and a scratch kernel can never be run on a buffer the user owns. [Chapter 7]([[ root ]]report/delivery/#scratch-output-and-the-cost-of-allocation) picks that up.
:::

### The register check

Assembly can damage its caller in a way no output comparison sees. By convention a function may freely overwrite some registers and must leave others exactly as it found them. A kernel that breaks this returns the right answer and corrupts a variable in whatever called it, sometimes.

The judge calls every kernel through a small wrapper that fills every register the kernel must preserve with known values, makes the call, and verifies them afterwards, along with the stack pointer. This wrapper is the only architecture-specific code in the judge.

## Exact, or within a stated bound

Each kernel declares how its output is compared with NumPy's.

**Exact** is the default: the output bytes must equal NumPy's bytes. Not "close", and not "equal as numbers": `-0.0` and `+0.0` compare equal as numbers and are different bytes, and two NaNs with different payloads are different bytes. Fifty-eight of the package's 60 kernels are exact, and so are all eighty-one fused kernels of the lazy layer's prototype. For anything that selects, searches, counts, copies or compares, exactness costs nothing and a tolerance would only hide bugs.

**Tolerance** exists for the two float `cumsum` kernels, which regroup additions and so cannot be bit-identical. The natural unit is the **ulp** (unit in the last place): the gap between adjacent floating-point numbers at a given magnitude. Stating the bound in ulps makes one rule work for float32 and float64 alike.

The subtle part is: an ulp *of what?* The obvious choice is the size of the result. That is wrong for a running sum. If large terms cancel, the result is small but still carries the rounding error of the large terms, in NumPy's output as much as in a kernel's. Measured in ulps of a result that has cancelled to nearly zero, two equally accurate sums can differ by millions of units.

The standard error bound for summing in any order scales with the number of terms and the sum of their magnitudes. So the judge allows element $i$ of a running sum an error of

$$\lvert s_i - \hat{s}_i \rvert \;\le\; 4\,\operatorname{ulp}\!\Big( (i+1) \sum_{j \le i} \lvert x_j \rvert \Big),$$

where $\hat{s}_i$ is NumPy's value. NaNs and infinities get no tolerance at all: they must appear in exactly the positions where NumPy has them. The bound is the honest one, and it has a cost: for float32 arrays from about 16,384 elements it grows wide enough that, on random data, the check would no longer notice a single skipped element.

So the judge also feeds the sums data on which order costs nothing: whole numbers small enough that every sum of them, in any order, is exact (below $2^{24}$ for float32). Every correct kernel gives NumPy's bits there, and the spec asks for an exact comparison on that class, at every size up to four million elements. A running sum that drops one element anywhere fails it.

## When it fails

Output is written for an agent to act on: one failure, and exactly how to see it again.

```text
FAIL argmax_f32 (arm64): wrong result
  wrong return value
  case:     n=2 arr=mid2 seed=1 x=nan_at@1
  expected: 1
  got:      0
  rerun:    uv run judge check argmax_f32 --case 'n=2 arr=mid2 seed=1 x=nan_at@1'
```

The case line is the recipe for the input: two elements, placed at a deliberately misaligned address, random data with a NaN at index 1. The category at the top is one of six: `lint`, `build`, `wrong result`, `memory safety`, `calling convention` or `crash`.

## Deciding what "faster" means

Timing is where agent-driven optimisation usually goes wrong. Run the same binary twice and the times differ by a percent or two. An agent that keeps every edit that came out ahead will accept, over a hundred attempts, dozens of changes that did nothing, and the final kernel will be a pile of superstition.

The judge's method is built around that problem.

- **Everything is timed inside C.** The kernel and the naive reference are called in a loop through a function pointer, so the measurement is the loop and not the cost of getting there.
- **Eleven sizes**, each four times the last, from 16 elements to 16,777,216: from data that fits in the fastest cache to data far larger than any.
- **Calibrated repeats.** For each size the repeat count is set so that one sample takes at least 1 ms.
- **Three hundred samples per contender per size**, fewer where a single call is longer than a sample. The figures in this report were taken with the earlier setting, 30 samples of 10 ms, on a machine with nothing else running. Short samples came with the second architecture: on a desktop machine, memory traffic from other cores arrives in bursts of a few milliseconds, a 10 ms sample nearly always catches part of one, and the median of 30 such samples moved by up to 16% for arrays larger than a core's own cache. A 1 ms sample is either clear of the bursts or inside one, and the median of 300 is the undisturbed time.
- **Interleaved.** The samples alternate between the contenders, so sample *i* of each was taken at nearly the same moment. Slow drift in the machine (temperature, another process waking up) then hits both.
- **A pool of inputs at small sizes.** The loop cycles through different inputs, so a branch predictor cannot memorise one and make branchy code look better than it is.
- **Fresh inputs for NumPy where it branches.** The pool fits the fastest cache, so it is small: one input from 4,096 elements. For the 19 kernels whose NumPy routine branches on the data, such as `np.searchsorted`, `x[mask]` and the stable `argsort`, NumPy is timed on fresh inputs of its own, up to 8 MB or 1,024 of them, since on the small pool the processor learns NumPy's branches: `np.searchsorted` with 64 needles looked up to 3.8 times faster there than on data it had not seen. The kernel keeps the small pool ([numpy-pool-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/numpy-pool-design.md)).
- **Performance cores.** The timing thread asks macOS for its highest scheduling class.
- **Placed outputs.** The judge decides where an output buffer sits relative to the inputs, and does not leave it to the allocator. On x86-64 an output a few bytes behind its input, counted within a memory page, stalls the loop, so every timing keeps them clear, and a second table times the bad case on purpose.

The speedup at one size is the ratio of the two median times. Its uncertainty comes from a **paired bootstrap**: draw as many sample indices as there are samples, with replacement, take the medians of *both* contenders at those same indices, form the ratio; repeat 2,000 times; the 2.5th and 97.5th percentiles of those ratios are the 95% interval. Resampling in pairs is what makes interleaving pay off: noise the two contenders shared cancels in each ratio instead of inflating the interval. A speedup is **significant** when its interval excludes 1.0.

<figure class="widget">
<div data-widget="bootstrap"></div>
<figcaption>The judge's decision, simulated. Set a true speedup and a noise level, and watch what 30 interleaved samples and a paired bootstrap make of it. Then repeat the measurement 200 times: a change that does nothing is still called "significantly faster" in a small share of runs, and a real 1% gain is often missed when the machine is noisy.</figcaption>
</figure>

The overall figure for a kernel is the geometric mean of its per-size speedups, $\big(\prod_{k=1}^{11} r_k\big)^{1/11}$, the right average for ratios. Its interval is built from the same resamples: the geometric mean is taken across sizes within each bootstrap draw, and the percentiles are taken of that.

Two more guards:

- **A noise canary and load average.** Before and after the sweep the judge times a small fixed loop and records the one-minute load average, printing the load in the table header and saving it in the report. If the canary drifts by more than 3%, the machine is throttled (Low Power Mode on macOS or power-saving settings on Linux), or the peak load average reaches 2.0, the report carries a warning that the machine was noisy. The numbers are still shown.
- **No thresholds on speed.** The judge reports speedups, intervals and significance. Whether a finished kernel is worth shipping is decided by a person reading the report.

### One edit against the last

During iteration the question is narrower: is this edit faster than the version before it? `judge compare` builds the kernel from the last commit alongside the working copy and times the two against each other, interleaved. It prints one of four verdicts:

```text
RESULT: significantly faster (1.045x, 95% interval 1.038 – 1.052)
RESULT: faster, below keep margin (1.008x, 95% interval 1.004 – 1.012; minimum 1.02x)
RESULT: no significant difference (1.002x, 95% interval 0.998 – 1.004)
RESULT: significantly slower (0.949x, 95% interval 0.943 – 0.956)
```

Only the first lets an edit stay. Requiring both statistical significance and at least `1.02x` overall sits roughly three times above the largest overall drift seen across 40 five-round self-comparisons (0.21% on the Apple M1 Pro, 0.62% on the Intel Core i5-14600KF; 0/40 called significant) and avoids keeping sub-2% micro-edits that add assembly without user-visible gain.

The earlier tables in this report were each taken in one process. `compare` now takes five rounds and `run` / `bench` take three rounds by default (configurable with `--rounds 1`..`10`), each in a process of its own, and build their intervals from how much the rounds differ. Two builds of the same source are loaded at different addresses, which can cost one of them a mispredicted branch per call; within one process that offset is the same in every sample, so no amount of sampling shows it. A new process draws it again.

## Keeping the agent honest

An optimiser pointed at a metric will find the cheap way to move it, if there is one. The judge closes the obvious routes.

- **Two files may change.** During a kernel run the agent may edit that kernel's assembly file and its attempts log, nothing else. The judge checks with git that the spec, the naive reference and the judge itself match the main branch, and refuses to run otherwise. A kernel is found by name in `kernels/` and then in `prototypes/lazy/kernels/`, where the fused kernels of the lazy layer's prototype ([chapter 11]([[ root ]]report/fusion/)) are laid out the same way and locked to the main branch the same way.
- **A person approves the reference.** The spec and `naive.c` are reviewed when a kernel is created, because everything is measured against them.
- **The baseline cannot be weakened.** The C is compiled by the judge with flags it controls; nothing in the kernel directory can change them.
- **Fresh random cases every run**, so a kernel cannot be fitted to a fixed test set.

## Who judges the judge

A test suite that has never failed proves little. So the judge ships with deliberately broken kernels, each wrong in one known way, and a self-test that passes only if every one is rejected *for the right reason*.

| A fixture kernel that... | Must be caught as |
|---|---|
| Skips the last element when the length is not a multiple of the vector width | wrong result |
| Ignores NaN | wrong result |
| Returns the last of several tied maxima instead of the first | wrong result |
| Is only correct when the buffer is aligned | wrong result |
| Reads one vector past the end of its input | memory safety |
| Writes one element past the output it reported | memory safety |
| Writes one element past the capacity of a scratch buffer | memory safety |
| Writes to an input | memory safety |
| Hard-codes the default value of a scalar argument | wrong result, in another scalar set |
| Is right for every scalar value the spec lists and wrong for larger ones | wrong result, in a drawn scalar set |
| Reads one byte past an input whose length is a scalar argument | memory safety |
| Is right on a sorted array and reads past its end when it is not sorted | memory safety, on unsorted input |
| Leaves one element out of a large float32 running sum, within the tolerance | wrong result, on whole numbers compared exactly |
| Copies through an addition of `-0.0`, which quiets a signalling NaN and changes nothing else | wrong result, on signalling NaNs |
| Writes every NaN as the default one | wrong result, on NaNs with a payload or a sign |
| Declines on a clean mask byte outside its spec's `declines` predicate | wrong result |
| Writes past its output buffer and then declines | memory safety |
| Tests only the low bit of a mask byte | wrong result, on dirty mask bytes |
| Clobbers unread elements when `out == x` | wrong result, on an `alias=true` case |
| Overwrites a register it must preserve | calling convention |
| Uses the register the platform reserves | lint |
| Lowers its stack pointer two pages at once before it first touches the stack | lint |
| Ships as C with eight pages of stack, compiled without the compiler's stack probe | lint |
| Is correct but slower than naive C | reported as significantly slower |

The self-test is the gate for any change to the judge, and it runs in continuous integration on every pull request that changes more than documentation.

## What the judge had to learn

The judge was designed around two toy kernels and then met twenty real ones. Each of these exists because a real kernel could not be expressed, or was wrongly passed, without it:

- **Scalar sets.** The first version tested one value per scalar argument. For `clip` that meant one pair of bounds, which exercised one of the kernel's three paths and hid the fact that the reference loop disagreed with NumPy for reversed bounds. A spec now lists named combinations (twelve for `clip`, sixteen bin counts and ranges for `histogram`), each checked on kernel and reference alike.
- **A scale for tolerances**, as described above, after a correct regrouped `cumsum` failed by millions of ulps of a cancelled result.
- **Exact data for a tolerance.** The scaled bound let a float32 running sum with one element missing pass from about 16,384 elements, as fuzzing outside the judge showed. Whole numbers whose every sum is exact are now compared bit for bit, at every size.
- **Data on the scalars' edges.** Nothing placed elements on a histogram's bin edges or next to `clip`'s bounds, and a `histogram` bug for ranges at the top of float64 passed every case. A spec can now say where its edges are; the judge places data on them and a few steps either side in every scalar set, and the old kernel fails on four elements.
- **Drawn scalar sets.** The `histogram` bug at the top of float64 was found in review by drawing ranges at random, not by any listed set. Each spec with scalars now has a function that draws one combination inside its domain, and the judge checks four of them on every run beside the listed ones: ranges near the largest float64 and among the denormals, thousands of bins, needle counts and widths no list names.
- **NaNs other than `np.nan`.** The `clip` kernels are built around noticing a signalling NaN, and the running maxima promise to carry a NaN's payload and sign, yet every NaN the judge made was the default one. A spec can now ask for NaNs with a payload, negative NaNs and signalling NaNs; sixteen kernels do, and all of them keep NumPy's bits on ARM64.
- **A lone negative zero** as a value class, after a `clip` kernel whose repair path stored nothing was found to pass every case, because no case reached that path and then continued.
- **Inputs that must be sorted**, fixed-size buffers, buffers sized by a scalar, and buffers modified in place.
- **Every kind of data at the long lengths.** Above 65,536 elements the judge used to try random data and one kind of special value at the ends only, and only either side of a power of two, so a path that starts at a million elements never met ties, NaN in the middle of the array, or a length like 1,500,000. Each length up there now takes one more kind of data in turn, every kind meets one in every scalar set, a special value is also placed in the middle, and five lengths far from a power of two are tried.
- **Values drawn from another argument.** A search answers differently on its two sides only for a needle equal to an element, and random needles never equal one. Such needles came only from small inputs, and a search that compared the wrong way on its path for arrays of a million elements or more passed every case. A spec can now say that the needles are drawn from the array; the judge then draws them, from an array with repeated values, at every size and with every needle count.
- **Inputs outside the domain.** A search's spec sorts its array, so the judge ran the search kernels on sorted data only. A caller can pass an unsorted one, which NumPy does not check, and the kernel must then stay inside its buffers whatever it returns. That held by construction and by a one-off run outside the judge. A spec can now say that an input is also to be tried without being sorted; the judge then runs the kernel on it as generated, at every size where it changes path and with every needle count, and checks memory safety and the registers, not the result.
- **The stack, a page at a time.** The `bincount` kernels lowered their stack pointer by up to 33 KB at once and cleared their tables from the bottom up, so on a thread with less stack left the first store could pass over the guard page. No run could show it. A rule of the lint now follows the stack pointer through the disassembled kernel and refuses a frame lowered more than a page past the last address touched, and the kernels it flagged lower theirs a page at a time. The kernels that ship as C were left to their compiler at first, since the rule misread compiled code: a `switch` compiled to a jump table seemed to jump back into the probing loop, and Apple's probe is a call the rule did not know. It now reads the compiler's own listing, where both are named, and holds them to the rule as well.
- **A second length.** `np.searchsorted(a, v)` has two lengths that have nothing to do with each other, and the judge had one. The first search kernels were therefore written and judged with as many needles as elements, a shape no real call has, and could not be installed. An input may now take its length from a scalar argument, and the spec lists the needle counts that matter: none, one, and the counts either side of every group width the kernel works in.

It still has blind spots: scalar combinations no list names and no run has drawn yet, input densities between the ones it times, a single repeated input at large sizes. They are listed with their consequences in [chapter 8]([[ root ]]report/results/#what-the-judge-does-not-see), because a tool like this is only trustworthy if you know where it is not looking.
