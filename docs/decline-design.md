# Kernels that decline: the judge checks every input NumPy can pass

A kernel's spec describes what suits a fast loop over flat buffers. The NumPy call it stands for accepts more: a boolean byte of 2, a signalling NaN, an output that is the input. Today the binding makes up the difference by reading the data before the kernel runs, and sends the call to NumPy when the read finds something the kernel was never checked on. The judge never runs those reads and never times them. This document moves the difference into the kernel and the judge: a spec covers everything NumPy can pass, a kernel may hand back a call it does not serve, and the judge checks both what it serves and what it hands back. It is the design that [issue 273](https://github.com/sofeikov/hotkernels/issues/273) asks for, and it takes all four of that issue's points.

No code is written for it yet. Every figure is quoted from the document or issue named beside it, with the machine it was taken on.

## Summary

- **A spec's domain is what NumPy can pass.** For the kernel's element types and layout the judge generates everything an array can hold: boolean bytes from 2 to 255, NaNs of every bit pattern, and an output that is the input where NumPy allows `out=`. A `prepare` function stays only where NumPy's own answer is undefined, as for a search in an unsorted array.
- **A kernel may decline.** It returns all ones in its integer result register: "not mine, give the call to NumPy". The spec says on which inputs a kernel may decline. The judge checks that it gives NumPy's result everywhere else and declines nowhere else, and `compare` times the test, which runs inside the kernel's own pass.
- **A kernel that writes into the caller's memory accepts everything it is called on.** It cannot decline after writing half the array, so `maskfill` takes any non-zero byte as True, and a kernel is called in place only where its spec says it is right in place.
- **What differs between architectures is declared in the spec, not tested in the binding.** "May decline" lets one architecture's kernel decline where the other's never does, and a capability such as "right in place" can name the architectures that have it. The binding reads that through the same checked copies it already keeps of the hooks (`uv run delivery copies`). It has one rule: call the kernel, and pass the call on when the kernel declines.
- **Three things improve:** a race in `x[mask]` that can write outside a buffer on ARM64 goes, because the check and the use become one read; the cost of every check becomes something `compare` sees; and about a dozen reads in the binding, several written twice, go.
- **It does not settle [issue 272](https://github.com/sofeikov/hotkernels/issues/272).** Inputs on which NumPy has no single answer, such as the sign of a zero maximum, stay as they are until that issue is decided. Either answer to it fits this mechanism ([How it goes with issue 272](#how-it-goes-with-issue-272)).

## The problem

### The binding reads the data first

Each of these is a pass the binding makes over the caller's data before the kernel runs. None is in the judge's sight.

| What the kernel's spec leaves out | What the binding does | Where |
|---|---|---|
| A mask byte other than 0 or 1 (`compress_*`, `nonzero_bool`, `nonzero_from_bool`, `nonzero_2d_bool`, `maskfill_*`, `where_f64`, `cumsum_bool`, `any_rows_bool`) | Reads the mask, and sends the call to NumPy if any byte is above 1 | `hk_mask_is_clean` at nine call sites in `hook_index.c`, `hook_method.c` and `hook_function.c`; `hk_mask_count_clean`, which counts as it checks |
| A signalling NaN (`fmax_reduce_f64`, `cumfmax_f64` and their siblings) | Reads the whole array ahead of the kernel | `hk_has_signalling_nan` in `binding.h`, `check_ahead` in `hook_method.c` |
| Any NaN, on x86-64 (`maximum_reduce_f64`, `minimum_reduce_f64`) | Reads ahead for a NaN, since NumPy's AVX2 loop then gives its own default NaN | `has_nan_early` in `hook_method.c` |
| A sum that is not finite (`sum_f32`, `sum_f64`) | Runs the kernel, then throws the result away and calls NumPy | `try_sum_f32`, `try_sum_f64` in `hook_function.c` |
| A NaN among the sample points (`interp_f64`) | Reads `xp` first, about 0.13 ns a point, and so takes a call only with at most 64 sample points per query | `hk_has_nan` in `hook_function.c` |
| An output that is the input (`clip_f32`, `clip_f64`) | Copies each 4 KB run to a buffer on the stack and clips the buffer back | `docs/clip-in-place-design.md` |

### What that costs

**The check and the use are two reads, and another thread can write between them.** The binding checks the mask while it holds the interpreter lock, then releases the lock and runs the kernel, which reads the mask again. The binding's own comment above `COMPRESS_BLOCK` in `hook_index.c` says so: "A byte above 1 written after the count is the hazard it was before (issue 8): the check and the kernel read the mask at different times." On ARM64 `compress_f32`, `compress_f64`, `nonzero_bool` and `nonzero_from_bool` advance their write position by the byte's value ([issue 8](https://github.com/sofeikov/hotkernels/issues/8); [kernel-findings.md](kernel-findings.md#what-a-caller-must-know)), so a 2 written by another thread at the wrong moment makes them write past their output. This is the race of a check made at one time and a use made at another, the standard example of which is a file checked by name and then opened by name [[1]](#ref-1). Its remedy is the same here as there: make the check and the use one operation.

**`compare` cannot see the cost.** The keep rule for kernels is "check passes and `compare` reports significantly faster", and `compare` times the kernel alone. A run can keep a change worth 1.001x in the kernel while the read in front of it costs a fifth of the call:

- `x[mask]` and `np.nonzero` from Python kept about two thirds of the kernel's speed: on float64, half selected, 15.8x faster than NumPy from Python against 22.5x for the kernel alone, at 1,048,576 elements on the Apple M1 Pro ([issue 20](https://github.com/sofeikov/hotkernels/issues/20)). With 5% selected, the pass over the mask is 15% to 21% of the call ([issue 482](https://github.com/sofeikov/hotkernels/issues/482)).
- `np.fmax.reduceat` on runs of 256 to 4,096 was 0.61x to 0.80x of NumPy at 262,144 and 1,048,576 elements on the Apple M1 Pro, and 0.8x on runs of 4,096 on the Intel Core i5-14600KF, because of the read for signalling NaNs ([issue 176](https://github.com/sofeikov/hotkernels/issues/176)).
- In-place `np.clip` through the buffer is slower than NumPy from 4 MB of array on the Intel Core i5-14600KF, 0.88x at a million float64 elements, so arrays above 2 MB are left to NumPy ([clip-in-place-design.md](clip-in-place-design.md)).

**The guards are code the judge never runs.** `delivery check` exercises them from Python, so they are tested, but without guard pages and without the judge's value classes. Several are written once per architecture behind `#if defined(__aarch64__)`. And the specs refer back to the binding: `kernels/fmax_reduce_f64/spec.py` defines its domain as "what the binding passes to the kernel for one run" and names functions in `hook_method.c`.

**The binding carries both architectures' limits at once.** The x86-64 `compress`, `nonzero_bool`, `nonzero_from_bool`, `maskfill` and `where` kernels take any non-zero byte as True and stay inside their buffers for any byte, so issue 8 does not arise there ([kernel-findings.md](kernel-findings.md#what-a-caller-must-know)). The binding reads the mask on x86-64 all the same, because the shared spec promises only 0 and 1.

## Where the idea comes from

**Who checks a precondition.** Design by contract makes a precondition the caller's obligation, and the routine may then assume it without checking [[2]](#ref-2). That is how the kernels work now: the spec's domain is the kernel's precondition, and the binding, its caller, checks it. Contract design favours this when the caller can establish the condition cheaply or already knows it. Neither holds here. The condition is a property of every byte of a large array that the caller did not write, and the only pass over those bytes that has to happen anyway is the kernel's. So the condition moves into the routine, which gets a result that means "outside what I serve".

**Handing control back to the general code.** A compiler that specialises code to an assumption keeps a way back to the general code for when the assumption fails. The classic form hands a running activation of optimised code over to unoptimised code on demand [[3]](#ref-3). A declining kernel is the same idea at the size of a call: a fast path that checks its own assumption as it goes and gives the call back to NumPy, the general path, when the assumption fails. One part of that technique is left out on purpose: resuming the general code where the fast path stopped. NumPy cannot be resumed in the middle of a reduction or a selection, so a declined call starts again from the beginning in NumPy. That is acceptable only because a decline is rare: it is for inputs no ordinary program makes, and its cost is the kernel's partial pass plus NumPy's whole one.

**What was decided against:**

- **A kernel that traps on an input it does not serve.** It would turn an input NumPy accepts into a crash.
- **One kernel for every input, at full speed.** For a signalling NaN in `fmax` that means reproducing which NumPy loop ignores it and which does not, by element position ([issue 272](https://github.com/sofeikov/hotkernels/issues/272)). Declining costs a compare per block.
- **Keeping the reads and making them cheaper.** Issue 176 put the best this gives `np.fmax.reduceat` at about 0.7x of NumPy. A read the kernel does not need is still a second pass over the data.

## The design

### 1. A spec's domain is what NumPy can pass

The judge gains value classes for what an array can hold and the current classes never make, and gives them to every argument of the type unless the spec says otherwise:

| Type | New classes | What they hold |
|---|---|---|
| `bool` | `dirty_some`, `dirty_at`, `dirty_all` | Bytes from 2 to 255 among 0 and 1: scattered, at one index, and everywhere. Each array has 2, 128 or 255 or a byte drawn per case, so a kernel that adds bytes, or tests only the low bit, or only the sign bit, fails |
| `f32`, `f64` | The six `nan_patterns` classes, for every float input | A quiet NaN with a payload, a negative NaN, a signalling NaN; one pattern to an array, as now ([NaNs of several bit patterns](judge-design.md#nans-of-several-bit-patterns)). Today a spec opts in with `nan_patterns=`; under this design it opts out, and only for the reason in [How it goes with issue 272](#how-it-goes-with-issue-272) |
| Any output | `alias` | Cases in which the output buffer is an input buffer, where the NumPy call allows `out=` that input. Declared per output: `Out("out", "f64", alias="x")` |

What stays out of the domain:

- **Inputs whose answer NumPy leaves undefined.** `np.searchsorted` on an unsorted array has no right answer to compare with. Such an input keeps its `prepare`, and `unprepared=True` still checks that the kernel stays inside its buffers there ([Inputs outside the domain](judge-design.md#inputs-outside-the-domain)).
- **Inputs that need another layout.** A strided or misaligned array is not a buffer a kernel is given. The binding decides that from the array's flags and shape without reading any data, and keeps doing so.

A `prepare` that stands for a binding read goes. `_no_negative_zero_at_a_zero_maximum` in the `fmax` specs is such a function, but it stands for an input on which NumPy has no single answer, so it waits for issue 272. `_finite_sum` in the `sum` specs becomes a decline ([Example: a sum that is not finite](#example-a-sum-that-is-not-finite)).

**Example: the compress spec, before and after.**

```python
# Before. The docstring says every mask byte is 0 or 1; the judge makes only those.
args=[In("x", "f64", nan_patterns=NAN_PATTERNS), In("mask", "bool"),
      Out("out", "f64", used=USED_RETURN, scratch=True), Size("n")]

# After. The judge also makes masks with bytes from 2 to 255 (dirty_*),
# and every float input gets the NaN patterns without asking.
args=[In("x", "f64"), In("mask", "bool"),
      Out("out", "f64", used=USED_RETURN, scratch=True), Size("n")]
declines=Declines(when=lambda x, mask: bool((mask.view(np.uint8) > 1).any()),
                  why="a mask byte above 1")
```

On x86-64 the kernel takes any non-zero byte as True and never declines, and passes. On ARM64 it fails at once, as `memory safety` on `dirty_*` masks: it writes past its output. It is then changed to decline, or to take the byte as True, whichever `compare` finds cheaper.

### 2. A kernel may decline

**How a kernel says it.** It returns all ones in its integer result register, `rax` on x86-64 and `x0` on ARM64. One rule for every kernel that declares declines:

| The kernel returns | Normal result | Declined |
|---|---|---|
| `usize`, a count | `0` to `n` | `SIZE_MAX`, which no count reaches |
| `i64`, an index | `0` to `n - 1` | `-1` |
| Nothing (`void`) | Changes to `usize`: `0` | `SIZE_MAX` |
| `f32` or `f64` | Changes: the value goes to `Out("result", "f64", capacity=1)` and the kernel returns `usize`, `0` | `SIZE_MAX` |

Only a kernel whose spec declares declines changes its signature. A float result moves to a one-element output because no bit pattern of a float can be reserved: a kernel that moves elements, such as a maximum, can return any input's bits. One alternative is a reserved signalling NaN, since arithmetic never produces one, but a maximum can return an input's signalling NaN, so it was not taken. It is listed under [Open questions](#open-questions).

**How a spec says where.** `Kernel(declines=Declines(when=fn, why=text))`. `fn` takes the case's inputs and scalars, as the oracle does, and returns whether NumPy's call on them is one the kernel may hand back. `why` is printed in a failure.

**What the judge checks.** In every case where `when` is true, the kernel either declines or gives NumPy's result, and both are passes. In every case where `when` is false, a decline fails:

```
FAIL compress_f64 (arm64): wrong result
  declined an input its spec does not let it decline
  case:     n=64 arr=end seed=1 x=random mask=all_true
  rerun:    uv run judge check compress_f64 --case 'n=64 arr=end seed=1 x=random mask=all_true'
```

After a decline the outputs are not compared, since the binding throws them away. Memory safety, the read-only inputs and the registers are checked as in every case, so a kernel that declines after writing past its output still fails.

"May decline" and not "must decline" is deliberate. It lets a kernel on one architecture serve an input that the other architecture's kernel declines, with one spec for both. It also lets a kernel decline at whichever block it notices the input, rather than proving it saw every one.

**What is timed.** `compare` and `run` time the classes they time today, on which no kernel declines, so the test inside the kernel's pass is in every figure. A run of the old kernel against the new one shows what that test costs.

**One rule the judge cannot check:** the decision to decline is made from the same bytes the kernel uses. A kernel that read the mask once to decide and again to select would have the race back. `AGENTS.md` and each kernel's header comment state it, and review checks it.

### 3. A kernel that writes into the caller's memory accepts everything

A decline after the kernel has written into the caller's array leaves that array half changed, and NumPy then runs on the half-changed array. So:

- **An `InOut` buffer and an `alias` output cannot be in a spec that declares declines.** The judge refuses such a spec when it loads it.
- **Such a kernel takes its whole domain.** For `maskfill_f64` and `maskfill_f32` that means any non-zero byte is True. The x86-64 kernels already work that way, and the ARM64 ones change, at about one vector instruction per block by issue 8's estimate.
- **A fresh output is not the caller's memory.** `x[mask]`, `np.nonzero`, `np.where(c, a, b)` and `np.cumsum` of a mask write into an array the binding has just allocated and can throw away, so those kernels may decline.

### 4. What differs between architectures is declared, not tested

With points 1 to 3 the binding has no data to read for any input the judge now generates. What is left to differ between architectures is what each kernel does with those inputs, and the spec says it:

- **A decline is permissive.** The spec says where a kernel *may* decline. The x86-64 `compress_f64` never does, the ARM64 one does on a byte above 1, and both pass the same spec. The binding needs no `#if`: on x86-64 the decline never comes.
- **A capability names its architectures.** Where one architecture's kernel is right in place and the other's is not, the output says so: `Out("out", "f64", alias="x", on=("x86_64",))`. The judge makes `alias` cases on the architectures named and treats the argument as a plain output on the others.
- **The binding's copy of these facts is checked.** Which kernels may decline and which take an aliased output become entries in `KERNELS` in `hooks.py` and `#define`s in the binding, and `uv run delivery copies` compares them with the specs, as it compares the hook table today ([delivery-design.md](delivery-design.md#copies-of-the-bindings-rules)).

This replaces a rule in `AGENTS.md`. Today "a change that removes a caveat or needs a rule changed is not yours to keep", and `docs/delivery-design.md` leaves the screens for in-place `clip` and for mask bytes in force on both platforms "until a person decides otherwise". Under this design a caveat goes when the judge shows it has gone: the input is in the spec's domain and the kernel passes on it.

## Worked examples

### Example: a mask byte of 2 (`x[mask]`, `np.nonzero`)

A caller's mask can hold a 2: `np.frombuffer(b"\x02\x02", dtype=bool)`, or a `uint8` array viewed as `bool` ([issue 8](https://github.com/sofeikov/hotkernels/issues/8)). NumPy takes it as True.

| | Today | Under this design |
|---|---|---|
| Spec | Docstring: every byte is 0 or 1. Classes make only 0 and 1 | `dirty_*` classes; `declines` when a byte is above 1 |
| x86-64 kernel | Takes any non-zero byte as True; nobody checks that | Same kernel, now checked on bytes from 2 to 255; never declines |
| ARM64 kernel | Advances by the byte; writes past the output on a 2 | Declines, or takes the byte as True: a test of the block's bytes it already has in a register |
| Binding, x86-64 | Reads the whole mask first | Reads nothing; counts the True bytes for the result's size, as now, counting non-zero bytes |
| Binding, ARM64 | Reads the whole mask first; a 2 written after the read can make the kernel write past its output | Reads nothing extra; a decline drops the result and passes the call to NumPy |

The binding's code for a block becomes:

```c
const size_t selected = compress_block(kernel, x + done * element, mask + done, at, block);
if (selected == HK_KERNEL_DECLINED) HK_DECLINE(false);   // the kernel saw a byte above 1
if (selected > count - placed) HK_DECLINE(false);          // the mask changed since it was counted
```

The second test is there today and stays: another thread can still change which bytes are True, and that is caught by the count. What goes is the separate read for bytes above 1, and with it the race.

### Example: a signalling NaN in `np.fmax.reduceat`

NumPy's leftover elements go through the C library's `fmax`, which does not ignore a signalling NaN, so NumPy's answer depends on where the signalling NaN falls (`kernels/fmax_reduce_f64/spec.py`). The kernel ignores every NaN.

- **Today:** the binding reads the whole array for signalling NaNs before the first run, and on runs of 256 to 4,096 the call is 0.61x to 0.80x of NumPy on the Apple M1 Pro.
- **Under this design:** `fmax_reduce_f64` declares `declines` on a signalling NaN in `x`. Its result moves to a one-element output. A signalling NaN is a NaN whose quiet bit is clear; finding one is the compare and bit test that `hk_has_signalling_nan` makes today, made on vectors the kernel has already loaded instead of in a pass of its own, and the kernel returns `SIZE_MAX` at the first. The binding drops its read. The runs before a signalling NaN have been reduced for nothing, and NumPy does the whole call; that is the price of a decline, paid only on arrays that hold one.

The negative-zero condition of the same spec is not this case. It is an input on which NumPy's builds give different answers, and stays with its `prepare` until issue 272 is decided.

### Example: a sum that is not finite

`try_sum_f64` already declines in all but name: it runs `sum_f64`, and if the total is not finite it throws it away and calls NumPy, which gives its warning and its NaN's bits. Under this design that becomes the spec's: `declines` when NumPy's sum is not finite, the total goes to a one-element output, and the kernel tests its total once at the end. The `_finite_sum` `prepare` goes, so the judge checks the kernel on arrays with infinities and NaNs, where today it never sees one. The cost is one compare per call.

### Example: `x[mask] = v` must take every byte

`maskfill_f64` writes into the caller's array, so it cannot decline (point 3). The spec gets the `dirty_*` classes and no `declines`. The x86-64 kernel already takes any non-zero byte and passes as it is. The ARM64 kernel computes its store address from the byte and would fail as `memory safety`, so it changes to take the byte as True. Then both architectures' binding drops the read, and `x[mask] = v` makes one pass over the mask instead of two.

### Example: `np.clip(x, lo, hi, out=x)`

The x86-64 clip kernels are probably right in place ([issue 198](https://github.com/sofeikov/hotkernels/issues/198)); the ARM64 ones are not, on a signalling NaN from 96 float64 elements ([clip-in-place-design.md](clip-in-place-design.md)). So the spec declares `Out("out", "f64", alias="x", on=("x86_64",))`. If the x86-64 kernels pass the `alias` cases, the x86-64 binding calls them in place directly: no buffer, no copy, and no 2 MB limit, past which it is NumPy's at 0.88x today. On ARM64 the binding keeps its buffer, which hands the kernel two buffers that do not overlap. That is not a screen: it reads no data to decide, and it calls the kernel with exactly what its spec covers.

### Example: where a guard stays

`interp_f64` searches the sample points `xp`. A binary search reads a few dozen of a million points, so the kernel cannot see a NaN among the rest and cannot decline on one. The binding keeps reading `xp` for NaN and keeps its limit of 64 sample points per query. The rule this example shows: **a kernel can decline only on what it reads.** A guard on data the kernel does not read stays in the binding, and the spec keeps the domain that guard enforces, as `interp_f64`'s `unprepared=_without_nan` does today.

## How it goes with issue 272

Issue 272 asks what a kernel must reproduce where NumPy has no single answer: the sign of a zero maximum, which NaN a reduction returns, the order of equal keys. This design is about inputs on which NumPy does have one answer and the kernel does not give it. The two meet at the inputs NumPy is ambiguous on:

| Input | Has NumPy one answer? | Under this design |
|---|---|---|
| A mask byte above 1 | Yes: True | Decline or accept (point 2, point 3) |
| An output that is the input | Yes | Accept, where the spec says so (point 3) |
| A signalling NaN in `fmax` | Yes, for a given position, but which answer depends on where the element falls | Decline |
| A sum that is not finite | Yes, with a warning | Decline |
| `-0.0` at a zero maximum in `fmax` | No: NumPy's builds differ | Waits for issue 272 |
| A NaN payload in `np.maximum.reduce` on x86-64 | No: AVX2 gives its default NaN, ARM64 keeps the payload | Waits for issue 272 |

Under issue 272's option 1, such inputs are compared as values and need no decline. Under its option 2 they are outside every kernel's domain, and this design gives the place to put that: a decline inside the kernel's pass rather than a read in the binding. Until it is decided, those specs keep their `prepare` and opt out of the NaN pattern classes they cannot meet, and the binding keeps the reads that go with them.

## The binding

- **One shape for every call:** test the array's flags and shape, call the kernel, and pass the call to NumPy if the kernel declined. A decline is counted as a call passed to NumPy, as a binding decline is today, and the profiling trail notes the kernel's.
- **What goes:** `hk_mask_is_clean` at its nine call sites and the checking half of `hk_mask_count_clean`; `hk_has_signalling_nan` and `check_ahead` for the `fmax` family; the finite test after `sum`; the clip buffer on x86-64 if its kernels pass in place; and the `#if defined(__aarch64__)` blocks that exist only because one architecture's kernel needs a guard the other's does not.
- **What stays:** checks that read no data (flags, shapes, overlaps, sizes); the count of True bytes that sizes a selection's result; the lock rules for writers during a call, [issue 56](https://github.com/sofeikov/hotkernels/issues/56) and [issue 70](https://github.com/sofeikov/hotkernels/issues/70), since a concurrent writer is not an input the judge can generate; guards on data the kernel does not read, as for `interp`; and the reads that wait for issue 272.

## Building it

In this order, each a pull request of its own:

1. **The judge.** The `dirty_*` and `alias` classes, the NaN patterns by default with a way to opt out, `Declines`, the return convention in the generated glue, the refusal of `declines` with an `InOut` or `alias` output, and `on=` for a capability. The selftest gains a fixture kernel for each new check: one that declines correctly, one that declines outside its domain, one that writes past its output and then declines, one that is wrong in place. `uv run judge selftest` passes.
2. **The specs, a family at a time.** Each widened spec makes some kernels fail. Those are changed to decline or to accept, on both architectures; the ARM64 work is done on the Mac. Such a change is kept when `check` passes and `compare --against HEAD` does not report it significantly slower, as for a change a lint rule requires, and is logged in `attempts.md`. The spec change itself needs `--unlocked`, as every spec change does.
3. **The binding, as each family passes.** Its read goes, `uv run delivery check` and `uv run delivery copies` pass, and `uv run delivery time` gives the figures from Python on both architectures.
4. **The documents.** `docs/judge-design.md` (the spec format, the classes, the failure), `kernels/README.md`, `AGENTS.md` (the rule on caveats, the rule on one read, the keep rule for a change the domain requires), `docs/delivery-design.md` (the screens left in force), `docs/kernel-findings.md` ("What a caller must know" for each kernel), and the user-facing pages wherever a call is now served that was not.

## What changed in the building

Implemented across seven stacked pull requests for [issue 273](https://github.com/sofeikov/hotkernels/issues/273):

1. **The judge.** Added `Declines`, `HK_KERNEL_DECLINED` (`SIZE_MAX`) in the generated C header and worker, `dirty_*` classes on every `bool` input, `alias` + `on=` on `Out`, and `NAN_PATTERNS` (payload, negative, signalling) enabled by default on every float input (opt-out via `nan_patterns=()` or a subset). The judge refuses `declines` combined with `InOut` or `alias`, and selftest covers clean declines, false declines, out-of-bounds writes before declining, and broken in-place outputs.
2. **Spec–binding consistency (`delivery/copies.py`).** Added `check_specs()` so `uv run delivery copies` verifies `KernelInfo.declines` in `hooks.py` against `spec.declines` and verifies `HK_CLIP_F32_ALIAS` / `HK_CLIP_F64_ALIAS` against `Out(..., alias=..., on=...)` on each architecture.
3. **`clip_f32` and `clip_f64` in place.** Both specs declare `Out("out", ..., alias="x", on=("x86_64",))`; both x86-64 kernels pass the `alias` cases unmodified. The x86-64 binding now runs them directly in place with no copy buffer and no 2 MB size limit; ARM64 keeps its 4 KB stack buffer copy.
4. **`sum_f32` and `sum_f64` non-finite decline.** Both specs drop `_finite_sum`, move the sum to `Out("result", ..., capacity=1)` with `returns="usize"`, and declare `Declines` on non-finite sums; the binding checks `HK_KERNEL_DECLINED` instead of testing `isfinite`.
5. **Mask kernels (`maskfill_*`, `where_*`, `cumsum_bool`, `any_rows_bool`, `compress_*`, `nonzero_*`).** `maskfill_f32`, `maskfill_f64`, `where_f32`, `where_f64`, `cumsum_bool`, `any_rows_bool`, `compress_u8` and `compress_i16` accept any non-zero byte as True on both architectures. `compress_f32`, `compress_f64`, `nonzero_bool`, `nonzero_from_bool` and `nonzero_2d_bool` declare `Declines` on mask bytes above 1 and check loaded mask words in-pass on ARM64 (x86-64 already accepts any non-zero byte). `hk_mask_is_clean` was deleted completely, `hk_mask_count_clean` became `hk_mask_count_nonzero` (counting non-zero bytes for allocation sizing only), and the mask-byte TOCTTOU window on `compress` and `nonzero` is gone.
6. **`fmax`/`fmin`/`maximum`/`minimum` reduce and accumulate kernels.** All eight (`fmax_reduce_f64`, `fmax_reduce_f32`, `fmin_reduce_f64`, `fmin_reduce_f32`, `maximum_reduce_f64`, `minimum_reduce_f64`, `cumfmax_f64`, `cummax_f64`) drop their `nan_patterns` opt-out and declare `Declines` on signalling NaNs, with the six reductions writing to `Out("result", ..., capacity=1)` and all eight returning `size_t`. On ARM64, the six reductions use a hybrid of NEON top-halfword screening for small runs (`n <= 128` for `float64`, `n <= 256` for `float32`, avoiding the ~10 ns cost of two `mrs fpsr` instructions on short `reduceat` runs) and `FPSR.IOC` on entry/exit for larger runs and the two accumulate kernels (adding zero instructions to the main loops while preserving any pre-existing `FPSR.IOC`). On x86-64, `maximum_reduce_f64`, `minimum_reduce_f64` and `cummax_f64` check bit 51 in their existing NaN exit paths (zero loop overhead), and `fmax_reduce_*`, `fmin_reduce_*` and `cumfmax_f64` accumulate `~v & is_nan(v)` branch-free into `ymm15`. `hk_has_signalling_nan`, `has_signalling_nan_f32`, `check_ahead_f32` and the signalling-NaN branch of `check_ahead` were deleted; `fmax_accumulate_left_to_numpy` remains for negative zeros and mixed NaN patterns (waiting for issue 272) and for the 2-D row loops.

### Open questions resolved

- **Float result channel:** Adopted the one-element `Out("result", ..., capacity=1)` with `returns="usize"` for `sum_f32`, `sum_f64` and all six `reduceat` kernels.
- **Timing a declined class in `run`:** Deferred; declined paths are verified by `judge check` and `delivery check` without adding a separate row to `run`.
- **`report()` output:** Unchanged for users; a kernel decline is counted under calls left to NumPy and recorded in the profiling trail.

## Out of scope

- **Writers during the call.** The lock rules of issues 56 and 70 stay. Free-threaded Python ([issue 21](https://github.com/sofeikov/hotkernels/issues/21)) is a separate question.
- **Inputs on which NumPy has no single answer:** [issue 272](https://github.com/sofeikov/hotkernels/issues/272).
- **The fused kernels of the lazy layer** under `prototypes/lazy/kernels/`. They follow when this is built.

## Done when

- `docs/judge-design.md` says how a spec declares a declined input and how the judge checks it.
- Issues 8, 20 and 176 point to this design. All three are closed; each gets a comment.
- No `hk_mask_is_clean` is left in the binding, and the `fmax` family's read for signalling NaNs is gone.

## References

Numbered in the order they are first cited. Each was checked against the record its DOI resolves to.

1. <a id="ref-1"></a>Jinpeng Wei and Calton Pu. 2010. Modeling and preventing TOCTTOU vulnerabilities in Unix-style file systems. *Computers & Security* 29(8), 815–830. <https://doi.org/10.1016/j.cose.2010.09.004>. The race between a check and a use made at different times, in its best-studied setting, the file system. Read it for why such races are exploitable and why the remedy is to make the check and the use one operation.
2. <a id="ref-2"></a>Bertrand Meyer. 1992. Applying "design by contract". *Computer* 25(10), 40–51. <https://doi.org/10.1109/2.161279>. Preconditions as the caller's obligation, which the routine may assume without checking: the arrangement the kernels have now, with the binding as the caller. Read it for when that division of work is right, and so for why it is not right here.
3. <a id="ref-3"></a>Urs Hölzle, Craig Chambers and David Ungar. 1992. Debugging optimized code with dynamic deoptimization. In *Proceedings of the ACM SIGPLAN 1992 Conference on Programming Language Design and Implementation (PLDI '92)*, 32–43. <https://doi.org/10.1145/143095.143114>. Handing a running activation of optimised code over to unoptimised code on demand: the way back from a specialised path to the general one, of which a declining kernel is the coarsest form. Read it for the technique this design leaves out, resuming the general code where the fast path stopped.
