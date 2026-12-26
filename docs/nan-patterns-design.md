# NaNs of several bit patterns in the judge: design

[Issue 419](https://github.com/sofeikov/hotkernels/issues/419), split from [issue 11](https://github.com/sofeikov/hotkernels/issues/11) (gap 3).

## What is missing

Every NaN the judge generated was `np.nan`: positive, quiet, with no payload. Several kernels' designs claim NumPy's bits on other NaNs, and nothing tested the claim:

- **`clip`.** The ARM64 kernels' fast paths depend on the floating-point status register to notice a signalling NaN and redo the array exactly ([clip-in-place-design.md](clip-in-place-design.md), "What the kernels do in place"). No case held one.
- **The running and reduced maxima and minima** (`cummax_f64`, `cumfmax_f64`, `maximum_reduce_f64`, `minimum_reduce_f64` and the four `fmax`/`fmin` reductions). Their specs define a domain of one NaN pattern per array and no signalling NaN, and claim that on it every correct kernel gives NumPy's NaN "sign and payload included". With only `np.nan` generated, a kernel that wrote every NaN as `np.nan` passed. [fmax-references-design.md](fmax-references-design.md) lists a class with payloads as work left out.
- **The kernels that move elements without computing on them** (`where_f32`, `where_f64`, `compress_f32`, `compress_f64`, `maskfill_f32`, `maskfill_f64`). Their specs and the user's pages say the output has the bits of the element it was taken from, "so a NaN keeps its payload". A kernel that copied through an arithmetic instruction, which quiets a signalling NaN, passed.

## The difficulty, and the way round it

The comparison in exact mode is of bytes, so a NaN class is a claim about bits. For most operations NumPy does not pin down which NaN comes out:

- IEEE 754 says an operation on a signalling NaN signals the invalid operation exception and delivers a quiet NaN, and that a result NaN *should* carry the payload of one of its NaN operands, without saying which ([[1]](#ref-1), §6.2 and §6.2.3). Which operand is first in NumPy's loop is its compiler's choice, as [the fusion report](../docsite/pages/report/fusion.md) found for the lazy layer.
- Whether a kernel must reproduce such bits where NumPy's builds disagree is [issue 272](https://github.com/sofeikov/hotkernels/issues/272), which is open. Giving every float kernel these classes would decide it, by failing kernels whose results are right as numbers.

So **a spec opts in**, per input, as a tolerance spec opts into `exact_on`: the classes are tried only where the spec says the kernel's design promises NumPy's bits on them, and the comparison stays byte for byte. Issue 272 is not decided here.

## Proposed

### The classes

Three patterns, each with a scattered class and a positional one, as `nan_some` and `nan_at` are for `np.nan`:

| Pattern | Bits (float64; float32 alike at its width) | Scattered class | Positional class |
|---|---|---|---|
| `payload` | positive, quiet, a nonzero payload drawn at random | `nan_payload_some` | `nan_payload_at` |
| `negative` | `-np.nan`: sign set, quiet, no payload | `nan_negative_some` | `nan_negative_at` |
| `signalling` | positive, quiet bit clear, a nonzero payload drawn at random | `nan_signalling_some` | `nan_signalling_at` |

- **One pattern to an array.** Every NaN of one array has the same bits, drawn once from the case's seed. The maxima's domains are "one NaN pattern per array"; a class that mixed patterns would be outside them, and these kernels could not opt in. Arrays that mix patterns stay outside the judge, as their binding sends them to NumPy.
- **The payload is drawn per case**, from the generator every class draws from, so a failure reruns from its description and different cases see different payloads.
- **Each pattern changes one thing from `np.nan`.** A kernel that drops the payload fails `payload` and passes `negative`; one that drops the sign fails the reverse; one that quiets fails `signalling` alone. The failure names what is wrong.
- **The bits are written through an unsigned view.** A float32 signalling NaN that passed through a Python float would come back quiet, since a conversion between formats is an operation and delivers a quiet NaN ([[1]](#ref-1), §6.2).

### The opt-in

```python
In("x", "f64", nan_patterns=NAN_PATTERNS)                    # all three
In("x", "f64", prepare=fn, nan_patterns=(NAN_PAYLOAD, NAN_NEGATIVE))
InOut("x", "f32", nan_patterns=NAN_PATTERNS)
```

`nan_patterns` names patterns, not classes: a pattern's two classes come together. The spec format refuses it on an input that is not floating-point, and any name not in `NAN_PATTERNS`. The classes reach an input only through it: `judge.cases.classes`, which gives every argument of a type its classes and which `delivery check` builds its own cases from, leaves them out.

Once an input has them they are ordinary classes: tried at every size, every index up to 65, in the pairings of a two-input kernel, in turn above 65,536 elements, in every scalar set, and among the fresh cases.

### No comparison by pattern class

Issue 419 offered a second option, comparing NaNs as equal when they are of the same class (quiet or signalling, say) rather than the same bits. It is not built. Every kernel that opts in passes byte for byte, so nothing needs it, and a mode that accepts other NaNs than NumPy's is a decision on issue 272 that should be taken there. A kernel that one day needs it is a finding for that issue.

### The judge's own output

- **A float return value is read from its bits.** The worker decoded an `f32` return through a Python float, which quiets a signalling NaN. It now reinterprets the register's bits as the type, as it does for output buffers.
- **A NaN in a failure is shown with its bits**, `expected: nan (0x7ff3...)`, `got: nan (0x7ffb...)`. Every NaN prints as `nan`, which says nothing when the bits are what differed.

## Which kernels opt in

The kernels whose own specs or design documents claim NumPy's bits on one of these patterns. A kernel takes a pattern only where its domain includes it.

| Kernel | Patterns | Why |
|---|---|---|
| `clip_f32`, `clip_f64` | all three | NumPy's clip passes a NaN through as it is, signalling or not; the ARM64 kernels detect a signalling NaN and redo the array ([clip-in-place-design.md](clip-in-place-design.md)) |
| `where_f32`, `where_f64` (`a`, `b`) | all three | The elements are moved and never computed with |
| `compress_f32`, `compress_f64` | all three | As `where` |
| `maskfill_f32`, `maskfill_f64` | all three | The elements the mask leaves keep their bits (on ARM64 they were written back when this was designed; since [issue 674](https://github.com/sofeikov/hotkernels/issues/674) they are not written) |
| `cummax_f64`, `cumfmax_f64` | `payload`, `negative` | The spec claims NumPy's NaN, sign and payload, on its domain of one NaN pattern; a signalling NaN is outside the domain |
| `maximum_reduce_f64`, `minimum_reduce_f64` | `payload`, `negative` | As `cummax_f64`. On x86-64 their domain since holds NumPy's default NaN only, which their `prepare` makes of every NaN ([Results on x86-64](#results-on-x86-64)) |
| `fmax_reduce_f32`, `fmax_reduce_f64`, `fmin_reduce_f32`, `fmin_reduce_f64` | `payload`, `negative` | The result of an all-NaN run is that NaN; the domain has one pattern when all are NaN and no signalling NaN |

Left out, with the reason:

- **Kernels that compute with their elements** (`sum`, `cumsum`, `nanmean`, the bottleneck reductions, `interp`, `atan2`, `histogram`, the searches and `argmax`): their specs claim nothing about NaN bits beyond what `np.nan` already tests, and for the arithmetic ones which NaN propagates is issue 272's question.
- **Kernels that already make such NaNs** with classes of their own: `argsort_f64`, `nanmean_f64` and `nanvar_f64` mix NaNs of several signs, payloads and quietness in one array, and `atan2_f64` tries random bit patterns.

## Testing the judge

- **A fixture that is caught only by the new classes.** `compress_f32`'s spec opts into all three patterns. Two broken variants, on both architectures, are right on every general class and wrong on the new ones: `quiets_signalling` copies each element through an add of `-0.0`, which leaves every number and every quiet NaN as it was and sets the quiet bit of a signalling one; `canonical_nan` writes every NaN as `np.nan`. Each must be caught as a wrong result on a case that names one of its classes (`quiets_signalling` on a `nan_signalling_*` class), which shows the classes are tried and compared bit for bit.
- **A step that runs no kernel**, `nan patterns (values)`, builds each class as a kernel receives it, through `build_inputs`, for float32 and float64 at every size the full sweep tries up to 65,536 and at the largest fresh size: every NaN of the class's pattern, one pattern to an array, a positional NaN at its index alone, and a scattered class with some NaN from 64 elements. It also confirms that the classes reach an input only through `nan_patterns`, and that the spec format refuses an unknown pattern and the field on an integer input.

## What it costs

The classes add about a quarter to a third to the fixed cases of a kernel that takes them, most of them positional cases at every index up to 65 elements: `clip_f64` from 57,788 to 78,194, `fmax_reduce_f64` from 21,281 to 26,647, `where_f64` from 50,045 to 66,173. A check of `clip_f64` took 34 seconds on the Apple M1 Pro at a load average near 80. No other kernel's cases change, and nothing is timed differently.

## Results on ARM64

Measured on the Apple M1 Pro, NumPy 2.5.5. `uv run judge check <kernel> --unlocked` passes for all sixteen opted-in kernels: the claims hold.

- **NumPy keeps every pattern through `np.clip`**, signalling ones included: the oracle's output has the input's bits. So does the kernel: the invalid flag a signalling NaN raises sends `clip`'s fast path to the exact one, which copies the NaN as it is.
- **The maxima keep the payload and the sign** on ARM64, kernels and NumPy alike: a running maximum carries the first NaN forward bit for bit, and an all-NaN reduction returns that NaN.

**The kernels left out pass too.** Every other kernel with a float input, 31 of them (`argmax`, `argmin`, `argsort_f64`, `atan2_f64`, `count_nonzero_f64`, `cumsum`, `histogram_f64`, `interp_f64`, the bottleneck and NaN-aware reductions, the searches, `sum`), was checked from a copy of its directory with all three patterns on every float input, nothing of it committed. All 31 pass on ARM64, kernel and naive C: NumPy's ARM64 build and these kernels agree on every one of these NaNs. That does not make them opt in. Their designs promise nothing about these bits, which NumPy's other builds may set differently, so whether they must keep them is [issue 272](https://github.com/sofeikov/hotkernels/issues/272)'s question; the survey is evidence for it, from one machine.

## Results on x86-64

Measured on the Intel Core i5-14600KF, NumPy 2.5.5 running its X86_V3 (AVX2) loops ([issue 460](https://github.com/sofeikov/hotkernels/issues/460)):

```bash
for k in clip_f32 clip_f64 where_f32 where_f64 compress_f32 compress_f64 maskfill_f32 maskfill_f64 cummax_f64 cumfmax_f64 maximum_reduce_f64 minimum_reduce_f64 fmax_reduce_f32 fmax_reduce_f64 fmin_reduce_f32 fmin_reduce_f64; do uv run judge check $k || break; done
```

- **Fourteen pass as specified,** kernel and naive C: `clip`, `where`, `compress` and masked assignment on all three patterns, `cummax_f64`, `cumfmax_f64` and the four `fmax`/`fmin` reductions on a payload and a negative NaN. No x86-64 kernel quiets a signalling NaN or loses a payload.
- **`maximum_reduce_f64` and `minimum_reduce_f64` failed at the reference,** on the first case with a payload: `naive.c` returns the NaN's bits and NumPy here does not. `np.maximum.reduce` and `np.minimum.reduce` on float64 return a NaN of NumPy's own, `0x7ff8000000000000`, when a NaN is among the elements NumPy's vector loop reads, and the NaN's own bits when the first NaN is among the leftovers after it. With NumPy 2.5.5's AVX2 loop (X86_V3) that line falls after x[0] and the next 4 * ((n - 1) // 4) elements: `np.maximum.reduce([nan_payload, 1.0])` is the default NaN, `[1.0, nan_payload]` keeps the payload, and for n of 5 every position gives the default NaN. The rule held on 8,000 random arrays of up to 70,000 elements with one to three NaNs, aligned or not, and on 100,574 runs of `reduceat`. It is NumPy's source: the loop starts its accumulator from x[0] in every lane, and the reduction of the vector (`npyv_reduce_maxn_f64` in `simd/avx2/math.h`) returns the constant `0x7ff8000000000000` if any lane is a NaN; the leftover elements go through a scalar compare that keeps the first NaN it meets. NumPy also has a loop for X86_V4 (AVX-512) machines, eight lanes wide by its source, which moves the line; it was not run.
- **No caller ever saw it.** On x86-64 the binding already sent every `np.maximum.reduceat` and `np.minimum.reduceat` whose result holds a NaN to NumPy (`any_nan_f64` in `hook_method.c`; since [issue 470](https://github.com/sofeikov/hotkernels/issues/470) every call whose array holds a NaN, `reduceat_declines_nan`): on 6,000 calls with NaNs of four patterns the hooked results had NumPy's bits in every one.
- **So the two specs' domain gains that guard on x86-64:** there every NaN of `x` is NumPy's default NaN, which their `prepare` makes of every NaN the judge generates, and on which every rule gives the same bits. On ARM64 the payload and negative classes reach the kernel as before. With that, both pass on x86-64 (27,047 cases each), kernel and naive C, with no change to either.

Reproducing NumPy's rule in `naive.c` and the kernels was not done: the line moves with the loop NumPy picks when it starts, so a reference written for AVX2 would fail on an AVX-512 machine, and nothing a caller gets would change. Narrowing the opt-in on every architecture was not done either, since the ARM64 binding does return the kernel's NaN bits and the classes check them there.

## Documents and files that change

| File | What |
|---|---|
| `judge/cases.py` | The six classes, `nan_bits`, the opt-in in `arg_classes`, their absence from `classes` |
| `judge/spec.py` | `NAN_PATTERNS` and its three names; `nan_patterns` on `In` and `InOut`, and its check |
| `judge/worker.py` | A float return read from its bits; a NaN shown with its bits |
| `judge/selftest.py`, `judge/fixtures/compress_f32/` | The two variants and the values step |
| The sixteen specs above | `nan_patterns`, and the sentence of the docstring that said the judge makes one NaN pattern |
| `docs/judge-design.md`, `kernels/README.md`, `AGENTS.md`, `docsite/pages/report/judge.md` | The field, the classes, the fixture |
| `docs/kernel-findings.md` | The results above |

Nothing a user of the package gets changes: no kernel, binding or installed spec behaves differently. The pull request takes the `no release note` label.

## Out of scope

- [Issue 272](https://github.com/sofeikov/hotkernels/issues/272): whether a kernel must reproduce NaN bits NumPy's builds disagree on.
- Arrays that mix NaN patterns, beyond the classes `argsort_f64`, `nanmean_f64` and `nanvar_f64` have.
- Signalling NaNs for the maxima, which the binding sends to NumPy.

## References

Numbered in the order they are first cited. The title of each was checked against the record its DOI resolves to.

1. <a id="ref-1"></a>IEEE. *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019. <https://doi.org/10.1109/IEEESTD.2019.8766229>. What a NaN's bits mean (§6.2.1: in the binary formats the first bit of the significand tells quiet from signalling), what an operation on one returns (§6.2), and that which payload a result carries is a recommendation, not a rule (§6.2.3).
