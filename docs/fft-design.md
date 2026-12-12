# Inexact FFT kernels for `np.fft` under `install(inexact=True)`

This answers [issue 507](https://github.com/sofeikov/hotkernels/issues/507). NumPy's `np.fft` module is backed by `pocketfft`, which executes one-dimensional complex transforms as scalar loops and layers Python wrapper overhead on every call. In real workloads such as Astropy's fast Lomb–Scargle periodogram (`np.fft.ifft(temp, axis=0, norm="forward")` on `(frequencies, K)` `complex128` arrays) and audio framing (`np.fft.rfft` on `float64`), `pocketfft` and its surrounding copies account for 20% or more of total runtime.

A faster FFT cannot be bit-identical to `pocketfft` without reproducing its exact factorization, butterfly order, and twiddle generation. Following the precedent of float `cumsum` ([delivery-design.md](delivery-design.md)), `atan2_inexact_f64` ([atan2-design.md](atan2-design.md)), and the four unary float64 math kernels ([lazy-inexact-design.md](lazy-inexact-design.md)), FFT kernels belong under `hotkernels.install(inexact=True)` with a declared norm error bound and explicit marking in `report()`.

This document settles the five design questions raised by the issue — judge correctness standard, architecture strategy, real and `axis=0` batched layouts, hook mechanism, and performance bar — and records what was built in the initial implementation.

## Baseline measurements

Measured on native hardware with NumPy 2.5.5 (`pocketfft`) on one core before any implementation:

| Transform | Apple M1 Pro (ARM64) | Intel Core i5-14600KF (x86-64) |
|---|---|---|
| `np.fft.fft`, 1D `n = 16` | 2.52 µs (157.6 ns/pt) | 2.30 µs (143.6 ns/pt) |
| `np.fft.fft`, 1D `n = 64` | 2.72 µs (42.5 ns/pt) | 2.08 µs (32.4 ns/pt) |
| `np.fft.fft`, 1D `n = 256` | 3.80 µs (14.9 ns/pt) | 3.02 µs (11.8 ns/pt) |
| `np.fft.fft`, 1D `n = 1,024` | 7.75 µs (7.57 ns/pt) | 6.48 µs (6.33 ns/pt) |
| `np.fft.fft`, 1D `n = 4,096` | 27.07 µs (6.61 ns/pt) | 21.25 µs (5.19 ns/pt) |
| `np.fft.fft`, 1D `n = 16,384` | 138.2 µs (8.44 ns/pt) | 153.5 µs (9.37 ns/pt) |
| `np.fft.fft`, 1D `n = 65,536` | 643.2 µs (9.81 ns/pt) | 722.6 µs (11.03 ns/pt) |
| `np.fft.fft`, 1D `n = 262,144` | 4,190 µs (15.98 ns/pt) | 3,475 µs (13.26 ns/pt) |
| `np.fft.fft`, 1D `n = 1,048,576` | 19,395 µs (18.50 ns/pt) | 18,995 µs (18.11 ns/pt) |
| `np.fft.rfft`, 1D `n = 1,024` | 5.74 µs (5.61 ns/pt) | 4.51 µs (4.41 ns/pt) |
| `np.fft.rfft`, 1D `n = 65,536` | 314.4 µs (4.80 ns/pt) | 244.6 µs (3.73 ns/pt) |
| `np.fft.ifft(x, axis=0, norm="forward")`, `(4096, 8)` | 153.8 µs (4.69 ns/pt) | 113.3 µs (3.46 ns/pt) |
| `np.fft.ifft(x, axis=0, norm="forward")`, `(16384, 8)` | 782.2 µs (5.97 ns/pt) | 716.3 µs (5.47 ns/pt) |
| `np.fft.ifft(x, axis=0, norm="forward")`, `(65536, 4)` | 2,036 µs (7.77 ns/pt) | 1,552 µs (5.92 ns/pt) |

Three bottlenecks stand out:

1. **Per-call wrapper overhead at small sizes.** `n = 16` and `n = 64` spend over 2 µs in Python dispatch and `pocketfft_umath` setup, dwarfing the arithmetic.
2. **Scalar 1D butterflies.** NumPy's `pocketfft` runs 1D transforms without SIMD vectorization across butterflies; a radix-4 NEON or AVX2+FMA loop performs two complex128 butterflies per vector iteration with fused multiply-adds.
3. **Out-of-cache passes at large sizes.** Above L2 cache (`n >= 65,536`), `pocketfft` streams the full array on each stage, driving cost from 5–7 ns/pt to 18 ns/pt at one million points.

## Design decisions

### 1. Judge correctness standard and spec extensions

#### Relative $L_2$ error bound

Per-element ULP tolerances fail on FFT outputs whenever bins cancel to zero (for example, the DFT of a constant signal has one nonzero DC bin and $N - 1$ exact zeros; any butterfly rounding error of order $\varepsilon \|Y\|_2$ is infinitely many ULPs relative to zero). In floating-point error analysis of Cooley–Tukey radix-2 and radix-4 algorithms [[1]](#ref-1), [[2]](#ref-2), Schatzman [[4]](#ref-4) and Higham [[5]](#ref-5) show that with accurate IEEE-754 double-precision twiddle factors, the forward error of a length-$N$ FFT satisfies:

$$\|\hat{y} - y\|_2 \le c \, \varepsilon \, \sqrt{\log_2 N} \, \|y\|_2$$

in root-mean-square expectation, with worst-case norm error bounded by $O(\varepsilon \log_2 N \, \|y\|_2)$. FFTW's accuracy suite likewise measures relative $L_2$ error $\|\hat{y} - y\|_2 / \|y\|_2$ [[6]](#ref-6). Because the Euclidean norm dominates the maximum norm ($\|d\|_\infty \le \|d\|_2$), bounding the relative $L_2$ error simultaneously bounds every individual bin error relative to $\|y\|_2$, including bins that cancel to zero.

The judge gains a new tolerance mode key, `TOLERANCE_REL_L2 = "tolerance_rel_l2"`, accepting either a float constant or a callable `rtol(n) -> float`:

- **Scaling for overflow and underflow safety.** Both `got` and `expected` are scaled by $s = \max(\max_k \max(|\operatorname{Re}(y_k)|, |\operatorname{Im}(y_k)|), \text{tiny})$ before squaring, where $\text{tiny} = 2^{-1022}$ is the smallest normal `float64`. If $\max(|y|) = 0$ (all-zero expected output), every output element must be finite and equal to zero (`got == 0`). Otherwise, `got` must be finite and satisfy $\|(\hat{y} - y)/s\|_2 \le \operatorname{rtol}(N) \cdot \max(\|y/s\|_2, \sqrt{2N} \cdot \text{tiny}/s)$. For normal inputs this reduces to pure relative $L_2$ error; for subnormals (where IEEE-754 spacing is fixed at $\varepsilon \cdot \text{tiny} = 2^{-1074}$), it enforces gradual-underflow accuracy without demanding 53 bits of precision from subnormals that have fewer.
- **Non-finite elements.** Where `expected` contains non-finite values, non-finite positions must agree component-wise (same `isnan`, same `isinf` and signs) and remaining finite components must satisfy the relative $L_2$ bound.
- **Bound for `fft_inexact_c128`.** $\operatorname{rtol}(N) = 16 \, \varepsilon \, \max(1, \log_2 N)$ with $\varepsilon = 2^{-52} \approx 2.22 \times 10^{-16}$ (roughly $3.55 \times 10^{-14}$ at $N = 1{,}024$ and $7.11 \times 10^{-14}$ at $N = 1{,}048{,}576$). In practice, double-precision radix-4 Stockham butterflies with accurately computed twiddles achieve $1\text{–}3 \, \varepsilon \sqrt{\log_2 N}$, leaving a clean margin for FMA contraction differences while immediately catching any wrong twiddle sign, butterfly indexing defect, or inaccurate recurrence twiddle.
- **Non-finite and overflow-risk decline.** Non-finite inputs (`NaN`, `±Inf`) propagate differently depending on which twiddles of magnitude 1 or $\pm i$ are specialized versus multiplied generically (e.g. `0.0 * inf = nan`). Following [decline-design.md](decline-design.md), `fft_inexact_c128` declares `Declines` for any input containing an element whose real or imaginary magnitude is at least $2^{769}$ (IEEE-754 biased exponent $\ge \text{0x700}$, covering all `NaN` bit patterns including signalling `NaN`, both infinities, and extreme finite values that could overflow $N$-point sums). During Stage 0, the kernel checks the integer exponent bits `(hi & 0x7FFFFFFF) >= 0x70000000` without touching floating-point flags, and returns `HK_KERNEL_DECLINED` (`SIZE_MAX`) immediately so the binding hands the call to NumPy untouched.

#### Judge spec extensions

Four minimal, general additions to `judge/spec.py` (and `cases.py`, `worker.py`, `build.py`, `bench.py`) support FFT kernels without breaking any existing spec:

1. **Complex dtype `"c128"`.** Maps to `(np.complex128, "double _Complex")` — standard C11 `_Complex` requires no extra header and matches NumPy's interleaved `{double re, im}` layout (16 bytes). `cases.py` adds complex value classes covering random Gaussian, zeros, ones, DC constant (near-zero bin cancellation), alternating Nyquist, unit impulses (`impulse`, `impulse_at`), pure real, pure imaginary, negative zeros, subnormals, large finite values (`1e150`), and non-finite inputs (`nan_at`, `nan_some`, `inf_at`, `inf_mix`), plus all memory alignments (`end`, `start`, `mid1`..`mid3`, `odd`) and guard pages.
2. **`Scratch(name, dtype, capacity=SIZE_N)`.** A dedicated caller-provided writable working buffer. Placed in its own guarded writable arena by `worker.py` (so any out-of-bounds read or write still faults as `memory safety`), not passed to `oracle` and not compared after the call. This avoids forcing `Out(capacity=Times(2), scratch=True)` when the binding wants the kernel to write directly into the final NumPy output array with zero post-copy.
3. **`In(..., fixed=fn)`.** A derived read-only input table (such as a precomputed twiddle array) built by `fn(n, scalars)` once per size and scalar set. Placed in a guarded read-only arena like any `In`, without generating redundant value-class sweeps over constant tables, and reused across the timing pool just as the binding caches twiddle tables.
4. **`Kernel(..., valid_n=fn)`.** Restricts checked and timed sizes to the kernel's size domain — for example, powers of two (`n >= 1 and (n & (n - 1)) == 0`) for radix-4/radix-2 kernels, or 2-3-5 smooth integers for future mixed-radix kernels.

### 2. Kernel strategy per architecture

#### Clean-room leaf assembly over platform libraries

We reject calling Apple Accelerate `vDSP` on macOS (or linking FFTW/MKL on Linux) in favor of clean-room leaf assembly kernels on both ARM64 and x86-64:

- **Judge verification.** Kernels must be pure leaf functions with no external symbols, no dynamic allocation, and no writable static data (`judge/build.py` enforces this at lint time). Calling `vDSP` bypasses the judge entirely.
- **Layout mismatch.** Apple's `vDSP_fft_zopD` operates on split-complex arrays (`DSPDoubleSplitComplex`), requiring a full deinterleave pass before the transform and an interleave pass after — adding two full-array memory passes on top of NumPy's interleaved `complex128` arrays.
- **Portability and licensing.** Clean-room leaf assembly works identically on macOS ARM64 and Linux x86-64 with zero runtime dependencies and no GPL/redistribution constraints.

#### Algorithm: Auto-sorting Stockham radix-4 / radix-2 with stage-packed twiddles

We use an out-of-place auto-sorting Stockham radix-4 FFT [[3]](#ref-3) (with a trailing radix-2 stage when $\log_2 N$ is odd), eliminating the bit-reversal permutation pass entirely:

- **C prototype:**
  ```c
  size_t fft_inexact_c128(
      const double _Complex *x,
      const double _Complex *tw,
      double _Complex *out,
      double _Complex *scratch,
      size_t n,
      int64_t direction,
      double scale
  );
  ```
  All seven arguments fit in registers on both ARM64 (`x0`–`x5`, `d0`) and x86-64 (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`, `xmm0`).
- **Zero-copy ping-pong.** The total number of stages is $S = \lceil (\log_2 N) / 2 \rceil$ (for $N \ge 2$). Stage 0 reads `x` and writes to `out` if $S$ is odd or `scratch` if $S$ is even; each subsequent stage alternates between `out` and `scratch`, so the final stage always writes directly into `out` with zero trailing copy.
- **Unified forward and inverse transforms.** Using $\operatorname{IFFT}(x) = s \cdot \overline{\operatorname{FFT}(\bar{x})}$, when `direction > 0` Stage 0 negates the imaginary part on load and the final stage negates the imaginary part on store. All intermediate stages are identical forward butterflies and share one twiddle table. Normalization (`scale`: `1.0`, $1/\sqrt{N}$, or $1/N$) is fused directly into the final stage store.
- **Stage-packed sequential twiddles.** Stage 0 ($m = 1$) uses trivial twiddles $w = 1$. Each radix-4 stage of sub-transform width $m \in \{4, 16, \dots\}$ consumes three contiguous arrays $w_1[0..m)$, $w_2[0..m)$, $w_3[0..m)$ where $w_p[j] = e^{-2\pi i \, p j / (4m)}$. If $\log_2 N$ is odd, the final radix-2 stage ($m = N/2$) consumes one contiguous array $w_1[0..m)$ with $w_1[j] = e^{-2\pi i \, j / N}$. The total entry count across all stages is:
  - Even $\log_2 N$: $\sum_{s=1}^{p-1} 3 \cdot 4^s = N - 4 < N$.
  - Odd $\log_2 N$: $(N/2 - 4) + N/2 = N - 4 < N$.
  Every power-of-two transform therefore fits in an $N$-element `complex128` table with 100% unit-stride sequential reads at every stage and zero gathers.
- **ARM64 NEON (`arm64/kernel.s`).** Uses `ld2 {vA.2d, vB.2d}` and `st2` to deinterleave and re-interleave two `complex128` elements into `[re0, re1]` and `[im0, im1]` vectors in hardware. Complex multiplication executes as four `fmul`/`fmls`/`fmla` instructions per two complex elements, and radix-4 butterflies require zero cross-lane shuffles. Stage 0 checks `(hi & 0x7FF00000) >= 0x70000000` via `and` + `umax.4s` on the raw loaded bits, declining on non-finite or overflow-risk data without touching FP exception flags.
- **x86-64 AVX2+FMA (`x86_64/kernel.s`).** Processes two `complex128` elements per 256-bit `ymm` register (`[re0, im0, re1, im1]`), using `vpermilpd` + `vmulpd` + `vfmaddsub231pd` (3 instructions for two complex multiplications), strictly within `x86-64-v3` with `vzeroupper` before every `ret`. Stage 0 checks exponent bits via `vpand` + `vpmaxud` before declining.
- **Large transforms (follow-up optimization).** For transforms exceeding L2 cache ($N \ge 262{,}144$), Bailey's four-step / six-step decomposition [[7]](#ref-7) factors $N = N_1 N_2$ so sub-transforms stay cache-resident, reducing DRAM traffic from $\log_4 N$ passes to 2–3 passes.

### 3. Real transforms (`rfft`/`irfft`) and `axis=0` batched layouts

#### Real-to-complex and complex-to-real (`rfft`, `irfft`)

For even power-of-two length $N \ge 16$, Sorensen et al.'s even-length complex-packing identity [[8]](#ref-8) reduces an $N$-point real transform to an $(N/2)$-point complex transform plus a single $O(N)$ pass:

- **`np.fft.rfft(a)` (`float64[N]` $\to$ `complex128[N/2 + 1]`):** Reinterpret the contiguous `float64[N]` input as `complex128[N/2]` (zero copy), run `fft_inexact_c128` of length $N/2$ directly into `out[0..N/2)` (which already has room for $N/2 + 1$ elements), and execute one in-place vectorized unpack pass over pairs $(k, N/2 - k)$ using cached half-length real-FFT twiddles $e^{-2\pi i k / N}$ to form `out[0..N/2]` with normalization fused in.
- **`np.fft.irfft(a)` (`complex128[N/2 + 1]` $\to$ `float64[N]`):** Execute one vectorized Hermitian pack pass from `a[0..N/2]` into `scratch[0..N/2)` using the same cached twiddles, then run `fft_inexact_c128` of length $N/2$ (`direction = +1`, `scale * 0.5`) writing directly into the `float64[N]` output buffer reinterpreted as `complex128[N/2]`.

Both paths share the non-finite / overflow-risk check (`|val| >= 2^768`) and decline cleanly to NumPy when triggered.

#### Batched `axis=-1` and 2D `axis=0`

- **Batched `axis=-1` (C-contiguous ND arrays):** Release the GIL and loop over the outer batch slices, calling `fft_inexact_c128` (or the `rfft`/`irfft` wrapper) on each contiguous slice while reusing the same L1/L2-resident twiddle and scratch buffers.
- **Batched `axis=0` on C-contiguous 2D `(N, K)` arrays (Astropy Lomb–Scargle pattern):** Tile across `T = 4` columns at a time (64 bytes per row — one cache line), transpose each `(N, T)` panel into a contiguous `(T, N)` tile buffer, run `fft_inexact_c128` on each of the `T` columns, and transpose back into `out` with the GIL released. Because each tile read/write touches whole cache lines rather than striding across `K` columns one complex element at a time, TLB and cache-line efficiency stay high. Where `K = 1`, the array is already contiguous along axis 0 and runs directly with zero transpose.

### 4. Hook mechanism in `hotkernels`

In NumPy 2.x, `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, and `np.fft.irfft` are `numpy._ArrayFunctionDispatcher` objects — the exact type `hook_function.c` already patches in place via `tp_vectorcall_offset` (keeping object identity, `from numpy.fft import fft`, `__array_function__`, and internal NumPy callers such as `fft2`/`fftn`/`rfft2`/`rfftn` intact).

- **Four function hooks:** `function.fft.fft`, `function.fft.ifft`, `function.fft.rfft`, and `function.fft.irfft`, resolved on the `numpy.fft` submodule.
- **Opt-in under `install(inexact=True)` only.** Each hook's probes carry `inexact=True`. When `install()` runs with `inexact=False` (the default), `_active_probes` is empty and the hooks are never applied — zero overhead on exact `install()`.
- **Install-time self-test probe.** Each hook probes `n = 16, 64, 256` across `"backward"`, `"ortho"`, and `"forward"` norms, batched `axis=-1`, and 2D `axis=0` (for `fft`/`ifft`), verifying metadata (dtype, shape, flags) and relative $L_2$ error $\le 16 \, \varepsilon \, \log_2 N$ against plain NumPy before keeping the hook.
- **Twiddle and scratch cache.** The binding maintains a small, lock-guarded cache of read-only stage-packed twiddle tables keyed by $\log_2 N$ (at most 24 power-of-two slots) plus thread-local reusable scratch buffers (stack-allocated for $N \le 256$, heap-reused above), so repeated calls do zero allocation and zero trig recomputation.
- **Fallback conditions.** Calls with non-power-of-two `n`, `n != a.shape[axis]` (padding/truncation), unsupported dtypes (e.g. `float32`, `complex64`, integers), non-contiguous/strided layouts outside `axis=-1` or 2D C-contiguous `axis=0`, `out=` aliasing `a`, subclasses of `ndarray`, or non-finite/overflow-risk values fall back to NumPy untouched, with `hk_passed` recording each fallback under operations `fft`, `ifft`, `rfft`, `irfft`.
- **GIL release.** The interpreter lock is released around transforms with total work $\ge 256$ complex elements (or batched calls) whenever the inputs are verified plain contiguous arrays not aliasing `out`.
- **Reporting.** `report()` displays rows for `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, and `np.fft.irfft` with `Result = within tolerance`, marked `not installed: needs install(inexact=True)` under default `install()`.

### 5. Performance bar and scope phasing

- **Phase 1 (implemented in this PR):**
  - Judge support for `c128`, `Scratch`, `In(..., fixed=...)`, `Kernel(..., valid_n=...)`, and `tolerance_rel_l2`, verified by `uv run judge selftest`.
  - Clean-room leaf assembly kernel `fft_inexact_c128` on both ARM64 (NEON) and x86-64 (AVX2+FMA), verified by `uv run judge check` and timed on both native machines.
  - Function hooks for `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, and `np.fft.irfft` on power-of-two lengths (`complex128` / `float64`), supporting all `norm` modes (`"backward"`, `"ortho"`, `"forward"`), `out=`, 1D and batched ND `axis=-1`, and C-contiguous 2D `axis=0` (`fft`/`ifft`), gated behind `install(inexact=True)`.
  - Only sizes and paths that measurably beat NumPy on native hardware are enabled.
- **Phase 2 (follow-up):**
  - Smooth composite lengths ($2^a 3^b 5^c$) via radix-3 and radix-5 butterflies reusing the same `Scratch`, `fixed`, and `valid_n` judge infrastructure.
  - Cache-blocked four-step / six-step path for $N \ge 262{,}144$ if Stockham streaming hits DRAM limits.
  - `complex64` / `float32` transforms and `n != a.shape[axis]` zero-padding/truncation if real workloads warrant them.

## What was built

Phase 1 is implemented and verified on both native ARM64 (Apple M1 Pro, macOS) and x86-64 (Intel Core i5-14600KF, Linux) with NumPy 2.5.5:

1. **Judge extensions (`judge/`).** Added `"c128"` dtype (`np.complex128` / `double _Complex`) and complex value classes, `Scratch` working buffers, `In(..., fixed=fn)` derived read-only tables, `Kernel(..., valid_n=fn)` size-domain predicates, and `mode={TOLERANCE_REL_L2: ...}` with gradual-underflow-safe scaling. `uv run judge selftest` passes on both ARM64 and x86-64.
2. **Clean-room leaf kernel `fft_inexact_c128` (`kernels/fft_inexact_c128/`).** Shared `spec.py` and `naive.c`, plus hand-written ARM64 NEON (`arm64/kernel.s`) and x86-64 AVX2+FMA (`x86_64/kernel.s`). Both pass `uv run judge check fft_inexact_c128` (4,434 cases, all powers of two up to $2^{20}$).
3. **Binding hooks (`hotkernels/src/hotkernels/_binding/fft.c`).** Four function hooks (`function.fft.fft`, `function.fft.ifft`, `function.fft.rfft`, `function.fft.irfft`) installed only under `hotkernels.install(inexact=True)`, with lock-free read-only twiddle caches, stack/thread-local scratch reuse, GIL release from 256 complex elements, relative-$L_2$ install-time probes, and `report()` rows marked `within tolerance`.

### Judge timings (`fft_inexact_c128` kernel alone)

| Length $N$ | M1 Pro kernel | vs naive C | vs NumPy* | i5-14600KF kernel | vs naive C | vs NumPy* |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 23.3 ns | 1.31x | 156x | 13.0 ns | 2.11x | 214x |
| 64 | 122.1 ns | 1.34x | 20.6x | 57.1 ns | 2.25x | 39.8x |
| 256 | 611.0 ns | 1.39x | 5.63x | 298.0 ns | 2.16x | 10.6x |
| 1,024 | 3.0 µs | 1.40x | 2.38x | 1.5 µs | 2.19x | 4.62x |
| 4,096 | 14.6 µs | 1.40x | 1.76x | 14.2 µs | 1.08x | 1.52x |
| 16,384 | 73.4 µs | 1.36x | 1.76x | 41.9 µs | 1.72x | 2.23x |
| 65,536 | 362.6 µs | 1.29x | 1.78x | 240.8 µs | 1.40x | 3.03x |
| 262,144 | 1.72 ms | 1.29x | 1.98x | 1.57 ms | 1.11x | 2.56x |
| 1,048,576 | 8.06 ms | 1.28x | 1.93x | 10.59 ms | 1.13x | 1.95x |
| **Overall** | | **1.34x** | **4.59x** | | **1.61x** | **6.52x** |

*NumPy is timed from Python and includes its per-call wrapper overhead.

### End-to-end Python timings (`hotkernels.install(inexact=True)` vs plain NumPy)

Measured from Python on 1D power-of-two arrays (speedup over plain NumPy 2.5.5):

| Length $N$ | M1 Pro `fft` | M1 Pro `rfft` | M1 Pro `irfft` | i5-14600KF `fft` | i5-14600KF `rfft` | i5-14600KF `irfft` |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 15.8x (2.29 → 0.15 µs) | 15.5x (2.19 → 0.14 µs) | 17.2x (2.50 → 0.15 µs) | 14.8x (1.84 → 0.12 µs) | 14.5x (1.86 → 0.13 µs) | 16.6x (2.11 → 0.13 µs) |
| 64 | 9.06x (2.46 → 0.27 µs) | 11.6x (2.38 → 0.21 µs) | 12.7x (2.71 → 0.21 µs) | 11.4x (2.08 → 0.18 µs) | 11.7x (1.99 → 0.17 µs) | 12.5x (2.27 → 0.18 µs) |
| 256 | 4.34x (3.47 → 0.80 µs) | 5.37x (2.93 → 0.54 µs) | 5.68x (3.26 → 0.57 µs) | 6.83x (3.04 → 0.45 µs) | 7.09x (2.56 → 0.36 µs) | 7.09x (2.94 → 0.41 µs) |
| 1,024 | 2.22x (7.03 → 3.17 µs) | 2.58x (5.30 → 2.05 µs) | 2.67x (5.64 → 2.11 µs) | 3.69x (6.64 → 1.80 µs) | 4.17x (4.58 → 1.10 µs) | 3.88x (5.18 → 1.34 µs) |
| 4,096 | 1.73x (26.7 → 15.4 µs) | 1.60x (15.0 → 9.36 µs) | 1.73x (15.9 → 9.21 µs) | 1.79x (21.3 → 11.9 µs) | 2.04x (13.6 → 6.68 µs) | 2.26x (16.5 → 7.32 µs) |
| 16,384 | 1.67x (130 → 78.1 µs) | 1.54x (66.3 → 43.1 µs) | 1.63x (70.5 → 43.2 µs) | 2.05x (91.8 → 44.7 µs) | 2.13x (57.5 → 27.0 µs) | 1.97x (64.8 → 33.0 µs) |
| 65,536 | 1.54x (581 → 377 µs) | 1.39x (278 → 200 µs) | 1.45x (301 → 207 µs) | 3.47x (991 → 286 µs) | 2.17x (314 → 145 µs) | 1.97x (331 → 169 µs) |
| 262,144 | 1.71x (3.07 → 1.80 ms) | 1.39x (1.31 → 0.94 ms) | 1.44x (1.38 → 0.96 ms) | 2.71x (4.56 → 1.68 ms) | 1.81x (1.56 → 0.87 ms) | 1.59x (1.48 → 0.93 ms) |
| 1,048,576 | 1.68x (14.2 → 8.45 ms) | 1.40x (6.07 → 4.35 ms) | 1.55x (6.86 → 4.41 ms) | 1.51x (19.5 → 12.9 ms) | 1.52x (7.12 → 4.69 ms) | 1.50x (7.19 → 4.79 ms) |

### What changed in the building: batched multi-slice transforms left to NumPy

Benchmarking the proposed tiled-transpose 2D `axis=0` wrapper and slice-by-slice 2D `axis=-1` loop revealed that `pocketfft` switches from scalar butterflies (1D) to cross-batch SIMD (`VLEN` lanes across slices, sharing twiddle loads and avoiding transposes) whenever a call transforms multiple slices at once:

- **2D `axis=0` `ifft(norm="forward")` with 4-column transpose:** 0.72x–0.94x on Apple M1 Pro across `(1024, 8)` to `(4096, 64)`, and 0.76x–0.93x on Intel i5-14600KF for `n >= 4,096` (only winning at `n = 1,024`: 1.30x–1.41x).
- **2D `axis=-1` slice-by-slice:** 0.88x–0.95x (`fft`) and 0.75x–0.81x (`rfft`) on `(256, 256)` and `(128, 1024)` on Apple M1 Pro.

Honoring the performance bar ("only ship paths that clearly beat NumPy"), Phase 1 restricts the four hooks to **single-transform calls** (`PyArray_SIZE(a) == PyArray_DIM(a, axis)`, covering all 1D arrays and ND arrays with singleton outer dimensions), where every size from 16 to 1,048,576 beats NumPy by 1.39x to 17.2x on both architectures. Multi-slice batched `axis=0` and `axis=-1` calls are left to NumPy until Phase 2 adds a dedicated zero-transpose cross-column SIMD kernel (sharing scalar twiddles across adjacent columns in registers).

## References

1. <a id="ref-1"></a>James W. Cooley and John W. Tukey (1965). "An algorithm for the machine calculation of complex Fourier series." *Mathematics of Computation*, 19(90), 297–301. <https://doi.org/10.1090/S0025-5718-1965-0178586-1>
   Introduces the radix-$r$ divide-and-conquer FFT factorization underlying our radix-4/radix-2 butterflies.

2. <a id="ref-2"></a>W. M. Gentleman and G. Sande (1966). "Fast Fourier Transforms." *Proceedings of the November 7–10, 1966, Fall Joint Computer Conference (AFIPS '66 Fall)*, 563. <https://doi.org/10.1145/1464291.1464352>
   Introduces decimation-in-frequency and radix-4/higher-radix FFT variants and analyzes their operation counts and floating-point behavior.

3. <a id="ref-3"></a>Charles Van Loan (1992). *Computational Frameworks for the Fast Fourier Transform*. Society for Industrial and Applied Mathematics. <https://doi.org/10.1137/1.9781611970999>
   Develops the matrix-factorization formulation of the auto-sorting Stockham FFT algorithm (eliminating bit-reversal permutations) used by `fft_inexact_c128`.

4. <a id="ref-4"></a>James C. Schatzman (1996). "Accuracy of the Discrete Fourier Transform and the Fast Fourier Transform." *SIAM Journal on Scientific Computing*, 17(5), 1150–1166. <https://doi.org/10.1137/S1064827593247023>
   Proves the $O(\varepsilon \sqrt{\log_2 N})$ RMS and $O(\varepsilon \log_2 N)$ worst-case norm error bounds for Cooley–Tukey FFTs with accurate twiddles, motivating the judge's relative $L_2$ tolerance.

5. <a id="ref-5"></a>Nicholas J. Higham (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). Society for Industrial and Applied Mathematics. <https://doi.org/10.1137/1.9780898718027>
   Chapter 24 gives the standard norm-wise backward and forward rounding error analysis of the FFT and compares twiddle generation accuracy.

6. <a id="ref-6"></a>M. Frigo and S. G. Johnson (2005). "The Design and Implementation of FFTW3." *Proceedings of the IEEE*, 93(2), 216–231. <https://doi.org/10.1109/JPROC.2004.840301>
   Establishes relative $L_2$ accuracy benchmarking for FFT implementations and discusses SIMD butterfly design and cache locality.

7. <a id="ref-7"></a>David H. Bailey (1990). "FFTs in external or hierarchical memory." *The Journal of Supercomputing*, 4(1), 23–35. <https://doi.org/10.1007/BF00162341>
   Introduces the four-step / six-step cache-blocked FFT decomposition for large transforms exceeding L1/L2 cache.

8. <a id="ref-8"></a>H. Sorensen, D. Jones, M. Heideman, and C. Burrus (1987). "Real-valued fast Fourier transform algorithms." *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 35(6), 849–863. <https://doi.org/10.1109/TASSP.1987.1165220>
   Derives the even-length real-to-complex packing/unpacking reduction that expresses an $N$-point `rfft`/`irfft` in terms of an $(N/2)$-point complex FFT.
