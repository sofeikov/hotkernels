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

- **Phase 1 (PR #520):**
  - Judge support for `c128`, `Scratch`, `In(..., fixed=...)`, `Kernel(..., valid_n=...)`, and `tolerance_rel_l2`, verified by `uv run judge selftest`.
  - Clean-room leaf assembly kernel `fft_inexact_c128` on both ARM64 (NEON) and x86-64 (AVX2+FMA), verified by `uv run judge check` and timed on both native machines.
  - Function hooks for `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, and `np.fft.irfft` on power-of-two lengths (`complex128` / `float64`), supporting all `norm` modes (`"backward"`, `"ortho"`, `"forward"`), `out=`, and single transforms, gated behind `install(inexact=True)`.
- **Phase 2 (PR #526, closing [#507](https://github.com/sofeikov/hotkernels/issues/507)):**
  - Zero-transpose cross-column kernel `fft_cols_inexact_c128` (`1 <= rows <= 262,144` power-of-two, arbitrary `cols >= 1`) serving non-last-axis `np.fft.fft` and `np.fft.ifft` on `complex128` and `float64` (1D/2D `axis=0` and ND non-last axes).
  - Mixed-radix 2-3-5 smooth composite kernel `fft_smooth_inexact_c128` (`1 <= n <= 1,048,576`, all radix-4 stages, optional radix-2, radix-3, radix-5) serving 2-3-5 smooth `fft`, `ifft`, and even smooth `rfft`/`irfft` (including odd half-lengths such as `n = 6, 10, 18, 30`).
  - Single-precision kernel `fft_inexact_c64` (`1 <= n <= 1,048,576` power-of-two, `|component| >= 2^97` decline) serving 1D and last-axis batched `complex64`/`float32` `fft`, `ifft`, `rfft`, and `irfft`.
  - Binding support for real `float64`/`float32` inputs to `fft`/`ifft` (half-length `rfft` + conjugate mirror when even and unpadded; widening otherwise), `n=` zero-copy truncation and TLS-scratch zero-padding for positive `n`, and `+512B` page-offset skewing on heap TLS scratch to avoid 4K L1D set aliasing on x86-64.
  - Evaluation of Bailey's four-step decomposition [[7]](#ref-7) at $N = 262{,}144$ and $N = 1{,}048{,}576$ against straight `fft_inexact_c128` (not kept; measured results below).
- **Phase 3 (closing [#585](https://github.com/sofeikov/hotkernels/issues/585), updated for [#680](https://github.com/sofeikov/hotkernels/issues/680)):**
  - Non-last-axis `rfft` and `irfft` on power-of-two `float64`/`complex128` arrays (`4 <= n <= 262,144`) via `fft_cols_inexact_c128` using even/odd row packing for all `inner >= 2` (each column is transformed independently so rounding errors cannot leak between channels).
  - Direct 2D hooks for `np.fft.fft2`, `np.fft.ifft2`, `np.fft.rfft2`, and `np.fft.irfft2` (functions `function.fft.fft2`, `function.fft.ifft2`, `function.fft.rfft2`, `function.fft.irfft2`), chaining row and column kernels without intermediate Python dispatch.

## Phase 3 design: non-last-axis `rfft`/`irfft` and direct 2D transforms

Phase 2 left two patterns on NumPy or paying extra passes:

1. **Non-last-axis `np.fft.rfft` and `np.fft.irfft`** (for example, `axis=0` on 2D `(N, K)` arrays).
2. **Direct 2D transforms** (`np.fft.fft2`, `np.fft.ifft2`, `np.fft.rfft2`, `np.fft.irfft2`). In NumPy 2.x, these functions run `_cook_nd_args` and then call `fft`/`ifft`/`rfft`/`irfft` in Python, passing `np.int64` values for `n=`.

Phase 3 handles both patterns in `hotkernels/src/hotkernels/_binding/fft.c` under `hotkernels.install(inexact=True)` by reusing the existing verified leaf kernels (`fft_inexact_c128`, `fft_cols_inexact_c128`, `fft_smooth_inexact_c128`, and `fft_inexact_c64`). No new assembly kernel is required.

### 1. Non-last-axis `rfft` and `irfft` (`fft_cols_inexact_c128`)

Both hooks accept plain C-contiguous `float64` (`rfft`) or `complex128` (`irfft`) arrays with `inner >= 2` and power-of-two `4 <= n <= 262,144`. Even/odd row complex packing (Sorensen et al. [[8]](#ref-8) with `half = n/2`) lets `fft_cols_inexact_c128` do the transform with zero matrix transpose while keeping every column independent (no rounding error leaks from a large or active column into a zero or quiet neighbour):

- `rfft`: Pack even/odd rows `z[r, c] = x[2r, c] + i x[2r+1, c]` into `z_buf[half, inner]`, call `fft_cols_inexact_c128` directly into `out`, and run one in-place cross-column unpack pass with broadcast twiddles `rtw[k]`.
- `irfft`: Run one cross-column Hermitian pack pass into `z_buf[half, inner]`, call `fft_cols_inexact_c128` into `tmp_buf[half, inner]`, and interleave rows `2r` and `2r+1` into `out`.

(Phase 3 initially used pair-of-columns packing for even column counts; issue #680 replaced it with even/odd row packing for all `inner >= 2` so dead all-zero channels stay exactly zero.)

Before any `irfft` pack pass combines two components, it checks IEEE-754 biased exponents against `0x6FE` (stricter than `fft_cols_inexact_c128`'s `0x700` threshold) so sums cannot overflow into `inf` or drop past the decline check. Both real and imaginary parts of DC (`k = 0`) and Nyquist (`k = n/2`) are checked so non-finite values in ignored imaginary parts decline cleanly to NumPy.

The new counters are `rfft_cols_inexact_f64` and `irfft_cols_inexact_c128` (both `served_by="fft_cols_inexact_c128"`).

### 2. Direct 2D transforms (`fft2`, `ifft2`, `rfft2`, `irfft2`)

Four function hooks (`function.fft.fft2`, `function.fft.ifft2`, `function.fft.rfft2`, `function.fft.irfft2`) bind `(a, s, axes, norm, out)`.

- **Argument rules.** `a` must be a plain C-contiguous array with `ndim >= 2` and positive size. `axes` must be absent, `None` (only when `s` is absent/`None` and `ndim == 2`, keeping NumPy deprecation warnings untouched), or a length-2 tuple/list normalizing to `(ndim - 2, ndim - 1)`. `s`, if given, must be a length-2 tuple/list of positive integers. `parse_axis` and `parse_n_target` accept both Python `int` and NumPy `int64`/`int32` scalars (fixing `_cook_nd_args` calling 1D hooks with `np.int64`).
- **`out=` compatibility.** For `fft2`, `ifft2`, and `rfft2`, NumPy's `_raw_fftnd`/`rfftn` passes `out` to the first 1D pass, so `out` with `s[0] != a.shape[-2]` raises `ValueError`; the hook declines those calls to NumPy. For `irfft2`, `out` only needs to match the final `(..., s[0], s[1])` shape. On NumPy versions whose `ifft2` or `irfft2` ignores `out=` (2.3 and 2.4), detected once when the hook is applied, calls passing `out=` decline to NumPy.
- **Two execution paths.** The binding computes independent axis scales `scale_row` (from `s[1]`) and `scale_col` (from `s[0]`) and releases the GIL when total work reaches `256` complex elements:
  1. **Zero-transpose chained path** (power-of-two `s[0] <= 262,144` on `complex128`/`float64`, below the transpose threshold `s[0] >= 1024 && out_cols >= 512`): chains 1D row FFT/`rfft` and `fft_cols_inexact_c128` with zero matrix transpose. For `irfft2`, it runs `fft_cols_inexact_c128` first and 1D row `irfft` directly into `out`.
  2. **Padded-stride cache-blocked transpose path** (large `complex128`/`float64` matrices such as `(2048, 2048)` in `prysm_zernike`, smooth 2-3-5 `s[0]`, and all `complex64`/`float32` 2D transforms): uses a padded leading dimension (`ld = s[0] + 4` for `c128`, `ld = s[0] + 8` for `c64`) to break power-of-two L1D cache-set aliasing, processes tiles of `TB` rows at a time, and runs 16×16 blocked transposes between row and column 1D FFT passes.

All unaligned user buffers are read and written through `hk_any_f64` / `hk_any_f32`. Hot C pack/unpack/transpose loops carry `HK_TARGET_KERNEL_LEVEL` so x86-64 builds compile them with AVX2. Every buffer size calculation checks for overflow with `__builtin_mul_overflow` / `__builtin_add_overflow`.

The eight new counters are `fft2_inexact_c128`, `ifft2_inexact_c128`, `rfft2_inexact_f64`, `irfft2_inexact_c128`, `fft2_inexact_c64`, `ifft2_inexact_c64`, `rfft2_inexact_f32`, and `irfft2_inexact_c64`.

## What was built

Both Phase 1 and Phase 2 are implemented and verified on native ARM64 (Apple M1 Pro, macOS) and x86-64 (Intel Core i5-14600KF, Linux) with NumPy 2.5.5:

1. **Judge extensions (`judge/`).** Phase 1 added `"c128"` dtype, `Scratch`, `In(..., fixed=fn)`, `Kernel(..., valid_n=fn)`, and `tolerance_rel_l2`; Phase 2 added `"c64"` (`np.complex64` / `float _Complex`, overflow-decline scale `1e15`), `Times.factor: int | str` for runtime-scaled input/output arrays, callable `Scratch(capacity=...)`, `extra_sizes`, and `bench_sizes`. `uv run judge selftest --no-speed` passes on both architectures.
2. **Clean-room leaf kernels (`kernels/fft_*`):**
   - `fft_inexact_c128`: power-of-two `1..1,048,576` `complex128` (4,434 judge cases). Specialized unrolled `m = 4` stage on ARM64 improved overall kernel speed by `1.022x` `[1.021, 1.023]`.
   - `fft_cols_inexact_c128`: cross-column power-of-two `1 <= rows <= 262,144` `complex128` with zero transpose (`rows * min(cols, 16)` scratch; 8,090 cases ARM64, 8,060 x86-64).
   - `fft_smooth_inexact_c128`: 2-3-5 smooth `1..1,048,576` `complex128` (radix 4/2/3/5; 28,480 cases).
   - `fft_inexact_c64`: power-of-two `1..1,048,576` `complex64` (4,434 cases).
3. **Binding hooks (`hotkernels/src/hotkernels/_binding/fft.c`).** Eight function hooks (`function.fft.fft`, `function.fft.ifft`, `function.fft.rfft`, `function.fft.irfft`, `function.fft.fft2`, `function.fft.ifft2`, `function.fft.rfft2`, `function.fft.irfft2`) installed only under `hotkernels.install(inexact=True)`, with lock-free read-only pow2 twiddle caches (`c128`, `c64`), a byte-bounded refcounted LRU cache for smooth 2-3-5 twiddle tables (16 MiB / 64 entries, cleared on `uninstall()`), 4K-skewed TLS scratch reuse freed on thread exit via `pthread_key_t`, GIL release from 256 complex elements, relative-$L_2$ install-time probes, and `report()` rows marked `within tolerance`.

### Judge timings (kernels alone)

`fft_inexact_c128` (baseline Phase 1 measurements; ARM64 M1 Pro subsequently improved +2.2% via `m = 4` specialization):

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

Phase 2 kernels (`fft_cols_inexact_c128`, `fft_smooth_inexact_c128`, `fft_inexact_c64` — `judge run`):

| Kernel | Cases | M1 Pro vs naive C | M1 Pro vs NumPy* | i5-14600KF vs naive C | i5-14600KF vs NumPy* |
|---|---:|---:|---:|---:|---:|
| `fft_cols_inexact_c128` | 8,090 / 8,060 | 1.93x overall (`1.46x–2.72x`) | 2.57x overall (`1.09x–53.9x`) | 1.53x overall (`1.42x–1.94x`) | 2.77x overall (`1.10x–49.1x`) |
| `fft_smooth_inexact_c128` | 28,480 | 1.63x overall (`1.35x–2.81x`) | 4.48x overall (`1.35x–330x`) | 1.69x overall (`1.07x–2.99x`) | 6.18x overall (`1.74x–196x`) |
| `fft_inexact_c64` | 4,434 | 2.53x overall (`2.29x–2.74x`) | 10.9x overall (`3.61x–416x`) | 3.07x overall (`1.49x–4.84x`) | 18.6x overall (`4.76x–780x`) |

### End-to-end Python timings (`hotkernels.install(inexact=True)` vs plain NumPy 2.5.5)

Measured from Python across representative sizes:

| Category & call | Size | M1 Pro vs NumPy | i5-14600KF vs NumPy |
|---|---:|---:|---:|
| `np.fft.fft` (`c128`, pow2) | 16 / 1,024 / 65,536 / 1,048,576 | 12.8x / 2.29x / 1.68x / 2.07x | 13.5x / 3.59x / 2.28x / 1.75x |
| `np.fft.rfft` (`f64`, pow2) | 16 / 1,024 / 65,536 / 1,048,576 | 12.6x / 2.74x / 1.51x / 1.58x | 12.9x / 4.11x / 1.56x / 1.49x |
| `np.fft.irfft` (`c128`, pow2) | 16 / 1,024 / 65,536 / 1,048,576 | 12.0x / 2.71x / 1.63x / 1.60x | 11.6x / 3.62x / 1.99x / 1.41x |
| `np.fft.fft` (`c128`, smooth 2-3-5) | 12 / 1,000 / 48,000 / 960,000 | 11.8x / 2.13x / 1.48x / 1.26x | 11.6x / 3.39x / 2.01x / 1.03x |
| `np.fft.rfft` (`f64`, smooth 2-3-5) | 12 / 1,000 / 48,000 / 960,000 | 12.0x / 2.72x / 1.52x / 1.38x | 12.1x / 4.10x / 2.45x / 1.74x |
| `np.fft.irfft` (`c128`, smooth 2-3-5) | 12 / 1,000 / 48,000 / 960,000 | 11.3x / 2.66x / 1.65x / 1.43x | 11.6x / 3.47x / 2.37x / 1.46x |
| `np.fft.fft` (`c64`, pow2) | 16 / 1,024 / 65,536 / 1,048,576 | 14.6x / 4.46x / 3.61x / 4.27x | 16.4x / 9.18x / 3.81x / 6.74x |
| `np.fft.rfft` (`f32`, pow2) | 16 / 1,024 / 65,536 / 1,048,576 | 14.6x / 4.63x / 2.96x / 2.94x | 15.9x / 6.46x / 3.73x / 3.39x |
| `np.fft.irfft` (`c64`, pow2) | 16 / 1,024 / 65,536 / 1,048,576 | 11.7x / 4.03x / 2.48x / 2.11x | 11.8x / 4.10x / 2.04x / 1.52x |
| `np.fft.fft` (`c64`, batched `axis=-1`) | `(4, 1,024)` / `(64, 16,384)` | 2.99x / 2.51x | 5.81x / 5.05x |
| `np.fft.fft` (`c128`, `axis=0` cols) | `(64, 8)` / `(1,024, 8)` / `(65,536, 8)` | 3.32x / 1.10x / 1.55x | 5.27x / 1.41x / 1.36x |
| `np.fft.fft` (`f64` input / `n=` pad/trunc) | `f64 n=1,024` / `512→1,024` | 3.39x / 2.14x | 5.29x / 3.09x |

### What changed in the building: four-step blocking and pruned batch paths

1. **Bailey four-step blocking did not beat straight Stockham.** Benchmarking `fft_cols_inexact_c128` + blocked transpose + row FFTs against straight `fft_inexact_c128` in C showed the best single-transpose variant running at **0.92x** ($N = 262{,}144$: 1.965 vs 1.806 ms) and **0.52x** ($N = 1{,}048{,}576$: 17.59 vs 9.12 ms) on Apple M1 Pro (where the 12 MB SLC holds streaming passes cleanly), and **0.77x** ($N = 262{,}144$: 2.069 vs 1.585 ms) / **1.07x** ($N = 1{,}048{,}576$: 10.54 vs 11.28 ms) on Intel i5-14600KF while requiring an extra 16 MB twiddle table. Four-step blocking was therefore omitted.
2. **Pruned multi-slice `c128` `axis=-1` and initial Phase 2 `axis=0` `rfft`.** Measuring Phase 2 batch paths on both architectures showed multi-slice `c128` `axis=-1` tying or trailing NumPy (`0.96x–0.99x` on `(64, 256)`/`(64, 1024)` on M1 Pro; `0.97x–1.00x` on `(8, 16384)`/`(64, 4096)` on i5-14600KF). Multi-slice `c128` `axis=-1` remains on NumPy. Phase 3 revisits non-last-axis `rfft`/`irfft` with pair-of-columns packing for even column counts and even/odd row packing for odd column counts (see below), beating NumPy on both architectures.

## Phase 3 results (native ARM64 and x86-64)

Measured from Python with `hotkernels.install(inexact=True)` against plain NumPy 2.5.5 on Apple M1 Pro (ARM64, macOS) and Intel Core i5-14600KF (x86-64, Linux). All eight FFT operations pass `uv run delivery check` on both architectures (`fft`: 189, `ifft`: 189, `rfft`: 160, `irfft`: 171, `fft2`: 45, `ifft2`: 45, `rfft2`: 41, `irfft2`: 41; 0 failures).

| Category & call | Size / shape | M1 Pro (ARM64) | i5-14600KF (x86-64)* |
|---|---|---:|---:|
| `np.fft.rfft(m, axis=0)` (`f64`, even cols) | `(256,8)` / `(1024,8)` / `(4096,8)` / `(16384,8)` / `(65536,8)` | 1.84x / 1.23x / 1.09x / 1.31x / 1.19x | 2.59x / 1.81x / 1.69x / 1.60x / 1.40x |
| `np.fft.rfft(m, axis=0)` (`f64`, odd cols) | `(1024,5)` / `(4096,7)` / `(16384,5)` | 1.17x / 1.10x / 1.19x | 1.39x / 1.16x / 1.22x |
| `np.fft.irfft(m, axis=0)` (`c128`, even cols) | `(129,8)` / `(513,8)` / `(2049,8)` / `(8193,8)` / `(32769,8)` | 2.13x / 1.31x / 1.21x / 1.40x / 1.43x | 2.58x / 1.65x / 1.64x / 1.54x / 1.35x |
| `np.fft.irfft(m, axis=0)` (`c128`, odd cols) | `(513,5)` / `(2049,7)` / `(8193,5)` | 1.30x / 1.20x / 1.35x | 1.78x / 1.28x / 1.30x |
| `np.fft.fft2(m)` (`c128`, pow2) | `(64,64)` / `(256,256)` / `(512,512)` / `(1024,1024)` / `(2048,2048)` ortho | 1.69x / 1.51x / 1.50x / 1.04x / 1.07x | 3.03x / 1.55x / 1.48x / 2.11x / 2.01x |
| `np.fft.ifft2(m)` (`c128`, pow2) | `(256,256)` / `(1024,1024)` | 1.50x / 1.15x | 1.87x / 2.39x |
| `np.fft.fft2(m)` (`c128`, smooth 2-3-5) | `(240,240)` / `(480,640)` | NumPy (gated) | 1.52x / 1.43x |
| `np.fft.fft2(m)` (`c64`, pow2) | `(256,256)` / `(1024,1024)` | 2.25x / 2.18x | 3.74x / 6.74x |
| `np.fft.rfft2(m)` (`f64`, pow2) | `(64,64)` / `(256,256)` / `(512,512)` / `(1024,1024)` / `(2048,2048)` | 2.11x / 0.87x / 0.94x / 0.98x / 0.85x | 3.39x / 1.79x / 1.60x / 1.37x / 1.45x |
| `np.fft.rfft2(m)` (`f32`, pow2) | `(256,256)` / `(1024,1024)` | 1.53x / 1.86x | 3.24x / 3.49x |
| `np.fft.irfft2(m)` (`c128`, pow2) | `(256,129)` / `(1024,513)` / `(2048,1025)` | 1.06x / 1.15x / 1.14x | 1.58x / 1.26x / 1.37x |
| `np.fft.irfft2(m)` (`c64`, pow2) | `(1024,513)` | 1.19x | 1.56x |
| `prysm_zernike` (large, `np.fft` backend) | 1024×1024 pupil (2048×2048 `fft2`) | 305.07 → 253.24 ms (**1.20x**) | 619.16 → 455.75 ms (**1.36x**) |

*Measured with `judge check` also active on the x86-64 host; unloaded ratios on `(1024,1024)` `fft2`/`c64` reached 2.47x / 8.32x. Note that `prysm_zernike` also benefits from the other `inexact=True` math kernels (`sin`, `cos`, `r**m`).

### What changed in the building (Phase 3)

1. **Staging-block transpose, padded tile strides, and branchless `irfft_pack`.** Rewriting all 2D transpose/gather/scatter helpers with L1-resident staging blocks (8×8 `complex128`, 16×16 `complex64`), padding `row_ld`, `tmp_ld`, and `col_ld` by 64 bytes (`+4` `c128` / `+8` `c64`), and removing the per-iteration early return from `irfft_pack_f64`/`f32` turned `irfft2 c64 (1024,513)` on x86-64 from `0.74x` (2.70 ms) to `1.56x–1.66x` (1.22–1.80 ms) and sped up `irfft2 c128 (1024,513)` from `1.11x` to `1.26x–1.37x`.
2. **ARM64 zero-transpose 2D and x86-64-only smooth 2D.** On Apple M1 Pro, the extra transpose pass over large `complex128` matrices hurt `fft2`/`ifft2`/`irfft2` relative to zero-transpose `fft_cols_inexact_c128`, and non-power-of-two smooth 2-3-5 2D shapes ran at `0.65x–0.76x` against `pocketfft` (versus `1.29x–1.52x` on x86-64). ARM64 therefore sets `HK_FFT2_TRANSPOSE_MIN_ROWS` above `HK_FFT_COLS_MAX_ROWS` to stay on `fft_cols_inexact_c128` for power-of-two 2D transforms and leaves non-power-of-two smooth 2D shapes to NumPy.
3. **`rfft2` on `float64` on ARM64.** At `(64,64)`, zero-transpose `rfft2` runs `2.11x` faster than NumPy on M1 Pro; from `(256,256)` to `(2048,2048)` it trails slightly (`0.85x–0.98x`) because `pocketfft` transforms columns in real space. It remains enabled for uniform `float64` `rfft2` coverage and wins `1.37x–3.39x` on x86-64.

### What changed in the building (issue #680)

1. **No cross-channel pair-of-columns packing.** Non-last-axis `rfft` and `irfft` previously paired adjacent columns `(2m, 2m+1)` as one complex column when `inner` was even, leaking rounding error from a large column into an all-zero or much smaller neighbour. Both even and odd column counts now use even/odd row packing so every column is transformed independently.
2. **Thread-exit scratch cleanup.** `get_tls_scratch_bytes` now registers each thread's heap scratch buffer with a `pthread_key_t` destructor (matching `hook_index.c`'s selection buffer) so worker threads free their scratch buffer on exit instead of leaking it.
3. **Bounded, refcounted LRU smooth twiddle cache.** The unbounded 512-slot `smooth_cache` (which retained up to ~1 GB of large 2-3-5 twiddle tables for the life of the process) is replaced with a mutex-guarded, `pthread_atfork`-safe, refcounted LRU cache capped at 16 MiB and 64 entries. `hotkernels.uninstall()` (and `set_inexact(False)`) evicts all cached smooth tables and frees the calling thread's scratch buffer.
4. **2D `s=` cut-region warning parity.** Before allocating or writing `out=`, `fft2`/`ifft2`/`rfft2` scan rows dropped by `s[0] < in_rows` (across columns `[0, min(in_cols, s[1]))`) and `irfft2` scans columns dropped by `need_cols < in_cols` (across rows `[0, min(in_rows, s[0]))`) using integer exponent bits. Any non-finite or overflow-risk value declines the call to NumPy so NumPy's warnings and `FloatingPointError` exceptions match.
5. **NumPy 2.3/2.4 `out=` compatibility for `ifft2`/`irfft2`.** Install-time `hk_prepare_fft_ifft2` and `hk_prepare_fft_irfft2` probes detect whether the installed NumPy ignores `out=` for `ifft2` and `irfft2` (2.3 and 2.4); when it does, calls passing `out=` decline to NumPy.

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
