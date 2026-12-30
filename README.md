<h1 align="center">hotkernels</h1>

<p align="center">
  <b>Single-call kernels, whole-expression fusion, and PEP 523 replay for NumPy.</b><br>
  ARM64 NEON and x86-64 AVX2 / AVX-512, bit-identical to NumPy by default.
</p>

<p align="center">
  <a href="https://sofeikov.github.io/hotkernels/"><b>Docs</b></a> ·
  <a href="https://sofeikov.github.io/hotkernels/start/">Get started</a> ·
  <a href="https://sofeikov.github.io/hotkernels/start/#what-gets-faster">What gets faster</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="https://sofeikov.github.io/hotkernels/report/">Technical report</a> ·
  <a href="https://sofeikov.github.io/hotkernels/report/history/">Over time</a>
</p>

<p align="center">
  <a href="https://github.com/sofeikov/hotkernels/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sofeikov/hotkernels/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/hotkernels/"><img alt="PyPI" src="https://img.shields.io/pypi/v/hotkernels"></a>
  <img alt="Python 3.11-3.14" src="https://img.shields.io/badge/python-3.11%E2%80%933.14-blue">
  <img alt="NumPy 2.3+" src="https://img.shields.io/badge/numpy-2.3%2B-blue">
  <img alt="Platforms: macOS arm64 | Linux x86-64" src="https://img.shields.io/badge/platforms-macOS%20arm64%20%7C%20Linux%20x86--64-blue">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green">
</p>

`hotkernels` accelerates NumPy in two complementary ways:

1. **Single-call kernels (`hotkernels.install()`):** patches NumPy in place so 40 NumPy operations, 4 `bottleneck` functions, and 3 `scipy.special` functions run 106 hand-tuned assembly or fast C kernels. Any call a kernel does not handle falls back to NumPy with ~1 ns overhead.
2. **Whole-expression fusion and PEP 523 replay:** runs multi-operation expressions in a single pass over memory using **125 judged fused kernels** (`float64` and `float32`, strided/channel layouts, `floor`/`x % 1.0`, and compressed bitmasks/dict/RLE) — plus 25 L1-tiled inexact math steps under `inexact=True` — either automatically on unmodified loops via `hotkernels.install(replay=True)` (both `float64` and `float32`) or explicitly via `hotkernels.get_lazy()` + `hotkernels.fuse.enable()`.

## Install & quickstart

```bash
pip install hotkernels
```

```python
import numpy as np
import hotkernels

# 1. Single-call kernels (zero code changes)
hotkernels.install()            # NumPy now uses the kernels across the process

x = np.random.standard_normal(1_000_000)
x[x > 0]                        # served by a kernel
np.clip(x, 0, 1)                # served by a kernel
x[::2].sum()                    # strided view: falls back to NumPy unchanged

print(hotkernels.report())      # what is installed, and call counts per kernel
hotkernels.uninstall()          # restores NumPy
```

```python
# 2. Automatic PEP 523 replay + loop lowering on unmodified NumPy loops (CPython 3.12-3.14)
hotkernels.install(replay=True)

def step(x, y):
    return (x * y + x) - y

# From the third call on, step() runs in C, with NumPy's bits. A function that a recording cannot
# hold (it prints, appends to a list, catches exceptions, ...) runs as plain Python and NumPy.
```

```python
# 3. Explicit lazy expression fusion (float64 & float32, strided channels, floor / x % 1.0)
import numpy
import hotkernels

hotkernels.fuse.enable()        # enables 125 fused kernels and hotkernels.install()
lnp = hotkernels.get_lazy()     # drop-in stand-in for `import numpy as np`
a = lnp.asarray(numpy.random.standard_normal(1_000_000))
b = lnp.asarray(numpy.random.standard_normal(1_000_000))
out = hotkernels.gather(a * 2.0 + b)[0]  # one kernel pass over memory, NumPy's bits
hotkernels.fuse.disable()
```

Under `fuse.enable()`, results smaller than 32,768 elements are returned directly as plain `numpy.ndarray`s with no wrapper overhead, so use `hotkernels.gather(w)[0]` or real NumPy's `numpy.asarray(w)` for code that runs at any size (`w.gather()` works only on `LazyArray`s).

- **Run unmodified scripts or test suites:** `python -m hotkernels script.py` (or `-m pytest`, `--replay`, `--threads 4`, `--report`, `--profile usage.json`).
- **Opt-in multi-core execution:** `hotkernels.install(threads=4)` (or `threads=0` / `HOTKERNELS_THREADS=auto`, capped at 4 and by BLAS/OpenMP thread env vars) runs large compute-bound eager calls across a shared persistent POSIX worker pool with bit-identical results and FP exception flags. Default `threads=1` has zero pool overhead.
- **Opt-in PEP 523 replay:** `hotkernels.install(replay=True)` enables trace replay, loop-IR lowering, and AOT fused-kernel execution (`float64` and `float32`, plus inexact math steps when `inexact=True` is active) for unmodified NumPy loops on CPython 3.12–3.14 GIL builds (clean no-op on 3.11 and unsupported platforms). It replays a function only when everything the function does is known to repeat exactly, and runs every other function as plain NumPy: see [What replay takes](https://sofeikov.github.io/hotkernels/start/#what-replay-takes).
- **Opt-in inexact kernels:** `hotkernels.install(inexact=True)` adds 30 within-tolerance kernels (float32/float64 `np.cumsum`, clean-room float64 `arctan2`/`cos`/`sin`/`exp`/`cbrt`/`tanh`/`log`/`log1p`/`tan`/`hypot`/`power` and float32 `cos`/`sin`/`exp`/`log`/`tanh`/`arctan2` within 1 ULP, clean-room `scipy.special.erf`/`erfc`/`expit` on float64 and float32 when `scipy.special` is imported, and power-of-two/smooth `np.fft.fft`/`ifft`/`rfft`/`irfft`), and unlocks 25 L1-tiled inexact math steps in `_fused` so fused expressions keep transcendental calls in L1 cache.
- **Scoped activation:** `with hotkernels.enabled():` installs kernels for one block and restores the prior state on exit.
- **Portable everywhere:** Prebuilt wheels target macOS Apple Silicon (ARM64) and Linux x86-64 (`x86-64-v3`: AVX2, FMA, BMI1/2, LZCNT, MOVBE, POPCNT). On Linux, the same `x86-64-v3` wheel dispatches to `x86-64-v4` (AVX-512) at runtime on AMD Zen 4/5 and Intel Sapphire Rapids+ CPUs; older Intel CPUs that throttle under 512-bit code stay on AVX2 by default, and `HOTKERNELS_ISA=auto|avx2|avx512` overrides the choice. On older CPUs or other platforms, `install()` is a safe no-op and `report()` explains why.

## Results

### Whole programs

Unmodified libraries and benchmarks gain **1.00x to 6.00x** under `hotkernels.install()`, depending on how much time sits in hooked calls (10 of the 19 measured programs gain under 1.15x).

<img src="docs/images/speedup-programs.svg" alt="Bar chart of speedups across nineteen whole programs with hotkernels installed, from 6.00x for examples/workload.py and 5.76x for a pandas filter down to 1.00x for min_char_rnn and astropy_timeseries.">

| Program | Workload | Machine | NumPy | With hotkernels | Speedup |
|---|---|---|---|---|---|
| `pandas_filter` | `s[s > 0]` on float64 Series (size M) | M4 Max | 117 ms | 20.4 ms | **5.76x** |
| `empyrical_stats` | Risk & return stats (6 × 50,400 returns) | M1 Pro | 1,303.5 ms | 331.7 ms | **3.93x** |
| `sklearn_metrics` | ROC, PR, calibration, confusion matrix (1M binary, 300k 10-class) | M1 Pro | 994.6 ms | 285.8 ms | **3.48x** |
| `mlp_train` | 2-layer MLP gradient descent (12k × 784, 2 epochs) | M1 Pro | 311.5 ms | 141.4 ms | **2.20x** |
| `azimint_hist` | NPBench radial mean intensity via histograms (size M) | M4 Max | 81.9 ms | 48.3 ms | **1.70x** |
| `make_decision` | Nearest of 32 symbols via `np.argmin` (size M) | M4 Max | 90.6 ms | 58.7 ms | **1.54x** |
| `trimesh_mesh` | Build, sample, section, subdivide mesh (81,920 faces) | M1 Pro | 179.6 ms | 141 ms | **1.27x** |
| `astropy_timeseries` | Sigma clip, biweight, Lomb–Scargle, Bayesian blocks | M1 Pro | 1,534.9 ms | 1,529.3 ms | **1.00x** |

See [docs/benchmarks.md](docs/benchmarks.md#whole-programs) for all 19 programs and Linux x86-64 runs.

### Single NumPy calls from Python

End-to-end Python speedup at **1,048,576 elements** (Apple M1 Pro and Intel Core i5-14600KF, NumPy 2.5.5):

| Statement | Elements | M1 Pro | i5-14600KF |
|---|---|---|---|
| `x[mask]`, half selected | float32 | 38.2x | 25.6x |
| `m.any(axis=1)`, rows of 22 | bool | 38.0x | 65.7x |
| `np.nonzero(m)`, rows of 22, few True | bool | 29.6x | 29.2x |
| `np.interp(x, xp, fp)` | float64 | 29.4x | 6.94x |
| `np.digitize(x, bins)`, 1,000 bin edges | float64 | 26.5x | 25.0x |
| `np.isin(x, eight_values)` | int64 | 19.0x | 20.7x |
| `x[mask] = 0.0`, half selected | float64 | 17.4x | 18.2x |
| `np.sum(x)` | uint8 | 13.2x | 52.0x |
| `np.cumsum(x)` | int64 | 12.2x | 4.87x |
| `np.histogram(x, 50, (-3.0, 3.0))` | float64 | 9.42x | 8.73x |
| `np.argmax(x)` | float32 | 8.96x | 1.37x |
| `np.clip(x, -0.5, 0.5)` | float32 | 7.62x | 1.05x |

The M1 Pro figure for `x[mask] = 0.0` is from a later run than the others, at a load average of about 5. On x86-64, NumPy already ships AVX2 loops for `argmax`, `clip`, and `astype`, so those operations gain less there than on Apple Silicon. See [docs/benchmarks.md](docs/benchmarks.md) for all 28 Python statements (16 and 1M elements), all 48 native kernel benchmarks against `clang -O3`, and full methodology caveats.

## What it covers

106 kernels serve **40 NumPy operations**, **4 `bottleneck` functions** (when `bottleneck` is imported), and **3 `scipy.special` functions** (when `scipy.special` is imported under `inexact=True`):

| Area | Operations |
|---|---|
| **Selection & masking** | `x[mask]`, `np.compress`, `np.extract`, `x[mask] = v`, `np.putmask`, `np.copyto`, `x[idx]`, `x[idx] = v`, `np.take`, `np.put`, `np.nonzero`, `np.flatnonzero`, `np.argwhere`, `np.where` |
| **Reductions & scans** | `np.sum`, `np.mean`, `np.count_nonzero`, `m.any`, `np.cumsum`, `np.cumprod` (`axis=0`), `np.maximum.accumulate`, `np.fmax.accumulate`, `np.fmax.reduceat` / `np.maximum.reduceat` |
| **Sorting, search & stats** | `np.sort`, `np.argsort`, `np.lexsort`, `np.argmax`, `np.argmin`, `np.nanargmax`, `np.median`, `np.quantile`, `np.percentile`, `np.histogram`, `np.bincount`, `np.unique`, `np.isin`, `np.searchsorted`, `np.digitize`, `np.interp` |
| **Random draws** | `Generator.random`, `uniform`, `normal`, `standard_normal`, `exponential`, `standard_exponential`, `integers`, `choice` (with replacement) on `PCG64`, which `np.random.default_rng()` makes; the older `np.random.rand`, `randn`, `random`, `standard_normal`: NumPy's exact stream and state, from loops in the binding |
| **Math & FFT (`inexact=True`)** | `np.arctan2`, `np.cos`, `np.sin`, `np.exp`, `np.cbrt`, `np.tanh`, `np.log`, `np.log1p`, `np.tan`, `np.hypot`, `np.power` / `**` (float64), `np.cos`, `np.sin`, `np.exp`, `np.log`, `np.tanh`, `np.arctan2` (float32, ≤ 1 ULP), `scipy.special.erf`, `erfc`, `expit` (float64/float32, lazy-hooked), `np.fft.fft`, `ifft`, `rfft`, `irfft` (complex128/float64/complex64/float32), float `np.cumsum` |
| **Small arrays & bottleneck** | Fast C loops and ufunc dispatch bypassing NumPy wrapper overhead on small arrays; `bottleneck.nanmean`, `nanstd`, `nanmin`, `nanmax`, `nanmedian` |

Full dtype, shape, and fallback rules are in [What gets faster](https://sofeikov.github.io/hotkernels/start/#what-gets-faster).

## Why trust it

| Check | Evidence |
|---|---|
| **Bit-identical by default** | 76 of 106 kernels match NumPy (64) or `bottleneck` (12) bit for bit, including NaN, infinities, signed zeros, ties, and denormals; the 30 inexact kernels require `install(inexact=True)`. |
| **Checked from Python** | **781,633** calls on ARM64 and **781,780** on x86-64 match NumPy outputs, exceptions, and warnings; all **47,234** tests in NumPy's own test suite give the same outcome with `hotkernels` installed. |
| **Memory-safe by test** | Every kernel runs in CI with input/output buffers against inaccessible guard pages, plus AddressSanitizer and UBSan builds (`uv run delivery sanitize`). |
| **Assembly only where it wins** | Kernels are generated and tuned by coding agents against an automated judge; plain C ships wherever hand-written assembly does not beat `clang -O3`. |

## Profile your code

See which NumPy calls your program makes, whether a kernel took each call, and why any fallback occurred (no array data or file names are recorded):

```python
with hotkernels.profile() as p:
    run_my_code()
p.save("numpy-usage.json")
print(p)
```

## Whole-expression fusion

`hotkernels` ships the full lazy graph engine (`hotkernels._core`), **125 judged fused kernels** (`hotkernels._fused`, plus 25 L1-tiled inexact math steps under `inexact=True`), and the PEP 523 replay engine (`hotkernels._replay`). Expressions over large `float64` and `float32` arrays — including strided/channel views, `floor`, `x % 1.0`, and compressed bitmasks/dictionary/RLE arrays — run in one pass over memory while keeping NumPy's bits, and any call fusion cannot take falls back to `hotkernels.install()` kernels or NumPy.

| Program | M1 Pro: fused | M1 Pro: `install()` alone | i5-14600KF: fused | i5-14600KF: `install()` alone |
|---|---|---|---|---|
| `cavity_flow` (NPBench stencil solver) | **2.80x** | 1.00x | **3.09x** | 1.00x |
| `hdiff` (NPBench horizontal diffusion) | **2.34x** | 1.05x | **2.31x** | 1.06x |
| `veros_eos` (equation of state) | **1.68x** | 0.97x | **1.69x** | 1.00x |
| `particle_filter` | **1.43x** | 1.12x | **1.18x** | 1.09x |
| `sklearn_metrics` | **3.50x** | 3.56x | **3.19x** | 3.24x |
| `min_char_rnn` (small arrays) | 0.98x | 1.12x | 0.97x | 1.15x |

On large array expressions where `install()` alone gains nothing, fusion speeds up `cavity_flow` (**2.80x** M1 Pro / **3.09x** i5-14600KF), `hdiff` (**2.34x** / **2.31x**), and `veros_eos` (**1.68x** / **1.69x**); on small arrays, graph construction costs more than it saves (use `hotkernels.install(replay=True)` for small-array loops). See [Get started](https://sofeikov.github.io/hotkernels/start/#whole-expressions-fused) and [docs/benchmarks.md](docs/benchmarks.md#whole-programs-fused-prototype).

## Documentation & contributing

- **User docs & technical report:** [sofeikov.github.io/hotkernels](https://sofeikov.github.io/hotkernels/)
- **Full benchmarks & caveats:** [docs/benchmarks.md](docs/benchmarks.md)
- **Kernel findings & design:** [docs/kernel-findings.md](docs/kernel-findings.md) · [docs/core-design.md](docs/core-design.md)
- **Development, judge, CI runners & releases:** [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## License

MIT — see [LICENSE](LICENSE).
