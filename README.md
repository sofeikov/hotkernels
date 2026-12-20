<h1 align="center">hotkernels</h1>

<p align="center">
  <b>Hand-written ARM64 NEON and x86-64 AVX2 kernels behind single NumPy calls.</b><br>
  One line to install, no changes to your code, bit-identical to NumPy by default.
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

`hotkernels.install()` patches NumPy in place so supported calls run hand-tuned assembly kernels (or fast C where assembly does not beat the compiler). Any array, dtype, or argument a kernel does not handle falls back to NumPy with ~1 ns overhead.

## Install & quickstart

```bash
pip install hotkernels
```

```python
import numpy as np
import hotkernels

hotkernels.install()            # NumPy now uses the kernels across the process

x = np.random.standard_normal(1_000_000)
x[x > 0]                        # served by a kernel
np.clip(x, 0, 1)                # served by a kernel
x[::2].sum()                    # strided view: falls back to NumPy unchanged

print(hotkernels.report())      # what is installed, and call counts per kernel
hotkernels.uninstall()          # restores NumPy
```

- **Run unmodified scripts or test suites:** `python -m hotkernels script.py` (or `-m pytest`, `--replay`, `--report`, `--profile usage.json`).
- **Opt-in PEP 523 replay:** `hotkernels.install(replay=True)` enables trace replay, loop-IR lowering, and AOT fused-kernel execution for unmodified NumPy loops on CPython 3.12–3.14 GIL builds (clean no-op on 3.11 and unsupported platforms).
- **Opt-in inexact kernels:** `hotkernels.install(inexact=True)` adds 24 within-tolerance kernels (float32/float64 `np.cumsum`, clean-room float64 `arctan2`/`cos`/`sin`/`exp`/`cbrt`/`tanh`/`log`/`log1p`/`tan`/`hypot`/`power` and float32 `cos`/`sin`/`exp`/`log`/`tanh`/`arctan2` within 1 ULP, and power-of-two/smooth `np.fft.fft`/`ifft`/`rfft`/`irfft`).
- **Scoped activation:** `with hotkernels.enabled():` installs kernels for one block and restores the prior state on exit.
- **Portable everywhere:** Prebuilt wheels target macOS Apple Silicon (ARM64) and Linux x86-64 (`x86-64-v3`: AVX2, FMA, BMI1/2, LZCNT, MOVBE, POPCNT). On older CPUs or other platforms, `install()` is a safe no-op and `report()` explains why.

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
| `x[mask] = 0.0`, half selected | float64 | 22.1x | 18.2x |
| `np.isin(x, eight_values)` | int64 | 19.0x | 20.7x |
| `np.sum(x)` | uint8 | 13.2x | 52.0x |
| `np.cumsum(x)` | int64 | 12.2x | 4.87x |
| `np.histogram(x, 50, (-3.0, 3.0))` | float64 | 9.42x | 8.73x |
| `np.argmax(x)` | float32 | 8.96x | 1.37x |
| `np.clip(x, -0.5, 0.5)` | float32 | 7.62x | 1.05x |

On x86-64, NumPy already ships AVX2 loops for `argmax`, `clip`, and `astype`, so those operations gain less there than on Apple Silicon. See [docs/benchmarks.md](docs/benchmarks.md) for all 28 Python statements (16 and 1M elements), all 48 native kernel benchmarks against `clang -O3`, and full methodology caveats.

## What it covers

100 kernels serve **40 NumPy operations** and **4 `bottleneck` functions** (when `bottleneck` is imported):

| Area | Operations |
|---|---|
| **Selection & masking** | `x[mask]`, `np.compress`, `np.extract`, `x[mask] = v`, `np.putmask`, `np.copyto`, `x[idx]`, `x[idx] = v`, `np.take`, `np.put`, `np.nonzero`, `np.flatnonzero`, `np.argwhere`, `np.where` |
| **Reductions & scans** | `np.sum`, `np.mean`, `np.count_nonzero`, `m.any`, `np.cumsum`, `np.cumprod` (`axis=0`), `np.maximum.accumulate`, `np.fmax.accumulate`, `np.fmax.reduceat` / `np.maximum.reduceat` |
| **Sorting, search & stats** | `np.sort`, `np.argsort`, `np.lexsort`, `np.argmax`, `np.argmin`, `np.nanargmax`, `np.median`, `np.quantile`, `np.percentile`, `np.histogram`, `np.bincount`, `np.unique`, `np.isin`, `np.searchsorted`, `np.digitize`, `np.interp` |
| **Math & FFT (`inexact=True`)** | `np.arctan2`, `np.cos`, `np.sin`, `np.exp`, `np.cbrt`, `np.tanh`, `np.log`, `np.log1p`, `np.tan`, `np.hypot`, `np.power` / `**` (float64), `np.cos`, `np.sin`, `np.exp`, `np.log`, `np.tanh`, `np.arctan2` (float32, ≤ 1 ULP), `np.fft.fft`, `ifft`, `rfft`, `irfft` (complex128/float64/complex64/float32), float `np.cumsum` |
| **Small arrays & bottleneck** | Fast C loops and ufunc dispatch bypassing NumPy wrapper overhead on small arrays; `bottleneck.nanmean`, `nanstd`, `nanmin`, `nanmax`, `nanmedian` |

Full dtype, shape, and fallback rules are in [What gets faster](https://sofeikov.github.io/hotkernels/start/#what-gets-faster).

## Why trust it

| Check | Evidence |
|---|---|
| **Bit-identical by default** | 76 of 100 kernels match NumPy (64) or `bottleneck` (12) bit for bit, including NaN, infinities, signed zeros, ties, and denormals; the 24 inexact kernels require `install(inexact=True)`. |
| **Checked from Python** | **771,485** calls on ARM64 and **771,632** on x86-64 match NumPy outputs, exceptions, and warnings; all **47,234** tests in NumPy's own test suite give the same outcome with `hotkernels` installed. |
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

## Whole-expression fusion (prototype)

This repository also contains a prototype lazy array layer in [`prototypes/lazy/`](prototypes/lazy/README.md) (not part of the PyPI package) that records float64 NumPy calls into a graph and executes whole expressions in one pass over memory using 81 fused kernels, falling back to `hotkernels.install()` for calls it cannot fuse:

```python
from prototypes.lazy import fuse, get_lazy

fuse.enable()      # turns on fused kernels and hotkernels.install()
np = get_lazy()    # drop-in module for `import numpy as np`
```

On large array expressions where `install()` alone gains nothing, fusion speeds up `cavity_flow` (**2.80x** M1 Pro / **3.09x** i5-14600KF), `hdiff` (**2.34x** / **2.31x**), and `veros_eos` (**1.68x** / **1.69x**); on small arrays, graph construction costs more than it saves. See [prototypes/lazy/README.md](prototypes/lazy/README.md) and [docs/benchmarks.md](docs/benchmarks.md#whole-programs-fused-prototype).

## Documentation & contributing

- **User docs & technical report:** [sofeikov.github.io/hotkernels](https://sofeikov.github.io/hotkernels/)
- **Full benchmarks & caveats:** [docs/benchmarks.md](docs/benchmarks.md)
- **Kernel findings & design:** [docs/kernel-findings.md](docs/kernel-findings.md) · [docs/core-design.md](docs/core-design.md)
- **Development, judge, CI runners & releases:** [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## License

MIT — see [LICENSE](LICENSE).
