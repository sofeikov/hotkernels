# hotkernels

Fast kernels for the NumPy operations where NumPy is slow: hand-written ARM64 NEON and x86-64 AVX2 assembly where it beats the compiler and plain C where it does not, which `hotkernels.install()` puts behind single NumPy calls in unmodified code. On top of them, a prototype lazy layer in this repository writes NumPy code down as a graph and computes whole expressions with fused kernels in one pass over memory, leaving the calls it cannot fuse to the kernels of `install()` and the rest to NumPy.

```python
import hotkernels
hotkernels.install()
```

The lazy layer with fusion is a prototype, run from a checkout of this repository and not part of the package ([Using the lazy layer](#using-the-lazy-layer-prototype)):

```python
from prototypes.lazy import fuse, get_lazy

fuse.enable()      # fused kernels on, with hotkernels.install() in effect
np = get_lazy()    # where `import numpy as np` stood
```

Kernels are written by coding agents iterating against a judge. The judge checks every kernel against NumPy and times it against NumPy and naive `clang -O3` C.

There are 81 kernels, for 34 NumPy operations and four functions of bottleneck, on two architectures written separately against the same specs: ARM64 NEON for Apple Silicon, and x86-64 AVX2 for Linux on processors of the x86-64-v3 level. Seventy return NumPy's result, or bottleneck's, bit for bit, and `install()` installs 69 of them: one-dimensional `np.nonzero` has two kernels, of which `nonzero_from_bool` serves it ([docs/nonzero-from-design.md](docs/nonzero-from-design.md)). One of the 69, `np.arctan2`'s exact kernel, reproduces macOS's C library and is installed on Apple Silicon only, after `install()` has compared it with that library. Eleven kernels are within a declared tolerance and are installed on request (`install(inexact=True)`): the two float `np.cumsum` kernels, five clean-room `float64` transcendental kernels (`atan2_inexact_f64`, `cos_inexact_f64`, `sin_inexact_f64`, `exp_inexact_f64`, and `cbrt_inexact_f64`, each within 1 ULP of exact on both ARM64 and x86-64), and four clean-room FFT kernels (`fft_inexact_c128`, `fft_cols_inexact_c128`, `fft_smooth_inexact_c128`, and `fft_inexact_c64`, serving `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, and `np.fft.irfft` on `complex128`, `float64`, `complex64`, and `float32` within relative L2 error `16 * eps * max(1, log2(n))` on both architectures).

Which calls are served, on which element types and under what conditions, is in [Getting started](https://sofeikov.github.io/hotkernels/start/#what-gets-faster). How each kernel works, and where assembly could not win, is in [docs/kernel-findings.md](docs/kernel-findings.md). How the lazy layer and fusion work is in [docs/lazy-design.md](docs/lazy-design.md) and [docs/lazy-fusion-design.md](docs/lazy-fusion-design.md).

## At a glance

- **`install()` on whole programs, unmodified: 1.00x to 6.00x on nineteen,** the 6.00x this repository's example at its small size on an Apple M4 Max. empyrical's risk statistics on 6 series of 50,400 daily returns run 3.93x faster and scikit-learn's classifier metrics on a million predictions 3.48x on an Apple M1 Pro; a pandas filter is 5.76x on an Apple M4 Max. Ten of the nineteen gain under 1.15x. See [Whole programs](#whole-programs).
- **`install()` on single calls is faster still.** `x[mask]` on 1,048,576 float32 elements, half selected, is 30.0x faster from Python on the M1 Pro and 18.2x on an Intel Core i5-14600KF. See [NumPy calls from Python](#numpy-calls-from-python).
- **`install()` with fusion, against plain NumPy, on programs that are expressions on large arrays:** a lid-driven cavity flow on a grid of 401 × 401 is 2.80x faster on the M1 Pro and 3.09x on the i5-14600KF, a weather model's horizontal diffusion on 256 × 256 × 160 points 2.34x and 2.31x, an ocean model's equation of state on 204 × 204 × 26 points 1.68x and 1.69x. `install()` alone gives these three 0.97x to 1.06x. perlin-numpy's fractal noise on an image of 2,048 × 2,048 is 1.96x and 2.04x, where `install()` alone gives it 1.00x on the i5-14600KF. See [Whole programs, fused](#whole-programs-fused-prototype).
- **Fusion adds nothing where `install()` already serves the calls.** The pandas filter on 30 million elements is 5.14x both ways on the M1 Pro, and scikit-learn's metrics are 3.56x with `install()` and 3.50x with fusion on top, timed together by the fusion tool (3.48x for `install()` in the run of the bullet above).
- **It loses on small arrays,** where each call it makes at once costs more than NumPy's own. A decision by `np.argmin` on 81,920 samples is 1.65x with `install()` and 1.20x with fusion on the M1 Pro; Karpathy's character RNN is 0.98x of plain NumPy there and 0.97x on the i5-14600KF.

## Results

**What a program gains depends on how much of its time is spent in calls a kernel takes: from nothing to 6x in the nineteen programs measured with `install()`, and with fusion on top of it up to 3.09x on programs where `install()` alone gains nothing, since their time is in expressions.** A single NumPy call gains more. The sections below go from whole programs, with `install()` and then with fusion on top of it, down to single calls and then to the kernels themselves. Every figure is from native hardware and is given with its machine and size.

### Whole programs

Programs run unmodified, on plain NumPy and again after `hotkernels.install()`, with the results compared bit for bit:

<img src="docs/images/speedup-programs.svg" alt="Bar chart of how many times faster nineteen whole programs run with hotkernels installed, from 6.00x for examples/workload.py and 5.76x for a pandas filter down to 1.00x for min_char_rnn and astropy_timeseries. The table below has every value.">

| Program | What it does | Machine | Size | NumPy | With hotkernels | Faster by |
|---|---|---|---|---|---|---|
| `example` | [examples/workload.py](examples/workload.py): clean a signal, summarise an image, look up ids (ours) | M4 Max | S | 31 ms | 5.17 ms | 6.00x |
| `pandas_filter` | pandas: `s[s > 0]` on a float64 Series | M4 Max | M | 117 ms | 20.4 ms | 5.76x |
| `empyrical_stats` | empyrical: risk and return statistics of daily return series | M1 Pro | 6 series of 50,400 daily returns | 1,303.5 ms | 331.7 ms | 3.93x |
| `sklearn_metrics` | scikit-learn: ROC, precision-recall, calibration, confusion matrix | M1 Pro | 1,000,000 binary predictions, 300,000 over 10 classes | 994.6 ms | 285.8 ms | 3.48x |
| `mlp_train` | Training a two-layer perceptron by mini-batch gradient descent (ours) | M1 Pro | 12,000 examples of 784 inputs, 256 hidden units, 2 epochs | 311.5 ms | 141.4 ms | 2.20x |
| `azimint_hist` | NPBench: mean intensity per radial bin, by two histograms | M4 Max | M | 81.9 ms | 48.3 ms | 1.70x |
| `flame` | A fractal flame renderer (ours) | M4 Max | M | 99 ms | 63.2 ms | 1.57x |
| `make_decision` | numpy-benchmarks: nearest of 32 symbols for each sample, by `np.argmin` | M4 Max | M | 90.6 ms | 58.7 ms | 1.54x |
| `trimesh_mesh` | trimesh: build, measure, sample, section and subdivide a triangle mesh | M1 Pro | 81,920 faces, 200,000 surface samples | 179.6 ms | 141 ms | 1.27x |
| `azimint_naive` | NPBench: mean intensity per radial bin, one mask per bin | M4 Max | M | 94.6 ms | 82.7 ms | 1.14x |
| `mandelbrot2` | NPBench: escape-time Mandelbrot set, escaped points dropped | M4 Max | M | 115 ms | 102 ms | 1.12x |
| `particle_filter` | A bootstrap particle filter tracking a target (ours) | M1 Pro | 100,000 particles, 100 steps | 895.4 ms | 804.1 ms | 1.11x |
| `equalize_hist` | scikit-image: `exposure.equalize_hist` on a float64 image | M4 Max | M | 103 ms | 93.3 ms | 1.10x |
| `pandas_sales` | pandas: filters, group-by, pivot, resample, rolling, merge on a table of sales | M1 Pro | 2,000,000 sales in 200 stores over 365 days | 477.6 ms | 446.5 ms | 1.07x |
| `skimage_pipeline` | scikit-image: CLAHE, Otsu, labels, region properties, Canny, HOG | M1 Pro | 4 images of 1,024 × 1,024 | 1,180.2 ms | 1,152.8 ms | 1.02x |
| `veros_ocean` | Three routines of the Veros ocean model, from pyhpc-benchmarks | M1 Pro | a grid of 204 × 204 × 26 points | 491.1 ms | 488.1 ms | 1.01x |
| `mandelbrot1` | NPBench: escape-time Mandelbrot set, masks over the whole grid | M4 Max | M | 106 ms | 105 ms | 1.01x |
| `min_char_rnn` | Karpathy's min-char-rnn.py, a character-level recurrent network | M1 Pro | 300 iterations, 100 hidden units, a vocabulary of 1,000 | 1,626.3 ms | 1,623.9 ms | 1.00x |
| `astropy_timeseries` | Astropy: sigma clipping, biweight, Lomb–Scargle periodograms, Bayesian blocks | M1 Pro | 10 light curves of 5,000 points, 4 images of 1,024 × 1,024 | 1,534.9 ms | 1,529.3 ms | 1.00x |

- **Apple M1 Pro rows** are ten applications at the larger of their two sizes: `uv run --group apps delivery apps --profile --record` and the same with `--set second`, the best of 7 alternating rounds, at load averages of 2.95 and 3.41, so the times are rough. At their smaller sizes the ten gain 1.00x to 3.52x. Both sizes, the calls each program makes and where its time goes are in [delivery/results/apple-m1-pro-apps.md](delivery/results/apple-m1-pro-apps.md) and [apple-m1-pro-apps-second.md](delivery/results/apple-m1-pro-apps-second.md), and what follows from them in [docs/applications-findings.md](docs/applications-findings.md) and [docs/applications-second-findings.md](docs/applications-second-findings.md).
- **On an Intel Core i5-14600KF** the first five applications run 1.02x to 3.61x faster at their larger size (`sklearn_metrics` 3.61x, `empyrical_stats` 1.96x, `trimesh_mesh` 1.31x, `mlp_train` 1.17x, `min_char_rnn` 1.02x) and the second five 1.02x to 1.25x, results identical, from the same commands at load averages of 0.73 and 0.68, profiled in user space: [delivery/results/intel-r-core-tm-i5-14600kf-apps.md](delivery/results/intel-r-core-tm-i5-14600kf-apps.md) and [intel-r-core-tm-i5-14600kf-apps-second.md](delivery/results/intel-r-core-tm-i5-14600kf-apps-second.md). Why `mlp_train` and `empyrical_stats` gain less than on the M1 Pro is in [docs/applications-findings.md](docs/applications-findings.md#x86-64-the-five-on-the-intel-core-i5-14600kf), and the second five in [docs/applications-second-findings.md](docs/applications-second-findings.md#x86-64-the-five-on-the-intel-core-i5-14600kf).
- **Apple M4 Max rows** are nine workloads from `uv run --group workloads delivery workloads --record`, the best of alternating runs, at a load average of 2.12. A workload's size is set by its run time: M is about 100 ms on plain NumPy and S about 10 ms. Both sizes are in [delivery/results/apple-m4-max-workloads.md](delivery/results/apple-m4-max-workloads.md); the design is [docs/workloads-design.md](docs/workloads-design.md), and the nightly runs are drawn on the site's [Over time](https://sofeikov.github.io/hotkernels/report/history/) page.
- **"Ours" marks a program written in this repository.** The others are libraries called as a user calls them, or published benchmarks copied unchanged. `examples/workload.py` was written to show the effect of the one line and uses eleven of the served operations; on the M1 Pro, on two million elements, it runs in 45 ms on plain NumPy and 8.4 ms with hotkernels.
- **Ten of the nineteen gain under 1.15x.** Where their time goes instead, program by program, is in the findings documents above.
- **On x86-64, the programs of the fusion corpus are timed eagerly under `install()` as well,** on the Intel Core i5-14600KF at the corpus's large size, pinned to one performance core with one BLAS thread (the `install()` column of [docs/lazy-fusion-design.md](docs/lazy-fusion-design.md#another-processor)): `sklearn_metrics` 3.24x, `example` 2.61x, `empyrical_stats` 2.17x, `make_decision` 1.63x, `flame` 1.57x, `azimint_hist` 1.52x, `pandas_filter` 1.23x, `trimesh_mesh` 1.16x, and the other sixteen 1.00x to 1.17x. Two are behind plain NumPy, `azimint_naive` at 0.85x and `mandelbrot2` at 0.94x; unpinned, `azimint_naive`'s two eager runs were level, and why the installed run is slower pinned has not been looked into. Recording the applications with their profile on x86-64 is [issue 205](https://github.com/sofeikov/hotkernels/issues/205).

### Whole programs, fused (prototype)

The same kind of programs, run with the lazy layer's stand-in where `import numpy as np` stood and `fuse.enable()`, which keeps `hotkernels.install()` in effect: an expression the graph holds is computed by fused kernels in one pass, a call that cannot be fused goes to the kernels of `install()` where one takes it, and the rest to NumPy. Against the program on plain NumPy, with the eager program under `install()` beside it:

| Program | What it does | Machine | Size | NumPy | `install()` | `install()` + fusion | `install()` vs NumPy | `install()` + fusion vs NumPy |
|---|---|---|---|---|---|---|---|---|
| `pandas_filter` | pandas: `s[s > 0]` on a float64 Series | M1 Pro | 30,000,000 elements | 174.29 ms | 33.91 ms | 33.91 ms | 5.14x | 5.14x |
| `example` | [examples/workload.py](examples/workload.py) (ours) | M1 Pro | two million elements | 44.96 ms | 8.51 ms | 8.88 ms | 5.28x | 5.06x |
| `sklearn_metrics` | scikit-learn: ROC, precision-recall, calibration, confusion matrix | M1 Pro | 1,000,000 binary predictions, 300,000 over 10 classes | 981.12 ms | 275.67 ms | 280.26 ms | 3.56x | 3.50x |
| `cavity_flow` | npbench: lid-driven cavity flow, stencils assigned into a grid | M1 Pro | a grid of 401 × 401, 20 steps | 158.91 ms | 158.62 ms | 56.67 ms | 1.00x | 2.80x |
| `hdiff` | npbench: horizontal diffusion, a weather-model stencil | M1 Pro | a grid of 256 × 256 × 160 | 69.78 ms | 66.34 ms | 29.87 ms | 1.05x | 2.34x |
| `veros_eos` | Veros ocean model: equation of state | M1 Pro | a grid of 204 × 204 × 26 | 125.15 ms | 128.66 ms | 74.47 ms | 0.97x | 1.68x |
| `wave` | The wave equation in two dimensions, after Langtangen and Linge's `wave2D_u0.py` (ours) | M1 Pro | a grid of 200 × 200, 500 steps | 103.97 ms | 104.70 ms | 76.21 ms | 0.99x | 1.36x |
| `gray_scott` | Gray-Scott reaction and diffusion, after Rougier's *From Python to Numpy* (ours) | M1 Pro | 256 × 256 cells, 200 steps | 121.51 ms | 121.79 ms | 85.11 ms | 1.00x | 1.43x |
| `particle_filter` | A bootstrap particle filter (ours) | M1 Pro | 100,000 particles, 40 steps | 365.67 ms | 327.42 ms | 255.46 ms | 1.12x | 1.43x |
| `make_decision` | numpy-benchmarks: nearest of 32 symbols for each sample | M1 Pro | 81,920 samples | 144.90 ms | 87.61 ms | 121.08 ms | 1.65x | 1.20x |
| `regression` | A linear regression by gradient descent (ours) | M1 Pro | 200,000 examples of 16 features, 20 steps | 41.96 ms | 41.58 ms | 35.57 ms | 1.01x | 1.18x |
| `veros_tke` | Veros ocean model: turbulent kinetic energy | M1 Pro | a grid of 204 × 204 × 26 | 100.72 ms | 98.25 ms | 87.08 ms | 1.03x | 1.16x |
| `char_rnn` | Karpathy's min-char-rnn.py | M1 Pro | 30 iterations, 100 hidden units | 31.90 ms | 28.40 ms | 32.65 ms | 1.12x | 0.98x |
| `sklearn_metrics` | scikit-learn: ROC, precision-recall, calibration, confusion matrix | i5-14600KF | 1,000,000 binary predictions, 300,000 over 10 classes | 1,025.79 ms | 316.25 ms | 321.34 ms | 3.24x | 3.19x |
| `cavity_flow` | npbench: lid-driven cavity flow, stencils assigned into a grid | i5-14600KF | a grid of 401 × 401, 20 steps | 199.82 ms | 199.33 ms | 64.73 ms | 1.00x | 3.09x |
| `example` | [examples/workload.py](examples/workload.py) (ours) | i5-14600KF | two million elements | 36.63 ms | 14.06 ms | 14.15 ms | 2.61x | 2.59x |
| `hdiff` | npbench: horizontal diffusion, a weather-model stencil | i5-14600KF | a grid of 256 × 256 × 160 | 178.19 ms | 167.70 ms | 77.03 ms | 1.06x | 2.31x |
| `veros_eos` | Veros ocean model: equation of state | i5-14600KF | a grid of 204 × 204 × 26 | 234.84 ms | 235.21 ms | 139.26 ms | 1.00x | 1.69x |
| `veros_tke` | Veros ocean model: turbulent kinetic energy | i5-14600KF | a grid of 204 × 204 × 26 | 176.90 ms | 169.86 ms | 128.05 ms | 1.04x | 1.38x |
| `particle_filter` | A bootstrap particle filter (ours) | i5-14600KF | 100,000 particles, 40 steps | 388.52 ms | 356.90 ms | 328.66 ms | 1.09x | 1.18x |
| `make_decision` | numpy-benchmarks: nearest of 32 symbols for each sample | i5-14600KF | 81,920 samples | 116.34 ms | 71.56 ms | 98.67 ms | 1.63x | 1.18x |
| `black_scholes` | dpbench: Black-Scholes option pricing | i5-14600KF | 2,000,000 options | 78.88 ms | 78.76 ms | 70.58 ms | 1.00x | 1.12x |
| `char_rnn` | Karpathy's min-char-rnn.py | i5-14600KF | 30 iterations, 100 hidden units | 22.36 ms | 19.37 ms | 23.16 ms | 1.15x | 0.97x |
| `attention` | A transformer block in float32 (ours) | i5-14600KF | 256 tokens of width 256, 4 heads, 4 blocks | 53.93 ms | 53.94 ms | 58.24 ms | 1.00x | 0.93x |
| `azimint_naive` | NPBench: mean intensity per radial bin, one mask per bin | i5-14600KF | 200,000 elements | 60.97 ms | 71.51 ms | 71.56 ms | 0.85x | 0.85x |

- **Apple M1 Pro rows** are from `uv run --group apps --group workloads python -m prototypes.lazy.programs.fusion_time --size large`, macOS, CPython 3.13, NumPy 2.5.5, the ways timed in turn and the quickest of 5 rounds, at load averages of 1.7 to 2.2. The twenty-six programs of the corpus timed that day are in [docs/lazy-fusion-design.md](docs/lazy-fusion-design.md#the-tables-taken-again-in-turn). `wave` and `gray_scott` were added to the corpus later, to set the limit below which nothing is fused, and timed by themselves with the same command at a load average of 16, with other work running; the ratios are the figure to read ([Planning](docs/lazy-fusion-design.md#planning)).
- **Intel Core i5-14600KF rows** are from the same command under Linux, CPython 3.13, NumPy 2.5.5, pinned to one performance core with one BLAS thread (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6`) while other work ran, at load averages of 2.1 to 3.5. So a program's matrix products run on one thread there, and the two machines' tables are not expected to agree. All twenty-six of that day are in [docs/lazy-fusion-design.md](docs/lazy-fusion-design.md#another-processor). There, 78 of the 81 fused kernels are their compiled C, which clang vectorises as well as the assembly the tool writes for that processor.
- **The columns.** NumPy is the program on plain NumPy with nothing installed, and every ratio is against it. `install()` is the same eager program after `hotkernels.install()`, what the package gives. `install()` + fusion is the program with the stand-in and `fuse.enable()`, with `install()` in effect. The results of the ways under `install()` are compared bit for bit before anything is printed. `fusion_time --plain` adds the lazy and fused runs with nothing installed, which is not how the layer is used; the design gives them as a secondary table.
- **Where a program is expressions on large arrays, the gain is fusion's.** `install()` alone gives the cavity flow, the horizontal diffusion and the equation of state 0.97x to 1.06x, and fusion takes them to 1.68x to 3.09x.
- **A program in both tables has two `install()` figures, from two tools.** On the M1 Pro `sklearn_metrics` is 3.48x under `install()` in [Whole programs](#whole-programs), from `delivery apps` (994.6 ms against 285.8 ms), and 3.56x here, from `fusion_time` (981.12 ms against 275.67 ms); `example` on two million elements is 5.36x in the note under that table and 5.28x here. The program and its size are the same. The runs are not: different days and load averages, a different number of rounds, and `fusion_time` times four ways in turn where `delivery apps` alternates two. A difference of a few percent between the tables is the timing, so compare a figure with the others in its own table. `particle_filter`, `char_rnn` and `make_decision` are at another size or on another machine in the two tables, and `pandas_filter` and `empyrical_stats` are not in both on the same machine.
- **Where the time is in calls `install()` serves, fusion keeps the gain and adds nothing.** The pandas filter, `example` and `sklearn_metrics` are within 4% of the eager program under `install()` on both machines.
- **Where it loses.** On small arrays each call the layer makes at once costs more than NumPy's own: `make_decision` keeps 1.18x to 1.20x of NumPy but is 0.72x to 0.74x of the eager program under `install()` ([what a call made at once costs](docs/lazy-fusion-design.md#what-a-call-made-at-once-costs)), and the character RNN is behind plain NumPy on both machines. On the i5-14600KF the transformer block is 0.93x, the layer's own cost, and `azimint_naive` is 0.85x, which is the eager run under `install()` when pinned, as the bullets above say; fused it is level with that run.
- **Ten programs from other codebases** (perlin-numpy, the convolutional network of *Deep Learning from Scratch*, Matplotlib's hill shading, pvlib's solar position, scikit-image's colour difference, scikit-learn's perceptron, SALib, prysm, Astropy's models and python_speech_features), fused under `install()` against plain NumPy at their large size, the quickest of 7 rounds: 0.94x to 2.04x on the i5-14600KF, perlin-numpy 2.04x, Matplotlib's hill shading 1.23x, prysm 1.15x and scikit-learn's perceptron 0.94x; 0.98x to 1.96x on the M1 Pro, perlin-numpy 1.96x and Astropy's models 1.16x. Since those rounds perlin-numpy's sums of a product with `np.dstack` read the stacked arrays themselves, and make a column such as `x - 1` as they read it: timed by itself, the quickest of 7 rounds, it is 230 ms fused where it was 316 ms on the M1 Pro (4.89x of plain NumPy where it was 3.52x), and 431 ms fused where it was 757 ms on the i5-14600KF (4.82x of plain NumPy where it was 2.78x, and 2.78x of `install()`: [docs/lazy-shapes-design.md](docs/lazy-shapes-design.md#arrays-side-by-side-summed-along-the-new-axis)). `install()` alone gains on one of them on the i5-14600KF, the convolutional network, 1.08x. At their small size seven of the ten are behind NumPy on the i5-14600KF and eight on the M1 Pro, at 0.83x to 0.99x. They are in [docs/lazy-codebases-findings.md](docs/lazy-codebases-findings.md).

### NumPy calls from Python

One Python statement, timed from call to result on plain NumPy and after `hotkernels.install()`. The figure is how many times faster the statement is, on arrays of 16 and of 1,048,576 elements:

| Statement | Elements | M1 Pro: 16 | M1 Pro: 1,048,576 | M4 Max: 1,048,576 | i5-14600KF: 16 | i5-14600KF: 1,048,576 |
|---|---|---|---|---|---|---|
| `np.argmax(x)` | float32 | 15.3x | 8.90x | 9.38x | 15.1x | 1.31x |
| `x.argmax()` | float32 | 3.94x | 8.88x | 9.48x | 3.80x | 1.26x |
| `np.clip(x, -0.5, 0.5)` | float32 | 10.4x | 7.98x | 5.39x | 7.84x | 1.04x |
| `np.clip(x, -0.5, 0.5)` | float64 | 8.79x | 3.18x | 2.55x | 6.84x | 1.06x |
| `x[mask]`, half selected | float32 | 2.28x | 30.0x | 28.6x | 2.47x | 18.2x |
| `x[mask]`, half selected | float64 | 2.32x | 15.8x | 16.6x | 2.43x | 9.97x |
| `x[mask] = 0.0`, half selected | float64 | 5.76x | 20.3x | 21.9x | 7.20x | 17.7x |
| `np.nonzero(mask)`, few selected | bool | 1.24x | 13.5x | 13.1x | 1.23x | 12.4x |
| `np.nonzero(m)`, rows of 22, few True | bool | 1.36x | 27.1x | — | 1.50x | 23.8x |
| `np.cumsum(x)` | int64 | 1.89x | 12.3x | 11.2x | 1.99x | 5.39x |
| `x.astype(np.float32)` | uint8 | 1.71x | 5.02x | 5.89x | 1.90x | 1.04x |
| `np.sum(x)` | uint8 | 32.5x | 14.9x | 14.7x | 34.9x | 49.9x |
| `np.count_nonzero(x)` | float64 | 3.47x | 3.56x | 3.34x | 2.94x | 4.24x |
| `np.histogram(x, 50, (-3.0, 3.0))` | float64 | 6.88x | 9.35x | 8.77x | 6.66x | 8.27x |
| `np.bincount(x)` | uint8 | 2.18x | 6.74x | 6.94x | 2.85x | 4.13x |
| `np.isin(x, eight_values)` | int64 | 63.4x | 18.1x | 15.9x | 68.0x | 22.9x |
| `np.searchsorted(a, v)` | float64 | 1.49x | 8.14x | 8.05x | 1.49x | 3.65x |
| `np.searchsorted(a, v, side='right')` | float64 | 1.41x | 8.79x | 7.93x | 1.44x | 3.66x |
| `np.digitize(x, bins)`, 1,000 bin edges | float64 | 1.12x | 26.9x | 28.0x | 1.15x | 4.51x |
| `np.interp(x, xp, fp)` | float64 | 4.61x | 22.8x | 15.8x | 3.67x | 5.43x |
| `np.cumsum(mask)`, half True | bool | 2.73x | 17.5x | — | 3.01x | 9.14x |
| `np.maximum.accumulate(x)` | int64 | 2.39x | 14.2x | — | 2.55x | 5.96x |
| `np.fmax.accumulate(x)` | float64 | 2.38x | 12.9x | — | 2.63x | 4.75x |
| `np.fmax.reduceat(x, starts)`, runs of 16, 5% NaN | float64 | 2.77x | 3.06x | — | 2.53x | 11.6x |
| `m.any(axis=1)`, rows of 22 | bool | 4.78x | 24.1x | — | 5.12x | 42.0x |
| `np.bincount(x)`, codes 0 to 63 | int16 | 3.85x | 9.39x | — | 3.92x | 4.82x |
| `np.bincount(x)`, codes 0 to 63 | int64 | 2.29x | 4.23x | — | 2.34x | 1.96x |
| `np.where(c, a, b)`, half true | float64 | 3.89x | 1.54x | — | 4.37x | 5.41x |

Apple M1 Pro, Apple M4 Max and Intel Core i5-14600KF, NumPy 2.5.5 on each. `uv run delivery time --record`, at load averages of 1.13, 2.02 and 0.74; on the Intel machine the timing thread is pinned to a performance core, and the run is of `v0.4.0` with no other timing running. On the i5-14600KF `np.argmax` and `np.argmin` at 1,048,576 elements vary from run to run: hotkernels takes 45 µs in some runs and up to 66 µs in others, while NumPy stays at 84 to 86 µs, so the same statement is 1.25x to 1.31x in the recorded run and 1.8x to 1.9x in three runs of `uv run delivery time --only argmax` just after it. A dash is a statement not in that machine's recorded run. Every statement at 16, 4,096 and 1,048,576 elements, with its times, is in [delivery/results/apple-m1-pro.md](delivery/results/apple-m1-pro.md), [apple-m4-max.md](delivery/results/apple-m4-max.md) and [intel-r-core-tm-i5-14600kf.md](delivery/results/intel-r-core-tm-i5-14600kf.md).

- **At 16 elements most of the gain is NumPy's own call path being skipped, not the kernel.** `np.clip(x, -0.5, 0.5)` on 16 elements takes 1.5 µs on plain NumPy on the M1 Pro, nearly all of it NumPy's Python wrapper and ufunc machinery, and about 140 ns with hotkernels, which calls the kernel before any of that runs when the bounds are plain numbers and there is no `out`, or `out` is `x` itself.
- **NumPy is a different opponent on x86-64.** It has AVX2 loops of its own for `argmax`, `clip` and `astype` there, so at a million elements those gain 1.0x to 1.9x there, far less than on Apple Silicon. `np.clip(x, lo, hi, out=x)` runs directly in place on x86-64 at every size with no copy; on Apple Silicon it clips through a 4 KB stack buffer.
- **A call no kernel takes costs under a nanosecond more**, or a percent or so where a hook has to read its arguments. On the M1 Pro `x[3]` takes 66.7 ns on plain NumPy and 66.6 ns with hotkernels installed; `np.clip(x, -0.5, None)` takes 1.02 µs and 1.04 µs.
- **The recorded runs time sorts, searches and selections on one array**, called over and over, where the processor learns the branches of NumPy's sort or search on that array. `delivery time` now times them on a pool of arrays, each call on the next, as a program's data comes: there NumPy's default `np.argsort` of 4,096 float64 is about 1.2x slower and its partition up to 5x slower than on one array, so the rows of `argsort`, `sort`, `lexsort`, `searchsorted`, `interp`, `median`, `quantile`, `percentile` and `unique` above understate hotkernels at 4,096 elements and below until the runs are recorded again ([docs/pool-timing-design.md](docs/pool-timing-design.md)).
- **`np.searchsorted` and `np.interp` are timed with as many needles as elements**, and `np.digitize` with 1,000 bin edges. With a sorted array of 1,000 elements and a million needles `np.searchsorted` is 27x faster on either side on the M1 Pro and `np.interp` 19x; on the i5-14600KF they are 4.6x, 4.5x on the right side, and 3.7x. On float32 arrays and needles, which NumPy searches as slowly as float64, the M1 Pro is 11x faster than NumPy with a million needles against a million elements and 32x against 1,000, from `delivery time` on a busy machine and not yet in the table above.
- **Checked from Python.** 724,597 calls on ARM64 (including 724,362 exact and 235 additional Phase 2 FFT checks) and 724,744 on x86-64, whose short-array loops take larger arrays, to NumPy and to bottleneck, give the same result, exceptions and warnings with hotkernels as without, and NumPy's own test suite gives the same outcome for each of its 47,234 tests.

### The kernels as native functions

The judge times each kernel as a native function, against NumPy and against the same loop written in plain C and compiled with `clang -O3`. How many times faster than NumPy each is on an array of 1,048,576 elements, where the fixed cost of a call no longer matters:

<img src="docs/images/speedup-vs-numpy.svg" alt="Bar chart of each kernel's speedup over NumPy at 1,048,576 elements on an Apple M1 Pro and on an Intel Core i5-14600KF, two bars per NumPy call, on a logarithmic scale. Darker bars show the more favourable of the timed cases. The table below has every value.">

| NumPy call | Elements | M1 Pro: vs NumPy | M1 Pro: vs `clang -O3` | M4 Max: vs NumPy | i5-14600KF: vs NumPy |
|---|---|---|---|---|---|
| `np.unique(x, return_inverse=True)`, labels | int64 | 61.5x – 249x | 1.34x – 1.71x | — | 16.5x – 24.3x |
| `m.any(axis=0)`, rows of 31 | bool | 40.5x | 18.0x | — | 37.5x |
| `np.cumsum(x)` | float32 | 29.0x | 7.83x | 20.1x | 13.3x |
| `np.unique(x)`, labels | int64 | 25.4x – 40.0x | 0.98x – 1.57x | — | 70.4x – 83.2x |
| `np.nonzero(m)`, rows of 22 | bool | 22.5x – 35.7x | 3.67x – 14.0x | — | 20.3x – 40.2x |
| `np.cumsum(x)` | float64 | 20.1x | 5.48x | 17.4x | 6.09x |
| `x[mask]` | float32 | 17.3x – 41.7x | 2.70x – 5.70x | 15.6x – 40.4x | 12.6x – 32.7x |
| `np.argsort(x, kind="stable")` | int64 | 17.3x – 64.9x | ships as the C | — | — |
| `np.interp(x, xp, fp)` | float64 | 16.8x | 6.40x | 16.5x | 11.7x |
| `np.sum(x)` | uint8 | 15.7x | 5.07x | 14.0x | 42.1x |
| `np.fmax.accumulate(x)` | float64 | 15.4x – 18.2x | 11.2x – 13.1x | — | 4.85x – 7.00x |
| `np.argsort(x, kind="stable")` | uint64 | 14.7x – 78.0x | ships as the C | — | — |
| `m.any(axis=1)`, rows of 22 | bool | 14.7x – 39.0x | 8.64x – 8.68x | — | 57.8x – 64.7x |
| `np.argsort(x, kind="stable")` | float64 | 13.4x – 17.6x | ships as the C | — | — |
| `np.cumsum(mask)` | bool | 12.9x | 2.06x | — | 11.9x |
| `np.cumsum(x)` | int64 | 12.5x | 1.95x | 11.2x | 5.34x |
| `np.maximum.accumulate(x)` | int64 | 11.1x – 11.3x | 2.83x – 2.90x | — | 5.53x – 5.97x |
| `x[mask]` | float64 | 11.0x – 22.5x | 1.67x – 4.10x | 11.4x – 24.3x | 9.38x – 16.6x |
| `np.histogram(x, bins, range)` | float64 | 9.70x | 3.59x | 8.55x | 7.49x |
| `np.argmax(x)`, `np.argmin(x)` | float32 | 8.82x, 8.86x | 26.6x, 26.7x | 9.57x, 9.17x | 1.90x, 1.90x |
| `np.clip(x, lo, hi)` | float32 | 7.62x – 11.0x | 1.00x – 1.44x | 3.83x – 5.38x | 0.65x – 6.39x |
| `x[mask] = value` | float64 | 7.48x – 21.4x | 4.64x – 19.0x | 11.1x – 23.6x | 7.30x – 18.4x |
| `np.searchsorted(a, v, side='right')` | float32 | 7.06x | 13.7x | — | 9.32x |
| `np.searchsorted(a, v, side='right')` | float64 | 6.89x | 12.8x | 1.46x | 6.58x |
| `np.argmax(x)`, `np.argmin(x)` | float64 | 6.86x, 7.10x | 12.7x, 13.2x | 7.76x, 7.46x | 1.72x, 1.87x |
| `np.bincount(x)` | uint8 | 6.74x | 1.31x | 6.78x | 4.18x |
| `np.searchsorted(a, v)` | float64 | 6.40x | 8.83x | 1.48x | 5.42x |
| `np.bincount(x)` | int16 | 6.39x – 13.2x | 1.71x – 7.13x | — | 3.53x – 6.07x |
| `np.nonzero(mask)` | bool | 5.15x – 19.2x | 2.47x – 8.08x | 3.71x – 21.6x | 3.16x – 19.8x |
| `np.searchsorted(a, v)` | float32 | 5.11x | 6.72x | — | 9.18x |
| `np.bincount(x)` | int64 | 4.97x – 8.96x | 1.25x – 3.52x | — | 2.32x – 3.75x |
| `np.count_nonzero(x)` | float64 | 3.79x | 1.28x | 3.44x | 4.36x |
| `np.clip(x, lo, hi)` | float64 | 3.78x – 5.06x | 1.01x – 1.35x | 1.92x – 2.69x | 0.70x – 1.23x |
| `np.where(c, a, b)` | float32 | 3.60x – 3.62x | 2.80x – 2.82x | — | 2.92x – 6.09x |
| `np.count_nonzero(x)` | int64 | 3.25x | 1.03x | 3.36x | 1.26x |
| `np.sum(x)` | float32 | 3.22x | 1.64x | — | 1.79x |
| `x.astype(np.float32)` | uint8 | 2.68x | ships as the C | 4.41x | 1.05x |
| `np.unique(x, return_counts=True)`, labels | int64 | 2.60x – 22.5x | 1.40x – 10.8x | — | 5.58x – 6.96x |
| `np.sum(x)` | float64 | 1.86x | 1.10x | — | 1.56x |
| `np.isin(x, test)` | int64 | 1.83x – 75.6x | 1.00x – 5.34x | 1.57x – 68.2x | 3.78x – 39.8x |
| `np.searchsorted(a, v, side='right')` | int64 | 1.76x | 5.06x | — | 1.48x |
| `np.searchsorted(a, v)` | int64 | 1.72x | 4.59x | — | 1.45x |
| `np.where(c, a, b)` | float64 | 1.56x | 1.32x – 1.34x | — | 1.54x – 5.53x |
| `np.fmax.reduceat(x, starts)`, one run | float64 | 1.02x | 6.55x – 6.56x | — | 1.21x – 1.22x |
| `x[mask]` | uint8, int8, bool | — | ships as the C | — | 21.5x – 79.6x |
| `x[mask]` | int16, uint16 | — | ships as the C | — | 18.4x – 59.2x |
| `x[mask] = value` | float32, int32 | — | ships as the C | — | 10.9x – 35.8x |
| `np.isin(x, test)` | int32 | — | ships as the C | — | 5.28x – 108x |

Apple M1 Pro and Apple M4 Max with Apple clang 21, Intel Core i5-14600KF on Linux with clang 21.1.8, NumPy 2.5.5 on each. One `uv run judge run <kernel> --record` per kernel; the reports are in [`results/`](results), and every size from 16 to 16,777,216 elements, with confidence intervals, is in [docs/kernel-findings.md](docs/kernel-findings.md).

- **On the M1 Pro all 46 kernels measured there are faster than NumPy at every size measured.** At a million elements the low end of the row is above 5x for 32 of the 44.
- **A range covers the cases a kernel is timed in:** 5% and 50% of the elements selected for the mask kernels, test values close together or far apart for `isin`, several pairs of bounds and kinds of data for `clip`, few and many True for `any`, codes spread over 64 or 1,000 counters or four values for `bincount`, random, rising and 5% NaN data for the running maxima, half or 95% of the condition True for `np.where`, 2 or 10 distinct values in a range of 10 or 256 for `np.unique` (and a range of 2 for its counts, and seven of ten values for its inverse), and for `argsort` keys that differ in all their bits at the low end and values below 1,000 at the high end. `np.searchsorted` and `np.interp` are shown with 1,000 needles.
- **The second column is the one that says whether assembly was worth writing.** A kernel keeps its assembly only if the judge finds it significantly faster than the compiled C; "ships as the C" marks one that did not, on ARM64. The same comparison on x86-64, over all sizes, is in [docs/kernel-findings.md](docs/kernel-findings.md#x86-64).
- **A dash in an M1 Pro cell** is a kernel that has assembly on x86-64 only and ships as its C on ARM64, where the judge has not timed it. **A dash in an M4 Max cell** is a kernel added after that machine's run. The stable `argsort` kernels are one C source for both architectures and appear here for the M1 Pro only.
- **NumPy is a different opponent on x86-64**, with vector loops of its own for several of these calls, and memory is the ceiling sooner, so the two architectures' figures are not expected to agree. `np.clip` shows both: at this size on the i5-14600KF single runs differ by up to 20%, and in the recorded run the float32 kernel is level with NumPy for bounds of (-0.5, 0.5) on random data, behind it on rounded data and ahead of it on data with a few negative zeros. Across sizes it is 1.7x faster at 65,536 elements and 2.0x at 16,777,216 ([docs/kernel-findings.md](docs/kernel-findings.md#sum-count_nonzero-clip-astype)).
- **On the M4 Max most figures are within 15% of the M1 Pro's.** Lower: `np.clip` by about half on both types, `np.searchsorted` from 6.40x to 1.48x, float32 `np.cumsum` from 29.0x to 20.1x. For `np.clip` and `np.searchsorted` the lead over the C is about the same on both machines, so NumPy is what got faster there; why has not been established.
- **How the runs were taken.** On the M1 Pro the `np.searchsorted`, `np.interp` and `np.clip` rows on float32 and float64 are each the mean of ten runs on a machine that was not fully quiet (load average about 3); the other rows are single runs, and the rows for `np.unique` (load average 22, and 7 to 18 for its counts and inverse, `--unlocked`), `argsort` (6 to 13) and `np.where` on float32 (9 to 11, `--unlocked`) were taken on a busy machine and are rough. The M4 Max runs were at 1.3 to 1.9, and the i5-14600KF's pass over its first 23 kernels at 0.5 to 1.2, and its later runs of `np.searchsorted` and `np.interp` on float64 at 2.1 to 2.2 with the processor otherwise idle; its `np.where` on float32 row was taken at 10.4 and is rough. Some runs were made `--unlocked`, because the kernel's spec arrived in the same pull request as its assembly; each report says so. The x86-64 figures are the ones in [docs/kernel-findings.md](docs/kernel-findings.md#x86-64), with the reports supplying the cases its table does not list.
- **Other shapes are in the findings.** `m.any(axis=1)` on rows of 4 is 141x to 280x faster than NumPy on the M1 Pro and on rows of 64 6.47x to 22.0x; `m.any(axis=0)` on rows of 8 is 99x faster, on rows of 64 19x and on rows of 256 5.1x. With 64 needles `np.searchsorted` on float64 is 2.3x faster than NumPy and `np.interp` 15.7x, and a call that short is partly NumPy's fixed cost. `np.fmax.reduceat` is timed here as one run over the whole array, where the kernel and NumPy's loop both run at the speed of the caches; on runs of 16 it is the row in the table from Python.

### What stands behind the numbers

- **Checked against NumPy, not against a description of it.** Every kernel is compared with NumPy's own output on inputs that include NaN, infinities, signed zeros, ties and denormals. Seventy of the 77 match bit for bit, 58 of them NumPy and 12 the functions of bottleneck they stand in for. The seven inexact kernels (float `cumsum`, which regroups additions, and five clean-room float64 math kernels — `atan2_inexact_f64`, `cos_inexact_f64`, `sin_inexact_f64`, `exp_inexact_f64` and `cbrt_inexact_f64` — within 1 ULP of exact on both architectures) stay within a declared error bound.
- **Memory-safe by test.** Each kernel runs with its buffers placed against inaccessible pages, so reading or writing one byte outside them crashes the check.
- **Assembly only where it wins.** Under principle 4 (`docs/core-design.md`), assembly ships on an architecture only when it beats naive C by at least 1.20x overall (or wins clearly at key large sizes, on a primary distribution, or in close placement). `astype` from `uint8` to `float32` ships as C on ARM64; `bincount_u8`, `count_nonzero_f64`, `maskfill_f32` and `clip_f64` ship as C on x86-64; and the three stable `argsort` kernels ship as C on both architectures.

### What the numbers do not say

- **The kernel table times native functions.** From Python a call also pays for NumPy's call path and, for `x[mask]` and `np.nonzero`, for allocating the result. Those figures are under [NumPy calls from Python](#numpy-calls-from-python).
- **Inexact kernels are installed only on request.** Float `np.cumsum` (not monotonic for non-negative input), the clean-room float64 `np.arctan2`, `np.cos`, `np.sin`, `np.exp` and `np.cbrt` kernels (within 1 ULP of exact on both architectures), and the clean-room power-of-two `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft` and `np.fft.irfft` kernels (`complex128`/`float64`, relative $L_2$ error within $16 \varepsilon \max(1, \log_2 n)$ on both architectures) are not bit-identical to NumPy, so they need `hotkernels.install(inexact=True)`.
- **Two results depend on the arguments.** `np.isin` is fast on Apple Silicon when the test values all lie within 65,534 of each other, and ties the C otherwise. On ARM64 `np.clip` with a lower bound of zero, as in `np.clip(x, 0, 1)`, is about 1.3x over the C in cache when the data holds no negative zeros and runs at the speed of the C when one occurs in the first few thousand elements; with an upper bound of `-0.0` it always runs at the speed of the C. Those cases are timed, and are the low ends of those rows.
- **Scalar arguments are verified for the values each spec lists.** `np.clip` is checked with twelve pairs of bounds and `np.histogram` with sixteen bin counts and ranges, not with every possible one.
- **Three machines, one run each for most figures.** Two Apple Silicon machines and one x86-64 processor, several of the runs on a machine in use. On x86-64 the search kernels use gathers, which are fast on the i5-14600KF and slow on some other processors. `judge run` now pools three fresh processes by default (`--rounds`) and records the machine's load average beside every table.
- **`x[mask] = 0.0` against C at 50% selected.** The naive C reference is the branching loop (`if (mask[i]) x[i] = value;`), which mispredicts half the elements; against a branchless load-blend-store loop in plain C, the ARM64 assembly is about 3.8x rather than 19x (while at 5% selected the branching loop is the faster C baseline).

## What is here

- **The judge** (`judge/`): checks a kernel for correctness and memory safety, and reports how fast it is. It runs on macOS ARM64 and on Linux x86-64.
- **Fixture kernels** (`judge/fixtures/`): `argmax_f32`, `compress_f32`, `compress_scratch_f32`, `tally_u8` and `rank_u8`, used to test the judge itself, each with an ARM64 and an x86-64 version.
- **The survey** (`survey/`): measures NumPy against naive C per operation, to decide which kernels are worth writing. It runs on macOS ARM64 and on Linux x86-64. Recorded results for both are in `survey/results/`.
- **Kernels** (`kernels/`): 81 kernels for 34 NumPy operations and four functions of bottleneck, each with a spec, a naive C reference and, where assembly beats the C, an assembly version per architecture: 69 for ARM64 and 71 for x86-64. Each kernel's `attempts.md` lists every optimisation tried, kept or not.
- **The package** (`hotkernels/`): what a user installs. A C extension points NumPy at the kernels, and `install()`, `uninstall()`, `enabled()` and `report()` control it; `profile()` records which NumPy calls a program makes and why hotkernels left each one it did not serve. `install()` installs the 57 kernels that return NumPy's result bit for bit (`np.arctan2`'s exact kernel on Apple Silicon only), and the 12 that return bottleneck's for its `nanmean`, `nanstd`, `nanmin` and `nanmax` once bottleneck is imported (pandas and empyrical call them instead of NumPy's), beside loops of its own such as the selection that serves `np.median`, `np.quantile`, `np.percentile` and bottleneck's `nanmedian`; `install(inexact=True)` adds the eleven within-tolerance kernels (float `cumsum`, clean-room `np.arctan2`, `np.cos`, `np.sin`, `np.exp` and `np.cbrt` on `float64`, and the four FFT kernels serving power-of-two, 2-3-5 smooth, non-last-axis `axis=0`, `n=` padded/truncated, and single-precision `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft` and `np.fft.irfft` on both architectures).
- **The delivery tool** (`delivery/`): tests and times the package from Python. Recorded timings are in `delivery/results/`.
- **The lazy layer with fusion, a prototype** (`prototypes/lazy/`): `get_lazy()` gives a stand-in for the `numpy` module whose arrays write NumPy calls down as a graph ([docs/lazy-design.md](docs/lazy-design.md)), and with `fuse.enable()` an expression on float64 arrays in that graph is computed by fused kernels in one pass, block by block, with NumPy's bits, while `hotkernels.install()` serves the calls it cannot fuse ([docs/lazy-fusion-design.md](docs/lazy-fusion-design.md)). Eighty-one fused kernels in `prototypes/lazy/kernels/`, checked by the judge as the package's kernels are: fifteen written by hand and sixty-six by `prototypes/lazy/make_kernel.py` from the names of their shapes. All eighty-one are NEON assembly on ARM64; on x86-64 three are AVX2 assembly and the other seventy-eight their compiled C. Twenty-seven programs in `prototypes/lazy/programs/corpus.py`, twenty-six of them timed, and ten from other codebases in `codebases.py`, with the tools that time them, mine them for shapes and measure what fusion could still take. Tested in `tests/test_lazy_*.py`. None of it is part of the package.
- **An example** (`examples/workload.py`): a NumPy program written without hotkernels in mind, used to show the effect of the one line.
- **Release tooling** (`release/`, `release-notes/`): the notes each pull request leaves, and the commands that turn them into a release. Publishing to PyPI runs in [`.github/workflows/release.yml`](.github/workflows/release.yml).
- **The documentation site** (`docsite/`): the pages published at [sofeikov.github.io/hotkernels](https://sofeikov.github.io/hotkernels/), with a technical report on how all of this works. Its figures are read from the files above when it is built.

Supported platforms for the package, the judge and the survey: macOS on Apple Silicon (ARM64), and Linux on x86-64. On Linux the package needs a processor with the x86-64-v3 instruction sets (AVX2, FMA, BMI1, BMI2, LZCNT, MOVBE, POPCNT: Intel since 2013, AMD since 2015).

## Using hotkernels

```bash
pip install hotkernels
```

Wheels are published for macOS on Apple Silicon and for Linux on x86-64 (glibc), CPython 3.11 to 3.14. Elsewhere the package installs from its source distribution without a compiler, and `install()` does nothing. In this repository, `uv sync` builds the package from `kernels/`; that needs the Xcode command line tools on macOS, or a C compiler and GNU binutils on Linux.

```python
import numpy as np
import hotkernels

hotkernels.install()            # NumPy now uses the kernels, in the whole process

x = np.random.standard_normal(1_000_000)
x[x > 0]                        # served by a kernel
np.clip(x, 0, 1)                # served by a kernel
x[::2].sum()                    # not something a kernel handles: NumPy does it, as before

print(hotkernels.report())      # what is installed, and how often each kernel ran
hotkernels.uninstall()          # NumPy is exactly as it was
```

- `hotkernels.install(inexact=True)` also installs the kernels that are not bit-identical to NumPy.
- `with hotkernels.enabled():` installs for the duration of a block, and puts hotkernels back as it found it when the block ends; it takes the same arguments as `install()`.
- A kernel takes a call only when the array is a plain contiguous `ndarray` of its element type and every other argument is one it implements. Any other call goes to NumPy as it was written.
- On any other platform, and on an x86-64 processor without the x86-64-v3 instruction sets, `install()` does nothing and `report()` says why.
- `python -m hotkernels script.py [args ...]` runs an unmodified script with hotkernels installed; `-m module` runs a module, and `--report` prints the report at the end.
- `with hotkernels.profile() as p:` records the NumPy calls a block makes, by element type, size and layout, with their time and, for each hooked call no kernel took, the condition it did not meet; `p.save("numpy-usage.json")` writes a file that holds no array values or file names, to attach to an issue. `python -m hotkernels --profile numpy-usage.json script.py` does the same for a script. Calls are watched on Python 3.12 and later; on 3.11 the profile holds the hooked calls only.

## Using the lazy layer (prototype)

The layer is in this repository and not in the package, so it runs from a checkout, with the toolchain the judge needs. From the repository's root:

```bash
uv sync                                        # builds hotkernels from kernels/
uv run python -m prototypes.lazy.build_core    # the layer's C core: optional, the same results without it, only slower
uv run python -m prototypes.lazy.build_fused   # the fused kernels and the module that runs them
```

```python
import numpy
from prototypes.lazy import fuse, get_lazy

fuse.enable()            # True once build_fused has run; also runs hotkernels.install(), unless install=False
np = get_lazy()          # where `import numpy as np` stood; NumPy itself is not patched

weights = np.asarray(numpy.random.standard_normal(1_000_000))
gradient = np.asarray(numpy.random.standard_normal(1_000_000))
w = weights - 0.1 * gradient    # written down, not computed
w.gather()                      # an ndarray with NumPy's bits: one fused kernel call, one pass
fuse.STATS                      # what was planned, which kernels ran, what was left to NumPy
fuse.disable()                  # also uninstalls hotkernels if enable() installed it
```

- **What is fused** is an expression on float64 arrays of additions, subtractions, multiplications, divisions, maxima, minima, square roots, comparisons under `np.where`, `np.radians`, `np.degrees` and a few more, and a sum or a mean along a last axis of two to seven elements, with the arrays of an `np.dstack` read where they are when it adds a product with one. Anything else goes to the kernels of `install()` where one takes the call, and to NumPy otherwise.
- **A call that gives fewer than 32,768 elements is made at once**, as NumPy's call, and not written down. What that costs over NumPy's own call is what a program on small arrays loses. A higher limit would cost the loops of stencils just above it their gain: at 65,536 the `wave` program, whose arrays have 39,204 elements, would be 0.96x of NumPy instead of 1.38x.
- **`get_lazy()` without `fuse.enable()` installs nothing.** For the layer without fusion under the package's kernels, call `hotkernels.install()` yourself.
- [prototypes/lazy/README.md](prototypes/lazy/README.md) has the rest: what is deferred, the page of a program's graphs, and how the layer is tested.

To time it, with the program on plain NumPy against the eager program and the fused run under `install()`:

```bash
uv run --group apps --group workloads python -m prototypes.lazy.programs.fusion_time   # the corpus: NumPy, install(), lazy and fused under install()
uv run --group apps --group workloads python -m prototypes.lazy.programs.fusion_time --plain   # also the lazy runs with nothing installed
uv run --group apps --group workloads python -m prototypes.lazy.programs.limit         # what no fusion could remove, and what the fused run leaves
uv run --group apps --group workloads python -m prototypes.lazy.programs.mine          # which shapes of expression occur, and what they cost
uv run --group apps --group codebases python -m prototypes.lazy.programs.fusion_time --program codebases   # the ten programs of other codebases
uv run python -m prototypes.lazy.make_kernel "sub(V0,mul(S0,V1))"   # write the fused kernel of a shape
uv run python -m prototypes.lazy.laws                               # the laws fusion computes by, and which hold on this machine
uv run --group apps --group workloads python -m prototypes.lazy.programs.candidates   # what each law the layer does not have could take, at most
uv run judge check fuse_add_scaled_f64                              # check a fused kernel, as any other
```

Each tool takes `--size small` or `--size large` (the default) and `--program NAME`, as often as wanted; `fusion_time` and `limit` time the ways in turn, round after round, and `--runs` sets how many. Run them on a machine that is doing nothing else.

## Using the judge

Requires [uv](https://docs.astral.sh/uv/) and a C toolchain: the Xcode command line tools on macOS, or clang and GNU binutils on Linux x86-64.

```bash
uv run judge selftest            # prove the judge catches known-bad kernels
uv run judge check argmax_f32    # lint and correctness for one kernel
uv run judge run argmax_f32      # correctness, then a timing report
```

## Using the survey

```bash
uv run survey run                 # measure every candidate; takes 3 to 15 minutes, by machine
uv run survey run --only argmax   # measure the candidates whose name matches
uv run survey report survey/results/apple-m1-pro.json   # regenerate a report
```

## Using the delivery tool

```bash
uv run delivery check         # every hooked call, with and without hotkernels; one process per core, about a minute
uv run delivery check --jobs 1   # the same in one process, for a crash in a kernel; about 4.5 minutes
uv run delivery check --guard-pages   # the same with every hotkernels array ending at an inaccessible page; add --memory-only and --shard K/N as CI does
uv run delivery sanitize      # the same on a build with AddressSanitizer and UBSan, in build/sanitize; accepts --memory-only and --shard K/N
uv run delivery copies        # the documents' and Python's copies of which call takes which kernel, against the binding; about a second
uv run delivery demo          # run examples/workload.py both ways and compare
uv run delivery time          # time statements from Python; add --record to keep the result
uv run --group workloads delivery workloads   # library and benchmark-suite code, both ways
uv run --group workloads delivery workloads --size M,L --history DIR   # also keep the run under DIR/history/
uv run delivery history       # the kept runs of this machine, from the perf-history branch
uv run delivery history --fusion   # the same for the lazy layer's fusion corpus, installed and fused
uv run delivery numpy-tests   # NumPy's own test suite, both ways at once; about a minute, and CI runs it
uv run --group apps delivery apps --profile   # five whole applications at two sizes, both ways, and where their time goes
uv run --group apps delivery apps --set second --profile   # five more, recorded apart
```

## Using the documentation site

```bash
uv run docsite serve   # build the site and serve it at http://127.0.0.1:8000, rebuilding on change
uv run docsite build   # build it into build/site
```

Pages are Markdown under `docsite/pages/` and are listed in `docsite/site.toml`. The page "Over time" draws the workload runs and the fusion corpus's runs on the `perf-history` branch; run `git fetch origin perf-history` first, or the page shows no runs.

## Using the self-hosted runners

The macOS jobs of a pull request run on the maintainer's own Mac when it is online, and on GitHub's runners otherwise. GitHub's macOS runners are often not assigned for a quarter of an hour, after which a job fails. A pull request from a fork and a tag always use GitHub's runners, so a published wheel never comes from that Mac.

`ci.yml` spends those runners only where its result will be read:

- A newer push to a pull request cancels its unfinished run. On `main` the running run finishes and a newer push replaces the one still waiting.
- A change to documentation alone (Markdown anywhere, `docs/`, `docsite/`) skips the test jobs; they show as skipped.
- On a pull request, `numpy-range` runs only when the change touches what it checks on ARM64, and the per-architecture `judge check` kernels run only when the change touches `judge/`, those four kernels, or the lock. The rules are in [`.github/scripts/ci-scope.sh`](.github/scripts/ci-scope.sh).
- To run every job on any branch: `gh workflow run ci.yml --ref <branch>`.

The same Mac runs `.github/workflows/nightly.yml` at 02:00 UTC: it times the workloads, then the lazy layer's fusion corpus four ways, and pushes both runs to the `perf-history` branch. A night when the Mac is offline or busy has no run.

To set the runners up on a Mac with Apple Silicon:

```bash
sudo sysadminctl -addUser ci-runner -fullName "CI Runner" -password -   # once: a standard account for the jobs
.github/runners/setup.sh 4        # install four runners, so four jobs run at once
.github/runners/setup.sh 6        # run again with a larger count to add runners; installed ones are left running
.github/runners/setup.sh remove   # remove them again
```

- **They start by themselves** at boot and after a system update, as system services under the `ci-runner` account. With FileVault on, that is once someone has logged in at the Mac's login screen.
- **`RUNNER_STATUS_TOKEN`** is a repository secret the workflows use to see whether a runner is online: a fine-grained personal access token for this repository with read access to Administration. Store it with `gh secret set RUNNER_STATUS_TOKEN`. When it is missing or expired, every job goes to GitHub's runners.
- **Asleep, switched off or away**, the Mac is skipped and jobs go to GitHub's runners. GitHub forgets a runner that has not connected for about two weeks; run the setup again then.
- **The repository is public.** Under Settings, Actions, General, set "Fork pull request workflows" to require approval for all external contributors, so that nobody else's pull request can run on the Mac.

[`pick-runner.yml`](.github/workflows/pick-runner.yml) is the workflow that chooses.

## Making a release

Each pull request that changes the package leaves a note in `release-notes/upcoming/` (see [AGENTS.md](AGENTS.md#release-notes)). To release:

```bash
uv run release prepare 0.2.0   # set the version and compile the notes into release-notes/0.2.0.md
```

Write the highlights at the top of that file, re-measure on native hardware, and merge it as a pull request. Then, on an up-to-date `main`:

```bash
uv run release tag             # tag the merged commit v0.2.0 and push the tag
```

The tag starts the release workflow, which builds and tests the wheels and waits for the maintainer to approve the `pypi` deployment before uploading. [docs/release-design.md](docs/release-design.md) has the details.

## Documentation

- [sofeikov.github.io/hotkernels](https://sofeikov.github.io/hotkernels/): getting started, and the technical report with interactive figures
- [docs/core-design.md](docs/core-design.md): what the project is building and why
- [docs/judge-design.md](docs/judge-design.md): how kernels are checked and timed
- [docs/survey-design.md](docs/survey-design.md): where NumPy is slow, and which kernels to build in what order
- [docs/kernel-findings.md](docs/kernel-findings.md): what each kernel achieves, how, and where assembly could not win
- [docs/delivery-design.md](docs/delivery-design.md): how the kernels reach unmodified NumPy code: the binding, `install()` and `report()`, and how they are tested
- [docs/profile-design.md](docs/profile-design.md): `hotkernels.profile()`, the usage report a user makes of their own program: how calls are watched, how the binding says why it left a call, and what both cost
- [docs/applications-findings.md](docs/applications-findings.md): what five whole NumPy programs gain from `install()`, where their time goes, and the gaps that follow; designed in [docs/applications-design.md](docs/applications-design.md). Five more are in [docs/applications-second-findings.md](docs/applications-second-findings.md), designed in [docs/applications-second-design.md](docs/applications-second-design.md)
- [docs/workloads-design.md](docs/workloads-design.md): library and benchmark-suite code run both ways, and how the runs are kept over time ([docs/workloads-history-design.md](docs/workloads-history-design.md)), with the lazy layer's fused runs beside them ([docs/fusion-history-design.md](docs/fusion-history-design.md))
- [docs/second-shortlist-design.md](docs/second-shortlist-design.md): the second set of kernels, taken from the NumPy calls of a program in use
- [docs/sort-design.md](docs/sort-design.md), [docs/unique-design.md](docs/unique-design.md), [docs/median-large-design.md](docs/median-large-design.md), [docs/quantile-design.md](docs/quantile-design.md), [docs/accumulate-rows-design.md](docs/accumulate-rows-design.md), [docs/gradient-step-findings.md](docs/gradient-step-findings.md), [docs/elementwise-arm64-findings.md](docs/elementwise-arm64-findings.md), [docs/gather-design.md](docs/gather-design.md): the calls served by a different algorithm or by a loop of the binding's own: stable `argsort`, `np.unique`, `np.median`, `np.quantile` and bottleneck's `nanmedian`, accumulations down the columns of a matrix, `w -= b`, the float64 comparisons on ARM64, and `a[idx]` and `np.take`
- [docs/coverage-gaps-design.md](docs/coverage-gaps-design.md): the calls a production pipeline made that no kernel took, which of them get a kernel and which do not; the ARM64 side is [docs/coverage-gaps-arm64.md](docs/coverage-gaps-arm64.md)
- [docs/bottleneck-design.md](docs/bottleneck-design.md), [docs/argmax-rows-design.md](docs/argmax-rows-design.md), [docs/clip-in-place-design.md](docs/clip-in-place-design.md), [docs/searchsorted-right-design.md](docs/searchsorted-right-design.md), [docs/search-edges-design.md](docs/search-edges-design.md), [docs/ufunc-lane-design.md](docs/ufunc-lane-design.md): bottleneck's NaN-aware reductions, which pandas and empyrical call in place of NumPy's; `argmax` and `argmin` along the rows of a matrix; `np.clip(x, lo, hi, out=x)`; `np.searchsorted(a, v, side='right')` and `np.digitize`'s default; `np.searchsorted` over a few bin edges, counted rather than searched; and element-by-element calls on small arrays through NumPy's own loops
- [docs/fmax-references-design.md](docs/fmax-references-design.md): a proposal for references that let the `fmax` kernels have ARM64 assembly where NumPy's builds differ
- [docs/polars-design.md](docs/polars-design.md): a proposal on whether the kernels can serve Polars as well, and what a probe found
- [docs/two-sizes-design.md](docs/two-sizes-design.md): a second length for `np.searchsorted` and `np.interp`, so their kernels can serve real calls
- [docs/interp-types-design.md](docs/interp-types-design.md): `np.interp` on integers, float32 and float16, converted to float64 as NumPy converts them, and the one exception to the rule that the binding never converts an argument
- [docs/release-design.md](docs/release-design.md): how a release is made and published, and who can publish
- [docs/numpy-tests-ci-design.md](docs/numpy-tests-ci-design.md): NumPy's own test suite run with hotkernels installed, in CI and before every release
- [docs/x86-64-design.md](docs/x86-64-design.md): the second architecture: what to target, what changes, and how the kernels are carried over
- [docs/lazy-design.md](docs/lazy-design.md): the lazy layer: a stand-in for the `numpy` module whose arrays write NumPy calls down as a graph, which is what fusing operations needs. Getting the graphs out and drawing them are [docs/lazy-recording-design.md](docs/lazy-recording-design.md) and [docs/lazy-graph-page-design.md](docs/lazy-graph-page-design.md)
- [docs/lazy-fusion-design.md](docs/lazy-fusion-design.md): fusion by pattern on that graph: which expressions kernels may compute, how an expression is run block by block with a kernel for every step, the eighty-one kernels, what the twenty-six programs of the corpus gain or lose on an Apple M1 Pro and on an Intel Core i5-14600KF, and what is left to gain on them
- [docs/lazy-codebases-findings.md](docs/lazy-codebases-findings.md): ten programs from other codebases with `install()` and with fusion, what they gain, and what got in the way
- [docs/lazy-inexact-design.md](docs/lazy-inexact-design.md): what a fused kind that is not bit-identical, with vector `cos`, `sin` and `exp`, would be worth; measured, and left for a decision
- [docs/distribution-design.md](docs/distribution-design.md): what a release contains: wheels, the source distribution, other platforms, `python -m hotkernels`
- [AGENTS.md](AGENTS.md): rules for coding agents working in this repository
- [kernels/README.md](kernels/README.md): how to add a kernel
- [docs/goal-spec-template.md](docs/goal-spec-template.md): the prompt for an agent's run that writes or tunes one kernel

## Licence

MIT
