# Benchmarks

Complete benchmark tables and methodology notes for [hotkernels](../README.md). Every figure comes from native hardware and is listed with its machine, array size, and measurement conditions.

The measurements cover four levels:

1. [Whole programs](#whole-programs): unmodified NumPy applications and benchmarks under `hotkernels.install()`.
2. [Whole programs, fused (prototype)](#whole-programs-fused-prototype): the same programs run through the lazy-layer fusion prototype (`prototypes/lazy/`) with `hotkernels.install()` in effect.
3. [NumPy calls from Python](#numpy-calls-from-python): single Python statements timed end-to-end on plain NumPy vs `hotkernels.install()`.
4. [The kernels as native functions](#the-kernels-as-native-functions): individual kernels timed from C by the judge against NumPy and `clang -O3`.

## Whole programs

Programs run unmodified, on plain NumPy and again after `hotkernels.install()`, with the results compared bit for bit:

<img src="images/speedup-programs.svg" alt="Bar chart of how many times faster nineteen whole programs run with hotkernels installed, from 6.00x for examples/workload.py and 5.76x for a pandas filter down to 1.00x for min_char_rnn and astropy_timeseries. The table below has every value.">

| Program | What it does | Machine | Size | NumPy | With hotkernels | Faster by |
|---|---|---|---|---|---|---|
| `example` | [examples/workload.py](../examples/workload.py): clean a signal, summarise an image, look up ids (ours) | M4 Max | S | 31 ms | 5.17 ms | 6.00x |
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
| `skimage_pipeline` | scikit-image: CLAHE, Otsu, labels, region properties, Canny, HOG | M1 Pro | 4 images of 1,024 × 1,024 | 1,237.6 ms | 976.5 ms | 1.27x |
| `veros_ocean` | Three routines of the Veros ocean model, from pyhpc-benchmarks | M1 Pro | a grid of 204 × 204 × 26 points | 491.1 ms | 488.1 ms | 1.01x |
| `mandelbrot1` | NPBench: escape-time Mandelbrot set, masks over the whole grid | M4 Max | M | 106 ms | 105 ms | 1.01x |
| `min_char_rnn` | Karpathy's min-char-rnn.py, a character-level recurrent network | M1 Pro | 300 iterations, 100 hidden units, a vocabulary of 1,000 | 1,626.3 ms | 1,623.9 ms | 1.00x |
| `astropy_timeseries` | Astropy: sigma clipping, biweight, Lomb–Scargle periodograms, Bayesian blocks | M1 Pro | 10 light curves of 5,000 points, 4 images of 1,024 × 1,024 | 1,534.9 ms | 1,529.3 ms | 1.00x |

- **Apple M1 Pro rows** are ten applications at the larger of their two sizes: `uv run --group apps delivery apps --profile --record` and the same with `--set second`, the best of 7 alternating rounds, at load averages of 2.95 and 3.41, so the times are rough. At their smaller sizes the ten gain 1.00x to 3.52x. Both sizes, the calls each program makes and where its time goes are in [delivery/results/apple-m1-pro-apps.md](../delivery/results/apple-m1-pro-apps.md) and [apple-m1-pro-apps-second.md](../delivery/results/apple-m1-pro-apps-second.md), and what follows from them in [applications-findings.md](applications-findings.md) and [applications-second-findings.md](applications-second-findings.md).
- **On an Intel Core i5-14600KF** the first five applications run 1.02x to 3.61x faster at their larger size (`sklearn_metrics` 3.61x, `empyrical_stats` 1.96x, `trimesh_mesh` 1.31x, `mlp_train` 1.17x, `min_char_rnn` 1.02x) and the second five 1.02x to 1.25x, results identical, from the same commands at load averages of 0.73 and 0.68, profiled in user space: [delivery/results/intel-r-core-tm-i5-14600kf-apps.md](../delivery/results/intel-r-core-tm-i5-14600kf-apps.md) and [intel-r-core-tm-i5-14600kf-apps-second.md](../delivery/results/intel-r-core-tm-i5-14600kf-apps-second.md). Why `mlp_train` and `empyrical_stats` gain less than on the M1 Pro is in [applications-findings.md](applications-findings.md#x86-64-the-five-on-the-intel-core-i5-14600kf), and the second five in [applications-second-findings.md](applications-second-findings.md#x86-64-the-five-on-the-intel-core-i5-14600kf).
- **Apple M4 Max rows** are nine workloads from `uv run --group workloads delivery workloads --record`, the best of alternating runs, at a load average of 2.12. A workload's size is set by its run time: M is about 100 ms on plain NumPy and S about 10 ms. Both sizes are in [delivery/results/apple-m4-max-workloads.md](../delivery/results/apple-m4-max-workloads.md); the design is [workloads-design.md](workloads-design.md), and the nightly runs are drawn on the site's [Over time](https://sofeikov.github.io/hotkernels/report/history/) page.
- **"Ours" marks a program written in this repository.** The others are libraries called as a user calls them, or published benchmarks copied unchanged. `examples/workload.py` was written to show the effect of the one line and uses eleven of the served operations; on the M1 Pro, on two million elements, it runs in 45 ms on plain NumPy and 8.4 ms with hotkernels.
- **Ten of the nineteen gain under 1.15x.** Where their time goes instead, program by program, is in the findings documents above.
- **On x86-64, the programs of the fusion corpus are timed eagerly under `install()` as well,** on the Intel Core i5-14600KF at the corpus's large size, pinned to one performance core with one BLAS thread (the `install()` column of [lazy-fusion-design.md](lazy-fusion-design.md#another-processor)): `sklearn_metrics` 3.24x, `example` 2.61x, `empyrical_stats` 2.17x, `make_decision` 1.63x, `flame` 1.57x, `azimint_hist` 1.52x, `pandas_filter` 1.23x, `trimesh_mesh` 1.16x, and the other sixteen 1.00x to 1.17x. The two historical regressions (`azimint_naive` 0.85x and `mandelbrot2` 0.94x) were measured before PR #499 and the `compress_f64` zero-block skip; on the current tree pinned with `taskset -c 0`, `azimint_naive` runs at **1.29x** (`60.85 -> 47.04 ms`) and `mandelbrot2` at **1.12x** (`138.64 -> 123.48 ms`) ([indexing-parity-design.md](indexing-parity-design.md)). Recording the applications with their profile on x86-64 is [issue 205](https://github.com/sofeikov/hotkernels/issues/205).

## Whole programs, fused (prototype)

The same kind of programs, run with the lazy layer's stand-in where `import numpy as np` stood and `fuse.enable()`, which keeps `hotkernels.install()` in effect: an expression the graph holds is computed by fused kernels in one pass, a call that cannot be fused goes to the kernels of `install()` where one takes it, and the rest to NumPy. Against the program on plain NumPy, with the eager program under `install()` beside it:

| Program | What it does | Machine | Size | NumPy | `install()` | `install()` + fusion | `install()` vs NumPy | `install()` + fusion vs NumPy |
|---|---|---|---|---|---|---|---|---|
| `pandas_filter` | pandas: `s[s > 0]` on a float64 Series | M1 Pro | 30,000,000 elements | 174.29 ms | 33.91 ms | 33.91 ms | 5.14x | 5.14x |
| `example` | [examples/workload.py](../examples/workload.py) (ours) | M1 Pro | two million elements | 44.96 ms | 8.51 ms | 8.88 ms | 5.28x | 5.06x |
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
| `example` | [examples/workload.py](../examples/workload.py) (ours) | i5-14600KF | two million elements | 36.63 ms | 14.06 ms | 14.15 ms | 2.61x | 2.59x |
| `hdiff` | npbench: horizontal diffusion, a weather-model stencil | i5-14600KF | a grid of 256 × 256 × 160 | 178.19 ms | 167.70 ms | 77.03 ms | 1.06x | 2.31x |
| `veros_eos` | Veros ocean model: equation of state | i5-14600KF | a grid of 204 × 204 × 26 | 234.84 ms | 235.21 ms | 139.26 ms | 1.00x | 1.69x |
| `veros_tke` | Veros ocean model: turbulent kinetic energy | i5-14600KF | a grid of 204 × 204 × 26 | 176.90 ms | 169.86 ms | 128.05 ms | 1.04x | 1.38x |
| `particle_filter` | A bootstrap particle filter (ours) | i5-14600KF | 100,000 particles, 40 steps | 388.52 ms | 356.90 ms | 328.66 ms | 1.09x | 1.18x |
| `make_decision` | numpy-benchmarks: nearest of 32 symbols for each sample | i5-14600KF | 81,920 samples | 116.34 ms | 71.56 ms | 98.67 ms | 1.63x | 1.18x |
| `black_scholes` | dpbench: Black-Scholes option pricing | i5-14600KF | 2,000,000 options | 78.88 ms | 78.76 ms | 70.58 ms | 1.00x | 1.12x |
| `char_rnn` | Karpathy's min-char-rnn.py | i5-14600KF | 30 iterations, 100 hidden units | 22.36 ms | 19.37 ms | 23.16 ms | 1.15x | 0.97x |
| `attention` | A transformer block in float32 (ours) | i5-14600KF | 256 tokens of width 256, 4 heads, 4 blocks | 53.93 ms | 53.94 ms | 58.24 ms | 1.00x | 0.93x |
| `azimint_naive` | NPBench: mean intensity per radial bin, one mask per bin | i5-14600KF | 200,000 elements | 60.97 ms | 71.51 ms | 71.56 ms | 0.85x | 0.85x |

> Note: the `azimint_naive` row above is from the historical fusion run prior to PR #499 and the `compress_f64` zero-block skip. With both fixes, eager `hotkernels.install()` runs `azimint_naive` in 47.04 ms vs 60.85 ms plain (**1.29x**, `taskset -c 0`).

- **Apple M1 Pro rows** are from `uv run --group apps --group workloads python -m prototypes.lazy.programs.fusion_time --size large`, macOS, CPython 3.13, NumPy 2.5.5, the ways timed in turn and the quickest of 5 rounds, at load averages of 1.7 to 2.2. The twenty-six programs of the corpus timed that day are in [lazy-fusion-design.md](lazy-fusion-design.md#the-tables-taken-again-in-turn). `wave` and `gray_scott` were added to the corpus later, to set the limit below which nothing is fused, and timed by themselves with the same command at a load average of 16, with other work running; the ratios are the figure to read ([Planning](lazy-fusion-design.md#planning)).
- **Intel Core i5-14600KF rows** are from the same command under Linux, CPython 3.13, NumPy 2.5.5, pinned to one performance core with one BLAS thread (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6`) while other work ran, at load averages of 2.1 to 3.5. So a program's matrix products run on one thread there, and the two machines' tables are not expected to agree. All twenty-six of that day are in [lazy-fusion-design.md](lazy-fusion-design.md#another-processor). There, 78 of the 81 fused kernels are their compiled C, which clang vectorises as well as the assembly the tool writes for that processor.
- **The columns.** NumPy is the program on plain NumPy with nothing installed, and every ratio is against it. `install()` is the same eager program after `hotkernels.install()`, what the package gives. `install()` + fusion is the program with the stand-in and `fuse.enable()`, with `install()` in effect. The results of the ways under `install()` are compared bit for bit before anything is printed. `fusion_time --plain` adds the lazy and fused runs with nothing installed, which is not how the layer is used; the design gives them as a secondary table.
- **Where a program is expressions on large arrays, the gain is fusion's.** `install()` alone gives the cavity flow, the horizontal diffusion and the equation of state 0.97x to 1.06x, and fusion takes them to 1.68x to 3.09x.
- **A program in both tables has two `install()` figures, from two tools.** On the M1 Pro `sklearn_metrics` is 3.48x under `install()` in [Whole programs](#whole-programs), from `delivery apps` (994.6 ms against 285.8 ms), and 3.56x here, from `fusion_time` (981.12 ms against 275.67 ms); `example` on two million elements is 5.36x in the note under that table and 5.28x here. The program and its size are the same. The runs are not: different days and load averages, a different number of rounds, and `fusion_time` times four ways in turn where `delivery apps` alternates two. A difference of a few percent between the tables is the timing, so compare a figure with the others in its own table. `particle_filter`, `char_rnn` and `make_decision` are at another size or on another machine in the two tables, and `pandas_filter` and `empyrical_stats` are not in both on the same machine.
- **Where the time is in calls `install()` serves, fusion keeps the gain and adds nothing.** The pandas filter, `example` and `sklearn_metrics` are within 4% of the eager program under `install()` on both machines.
- **Where it loses.** On small arrays each call the layer makes at once costs more than NumPy's own: `make_decision` keeps 1.18x to 1.20x of NumPy but is 0.72x to 0.74x of the eager program under `install()` ([what a call made at once costs](lazy-fusion-design.md#what-a-call-made-at-once-costs)), and the character RNN is behind plain NumPy on both machines. On the i5-14600KF the transformer block is 0.93x, the layer's own cost. (The historical `azimint_naive` 0.85x figure above was resolved by PR #499 and the `compress_f64` zero-block skip; see the note under the table.)
- **Ten programs from other codebases** (perlin-numpy, the convolutional network of *Deep Learning from Scratch*, Matplotlib's hill shading, pvlib's solar position, scikit-image's colour difference, scikit-learn's perceptron, SALib, prysm, Astropy's models and python_speech_features), fused under `install()` against plain NumPy at their large size, the quickest of 7 rounds: 0.94x to 2.04x on the i5-14600KF, perlin-numpy 2.04x, Matplotlib's hill shading 1.23x, prysm 1.15x and scikit-learn's perceptron 0.94x; 0.98x to 1.96x on the M1 Pro, perlin-numpy 1.96x and Astropy's models 1.16x. Since those rounds perlin-numpy's sums of a product with `np.dstack` read the stacked arrays themselves, and make a column such as `x - 1` as they read it: timed by itself, the quickest of 7 rounds, it is 230 ms fused where it was 316 ms on the M1 Pro (4.89x of plain NumPy where it was 3.52x), and 431 ms fused where it was 757 ms on the i5-14600KF (4.82x of plain NumPy where it was 2.78x, and 2.78x of `install()`: [lazy-shapes-design.md](lazy-shapes-design.md#arrays-side-by-side-summed-along-the-new-axis)). `install()` alone gains on one of them on the i5-14600KF, the convolutional network, 1.08x. At their small size seven of the ten are behind NumPy on the i5-14600KF and eight on the M1 Pro, at 0.83x to 0.99x. They are in [lazy-codebases-findings.md](lazy-codebases-findings.md).

## NumPy calls from Python

One Python statement, timed from call to result on plain NumPy and after `hotkernels.install()`. The figure is how many times faster the statement is, on arrays of 16 and of 1,048,576 elements:

| Statement | Elements | M1 Pro: 16 | M1 Pro: 1,048,576 | M4 Max: 1,048,576 | i5-14600KF: 16 | i5-14600KF: 1,048,576 |
|---|---|---|---|---|---|---|
| `np.argmax(x)` | float32 | 17.3x | 8.96x | 9.38x | 16.1x | 1.37x |
| `x.argmax()` | float32 | 4.02x | 8.97x | 9.48x | 3.89x | 1.41x |
| `np.clip(x, -0.5, 0.5)` | float32 | 10.7x | 7.62x | 5.39x | 8.09x | 1.05x |
| `np.clip(x, -0.5, 0.5)` | float64 | 9.27x | 3.93x | 2.55x | 6.48x | 1.04x |
| `x[mask]`, half selected | float32 | 2.33x | 38.2x | 28.6x | 2.68x | 25.6x |
| `x[mask]`, half selected | float64 | 2.38x | 21.6x | 16.6x | 2.65x | 15.5x |
| `x[mask] = 0.0`, half selected | float64 | 6.39x | 17.4x | 21.9x | 8.37x | 18.2x |
| `np.nonzero(mask)`, few selected | bool | 1.25x | 16.2x | 13.1x | 1.23x | 16.0x |
| `np.nonzero(m)`, rows of 22, few True | bool | 1.34x | 29.6x | — | 1.51x | 29.2x |
| `np.cumsum(x)` | int64 | 2.09x | 12.2x | 11.2x | 2.08x | 4.87x |
| `x.astype(np.float32)` | uint8 | 1.75x | 4.91x | 5.89x | 2.02x | 1.03x |
| `np.sum(x)` | uint8 | 41.9x | 13.2x | 14.7x | 37.3x | 52.0x |
| `np.count_nonzero(x)` | float64 | 4.04x | 2.72x | 3.34x | 3.39x | 3.52x |
| `np.histogram(x, 50, (-3.0, 3.0))` | float64 | 7.02x | 9.42x | 8.77x | 6.71x | 8.73x |
| `np.bincount(x)` | uint8 | 2.20x | 6.70x | 6.94x | 3.13x | 3.60x |
| `np.isin(x, eight_values)` | int64 | 64.9x | 19.0x | 15.9x | 68.7x | 20.7x |
| `np.searchsorted(a, v)` | float64 | 2.20x | 7.49x | 8.05x | 2.15x | 4.91x |
| `np.searchsorted(a, v, side='right')` | float64 | 2.17x | 7.79x | 7.93x | 2.03x | 4.74x |
| `np.digitize(x, bins)`, 1,000 bin edges | float64 | 1.77x | 26.5x | 28.0x | 1.64x | 25.0x |
| `np.interp(x, xp, fp)` | float64 | 6.05x | 29.4x | 15.8x | 5.74x | 6.94x |
| `np.cumsum(mask)`, half True | bool | 3.09x | 17.7x | — | 3.18x | 9.63x |
| `np.maximum.accumulate(x)` | int64 | 2.42x | 14.1x | — | 2.56x | 5.96x |
| `np.fmax.accumulate(x)` | float64 | 2.25x | 12.7x | — | 2.77x | 4.11x |
| `np.fmax.reduceat(x, starts)`, runs of 16, 5% NaN | float64 | 2.92x | 3.44x | — | 2.69x | 18.6x |
| `m.any(axis=1)`, rows of 22 | bool | 5.49x | 38.0x | — | 5.37x | 65.7x |
| `np.bincount(x)`, codes 0 to 63 | int16 | 3.96x | 9.33x | — | 4.17x | 4.87x |
| `np.bincount(x)`, codes 0 to 63 | int64 | 2.35x | 4.19x | — | 2.39x | 1.83x |
| `np.where(c, a, b)`, half true | float64 | 4.40x | 1.53x | — | 4.67x | 5.08x |

Apple M1 Pro, Apple M4 Max and Intel Core i5-14600KF, NumPy 2.5.5 on each. `uv run delivery time --record`, at load averages of 2.7, 2.02 and 2.08; on the Intel machine the timing thread is pinned to a performance core and the package is built with `clang`, as the Linux wheels are, at revision `23c16ed` with the M1 Pro (the M4 Max run is earlier). A dash is a statement not in that machine's recorded run. Every statement at 16, 4,096 and 1,048,576 elements, with its times, is in [delivery/results/apple-m1-pro.md](../delivery/results/apple-m1-pro.md), [apple-m4-max.md](../delivery/results/apple-m4-max.md) and [intel-r-core-tm-i5-14600kf.md](../delivery/results/intel-r-core-tm-i5-14600kf.md).

- **The M1 Pro figures for `x[mask] = 0.0` are from a later run,** `uv run delivery time --only maskfill` at a load average of about 5, after the kernel was changed for [issue 674](https://github.com/sofeikov/hotkernels/issues/674). NumPy's own time was within 4% of the recorded run's. The recorded results file and the M4 Max column still hold the kernel before that change.
- **At 16 elements most of the gain is NumPy's own call path being skipped, not the kernel.** `np.clip(x, -0.5, 0.5)` on 16 elements takes 1.48 µs on plain NumPy on the M1 Pro, nearly all of it NumPy's Python wrapper and ufunc machinery, and about 139 ns with hotkernels, which calls the kernel before any of that runs when the bounds are plain numbers and there is no `out`, or `out` is `x` itself.
- **NumPy is a different opponent on x86-64.** It has AVX2 loops of its own for `argmax`, `clip` and `astype` there, so at a million elements those gain 1.0x to 1.4x there, far less than on Apple Silicon. `np.clip(x, lo, hi, out=x)` runs directly in place on x86-64 at every size with no copy; on Apple Silicon it clips through a 4 KB stack buffer.
- **A call no kernel takes costs under a nanosecond more.** On the M1 Pro `x[3]` takes 52.6 ns on plain NumPy and 53.0 ns with hotkernels installed; `np.clip(x, -0.5, None)` takes 1.12 µs and 844 ns at 16 elements (389 µs and 390 µs at 1,048,576).
- **The Apple M1 Pro and Intel Core i5-14600KF runs time sorts, searches and selections on a pool of arrays**, each call on the next, as a program's data comes, so the branch predictor cannot learn one array; the earlier Apple M4 Max run still times them on one array, where NumPy's sort and partition look faster than on fresh data ([pool-timing-design.md](pool-timing-design.md)).
- **`np.searchsorted` and `np.interp` are timed with as many needles as elements**, and `np.digitize` with 1,000 bin edges. With a sorted array of 1,000 elements and a million needles `np.searchsorted` is 27.0x faster (27.1x on the right side) on the M1 Pro and `np.interp` 18.9x; on the i5-14600KF they are 24.5x, 25.0x on the right side, and 16.0x. On float32 arrays and needles, which NumPy searches as slowly as float64, the M1 Pro is 10.9x faster than NumPy with a million needles against a million elements and 32.1x against 1,000 (39.4x against 1,000 on the i5-14600KF).
- **Checked from Python.** 781,633 calls on ARM64 and 781,780 on x86-64, whose short-array loops take larger arrays, to NumPy, to bottleneck and to `scipy.special`, give the same result, exceptions and warnings with hotkernels as without, and NumPy's own test suite gives the same outcome for each of its 47,234 tests.

## The kernels as native functions

The judge times each kernel as a native function, against NumPy and against the same loop written in plain C and compiled with `clang -O3`. How many times faster than NumPy each is on an array of 1,048,576 elements, where the fixed cost of a call no longer matters:

<img src="images/speedup-vs-numpy.svg" alt="Bar chart of each kernel's speedup over NumPy at 1,048,576 elements on an Apple M1 Pro and on an Intel Core i5-14600KF, two bars per NumPy call, on a logarithmic scale. Darker bars show the more favourable of the timed cases. The table below has every value.">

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
| `x[mask] = value` | float64 | 9.84x – 17.4x | 6.15x – 15.5x | 11.1x – 23.6x | 7.30x – 18.4x |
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
| `x[mask] = value` | float32, int32 | 12.5x – 21.8x | 7.86x – 19.2x | — | 10.9x – 35.8x |
| `np.isin(x, test)` | int32 | — | ships as the C | — | 5.28x – 108x |

Apple M1 Pro and Apple M4 Max with Apple clang 21, Intel Core i5-14600KF on Linux with clang 21.1.8, NumPy 2.5.5 on each. One `uv run judge run <kernel> --record` per kernel; the reports are in [`results/`](../results), and every size from 16 to 16,777,216 elements, with confidence intervals, is in [kernel-findings.md](kernel-findings.md).

- **On the M1 Pro all 47 kernels measured there are faster than NumPy at every size measured.** At a million elements the low end of the row is above 5x for 33 of the 45.
- **A range covers the cases a kernel is timed in:** 5% and 50% of the elements selected for the mask kernels, test values close together or far apart for `isin`, several pairs of bounds and kinds of data for `clip`, few and many True for `any`, codes spread over 64 or 1,000 counters or four values for `bincount`, random, rising and 5% NaN data for the running maxima, half or 95% of the condition True for `np.where`, 2 or 10 distinct values in a range of 10 or 256 for `np.unique` (and a range of 2 for its counts, and seven of ten values for its inverse), and for `argsort` keys that differ in all their bits at the low end and values below 1,000 at the high end. `np.searchsorted` and `np.interp` are shown with 1,000 needles.
- **The second column is the one that says whether assembly was worth writing.** A kernel keeps its assembly only if the judge finds it significantly faster than the compiled C; "ships as the C" marks one that did not, on ARM64. The same comparison on x86-64, over all sizes, is in [kernel-findings.md](kernel-findings.md#x86-64).
- **A dash in an M1 Pro cell** is a kernel that has assembly on x86-64 only and ships as its C on ARM64, where the judge has not timed it. **A dash in an M4 Max cell** is a kernel added after that machine's run. The stable `argsort` kernels are one C source for both architectures and appear here for the M1 Pro only.
- **NumPy is a different opponent on x86-64**, with vector loops of its own for several of these calls, and memory is the ceiling sooner, so the two architectures' figures are not expected to agree. `np.clip` shows both: at this size on the i5-14600KF single runs differ by up to 20%, and in the recorded run the float32 kernel is level with NumPy for bounds of (-0.5, 0.5) on random data, behind it on rounded data and ahead of it on data with a few negative zeros. Across sizes it is 1.7x faster at 65,536 elements and 2.0x at 16,777,216 ([kernel-findings.md](kernel-findings.md#sum-count_nonzero-clip-astype)).
- **On the M4 Max most figures are within 15% of the M1 Pro's.** Lower: `np.clip` by about half on both types, `np.searchsorted` from 6.40x to 1.48x, float32 `np.cumsum` from 29.0x to 20.1x. For `np.clip` and `np.searchsorted` the lead over the C is about the same on both machines, so NumPy is what got faster there; why has not been established.
- **How the runs were taken.** On the M1 Pro the `np.searchsorted`, `np.interp` and `np.clip` rows on float32 and float64 are each the mean of ten runs on a machine that was not fully quiet (load average about 3); the other rows are single runs, and the rows for `np.unique` (load average 22, and 7 to 18 for its counts and inverse, `--unlocked`), `argsort` (6 to 13) and `np.where` on float32 (9 to 11, `--unlocked`) were taken on a busy machine and are rough. The `x[mask] = value` rows were taken at 4 to 6, after the kernels were changed for [issue 674](https://github.com/sofeikov/hotkernels/issues/674); the lower end of the float64 row is the least certain, with a 95% interval of 8.58x to 11.3x. The M4 Max figures for `x[mask] = value` are of the kernel before that change, which was faster with half selected. The M4 Max runs were at 1.3 to 1.9, and the i5-14600KF's pass over its first 23 kernels at 0.5 to 1.2, and its later runs of `np.searchsorted` and `np.interp` on float64 at 2.1 to 2.2 with the processor otherwise idle; its `np.where` on float32 row was taken at 10.4 and is rough. Some runs were made `--unlocked`, because the kernel's spec arrived in the same pull request as its assembly; each report says so. The x86-64 figures are the ones in [kernel-findings.md](kernel-findings.md#x86-64), with the reports supplying the cases its table does not list.
- **Other shapes are in the findings.** `m.any(axis=1)` on rows of 4 is 141x to 280x faster than NumPy on the M1 Pro and on rows of 64 6.47x to 22.0x; `m.any(axis=0)` on rows of 8 is 99x faster, on rows of 64 19x and on rows of 256 5.1x. With 64 needles `np.searchsorted` on float64 is 2.3x faster than NumPy and `np.interp` 15.7x, and a call that short is partly NumPy's fixed cost. `np.fmax.reduceat` is timed here as one run over the whole array, where the kernel and NumPy's loop both run at the speed of the caches; on runs of 16 it is the row in the table from Python.

## What stands behind the numbers

- **Checked against NumPy, not against a description of it.** Every kernel is compared with NumPy's own output on inputs that include NaN, infinities, signed zeros, ties and denormals. Seventy-six of the 100 match bit for bit, 64 of them NumPy and 12 the functions of bottleneck they stand in for. The twenty-four inexact kernels (float `cumsum`, which regroups additions, twelve clean-room float64 math kernels — `atan2_inexact_f64`, `cos_inexact_f64`, `sin_inexact_f64`, `exp_inexact_f64`, `cbrt_inexact_f64`, `tanh_inexact_f64`, `log_inexact_f64`, `log1p_inexact_f64`, `tan_inexact_f64`, `hypot_inexact_f64`, `pow_int_inexact_f64` and `pow_inexact_f64` — within 1 ULP of exact on both architectures, six clean-room float32 math kernels — `cos_inexact_f32`, `sin_inexact_f32`, `exp_inexact_f32`, `log_inexact_f32`, `tanh_inexact_f32` and `arctan2_inexact_f32` — within 1 ULP of exact on both architectures, and four clean-room FFT kernels — `fft_inexact_c128`, `fft_cols_inexact_c128`, `fft_smooth_inexact_c128` and `fft_inexact_c64` — within relative L2 error `16 * eps * max(1, log2(n))` on both architectures) stay within a declared error bound.
- **Memory-safe by test.** Each kernel runs with its buffers placed against inaccessible pages, so reading or writing one byte outside them crashes the check.
- **Assembly only where it wins.** Under principle 4 ([core-design.md](core-design.md)), assembly ships on an architecture only when it beats naive C by at least 1.20x overall (or wins clearly at key large sizes, on a primary distribution, or in close placement). `astype` from `uint8` to `float32` ships as C on ARM64 (along with `nanmean_all_f64` and `nanstd_all_f64`); `compress_u8`, `compress_i16`, `maskfill_f32` and `isin_i32` ship as NEON assembly on ARM64; `bincount_u8`, `count_nonzero_f64`, `maskfill_f32` and `clip_f64` ship as C on x86-64; and the three stable `argsort` kernels and `nanmean_cols_f64`/`nanstd_cols_f64` ship as C on both architectures.

## What the numbers do not say

- **The kernel table times native functions.** From Python a call also pays for NumPy's call path and, for `x[mask]` and `np.nonzero`, for allocating the result. Those figures are under [NumPy calls from Python](#numpy-calls-from-python).
- **Inexact kernels are installed only on request.** Float `np.cumsum` (not monotonic for non-negative input), the clean-room float64 `np.arctan2`, `np.cos`, `np.sin`, `np.exp`, `np.cbrt`, `np.tanh`, `np.log`, `np.log1p`, `np.tan`, `np.hypot` and `np.power` / `**` kernels (within 1 ULP of exact on both architectures), the clean-room float32 `np.cos`, `np.sin`, `np.exp`, `np.log`, `np.tanh` and `np.arctan2` kernels (within 1 ULP of exact on both architectures), and the clean-room power-of-two `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft` and `np.fft.irfft` kernels (`complex128`/`float64`, relative $L_2$ error within $16 \varepsilon \max(1, \log_2 n)$ on both architectures) are not bit-identical to NumPy, so they need `hotkernels.install(inexact=True)`.
- **Two results depend on the arguments.** `np.isin` is fast on Apple Silicon when the test values all lie within 65,534 of each other, and ties the C otherwise. On ARM64 `np.clip` with a lower bound of zero, as in `np.clip(x, 0, 1)`, is about 1.3x over the C in cache when the data holds no negative zeros and runs at the speed of the C when one occurs in the first few thousand elements; with an upper bound of `-0.0` it always runs at the speed of the C. Those cases are timed, and are the low ends of those rows.
- **Scalar arguments are verified for the values each spec lists.** `np.clip` is checked with twelve pairs of bounds and `np.histogram` with sixteen bin counts and ranges, not with every possible one.
- **Three machines, one run each for most figures.** Two Apple Silicon machines and one x86-64 processor, several of the runs on a machine in use. On x86-64 the search kernels use gathers, which are fast on the i5-14600KF and slow on some other processors. `judge run` now pools three fresh processes by default (`--rounds`) and records the machine's load average beside every table.
- **`x[mask] = 0.0` against C at 50% selected.** The naive C reference is the branching loop (`if (mask[i]) x[i] = value;`), which mispredicts half the elements; against a branchless load-blend-store loop in plain C, the ARM64 assembly is about 3x rather than 15.5x (while at 5% selected the branching loop is the faster C baseline).
