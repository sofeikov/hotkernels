# Applications with and without hotkernels: Intel(R) Core(TM) i5-14600KF

Written by `uv run --group apps delivery apps --profile --record`. Do not edit. What the figures mean is in [docs/applications-findings.md](../../docs/applications-findings.md).

- **Machine:** Intel(R) Core(TM) i5-14600KF, Linux-7.0.0-48-generic-x86_64-with-glibc2.43
- **Software:** Python 3.13.15, NumPy 2.5.5, trimesh 5.2.1, scikit-learn 1.9.1, empyrical-reloaded 0.7.3, pandas 3.1.1, scipy 1.18.1, scikit-image 0.26.0, astropy 8.0.3, hotkernels at 1b487e5
- **Load average when the run started:** 0.7
- **GitHub Actions runs unfinished when it started:** 6
- **Method:** 7 alternating rounds of each side, the best of each. A round is one run, or as many runs as last 100 ms where one is shorter; the times are of one run. Results compared bit for bit on every round.
- **Profile:** none, times and counts only. `perf` may not sample (it said "Failure to open any events for recording."); kernel.perf_event_paranoid is 4, which forbids it: `sudo sysctl kernel.perf_event_paranoid=2` lets a user sample its own processes in user space, 1 adds the kernel.

## Times

| Application | Size | Data | NumPy | `install()` | Faster by | Results | `install(inexact=True)` | Faster by | Kernel calls | Left to NumPy |
|---|---|---|---|---|---|---|---|---|---|---|
| `mlp_train` | small | 12,000 examples of 196 float64 inputs, 64 hidden units, batches of 128, 2 epochs | 42.0 ms | 34.7 ms | 1.21x | identical | 33.3 ms | 1.26x | 4,706 | 1,328 |
| `mlp_train` | large | 12,000 examples of 784 float64 inputs, 256 hidden units, batches of 128, 2 epochs | 257.1 ms | 199.9 ms | 1.29x | identical | 194.4 ms | 1.32x | 3,578 | 2,833 |
| `min_char_rnn` | small | 300 iterations, 100 hidden units, sequences of 25 characters, a vocabulary of 58 | 200.5 ms | 171.3 ms | 1.17x | identical | 171.6 ms | 1.17x | 144,903 | 19,201 |
| `min_char_rnn` | large | 300 iterations, 100 hidden units, sequences of 25 characters, a vocabulary of 1,000 | 1363.4 ms | 1333.0 ms | 1.02x | identical | 1334.8 ms | 1.02x | 125,701 | 38,403 |
| `trimesh_mesh` | small | 5,120 faces, 12,500 surface samples | 9.3 ms | 7.3 ms | 1.27x | identical | 7.3 ms | 1.28x | 183 | 204 |
| `trimesh_mesh` | large | 81,920 faces, 200,000 surface samples | 148.7 ms | 114.7 ms | 1.30x | identical | 115.4 ms | 1.29x | 115 | 286 |
| `sklearn_metrics` | small | 50,000 binary predictions, 15,000 predictions over 10 classes | 52.2 ms | 16.8 ms | 3.11x | identical | 16.7 ms | 3.12x | 457 | 319 |
| `sklearn_metrics` | large | 1,000,000 binary predictions, 300,000 predictions over 10 classes | 1053.1 ms | 282.0 ms | 3.73x | identical | 283.2 ms | 3.72x | 438 | 346 |
| `empyrical_stats` | small | 60 series of 5,040 daily returns | 755.9 ms | 326.7 ms | 2.31x | identical | 328.6 ms | 2.30x | 5,880 | 4,260 |
| `empyrical_stats` | large | 6 series of 50,400 daily returns | 1024.5 ms | 439.0 ms | 2.33x | identical | 438.8 ms | 2.33x | 336 | 678 |

The median of the 7 rounds, to show the noise, and the runs in each round:

| Application | Size | Runs per round | NumPy, best | NumPy, median | `install()`, best | `install()`, median |
|---|---|---|---|---|---|---|
| `mlp_train` | small | 3 | 42.0 ms | 43.2 ms | 34.7 ms | 35.9 ms |
| `mlp_train` | large | 1 | 257.1 ms | 265.7 ms | 199.9 ms | 231.8 ms |
| `min_char_rnn` | small | 1 | 200.5 ms | 202.2 ms | 171.3 ms | 173.9 ms |
| `min_char_rnn` | large | 1 | 1363.4 ms | 1370.9 ms | 1333.0 ms | 1342.3 ms |
| `trimesh_mesh` | small | 11 | 9.3 ms | 9.4 ms | 7.3 ms | 7.4 ms |
| `trimesh_mesh` | large | 1 | 148.7 ms | 149.9 ms | 114.7 ms | 116.1 ms |
| `sklearn_metrics` | small | 1 | 52.2 ms | 52.8 ms | 16.8 ms | 16.9 ms |
| `sklearn_metrics` | large | 1 | 1053.1 ms | 1057.8 ms | 282.0 ms | 284.0 ms |
| `empyrical_stats` | small | 1 | 755.9 ms | 775.7 ms | 326.7 ms | 328.9 ms |
| `empyrical_stats` | large | 1 | 1024.5 ms | 1033.0 ms | 439.0 ms | 441.7 ms |

## `mlp_train`

Training a two-layer perceptron by mini-batch gradient descent. Source: written for this study.

### Small: 12,000 examples of 196 float64 inputs, 64 hidden units, batches of 128, 2 epochs

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 2 | |
| `a[idx], np.take` | 64-bit | 376 | |
| `x[mask] = v` | float64 | 188 | |
| `elementwise ufuncs` | numeric | 4,140 | |
| `x.astype(float32)` | | | 2 |
| `np.sum` | | | 940 |
| `np.mean` | | | 2 |
| `elementwise ufuncs` | | | 384 |

### Large: 12,000 examples of 784 float64 inputs, 256 hidden units, batches of 128, 2 epochs

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 2 | |
| `a[idx], np.take` | 64-bit | 376 | |
| `x[mask] = v` | float64 | 188 | |
| `x += y` | float64 | 188 | |
| `x -= y` | float64 | 188 | |
| `x *= y` | float64 | 1 | |
| `elementwise ufuncs` | numeric | 2,635 | |
| `x.astype(float32)` | | | 2 |
| `np.sum` | | | 940 |
| `np.mean` | | | 2 |
| `elementwise ufuncs` | | | 1,889 |

## `min_char_rnn`

min-char-rnn.py, a character-level recurrent network. Source: https://gist.github.com/karpathy/d4dee566867f8291f086 (Andrej Karpathy), copied unchanged.

### Small: 300 iterations, 100 hidden units, sequences of 25 characters, a vocabulary of 58

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | float64 | 1,500 | |
| `elementwise ufuncs` | numeric | 143,403 | |
| `np.cumsum` | | | 600 |
| `x.astype(float32)` | | | 600 |
| `np.sum` | | | 8,100 |
| `np.searchsorted` | | | 600 |
| `elementwise ufuncs` | | | 9,301 |

### Large: 300 iterations, 100 hidden units, sequences of 25 characters, a vocabulary of 1,000

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | float64 | 1,500 | |
| `elementwise ufuncs` | numeric | 124,201 | |
| `np.cumsum` | | | 600 |
| `x.astype(float32)` | | | 600 |
| `np.sum` | | | 8,100 |
| `np.searchsorted` | | | 600 |
| `elementwise ufuncs` | | | 28,503 |

## `trimesh_mesh`

Processing a triangle mesh: build, measure, sample, section, subdivide. Source: trimesh, called as a library.

### Small: 5,120 faces, 12,500 surface samples

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | float64 | 3 | |
| `x[mask]` | float64 | 15 | |
| `a[idx], np.take` | 64-bit | 16 | |
| `x[idx] = v` | float64 | 4 | |
| `np.nonzero` | bool | 9 | |
| `np.cumsum` | bool | 4 | |
| `np.sum` | uint8 | 1 | |
| `np.sum` | float64 | 4 | |
| `np.sum(x, axis=-1)` | float64 | 2 | |
| `np.bincount` | int64 | 1 | |
| `np.searchsorted` | float64 | 1 | |
| `m.any(axis=1)` | bool | 1 | |
| `np.argsort, stable` | uint64 | 3 | |
| `sort(axis=1)` | int64 | 6 | |
| `np.round` | float64 | 1 | |
| `elementwise ufuncs` | numeric | 112 | |
| `x[mask]` | | | 19 |
| `a[idx], np.take` | | | 6 |
| `x[mask] = v` | | | 9 |
| `x[idx] = v` | | | 2 |
| `np.cumsum` | | | 1 |
| `x.astype(float32)` | | | 19 |
| `np.sum` | | | 5 |
| `np.unique` | | | 6 |
| `np.argsort, stable` | | | 4 |
| `np.round` | | | 1 |
| `elementwise ufuncs` | | | 132 |

### Large: 81,920 faces, 200,000 surface samples

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | float64 | 3 | |
| `x[mask]` | float64 | 15 | |
| `a[idx], np.take` | 64-bit | 16 | |
| `x[idx] = v` | float64 | 4 | |
| `np.nonzero` | bool | 9 | |
| `np.cumsum` | bool | 4 | |
| `np.sum` | uint8 | 1 | |
| `np.sum` | float64 | 4 | |
| `np.sum(x, axis=-1)` | float64 | 2 | |
| `np.bincount` | int64 | 1 | |
| `np.searchsorted` | float64 | 1 | |
| `m.any(axis=1)` | bool | 1 | |
| `np.argsort, stable` | uint64 | 3 | |
| `sort(axis=1)` | int64 | 6 | |
| `x += y` | float64 | 10 | |
| `x -= y` | float64 | 1 | |
| `x *= y` | float64 | 1 | |
| `x /= y` | float64 | 1 | |
| `elementwise ufuncs` | numeric | 32 | |
| `x[mask]` | | | 19 |
| `a[idx], np.take` | | | 6 |
| `x[mask] = v` | | | 9 |
| `x[idx] = v` | | | 2 |
| `np.cumsum` | | | 1 |
| `x.astype(float32)` | | | 19 |
| `np.sum` | | | 5 |
| `np.unique` | | | 6 |
| `np.argsort, stable` | | | 4 |
| `np.round` | | | 2 |
| `elementwise ufuncs` | | | 213 |

## `sklearn_metrics`

Scoring a classifier: ROC, precision-recall, calibration, confusion matrix. Source: scikit-learn (sklearn.metrics, sklearn.calibration), called as a library.

### Small: 50,000 binary predictions, 15,000 predictions over 10 classes

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 1 | |
| `x[mask]` | float64 | 53 | |
| `a[idx], np.take` | 32-bit | 4 | |
| `a[idx], np.take` | 64-bit | 33 | |
| `x[mask] = v` | float64 | 15 | |
| `np.nonzero` | bool | 2 | |
| `np.sum` | float64 | 9 | |
| `np.sum(x, axis=-1)` | float64 | 3 | |
| `np.nanmean` | float64 | 9 | |
| `np.bincount` | int64 | 16 | |
| `searchsorted <= 20` | float64 | 1 | |
| `searchsorted <= 10` | int64 | 19 | |
| `np.where(c, a, b)` | float64 | 2 | |
| `np.unique` | int64 | 67 | |
| `np.argsort, stable` | float64 | 4 | |
| `argsort(axis=1)` | float64 | 1 | |
| `x *= y` | float64 | 1 | |
| `elementwise ufuncs` | numeric | 217 | |
| `x[mask]` | | | 4 |
| `a[idx], np.take` | | | 19 |
| `x[mask] = v` | | | 23 |
| `x[idx] = v` | | | 19 |
| `np.nonzero` | | | 4 |
| `np.cumsum` | | | 7 |
| `x.astype(float32)` | | | 49 |
| `np.sum` | | | 17 |
| `np.bincount` | | | 2 |
| `np.isin` | | | 3 |
| `np.where(c, a, b)` | | | 2 |
| `m.any(axis=1)` | | | 1 |
| `sort(axis=1)` | | | 3 |
| `elementwise ufuncs` | | | 166 |

### Large: 1,000,000 binary predictions, 300,000 predictions over 10 classes

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 1 | |
| `x[mask]` | float64 | 53 | |
| `a[idx], np.take` | 32-bit | 4 | |
| `a[idx], np.take` | 64-bit | 33 | |
| `x[mask] = v` | float64 | 15 | |
| `np.nonzero` | bool | 2 | |
| `np.sum` | float64 | 9 | |
| `np.sum(x, axis=-1)` | float64 | 3 | |
| `np.nanmean` | float64 | 9 | |
| `np.bincount` | int64 | 16 | |
| `searchsorted <= 20` | float64 | 1 | |
| `searchsorted <= 10` | int64 | 19 | |
| `np.where(c, a, b)` | float64 | 2 | |
| `np.unique` | int64 | 67 | |
| `np.argsort, stable` | float64 | 4 | |
| `argsort(axis=1)` | float64 | 1 | |
| `x -= y` | float64 | 4 | |
| `x *= y` | float64 | 4 | |
| `x /= y` | float64 | 1 | |
| `elementwise ufuncs` | numeric | 190 | |
| `x[mask]` | | | 4 |
| `a[idx], np.take` | | | 19 |
| `x[mask] = v` | | | 23 |
| `x[idx] = v` | | | 19 |
| `np.nonzero` | | | 4 |
| `np.cumsum` | | | 7 |
| `x.astype(float32)` | | | 49 |
| `np.sum` | | | 17 |
| `np.bincount` | | | 2 |
| `np.isin` | | | 3 |
| `np.where(c, a, b)` | | | 2 |
| `m.any(axis=1)` | | | 1 |
| `sort(axis=1)` | | | 3 |
| `elementwise ufuncs` | | | 193 |

## `empyrical_stats`

Risk and return statistics of daily return series. Source: empyrical-reloaded, called as a library.

### Small: 60 series of 5,040 daily returns

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | float64 | 120 | |
| `x[mask]` | float64 | 420 | |
| `x[mask] = v` | float64 | 240 | |
| `np.where(c, a, b)` | float64 | 120 | |
| `fmax.accumulate` | float64 | 120 | |
| `np.cumprod axis=0` | float64 | 60 | |
| `fmax.acc axis=0` | float64 | 60 | |
| `np.percentile` | float64 | 180 | |
| `x *= y` | float64 | 60 | |
| `elementwise ufuncs` | numeric | 3,600 | |
| `bn.nanmean` | float64 | 240 | |
| `  axis=None` | float64 | 240 | |
| `bn.nanstd` | float64 | 60 | |
| `  axis=None` | float64 | 60 | |
| `bn.nanmin` | float64 | 120 | |
| `  axis=None` | float64 | 60 | |
| `bn.nanmax` | float64 | 60 | |
| `  axis=None` | float64 | 60 | |
| `x[mask]` | | | 300 |
| `a[idx], np.take` | | | 120 |
| `x[mask] = v` | | | 180 |
| `np.cumsum` | | | 60 |
| `np.mean` | | | 120 |
| `np.where(c, a, b)` | | | 120 |
| `elementwise ufuncs` | | | 3,120 |
| `bn.nanmean` | | | 60 |
| `bn.nanstd` | | | 60 |
| `bn.nanmin` | | | 120 |

### Large: 6 series of 50,400 daily returns

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | float64 | 12 | |
| `x[mask]` | float64 | 42 | |
| `x[mask] = v` | float64 | 24 | |
| `np.where(c, a, b)` | float64 | 12 | |
| `fmax.accumulate` | float64 | 12 | |
| `np.cumprod axis=0` | float64 | 6 | |
| `fmax.acc axis=0` | float64 | 6 | |
| `np.percentile` | float64 | 18 | |
| `x *= y` | float64 | 6 | |
| `elementwise ufuncs` | numeric | 108 | |
| `bn.nanmean` | float64 | 24 | |
| `  axis=None` | float64 | 24 | |
| `bn.nanstd` | float64 | 6 | |
| `  axis=None` | float64 | 6 | |
| `bn.nanmin` | float64 | 12 | |
| `  axis=None` | float64 | 6 | |
| `bn.nanmax` | float64 | 6 | |
| `  axis=None` | float64 | 6 | |
| `x[mask]` | | | 30 |
| `a[idx], np.take` | | | 12 |
| `x[mask] = v` | | | 18 |
| `np.cumsum` | | | 6 |
| `np.mean` | | | 12 |
| `np.where(c, a, b)` | | | 12 |
| `elementwise ufuncs` | | | 564 |
| `bn.nanmean` | | | 6 |
| `bn.nanstd` | | | 6 |
| `bn.nanmin` | | | 12 |
