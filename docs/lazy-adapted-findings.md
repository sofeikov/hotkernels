# The benchmark programs adapted a little, with NumPy's bits kept

Every program the lazy layer is timed on, the twenty-six of the corpus that run eagerly and the ten from other codebases, is run as it was published. That is the fair test, and its figures stand ([lazy-fusion-design.md](lazy-fusion-design.md#the-tables-taken-again-in-turn), [lazy-codebases-findings.md](lazy-codebases-findings.md)). This document asks a second question. A user may be willing to change a few lines of a program so that the package can do more with it, as one rewrites a loop a little for a JIT. Given that, how much faster does the program run fused under `hotkernels.install()`?

The changes had to keep three rules:

- **The same results, bit for bit.** The results must match the original program's on plain NumPy, eagerly under `install()`, and fused. The tool checks this before it times anything, and a test checks it at the other size.
- **No change of algorithm.** Each value must go through the same operations, rounded in the same order. What moves is logistics: a copy not made, a cast that changes no value, a loop written as one statement, a temporary named so it is made once, a call spelled so a kernel takes it. No reassociation, no `x ** 3` as `x * x * x`, no dropped work whose result is used.
- **Low cost.** A change a user could make in minutes after reading the program.

Nothing here is in the package. The adapted programs are in [`prototypes/lazy/programs/adapted/`](../prototypes/lazy/programs/adapted/), one module per program. Each copies the original code and marks every changed line with `# adapted:`.

## Summary

- **Sixteen of the thirty-six programs have an adaptation that pays; twenty do not.** Fused under `install()` against the original on plain NumPy, at the large size on an Apple M1 Pro, the sixteen go from 0.99x to 2.80x as published, to 1.16x to 14.5x adapted. Isoneutral mixing goes from 1.16x to 1.39x, the cavity flow from 2.80x to 3.03x, perlin-numpy from 1.96x to 4.37x, the convolutional network from 1.12x to 1.26x. [The table](#the-sixteen-programs) has all sixteen.
- **The largest gains are not the package's.** Five adaptations make the program much faster on plain NumPy as well, and the package then adds what it added before, or less: the constellation decision 12.1x (a loop over 81,920 samples written as one statement), SALib 3.6x (the same resamples and variances taken once instead of fifteen times), perlin-numpy 2.2x, the flame fractal 1.6x, the azimuthal integration 1.7x. A user gains these with or without hotkernels.
- **For four programs the adaptation is worth something only with the package.** The program on plain NumPy gains 3% or less, and the package's own gain over NumPy grows:

  | Program | Package's gain, as published | Package's gain, adapted | Fused adapted against fused published |
  |---|---|---|---|
  | `veros_isoneutral` | 1.16x | 1.35x | 1.20x |
  | `dlfs_convnet` | 1.12x | 1.25x | 1.13x |
  | `veros_tke` | 1.15x | 1.22x | 1.09x |
  | `cavity_flow` | 2.80x | 2.94x | 1.08x |

  These four are the experiment's answer: **about 1.1x to 1.2x more, for one to three lines.** The lines do one of three things: copy a strided time level once so the layer stops giving up the expressions that read it; let an in-place update be a deferred write the layer fuses; or hand an installed kernel the contiguous array or mask it needs. Matplotlib's hill shading and Astropy's models gain about as much (1.09x, 1.08x), but they gain 6% to 7% on plain NumPy as well.
- **Each of these four is something the layer or the package could do itself.** Then the published program would gain the same with no change. They are listed in [What the layer could do instead](#what-the-layer-could-do-instead). Two were found more than once: a view that steps, read by several expressions, could be gathered once for all of them (two Veros routines); and an in-place operator on part of an array could be read as a deferred write.
- **Twenty programs have nothing a few lines could change.** Most of their time is in calls nothing bit-identical may replace: the mathematics library's `pow`, `cos`, `tanh`, `erf` (attention, pvlib, Black-Scholes, prysm); complex `abs` (the first Mandelbrot); BLAS; arrays under the 32,768 elements the layer defers (the perceptron, the recurrent network, scikit-learn's perceptron); or a library's internals, which are not the user's to adapt (nine programs that are calls into pandas, scikit-learn, trimesh, empyrical, scikit-image and Astropy). For a few, what could be changed was under 5% and was not kept. [The twenty](#the-twenty-that-were-left-as-they-are) says why for each.
- **An unchanged copy of a program came out 1.06x faster on the first take, and the tool was changed for it.** The adapted version always ran straight after the original, and the second of two runs of the same program found the process in a state that favoured it. The tool now changes the order every round, and two unchanged copies (`hdiff`, `veros_eos`) measure 1.00x. [How it was measured](#how-it-was-measured).

## How it was measured

```bash
uv run --group apps --group workloads --group codebases python -m prototypes.lazy.programs.adapted_time --size large --runs 6
```

[`adapted_time`](../prototypes/lazy/programs/adapted_time.py) takes each module of `adapted/` and the program it adapts. It runs both on the original's inputs, three ways each: on plain NumPy, eagerly under `install()`, and fused under `install()`. It checks the adapted program's results against the original's bit for bit, every way, and only then times all six runs in turn, round after round. The quickest run of each counts, as in `fusion_time`. [`tests/test_lazy_adapted.py`](../tests/test_lazy_adapted.py) runs the same check at the small size.

**The order within a round matters, and it now alternates.** In the first take the adapted version always ran right after the original, way by way. Two unchanged copies were timed as controls. The copy of `hdiff` came out at 1.00x, but the copy of `veros_eos` came out 1.06x faster fused and 3% slower on NumPy. Its program has many large temporaries, and the second of two runs back to back finds the allocator in the state the first left, as [issue 323](lazy-codebases-findings.md#issue-323-the-ways-timed-in-turn-by-default) found for the ways of `fusion_time`. The tool now puts the adapted version first in every other round. With an even number of rounds both controls read 1.00x fused and 0.99x to 1.00x on NumPy. The table below is that second take. Apart from the `veros_eos` copy, every program's `fused*/fused` in the first take was within 2% of its figure here, either way.

**How the adaptations were found.** Eight agents each took a group of programs. Each read the program, profiled its fused run (`limit`, `mine`, `fuse.STATS`, `record_graphs`), tried what the rules allow, and kept a change only if it was worth about 5% or more of the fused run. They shared the machine, so their timings were only a first screen. Where an agent made several changes it timed each one out again, and every kept change earns its place. A further agent then read every module against its original. It tried to refute each change on inputs other than the benchmark's: NaNs, signed zeros, float32 and complex64 inputs, small grids. It found three changes that were exact on the benchmark's data but not on all inputs, and each was fixed before the timing:

- `mpl_hillshade` squared float32 gradients in float32. It now converts them to float64 first, as the original's float64 `normal` array does.
- `make_decision` returned the constellation's element type, where the original returns the samples'. It now converts the result.
- `cavity_flow` leaves memory unwritten on a grid of two points along an axis, which the original does not. Its docstring now asks for three or more points each way. The program's grids have 61 and 401.

Apple M1 Pro, NumPy 2.5.5, CPython 3.13, the layer's C core and fused kernels built, load average 2.2 to 3.4 during the take. The other machines of the study were not used.

## The sixteen programs

`uv run --group apps --group workloads --group codebases python -m prototypes.lazy.programs.adapted_time --size large --runs 6`, the quickest of 6 rounds, in milliseconds. A `*` marks the adapted program. `inst.` is the eager program under `install()`, and `fused` is the lazy layer with fusion under `install()`. Every `vs NumPy` is against the original program on plain NumPy.

```text
program             NumPy ms     inst.     fused  NumPy* ms    inst.*    fused*     fused   NumPy*   fused*  fused*/
                                                                                 vs NumPy vs NumPy vs NumPy    fused
regression             40.55     39.00     34.72      38.62     37.15     33.27     1.17x    1.05x    1.22x    1.04x
particle_filter       366.67    324.13    254.47     315.85    276.44    241.89     1.44x    1.16x    1.52x    1.05x
veros_isoneutral      222.06    222.03    191.48     215.71    215.53    160.20     1.16x    1.03x    1.39x    1.20x
veros_tke             100.55     98.22     87.30      97.74     95.10     80.16     1.15x    1.03x    1.25x    1.09x
cavity_flow           158.59    158.08     56.57     154.17    153.63     52.35     2.80x    1.03x    3.03x    1.08x
flame                 140.60     88.34     91.60      78.23     54.49     57.87     1.53x    1.80x    2.43x    1.58x
azimint_naive         175.25    157.45    158.19     111.68     94.46     95.03     1.11x    1.57x    1.84x    1.66x
mandelbrot2           164.12    148.59    149.79     132.77    125.05    126.92     1.10x    1.24x    1.29x    1.18x
make_decision         144.60     86.10    120.83      10.77      9.61      9.99     1.20x   13.43x   14.47x   12.09x
perlin_noise         1107.19   1123.60    566.08     344.46    343.96    253.34     1.96x    3.21x    4.37x    2.23x
dlfs_convnet          563.11    491.20    504.41     562.23    438.25    448.27     1.12x    1.00x    1.26x    1.13x
mpl_hillshade         179.98    175.79    159.54     167.71    163.55    146.19     1.13x    1.07x    1.23x    1.09x
skimage_delta_e       281.08    270.29    258.12     260.12    254.64    241.89     1.09x    1.08x    1.16x    1.07x
salib_sobol           339.63    339.91    338.66      93.38     93.45     93.02     1.00x    3.64x    3.65x    3.64x
astropy_models        149.39    149.24    128.82     140.92    140.74    119.39     1.16x    1.06x    1.25x    1.08x
speech_mfcc            42.13     42.16     42.74      29.61     29.59     30.23     0.99x    1.42x    1.39x    1.41x
```

The two controls, unchanged copies timed the same way in the same take: `hdiff` 69.89 / 29.85 ms original, 69.83 / 29.86 ms copy (NumPy / fused), 1.00x; `veros_eos` 127.26 / 74.88 ms original, 128.00 / 74.74 ms copy, 1.00x.

The question is what the package does for the program, so the gain that matters is the package's: the adapted program on plain NumPy against the adapted program fused (`NumPy*` over `fused*`), set beside the same ratio for the original.

| Program | Package's gain, published | Package's gain, adapted | Whose gain the adaptation is |
|---|---|---|---|
| `veros_isoneutral` | 1.16x | 1.35x | The package's |
| `dlfs_convnet` | 1.12x | 1.25x | The package's (its installed kernel, eagerly as well) |
| `veros_tke` | 1.15x | 1.22x | The package's |
| `cavity_flow` | 2.80x | 2.94x | The package's |
| `azimint_naive` | 1.11x | 1.18x | Mostly NumPy's (1.57x); the package's grows a little |
| `astropy_models` | 1.16x | 1.18x | Both, about equally |
| `mpl_hillshade` | 1.13x | 1.15x | Both, about equally |
| `regression` | 1.17x | 1.16x | NumPy's, 1.05x, and under 5% fused |
| `skimage_delta_e` | 1.09x | 1.08x | NumPy's |
| `particle_filter` | 1.44x | 1.31x | NumPy's |
| `flame` | 1.53x | 1.35x | NumPy's |
| `mandelbrot2` | 1.10x | 1.05x | NumPy's |
| `perlin_noise` | 1.96x | 1.36x | Mostly NumPy's (3.21x); fused is still 1.36x above it |
| `make_decision` | 1.20x | 1.08x | NumPy's (13.4x) |
| `salib_sobol` | 1.00x | 1.00x | NumPy's (3.64x) |
| `speech_mfcc` | 0.99x | 0.98x | NumPy's (1.42x) |

A program where the package's gain falls after adapting is one where the adaptation removed the slow NumPy calls a kernel had served. The package then has less left to do.

## Each adaptation

### Gains with the package only

- **`veros_isoneutral`, three changes, 1.20x fused.**
  - Temperature and salinity at time level `tau` are copied once each with `np.ascontiguousarray(temp[:, :, :, tau])` and read from the copies. Seven expressions read every third element of those arrays, and the layer gave them up because a gather for each would cost more than it saves. On the copies all seven are fused. Worth about 4.5% by itself.
  - `sumz`, `sumx` and `sumy` are made with `np.zeros_like` of the part they cover, where the original takes that part of a new array (`np.zeros_like(K_11)[1:-2, 2:-2]`). A `+=` into a view of an array that already has its values is made at once and computes everything pending first. A `+=` into an array of the layer's own waits as a write. Worth about 10%.
  - `sumz[:, :, ki:] += e` is written `sumz[:, :, ki:] = sumz[:, :, ki:] + e`. The addition then becomes a deferred write fused with `e`, a five-operation program, where it was a NumPy call of its own. Worth about 5%.

  The three together cut the graph at 9 places where it was cut at 16.
- **`veros_tke`, one change, 1.09x fused.** The kinetic energy at time level `tau` is copied once with `np.ascontiguousarray` and read from the copy at the five places that read it. The routine writes only level `taup1`, so the copy holds the same values at every read. The layer had given up eight programs on the stepping level, the advection's differences and two lateral fluxes. On the copy they are fused. The same copy of `dtke`, `u`, `v` and `w` gained nothing and was not kept.
- **`cavity_flow`, one change, 1.08x fused.** Each sweep of the pressure iteration writes the new iterate into a new array (`np.empty_like`) and reads the last one where it is. The original copies the field (`pn = p.copy()`) and writes into it. Every element ends as the original's: the interior first, then the boundary rows and columns in the original's order. This removes 200 copies of a 401 × 401 field, which the layer has to make because the program asks for them. The caller's `p` gets the last iterate once per time step. Two variants were slower: two buffers swapped between sweeps, and one graph for the whole run (6,900 nodes, 131 ms of computing against 97 ms in 20 graphs).
- **`dlfs_convnet`, two changes in the book's `Relu`, 1.13x fused, and 1.12x eagerly under `install()`.**
  - The forward pass takes the mask from its own C-ordered copy (`out <= 0`) and not from the input (`x <= 0`), which the convolution left transposed. With a mask in the same layout as the array, hotkernels' kernel for `x[mask] = 0` takes the call: 8.6 ms down to 1.9 ms on a batch.
  - The backward pass makes its gradient contiguous before the masked write, since `col2im` hands it a slice of a padded array that the kernel does not take. A copy and the kernel cost less than NumPy's masked write.

  The module puts its `Relu` in place of the network's two after the network is built. This stands in for editing `layers.py`.

### Gains on any NumPy

- **`make_decision`, 12.1x.** The loop over 81,920 samples, six calls on 32 symbols each, becomes one statement on a samples-by-symbols matrix: `np.argmin(abs(E[:, None] - symbols)**2, axis=1)`. Each pair gets the same subtraction, `abs` and square, and `argmin` along rows takes the first smallest, as the call for each row did. Plain NumPy gains 13.4x from this, and hotkernels serves the `argmin` along rows. As published, fused was behind the eager program under `install()` (0.71x), because every call was on 32 elements and only paid the layer's cost. Adapted, it is level with it (0.96x).
- **`salib_sobol`, 3.64x.** SALib's `analyze` and three estimators are copied, about 100 lines, so this is the least low-cost of the sixteen. The resamples `A[r]`, `B[r]` and `AB[r, j]` are taken once each, 8 gathers of 3.3 million elements where the original made 39. The concatenation `np.r_[A, B]`, its range and its variance are computed once for the sample and once for the resamples, where each estimator computed them again, 15 times for the resamples. This removes repeated work, the same calls on the same operands. The fused run is level with plain NumPy both ways.
- **`perlin_noise`, 2.23x fused.**
  - `g % 1` is written `g - np.floor(g)`. For a divisor of 1.0, NumPy's remainder is exactly that for every value ([lazy-inexact-design.md](lazy-inexact-design.md#npradians-and-npdegrees-one-multiplication-built) has the 100-million-value check). `%` is a call of the mathematics library and ends every expression.
  - The gradients are kept as two arrays, and each `np.sum(np.dstack((x, y)) * g, 2)` is written `0.0 + x * gx + y * gy`. That is how NumPy adds a row of two: from 0.0, left to right. The four `dstack` copies per octave were made at once and cut the expressions.

  The floor change alone is 1.86x fused, the dot products alone 1.13x. Plain NumPy gains 3.21x, and fused stays 1.36x above it.
- **`azimint_naive`, 1.66x.** Each bin edge is compared with the radii once and kept for the next bin. The mask is `inside & ~outside` in place of `(r1 <= radius) & (radius < r2)`, which is the same mask for every input, NaN included. This is one comparison of 200,000 radii per bin where there were two. Neither form is fused, since masks are not float64.
- **`flame`, 1.58x.**
  - The points of each transform are taken as indices, `np.flatnonzero(pick == k)`, so the three writes back are NumPy's quick indexed write and not its write of an array through a mask: 12 µs against 98 µs.
  - The density is one `np.bincount` after the loop, where the original added 25 per-step counts into a float64 image. The counts are whole numbers below 2**53, so the sum is exact either way.

  The arrays of 25,000 points are under the layer's floor, and fused trails the eager run under `install()` by 3.4 ms either way.
- **`mandelbrot2`, 1.18x.** The escaped points are found once with `np.flatnonzero`, served by hotkernels, and read by index. One flat position per point replaces the pair `Xi`, `Yi`, so one array goes through the mask where two did, and the escapes are written through flat views by one index. Everything is complex or integer, so nothing is fused.
- **`particle_filter`, 1.05x fused, 1.16x on NumPy.** `particles[:, :2] += particles[:, 2:] * DT` is written as two column statements, two strided loops of 100,000 elements in place of 100,000 rows of two. The resampling gather is written `np.take(..., axis=0)`, the same rows in half the time.
- **`skimage_delta_e`, 1.07x.** The two piecewise curves of the colour conversion, sRGB's power and CIELAB's cube root, are written `np.where(mask, f(arr), g(arr))`. The original gathers through the mask, writes back, and does the same through its complement. This copies three functions of `skimage.color`. A side effect: `np.power` now also runs on the elements the mask rejects. For inputs below -0.055, which images in the range 0 to 1 never have, it warns where the original does not.
- **`speech_mfcc`, 1.41x.** `framesig` takes the frames as `sliding_window_view(padsignal, frame_len)[::frame_step]`. The original builds a table of 4.8 million int64 positions and gathers through it. As published, fused and plain NumPy are level (0.99x), and adapted they still are (0.98x).

### Under 5% fused

- **`regression`, 1.04x.** The column mean is handed to `X.std(axis=0, mean=mean)`, which removes one reduction down 3.2 million elements. NumPy's `_var` computes the mean with the calls `X.mean` makes, so the bits are the same for float64. The change was kept because the agent's 30-to-40-round A/B gave 1.06x to 1.10x. Here it reads 1.04x, and it gains as much on plain NumPy (1.05x).
- **`mpl_hillshade` and `astropy_models`, 1.09x and 1.08x.**
  - Hill shading computes the length of each normal from the two contiguous gradients before stacking them. The original sums the squares of channels that step by three and divides the stacked array in place.
  - Astropy's grid is made with `np.mgrid[0.0:side, 0.0:side]`, float64, in place of int64. Each model's first operation, `x - x_0` with a float `x_0`, then joins its fused expression instead of being NumPy's pass converting whole numbers.

  Both gain 6% to 7% on plain NumPy as well.

## The twenty that were left as they are

| Program | Why nothing a few lines could change |
|---|---|
| `attention` | `x ** 3` is 11.6 ms of 28, `tanh` and `exp` 5.7 ms, the matrix products 6 ms. The fusable rest is 1.85 ms. Three bit-identical changes together gained 1.6% to 2.7% at the large size and lost at the small one |
| `perceptron` | Every array of a step is under the 32,768 elements the layer defers. The gap to the eager run under `install()` is the layer's cost per call. The best changes together gained 1% to 4% |
| `char_rnn` | Every array is under the floor; all of Whh's 10,000 elements and the vocabulary's 58 characters. Computing `exp` once where it is computed twice gains 2% on NumPy and fused alike |
| `veros_eos` | Already fused throughout and below the floor of `limit`. Recomputing cheap intermediates instead of storing them gained 2.5% to 4%; recomputing shared ones lost |
| `hdiff` | Four kernel calls at about 46 GB/s, close to what one core streams. Cache blocking in slabs was slower at every size, because each slab's write into a view computed the graph early |
| `black_scholes` | `scipy.special.erf` is 52 of 86 ms, and `log` and `exp` another 17. The arithmetic is already one graph |
| `mandelbrot1` | Complex `abs` over the whole grid is half the time and must keep its bits. Indices instead of the mask gained nothing |
| `example` | Single calls the kernels already serve. Its `np.clip` as `np.minimum(np.maximum(...))` fuses but is slower than NumPy's one-pass clip |
| `pvlib_solar` | 75% is `cos`, `sin`, `pow` and `%` of the mathematics library. Taking `jce ** 3` once in five functions is worth about 3% and changes five signatures |
| `sklearn_mlp` | BLAS, gathering each batch by position, and batches under the floor |
| `prysm_zernike` | `sin`, `cos`, `r ** m`, the FFT and complex arithmetic. Writing the polynomials into one stack gained 3% to 4% |
| `trimesh_mesh`, `sklearn_metrics`, `empyrical_stats`, `skimage_pipeline`, `pandas_sales`, `astropy_timeseries`, `azimint_hist`, `pandas_filter`, `equalize_hist` | Calls into a library that keeps its own `numpy`. The program's own lines are under 1% of its time, and the library's internals are not the user's to adapt |

## What the layer could do instead

Each adaptation that is the package's points at something the layer or the package could do for the published program. Each is a finding, not a plan.

- **Gather a stepping view once for every expression that reads it.** `x[..., tau]` read by several programs of one computation: the layer gives each program up today, where one shared contiguous copy would let them all fuse (`veros_isoneutral` 4.5%, `veros_tke` 9%).
- **Read `part += e` as `part[...] = part + e`.** An in-place operator into a view of an array that has its values is made at once and cuts the graph. The assignment is deferred and fused with `e`, with the same bits (`veros_isoneutral` 15% from this and the `zeros_like` change). Where the target steps, the deferred write was slower than NumPy's in-place pass (`veros_tke`), so the rule is for contiguous targets.
- **Compute a pending mask in the layout of the array it will index.** `mask = x <= 0` is the one comparison the layer lets wait. Computed in C order, it would let hotkernels' `x[mask] = 0` kernel serve the book's `Relu` unchanged (`dlfs_convnet`). The kernel could also take an array whose rows are contiguous with gaps between them.
- **Leave out a copy that the writes after it overwrite.** `pn = p.copy()` followed by writes that cover every element of `p`: the layer could compute into new memory and rename (`cavity_flow` 8%).
- **`x % 1.0` as `x - floor(x)`,** if the kernels had a floor. That one rule is most of perlin-numpy's gain: 268 ms of its 581 ms fused run.
- **Merge identical pending calls.** `A[r]` written twelve times makes twelve nodes and twelve gathers. `jce ** 3` is made in five functions of pvlib. Keying a pure call by its operation and operands is bit-safe.
- **Convert a whole-number operand inside an expression.** An int64 operand of a float64 result ends an expression today. Its conversion is exact below 2**53 (`astropy_models` 8%).
- **A float32 operand of a float64 operation.** NumPy converts it exactly before the float64 loop, so a kernel could read it as float64. That would let the transformer block's layer norms and bias additions fuse, which are float64 from the first block's output on.
- **For hotkernels:**
  - `np.interp(x.flat, xp, fp)`, as `skimage.exposure.equalize_hist` writes it, is not served, because `x.flat` is a `flatiter`. With an `ndarray` the installed kernel takes the same call: 123.7 ms down to 6.9 ms at 1700 × 1700, with NumPy's bits.
  - `x[mask] = values` with an array of values goes to NumPy, at 98 µs against 12 µs by index for 11,000 of 25,000 elements.
  - `x[mask]` on complex128 has no kernel (both Mandelbrot programs).
  - `np.sum` of a C-contiguous array of two dimensions is left to NumPy, though NumPy adds it in memory order as one run, as for one dimension.
