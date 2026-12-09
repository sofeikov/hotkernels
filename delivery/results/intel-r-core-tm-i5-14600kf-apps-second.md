# Applications, second set, with and without hotkernels: Intel(R) Core(TM) i5-14600KF

Written by `uv run --group apps delivery apps --set second --profile --record`. Do not edit. What the figures mean is in [docs/applications-second-findings.md](../../docs/applications-second-findings.md).

- **Machine:** Intel(R) Core(TM) i5-14600KF, Linux-7.0.0-48-generic-x86_64-with-glibc2.43
- **Software:** Python 3.13.15, NumPy 2.5.5, trimesh 5.2.1, scikit-learn 1.9.1, empyrical-reloaded 0.7.3, pandas 3.1.1, scipy 1.18.1, scikit-image 0.26.0, astropy 8.0.3, hotkernels at e683297
- **Load average when the run started:** 0.68
- **GitHub Actions runs unfinished when it started:** 2
- **Method:** 7 alternating rounds of each side, the best of each. A round is one run, or as many runs as last 100 ms where one is shorter; the times are of one run. Results compared bit for bit on every round.
- **Profile:** sampled with `perf record -e cpu-clock:u -F 1000 -g --user-callchains`, user space only: the kernel's time is not in the shares.

## Times

| Application | Size | Data | NumPy | `install()` | Faster by | Results | `install(inexact=True)` | Faster by | Kernel calls | Left to NumPy |
|---|---|---|---|---|---|---|---|---|---|---|
| `particle_filter` | small | 2,000 particles, 100 steps | 20.0 ms | 16.2 ms | 1.23x | identical | 16.1 ms | 1.24x | 2,886 | 982 |
| `particle_filter` | large | 100,000 particles, 100 steps | 1004.5 ms | 851.9 ms | 1.18x | identical | 845.7 ms | 1.19x | 689 | 3,283 |
| `veros_ocean` | small | a grid of 81 × 81 × 11 points | 41.2 ms | 40.1 ms | 1.03x | identical | 40.1 ms | 1.03x | 48 | 961 |
| `veros_ocean` | large | a grid of 204 × 204 × 26 points | 835.7 ms | 821.8 ms | 1.02x | identical | 820.5 ms | 1.02x | 363 | 974 |
| `skimage_pipeline` | small | 4 images of 256 × 256 | 90.4 ms | 81.2 ms | 1.11x | identical | 81.4 ms | 1.11x | 19,401 | 27,961 |
| `skimage_pipeline` | large | 4 images of 1,024 × 1,024 | 1119.8 ms | 1022.3 ms | 1.10x | identical | 1020.2 ms | 1.10x | 204,371 | 391,430 |
| `pandas_sales` | small | 100,000 sales in 200 stores over 365 days | 26.8 ms | 24.8 ms | 1.08x | identical | 24.8 ms | 1.08x | 317 | 354 |
| `pandas_sales` | large | 2,000,000 sales in 200 stores over 365 days | 438.4 ms | 405.0 ms | 1.08x | identical | 404.7 ms | 1.08x | 317 | 354 |
| `astropy_timeseries` | small | 10 light curves of 1,000 points, 4 images of 256 × 256 | 174.1 ms | 152.5 ms | 1.14x | identical | 152.3 ms | 1.14x | 12,102 | 8,604 |
| `astropy_timeseries` | large | 10 light curves of 5,000 points, 4 images of 1,024 × 1,024 | 1584.3 ms | 1267.5 ms | 1.25x | identical | 1268.4 ms | 1.25x | 29,290 | 21,454 |

The median of the 7 rounds, to show the noise, and the runs in each round:

| Application | Size | Runs per round | NumPy, best | NumPy, median | `install()`, best | `install()`, median |
|---|---|---|---|---|---|---|
| `particle_filter` | small | 5 | 20.0 ms | 20.0 ms | 16.2 ms | 16.3 ms |
| `particle_filter` | large | 1 | 1004.5 ms | 1006.8 ms | 851.9 ms | 854.1 ms |
| `veros_ocean` | small | 3 | 41.2 ms | 41.4 ms | 40.1 ms | 40.2 ms |
| `veros_ocean` | large | 1 | 835.7 ms | 836.6 ms | 821.8 ms | 822.4 ms |
| `skimage_pipeline` | small | 1 | 90.4 ms | 91.0 ms | 81.2 ms | 81.6 ms |
| `skimage_pipeline` | large | 1 | 1119.8 ms | 1125.3 ms | 1022.3 ms | 1023.4 ms |
| `pandas_sales` | small | 4 | 26.8 ms | 27.0 ms | 24.8 ms | 24.9 ms |
| `pandas_sales` | large | 1 | 438.4 ms | 439.4 ms | 405.0 ms | 406.0 ms |
| `astropy_timeseries` | small | 1 | 174.1 ms | 175.5 ms | 152.5 ms | 153.5 ms |
| `astropy_timeseries` | large | 1 | 1584.3 ms | 1591.6 ms | 1267.5 ms | 1269.6 ms |

## `particle_filter`

A bootstrap particle filter tracking a target from range and bearing. Source: Written for this study.

### Small: 2,000 particles, 100 steps

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 100 | |
| `x[mask]` | float64 | 100 | |
| `a[idx], np.take` | 64-bit | 41 | |
| `np.sum` | float64 | 200 | |
| `np.searchsorted` | float64 | 41 | |
| `x % c` | float64 | 100 | |
| `elementwise ufuncs` | numeric | 2,304 | |
| `np.cumsum` | | | 41 |
| `x.astype(float32)` | | | 2 |
| `elementwise ufuncs` | | | 939 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 5.6% | 5.3% |
| NumPy | 68.4% | 60.2% |
| BLAS | 2.0% | 2.9% |
| Maths library | 15.6% | 19.5% |
| hotkernels | 0.0% | 3.7% |
| Memory and system | 8.4% | 8.4% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (6,005 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 16.7% | NumPy | `random_standard_normal` | `_generator.cpython-313-x86_64-linux-gnu.so` |
| 8.4% | NumPy | `__pyx_f_5numpy_6random_6_pcg64_pcg64_uint64` | `_pcg64.cpython-313-x86_64-linux-gnu.so` |
| 6.6% | NumPy | `DOUBLE_remainder` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 6.5% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 6.4% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 5.1% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 3.3% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | Maths library | `kernel` | `libm.so.6` |
| 2.8% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 1.2% | Maths library | `__ieee754_exp_fma` | `libm.so.6` |

The largest after `install()` (6,006 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 21.6% | NumPy | `random_standard_normal` | `_generator.cpython-313-x86_64-linux-gnu.so` |
| 10.8% | NumPy | `__pyx_f_5numpy_6random_6_pcg64_pcg64_uint64` | `_pcg64.cpython-313-x86_64-linux-gnu.so` |
| 6.6% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 6.2% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 3.9% | Maths library | `kernel` | `libm.so.6` |
| 3.5% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Maths library | `__ieee754_exp_fma` | `libm.so.6` |
| 1.5% | NumPy | `random_standard_normal_fill` | `_generator.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | Maths library | `hypot@@GLIBC_2.35` | `libm.so.6` |
| 1.2% | Maths library | `__ieee754_log_fma` | `libm.so.6` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 87.6% | 1 | `apps/particle_filter.py:98(run)` |
| 6.2% | 41 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 1.0% | 41 | `apps/particle_filter.py:81(systematic_resample)` |
| 0.9% | 300 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 0.9% | 300 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 0.9% | 41 | `<method 'cumsum' of 'numpy.ndarray' objects>` |
| 0.5% | 200 | `numpy/_core/fromnumeric.py:2342(sum)` |
| 0.3% | 100 | `<method 'argmax' of 'numpy.ndarray' objects>` |
| 0.3% | 182 | `numpy/_core/fromnumeric.py:48(_wrapfunc)` |
| 0.2% | 100 | `numpy/_core/fromnumeric.py:1259(argmax)` |

### Large: 100,000 particles, 100 steps

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 100 | |
| `x[mask]` | float64 | 100 | |
| `a[idx], np.take` | 64-bit | 42 | |
| `np.sum` | float64 | 200 | |
| `np.searchsorted` | float64 | 42 | |
| `x += y` | float64 | 100 | |
| `x % c` | float64 | 100 | |
| `elementwise ufuncs` | numeric | 5 | |
| `np.cumsum` | | | 42 |
| `x.astype(float32)` | | | 2 |
| `elementwise ufuncs` | | | 3,239 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 0.4% | 0.4% |
| NumPy | 74.6% | 63.5% |
| BLAS | 2.7% | 3.7% |
| Maths library | 15.1% | 19.0% |
| hotkernels | 0.0% | 5.3% |
| Memory and system | 7.3% | 8.2% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (5,598 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 18.9% | NumPy | `random_standard_normal` | `_generator.cpython-313-x86_64-linux-gnu.so` |
| 8.6% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 8.4% | NumPy | `__pyx_f_5numpy_6random_6_pcg64_pcg64_uint64` | `_pcg64.cpython-313-x86_64-linux-gnu.so` |
| 7.4% | NumPy | `DOUBLE_remainder` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 7.1% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 4.6% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 3.5% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.4% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | Maths library | `kernel` | `libm.so.6` |
| 3.1% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `DOUBLE_square` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | NumPy | `random_standard_normal_fill` | `_generator.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,549 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 21.3% | NumPy | `random_standard_normal` | `_generator.cpython-313-x86_64-linux-gnu.so` |
| 10.4% | NumPy | `__pyx_f_5numpy_6random_6_pcg64_pcg64_uint64` | `_pcg64.cpython-313-x86_64-linux-gnu.so` |
| 7.8% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 5.7% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 4.6% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.1% | Maths library | `kernel` | `libm.so.6` |
| 3.9% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.5% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `DOUBLE_square` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | hotkernels | `searchsorted_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | Maths library | `__ieee754_exp_fma` | `libm.so.6` |
| 1.7% | NumPy | `random_standard_normal_fill` | `_generator.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | hotkernels | `add_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 90.0% | 1 | `apps/particle_filter.py:98(run)` |
| 8.0% | 42 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 0.7% | 42 | `<method 'cumsum' of 'numpy.ndarray' objects>` |
| 0.4% | 300 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 0.4% | 42 | `apps/particle_filter.py:81(systematic_resample)` |
| 0.2% | 100 | `<method 'argmax' of 'numpy.ndarray' objects>` |
| 0.1% | 42 | `<built-in method numpy.arange>` |
| 0.1% | 43 | `<built-in method numpy.zeros>` |
| 0.0% | 300 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 0.0% | 200 | `numpy/_core/fromnumeric.py:2342(sum)` |

## `veros_ocean`

Three routines of the Veros ocean model: equation of state, isoneutral mixing, turbulent kinetic energy. Source: https://github.com/dionhaefner/pyhpc-benchmarks at d438ef8, NumPy implementations copied unchanged.

### Small: a grid of 81 × 81 × 11 points

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.where(c, a, b)` | float64 | 9 | |
| `elementwise ufuncs` | numeric | 39 | |
| `np.where(c, a, b)` | | | 1 |
| `elementwise ufuncs` | | | 960 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 1.8% | 1.0% |
| NumPy | 77.3% | 75.3% |
| BLAS | 1.8% | 2.4% |
| Maths library | 0.3% | 0.7% |
| hotkernels | 0.0% | 0.7% |
| Memory and system | 18.7% | 19.8% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (4,320 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 17.9% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 16.7% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 15.3% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 7.4% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 6.6% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.9% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | NumPy | `PyArray_Where` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.9% | NumPy | `_aligned_strided_to_contig_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.9% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.7% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | BLAS | `scipy_dgtsv_` | `libscipy_openblas-5f890258.so` |
| 1.3% | NumPy | `DOUBLE_negative_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | NumPy | `raw_array_assign_array` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (4,512 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 18.9% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 17.6% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 15.6% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 8.4% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.8% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.8% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.4% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.9% | NumPy | `_aligned_strided_to_contig_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | BLAS | `scipy_dgtsv_` | `libscipy_openblas-5f890258.so` |
| 2.3% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.4% | NumPy | `raw_array_assign_array` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | NumPy | `DOUBLE_maximum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | NumPy | `DOUBLE_negative_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 36.6% | 1 | `equation_of_state/eos_numpy.py:63(gsw_dHdT)` |
| 24.7% | 1 | `isoneutral_mixing/isoneutral_numpy.py:24(isoneutral_diffusion_pre)` |
| 14.2% | 16 | `isoneutral_mixing/isoneutral_numpy.py:115(dm_taper)` |
| 5.7% | 1 | `turbulent_kinetic_energy/tke_numpy.py:137(integrate_tke)` |
| 4.7% | 3 | `turbulent_kinetic_energy/tke_numpy.py:61(_adv_superbee)` |
| 4.3% | 47 | `<built-in method numpy.array>` |
| 2.6% | 10 | `turbulent_kinetic_energy/tke_numpy.py:5(where)` |
| 2.0% | 1 | `turbulent_kinetic_energy/tke_numpy.py:30(solve_tridiag)` |
| 1.3% | 22 | `numpy/_core/numeric.py:97(zeros_like)` |
| 0.7% | 1 | `turbulent_kinetic_energy/tke_numpy.py:96(adv_flux_superbee_wgrid)` |

### Large: a grid of 204 × 204 × 26 points

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.where(c, a, b)` | float64 | 9 | |
| `x += y` | float64 | 86 | |
| `x -= y` | float64 | 35 | |
| `x *= y` | float64 | 165 | |
| `x /= y` | float64 | 42 | |
| `elementwise ufuncs` | numeric | 26 | |
| `np.where(c, a, b)` | | | 1 |
| `elementwise ufuncs` | | | 973 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 0.2% | 0.4% |
| NumPy | 83.7% | 62.9% |
| BLAS | 1.6% | 1.6% |
| Maths library | 0.6% | 0.6% |
| hotkernels | 0.0% | 20.9% |
| Memory and system | 13.9% | 13.6% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (5,264 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 26.8% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 13.4% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 11.7% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 11.3% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 6.6% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.7% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.2% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | NumPy | `PyArray_Where` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.2% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `DOUBLE_negative_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `_aligned_strided_to_contig_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | NumPy | `DOUBLE_absolute` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | BLAS | `scipy_dgtsv_` | `libscipy_openblas-5f890258.so` |
| 1.5% | NumPy | `DOUBLE_minimum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | NumPy | `DOUBLE_maximum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,217 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 18.2% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 13.2% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 11.8% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 9.2% | hotkernels | `multiply_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 6.0% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.2% | hotkernels | `add_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 4.3% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.0% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.2% | hotkernels | `subtract_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `DOUBLE_minimum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | hotkernels | `divide_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | NumPy | `_aligned_strided_to_contig_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | BLAS | `scipy_dgtsv_` | `libscipy_openblas-5f890258.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 30.3% | 1 | `equation_of_state/eos_numpy.py:63(gsw_dHdT)` |
| 30.2% | 1 | `isoneutral_mixing/isoneutral_numpy.py:24(isoneutral_diffusion_pre)` |
| 14.0% | 16 | `isoneutral_mixing/isoneutral_numpy.py:115(dm_taper)` |
| 6.4% | 3 | `turbulent_kinetic_energy/tke_numpy.py:61(_adv_superbee)` |
| 6.0% | 1 | `turbulent_kinetic_energy/tke_numpy.py:137(integrate_tke)` |
| 3.0% | 47 | `<built-in method numpy.array>` |
| 2.3% | 10 | `turbulent_kinetic_energy/tke_numpy.py:5(where)` |
| 1.8% | 1 | `turbulent_kinetic_energy/tke_numpy.py:30(solve_tridiag)` |
| 1.3% | 22 | `numpy/_core/numeric.py:97(zeros_like)` |
| 1.0% | 1 | `turbulent_kinetic_energy/tke_numpy.py:96(adv_flux_superbee_wgrid)` |

## `skimage_pipeline`

Segmenting and measuring objects in images: CLAHE, Otsu, labels, region properties, Canny, HOG. Source: scikit-image (skimage.exposure, filters, morphology, measure, feature), called as a library.

### Small: 4 images of 256 × 256

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 4 | |
| `np.clip` | float64 | 40 | |
| `x[mask]` | float32 | 4 | |
| `x[mask]` | float64 | 1,411 | |
| `x[mask] = v` | float64 | 512 | |
| `np.nonzero, matrix` | bool | 260 | |
| `np.sum` | uint8 | 256 | |
| `np.sum` | float64 | 280 | |
| `np.mean` | float64 | 260 | |
| `np.histogram` | float64 | 4 | |
| `x += y` | float32 | 16 | |
| `x % c` | float64 | 4 | |
| `elementwise ufuncs` | numeric | 16,350 | |
| `x[mask]` | | | 150 |
| `a[idx], np.take` | | | 48 |
| `x[mask] = v` | | | 537 |
| `np.cumsum` | | | 20 |
| `x.astype(float32)` | | | 1,376 |
| `np.sum` | | | 7,712 |
| `np.count_nonzero` | | | 554 |
| `np.bincount` | | | 260 |
| `np.unique` | | | 4 |
| `np.round` | | | 12 |
| `elementwise ufuncs` | | | 17,288 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 31.5% | 31.5% |
| NumPy | 32.7% | 26.7% |
| BLAS | 0.5% | 0.4% |
| Maths library | 7.7% | 8.2% |
| hotkernels | 0.0% | 1.8% |
| Memory and system | 5.1% | 5.4% |
| Other compiled code | 22.5% | 26.0% |

The largest functions on plain NumPy (5,676 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 13.1% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 8.1% | Other compiled code | `__pyx_fuse_1__pyx_pw_7skimage_7feature_13_hoghistogram_5hog_histograms` | `_hoghistogram.cpython-313-x86_64-linux-gnu.so` |
| 4.3% | Other compiled code | `NI_Correlate1D` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 3.6% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 3.3% | NumPy | `DOUBLE_remainder` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.2% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | Other compiled code | `NI_LineBufferToArray` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | Python interpreter | `_PyObject_Malloc` | `python3.13` |
| 1.8% | Python interpreter | `_PyObject_Free` | `python3.13` |
| 1.8% | Other compiled code | `NI_Correlate` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Maths library | `kernel` | `libm.so.6` |
| 1.5% | Other compiled code | `__pyx_pw_7skimage_7feature_9_canny_cy_5__pyx_fuse_1_nonmaximum_suppres` | `_canny_cy.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | Other compiled code | `__pyx_f_9_ni_label_label_line_with_neighbor` | `_ni_label.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |
| 1.2% | NumPy | `ufunc_generic_fastcall` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,867 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 13.7% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 9.4% | Other compiled code | `__pyx_fuse_1__pyx_pw_7skimage_7feature_13_hoghistogram_5hog_histograms` | `_hoghistogram.cpython-313-x86_64-linux-gnu.so` |
| 4.8% | Other compiled code | `NI_Correlate1D` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 4.1% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 3.7% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.6% | Other compiled code | `NI_LineBufferToArray` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | Python interpreter | `_PyObject_Malloc` | `python3.13` |
| 1.9% | Other compiled code | `NI_Correlate` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | Other compiled code | `__pyx_pw_7skimage_7feature_9_canny_cy_5__pyx_fuse_1_nonmaximum_suppres` | `_canny_cy.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Other compiled code | `__pyx_f_9_ni_label_label_line_with_neighbor` | `_ni_label.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Python interpreter | `_PyObject_Free` | `python3.13` |
| 1.6% | Maths library | `kernel` | `libm.so.6` |
| 1.3% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 1.2% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |
| 1.2% | Other compiled code | `NI_ArrayToLineBuffer` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 14.3% | 4 | `skimage/feature/_hog.py:48(hog)` |
| 9.2% | 3,600 | `skimage/feature/_hog.py:7(_hog_normalize_block)` |
| 6.0% | 40 | `<built-in method scipy.ndimage._nd_image.correlate1d>` |
| 5.2% | 1,024 | `numpy/_core/einsumfunc.py:634(einsum_path)` |
| 4.3% | 512 | `skimage/measure/_moments.py:201(moments_central)` |
| 4.1% | 1,024 | `numpy/_core/einsumfunc.py:445(_parse_einsum_input)` |
| 3.2% | 8,008 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 2.8% | 9,136 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 2.5% | 7,712 | `numpy/_core/fromnumeric.py:2342(sum)` |
| 2.3% | 256 | `skimage/measure/_moments.py:417(inertia_tensor)` |

### Large: 4 images of 1,024 × 1,024

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 4 | |
| `np.clip` | float64 | 516 | |
| `x[mask]` | float32 | 4 | |
| `x[mask]` | float64 | 1,926 | |
| `x[mask] = v` | float64 | 512 | |
| `np.nonzero, matrix` | bool | 477 | |
| `np.sum` | uint8 | 473 | |
| `np.sum` | float64 | 497 | |
| `np.mean` | float64 | 477 | |
| `np.histogram` | float64 | 4 | |
| `x += y` | float64 | 12 | |
| `x += y` | float32 | 16 | |
| `x *= y` | float64 | 8 | |
| `x /= y` | float64 | 16 | |
| `x % c` | float64 | 4 | |
| `elementwise ufuncs` | numeric | 199,425 | |
| `np.clip` | | | 4 |
| `x[mask]` | | | 123 |
| `a[idx], np.take` | | | 48 |
| `x[mask] = v` | | | 808 |
| `np.cumsum` | | | 20 |
| `x.astype(float32)` | | | 2,461 |
| `np.sum` | | | 127,520 |
| `np.count_nonzero` | | | 1,096 |
| `np.bincount` | | | 260 |
| `np.unique` | | | 4 |
| `np.round` | | | 12 |
| `elementwise ufuncs` | | | 259,074 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 14.7% | 16.8% |
| NumPy | 36.5% | 26.6% |
| BLAS | 0.2% | 0.1% |
| Maths library | 9.9% | 10.5% |
| hotkernels | 0.0% | 3.3% |
| Memory and system | 5.1% | 5.1% |
| Other compiled code | 33.5% | 37.6% |

The largest functions on plain NumPy (5,721 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 10.7% | Other compiled code | `__pyx_fuse_1__pyx_pw_7skimage_7feature_13_hoghistogram_5hog_histograms` | `_hoghistogram.cpython-313-x86_64-linux-gnu.so` |
| 5.7% | Other compiled code | `NI_LineBufferToArray` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 5.5% | Other compiled code | `NI_Correlate1D` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 5.5% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 5.2% | Other compiled code | `NI_ArrayToLineBuffer` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 4.6% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 4.3% | NumPy | `DOUBLE_remainder` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.3% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | Maths library | `kernel` | `libm.so.6` |
| 2.2% | Other compiled code | `NI_Correlate` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.4% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 1.4% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.3% | Other compiled code | `__pyx_pw_7skimage_7feature_9_canny_cy_5__pyx_fuse_1_nonmaximum_suppres` | `_canny_cy.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | NumPy | `ufunc_generic_fastcall` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,738 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 12.4% | Other compiled code | `__pyx_fuse_1__pyx_pw_7skimage_7feature_13_hoghistogram_5hog_histograms` | `_hoghistogram.cpython-313-x86_64-linux-gnu.so` |
| 6.4% | Other compiled code | `NI_LineBufferToArray` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 6.3% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 6.3% | Other compiled code | `NI_Correlate1D` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 5.6% | Other compiled code | `NI_ArrayToLineBuffer` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 5.1% | Maths library | `__ieee754_atan2_fma` | `libm.so.6` |
| 4.6% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | Maths library | `kernel` | `libm.so.6` |
| 2.4% | Other compiled code | `NI_Correlate` | `_nd_image.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 1.8% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.4% | Other compiled code | `__pyx_pw_7skimage_7feature_9_canny_cy_5__pyx_fuse_1_nonmaximum_suppres` | `_canny_cy.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |
| 1.2% | Other compiled code | `__pyx_f_9_ni_label_label_line_with_neighbor` | `_ni_label.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 23.8% | 4 | `skimage/feature/_hog.py:48(hog)` |
| 15.9% | 63,504 | `skimage/feature/_hog.py:7(_hog_normalize_block)` |
| 13.9% | 40 | `<built-in method scipy.ndimage._nd_image.correlate1d>` |
| 4.9% | 128,467 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 3.9% | 127,954 | `numpy/_core/fromnumeric.py:2342(sum)` |
| 3.7% | 130,089 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 3.1% | 16 | `numpy/lib/_shape_base_impl.py:60(take_along_axis)` |
| 2.9% | 4 | `skimage/feature/_canny.py:103(canny)` |
| 2.5% | 4 | `skimage/exposure/_adapthist.py:94(_clahe)` |
| 2.1% | 12 | `scipy/ndimage/_measurements.py:43(label)` |

## `pandas_sales`

Analysing a table of sales: filters, group-by, pivot, resample, rolling, merge, rank, binning. Source: pandas, called as a library.

### Small: 100,000 sales in 200 stores over 365 days

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | int64 | 2 | |
| `x[mask]` | float64 | 21 | |
| `x[mask]` | uint8 | 4 | |
| `a[idx], np.take` | 64-bit | 34 | |
| `x[mask] = v` | float64 | 6 | |
| `x[idx] = v` | float64 | 17 | |
| `np.nonzero` | bool | 26 | |
| `np.flatnonzero` | bool | 1 | |
| `np.cumsum` | bool | 2 | |
| `np.sum` | uint8 | 6 | |
| `np.bincount` | int64 | 2 | |
| `np.where(c, a, b)` | float64 | 2 | |
| `m.any(axis=0)` | bool | 1 | |
| `np.unique` | int64 | 1 | |
| `np.argsort, stable` | int64 | 1 | |
| `np.quantile` | float64 | 1 | |
| `elementwise ufuncs` | numeric | 190 | |
| `x[mask]` | | | 20 |
| `a[idx], np.take` | | | 28 |
| `x[mask] = v` | | | 2 |
| `x[idx] = v` | | | 2 |
| `np.nonzero` | | | 4 |
| `np.cumsum` | | | 3 |
| `x.astype(float32)` | | | 58 |
| `np.bincount` | | | 6 |
| `np.searchsorted` | | | 2 |
| `m.any(axis=1)` | | | 1 |
| `np.unique` | | | 1 |
| `np.argsort, stable` | | | 5 |
| `sort(axis=1)` | | | 5 |
| `np.lexsort` | | | 1 |
| `np.quantile` | | | 1 |
| `elementwise ufuncs` | | | 215 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 32.5% | 35.3% |
| NumPy | 28.8% | 21.0% |
| BLAS | 0.0% | 0.0% |
| Maths library | 0.0% | 0.0% |
| hotkernels | 0.0% | 2.9% |
| Memory and system | 3.7% | 3.4% |
| Other compiled code | 35.0% | 37.4% |

The largest functions on plain NumPy (5,498 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 15.0% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 14.4% | Other compiled code | `(functions without symbols)` | `hashtable.cpython-313-x86_64-linux-gnu.so` |
| 7.9% | Other compiled code | `(functions without symbols)` | `algos.cpython-313-x86_64-linux-gnu.so` |
| 5.9% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.3% | Other compiled code | `(functions without symbols)` | `groupby.cpython-313-x86_64-linux-gnu.so` |
| 4.5% | NumPy | `int introselect_<npy::floating_point_type<double, (NPY_TYPES)12>, fals` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | NumPy | `int aquicksort_<npy::datetime_type<long, (NPY_TYPES)21>, long, false>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 1.7% | Other compiled code | `(functions without symbols)` | `ccalendar.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Python interpreter | `PyType_IsSubtype` | `python3.13` |
| 1.5% | Other compiled code | `(functions without symbols)` | `missing.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | Other compiled code | `(functions without symbols)` | `lib.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | Python interpreter | `PyObject_GenericGetAttr` | `python3.13` |
| 1.0% | Python interpreter | `_PyObject_Malloc` | `python3.13` |
| 0.9% | NumPy | `int atimsort_<npy::integral_type<long, (NPY_TYPES)7>, long, false>(voi` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,526 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 16.4% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 16.3% | Other compiled code | `(functions without symbols)` | `hashtable.cpython-313-x86_64-linux-gnu.so` |
| 8.0% | Other compiled code | `(functions without symbols)` | `algos.cpython-313-x86_64-linux-gnu.so` |
| 6.2% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.2% | Other compiled code | `(functions without symbols)` | `groupby.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | Python interpreter | `PyType_IsSubtype` | `python3.13` |
| 1.6% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 1.6% | NumPy | `int aquicksort_<npy::datetime_type<long, (NPY_TYPES)21>, long, false>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Other compiled code | `(functions without symbols)` | `ccalendar.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | Other compiled code | `(functions without symbols)` | `missing.cpython-313-x86_64-linux-gnu.so` |
| 1.2% | Other compiled code | `(functions without symbols)` | `lib.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | NumPy | `int introselect_<npy::integral_type<long, (NPY_TYPES)7>, false, long>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | NumPy | `void argsort_n_vec<avx2_vector<long>, avx2_vector<unsigned long>, 64>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | Python interpreter | `_PyObject_Malloc` | `python3.13` |
| 0.9% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 7.9% | 15 | `pandas/core/algorithms.py:727(factorize_array)` |
| 5.5% | 8 | `pandas/core/groupby/ops.py:374(_call_cython_op)` |
| 4.1% | 2 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 4.0% | 2 | `<method 'partition' of 'numpy.ndarray' objects>` |
| 3.0% | 9,968 | `<built-in method builtins.isinstance>` |
| 3.0% | 69 | `pandas/core/array_algos/take.py:130(_take_nd_ndarray)` |
| 2.9% | 20 | `<method 'argsort' of 'numpy.ndarray' objects>` |
| 1.7% | 120 | `pandas/core/construction.py:580(sanitize_array)` |
| 1.7% | 1 | `pandas/core/groupby/generic.py:890(nunique)` |
| 1.7% | 1 | `pandas/core/arrays/datetimes.py:147(f)` |

### Large: 2,000,000 sales in 200 stores over 365 days

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.clip` | int64 | 2 | |
| `x[mask]` | float64 | 21 | |
| `x[mask]` | uint8 | 4 | |
| `a[idx], np.take` | 64-bit | 34 | |
| `x[mask] = v` | float64 | 6 | |
| `x[idx] = v` | float64 | 17 | |
| `np.nonzero` | bool | 26 | |
| `np.flatnonzero` | bool | 1 | |
| `np.cumsum` | bool | 2 | |
| `np.sum` | uint8 | 6 | |
| `np.bincount` | int64 | 2 | |
| `np.where(c, a, b)` | float64 | 2 | |
| `m.any(axis=0)` | bool | 1 | |
| `np.unique` | int64 | 1 | |
| `np.argsort, stable` | int64 | 1 | |
| `np.quantile` | float64 | 1 | |
| `elementwise ufuncs` | numeric | 190 | |
| `x[mask]` | | | 20 |
| `a[idx], np.take` | | | 28 |
| `x[mask] = v` | | | 2 |
| `x[idx] = v` | | | 2 |
| `np.nonzero` | | | 4 |
| `np.cumsum` | | | 3 |
| `x.astype(float32)` | | | 58 |
| `np.bincount` | | | 6 |
| `np.searchsorted` | | | 2 |
| `m.any(axis=1)` | | | 1 |
| `np.unique` | | | 1 |
| `np.argsort, stable` | | | 5 |
| `sort(axis=1)` | | | 5 |
| `np.lexsort` | | | 1 |
| `np.quantile` | | | 1 |
| `elementwise ufuncs` | | | 215 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 5.9% | 6.4% |
| NumPy | 39.3% | 30.3% |
| BLAS | 0.0% | 0.0% |
| Maths library | 0.0% | 0.0% |
| hotkernels | 0.0% | 4.7% |
| Memory and system | 5.4% | 4.8% |
| Other compiled code | 49.4% | 53.8% |

The largest functions on plain NumPy (5,578 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 22.5% | Other compiled code | `(functions without symbols)` | `hashtable.cpython-313-x86_64-linux-gnu.so` |
| 13.1% | Other compiled code | `(functions without symbols)` | `algos.cpython-313-x86_64-linux-gnu.so` |
| 7.3% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 6.9% | Other compiled code | `(functions without symbols)` | `groupby.cpython-313-x86_64-linux-gnu.so` |
| 5.7% | NumPy | `int introselect_<npy::floating_point_type<double, (NPY_TYPES)12>, fals` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.3% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 2.5% | NumPy | `int aquicksort_<npy::datetime_type<long, (NPY_TYPES)21>, long, false>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | Other compiled code | `(functions without symbols)` | `ccalendar.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | NumPy | `simd_binary_scalar2_equal_u64` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 1.7% | Other compiled code | `(functions without symbols)` | `missing.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | Python interpreter | `PyType_IsSubtype` | `python3.13` |
| 1.3% | NumPy | `simd_binary_scalar2_less_s64` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | NumPy | `int atimsort_<npy::integral_type<long, (NPY_TYPES)7>, long, false>(voi` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | NumPy | `int introselect_<npy::integral_type<long, (NPY_TYPES)7>, false, long>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,553 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 24.5% | Other compiled code | `(functions without symbols)` | `hashtable.cpython-313-x86_64-linux-gnu.so` |
| 14.2% | Other compiled code | `(functions without symbols)` | `algos.cpython-313-x86_64-linux-gnu.so` |
| 7.9% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 7.6% | Other compiled code | `(functions without symbols)` | `groupby.cpython-313-x86_64-linux-gnu.so` |
| 3.6% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 2.7% | NumPy | `int aquicksort_<npy::datetime_type<long, (NPY_TYPES)21>, long, false>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `simd_binary_scalar2_equal_u64` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | Other compiled code | `(functions without symbols)` | `ccalendar.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | Other compiled code | `(functions without symbols)` | `missing.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | Python interpreter | `PyType_IsSubtype` | `python3.13` |
| 1.9% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 1.5% | NumPy | `simd_binary_scalar2_less_s64` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.4% | hotkernels | `take_any_rows` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.0% | NumPy | `int introselect_<npy::integral_type<long, (NPY_TYPES)7>, false, long>(` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 15.7% | 15 | `pandas/core/algorithms.py:727(factorize_array)` |
| 10.8% | 8 | `pandas/core/groupby/ops.py:374(_call_cython_op)` |
| 7.0% | 2 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 6.8% | 69 | `pandas/core/array_algos/take.py:130(_take_nd_ndarray)` |
| 6.4% | 2 | `<method 'partition' of 'numpy.ndarray' objects>` |
| 6.0% | 20 | `<method 'argsort' of 'numpy.ndarray' objects>` |
| 4.1% | 1 | `pandas/core/groupby/generic.py:890(nunique)` |
| 2.8% | 1 | `pandas/core/arrays/datetimes.py:147(f)` |
| 2.8% | 1 | `pandas/core/algorithms.py:1123(value_counts_arraylike)` |
| 2.7% | 44 | `<method 'copy' of 'numpy.ndarray' objects>` |

## `astropy_timeseries`

Survey statistics: sigma clipping, biweight, Lomb–Scargle periodograms, Bayesian blocks. Source: Astropy (astropy.stats, astropy.timeseries), called as a library.

### Small: 10 light curves of 1,000 points, 4 images of 256 × 256

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 1,010 | |
| `x[mask]` | float64 | 230 | |
| `a[idx], np.take` | 64-bit | 546 | |
| `x[mask] = v` | float64 | 12 | |
| `x[idx] = v` | float64 | 2 | |
| `np.cumsum` | bool | 2 | |
| `np.sum` | float64 | 10 | |
| `np.argsort, stable` | float64 | 2 | |
| `np.round` | float64 | 10 | |
| `np.median` | float64 | 44 | |
| `x % c` | float64 | 90 | |
| `elementwise ufuncs` | numeric | 10,040 | |
| `  axis=None` | float64 | 4 | |
| `  axis=None` | float64 | 50 | |
| `bn.nanmedian` | float64 | 50 | |
| `x[mask] = v` | | | 30 |
| `np.cumsum` | | | 2,000 |
| `x.astype(float32)` | | | 128 |
| `np.sum` | | | 50 |
| `np.bincount` | | | 840 |
| `np.where(c, a, b)` | | | 60 |
| `np.unique` | | | 2 |
| `elementwise ufuncs` | | | 5,494 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 21.3% | 24.1% |
| NumPy | 65.3% | 65.4% |
| BLAS | 0.6% | 0.6% |
| Maths library | 3.6% | 3.6% |
| hotkernels | 0.0% | 3.6% |
| Memory and system | 2.7% | 2.7% |
| Other compiled code | 6.6% | 0.0% |

The largest functions on plain NumPy (4,303 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 9.3% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 9.2% | NumPy | `void pocketfft::detail::cfftp<double>::pass_all<false, pocketfft::deta` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 9.0% | NumPy | `void pocketfft::detail::general_nd<pocketfft::detail::pocketfft_c<doub` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 8.8% | NumPy | `_contig_to_strided_size16` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 6.0% | NumPy | `int introselect_<npy::floating_point_type<double, (NPY_TYPES)12>, fals` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.6% | Other compiled code | `nanmedian_all_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 4.0% | NumPy | `CDOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | NumPy | `CDOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | NumPy | `_aligned_contig_cast_double_to_cdouble` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.2% | NumPy | `CDOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | NumPy | `CDOUBLE_conjugate_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |

The largest after `install()` (4,113 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 10.8% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 10.1% | NumPy | `void pocketfft::detail::general_nd<pocketfft::detail::pocketfft_c<doub` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 10.1% | NumPy | `void pocketfft::detail::cfftp<double>::pass_all<false, pocketfft::deta` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 9.2% | NumPy | `_contig_to_strided_size16` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.0% | NumPy | `CDOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.6% | NumPy | `_aligned_contig_cast_double_to_cdouble` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.5% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.5% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.4% | NumPy | `CDOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | NumPy | `CDOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `CDOUBLE_conjugate_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.2% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | Python interpreter | `_PyObject_Free` | `python3.13` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 14.9% | 30 | `astropy/timeseries/periodograms/lombscargle/implementations/utils.py:327(nufft1_lra)` |
| 13.8% | 30 | `numpy/fft/_pocketfft.py:58(_raw_fft)` |
| 5.7% | 5,006 | `python3.13/inspect.py:2401(_signature_from_function)` |
| 5.5% | 10,012 | `python3.13/inspect.py:2505(_signature_from_callable)` |
| 5.3% | 60 | `astropy/timeseries/periodograms/lombscargle/implementations/utils.py:217(chebyshev_polynomials)` |
| 4.1% | 44 | `<method 'partition' of 'numpy.ndarray' objects>` |
| 4.0% | 10,012 | `python3.13/inspect.py:3061(__init__)` |
| 3.8% | 15,018 | `python3.13/inspect.py:2773(__init__)` |
| 3.8% | 50 | `<built-in method bottleneck.reduce.nanmedian>` |
| 3.5% | 312 | `<method 'reduce' of 'numpy.ufunc' objects>` |

### Large: 10 light curves of 5,000 points, 4 images of 1,024 × 1,024

#### Calls in one run

| NumPy call | Elements | Kernel calls | Left to NumPy |
|---|---|---|---|
| `np.argmax` | float64 | 4,010 | |
| `x[mask]` | float64 | 235 | |
| `a[idx], np.take` | 64-bit | 546 | |
| `x[mask] = v` | float64 | 12 | |
| `x[idx] = v` | float64 | 2 | |
| `np.cumsum` | bool | 2 | |
| `np.sum` | float64 | 10 | |
| `np.argsort, stable` | float64 | 2 | |
| `np.round` | float64 | 10 | |
| `np.median` | float64 | 44 | |
| `x *= y` | float64 | 8 | |
| `x % c` | float64 | 90 | |
| `elementwise ufuncs` | numeric | 24,205 | |
| `  axis=None` | float64 | 4 | |
| `  axis=None` | float64 | 55 | |
| `bn.nanmedian` | float64 | 55 | |
| `x[mask] = v` | | | 30 |
| `np.cumsum` | | | 8,000 |
| `x.astype(float32)` | | | 128 |
| `np.sum` | | | 50 |
| `np.bincount` | | | 840 |
| `np.where(c, a, b)` | | | 60 |
| `np.unique` | | | 2 |
| `elementwise ufuncs` | | | 12,344 |

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 9.4% | 12.3% |
| NumPy | 69.4% | 71.0% |
| BLAS | 0.5% | 0.5% |
| Maths library | 4.7% | 5.5% |
| hotkernels | 0.0% | 8.9% |
| Memory and system | 2.5% | 1.9% |
| Other compiled code | 13.5% | 0.0% |

The largest functions on plain NumPy (5,210 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 13.7% | NumPy | `int introselect_<npy::floating_point_type<double, (NPY_TYPES)12>, fals` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 12.0% | Other compiled code | `nanmedian_all_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 9.8% | NumPy | `void pocketfft::detail::general_nd<pocketfft::detail::pocketfft_c<doub` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 8.3% | NumPy | `void pocketfft::detail::cfftp<double>::pass_all<false, pocketfft::deta` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.4% | NumPy | `_contig_to_strided_size16` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.2% | NumPy | `CDOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.0% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.0% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.0% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 3.1% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | NumPy | `CDOUBLE_conjugate_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | NumPy | `_aligned_contig_cast_double_to_cdouble` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | Other compiled code | `nanstd_all_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | Maths library | `exp_inline` | `libm.so.6` |
| 1.4% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |

The largest after `install()` (4,933 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 12.2% | NumPy | `void pocketfft::detail::general_nd<pocketfft::detail::pocketfft_c<doub` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 11.5% | NumPy | `void pocketfft::detail::cfftp<double>::pass_all<false, pocketfft::deta` | `_pocketfft_umath.cpython-313-x86_64-linux-gnu.so` |
| 7.2% | NumPy | `_contig_to_strided_size16` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.7% | NumPy | `CDOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.6% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.4% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 4.7% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.4% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | NumPy | `CDOUBLE_conjugate_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.5% | NumPy | `_aligned_contig_cast_double_to_cdouble` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `CDOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | Maths library | `exp_inline` | `libm.so.6` |
| 2.0% | hotkernels | `median_count.isra.0` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | hotkernels | `median_gather.isra.0` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | hotkernels | `nanstd_all_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 15.5% | 30 | `numpy/fft/_pocketfft.py:58(_raw_fft)` |
| 14.9% | 30 | `astropy/timeseries/periodograms/lombscargle/implementations/utils.py:327(nufft1_lra)` |
| 9.4% | 44 | `<method 'partition' of 'numpy.ndarray' objects>` |
| 8.5% | 55 | `<built-in method bottleneck.reduce.nanmedian>` |
| 7.4% | 60 | `astropy/timeseries/periodograms/lombscargle/implementations/utils.py:217(chebyshev_polynomials)` |
| 3.8% | 4 | `astropy/stats/biweight.py:339(biweight_midvariance)` |
| 3.2% | 20,006 | `python3.13/inspect.py:2401(_signature_from_function)` |
| 3.0% | 30 | `astropy/timeseries/periodograms/lombscargle/implementations/utils.py:379(trig_sum)` |
| 3.0% | 40,012 | `python3.13/inspect.py:2505(_signature_from_callable)` |
| 2.6% | 128 | `<method 'astype' of 'numpy.ndarray' objects>` |
