# Applications with and without hotkernels: Intel(R) Core(TM) i5-14600KF

Written by `uv run --group apps delivery apps --profile --record`. Do not edit. What the figures mean is in [docs/applications-findings.md](../../docs/applications-findings.md).

- **Machine:** Intel(R) Core(TM) i5-14600KF, Linux-7.0.0-48-generic-x86_64-with-glibc2.43
- **Software:** Python 3.13.15, NumPy 2.5.5, trimesh 5.2.1, scikit-learn 1.9.1, empyrical-reloaded 0.7.3, pandas 3.1.1, scipy 1.18.1, scikit-image 0.26.0, astropy 8.0.3, hotkernels at e683297
- **Load average when the run started:** 0.73
- **GitHub Actions runs unfinished when it started:** 0
- **Method:** 7 alternating rounds of each side, the best of each. A round is one run, or as many runs as last 100 ms where one is shorter; the times are of one run. Results compared bit for bit on every round.
- **Profile:** sampled with `perf record -e cpu-clock:u -F 1000 -g --user-callchains`, user space only: the kernel's time is not in the shares.

## Times

| Application | Size | Data | NumPy | `install()` | Faster by | Results | `install(inexact=True)` | Faster by | Kernel calls | Left to NumPy |
|---|---|---|---|---|---|---|---|---|---|---|
| `mlp_train` | small | 12,000 examples of 196 float64 inputs, 64 hidden units, batches of 128, 2 epochs | 40.1 ms | 32.3 ms | 1.24x | identical | 32.4 ms | 1.24x | 4,706 | 1,328 |
| `mlp_train` | large | 12,000 examples of 784 float64 inputs, 256 hidden units, batches of 128, 2 epochs | 215.6 ms | 184.1 ms | 1.17x | identical | 183.6 ms | 1.17x | 3,578 | 2,833 |
| `min_char_rnn` | small | 300 iterations, 100 hidden units, sequences of 25 characters, a vocabulary of 58 | 198.4 ms | 170.9 ms | 1.16x | identical | 171.7 ms | 1.16x | 144,903 | 19,201 |
| `min_char_rnn` | large | 300 iterations, 100 hidden units, sequences of 25 characters, a vocabulary of 1,000 | 1324.5 ms | 1298.1 ms | 1.02x | identical | 1293.6 ms | 1.02x | 125,701 | 38,403 |
| `trimesh_mesh` | small | 5,120 faces, 12,500 surface samples | 9.0 ms | 7.1 ms | 1.27x | identical | 7.1 ms | 1.27x | 183 | 204 |
| `trimesh_mesh` | large | 81,920 faces, 200,000 surface samples | 143.9 ms | 109.6 ms | 1.31x | identical | 112.3 ms | 1.28x | 115 | 286 |
| `sklearn_metrics` | small | 50,000 binary predictions, 15,000 predictions over 10 classes | 51.4 ms | 16.2 ms | 3.17x | identical | 16.1 ms | 3.18x | 457 | 319 |
| `sklearn_metrics` | large | 1,000,000 binary predictions, 300,000 predictions over 10 classes | 1043.0 ms | 288.8 ms | 3.61x | identical | 288.7 ms | 3.61x | 438 | 346 |
| `empyrical_stats` | small | 60 series of 5,040 daily returns | 722.5 ms | 316.0 ms | 2.29x | identical | 315.5 ms | 2.29x | 5,880 | 4,260 |
| `empyrical_stats` | large | 6 series of 50,400 daily returns | 1000.5 ms | 511.7 ms | 1.96x | identical | 510.5 ms | 1.96x | 336 | 678 |

The median of the 7 rounds, to show the noise, and the runs in each round:

| Application | Size | Runs per round | NumPy, best | NumPy, median | `install()`, best | `install()`, median |
|---|---|---|---|---|---|---|
| `mlp_train` | small | 3 | 40.1 ms | 40.4 ms | 32.3 ms | 32.5 ms |
| `mlp_train` | large | 1 | 215.6 ms | 216.7 ms | 184.1 ms | 184.6 ms |
| `min_char_rnn` | small | 1 | 198.4 ms | 200.8 ms | 170.9 ms | 175.9 ms |
| `min_char_rnn` | large | 1 | 1324.5 ms | 1341.9 ms | 1298.1 ms | 1317.1 ms |
| `trimesh_mesh` | small | 11 | 9.0 ms | 9.1 ms | 7.1 ms | 7.2 ms |
| `trimesh_mesh` | large | 1 | 143.9 ms | 144.8 ms | 109.6 ms | 112.8 ms |
| `sklearn_metrics` | small | 1 | 51.4 ms | 51.4 ms | 16.2 ms | 16.3 ms |
| `sklearn_metrics` | large | 1 | 1043.0 ms | 1044.6 ms | 288.8 ms | 289.2 ms |
| `empyrical_stats` | small | 1 | 722.5 ms | 727.7 ms | 316.0 ms | 316.8 ms |
| `empyrical_stats` | large | 1 | 1000.5 ms | 1006.5 ms | 511.7 ms | 512.8 ms |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 4.2% | 4.8% |
| NumPy | 34.3% | 21.5% |
| BLAS | 52.2% | 62.2% |
| Maths library | 2.3% | 2.1% |
| hotkernels | 0.0% | 5.9% |
| Memory and system | 7.0% | 3.4% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (6,001 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 45.2% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 10.8% | NumPy | `array_assign_boolean_subscript` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.6% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 4.0% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.2% | BLAS | `dgemm_oncopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 2.0% | NumPy | `DOUBLE_maximum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | BLAS | `dgemm_otcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 1.8% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | BLAS | `dgemm_itcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 1.5% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.2% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.1% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 0.9% | Maths library | `__ieee754_exp_fma` | `libm.so.6` |

The largest after `install()` (5,989 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 53.9% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 4.8% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.6% | hotkernels | `take_any_rows` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 3.6% | BLAS | `dgemm_oncopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 2.4% | BLAS | `dgemm_otcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 2.1% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | BLAS | `dgemm_itcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 2.0% | NumPy | `DOUBLE_maximum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 1.2% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.2% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.1% | Maths library | `__ieee754_exp_fma` | `libm.so.6` |
| 1.1% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | NumPy | `DOUBLE_square` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 48.9% | 188 | `apps/mlp_train.py:70(loss_and_gradients)` |
| 24.2% | 190 | `apps/mlp_train.py:56(forward)` |
| 13.5% | 1 | `apps/mlp_train.py:107(run)` |
| 7.7% | 1,318 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 0.9% | 190 | `numpy/_core/_methods.py:115(_mean)` |
| 0.8% | 376 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 0.6% | 376 | `numpy/_core/fromnumeric.py:2342(sum)` |
| 0.5% | 190 | `numpy/_core/_methods.py:73(_count_reduce_items)` |
| 0.5% | 376 | `<built-in method numpy.arange>` |
| 0.5% | 564 | `<method 'sum' of 'numpy.ndarray' objects>` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 0.7% | 0.8% |
| NumPy | 21.3% | 12.3% |
| BLAS | 73.3% | 76.8% |
| Maths library | 0.1% | 0.3% |
| hotkernels | 0.0% | 7.4% |
| Memory and system | 4.6% | 2.5% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (5,953 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 68.0% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 4.8% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.0% | NumPy | `array_assign_boolean_subscript` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `DOUBLE_square` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.5% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 2.5% | BLAS | `dgemm_itcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 2.3% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | BLAS | `dgemm_oncopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 1.5% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.4% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.2% | BLAS | `dgemm_otcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 0.7% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.3% | NumPy | `DOUBLE_maximum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.2% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |

The largest after `install()` (5,949 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 71.7% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 5.2% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.7% | hotkernels | `subtract_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 2.5% | BLAS | `dgemm_itcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 2.3% | hotkernels | `take_any_rows` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 2.2% | NumPy | `DOUBLE_square` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | hotkernels | `add_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 1.5% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.4% | BLAS | `dgemm_oncopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 1.0% | BLAS | `dgemm_otcopy_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 1.0% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.4% | NumPy | `DOUBLE_maximum_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.3% | NumPy | `random_standard_normal` | `_generator.cpython-313-x86_64-linux-gnu.so` |
| 0.3% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 48.2% | 188 | `apps/mlp_train.py:70(loss_and_gradients)` |
| 25.9% | 190 | `apps/mlp_train.py:56(forward)` |
| 19.5% | 1 | `apps/mlp_train.py:107(run)` |
| 4.9% | 1,318 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 0.2% | 190 | `numpy/_core/_methods.py:115(_mean)` |
| 0.2% | 376 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 0.2% | 376 | `numpy/_core/fromnumeric.py:2342(sum)` |
| 0.2% | 190 | `numpy/_core/_methods.py:73(_count_reduce_items)` |
| 0.1% | 376 | `<built-in method numpy.arange>` |
| 0.1% | 564 | `<method 'sum' of 'numpy.ndarray' objects>` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 19.8% | 17.6% |
| NumPy | 43.5% | 36.7% |
| BLAS | 22.1% | 27.2% |
| Maths library | 1.5% | 1.8% |
| hotkernels | 0.0% | 2.6% |
| Memory and system | 13.1% | 14.2% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (5,999 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 12.5% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 10.9% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 9.1% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 8.5% | BLAS | `dgemv_kernel_4x4` | `libscipy_openblas64_-4b78795a.so` |
| 5.5% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 2.6% | NumPy | `ufunc_generic_fastcall` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | NumPy | `DOUBLE_sqrt` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.4% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |
| 1.4% | NumPy | `PyArray_NewFromDescr_int` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.2% | Python interpreter | `_PyObject_Free` | `python3.13` |
| 1.1% | Python interpreter | `_PyObject_Malloc` | `python3.13` |
| 1.0% | NumPy | `PyArray_DiscoverDTypeAndShape_Recursive` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (6,001 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 15.3% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 12.3% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 11.0% | BLAS | `dgemv_kernel_4x4` | `libscipy_openblas64_-4b78795a.so` |
| 10.9% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 5.6% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 2.6% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | NumPy | `DOUBLE_sqrt` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | hotkernels | `call_lane` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.5% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | NumPy | `PyArray_NewFromDescr_int` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.2% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |
| 1.1% | Python interpreter | `_PyObject_Free` | `python3.13` |
| 1.0% | NumPy | `PyArray_DiscoverDTypeAndShape_Recursive` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | Python interpreter | `_PyObject_Malloc` | `python3.13` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 76.7% | 300 | `min_char_rnn/min-char-rnn.py:27(lossFun)` |
| 7.1% | 1 | `min_char_rnn/min-char-rnn.py:1(<module>)` |
| 3.3% | 3 | `min_char_rnn/min-char-rnn.py:63(sample)` |
| 2.0% | 8,100 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 1.6% | 8,100 | `numpy/_core/fromnumeric.py:2342(sum)` |
| 1.3% | 61,800 | `numpy/_core/multiarray.py:751(dot)` |
| 1.2% | 8,100 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 1.1% | 1,805 | `numpy/_core/numeric.py:97(zeros_like)` |
| 1.1% | 1,500 | `numpy/_core/_methods.py:96(_clip)` |
| 0.9% | 7,800 | `<built-in method numpy.array>` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 4.6% | 3.8% |
| NumPy | 37.9% | 35.1% |
| BLAS | 30.5% | 32.0% |
| Maths library | 2.4% | 2.2% |
| hotkernels | 0.0% | 1.1% |
| Memory and system | 24.5% | 25.8% |
| Other compiled code | 0.0% | 0.0% |

The largest functions on plain NumPy (5,520 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 24.0% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 23.3% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 16.2% | BLAS | `dgemv_kernel_4x4` | `libscipy_openblas64_-4b78795a.so` |
| 13.2% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 2.7% | NumPy | `DOUBLE_sqrt` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 1.1% | Maths library | `__ieee754_exp_fma` | `libm.so.6` |
| 1.1% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | Maths library | `exp@GLIBC_2.2.5` | `libm.so.6` |
| 0.7% | NumPy | `DOUBLE_clip` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.5% | NumPy | `ufunc_generic_fastcall` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.5% | NumPy | `PyArray_DiscoverDTypeAndShape_Recursive` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.3% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,406 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 24.5% | Memory and system | `__memset_avx2_unaligned_erms` | `libc.so.6` |
| 23.0% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 17.5% | BLAS | `dgemv_kernel_4x4` | `libscipy_openblas64_-4b78795a.so` |
| 13.3% | BLAS | `dgemm_kernel_HASWELL` | `libscipy_openblas64_-4b78795a.so` |
| 3.0% | NumPy | `DOUBLE_sqrt` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.0% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 1.0% | Maths library | `__ieee754_exp_fma` | `libm.so.6` |
| 0.9% | NumPy | `_aligned_strided_to_contig_size8_srcstride0` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | Maths library | `exp@GLIBC_2.2.5` | `libm.so.6` |
| 0.5% | hotkernels | `hk_clip_in_place` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 0.4% | NumPy | `PyArray_DiscoverDTypeAndShape_Recursive` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.4% | hotkernels | `call_lane` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 0.4% | NumPy | `DOUBLE_tanh_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 83.0% | 300 | `min_char_rnn/min-char-rnn.py:27(lossFun)` |
| 10.3% | 1 | `min_char_rnn/min-char-rnn.py:1(<module>)` |
| 2.6% | 3 | `min_char_rnn/min-char-rnn.py:63(sample)` |
| 0.9% | 1,500 | `numpy/_core/_methods.py:96(_clip)` |
| 0.8% | 1,805 | `numpy/_core/numeric.py:97(zeros_like)` |
| 0.4% | 7,800 | `<built-in method numpy.array>` |
| 0.4% | 8,100 | `numpy/_core/fromnumeric.py:66(_wrapreduction)` |
| 0.3% | 8,100 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 0.3% | 8,100 | `numpy/_core/fromnumeric.py:2342(sum)` |
| 0.2% | 61,800 | `numpy/_core/multiarray.py:751(dot)` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 15.2% | 18.0% |
| NumPy | 66.9% | 58.6% |
| BLAS | 0.3% | 0.4% |
| Maths library | 6.9% | 5.9% |
| hotkernels | 0.0% | 5.5% |
| Memory and system | 9.8% | 10.6% |
| Other compiled code | 0.9% | 1.1% |

The largest functions on plain NumPy (5,956 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 7.5% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 6.8% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.3% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.9% | Python interpreter | `PyBlake2_blake2b_compress` | `python3.13` |
| 3.8% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 3.4% | NumPy | `void argsort_n_vec<avx2_vector<unsigned long>, avx2_vector<unsigned lo` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.1% | Maths library | `__log2_fma` | `libm.so.6` |
| 3.1% | NumPy | `int atimsort_<npy::integral_type<unsigned long, (NPY_TYPES)8>, unsigne` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `npyiter_buffered_iternext` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.5% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.2% | NumPy | `void sort_n_vec<avx2_vector<long>, Comparator<avx2_vector<long>, false` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,941 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 7.6% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 5.7% | Python interpreter | `PyBlake2_blake2b_compress` | `python3.13` |
| 5.2% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.0% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 4.5% | NumPy | `void argsort_n_vec<avx2_vector<unsigned long>, avx2_vector<unsigned lo` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.1% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.5% | NumPy | `npyiter_buffered_iternext` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | hotkernels | `argsort_u64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `prepare_index_noarray` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `unsigned long argpartition_unrolled<avx2_vector<unsigned long>, avx2_v` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | Maths library | `exp_inline` | `libm.so.6` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 12.4% | 9 | `<method 'argsort' of 'numpy.ndarray' objects>` |
| 9.7% | 71 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 7.3% | 10 | `<method 'sort' of 'numpy.ndarray' objects>` |
| 6.9% | 1 | `trimesh/triangles.py:217(mass_properties)` |
| 6.5% | 1 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 6.2% | 1 | `trimesh/sample.py:20(sample_surface)` |
| 4.4% | 52 | `trimesh/caching.py:44(hash_fallback)` |
| 2.5% | 6 | `numpy/lib/_arraysetops_impl.py:350(_unique1d)` |
| 2.4% | 9 | `trimesh/util.py:127(unitize)` |
| 2.2% | 1 | `trimesh/remesh.py:17(subdivide)` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 5.9% | 7.9% |
| NumPy | 74.3% | 63.9% |
| BLAS | 0.4% | 0.2% |
| Maths library | 7.1% | 7.1% |
| hotkernels | 0.0% | 7.0% |
| Memory and system | 11.8% | 13.1% |
| Other compiled code | 0.5% | 0.7% |

The largest functions on plain NumPy (5,838 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 10.4% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 9.5% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 5.0% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.5% | Python interpreter | `PyBlake2_blake2b_compress` | `python3.13` |
| 3.9% | NumPy | `void argsort_n_vec<avx2_vector<unsigned long>, avx2_vector<unsigned lo` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.2% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.2% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.1% | NumPy | `int atimsort_<npy::integral_type<unsigned long, (NPY_TYPES)8>, unsigne` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | Maths library | `__log2_fma` | `libm.so.6` |
| 2.6% | NumPy | `npyiter_buffered_iternext` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.5% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.2% | NumPy | `unsigned long argpartition_unrolled<avx2_vector<unsigned long>, avx2_v` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `prepare_index_noarray` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Maths library | `__ieee754_acos_fma` | `libm.so.6` |

The largest after `install()` (5,727 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 10.4% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 6.0% | Python interpreter | `PyBlake2_blake2b_compress` | `python3.13` |
| 5.2% | NumPy | `mapiter_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.6% | NumPy | `void argsort_n_vec<avx2_vector<unsigned long>, avx2_vector<unsigned lo` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.4% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.3% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.2% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.1% | NumPy | `unsigned long argpartition_unrolled<avx2_vector<unsigned long>, avx2_v` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.0% | NumPy | `_contig_to_contig` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | NumPy | `npyiter_buffered_iternext` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.6% | hotkernels | `argsort_u64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `PyArray_TransferNDimToStrided` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `prepare_index_noarray` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.2% | Maths library | `__ieee754_acos_fma` | `libm.so.6` |
| 1.9% | NumPy | `_aligned_strided_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 14.9% | 9 | `<method 'argsort' of 'numpy.ndarray' objects>` |
| 10.8% | 71 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 9.9% | 1 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 8.8% | 1 | `trimesh/sample.py:20(sample_surface)` |
| 8.1% | 1 | `trimesh/triangles.py:217(mass_properties)` |
| 8.0% | 10 | `<method 'sort' of 'numpy.ndarray' objects>` |
| 4.6% | 52 | `trimesh/caching.py:44(hash_fallback)` |
| 2.4% | 1 | `trimesh/triangles.py:106(angles)` |
| 2.2% | 1 | `trimesh/remesh.py:17(subdivide)` |
| 2.1% | 6 | `numpy/lib/_arraysetops_impl.py:350(_unique1d)` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 15.5% | 43.5% |
| NumPy | 81.4% | 27.3% |
| BLAS | 0.0% | 0.0% |
| Maths library | 0.8% | 3.1% |
| hotkernels | 0.0% | 21.7% |
| Memory and system | 2.1% | 3.5% |
| Other compiled code | 0.2% | 0.9% |

The largest functions on plain NumPy (5,779 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 23.2% | NumPy | `_object* unique_numeric<long, &(unsigned long hash_integer<long>(long ` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 19.3% | NumPy | `npy_fnv1a` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 14.7% | NumPy | `int amerge_at_<npy::floating_point_type<double, (NPY_TYPES)12>, double` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 8.3% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 7.3% | NumPy | `int atimsort_<npy::floating_point_type<double, (NPY_TYPES)12>, double,` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 1.3% | NumPy | `mapiter_trivial_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | NumPy | `void binsearch<npy::integral_type<long, (NPY_TYPES)7>, (side_t)0>(char` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.0% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.8% | NumPy | `arr_bincount` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.7% | Maths library | `__ieee754_log_fma` | `libm.so.6` |
| 0.7% | NumPy | `PyArray_Where` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,392 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 21.9% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 11.6% | hotkernels | `argsort_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 2.8% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | Maths library | `__ieee754_log_fma` | `libm.so.6` |
| 1.9% | hotkernels | `take_any_rows` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | Python interpreter | `_PyObject_Malloc` | `python3.13` |
| 1.9% | hotkernels | `unique_range` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | NumPy | `PyArray_Where` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | Python interpreter | `PyDict_GetItemRef` | `python3.13` |
| 1.3% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.2% | Python interpreter | `_PyObject_Free` | `python3.13` |
| 1.2% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 1.1% | NumPy | `LONG_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 33.9% | 67 | `<built-in method numpy._core._multiarray_umath._unique_hash>` |
| 17.6% | 5 | `<method 'argsort' of 'numpy.ndarray' objects>` |
| 3.5% | 183 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 1.9% | 20 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 1.5% | 2 | `sklearn/utils/_array_api.py:885(_xlogy)` |
| 1.3% | 177 | `sklearn/utils/validation.py:733(check_array)` |
| 1.1% | 2,124 | `python3.13/inspect.py:1819(_shadowed_dict)` |
| 1.1% | 6,102 | `<built-in method builtins.isinstance>` |
| 0.9% | 7 | `<method 'cumsum' of 'numpy.ndarray' objects>` |
| 0.9% | 708 | `python3.13/inspect.py:1832(getattr_static)` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 1.3% | 4.4% |
| NumPy | 94.0% | 44.7% |
| BLAS | 0.0% | 0.0% |
| Maths library | 0.9% | 3.1% |
| hotkernels | 0.0% | 42.2% |
| Memory and system | 3.4% | 3.8% |
| Other compiled code | 0.5% | 1.8% |

The largest functions on plain NumPy (5,861 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 23.4% | NumPy | `_object* unique_numeric<long, &(unsigned long hash_integer<long>(long ` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 21.7% | NumPy | `int amerge_at_<npy::floating_point_type<double, (NPY_TYPES)12>, double` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 18.7% | NumPy | `npy_fnv1a` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 7.6% | NumPy | `int atimsort_<npy::floating_point_type<double, (NPY_TYPES)12>, double,` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.2% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 3.0% | NumPy | `mapiter_trivial_get` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.7% | NumPy | `reduce_loop` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.6% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.4% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.4% | NumPy | `void binsearch<npy::floating_point_type<double, (NPY_TYPES)12>, (side_` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.3% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | NumPy | `void binsearch<npy::integral_type<long, (NPY_TYPES)7>, (side_t)0>(char` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | NumPy | `_aligned_strided_to_contig_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.7% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 0.7% | NumPy | `arr_bincount` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |

The largest after `install()` (5,404 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 15.1% | hotkernels | `argsort_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 9.2% | hotkernels | `take_any_rows` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 5.7% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.2% | hotkernels | `unique_range` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 3.6% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 3.1% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 2.4% | Maths library | `__ieee754_log_fma` | `libm.so.6` |
| 2.4% | NumPy | `_aligned_contig_to_strided_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 2.4% | NumPy | `_aligned_contig_cast_long_to_double` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `_aligned_strided_to_contig_size8` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `PyArray_Where` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | NumPy | `DOUBLE_pairwise_sum` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | NumPy | `LONG_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | hotkernels | `unique_i64` | `_binding.cpython-313-x86_64-linux-gnu.so` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 41.6% | 67 | `<built-in method numpy._core._multiarray_umath._unique_hash>` |
| 29.0% | 5 | `<method 'argsort' of 'numpy.ndarray' objects>` |
| 4.6% | 183 | `<method 'reduce' of 'numpy.ufunc' objects>` |
| 2.4% | 20 | `<method 'searchsorted' of 'numpy.ndarray' objects>` |
| 2.4% | 2 | `sklearn/utils/_array_api.py:885(_xlogy)` |
| 2.1% | 4 | `sklearn/metrics/_ranking.py:878(_sort_inputs_and_compute_classification_thresholds)` |
| 1.8% | 4 | `sklearn/metrics/_ranking.py:924(confusion_matrix_at_thresholds)` |
| 1.8% | 67 | `<method 'flatten' of 'numpy.ndarray' objects>` |
| 1.0% | 7 | `<method 'cumsum' of 'numpy.ndarray' objects>` |
| 1.0% | 49 | `<method 'astype' of 'numpy.ndarray' objects>` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 9.1% | 18.5% |
| NumPy | 51.4% | 33.4% |
| BLAS | 0.0% | 0.0% |
| Maths library | 7.7% | 0.2% |
| hotkernels | 0.0% | 43.1% |
| Memory and system | 1.0% | 4.2% |
| Other compiled code | 30.7% | 0.5% |

The largest functions on plain NumPy (5,172 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 20.5% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 15.0% | Other compiled code | `nanmin_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 10.2% | NumPy | `DOUBLE_fmax_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 7.4% | Maths library | `__fmax` | `libm.so.6` |
| 7.3% | Other compiled code | `nanstd_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 5.6% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.1% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.9% | Other compiled code | `nanmax_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 3.9% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 3.3% | Other compiled code | `nanmean_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | NumPy | `fmax@plt` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.1% | NumPy | `DOUBLE_isnan` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | NumPy | `int introselect_<npy::floating_point_type<double, (NPY_TYPES)12>, fals` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.5% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |

The largest after `install()` (4,452 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 11.7% | hotkernels | `fmax_row` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 11.5% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 10.2% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 9.5% | hotkernels | `nanstd_cols_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 8.6% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |
| 5.8% | hotkernels | `multiply_row` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 4.7% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 4.5% | hotkernels | `nanmin_cols_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 4.4% | hotkernels | `multiply_scalar_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 3.2% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 2.5% | hotkernels | `fmax_accumulate_left_to_numpy` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 2.3% | hotkernels | `nanmean_cols_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 1.8% | NumPy | `DOUBLE_isnan` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.8% | hotkernels | `median_count.isra.0` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 0.7% | Python interpreter | `_PyObject_Malloc` | `python3.13` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 21.4% | 180 | `<method 'accumulate' of 'numpy.ufunc' objects>` |
| 16.4% | 240 | `<method 'cumprod' of 'numpy.ndarray' objects>` |
| 11.7% | 300 | `<built-in method bottleneck.reduce.nanmin>` |
| 10.6% | 180 | `empyrical/stats.py:263(drawdown_series)` |
| 6.8% | 180 | `<built-in method bottleneck.reduce.nanstd>` |
| 4.5% | 120 | `<built-in method bottleneck.reduce.nanmax>` |
| 4.5% | 240 | `empyrical/stats.py:123(cum_returns)` |
| 3.1% | 540 | `<built-in method bottleneck.reduce.nanmean>` |
| 0.9% | 64,800 | `<built-in method builtins.isinstance>` |
| 0.8% | 120 | `<built-in method builtins.sum>` |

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

#### Where the time goes

Share of the samples of working threads, by the class of the function at the top of the stack.

| Class | Plain NumPy | After `install()` |
|---|---|---|
| Python interpreter | 1.3% | 3.2% |
| NumPy | 64.6% | 39.9% |
| BLAS | 0.0% | 0.0% |
| Maths library | 5.9% | 0.1% |
| hotkernels | 0.0% | 53.5% |
| Memory and system | 0.4% | 3.1% |
| Other compiled code | 27.8% | 0.2% |

The largest functions on plain NumPy (5,267 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 22.8% | NumPy | `DOUBLE_multiply_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 22.5% | NumPy | `DOUBLE_fmax_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 16.3% | Other compiled code | `nanmin_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 6.7% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.8% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 5.7% | Maths library | `__fmax` | `libm.so.6` |
| 5.4% | Other compiled code | `nanstd_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 3.6% | Other compiled code | `nanmax_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 2.4% | Other compiled code | `nanmean_one_float64` | `reduce.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 1.9% | NumPy | `fmax@plt` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | NumPy | `DOUBLE_isnan` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.6% | NumPy | `int introselect_<npy::floating_point_type<double, (NPY_TYPES)12>, fals` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.5% | NumPy | `array_boolean_subscript` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.4% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |

The largest after `install()` (4,535 samples):

| Share | Class | Function | In |
|---|---|---|---|
| 16.1% | NumPy | `DOUBLE_divide_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 14.9% | NumPy | `DOUBLE_subtract_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 13.0% | hotkernels | `fmax_row` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 8.8% | hotkernels | `multiply_row` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 8.1% | hotkernels | `nanstd_cols_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 7.5% | hotkernels | `multiply_scalar_inplace_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 7.4% | hotkernels | `fmax_accumulate_left_to_numpy` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 4.8% | hotkernels | `nanmin_cols_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 4.1% | NumPy | `DOUBLE_add_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.9% | Memory and system | `__memmove_avx_unaligned_erms` | `libc.so.6` |
| 2.2% | NumPy | `DOUBLE_isnan` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 2.1% | hotkernels | `nanmean_cols_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 0.9% | hotkernels | `nanmax_cols_f64` | `_binding.cpython-313-x86_64-linux-gnu.so` |
| 0.8% | NumPy | `BOOL_logical_or_X86_V3` | `_multiarray_umath.cpython-313-x86_64-linux-gnu.so` |
| 0.7% | Python interpreter | `_PyEval_EvalFrameDefault` | `python3.13` |

The Python functions with the most time of their own, in one plain run under `cProfile`:

| Share | Calls | Function |
|---|---|---|
| 25.4% | 18 | `<method 'accumulate' of 'numpy.ufunc' objects>` |
| 16.3% | 24 | `<method 'cumprod' of 'numpy.ndarray' objects>` |
| 15.5% | 18 | `empyrical/stats.py:263(drawdown_series)` |
| 15.5% | 30 | `<built-in method bottleneck.reduce.nanmin>` |
| 9.7% | 24 | `empyrical/stats.py:123(cum_returns)` |
| 5.6% | 18 | `<built-in method bottleneck.reduce.nanstd>` |
| 3.7% | 12 | `<built-in method bottleneck.reduce.nanmax>` |
| 2.6% | 54 | `<built-in method bottleneck.reduce.nanmean>` |
| 1.2% | 12 | `<built-in method builtins.sum>` |
| 0.6% | 18 | `<method 'partition' of 'numpy.ndarray' objects>` |
