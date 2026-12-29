"""What hotkernels installs: the kernels, the hooks that deliver them, and a
self-test for each hook.

A hook is one pointer inside NumPy that the extension module can point at the
binding. This module says which hooks exist, which kernels each one serves,
and how to prove after applying a hook that the kernel really is reached and
answers as NumPy does. The proof is a probe: a few small NumPy calls, made
once on NumPy with no hook applied and once with the hook. `install()` keeps a
hook only if every probe's answers are the same in every detail a caller
could see (type, element type, shape, flags and bytes, so the sign of a zero
too) and the kernel's call counter moved. A NumPy that routes a call
differently from the one the hooks were written for, or answers it
differently, then leaves hotkernels switched off for that call, with NumPy
untouched.
"""
from __future__ import annotations

import math
import operator
import platform
import sys
from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np

# Kinds of hook, as shown to the user.
TYPE_SLOT = "type slot"
INNER_LOOP = "inner loop"
FUNCTION = "function"
METHOD = "method"
INDEXING = "indexing"
BOTTLENECK = "bottleneck"
UFUNC = "ufunc call"

# What report() shows as the implementation of the ufunc lane: NumPy's own
# inner loops, which the binding calls without NumPy's call path.
NUMPY_LOOPS = "NumPy"

# The module that defines bottleneck's functions. A bottleneck hook is applied
# only when it is in sys.modules; hotkernels never imports it.
BOTTLENECK_MODULE = "bottleneck.reduce"
# The module that defines scipy.special's ufuncs. Its hooks are applied only
# under install(inexact=True) and only once it is in sys.modules; hotkernels
# never imports scipy.
SCIPY_SPECIAL_MODULE = "scipy.special"
# Shape of the matrix the bottleneck probes reduce along axis 0, and the seed
# of its values. With these, the square and the add of nanstd rounded once
# give another result than rounded twice in several columns, so a bottleneck
# build that rounds the other way fails the nanstd probe.
BOTTLENECK_PROBE_SHAPE = (40, 37)
BOTTLENECK_PROBE_SEED = 192

# Names platform.machine() gives an ARM64 processor: arm64 on macOS, aarch64 on Linux.
ARM64_MACHINES = ("arm64", "aarch64")
# Whether this is an ARM64 machine, where the binding has the float64
# comparison loops. They are not built for other architectures.
ON_ARM64 = platform.machine() in ARM64_MACHINES
# The names platform.machine() gives x86-64 under Linux and macOS.
X86_64_MACHINES = ("x86_64", "AMD64")
# Whether this is an x86-64 machine.
ON_X86_64 = platform.machine() in X86_64_MACHINES
# The operation of the in-place loops. The binding does not count the calls
# they leave to NumPy, since every float64 and float32 add and subtract and
# every float64 multiply and divide reaches them, so the report leaves that
# column blank for them.
INPLACE = "inplace"
# Whether the binding has the in-place loops: on ARM64 and on x86-64.
HAS_INPLACE_LOOPS = ON_ARM64 or platform.machine() in X86_64_MACHINES
# Why the in-place loops are not installed on another architecture.
INPLACE_NOT_BUILT = "ARM64 and x86-64 only: see docs/gradient-step-findings.md"
# Element count of the in-place probes, by element type: the fewest the loops
# take (INPLACE_MIN_N_F64 and INPLACE_MIN_N_F32 in hook_loop.c).
PROBE_INPLACE_N = {np.float64: 131072, np.float32: 65536}
# Value the in-place probes add to or subtract from each element.
PROBE_INPLACE_STEP = 0.375
# The operation of the float64 remainder loop, `x % c` with a number for c.
# Like the in-place loops, the binding does not count the calls it leaves to
# NumPy: every float64 remainder reaches the hook.
REMAINDER = "remainder"
# Whether the binding has the float64 remainder loop: on ARM64 and on x86-64.
HAS_REMAINDER_LOOP = ON_ARM64 or platform.machine() in X86_64_MACHINES
# Why the remainder loop is not installed on another architecture.
REMAINDER_NOT_BUILT = "ARM64 and x86-64 only: see docs/remainder-design.md"
# The divisors of the remainder probe: an angle in degrees, the fractional
# part, a negative divisor, and 2 pi, which takes a division where the others
# are powers of two or not.
PROBE_REMAINDER_DIVISORS = (180.0, 1.0, -2.5, 2 * math.pi)
# The probe's dividends are (i - PROBE_N / 2) * PROBE_REMAINDER_STEP: both
# signs, zero, and exact multiples of some divisors.
PROBE_REMAINDER_STEP = 0.625

# The operation of the float64 comparison loops, as the binding counts the
# calls they leave to NumPy.
COMPARE = "compare"
# Why the comparison loops are not installed on another architecture.
COMPARE_ARM64_ONLY = "ARM64 only: see docs/elementwise-arm64-findings.md"
# The comparison loops, by ufunc name: the operator a user writes for each.
COMPARE_OPERATORS = {
    "less": "<", "less_equal": "<=", "greater": ">", "greater_equal": ">=", "equal": "==", "not_equal": "!=",
}
# Values the comparison probes place among their elements: zeros of both
# signs, the infinities, NumPy's NaN, a signalling NaN and a negative NaN with
# a payload, as bit patterns of float64, and the number they compare with.
PROBE_COMPARE_SPECIALS = (
    0x0000000000000000, 0x8000000000000000, 0x7FF0000000000000, 0xFFF0000000000000,
    0x7FF8000000000000, 0x7FF4000000000001, 0xFFF8000000000123,
)
PROBE_COMPARE_NUMBER = 0.5

# Why np.argsort of the default kind is not taken on another architecture:
# there NumPy's vector argsort is faster than the stable kernel, and an array
# with a tie would be sorted twice.
ARGSORT_DEFAULT_ARM64_ONLY = "ARM64 only: NumPy's own is faster on x86-64, see docs/argsort-default-design.md"

# The operation of the float64 arctan2 loop. Like the remainder loop, the
# binding does not count the calls it leaves to NumPy: every float64 arctan2
# reaches the hook.
ATAN2 = "arctan2"
# Why the exact arctan2 loop is not installed on another architecture.
ATAN2_ARM64_ONLY = "ARM64 only: see docs/atan2-design.md"
# Whether the binding has the clean-room inexact float64 arctan2 kernel: on
# both ARM64 and x86-64, installed under install(inexact=True).
HAS_ATAN2_INEXACT = ON_ARM64 or ON_X86_64
# Why the inexact arctan2 kernel is not installed on another architecture.
ATAN2_INEXACT_NOT_BUILT = "ARM64 and x86-64 only: see docs/atan2-design.md"
# Maximum difference from NumPy allowed by the inexact arctan2 probe, in ULP.
ATAN2_INEXACT_ULP = 1
# Unary float64 inexact math loops (`np.cos`, `np.sin`, `np.exp`, `np.cbrt`) and
# float32 inexact math loops (`np.cos`, `np.sin`, `np.exp`, `np.log`, `np.tanh`,
# `np.arctan2`): clean-room kernels on both ARM64 and x86-64 under
# install(inexact=True).
COS, SIN, EXP, CBRT, LOG, TANH, LOG1P, TAN, HYPOT = "cos", "sin", "exp", "cbrt", "log", "tanh", "log1p", "tan", "hypot"
HAS_UNARY_INEXACT = ON_ARM64 or ON_X86_64
UNARY_INEXACT_NOT_BUILT = "ARM64 and x86-64 only: see docs/lazy-inexact-design.md"
# Maximum ULP difference from NumPy allowed by each unary inexact probe.
# cbrt_inexact_f64 is <= 0.51 ULP from exact cbrt, while glibc's cbrt on x86-64
# deviates up to 3.6 ULP from exact (4 ULP bound). Each float32 kernel is <= 1
# ULP from exact; on AVX-512 x86-64 CPUs, NumPy 2.5.5 dispatches float32 math
# ufuncs to Intel SVML low-accuracy (`_la`) loops (`svml_z0_*_s_la.s`), which
# deviate up to 4 ULP from exact (1 + 4 = 5 ULP bound against NumPy).
COS_INEXACT_ULP = 1
SIN_INEXACT_ULP = 1
EXP_INEXACT_ULP = 1
CBRT_INEXACT_ULP = 4
# On Linux x86-64, NumPy's np.tanh deviates up to 1.13 ULP from exact while
# tanh_inexact_f64 stays <= 1 ULP, so allow 2 ULP against NumPy.
TANH_INEXACT_ULP = 2
LOG_INEXACT_ULP = 1
LOG1P_INEXACT_ULP = 1
# tan_inexact_f64 is <= 0.66 ULP from exact tan(x); macOS ARM64 libm deviates
# up to 2.5 ULP from exact (4 ULP bound, matching cbrt_inexact_f64).
TAN_INEXACT_ULP = 4
HYPOT_INEXACT_ULP = 1
COS_F32_INEXACT_ULP = 5
SIN_F32_INEXACT_ULP = 5
EXP_F32_INEXACT_ULP = 5
LOG_F32_INEXACT_ULP = 5
TANH_F32_INEXACT_ULP = 5
ATAN2_F32_INEXACT_ULP = 5
# Clean-room scipy.special ufunc hooks (`erf`, `erfc`, `expit`) on float64 and
# float32 under install(inexact=True) (docs/scipy-special-design.md).
ERF, ERFC, EXPIT = "erf", "erfc", "expit"
HAS_SCIPY_INEXACT = ON_ARM64 or ON_X86_64
SCIPY_INEXACT_NOT_BUILT = "ARM64 and x86-64 only: see docs/scipy-special-design.md"
# Maximum ULP difference from scipy.special allowed by each install probe.
# scipy.special.erf deviates up to 5 ULP near |x|=0.47; scipy.special.erfc
# deviates up to ~32 ULP inside [-6, 6]; scipy.special.expit deviates up to 2 ULP.
ERF_INEXACT_ULP = 6
ERFC_INEXACT_ULP = 32
EXPIT_INEXACT_ULP = 4
ERF_F32_INEXACT_ULP = 2
ERFC_F32_INEXACT_ULP = 2
EXPIT_F32_INEXACT_ULP = 4
# Seed and sample count for the unary inexact float64/float32 probes.
PROBE_UNARY_SEED = 315
PROBE_UNARY_N = 256
# Float64 inexact power loop (`np.power`, `**`): clean-room kernels on both
# ARM64 and x86-64 under install(inexact=True) (docs/power-design.md).
POWER = "power"
HAS_POWER_INEXACT = ON_ARM64 or ON_X86_64
POWER_INEXACT_NOT_BUILT = "ARM64 and x86-64 only: see docs/power-design.md"
# Largest |k| routed to pow_int_inexact_f64 (POW_INT_MAX_ABS_K in hook_loop.c).
POW_INT_MAX_ABS_K = 16
# Maximum ULP difference from NumPy allowed by the power probes.
POW_INT_INEXACT_ULP = 1
POW_INEXACT_ULP = 1
# Seed for the float64 power probes.
PROBE_POWER_SEED = 573
# Inexact FFT hooks (`np.fft.fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`,
# `rfft2`, `irfft2`) served by `fft_inexact_c128`, `fft_cols_inexact_c128`,
# `fft_smooth_inexact_c128`, and `fft_inexact_c64` on ARM64 and x86-64 under
# install(inexact=True) (docs/fft-design.md).
HAS_FFT_INEXACT = ON_ARM64 or ON_X86_64
FFT_INEXACT_NOT_BUILT = "ARM64 and x86-64 only: see docs/fft-design.md"
# Relative L2 tolerances allowed by the install-time FFT probes (16 * eps * 8
# for complex128/float64 and complex64/float32 at probe lengths <= 256).
FFT_INEXACT_REL_L2 = 16.0 * float(np.finfo(np.float64).eps) * 8.0
FFT_INEXACT_C64_REL_L2 = 16.0 * float(np.finfo(np.float32).eps) * 8.0
# Two-pass 2D FFT relative L2 tolerances (two 1D transforms combine bounds).
FFT2_INEXACT_REL_L2 = 2.0 * FFT_INEXACT_REL_L2
FFT2_INEXACT_C64_REL_L2 = 2.0 * FFT_INEXACT_C64_REL_L2
# Seed and power-of-two / smooth / cross-column / 2D probe sizes for install(inexact=True).
PROBE_FFT_SEED = 507
PROBE_FFT_SIZES = (16, 64, 256)
PROBE_FFT_SMOOTH_SIZES = (12, 60, 240)
PROBE_FFT_COLS = 8
PROBE_FFT_ODD_COLS = 5
PROBE_FFT_TRUNC_N = 32
PROBE_FFT_PAD_N = 64
PROBE_FFT2_SHAPES = ((16, 32), (64, 64))
PROBE_FFT2_SMOOTH_SHAPE = (12, 30)

# The kernel that serves np.nonzero on a one-dimensional mask, and
# np.flatnonzero: nonzero_from_bool, which writes the indices of a piece of
# the mask counted from the piece's start, so the binding runs it into the
# result in pieces with no second pass over the indices.
NONZERO_1D = "nonzero_from_bool"
# Why nonzero_bool, the same kernel counting from 0, is not installed.
NONZERO_BOOL_NOT_INSTALLED = "nonzero_from_bool serves it: see docs/nonzero-from-design.md"
# The hooks that deliver the one-dimensional nonzero kernel.
NONZERO_HOOKS = ("method.nonzero", "function.where")
# Points of the arctan2 probe: atan2_f64 reproduces one C library's atan2, so
# this probe is what decides whether the hook may stay. Its pairs come in
# blocks of PROBE_ATAN2_BLOCK, drawn with PROBE_ATAN2_SEED.
PROBE_ATAN2_BLOCK = 1024
PROBE_ATAN2_SEED = 221
# Ratios of y to x at which the library's atan2 changes path, and how many
# units in the last place either side of them the probe goes: a tie, the
# rotations by atan(1/2), atan(1/4) and atan(1/8) and their reciprocals, and
# ratios that rotate onto one of those (docs/atan2-design.md).
PROBE_ATAN2_RATIOS = (1.0, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0, 6.0 / 7.0, 0.75, 0.4, 1.0 / 3.0)
PROBE_ATAN2_ULPS = 4
# Powers of two the probe's magnitudes are drawn between: ordinary ones, and
# those past the bounds of the kernel's vector path, 2^-511 and 2^512, where
# the library scales its operands. No ratio is under 2^-1000, so that no
# result is a denormal: the probe raises no floating-point flag, whatever
# np.errstate says.
PROBE_ATAN2_SPREAD = (-200, 200)
PROBE_ATAN2_LARGE = (505, 1000)
PROBE_ATAN2_SMALL = (-1000, -505)
# Values every block of special points pairs with each other: zeros of both
# signs, the infinities, a quiet NaN with a payload and the sign bit set
# (atan2 returns y + x for a NaN, which keeps one of the operands), and
# ordinary numbers of both signs, as bit patterns of float64.
PROBE_ATAN2_SPECIALS = (
    0x0000000000000000, 0x8000000000000000, 0x7FF0000000000000, 0xFFF0000000000000,
    0xFFF8000000001234, 0x7FF8000000000000, 0x3FF0000000000000, 0xBFF8000000000000,
)

# Fewest elements for which `rng.standard_normal`, `rng.normal`, `rng.uniform`,
# `rng.standard_exponential`, `rng.exponential`, and `rng.random` take their fused
# 4-way PCG64 loops (hook_random.c).
STANDARD_NORMAL_MIN_N = 256
NORMAL_MIN_N = 256
UNIFORM_MIN_N = 256
STANDARD_EXPONENTIAL_MIN_N = 256
EXPONENTIAL_MIN_N = 256
RANDOM_MIN_N = 256
# The same for `np.random.random_sample` and `np.random.standard_normal`, which
# `np.random.rand` and `np.random.randn` call, on MT19937.
LEGACY_RANDOM_SAMPLE_MIN_N = 256
LEGACY_STANDARD_NORMAL_MIN_N = 256
# Seed, sizes, and FMA-sensitive normal, uniform and exponential parameters for
# the random probes.
PROBE_RANDOM_SEED = 584
PROBE_RANDOM_N = 1024
PROBE_RANDOM_F32_N = 2048
PROBE_RANDOM_SHAPE = (16, 20)
PROBE_RANDOM_TAIL = 16
PROBE_NORMAL_LOC = 3.141592653589793
PROBE_NORMAL_SCALE = 2.718281828459045
PROBE_UNIFORM_LOW = -2.718281828459045
PROBE_UNIFORM_HIGH = 3.141592653589793
PROBE_EXPONENTIAL_SCALE = 2.718281828459045
# Seed and size of an exponential draw whose values include the Ziggurat's tail,
# which one draw in 2,200 reaches, on both element types.
PROBE_EXPONENTIAL_SEED = 591
PROBE_EXPONENTIAL_N = 2048
# Odd sizes of the `integers` probe, so that its draws leave and find a cached
# half word.
PROBE_INTEGERS_N = 1025
PROBE_INTEGERS_SHAPE = (15, 17)
# Sizes of the `RandomState` probes: more than one block of 624 words, and an odd
# number that leaves a normal value for the next draw.
PROBE_LEGACY_SIZES = (1025, (16, 20), 1024)

# Element count of a probe array. Large enough for every size threshold in
# the binding, small enough that install() stays fast.
PROBE_N = 1000
# Element count of a probe that must be served by a function hook and not by
# the type slot behind it. The slot leaves runs this short to NumPy.
SMALL_PROBE_N = 16
# Position of the one element a probe expects a search to find.
PROBE_INDEX = 617
SMALL_PROBE_INDEX = 11
# Bounds the clip probes clamp to.
PROBE_LO, PROBE_HI = -0.5, 0.5
# Bounds the int64 clip probes clamp to: Python ints inside the probe's values,
# so that elements on both sides change.
PROBE_INT_BOUNDS = (-3, 5)
# Number of decimals the round probes round to, and the step between their
# values: a multiple of 0.375 times 100 ends in .5 whenever it is not whole,
# so the probes meet ties, which go to the even neighbour.
PROBE_DECIMALS = 2
PROBE_ROUND_STEP = 0.375
# How many of every `PROBE_STRIDE` elements a probe selects or sets.
PROBE_STRIDE = 3
# Number of bins and range of the histogram probe.
PROBE_BINS = 4
PROBE_RANGE = (0.0, 4.0)
# Byte value the bincount, sum and astype probes fill their array with.
PROBE_BYTE = 7
# Value the masked-assignment probe writes into a float array.
PROBE_FILL = 2.5
# Value the masked-assignment probe writes into an integer array.
PROBE_INT_FILL = 7
# Step between neighbouring positions of the scatter probes, which wrap at
# half of PROBE_N. It shares no factor with PROBE_N // 2, so every position of
# the first half is written twice, out of order, and the second write must
# stay.
PROBE_SCATTER_STEP = 7

# Length of the runs the reduceat probe cuts its array into: the length the
# kernel was timed for.
PROBE_RUN = 16
# Every how many elements the reduceat probes of np.maximum and np.minimum
# put a NaN: about every other run of PROBE_RUN holds one, so that both a NaN
# result and a maximum or minimum are checked.
PROBE_PROPAGATING_NAN_STRIDE = 37

# Columns of the matrix the argmax(axis=1) probes search: narrower than the
# rows the binding gives to the kernels, so its own loop takes them.
PROBE_ROWS_COLS = 3

# Columns of the matrix the any(axis=1) and any(axis=0) probes reduce: the
# width the first kernel was timed for. PROBE_N is a whole number of such
# rows' worth or more.
PROBE_COLS = 22
# A byte other than 1 that one True of the any(axis=0) probe is stored as.
# Its top bit is set, so a kernel that compared bytes as signed fails.
PROBE_TRUE_BYTE = 0x80

# Number of distinct codes the int16 and int64 bincount probes count: their
# element i is i modulo it. PROBE_N is not a multiple of it, so the first
# codes are counted once more than the others, and a kernel that dropped or
# misplaced a code would fail.
PROBE_CODES = 41

# Rows of the matrices the probes of the row loops accumulate down: PROBE_N
# elements in 25 rows of 40 columns.
PROBE_ROWS = 25
# Largest factor in the cumulative-product probe: its products are at most
# 3 ** PROBE_ROWS, below 2 ** 53, so every one is exact in float64.
PROBE_FACTOR = 3
# The argsort probes sort the values (PROBE_SORT_STEP * i modulo PROBE_N)
# divided by PROBE_SORT_TIES: the step has no factor in common with PROBE_N,
# so the values are shuffled, and the division leaves them in groups of equal
# elements, which a sort that is not stable would put in another order.
PROBE_SORT_STEP = 617
PROBE_SORT_TIES = 4
# NaT, the bits of the int64 minimum, which NumPy sorts after every time.
PROBE_NAT = np.iinfo(np.int64).min
# The time types the int64 argsort kernel serves, as the names of their rows
# end: datetime64 and timedelta64.
TIME_ELEMENTS = ("datetime", "timedelta")
# The NaNs of the float64 stable-sort probes, as bit patterns of float64:
# NumPy's NaN, and a negative one with a payload. A stable sort keeps them in
# their order, bits and all.
PROBE_SORT_NANS = (0x7FF8000000000000, 0xFFF8000000000123)
PROBE_SORT_NANS_F32 = (0x7FC00000, 0xFFC00123)
# The second key of the lexsort probes groups the probe's values this many
# to a group, so each of its values is held by many elements.
PROBE_LEXSORT_GROUP = 50
# Columns of the matrix the short-row sort probes sort along its rows: one of
# the widths the loops take.
PROBE_SORT_ROWS_COLS = 10
# Every how many rows of the float64 short-row probe matrix a group of five
# rows places zeros of both signs and a NaN, each in its own way (see
# _sort_rows_matrix): few enough rows that the loop keeps the call.
PROBE_SORT_ROWS_EVERY = 20

# The float sum probes add the values ((i * PROBE_SORT_STEP) mod
# PROBE_SUM_N - PROBE_SUM_N // 2) / PROBE_SUM_DIVISOR + PROBE_SUM_OFFSET.
# PROBE_SUM_N is more than one leaf of NumPy's pairwise summation (128
# elements) and not a multiple of 8, so the sum goes through splits, the
# leaves' eight running sums and the elements left over. With these values
# the float32 and the float64 sum in NumPy's order each differ from the sum
# added one after another, from a tree split at n / 2 not rounded to a
# multiple of 8, from leaves of 64 or 256 elements, and from leaves whose
# running sums are added in turn: a kernel that adds in any of those orders
# fails the probe.
PROBE_SUM_N = 1003
PROBE_SUM_DIVISOR = 7
PROBE_SUM_OFFSET = 0.1
# Every how many elements the nanmean, nanvar and nanstd probes hold a NaN:
# not a divisor of 8, so the NaNs move across the lanes of NumPy's running sums.
PROBE_NAN_EVERY = 5
# Multiplier of the int64 sum's probe: an odd number near 2^63 (2^64 over the
# golden ratio), so that its multiples wrap around int64.
PROBE_SUM_I64_STEP = 0x9E3779B97F4A7C15
# The float64 to float32 cast's probe: its elements are its positions over
# this, a third, which float32 cannot hold; its first elements are these
# special values; and the element at PROBE_INDEX is a quiet NaN of these
# bits, whose payload's upper bits a cast keeps.
PROBE_CAST_DIVISOR = 3
PROBE_CAST_SPECIALS = (0.0, -0.0, np.inf, -np.inf)
PROBE_CAST_NAN_BITS = 0x7FF8_0123_4567_89AB
# Every how many rows the probe of the sum along rows holds a row of negative
# zeros.
PROBE_SUM_ROWS_ZEROS_EVERY = 5

# Element count of the sorted array the search probes look in. It differs
# from PROBE_N so that a kernel which confused its two lengths would fail.
PROBE_TABLE_N = 37
# Element count of the sorted array the probes of the counts over a short
# array look in: few enough for every element type's count on either
# architecture (SEARCH_EDGES_MAX_F64, _F32 and _I64 in hook_method.c). The
# float probes make the last element a NaN.
PROBE_EDGES_N = 7
# The longest sorted array of float64, float32 and int64 that the binding
# counts rather than searches, as SEARCH_EDGES_MAX_F64, _F32 and _I64 in
# hook_method.c, which were measured on each architecture: an Apple M1 Pro
# and an Intel Core i5-14600KF. Shown in the report.
SEARCH_EDGES_MAX_F64, SEARCH_EDGES_MAX_F32, SEARCH_EDGES_MAX_I64 = (15, 10, 12) if ON_ARM64 else (20, 24, 10)
# The reduceat calls the binding leaves to NumPy on x86-64 because
# check_ahead_nan on maximum/minimum reads the array twice, as
# REDUCEAT_ANY_RUN_MAX_N and REDUCEAT_MAX_MEAN_RUN in hook_method.c (measured
# on an Intel Core i5-14600KF: above REDUCEAT_ANY_RUN_MAX_N elements,
# n // len(starts) above REDUCEAT_MAX_MEAN_RUN). None on ARM64, where every
# run length is taken.
REDUCEAT_ANY_RUN_MAX_N, REDUCEAT_MAX_MEAN_RUN = (None, None) if ON_ARM64 else (16384, 512)
# The most elements of the arrays the binding's own short-array loops take,
# above which the call is NumPy's: np.sum and x.sum() on int64 (SUM_I64_MAX_N
# in hook_function.c), and x.astype(np.float32) on float64 and
# x.astype(np.int64) on int16 (CAST_F64_F32_MAX_N and CAST_I16_I64_MAX_N in
# hook_method.c). Measured from Python on each architecture, an Apple M1 Pro
# and an Intel Core i5-14600KF; the int16 cast's is the same on both.
SUM_I64_MAX_N = 4096 if ON_ARM64 else 65536
CAST_F64_F32_MAX_N = 1024 if ON_ARM64 else 131072
CAST_I16_I64_MAX_N = 1024
# The fewest elements from which the argsort kernels take a stable argsort, an
# argsort of the default kind, a stable sort of values and a key of
# np.lexsort (ARGSORT_MIN_N and ARGSORT_DEFAULT_MIN_N in hook_method.c,
# HK_SORT_STABLE_MIN_N in binding.h, LEXSORT_MIN_N in sort_stable.c). Measured
# from Python on an Apple M1 Pro, each call on another array
# (docs/pool-timing-design.md); x86-64 was not measured again and keeps the
# limits it had.
ARGSORT_MIN_N, ARGSORT_DEFAULT_MIN_N, SORT_STABLE_MIN_N, LEXSORT_MIN_N = (128,) * 4 if ON_ARM64 else (256,) * 4
# The fewest elements from which an argsort of the default kind takes an
# array nearly in order whose stray elements belong far from where they are
# (ARGSORT_DEFAULT_SPREAD_MIN_N in hook_method.c), measured on an Apple M1
# Pro. None on x86-64, where such an array is always NumPy's.
ARGSORT_DEFAULT_SPREAD_MIN_N = 4096 if ON_ARM64 else None


@dataclass(frozen=True)
class Probe:
    """One self-test call for one kernel."""

    # Kernel whose call counter must move when `call` runs.
    kernel: str
    # Makes the NumPy calls the kernel should take, on inputs it builds
    # afresh each time, and returns everything a caller could look at
    # afterwards: the results, and any array the calls changed in place.
    # `install()` runs it once with no hook applied and once with the hook,
    # and compares the two with `describe`.
    call: Callable[[], object]
    # True for a kernel that is not bit-identical to NumPy. Its probe only
    # runs when such kernels were asked for.
    inexact: bool = False
    # True for an exact kernel that an inexact kernel replaces when
    # `inexact=True`. Its probe only runs when `inexact=False`.
    exact_only: bool = False
    # Allowed difference from NumPy in units in the last place for float
    # arrays, or None when the probe compares exact bytes.
    ulp: int | None = None
    # Allowed relative L2 norm error for float or complex arrays, or None.
    rel_l2: float | None = None


@dataclass(frozen=True)
class Hook:
    """One pointer inside NumPy that can be pointed at the binding."""

    # Name of the hook in the extension module.
    name: str
    # Kind of hook: one of the constants above.
    kind: str
    # One probe per kernel the hook serves.
    probes: tuple[Probe, ...]
    # Module of another library that holds the hooked object, or None for a
    # hook in NumPy. Such a hook is applied only while the module is in
    # sys.modules.
    module: str | None = None


@dataclass(frozen=True)
class KernelInfo:
    """How one kernel appears to a user."""

    # Kernel name, as in `kernels/`.
    name: str
    # The NumPy call the kernel stands in for, as a user writes it.
    numpy_call: str
    # Element type of the arrays it handles, as a NumPy type name.
    elements: str
    # Name of the operation the kernel serves, as the binding's counters of
    # calls passed on to NumPy name it, or None for a kernel without a hook.
    # An operation the binding does not count, such as INPLACE, has no
    # figure of calls left to NumPy.
    operation: str | None
    # Names of the hooks that deliver the kernel. Empty for one without a hook.
    hooks: tuple[str, ...]
    # Why the kernel has no hook, or None when it has one.
    unbound_reason: str | None = None
    # True for a loop built into the binding, for calls on short arrays or
    # for accumulations along the first axis of a matrix, or for in-place adds,
    # subtracts, multiplies and divides and float64 comparisons, which is plain C
    # in the hook files and not a kernel from `kernels/`: the judge never sees
    # it, and `report()` shows it as exact C and does not count it among the
    # kernels.
    builtin: bool = False
    # What `report()` shows in its Kernel column for a row built into the
    # binding that is not C of its own, or None for C: "NumPy" for the ufunc
    # lane, which calls NumPy's own loops.
    implementation: str | None = None
    # For a row that is not a kernel of its own but another NumPy call a
    # kernel serves, the name of that kernel, as in `kernels/`: the stable
    # np.sort, np.lexsort and default-kind np.argsort rows, served by the
    # argsort kernels, and the
    # np.nanargmax, np.mean and np.flatnonzero rows, served by argmax, sum
    # and nonzero kernels. The binding
    # counts such calls apart, under this row's `name`; the report takes the
    # row's implementation and result from that kernel and does not count the
    # row among the kernels. None for every other row.
    served_by: str | None = None
    # True when the kernel's spec declares `declines`: it may return
    # HK_KERNEL_DECLINED and hand the call back to NumPy. Checked against
    # kernels/<name>/spec.py by `uv run delivery copies`.
    declines: bool = False
    # True when the kernel's spec declares `Out(..., alias=...)` active on this
    # architecture, so the binding may pass the input buffer as the output too.
    # Checked against kernels/<name>/spec.py by `uv run delivery copies`.
    alias: bool = False
    # Name of the inexact kernel that takes this call under
    # `install(inexact=True)`, or None.
    superseded_by_inexact: str | None = None


def describe(value: object) -> tuple:
    """Reduce a probe's answer to a value that is equal for two answers exactly when a caller could not tell them apart.

    The comparison of `delivery check` (`describe` in delivery/check.py),
    which this package cannot import: an array is its type, element type,
    shape, the flags a caller can see and its bytes, so +0.0 differs from
    -0.0 and NaNs are compared by their bits; a NumPy scalar is its type,
    element type and bytes; a tuple or a list is described element by
    element; anything else is its type and its repr, so the Python int 1
    differs from np.intp(1), and the Python float 0.0 from -0.0.

    Unlike `delivery check`, it compares every byte of a long double: no
    probe makes one. On x86-64 a long double is an 80-bit value in 16 bytes
    whose 6 bytes of padding NumPy leaves as they were, so a probe that made
    one would need to compare only its first 10 bytes, as
    delivery/check.py's `_value_bytes` does.

    Args:
        value: What a probe's calls gave.

    Returns:
        A nested tuple of plain values, compared with `==`.
    """
    if isinstance(value, np.ndarray):
        contents = repr(value.tolist()) if value.dtype.hasobject else np.ascontiguousarray(value).tobytes()
        flags = (value.flags.c_contiguous, value.flags.f_contiguous, value.flags.writeable)
        return ("array", type(value).__name__, value.dtype.str, value.shape, flags, contents)
    if isinstance(value, np.generic):
        return ("scalar", type(value).__name__, value.dtype.str, value.tobytes())
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(describe(item) for item in value))
    return ("object", type(value).__name__, repr(value))


def _marked(dtype: type, n: int, index: int, value: float) -> np.ndarray:
    """Return `n` zeros of `dtype` with `value` at `index`."""
    x = np.zeros(n, dtype)
    x[index] = value
    return x


def _argext_method(dtype: type, method: str, value: float) -> np.intp:
    """Probe the type slot: `x.argmax()` or `x.argmin()` on a long array with one marked element.

    Args:
        dtype: Element type of the probe array.
        method: "argmax" or "argmin".
        value: The one non-zero element: positive for argmax, negative for argmin.

    Returns:
        What the method returned.
    """
    return getattr(_marked(dtype, PROBE_N, PROBE_INDEX, value), method)()


def _argext_function(dtype: type, function: Callable, value: float) -> np.intp:
    """Probe the function hook: `np.argmax(x)` or `np.argmin(x)` on a short array.

    The array is shorter than the type slot serves, so only the function hook
    can have taken the call.

    Args:
        dtype: Element type of the probe array.
        function: `np.argmax` or `np.argmin`.
        value: The one non-zero element: positive for argmax, negative for argmin.

    Returns:
        What the function returned.
    """
    return function(_marked(dtype, SMALL_PROBE_N, SMALL_PROBE_INDEX, value))


def _argext_small_method(dtype: type, method: str, value: float) -> np.intp:
    """Probe the method hook: `x.argmax()` or `x.argmin()` on a short array.

    The array is shorter than the type slot serves, so only the method hook
    can have taken the call.

    Args:
        dtype: Element type of the probe array.
        method: "argmax" or "argmin".
        value: The one non-zero element: positive for argmax, negative for argmin.

    Returns:
        What the method returned.
    """
    return getattr(_marked(dtype, SMALL_PROBE_N, SMALL_PROBE_INDEX, value), method)()


def _argext_rows(dtype: type, rows: Callable[[np.ndarray], np.ndarray], value: float) -> np.ndarray:
    """Probe the rows path of a function or method hook: argmax or argmin along axis 1 of a narrow matrix.

    Row r holds `value` at column r modulo PROBE_ROWS_COLS and zeros
    elsewhere, so the answer moves from row to row; a row's other zeros tie
    with each other and never win.

    Args:
        dtype: Element type of the probe matrix.
        rows: Makes the call on the matrix: `np.argmax(m, axis=1)` and so on.
        value: The marked element: positive for argmax, negative for argmin.

    Returns:
        What the call returned.
    """
    count = PROBE_N // PROBE_ROWS_COLS
    m = np.zeros((count, PROBE_ROWS_COLS), dtype)
    m[np.arange(count), np.arange(count) % PROBE_ROWS_COLS] = value
    return rows(m)


def _argext_rows_function(function: Callable) -> Callable[[np.ndarray], np.ndarray]:
    """Return `function(m, axis=1)` as a function of `m`, for `np.argmax` or `np.argmin`."""
    return lambda m: function(m, axis=1)


def _argext_rows_method(method: str) -> Callable[[np.ndarray], np.ndarray]:
    """Return `m.argmax(axis=1)` or `m.argmin(axis=1)` as a function of `m`."""
    return lambda m: getattr(m, method)(axis=1)


def _clip_with(dtype: type, clip: Callable[[np.ndarray, float, float], np.ndarray]) -> np.ndarray:
    """Probe a clip hook: values from -1 to 1, with zeros of both signs, clamped to the probe bounds.

    A zero keeps its sign through `np.clip` from NumPy 2.1 on, as it does
    through the kernels; NumPy 2.0 made every zero it returned +0.0. The
    zeros are inside the bounds, so no bound ties with them.

    The loop hook takes every call the function and method hooks take, so
    the probe of those two proves that the result is right and that a clip
    kernel ran, not which hook ran it.

    Args:
        dtype: Element type of the probe array.
        clip: Clips its first argument to the bounds given by the other two.

    Returns:
        The clipped array.
    """
    x = np.linspace(-1.0, 1.0, PROBE_N).astype(dtype)
    x[PROBE_INDEX] = -0.0
    x[SMALL_PROBE_INDEX] = 0.0
    return clip(x, PROBE_LO, PROBE_HI)


def _clip_method(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Return `x.clip(lo, hi)`."""
    return x.clip(lo, hi)


def _clip(dtype: type) -> np.ndarray:
    """Probe the clip loop or the function hook: `np.clip(x, lo, hi)`."""
    return _clip_with(dtype, np.clip)


def _inplace(dtype: type, in_place: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> tuple[bool, np.ndarray]:
    """Probe an in-place loop: `w += b`, `w -= b`, `w *= b` or `w /= b` on as many elements as the loop takes at least.

    Args:
        dtype: Element type of both arrays, np.float64 or np.float32: a key of
            PROBE_INPLACE_N.
        in_place: The in-place operator, `operator.iadd`, `operator.isub`,
            `operator.imul` or `operator.itruediv`.

    Returns:
        Whether the operator returned `w` itself, and `w` afterwards.
    """
    n = PROBE_INPLACE_N[dtype]
    w = np.arange(n, dtype=dtype)
    b = np.full(n, PROBE_INPLACE_STEP, dtype=dtype)
    return in_place(w, b) is w, w


def _compare_operands(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return two float64 arrays of `n` elements for the comparison probes.

    The first holds the values (i mod 7) / 4 - 0.75, which meet the probe's
    number and each other; the second is the first turned around. Every
    PROBE_COMPARE_SPECIALS value is placed in both, at different positions,
    so each meets a number, itself and another special value.

    Args:
        n: Element count, at least twice the number of special values.

    Returns:
        (x, y).
    """
    x = (np.arange(n) % 7) / 4.0 - 0.75
    y = x[::-1].copy()
    specials = np.array(PROBE_COMPARE_SPECIALS, dtype=np.uint64).view(np.float64)
    x[1:1 + 2 * len(specials):2] = specials
    y[1:1 + 2 * len(specials):2] = specials
    y[2:2 + len(specials)] = specials
    return x, y


def _compare(ufunc: np.ufunc) -> tuple[np.ndarray, ...]:
    """Probe a comparison loop: an array against an array, against a number on either side, and under errstate.

    Each call is made on PROBE_N elements and on SMALL_PROBE_N, below the
    loop's step of 16 and above it. The last calls run under
    np.errstate(invalid="raise") on arrays with NaNs, where NumPy neither
    warns nor raises.

    Args:
        ufunc: np.less, np.less_equal, np.greater, np.greater_equal, np.equal
            or np.not_equal.

    Returns:
        The results, in order.
    """
    results = []
    for n in (PROBE_N, SMALL_PROBE_N):
        x, y = _compare_operands(n)
        results += [ufunc(x, y), ufunc(x, PROBE_COMPARE_NUMBER), ufunc(PROBE_COMPARE_NUMBER, x)]
        with np.errstate(all="raise"):
            results += [ufunc(x, y), ufunc(x, np.nan)]
    return tuple(results)
def _remainder() -> list[np.ndarray]:
    """Probe the float64 remainder loop: `x % c` on PROBE_N values of both signs for each of PROBE_REMAINDER_DIVISORS.

    Returns:
        One result per divisor.
    """
    x = (np.arange(PROBE_N, dtype=np.float64) - PROBE_N // 2) * PROBE_REMAINDER_STEP
    return [x % divisor for divisor in PROBE_REMAINDER_DIVISORS]


def _atan2_spread(rng: np.random.Generator, bounds: tuple[int, int], count: int) -> np.ndarray:
    """Return values of either sign whose exponents are drawn between two powers of two.

    Args:
        rng: The generator to draw with.
        bounds: The smallest and largest power of two of a magnitude.
        count: Number of values.

    Returns:
        A float64 array of `count` values.
    """
    signs = rng.choice([-1.0, 1.0], count)
    return np.ldexp(signs * rng.uniform(0.5, 1.0, count), rng.integers(bounds[0], bounds[1] + 1, count))


def _atan2_operands() -> tuple[np.ndarray, np.ndarray]:
    """Return the points (x, y) the arctan2 probe takes, as arrays y and x.

    One block of PROBE_ATAN2_BLOCK pairs for each of: standard normal values,
    the commonest input and the one on which C libraries' atan2 disagree most;
    y a few units in the last place from x times each of PROBE_ATAN2_RATIOS,
    where the algorithm changes path; magnitudes spread over 2^-200 to 2^200;
    small whole numbers, the gradients of an image, with zeros and ties;
    magnitudes above 2^505 and below 2^-505, either side of the kernel's
    bounds; and every pair of PROBE_ATAN2_SPECIALS, repeated, in order. The
    normal block comes first, on its own, so that the kernel computes it on
    its vector path; the other blocks but the specials are shuffled together,
    so that it meets them beside each other too.

    Returns:
        (y, x): float64 arrays of equal length.
    """
    rng = np.random.default_rng(PROBE_ATAN2_SEED)
    k = PROBE_ATAN2_BLOCK
    normal = (rng.standard_normal(k), rng.standard_normal(k))
    base = _atan2_spread(rng, (-20, 20), k)
    near = base * rng.choice(PROBE_ATAN2_RATIOS, k)
    near = (near.view(np.int64) + rng.integers(-PROBE_ATAN2_ULPS, PROBE_ATAN2_ULPS + 1, k)).view(np.float64)
    ratios = (near * rng.choice([-1.0, 1.0], k), base)
    spread = (_atan2_spread(rng, PROBE_ATAN2_SPREAD, k), _atan2_spread(rng, PROBE_ATAN2_SPREAD, k))
    whole = (rng.integers(-4, 5, k).astype(np.float64), rng.integers(-4, 5, k).astype(np.float64))
    large = (_atan2_spread(rng, PROBE_ATAN2_LARGE, k), _atan2_spread(rng, PROBE_ATAN2_LARGE, k))
    small = (_atan2_spread(rng, PROBE_ATAN2_SMALL, k), _atan2_spread(rng, PROBE_ATAN2_SMALL, k))
    mixed = (_atan2_spread(rng, PROBE_ATAN2_LARGE, k), _atan2_spread(rng, PROBE_ATAN2_SPREAD, k))
    blocks = (ratios, spread, whole, large, small, mixed)
    order = rng.permutation(len(blocks) * k)
    specials = np.array(PROBE_ATAN2_SPECIALS, dtype=np.uint64).view(np.float64)
    special_y = np.repeat(specials, len(specials))
    special_x = np.tile(specials, len(specials))
    y = np.concatenate([normal[0], np.concatenate([b[0] for b in blocks])[order], special_y])
    x = np.concatenate([normal[1], np.concatenate([b[1] for b in blocks])[order], special_x])
    return y, x


def _arctan2() -> list[np.ndarray]:
    """Probe the float64 arctan2 loop: np.arctan2(y, x) on the points of `_atan2_operands`, strided, and in place.

    The kernel computes one C library's atan2 and NumPy calls whatever C
    library it runs beside, so this probe is what decides whether the hook
    may stay: install() compares its results, NaN payloads included, with
    those of NumPy's own loop. The strided call and the call with a number
    for x reach the hook's gathering path, which the contiguous calls do not.

    Returns:
        The results of `np.arctan2(y, x)`, of every other element of y
        against the elements of x between them, of y reversed against 1.0,
        and of `np.arctan2(y, x, out=y)`, in that order.
    """
    y, x = _atan2_operands()
    return [np.arctan2(y, x), np.arctan2(y[::2], x[1::2]), np.arctan2(y[::-1], 1.0), np.arctan2(y, x, out=y)]


def _unary_trig_probe(ufunc: np.ufunc) -> list[np.ndarray]:
    """Probe a float64 trig loop (`np.cos` or `np.sin`) on ordinary, huge, special, strided, and in-place inputs.

    Avoids inputs that raise floating-point flags (`±inf`, subnormals for sin)
    so install() never triggers warnings or errors under `np.errstate`.

    Args:
        ufunc: `np.cos` or `np.sin`.

    Returns:
        The results of `ufunc(x)`, `ufunc(x[::2])`, `ufunc(x[::-1])`, and
        `ufunc(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED)
    ordinary = rng.uniform(-100.0, 100.0, PROBE_UNARY_N)
    # Multiples of pi/2 and huge values that exercise Payne-Hanek.
    edges = np.array([
        0.0, -0.0, np.pi / 2.0, -np.pi / 2.0, np.pi, -np.pi, 1e-100, -1e-100,
        float(2**20), float(-(2**20)), 1e12, -1e50, 1e200, float("nan"),
    ], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [ufunc(x), ufunc(x[::2]), ufunc(x[::-1]), ufunc(x, out=x)]


def _exp_probe() -> list[np.ndarray]:
    """Probe the float64 exp loop on ordinary, boundary, special, strided, and in-place inputs.

    Stays strictly inside `[-708.0, 709.0]` for finite inputs so install()
    raises no overflow or underflow flag under `np.errstate`.

    Returns:
        The results of `np.exp(x)`, `np.exp(x[::2])`, `np.exp(x[::-1])`, and
        `np.exp(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 1)
    ordinary = rng.uniform(-700.0, 700.0, PROBE_UNARY_N)
    edges = np.array([
        0.0, -0.0, 1.0, -1.0, 1e-20, -1e-20, 708.0, 709.0, -708.0,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [np.exp(x), np.exp(x[::2]), np.exp(x[::-1]), np.exp(x, out=x)]


def _cbrt_probe() -> list[np.ndarray]:
    """Probe the float64 cbrt loop on ordinary, wide-exponent, subnormal, special, strided, and in-place inputs.

    Returns:
        The results of `np.cbrt(x)`, `np.cbrt(x[::2])`, `np.cbrt(x[::-1])`,
        and `np.cbrt(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 2)
    exps = rng.integers(-1020, 1020, PROBE_UNARY_N)
    signs = rng.choice(np.array([-1.0, 1.0]), PROBE_UNARY_N)
    ordinary = signs * np.ldexp(rng.uniform(0.5, 1.0, PROBE_UNARY_N), exps)
    edges = np.array([
        0.0, -0.0, 1.0, -8.0, 27.0, np.ldexp(1.0, -1022), np.ldexp(-1.0, -1050),
        np.ldexp(1.0, -1074), np.finfo(np.float64).max, float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [np.cbrt(x), np.cbrt(x[::2]), np.cbrt(x[::-1]), np.cbrt(x, out=x)]


def _tanh_probe() -> list[np.ndarray]:
    """Probe the float64 tanh loop on ordinary, switch, saturation, special, strided, and in-place inputs.

    Avoids subnormals (though NumPy raises no flag on them) so install() stays
    flag-free under `np.errstate`.

    Returns:
        The results of `np.tanh(x)`, `np.tanh(x[::2])`, `np.tanh(x[::-1])`, and
        `np.tanh(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 3)
    ordinary = rng.uniform(-10.0, 10.0, PROBE_UNARY_N)
    edges = np.array([
        0.0, -0.0, 2.0**-28, -2.0**-28, 0.75, -0.75, 19.0, 20.0, -20.0,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [np.tanh(x), np.tanh(x[::2]), np.tanh(x[::-1]), np.tanh(x, out=x)]


def _log_probe() -> list[np.ndarray]:
    """Probe the float64 log loop on positive, boundary, special, strided, and in-place inputs.

    Keeps finite inputs strictly positive so install() raises no flag under
    `np.errstate`.

    Returns:
        The results of `np.log(x)`, `np.log(x[::2])`, `np.log(x[::-1])`, and
        `np.log(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 4)
    ordinary = rng.uniform(0.01, 100.0, PROBE_UNARY_N)
    edges = np.array([
        1.0, 0.5, 2.0, math.e, math.sqrt(0.5), math.sqrt(2.0), 1e-100, 1e100,
        float("inf"), float("nan"),
    ], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [np.log(x), np.log(x[::2]), np.log(x[::-1]), np.log(x, out=x)]


def _log1p_probe() -> list[np.ndarray]:
    """Probe the float64 log1p loop on small, general, huge, special, strided, and in-place inputs.

    Keeps finite inputs strictly above -1.0 and omits subnormals so install()
    raises no flag under `np.errstate`.

    Returns:
        The results of `np.log1p(x)`, `np.log1p(x[::2])`, `np.log1p(x[::-1])`,
        and `np.log1p(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 5)
    ordinary = rng.uniform(-0.5, 10.0, PROBE_UNARY_N)
    edges = np.array([
        0.0, -0.0, -0.25, 0.25, math.sqrt(0.5) - 1.0, math.sqrt(2.0) - 1.0,
        1e-15, -1e-15, 2.0**53, 1e100, float("inf"), float("nan"),
    ], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [np.log1p(x), np.log1p(x[::2]), np.log1p(x[::-1]), np.log1p(x, out=x)]


def _tan_probe() -> list[np.ndarray]:
    """Probe the float64 tan loop on ordinary, huge, special, strided, and in-place inputs.

    Avoids `±inf` and subnormals so install() raises no flag under `np.errstate`.

    Returns:
        The results of `np.tan(x)`, `np.tan(x[::2])`, `np.tan(x[::-1])`, and
        `np.tan(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 6)
    ordinary = rng.uniform(-100.0, 100.0, PROBE_UNARY_N)
    edges = np.array([
        0.0, -0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0,
        math.pi, -math.pi, 1e-100, -1e-100, float(2**20), float(-(2**20)),
        1e12, -1e50, 1e200, float("nan"),
    ], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [np.tan(x), np.tan(x[::2]), np.tan(x[::-1]), np.tan(x, out=x)]


def _hypot_probe() -> list[np.ndarray]:
    """Probe the float64 hypot loop on ordinary, scaled, special, strided, broadcast, and in-place inputs.

    Omits overflowing pairs and subnormal pairs so install() raises no flag
    under `np.errstate`.

    Returns:
        The results of `np.hypot(x, y)`, `np.hypot(x[::2], y[1::2])`,
        `np.hypot(x[::-1], 3.0)`, and `np.hypot(x, y, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 7)
    ox = rng.standard_normal(PROBE_UNARY_N) * 10.0
    oy = rng.standard_normal(PROBE_UNARY_N) * 10.0
    ex = np.array([0.0, -0.0, 3.0, 1e200, 1e-200, 1e100, float("inf"), 1.0, float("nan"), 1.0], dtype=np.float64)
    ey = np.array([0.0, -0.0, 4.0, 1e200, 1e-200, 1e-100, 1.0, float("-inf"), 1.0, float("nan")], dtype=np.float64)
    x = np.concatenate([ox, ex])
    y = np.concatenate([oy, ey])
    return [np.hypot(x, y), np.hypot(x[::2], y[1::2]), np.hypot(x[::-1], 3.0), np.hypot(x, y, out=x)]


def _unary_trig_f32_probe(ufunc: np.ufunc) -> list[np.ndarray]:
    """Probe a float32 trig loop (`np.cos` or `np.sin`) on ordinary, huge, special, strided, and in-place inputs.

    Avoids inputs that raise floating-point flags (`±inf`, subnormals) so
    install() never triggers warnings or errors under `np.errstate`.

    Args:
        ufunc: `np.cos` or `np.sin`.

    Returns:
        The results of `ufunc(x)`, `ufunc(x[::2])`, `ufunc(x[::-1])`, and
        `ufunc(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 10)
    ordinary = rng.uniform(-100.0, 100.0, PROBE_UNARY_N).astype(np.float32)
    edges = np.array([
        0.0, -0.0, np.pi / 2.0, -np.pi / 2.0, np.pi, -np.pi,
        float(2**14), float(-(2**14)), 1e8, -1e20, 1e35, float("nan"),
    ], dtype=np.float32)
    x = np.concatenate([ordinary, edges])
    return [ufunc(x), ufunc(x[::2]), ufunc(x[::-1]), ufunc(x, out=x)]


def _exp_f32_probe() -> list[np.ndarray]:
    """Probe the float32 exp loop on ordinary, boundary, special, strided, and in-place inputs.

    Stays strictly inside `[-87.0, 88.0]` for finite inputs so install() raises
    no overflow or underflow flag under `np.errstate`.

    Returns:
        The results of `np.exp(x)`, `np.exp(x[::2])`, `np.exp(x[::-1])`, and
        `np.exp(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 11)
    ordinary = rng.uniform(-80.0, 80.0, PROBE_UNARY_N).astype(np.float32)
    edges = np.array([
        0.0, -0.0, 1.0, -1.0, 1e-10, -1e-10, 87.0, 88.0, -87.0,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float32)
    x = np.concatenate([ordinary, edges])
    return [np.exp(x), np.exp(x[::2]), np.exp(x[::-1]), np.exp(x, out=x)]


def _log_f32_probe() -> list[np.ndarray]:
    """Probe the float32 log loop on positive normal, subnormal, +inf, qNaN, strided, and in-place inputs.

    Avoids zero, negative values, and signalling NaNs so install() raises no
    floating-point flags under `np.errstate`.

    Returns:
        The results of `np.log(x)`, `np.log(x[::2])`, `np.log(x[::-1])`, and
        `np.log(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 12)
    ordinary = np.exp(rng.uniform(-80.0, 80.0, PROBE_UNARY_N)).astype(np.float32)
    edges = np.array([
        1.0, math.sqrt(0.5), math.sqrt(2.0), np.finfo(np.float32).smallest_subnormal,
        np.finfo(np.float32).tiny, np.finfo(np.float32).max, float("inf"), float("nan"),
    ], dtype=np.float32)
    x = np.concatenate([ordinary, edges])
    return [np.log(x), np.log(x[::2]), np.log(x[::-1]), np.log(x, out=x)]


def _tanh_f32_probe() -> list[np.ndarray]:
    """Probe the float32 tanh loop on tiny, small, medium, saturated, special, strided, and in-place inputs.

    Returns:
        The results of `np.tanh(x)`, `np.tanh(x[::2])`, `np.tanh(x[::-1])`, and
        `np.tanh(x, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 13)
    ordinary = rng.uniform(-10.0, 10.0, PROBE_UNARY_N).astype(np.float32)
    edges = np.array([
        0.0, -0.0, 2.0**-12, -2.0**-12, 0.625, -0.625, 9.010913, 9.010914, -9.010914,
        20.0, -20.0, np.finfo(np.float32).smallest_subnormal, float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float32)
    x = np.concatenate([ordinary, edges])
    return [np.tanh(x), np.tanh(x[::2]), np.tanh(x[::-1]), np.tanh(x, out=x)]


def _arctan2_f32_probe() -> list[np.ndarray]:
    """Probe the float32 arctan2 loop on ordinary, extreme, special, strided, broadcast, and in-place inputs.

    Avoids pairs whose ratio underflows float32 or contains signalling NaNs so
    install() raises no floating-point flags under `np.errstate`.

    Returns:
        The results of `np.arctan2(y, x)`, `np.arctan2(y[:n_even:2], x[1:n_even:2])`,
        `np.arctan2(y[::-1], np.float32(1.0))`, and `np.arctan2(y, x, out=y)`.
    """
    rng = np.random.default_rng(PROBE_UNARY_SEED + 14)
    y = rng.standard_normal(PROBE_UNARY_N).astype(np.float32)
    x = rng.standard_normal(PROBE_UNARY_N).astype(np.float32)
    specials = np.array([0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan")], dtype=np.float32)
    sy = np.repeat(specials, len(specials))
    sx = np.tile(specials, len(specials))
    y = np.concatenate([y, sy])
    x = np.concatenate([x, sx])
    n_even = len(y) - (len(y) % 2)
    return [np.arctan2(y, x), np.arctan2(y[:n_even:2], x[1:n_even:2]), np.arctan2(y[::-1], np.float32(1.0)),
            np.arctan2(y, x, out=y)]


def _pow_int_probe() -> list[np.ndarray]:
    """Probe `pow_int_inexact_f64` on integer exponents, strided views, and in-place calls.

    Stays clear of overflow, underflow, divide-by-zero, and invalid flags so
    `install(inexact=True)` is clean under any `np.errstate`.

    Returns:
        Results of `x ** 3`, `np.power(x, 7)`, `x ** -3`, `np.power(x[::2], 4)`,
        and `np.power(x, 3, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_POWER_SEED)
    signs = rng.choice(np.array([-1.0, 1.0]), PROBE_UNARY_N)
    ordinary = signs * rng.uniform(0.25, 10.0, PROBE_UNARY_N)
    edges = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.0 + 2**-52, float("nan")], dtype=np.float64)
    x = np.concatenate([ordinary, edges])
    return [x**3, np.power(x, 7), x**-3, np.power(x[::2], 4), np.power(x, 3, out=x)]


def _pow_probe() -> list[np.ndarray]:
    """Probe `pow_inexact_f64` on scalar fractional, array, strided, broadcast, and in-place calls.

    Stays clear of overflow, underflow, divide-by-zero, and invalid flags so
    `install(inexact=True)` is clean under any `np.errstate`.

    Returns:
        Results of `x ** 2.4`, `np.power(x, y)`, `np.power(x[::2], y[::2])`,
        `np.power(x[::-1], 2.4)`, and `np.power(x, y, out=x)`, in that order.
    """
    rng = np.random.default_rng(PROBE_POWER_SEED + 1)
    x_pos = rng.uniform(0.05, 100.0, PROBE_UNARY_N)
    y_pos = rng.uniform(-2.5, 2.5, PROBE_UNARY_N)
    x_edge = np.array([-2.0, -2.0, 0.0, 1.0, 0.5, 2.0, 1.0 + 2**-20, float("nan")], dtype=np.float64)
    y_edge = np.array([3.0, 2.0, 2.5, 1e10, 2.4, 20.0, 1000.0, 2.4], dtype=np.float64)
    x = np.concatenate([x_pos, x_edge])
    y = np.concatenate([y_pos, y_edge])
    return [x_pos**2.4, np.power(x, y), np.power(x[::2], y[::2]), np.power(x_pos[::-1], 2.4), np.power(x, y, out=x)]


def _fft_c2c_probe(fn: Callable) -> list[np.ndarray]:
    """Probe `np.fft.fft` or `np.fft.ifft` on 1D power-of-two `complex128` and `float64` calls.

    Args:
        fn: `np.fft.fft` or `np.fft.ifft`.

    Returns:
        List of transform outputs covering 1D lengths in PROBE_FFT_SIZES, all
        three `norm` modes, a `float64` real input, `n=` pad/truncate calls,
        a `(1, n)` call, a `(n, 1)` `axis=0` call, and an explicit `out=` buffer.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED)
    results: list[np.ndarray] = []
    for n in PROBE_FFT_SIZES:
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        for norm in ("backward", "ortho", "forward"):
            results.append(fn(x, norm=norm))
    xr = rng.standard_normal(PROBE_FFT_SIZES[1])
    results.append(fn(xr))
    results.append(fn(xr, n=PROBE_FFT_TRUNC_N))
    results.append(fn(xr, n=PROBE_FFT_PAD_N))
    x1 = rng.standard_normal((1, PROBE_FFT_SIZES[1])) + 1j * rng.standard_normal((1, PROBE_FFT_SIZES[1]))
    results.append(fn(x1, axis=-1))
    x_col = rng.standard_normal((PROBE_FFT_SIZES[1], 1)) + 1j * rng.standard_normal((PROBE_FFT_SIZES[1], 1))
    results.append(fn(x_col, axis=0, norm="forward"))
    out = np.empty_like(x1)
    results.append(fn(x1, out=out))
    return results


def _fft_cols_probe(fn: Callable) -> list[np.ndarray]:
    """Probe batched non-last-axis `np.fft.fft` or `np.fft.ifft` served by `fft_cols_inexact_c128`.

    Args:
        fn: `np.fft.fft` or `np.fft.ifft`.

    Returns:
        List of batched `axis=0` 2D transform outputs (both `complex128` and
        `float64`, with `norm='ortho'` and `out=`).
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 3)
    rows = PROBE_FFT_SIZES[1]
    x = rng.standard_normal((rows, PROBE_FFT_COLS)) + 1j * rng.standard_normal((rows, PROBE_FFT_COLS))
    xr = rng.standard_normal((rows, PROBE_FFT_COLS))
    out = np.empty_like(x)
    return [fn(x, axis=0, norm="ortho"), fn(xr, axis=0), fn(x, axis=0, out=out)]


def _fft_smooth_probe(fn: Callable) -> list[np.ndarray]:
    """Probe smooth 2-3-5 composite `np.fft.fft` or `np.fft.ifft` calls.

    Args:
        fn: `np.fft.fft` or `np.fft.ifft`.

    Returns:
        List of `complex128` outputs over PROBE_FFT_SMOOTH_SIZES.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 4)
    results: list[np.ndarray] = []
    for n in PROBE_FFT_SMOOTH_SIZES:
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        for norm in ("backward", "ortho"):
            results.append(fn(x, norm=norm))
    return results


def _fft_c64_probe(fn: Callable) -> list[np.ndarray]:
    """Probe single-precision `np.fft.fft` or `np.fft.ifft` on `complex64` and `float32`.

    Args:
        fn: `np.fft.fft` or `np.fft.ifft`.

    Returns:
        List of `complex64` outputs over PROBE_FFT_SIZES.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 5)
    results: list[np.ndarray] = []
    for n in PROBE_FFT_SIZES:
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
        for norm in ("backward", "ortho"):
            results.append(fn(x, norm=norm))
    xf = rng.standard_normal(PROBE_FFT_SIZES[1]).astype(np.float32)
    results.append(fn(xf, n=PROBE_FFT_TRUNC_N))
    return results


def _rfft_probe() -> list[np.ndarray]:
    """Probe `np.fft.rfft` across power-of-two lengths, norms, `n=`, and explicit `out=`.

    Returns:
        List of `complex128` half-spectrum outputs.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 1)
    results: list[np.ndarray] = []
    for n in PROBE_FFT_SIZES:
        x = rng.standard_normal(n)
        for norm in ("backward", "ortho", "forward"):
            results.append(np.fft.rfft(x, norm=norm))
    x1 = rng.standard_normal(PROBE_FFT_SIZES[1])
    out = np.empty(PROBE_FFT_SIZES[1] // 2 + 1, dtype=np.complex128)
    results.append(np.fft.rfft(x1, out=out))
    results.append(np.fft.rfft(x1, n=PROBE_FFT_TRUNC_N))
    results.append(np.fft.rfft(rng.standard_normal(PROBE_FFT_TRUNC_N), n=PROBE_FFT_PAD_N))
    return results


def _rfft_smooth_probe() -> list[np.ndarray]:
    """Probe even smooth 2-3-5 `np.fft.rfft` lengths.

    Returns:
        List of `complex128` half-spectrum outputs over PROBE_FFT_SMOOTH_SIZES.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 6)
    return [np.fft.rfft(rng.standard_normal(n)) for n in PROBE_FFT_SMOOTH_SIZES]


def _rfft_f32_probe() -> list[np.ndarray]:
    """Probe power-of-two `float32` `np.fft.rfft`.

    Returns:
        List of `complex64` half-spectrum outputs over PROBE_FFT_SIZES.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 7)
    return [np.fft.rfft(rng.standard_normal(n).astype(np.float32)) for n in PROBE_FFT_SIZES]


def _irfft_probe() -> list[np.ndarray]:
    """Probe `np.fft.irfft` across power-of-two lengths, norms, `n=`, and explicit `out=`.

    Returns:
        List of `float64` inverse real-FFT outputs.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 2)
    results: list[np.ndarray] = []
    for n in PROBE_FFT_SIZES:
        m = n // 2 + 1
        x = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        for norm in ("backward", "ortho", "forward"):
            results.append(np.fft.irfft(x, norm=norm))
    m1 = PROBE_FFT_SIZES[1] // 2 + 1
    x1 = rng.standard_normal(m1) + 1j * rng.standard_normal(m1)
    out = np.empty(PROBE_FFT_SIZES[1], dtype=np.float64)
    results.append(np.fft.irfft(x1, out=out))
    results.append(np.fft.irfft(x1, n=PROBE_FFT_TRUNC_N))
    results.append(np.fft.irfft(x1[: PROBE_FFT_TRUNC_N // 2 + 1], n=PROBE_FFT_PAD_N))
    return results


def _irfft_smooth_probe() -> list[np.ndarray]:
    """Probe even smooth 2-3-5 `np.fft.irfft` lengths.

    Returns:
        List of `float64` outputs over PROBE_FFT_SMOOTH_SIZES.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 8)
    results: list[np.ndarray] = []
    for n in PROBE_FFT_SMOOTH_SIZES:
        m = n // 2 + 1
        results.append(np.fft.irfft(rng.standard_normal(m) + 1j * rng.standard_normal(m), n=n))
    return results


def _irfft_c64_probe() -> list[np.ndarray]:
    """Probe power-of-two `complex64` `np.fft.irfft`.

    Returns:
        List of `float32` outputs over PROBE_FFT_SIZES.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 9)
    results: list[np.ndarray] = []
    for n in PROBE_FFT_SIZES:
        m = n // 2 + 1
        x = (rng.standard_normal(m) + 1j * rng.standard_normal(m)).astype(np.complex64)
        results.append(np.fft.irfft(x))
    return results


def _rfft_cols_probe() -> list[np.ndarray]:
    """Probe non-last-axis `np.fft.rfft` on even and odd column counts.

    Returns:
        List of `complex128` half-spectrum arrays along `axis=0`.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 10)
    rows = PROBE_FFT_SIZES[1]
    x_even = rng.standard_normal((rows, PROBE_FFT_COLS))
    x_odd = rng.standard_normal((rows, PROBE_FFT_ODD_COLS))
    return [np.fft.rfft(x_even, axis=0, norm="ortho"), np.fft.rfft(x_odd, axis=0)]


def _irfft_cols_probe() -> list[np.ndarray]:
    """Probe non-last-axis `np.fft.irfft` on even and odd column counts.

    Returns:
        List of `float64` inverse real-FFT arrays along `axis=0`.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 11)
    m = PROBE_FFT_SIZES[1] // 2 + 1
    x_even = rng.standard_normal((m, PROBE_FFT_COLS)) + 1j * rng.standard_normal((m, PROBE_FFT_COLS))
    x_odd = rng.standard_normal((m, PROBE_FFT_ODD_COLS)) + 1j * rng.standard_normal((m, PROBE_FFT_ODD_COLS))
    return [np.fft.irfft(x_even, axis=0, norm="ortho"), np.fft.irfft(x_odd, axis=0)]


def _fft2_c2c_probe(fn: Callable) -> list[np.ndarray]:
    """Probe 2D `np.fft.fft2` or `np.fft.ifft2` on `complex128` and `float64`.

    Args:
        fn: `np.fft.fft2` or `np.fft.ifft2`.

    Returns:
        List of `complex128` 2D outputs across pow2, smooth, real, and `norm='ortho'`.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 12)
    results: list[np.ndarray] = []
    for shape in PROBE_FFT2_SHAPES:
        x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        results.append(fn(x))
        results.append(fn(x, norm="ortho"))
    xr = rng.standard_normal(PROBE_FFT2_SHAPES[0])
    results.append(fn(xr))
    if ON_X86_64:
        xs = rng.standard_normal(PROBE_FFT2_SMOOTH_SHAPE) + 1j * rng.standard_normal(PROBE_FFT2_SMOOTH_SHAPE)
        results.append(fn(xs))
    return results


def _fft2_c64_probe(fn: Callable) -> list[np.ndarray]:
    """Probe 2D `np.fft.fft2` or `np.fft.ifft2` on `complex64` and `float32`.

    Args:
        fn: `np.fft.fft2` or `np.fft.ifft2`.

    Returns:
        List of `complex64` 2D outputs.
    """
    rng = np.random.default_rng(PROBE_FFT_SEED + 13)
    shape = PROBE_FFT2_SHAPES[0]
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    xr = rng.standard_normal(shape).astype(np.float32)
    return [fn(x), fn(x, norm="ortho"), fn(xr)]


def _rfft2_f64_probe() -> list[np.ndarray]:
    """Probe 2D `np.fft.rfft2` on `float64` pow2 (and smooth on x86-64) shapes."""
    rng = np.random.default_rng(PROBE_FFT_SEED + 14)
    results = [np.fft.rfft2(rng.standard_normal(s), norm="ortho") for s in PROBE_FFT2_SHAPES]
    if ON_X86_64:
        results.append(np.fft.rfft2(rng.standard_normal(PROBE_FFT2_SMOOTH_SHAPE)))
    return results


def _rfft2_f32_probe() -> list[np.ndarray]:
    """Probe 2D `np.fft.rfft2` on `float32` pow2 shapes."""
    rng = np.random.default_rng(PROBE_FFT_SEED + 15)
    return [np.fft.rfft2(rng.standard_normal(s).astype(np.float32)) for s in PROBE_FFT2_SHAPES]


def _irfft2_c128_probe() -> list[np.ndarray]:
    """Probe 2D `np.fft.irfft2` on `complex128` pow2 (and smooth on x86-64) shapes."""
    rng = np.random.default_rng(PROBE_FFT_SEED + 16)
    results: list[np.ndarray] = []
    shapes = (*PROBE_FFT2_SHAPES, PROBE_FFT2_SMOOTH_SHAPE) if ON_X86_64 else PROBE_FFT2_SHAPES
    for r, c in shapes:
        m = c // 2 + 1
        x = rng.standard_normal((r, m)) + 1j * rng.standard_normal((r, m))
        results.append(np.fft.irfft2(x, s=(r, c), norm="ortho"))
    return results


def _irfft2_c64_probe() -> list[np.ndarray]:
    """Probe 2D `np.fft.irfft2` on `complex64` pow2 shapes."""
    rng = np.random.default_rng(PROBE_FFT_SEED + 17)
    results: list[np.ndarray] = []
    for r, c in PROBE_FFT2_SHAPES:
        m = c // 2 + 1
        x = (rng.standard_normal((r, m)) + 1j * rng.standard_normal((r, m))).astype(np.complex64)
        results.append(np.fft.irfft2(x, s=(r, c)))
    return results


def _clip_i64_with(clip: Callable[[np.ndarray, int, int], np.ndarray]) -> np.ndarray:
    """Probe the int64 path of a clip hook: SMALL_PROBE_N values around zero clamped to PROBE_INT_BOUNDS.

    Args:
        clip: Clips its first argument to the bounds given by the other two.

    Returns:
        The clipped array.
    """
    x = np.arange(SMALL_PROBE_N, dtype=np.int64) - SMALL_PROBE_N // 2
    lo, hi = PROBE_INT_BOUNDS
    return clip(x, lo, hi)


def _round_with(round_: Callable[[np.ndarray, int], np.ndarray]) -> tuple[np.ndarray, list]:
    """Probe a round hook: SMALL_PROBE_N multiples of PROBE_ROUND_STEP rounded to PROBE_DECIMALS decimals.

    The multiples meet ties, which go to the even neighbour, and the small
    negative ones round to -0.0. Each value is also rounded alone, as an
    np.float64 and as a zero-dimensional array.

    Args:
        round_: Rounds its first argument to the number of decimals given by
            the second.

    Returns:
        The rounded array, and the list of the values rounded alone.
    """
    scale = 10.0 ** PROBE_DECIMALS
    x = (np.arange(SMALL_PROBE_N) - SMALL_PROBE_N // 2) * PROBE_ROUND_STEP / scale
    alone = [round_(number, PROBE_DECIMALS) for v in x for number in (v, np.array(v))]
    return round_(x, PROBE_DECIMALS), alone


def _round_method(x: np.ndarray, decimals: int) -> np.ndarray:
    """Return `x.round(decimals)`."""
    return x.round(decimals)


def _median() -> list:
    """Probe the function hook: `np.median(x)` on the halves of 1 to n, short and long.

    SMALL_PROBE_N and SMALL_PROBE_N - 1 halves, in descending order, reach
    the loop that sorts a copy. PROBE_N and PROBE_N - 1, shuffled by
    PROBE_SORT_STEP (which has no factor in common with either), reach the
    selection by bits that serves longer arrays; an array in order would be
    answered from its middle places without it. The even counts are asked
    as `np.median(x, axis=None)`. The even count's median is the mean of its
    two middle elements and the odd count's its middle element, so a loop
    that took the wrong element, or did not order them, fails.

    Returns:
        The four medians.
    """
    answers = []
    for n in (SMALL_PROBE_N, SMALL_PROBE_N - 1, PROBE_N, PROBE_N - 1):
        order = np.arange(n, 0, -1) if n <= SMALL_PROBE_N else np.arange(n) * PROBE_SORT_STEP % n + 1
        x = order * 0.5
        answers.append(np.median(x, axis=None) if n % 2 == 0 else np.median(x))
    return answers


def _median_f32() -> list:
    """Probe `np.median` on float32 arrays (short sort and large bit-radix selection)."""
    answers = []
    for n in (SMALL_PROBE_N, SMALL_PROBE_N - 1, PROBE_N, PROBE_N - 1):
        order = np.arange(n, 0, -1) if n <= SMALL_PROBE_N else np.arange(n) * PROBE_SORT_STEP % n + 1
        x = (order * 0.5).astype(np.float32)
        answers.append(np.median(x, axis=None) if n % 2 == 0 else np.median(x))
    return answers


def _nan_values() -> np.ndarray:
    """Return the array the nanmean, nanvar and nanstd probes reduce: _sum_float's float64 values with NaNs.

    Every PROBE_NAN_EVERY-th element is a NaN, so the NaNs fall on both
    sides of the boundaries of NumPy's blocks of 8 and 128 elements. The mean
    and the variance in NumPy's order, with zeros added in the NaNs' places,
    differ from those of a sum that skips the NaNs' places, adds one element
    after another, splits at n / 2 not rounded to a multiple of 8 or has
    leaves of 256 elements, so a kernel that adds in any of those orders fails.
    """
    steps = (np.arange(PROBE_SUM_N) * PROBE_SORT_STEP) % PROBE_SUM_N - PROBE_SUM_N // 2
    x = steps / PROBE_SUM_DIVISOR + PROBE_SUM_OFFSET
    x[::PROBE_NAN_EVERY] = np.nan
    return x


def _nanmean() -> list:
    """Probe the function hook: `np.nanmean(x)` and `np.nanmean(x, axis=0)` on _nan_values.

    Returns:
        The two means.
    """
    x = _nan_values()
    return [np.nanmean(x), np.nanmean(x, axis=0)]


def _nanvar(call: Callable) -> list:
    """Probe the function hook of `np.nanvar` or `np.nanstd`: on _nan_values, with ddof 0 and 1.

    Args:
        call: np.nanvar or np.nanstd.

    Returns:
        The two results.
    """
    x = _nan_values()
    return [call(x), call(x, ddof=1)]


# Index of the NaN the nanargmax probe places before its largest element,
# which is at SMALL_PROBE_INDEX: np.argmax would answer this index.
PROBE_NAN_INDEX = 3
# Shape of the matrix the mean and flatnonzero probes reshape their first
# PROBE_N elements into: PROBE_ROWS rows.
PROBE_MATRIX_SHAPE = (PROBE_ROWS, PROBE_N // PROBE_ROWS)
# The sequences the ix_ probe builds its open mesh from: a list of Python
# ints out of order, a tuple, and a one-dimensional int32 array.
PROBE_IX_LIST = [5, 0, 3, 3, 1]
PROBE_IX_TUPLE = (2, 4)
PROBE_IX_ARRAY_N = 3


def _nanargmax(dtype: type) -> list:
    """Probe the function hook: `np.nanargmax(x)` on a short array, alone and after a NaN.

    The first array has its largest element at SMALL_PROBE_INDEX and again
    after it, so the first of two equal largest must win. The second has a
    NaN before it as well: NumPy answers SMALL_PROBE_INDEX, where np.argmax
    would answer the NaN's index, so a hook that took the call fails.

    Args:
        dtype: np.float32 or np.float64.

    Returns:
        The two indices.
    """
    x = _marked(dtype, SMALL_PROBE_N, SMALL_PROBE_INDEX, 1.0)
    x[-1] = 1.0
    gapped = x.copy()
    gapped[PROBE_NAN_INDEX] = np.nan
    return [np.nanargmax(x), np.nanargmax(gapped)]


def _mean() -> list:
    """Probe the function hook: `np.mean(x)` on floats whose sum depends on the order of the additions.

    The values are _sum_float's, whole and as a matrix of their first
    PROBE_N, which NumPy sums as one run of its buffer.

    Returns:
        The two means.
    """
    steps = (np.arange(PROBE_SUM_N) * PROBE_SORT_STEP) % PROBE_SUM_N - PROBE_SUM_N // 2
    x = steps / PROBE_SUM_DIVISOR + PROBE_SUM_OFFSET
    return [np.mean(x), np.mean(x[:PROBE_N].reshape(PROBE_MATRIX_SHAPE))]


def _flatnonzero() -> list:
    """Probe the function hook: `np.flatnonzero(mask)` on the stride mask, flat and as a matrix.

    Returns:
        The two index arrays.
    """
    mask = _stride_mask()
    return [np.flatnonzero(mask), np.flatnonzero(mask.reshape(PROBE_MATRIX_SHAPE))]


def _ix() -> list:
    """Probe the function hook: `np.ix_` of a list, a tuple and an int32 array.

    The answer carries each array's strides and whether it is a view, which
    a caller can see and `describe` does not compare.

    Returns:
        The tuple of arrays, their strides, and whether each has a base.
    """
    mesh = np.ix_(PROBE_IX_LIST, PROBE_IX_TUPLE, np.arange(PROBE_IX_ARRAY_N, dtype=np.int32))
    return [mesh, [a.strides for a in mesh], [a.base is not None for a in mesh]]


# The quantiles the quantile probes ask for, as fractions: a single one, and
# the deciles and both ends, which fall in many digits of the selection.
PROBE_QUANTILE = 0.3
PROBE_QUANTILES = tuple(i / 10 for i in range(11))
# The percentile probes' percentages: a single whole number, which NumPy
# divides by 100, and quartiles beside the ends.
PROBE_PERCENTILE = 50
PROBE_PERCENTILES = (0, 25, 50, 75, 100)
# Every how many elements the probe of bottleneck's nanmedian holds a NaN.
PROBE_NANMEDIAN_NAN_EVERY = 7


def _shuffled_halves(n: int) -> np.ndarray:
    """Return the halves of 1 to n, shuffled by PROBE_SORT_STEP, which has no factor in common with PROBE_N or PROBE_N - 1.

    Args:
        n: Element count.

    Returns:
        A float64 array of `n` distinct elements, in no order, so that the
        selection by bits serves it rather than the shortcut for an array in
        order.
    """
    return (np.arange(n) * PROBE_SORT_STEP % n + 1) * 0.5


def _quantile() -> list:
    """Probe the function hook: `np.quantile` of shuffled halves, one quantile and the deciles.

    One quantile of PROBE_N elements, and the deciles and both ends of
    PROBE_N - 1, which lie between two elements, so a call that took the
    wrong neighbour or did not interpolate as NumPy's `_lerp` does fails.

    Returns:
        The two results.
    """
    return [np.quantile(_shuffled_halves(PROBE_N), PROBE_QUANTILE),
            np.quantile(_shuffled_halves(PROBE_N - 1), list(PROBE_QUANTILES))]


def _quantile_f32() -> list:
    """Probe `np.quantile` on float32 covering weak_q, np.float64, float64 list, int list, and float32 q array."""
    x = _shuffled_halves(PROBE_N).astype(np.float32)
    x_odd = _shuffled_halves(PROBE_N - 1).astype(np.float32)
    return [
        np.quantile(x, PROBE_QUANTILE),
        np.quantile(x_odd, np.float64(PROBE_QUANTILE)),
        np.quantile(x_odd, list(PROBE_QUANTILES)),
        np.quantile(x, [0, 1]),
        np.quantile(x_odd, np.array(PROBE_QUANTILES, dtype=np.float32)),
    ]


def _percentile() -> list:
    """Probe the function hook: `np.percentile` of shuffled halves, a whole percentage and quartiles.

    Returns:
        The two results.
    """
    return [np.percentile(_shuffled_halves(PROBE_N), PROBE_PERCENTILE),
            np.percentile(_shuffled_halves(PROBE_N - 1), list(PROBE_PERCENTILES))]


def _percentile_f32() -> list:
    """Probe `np.percentile` on float32 covering weak_q, np.float64, int list, and float32 q array."""
    x = _shuffled_halves(PROBE_N).astype(np.float32)
    x_odd = _shuffled_halves(PROBE_N - 1).astype(np.float32)
    return [
        np.percentile(x, PROBE_PERCENTILE),
        np.percentile(np.arange(49, dtype=np.float32), 30.0),
        np.percentile(x_odd, np.float64(30.0)),
        np.percentile(x_odd, list(PROBE_PERCENTILES)),
        np.percentile(x_odd, np.array(PROBE_PERCENTILES, dtype=np.float32)),
    ]


def _bn_nanmedian() -> list:
    """Probe the bottleneck hook: `bn.nanmedian` of shuffled halves, even and odd, and with NaNs.

    bottleneck is in sys.modules when this runs. The array with a NaN every
    PROBE_NANMEDIAN_NAN_EVERY elements reaches the selection over the numbers
    alone, which a NaN counted among them would move off the middle.

    Returns:
        The three medians, Python floats.
    """
    nanmedian = sys.modules[BOTTLENECK_MODULE].nanmedian
    gapped = _shuffled_halves(PROBE_N)
    gapped[::PROBE_NANMEDIAN_NAN_EVERY] = np.nan
    return [nanmedian(_shuffled_halves(PROBE_N)), nanmedian(_shuffled_halves(PROBE_N - 1), axis=None),
            nanmedian(gapped)]


def _stride_mask() -> np.ndarray:
    """Return a boolean mask that is True at every PROBE_STRIDE-th position."""
    return np.arange(PROBE_N) % PROBE_STRIDE == 0


def _selection_values(dtype: type) -> np.ndarray:
    """Return the array the selection and masked-assignment probes work on: 0 to PROBE_N - 1, with -0.0 first.

    The first PROBE_STRIDE elements are set to -0.0, which is a negative zero
    in a float type and a plain zero in any other. The stride mask selects
    the first of them and not the others, so a kernel that lost the sign of
    a zero it moved, or of one it should have left, fails.

    Args:
        dtype: Element type of the array.

    Returns:
        A new array of PROBE_N elements.
    """
    x = np.arange(PROBE_N).astype(dtype)
    x[:PROBE_STRIDE] = -0.0
    return x


def _compress(dtype: type) -> np.ndarray:
    """Probe the indexing hook: `x[mask]`."""
    return _selection_values(dtype)[_stride_mask()]


def _compress_function(dtype: type, function: Callable) -> np.ndarray:
    """Probe a function hook: `np.compress(mask, x)` or `np.extract(mask, x)`.

    Args:
        dtype: Element type of the probe array.
        function: `np.compress` or `np.extract`; both take the mask first.

    Returns:
        What the function returned.
    """
    return function(_stride_mask(), _selection_values(dtype))


def _assign(x: np.ndarray, mask: np.ndarray, fill: object) -> None:
    """Run `x[mask] = fill`."""
    x[mask] = fill


def _putmask(x: np.ndarray, mask: np.ndarray, fill: object) -> None:
    """Run `np.putmask(x, mask, fill)`."""
    np.putmask(x, mask, fill)


def _copyto(x: np.ndarray, mask: np.ndarray, fill: object) -> None:
    """Run `np.copyto(x, fill, where=mask)`."""
    np.copyto(x, fill, where=mask)


def _maskfill(assign: Callable[[np.ndarray, np.ndarray, object], None], dtype: type = np.float64,
              fill: object = PROBE_FILL) -> np.ndarray:
    """Probe a masked assignment: `x[mask] = value` or one of its function forms.

    Args:
        assign: Sets the elements of its first argument where its second is
            True to its third, in place.
        dtype: Element type of the probe array.
        fill: The value written, of a kind the binding takes for `dtype`.

    Returns:
        The array afterwards.
    """
    x = _selection_values(dtype)
    assign(x, _stride_mask(), fill)
    return x


def _scatter_positions() -> np.ndarray:
    """Return the np.intp positions the scatter probes write: each of the first PROBE_N // 2 twice, out of order."""
    return np.arange(PROBE_N, dtype=np.intp) * PROBE_SCATTER_STEP % (PROBE_N // 2)


def _assign_at(x: np.ndarray, positions: np.ndarray, value: object) -> None:
    """Run `x[positions] = value`."""
    x[positions] = value


def _put(x: np.ndarray, positions: np.ndarray, value: object) -> None:
    """Run `np.put(x, positions, value)`."""
    np.put(x, positions, value)


def _scatter(assign: Callable[[np.ndarray, np.ndarray, object], None], dtype: type = np.float64,
             fill: object = None) -> np.ndarray:
    """Probe a write through an integer index: `x[idx] = v` or `np.put(x, idx, v)`.

    The values are the selection probes' array back to front, all different
    and with -0.0 last, so a loop that kept the first of two writes to one
    position, or lost the sign of a zero, fails.

    Args:
        assign: Writes its third argument into its first at the positions in
            its second, in place.
        dtype: Element type of the target and of the values.
        fill: A scalar to write instead of the array of values, of a kind the
            binding takes for `dtype`; None writes the array.

    Returns:
        The target afterwards.
    """
    x = _selection_values(dtype)
    value = _selection_values(dtype)[::-1].copy() if fill is None else fill
    assign(x, _scatter_positions(), value)
    return x


def _nonzero_method(mask: np.ndarray) -> tuple:
    """Return `mask.nonzero()`."""
    return mask.nonzero()


def _nonzero(function: Callable[[np.ndarray], tuple]) -> tuple:
    """Probe `mask.nonzero()` or `np.where(mask)` on the stride mask.

    Args:
        function: Takes the mask and returns NumPy's tuple of index arrays.

    Returns:
        What the function returned.
    """
    return function(_stride_mask())


def _nonzero_2d(function: Callable[[np.ndarray], tuple]) -> tuple:
    """Probe `mask.nonzero()` or `np.where(mask)` on a boolean matrix: the stride mask in PROBE_ROWS rows.

    Args:
        function: Takes the mask and returns NumPy's tuple of index arrays.

    Returns:
        What the function returned.
    """
    return function(_stride_mask().reshape(PROBE_ROWS, -1))


def _where(dtype: type = np.float64) -> np.ndarray:
    """Probe the function hook: `np.where(mask, a, b)`, with a mask True at every PROBE_STRIDE-th position.

    The two arrays differ at every position, so an element taken from the
    wrong one fails the probe. The first element of `a`, which is taken, and
    the second of `b`, which is taken too, are -0.0.

    Args:
        dtype: Element type of `a` and `b`: np.float64 or np.float32.

    Returns:
        What the call returned.
    """
    a = np.arange(PROBE_N, dtype=dtype)
    b = -a - 1.0
    a[0] = -0.0
    b[1] = -0.0
    return np.where(_stride_mask(), a, b)


def _cumsum(dtype: type) -> np.ndarray:
    """Probe the method hook: `x.cumsum()` on ones, whose running sum is exact in every type."""
    return np.ones(PROBE_N, dtype).cumsum()


def _cumsum_bool() -> np.ndarray:
    """Probe the method hook: `mask.cumsum()` on a mask that is True at every PROBE_STRIDE-th position."""
    return _stride_mask().cumsum()


def _running_max_probe() -> list[float]:
    """Return the values of the running-maximum probes, as Python floats.

    0, 1, -2, 3, -4, ...: the odd elements are each a new maximum and the even
    ones never are, so a kernel that kept the wrong one fails. Every value is
    a whole number below 2^53, exact in both int64 and float64.
    """
    return [float(i if i % 2 else -i) for i in range(PROBE_N)]


def _cummax(ufunc: np.ufunc) -> np.ndarray:
    """Probe the ufunc method hook: `ufunc.accumulate(x)` on int64, for np.maximum or np.fmax.

    Args:
        ufunc: `np.maximum` or `np.fmax`; on integers both are the running maximum.

    Returns:
        What the call returned.
    """
    return ufunc.accumulate(np.array(_running_max_probe(), np.int64))


def _cumfmax() -> np.ndarray:
    """Probe the ufunc method hook: `np.fmax.accumulate(x)` on float64 with a NaN at every PROBE_STRIDE-th position after the first.

    A kernel that let a NaN through, or that NumPy's NaN-propagating
    `np.maximum` answered, fails.
    """
    values = _running_max_probe()
    for i in range(PROBE_STRIDE, PROBE_N, PROBE_STRIDE):
        values[i] = float("nan")
    return np.fmax.accumulate(np.array(values, np.float64))


def _cummax_f64() -> np.ndarray:
    """Probe the ufunc method hook: `np.maximum.accumulate(x)` on float64 with one NaN, in the middle.

    The output is the running maximum before the NaN and the NaN from it on.
    A kernel that skipped the NaN, as `np.fmax` does, or let the running
    maximum through after it, fails.
    """
    values = _running_max_probe()
    values[PROBE_N // 2] = float("nan")
    return np.maximum.accumulate(np.array(values, np.float64))


def _rows_probe(call: Callable[[np.ndarray], np.ndarray], values: list[float]) -> np.ndarray:
    """Probe a row loop: an accumulation along the first axis of a PROBE_ROWS-row float64 matrix.

    Args:
        call: Makes the NumPy call on the matrix.
        values: The matrix's elements in C order.

    Returns:
        What the call returned.
    """
    return call(np.array(values, np.float64).reshape(PROBE_ROWS, -1))


def _rows_cumsum(call: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Probe the row loop of np.add: `call` sums the running-maximum probe values down the columns, exactly."""
    return _rows_probe(call, _running_max_probe())


def _rows_cumprod() -> np.ndarray:
    """Probe the row loop of np.multiply: `m.cumprod(axis=0)` on whole numbers 1 to PROBE_FACTOR, exactly."""
    values = [float(1 + i % PROBE_FACTOR) for i in range(PROBE_N)]
    return _rows_probe(lambda m: m.cumprod(axis=0), values)


def _rows_cummax() -> np.ndarray:
    """Probe the row loop of np.maximum: `np.maximum.accumulate(m)` on the running-maximum probe values."""
    return _rows_probe(np.maximum.accumulate, _running_max_probe())


def _rows_cumfmax() -> np.ndarray:
    """Probe the row loop of np.fmax: `np.fmax.accumulate(m)` with a NaN at every PROBE_STRIDE-th element after the first row.

    The first row holds numbers, so no result is a NaN; a loop that let a NaN
    through, or propagated it as np.maximum does, fails.
    """
    values = _running_max_probe()
    cols = PROBE_N // PROBE_ROWS
    for i in range(cols, PROBE_N, PROBE_STRIDE):
        values[i] = float("nan")
    return _rows_probe(np.fmax.accumulate, values)


def _reduceat(ufunc: np.ufunc, dtype: type) -> np.ndarray:
    """Probe the ufunc method hook: `ufunc.reduceat(x, starts)`, in runs of PROBE_RUN.

    The values are those of the running-maximum probes, with a NaN at every
    PROBE_STRIDE-th position for `np.fmax` and `np.fmin`, where every run
    still holds numbers, so no result is a NaN; and at every
    PROBE_PROPAGATING_NAN_STRIDE-th for `np.maximum` and `np.minimum`, where
    a run that holds one gives a NaN and the others a number (on ARM64 only:
    on x86-64 such a call is NumPy's, and their probe holds no NaN). The last start is repeated, which
    gives the first of the two the single element at that start, as NumPy
    does when a start is not below the next. A kernel that handled a NaN the
    other ufunc's way, took the wrong one of maximum and minimum, or reduced
    the wrong elements, fails.

    Args:
        ufunc: `np.fmax`, `np.fmin`, `np.maximum` or `np.minimum`.
        dtype: `np.float64`, or `np.float32` for `np.fmax` and `np.fmin`.
            Every probe value is exact in both.

    Returns:
        What the call returned.
    """
    values = _running_max_probe()
    propagating = ufunc in (np.maximum, np.minimum)
    # On x86-64 the binding leaves np.maximum and np.minimum on an array with
    # a NaN to NumPy, whose NaN there is its own (reduceat_declines_nan in
    # hook_method.c), so a NaN in their probe would be a call the kernel must
    # not take.
    if not (propagating and platform.machine() in X86_64_MACHINES):
        stride = PROBE_PROPAGATING_NAN_STRIDE if propagating else PROBE_STRIDE
        for i in range(stride, PROBE_N, stride):
            values[i] = float("nan")
    starts = list(range(0, PROBE_N, PROBE_RUN))
    starts.insert(-1, starts[-1])
    return ufunc.reduceat(np.array(values, dtype), np.array(starts, np.intp))


def _any_rows(reduce: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Probe an any(axis=1) hook on a boolean matrix of PROBE_COLS columns.

    Every PROBE_STRIDE-th row holds one True, at a column that moves from row
    to row; the others hold none. A kernel that reduced the wrong elements or
    along the wrong axis fails.

    Args:
        reduce: Takes the matrix and returns NumPy's `m.any(axis=1)` for it.

    Returns:
        What the call returned.
    """
    rows = PROBE_N // PROBE_COLS
    m = np.zeros((rows, PROBE_COLS), np.bool_)
    marked = np.arange(0, rows, PROBE_STRIDE)
    m[marked, marked % PROBE_COLS] = True
    return reduce(m)


def _any_method(m: np.ndarray) -> np.ndarray:
    """Return `m.any(axis=1)`."""
    return m.any(axis=1)


def _any_function(m: np.ndarray) -> np.ndarray:
    """Return `np.any(m, axis=1)`."""
    return np.any(m, axis=1)


def _any_cols(reduce: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Probe an any(axis=0) hook on a boolean matrix of PROBE_COLS columns.

    Every PROBE_STRIDE-th column holds one True, at a row that moves from
    column to column; the others hold none. The first of them is stored as
    the byte PROBE_TRUE_BYTE rather than 1, which NumPy takes as True and
    answers with a 1. A kernel that reduced the wrong elements or along the
    wrong axis, or that passed such a byte on, fails.

    Args:
        reduce: Takes the matrix and returns NumPy's `m.any(axis=0)` for it.

    Returns:
        What the call returned.
    """
    rows = PROBE_N // PROBE_COLS
    m = np.zeros((rows, PROBE_COLS), np.bool_)
    marked = np.arange(0, PROBE_COLS, PROBE_STRIDE)
    m[(marked * PROBE_STRIDE) % rows, marked] = True
    m.view(np.uint8)[0, 0] = PROBE_TRUE_BYTE
    return reduce(m)


def _any_cols_method(m: np.ndarray) -> np.ndarray:
    """Return `m.any(axis=0)`."""
    return m.any(axis=0)


def _any_cols_function(m: np.ndarray) -> np.ndarray:
    """Return `np.any(m, axis=0)`."""
    return np.any(m, axis=0)


def _astype() -> np.ndarray:
    """Probe the method hook: `x.astype(np.float32)` on bytes."""
    return np.full(PROBE_N, PROBE_BYTE, np.uint8).astype(np.float32)


def _astype_f64_f32() -> np.ndarray:
    """Probe the method hook: `x.astype(np.float32)` on float64 that rounds.

    The elements step by a third, so most lie between two float32 values and
    are rounded; the array also holds both zeros, both infinities and a NaN
    with a payload, whose bits a cast keeps.
    """
    x = np.arange(PROBE_N) / PROBE_CAST_DIVISOR
    x[:len(PROBE_CAST_SPECIALS)] = PROBE_CAST_SPECIALS
    x[PROBE_INDEX] = np.uint64(PROBE_CAST_NAN_BITS).view(np.float64)
    return x.astype(np.float32)


def _astype_i16_i64() -> np.ndarray:
    """Probe the method hook: `x.astype(np.int64)` on int16 of both signs, the extremes included."""
    x = (np.arange(PROBE_N) - PROBE_N // 2).astype(np.int16)
    x[:2] = np.iinfo(np.int16).min, np.iinfo(np.int16).max
    return x.astype(np.int64)


def _sum_i64(call: Callable[[np.ndarray], object]) -> object:
    """Probe `np.sum(x)` or `x.sum()` on int64 whose sum wraps around.

    Every element is a multiple of PROBE_SUM_I64_STEP modulo 2^64, so the
    running sum passes the ends of int64 many times, as NumPy's does silently.

    Args:
        call: Makes the call on the array.

    Returns:
        What the call returned.
    """
    return call((np.arange(PROBE_N, dtype=np.uint64) * np.uint64(PROBE_SUM_I64_STEP)).view(np.int64))


def _sum_method() -> np.generic:
    """Probe the method hook: `x.sum()` on bytes."""
    return np.full(PROBE_N, PROBE_BYTE, np.uint8).sum()


def _sum_function() -> np.generic:
    """Probe the function hook: `np.sum(x)` on bytes."""
    return np.sum(np.full(PROBE_N, PROBE_BYTE, np.uint8))


def _sum_float(dtype: type, call: Callable[[np.ndarray], object]) -> object:
    """Probe `np.sum(x)` or `x.sum()` on floats whose sum depends on the order of the additions.

    Args:
        dtype: np.float32 or np.float64.
        call: Makes the call on the array.

    Returns:
        What the call returned.
    """
    steps = (np.arange(PROBE_SUM_N) * PROBE_SORT_STEP) % PROBE_SUM_N - PROBE_SUM_N // 2
    return call((steps / PROBE_SUM_DIVISOR + PROBE_SUM_OFFSET).astype(dtype))


def _sum_method_of(x: np.ndarray) -> object:
    """Return `x.sum()`."""
    return x.sum()


def _sum_rows(dtype: type, call: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Probe `np.sum(m, axis=-1)` or `m.sum(axis=-1)` on short rows whose sums depend on the order of the additions.

    Row r is (1, h, h) with h half the spacing of the element type at 1, or
    all negative zeros when r is a multiple of PROBE_SUM_ROWS_ZEROS_EVERY.
    From the left, 1 + h rounds back to 1 twice and the row sums to 1;
    adding h + h first gives the next value above 1. NumPy's sum of negative
    zeros is +0.0, and a loop that started from -0.0 or from the first
    element would keep the sign.

    Args:
        dtype: np.float32 or np.float64.
        call: Makes the call on the matrix.

    Returns:
        What the call returned.
    """
    half_step = np.finfo(dtype).eps / 2
    row = np.array([1.0, half_step, half_step], dtype)
    m = np.tile(row, (PROBE_N // row.size, 1))
    m[::PROBE_SUM_ROWS_ZEROS_EVERY] = -0.0
    return call(m)


def _reduce_axis_matrix(dtype: type, seed: int = 41) -> np.ndarray:
    """Build a 2D matrix of mixed-magnitude floats for axis-reduction probes.

    Args:
        dtype: np.float32 or np.float64.
        seed: Random seed for reproducible probe values.

    Returns:
        A contiguous array of shape (17, 19) with finite values.
    """
    rng = np.random.default_rng(seed)
    exps = rng.integers(-6, 6, size=(17, 19))
    return (rng.standard_normal((17, 19)) * (2.0 ** exps)).astype(dtype)


def _mean_axis_probe(dtype: type, call: Callable[..., object]) -> list:
    """Probe mean across axis=0, axis=-1 (width > 7), and keepdims=True.

    Args:
        dtype: np.float32 or np.float64.
        call: Function or method wrapper accepting (m, axis=..., keepdims=...).

    Returns:
        List of reduction outputs covering inner == 1 and inner > 1.
    """
    m = _reduce_axis_matrix(dtype, seed=41)
    return [call(m, axis=0), call(m, axis=-1), call(m, axis=0, keepdims=True)]


def _var_std_axis_probe(dtype: type, call: Callable[..., object]) -> list:
    """Probe var or std across whole array, axis=0, axis=-1 (width > 7), ddof=1, and keepdims=True.

    Args:
        dtype: np.float32 or np.float64.
        call: Function or method wrapper accepting (m, axis=..., ddof=..., keepdims=...).

    Returns:
        List of reduction outputs covering inner == 1, inner > 1, ddof, and keepdims.
    """
    m = _reduce_axis_matrix(dtype, seed=47)
    return [
        call(m),
        call(m, axis=0),
        call(m, axis=-1),
        call(m, axis=0, ddof=1, keepdims=True),
        call(m, axis=-1, ddof=1),
    ]


def _count_nonzero(dtype: type) -> object:
    """Probe the function hook: `np.count_nonzero(x)` on the stride mask as `dtype`."""
    return np.count_nonzero(_stride_mask().astype(dtype))


def _histogram() -> tuple:
    """Probe the function hook: `np.histogram` on values that fill each bin equally."""
    return np.histogram((np.arange(PROBE_N) % PROBE_BINS) + 0.5, PROBE_BINS, PROBE_RANGE)


def _bincount() -> np.ndarray:
    """Probe the function hook: `np.bincount` on equal bytes."""
    return np.bincount(np.full(PROBE_N, PROBE_BYTE, np.uint8))


def _bincount_codes(dtype: type) -> np.ndarray:
    """Probe the function hook: `np.bincount` on int16 or int64 codes that cycle through PROBE_CODES values.

    Args:
        dtype: np.int16 or np.int64.

    Returns:
        What the call returned.
    """
    return np.bincount(np.arange(PROBE_N, dtype=dtype) % PROBE_CODES)


def _bincount_weights(dtype: type) -> list:
    """Probe weighted `np.bincount(x, weights=w)` with fractional/negative weights and minlength."""
    bins = PROBE_CODES if dtype != np.uint8 else 32
    x = (np.arange(PROBE_N, dtype=dtype) * 7) % bins
    w = (np.arange(PROBE_N, dtype=np.float64) - PROBE_N / 2.0) * 0.125
    return [np.bincount(x, weights=w), np.bincount(x, weights=w, minlength=bins + 5)]


def _unique() -> np.ndarray:
    """Probe the function hook: `np.unique` on PROBE_N int64 values with gaps, below zero and above it.

    The elements are -3, 0 and 7 repeated, so a kernel that wrote every value
    of the range, or lost the sign, or did not sort, fails.
    """
    return np.unique(np.resize(np.array([7, -3, 0], np.int64), PROBE_N))


def _unique_i32() -> np.ndarray:
    """Probe `np.unique` on narrow-range int32 labels."""
    return np.unique(np.resize(np.array([7, -3, 0], np.int32), PROBE_N))


def _unique_counts() -> tuple:
    """Probe the function hook: `np.unique(x, return_counts=True)` on PROBE_N int64 values with gaps.

    The elements are -3, 0 and 7 in an order that gives each a different
    count, so a kernel that counted in the wrong place, or wrote a count for
    a value that is absent, fails.
    """
    return np.unique(np.resize(np.array([7, -3, 0, 7, 0, 7], np.int64), PROBE_N), return_counts=True)


def _unique_counts_i32() -> tuple:
    """Probe `np.unique(x, return_counts=True)` on narrow-range int32 labels."""
    return np.unique(np.resize(np.array([7, -3, 0, 7, 0, 7], np.int32), PROBE_N), return_counts=True)


def _unique_inverse() -> tuple:
    """Probe the function hook: `np.unique` with every flag on a matrix of PROBE_N int64 values with gaps.

    The inverse has the matrix's shape and numbers -3, 0 and 7 as 0, 1 and
    2; the first index of each is a different place, so a kernel that numbered
    the range rather than the values present, or lost the shape, fails.
    """
    x = np.resize(np.array([0, 7, 0, -3], np.int64), PROBE_N).reshape(PROBE_ROWS, -1)
    return np.unique(x, return_index=True, return_inverse=True, return_counts=True)


def _unique_inverse_i32() -> tuple:
    """Probe `np.unique` with every flag on a narrow-range int32 matrix."""
    x = np.resize(np.array([0, 7, 0, -3], np.int32), PROBE_N).reshape(PROBE_ROWS, -1)
    return np.unique(x, return_index=True, return_inverse=True, return_counts=True)


def _unique_radix(dtype: type) -> list:
    """Probe wide-range radix `np.unique` across plain, counts, and index+inverse+counts."""
    x = ((np.arange(PROBE_N, dtype=dtype) * PROBE_SORT_STEP % 500) * 10000 - 2500000).astype(dtype)
    return [
        np.unique(x),
        np.unique(x, return_counts=True),
        np.unique(x, return_index=True, return_inverse=True, return_counts=True),
    ]


def _isin(dtype: type = np.int64) -> np.ndarray:
    """Probe the function hook: `np.isin` with two test values.

    Args:
        dtype: Element type of the array searched, np.int64 or np.int32.

    Returns:
        What the call returned.
    """
    return np.isin(np.arange(PROBE_N, dtype=dtype), [PROBE_INDEX, SMALL_PROBE_INDEX])


def _searchsorted() -> list:
    """Probe the method hook: `np.searchsorted` for needles between whole numbers.

    The needles are searched as float64 and as float32, which the float64
    kernel takes converted.
    """
    table = np.arange(PROBE_TABLE_N, dtype=np.float64)
    needles = (np.arange(PROBE_N) % PROBE_TABLE_N) + 0.5
    return [np.searchsorted(table, v) for v in (needles, needles.astype(np.float32))]


def _searchsorted_right() -> list:
    """Probe the method hook: `np.searchsorted` with `side='right'` for needles that are elements.

    Every needle equals one element, so the left side's answer is one less at
    each of them: a call that reached the wrong kernel fails. The needles are
    searched as float64 and as float32.
    """
    table = np.arange(PROBE_TABLE_N, dtype=np.float64)
    needles = (np.arange(PROBE_N) % PROBE_TABLE_N).astype(np.float64)
    return [np.searchsorted(table, v, side="right") for v in (needles, needles.astype(np.float32))]


def _searchsorted_i64(side: str) -> np.ndarray:
    """Probe the method hook: `np.searchsorted` on int64 for needles that are elements.

    Every needle equals one element, so the two sides differ by one at each of
    them: a call that reached the kernel of the other side fails.

    Args:
        side: The `side` argument of the call, 'left' or 'right'.

    Returns:
        What the call returned.
    """
    table = np.arange(PROBE_TABLE_N, dtype=np.int64)
    return np.searchsorted(table, np.arange(PROBE_N, dtype=np.int64) % PROBE_TABLE_N, side=side)


def _searchsorted_f32(side: str) -> list:
    """Probe the method hook: `np.searchsorted` on float32 for needles that are elements.

    Every needle equals one element, so the two sides differ by one at each of
    them: a call that reached the kernel of the other side fails. The needles
    are searched as a float32 array and as one `np.float32`.

    Args:
        side: The `side` argument of the call, 'left' or 'right'.

    Returns:
        What the calls returned.
    """
    table = np.arange(PROBE_TABLE_N, dtype=np.float32)
    needles = (np.arange(PROBE_N) % PROBE_TABLE_N).astype(np.float32)
    return [np.searchsorted(table, needles, side=side), np.searchsorted(table, needles[PROBE_INDEX], side=side)]


def _search_edges(dtype: type) -> list:
    """Probe the count over a short sorted array: `np.searchsorted` on both sides, and `np.digitize`.

    The array holds PROBE_EDGES_N whole numbers, the last of them a NaN for
    a float type. The needles cycle through every element, halfway between
    two, a NaN for a float type, and the numbers beyond both ends, so the
    two sides differ at every element and a NaN element changes the right
    side's answer for a NaN needle. `np.digitize` uses finite monotonic bins
    because NumPy 2.6 rejects NaN values in `bins`, while `np.searchsorted`
    continues to probe the NaN tail.

    Args:
        dtype: Element type of the array and the needles: np.float64,
            np.float32 or np.int64.

    Returns:
        What the calls returned.
    """
    table = np.arange(PROBE_EDGES_N, dtype=dtype)
    steps = np.arange(PROBE_N) % (2 * PROBE_EDGES_N + 4) - 2
    if dtype == np.int64:
        bins = table
        needles = steps.astype(np.int64)
    else:
        bins = table.copy()
        table[-1] = np.nan
        needles = (steps / 2).astype(dtype)
        needles[::PROBE_EDGES_N] = np.nan
    return [np.searchsorted(table, needles), np.searchsorted(table, needles, side="right"),
            np.digitize(needles, bins), np.digitize(needles, bins, right=True)]


def _interp() -> np.ndarray:
    """Probe the function hook: `np.interp` through points on the line y = 2x."""
    points = np.arange(PROBE_TABLE_N, dtype=np.float64)
    queries = (np.arange(PROBE_N) % (PROBE_TABLE_N - 1)) + 0.5
    return np.interp(queries, points, 2.0 * points)


def _interp_converted() -> np.ndarray:
    """Probe the function hook's conversion: `np.interp` of float32 queries, one a NaN, through int32 points.

    The values at the points are float32, so all three arguments are
    converted to float64 before the kernel sees them, as NumPy converts them.
    """
    points = np.arange(PROBE_TABLE_N, dtype=np.int32)
    queries = ((np.arange(PROBE_N) % (PROBE_TABLE_N - 1)) + 0.5).astype(np.float32)
    queries[PROBE_TABLE_N] = np.nan
    return np.interp(queries, points, (2 * points).astype(np.float32))


def _bottleneck_probe_matrix() -> np.ndarray:
    """Return the matrix the bottleneck probes reduce: random values with every special value bottleneck treats apart.

    Column 0 is all NaN, column 1 all -0.0, column 2 zeros of both signs ending
    in +0.0 and column 3 ending in -0.0, column 4 +inf and NaN, column 5 -inf
    and NaN; the rest are normal values with a NaN in every seventh row.
    """
    rows, cols = BOTTLENECK_PROBE_SHAPE
    x = np.random.default_rng(BOTTLENECK_PROBE_SEED).standard_normal((rows, cols))
    x[::7, 6:] = np.nan
    x[:, 0] = np.nan
    x[:, 1] = -0.0
    x[:, 2] = np.where(np.arange(rows) % 2, 0.0, -0.0)
    x[:, 3] = np.where(np.arange(rows) % 2, -0.0, 0.0)
    x[:, 4] = np.where(np.arange(rows) % 2, np.inf, np.nan)
    x[:, 5] = np.where(np.arange(rows) % 2, -np.inf, np.nan)
    return x


def _bottleneck(function: str) -> list:
    """Probe a bottleneck hook: the function along axis 0 of the probe matrix, in two layouts.

    The layouts are C order and a view of rolling windows. bottleneck is in
    sys.modules when this runs. With the hook removed this is bottleneck's
    own loop, so `install()` compares the kernel with the bottleneck in use.

    Args:
        function: "nanmean", "nanstd", "nanmin" or "nanmax"; nanstd is called
            with ddof=1, as empyrical calls it.

    Returns:
        The two results.
    """
    call = getattr(sys.modules[BOTTLENECK_MODULE], function)
    keywords = {"ddof": 1} if function == "nanstd" else {}
    x = _bottleneck_probe_matrix()
    windows = np.lib.stride_tricks.as_strided(x.ravel(), (x.shape[0], x.size - x.shape[0] + 1), (8, 8))
    return [call(a, axis=0, **keywords) for a in (x, windows)]


def _bottleneck_rows(function: str) -> list:
    """Probe a bottleneck hook along the contiguous axis: axis 1 of the probe matrix transposed, in two layouts.

    The layouts are C order, whose rows are the probe matrix's columns with
    their special values, and a view of overlapping rows. Otherwise as
    `_bottleneck`.

    Args:
        function: "nanmean", "nanstd", "nanmin" or "nanmax"; nanstd is called
            with ddof=1, as pandas calls it.

    Returns:
        The two results.
    """
    call = getattr(sys.modules[BOTTLENECK_MODULE], function)
    keywords = {"ddof": 1} if function == "nanstd" else {}
    x = np.ascontiguousarray(_bottleneck_probe_matrix().T)
    windows = np.lib.stride_tricks.as_strided(x.ravel(), (x.size - x.shape[1] + 1, x.shape[1]), (8, 8))
    return [call(a, axis=1, **keywords) for a in (x, windows)]


def _bottleneck_all(function: str) -> list:
    """Probe a bottleneck hook over every element: each column of the probe matrix as a one-dimensional array, then the whole matrix.

    The columns carry the special values one at a time: all NaN, zeros of
    each sign last, infinities among NaN. Otherwise as `_bottleneck`.

    Args:
        function: "nanmean", "nanstd", "nanmin" or "nanmax"; nanstd is called
            with ddof=1, as pandas calls it.

    Returns:
        The results, Python floats.
    """
    call = getattr(sys.modules[BOTTLENECK_MODULE], function)
    keywords = {"ddof": 1} if function == "nanstd" else {}
    x = _bottleneck_probe_matrix()
    columns = [call(np.ascontiguousarray(x[:, j]), **keywords) for j in range(x.shape[1])]
    return columns + [call(x, axis=None, **keywords)]


def _argsort(dtype: type) -> np.ndarray:
    """Probe the method hook: `np.argsort(x, kind="stable")` on shuffled values with ties.

    The values come in groups of PROBE_SORT_TIES equal elements, which a sort
    that is not stable would put in another order.

    Args:
        dtype: Element type of the probe array.

    Returns:
        What the call returned.
    """
    values = [(PROBE_SORT_STEP * i % PROBE_N) // PROBE_SORT_TIES for i in range(PROBE_N)]
    return np.argsort(np.array(values, dtype), kind="stable")


def _argsort_default(dtype: type) -> np.ndarray:
    """Probe the method hook: `np.argsort(x)` of the default kind, and `kind="quicksort"`, on shuffled values.

    No two values are equal, so the sorted order is one and NumPy's quicksort
    returns it; the stable kernel must return the same.

    Args:
        dtype: Element type of the probe array.

    Returns:
        What the two calls returned.
    """
    x = np.array([PROBE_SORT_STEP * i % PROBE_N for i in range(PROBE_N)], dtype)
    return [np.argsort(x), x.argsort(kind="quicksort")]


def _argsort_time(dtype: str, kind: str | None) -> np.ndarray:
    """Probe the method hook: `np.argsort` of datetime64 or timedelta64 with NaT among the times.

    NaT is the int64 minimum and NumPy sorts it last, so an argsort that took
    the times for plain integers would put it first. For the stable kind the
    values come in groups of PROBE_SORT_TIES equal elements and hold several
    NaTs, whose order a sort that is not stable would change; for the default
    kind no two are equal, and the one NaT sits among the largest times.

    Args:
        dtype: Element type of the probe array, with its unit.
        kind: The `kind` passed: "stable", or None for the default kind.

    Returns:
        What the call returned.
    """
    ties = PROBE_SORT_TIES if kind == "stable" else 1
    values = np.array([(PROBE_SORT_STEP * i % PROBE_N) // ties for i in range(PROBE_N)], np.int64)
    values[values == values.max()] = PROBE_NAT
    return np.argsort(values.view(dtype), kind=kind)


def _stable_sort_values(dtype: type) -> np.ndarray:
    """Return the array the stable sort and lexsort probes sort: the argsort probe's values, with ties.

    For float64 the group of zeros alternates between -0.0 and 0.0, and the
    largest group holds NaNs of the two bit patterns PROBE_SORT_NANS: equal
    elements of different bits, which a sort that rebuilt its elements from
    their keys, or that was not stable, would change.

    Args:
        dtype: Element type of the array.

    Returns:
        A new one-dimensional array of PROBE_N elements.
    """
    groups = np.array([(PROBE_SORT_STEP * i % PROBE_N) // PROBE_SORT_TIES for i in range(PROBE_N)])
    x = groups.astype(dtype)
    if dtype == np.float64:
        zeros = np.flatnonzero(groups == 0)
        x[zeros[::2]] = -0.0
        bits = x.view(np.uint64)
        nans = np.flatnonzero(groups == groups.max())
        for k, pattern in enumerate(PROBE_SORT_NANS):
            bits[nans[k::len(PROBE_SORT_NANS)]] = pattern
    elif dtype == np.float32:
        zeros = np.flatnonzero(groups == 0)
        x[zeros[::2]] = np.float32(-0.0)
        bits = x.view(np.uint32)
        nans = np.flatnonzero(groups == groups.max())
        for k, pattern in enumerate(PROBE_SORT_NANS_F32):
            bits[nans[k::len(PROBE_SORT_NANS_F32)]] = pattern
    return x


def _sort_stable_function(dtype: type = np.float64) -> np.ndarray:
    """Probe the function hook: `np.sort(x, kind="stable")` on the stable-sort probe array."""
    return np.sort(_stable_sort_values(dtype), kind="stable")


def _sort_stable_method(dtype: type) -> np.ndarray:
    """Probe the method hook: `x.sort(kind="stable")` in place, returning the array it sorted."""
    x = _stable_sort_values(dtype)
    x.sort(kind="stable")
    return x


def _lexsort(dtype: type) -> np.ndarray:
    """Probe the type slot: `np.lexsort((x, y))` with both keys of `dtype`.

    `x` is the stable-sort probe array and `y` its values in coarser groups
    of PROBE_LEXSORT_GROUP, so the second key's ties are decided by the
    first: the slot is called twice, the second time with indices that are
    not in order.

    Args:
        dtype: Element type of both keys.

    Returns:
        What the call returned.
    """
    x = _stable_sort_values(dtype)
    y = (np.arange(PROBE_N) * PROBE_SORT_STEP % PROBE_N // PROBE_LEXSORT_GROUP).astype(dtype)
    return np.lexsort((x, y))


def _sort_rows_matrix(dtype: type) -> np.ndarray:
    """Return the matrix the short-row sort probes sort: PROBE_SORT_ROWS_COLS columns of shuffled values with ties.

    Each row holds the values ((PROBE_SORT_STEP * i) mod PROBE_N) //
    PROBE_SORT_TIES for its stretch of i, so most rows hold equal elements,
    whose order a sort that is not NumPy's would change. For float64 four
    rows in every PROBE_SORT_ROWS_EVERY hold zeros of both signs, at
    both ends and in both orders, and a fifth a NaN: rows whose order NumPy
    decides, and which a sorting network would put in another order.

    Args:
        dtype: Element type of the matrix.

    Returns:
        A new C-ordered matrix.
    """
    values = [(PROBE_SORT_STEP * i % PROBE_N) // PROBE_SORT_TIES for i in range(PROBE_N)]
    rows = PROBE_N // PROBE_SORT_ROWS_COLS
    m = np.array(values[: rows * PROBE_SORT_ROWS_COLS], dtype).reshape(rows, PROBE_SORT_ROWS_COLS)
    if dtype == np.float64:
        m[0::PROBE_SORT_ROWS_EVERY, :2] = (-0.0, 0.0)
        m[1::PROBE_SORT_ROWS_EVERY, :2] = (0.0, -0.0)
        m[2::PROBE_SORT_ROWS_EVERY, [0, -1]] = (-0.0, 0.0)
        m[3::PROBE_SORT_ROWS_EVERY, [0, -1]] = (0.0, -0.0)
        m[4::PROBE_SORT_ROWS_EVERY, 1] = np.nan
    return m


def _sort_rows_function() -> np.ndarray:
    """Probe the function hook: `np.sort(m, axis=1)` on the float64 probe matrix."""
    return np.sort(_sort_rows_matrix(np.float64), axis=1)


def _sort_rows_method(dtype: type) -> np.ndarray:
    """Probe the method hook: `m.sort(axis=1)` in place, returning the matrix it sorted."""
    m = _sort_rows_matrix(dtype)
    m.sort(axis=1)
    return m


def _argsort_rows(dtype: type) -> np.ndarray:
    """Probe the method hook: `np.argsort(m, axis=1)` of the default kind, whose order of ties must be NumPy's."""
    return np.argsort(_sort_rows_matrix(dtype), axis=1)
# Columns of the matrix whose rows the gather probes take: three float64 are
# 24 bytes, a row the loop copies in two pieces that overlap, and three
# float32 are 12.
PROBE_TAKE_COLS = 3


def _take_values(dtype: type) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return what the gather probes index: an array, a matrix, and an index for each.

    The array is _selection_values (a negative zero, then whole numbers),
    and the matrix the same values in rows of PROBE_TAKE_COLS. Each index
    holds every position once, shuffled by PROBE_SORT_STEP, with its first
    and last position among them, in a two-dimensional index for the array
    and a one-dimensional one for the matrix.

    Args:
        dtype: Element type of the array and the matrix.

    Returns:
        (array, index of the array, matrix, index of the matrix's rows).
    """
    x = _selection_values(dtype)
    rows = PROBE_N // PROBE_TAKE_COLS
    m = x[: rows * PROBE_TAKE_COLS].reshape(rows, PROBE_TAKE_COLS)
    flat_index = (np.arange(PROBE_N, dtype=np.intp) * PROBE_SORT_STEP % PROBE_N).reshape(-1, PROBE_TAKE_COLS + 1)
    row_index = np.arange(rows, dtype=np.intp) * PROBE_SORT_STEP % rows
    return x, flat_index, m, row_index


def _take_index(dtype: type) -> tuple[np.ndarray, np.ndarray]:
    """Probe the indexing hook: `x[idx]` with a two-dimensional index, and `m[idx]` on rows.

    Args:
        dtype: Element type of the probe arrays.

    Returns:
        What the two calls returned.
    """
    x, flat_index, m, row_index = _take_values(dtype)
    return x[flat_index], m[row_index]


def _maskscatter(dtype: type) -> tuple[np.ndarray, np.ndarray]:
    """Probe `x[mask] = array_v`: 1D and 2D arrays with a 1D array of selected values, including a dirty mask byte.

    Args:
        dtype: Element type of the probe arrays.

    Returns:
        The modified 1D and 2D arrays.
    """
    x1 = _selection_values(dtype)
    mask1 = _stride_mask()
    mask1[1] = PROBE_TRUE_BYTE
    v1 = np.arange(int(mask1.sum()), dtype=dtype) + dtype(1)
    x1[mask1] = v1
    rows = PROBE_N // PROBE_TAKE_COLS
    x2 = _selection_values(dtype)[: rows * PROBE_TAKE_COLS].reshape(rows, PROBE_TAKE_COLS)
    mask2 = _stride_mask()[: rows * PROBE_TAKE_COLS].reshape(rows, PROBE_TAKE_COLS)
    v2 = np.arange(int(mask2.sum()), dtype=dtype) + dtype(2)
    x2[mask2] = v2
    return x1, x2


def _take_along_axis(dtype: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probe `np.take_along_axis`: last-axis `uint16`, axis-0 `int64`, and `axis=None`.

    Args:
        dtype: Element type of the source array.

    Returns:
        Results of the three calls.
    """
    rows = PROBE_N // PROBE_TAKE_COLS
    m = _selection_values(dtype)[: rows * PROBE_TAKE_COLS].reshape(rows, PROBE_TAKE_COLS)
    idx_last = (np.arange(rows * PROBE_TAKE_COLS * 2, dtype=np.uint16) * 3 % PROBE_TAKE_COLS).reshape(
        rows, PROBE_TAKE_COLS * 2
    )
    idx_first = (np.arange(rows * PROBE_TAKE_COLS, dtype=np.int64) * PROBE_SORT_STEP % rows).reshape(
        rows, PROBE_TAKE_COLS
    )
    idx_flat = np.arange(PROBE_TAKE_COLS, dtype=np.int32) * 7 % m.size
    return (
        np.take_along_axis(m, idx_last, axis=-1),
        np.take_along_axis(m, idx_first, axis=0),
        np.take_along_axis(m, idx_flat, axis=None),
    )


def _take_method(dtype: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probe the method hook: `np.take(x, idx)`, `x.take(idx)` and `np.take(m, idx, axis=0)`.

    Args:
        dtype: Element type of the probe arrays.

    Returns:
        What the three calls returned.
    """
    x, flat_index, m, row_index = _take_values(dtype)
    return np.take(x, flat_index), x.take(flat_index), np.take(m, row_index, axis=0)


# Element count of the ufunc lane's probes: far below every threshold of the lane.
LANE_PROBE_N = 16
# Rows and columns of the matrix the lane's row probe subtracts a row from.
LANE_PROBE_SHAPE = (4, 5)
# The value the lane's comparison probe compares with.
LANE_PROBE_THRESHOLD = 3


def _lane_values(offset: float, step: float, n: int = LANE_PROBE_N) -> list[float]:
    """Return `n` floats, `offset + step * i`, all exact in float32.

    Args:
        offset: The first value.
        step: The difference between neighbours; a power of two or a small multiple of one.
        n: How many.

    Returns:
        The values, as Python floats.
    """
    return [offset + step * i for i in range(n)]


def _lane_add() -> np.ndarray:
    """Probe the ufunc lane: `a + b` on two float64 arrays of one shape."""
    return np.array(_lane_values(0.25, 0.5)) + np.array(_lane_values(-3.0, 0.125))


def _lane_number_f32() -> np.ndarray:
    """Probe the ufunc lane: `f * 2.0` with a Python float, on float32.

    The Python float must be converted to float32, as NumPy converts a Python
    number of no fixed type (NEP 50), and the result must stay float32.
    """
    return np.array(_lane_values(-1.5, 0.25), np.float32) * 2.0


def _lane_compare() -> np.ndarray:
    """Probe the ufunc lane: `i > 3` on int64, a comparison with a Python int."""
    return np.arange(LANE_PROBE_N, dtype=np.int64) > LANE_PROBE_THRESHOLD


def _lane_row() -> np.ndarray:
    """Probe the ufunc lane: `np.subtract(m, row)`, a row taken from every row of a matrix."""
    rows, cols = LANE_PROBE_SHAPE
    matrix = [_lane_values(r, 0.5, cols) for r in range(rows)]
    return np.subtract(np.array(matrix), np.array(_lane_values(0.75, -0.25, cols)))


def _lane_inplace() -> tuple[bool, np.ndarray]:
    """Probe the ufunc lane with an output: `x += y`, then `np.add(x, y, out=x)`.

    Returns:
        Whether the second call returned `x` itself, and `x` afterwards.
    """
    x, y = np.array(_lane_values(1.0, 0.5)), np.array(_lane_values(0.0, 0.25))
    x += y
    return np.add(x, y, out=x) is x, x


def _lane_flags() -> tuple[bool, np.ndarray, np.ndarray]:
    """Probe the ufunc lane's floating-point errors: `a / 0.0` under `np.errstate(divide="raise")`.

    The lane must hand the divide-by-zero flag to NumPy's handler, which
    raises here, and must return infinities with the flag ignored. A last
    plain call moves the lane's counter.

    Returns:
        Whether the division raised FloatingPointError, its result with the
        flag ignored, and the result of the plain call.
    """
    a = np.array(_lane_values(1.0, 1.0))
    raised = False
    try:
        with np.errstate(divide="raise"):
            a / 0.0
    except FloatingPointError:
        raised = True
    with np.errstate(divide="ignore"):
        result = a / 0.0
    return raised, result, a + a


def _scipy_unary_probe(func_name: str, dtype: type, lo: float, hi: float) -> list[np.ndarray]:
    """Probe a `scipy.special` unary ufunc without importing `scipy`.

    `scipy.special` must already be in `sys.modules`. Tests contiguous,
    strided, reversed, and in-place (`out=x`) calls alongside specials.

    Args:
        func_name: Attribute name on `scipy.special` (`"erf"`, `"erfc"`, or `"expit"`).
        dtype: Element type (`np.float64` or `np.float32`).
        lo: Lower bound of uniform random samples.
        hi: Upper bound of uniform random samples.

    Returns:
        Results of `fn(x)`, `fn(x[::2])`, `fn(x[::-1])`, and `fn(x, out=x)`.
    """
    fn = getattr(sys.modules[SCIPY_SPECIAL_MODULE], func_name)
    rng = np.random.default_rng(PROBE_UNARY_SEED + 30 + (1 if dtype == np.float32 else 0))
    ordinary = rng.uniform(lo, hi, PROBE_UNARY_N).astype(dtype)
    edges = np.array([0.0, -0.0, 0.5, -0.5, 1.0, -1.0, float("inf"), float("-inf"), float("nan")], dtype=dtype)
    x = np.concatenate([ordinary, edges])
    return [fn(x), fn(x[::2]), fn(x[::-1]), fn(x, out=x)]


def _random_standard_normal() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe the `random.standard_normal` hook across 1D, 2D, `out=`, and a trailing NumPy draw.

    The trailing 16-element draw is below STANDARD_NORMAL_MIN_N, so NumPy serves
    it and any drift in post-call PCG64 state fails the probe.

    Returns:
        The 1D draw, 2D draw, filled `out=` buffer, and trailing NumPy draw.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED)
    a = rng.standard_normal(PROBE_RANDOM_N)
    b = rng.standard_normal(PROBE_RANDOM_SHAPE)
    out = np.empty(PROBE_RANDOM_SHAPE, dtype=np.float64)
    rng.standard_normal(out=out)
    tail = rng.standard_normal(PROBE_RANDOM_TAIL)
    return a, b, out, tail


def _random_standard_normal_f32() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe `random.standard_normal` on float32 with both `has_uint32` states.

    Covers a large 1D draw (exercising wedge/tail rejections), a 2D draw, a
    prefixed `uint32` draw so `has_uint32 == 1`, a float32 `out=` buffer, and
    trailing float32/uint32 NumPy draws to catch any PCG64 cache drift.

    Returns:
        1D draw, 2D draw, unaligned-cache 1D draw, `out=` buffer, trailing
        float32 normal draw, and trailing uint32 draw.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED + 1)
    a = rng.standard_normal(PROBE_RANDOM_F32_N, dtype=np.float32)
    b = rng.standard_normal(PROBE_RANDOM_SHAPE, dtype=np.float32)
    rng.integers(0, 1000, size=1, dtype=np.uint32)
    c = rng.standard_normal(PROBE_RANDOM_N + 1, dtype=np.float32)
    out = np.empty(PROBE_RANDOM_SHAPE, dtype=np.float32)
    rng.standard_normal(dtype=np.float32, out=out)
    tail_f32 = rng.standard_normal(PROBE_RANDOM_TAIL, dtype=np.float32)
    tail_u32 = rng.integers(0, 1000, size=PROBE_RANDOM_TAIL, dtype=np.uint32)
    return a, b, c, out, tail_f32, tail_u32


def _random_normal() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe the `random.normal` hook with FMA-sensitive scalars and signed zero.

    Returns:
        1D draw, 2D draw, `loc=-0.0, scale=0.0` draw, and trailing NumPy draw.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED + 2)
    a = rng.normal(PROBE_NORMAL_LOC, PROBE_NORMAL_SCALE, size=PROBE_RANDOM_N)
    b = rng.normal(-2.0, 0.5, size=PROBE_RANDOM_SHAPE)
    c = rng.normal(-0.0, 0.0, size=PROBE_RANDOM_N)
    tail = rng.normal(1.0, 2.0, size=PROBE_RANDOM_TAIL)
    return a, b, c, tail


def _random_random() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe the `random.random` hook across 1D, 2D, `out=`, and a trailing NumPy draw.

    Returns:
        The 1D draw, 2D draw, filled `out=` buffer, and trailing NumPy draw.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED + 3)
    a = rng.random(PROBE_RANDOM_N)
    b = rng.random(PROBE_RANDOM_SHAPE)
    out = np.empty(PROBE_RANDOM_SHAPE, dtype=np.float64)
    rng.random(out=out)
    tail = rng.random(PROBE_RANDOM_TAIL)
    return a, b, out, tail


def _random_random_f32() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe `random.random` on float32 from both `has_uint32` states.

    The odd draw leaves half a word cached, so the draw into `out=` starts from
    `has_uint32 == 1`. The trailing draws are below RANDOM_MIN_N or of `integers`,
    which is hooked after this one, so NumPy serves them and any drift in the
    cached half word fails the probe.

    Returns:
        2D draw, odd 1D draw, `out=` buffer drawn from a cached half word,
        trailing float32 draw, and trailing uint32 draw.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED + 4)
    a = rng.random(PROBE_RANDOM_SHAPE, dtype=np.float32)
    b = rng.random(PROBE_RANDOM_N + 1, dtype=np.float32)
    out = np.empty(PROBE_RANDOM_SHAPE, dtype=np.float32)
    rng.random(dtype=np.float32, out=out)
    tail_f32 = rng.random(PROBE_RANDOM_TAIL, dtype=np.float32)
    tail_u32 = rng.integers(0, 1000, size=PROBE_RANDOM_TAIL, dtype=np.uint32)
    return a, b, out, tail_f32, tail_u32


def _random_uniform() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe the `random.uniform` hook with FMA-sensitive bounds and an empty range.

    Returns:
        1D draw, 2D draw, `low == high == -0.0` draw, and trailing NumPy draw.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED + 5)
    a = rng.uniform(PROBE_UNIFORM_LOW, PROBE_UNIFORM_HIGH, size=PROBE_RANDOM_N)
    b = rng.uniform(-2.0, 0.5, size=PROBE_RANDOM_SHAPE)
    c = rng.uniform(-0.0, -0.0, size=PROBE_RANDOM_N)
    tail = rng.uniform(1.0, 2.0, size=PROBE_RANDOM_TAIL)
    return a, b, c, tail


def _random_standard_exponential(dtype: type) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe `random.standard_exponential` with wedge and tail rejections.

    The odd draw follows a single `uint32`, so on float32 it starts from a cached
    half word. The trailing draws are below STANDARD_EXPONENTIAL_MIN_N or of
    `integers`, which is hooked after this one, so NumPy serves them and any drift
    in the state fails the probe.

    Args:
        dtype: `np.float64` or `np.float32`.

    Returns:
        1D draw, odd 1D draw after a `uint32`, `out=` buffer, trailing draw of
        `dtype`, and trailing uint32 draw.
    """
    rng = np.random.default_rng(PROBE_EXPONENTIAL_SEED)
    a = rng.standard_exponential(PROBE_EXPONENTIAL_N, dtype=dtype)
    rng.integers(0, 1000, size=1, dtype=np.uint32)
    b = rng.standard_exponential(PROBE_RANDOM_N + 1, dtype=dtype, method="zig")
    out = np.empty(PROBE_RANDOM_SHAPE, dtype=dtype)
    rng.standard_exponential(dtype=dtype, out=out)
    tail = rng.standard_exponential(PROBE_RANDOM_TAIL, dtype=dtype)
    tail_u32 = rng.integers(0, 1000, size=PROBE_RANDOM_TAIL, dtype=np.uint32)
    return a, b, out, tail, tail_u32


def _random_exponential() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probe the `random.exponential` hook with an inexact scale and a zero one.

    Returns:
        1D draw, 2D draw, `scale=0.0` draw, and trailing NumPy draw.
    """
    rng = np.random.default_rng(PROBE_EXPONENTIAL_SEED)
    a = rng.exponential(PROBE_EXPONENTIAL_SCALE, size=PROBE_EXPONENTIAL_N)
    b = rng.exponential(0.1, size=PROBE_RANDOM_SHAPE)
    c = rng.exponential(0.0, size=PROBE_RANDOM_N)
    tail = rng.exponential(2.0, size=PROBE_RANDOM_TAIL)
    return a, b, c, tail


def _random_integers(dtype: type) -> tuple[object, ...]:
    """Probe `random.integers` on one integer type with each way it reads the stream.

    A range of `2**(b - 1) + 1` values rejects nearly half of the units of `b`
    bits, which is the most any range can. The whole range of the type rejects
    none. The trailing draws are below the other methods' thresholds, so NumPy
    serves them and any drift in the state fails the probe.

    Args:
        dtype: NumPy integer type to draw.

    Returns:
        Draws from a small range, a range with many rejections and the whole
        range, on 64-bit types a second one with many rejections, which comes
        from 32-bit units, then a scalar, and trailing float32 and float64 draws.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED + 6)
    info = np.iinfo(dtype)
    low = int(info.min)
    draws = [
        rng.integers(0, 10, size=PROBE_INTEGERS_N, dtype=dtype),
        rng.integers(low, low + 2 ** (info.bits - 1) + 1, size=PROBE_INTEGERS_N, dtype=dtype),
        rng.integers(low, int(info.max), size=PROBE_INTEGERS_SHAPE, dtype=dtype, endpoint=True),
    ]
    if info.bits == 64:
        draws.append(rng.integers(low, low + 2**31 + 1, size=PROBE_INTEGERS_N, dtype=dtype))
    draws.append(rng.integers(100, dtype=dtype))
    return (*draws, rng.standard_normal(PROBE_RANDOM_TAIL, dtype=np.float32), rng.random(PROBE_RANDOM_TAIL))


def _random_integers_bool() -> tuple[object, ...]:
    """Probe `random.integers` on `bool`, from both `has_uint32` states.

    Returns:
        2D draw, which leaves half a word cached, 1D draw, scalar, and trailing
        NumPy draws on float32 and float64.
    """
    rng = np.random.default_rng(PROBE_RANDOM_SEED + 7)
    a = rng.integers(0, 2, size=PROBE_INTEGERS_SHAPE, dtype=np.bool_)
    b = rng.integers(0, 1, size=PROBE_INTEGERS_N, dtype=bool, endpoint=True)
    c = rng.integers(2, dtype=np.bool_)
    return a, b, c, rng.standard_normal(PROBE_RANDOM_TAIL, dtype=np.float32), rng.random(PROBE_RANDOM_TAIL)


def _random_legacy(method: str) -> tuple[object, ...]:
    """Probe a hooked method of the legacy `RandomState`, across several twists.

    One generator starts at an even word of its state and one at an odd word, as
    `np.random` itself does until it is seeded. Both are made here, so the global
    `np.random` keeps its state. The trailing draws are below the hooks' minimum,
    and `randint` is not hooked, so NumPy serves them.

    Args:
        method: `"rand"` or `"randn"`.

    Returns:
        For each generator the draws of PROBE_LEGACY_SIZES, a short draw of either
        method, a draw of `randint`, and the words, position, and kept normal
        value of the state.
    """
    results: list[object] = []
    for generator in (np.random.RandomState(PROBE_RANDOM_SEED + 8),
                      np.random.RandomState(np.random.MT19937(PROBE_RANDOM_SEED + 8))):
        draw = getattr(generator, method)
        for size in PROBE_LEGACY_SIZES:
            results.append(draw(*size) if isinstance(size, tuple) else draw(size))
        results.append(generator.rand(PROBE_RANDOM_TAIL))
        results.append(generator.randn(PROBE_RANDOM_TAIL + 1))
        results.append(generator.randint(0, 1000, size=PROBE_RANDOM_TAIL))
        _, key, pos, has_gauss, gauss = generator.get_state()
        results.extend((key, np.array([pos, has_gauss]), np.array([gauss])))
    return tuple(results)


# The integer types `rng.integers` draws, by the name of their kernel.
INTEGERS_KERNELS: tuple[tuple[str, type], ...] = (
    ("integers_i64", np.int64), ("integers_i32", np.int32), ("integers_i16", np.int16), ("integers_i8", np.int8),
    ("integers_u64", np.uint64), ("integers_u32", np.uint32), ("integers_u16", np.uint16), ("integers_u8", np.uint8),
)


# Every hook, in the order install() applies them: the deepest first.
HOOKS: tuple[Hook, ...] = (
    Hook("slot.argmax.f32", TYPE_SLOT, (Probe("argmax_f32", partial(_argext_method, np.float32, "argmax", 1.0)),)),
    Hook("slot.argmax.f64", TYPE_SLOT, (Probe("argmax_f64", partial(_argext_method, np.float64, "argmax", 1.0)),)),
    Hook("slot.argmin.f32", TYPE_SLOT, (Probe("argmin_f32", partial(_argext_method, np.float32, "argmin", -1.0)),)),
    Hook("slot.argmin.f64", TYPE_SLOT, (Probe("argmin_f64", partial(_argext_method, np.float64, "argmin", -1.0)),)),
    # The stable kind's argsort entry of each 64-bit type, which np.lexsort
    # calls once per key. C's long and long long are two types with a table each.
    Hook("slot.argsort.f64", TYPE_SLOT, (Probe("lexsort_f64", partial(_lexsort, np.float64)),)),
    Hook("slot.argsort.i64", TYPE_SLOT, (Probe("lexsort_i64", partial(_lexsort, np.int64)),)),
    Hook("slot.argsort.u64", TYPE_SLOT, (Probe("lexsort_u64", partial(_lexsort, np.uint64)),)),
    Hook("slot.argsort.longlong", TYPE_SLOT, (Probe("lexsort_i64", partial(_lexsort, np.longlong)),)),
    Hook("slot.argsort.ulonglong", TYPE_SLOT, (Probe("lexsort_u64", partial(_lexsort, np.ulonglong)),)),
    Hook("slot.argsort.f32", TYPE_SLOT, (Probe("lexsort_f32", partial(_lexsort, np.float32)),)),
    Hook("slot.argsort.i32", TYPE_SLOT, (Probe("lexsort_i32", partial(_lexsort, np.int32)),)),
    Hook("slot.argsort.u32", TYPE_SLOT, (Probe("lexsort_u32", partial(_lexsort, np.uint32)),)),
    Hook("loop.clip.f32", INNER_LOOP, (Probe("clip_f32", partial(_clip, np.float32)),)),
    Hook("loop.clip.f64", INNER_LOOP, (Probe("clip_f64", partial(_clip, np.float64)),)),
    *((
        Hook("loop.add.f64", INNER_LOOP, (Probe("add_inplace_f64", partial(_inplace, np.float64, operator.iadd)),)),
        Hook("loop.subtract.f64", INNER_LOOP,
             (Probe("subtract_inplace_f64", partial(_inplace, np.float64, operator.isub)),)),
        Hook("loop.add.f32", INNER_LOOP, (Probe("add_inplace_f32", partial(_inplace, np.float32, operator.iadd)),)),
        Hook("loop.subtract.f32", INNER_LOOP,
             (Probe("subtract_inplace_f32", partial(_inplace, np.float32, operator.isub)),)),
        Hook("loop.multiply.f64", INNER_LOOP,
             (Probe("multiply_inplace_f64", partial(_inplace, np.float64, operator.imul)),)),
        Hook("loop.divide.f64", INNER_LOOP,
             (Probe("divide_inplace_f64", partial(_inplace, np.float64, operator.itruediv)),)),
    ) if HAS_INPLACE_LOOPS else ()),
    *((
        *(Hook(f"loop.{name}.f64", INNER_LOOP, (Probe(f"{name}_f64", partial(_compare, getattr(np, name))),))
          for name in COMPARE_OPERATORS),
    ) if ON_ARM64 else ()),
    *((Hook("loop.remainder.f64", INNER_LOOP, (Probe("remainder_f64", _remainder),)),) if HAS_REMAINDER_LOOP else ()),
    *((Hook("loop.arctan2.f64", INNER_LOOP, (
        *((Probe("atan2_f64", _arctan2, exact_only=True),) if ON_ARM64 else ()),
        Probe("atan2_inexact_f64", _arctan2, inexact=True, ulp=ATAN2_INEXACT_ULP),
    )),) if HAS_ATAN2_INEXACT else ()),
    *((
        Hook("loop.cos.f64", INNER_LOOP, (Probe("cos_inexact_f64", partial(_unary_trig_probe, np.cos), inexact=True, ulp=COS_INEXACT_ULP),)),
        Hook("loop.sin.f64", INNER_LOOP, (Probe("sin_inexact_f64", partial(_unary_trig_probe, np.sin), inexact=True, ulp=SIN_INEXACT_ULP),)),
        Hook("loop.exp.f64", INNER_LOOP, (Probe("exp_inexact_f64", _exp_probe, inexact=True, ulp=EXP_INEXACT_ULP),)),
        Hook("loop.cbrt.f64", INNER_LOOP, (Probe("cbrt_inexact_f64", _cbrt_probe, inexact=True, ulp=CBRT_INEXACT_ULP),)),
        Hook("loop.tanh.f64", INNER_LOOP, (Probe("tanh_inexact_f64", _tanh_probe, inexact=True, ulp=TANH_INEXACT_ULP),)),
        Hook("loop.log.f64", INNER_LOOP, (Probe("log_inexact_f64", _log_probe, inexact=True, ulp=LOG_INEXACT_ULP),)),
        Hook("loop.log1p.f64", INNER_LOOP, (Probe("log1p_inexact_f64", _log1p_probe, inexact=True, ulp=LOG1P_INEXACT_ULP),)),
        Hook("loop.tan.f64", INNER_LOOP, (Probe("tan_inexact_f64", _tan_probe, inexact=True, ulp=TAN_INEXACT_ULP),)),
        Hook("loop.hypot.f64", INNER_LOOP, (Probe("hypot_inexact_f64", _hypot_probe, inexact=True, ulp=HYPOT_INEXACT_ULP),)),
        Hook("loop.arctan2.f32", INNER_LOOP, (Probe("arctan2_inexact_f32", _arctan2_f32_probe, inexact=True, ulp=ATAN2_F32_INEXACT_ULP),)),
        Hook("loop.cos.f32", INNER_LOOP, (Probe("cos_inexact_f32", partial(_unary_trig_f32_probe, np.cos), inexact=True, ulp=COS_F32_INEXACT_ULP),)),
        Hook("loop.sin.f32", INNER_LOOP, (Probe("sin_inexact_f32", partial(_unary_trig_f32_probe, np.sin), inexact=True, ulp=SIN_F32_INEXACT_ULP),)),
        Hook("loop.exp.f32", INNER_LOOP, (Probe("exp_inexact_f32", _exp_f32_probe, inexact=True, ulp=EXP_F32_INEXACT_ULP),)),
        Hook("loop.log.f32", INNER_LOOP, (Probe("log_inexact_f32", _log_f32_probe, inexact=True, ulp=LOG_F32_INEXACT_ULP),)),
        Hook("loop.tanh.f32", INNER_LOOP, (Probe("tanh_inexact_f32", _tanh_f32_probe, inexact=True, ulp=TANH_F32_INEXACT_ULP),)),
    ) if HAS_UNARY_INEXACT else ()),
    *((Hook("loop.power.f64", INNER_LOOP, (
        Probe("pow_int_inexact_f64", _pow_int_probe, inexact=True, ulp=POW_INT_INEXACT_ULP),
        Probe("pow_inexact_f64", _pow_probe, inexact=True, ulp=POW_INEXACT_ULP),
    )),) if HAS_POWER_INEXACT else ()),
    Hook("function.argmax", FUNCTION, (
        Probe("argmax_f32", partial(_argext_function, np.float32, np.argmax, 1.0)),
        Probe("argmax_f64", partial(_argext_function, np.float64, np.argmax, 1.0)),
        Probe("argmax_rows_f32", partial(_argext_rows, np.float32, _argext_rows_function(np.argmax), 1.0)),
        Probe("argmax_rows_f64", partial(_argext_rows, np.float64, _argext_rows_function(np.argmax), 1.0)),
    )),
    Hook("function.argmin", FUNCTION, (
        Probe("argmin_f32", partial(_argext_function, np.float32, np.argmin, -1.0)),
        Probe("argmin_f64", partial(_argext_function, np.float64, np.argmin, -1.0)),
        Probe("argmin_rows_f32", partial(_argext_rows, np.float32, _argext_rows_function(np.argmin), -1.0)),
        Probe("argmin_rows_f64", partial(_argext_rows, np.float64, _argext_rows_function(np.argmin), -1.0)),
    )),
    Hook("function.count_nonzero", FUNCTION, (
        Probe("count_nonzero_i64", partial(_count_nonzero, np.int64)),
        Probe("count_nonzero_f64", partial(_count_nonzero, np.float64)),
    )),
    Hook("function.sum", FUNCTION, (
        Probe("sum_u8", _sum_function),
        Probe("sum_f32", partial(_sum_float, np.float32, np.sum)),
        Probe("sum_f64", partial(_sum_float, np.float64, np.sum)),
        Probe("sum_rows_f64", partial(_sum_rows, np.float64, lambda m: np.sum(m, axis=-1))),
        Probe("sum_rows_f32", partial(_sum_rows, np.float32, lambda m: np.sum(m, axis=-1))),
        Probe("sum_rows_f64", partial(_mean_axis_probe, np.float64, np.sum)),
        Probe("sum_rows_f32", partial(_mean_axis_probe, np.float32, np.sum)),
        Probe("sum_i64", partial(_sum_i64, np.sum)),
    )),
    Hook("function.histogram", FUNCTION, (Probe("histogram_f64", _histogram),)),
    Hook("function.bincount", FUNCTION, (
        Probe("bincount_u8", _bincount),
        Probe("bincount_i16", partial(_bincount_codes, np.int16)),
        Probe("bincount_i64", partial(_bincount_codes, np.int64)),
        Probe("bincount_weights_i64", partial(_bincount_weights, np.int64)),
        Probe("bincount_weights_i32", partial(_bincount_weights, np.int32)),
        Probe("bincount_weights_i16", partial(_bincount_weights, np.int16)),
        Probe("bincount_weights_u8", partial(_bincount_weights, np.uint8)),
    )),
    Hook("function.isin", FUNCTION, (
        Probe("isin_i64", _isin),
        Probe("isin_i32", partial(_isin, np.int32)),
    )),
    Hook("function.interp", FUNCTION, (Probe("interp_f64", _interp), Probe("interp_f64", _interp_converted))),
    Hook("function.compress", FUNCTION, (
        Probe("compress_f32", partial(_compress_function, np.float32, np.compress)),
        Probe("compress_f64", partial(_compress_function, np.float64, np.compress)),
        Probe("compress_u8", partial(_compress_function, np.uint8, np.compress)),
        Probe("compress_i16", partial(_compress_function, np.int16, np.compress)),
    )),
    Hook("function.extract", FUNCTION, (
        Probe("compress_f32", partial(_compress_function, np.float32, np.extract)),
        Probe("compress_f64", partial(_compress_function, np.float64, np.extract)),
        Probe("compress_u8", partial(_compress_function, np.uint8, np.extract)),
        Probe("compress_i16", partial(_compress_function, np.int16, np.extract)),
    )),
    Hook("function.putmask", FUNCTION, (
        Probe("maskfill_f64", partial(_maskfill, _putmask)),
        Probe("maskfill_f32", partial(_maskfill, _putmask, np.float32)),
    )),
    Hook("function.copyto", FUNCTION, (
        Probe("maskfill_f64", partial(_maskfill, _copyto)),
        Probe("maskfill_f32", partial(_maskfill, _copyto, np.float32)),
    )),
    Hook("function.where", FUNCTION, (
        Probe(NONZERO_1D, partial(_nonzero, np.where)),
        Probe("nonzero_2d_bool", partial(_nonzero_2d, np.where)),
        Probe("where_f64", _where),
        Probe("where_f32", partial(_where, np.float32)),
    )),
    Hook("function.clip", FUNCTION, (
        Probe("clip_f32", partial(_clip, np.float32)),
        Probe("clip_f64", partial(_clip, np.float64)),
        Probe("clip_i64", partial(_clip_i64_with, np.clip)),
    )),
    Hook("function.any", FUNCTION, (
        Probe("any_rows_bool", partial(_any_rows, _any_function)),
        Probe("any_cols_bool", partial(_any_cols, _any_cols_function)),
    )),
    Hook("function.round", FUNCTION, (Probe("round_f64", partial(_round_with, np.round)),)),
    Hook("function.around", FUNCTION, (Probe("round_f64", partial(_round_with, np.around)),)),
    Hook("function.median", FUNCTION, (Probe("median_f64", _median), Probe("median_f32", _median_f32))),
    Hook("function.quantile", FUNCTION, (Probe("quantile_f64", _quantile), Probe("quantile_f32", _quantile_f32))),
    Hook("function.percentile", FUNCTION, (
        Probe("percentile_f64", _percentile),
        Probe("percentile_f32", _percentile_f32),
    )),
    Hook("function.unique", FUNCTION, (
        Probe("unique_i64", _unique),
        Probe("unique_counts_i64", _unique_counts),
        Probe("unique_inverse_i64", _unique_inverse),
        Probe("unique_i32", _unique_i32),
        Probe("unique_counts_i32", _unique_counts_i32),
        Probe("unique_inverse_i32", _unique_inverse_i32),
        Probe("unique_radix_i64", partial(_unique_radix, np.int64)),
        Probe("unique_radix_i32", partial(_unique_radix, np.int32)),
    )),
    Hook("function.sort", FUNCTION, (
        Probe("sort_rows_f64", _sort_rows_function),
        Probe("sort_stable_f64", _sort_stable_function),
        Probe("sort_stable_f32", partial(_sort_stable_function, np.float32)),
    )),
    Hook("function.nanmean", FUNCTION, (Probe("nanmean_f64", _nanmean),)),
    Hook("function.nanvar", FUNCTION, (Probe("nanvar_f64", partial(_nanvar, np.nanvar)),)),
    Hook("function.nanstd", FUNCTION, (Probe("nanvar_f64", partial(_nanvar, np.nanstd)),)),
    Hook("function.nanargmax", FUNCTION, (
        Probe("nanargmax_f32", partial(_nanargmax, np.float32)),
        Probe("nanargmax_f64", partial(_nanargmax, np.float64)),
    )),
    Hook("function.mean", FUNCTION, (
        Probe("mean_f64", _mean),
        Probe("mean_f64", partial(_mean_axis_probe, np.float64, np.mean)),
        Probe("mean_f32", partial(_mean_axis_probe, np.float32, np.mean)),
    )),
    Hook("function.var", FUNCTION, (
        Probe("var_f64", partial(_var_std_axis_probe, np.float64, np.var)),
        Probe("var_f32", partial(_var_std_axis_probe, np.float32, np.var)),
    )),
    Hook("function.std", FUNCTION, (
        Probe("std_f64", partial(_var_std_axis_probe, np.float64, np.std)),
        Probe("std_f32", partial(_var_std_axis_probe, np.float32, np.std)),
    )),
    Hook("function.flatnonzero", FUNCTION, (Probe("flatnonzero_bool", _flatnonzero),)),
    Hook("function.ix_", FUNCTION, (Probe("ix_i64", _ix),)),
    Hook("function.take_along_axis", FUNCTION, (
        Probe("take_along_axis_32", partial(_take_along_axis, np.float32)),
        Probe("take_along_axis_64", partial(_take_along_axis, np.float64)),
    )),
    Hook("function.fft.fft", FUNCTION, (
        *((
            Probe("fft_inexact_c128", partial(_fft_c2c_probe, np.fft.fft),
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("fft_cols_inexact_c128", partial(_fft_cols_probe, np.fft.fft),
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("fft_smooth_inexact_c128", partial(_fft_smooth_probe, np.fft.fft),
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("fft_inexact_c64", partial(_fft_c64_probe, np.fft.fft),
                  inexact=True, rel_l2=FFT_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("function.fft.ifft", FUNCTION, (
        *((
            Probe("ifft_inexact_c128", partial(_fft_c2c_probe, np.fft.ifft),
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("ifft_cols_inexact_c128", partial(_fft_cols_probe, np.fft.ifft),
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("ifft_smooth_inexact_c128", partial(_fft_smooth_probe, np.fft.ifft),
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("ifft_inexact_c64", partial(_fft_c64_probe, np.fft.ifft),
                  inexact=True, rel_l2=FFT_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("function.fft.rfft", FUNCTION, (
        *((
            Probe("rfft_inexact_f64", _rfft_probe,
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("rfft_cols_inexact_f64", _rfft_cols_probe,
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("rfft_smooth_inexact_f64", _rfft_smooth_probe,
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("rfft_inexact_f32", _rfft_f32_probe,
                  inexact=True, rel_l2=FFT_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("function.fft.irfft", FUNCTION, (
        *((
            Probe("irfft_inexact_c128", _irfft_probe,
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("irfft_cols_inexact_c128", _irfft_cols_probe,
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("irfft_smooth_inexact_c128", _irfft_smooth_probe,
                  inexact=True, rel_l2=FFT_INEXACT_REL_L2),
            Probe("irfft_inexact_c64", _irfft_c64_probe,
                  inexact=True, rel_l2=FFT_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("function.fft.fft2", FUNCTION, (
        *((
            Probe("fft2_inexact_c128", partial(_fft2_c2c_probe, np.fft.fft2),
                  inexact=True, rel_l2=FFT2_INEXACT_REL_L2),
            Probe("fft2_inexact_c64", partial(_fft2_c64_probe, np.fft.fft2),
                  inexact=True, rel_l2=FFT2_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("function.fft.ifft2", FUNCTION, (
        *((
            Probe("ifft2_inexact_c128", partial(_fft2_c2c_probe, np.fft.ifft2),
                  inexact=True, rel_l2=FFT2_INEXACT_REL_L2),
            Probe("ifft2_inexact_c64", partial(_fft2_c64_probe, np.fft.ifft2),
                  inexact=True, rel_l2=FFT2_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("function.fft.rfft2", FUNCTION, (
        *((
            Probe("rfft2_inexact_f64", _rfft2_f64_probe,
                  inexact=True, rel_l2=FFT2_INEXACT_REL_L2),
            Probe("rfft2_inexact_f32", _rfft2_f32_probe,
                  inexact=True, rel_l2=FFT2_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("function.fft.irfft2", FUNCTION, (
        *((
            Probe("irfft2_inexact_c128", _irfft2_c128_probe,
                  inexact=True, rel_l2=FFT2_INEXACT_REL_L2),
            Probe("irfft2_inexact_c64", _irfft2_c64_probe,
                  inexact=True, rel_l2=FFT2_INEXACT_C64_REL_L2),
        ) if HAS_FFT_INEXACT else ()),
    )),
    Hook("method.astype", METHOD, (
        Probe("cast_u8_f32", _astype),
        Probe("cast_f64_f32", _astype_f64_f32),
        Probe("cast_i16_i64", _astype_i16_i64),
    )),
    Hook("method.sum", METHOD, (
        Probe("sum_u8", _sum_method),
        Probe("sum_f32", partial(_sum_float, np.float32, _sum_method_of)),
        Probe("sum_f64", partial(_sum_float, np.float64, _sum_method_of)),
        Probe("sum_rows_f64", partial(_sum_rows, np.float64, lambda m: m.sum(axis=-1))),
        Probe("sum_rows_f32", partial(_sum_rows, np.float32, lambda m: m.sum(axis=-1))),
        Probe("sum_rows_f64", partial(_mean_axis_probe, np.float64, lambda m, **kw: m.sum(**kw))),
        Probe("sum_rows_f32", partial(_mean_axis_probe, np.float32, lambda m, **kw: m.sum(**kw))),
        Probe("sum_i64", partial(_sum_i64, _sum_method_of)),
    )),
    Hook("method.mean", METHOD, (
        Probe("mean_f64", partial(_mean_axis_probe, np.float64, lambda m, **kw: m.mean(**kw))),
        Probe("mean_f32", partial(_mean_axis_probe, np.float32, lambda m, **kw: m.mean(**kw))),
    )),
    Hook("method.var", METHOD, (
        Probe("var_f64", partial(_var_std_axis_probe, np.float64, lambda m, **kw: m.var(**kw))),
        Probe("var_f32", partial(_var_std_axis_probe, np.float32, lambda m, **kw: m.var(**kw))),
    )),
    Hook("method.std", METHOD, (
        Probe("std_f64", partial(_var_std_axis_probe, np.float64, lambda m, **kw: m.std(**kw))),
        Probe("std_f32", partial(_var_std_axis_probe, np.float32, lambda m, **kw: m.std(**kw))),
    )),
    Hook("method.nonzero", METHOD, (
        Probe(NONZERO_1D, partial(_nonzero, _nonzero_method)),
        Probe("nonzero_2d_bool", partial(_nonzero_2d, _nonzero_method)),
    )),
    Hook("method.cumsum", METHOD, (
        Probe("cumsum_i64", partial(_cumsum, np.int64)),
        Probe("cumsum_f32", partial(_cumsum, np.float32), inexact=True),
        Probe("cumsum_f64", partial(_cumsum, np.float64), inexact=True),
        Probe("cumsum_bool", _cumsum_bool),
        Probe("cumsum_rows_f64", partial(_rows_cumsum, lambda m: m.cumsum(axis=0))),
    )),
    Hook("method.searchsorted", METHOD, (
        Probe("searchsorted_f64", _searchsorted),
        Probe("searchsorted_right_f64", _searchsorted_right),
        Probe("searchsorted_i64", partial(_searchsorted_i64, "left")),
        Probe("searchsorted_right_i64", partial(_searchsorted_i64, "right")),
        Probe("searchsorted_f32", partial(_searchsorted_f32, "left")),
        Probe("searchsorted_right_f32", partial(_searchsorted_f32, "right")),
        Probe("searchsorted_edges_f64", partial(_search_edges, np.float64)),
        Probe("searchsorted_edges_f32", partial(_search_edges, np.float32)),
        Probe("searchsorted_edges_i64", partial(_search_edges, np.int64)),
    )),
    Hook("method.argmax", METHOD, (
        Probe("argmax_f32", partial(_argext_small_method, np.float32, "argmax", 1.0)),
        Probe("argmax_f64", partial(_argext_small_method, np.float64, "argmax", 1.0)),
        Probe("argmax_rows_f32", partial(_argext_rows, np.float32, _argext_rows_method("argmax"), 1.0)),
        Probe("argmax_rows_f64", partial(_argext_rows, np.float64, _argext_rows_method("argmax"), 1.0)),
    )),
    Hook("method.argmin", METHOD, (
        Probe("argmin_f32", partial(_argext_small_method, np.float32, "argmin", -1.0)),
        Probe("argmin_f64", partial(_argext_small_method, np.float64, "argmin", -1.0)),
        Probe("argmin_rows_f32", partial(_argext_rows, np.float32, _argext_rows_method("argmin"), -1.0)),
        Probe("argmin_rows_f64", partial(_argext_rows, np.float64, _argext_rows_method("argmin"), -1.0)),
    )),
    Hook("method.clip", METHOD, (
        Probe("clip_f32", partial(_clip_with, np.float32, _clip_method)),
        Probe("clip_f64", partial(_clip_with, np.float64, _clip_method)),
        Probe("clip_i64", partial(_clip_i64_with, _clip_method)),
    )),
    Hook("ufunc.accumulate", METHOD, (
        Probe("cummax_i64", partial(_cummax, np.maximum)),
        Probe("cummax_i64", partial(_cummax, np.fmax)),
        Probe("cumfmax_f64", _cumfmax),
        Probe("cummax_f64", _cummax_f64),
        Probe("cumsum_rows_f64", partial(_rows_cumsum, np.add.accumulate)),
        Probe("cumprod_rows_f64", _rows_cumprod),
        Probe("cummax_rows_f64", _rows_cummax),
        Probe("cumfmax_rows_f64", _rows_cumfmax),
    )),
    Hook("ufunc.reduceat", METHOD, (
        Probe("fmax_reduce_f64", partial(_reduceat, np.fmax, np.float64)),
        Probe("fmin_reduce_f64", partial(_reduceat, np.fmin, np.float64)),
        Probe("maximum_reduce_f64", partial(_reduceat, np.maximum, np.float64)),
        Probe("minimum_reduce_f64", partial(_reduceat, np.minimum, np.float64)),
        Probe("fmax_reduce_f32", partial(_reduceat, np.fmax, np.float32)),
        Probe("fmin_reduce_f32", partial(_reduceat, np.fmin, np.float32)),
    )),
    Hook("method.any", METHOD, (
        Probe("any_rows_bool", partial(_any_rows, _any_method)),
        Probe("any_cols_bool", partial(_any_cols, _any_cols_method)),
    )),
    Hook("method.round", METHOD, (Probe("round_f64", partial(_round_with, _round_method)),)),
    Hook("method.argsort", METHOD, (
        Probe("argsort_f64", partial(_argsort, np.float64)),
        Probe("argsort_i64", partial(_argsort, np.int64)),
        Probe("argsort_u64", partial(_argsort, np.uint64)),
        Probe("argsort_f32", partial(_argsort, np.float32)),
        Probe("argsort_i32", partial(_argsort, np.int32)),
        Probe("argsort_u32", partial(_argsort, np.uint32)),
        *((Probe("argsort_default_f64", partial(_argsort_default, np.float64)),
           Probe("argsort_default_i64", partial(_argsort_default, np.int64)),
           Probe("argsort_default_u64", partial(_argsort_default, np.uint64)),
           Probe("argsort_default_f32", partial(_argsort_default, np.float32)),
           Probe("argsort_default_i32", partial(_argsort_default, np.int32)),
           Probe("argsort_default_u32", partial(_argsort_default, np.uint32))) if ON_ARM64 else ()),
        *(Probe(f"argsort_{elements}", partial(_argsort_time, f"{elements}64[s]", "stable"))
          for elements in TIME_ELEMENTS),
        *(Probe(f"argsort_default_{elements}", partial(_argsort_time, f"{elements}64[ns]", None))
          for elements in TIME_ELEMENTS if ON_ARM64),
        Probe("argsort_rows_f64", partial(_argsort_rows, np.float64)),
        Probe("argsort_rows_i64", partial(_argsort_rows, np.int64)),
    )),
    Hook("method.sort", METHOD, (
        Probe("sort_rows_f64", partial(_sort_rows_method, np.float64)),
        Probe("sort_rows_i64", partial(_sort_rows_method, np.int64)),
        Probe("sort_stable_f64", partial(_sort_stable_method, np.float64)),
        Probe("sort_stable_i64", partial(_sort_stable_method, np.int64)),
        Probe("sort_stable_u64", partial(_sort_stable_method, np.uint64)),
        Probe("sort_stable_f32", partial(_sort_stable_method, np.float32)),
        Probe("sort_stable_i32", partial(_sort_stable_method, np.int32)),
        Probe("sort_stable_u32", partial(_sort_stable_method, np.uint32)),
    )),
    Hook("method.take", METHOD, (
        Probe("take_32", partial(_take_method, np.float32)),
        Probe("take_64", partial(_take_method, np.float64)),
    )),
    Hook("index.get", INDEXING, (
        Probe("take_32", partial(_take_index, np.float32)),
        Probe("take_64", partial(_take_index, np.float64)),
        Probe("compress_f32", partial(_compress, np.float32)),
        Probe("compress_f64", partial(_compress, np.float64)),
        # The kernels move bits, so int32 goes to the float32 one.
        Probe("compress_f32", partial(_compress, np.int32)),
        # int8 and bool go to compress_u8, uint16 to compress_i16.
        Probe("compress_u8", partial(_compress, np.uint8)),
        Probe("compress_u8", partial(_compress, np.bool_)),
        Probe("compress_i16", partial(_compress, np.int16)),
    )),
    Hook("method.put", METHOD, (
        Probe("scatter_f64", partial(_scatter, _put)),
        Probe("scatter_f32", partial(_scatter, _put, np.float32)),
    )),
    Hook("index.set", INDEXING, (
        Probe("maskfill_f64", partial(_maskfill, _assign)),
        Probe("maskfill_f32", partial(_maskfill, _assign, np.float32)),
        # The kernels move bits: int64 goes to the float64 one, int32 to the
        # float32 one.
        Probe("maskfill_f64", partial(_maskfill, _assign, np.int64, PROBE_INT_FILL)),
        Probe("maskfill_f32", partial(_maskfill, _assign, np.int32, PROBE_INT_FILL)),
        Probe("maskscatter_64", partial(_maskscatter, np.float64)),
        Probe("maskscatter_32", partial(_maskscatter, np.float32)),
        Probe("scatter_f64", partial(_scatter, _assign_at)),
        Probe("scatter_f32", partial(_scatter, _assign_at, np.float32)),
        # The loops move bits as well, and take a scalar.
        Probe("scatter_f64", partial(_scatter, _assign_at, np.int64, PROBE_INT_FILL)),
        Probe("scatter_f32", partial(_scatter, _assign_at, np.float32, PROBE_FILL)),
    )),
    # bottleneck's functions, applied only when bottleneck is imported.
    *(Hook(f"bottleneck.{function}", BOTTLENECK,
           (Probe(f"{function}_cols_f64", partial(_bottleneck, function)),
            Probe(f"{function}_rows_f64", partial(_bottleneck_rows, function)),
            Probe(f"{function}_all_f64", partial(_bottleneck_all, function))),
           module=BOTTLENECK_MODULE)
      for function in ("nanmean", "nanstd", "nanmin", "nanmax")),
    Hook("bottleneck.nanmedian", BOTTLENECK, (Probe("nanmedian_f64", _bn_nanmedian),), module=BOTTLENECK_MODULE),
    # scipy.special ufuncs, applied only under install(inexact=True) once scipy.special is imported.
    *((
        Hook("scipy.erf.f64", INNER_LOOP,
             (Probe("erf_inexact_f64", partial(_scipy_unary_probe, ERF, np.float64, -6.0, 6.0),
                    inexact=True, ulp=ERF_INEXACT_ULP),),
             module=SCIPY_SPECIAL_MODULE),
        Hook("scipy.erfc.f64", INNER_LOOP,
             (Probe("erfc_inexact_f64", partial(_scipy_unary_probe, ERFC, np.float64, -6.0, 6.0),
                    inexact=True, ulp=ERFC_INEXACT_ULP),),
             module=SCIPY_SPECIAL_MODULE),
        Hook("scipy.expit.f64", INNER_LOOP,
             (Probe("expit_inexact_f64", partial(_scipy_unary_probe, EXPIT, np.float64, -10.0, 10.0),
                    inexact=True, ulp=EXPIT_INEXACT_ULP),),
             module=SCIPY_SPECIAL_MODULE),
        Hook("scipy.erf.f32", INNER_LOOP,
             (Probe("erf_inexact_f32", partial(_scipy_unary_probe, ERF, np.float32, -4.0, 4.0),
                    inexact=True, ulp=ERF_F32_INEXACT_ULP),),
             module=SCIPY_SPECIAL_MODULE),
        Hook("scipy.erfc.f32", INNER_LOOP,
             (Probe("erfc_inexact_f32", partial(_scipy_unary_probe, ERFC, np.float32, -4.0, 10.0),
                    inexact=True, ulp=ERFC_F32_INEXACT_ULP),),
             module=SCIPY_SPECIAL_MODULE),
        Hook("scipy.expit.f32", INNER_LOOP,
             (Probe("expit_inexact_f32", partial(_scipy_unary_probe, EXPIT, np.float32, -10.0, 10.0),
                    inexact=True, ulp=EXPIT_F32_INEXACT_ULP),),
             module=SCIPY_SPECIAL_MODULE),
    ) if HAS_SCIPY_INEXACT else ()),
    # Cython method hooks on numpy.random.Generator (PCG64).
    Hook("random.standard_normal", FUNCTION, (
        Probe("standard_normal_f64", _random_standard_normal),
        Probe("standard_normal_f32", _random_standard_normal_f32),
    )),
    Hook("random.normal", FUNCTION, (Probe("normal_f64", _random_normal),)),
    Hook("random.random", FUNCTION, (
        Probe("random_f64", _random_random),
        Probe("random_f32", _random_random_f32),
    )),
    Hook("random.uniform", FUNCTION, (Probe("uniform_f64", _random_uniform),)),
    Hook("random.standard_exponential", FUNCTION, (
        Probe("standard_exponential_f64", partial(_random_standard_exponential, np.float64)),
        Probe("standard_exponential_f32", partial(_random_standard_exponential, np.float32)),
    )),
    Hook("random.exponential", FUNCTION, (Probe("exponential_f64", _random_exponential),)),
    # After the others, whose probes check their state with draws of `integers`.
    Hook("random.integers", FUNCTION, (
        *(Probe(kernel, partial(_random_integers, dtype)) for kernel, dtype in INTEGERS_KERNELS),
        Probe("integers_bool", _random_integers_bool),
    )),
    # The same kind of hook on the legacy numpy.random.RandomState (MT19937).
    Hook("random_state.random_sample", FUNCTION, (
        Probe("legacy_random_sample_f64", partial(_random_legacy, "rand")),
    )),
    Hook("random_state.standard_normal", FUNCTION, (
        Probe("legacy_standard_normal_f64", partial(_random_legacy, "randn")),
    )),
    # The ufunc lane, last: the inner-loop hooks above can change which loop
    # NumPy hands it.
    Hook("ufunc.call", UFUNC, (
        Probe("ufunc_lane", _lane_add),
        Probe("ufunc_lane", _lane_number_f32),
        Probe("ufunc_lane", _lane_compare),
        Probe("ufunc_lane", _lane_row),
        Probe("ufunc_lane", _lane_inplace),
        Probe("ufunc_lane", _lane_flags),
    )),
)

# The hooks in bottleneck, which install(bottleneck=False) leaves out.
BOTTLENECK_HOOKS = tuple(hook.name for hook in HOOKS if hook.module == BOTTLENECK_MODULE)
# The hooks in scipy.special, applied only under install(inexact=True).
SCIPY_HOOKS = tuple(hook.name for hook in HOOKS if hook.module == SCIPY_SPECIAL_MODULE)

# The hooks that deliver the compress kernels: `x[mask]`, `np.compress` and `np.extract`.
COMPRESS_HOOKS = ("index.get", "function.compress", "function.extract")

# Every kernel, and every loop built into the binding, in the order the report
# lists them. The rows of one operation are adjacent.
KERNELS: tuple[KernelInfo, ...] = (
    KernelInfo("argmax_f32", "np.argmax", "float32", "argmax", ("slot.argmax.f32", "function.argmax", "method.argmax")),
    KernelInfo("argmax_f64", "np.argmax", "float64", "argmax", ("slot.argmax.f64", "function.argmax", "method.argmax")),
    # Loops built into the binding, for rows too narrow for the kernels in
    # np.argmax(m, axis=1) and m.argmax(axis=1); wider rows count under the
    # kernels above.
    KernelInfo("argmax_rows_f32", "argmax(axis=1)", "float32", "argmax", ("function.argmax", "method.argmax"), builtin=True),
    KernelInfo("argmax_rows_f64", "argmax(axis=1)", "float64", "argmax", ("function.argmax", "method.argmax"), builtin=True),
    # The argmax kernels serving np.nanargmax on an array without NaN, counted apart.
    KernelInfo("nanargmax_f32", "np.nanargmax", "float32", "nanargmax", ("function.nanargmax",),
               served_by="argmax_f32"),
    KernelInfo("nanargmax_f64", "np.nanargmax", "float64", "nanargmax", ("function.nanargmax",),
               served_by="argmax_f64"),
    KernelInfo("argmin_f32", "np.argmin", "float32", "argmin", ("slot.argmin.f32", "function.argmin", "method.argmin")),
    KernelInfo("argmin_f64", "np.argmin", "float64", "argmin", ("slot.argmin.f64", "function.argmin", "method.argmin")),
    KernelInfo("argmin_rows_f32", "argmin(axis=1)", "float32", "argmin", ("function.argmin", "method.argmin"), builtin=True),
    KernelInfo("argmin_rows_f64", "argmin(axis=1)", "float64", "argmin", ("function.argmin", "method.argmin"), builtin=True),
    KernelInfo("clip_f32", "np.clip", "float32", "clip", ("loop.clip.f32", "function.clip", "method.clip"),
               alias=ON_X86_64),
    KernelInfo("clip_f64", "np.clip", "float64", "clip", ("loop.clip.f64", "function.clip", "method.clip"),
               alias=ON_X86_64),
    # A loop built into the binding, for short arrays.
    KernelInfo("clip_i64", "np.clip", "int64", "clip", ("function.clip", "method.clip"), builtin=True),
    KernelInfo("compress_f32", "x[mask]", "float32", "compress", COMPRESS_HOOKS, declines=True),
    KernelInfo("compress_f64", "x[mask]", "float64", "compress", COMPRESS_HOOKS, declines=True),
    # Each also counts the other element types of its width: int8 and bool,
    # and uint16.
    KernelInfo("compress_u8", "x[mask]", "uint8", "compress", COMPRESS_HOOKS),
    KernelInfo("compress_i16", "x[mask]", "int16", "compress", COMPRESS_HOOKS),
    # A loop built into the binding: gathering by an integer index, a[idx] and
    # np.take, on any integer or float type of the width, whole rows of a
    # matrix included.
    KernelInfo("take_32", "a[idx], np.take", "32-bit", "take", ("index.get", "method.take"), builtin=True),
    KernelInfo("take_64", "a[idx], np.take", "64-bit", "take", ("index.get", "method.take"), builtin=True),
    KernelInfo("take_along_axis_32", "np.take_along_axis", "32-bit", "take_along_axis",
               ("function.take_along_axis",), builtin=True),
    KernelInfo("take_along_axis_64", "np.take_along_axis", "64-bit", "take_along_axis",
               ("function.take_along_axis",), builtin=True),
    KernelInfo("maskfill_f32", "x[mask] = v", "float32", "maskfill", ("index.set", "function.putmask", "function.copyto")),
    KernelInfo("maskfill_f64", "x[mask] = v", "float64", "maskfill", ("index.set", "function.putmask", "function.copyto")),
    KernelInfo("maskscatter_32", "x[mask] = array_v", "32-bit", "maskfill", ("index.set",), builtin=True),
    KernelInfo("maskscatter_64", "x[mask] = array_v", "64-bit", "maskfill", ("index.set",), builtin=True),
    # Loops built into the binding: writes through an integer index, x[idx] =
    # v and np.put. Each moves bits, so each also counts the integer types of
    # its width.
    KernelInfo("scatter_f32", "x[idx] = v", "float32", "scatter", ("index.set", "method.put"), builtin=True),
    KernelInfo("scatter_f64", "x[idx] = v", "float64", "scatter", ("index.set", "method.put"), builtin=True),
    # One-dimensional nonzero: nonzero_from_bool serves it (NONZERO_1D), and
    # nonzero_bool, the same kernel counting from 0, is not installed.
    KernelInfo("nonzero_bool", "np.nonzero", "bool", "nonzero", (), unbound_reason=NONZERO_BOOL_NOT_INSTALLED,
               declines=True),
    KernelInfo("nonzero_from_bool", "np.nonzero", "bool", "nonzero", NONZERO_HOOKS, declines=True),
    # The same call on a C-ordered matrix.
    KernelInfo("nonzero_2d_bool", "np.nonzero, matrix", "bool", "nonzero", NONZERO_HOOKS, declines=True),
    # The nonzero kernel serving np.flatnonzero, counted apart.
    KernelInfo("flatnonzero_bool", "np.flatnonzero", "bool", "flatnonzero", ("function.flatnonzero",),
               served_by=NONZERO_1D),
    KernelInfo("cumsum_i64", "np.cumsum", "int64", "cumsum", ("method.cumsum",)),
    KernelInfo("cumsum_f32", "np.cumsum", "float32", "cumsum", ("method.cumsum",)),
    KernelInfo("cumsum_f64", "np.cumsum", "float64", "cumsum", ("method.cumsum",)),
    KernelInfo("cumsum_bool", "np.cumsum", "bool", "cumsum", ("method.cumsum",)),
    # A loop built into the binding: the sum down the columns of a matrix.
    KernelInfo("cumsum_rows_f64", "np.cumsum axis=0", "float64", "cumsum", ("method.cumsum", "ufunc.accumulate"),
               builtin=True),
    KernelInfo("cast_u8_f32", "x.astype(float32)", "uint8", "astype", ("method.astype",)),
    # Loops built into the binding for short arrays, whose compiled C no
    # kernel could beat: float64 to float32 and int16 to int64.
    KernelInfo("cast_f64_f32", "x.astype(float32)", "float64", "astype", ("method.astype",), builtin=True),
    KernelInfo("cast_i16_i64", "x.astype(int64)", "int16", "astype", ("method.astype",), builtin=True),
    KernelInfo("sum_u8", "np.sum", "uint8", "sum", ("function.sum", "method.sum")),
    KernelInfo("sum_f32", "np.sum", "float32", "sum", ("function.sum", "method.sum"), declines=True),
    KernelInfo("sum_f64", "np.sum", "float64", "sum", ("function.sum", "method.sum"), declines=True),
    # Loops built into the binding: reductions along any single axis or
    # contiguous tuple of axes (and whole-array for mean/var/std).
    KernelInfo("sum_rows_f32", "np.sum(x, axis=...)", "float32", "sum", ("function.sum", "method.sum"), builtin=True),
    KernelInfo("sum_rows_f64", "np.sum(x, axis=...)", "float64", "sum", ("function.sum", "method.sum"), builtin=True),
    # A loop built into the binding for short arrays: np.sum and x.sum() on
    # int64, whose compiled C no kernel could beat.
    KernelInfo("sum_i64", "np.sum", "int64", "sum", ("function.sum", "method.sum"), builtin=True),
    # General axis reductions for mean, var, and std (reusing sum_f64/sum_f32
    # on inner == 1 and column-tiled C loops on inner > 1).
    KernelInfo("mean_f64", "np.mean", "float64", "mean", ("function.mean", "method.mean"), builtin=True),
    KernelInfo("mean_f32", "np.mean", "float32", "mean", ("function.mean", "method.mean"), builtin=True),
    KernelInfo("var_f64", "np.var", "float64", "var", ("function.var", "method.var"), builtin=True),
    KernelInfo("var_f32", "np.var", "float32", "var", ("function.var", "method.var"), builtin=True),
    KernelInfo("std_f64", "np.std", "float64", "std", ("function.std", "method.std"), builtin=True),
    KernelInfo("std_f32", "np.std", "float32", "std", ("function.std", "method.std"), builtin=True),
    KernelInfo("nanmean_f64", "np.nanmean", "float64", "nanmean", ("function.nanmean",)),
    # np.nanstd is the square root of np.nanvar, taken by the binding.
    KernelInfo("nanvar_f64", "np.nanvar, nanstd", "float64", "nanvar", ("function.nanvar", "function.nanstd")),
    KernelInfo("count_nonzero_i64", "np.count_nonzero", "int64", "count_nonzero", ("function.count_nonzero",)),
    KernelInfo("count_nonzero_f64", "np.count_nonzero", "float64", "count_nonzero", ("function.count_nonzero",)),
    KernelInfo("histogram_f64", "np.histogram", "float64", "histogram", ("function.histogram",)),
    KernelInfo("bincount_u8", "np.bincount", "uint8", "bincount", ("function.bincount",)),
    KernelInfo("bincount_i16", "np.bincount", "int16", "bincount", ("function.bincount",)),
    KernelInfo("bincount_i64", "np.bincount", "int64", "bincount", ("function.bincount",)),
    KernelInfo("bincount_weights_i64", "bincount(weights)", "int64", "bincount", ("function.bincount",), builtin=True),
    KernelInfo("bincount_weights_i32", "bincount(weights)", "int32", "bincount", ("function.bincount",), builtin=True),
    KernelInfo("bincount_weights_i16", "bincount(weights)", "int16", "bincount", ("function.bincount",), builtin=True),
    KernelInfo("bincount_weights_u8", "bincount(weights)", "uint8", "bincount", ("function.bincount",), builtin=True),
    KernelInfo("isin_i64", "np.isin", "int64", "isin", ("function.isin",)),
    KernelInfo("isin_i32", "np.isin", "int32", "isin", ("function.isin",)),
    KernelInfo("searchsorted_f64", "np.searchsorted", "float64", "searchsorted", ("method.searchsorted",)),
    # Indented under the row above: the same call with one argument more, in a
    # column the report keeps to 19 characters.
    KernelInfo("searchsorted_right_f64", "  side='right'", "float64", "searchsorted", ("method.searchsorted",)),
    KernelInfo("searchsorted_f32", "np.searchsorted", "float32", "searchsorted", ("method.searchsorted",)),
    KernelInfo("searchsorted_right_f32", "  side='right'", "float32", "searchsorted", ("method.searchsorted",)),
    KernelInfo("searchsorted_i64", "np.searchsorted", "int64", "searchsorted", ("method.searchsorted",)),
    KernelInfo("searchsorted_right_i64", "  side='right'", "int64", "searchsorted", ("method.searchsorted",)),
    # Loops built into the binding: a search of a sorted array of a few
    # elements, such as bin edges, counts the elements below each needle.
    # Each serves both sides, and the float64 one float32 needles too. The
    # limits differ by architecture (SEARCH_EDGES_MAX_F64 and the others).
    KernelInfo("searchsorted_edges_f64", f"searchsorted <= {SEARCH_EDGES_MAX_F64}", "float64", "searchsorted",
               ("method.searchsorted",), builtin=True),
    KernelInfo("searchsorted_edges_f32", f"searchsorted <= {SEARCH_EDGES_MAX_F32}", "float32", "searchsorted",
               ("method.searchsorted",), builtin=True),
    KernelInfo("searchsorted_edges_i64", f"searchsorted <= {SEARCH_EDGES_MAX_I64}", "int64", "searchsorted",
               ("method.searchsorted",), builtin=True),
    KernelInfo("interp_f64", "np.interp", "float64", "interp", ("function.interp",)),
    KernelInfo("where_f32", "np.where(c, a, b)", "float32", "where", ("function.where",)),
    KernelInfo("where_f64", "np.where(c, a, b)", "float64", "where", ("function.where",)),
    # np.maximum.accumulate does not fit the report's column of 19 characters.
    KernelInfo("cummax_i64", "maximum.accumulate", "int64", "accumulate", ("ufunc.accumulate",)),
    KernelInfo("cummax_f64", "maximum.accumulate", "float64", "accumulate", ("ufunc.accumulate",), declines=True),
    KernelInfo("cumfmax_f64", "fmax.accumulate", "float64", "accumulate", ("ufunc.accumulate",), declines=True),
    # Loops built into the binding: accumulations down the columns of a matrix.
    KernelInfo("cumprod_rows_f64", "np.cumprod axis=0", "float64", "accumulate", ("ufunc.accumulate",),
               builtin=True),
    KernelInfo("cummax_rows_f64", "maximum.acc axis=0", "float64", "accumulate", ("ufunc.accumulate",),
               builtin=True),
    KernelInfo("cumfmax_rows_f64", "fmax.acc axis=0", "float64", "accumulate", ("ufunc.accumulate",),
               builtin=True),
    KernelInfo("fmax_reduce_f64", "fmax.reduceat", "float64", "reduceat", ("ufunc.reduceat",), declines=True),
    KernelInfo("fmax_reduce_f32", "fmax.reduceat", "float32", "reduceat", ("ufunc.reduceat",), declines=True),
    KernelInfo("fmin_reduce_f64", "fmin.reduceat", "float64", "reduceat", ("ufunc.reduceat",), declines=True),
    KernelInfo("fmin_reduce_f32", "fmin.reduceat", "float32", "reduceat", ("ufunc.reduceat",), declines=True),
    KernelInfo("maximum_reduce_f64", "maximum.reduceat", "float64", "reduceat", ("ufunc.reduceat",), declines=True),
    KernelInfo("minimum_reduce_f64", "minimum.reduceat", "float64", "reduceat", ("ufunc.reduceat",), declines=True),
    KernelInfo("any_rows_bool", "m.any(axis=1)", "bool", "any", ("method.any", "function.any")),
    KernelInfo("any_cols_bool", "m.any(axis=0)", "bool", "any", ("method.any", "function.any")),
    KernelInfo("unique_i64", "np.unique", "int64", "unique", ("function.unique",)),
    # Indented under the row above: the same call asking for counts, an
    # inverse or first indices. The counts are taken for each of them; the
    # inverse kernel runs as well when the inverse is asked for.
    KernelInfo("unique_counts_i64", "  counts, inverse", "int64", "unique", ("function.unique",)),
    KernelInfo("unique_inverse_i64", "  return_inverse", "int64", "unique", ("function.unique",)),
    KernelInfo("unique_i32", "np.unique", "int32", "unique", ("function.unique",)),
    KernelInfo("unique_counts_i32", "  counts, inverse", "int32", "unique", ("function.unique",)),
    KernelInfo("unique_inverse_i32", "  return_inverse", "int32", "unique", ("function.unique",)),
    KernelInfo("unique_radix_i64", "np.unique (wide)", "int64", "unique", ("function.unique",), builtin=True),
    KernelInfo("unique_radix_i32", "np.unique (wide)", "int32", "unique", ("function.unique",), builtin=True),
    # The C library's atan2 as macOS computes it, on ARM64; install() keeps it
    # only where the C library gives the same bits (docs/atan2-design.md).
    KernelInfo("atan2_f64", "np.arctan2", "float64", ATAN2, ("loop.arctan2.f64",),
               unbound_reason=None if ON_ARM64 else ATAN2_ARM64_ONLY,
               superseded_by_inexact="atan2_inexact_f64" if ON_ARM64 else None),
    # Clean-room minimax polynomial atan2, within 1 ULP of NumPy, on ARM64 and
    # x86-64 under install(inexact=True) (docs/atan2-design.md).
    KernelInfo("atan2_inexact_f64", "np.arctan2", "float64", ATAN2, ("loop.arctan2.f64",),
               unbound_reason=None if HAS_ATAN2_INEXACT else ATAN2_INEXACT_NOT_BUILT),
    # Clean-room unary transcendental/root kernels (<= 1 ULP from exact) on
    # ARM64 and x86-64 under install(inexact=True) (docs/lazy-inexact-design.md).
    KernelInfo("cos_inexact_f64", "np.cos", "float64", COS, ("loop.cos.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("sin_inexact_f64", "np.sin", "float64", SIN, ("loop.sin.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("exp_inexact_f64", "np.exp", "float64", EXP, ("loop.exp.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("cbrt_inexact_f64", "np.cbrt", "float64", CBRT, ("loop.cbrt.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("tanh_inexact_f64", "np.tanh", "float64", TANH, ("loop.tanh.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("log_inexact_f64", "np.log", "float64", LOG, ("loop.log.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("log1p_inexact_f64", "np.log1p", "float64", LOG1P, ("loop.log1p.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("tan_inexact_f64", "np.tan", "float64", TAN, ("loop.tan.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("hypot_inexact_f64", "np.hypot", "float64", HYPOT, ("loop.hypot.f64",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    # Clean-room float32 math kernels (<= 1 ULP from exact) on ARM64 and
    # x86-64 under install(inexact=True) (docs/float32-math-design.md).
    KernelInfo("cos_inexact_f32", "np.cos", "float32", COS, ("loop.cos.f32",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("sin_inexact_f32", "np.sin", "float32", SIN, ("loop.sin.f32",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("exp_inexact_f32", "np.exp", "float32", EXP, ("loop.exp.f32",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("log_inexact_f32", "np.log", "float32", LOG, ("loop.log.f32",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("tanh_inexact_f32", "np.tanh", "float32", TANH, ("loop.tanh.f32",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("arctan2_inexact_f32", "np.arctan2", "float32", ATAN2, ("loop.arctan2.f32",),
               unbound_reason=None if HAS_UNARY_INEXACT else UNARY_INEXACT_NOT_BUILT),
    # Clean-room float64 power kernels (<= 1 ULP from exact) on ARM64 and
    # x86-64 under install(inexact=True) (docs/power-design.md).
    KernelInfo("pow_int_inexact_f64", "np.power (int k)", "float64", POWER, ("loop.power.f64",),
               unbound_reason=None if HAS_POWER_INEXACT else POWER_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("pow_inexact_f64", "np.power", "float64", POWER, ("loop.power.f64",),
               unbound_reason=None if HAS_POWER_INEXACT else POWER_INEXACT_NOT_BUILT, alias=True),
    # Clean-room scipy.special ufunc kernels on ARM64 and x86-64 under
    # install(inexact=True) (docs/scipy-special-design.md).
    KernelInfo("erf_inexact_f64", "scipy.special.erf", "float64", ERF, ("scipy.erf.f64",),
               unbound_reason=None if HAS_SCIPY_INEXACT else SCIPY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("erfc_inexact_f64", "scipy.special.erfc", "float64", ERFC, ("scipy.erfc.f64",),
               unbound_reason=None if HAS_SCIPY_INEXACT else SCIPY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("expit_inexact_f64", "scipy.special.expit", "float64", EXPIT, ("scipy.expit.f64",),
               unbound_reason=None if HAS_SCIPY_INEXACT else SCIPY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("erf_inexact_f32", "scipy.special.erf", "float32", ERF, ("scipy.erf.f32",),
               unbound_reason=None if HAS_SCIPY_INEXACT else SCIPY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("erfc_inexact_f32", "scipy.special.erfc", "float32", ERFC, ("scipy.erfc.f32",),
               unbound_reason=None if HAS_SCIPY_INEXACT else SCIPY_INEXACT_NOT_BUILT, alias=True),
    KernelInfo("expit_inexact_f32", "scipy.special.expit", "float32", EXPIT, ("scipy.expit.f32",),
               unbound_reason=None if HAS_SCIPY_INEXACT else SCIPY_INEXACT_NOT_BUILT, alias=True),
    # Clean-room FFT/IFFT/RFFT/IRFFT (1D pow2 c128, cross-column batch c128,
    # smooth 2-3-5 c128, and pow2 c64) on ARM64 and x86-64 under
    # install(inexact=True) (docs/fft-design.md).
    KernelInfo("fft_inexact_c128", "np.fft.fft", "complex128", "fft", ("function.fft.fft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, declines=True),
    KernelInfo("ifft_inexact_c128", "np.fft.ifft", "complex128", "ifft", ("function.fft.ifft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c128"),
    KernelInfo("rfft_inexact_f64", "np.fft.rfft", "float64", "rfft", ("function.fft.rfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c128"),
    KernelInfo("irfft_inexact_c128", "np.fft.irfft", "complex128", "irfft", ("function.fft.irfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c128"),
    KernelInfo("fft_cols_inexact_c128", "np.fft.fft (axis=0)", "complex128", "fft", ("function.fft.fft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, declines=True),
    KernelInfo("ifft_cols_inexact_c128", "np.fft.ifft (axis=0)", "complex128", "ifft", ("function.fft.ifft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_cols_inexact_c128"),
    KernelInfo("fft_smooth_inexact_c128", "np.fft.fft (2-3-5)", "complex128", "fft", ("function.fft.fft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, declines=True),
    KernelInfo("ifft_smooth_inexact_c128", "np.fft.ifft (2-3-5)", "complex128", "ifft", ("function.fft.ifft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_smooth_inexact_c128"),
    KernelInfo("rfft_smooth_inexact_f64", "np.fft.rfft (2-3-5)", "float64", "rfft", ("function.fft.rfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_smooth_inexact_c128"),
    KernelInfo("irfft_smooth_inexact_c128", "np.fft.irfft (2-3-5)", "complex128", "irfft", ("function.fft.irfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_smooth_inexact_c128"),
    KernelInfo("fft_inexact_c64", "np.fft.fft", "complex64", "fft", ("function.fft.fft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, declines=True),
    KernelInfo("ifft_inexact_c64", "np.fft.ifft", "complex64", "ifft", ("function.fft.ifft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c64"),
    KernelInfo("rfft_inexact_f32", "np.fft.rfft", "float32", "rfft", ("function.fft.rfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c64"),
    KernelInfo("irfft_inexact_c64", "np.fft.irfft", "complex64", "irfft", ("function.fft.irfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c64"),
    KernelInfo("rfft_cols_inexact_f64", "np.fft.rfft (axis=0)", "float64", "rfft", ("function.fft.rfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_cols_inexact_c128"),
    KernelInfo("irfft_cols_inexact_c128", "np.fft.irfft (axis=0)", "complex128", "irfft", ("function.fft.irfft",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_cols_inexact_c128"),
    KernelInfo("fft2_inexact_c128", "np.fft.fft2", "complex128", "fft2", ("function.fft.fft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c128"),
    KernelInfo("ifft2_inexact_c128", "np.fft.ifft2", "complex128", "ifft2", ("function.fft.ifft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c128"),
    KernelInfo("rfft2_inexact_f64", "np.fft.rfft2", "float64", "rfft2", ("function.fft.rfft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c128"),
    KernelInfo("irfft2_inexact_c128", "np.fft.irfft2", "complex128", "irfft2", ("function.fft.irfft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c128"),
    KernelInfo("fft2_inexact_c64", "np.fft.fft2", "complex64", "fft2", ("function.fft.fft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c64"),
    KernelInfo("ifft2_inexact_c64", "np.fft.ifft2", "complex64", "ifft2", ("function.fft.ifft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c64"),
    KernelInfo("rfft2_inexact_f32", "np.fft.rfft2", "float32", "rfft2", ("function.fft.rfft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c64"),
    KernelInfo("irfft2_inexact_c64", "np.fft.irfft2", "complex64", "irfft2", ("function.fft.irfft2",),
               unbound_reason=None if HAS_FFT_INEXACT else FFT_INEXACT_NOT_BUILT, served_by="fft_inexact_c64"),
    # The stable kinds only: kind='stable', kind='mergesort' and stable=True.
    KernelInfo("argsort_f64", "np.argsort, stable", "float64", "argsort", ("method.argsort",)),
    KernelInfo("argsort_i64", "np.argsort, stable", "int64", "argsort", ("method.argsort",)),
    KernelInfo("argsort_u64", "np.argsort, stable", "uint64", "argsort", ("method.argsort",)),
    KernelInfo("argsort_f32", "np.argsort, stable", "float32", "argsort", ("method.argsort",)),
    KernelInfo("argsort_i32", "np.argsort, stable", "int32", "argsort", ("method.argsort",)),
    KernelInfo("argsort_u32", "np.argsort, stable", "uint32", "argsort", ("method.argsort",)),
    # Loops built into the binding: sorts along the rows of a matrix of 1 to
    # 16 columns, np.sort(m, axis=1), m.sort(axis=1) and np.argsort(m, axis=1).
    KernelInfo("argsort_rows_f64", "argsort(axis=1)", "float64", "argsort", ("method.argsort",), builtin=True),
    KernelInfo("argsort_rows_i64", "argsort(axis=1)", "int64", "argsort", ("method.argsort",), builtin=True),
    KernelInfo("sort_rows_f64", "sort(axis=1)", "float64", "sort", ("function.sort", "method.sort"), builtin=True),
    KernelInfo("sort_rows_i64", "sort(axis=1)", "int64", "sort", ("function.sort", "method.sort"), builtin=True),
    # The argsort kernels serving three other calls, counted apart: a stable
    # sort of a one-dimensional array's values (np.sort(x, kind='stable') and
    # x.sort(kind='stable')), np.argsort of the default kind, and each key of
    # np.lexsort, counted once per key.
    *(KernelInfo(f"sort_stable_{suffix}", "np.sort, stable", elements, "sort", ("function.sort", "method.sort"),
                 served_by=f"argsort_{suffix}")
      for suffix, elements in (("f64", "float64"), ("i64", "int64"), ("u64", "uint64"),
                               ("f32", "float32"), ("i32", "int32"), ("u32", "uint32"))),
    # The default kind, and kind='quicksort', of an array with no two equal
    # elements; one with ties is NumPy's. ARM64 only: on x86-64 NumPy's
    # vector argsort is faster (argsort_default_taken in hook_method.c).
    *(KernelInfo(f"argsort_default_{suffix}", "np.argsort", elements, "argsort", ("method.argsort",),
                 unbound_reason=None if ON_ARM64 else ARGSORT_DEFAULT_ARM64_ONLY, served_by=f"argsort_{suffix}")
      for suffix, elements in (("f64", "float64"), ("i64", "int64"), ("u64", "uint64"),
                               ("f32", "float32"), ("i32", "int32"), ("u32", "uint32"))),
    # datetime64 and timedelta64 of any unit, NaT included, by the int64
    # kernel on keys that put NaT last: the stable kinds, and on ARM64 the
    # default kind without ties.
    *(KernelInfo(f"argsort_{elements}", "np.argsort, stable", f"{elements}64", "argsort", ("method.argsort",),
                 served_by="argsort_i64")
      for elements in TIME_ELEMENTS),
    *(KernelInfo(f"argsort_default_{elements}", "np.argsort", f"{elements}64", "argsort", ("method.argsort",),
                 unbound_reason=None if ON_ARM64 else ARGSORT_DEFAULT_ARM64_ONLY, served_by="argsort_i64")
      for elements in TIME_ELEMENTS),
    KernelInfo("lexsort_f64", "np.lexsort", "float64", "lexsort", ("slot.argsort.f64",), served_by="argsort_f64"),
    KernelInfo("lexsort_i64", "np.lexsort", "int64", "lexsort", ("slot.argsort.i64", "slot.argsort.longlong"),
               served_by="argsort_i64"),
    KernelInfo("lexsort_u64", "np.lexsort", "uint64", "lexsort", ("slot.argsort.u64", "slot.argsort.ulonglong"),
               served_by="argsort_u64"),
    KernelInfo("lexsort_f32", "np.lexsort", "float32", "lexsort", ("slot.argsort.f32",), served_by="argsort_f32"),
    KernelInfo("lexsort_i32", "np.lexsort", "int32", "lexsort", ("slot.argsort.i32",), served_by="argsort_i32"),
    KernelInfo("lexsort_u32", "np.lexsort", "uint32", "lexsort", ("slot.argsort.u32",), served_by="argsort_u32"),
    # A loop built into the binding, for short arrays.
    KernelInfo("round_f64", "np.round", "float64", "round", ("function.round", "function.around", "method.round"),
               builtin=True),
    KernelInfo("median_f64", "np.median", "float64", "median", ("function.median",), builtin=True),
    KernelInfo("median_f32", "np.median", "float32", "median", ("function.median",), builtin=True),
    # The same selection, for the default method, 'linear'.
    KernelInfo("quantile_f64", "np.quantile", "float64", "quantile", ("function.quantile",), builtin=True),
    KernelInfo("quantile_f32", "np.quantile", "float32", "quantile", ("function.quantile",), builtin=True),
    KernelInfo("percentile_f64", "np.percentile", "float64", "percentile", ("function.percentile",), builtin=True),
    KernelInfo("percentile_f32", "np.percentile", "float32", "percentile", ("function.percentile",), builtin=True),
    # Loops built into the binding for adds, subtracts, multiplies and divides in place, on ARM64 and x86-64.
    KernelInfo("add_inplace_f64", "x += y", "float64", INPLACE, ("loop.add.f64",),
               unbound_reason=None if HAS_INPLACE_LOOPS else INPLACE_NOT_BUILT, builtin=True),
    KernelInfo("subtract_inplace_f64", "x -= y", "float64", INPLACE, ("loop.subtract.f64",),
               unbound_reason=None if HAS_INPLACE_LOOPS else INPLACE_NOT_BUILT, builtin=True),
    KernelInfo("add_inplace_f32", "x += y", "float32", INPLACE, ("loop.add.f32",),
               unbound_reason=None if HAS_INPLACE_LOOPS else INPLACE_NOT_BUILT, builtin=True),
    KernelInfo("subtract_inplace_f32", "x -= y", "float32", INPLACE, ("loop.subtract.f32",),
               unbound_reason=None if HAS_INPLACE_LOOPS else INPLACE_NOT_BUILT, builtin=True),
    KernelInfo("multiply_inplace_f64", "x *= y", "float64", INPLACE, ("loop.multiply.f64",),
               unbound_reason=None if HAS_INPLACE_LOOPS else INPLACE_NOT_BUILT, builtin=True),
    KernelInfo("divide_inplace_f64", "x /= y", "float64", INPLACE, ("loop.divide.f64",),
               unbound_reason=None if HAS_INPLACE_LOOPS else INPLACE_NOT_BUILT, builtin=True),
    # Loops built into the binding for the comparisons of float64, on ARM64:
    # against an array or a number, `x < y` and `x < 0.5`.
    *(KernelInfo(f"{name}_f64", f"x {symbol} y", "float64", COMPARE, (f"loop.{name}.f64",),
                 unbound_reason=None if ON_ARM64 else COMPARE_ARM64_ONLY, builtin=True)
      for name, symbol in COMPARE_OPERATORS.items()),
    # A loop built into the binding for Python's modulo by a number, on ARM64
    # and x86-64.
    KernelInfo("remainder_f64", "x % c", "float64", REMAINDER, ("loop.remainder.f64",),
               unbound_reason=None if HAS_REMAINDER_LOOP else REMAINDER_NOT_BUILT, builtin=True),
    # NumPy's own inner loops, called directly by the ufunc lane for
    # elementwise calls on small arrays: `a + b`, `a > 0`, `np.exp(a)`.
    KernelInfo("ufunc_lane", "elementwise ufuncs", "numeric", "ufunc", ("ufunc.call",), builtin=True,
               implementation=NUMPY_LOOPS),
    # A loop built into the binding: the open mesh of np.ix_ from lists of
    # Python ints and integer arrays.
    KernelInfo("ix_i64", "np.ix_", "int64", "ix_", ("function.ix_",), builtin=True),
    # Calls a library sends to bottleneck rather than NumPy: `bn.nanmean(a,
    # axis=0)` on a matrix whose rows' elements are adjacent, then indented
    # under it the same function along the contiguous axis (`axis=-1` of a
    # C-ordered matrix, which pandas sends for a DataFrame) and over every
    # element of contiguous data (`axis=None`, or a one-dimensional array).
    *(KernelInfo(f"{function}_{form}_f64", call, "float64", f"bn.{function}", (f"bottleneck.{function}",))
      for function in ("nanmean", "nanstd", "nanmin", "nanmax")
      for form, call in (("cols", f"bn.{function}"), ("rows", "  axis=-1"), ("all", "  axis=None"))),
    # The selection of np.median over the numbers among all the elements:
    # `bn.nanmedian(a)`, as Astropy's sigma clipping calls it.
    KernelInfo("nanmedian_f64", "bn.nanmedian", "float64", "bn.nanmedian", ("bottleneck.nanmedian",), builtin=True),
    # Fused 4-way PCG64 + SIMD Ziggurat / uniform loops, exact bit stream.
    KernelInfo("standard_normal_f64", "rng.standard_normal", "float64", "standard_normal",
               ("random.standard_normal",), builtin=True),
    KernelInfo("standard_normal_f32", "rng.standard_normal", "float32", "standard_normal",
               ("random.standard_normal",), builtin=True),
    KernelInfo("normal_f64", "rng.normal", "float64", "normal",
               ("random.normal",), builtin=True),
    KernelInfo("random_f64", "rng.random", "float64", "random",
               ("random.random",), builtin=True),
    KernelInfo("random_f32", "rng.random", "float32", "random",
               ("random.random",), builtin=True),
    KernelInfo("uniform_f64", "rng.uniform", "float64", "uniform",
               ("random.uniform",), builtin=True),
    KernelInfo("standard_exponential_f64", "rng.standard_exponential", "float64", "standard_exponential",
               ("random.standard_exponential",), builtin=True),
    KernelInfo("standard_exponential_f32", "rng.standard_exponential", "float32", "standard_exponential",
               ("random.standard_exponential",), builtin=True),
    KernelInfo("exponential_f64", "rng.exponential", "float64", "exponential",
               ("random.exponential",), builtin=True),
    *(KernelInfo(kernel, "rng.integers", np.dtype(dtype).name, "integers", ("random.integers",), builtin=True)
      for kernel, dtype in (*INTEGERS_KERNELS, ("integers_bool", np.bool_))),
    # Loops on MT19937, exact values and `get_state()`.
    KernelInfo("legacy_random_sample_f64", "np.random.rand", "float64", "legacy_random_sample",
               ("random_state.random_sample",), builtin=True),
    KernelInfo("legacy_standard_normal_f64", "np.random.randn", "float64", "legacy_standard_normal",
               ("random_state.standard_normal",), builtin=True),
)
