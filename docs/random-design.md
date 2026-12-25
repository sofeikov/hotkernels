# Vectorized `numpy.random` draws with PCG64 and MT19937

This document records the feasibility spike and design for [issue 584](https://github.com/sofeikov/hotkernels/issues/584). In the second applications study ([applications-second-findings.md](applications-second-findings.md)), `rng.standard_normal` with PCG64 accounted for 22% (Apple M1 Pro) to 33.4% (Intel Core i5-14600KF) of `particle_filter`.

## Summary

- **Hooking `Generator.standard_normal` is safe.** `Generator` is a Cython extension type whose methods are `cython_function_or_method` objects. They expose `Py_TPFLAGS_HAVE_VECTORCALL` and a non-zero `tp_vectorcall_offset` (`48`) on both macOS Python 3.13 and Linux Python 3.14. Patching that pointer intercepts every call spelling, including bound methods captured before `install()`, without replacing the descriptor object.
- **No `inexact=True` mode is needed.** A 4-way jump-ahead PCG64 generator fused in registers with a 4-wide SIMD Ziggurat fast path and NumPy's exact scalar slow path reproduces NumPy's `float64` bit stream bit for bit (including `-0.0`) and leaves `bit_generator.state` identical after every call. Across 12,000,000 draws over 12 seeds on both ARM64 and x86-64, there were zero bit mismatches.
- **Throughput exceeds the 2x bar on both architectures.** At 1,000,000 elements, the fused 4-way prototype runs in 1.69 ns/element on Apple M1 Pro (**2.85x** faster than NumPy's 4.81 ns/element) and 1.63 ns/element on Intel Core i5-14600KF (**4.16x** faster than NumPy's 6.79 ns/element).
- **Shipped under default `install()`.** The hook lives in `hotkernels/src/hotkernels/_binding/hook_random.c`, takes exact `Generator` instances backed by exact `PCG64` for native `float64` arrays of at least `256` elements (`STANDARD_NORMAL_MIN_N`), and passes every other call through to NumPy untouched.

## Why one PCG64 stream can run in parallel

NumPy's default `BitGenerator`, PCG64 [[1]](#ref-1), advances a 128-bit linear congruential generator (LCG):

$$
s_{t+1} = M s_t + c \pmod{2^{128}}
$$

where $M = \text{0x2360ed051fc65da4\_4385df649fccf645}$ and $c$ is the odd 128-bit stream increment (`inc`). Each step emits one 64-bit word with the XSL-RR permutation: xor the high and low 64-bit halves of $s_{t+1}$ and rotate right by the top 6 bits.

A naive loop waits for each 128-bit multiply before it can start the next. Because the recurrence is affine modulo $2^{128}$, jumping $W$ steps ahead is a single LCG step with precomputed constants:

$$
s_{t+W} = A_W s_t + C_W \pmod{2^{128}}, \qquad
A_W = M^W \bmod 2^{128}, \qquad
C_W = c \sum_{j=0}^{W-1} M^j \bmod 2^{128}
$$

For example, with $W = 4$ and an initial state $s_0$, the loop seeds four independent lanes $s_1, s_2, s_3, s_4$ once. Every iteration emits four outputs in parallel and advances all four lanes by $s_j \leftarrow A_4 s_j + C_4 \bmod 2^{128}$. The arithmetic produces the exact same sequence $s_1, s_2, s_3, s_4, s_5, \dots$ as sequential stepping, while exposing four independent dependency chains to out-of-order execution.

The 128-bit multiply uses explicit 64×64→128-bit limbs (`hk_mul128`) so neither Clang nor GCC emits a `__multi3` library call.

## Exact Ziggurat stream compatibility

NumPy's `random_standard_normal_fill` uses a 256-layer Ziggurat [[2]](#ref-2) [[3]](#ref-3) with frozen tables under NEP 19 [[4]](#ref-4). Each PCG64 word `u` encodes three fields:

- `idx = u & 0xff`: rectangle index (0 is the tail).
- `sign = (u & 0x100) << 55`: sign bit for normal fast-path and wedge draws (XORed onto the double so `-0.0` is preserved).
- `rabs = (u >> 9) & 0x000fffffffffffff`: 52-bit unsigned magnitude.

Three frozen details are required for bit-for-bit equality across platforms:

1. **Frozen NEP 19 tables.** The 256-entry `wi_double`, `ki_double`, and `fi_double` tables (2,048 bytes each) extracted from `numpy/random/lib/libnpyrandom.a` are identical byte for byte on macOS ARM64 and Linux x86-64 builds of NumPy 2.5.5:
   - `wi_double` SHA-256: `33c6472209e1d09ea3548f0291e5e1ad67fb4f1d0305e9f1086689584b7bb7fa`
   - `ki_double` SHA-256: `565295797825931547a1036f5b012a247be54abbe077c39fe06c8ed1e9d0a5a9`
   - `fi_double` SHA-256: `acd898d9d87e212f657755ba43b21e40958090a7ff2103c9e79f4ea1b0fe2bc5`

   A 50-digit exact recurrence with $r = 3.654152885361009$ matches only 42 of 255 entries in `wi_double` (maximum relative difference $1.82 \times 10^{-14}$ at `i = 1`), so `ziggurat_tables.h` embeds the frozen BSD-3 / NCSA-licensed tables with attribution to Kevin Sheppard (`Copyright (c) 2019`).
2. **Tail sign bit quirk.** On tail draws (`idx == 0`), NumPy tests bit **17** (`u & 0x20000`) for the sign instead of bit 8 (`u & 0x100`). Matching `(u & 0x20000ULL) << 46` is mandatory for bit-exactness on tail values (`|x| > 3.654152885361009`).
3. **Wedge FMA matching.** NumPy's macOS ARM64 wheel emits `fmadd` for `(fi[idx - 1] - fi[idx]) * u + fi[idx]`, while its Linux x86-64 wheel emits unfused SSE2 `mulsd` + `addsd`. `hook_random.c` uses `fma()` on ARM64 and compiles `standard_normal_pcg64_f64` with `__attribute__((target("avx2,bmi2,popcnt")))` (no `fma`) on x86-64 so both architectures match NumPy's rounding behavior.

## Hook safety and `BitGenerator` invariants

`hook_random.c` patches the `vectorcall` pointer of `numpy.random.Generator.__dict__["standard_normal"]` (hook name `"random.standard_normal"`). It preserves every `BitGenerator` and CPython invariant:

- **Layout self-check in `prepare()`.** Before replacing the pointer, the hook constructs a temporary `PCG64(0)`, verifies that `st->pcg_state->state`, `st->pcg_state->inc`, `st->has_uint32`, and `st->uinteger` match the Python `.state` dictionary bit for bit, advances the generator once through `bt->next_uint64`, checks that the emitted word and updated state match `hk_pcg_next_u64`, and caches `expected_next64`. If any check fails, the hook refuses to apply.
- **Exact type and capsule checks per call.** Only exact `numpy.random.Generator` backed by exact `numpy.random.PCG64` whose `BitGenerator` capsule has `bt->next_uint64 == expected_next64` is taken. Subclasses, `PCG64DXSM`, `MT19937`, `SFC64`, and `Philox` decline to the original pointer.
- **Cached `uint32` preservation.** `standard_normal` consumes `next_uint64` words only and never touches `has_uint32` or `uinteger`, matching NumPy's `pcg64_uint64`.
- **Thread safety and GIL release.** Each taken call acquires `bit_generator.lock` (`_thread.RLock`), releases the GIL with `Py_BEGIN_ALLOW_THREADS` while running `standard_normal_pcg64_f64`, then releases the lock. An exception that a signal handler raises during the wait for the lock, such as `KeyboardInterrupt` after Ctrl-C, goes to the caller, as in NumPy: the hook does not decline, because NumPy would then wait for the same lock again and the exception would be lost.
- **The bit generator NumPy draws from.** NumPy copies the `bitgen_t` of the bit generator into the `Generator` when it is made, and draws from that copy. `Generator._bit_generator` is a public attribute, so a program can replace it, and NumPy then goes on drawing from the first one. For example, after `g = Generator(PCG64(1)); g._bit_generator = PCG64(2)`, `g.random(300)` gives the numbers of `PCG64(1)`. The hook declines when the copy has another state than `g.bit_generator`, before and again after the wait for the lock. NumPy does not publish where the copy is, so `prepare()` finds it in a `Generator` made for the purpose, and the hooks refuse to apply if it is not there.
- **Accepted arguments.** `(size, dtype, out)` with native `float64` (`None`/omitted, `np.float64`, `float`, `"float64"`, `"f8"`, `"d"`, or native `NPY_DOUBLE` descriptor), `total >= 256` (`STANDARD_NORMAL_MIN_N`), and either a new array or an exact writable aligned native-endian C- or F-contiguous `out=` array with `ndim >= 1` and matching shape. NumPy fills both C- and F-contiguous `out=` buffers sequentially in flat memory order.
- **Clean removal and probe.** `remove()` restores the saved `vectorcallfunc`, and the hook keeps its own copy of it: a thread that waits for the lock when `uninstall()` runs may still decline to NumPy afterwards. The `install()` probe draws 1D, 2D, `out=`, and a trailing 16-element NumPy draw (below `STANDARD_NORMAL_MIN_N`) to prove both kernel dispatch and exact post-call PCG64 state.

## Prototype comparison and native benchmarks

Two clean-room algorithms were benchmarked before selecting the design:

- **Prototype A (L1-buffered two-stage):** Generate `batch = min(B, n - out_i)` words into stack `uint64_t buf[B]` with $W \in \{4, 8\}$ jump-ahead, then consume with 4-wide SIMD Ziggurat.
- **Prototype B (fused 4-way in-register):** Keep four 128-bit PCG64 lanes in registers, run 4-wide SIMD Ziggurat directly without buffer traffic, and on any rejection (1.5% per element, 5.8% per 4-lane group) write the passing prefix, execute the scalar slow path from lane `k`'s exact state, and re-seed the four lanes.

Best-of-15 native C throughput (ns/element, speedup vs NumPy `out=buf`):

### Apple M1 Pro (ARM64, macOS, Python 3.13.12, NumPy 2.5.5)

| `n` | NumPy `out` | `pcg4` / `pcg8` | Scalar | `A4/256` | `A8/512` | **`B4` (fused)** |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 7.16 | 4.07 / 4.07 | 6.02 (1.19x) | 7.16 (1.00x) | 6.84 (1.05x) | **5.53 (1.29x)** |
| 1,024 | 5.21 | 1.63 / 1.63 | 3.17 (1.64x) | 3.05 (1.71x) | 3.17 (1.64x) | **2.44 (2.13x)** |
| 4,096 | 4.88 | 0.98 / 0.98 | 2.55 (1.91x) | 2.29 (2.13x) | 2.41 (2.03x) | **1.92 (2.54x)** |
| 10,000 | 4.85 | 0.85 / 0.85 | 2.40 (2.02x) | 2.23 (2.18x) | 2.26 (2.15x) | **1.78 (2.72x)** |
| 100,000 | 4.84 | 0.77 / 0.76 | 2.35 (2.06x) | 2.15 (2.25x) | 2.17 (2.23x) | **1.73 (2.79x)** |
| 400,000 | 4.78 | 0.77 / 0.76 | 2.35 (2.03x) | 2.15 (2.22x) | 2.18 (2.20x) | **1.73 (2.77x)** |
| 1,000,000 | 4.87 | 0.77 / 0.75 | 2.35 (2.07x) | 2.16 (2.26x) | 2.18 (2.24x) | **1.73 (2.82x)** |

### Intel Core i5-14600KF (x86-64, Linux, Python 3.14.10, NumPy 2.5.5)

| `n` | NumPy `out` | `pcg4` / `pcg8` | Scalar | `A4/512` | `A8/512` | **`B4` (fused)** | `B4g` (gather) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 8.45 | 3.47 / 3.48 | 5.13 (1.65x) | 5.27 (1.60x) | 5.61 (1.50x) | **4.61 (1.83x)** | 5.09 (1.66x) |
| 1,024 | 7.40 | 1.46 / 1.45 | 2.75 (2.69x) | 2.75 (2.70x) | 2.72 (2.72x) | **2.33 (3.18x)** | 2.45 (3.02x) |
| 4,096 | 6.86 | 0.95 / 0.95 | 2.29 (2.99x) | 2.09 (3.28x) | 2.15 (3.19x) | **1.83 (3.75x)** | 1.87 (3.66x) |
| 10,000 | 6.98 | 0.86 / 0.87 | 2.16 (3.23x) | 1.86 (3.75x) | 1.89 (3.69x) | **1.68 (4.15x)** | 1.73 (4.03x) |
| 100,000 | 6.74 | 0.77 / 0.78 | 2.11 (3.20x) | 1.79 (3.78x) | 1.83 (3.69x) | **1.62 (4.17x)** | 1.67 (4.03x) |
| 400,000 | 6.80 | 0.76 / 0.79 | 2.11 (3.22x) | 1.78 (3.82x) | 1.80 (3.77x) | **1.62 (4.20x)** | 1.69 (4.03x) |
| 1,000,000 | 6.83 | 0.76 / 0.78 | 2.15 (3.18x) | 1.80 (3.79x) | 1.81 (3.77x) | **1.62 (4.21x)** | 1.69 (4.04x) |

Prototype B (`B4`) with scalar table loads wins at every size on both architectures. On x86-64, `_mm256_i64gather_*` is slower than scalar loads into `__m256i`/`__m256d` (`1.69` vs `1.62` ns/element at 1,000,000).

## End-to-end Python results

From the hook probe (best of 15 calls, `rng.standard_normal(n)` with fresh allocation vs NumPy):

| `n` | Apple M1 Pro (ARM64) | Intel Core i5-14600KF (x86-64) |
|---:|---:|---:|
| 256 | 6.67 → 3.09 ns (**2.16x**) | 10.53 → 4.63 ns (**2.27x**) |
| 512 | 5.78 → 2.12 ns (**2.73x**) | 9.11 → 3.29 ns (**2.77x**) |
| 1,024 | 5.29 → 1.75 ns (**3.02x**) | 8.62 → 2.65 ns (**3.25x**) |
| 10,000 | 5.05 → 1.72 ns (**2.93x**) | 7.98 → 2.42 ns (**3.30x**) |
| 100,000 | 4.90 → 1.73 ns (**2.83x**) | 7.99 → 1.62 ns (**4.93x**) |
| 400,000 | 4.77 → 1.68 ns (**2.84x**) | 6.75 → 1.62 ns (**4.16x**) |
| 1,000,000 | 4.81 → 1.69 ns (**2.85x**) | 6.79 → 1.63 ns (**4.16x**) |

Measured with `uv run delivery time --only standard_normal` and `uv run --group apps delivery apps --only particle_filter` on both native machines (results bit-for-bit identical under `install()`):

### `delivery time --only standard_normal`

| Call | Elements | Apple M1 Pro (ARM64)* | Intel Core i5-14600KF (x86-64)** |
|---|---:|---:|---:|
| `rng.standard_normal(n)` | 4,096 | 20.3 µs → 7.17 µs (**2.84x**) | 28.8 µs → 6.96 µs (**4.14x**) |
| `rng.standard_normal(n)` | 1,048,576 | 5.06 ms → 1.77 ms (**2.86x**) | 7.14 ms → 1.71 ms (**4.17x**) |
| `rng.standard_normal((n // 4, 4))` | 4,096 | 20.1 µs → 7.18 µs (**2.80x**) | 28.8 µs → 6.98 µs (**4.13x**) |
| `rng.standard_normal((n // 4, 4))` | 1,048,576 | 5.06 ms → 1.76 ms (**2.87x**) | 7.13 ms → 1.71 ms (**4.17x**) |
| `rng.standard_normal(n)` (declined) | 16 | 483 ns → 500 ns (+3.6%) | 422 ns → 438 ns (+3.7%) |
| `rng.standard_normal((n // 4, 4))` (declined) | 16 | 510 ns → 532 ns (+4.3%) | 434 ns → 457 ns (+5.3%) |

### `delivery apps --only particle_filter`

| Size | Plain NumPy | `install()` (exact) | `install(inexact=True)` | Taken calls |
|---|---:|---:|---:|---:|
| Apple M1 Pro, small (2,000 × 100)* | 20.7 ms | 14.0 ms (**1.48x**) | 12.6 ms (**1.64x**) | 101 |
| Apple M1 Pro, large (100,000 × 100)* | 919.5 ms | 623.7 ms (**1.47x**) | 571.9 ms (**1.61x**) | 101 |
| Core i5-14600KF, small (2,000 × 100)** | 19.9 ms | 11.4 ms (**1.75x**) | 8.8 ms (**2.26x**) | 101 |
| Core i5-14600KF, large (100,000 × 100)** | 995.0 ms | 631.0 ms (**1.58x**) | 517.3 ms (**1.92x**) | 101 |

\* Load average 6.01 (`delivery time`) / 5.51 (`delivery apps`). \*\* Load average 10.39.

## Extensions: `random`, `normal`, and `standard_normal` (`float32`)

Issue #631 extends `hook_random.c` with three additional paths sharing the same 4-way jump-ahead PCG64 core, `verify_pcg64_layout()` self-check, `bit_generator.lock` acquisition, and GIL release:

1. **`Generator.random(size, dtype=float64, out=None)` (`random_f64`).** Generates 4 uniform `float64` values in `[0, 1)` per iteration. ARM64 NEON uses `vcvtq_f64_u64(u >> 11) * 2^-53`. x86-64 AVX2 maps the low 52 bits of `u >> 11` into `[0.5, 1.0)` via `0x3fe0000000000000` and subtracts `0.0` or `0.5` selected by bit 63 of `u` (which equals bit 52 of `u >> 11`); this is exact for all `2^53` inputs by Sterbenz's lemma. Does not touch `has_uint32` or `uinteger`.
2. **`Generator.normal(loc=0.0, scale=1.0, size=None)` (`normal_f64`).** Fuses `loc + scale * z` in registers into the 4-way PCG64 + SIMD Ziggurat loop. Accepts Python `float`/`int` and `np.float64`/`np.float32`/`np.int64`/`np.int32` scalars that are finite with a non-negative `scale` sign bit (`signbit(scale)` declines `-0.0` as well as negative values, since NumPy raises `ValueError: scale < 0` on `-0.0`). On ARM64 it uses `fma(scale, z, loc)` (`vfmaq_f64`); on x86-64 it uses unfused `loc + scale * z` (no `fma` target attribute) to match NumPy's `_random_normal`. It always evaluates the affine step—even for `loc == 0.0, scale == 1.0`—so `0.0 + 1.0 * (-0.0)` produces `+0.0` as NumPy does.
3. **`Generator.standard_normal(size, dtype=float32, out=None)` (`standard_normal_f32`).** Uses PCG64's `next_uint32` stream (low 32 bits of each `uint64` word first, then cached high 32 bits in `uinteger` with `has_uint32` toggled; `uinteger` is left intact when drained). A half word cached on entry is used first. The 4-way PCG64 loop then yields 8 `uint32` words (8 `float32` outputs) per iteration. The loop and what it does at a rejection are described in [Exponential draws, and rejections that cost less](#exponential-draws-and-rejections-that-cost-less). It embeds NumPy's frozen `float32` Ziggurat tables (little-endian raw bytes, 1,024 bytes each, in `ziggurat_tables.h`):
   - `wi_float` SHA-256: `7e876b6f831f031c494d3f21c00f1845928d7ba8984b207e08b3fcba766a67fd`
   - `ki_float` SHA-256: `b00c1701b8ee9b5e5bb285bef552e979942af25328141d131b0ad8183643fd39`
   - `fi_float` SHA-256: `3ec75aef4fc5308b6f948d1fd8d0eef691a752eebbaa91914fc111948aea6ad8`
   The `float32` slow path matches NumPy's `random_standard_normal_f`: bit 17 (`0x20000U << 14`) tail sign, `fmaf` (ARM64) or unfused `mul+add` (x86-64) wedge height, and `double`-precision `exp(-0.5 * xd * xd)` comparison.

`verify_pcg64_layout()` now checks `next_uint64`, `next_double` (bit-for-bit), and two consecutive `next_uint32` calls (verifying `has_uint32` and `uinteger` persistence), caching `expected_next64`, `expected_next32`, and `expected_next_double`.

### Native ARM64 `delivery time` results (Apple M1 Pro, Python 3.13.12, NumPy 2.5.5)

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `rng.standard_normal(n)` | 4,096 | 20.6 µs | 7.33 µs | **2.81x** |
| `rng.standard_normal(n)` | 1,048,576 | 5.14 ms | 1.82 ms | **2.83x** |
| `rng.standard_normal((n // 4, 4))` | 4,096 | 20.5 µs | 7.36 µs | **2.78x** |
| `rng.standard_normal((n // 4, 4))` | 1,048,576 | 5.24 ms | 1.83 ms | **2.86x** |
| `rng.normal(1.5, 2.5, size=n)` | 4,096 | 20.8 µs | 7.52 µs | **2.76x** |
| `rng.normal(1.5, 2.5, size=n)` | 1,048,576 | 5.41 ms | 1.97 ms | **2.74x** |
| `rng.normal(1.5, 2.5, size=(n // 4, 4))` | 4,096 | 21.8 µs | 7.87 µs | **2.77x** |
| `rng.normal(1.5, 2.5, size=(n // 4, 4))` | 1,048,576 | 5.66 ms | 1.96 ms | **2.89x** |
| `rng.random(n)` | 4,096 | 18.9 µs | 3.70 µs | **5.09x** |
| `rng.random(n)` | 1,048,576 | 4.52 ms | 821 µs | **5.51x** |
| `rng.random((n // 4, 4))` | 4,096 | 18.0 µs | 3.63 µs | **4.95x** |
| `rng.random((n // 4, 4))` | 1,048,576 | 4.48 ms | 832 µs | **5.38x** |
| `rng.standard_normal(n)` (declined) | 16 | 501 ns | 522 ns | +4.2% |
| `rng.normal(1.5, 2.5, size=n)` (declined) | 16 | 667 ns | 691 ns | +3.6% |
| `rng.random(n)` (declined) | 16 | 516 ns | 526 ns | +2.0% |

`standard_normal` on `float32` has a newer loop, with its figures in [Results of the exponential draws](#results-of-the-exponential-draws).

Measured under load (load average 12.54 for `standard_normal`, 18.74 for `normal`, 29.88 for `random`).

### Native x86-64 `delivery time` results (Intel Core i5-14600KF, Python 3.14.10, NumPy 2.5.5)

Measured with `uv run delivery time --only <operation>` (load averages 9.35 for `standard_normal`, 6.77 for `normal`, 6.30 for `random`):

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `rng.standard_normal(n)` | 4,096 | 28.8 µs | 6.98 µs | **4.12x** |
| `rng.standard_normal(n)` | 1,048,576 | 7.16 ms | 1.72 ms | **4.16x** |
| `rng.standard_normal((n // 4, 4))` | 4,096 | 28.6 µs | 6.97 µs | **4.11x** |
| `rng.standard_normal((n // 4, 4))` | 1,048,576 | 7.14 ms | 1.72 ms | **4.16x** |
| `rng.normal(1.5, 2.5, size=n)` | 4,096 | 30.8 µs | 7.13 µs | **4.31x** |
| `rng.normal(1.5, 2.5, size=n)` | 1,048,576 | 7.74 ms | 1.75 ms | **4.42x** |
| `rng.normal(1.5, 2.5, size=(n // 4, 4))` | 4,096 | 30.8 µs | 7.13 µs | **4.31x** |
| `rng.normal(1.5, 2.5, size=(n // 4, 4))` | 1,048,576 | 7.72 ms | 1.76 ms | **4.40x** |
| `rng.random(n)` | 4,096 | 5.53 µs | 3.89 µs | **1.42x** |
| `rng.random(n)` | 1,048,576 | 1.31 ms | 911 µs | **1.43x** |
| `rng.random((n // 4, 4))` | 4,096 | 5.53 µs | 3.92 µs | **1.41x** |
| `rng.random((n // 4, 4))` | 1,048,576 | 1.30 ms | 915 µs | **1.43x** |
| `rng.standard_normal(n)` (declined) | 16 | 427 ns | 447 ns | +4.7% |
| `rng.normal(1.5, 2.5, size=n)` (declined) | 16 | 512 ns | 540 ns | +5.5% |
| `rng.random(n)` (declined) | 16 | 338 ns | 373 ns | +10.2% |

`standard_normal` on `float32` has its x86-64 figures in [Results of the exponential draws](#results-of-the-exponential-draws). x86-64 correctness, sanitizer, guard-page, and NumPy suite checks also run on GitHub Actions CI.

## `uniform`, and `random` on `float32`

Two more everyday draws, part of [issue 642](https://github.com/sofeikov/hotkernels/issues/642), run on the same four lanes: `Generator.uniform(low, high, size)` with scalar bounds (`uniform_f64`) and `Generator.random(size, dtype=float32, out=None)` (`random_f32`). Neither rejects anything, so both use a fixed number of words: one per double, one for each pair of floats.

### What NumPy computes

**`uniform`.** NumPy takes `low` and `high` as C doubles, subtracts them once, and draws `low + (high - low) * next_double` for each element [[5]](#ref-5) [[6]](#ref-6). The rounded difference is what matters, not `high`. Two checks come before the first word is drawn, both on the difference:

| Difference | NumPy | Example |
|---|---|---|
| Not finite | `OverflowError: high - low range exceeds valid bounds` | A bound that is infinite or NaN, or `uniform(-1e308, 1e308)`, whose bounds are both finite |
| Sign bit set | `ValueError: high - low < 0` | `high < low`, and `uniform(0.0, -0.0)`, since `-0.0 - 0.0` is `-0.0` |
| Otherwise | Draws | `uniform(3.0, 3.0)`, all 3.0, with one word used for each element; `uniform(-0.0, 0.0)` and `uniform(-0.0, -0.0)`, all `+0.0` |

The hook makes the same subtraction and hands both failing cases to NumPy, which raises its own error. Since a difference is only finite when both bounds are, that one test covers them.

The macOS ARM64 wheel compiles the expression to a single `fmadd` (read from the disassembly of `random_uniform`, and confirmed by comparing 100,000 draws with `math.fma`: every one agrees, and the unfused expression does not). The x86-64 wheel is built for a baseline without FMA, so there it is a multiplication and an addition. This is `normal`'s `loc + scale * z` again, and both use the one helper, `hk_affine`.

**`random` on `float32`.** Each element is `(next_uint32 >> 8) * 2^-24` [[5]](#ref-5). A 24-bit integer is exact as a `float32` and so is its product with a power of two, so nothing rounds and the architecture does not matter. What has to be right is PCG64's cache of half a word. `next_uint32` returns the low half of a new word, keeps the high half in `uinteger` and sets `has_uint32`; the next call returns the kept half and clears the flag but leaves `uinteger` as it was, and `bit_generator.state` shows it. For a draw of `n` elements this comes to:

1. If a half is cached, element 0 is that half.
2. Of the `m` elements left, `m // 2` words give two each, the low half first. `uinteger` ends as the high half of the last word, although it has been used.
3. If `m` is odd, one more word gives the last element, and its high half stays cached with `has_uint32 = 1`.

The high half of the last word needs no bookkeeping in the loop: PCG64's output is a function of the state after the step, so it is computed again from the final state.

### Which arguments are taken

`uniform` takes `low` and `high` as `normal` takes `loc` and `scale`: a Python `float` or `int`, or `np.float64`, `np.float32`, `np.int64` or `np.int32`, each converted as `float()` converts it. Everything else that NumPy accepts goes to NumPy: arrays and sequences, which it broadcasts, zero-dimensional arrays, `bool`, the other scalar types, and an integer too large for a double. The method has no `dtype` and no `out`. `size` is an `int` or a non-empty tuple of them, as for `normal`; `uniform(a, b)` without one returns a Python float and stays with NumPy.

`random` on `float32` takes what `standard_normal` takes on `float32`: the same spellings of `dtype`, and `out` in C or Fortran order.

### Fills that can start anywhere

Because the number of words per element is fixed, element `i` of a draw is always word `i` of the stream (word `i // 2` for `float32`, once a cached half is used up). The loops are written as functions of a starting state and nothing else:

```c
hk_u128 random_words_f64(hk_u128 s, hk_u128 inc, void *out, size_t words, const void *params);
hk_u128 uniform_words_f64(hk_u128 s, hk_u128 inc, void *out, size_t words, const void *params);
hk_u128 random_words_f32(hk_u128 s, hk_u128 inc, void *out, size_t words, const void *params);
```

`params` holds `low` and the range for `uniform`, and is empty for the other two. Each fills from the words after `s` and returns the last state it reached, without reading or writing the generator. A draw can then be cut at any word: the piece that starts at word `k` is the same function called with the state jumped `k` steps ahead, $s_k = A_k s_0 + C_k$, which takes at most 128 squarings. The generator's own fields, `state`, `has_uint32` and `uinteger`, are written once, by the function around the loop, and depend only on the count. The normal draws cannot be cut this way: how many words an element uses depends on the words.

### One path for every method

Each method had a copy of the same thirty lines: check the generator, make the output, take the lock, release the interpreter lock, fill, and undo it all in the right order on failure. `serve_draw` now does this once for a fill passed as a function pointer, `bind_method` checks the receiver and binds the arguments, and `standard_normal` and `random`, which have the same signature, share `try_typed_draw`. What a method has of its own is its scalars and its fill.

### Results on ARM64

`uv run delivery time --only uniform` and `--only random` on an Apple M1 Pro (Python 3.13.12, NumPy 2.5.5), at load averages of 7.8 and 7.7. NumPy and hotkernels are timed in turn in one process.

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `rng.uniform(-1.5, 2.5, size=n)` | 4,096 | 19.0 µs | 3.53 µs | **5.39x** |
| `rng.uniform(-1.5, 2.5, size=n)` | 1,048,576 | 4.57 ms | 803 µs | **5.70x** |
| `rng.uniform(-1.5, 2.5, size=(n // 4, 4))` | 4,096 | 19.4 µs | 3.55 µs | **5.48x** |
| `rng.uniform(-1.5, 2.5, size=(n // 4, 4))` | 1,048,576 | 4.57 ms | 799 µs | **5.72x** |
| `rng.random(n, dtype=float32)` | 4,096 | 9.37 µs | 1.94 µs | **4.82x** |
| `rng.random(n, dtype=float32)` | 1,048,576 | 2.28 ms | 406 µs | **5.63x** |
| `rng.random((n // 4, 4), dtype=float32)` | 4,096 | 9.42 µs | 1.95 µs | **4.83x** |
| `rng.random((n // 4, 4), dtype=float32)` | 1,048,576 | 2.32 ms | 407 µs | **5.68x** |
| `rng.uniform(-1.5, 2.5, size=n)` (declined) | 16 | 1.29 µs | 1.31 µs | +1.3% |
| `rng.random(n, dtype=float32)` (declined) | 16 | 542 ns | 567 ns | +4.6% |

`rng.random` on `float64`, whose loop is now the same function as `uniform`'s with the affine step compiled out, was timed in the same run: 5.58x at 1,048,576 elements, against 5.51x before.

### Results on x86-64

`uv run delivery time --only uniform` and `--only random` on an Intel Core i5-14600KF (Python 3.14.10, NumPy 2.5.5), at load averages of 5.57 and 6.30. The compiled x86-64 loops hold no fused multiply-add.

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `rng.uniform(-1.5, 2.5, size=n)` | 4,096 | 10.3 µs | 3.92 µs | **2.61x** |
| `rng.uniform(-1.5, 2.5, size=n)` | 1,048,576 | 2.38 ms | 943 µs | **2.52x** |
| `rng.uniform(-1.5, 2.5, size=(n // 4, 4))` | 4,096 | 10.3 µs | 3.93 µs | **2.62x** |
| `rng.uniform(-1.5, 2.5, size=(n // 4, 4))` | 1,048,576 | 2.38 ms | 943 µs | **2.52x** |
| `rng.random(n, dtype=float32)` | 4,096 | 6.33 µs | 2.01 µs | **3.15x** |
| `rng.random(n, dtype=float32)` | 1,048,576 | 1.42 ms | 444 µs | **3.19x** |
| `rng.random((n // 4, 4), dtype=float32)` | 4,096 | 6.40 µs | 2.02 µs | **3.18x** |
| `rng.random((n // 4, 4), dtype=float32)` | 1,048,576 | 1.40 ms | 445 µs | **3.15x** |
| `rng.uniform(-1.5, 2.5, size=n)` (declined) | 16 | 906 ns | 940 ns | +3.8% |
| `rng.random(n, dtype=float32)` (declined) | 16 | 399 ns | 450 ns | +12.8% |

All thresholds stay at 256 elements to match the other hooks on floating-point draws.

**The affine step costs nothing.** As native functions on 65,536 elements the `float64` fill runs at 0.78 ns per element with and without it, and the `float32` fill at 0.38 ns, half as much for half the words. That is what making the words alone takes (`pcg4` in [the prototype table](#prototype-comparison-and-native-benchmarks), 0.77 ns): the 128-bit multiplications of the four lanes are the whole cost.

**Where the threshold could be.** With the thresholds set to 1, every draw is faster than NumPy's on the M1 Pro, down to a single element. At a load average of 33, in microseconds per call:

| Elements | `uniform` | | `random`, `float32` | | `random`, `float64` | |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.34 → 0.31 | 4.4x | 0.59 → 0.33 | 1.7x | 0.49 → 0.30 | 1.6x |
| 16 | 1.38 → 0.32 | 4.4x | 0.60 → 0.33 | 1.8x | 0.53 → 0.31 | 1.7x |
| 64 | 1.58 → 0.34 | 4.6x | 0.69 → 0.34 | 2.0x | 0.74 → 0.34 | 2.2x |
| 255 | 2.48 → 0.52 | 4.8x | 1.12 → 0.42 | 2.7x | 1.61 → 0.52 | 3.1x |

At one element the gain is NumPy's own call path, which for `uniform` makes two arrays of the bounds and calls `np.isfinite` before it draws. The threshold stays at 256 elements, the value of every other hook on floating-point draws (`UNIFORM_MIN_N`, and `RANDOM_MIN_N` for both element types): that is the smallest size the hooks have been timed at on both architectures, and lowering it for all of them needs timings on x86-64 first.

### How it was checked

- **Through NumPy.** `delivery check --only uniform` and `--only random` compare the result, the state after it, and the draws that follow it. `tests/test_random_hooks.py` adds draws of 10,000,000 elements, every length from 254 to 273, chains that mix all the hooked draws, and each form of argument that goes to NumPy, with its result or its error and the state it leaves; the `float32` and `uniform` calls are made both with and without a cached half word.
- **As C functions.** The loops were compiled on their own and compared with NumPy's expressions, one element at a time, on 40,000 draws of 0 to 20,000 elements (61 million in all) from random states, with AddressSanitizer and UndefinedBehaviorSanitizer as well. Each draw was also made in two pieces, the second from the state jumped ahead to a random word, and gave the same bytes and the same final state as in one.
- **On x86-64.** The same comparison was initially run on ARM64 with the AVX2 intrinsics replaced by scalar functions to check loop logic. Native Linux jobs of CI then verified `delivery check` on compiled AVX2 code, and the native Intel Core i5-14600KF timings above confirm the speedups.

### Considered and left out

- **Converting with the fixed-point form of `ucvtf`** (`vcvtq_n_f64_u64(x, 53)`) in place of a conversion and a multiplication by 2^-53. Timed as a native function, it gives the same bits in the same 0.78 ns per element. The `float32` loop uses it since it is the shorter way to write it; the `float64` loop, which was there before, does not.
- **Folding 2^-53 into the range**, `low + (range * 2^-53) * (u >> 11)`, to save a multiplication. The product with the range can be subnormal, where it rounds, and then the bits are not NumPy's; and as above, there is no time to save.
- **Taking arrays of bounds.** NumPy broadcasts them against `size` through its iterator, one element at a time. That would need a loop of its own, and no program studied here has asked for it.

## Exponential draws, and rejections that cost less

`Generator.standard_exponential(size, dtype, method, out)` on `float64` and `float32` (`standard_exponential_f64`, `standard_exponential_f32`) and `Generator.exponential(scale, size)` with a scalar scale (`exponential_f64`) use the same Ziggurat method as the normal draws, with other tables and another tail. They are part of [issue 643](https://github.com/sofeikov/hotkernels/issues/643). The same work gives `standard_normal` on `float32` a faster loop.

### What NumPy computes

A `float64` draw takes one word `u` [[5]](#ref-5). `idx = (u >> 3) & 0xff` is the layer, `r = u >> 11` is a 53-bit integer, and the value is `x = r * we[idx]`. There is no sign. The draw ends in one of three ways:

| Case | Share of draws | Result | Words used |
|---|---:|---|---:|
| `r < ke[idx]` | 97.78% | `x` | 1 |
| Otherwise, `idx == 0` (the tail) | 0.04% | `7.697... - log1p(-U)` | 2 |
| Otherwise (the wedge) | 2.18% | `x` if `(fe[idx - 1] - fe[idx]) * U + fe[idx] < exp(-x)`, else a new draw | 2 |

`U` is the uniform double of the next word. On `float32` a draw takes `uint32` values instead of words, with `idx = (u >> 1) & 0xff` and `r = u >> 9`, the tables of `float`, and `log1pf` and `expf`. The normal draw on `float32` compares with the `exp` of a double; the exponential one does not.

`exponential(scale)` is `scale * x`, one multiplication. NumPy raises `ValueError` when the sign bit of `scale` is set, which `-0.0` has.

The macOS ARM64 wheel compiles the wedge's height to `fmadd` for both element types (read from the disassembly of `random_standard_exponential` and `random_standard_exponential_f`). The x86-64 wheel has no FMA, so there it is a multiplication and an addition. The helpers `hk_wedge_y` and `hk_wedge_y_f` of the normal draws do this already.

The tables come from `numpy/random/lib/libnpyrandom.a` of NumPy 2.5.5, and agree byte for byte with the decimal constants of `ziggurat_constants.h` in its source. They are in `ziggurat_tables.h`, with the same license and attribution as the normal ones:

| Table | Bytes | SHA-256 |
|---|---:|---|
| `we_double` | 2,048 | `12751415cc5c2d3a76783f682d265bbfdd63c8775b4d3ded9926d3bb673871a1` |
| `ke_double` | 2,048 | `785bcf5a662793cf25870d33474a750da43f0e903fa734292e1eeefb38e8efce` |
| `fe_double` | 2,048 | `1f4b2a07fcf8396e73fc378ce2199c83cf46da21f0d6469f43375c29cb2d8635` |
| `we_float` | 1,024 | `f9d0fef3cfaec38259420b4f2e30d9a18da8e6bb190050e1ac87fd1c5ad224d0` |
| `ke_float` | 1,024 | `845568c71f3b5cb1fa9401e172926e44cd7a6708ba91d4d822a4183d479ffce9` |
| `fe_float` | 1,024 | `ead9e6f988f291049e31d43b12f3090edf221c7f6bc9a6dcb60e678912cd2eaf` |

### Which calls are taken

- **`standard_exponential`** takes what `standard_normal` takes for `size`, `dtype` and `out`. `method` must be absent or the string `"zig"`. NumPy treats every other value as `"inv"`, the inverse of the distribution function, and those calls stay with NumPy: each element is one `log1p`, and a vector `log1p` with the same bits as the system's does not exist here.
- **`exponential`** takes `scale` as `normal` takes its scale: a Python `float` or `int`, or `np.float64`, `np.float32`, `np.int64` or `np.int32`, finite and without a sign bit. Arrays of scales stay with NumPy.
- The generator must be an exact `Generator` on an exact `PCG64`, and the draw must have at least 256 elements, as for the other hooks on floating-point draws.

### A rejection takes a fixed number of words

The `float64` normal loops handle four words at a time, and the first `float32` one handled eight `uint32` values. When a lane is rejected, such a loop writes the lanes before it one at a time, runs NumPy's loop for that element to its end, and starts four new lanes from the state it reached. On the M1 Pro that `float32` loop took 1.59 ns per element. The same work with tables that never reject takes 0.52 ns. With 1.5% of draws rejected, each rejection cost about 70 ns.

Most of that is waiting, and it can be avoided. After a rejection in the wedge, NumPy uses one more word and then either returns `x` or starts a new draw. **Both ways, the next draw starts two words after the rejected one.** So the state does not depend on the decision. Only the number of elements written does:

```c
out[i] = x;              // written in any case
i += y < exp(-x);        // kept, or overwritten by the next draw
```

For example, with lanes 0 to 3 and lane 1 rejected, lane 2 supplies `U` and the next draw starts at lane 3. The loop can start its new lanes there while `exp` is still running, and the processor has no branch to guess.

The loops of `standard_exponential`, `exponential` and `standard_normal` on `float32` do four things that the old `float32` loop did not:

1. **It stores every lane of a batch, accepted or not.** Then it moves on by the number of accepted lanes in front of the first rejection. The next draws overwrite the rest. A batch only starts when all its lanes fit in the output.
2. **It resolves a wedge without a branch,** as above. The exponential tail uses exactly two words as well, so it needs no loop either. The normal tail can use any number of words and still runs NumPy's loop.
3. **It starts four new lanes in parallel.** Each is the last state jumped ahead by 1, 2, 3 or 4 steps, one multiplication each. The old loop made each lane from the one before it.
4. **It loads `ke[idx]` and `we[idx]` together.** The two tables are copied into one table of pairs when the hooks are prepared, so a lane needs one load and not two. The frozen tables remain the source.

On `float32` a rejection can leave half a word. The old loop then made one draw with branches. The new one computes the value of the cached half in any case and moves the output on by `has_uint32`, so this costs no branch either.

### What was tried for the loop

Native functions on an Apple M1 Pro, in nanoseconds per element, best of 300 rounds. All were timed in turn in one process, at a load average of about 210. Together they were compared with NumPy's scalar algorithm on 225 million draws. The `float32` forms of the two-pass loop still left a wrong state after some draws when they were dropped; the others agreed everywhere.

| `standard_normal`, `float32` | 1,024 | 4,096 | 65,536 | 1,048,576 |
|---|---:|---:|---:|---:|
| NumPy's algorithm, one element at a time | 2.40 | 2.53 | 2.71 | 2.76 |
| The loop before this change | 0.85 | 1.24 | 1.53 | 1.59 |
| Keep the first half of a batch when only the second half has a rejection | 0.94 | 1.31 | 1.61 | 1.66 |
| Store every lane, pairs of `ke` and `we` | 0.77 | 1.00 | 1.24 | 1.28 |
| The same, new lanes in parallel | 0.73 | 0.99 | 1.17 | 1.24 |
| **The same, wedge without a branch** | **0.73** | **0.83** | **0.97** | **1.00** |
| Two passes over blocks of 64 | 0.77 | 0.83 | 0.89 | 0.91 |

| `standard_exponential` | 1,024 | 4,096 | 65,536 | 1,048,576 |
|---|---:|---:|---:|---:|
| `float64`: NumPy's algorithm, one element at a time | 4.64 | 4.90 | 5.09 | 5.11 |
| `float64`: every lane stored, pairs, new lanes in parallel | 1.38 | 1.71 | 1.98 | 2.02 |
| **`float64`: the same, wedge without a branch** | **1.22** | **1.43** | **1.60** | **1.63** |
| `float64`: two passes over blocks of 64 | 1.42 | 1.43 | 1.51 | 1.53 |
| `float32`: NumPy's algorithm, one element at a time | 2.48 | 2.65 | 2.80 | 2.83 |
| `float32`: every lane stored, pairs, new lanes in parallel | 0.77 | 1.15 | 1.41 | 1.45 |
| **`float32`: the same, wedge without a branch** | **0.81** | **0.95** | **1.12** | **1.15** |
| `float32`: two passes over blocks of 64 | 0.85 | 0.86 | 0.91 | 0.93 |

- **Keeping the accepted half of a batch does not pay.** It adds a test that the processor cannot guess, and it saves four scalar conversions that cost little. The new lanes and the wrong guesses, which are the real cost, stay as they were.
- **A buffer of words that rejections do not throw away** also loses to the loop chosen. It took 1.38 ns for the `float32` normal and 2.23 ns for the `float64` exponential at 1,048,576 elements. The words have to be stored and loaded again, which costs more than making a few of them twice.
- **Two passes over blocks** make the values and a bit mask of the rejections first, then copy the values out and close the gaps. This never starts new lanes. It takes 6% to 20% less time from 65,536 elements up, and about 1.5 times as long as the loop chosen at 256 elements. It also needs separate handling for a wedge at the end of a block, a tail inside one, and the last blocks of the output. The gain does not justify that.

**The `float64` normal loops keep their old form.** With the new one, `standard_normal` on `float64` took 1.38 ns against 1.43 ns per element at 4,096 elements and 1.56 ns against 1.73 ns at 1,048,576, in the same run. Its rejections are rarer for each batch, since a batch has four lanes and not eight. The gain is small on ARM64, and the old loops are measured on x86-64, where the new one is not.

### Results of the exponential draws

`uv run delivery time --only standard_exponential`, `--only exponential` and `--only standard_normal` on an Apple M1 Pro (Python 3.13.12, NumPy 2.5.5). NumPy and hotkernels are timed in turn in one process. The load average was 6 at the start and 4 at the end. Three rounds on a busy machine, at load averages between 165 and 360, gave ratios within 10% of these.

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `rng.standard_exponential(n)` | 4,096 | 20.6 µs | 6.91 µs | **2.98x** |
| `rng.standard_exponential(n)` | 1,048,576 | 5.21 ms | 1.71 ms | **3.04x** |
| `rng.standard_exponential((n // 4, 4))` | 4,096 | 20.6 µs | 6.93 µs | **2.97x** |
| `rng.standard_exponential((n // 4, 4))` | 1,048,576 | 5.20 ms | 1.71 ms | **3.03x** |
| `rng.standard_exponential(n, dtype=float32)` | 4,096 | 11.6 µs | 4.85 µs | **2.40x** |
| `rng.standard_exponential(n, dtype=float32)` | 1,048,576 | 2.85 ms | 1.17 ms | **2.44x** |
| `rng.standard_exponential((n // 4, 4), dtype=float32)` | 4,096 | 11.7 µs | 4.86 µs | **2.41x** |
| `rng.standard_exponential((n // 4, 4), dtype=float32)` | 1,048,576 | 2.85 ms | 1.17 ms | **2.43x** |
| `rng.exponential(2.5, size=n)` | 4,096 | 21.0 µs | 7.01 µs | **2.99x** |
| `rng.exponential(2.5, size=n)` | 1,048,576 | 5.28 ms | 1.72 ms | **3.07x** |
| `rng.exponential(2.5, size=(n // 4, 4))` | 4,096 | 21.0 µs | 7.01 µs | **3.00x** |
| `rng.exponential(2.5, size=(n // 4, 4))` | 1,048,576 | 5.30 ms | 1.73 ms | **3.07x** |
| `rng.standard_normal(n, dtype=float32)` | 4,096 | 15.6 µs | 4.37 µs | **3.57x** |
| `rng.standard_normal(n, dtype=float32)` | 1,048,576 | 3.94 ms | 1.04 ms | **3.78x** |
| `rng.standard_normal((n // 4, 4), dtype=float32)` | 4,096 | 15.9 µs | 4.39 µs | **3.62x** |
| `rng.standard_normal((n // 4, 4), dtype=float32)` | 1,048,576 | 3.94 ms | 1.05 ms | **3.77x** |
| `rng.standard_exponential(n)` (declined) | 16 | 506 ns | 529 ns | +4.7% |
| `rng.standard_exponential(n, dtype=float32)` (declined) | 16 | 566 ns | 600 ns | +6.0% |
| `rng.exponential(2.5, size=n)` (declined) | 16 | 518 ns | 552 ns | +6.6% |

`standard_normal` on `float32` was 2.33x to 2.42x faster than NumPy with the loop before this one. The exponential draw on `float32` gains the least of these, and at 2.4x it is still worth its loop.

**On x86-64** (`uv run delivery time` on an Intel Core i5-14600KF, Python 3.14.10, NumPy 2.5.5, load averages 5.57 for `standard_exponential`, 4.87 for `exponential`, and 9.35 for `standard_normal`):

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `rng.standard_exponential(n)` | 4,096 | 10.7 µs | 6.39 µs | **1.67x** |
| `rng.standard_exponential(n)` | 1,048,576 | 2.45 ms | 1.57 ms | **1.56x** |
| `rng.standard_exponential((n // 4, 4))` | 4,096 | 10.7 µs | 6.38 µs | **1.68x** |
| `rng.standard_exponential((n // 4, 4))` | 1,048,576 | 2.45 ms | 1.57 ms | **1.56x** |
| `rng.standard_exponential(n, dtype=float32)` | 4,096 | 11.4 µs | 4.57 µs | **2.48x** |
| `rng.standard_exponential(n, dtype=float32)` | 1,048,576 | 2.70 ms | 1.09 ms | **2.48x** |
| `rng.standard_exponential((n // 4, 4), dtype=float32)` | 4,096 | 11.4 µs | 4.57 µs | **2.48x** |
| `rng.standard_exponential((n // 4, 4), dtype=float32)` | 1,048,576 | 2.69 ms | 1.09 ms | **2.47x** |
| `rng.exponential(2.5, size=n)` | 4,096 | 13.0 µs | 6.42 µs | **2.02x** |
| `rng.exponential(2.5, size=n)` | 1,048,576 | 3.22 ms | 1.57 ms | **2.05x** |
| `rng.exponential(2.5, size=(n // 4, 4))` | 4,096 | 13.0 µs | 6.42 µs | **2.02x** |
| `rng.exponential(2.5, size=(n // 4, 4))` | 1,048,576 | 3.22 ms | 1.57 ms | **2.05x** |
| `rng.standard_normal(n, dtype=float32)` | 4,096 | 26.3 µs | 3.97 µs | **6.61x** |
| `rng.standard_normal(n, dtype=float32)` | 1,048,576 | 6.58 ms | 936 µs | **7.03x** |
| `rng.standard_normal((n // 4, 4), dtype=float32)` | 4,096 | 26.3 µs | 4.00 µs | **6.57x** |
| `rng.standard_normal((n // 4, 4), dtype=float32)` | 1,048,576 | 6.59 ms | 936 µs | **7.04x** |
| `rng.standard_exponential(n)` (declined) | 16 | 355 ns | 374 ns | +5.2% |
| `rng.standard_exponential(n, dtype=float32)` (declined) | 16 | 428 ns | 456 ns | +6.6% |
| `rng.exponential(2.5, size=n)` (declined) | 16 | 366 ns | 387 ns | +5.9% |

On the commit before the new `float32` normal loop (`c446d76c`, load average 9.99), the old loop ran `rng.standard_normal(n, dtype=float32)` in 5.51 µs (4.78x) at 4,096 elements and 1.33 ms (4.98x) at 1,048,576. The new loop is **1.39x** faster at 4,096 and **1.42x** faster at 1,048,576 on x86-64 as well. The threshold stays at 256 elements (`STANDARD_EXPONENTIAL_MIN_N`, `EXPONENTIAL_MIN_N`), for the reason given for [`uniform`](#results-on-arm64).

### How the exponential draws were checked

- **Against NumPy's compiled functions.** The loops were linked in a harness with `libnpyrandom.a` itself, so that `random_standard_exponential_fill`, `random_standard_exponential_fill_f`, `random_exponential` and `random_standard_normal_fill_f` drew from the same states: 40,000 draws of 0 to 30,000 elements (84 million in all), from random states with and without a cached half word. The bytes and every field of the state agree. A build with AddressSanitizer and UndefinedBehaviorSanitizer passes the same comparison on 20,000 draws, and so does the portable C that stands in where neither NEON nor AVX2 is available.
- **Through NumPy.** `delivery check --only standard_exponential` and `--only exponential` compare the result, the state after it and the draws that follow. `tests/test_random_hooks.py` adds draws of 10,000,000 elements, which reach the tail thousands of times, every length from 254 to 273, 1,600 short chained draws of each kind, `out=` in both orders, and each form of argument that goes to NumPy.
- **The tables.** A test reads every table from `ziggurat_tables.h`, checks its digest, and finds its bytes in the `libnpyrandom.a` of the NumPy that is installed.
- **On x86-64.** The compiled AVX2 code runs in the Linux jobs of CI, which make the comparisons through NumPy, and holds no fused multiply-add. Native timings on the Intel Core i5-14600KF are recorded above.

## `integers`, and what `choice` gets from it

`Generator.integers(low, high, size, dtype, endpoint)` with scalar bounds runs on the same four lanes, for all nine element types that NumPy draws: `int64`, `int32`, `int16`, `int8`, the four unsigned types, and `bool` (kernels `integers_i64` to `integers_bool`). It is part of [issue 643](https://github.com/sofeikov/hotkernels/issues/643). `Generator.choice` has no hook of its own. With replacement it calls `integers` or `random` itself, so it gets faster through those hooks.

### What NumPy computes

NumPy makes both bounds Python integers and subtracts 1 from `high` unless `endpoint=True`. It then draws from the closed interval from `low` to `low + rng`, where `rng = high - low` [[6]](#ref-6). The element type and `rng` decide which part of the stream supplies the draws [[5]](#ref-5):

| Element type | `rng` | One unit of the stream | Value |
|---|---|---|---|
| Any | 0 | None is used | `low` |
| 64-bit | Below 2^32 - 1 | `next_uint32` | Lemire's method |
| 64-bit | 2^32 - 1 | `next_uint32` | `low + u` |
| 64-bit | Above that, below 2^64 - 1 | `next_uint64` | Lemire's method |
| 64-bit | 2^64 - 1 | `next_uint64` | `low + u`, modulo 2^64 |
| 32-bit | Below 2^32 - 1, or equal to it | `next_uint32` | Lemire's method, or `low + u` |
| 16-bit, 8-bit | Below the type's full range, or equal to it | A half or a quarter of a `next_uint32`, lowest part first | Lemire's method, or `low + u` |
| `bool` | 1 | One bit of a `next_uint32`, lowest first | The bit |

Lemire's method [[7]](#ref-7) turns a unit `u` of `b` bits into a number below $R = rng + 1$ with one multiplication:

$$
m = u R, \qquad \text{accept if } m \bmod 2^b \ge T, \qquad T = 2^b \bmod R, \qquad \text{value} = low + \lfloor m / 2^b \rfloor
$$

A rejected unit is dropped, and the next one is tried. For example, `integers(0, 10, dtype=np.uint8)` has $R = 10$ and $T = 256 \bmod 10 = 6$. The unit 77 gives $m = 770 = 3 \cdot 256 + 2$. Since $2 < 6$, it is rejected. The unit 78 gives $m = 780 = 3 \cdot 256 + 12$, which is the value 3.

### A rejection only closes a gap

In the Ziggurat draws a rejection uses extra words, and the lanes have to start again behind them. Here it does not. NumPy takes **the next unit of the same stream**, so the output is the accepted units in order, with nothing between them:

```
units      u0  u1  u2  u3  u4  u5  u6  u7
accepted   yes yes no  yes yes yes no  yes
output     v0  v1  v3  v4  v5  v7
```

So the loop never moves its lanes. Each step does the same work whatever is rejected:

1. Take four words from the lanes: 4, 8, 16 or 32 units.
2. Multiply them all, and compare the low halves with `T`.
3. Move the accepted values to the front with a table lookup and a byte shuffle, and store the whole vector.
4. Move the output on by the number accepted.

The next step overwrites what step 3 stored behind the accepted values. A step only starts when all its units fit in the output, so nothing is written past the end. The last elements are drawn one unit at a time.

When rejections are rare, a test that finds none skips step 3. When more than about one step in 32 has a rejection, the processor starts to guess that test wrong, and the loop then always does step 3. `T` and the number of units in a step decide this before the loop starts.

The 64-bit method needs the high half of a 128-bit product, which neither NEON nor AVX2 has. It multiplies one lane at a time and moves the output on by `m mod 2^64 >= T`, without a branch.

### The state after the call

- **The cached half word.** The 32-bit stream starts with the half word in `uinteger` if `has_uint32` is set. That is one unit of 32 bits, two of 16, four of 8 or 32 of one bit. The loop takes it first and then has whole words. The 64-bit stream does not touch the two fields.
- **`uinteger` after whole words** is the high half of the last word, with `has_uint32 = 0`, as for [`random` on `float32`](#what-numpy-computes).
- **What is left of a 32-bit unit is dropped.** NumPy's buffer of 16-bit, 8-bit and one-bit pieces belongs to one call. `integers(0, 10, size=3, dtype=np.uint8)` uses three quarters of a unit, and the next call starts with a new one.
- **`rng = 0` draws nothing.** NumPy fills the array with `low`, and the state stays as it is. The hook leaves these calls to NumPy.

### Which calls are taken

- **Bounds:** a Python `int` or a NumPy integer scalar for each. `high` may be absent or `None`, as in `integers(10)`. Everything else that NumPy accepts goes to NumPy: arrays and sequences, which it broadcasts, zero-dimensional arrays, floats, which it truncates, and `bool`.
- **Bounds NumPy raises on** go to NumPy: outside the element type, or `low > high`.
- **`dtype`:** absent, `int`, `bool`, a NumPy integer or boolean type, a native descriptor of one, or its usual name, such as `"int32"` or `"i4"`. `dtype=None` means `float64` to NumPy, which raises, so it is not the same as leaving it out.
- **`endpoint`:** absent, `True` or `False`.
- **`size`:** an `int` or a tuple of them, with **at least one element**, or no size.
- The generator must be an exact `Generator` on an exact `PCG64`, as for the other random hooks.

**There is no minimum of 256 elements.** NumPy calls `np.prod(size)` before it draws, in Python, so `rng.integers(0, 10, size=1)` takes about 2.3 µs, against about 0.5 µs for `rng.random(1)`. The hook replaces this work and not only the loop. The gain at one element therefore does not depend on the processor's vector unit, and the threshold does not have to wait for timings on x86-64 as it does for [`uniform`](#results-on-arm64).

**A call without a size is served too.** `rng.integers(10)` in a Python loop is common, and most of its time also goes to the bounds, which NumPy turns into two arrays and back. The hook draws one unit and returns what NumPy returns: a NumPy scalar, or a Python `int` or `bool` when `dtype` is the type `int` or `bool` itself. It keeps the interpreter lock, since releasing it costs more than the draw.

### `choice`

| Call | What NumPy does | Served by |
|---|---|---|
| `choice(a, size)` | `self.integers(0, n, size=size, dtype=np.int64)`, then `a.take` if `a` is an array | The `integers` hook, and the hooks of `take` |
| `choice(a)` | The same with `size=()` | The `integers` hook |
| `choice(a, size, p=p)` | `self.random(size)`, `p.cumsum()`, `searchsorted` | The hooks of `random`, for 256 elements or more, and of `searchsorted`. `np.cumsum` on `float64` has only an inexact kernel, which the default `install()` leaves out |
| `choice(a, size, replace=False, p=p)` | `self.random`, `np.cumsum`, `searchsorted` and `np.unique`, again until nothing is missing | The hooks of `searchsorted` and `unique`. The size it gives `random` is an `np.int64`, which the random hooks do not read |
| `choice(a, size, replace=False)` | A loop in C that draws one index at a time and keeps a hash set or swaps | Nothing |

These inner calls go through the same vectorcall pointers as a call from Python, which is why the hooks see them. `Generator.bytes` calls `integers` in the same way.

The last row stays with NumPy. A prototype wrote both of its algorithms anew in C with the draws of the loop above. It gave NumPy's indices and gained 1.14x at 256 of 512 elements, 1.22x at 4,096 of 8,192 and 1.55x at 1,048,576 of 2,097,152. The hash set and the swaps take most of the time, and the draws do not.

### Where the code is

The state of `PCG64`, its output function and the four lanes moved from `hook_random.c` to `pcg64.h`, unchanged. The integer loops are in `random_integers.h`. Neither file knows of Python, so both compile into a harness without it. A **plan** holds what is worked out once per call: the kind of unit, `low`, `R`, `T`, and whether step 3 always runs. The two shuffle tables, 2 KB and 256 bytes, are computed when the hook is installed. `try_integers` in `hook_random.c` reads the arguments and uses `serve_draw` for arrays, like the other methods.

### Results of `integers`

`uv run delivery time --only integers` on an Apple M1 Pro (Python 3.13.12, NumPy 2.5.5), at a load average of 8.0. NumPy and hotkernels are timed in turn in one process.

| Call | 16 elements | 4,096 elements | 1,048,576 elements | At 1,048,576 |
|---|---:|---:|---:|---:|
| `rng.integers(0, 10, size=n)` | 7.92x | 5.36x | **5.36x** | 2.48 ms → 462 µs |
| `rng.integers(0, 10**9, size=n)` | 7.57x | 8.39x | **8.47x** | 5.41 ms → 639 µs |
| `rng.integers(0, 10**12, size=n)` | 7.63x | 3.81x | **3.68x** | 4.62 ms → 1.26 ms |
| `rng.integers(2**64, size=n, dtype=uint64)` | 7.96x | 5.75x | **5.72x** | 4.63 ms → 809 µs |
| `rng.integers(0, 10, size=n, dtype=int32)` | 6.86x | 5.20x | **5.21x** | 2.37 ms → 456 µs |
| `rng.integers(2**32, size=n, dtype=uint32)` | 8.48x | 5.74x | **5.77x** | 2.37 ms → 411 µs |
| `rng.integers(0, 1000, size=n, dtype=int16)` | 7.21x | 6.28x | **6.18x** | 1.89 ms → 306 µs |
| `rng.integers(0, 1000, size=n, dtype=uint16)` | 7.94x | 6.30x | **6.12x** | 1.87 ms → 305 µs |
| `rng.integers(-5, 5, size=n, dtype=int8)` | 7.28x | 7.96x | **8.59x** | 1.56 ms → 181 µs |
| `rng.integers(0, 256, size=n, dtype=uint8)` | 8.14x | 9.07x | **9.55x** | 1.01 ms → 106 µs |
| `rng.integers(0, 2, size=n, dtype=bool)` | 8.41x | 10.05x | **15.08x** | 433 µs → 28.7 µs |
| `rng.choice(1000, size=n)` | 2.03x | 3.34x | **5.12x** | 2.40 ms → 469 µs |
| `rng.choice(items, size=n)`, 1,000 `float64` items | 2.04x | 4.14x | **5.82x** | 4.75 ms → 817 µs |

Calls that reach the hook and go to NumPy, `rng.integers(0, highs)` with an array of bounds, cost 1.4% more at 16 elements and 0.2% or less from 4,096.

**Short draws**, in nanoseconds per call, at a load average of 6.0:

| Call | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|
| `rng.integers(10)` | 914 | 198 | 4.61x |
| `rng.integers(0, 100, dtype=np.uint8)` | 1,276 | 233 | 5.47x |
| `rng.integers(0, 10, size=1)` | 2,322 | 309 | 7.51x |
| `rng.integers(0, 10, size=64)` | 2,399 | 332 | 7.21x |
| `rng.integers(0, 10, size=255)` | 2,912 | 446 | 6.53x |
| `rng.choice(1000)` | 3,190 | 646 | 4.94x |
| `rng.choice(1000, 1)` | 4,061 | 2,059 | 1.97x |

**The loops alone**, as native functions on 1,048,576 elements, in nanoseconds per element, at a load average of 23. "One at a time" draws one unit after another with this C, and the last column has the four lanes and the packing. NumPy's column is the function of its own `libnpyrandom.a`.

| Element type and range | NumPy | One at a time | Vector loop |
|---|---:|---:|---:|
| `int64`, 10 values | 2.27 | 1.26 | **0.41** |
| `int64`, 10^9 values | 4.95 | 1.35 | **0.61** |
| `int64`, 3 · 10^9 values | 9.55 | 1.82 | **0.82** |
| `int64`, 10^12 values | 4.35 | 1.84 | **1.27** |
| `int64`, 3 · 2^62 + 1 values | 11.21 | 2.47 | **1.69** |
| `int64`, all values | 4.29 | 1.68 | **0.77** |
| `int16`, 1,000 values | 1.78 | 0.94 | **0.28** |
| `int16`, 30,000 values | 6.15 | 1.03 | **0.30** |
| `uint8`, 100 values | 6.11 | 1.10 | **0.22** |
| `uint8`, all values | 0.96 | 0.52 | **0.10** |
| `bool` | 0.42 | 0.41 | **0.03** |

NumPy's time depends on how often it rejects, since each rejection is a branch that the processor may guess wrong. Where rejections are common, the vector loop has no such branch.

**Choosing how to pack before the loop starts is worth it both ways.** With the test for "no rejection" always made, 10^9 values take 1.43 ns per element instead of 0.61, and ten `uint8` values 0.43 instead of 0.17. With step 3 always done, ten `int64` values take 0.56 ns instead of 0.41.

**On x86-64** (`uv run delivery time --only integers` on an Intel Core i5-14600KF, Python 3.14.10, NumPy 2.5.5, load average 4.56):

| Call | 16 elements | 4,096 elements | 1,048,576 elements | At 1,048,576 |
|---|---:|---:|---:|---:|
| `rng.integers(0, 10, size=n)` | 8.48x | 3.69x | **3.34x** | 1.89 ms → 565 µs |
| `rng.integers(0, 10**9, size=n)` | 8.02x | 6.56x | **6.54x** | 4.10 ms → 627 µs |
| `rng.integers(0, 10**12, size=n)` | 8.12x | 1.50x | **1.17x** | 1.46 ms → 1.25 ms |
| `rng.integers(2**64, size=n, dtype=uint64)` | 7.75x | 1.93x | **1.41x** | 1.26 ms → 895 µs |
| `rng.integers(0, 10, size=n, dtype=int32)` | 7.24x | 3.94x | **3.19x** | 1.77 ms → 555 µs |
| `rng.integers(2**32, size=n, dtype=uint32)` | 8.54x | 3.85x | **3.11x** | 1.40 ms → 450 µs |
| `rng.integers(0, 1000, size=n, dtype=int16)` | 7.43x | 5.17x | **4.83x** | 1.41 ms → 293 µs |
| `rng.integers(0, 1000, size=n, dtype=uint16)` | 8.23x | 5.33x | **4.83x** | 1.41 ms → 292 µs |
| `rng.integers(-5, 5, size=n, dtype=int8)` | 7.66x | 8.03x | **8.51x** | 1.59 ms → 187 µs |
| `rng.integers(0, 256, size=n, dtype=uint8)` | 8.59x | 6.12x | **4.92x** | 523 µs → 106 µs |
| `rng.integers(0, 2, size=n, dtype=bool)` | 9.14x | 11.76x | **19.20x** | 526 µs → 27.4 µs |
| `rng.choice(1000, size=n)` | 2.02x | 2.71x | **3.25x** | 1.85 ms → 568 µs |
| `rng.choice(items, size=n)`, 1,000 `float64` items | 2.04x | 2.50x | **1.42x** | 4.56 ms → 3.22 ms |

The scalar call `rng.integers(10)` takes 114 ns instead of 613 ns (**5.36x**). An array of bounds, `rng.integers(0, highs)`, goes to NumPy and costs 1.5% more at 16 elements, 0.3% at 4,096, and 0.1% at 1,048,576. Every timed row beats NumPy at every size, and `10**9` gains 6.54x against 3.34x for `10`, so `INTEGERS_MIN_N = 1`, the scalar path, and `HK_INT_PACK_ONE_IN = 32` hold on x86-64 as well.

### How the integers were checked

- **As C functions.** The loops were compiled on their own and compared with calls of the installed NumPy, values and state: 147,476 calls and 254 million elements, with ranges that reject from never to nearly half of the units, and both states of the cached half word. NumPy 2.3.0 and 2.4.6 gave the same on 36,173 calls each. Builds with AddressSanitizer and UndefinedBehaviorSanitizer passed on 66,000 fills of exactly sized buffers. The portable C, which stands in where neither NEON nor AVX2 is available, gave NumPy's values and state on 36,173 calls.
- **Through NumPy.** `delivery check --only integers` compares the result, the state after it and the draws that follow. `tests/test_random_hooks.py` adds draws of 10,000,001 elements for 21 ranges, every length from 1 to 99 and around 256 and 512, chains that mix all the hooked draws, and each form of argument that goes to NumPy, with its result or error.
- **`choice`.** The tests name the kernel that serves each spelling, or that none does, and compare the elements and the state.
- **On x86-64.** The compiled AVX2 code runs in the Linux jobs of CI, which make the comparisons through NumPy, and holds no fused multiply-add. Native timings on the Intel Core i5-14600KF are recorded above.

### What was left out of `integers`

- **A hook for `choice`.** It would save the Python work around the draw, which is most of the 2 µs left at small sizes. It would also have to copy how `choice` reads `a`, `p`, `axis` and `shuffle`, for each NumPy version. The inner calls give the gain on long draws without any of that.
- **Ranges of one value.** NumPy draws nothing for them and fills an array. No loop here would be faster.
- **Float bounds**, such as `integers(0, 1e6)`. NumPy accepts them, so the result is right, but it takes NumPy's time. `start.md` tells users to write integers.
- **Arrays of bounds**, for the reason given for [`uniform`](#considered-and-left-out).
- **Splitting one draw over cores by its number of elements.** It works where nothing is rejected: whole element types, ranges of a power of two, and `bool`. For other ranges the place of element `i` in the stream depends on every rejection before it.

## One draw on several cores

With `hotkernels.install(threads=N)`, a long `Generator.random` (`float64` and `float32`) or `Generator.uniform` runs on up to `N` threads of the shared pool ([eager-multicore-design.md](eager-multicore-design.md)). It answers [issue 644](https://github.com/sofeikov/hotkernels/issues/644): **yes, one stream can be drawn on several cores and stay NumPy's stream, and it is worth it from 262,144 words.** The elements and the state after the call do not depend on `N`.

### Why these three draws can be cut

They use a fixed number of words: one for a `float64`, one for two `float32`. So the place of every element in the stream is known before the draw starts. A thread that fills the words from `k` on needs only the state after `k` steps:

$$
s_k = M^k s_0 + c \sum_{j=0}^{k-1} M^j \pmod{2^{128}}
$$

For example, to draw 1,000,000 numbers in two halves, the second thread jumps from $s_0$ to $s_{500000}$ and starts there. It writes the same half a million numbers that one thread would have written.

The jump takes one step for each binary digit of `k`, by repeated squaring [[8]](#ref-8). NumPy's own `PCG64.advance(k)` uses the same method. It costs up to about 0.1 µs (`hk_pcg_jump` in `pcg64.h`).

The Ziggurat draws (`standard_normal`, `normal`, `standard_exponential`, `exponential`) cannot be cut this way. How many words an element uses depends on the words, so no thread knows where its elements start. The same holds for `integers` with a range that rejects.

### How a draw is cut

- **The unit is one word,** which is 8 bytes of output for all three draws. One function therefore serves them all, with the loop passed as a pointer.
- **Threads claim blocks of 8,192 words** (64 KB, about 6 µs of work) from an atomic counter. Each claim jumps from $s_0$ to the start of its block. On a busy machine, or on slow and fast cores together, a thread that is held up then takes fewer blocks, and the others do not wait for a fixed share of it. The jump is under 2% of a block.
- **Threads are used from 262,144 words** (`HK_PAR_MIN_RANDOM`), with at least 65,536 words for each. That is 262,144 elements of `float64` and 524,288 of `float32`. Four threads start at that size, and eight from 524,288 words. Below it the call takes the one-thread loop, after one comparison.
- **Workers read only a copy of the state and the increment.** The calling thread writes the generator's fields once, after all blocks are done. The last state is one more jump, by the whole count.
- **The floating-point status** is what one thread leaves. `uniform` raises underflow for a range such as `(1e-310, 3e-310)`. The threads' flags are joined with those the calling thread had before.

On `float32`, only the whole words are cut. The calling thread uses a cached half word first, and draws the odd element at the end after the pool has finished, so `has_uint32` and `uinteger` are handled by the same code as with one thread. The words that are left decide about threads: with a half word cached, a draw of exactly 524,288 elements needs one word fewer than the minimum and stays on one thread.

`draw_words` in `hook_random.c` does all of this, for any fill that uses a fixed number of words.

### Locks

The order is always the same:

1. Make the output, with the interpreter lock held.
2. Take `bit_generator.lock`. It gives up the interpreter lock while it waits.
3. Release the interpreter lock.
4. Run the pool, which has a lock of its own.
5. Write the state, take the interpreter lock again, and release the generator's lock.

The pool's threads never need the interpreter lock or a generator's lock. So whoever has the pool always finishes. Two Python threads that share a `Generator` take turns, as with NumPy.

### Python threads that draw at the same time

NumPy's guide to filling an array from several threads gives each Python thread a `Generator` of its own [[9]](#ref-9). The calls do not hold the interpreter lock, so eight Python threads draw on eight cores. The pool runs one call at a time. If each of those calls waited for it, the eight threads would take turns.

So a draw never waits for the pool. **If another call has the pool, the calling thread fills the draw alone**, as with `threads=1`. For this the pool has `try_dispatch_nogil`, which returns at once when it is busy.

In nanoseconds per element, for draws of 1,048,576 `float64` elements into arrays that are used again, over all Python threads together (Apple M1 Pro, best of 12):

| Python threads | NumPy | `threads=1` | `threads=4`, waiting for the pool | `threads=4` |
|---:|---:|---:|---:|---:|
| 1 | 4.36 | 0.79 | 0.87 | **0.21** |
| 2 | 2.24 | 0.41 | 0.47 | **0.20** |
| 4 | 1.14 | 0.21 | 0.72 | **0.19** |
| 8 | 0.78 | 0.22 | 0.91 | **0.18** |

The column of the waiting form was measured before the change, at a load average of 24. There one Python thread gained nothing from four cores, so its first two rows say little. The other columns are from a run at 10. With four and eight Python threads in that earlier run, `threads=1` took 0.29 and 0.20 ns, so waiting made the draws 2.5 and 4.5 times slower.

### Results with several threads

An Apple M1 Pro (8 performance and 2 efficiency cores, Python 3.13.12, NumPy 2.5.5), at a load average of 11. NumPy and each thread count are timed in turn in one process. Before each call another draw runs on the calling thread alone, so the workers are asleep when it starts, as in a program that draws now and then. Milliseconds, best of 6 to 150 calls, with the median in brackets:

| Call | Elements | NumPy | 1 thread | 2 threads | 4 threads | 8 threads | 4 threads against 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rng.random(n)` | 131,072 | 0.566 (0.58) | 0.104 (0.11) | 0.104 (0.11) | 0.104 (0.11) | 0.104 (0.11) | not split |
| `rng.random(n)` | 262,144 | 1.12 (1.17) | 0.205 (0.21) | 0.118 (0.13) | 0.068 (0.08) | 0.068 (0.08) | **3.03x** |
| `rng.random(n)` | 1,048,576 | 4.48 (4.67) | 0.820 (0.86) | 0.445 (0.47) | 0.243 (0.26) | 0.226 (0.25) | **3.37x** |
| `rng.random(n)` | 4,194,304 | 18.2 (18.8) | 3.35 (3.47) | 1.75 (1.80) | 0.904 (1.11) | 0.828 (1.05) | **3.70x** |
| `rng.random(n)` | 16,777,216 | 74.6 (75.3) | 13.6 (14.0) | 7.00 (7.21) | 3.63 (4.37) | 2.99 (4.15) | **3.75x** |
| `rng.uniform(-1.5, 2.5, n)` | 262,144 | 1.14 (1.19) | 0.200 (0.21) | 0.124 (0.14) | 0.071 (0.10) | 0.082 (0.09) | **2.83x** |
| `rng.uniform(-1.5, 2.5, n)` | 1,048,576 | 4.54 (4.61) | 0.798 (0.81) | 0.438 (0.46) | 0.238 (0.26) | 0.196 (0.24) | **3.36x** |
| `rng.uniform(-1.5, 2.5, n)` | 16,777,216 | 74.6 (75.3) | 13.1 (13.3) | 6.79 (7.01) | 3.44 (3.54) | 2.60 (3.16) | **3.81x** |
| `rng.random(n, dtype=float32)` | 262,144 | 0.576 (0.59) | 0.103 (0.11) | 0.103 (0.11) | 0.103 (0.11) | 0.103 (0.11) | not split |
| `rng.random(n, dtype=float32)` | 524,288 | 1.15 (1.19) | 0.205 (0.21) | 0.123 (0.14) | 0.076 (0.10) | 0.080 (0.10) | **2.72x** |
| `rng.random(n, dtype=float32)` | 1,048,576 | 2.28 (2.37) | 0.408 (0.43) | 0.232 (0.25) | 0.133 (0.16) | 0.125 (0.16) | **3.06x** |
| `rng.random(n, dtype=float32)` | 16,777,216 | 37.5 (37.9) | 6.59 (6.84) | 3.52 (3.62) | 1.88 (2.23) | 1.64 (1.83) | **3.51x** |

On four threads, `rng.random(1_048_576)` is 18 times as fast as NumPy. One thread is 5.5 times as fast.

- **The gain flattens after four threads.** Four take 0.21 to 0.23 ns per `float64` from 1,048,576 elements, and eight 0.16 to 0.22 ns, which is 37 to 52 GB/s of output. One thread writes 10 GB/s. That is far from what the memory takes, since the 128-bit multiplications are its limit.
- **Memory that is new is slower.** macOS clears each page at its first use. For 4,194,304 elements in pages never used before, NumPy took 20.9 ms, one thread 5.53 ms, four 2.45 ms and eight 1.99 ms: four threads gain 2.3x there, not 3.7x. A program that keeps its arrays pays this. One that frees them gets the same pages again.
- **`uv run delivery time`** with `HOTKERNELS_THREADS=4` gives, at 1,048,576 elements, 12.8x over NumPy for `random` on `float64` and on `float32`, and 13.0x for `uniform`, at load averages of 11.7 and 10.9. With one thread it gives 5.5x, 5.6x and 5.6x. Its draws come one after another, with the threads still awake. At 4,096 elements the setting makes no difference.

**Why 262,144 words.** The draws below were cut from 16,384 words up, by a test setting. Microseconds for `rng.random(out=x)` on `float64`, best of 400 with the median in brackets, workers asleep:

| Elements | 1 thread | 2 threads | 4 threads | 8 threads |
|---:|---:|---:|---:|---:|
| 16,384 | 13.2 (13.8) | 10.3 (18.1) | 10.2 (31.4) | 10.6 (31.5) |
| 32,768 | 27.0 (27.4) | 24.9 (53.1) | 20.8 (60.2) | 36.0 (70.5) |
| 65,536 | 52.2 (55.0) | 32.6 (55.9) | 31.7 (62.1) | 34.3 (67.9) |
| 131,072 | 104 (108) | 61.2 (86.7) | 52.7 (84.2) | 50.3 (81.5) |
| 262,144 | 207 (217) | 118 (139) | 72.1 (117) | 70.2 (108) |

Waking the workers costs tens of microseconds in the median call. So the best call gains early, but the median one loses up to 65,536 elements. At 131,072 it gains 1.2x to 1.3x, for up to eight cores of work. At 262,144 it gains 1.6x to 2.0x, and that is the first size where the gain is worth the cores.

**On x86-64** (Intel Core i5-14600KF, 14 cores / 20 threads, Linux, Python 3.14.10, NumPy 2.5.5, workers asleep before each call, unpinned). Milliseconds, best of 8 to 60 calls, with the median in brackets:

| Call | Elements | NumPy | 1 thread | 2 threads | 4 threads | 8 threads | 4 threads against 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rng.random(n)` | 131,072 | 0.166 (0.17) | 0.125 (0.16) | 0.112 (0.12) | 0.112 (0.12) | 0.112 (0.15) | not split |
| `rng.random(n)` | 262,144 | 0.329 (0.33) | 0.245 (0.31) | 0.160 (0.19) | 0.096 (0.11) | 0.092 (0.10) | **2.55x** (med 2.86x) |
| `rng.random(n)` | 524,288 | 0.650 (0.66) | 0.493 (0.62) | 0.321 (0.37) | 0.163 (0.21) | 0.096 (0.11) | **3.02x** (med 2.91x) |
| `rng.random(n)` | 1,048,576 | 1.30 (1.32) | 1.01 (1.24) | 0.585 (0.68) | 0.318 (0.39) | 0.185 (0.21) | **3.18x** (med 3.19x) |
| `rng.random(n)` | 4,194,304 | 7.56 (7.82) | 6.94 (7.25) | 4.17 (4.52) | 2.77 (3.12) | 2.19 (2.52) | **2.51x** (med 2.33x) |
| `rng.random(n)` | 16,777,216 | 30.2 (30.3) | 27.2 (27.8) | 16.6 (16.8) | 10.8 (11.0) | 7.80 (7.86) | **2.52x** (med 2.53x) |
| `rng.random(out=x)` | 262,144 | 0.324 (0.33) | 0.225 (0.30) | 0.197 (0.22) | 0.065 (0.07) | 0.061 (0.07) | **3.43x** (med 4.14x) |
| `rng.random(out=x)` | 1,048,576 | 1.29 (1.33) | 0.957 (1.23) | 0.516 (0.67) | 0.268 (0.35) | 0.147 (0.18) | **3.58x** (med 3.54x) |
| `rng.random(out=x)` | 4,194,304 | 5.34 (5.40) | 4.40 (4.91) | 2.62 (2.91) | 1.48 (1.63) | 0.795 (0.87) | **2.97x** (med 3.01x) |
| `rng.random(out=x)` | 16,777,216 | 21.5 (21.6) | 19.1 (19.5) | 11.2 (11.5) | 6.34 (6.52) | 4.57 (4.62) | **3.01x** (med 2.99x) |
| `rng.uniform(-1.5, 2.5, n)` | 262,144 | 0.509 (0.52) | 0.251 (0.26) | 0.167 (0.20) | 0.099 (0.12) | 0.082 (0.10) | **2.52x** (med 2.16x) |
| `rng.uniform(-1.5, 2.5, n)` | 1,048,576 | 2.01 (2.02) | 1.01 (1.03) | 0.648 (0.69) | 0.367 (0.40) | 0.193 (0.22) | **2.76x** (med 2.60x) |
| `rng.uniform(-1.5, 2.5, n)` | 4,194,304 | 10.7 (19.3) | 6.49 (11.2) | 4.93 (6.39) | 3.27 (4.06) | 2.69 (3.64) | **1.99x** (med 2.75x) |
| `rng.uniform(-1.5, 2.5, n)` | 16,777,216 | 41.7 (42.4) | 24.8 (26.1) | 19.0 (19.6) | 12.2 (14.1) | 11.9 (13.1) | **2.03x** (med 1.86x) |
| `rng.random(n, dtype=float32)` | 262,144 | 0.353 (0.37) | 0.121 (0.13) | 0.110 (0.11) | 0.111 (0.11) | 0.109 (0.11) | not split |
| `rng.random(n, dtype=float32)` | 524,288 | 0.701 (0.71) | 0.235 (0.25) | 0.144 (0.19) | 0.083 (0.11) | 0.067 (0.09) | **2.82x** (med 2.23x) |
| `rng.random(n, dtype=float32)` | 1,048,576 | 1.39 (1.42) | 0.477 (0.50) | 0.280 (0.33) | 0.154 (0.19) | 0.090 (0.11) | **3.10x** (med 2.61x) |
| `rng.random(n, dtype=float32)` | 16,777,216 | 41.8 (42.5) | 20.1 (20.5) | 9.34 (11.9) | 6.58 (7.44) | 6.54 (6.97) | **3.05x** (med 2.76x) |

The verdict is **go** on x86-64 as well, with `HK_PAR_MIN_RANDOM = 262,144` words. At that threshold, four threads beat one by 2.52x to 3.43x best (2.16x to 4.14x median). At 4,194,304 to 16,777,216 elements, four threads still beat one by 1.99x to 3.05x best (1.86x to 3.01x median), and eight threads reach about 29 GB/s on pre-faulted 128 MB `out=x` (4.57 ms against 19.06 ms on one thread). On Linux, `uv run delivery time` pins the process to a single CPU (`cores.claim()`), so multi-core speed must be timed unpinned rather than through `HOTKERNELS_THREADS=4 uv run delivery time`.

### How the split was checked

- **Through NumPy.** `tests/test_eager_parallel.py` compares elements, memory layout and state with NumPy at 1, 2, 3, 4 and 8 threads: 22 sizes in a chain, for both element types of `random` and for `uniform`, new arrays and `out=` in both orders, with and without a cached half word. The minimum is lowered for this, so that small draws are cut too. Another test uses the real minimum, with sizes around it and 3,000,001 words. A third starts a new process and checks that the workers start at 262,144 words and not one below, and never for the draws that cannot be cut.
- **Several Python threads.** Six threads share one `Generator` and have one each, with `np.tanh` on the pool in between. Every draw from the shared one is an unbroken piece of the stream, and no piece is missing. A longer run had eight threads, a thread that changed the thread count all the time, and 689 forks: 231,000 rounds, without a wrong draw or a hang.
- **`delivery check --threads 4`** makes its comparisons with the pool on. Its cases for `random` and `uniform` have draws on both sides of the minimum.
- **As C functions.** The split was compiled with the pool's own source, without Python, and compared with one thread on 38 million elements at 2 to 8 threads, and with six callers at once. ThreadSanitizer, AddressSanitizer and UndefinedBehaviorSanitizer find nothing.

### Considered and left out of the split

- **A fixed share for each thread.** It needs one jump for each thread and not one for each block, but the slowest thread then decides when the draw ends. On four threads of a quiet machine it is as fast as blocks. On eight, some of which land on slow cores or share one with another program, it takes 0.18 ns per element at 4,194,304 elements against 0.12 ns.
- **Other block sizes.** On four and eight threads, 4,096, 16,384 and 32,768 words gave times within about 10% of 8,192, in either direction. With 65,536 words a block is a fixed share again at the smallest size, and is slower on eight threads.
- **`integers` where nothing is rejected.** Whole element types, ranges of a power of two and `bool` could use the same split. One thread already writes `uint8` at about 10 GB/s, and such ranges are the smaller part of the calls. They stay on one thread.
- **The Ziggurat draws.** Threads could draw blocks speculatively and join them where the streams meet. Each block would then depend on how many words the one before it used, and that is work for a design of its own.

## The legacy functions: `np.random.rand` and `np.random.randn`

`np.random.rand`, `np.random.randn` and the other functions of the module are methods of one global `RandomState`. It draws from the Mersenne Twister, MT19937 [[10]](#ref-10), and not from PCG64. NumPy keeps them for old programs, and there are many. [Issue 645](https://github.com/sofeikov/hotkernels/issues/645) asks if they are worth a hook. **They are: with NumPy's bits and NumPy's `get_state()`, both are 3.5x as fast as in NumPy at 4,096 elements, and `rand` 3.7x and `randn` 3.5x at 1,048,576, on an Apple M1 Pro.** The bar was 1.5x.

### What NumPy computes for them

**The generator.** MT19937 holds 624 words of 32 bits and a position. It hands out the words one after another, each through four shifts and xors, the *tempering*. When a word is needed and the position is 624, the *twist* first replaces all 624 words:

$$
k_i \leftarrow k_{i+397} \oplus A(\text{top bit of } k_i,\ \text{low 31 bits of } k_{i+1}), \qquad \text{indices modulo } 624
$$

**`rand`.** Two words `a` and `b` make one double, `((a >> 5) * 2^26 + (b >> 6)) / 2^53`. Both operations are exact.

**`randn`.** This is the polar method of Marsaglia and Bray [[11]](#ref-11), in the function `legacy_gauss` [[12]](#ref-12):

1. Draw `x1 = 2d - 1` and `x2 = 2d' - 1` from two doubles.
2. Let `r2 = x1*x1 + x2*x2`. If `r2 >= 1` or `r2 == 0`, go back to 1. This happens for 21% of the pairs.
3. Let `f = sqrt(-2 log(r2) / r2)`. Return `f * x2`, and keep `f * x1` for the next element.

The kept value is the pair `has_gauss` and `gauss` of the `RandomState`. For example, `randn(3)` makes two pairs, returns three of the values, and leaves the fourth in `gauss` with `has_gauss = 1`. The next `randn` starts with it.

On ARM64 the wheels compute `r2` as `fma(x1, x1, x2*x2)`, on x86-64 with two products and a sum. No other step is affected.

### Why vector code can give the same bits

- **The twist** reads 397 words ahead or 227 words back. Both are more than a vector, so four words (NEON) or eight (AVX2) can be computed together, in place.
- **The tempering and the conversion** work on each word alone. All steps are exact, so their order does not matter.
- **The attempts of `randn`** use four words each, whether they are accepted or not. So a rejection only closes a gap, as in [`integers`](#a-rejection-only-closes-a-gap): a whole block is converted, and one loop writes every attempt at the end of the list and moves the end only if the attempt is accepted. It has no branch that can be mispredicted.
- **`log` must be the C library's own.** NumPy calls `log` for each pair, and its last bit depends on the library. The loop calls the same function, one value at a time. The division and the square root are correctly rounded everywhere, so they are done in vectors.

`log` takes 4.0 ns per call on the M1 Pro, for two elements. That is about half of the time of `randn` and the limit to its gain. A vector `log` that is allowed another last bit, under `install(inexact=True)`, would save little: `log_inexact_f64` is 1.54x as fast as the library's ([kernel-findings.md](kernel-findings.md)), so `randn` would gain 1.2x more. It would also give a seeded program other numbers, which is what people keep `np.random.seed` for. **There is no inexact form.**

### The state after the call, for MT19937

`get_state()` returns the 624 words, the position, `has_gauss` and `gauss`. All must be NumPy's:

- **The twist is lazy.** After a draw that uses the last word of a block, the position is 624 and the words are still the old ones. The twist comes with the next word that is needed.
- **The position can be odd.** `RandomState(seed)` starts at 624, but `RandomState()` without a seed, and so the global one, starts at 623. Then one double in each block takes its first word before the twist and its second after it. An attempt of `randn` can be split in the same way.
- **The last block of `randn`** stops at the attempt that gives the last element.
- **`gauss` after an even number of elements is 0.0.** NumPy stores the second value of each pair there and clears it when it returns it. `set_state` can make a state with `has_gauss = 0` and another `gauss`, and the first pair must overwrite it.
- **`has_gauss` can be a number other than 0 and 1**, through `set_state`. NumPy tests it for nonzero.

### Which methods to hook

`rand` and `random` call `self.random_sample(size=...)`, and `randn` calls `self.standard_normal(size=...)`. NumPy makes these calls through the same method objects that Python code sees. So two hooks serve every spelling:

| Hook | Serves |
|---|---|
| `random_state.random_sample`, on `RandomState.random_sample` | `np.random.rand`, `random`, `random_sample`, `ranf` and `sample`, the same methods of any `RandomState`, and `np.random.choice(a, size, p=p)`, which draws with it |
| `random_state.standard_normal`, on `RandomState.standard_normal` | `np.random.randn` and `standard_normal`, and the same methods of any `RandomState` |

The kernels are `legacy_random_sample_f64` and `legacy_standard_normal_f64`. `np.random.normal` and `np.random.uniform` call NumPy's C code directly and reach neither hook.

### Reading a `RandomState` safely

PCG64's state is reached through the capsule that every bit generator offers. `has_gauss` and `gauss` have no such interface. `get_state()` copies all 624 words into a new array, which costs more than a short draw. So the hook reads them from the object itself, in the order in which `mtrand.pyx` declares its fields [[13]](#ref-13):

```
vtable | _bit_generator | _bitgen (5 pointers, a copy of the capsule's) | _aug_state: pointer to _bitgen, has_gauss, gauss
```

**The layout is tested before a hook is applied,** on a `RandomState` made for the purpose. The object must be large enough for the fields. `_bit_generator` must be the object that the attribute of that name returns, and the pointer in `_aug_state` must point to `_bitgen`. Values given to `set_state` must be found at the assumed places, and a value written there must be found by `get_state`. The words and the position of the MT19937 must agree as well, and its `next_double` must agree with the loop's across a twist. If one test fails, these two hooks are not installed, and the others are.

**Each call then checks** that:

- the object is an exact `RandomState`, and its bit generator an exact `MT19937`
- the functions in `_bitgen` are the ones found in the test
- `_bitgen` and the capsule of `_bit_generator` have the same state pointer. `_bit_generator` is a public attribute that a program can replace, but NumPy goes on drawing from the copy.
- the position is between 0 and 624. NumPy 2.4 lets `set_state` store any number.

The last two are tested with the lock held, since `np.random.set_bit_generator` can change the generator while the call waits for it. The lock is the bit generator's, which is also the one NumPy takes. Because nothing is kept between two calls, `np.random.seed`, `set_state`, `set_bit_generator` and pickling work as before.

**Taken:** `size` as an `int` or a non-empty tuple of them, with at least 256 elements, as for the other hooks. Everything else goes to NumPy.

### Where the MT19937 code is

- `mt19937.h` has the twist, the conversion to doubles and the two fills, with NEON, AVX2 and plain C forms.
- `hook_random.c` has the two hooks, the test of the layout and the checks of each call. They share the output array, the lock and the interpreter lock with the `Generator` hooks. Only the reading and writing of the state is their own.

### Results of the legacy draws

`uv run delivery time --only legacy_random_sample` and `--only legacy_standard_normal` on an Apple M1 Pro, Python 3.13.12, NumPy 2.5.5, load averages 9.9 and 9.6:

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `np.random.rand(n)` | 4,096 | 14.1 µs | 3.99 µs | **3.52x** |
| `np.random.rand(n)` | 1,048,576 | 3.52 ms | 0.943 ms | **3.73x** |
| `np.random.random((n // 4, 4))` | 4,096 | 14.0 µs | 3.97 µs | **3.54x** |
| `np.random.random((n // 4, 4))` | 1,048,576 | 3.53 ms | 0.978 ms | **3.61x** |
| `np.random.randn(n)` | 4,096 | 63.3 µs | 18.0 µs | **3.52x** |
| `np.random.randn(n)` | 1,048,576 | 15.7 ms | 4.51 ms | **3.49x** |
| `np.random.standard_normal((n // 4, 4))` | 4,096 | 61.7 µs | 17.9 µs | **3.45x** |
| `np.random.standard_normal((n // 4, 4))` | 1,048,576 | 15.8 ms | 4.55 ms | **3.48x** |

The best time for each size, in ns per element, with NumPy and hotkernels timed in turn in one process (load average 9):

| Elements | `rand`, NumPy | `rand`, hotkernels | | `randn`, NumPy | `randn`, hotkernels | |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4.72 | 1.95 | 2.42x | 13.84 | 5.21 | 2.66x |
| 512 | 3.99 | 1.38 | 2.88x | 13.67 | 4.56 | 3.00x |
| 1,024 | 3.66 | 1.22 | 3.00x | 14.00 | 4.43 | 3.16x |
| 65,536 | 3.34 | 0.90 | 3.70x | 14.89 | 4.23 | 3.52x |

A call that is left to NumPy pays for the checks of its arguments: 4 ns on 154 ns for `rand()`, and 10 to 30 ns on about 420 ns and 600 ns for 16 elements of `rand` and `randn`.

**On x86-64** (`uv run delivery time --only legacy_random_sample` and `--only legacy_standard_normal` on an Intel Core i5-14600KF, Python 3.14.10, NumPy 2.5.5, load averages 3.34 and 3.55):

| Call | Elements | NumPy | hotkernels | Faster by |
|---|---:|---:|---:|---:|
| `np.random.rand(n)` | 4,096 | 11.1 µs | 2.42 µs | **4.59x** |
| `np.random.rand(n)` | 1,048,576 | 2.74 ms | 548 µs | **5.00x** |
| `np.random.random((n // 4, 4))` | 4,096 | 11.1 µs | 2.39 µs | **4.63x** |
| `np.random.random((n // 4, 4))` | 1,048,576 | 2.74 ms | 548 µs | **5.00x** |
| `np.random.randn(n)` | 4,096 | 38.1 µs | 12.8 µs | **2.99x** |
| `np.random.randn(n)` | 1,048,576 | 9.69 ms | 3.18 ms | **3.04x** |
| `np.random.standard_normal((n // 4, 4))` | 4,096 | 38.1 µs | 12.7 µs | **3.00x** |
| `np.random.standard_normal((n // 4, 4))` | 1,048,576 | 9.70 ms | 3.19 ms | **3.04x** |
| `np.random.rand(n)` (declined) | 16 | 310 ns | 334 ns | +7.8% |
| `np.random.random((n // 4, 4))` (declined) | 16 | 296 ns | 319 ns | +8.1% |
| `np.random.randn(n)` (declined) | 16 | 420 ns | 442 ns | +5.3% |
| `np.random.standard_normal((n // 4, 4))` (declined) | 16 | 392 ns | 409 ns | +4.5% |

The best time for each size on the same Intel Core i5-14600KF, in ns per element, with NumPy and hotkernels timed in turn in one process:

| Elements | `rand`, NumPy | `rand`, hotkernels | | `randn`, NumPy | `randn`, hotkernels | |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 3.61 | 1.48 | 2.43x | 8.91 | 3.89 | 2.29x |
| 512 | 3.20 | 1.04 | 3.08x | 8.76 | 3.45 | 2.54x |
| 1,024 | 2.94 | 0.80 | 3.67x | 8.77 | 3.27 | 2.68x |
| 4,096 | 2.70 | 0.60 | 4.53x | 8.83 | 3.05 | 2.89x |
| 65,536 | 2.61 | 0.52 | 4.96x | 9.11 | 3.00 | 3.04x |
| 1,048,576 | 2.61 | 0.52 | 5.00x | 9.21 | 3.01 | 3.06x |

The verdict is **go** for both on x86-64 as well: they clear the 1.5x bar and stay well above NumPy at the 256-element minimum.

### What was tried for the loop of `randn`

Per element at 1,048,576 elements, in C, load average 5:

| How the accepted attempts are collected | ns |
|---|---:|
| `x1`, `x2` and `r2` of a block in vectors, then a second loop that closes the gaps | 4.51 |
| the same, with vector lanes stored one by one | 4.34 |
| **one plain loop for both** | **4.28** |

The plain loop is kept. It is the fastest, and there is one source for both architectures.

### How the legacy draws were checked

- **`uv run delivery check`** runs 189 calls of the two. They cover the sizes around the minimum and around one block, starts at even and odd positions, with and without a kept value, the states that only `set_state` can make, and every spelling. Each compares the elements, the whole state after the call, and three further draws with NumPy's.
- **The loops as plain C**, against NumPy's scalar algorithm: no difference in 453 million elements, with the state compared after every call. AddressSanitizer and UndefinedBehaviorSanitizer find nothing in 46 million. The AVX2 loops, with each intrinsic replaced by plain C, agree on 91 million on ARM64, and their x86-64 assembly has no fused multiply-add.
- **`tests/test_random_legacy.py`** has the tests of the hook: chained draws, `seed`, `set_state`, `set_bit_generator` and pickling between draws, every one of the 625 positions, a replaced `_bit_generator`, and a shared generator in several Python threads.
- **A stress run** of 20 seconds: six threads drew from the global generator while another replaced and reseeded it, with 589 forks. There was no error, no hang and no lock left held.

### Considered and left out of the legacy draws

- **`np.random.normal(loc, scale, n)` and `np.random.uniform(low, high, n)`.** They need two more hooks, because they call NumPy's C code directly. The loops would be these with one more operation. The issue asks about `rand` and `randn` only.
- **`np.random.randint`, `permutation` and `shuffle`.** They have other algorithms, and draw one word at a time with rejections.
- **Several cores.** A thread must start in the middle of the stream. PCG64 jumps there with one multiplication and one addition. For MT19937 a jump is known [[14]](#ref-14), but it works on polynomials over the 19,937 bits of the state, and needs one computed for each distance. That is much code for functions that new programs should not use.
- **A lower minimum.** At 256 elements the gain is 2.4x or more, so it would continue below. But a call then has to twist and convert a block for a few values, and 256 is the minimum of the other float draws.

## References

<a id="ref-1"></a>1. Melissa E. O'Neill (2014). *PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation*. Harvey Mudd College Technical Report HMC-CS-2014-0905. <https://www.pcg-random.org/pdf/hmc-cs-2014-0905.pdf>.
Defines the 128-bit LCG state transition and XSL-RR-128-64 output permutation used by NumPy's PCG64.

<a id="ref-2"></a>2. George Marsaglia and Wai Wan Tsang (2000). The Ziggurat Method for Generating Random Variables. *Journal of Statistical Software*, 5(8). <https://doi.org/10.18637/jss.v005.i08>.
Introduces the Ziggurat rejection algorithm for normal variates.

<a id="ref-3"></a>3. Jurgen A. Doornik (2005). *An Improved Ziggurat Method to Generate Normal Random Samples*. Nuffield College, University of Oxford. <https://www.doornik.com/research/ziggurat.pdf>.
Documents the double-precision 256-layer Ziggurat formulation and table construction.

<a id="ref-4"></a>4. NumPy Enhancement Proposal 19 (2018). *Random Number Generator Policy*. <https://numpy.org/neps/nep-0019-rng-policy.html>.
Establishes NumPy's stream-compatibility guarantee for `Generator` and `PCG64`.

<a id="ref-5"></a>5. NumPy developers (2026). `numpy/random/src/distributions/distributions.c`, NumPy 2.5.5. <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>.
The C expressions of `random_uniform` and `next_float`, and the bounded integers of the `random_bounded_*_fill` functions, which the fills reproduce bit for bit.

<a id="ref-6"></a>6. NumPy developers (2026). `numpy/random/_generator.pyx`, NumPy 2.5.5. <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/_generator.pyx>.
`Generator.uniform`: how the range is computed and which bounds raise, with the checks themselves in `_common.pyx` beside it. `Generator.integers` and `Generator.choice`: which function draws, with the bounds of `integers` handled in `_bounded_integers.pyx.in`.

<a id="ref-7"></a>7. Daniel Lemire (2019). Fast Random Integer Generation in an Interval. *ACM Transactions on Modeling and Computer Simulation*, 29(1), 1–12. <https://doi.org/10.1145/3230636>.
The multiplication with rejection that NumPy uses for bounded integers, and why its result has no bias.

<a id="ref-8"></a>8. F. B. Brown (1994). Random number generation with arbitrary strides. *Transactions of the American Nuclear Society*, 71, 202–203. <https://www.osti.gov/biblio/89100>.
The jump of a linear congruential generator over any number of steps by repeated squaring, which NumPy's `PCG64.advance` and the split of one draw over threads both use.

<a id="ref-9"></a>9. NumPy developers (2026). *Multithreaded generation*. NumPy reference guide. <https://numpy.org/doc/stable/reference/random/multithreading.html>.
The pattern of one generator for each Python thread, which a draw on the pool must not slow down.

<a id="ref-10"></a>10. Makoto Matsumoto and Takuji Nishimura (1998). Mersenne twister: a 623-dimensionally equidistributed uniform pseudo-random number generator. *ACM Transactions on Modeling and Computer Simulation*, 8(1), 3–30. <https://doi.org/10.1145/272991.272995>.
The generator behind `RandomState`: its twist, its tempering, and why the state is 624 words.

<a id="ref-11"></a>11. G. Marsaglia and T. A. Bray (1964). A Convenient Method for Generating Normal Variables. *SIAM Review*, 6(3), 260–264. <https://doi.org/10.1137/1006063>.
The polar method, which NumPy's `legacy_gauss` uses for its pairs of normal values.

<a id="ref-12"></a>12. NumPy developers (2026). `numpy/random/src/legacy/legacy-distributions.c`, NumPy 2.5.5. <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/legacy/legacy-distributions.c>.
The C expressions of `legacy_gauss`, frozen since NumPy 1.16, which the loop of `randn` reproduces bit for bit. The generator itself is in `src/mt19937/` beside it.

<a id="ref-13"></a>13. NumPy developers (2026). `numpy/random/mtrand.pyx`, NumPy 2.5.5. <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/mtrand.pyx>.
The fields of `RandomState`, which methods call each other, and how a bit generator is replaced.

<a id="ref-14"></a>14. Hiroshi Haramoto, Makoto Matsumoto and Pierre L'Ecuyer (2008). A Fast Jump Ahead Algorithm for Linear Recurrences in a Polynomial Space. *Sequences and Their Applications – SETA 2008*, Lecture Notes in Computer Science, 290–298. <https://doi.org/10.1007/978-3-540-85912-3_26>.
How to jump ahead in MT19937, and what it costs. To be read before a legacy draw is cut over several cores.
