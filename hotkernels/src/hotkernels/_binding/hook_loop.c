// Inner-loop hook: a ufunc's loop for one element type, replaced through
// PyUFunc_ReplaceLoopBySignature, the interface NumPy provides for this.
//
// `np.clip(x, lo, hi)` and `x.clip(lo, hi)` both run the `clip` ufunc, whose
// loop receives four operands: x, lo, hi and the output. NumPy has settled
// the element type before the loop is called and describes the memory layout
// through `steps`, the distance in bytes between consecutive elements of each
// operand. A scalar bound has a step of zero.
//
// On ARM64 and x86-64 the loops of `add` and `subtract` on float64 and
// float32, and of `multiply` and `divide` on float64, are hooked too, for
// the calls that write their result over their first input: `w -= b`,
// `w += b`, `w *= 0.9`, `w /= s`, and the in-place operation NumPy
// substitutes for `t + b` when `t` is a temporary. See
// docs/gradient-step-findings.md and below.
//
// Also on ARM64, the `dd->?` loops of the six comparisons, `less`,
// `less_equal`, `greater`, `greater_equal`, `equal` and `not_equal`, are
// hooked for contiguous operands: `x < y`, `x < 0.5`, `0.5 < x`, `x == y`
// and the rest, and the same calls spelled `np.less(x, y)`. NumPy's own loops
// there run at one speed whatever the size, slower than memory. See
// docs/elementwise-arm64-findings.md and below.
//
// On ARM64 and x86-64 the loop of `remainder` on float64 is hooked too, for a
// number as the divisor: `x % 180.0`, `np.remainder(x, c)`, `np.mod(x, c)`.
// NumPy's loop calls the C library's fmod for each element; the binding's
// finds the same bits with a division and a fused multiply-add on two
// elements at a time on ARM64 and four on x86-64, and raises the same
// floating-point flags (remainder_f64.h, docs/remainder-design.md).
//
// On ARM64 and x86-64 the loop of `arctan2` on float64 is hooked too:
// `np.arctan2(y, x)`. NumPy's loop calls the C library's atan2 (or SVML on
// x86-64 with AVX-512) for each element. On ARM64 under default install(),
// atan2_f64 computes the atan2 of macOS's C library bit for bit, verified by
// install() against NumPy on the machine. Under install(inexact=True), both
// ARM64 and x86-64 use atan2_inexact_f64, a clean-room minimax polynomial
// within 1 ULP of NumPy that raises the same reported floating-point flags
// (hooks.py, docs/atan2-design.md).
//
// Under install(inexact=True), both ARM64 and x86-64 also hook the float64
// loops of `cos`, `sin`, `exp`, `cbrt`, `tanh`, `log`, `log1p`, `tan`, `hypot`,
// and `power`, and the float32 loops of `cos`, `sin`, `exp`, `log`, `tanh`, and
// `arctan2`: clean-room kernels (within 1 ULP of exact) with no dependency on
// any C library (hooks.py, docs/lazy-inexact-design.md, docs/power-design.md,
// docs/float32-math-design.md, docs/float64-math-design.md).
//
// A replaced loop costs about 0.6 ns on every call it passes on to NumPy's,
// which only ufunc.reduceat notices: it calls the loop once per run. So the
// reduceat method hook asks hk_replaced_loop for NumPy's own loop of a ufunc
// whose loop is replaced here, and calls it directly (hook_method.c,
// try_reduceat_loop; issue 471).
#include "binding.h"

#ifndef HK_FTZ_ENABLED_DEFINED
#define HK_FTZ_ENABLED_DEFINED
static inline bool hk_ftz_enabled(void) {
#if defined(__x86_64__)
    return __builtin_expect((_mm_getcsr() & 0x8040u) != 0, 0);
#elif defined(__aarch64__)
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return __builtin_expect((fpcr & (1ULL << 24)) != 0, 0);
#else
    return false;
#endif
}
#endif

#if defined(__aarch64__) || defined(__x86_64__)
#include "remainder_f64.h"
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

// Operands of the clip loop, in the order NumPy passes them.
enum { CLIP_X, CLIP_LO, CLIP_HI, CLIP_OUT, CLIP_OPERANDS };

// Operands of a binary arithmetic loop such as add's: in1, in2, out.
enum { BINARY_IN1, BINARY_IN2, BINARY_OUT, BINARY_OPERANDS };

// Operands of a unary loop such as cos's: in, out.
enum { UNARY_IN, UNARY_OUT, UNARY_OPERANDS };

// The most operands any hooked loop has.
#define MAX_OPERANDS CLIP_OPERANDS

// One hooked loop.
typedef struct {
    // Module that defines the ufunc, or NULL for numpy._core.umath. Non-NULL
    // modules are looked up directly in sys.modules and never imported.
    const char *module;
    // Name of the ufunc in `module` (or numpy._core.umath when module is NULL).
    const char *ufunc;
    // Number of operands of its loop, inputs and output: the length of the
    // signature PyUFunc_ReplaceLoopBySignature matches.
    int operands;
    // NumPy type number of its inputs.
    int type_num;
    // NumPy type number of its output, the last operand: the inputs' type,
    // or NPY_BOOL for a comparison.
    int out_type_num;
    // The binding's loop.
    PyUFuncGenericFunction wrapper;
    // NumPy's own loop, kept while the hook is applied.
    PyUFuncGenericFunction original;
    // The ufunc, a reference held while the hook is applied and NULL
    // otherwise: what hk_replaced_loop matches a ufunc against.
    PyObject *object;
    // Which of the ufunc's loops this is: the index of its signature in
    // `types`, and of the loop in `functions` and of its data in `data`.
    int slot;
    // The data NumPy passes the loop, the ufunc's data[slot]: NULL for most
    // loops, and the C function a generic loop such as PyUFunc_dd_d calls.
    void *data;
} hk_loop;

// Indices of the loops in `loops`.
enum {
    LOOP_CLIP_F32, LOOP_CLIP_F64,
    LOOP_ADD_F64, LOOP_SUBTRACT_F64, LOOP_ADD_F32, LOOP_SUBTRACT_F32,
    LOOP_MULTIPLY_F64, LOOP_DIVIDE_F64,
    LOOP_LESS_F64, LOOP_LESS_EQUAL_F64, LOOP_GREATER_F64, LOOP_GREATER_EQUAL_F64, LOOP_EQUAL_F64,
    LOOP_NOT_EQUAL_F64,
    LOOP_REMAINDER_F64,
    LOOP_ARCTAN2_F64,
    LOOP_COS_F64, LOOP_SIN_F64, LOOP_EXP_F64, LOOP_CBRT_F64,
    LOOP_TANH_F64, LOOP_LOG_F64, LOOP_LOG1P_F64, LOOP_TAN_F64, LOOP_HYPOT_F64,
    LOOP_ARCTAN2_F32,
    LOOP_COS_F32, LOOP_SIN_F32, LOOP_EXP_F32, LOOP_LOG_F32, LOOP_TANH_F32,
    LOOP_POWER_F64,
    LOOP_SCIPY_ERF_F64, LOOP_SCIPY_ERFC_F64, LOOP_SCIPY_EXPIT_F64,
    LOOP_SCIPY_ERF_F32, LOOP_SCIPY_ERFC_F32, LOOP_SCIPY_EXPIT_F32,
    LOOP_COUNT
};

static hk_loop loops[LOOP_COUNT];

// The kernel is taken when x and the output are contiguous, both bounds are
// scalars with lo <= hi (which a NaN bound fails), and the output is either
// clear of the input or exactly the input. An in-place call goes through
// hk_clip_in_place: directly on x86-64 where the kernels are checked in place,
// and through a stack buffer on ARM64 (issue 7). Everything else is NumPy's:
// strided operands, array bounds (NumPy uses different arithmetic for them,
// issue 9), reversed or NaN bounds, and an output that overlaps the input
// only in part.
//
// The kernels leave the invalid-operation flag set on NaN data. NumPy turns
// status flags into warnings after a loop returns, and its own clip loop ends
// by clearing them, so the hook does the same.
#define HK_CLIP_LOOP(function, index, kernel, kernel_id, c_type)                              \
    static void function(char **args, npy_intp const *dimensions, npy_intp const *steps,      \
                         void *data) {                                                        \
        const npy_intp n = dimensions[0];                                                     \
        const npy_intp size = (npy_intp)sizeof(c_type);                                       \
        if (n > 0 && steps[CLIP_X] == size && steps[CLIP_OUT] == size &&                      \
            steps[CLIP_LO] == 0 && steps[CLIP_HI] == 0 && !hk_ftz_enabled()) {                \
            c_type lo, hi;                                                                    \
            memcpy(&lo, args[CLIP_LO], sizeof lo);                                            \
            memcpy(&hi, args[CLIP_HI], sizeof hi);                                            \
            const size_t bytes = (size_t)n * sizeof(c_type);                                  \
            const bool in_place = args[CLIP_X] == args[CLIP_OUT];                             \
            if (lo <= hi && (in_place || hk_disjoint(args[CLIP_X], bytes, args[CLIP_OUT], bytes))) { \
                if (in_place) hk_clip_in_place(kernel_id, args[CLIP_OUT], (size_t)n, lo, hi);  \
                else kernel((const c_type *)args[CLIP_X], (c_type *)args[CLIP_OUT], (size_t)n, \
                            lo, hi);                                                          \
                feclearexcept(FE_ALL_EXCEPT);                                                 \
                hk_take(kernel_id);                                                           \
                return;                                                                       \
            }                                                                                 \
        }                                                                                     \
        hk_pass(HK_OP_CLIP);                                                                  \
        loops[index].original(args, dimensions, steps, data);                                 \
    }

HK_CLIP_LOOP(loop_clip_f32, LOOP_CLIP_F32, clip_f32, HK_CLIP_F32, float)
HK_CLIP_LOOP(loop_clip_f64, LOOP_CLIP_F64, clip_f64, HK_CLIP_F64, double)

// ------------------------------- in-place add, subtract, multiply, divide

#if defined(__aarch64__) || defined(__x86_64__)

// After Accelerate has multiplied by a matrix on several threads, the
// matrix's cache lines sit in other cores' caches. NumPy's loop then takes
// up to 15 times as long to subtract in place from that matrix as from one
// in this core's cache: each line is fetched shared for the load and fetched
// again for the store (docs/gradient-step-findings.md). The loops below
// handle one 128-byte line of the output per step and prefetch the line
// INPLACE_AHEAD bytes ahead for a store (`prfm pstl1keep`), so that it
// arrives ready to be written. On a line in the cache already they run at
// about the speed of NumPy's loop. float32 meets the same cost after a
// float32 product that Accelerate threads, and so does any other operation
// that reads an element and writes it back: `w *= 0.9`, `w /= s`.
//
// The result is NumPy's bit for bit: the same two elements are added,
// subtracted, multiplied or divided, in the same order of operands, by the
// same instruction (`fadd`, `fsub`, `fmul`, `fdiv`), so NaN payloads, signed
// zeros and the floating-point flags NumPy turns into warnings are the
// same. A prefetch is a hint, and no prefetch names an address past the end
// of the output.
//
// On x86-64 OpenBLAS leaves the same cost after a product it threads: on the
// Intel Core i5-14600KF `w -= b` on a 784 x 256 float64 matrix took 200 to
// 210 us after `x @ w` against 45 to 55 us without it, and a loop that
// prefetches each 64-byte line for a store (`prefetchw`) 4,096 bytes ahead
// took 55 us after the product and as long as NumPy's without. The x86-64
// loops below are that loop, with NumPy's order of operands on x86-64, which
// is not the same throughout (see there).

#if defined(__aarch64__)

// Bytes in one cache line of the Apple M1: one step of the loop.
#define INPLACE_LINE 128
// Bytes in one NEON register.
#define INPLACE_REGISTER 16
// How far ahead of its loads the loop prefetches the output for a store, in
// bytes. Chosen from 0 to 8,192 bytes after a threaded matrix product had
// read the output; 4,096 and 8,192 were the fastest.
#define INPLACE_AHEAD 4096
// The fewest float64 elements the hook takes: 1 MB. Below it the cost the
// loop removes was not seen (Accelerate multiplied a 256 x 256 matrix, 65,536
// elements, on one thread), and with the arrays in the cache NumPy's loop is
// as fast or a little faster: 520 ns against 545 ns at 4,096 elements, and
// 0.98x to 0.99x of NumPy from 16,384 to 65,536 elements, measured from
// Python on the Apple M1 Pro. At 131,072 the two were level (0.99x to
// 1.01x), and above it this loop was 1.01x to 1.07x faster. The multiply and
// divide loops take the same: on arrays in the cache they were 0.99x to
// 1.01x of NumPy at 65,536 elements and 1.00x to 1.03x at 131,072.
#define INPLACE_MIN_N_F64 131072
// The fewest float32 elements the hook takes: 256 KB. Accelerate threads a
// float32 product by a matrix this small when the batch is large (2,048 rows
// by 256 x 256), and the loop was then 2.3x faster than NumPy's; with the
// arrays in the cache it was level with NumPy's here (1.01x to 1.03x) and at
// every size above, and 0.98x at 32,768, measured from Python on the Apple
// M1 Pro (docs/gradient-step-findings.md, "float32").
#define INPLACE_MIN_N_F32 65536

// Defines `name(a, b)`, which returns `a OP b` by the one instruction `insn`
// on registers of the width `width` names ("d" for float64, "s" for
// float32), with a first: the loops' elements after the last whole line go
// through these. Written in C, clang may put b first in an add or a multiply,
// which it takes to be the same operation, and it does so in the loop it
// makes of those elements; but the instruction returns its first operand's
// NaN, so a NaN with a payload in w met by a NaN in b would come out as b's,
// where NumPy's comes out as w's. The flags it raises are the same either
// way.
#define HK_ONE(name, c_type, insn, width)                                                     \
    static inline c_type name(c_type a, c_type b) {                                           \
        c_type r;                                                                             \
        __asm__(insn " %" width "0, %" width "1, %" width "2" : "=w"(r) : "w"(a), "w"(b));    \
        return r;                                                                             \
    }

HK_ONE(add_one_f64, double, "fadd", "d")
HK_ONE(subtract_one_f64, double, "fsub", "d")
HK_ONE(multiply_one_f64, double, "fmul", "d")
HK_ONE(divide_one_f64, double, "fdiv", "d")
HK_ONE(add_one_f32, float, "fadd", "s")
HK_ONE(subtract_one_f32, float, "fsub", "s")

// Defines `function(w, b, n)`, which sets w[i] = w[i] OP b[i] for i < n on
// elements of `c_type`. `vector` is the NEON operation on a register of
// lanes, `load` and `store` move a register, and `one` is the operation on
// one element, for those after the last whole line (HK_ONE). Each takes w's
// element first, as NumPy's loop does.
#define HK_INPLACE(function, c_type, load, store, vector, one)                                \
    static void function(c_type *w, const c_type *b, size_t n) {                             \
        const size_t line = INPLACE_LINE / sizeof(c_type);                                    \
        const size_t lanes = INPLACE_REGISTER / sizeof(c_type);                               \
        const size_t ahead = INPLACE_AHEAD / sizeof(c_type);                                  \
        const size_t prefetched = n > ahead ? n - ahead : 0;                                  \
        size_t i = 0;                                                                         \
        for (; i + line <= n; i += line) {                                                    \
            if (i < prefetched) __builtin_prefetch(w + i + ahead, 1, 3);                      \
            for (size_t j = 0; j < line; j += lanes)                                          \
                store(w + i + j, vector(load(w + i + j), load(b + i + j)));                   \
        }                                                                                     \
        for (; i < n; i++) w[i] = one(w[i], b[i]);                                            \
    }

HK_INPLACE(add_inplace_f64, double, vld1q_f64, vst1q_f64, vaddq_f64, add_one_f64)
HK_INPLACE(subtract_inplace_f64, double, vld1q_f64, vst1q_f64, vsubq_f64, subtract_one_f64)
HK_INPLACE(add_inplace_f32, float, vld1q_f32, vst1q_f32, vaddq_f32, add_one_f32)
HK_INPLACE(subtract_inplace_f32, float, vld1q_f32, vst1q_f32, vsubq_f32, subtract_one_f32)
HK_INPLACE(multiply_inplace_f64, double, vld1q_f64, vst1q_f64, vmulq_f64, multiply_one_f64)
HK_INPLACE(divide_inplace_f64, double, vld1q_f64, vst1q_f64, vdivq_f64, divide_one_f64)

// Defines `function(w, s, n)`, which sets w[i] = w[i] OP s for i < n: the
// same loop with a number for its second operand, `w *= 0.9`. `vector_type`
// is the NEON type of a register of `c_type` and `dup` fills one with s.
//
// This loop prefetches each line for a store into the second-level cache
// (`prfm pstl2keep`), not the first. With only the output to read, the
// first-level prefetch cost it 2% on arrays in the cache (0.97x to 0.98x of
// NumPy from 32,768 to 262,144 elements, multiplying or dividing), while the
// second-level one was level with NumPy there (1.00x to 1.05x) and as fast
// after a threaded product (45 to 53 us against 50 us, 784 x 256), measured
// from Python on the Apple M1 Pro.
#define HK_INPLACE_SCALAR(function, c_type, vector_type, load, store, dup, vector, one)       \
    static void function(c_type *w, c_type s, size_t n) {                                     \
        const size_t line = INPLACE_LINE / sizeof(c_type);                                    \
        const size_t lanes = INPLACE_REGISTER / sizeof(c_type);                               \
        const size_t ahead = INPLACE_AHEAD / sizeof(c_type);                                  \
        const size_t prefetched = n > ahead ? n - ahead : 0;                                  \
        const vector_type every = dup(s);                                                     \
        size_t i = 0;                                                                         \
        for (; i + line <= n; i += line) {                                                    \
            if (i < prefetched) __builtin_prefetch(w + i + ahead, 1, 2);                      \
            for (size_t j = 0; j < line; j += lanes)                                          \
                store(w + i + j, vector(load(w + i + j), every));                             \
        }                                                                                     \
        for (; i < n; i++) w[i] = one(w[i], s);                                               \
    }

HK_INPLACE_SCALAR(multiply_scalar_inplace_f64, double, float64x2_t, vld1q_f64, vst1q_f64, vdupq_n_f64,
                  vmulq_f64, multiply_one_f64)
HK_INPLACE_SCALAR(divide_scalar_inplace_f64, double, float64x2_t, vld1q_f64, vst1q_f64, vdupq_n_f64,
                  vdivq_f64, divide_one_f64)

#elif defined(__x86_64__)

// Bytes in one cache line: one step of the loop. It is also the block of
// NumPy's own AVX2 loop for these operations, two registers: 8 float64 or
// 16 float32 elements.
#define INPLACE_LINE 64
// Bytes in one AVX register.
#define INPLACE_REGISTER 32
// How far ahead of its loads the loop prefetches the output for a store, in
// bytes, as on ARM64: 1,024, 4,096 and 16,384 were as fast after a threaded
// product on the Intel Core i5-14600KF (54.5 to 55.3 us, 784 x 256 float64).
#define INPLACE_AHEAD 4096
// The fewest float64 and float32 elements the hook takes, as on ARM64. See
// docs/gradient-step-findings.md, "x86-64", for the figures at and below
// them on the Intel Core i5-14600KF.
#define INPLACE_MIN_N_F64 131072
#define INPLACE_MIN_N_F32 65536

// The loops use AVX2, of the x86-64-v3 level install() requires (binding.h,
// HK_TARGET_KERNEL_LEVEL), and `prefetchw`, which __builtin_prefetch makes
// of a prefetch for a store only with PRFCHW enabled. Every processor of the
// level has PRFCHW from Broadwell and Excavator on; Haswell runs the
// instruction as a no-op, which leaves the loop correct and as fast as
// NumPy's.
#define HK_INPLACE_TARGET __attribute__((target("avx2,prfchw")))

// Defines `name(a, b)`, which returns `a OP b` by the one AVX instruction
// `insn`, whose result is NaN with a's payload when both are NaN (the first
// source operand's). Written in C, the compiler may swap the operands of an
// add or a multiply, which it takes to be the same operation; NumPy's own
// loop, built by GCC, does exactly that in places, and the loops below must
// make the same choice NumPy made at each element, so the order is fixed
// here. In the AT&T syntax the compiler emits, `insn %2, %1, %0` is
// %0 = %1 OP %2, and "x" is an SSE or AVX register.
#define HK_OP(name, c_type, insn)                                                             \
    static inline HK_INPLACE_TARGET c_type name(c_type a, c_type b) {                         \
        c_type r;                                                                             \
        __asm__(insn " %2, %1, %0" : "=x"(r) : "x"(a), "x"(b));                               \
        return r;                                                                             \
    }

HK_OP(add_one_f64, double, "vaddsd")
HK_OP(subtract_one_f64, double, "vsubsd")
HK_OP(multiply_one_f64, double, "vmulsd")
HK_OP(divide_one_f64, double, "vdivsd")
HK_OP(add_one_f32, float, "vaddss")
HK_OP(subtract_one_f32, float, "vsubss")
HK_OP(add_vector_f64, __m256d, "vaddpd")
HK_OP(subtract_vector_f64, __m256d, "vsubpd")
HK_OP(multiply_vector_f64, __m256d, "vmulpd")
HK_OP(divide_vector_f64, __m256d, "vdivpd")
HK_OP(add_vector_f32, __m256, "vaddps")
HK_OP(subtract_vector_f32, __m256, "vsubps")

// NumPy's order of operands on x86-64, found by giving both operands NaNs of
// different payloads (NumPy 2.3.0 and 2.5.5, Linux wheels, Intel Core
// i5-14600KF). In place on an array of at least 65,536 elements, NumPy's
// AVX2 loop takes blocks of 64 bytes with w first, and the elements after
// the last whole block b first for an add or a multiply, which GCC swapped;
// for `w *= s` with a number it takes s first everywhere. A subtraction and
// a division cannot be swapped and take w first everywhere. These are the
// functions for the elements after the last whole line, and for `w *= s`.
static inline HK_INPLACE_TARGET double add_tail_f64(double w, double b) { return add_one_f64(b, w); }
static inline HK_INPLACE_TARGET float add_tail_f32(float w, float b) { return add_one_f32(b, w); }
static inline HK_INPLACE_TARGET double multiply_tail_f64(double w, double b) { return multiply_one_f64(b, w); }
static inline HK_INPLACE_TARGET __m256d multiply_scalar_vector_f64(__m256d w, __m256d s) {
    return multiply_vector_f64(s, w);
}

// Defines `function(w, b, n)`, which sets w[i] = w[i] OP b[i] for i < n on
// elements of `c_type`: one 64-byte line of w per step, prefetched for a
// store INPLACE_AHEAD bytes ahead. `vector` is the operation on a register
// of lanes, with w's first; `tail` the one on an element after the last
// whole line, in NumPy's order (above); `load` and `store` move a register.
#define HK_INPLACE(function, c_type, load, store, vector, tail)                               \
    static HK_INPLACE_TARGET void function(c_type *w, const c_type *b, size_t n) {            \
        const size_t line = INPLACE_LINE / sizeof(c_type);                                    \
        const size_t lanes = INPLACE_REGISTER / sizeof(c_type);                               \
        const size_t ahead = INPLACE_AHEAD / sizeof(c_type);                                  \
        const size_t prefetched = n > ahead ? n - ahead : 0;                                  \
        size_t i = 0;                                                                         \
        for (; i + line <= n; i += line) {                                                    \
            if (i < prefetched) __builtin_prefetch(w + i + ahead, 1, 3);                      \
            for (size_t j = 0; j < line; j += lanes)                                          \
                store(w + i + j, vector(load(w + i + j), load(b + i + j)));                   \
        }                                                                                     \
        for (; i < n; i++) w[i] = tail(w[i], b[i]);                                           \
    }

HK_INPLACE(add_inplace_f64, double, _mm256_loadu_pd, _mm256_storeu_pd, add_vector_f64, add_tail_f64)
HK_INPLACE(subtract_inplace_f64, double, _mm256_loadu_pd, _mm256_storeu_pd, subtract_vector_f64,
           subtract_one_f64)
HK_INPLACE(add_inplace_f32, float, _mm256_loadu_ps, _mm256_storeu_ps, add_vector_f32, add_tail_f32)
HK_INPLACE(subtract_inplace_f32, float, _mm256_loadu_ps, _mm256_storeu_ps, subtract_vector_f32,
           subtract_one_f32)
HK_INPLACE(multiply_inplace_f64, double, _mm256_loadu_pd, _mm256_storeu_pd, multiply_vector_f64,
           multiply_tail_f64)
HK_INPLACE(divide_inplace_f64, double, _mm256_loadu_pd, _mm256_storeu_pd, divide_vector_f64, divide_one_f64)

// Defines `function(w, s, n)`, which sets w[i] = w[i] OP s for i < n: the
// same loop with a number for its second operand, `w *= 0.9`. `vector` and
// `one` take w's element first and the number second, and put them in
// NumPy's order themselves.
#define HK_INPLACE_SCALAR(function, c_type, vector_type, load, store, dup, vector, one)       \
    static HK_INPLACE_TARGET void function(c_type *w, c_type s, size_t n) {                   \
        const size_t line = INPLACE_LINE / sizeof(c_type);                                    \
        const size_t lanes = INPLACE_REGISTER / sizeof(c_type);                               \
        const size_t ahead = INPLACE_AHEAD / sizeof(c_type);                                  \
        const size_t prefetched = n > ahead ? n - ahead : 0;                                  \
        const vector_type every = dup(s);                                                     \
        size_t i = 0;                                                                         \
        for (; i + line <= n; i += line) {                                                    \
            if (i < prefetched) __builtin_prefetch(w + i + ahead, 1, 3);                      \
            for (size_t j = 0; j < line; j += lanes)                                          \
                store(w + i + j, vector(load(w + i + j), every));                             \
        }                                                                                     \
        for (; i < n; i++) w[i] = one(w[i], s);                                               \
    }

HK_INPLACE_SCALAR(multiply_scalar_inplace_f64, double, __m256d, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd,
                  multiply_scalar_vector_f64, multiply_tail_f64)
HK_INPLACE_SCALAR(divide_scalar_inplace_f64, double, __m256d, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd,
                  divide_vector_f64, divide_one_f64)

#endif

// What an in-place loop can take of a call: nothing, a second operand that
// is an array, or one that is a single number.
typedef enum { INPLACE_NONE, INPLACE_ARRAY, INPLACE_SCALAR } inplace_form;

// Say whether a binary loop's call is one an in-place loop takes: at least
// `min_n` elements, the output is the first input, the first input and the
// output are contiguous, and the second input either is contiguous too and
// is the output or shares no byte with it, or, when `scalars` is true, steps
// by zero (a number, or a column broadcast along a row) and shares no byte
// with the output. NumPy copies an operand that partly overlaps the output
// before calling a loop, so the tests of overlap only guard against a caller
// that does not. A reduction steps its accumulator by zero and is never
// taken.
static inplace_form inplace_form_of(char **args, npy_intp const *dimensions, npy_intp const *steps,
                                    npy_intp size, npy_intp min_n, bool scalars) {
    const npy_intp n = dimensions[0];
    if (n < min_n || args[BINARY_OUT] != args[BINARY_IN1] || steps[BINARY_IN1] != size ||
        steps[BINARY_OUT] != size)
        return INPLACE_NONE;
    const size_t bytes = (size_t)n * (size_t)size;
    if (steps[BINARY_IN2] == size &&
        (args[BINARY_IN2] == args[BINARY_OUT] || hk_disjoint(args[BINARY_IN2], bytes, args[BINARY_OUT], bytes)))
        return INPLACE_ARRAY;
    if (scalars && steps[BINARY_IN2] == 0 && hk_disjoint(args[BINARY_IN2], (size_t)size, args[BINARY_OUT], bytes))
        return INPLACE_SCALAR;
    return INPLACE_NONE;
}

// The hook's loop for `function` on elements of `c_type`: taken for `min_n`
// elements or more when inplace_form_of finds an array for the second
// operand. Every other call goes to NumPy's loop, among them a number for the
// second operand (`w -= 0.5`). Calls left to NumPy are not counted: every
// call of the ufunc on the type reaches this hook.
#define HK_INPLACE_LOOP(wrapper, index, function, kernel_id, c_type, min_n)                   \
    static void wrapper(char **args, npy_intp const *dimensions, npy_intp const *steps,       \
                        void *data) {                                                        \
        if (inplace_form_of(args, dimensions, steps, (npy_intp)sizeof(c_type), (min_n), false) \
            == INPLACE_ARRAY) {                                                               \
            function((c_type *)args[BINARY_OUT], (const c_type *)args[BINARY_IN2],            \
                     (size_t)dimensions[0]);                                                  \
            hk_take(kernel_id);                                                               \
            return;                                                                           \
        }                                                                                     \
        loops[index].original(args, dimensions, steps, data);                                 \
    }

// The same with a number for the second operand taken too, by
// `scalar_function`: `w *= 0.9`. The number is read once, before the loop.
#define HK_INPLACE_SCALAR_LOOP(wrapper, index, function, scalar_function, kernel_id, c_type, min_n) \
    static void wrapper(char **args, npy_intp const *dimensions, npy_intp const *steps,       \
                        void *data) {                                                        \
        switch (inplace_form_of(args, dimensions, steps, (npy_intp)sizeof(c_type), (min_n), true)) { \
        case INPLACE_ARRAY:                                                                   \
            function((c_type *)args[BINARY_OUT], (const c_type *)args[BINARY_IN2],            \
                     (size_t)dimensions[0]);                                                  \
            hk_take(kernel_id);                                                               \
            return;                                                                           \
        case INPLACE_SCALAR: {                                                                \
            c_type s;                                                                         \
            memcpy(&s, args[BINARY_IN2], sizeof s);                                           \
            scalar_function((c_type *)args[BINARY_OUT], s, (size_t)dimensions[0]);            \
            hk_take(kernel_id);                                                               \
            return;                                                                           \
        }                                                                                     \
        case INPLACE_NONE:                                                                    \
            break;                                                                            \
        }                                                                                     \
        loops[index].original(args, dimensions, steps, data);                                 \
    }

HK_INPLACE_LOOP(loop_add_f64, LOOP_ADD_F64, add_inplace_f64, HK_ADD_INPLACE_F64, double, INPLACE_MIN_N_F64)
HK_INPLACE_LOOP(loop_subtract_f64, LOOP_SUBTRACT_F64, subtract_inplace_f64, HK_SUBTRACT_INPLACE_F64, double,
                INPLACE_MIN_N_F64)
HK_INPLACE_LOOP(loop_add_f32, LOOP_ADD_F32, add_inplace_f32, HK_ADD_INPLACE_F32, float, INPLACE_MIN_N_F32)
HK_INPLACE_LOOP(loop_subtract_f32, LOOP_SUBTRACT_F32, subtract_inplace_f32, HK_SUBTRACT_INPLACE_F32, float,
                INPLACE_MIN_N_F32)
HK_INPLACE_SCALAR_LOOP(loop_multiply_f64, LOOP_MULTIPLY_F64, multiply_inplace_f64, multiply_scalar_inplace_f64,
                       HK_MULTIPLY_INPLACE_F64, double, INPLACE_MIN_N_F64)
HK_INPLACE_SCALAR_LOOP(loop_divide_f64, LOOP_DIVIDE_F64, divide_inplace_f64, divide_scalar_inplace_f64,
                       HK_DIVIDE_INPLACE_F64, double, INPLACE_MIN_N_F64)

#endif

// ------------------------------------------------------ float64 comparisons

#if defined(__aarch64__)

// NumPy's loops for the float64 comparisons take about 0.34 ns per element on
// the Apple M1 Pro at every size, in the caches and beyond them, against an
// array or a number, where a plain loop of the same instructions follows the
// speed of memory (docs/elementwise-arm64-findings.md). The loops below
// compare 16 elements per step: eight registers of two float64 against
// eight, by one `fcmgt`, `fcmge` or `fcmeq` each, which sets each lane to all
// ones or all zeros. Three rounds of `uzp1` keep the low byte of every lane,
// which holds the whole answer, and pack the 16 into one register of bytes;
// an `and` with 1 turns 0xff into True. The answer is NumPy's bit for bit:
// the instructions find a NaN unordered and unequal, so `nan < x`,
// `nan == nan` and the rest are False and `nan != x` is True, and +0.0
// equals -0.0.
//
// The floating-point flags are NumPy's too. `fcmgt` and `fcmge` raise the
// invalid-operation flag on any NaN and `fcmeq` on a signalling one, and so
// do the instructions of NumPy's own loops; those loops then clear the
// invalid, divide-by-zero, overflow and underflow flags, whatever they found,
// and leave the inexact flag, so that no comparison warns or raises under
// np.errstate. The loops below end in the same way (COMPARE_CLEARED).

// Elements compared per step: eight NEON registers of two float64, whose
// answers fill one register of 16 bytes.
#define COMPARE_BLOCK 16
// The flags NumPy's comparison loops clear when they end
// (npy_clear_floatstatus_barrier in NumPy): all but inexact. Measured on the
// Apple M1 Pro with NumPy 2.5.5 by setting every flag before calling the
// loop: it left inexact and the input-denormal flag, which fenv.h does not
// name and which no comparison sets unless flush-to-zero is on.
#define COMPARE_CLEARED (FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW)

// Pack the answers of 16 comparisons, eight registers of two lanes of all
// ones or all zeros in element order, into 16 bytes of 0xff or 0, in the
// same order.
static inline uint8x16_t compare_pack(const uint64x2_t m[8]) {
    uint16x8_t half[2];
    for (int h = 0; h < 2; h++) {
        const uint32x4_t lo = vuzp1q_u32(vreinterpretq_u32_u64(m[4 * h]), vreinterpretq_u32_u64(m[4 * h + 1]));
        const uint32x4_t hi = vuzp1q_u32(vreinterpretq_u32_u64(m[4 * h + 2]), vreinterpretq_u32_u64(m[4 * h + 3]));
        half[h] = vuzp1q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi));
    }
    return vuzp1q_u8(vreinterpretq_u8_u16(half[0]), vreinterpretq_u8_u16(half[1]));
}

// Turn 16 bytes of 0xff or 0 into bools: 1 where the comparison held, or,
// when `invert` is true (`not_equal`, compared as `equal`), where it did not.
static inline uint8x16_t compare_bools(uint8x16_t packed, bool invert) {
    const uint8x16_t one = vdupq_n_u8(1);
    return invert ? vbicq_u8(one, packed) : vandq_u8(one, packed);
}

// The vector comparison of each ufunc on two registers of float64: lanes of
// all ones where it holds. `not_equal` uses vector_equal, inverted by
// compare_bools.
static inline uint64x2_t vector_less(float64x2_t a, float64x2_t b) { return vcltq_f64(a, b); }
static inline uint64x2_t vector_less_equal(float64x2_t a, float64x2_t b) { return vcleq_f64(a, b); }
static inline uint64x2_t vector_greater(float64x2_t a, float64x2_t b) { return vcgtq_f64(a, b); }
static inline uint64x2_t vector_greater_equal(float64x2_t a, float64x2_t b) { return vcgeq_f64(a, b); }
static inline uint64x2_t vector_equal(float64x2_t a, float64x2_t b) { return vceqq_f64(a, b); }

// The same comparisons on one element each, for arrays shorter than a step.
// C's comparisons are IEEE's: false when either side is a NaN, except `!=`.
static inline npy_bool one_less(double a, double b) { return a < b; }
static inline npy_bool one_less_equal(double a, double b) { return a <= b; }
static inline npy_bool one_greater(double a, double b) { return a > b; }
static inline npy_bool one_greater_equal(double a, double b) { return a >= b; }
static inline npy_bool one_equal(double a, double b) { return a == b; }
static inline npy_bool one_not_equal(double a, double b) { return a != b; }

// The forms of a comparison's operands that the loops take: two arrays, an
// array and a number, or a number and an array. A number steps by zero; so
// does an array broadcast along the loop, which holds one value for all of it.
typedef enum { COMPARE_NONE, COMPARE_ARRAYS, COMPARE_ARRAY_NUMBER, COMPARE_NUMBER_ARRAY } compare_form;

// Say which form a comparison's call has, or COMPARE_NONE for one left to
// NumPy: no elements, an output that does not step by one bool, an input
// that steps by anything but one float64 or zero, two inputs that both step
// by zero, or an output that shares a byte with an input. NumPy copies an
// operand that overlaps the output before it calls a loop, so the test of
// overlap only guards against a caller that does not; the loops need it,
// since their last step over a long array goes again over elements the step
// before it wrote (HK_COMPARE).
static compare_form compare_form_of(char **args, npy_intp const *dimensions, npy_intp const *steps) {
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(double);
    if (n < 1 || steps[BINARY_OUT] != (npy_intp)sizeof(npy_bool)) return COMPARE_NONE;
    const npy_intp s1 = steps[BINARY_IN1], s2 = steps[BINARY_IN2];
    compare_form form;
    if (s1 == size && s2 == size) form = COMPARE_ARRAYS;
    else if (s1 == size && s2 == 0) form = COMPARE_ARRAY_NUMBER;
    else if (s1 == 0 && s2 == size) form = COMPARE_NUMBER_ARRAY;
    else return COMPARE_NONE;
    const size_t out_bytes = (size_t)n * sizeof(npy_bool);
    const size_t in1_bytes = s1 == 0 ? sizeof(double) : (size_t)n * sizeof(double);
    const size_t in2_bytes = s2 == 0 ? sizeof(double) : (size_t)n * sizeof(double);
    if (!hk_disjoint(args[BINARY_IN1], in1_bytes, args[BINARY_OUT], out_bytes) ||
        !hk_disjoint(args[BINARY_IN2], in2_bytes, args[BINARY_OUT], out_bytes))
        return COMPARE_NONE;
    return form;
}

// Defines `function(a, b, out, n)`, which sets out[i] = a[i] OP b[i] for
// i < n, for one form of the operands: `load_a(i)` and `load_b(i)` give the
// register of elements i and i + 1, and `one_a(i)` and `one_b(i)` element i,
// of an array or of the number every element compares with, which is read
// once, before the loop, into `every_a` or `every_b`. `vector` and `one` are
// the comparison (vector_less and one_less, say), and `invert` is true for
// `not_equal`. An array of COMPARE_BLOCK elements or more ends in one step
// over its last COMPARE_BLOCK elements, which overlaps the step before it
// and writes again what that step wrote, with the same answers.
#define HK_COMPARE(function, vector, one, invert, load_a, load_b, one_a, one_b)                \
    static void function(const double *a, const double *b, npy_bool *out, size_t n) {          \
        const float64x2_t every_a = vld1q_dup_f64(a), every_b = vld1q_dup_f64(b);              \
        (void)every_a;                                                                        \
        (void)every_b;                                                                        \
        if (n < COMPARE_BLOCK) {                                                              \
            for (size_t i = 0; i < n; i++) out[i] = one(one_a(i), one_b(i));                  \
            return;                                                                           \
        }                                                                                     \
        for (size_t i = 0;; i += COMPARE_BLOCK) {                                             \
            if (i + COMPARE_BLOCK > n) i = n - COMPARE_BLOCK;                                 \
            uint64x2_t m[8];                                                                  \
            for (int r = 0; r < 8; r++) m[r] = vector(load_a(i + 2 * r), load_b(i + 2 * r));  \
            vst1q_u8((uint8_t *)out + i, compare_bools(compare_pack(m), (invert)));           \
            if (i + COMPARE_BLOCK == n) return;                                               \
        }                                                                                     \
    }

// How each form reads its operands: an array's elements, or the one number
// every element compares with.
#define LOAD_ARRAY_A(i) vld1q_f64(a + (i))
#define LOAD_ARRAY_B(i) vld1q_f64(b + (i))
#define LOAD_NUMBER_A(i) every_a
#define LOAD_NUMBER_B(i) every_b
#define ONE_ARRAY_A(i) a[i]
#define ONE_ARRAY_B(i) b[i]
#define ONE_NUMBER_A(i) a[0]
#define ONE_NUMBER_B(i) b[0]

// Defines the three loops of one comparison, `name##_arrays`,
// `name##_array_number` and `name##_number_array`, and `name##_loop`, the
// hook's loop for entry `index` of `loops`, which counts the calls it takes
// under `kernel_id`. A call compare_form_of declines goes to NumPy's loop and
// is counted as passed on.
#define HK_COMPARE_LOOP(name, vector, one, invert, index, kernel_id)                          \
    HK_COMPARE(name##_arrays, vector, one, invert, LOAD_ARRAY_A, LOAD_ARRAY_B, ONE_ARRAY_A,   \
               ONE_ARRAY_B)                                                                   \
    HK_COMPARE(name##_array_number, vector, one, invert, LOAD_ARRAY_A, LOAD_NUMBER_B,         \
               ONE_ARRAY_A, ONE_NUMBER_B)                                                     \
    HK_COMPARE(name##_number_array, vector, one, invert, LOAD_NUMBER_A, LOAD_ARRAY_B,         \
               ONE_NUMBER_A, ONE_ARRAY_B)                                                     \
    static void name##_loop(char **args, npy_intp const *dimensions, npy_intp const *steps,   \
                            void *data) {                                                    \
        const double *a = (const double *)args[BINARY_IN1];                                   \
        const double *b = (const double *)args[BINARY_IN2];                                   \
        npy_bool *out = (npy_bool *)args[BINARY_OUT];                                         \
        const size_t n = (size_t)dimensions[0];                                               \
        switch (compare_form_of(args, dimensions, steps)) {                                   \
        case COMPARE_ARRAYS: name##_arrays(a, b, out, n); break;                              \
        case COMPARE_ARRAY_NUMBER: name##_array_number(a, b, out, n); break;                  \
        case COMPARE_NUMBER_ARRAY: name##_number_array(a, b, out, n); break;                  \
        case COMPARE_NONE:                                                                    \
            hk_pass(HK_OP_COMPARE);                                                           \
            loops[index].original(args, dimensions, steps, data);                             \
            return;                                                                           \
        }                                                                                     \
        feclearexcept(COMPARE_CLEARED);                                                       \
        hk_take(kernel_id);                                                                   \
    }

HK_COMPARE_LOOP(less, vector_less, one_less, false, LOOP_LESS_F64, HK_LESS_F64)
HK_COMPARE_LOOP(less_equal, vector_less_equal, one_less_equal, false, LOOP_LESS_EQUAL_F64, HK_LESS_EQUAL_F64)
HK_COMPARE_LOOP(greater, vector_greater, one_greater, false, LOOP_GREATER_F64, HK_GREATER_F64)
HK_COMPARE_LOOP(greater_equal, vector_greater_equal, one_greater_equal, false, LOOP_GREATER_EQUAL_F64,
                HK_GREATER_EQUAL_F64)
HK_COMPARE_LOOP(equal, vector_equal, one_equal, false, LOOP_EQUAL_F64, HK_EQUAL_F64)
HK_COMPARE_LOOP(not_equal, vector_equal, one_not_equal, true, LOOP_NOT_EQUAL_F64, HK_NOT_EQUAL_F64)

#endif

// ---------------------------------------------------------------- remainder

#if defined(__aarch64__) || defined(__x86_64__)

// The bits of a double other than its sign, and those of infinity.
#define REMAINDER_MAGNITUDE 0x7fffffffffffffffULL
#define REMAINDER_INFINITY 0x7ff0000000000000ULL

// The hook's loop for float64 remainder: taken when the dividend and the
// output step by one element, the divisor steps by zero (a number, or a
// column broadcast along each row) and is finite and not zero, the output is
// the dividend or shares no byte with it, and the divisor shares no byte
// with the output. Everything else is NumPy's: an array of divisors, a
// strided operand, a divisor that is zero, infinite or NaN (NumPy's code
// for those is the C library's fmod, with its flags), and operands that
// overlap. Calls left to NumPy are not counted: every float64 remainder
// reaches the hook. HK_LEAVE notes for a profile where they were left.
static void loop_remainder_f64(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data) {
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(double);
    if (n > 0 && steps[BINARY_IN1] == size && steps[BINARY_OUT] == size && steps[BINARY_IN2] == 0 &&
        !hk_ftz_enabled()) {
        const size_t bytes = (size_t)n * sizeof(double);
        double c;
        uint64_t c_bits;
        memcpy(&c, args[BINARY_IN2], sizeof c);
        memcpy(&c_bits, args[BINARY_IN2], sizeof c_bits);
        // Finite and not zero, tested on the bits: a magnitude from the
        // smallest subnormal up to the largest double. A floating-point
        // comparison would raise the invalid flag for a signalling NaN.
        const uint64_t magnitude = c_bits & REMAINDER_MAGNITUDE;
        if (magnitude - 1 < REMAINDER_INFINITY - 1 &&
            (args[BINARY_IN1] == args[BINARY_OUT] || hk_disjoint(args[BINARY_IN1], bytes, args[BINARY_OUT], bytes)) &&
            hk_disjoint(args[BINARY_IN2], sizeof c, args[BINARY_OUT], bytes)) {
            hk_remainder_f64((const double *)args[BINARY_IN1], (double *)args[BINARY_OUT], (size_t)n, c);
            hk_take(HK_REMAINDER_F64);
            return;
        }
        HK_LEAVE();
        loops[LOOP_REMAINDER_F64].original(args, dimensions, steps, data);
        return;
    }
    HK_LEAVE();
    loops[LOOP_REMAINDER_F64].original(args, dimensions, steps, data);
}

#define LOOP_REMAINDER_F64_WRAPPER loop_remainder_f64
#else
// Not installed on other architectures: see docs/remainder-design.md.
#define LOOP_REMAINDER_F64_WRAPPER NULL
#endif

// ------------------------------------------------------------------ arctan2

#if defined(__aarch64__) || defined(__x86_64__)

// Operands of the arctan2 loop, in the order NumPy passes them: y, x, out.
enum { ARCTAN2_Y, ARCTAN2_X, ARCTAN2_OUT };

// Elements of each strided operand gathered for one call of the kernel: three
// blocks of this many doubles, 6 KB, on the stack. The kernel costs about
// 6.5 ns an element and the gather well under one, so the block only has to be
// long enough to keep the kernel's two-element loop busy.
#define ARCTAN2_BLOCK 256

// The lowest address a strided operand of `n` elements reaches: its first
// element, or its last when it steps backwards.
static inline const char *arctan2_lowest(const char *p, npy_intp n, npy_intp step) {
    return step < 0 ? p + (n - 1) * step : p;
}

// The bytes a strided operand of `n` elements spans, from its lowest element to
// the end of its highest.
static inline size_t arctan2_span(npy_intp n, npy_intp step) {
    const npy_intp stride = step < 0 ? -step : step;
    return (size_t)((n - 1) * stride) + sizeof(double);
}

// True when input `in` is safe beside the output for the kernel run block by
// block: it is the output itself, the same address and the same step, so each
// element is read before its own result is stored over it; or the bytes it
// spans and the bytes the output spans do not meet. Any other overlap, such as
// the one np.arctan2.accumulate makes (y one element behind the output), is
// NumPy's.
static bool arctan2_input_clear(const char *in, npy_intp in_step, const char *out, npy_intp out_step, npy_intp n) {
    if (in == out && in_step == out_step) return true;
    return hk_disjoint(arctan2_lowest(in, n, in_step), arctan2_span(n, in_step),
                       arctan2_lowest(out, n, out_step), arctan2_span(n, out_step));
}

// The `m` elements of an operand as a contiguous run: the operand itself when
// it steps by one element, otherwise a copy in `block`. A step of zero (a number
// broadcast along the loop) fills the block with that number. memcpy reads
// an element whatever its alignment; for a double it is one load.
static const double *arctan2_gather(const char *p, npy_intp step, npy_intp m, double *block) {
    if (step == (npy_intp)sizeof(double)) return (const double *)p;
    for (npy_intp i = 0; i < m; i++) memcpy(&block[i], p + i * step, sizeof(double));
    return block;
}

// Signature of the float64 arctan2 kernels (exact and inexact).
typedef void (*arctan2_kernel_fn)(const double *, const double *, double *, size_t);

// Run a binary float64 kernel over strided or broadcast operands on `[start, end)`.
static void arctan2_blocks_range(char **args, npy_intp start, npy_intp end, npy_intp const *steps,
                                 arctan2_kernel_fn kernel) {
    double y_block[ARCTAN2_BLOCK], x_block[ARCTAN2_BLOCK], out_block[ARCTAN2_BLOCK];
    const char *y = args[ARCTAN2_Y] + start * steps[ARCTAN2_Y];
    const char *x = args[ARCTAN2_X] + start * steps[ARCTAN2_X];
    char *out = args[ARCTAN2_OUT] + start * steps[ARCTAN2_OUT];
    const bool out_contiguous = steps[ARCTAN2_OUT] == (npy_intp)sizeof(double);
    const npy_intp n = end - start;
    for (npy_intp done = 0; done < n;) {
        const npy_intp m = n - done < ARCTAN2_BLOCK ? n - done : ARCTAN2_BLOCK;
        const double *yp = arctan2_gather(y, steps[ARCTAN2_Y], m, y_block);
        const double *xp = arctan2_gather(x, steps[ARCTAN2_X], m, x_block);
        double *op = out_contiguous ? (double *)out : out_block;
        kernel(yp, xp, op, (size_t)m);
        if (!out_contiguous)
            for (npy_intp i = 0; i < m; i++) memcpy(out + i * steps[ARCTAN2_OUT], &out_block[i], sizeof(double));
        y += m * steps[ARCTAN2_Y];
        x += m * steps[ARCTAN2_X];
        out += m * steps[ARCTAN2_OUT];
        done += m;
    }
}

// Parallel job descriptor for binary float64 math ufunc loops.
typedef struct {
    char **args;
    npy_intp const *steps;
    size_t n;
    bool contiguous;
    arctan2_kernel_fn kernel;
} binary_f64_par_ctx;

static void binary_f64_par_job(int tid, int n_threads, void *opaque) {
    const binary_f64_par_ctx *c = (const binary_f64_par_ctx *)opaque;
    size_t start, end;
    hk_split_range(c->n, 16u, tid, n_threads, &start, &end);
    if (start >= end) return;
    if (c->contiguous) {
        c->kernel((const double *)c->args[ARCTAN2_Y] + start,
                  (const double *)c->args[ARCTAN2_X] + start,
                  (double *)c->args[ARCTAN2_OUT] + start,
                  end - start);
    } else {
        arctan2_blocks_range(c->args, (npy_intp)start, (npy_intp)end, c->steps, c->kernel);
    }
}

static void run_binary_f64_math(char **args, npy_intp n, npy_intp const *steps, arctan2_kernel_fn kernel) {
    const npy_intp size = (npy_intp)sizeof(double);
    const bool contiguous = steps[ARCTAN2_Y] == size && steps[ARCTAN2_X] == size && steps[ARCTAN2_OUT] == size;
    const int nt = hk_choose_threads((size_t)n, ((size_t)n + 15u) / 16u,
                                     HK_PAR_MIN_MATH_F64, HK_PAR_CHUNK_MATH_F64);
    if (nt <= 1) {
        if (contiguous)
            kernel((const double *)args[ARCTAN2_Y], (const double *)args[ARCTAN2_X],
                   (double *)args[ARCTAN2_OUT], (size_t)n);
        else
            arctan2_blocks_range(args, 0, n, steps, kernel);
        return;
    }
    const unsigned int pre_hw = hk_hw_flags_read();
    unsigned int all_hw = 0;
    binary_f64_par_ctx ctx = {args, steps, (size_t)n, contiguous, kernel};
    hk_pool_dispatch_auto(nt, binary_f64_par_job, &ctx, &all_hw);
    hk_hw_flags_raise(pre_hw | all_hw);
}

// The hook's loop for float64 arctan2. It takes a call whose output does not
// step by zero and where y and x are each the output itself or share no byte
// with it. When all three step by one element the kernel runs over them
// directly; it loads both inputs of an element before it stores its result,
// so an output that is exactly an input is safe. Otherwise, a column of a
// matrix, a reversed view, a number broadcast along the loop, the operands go
// through arctan2_blocks. An output that steps by zero is the accumulator of
// np.arctan2.reduce, where each result is the next element's y, and is NumPy's.
// Calls left to NumPy are not counted: every float64 arctan2 reaches the hook.
// HK_LEAVE notes for a profile where they were left.
//
// Under install(inexact=True) both ARM64 and x86-64 run atan2_inexact_f64.
// Under default install(), ARM64 runs exact atan2_f64 and x86-64 leaves the
// call to NumPy.
//
// Both kernels raise the floating-point flags the C library raises for the
// same elements, no more and no fewer (docs/atan2-design.md), so NumPy's
// warnings and np.errstate behave as with its own loop, and the flags are
// left as the kernel set them.
static void loop_arctan2_f64(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data) {
#if !defined(__aarch64__)
    if (!hk_inexact) {
        HK_LEAVE();
        loops[LOOP_ARCTAN2_F64].original(args, dimensions, steps, data);
        return;
    }
#endif
    const npy_intp n = dimensions[0];
    const npy_intp out_step = steps[ARCTAN2_OUT];
    char *out = args[ARCTAN2_OUT];
    if (n > 0 && out_step != 0 &&
        arctan2_input_clear(args[ARCTAN2_Y], steps[ARCTAN2_Y], out, out_step, n) &&
        arctan2_input_clear(args[ARCTAN2_X], steps[ARCTAN2_X], out, out_step, n)) {
#if defined(__aarch64__)
        const arctan2_kernel_fn kernel = hk_inexact ? hk_fn_atan2_inexact_f64 : hk_fn_atan2_f64;
        const hk_kernel id = hk_inexact ? HK_ATAN2_INEXACT_F64 : HK_ATAN2_F64;
#else
        const arctan2_kernel_fn kernel = hk_fn_atan2_inexact_f64;
        const hk_kernel id = HK_ATAN2_INEXACT_F64;
#endif
        run_binary_f64_math(args, n, steps, kernel);
        hk_take(id);
        return;
    }
    HK_LEAVE();
    loops[LOOP_ARCTAN2_F64].original(args, dimensions, steps, data);
}

#define LOOP_ARCTAN2_F64_WRAPPER loop_arctan2_f64

// -------------------------------------------------- unary inexact float64
//
// Under install(inexact=True), both ARM64 and x86-64 hook the float64 loops
// of `cos`, `sin`, `exp`, and `cbrt`. Each kernel is a clean-room leaf
// function (within 1 ULP of exact) that allows in-place aliasing (`out == x`),
// handles arbitrary alignment, and raises the IEEE-754 floating-point flags
// for special values (`±inf`, `sNaN`, overflow/underflow). Strided or
// broadcast operands are processed in blocks of ARCTAN2_BLOCK elements on the
// stack using the same clear-overlap check and gather/scatter helpers as
// `arctan2`.

// Signature of the unary float64 inexact kernels.
typedef void (*unary_f64_kernel_fn)(const double *, double *, size_t);

// Run a unary float64 kernel over strided or broadcast operands on `[start, end)`.
static void unary_f64_blocks_range(char **args, npy_intp start, npy_intp end, npy_intp const *steps,
                                   unary_f64_kernel_fn kernel) {
    double x_block[ARCTAN2_BLOCK], out_block[ARCTAN2_BLOCK];
    const char *x = args[UNARY_IN] + start * steps[UNARY_IN];
    char *out = args[UNARY_OUT] + start * steps[UNARY_OUT];
    const bool out_contiguous = steps[UNARY_OUT] == (npy_intp)sizeof(double);
    const npy_intp n = end - start;
    for (npy_intp done = 0; done < n;) {
        const npy_intp m = n - done < ARCTAN2_BLOCK ? n - done : ARCTAN2_BLOCK;
        const double *xp = arctan2_gather(x, steps[UNARY_IN], m, x_block);
        double *op = out_contiguous ? (double *)out : out_block;
        kernel(xp, op, (size_t)m);
        if (!out_contiguous)
            for (npy_intp i = 0; i < m; i++) memcpy(out + i * steps[UNARY_OUT], &out_block[i], sizeof(double));
        x += m * steps[UNARY_IN];
        out += m * steps[UNARY_OUT];
        done += m;
    }
}

typedef struct {
    char **args;
    npy_intp const *steps;
    size_t n;
    bool contiguous;
    unary_f64_kernel_fn kernel;
} unary_f64_par_ctx;

static void unary_f64_par_job(int tid, int n_threads, void *opaque) {
    const unary_f64_par_ctx *c = (const unary_f64_par_ctx *)opaque;
    size_t start, end;
    hk_split_range(c->n, 16u, tid, n_threads, &start, &end);
    if (start >= end) return;
    if (c->contiguous) {
        c->kernel((const double *)c->args[UNARY_IN] + start,
                  (double *)c->args[UNARY_OUT] + start,
                  end - start);
    } else {
        unary_f64_blocks_range(c->args, (npy_intp)start, (npy_intp)end, c->steps, c->kernel);
    }
}

// Shared dispatcher for unary inexact float64 ufunc loops.
static void dispatch_unary_inexact_f64(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data,
                                       int loop_index, unary_f64_kernel_fn kernel, hk_kernel id) {
    if (!hk_inexact) {
        HK_LEAVE();
        loops[loop_index].original(args, dimensions, steps, data);
        return;
    }
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(double);
    const npy_intp out_step = steps[UNARY_OUT];
    char *out = args[UNARY_OUT];
    if (n > 0 && out_step != 0 && arctan2_input_clear(args[UNARY_IN], steps[UNARY_IN], out, out_step, n)) {
        const bool contiguous = steps[UNARY_IN] == size && out_step == size;
        const int nt = hk_choose_threads((size_t)n, ((size_t)n + 15u) / 16u,
                                         HK_PAR_MIN_MATH_F64, HK_PAR_CHUNK_MATH_F64);
        if (nt <= 1) {
            if (contiguous)
                kernel((const double *)args[UNARY_IN], (double *)out, (size_t)n);
            else
                unary_f64_blocks_range(args, 0, n, steps, kernel);
        } else {
            const unsigned int pre_hw = hk_hw_flags_read();
            unsigned int all_hw = 0;
            unary_f64_par_ctx ctx = {args, steps, (size_t)n, contiguous, kernel};
            hk_pool_dispatch_auto(nt, unary_f64_par_job, &ctx, &all_hw);
            hk_hw_flags_raise(pre_hw | all_hw);
        }
        hk_take(id);
        return;
    }
    HK_LEAVE();
    loops[loop_index].original(args, dimensions, steps, data);
}

#define HK_UNARY_INEXACT_LOOP(wrapper, loop_index, kernel, kernel_id)                        \
    static void wrapper(char **args, npy_intp const *dimensions, npy_intp const *steps,      \
                        void *data) {                                                        \
        dispatch_unary_inexact_f64(args, dimensions, steps, data, (loop_index), (kernel),    \
                                   (kernel_id));                                             \
    }

HK_UNARY_INEXACT_LOOP(loop_cos_f64, LOOP_COS_F64, hk_fn_cos_inexact_f64, HK_COS_INEXACT_F64)
HK_UNARY_INEXACT_LOOP(loop_sin_f64, LOOP_SIN_F64, hk_fn_sin_inexact_f64, HK_SIN_INEXACT_F64)
HK_UNARY_INEXACT_LOOP(loop_exp_f64, LOOP_EXP_F64, hk_fn_exp_inexact_f64, HK_EXP_INEXACT_F64)
HK_UNARY_INEXACT_LOOP(loop_cbrt_f64, LOOP_CBRT_F64, hk_fn_cbrt_inexact_f64, HK_CBRT_INEXACT_F64)
HK_UNARY_INEXACT_LOOP(loop_tanh_f64, LOOP_TANH_F64, hk_fn_tanh_inexact_f64, HK_TANH_INEXACT_F64)
HK_UNARY_INEXACT_LOOP(loop_log_f64, LOOP_LOG_F64, hk_fn_log_inexact_f64, HK_LOG_INEXACT_F64)
HK_UNARY_INEXACT_LOOP(loop_log1p_f64, LOOP_LOG1P_F64, hk_fn_log1p_inexact_f64, HK_LOG1P_INEXACT_F64)
HK_UNARY_INEXACT_LOOP(loop_tan_f64, LOOP_TAN_F64, hk_fn_tan_inexact_f64, HK_TAN_INEXACT_F64)

static void loop_hypot_f64(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data) {
    if (!hk_inexact) {
        HK_LEAVE();
        loops[LOOP_HYPOT_F64].original(args, dimensions, steps, data);
        return;
    }
    const npy_intp n = dimensions[0];
    const npy_intp out_step = steps[BINARY_OUT];
    char *out = args[BINARY_OUT];
    if (n > 0 && out_step != 0 &&
        arctan2_input_clear(args[BINARY_IN1], steps[BINARY_IN1], out, out_step, n) &&
        arctan2_input_clear(args[BINARY_IN2], steps[BINARY_IN2], out, out_step, n)) {
        run_binary_f64_math(args, n, steps, hk_fn_hypot_inexact_f64);
        hk_take(HK_HYPOT_INEXACT_F64);
        return;
    }
    HK_LEAVE();
    loops[LOOP_HYPOT_F64].original(args, dimensions, steps, data);
}

#define LOOP_COS_F64_WRAPPER loop_cos_f64
#define LOOP_SIN_F64_WRAPPER loop_sin_f64
#define LOOP_EXP_F64_WRAPPER loop_exp_f64
#define LOOP_CBRT_F64_WRAPPER loop_cbrt_f64
#define LOOP_TANH_F64_WRAPPER loop_tanh_f64
#define LOOP_LOG_F64_WRAPPER loop_log_f64
#define LOOP_LOG1P_F64_WRAPPER loop_log1p_f64
#define LOOP_TAN_F64_WRAPPER loop_tan_f64
#define LOOP_HYPOT_F64_WRAPPER loop_hypot_f64

// -------------------------------------------------- inexact float32 math
//
// Under install(inexact=True), both ARM64 and x86-64 hook the float32 loops
// of `cos`, `sin`, `exp`, `log`, `tanh`, and `arctan2`. Each kernel is a
// clean-room leaf function within 1 ULP of exact, handles arbitrary alignment,
// preserves IEEE-754 special values and floating-point flags, and supports
// in-place aliasing (`out == x`, and `out == y` for `arctan2`). Strided or
// broadcast operands are processed in blocks of ARCTAN2_BLOCK elements on the
// stack using the float32 clear-overlap and gather/scatter helpers below.

static inline const char *f32_lowest(const char *p, npy_intp n, npy_intp step) {
    return step < 0 ? p + (n - 1) * step : p;
}

static inline size_t f32_span(npy_intp n, npy_intp step) {
    const npy_intp stride = step < 0 ? -step : step;
    return (size_t)((n - 1) * stride) + sizeof(float);
}

static bool f32_input_clear(const char *in, npy_intp in_step, const char *out, npy_intp out_step, npy_intp n) {
    if (in == out && in_step == out_step) return true;
    return hk_disjoint(f32_lowest(in, n, in_step), f32_span(n, in_step),
                       f32_lowest(out, n, out_step), f32_span(n, out_step));
}

static const float *f32_gather(const char *p, npy_intp step, npy_intp m, float *block) {
    if (step == (npy_intp)sizeof(float)) return (const float *)p;
    for (npy_intp i = 0; i < m; i++) memcpy(&block[i], p + i * step, sizeof(float));
    return block;
}

typedef void (*unary_f32_kernel_fn)(const float *, float *, size_t);
typedef void (*arctan2_f32_kernel_fn)(const float *, const float *, float *, size_t);

static void unary_f32_blocks_range(char **args, npy_intp start, npy_intp end, npy_intp const *steps,
                                   unary_f32_kernel_fn kernel) {
    float x_block[ARCTAN2_BLOCK], out_block[ARCTAN2_BLOCK];
    const char *x = args[UNARY_IN] + start * steps[UNARY_IN];
    char *out = args[UNARY_OUT] + start * steps[UNARY_OUT];
    const bool out_contiguous = steps[UNARY_OUT] == (npy_intp)sizeof(float);
    const npy_intp n = end - start;
    for (npy_intp done = 0; done < n;) {
        const npy_intp m = n - done < ARCTAN2_BLOCK ? n - done : ARCTAN2_BLOCK;
        const float *xp = f32_gather(x, steps[UNARY_IN], m, x_block);
        float *op = out_contiguous ? (float *)out : out_block;
        kernel(xp, op, (size_t)m);
        if (!out_contiguous)
            for (npy_intp i = 0; i < m; i++) memcpy(out + i * steps[UNARY_OUT], &out_block[i], sizeof(float));
        x += m * steps[UNARY_IN];
        out += m * steps[UNARY_OUT];
        done += m;
    }
}

typedef struct {
    char **args;
    npy_intp const *steps;
    size_t n;
    bool contiguous;
    unary_f32_kernel_fn kernel;
} unary_f32_par_ctx;

static void unary_f32_par_job(int tid, int n_threads, void *opaque) {
    const unary_f32_par_ctx *c = (const unary_f32_par_ctx *)opaque;
    size_t start, end;
    hk_split_range(c->n, 32u, tid, n_threads, &start, &end);
    if (start >= end) return;
    if (c->contiguous) {
        c->kernel((const float *)c->args[UNARY_IN] + start,
                  (float *)c->args[UNARY_OUT] + start,
                  end - start);
    } else {
        unary_f32_blocks_range(c->args, (npy_intp)start, (npy_intp)end, c->steps, c->kernel);
    }
}

static void dispatch_unary_inexact_f32(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data,
                                       int loop_index, unary_f32_kernel_fn kernel, hk_kernel id) {
    if (!hk_inexact) {
        HK_LEAVE();
        loops[loop_index].original(args, dimensions, steps, data);
        return;
    }
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(float);
    const npy_intp out_step = steps[UNARY_OUT];
    char *out = args[UNARY_OUT];
    if (n > 0 && out_step != 0 && f32_input_clear(args[UNARY_IN], steps[UNARY_IN], out, out_step, n)) {
        const bool contiguous = steps[UNARY_IN] == size && out_step == size;
        const int nt = hk_choose_threads((size_t)n, ((size_t)n + 31u) / 32u,
                                         HK_PAR_MIN_MATH_F32, HK_PAR_CHUNK_MATH_F32);
        if (nt <= 1) {
            if (contiguous)
                kernel((const float *)args[UNARY_IN], (float *)out, (size_t)n);
            else
                unary_f32_blocks_range(args, 0, n, steps, kernel);
        } else {
            const unsigned int pre_hw = hk_hw_flags_read();
            unsigned int all_hw = 0;
            unary_f32_par_ctx ctx = {args, steps, (size_t)n, contiguous, kernel};
            hk_pool_dispatch_auto(nt, unary_f32_par_job, &ctx, &all_hw);
            hk_hw_flags_raise(pre_hw | all_hw);
        }
        hk_take(id);
        return;
    }
    HK_LEAVE();
    loops[loop_index].original(args, dimensions, steps, data);
}

#define HK_UNARY_INEXACT_F32_LOOP(wrapper, loop_index, kernel, kernel_id)                    \
    static void wrapper(char **args, npy_intp const *dimensions, npy_intp const *steps,      \
                        void *data) {                                                        \
        dispatch_unary_inexact_f32(args, dimensions, steps, data, (loop_index), (kernel),    \
                                   (kernel_id));                                             \
    }

HK_UNARY_INEXACT_F32_LOOP(loop_cos_f32, LOOP_COS_F32, hk_fn_cos_inexact_f32, HK_COS_INEXACT_F32)
HK_UNARY_INEXACT_F32_LOOP(loop_sin_f32, LOOP_SIN_F32, hk_fn_sin_inexact_f32, HK_SIN_INEXACT_F32)
HK_UNARY_INEXACT_F32_LOOP(loop_exp_f32, LOOP_EXP_F32, hk_fn_exp_inexact_f32, HK_EXP_INEXACT_F32)
HK_UNARY_INEXACT_F32_LOOP(loop_log_f32, LOOP_LOG_F32, hk_fn_log_inexact_f32, HK_LOG_INEXACT_F32)
HK_UNARY_INEXACT_F32_LOOP(loop_tanh_f32, LOOP_TANH_F32, hk_fn_tanh_inexact_f32, HK_TANH_INEXACT_F32)

static void arctan2_f32_blocks_range(char **args, npy_intp start, npy_intp end, npy_intp const *steps,
                                     arctan2_f32_kernel_fn kernel) {
    float y_block[ARCTAN2_BLOCK], x_block[ARCTAN2_BLOCK], out_block[ARCTAN2_BLOCK];
    const char *y = args[ARCTAN2_Y] + start * steps[ARCTAN2_Y];
    const char *x = args[ARCTAN2_X] + start * steps[ARCTAN2_X];
    char *out = args[ARCTAN2_OUT] + start * steps[ARCTAN2_OUT];
    const bool out_contiguous = steps[ARCTAN2_OUT] == (npy_intp)sizeof(float);
    const npy_intp n = end - start;
    for (npy_intp done = 0; done < n;) {
        const npy_intp m = n - done < ARCTAN2_BLOCK ? n - done : ARCTAN2_BLOCK;
        const float *yp = f32_gather(y, steps[ARCTAN2_Y], m, y_block);
        const float *xp = f32_gather(x, steps[ARCTAN2_X], m, x_block);
        float *op = out_contiguous ? (float *)out : out_block;
        kernel(yp, xp, op, (size_t)m);
        if (!out_contiguous)
            for (npy_intp i = 0; i < m; i++) memcpy(out + i * steps[ARCTAN2_OUT], &out_block[i], sizeof(float));
        y += m * steps[ARCTAN2_Y];
        x += m * steps[ARCTAN2_X];
        out += m * steps[ARCTAN2_OUT];
        done += m;
    }
}

typedef struct {
    char **args;
    npy_intp const *steps;
    size_t n;
    bool contiguous;
    arctan2_f32_kernel_fn kernel;
} binary_f32_par_ctx;

static void binary_f32_par_job(int tid, int n_threads, void *opaque) {
    const binary_f32_par_ctx *c = (const binary_f32_par_ctx *)opaque;
    size_t start, end;
    hk_split_range(c->n, 32u, tid, n_threads, &start, &end);
    if (start >= end) return;
    if (c->contiguous) {
        c->kernel((const float *)c->args[ARCTAN2_Y] + start,
                  (const float *)c->args[ARCTAN2_X] + start,
                  (float *)c->args[ARCTAN2_OUT] + start,
                  end - start);
    } else {
        arctan2_f32_blocks_range(c->args, (npy_intp)start, (npy_intp)end, c->steps, c->kernel);
    }
}

static void loop_arctan2_f32(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data) {
    if (!hk_inexact) {
        HK_LEAVE();
        loops[LOOP_ARCTAN2_F32].original(args, dimensions, steps, data);
        return;
    }
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(float);
    const npy_intp out_step = steps[ARCTAN2_OUT];
    char *out = args[ARCTAN2_OUT];
    if (n > 0 && out_step != 0 &&
        f32_input_clear(args[ARCTAN2_Y], steps[ARCTAN2_Y], out, out_step, n) &&
        f32_input_clear(args[ARCTAN2_X], steps[ARCTAN2_X], out, out_step, n)) {
        const bool contiguous = steps[ARCTAN2_Y] == size && steps[ARCTAN2_X] == size && out_step == size;
        const int nt = hk_choose_threads((size_t)n, ((size_t)n + 31u) / 32u,
                                         HK_PAR_MIN_MATH_F32, HK_PAR_CHUNK_MATH_F32);
        if (nt <= 1) {
            if (contiguous)
                hk_fn_arctan2_inexact_f32((const float *)args[ARCTAN2_Y], (const float *)args[ARCTAN2_X], (float *)out,
                                          (size_t)n);
            else
                arctan2_f32_blocks_range(args, 0, n, steps, hk_fn_arctan2_inexact_f32);
        } else {
            const unsigned int pre_hw = hk_hw_flags_read();
            unsigned int all_hw = 0;
            binary_f32_par_ctx ctx = {args, steps, (size_t)n, contiguous, hk_fn_arctan2_inexact_f32};
            hk_pool_dispatch_auto(nt, binary_f32_par_job, &ctx, &all_hw);
            hk_hw_flags_raise(pre_hw | all_hw);
        }
        hk_take(HK_ARCTAN2_INEXACT_F32);
        return;
    }
    HK_LEAVE();
    loops[LOOP_ARCTAN2_F32].original(args, dimensions, steps, data);
}

#define LOOP_ARCTAN2_F32_WRAPPER loop_arctan2_f32
#define LOOP_COS_F32_WRAPPER loop_cos_f32
#define LOOP_SIN_F32_WRAPPER loop_sin_f32
#define LOOP_EXP_F32_WRAPPER loop_exp_f32
#define LOOP_LOG_F32_WRAPPER loop_log_f32
#define LOOP_TANH_F32_WRAPPER loop_tanh_f32

// -------------------------------------------------- inexact float64 power
//
// Under install(inexact=True), both ARM64 and x86-64 hook the float64 `dd->d`
// loop of `power`. Scalar exponents in {-1.0, 0.0, 0.5, 1.0} stay with NumPy's
// own fast paths. Other exact integer scalar exponents with
// 2 <= |k| <= POW_INT_MAX_ABS_K take `pow_int_inexact_f64`; all other finite,
// fractional, large, or array exponents take `pow_inexact_f64`. Both kernels
// are clean-room leaf assembly within 1 ULP of exact and allow `out == x`.

// Largest |k| routed to the double-double integer exponentiation kernel.
#define POW_INT_MAX_ABS_K 16

// Run `pow_int_inexact_f64` over strided operands on `[start, end)`.
static void pow_int_blocks_range(char **args, npy_intp start, npy_intp end, npy_intp const *steps, int64_t k) {
    double x_block[ARCTAN2_BLOCK], out_block[ARCTAN2_BLOCK];
    const char *x = args[BINARY_IN1] + start * steps[BINARY_IN1];
    char *out = args[BINARY_OUT] + start * steps[BINARY_OUT];
    const bool out_contiguous = steps[BINARY_OUT] == (npy_intp)sizeof(double);
    const npy_intp n = end - start;
    for (npy_intp done = 0; done < n;) {
        const npy_intp m = n - done < ARCTAN2_BLOCK ? n - done : ARCTAN2_BLOCK;
        const double *xp = arctan2_gather(x, steps[BINARY_IN1], m, x_block);
        double *op = out_contiguous ? (double *)out : out_block;
        hk_fn_pow_int_inexact_f64(xp, op, (size_t)m, k);
        if (!out_contiguous)
            for (npy_intp i = 0; i < m; i++) memcpy(out + i * steps[BINARY_OUT], &out_block[i], sizeof(double));
        x += m * steps[BINARY_IN1];
        out += m * steps[BINARY_OUT];
        done += m;
    }
}

// Run `pow_inexact_f64` with a broadcast scalar exponent `y_val` on `[start, end)`.
static void pow_scalar_blocks_range(char **args, npy_intp start, npy_intp end, npy_intp const *steps, double y_val) {
    double x_block[ARCTAN2_BLOCK], y_block[ARCTAN2_BLOCK], out_block[ARCTAN2_BLOCK];
    const npy_intp n = end - start;
    const npy_intp fill = n < ARCTAN2_BLOCK ? n : ARCTAN2_BLOCK;
    for (npy_intp i = 0; i < fill; i++) y_block[i] = y_val;
    const char *x = args[BINARY_IN1] + start * steps[BINARY_IN1];
    char *out = args[BINARY_OUT] + start * steps[BINARY_OUT];
    const bool out_contiguous = steps[BINARY_OUT] == (npy_intp)sizeof(double);
    for (npy_intp done = 0; done < n;) {
        const npy_intp m = n - done < ARCTAN2_BLOCK ? n - done : ARCTAN2_BLOCK;
        const double *xp = arctan2_gather(x, steps[BINARY_IN1], m, x_block);
        double *op = out_contiguous ? (double *)out : out_block;
        hk_fn_pow_inexact_f64(xp, y_block, op, (size_t)m);
        if (!out_contiguous)
            for (npy_intp i = 0; i < m; i++) memcpy(out + i * steps[BINARY_OUT], &out_block[i], sizeof(double));
        x += m * steps[BINARY_IN1];
        out += m * steps[BINARY_OUT];
        done += m;
    }
}

typedef struct {
    char **args;
    npy_intp const *steps;
    size_t n;
    bool contiguous;
    int64_t k;
} pow_int_par_ctx;

static void pow_int_par_job(int tid, int n_threads, void *opaque) {
    const pow_int_par_ctx *c = (const pow_int_par_ctx *)opaque;
    size_t start, end;
    hk_split_range(c->n, 16u, tid, n_threads, &start, &end);
    if (start >= end) return;
    if (c->contiguous)
        hk_fn_pow_int_inexact_f64((const double *)c->args[BINARY_IN1] + start,
                                  (double *)c->args[BINARY_OUT] + start, end - start, c->k);
    else
        pow_int_blocks_range(c->args, (npy_intp)start, (npy_intp)end, c->steps, c->k);
}

typedef struct {
    char **args;
    npy_intp const *steps;
    size_t n;
    double y_val;
} pow_scalar_par_ctx;

static void pow_scalar_par_job(int tid, int n_threads, void *opaque) {
    const pow_scalar_par_ctx *c = (const pow_scalar_par_ctx *)opaque;
    size_t start, end;
    hk_split_range(c->n, 16u, tid, n_threads, &start, &end);
    if (start >= end) return;
    pow_scalar_blocks_range(c->args, (npy_intp)start, (npy_intp)end, c->steps, c->y_val);
}

// Inner-loop hook for float64 `power` (`np.power`, `**`).
static void loop_power_f64(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data) {
    if (!hk_inexact) {
        HK_LEAVE();
        loops[LOOP_POWER_F64].original(args, dimensions, steps, data);
        return;
    }
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(double);
    const npy_intp x_step = steps[BINARY_IN1];
    const npy_intp y_step = steps[BINARY_IN2];
    const npy_intp out_step = steps[BINARY_OUT];
    char *out = args[BINARY_OUT];
    if (n > 0 && out_step != 0 &&
        arctan2_input_clear(args[BINARY_IN1], x_step, out, out_step, n) &&
        arctan2_input_clear(args[BINARY_IN2], y_step, out, out_step, n)) {
        if (y_step == 0) {
            double y_val;
            memcpy(&y_val, args[BINARY_IN2], sizeof y_val);
            uint64_t y_bits;
            memcpy(&y_bits, &y_val, sizeof y_bits);
            const bool y_finite = (y_bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
            if (y_finite) {
                if (y_val == 0.0 || y_val == 1.0 || y_val == -1.0 || y_val == 0.5) {
                    HK_LEAVE();
                    loops[LOOP_POWER_F64].original(args, dimensions, steps, data);
                    return;
                }
                if (y_val >= -(double)POW_INT_MAX_ABS_K && y_val <= (double)POW_INT_MAX_ABS_K && trunc(y_val) == y_val) {
                    const int64_t k = (int64_t)y_val;
                    const bool contiguous = x_step == size && out_step == size;
                    const int nt = hk_choose_threads((size_t)n, ((size_t)n + 15u) / 16u,
                                                     HK_PAR_MIN_MATH_F64, HK_PAR_CHUNK_MATH_F64);
                    if (nt <= 1) {
                        if (contiguous)
                            hk_fn_pow_int_inexact_f64((const double *)args[BINARY_IN1], (double *)out, (size_t)n, k);
                        else
                            pow_int_blocks_range(args, 0, n, steps, k);
                    } else {
                        const unsigned int pre_hw = hk_hw_flags_read();
                        unsigned int all_hw = 0;
                        pow_int_par_ctx ctx = {args, steps, (size_t)n, contiguous, k};
                        hk_pool_dispatch_auto(nt, pow_int_par_job, &ctx, &all_hw);
                        hk_hw_flags_raise(pre_hw | all_hw);
                    }
                    hk_take(HK_POW_INT_INEXACT_F64);
                    return;
                }
            }
            const int nt = hk_choose_threads((size_t)n, ((size_t)n + 15u) / 16u,
                                             HK_PAR_MIN_MATH_F64, HK_PAR_CHUNK_MATH_F64);
            if (nt <= 1) {
                pow_scalar_blocks_range(args, 0, n, steps, y_val);
            } else {
                const unsigned int pre_hw = hk_hw_flags_read();
                unsigned int all_hw = 0;
                pow_scalar_par_ctx ctx = {args, steps, (size_t)n, y_val};
                hk_pool_dispatch_auto(nt, pow_scalar_par_job, &ctx, &all_hw);
                hk_hw_flags_raise(pre_hw | all_hw);
            }
            hk_take(HK_POW_INEXACT_F64);
            return;
        }
        run_binary_f64_math(args, n, steps, hk_fn_pow_inexact_f64);
        hk_take(HK_POW_INEXACT_F64);
        return;
    }
    HK_LEAVE();
    loops[LOOP_POWER_F64].original(args, dimensions, steps, data);
}

#define LOOP_POWER_F64_WRAPPER loop_power_f64

// -------------------------------------------------- scipy.special ufuncs
//
// Under install(inexact=True), both ARM64 and x86-64 hook the float64 and
// float32 loops of `scipy.special.{erf, erfc, expit}` once `scipy.special`
// is imported. None of those six ufuncs raises reported FP exception flags
// (FE_INVALID, FE_DIVBYZERO, FE_OVERFLOW, FE_UNDERFLOW) in SciPy, so both the
// single-threaded and multi-threaded paths clear reported flags after running
// the kernel and never raise worker flags.

static void dispatch_scipy_unary_inexact_f64(char **args, npy_intp const *dimensions, npy_intp const *steps,
                                             void *data, int loop_index, unary_f64_kernel_fn kernel, hk_kernel id) {
    if (!hk_inexact) {
        HK_LEAVE();
        loops[loop_index].original(args, dimensions, steps, data);
        return;
    }
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(double);
    const npy_intp out_step = steps[UNARY_OUT];
    char *out = args[UNARY_OUT];
    if (n > 0 && out_step != 0 && arctan2_input_clear(args[UNARY_IN], steps[UNARY_IN], out, out_step, n)) {
        const bool contiguous = steps[UNARY_IN] == size && out_step == size;
        const int nt = hk_choose_threads((size_t)n, ((size_t)n + 15u) / 16u,
                                         HK_PAR_MIN_MATH_F64, HK_PAR_CHUNK_MATH_F64);
        if (nt <= 1) {
            if (contiguous)
                kernel((const double *)args[UNARY_IN], (double *)out, (size_t)n);
            else
                unary_f64_blocks_range(args, 0, n, steps, kernel);
        } else {
            unary_f64_par_ctx ctx = {args, steps, (size_t)n, contiguous, kernel};
            hk_pool_dispatch_auto(nt, unary_f64_par_job, &ctx, NULL);
        }
        hk_clear_reported_float_flags();
        hk_take(id);
        return;
    }
    HK_LEAVE();
    loops[loop_index].original(args, dimensions, steps, data);
}

static void dispatch_scipy_unary_inexact_f32(char **args, npy_intp const *dimensions, npy_intp const *steps,
                                             void *data, int loop_index, unary_f32_kernel_fn kernel, hk_kernel id) {
    if (!hk_inexact) {
        HK_LEAVE();
        loops[loop_index].original(args, dimensions, steps, data);
        return;
    }
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(float);
    const npy_intp out_step = steps[UNARY_OUT];
    char *out = args[UNARY_OUT];
    if (n > 0 && out_step != 0 && f32_input_clear(args[UNARY_IN], steps[UNARY_IN], out, out_step, n)) {
        const bool contiguous = steps[UNARY_IN] == size && out_step == size;
        const int nt = hk_choose_threads((size_t)n, ((size_t)n + 31u) / 32u,
                                         HK_PAR_MIN_MATH_F32, HK_PAR_CHUNK_MATH_F32);
        if (nt <= 1) {
            if (contiguous)
                kernel((const float *)args[UNARY_IN], (float *)out, (size_t)n);
            else
                unary_f32_blocks_range(args, 0, n, steps, kernel);
        } else {
            unary_f32_par_ctx ctx = {args, steps, (size_t)n, contiguous, kernel};
            hk_pool_dispatch_auto(nt, unary_f32_par_job, &ctx, NULL);
        }
        hk_clear_reported_float_flags();
        hk_take(id);
        return;
    }
    HK_LEAVE();
    loops[loop_index].original(args, dimensions, steps, data);
}

#define HK_SCIPY_UNARY_F64_LOOP(wrapper, loop_index, kernel, kernel_id)                      \
    static void wrapper(char **args, npy_intp const *dimensions, npy_intp const *steps,      \
                        void *data) {                                                        \
        dispatch_scipy_unary_inexact_f64(args, dimensions, steps, data, (loop_index),        \
                                         (kernel), (kernel_id));                             \
    }

#define HK_SCIPY_UNARY_F32_LOOP(wrapper, loop_index, kernel, kernel_id)                      \
    static void wrapper(char **args, npy_intp const *dimensions, npy_intp const *steps,      \
                        void *data) {                                                        \
        dispatch_scipy_unary_inexact_f32(args, dimensions, steps, data, (loop_index),        \
                                         (kernel), (kernel_id));                             \
    }

HK_SCIPY_UNARY_F64_LOOP(loop_scipy_erf_f64, LOOP_SCIPY_ERF_F64, hk_fn_erf_inexact_f64, HK_ERF_INEXACT_F64)
HK_SCIPY_UNARY_F64_LOOP(loop_scipy_erfc_f64, LOOP_SCIPY_ERFC_F64, hk_fn_erfc_inexact_f64, HK_ERFC_INEXACT_F64)
HK_SCIPY_UNARY_F64_LOOP(loop_scipy_expit_f64, LOOP_SCIPY_EXPIT_F64, hk_fn_expit_inexact_f64, HK_EXPIT_INEXACT_F64)
HK_SCIPY_UNARY_F32_LOOP(loop_scipy_erf_f32, LOOP_SCIPY_ERF_F32, hk_fn_erf_inexact_f32, HK_ERF_INEXACT_F32)
HK_SCIPY_UNARY_F32_LOOP(loop_scipy_erfc_f32, LOOP_SCIPY_ERFC_F32, hk_fn_erfc_inexact_f32, HK_ERFC_INEXACT_F32)
HK_SCIPY_UNARY_F32_LOOP(loop_scipy_expit_f32, LOOP_SCIPY_EXPIT_F32, hk_fn_expit_inexact_f32, HK_EXPIT_INEXACT_F32)

#define LOOP_SCIPY_ERF_F64_WRAPPER loop_scipy_erf_f64
#define LOOP_SCIPY_ERFC_F64_WRAPPER loop_scipy_erfc_f64
#define LOOP_SCIPY_EXPIT_F64_WRAPPER loop_scipy_expit_f64
#define LOOP_SCIPY_ERF_F32_WRAPPER loop_scipy_erf_f32
#define LOOP_SCIPY_ERFC_F32_WRAPPER loop_scipy_erfc_f32
#define LOOP_SCIPY_EXPIT_F32_WRAPPER loop_scipy_expit_f32
#else
// Not installed on other architectures: see docs/atan2-design.md, docs/lazy-inexact-design.md,
// docs/power-design.md, and docs/scipy-special-design.md.
#define LOOP_ARCTAN2_F64_WRAPPER NULL
#define LOOP_COS_F64_WRAPPER NULL
#define LOOP_SIN_F64_WRAPPER NULL
#define LOOP_EXP_F64_WRAPPER NULL
#define LOOP_CBRT_F64_WRAPPER NULL
#define LOOP_TANH_F64_WRAPPER NULL
#define LOOP_LOG_F64_WRAPPER NULL
#define LOOP_LOG1P_F64_WRAPPER NULL
#define LOOP_TAN_F64_WRAPPER NULL
#define LOOP_HYPOT_F64_WRAPPER NULL
#define LOOP_ARCTAN2_F32_WRAPPER NULL
#define LOOP_COS_F32_WRAPPER NULL
#define LOOP_SIN_F32_WRAPPER NULL
#define LOOP_EXP_F32_WRAPPER NULL
#define LOOP_LOG_F32_WRAPPER NULL
#define LOOP_TANH_F32_WRAPPER NULL
#define LOOP_POWER_F64_WRAPPER NULL
#define LOOP_SCIPY_ERF_F64_WRAPPER NULL
#define LOOP_SCIPY_ERFC_F64_WRAPPER NULL
#define LOOP_SCIPY_EXPIT_F64_WRAPPER NULL
#define LOOP_SCIPY_ERF_F32_WRAPPER NULL
#define LOOP_SCIPY_ERFC_F32_WRAPPER NULL
#define LOOP_SCIPY_EXPIT_F32_WRAPPER NULL
#endif

#if defined(__aarch64__)
#define LOOP_LESS_F64_WRAPPER less_loop
#define LOOP_LESS_EQUAL_F64_WRAPPER less_equal_loop
#define LOOP_GREATER_F64_WRAPPER greater_loop
#define LOOP_GREATER_EQUAL_F64_WRAPPER greater_equal_loop
#define LOOP_EQUAL_F64_WRAPPER equal_loop
#define LOOP_NOT_EQUAL_F64_WRAPPER not_equal_loop
#else
// Not installed on other architectures: see docs/elementwise-arm64-findings.md
// (on x86-64 NumPy's comparison loops already run at the speed of memory).
#define LOOP_LESS_F64_WRAPPER NULL
#define LOOP_LESS_EQUAL_F64_WRAPPER NULL
#define LOOP_GREATER_F64_WRAPPER NULL
#define LOOP_GREATER_EQUAL_F64_WRAPPER NULL
#define LOOP_EQUAL_F64_WRAPPER NULL
#define LOOP_NOT_EQUAL_F64_WRAPPER NULL
#endif

#if defined(__aarch64__) || defined(__x86_64__)
#define LOOP_ADD_F64_WRAPPER loop_add_f64
#define LOOP_SUBTRACT_F64_WRAPPER loop_subtract_f64
#define LOOP_ADD_F32_WRAPPER loop_add_f32
#define LOOP_SUBTRACT_F32_WRAPPER loop_subtract_f32
#define LOOP_MULTIPLY_F64_WRAPPER loop_multiply_f64
#define LOOP_DIVIDE_F64_WRAPPER loop_divide_f64
#else
// Not installed on other architectures: see docs/gradient-step-findings.md.
#define LOOP_ADD_F64_WRAPPER NULL
#define LOOP_SUBTRACT_F64_WRAPPER NULL
#define LOOP_ADD_F32_WRAPPER NULL
#define LOOP_SUBTRACT_F32_WRAPPER NULL
#define LOOP_MULTIPLY_F64_WRAPPER NULL
#define LOOP_DIVIDE_F64_WRAPPER NULL
#endif

static hk_loop loops[LOOP_COUNT] = {
    [LOOP_CLIP_F32] = {NULL, "clip", CLIP_OPERANDS, NPY_FLOAT, NPY_FLOAT, loop_clip_f32, NULL},
    [LOOP_CLIP_F64] = {NULL, "clip", CLIP_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, loop_clip_f64, NULL},
    [LOOP_ADD_F64] = {NULL, "add", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_ADD_F64_WRAPPER, NULL},
    [LOOP_SUBTRACT_F64] = {NULL, "subtract", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_SUBTRACT_F64_WRAPPER, NULL},
    [LOOP_ADD_F32] = {NULL, "add", BINARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_ADD_F32_WRAPPER, NULL},
    [LOOP_SUBTRACT_F32] = {NULL, "subtract", BINARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_SUBTRACT_F32_WRAPPER, NULL},
    [LOOP_MULTIPLY_F64] = {NULL, "multiply", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_MULTIPLY_F64_WRAPPER, NULL},
    [LOOP_DIVIDE_F64] = {NULL, "divide", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_DIVIDE_F64_WRAPPER, NULL},
    [LOOP_LESS_F64] = {NULL, "less", BINARY_OPERANDS, NPY_DOUBLE, NPY_BOOL, LOOP_LESS_F64_WRAPPER, NULL},
    [LOOP_LESS_EQUAL_F64] = {NULL, "less_equal", BINARY_OPERANDS, NPY_DOUBLE, NPY_BOOL, LOOP_LESS_EQUAL_F64_WRAPPER, NULL},
    [LOOP_GREATER_F64] = {NULL, "greater", BINARY_OPERANDS, NPY_DOUBLE, NPY_BOOL, LOOP_GREATER_F64_WRAPPER, NULL},
    [LOOP_GREATER_EQUAL_F64] = {NULL, "greater_equal", BINARY_OPERANDS, NPY_DOUBLE, NPY_BOOL,
                                LOOP_GREATER_EQUAL_F64_WRAPPER, NULL},
    [LOOP_EQUAL_F64] = {NULL, "equal", BINARY_OPERANDS, NPY_DOUBLE, NPY_BOOL, LOOP_EQUAL_F64_WRAPPER, NULL},
    [LOOP_NOT_EQUAL_F64] = {NULL, "not_equal", BINARY_OPERANDS, NPY_DOUBLE, NPY_BOOL, LOOP_NOT_EQUAL_F64_WRAPPER, NULL},
    [LOOP_REMAINDER_F64] = {NULL, "remainder", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_REMAINDER_F64_WRAPPER, NULL},
    [LOOP_ARCTAN2_F64] = {NULL, "arctan2", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_ARCTAN2_F64_WRAPPER, NULL},
    [LOOP_COS_F64] = {NULL, "cos", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_COS_F64_WRAPPER, NULL},
    [LOOP_SIN_F64] = {NULL, "sin", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_SIN_F64_WRAPPER, NULL},
    [LOOP_EXP_F64] = {NULL, "exp", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_EXP_F64_WRAPPER, NULL},
    [LOOP_CBRT_F64] = {NULL, "cbrt", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_CBRT_F64_WRAPPER, NULL},
    [LOOP_TANH_F64] = {NULL, "tanh", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_TANH_F64_WRAPPER, NULL},
    [LOOP_LOG_F64] = {NULL, "log", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_LOG_F64_WRAPPER, NULL},
    [LOOP_LOG1P_F64] = {NULL, "log1p", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_LOG1P_F64_WRAPPER, NULL},
    [LOOP_TAN_F64] = {NULL, "tan", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_TAN_F64_WRAPPER, NULL},
    [LOOP_HYPOT_F64] = {NULL, "hypot", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_HYPOT_F64_WRAPPER, NULL},
    [LOOP_ARCTAN2_F32] = {NULL, "arctan2", BINARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_ARCTAN2_F32_WRAPPER, NULL},
    [LOOP_COS_F32] = {NULL, "cos", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_COS_F32_WRAPPER, NULL},
    [LOOP_SIN_F32] = {NULL, "sin", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_SIN_F32_WRAPPER, NULL},
    [LOOP_EXP_F32] = {NULL, "exp", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_EXP_F32_WRAPPER, NULL},
    [LOOP_LOG_F32] = {NULL, "log", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_LOG_F32_WRAPPER, NULL},
    [LOOP_TANH_F32] = {NULL, "tanh", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT, LOOP_TANH_F32_WRAPPER, NULL},
    [LOOP_POWER_F64] = {NULL, "power", BINARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE, LOOP_POWER_F64_WRAPPER, NULL},
    [LOOP_SCIPY_ERF_F64] = {"scipy.special", "erf", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE,
                            LOOP_SCIPY_ERF_F64_WRAPPER, NULL},
    [LOOP_SCIPY_ERFC_F64] = {"scipy.special", "erfc", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE,
                             LOOP_SCIPY_ERFC_F64_WRAPPER, NULL},
    [LOOP_SCIPY_EXPIT_F64] = {"scipy.special", "expit", UNARY_OPERANDS, NPY_DOUBLE, NPY_DOUBLE,
                              LOOP_SCIPY_EXPIT_F64_WRAPPER, NULL},
    [LOOP_SCIPY_ERF_F32] = {"scipy.special", "erf", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT,
                            LOOP_SCIPY_ERF_F32_WRAPPER, NULL},
    [LOOP_SCIPY_ERFC_F32] = {"scipy.special", "erfc", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT,
                             LOOP_SCIPY_ERFC_F32_WRAPPER, NULL},
    [LOOP_SCIPY_EXPIT_F32] = {"scipy.special", "expit", UNARY_OPERANDS, NPY_FLOAT, NPY_FLOAT,
                              LOOP_SCIPY_EXPIT_F32_WRAPPER, NULL},
};

// Return the ufunc object for `loop` as a new reference, or NULL with an
// exception set. Modules named by `loop->module` are looked up directly in
// sys.modules (never imported, and without acquiring Python's per-module
// import lock while hotkernels' installation lock is held) and type-checked
// as NumPy ufuncs.
static PyObject *get_ufunc(const hk_loop *loop) {
    if (loop->module != NULL) {
        PyObject *name = PyUnicode_FromString(loop->module);
        if (name == NULL) return NULL;
        PyObject *mod = PyDict_GetItemWithError(PyImport_GetModuleDict(), name);
        Py_DECREF(name);
        if (mod == NULL) {
            if (!PyErr_Occurred())
                PyErr_Format(PyExc_RuntimeError, "%s is not imported", loop->module);
            return NULL;
        }
        Py_INCREF(mod);
        PyObject *ufunc = PyObject_GetAttrString(mod, loop->ufunc);
        Py_DECREF(mod);
        if (ufunc == NULL) return NULL;
        if (!PyObject_TypeCheck(ufunc, &PyUFunc_Type)) {
            Py_DECREF(ufunc);
            PyErr_Format(PyExc_TypeError, "%s.%s is not a NumPy ufunc", loop->module, loop->ufunc);
            return NULL;
        }
        return ufunc;
    }
    PyObject *umath = PyImport_ImportModule("numpy._core.umath");
    if (umath == NULL) HK_DECLINE(NULL);
    PyObject *ufunc = PyObject_GetAttrString(umath, loop->ufunc);
    Py_DECREF(umath);
    return ufunc;
}

// Swap the loop of entry `index` on `ufunc` to `replacement`, storing the loop
// that was there in `previous`. Returns 0, or -1 with an exception set.
static int swap_loop_on(PyObject *ufunc, int index, PyUFuncGenericFunction replacement,
                        PyUFuncGenericFunction *previous) {
    const hk_loop *loop = &loops[index];
    int signature[MAX_OPERANDS];
    for (int i = 0; i < loop->operands - 1; i++) signature[i] = loop->type_num;
    signature[loop->operands - 1] = loop->out_type_num;
    int status = PyUFunc_ReplaceLoopBySignature((PyUFuncObject *)ufunc, replacement, signature, previous);
    if (status != 0) {
        if (!PyErr_Occurred()) PyErr_Format(PyExc_RuntimeError, "the %s ufunc has no loop for this type", loop->ufunc);
        return -1;
    }
    return 0;
}

// The index of entry `index`'s signature among the loops of `ufunc`, as
// PyUFunc_ReplaceLoopBySignature finds it: `types` holds `nargs` type
// numbers per loop, inputs then outputs. Returns -1 when there is none.
static int find_slot(PyUFuncObject *ufunc, int index) {
    const hk_loop *loop = &loops[index];
    if (ufunc->nargs != loop->operands) return -1;
    for (int i = 0; i < ufunc->ntypes; i++) {
        const char *types = ufunc->types + (size_t)i * (size_t)ufunc->nargs;
        bool same = types[loop->operands - 1] == loop->out_type_num;
        for (int j = 0; j < loop->operands - 1; j++) same = same && types[j] == loop->type_num;
        if (same) return i;
    }
    return -1;
}

// Point the loop at the binding. See hk_hook.apply. The ufunc and the loop's
// slot and data are kept for hk_replaced_loop and loop_remove; a loop whose
// slot is not found is still replaced, and hk_replaced_loop never names it.
static int loop_apply(int index) {
    hk_loop *loop = &loops[index];
    if (loop->wrapper == NULL) {
        PyErr_Format(PyExc_RuntimeError, "the %s loop is not built for this architecture", loop->ufunc);
        return -1;
    }
    PyObject *ufunc = get_ufunc(loop);
    if (ufunc == NULL) return -1;
    if (swap_loop_on(ufunc, index, loop->wrapper, &loop->original) != 0) {
        Py_DECREF(ufunc);
        return -1;
    }
    const int slot = find_slot((PyUFuncObject *)ufunc, index);
    if (slot >= 0) {
        loop->slot = slot;
        loop->data = ((PyUFuncObject *)ufunc)->data[slot];
    }
    loop->object = ufunc;
    return 0;
}

// Put the original loop back. See hk_hook.remove. Restores directly on the
// saved ufunc object so uninstall() works even if sys.modules changed.
static int loop_remove(int index) {
    PyObject *ufunc = loops[index].object;
    loops[index].object = NULL;
    if (ufunc == NULL) {
        ufunc = get_ufunc(&loops[index]);
        if (ufunc == NULL) {
            PyErr_Clear();
            return 0;
        }
    }
    PyUFuncGenericFunction found = NULL, ignored = NULL;
    int restored = 0;
    if (swap_loop_on(ufunc, index, loops[index].original, &found) != 0) {
        PyErr_Clear();
    } else if (found == loops[index].wrapper) {
        restored = 1;
    } else {
        if (swap_loop_on(ufunc, index, found, &ignored) != 0) PyErr_Clear();
    }
    Py_DECREF(ufunc);
    return restored;
}

// See binding.h. The binding's loop must still be the ufunc's: a loop that
// something else put in its place after the binding's is not passed over.
bool hk_replaced_loop(PyObject *ufunc, int type_num, PyUFuncGenericFunction *loop, void **data) {
    for (int i = 0; i < LOOP_COUNT; i++) {
        const hk_loop *entry = &loops[i];
        if (entry->object != ufunc || entry->operands != BINARY_OPERANDS || entry->type_num != type_num ||
            entry->out_type_num != type_num)
            continue;
        if (((PyUFuncObject *)ufunc)->functions[entry->slot] != entry->wrapper) return false;
        *loop = entry->original;
        *data = entry->data;
        return true;
    }
    return false;
}

hk_hook hk_loop_hooks[] = {
    {"loop.clip.f32", loop_apply, loop_remove, LOOP_CLIP_F32, false},
    {"loop.clip.f64", loop_apply, loop_remove, LOOP_CLIP_F64, false},
#if defined(__aarch64__) || defined(__x86_64__)
    {"loop.add.f64", loop_apply, loop_remove, LOOP_ADD_F64, false},
    {"loop.subtract.f64", loop_apply, loop_remove, LOOP_SUBTRACT_F64, false},
    {"loop.add.f32", loop_apply, loop_remove, LOOP_ADD_F32, false},
    {"loop.subtract.f32", loop_apply, loop_remove, LOOP_SUBTRACT_F32, false},
    {"loop.multiply.f64", loop_apply, loop_remove, LOOP_MULTIPLY_F64, false},
    {"loop.divide.f64", loop_apply, loop_remove, LOOP_DIVIDE_F64, false},
#endif
#if defined(__aarch64__)
    {"loop.less.f64", loop_apply, loop_remove, LOOP_LESS_F64, false},
    {"loop.less_equal.f64", loop_apply, loop_remove, LOOP_LESS_EQUAL_F64, false},
    {"loop.greater.f64", loop_apply, loop_remove, LOOP_GREATER_F64, false},
    {"loop.greater_equal.f64", loop_apply, loop_remove, LOOP_GREATER_EQUAL_F64, false},
    {"loop.equal.f64", loop_apply, loop_remove, LOOP_EQUAL_F64, false},
    {"loop.not_equal.f64", loop_apply, loop_remove, LOOP_NOT_EQUAL_F64, false},
#endif
#if defined(__aarch64__) || defined(__x86_64__)
    {"loop.remainder.f64", loop_apply, loop_remove, LOOP_REMAINDER_F64, false},
    {"loop.arctan2.f64", loop_apply, loop_remove, LOOP_ARCTAN2_F64, false},
    {"loop.cos.f64", loop_apply, loop_remove, LOOP_COS_F64, false},
    {"loop.sin.f64", loop_apply, loop_remove, LOOP_SIN_F64, false},
    {"loop.exp.f64", loop_apply, loop_remove, LOOP_EXP_F64, false},
    {"loop.cbrt.f64", loop_apply, loop_remove, LOOP_CBRT_F64, false},
    {"loop.tanh.f64", loop_apply, loop_remove, LOOP_TANH_F64, false},
    {"loop.log.f64", loop_apply, loop_remove, LOOP_LOG_F64, false},
    {"loop.log1p.f64", loop_apply, loop_remove, LOOP_LOG1P_F64, false},
    {"loop.tan.f64", loop_apply, loop_remove, LOOP_TAN_F64, false},
    {"loop.hypot.f64", loop_apply, loop_remove, LOOP_HYPOT_F64, false},
    {"loop.arctan2.f32", loop_apply, loop_remove, LOOP_ARCTAN2_F32, false},
    {"loop.cos.f32", loop_apply, loop_remove, LOOP_COS_F32, false},
    {"loop.sin.f32", loop_apply, loop_remove, LOOP_SIN_F32, false},
    {"loop.exp.f32", loop_apply, loop_remove, LOOP_EXP_F32, false},
    {"loop.log.f32", loop_apply, loop_remove, LOOP_LOG_F32, false},
    {"loop.tanh.f32", loop_apply, loop_remove, LOOP_TANH_F32, false},
    {"loop.power.f64", loop_apply, loop_remove, LOOP_POWER_F64, false},
    {"scipy.erf.f64", loop_apply, loop_remove, LOOP_SCIPY_ERF_F64, false},
    {"scipy.erfc.f64", loop_apply, loop_remove, LOOP_SCIPY_ERFC_F64, false},
    {"scipy.expit.f64", loop_apply, loop_remove, LOOP_SCIPY_EXPIT_F64, false},
    {"scipy.erf.f32", loop_apply, loop_remove, LOOP_SCIPY_ERF_F32, false},
    {"scipy.erfc.f32", loop_apply, loop_remove, LOOP_SCIPY_ERFC_F32, false},
    {"scipy.expit.f32", loop_apply, loop_remove, LOOP_SCIPY_EXPIT_F32, false},
#endif
    {NULL, NULL, NULL, 0, false},
};
