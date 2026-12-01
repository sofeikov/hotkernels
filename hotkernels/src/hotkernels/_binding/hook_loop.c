// Inner-loop hook: a ufunc's loop for one element type, replaced through
// PyUFunc_ReplaceLoopBySignature, the interface NumPy provides for this.
//
// `np.clip(x, lo, hi)` and `x.clip(lo, hi)` both run the `clip` ufunc, whose
// loop receives four operands: x, lo, hi and the output. NumPy has settled
// the element type before the loop is called and describes the memory layout
// through `steps`, the distance in bytes between consecutive elements of each
// operand. A scalar bound has a step of zero.
//
// On ARM64 the loops of `add` and `subtract` on float64 and float32, and of
// `multiply` and `divide` on float64, are hooked too, for the calls that
// write their result over their first input: `w -= b`, `w += b`, `w *= 0.9`,
// `w /= s`, and the in-place operation NumPy substitutes for `t + b` when `t`
// is a temporary. See docs/gradient-step-findings.md and below.
//
// On ARM64 the loop of `remainder` on float64 is hooked too, for a number as
// the divisor: `x % 180.0`, `np.remainder(x, c)`, `np.mod(x, c)`. NumPy's loop
// calls the C library's fmod for each element; the binding's finds the same
// bits with a division and a fused multiply-add on two elements at a time,
// and raises the same floating-point flags (remainder_f64.h,
// docs/remainder-design.md).
#include "binding.h"

#if defined(__aarch64__)
#include "remainder_f64.h"
#endif

// Operands of the clip loop, in the order NumPy passes them.
enum { CLIP_X, CLIP_LO, CLIP_HI, CLIP_OUT, CLIP_OPERANDS };

// Operands of a binary arithmetic loop such as add's: in1, in2, out.
enum { BINARY_IN1, BINARY_IN2, BINARY_OUT, BINARY_OPERANDS };

// The most operands any hooked loop has.
#define MAX_OPERANDS CLIP_OPERANDS

// One hooked loop.
typedef struct {
    // Name of the ufunc in numpy._core.umath.
    const char *ufunc;
    // Number of operands of its loop, inputs and output: the length of the
    // signature PyUFunc_ReplaceLoopBySignature matches.
    int operands;
    // NumPy type number of all its operands.
    int type_num;
    // The binding's loop.
    PyUFuncGenericFunction wrapper;
    // NumPy's own loop, kept while the hook is applied.
    PyUFuncGenericFunction original;
} hk_loop;

// Indices of the loops in `loops`.
enum {
    LOOP_CLIP_F32, LOOP_CLIP_F64,
    LOOP_ADD_F64, LOOP_SUBTRACT_F64, LOOP_ADD_F32, LOOP_SUBTRACT_F32,
    LOOP_MULTIPLY_F64, LOOP_DIVIDE_F64,
    LOOP_REMAINDER_F64,
    LOOP_COUNT
};

static hk_loop loops[LOOP_COUNT];

// The kernel is taken when x and the output are contiguous, both bounds are
// scalars with lo <= hi (which a NaN bound fails), and the output is either
// clear of the input or exactly the input. The kernels are wrong when their
// output is their input (issue 7), so an in-place call is clipped through a
// buffer of the binding's (hk_clip_in_place). Everything else is NumPy's:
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
            steps[CLIP_LO] == 0 && steps[CLIP_HI] == 0) {                                     \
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

#if defined(__aarch64__)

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

// ---------------------------------------------------------------- remainder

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
// reaches the hook.
static void loop_remainder_f64(char **args, npy_intp const *dimensions, npy_intp const *steps, void *data) {
    const npy_intp n = dimensions[0];
    const npy_intp size = (npy_intp)sizeof(double);
    if (n > 0 && steps[BINARY_IN1] == size && steps[BINARY_OUT] == size && steps[BINARY_IN2] == 0) {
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
    }
    loops[LOOP_REMAINDER_F64].original(args, dimensions, steps, data);
}

#define LOOP_ADD_F64_WRAPPER loop_add_f64
#define LOOP_SUBTRACT_F64_WRAPPER loop_subtract_f64
#define LOOP_ADD_F32_WRAPPER loop_add_f32
#define LOOP_SUBTRACT_F32_WRAPPER loop_subtract_f32
#define LOOP_MULTIPLY_F64_WRAPPER loop_multiply_f64
#define LOOP_DIVIDE_F64_WRAPPER loop_divide_f64
#define LOOP_REMAINDER_F64_WRAPPER loop_remainder_f64
#else
// Not installed on other architectures: see docs/gradient-step-findings.md.
#define LOOP_ADD_F64_WRAPPER NULL
#define LOOP_SUBTRACT_F64_WRAPPER NULL
#define LOOP_ADD_F32_WRAPPER NULL
#define LOOP_SUBTRACT_F32_WRAPPER NULL
#define LOOP_MULTIPLY_F64_WRAPPER NULL
#define LOOP_DIVIDE_F64_WRAPPER NULL
// Not installed on other architectures: see docs/remainder-design.md.
#define LOOP_REMAINDER_F64_WRAPPER NULL
#endif

static hk_loop loops[LOOP_COUNT] = {
    [LOOP_CLIP_F32] = {"clip", CLIP_OPERANDS, NPY_FLOAT, loop_clip_f32, NULL},
    [LOOP_CLIP_F64] = {"clip", CLIP_OPERANDS, NPY_DOUBLE, loop_clip_f64, NULL},
    [LOOP_ADD_F64] = {"add", BINARY_OPERANDS, NPY_DOUBLE, LOOP_ADD_F64_WRAPPER, NULL},
    [LOOP_SUBTRACT_F64] = {"subtract", BINARY_OPERANDS, NPY_DOUBLE, LOOP_SUBTRACT_F64_WRAPPER, NULL},
    [LOOP_ADD_F32] = {"add", BINARY_OPERANDS, NPY_FLOAT, LOOP_ADD_F32_WRAPPER, NULL},
    [LOOP_SUBTRACT_F32] = {"subtract", BINARY_OPERANDS, NPY_FLOAT, LOOP_SUBTRACT_F32_WRAPPER, NULL},
    [LOOP_MULTIPLY_F64] = {"multiply", BINARY_OPERANDS, NPY_DOUBLE, LOOP_MULTIPLY_F64_WRAPPER, NULL},
    [LOOP_DIVIDE_F64] = {"divide", BINARY_OPERANDS, NPY_DOUBLE, LOOP_DIVIDE_F64_WRAPPER, NULL},
    [LOOP_REMAINDER_F64] = {"remainder", BINARY_OPERANDS, NPY_DOUBLE, LOOP_REMAINDER_F64_WRAPPER, NULL},
};

// Return the ufunc numpy._core.umath.<name> as a new reference, or NULL with
// an exception set.
static PyObject *get_ufunc(const char *name) {
    PyObject *umath = PyImport_ImportModule("numpy._core.umath");
    if (umath == NULL) return NULL;
    PyObject *ufunc = PyObject_GetAttrString(umath, name);
    Py_DECREF(umath);
    return ufunc;
}

// Swap the loop of entry `index` to `replacement`, storing the loop that was
// there in `previous`. Returns 0, or -1 with an exception set.
static int swap_loop(int index, PyUFuncGenericFunction replacement, PyUFuncGenericFunction *previous) {
    const hk_loop *loop = &loops[index];
    PyObject *ufunc = get_ufunc(loop->ufunc);
    if (ufunc == NULL) return -1;
    int signature[MAX_OPERANDS];
    for (int i = 0; i < loop->operands; i++) signature[i] = loop->type_num;
    int status = PyUFunc_ReplaceLoopBySignature((PyUFuncObject *)ufunc, replacement, signature, previous);
    Py_DECREF(ufunc);
    if (status != 0) {
        if (!PyErr_Occurred()) PyErr_Format(PyExc_RuntimeError, "the %s ufunc has no loop for this type", loop->ufunc);
        return -1;
    }
    return 0;
}

// Point the loop at the binding. See hk_hook.apply.
static int loop_apply(int index) {
    if (loops[index].wrapper == NULL) {
        PyErr_Format(PyExc_RuntimeError, "the %s loop is not built for this architecture", loops[index].ufunc);
        return -1;
    }
    return swap_loop(index, loops[index].wrapper, &loops[index].original);
}

// Put NumPy's loop back. See hk_hook.remove. If something else replaced the
// loop after the binding did, its loop is put back and left in place.
static int loop_remove(int index) {
    PyUFuncGenericFunction found = NULL, ignored = NULL;
    if (swap_loop(index, loops[index].original, &found) != 0) {
        PyErr_Clear();
        return 0;
    }
    if (found == loops[index].wrapper) return 1;
    if (swap_loop(index, found, &ignored) != 0) PyErr_Clear();
    return 0;
}

hk_hook hk_loop_hooks[] = {
    {"loop.clip.f32", loop_apply, loop_remove, LOOP_CLIP_F32, false},
    {"loop.clip.f64", loop_apply, loop_remove, LOOP_CLIP_F64, false},
#if defined(__aarch64__)
    {"loop.add.f64", loop_apply, loop_remove, LOOP_ADD_F64, false},
    {"loop.subtract.f64", loop_apply, loop_remove, LOOP_SUBTRACT_F64, false},
    {"loop.add.f32", loop_apply, loop_remove, LOOP_ADD_F32, false},
    {"loop.subtract.f32", loop_apply, loop_remove, LOOP_SUBTRACT_F32, false},
    {"loop.multiply.f64", loop_apply, loop_remove, LOOP_MULTIPLY_F64, false},
    {"loop.divide.f64", loop_apply, loop_remove, LOOP_DIVIDE_F64, false},
    {"loop.remainder.f64", loop_apply, loop_remove, LOOP_REMAINDER_F64, false},
#endif
    {NULL, NULL, NULL, 0, false},
};
