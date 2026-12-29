/* Internal declarations shared across the PEP 523 tape replay C translation units.
 *
 * Only `_replay.c` defines `REPLAY_MAIN_TU` before including this header so
 * NumPy's `PyArray_API` and `PyUFunc_API` tables are imported once in
 * `PyInit__replay` and referenced via `extern` elsewhere.
 */
#ifndef HOTKERNELS_REPLAY_INTERNAL_H
#define HOTKERNELS_REPLAY_INTERNAL_H

#define PY_SSIZE_T_CLEAN
#include <patchlevel.h>
#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030F0000
#define REPLAY_VERSION_IN_RANGE 1
#define Py_BUILD_CORE
#else
#define REPLAY_VERSION_IN_RANGE 0
#endif
#include <Python.h>
/* Free-threaded builds use deferred/tagged stack references this shim does
 * not reproduce; they compile the no-op module so replay.supported() is False. */
#if REPLAY_VERSION_IN_RANGE && !defined(Py_GIL_DISABLED)
#define REPLAY_SUPPORTED 1
#else
#define REPLAY_SUPPORTED 0
#endif

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "_bitmask.h"
#include "hk_pool.h"

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define NPY_TARGET_VERSION NPY_2_0_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL hotkernels_replay_ARRAY_API
#define PY_UFUNC_UNIQUE_SYMBOL hotkernels_replay_UFUNC_API
#ifndef REPLAY_MAIN_TU
#define NO_IMPORT_ARRAY
#define NO_IMPORT_UFUNC
#endif
#include <numpy/arrayobject.h>
#include <numpy/arrayscalars.h>
#include <numpy/ufuncobject.h>

#if REPLAY_SUPPORTED
#include <internal/pycore_interp.h>
#include <internal/pycore_ceval.h>
#if PY_VERSION_HEX >= 0x030E0000
#include <internal/pycore_interpframe.h>
#include <internal/pycore_stackref.h>
#include <internal/pycore_instruments.h>
#else
#include <internal/pycore_frame.h>
#endif
#endif

/* ------------------------------------------------------------------------- */
/* Constants                                                                 */
/* ------------------------------------------------------------------------- */

/* The flag of an array whose first write makes NumPy warn (one from np.broadcast_arrays). NumPy
 * keeps the name in a private header: NPY_ARRAY_WARN_ON_WRITE in _core/src/multiarray/arrayobject.h. */
#define REPLAY_ARRAY_WARN_ON_WRITE ((int)(1U << 31))

#define MAX_TAPES 4
#define MAX_ARGS 16
#define MAX_DIMS 8
#define MAX_FUSED_VECS 4
#define MAX_FUSED_SCALARS 2
#define WARMUP_CALLS 2
#define MAX_TRACE_FAILS 2
#define SCRATCH_ALIGN 64
#define PW_BLOCKSIZE 128
#define MAX_PENDING_SKIPS 32
#define MAX_TAPE_SCRATCH_BYTES (32ULL * 1024ULL * 1024ULL)
#define MAX_TOTAL_SCRATCH_BYTES (128ULL * 1024ULL * 1024ULL)

/* Normalized 4-bit FP exception mask matching ARM64 FPSR bits 0..3. */
#define FP_INVALID   0x1U
#define FP_DIVBYZERO 0x2U
#define FP_OVERFLOW  0x4U
#define FP_UNDERFLOW 0x8U
#define FP_ALL       0xFU
/* Not a flag of the processor. In the mask of the running call: the program has set another size for NumPy's
 * buffer. A reduction that converts its elements is divided by that size, and the engine knows the default. */
#define FP_OTHER_BUFFER 0x10U

/* Permanent sentinel stored in PyCodeObject extra slot for ineligible code. */
#define REJECTED_SENTINEL ((void *)(uintptr_t)1)
#define WATCH_TOMBSTONE ((PyObject *)(uintptr_t)1)

#define MAX_DIM_TERMS 4
#define CODE_CACHE_MAX_ENTRIES 128
#define MAX_CODE_KEY_BYTES (256 * 1024)
#define MAX_CODE_KEY_DEPTH 8

/* Fused scalar dependent-loop program limits and step kinds. */
#define MAX_FLAP_STEPS 48
#define MAX_FLAP_REGS 32
#define MAX_FLAP_TERMS 8

/* ------------------------------------------------------------------------- */
/* Hardware floating-point exception flag helpers                            */
/* ------------------------------------------------------------------------- */

#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
static inline void
fp_flags_clear(void)
{
    uint64_t status;
    __asm__ __volatile__("mrs %0, fpsr" : "=r"(status) : : "memory");
    if (status & FP_ALL) {
        __asm__ __volatile__("msr fpsr, %0" : : "r"(status & ~(uint64_t)FP_ALL) : "memory");
    }
}

static inline unsigned int
fp_flags_read(void)
{
    uint64_t status;
    __asm__ __volatile__("mrs %0, fpsr" : "=r"(status) : : "memory");
    return (unsigned int)(status & FP_ALL);
}
#elif defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
#define X86_FP_ALL 0x1dU
static inline unsigned int
x86_read_mxcsr(void)
{
    unsigned int v;
    __asm__ __volatile__("stmxcsr %0" : "=m"(v) : : "memory");
    return v;
}

static inline unsigned int
x86_read_x87(void)
{
    unsigned short v;
    __asm__ __volatile__("fnstsw %0" : "=m"(v) : : "memory");
    return (unsigned int)v;
}

static inline void
fp_flags_clear(void)
{
    unsigned int m = x86_read_mxcsr();
    if (m & X86_FP_ALL) {
        m &= ~X86_FP_ALL;
        __asm__ __volatile__("ldmxcsr %0" : : "m"(m) : "memory");
    }
    if (x86_read_x87() & X86_FP_ALL) {
        __asm__ __volatile__("fnclex" : : : "memory");
    }
}

static inline unsigned int
fp_flags_read(void)
{
    unsigned int raw = (x86_read_mxcsr() | x86_read_x87()) & X86_FP_ALL;
    unsigned int out = 0;
    if (raw & 0x01U) out |= FP_INVALID;
    if (raw & 0x04U) out |= FP_DIVBYZERO;
    if (raw & 0x08U) out |= FP_OVERFLOW;
    if (raw & 0x10U) out |= FP_UNDERFLOW;
    return out;
}
#else
static inline void
fp_flags_clear(void)
{
    feclearexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
}

static inline unsigned int
fp_flags_read(void)
{
    int f = fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
    unsigned int out = 0;
    if (f & FE_INVALID) out |= FP_INVALID;
    if (f & FE_DIVBYZERO) out |= FP_DIVBYZERO;
    if (f & FE_OVERFLOW) out |= FP_OVERFLOW;
    if (f & FE_UNDERFLOW) out |= FP_UNDERFLOW;
    return out;
}
#endif

static inline unsigned int
fp_mask_from_fe(unsigned int fe)
{
    unsigned int out = 0;
    if (fe & (unsigned int)FE_INVALID) out |= FP_INVALID;
    if (fe & (unsigned int)FE_DIVBYZERO) out |= FP_DIVBYZERO;
    if (fe & (unsigned int)FE_OVERFLOW) out |= FP_OVERFLOW;
    if (fe & (unsigned int)FE_UNDERFLOW) out |= FP_UNDERFLOW;
    return out;
}

/* ------------------------------------------------------------------------- */
/* Dict watcher and Tape IR data structures                                  */
/* ------------------------------------------------------------------------- */

typedef struct WatchedDict {
    PyObject *dict;   /* borrowed pointer; valid iff alive == 1 */
    uint64_t ver;     /* incremented on every dict mutation */
    int alive;        /* 1 until PyDict_EVENT_DEALLOCATED */
    int refs;         /* 1 owned by hash table while alive + 1 per Tape reference */
} WatchedDict;

typedef struct {
    uint8_t *data;
    size_t len;
    uint64_t hash;
} CodeKey;

enum {
    GG_ABSENT = 0,
    GG_EXACT_REF = 1,
    GG_WEAKREF = 2,
    GG_HELPER = 3,
    GG_BOUND = 4,                /* any object but None, True, False and Ellipsis */
};

typedef struct {
    PyObject *key;               /* strong ref to str key */
    int kind;                    /* one of the GG_ constants */
    PyObject *obj;               /* strong ref to exact value or weakref, or NULL */
    /* For GG_HELPER, what the function was when it was traced: */
    CodeKey *helper_key;         /* canonical code key, or NULL if only `helper_code` can be compared */
    PyObject *helper_code;       /* weak ref to the code object */
    PyObject *helper_defaults;   /* strong ref to tuple or NULL */
    PyObject *helper_kwdefaults; /* strong ref to a copy of the dict, or NULL */
    /* For GG_HELPER, the function that passed the last full comparison. The code object is held
     * weakly, since a function that calls itself would otherwise keep its own tape alive. */
    PyFunctionObject *seen_func; /* borrowed; valid while the globals have the version of the tape */
    PyObject *seen_code;         /* weak ref to its code object */
    PyObject *seen_defaults;     /* strong ref to its defaults, or NULL */
    WatchedDict *seen_kwdefaults;/* its keyword defaults, or NULL */
    uint64_t seen_kwdefaults_ver;
} GlobalGuard;

/* The object behind a weak reference, or None when it is gone. A pointer comparison with it is safe
 * against a new object at the old address. */
static inline PyObject *
weakref_target(PyObject *wr)
{
    return ((PyWeakReference *)wr)->wr_object;
}

static inline int
weakref_matches_ptr(PyObject *wr, PyObject *target)
{
    if (wr == NULL || target == NULL) {
        return 0;
    }
#if PY_VERSION_HEX >= 0x030D0000
    PyObject *obj = NULL;
    int rc = PyWeakref_GetRef(wr, &obj);
    if (rc > 0) {
        int match = (obj == target);
        Py_DECREF(obj);
        return match;
    }
    if (rc < 0) {
        PyErr_Clear();
    }
    return 0;
#else
    return PyWeakref_GetObject(wr) == target;
#endif
}

static inline int
weakref_is_dead(PyObject *wr)
{
    if (wr == NULL) {
        return 1;
    }
#if PY_VERSION_HEX >= 0x030D0000
    PyObject *obj = NULL;
    int rc = PyWeakref_GetRef(wr, &obj);
    if (rc > 0) {
        Py_DECREF(obj);
        return 0;
    }
    if (rc < 0) {
        PyErr_Clear();
    }
    return 1;
#else
    return PyWeakref_GetObject(wr) == Py_None;
#endif
}

typedef struct {
    PyObject *key;    /* NULL = empty, TOMBSTONE = deleted */
    WatchedDict *val;
} WatchSlot;

enum {
    BUF_INPUT = 0,
    BUF_SCRATCH = 1,
    BUF_OUTPUT = 2,
    BUF_VIEW = 3,
    BUF_UNUSED = 4,
    BUF_LARGE_SCRATCH = 5,
    BUF_BITMASK = 6,
};

typedef struct {
    int typenum;
    union {
        npy_bool b;
        int8_t i8;
        uint8_t u8;
        int16_t i16;
        uint16_t u16;
        int32_t i32;
        uint32_t u32;
        int64_t i64;
        uint64_t u64;
        uint16_t f16;
        float f;
        double d;
        struct { float re; float im; } cf;
        struct { double re; double im; } z;
    } u;
} ScalarVal;

static inline int
dtype_itemsize(int typenum)
{
    switch (typenum) {
    case NPY_BOOL:
    case NPY_BYTE:
    case NPY_UBYTE:
        return 1;
    case NPY_SHORT:
    case NPY_USHORT:
    case NPY_HALF:
        return 2;
    case NPY_INT:
    case NPY_UINT:
    case NPY_FLOAT:
        return 4;
    case NPY_LONG:
    case NPY_ULONG:
    case NPY_LONGLONG:
    case NPY_ULONGLONG:
    case NPY_DOUBLE:
    case NPY_CFLOAT:
        return 8;
    case NPY_CDOUBLE:
        return 16;
    default:
        return 8;
    }
}

static inline int
dtype_is_int64_like(int typenum)
{
    return typenum == NPY_INT64;
}

static inline int
dtype_is_uint64_like(int typenum)
{
    return typenum == NPY_UINT64;
}

static inline void
replay_fp_raise_invalid(void)
{
    volatile double z = 0.0;
    volatile double sink = z / z;
    (void)sink;
}

static inline void
replay_fp_raise_overflow(void)
{
    volatile double big = 1e300;
    volatile double sink = big * big;
    (void)sink;
}

static inline void
replay_fp_raise_underflow(void)
{
    volatile double tiny = 1e-300;
    volatile double sink = tiny * tiny;
    (void)sink;
}

static inline float
replay_half_to_float(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1fU);
    uint32_t mant = (uint32_t)(h & 0x03ffU);
    uint32_t bits;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            uint32_t shift = 0U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                shift++;
            }
            uint32_t exp_f = 113U - shift;
            bits = sign | (exp_f << 23) | ((mant & 0x03ffU) << 13);
        }
    } else if (exp == 0x1fU) {
        if (mant == 0U) {
            bits = sign | 0x7f800000U;
        } else {
            if ((mant & 0x0200U) == 0U) {
                replay_fp_raise_invalid();
            }
            bits = sign | 0x7fc00000U | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline double
replay_half_to_double(uint16_t h)
{
    return (double)replay_half_to_float(h);
}

static inline uint16_t
replay_double_to_half(double dv)
{
    uint64_t b;
    memcpy(&b, &dv, sizeof(b));
    uint16_t sign = (uint16_t)((b >> 48) & 0x8000U);
    int exp = (int)((b >> 52) & 0x7ffU);
    uint64_t mant = b & 0x000fffffffffffffULL;

    if (exp == 0x7ff) {
        if (mant == 0ULL) {
            return (uint16_t)(sign | 0x7c00U);
        }
        if ((mant & 0x0008000000000000ULL) == 0ULL) {
            replay_fp_raise_invalid();
        }
        uint16_t hm = (uint16_t)((mant >> 42) & 0x03ffU) | 0x0200U;
        return (uint16_t)(sign | 0x7c00U | hm);
    }
    if (exp == 0) {
        if (mant != 0ULL) {
            replay_fp_raise_underflow();
        }
        return sign;
    }
    int e = exp - 1023;
    if (e > 15) {
        replay_fp_raise_overflow();
        return (uint16_t)(sign | 0x7c00U);
    }
    if (e >= -14) {
        uint16_t hm = (uint16_t)(mant >> 42);
        uint64_t rem = mant & ((1ULL << 42) - 1ULL);
        uint64_t rb = 1ULL << 41;
        int hexp = e + 15;
        if (rem > rb || (rem == rb && (hm & 1U))) {
            hm++;
            if (hm == 0x0400U) {
                hm = 0;
                hexp++;
                if (hexp >= 31) {
                    replay_fp_raise_overflow();
                    return (uint16_t)(sign | 0x7c00U);
                }
            }
        }
        return (uint16_t)(sign | (uint16_t)(hexp << 10) | hm);
    }
    if (e >= -25) {
        uint64_t sig = (1ULL << 52) | mant;
        int shift = 28 - e; /* 43 .. 53 */
        uint16_t hm = (uint16_t)(sig >> shift);
        uint64_t rem = sig & ((1ULL << shift) - 1ULL);
        uint64_t rb = 1ULL << (shift - 1);
        if (rem != 0ULL) {
            replay_fp_raise_underflow();
        }
        if (rem > rb || (rem == rb && (hm & 1U))) {
            hm++;
        }
        return (uint16_t)(sign | hm);
    }
    replay_fp_raise_underflow();
    return sign;
}

static inline uint16_t
replay_float_to_half(float fv)
{
    uint32_t fb;
    memcpy(&fb, &fv, sizeof(fb));
    if ((fb & 0x7fffffffU) > 0x7f800000U) {
        uint16_t sign = (uint16_t)((fb >> 16) & 0x8000U);
        if ((fb & 0x00400000U) == 0U) {
            replay_fp_raise_invalid();
        }
        uint16_t hm = (uint16_t)((fb >> 13) & 0x03ffU) | 0x0200U;
        return (uint16_t)(sign | 0x7c00U | hm);
    }
    return replay_double_to_half((double)fv);
}

static inline void
scalar_set_double(ScalarVal *s, double v)
{
    memset(s, 0, sizeof(*s));
    s->typenum = NPY_DOUBLE;
    s->u.d = v;
}

static inline void
copy_scalar_bytes(ScalarVal *dst, const void *src, int typenum)
{
    memset(dst, 0, sizeof(*dst));
    dst->typenum = typenum;
    memcpy(&dst->u, src, (size_t)dtype_itemsize(typenum));
}

static inline double
scalar_as_double(const ScalarVal *s)
{
    switch (s->typenum) {
    case NPY_BOOL: return s->u.b ? 1.0 : 0.0;
    case NPY_BYTE: return (double)s->u.i8;
    case NPY_UBYTE: return (double)s->u.u8;
    case NPY_SHORT: return (double)s->u.i16;
    case NPY_USHORT: return (double)s->u.u16;
    case NPY_INT: return (double)s->u.i32;
    case NPY_UINT: return (double)s->u.u32;
    case NPY_LONG:
    case NPY_LONGLONG:
        if (s->typenum == NPY_INT64) return (double)s->u.i64;
        return (sizeof(long) == 4) ? (double)s->u.i32 : (double)s->u.i64;
    case NPY_ULONG:
    case NPY_ULONGLONG:
        if (s->typenum == NPY_UINT64) return (double)s->u.u64;
        return (sizeof(unsigned long) == 4) ? (double)s->u.u32 : (double)s->u.u64;
    case NPY_HALF: return replay_half_to_double(s->u.f16);
    case NPY_FLOAT: return (double)s->u.f;
    case NPY_DOUBLE: return s->u.d;
    case NPY_CFLOAT: return (double)s->u.cf.re;
    case NPY_CDOUBLE: return s->u.z.re;
    default: return 0.0;
    }
}

static inline int
replay_normalize_typenum(int t)
{
    if (t == NPY_INT64) return NPY_INT64;
    if (t == NPY_INT32) return NPY_INT32;
    if (t == NPY_UINT64) return NPY_UINT64;
    if (t == NPY_UINT32) return NPY_UINT32;
    return t;
}

static inline int
replay_cast_bytes(const void *src, int st, void *dst, int dt)
{
    if (st == dt) {
        memcpy(dst, src, (size_t)dtype_itemsize(dt));
        return 1;
    }
    /* Normalize platform int64/uint64 typenum aliases (NPY_LONG vs NPY_LONGLONG). */
    int st_norm = replay_normalize_typenum(st);
    int dt_norm = replay_normalize_typenum(dt);
    if (st_norm == dt_norm) {
        memcpy(dst, src, (size_t)dtype_itemsize(dt));
        return 1;
    }

    int is_signed_int = 0, is_unsigned_int = 0, is_float = 0, is_complex = 0;
    int64_t si = 0;
    uint64_t ui = 0;
    double re = 0.0, im = 0.0;
    float fre = 0.0f, fim = 0.0f;
    int src_is_f32 = 0, src_is_f16 = 0;
    uint16_t hval = 0;

    switch (st_norm) {
    case NPY_BOOL: {
        npy_bool b; memcpy(&b, src, 1);
        is_unsigned_int = 1; ui = b ? 1ULL : 0ULL; re = b ? 1.0 : 0.0;
        break;
    }
    case NPY_BYTE: { int8_t v; memcpy(&v, src, 1); is_signed_int = 1; si = v; re = (double)v; break; }
    case NPY_UBYTE: { uint8_t v; memcpy(&v, src, 1); is_unsigned_int = 1; ui = v; re = (double)v; break; }
    case NPY_SHORT: { int16_t v; memcpy(&v, src, 2); is_signed_int = 1; si = v; re = (double)v; break; }
    case NPY_USHORT: { uint16_t v; memcpy(&v, src, 2); is_unsigned_int = 1; ui = v; re = (double)v; break; }
    case NPY_INT32: { int32_t v; memcpy(&v, src, 4); is_signed_int = 1; si = v; re = (double)v; break; }
    case NPY_UINT32: { uint32_t v; memcpy(&v, src, 4); is_unsigned_int = 1; ui = v; re = (double)v; break; }
    case NPY_INT64: { memcpy(&si, src, 8); is_signed_int = 1; re = (double)si; break; }
    case NPY_UINT64: { memcpy(&ui, src, 8); is_unsigned_int = 1; re = (double)ui; break; }
    case NPY_HALF: {
        memcpy(&hval, src, 2);
        fre = replay_half_to_float(hval);
        re = (double)fre;
        is_float = 1; src_is_f16 = 1;
        break;
    }
    case NPY_FLOAT: {
        memcpy(&fre, src, 4);
        re = (double)fre;
        is_float = 1; src_is_f32 = 1;
        break;
    }
    case NPY_DOUBLE: { memcpy(&re, src, 8); is_float = 1; break; }
    case NPY_CFLOAT: {
        float cf[2]; memcpy(cf, src, 8);
        fre = cf[0]; fim = cf[1]; re = (double)cf[0]; im = (double)cf[1];
        is_complex = 1; src_is_f32 = 1;
        break;
    }
    case NPY_CDOUBLE: {
        double zd[2]; memcpy(zd, src, 16);
        re = zd[0]; im = zd[1]; is_complex = 1;
        break;
    }
    default: return 0;
    }

    switch (dt_norm) {
    case NPY_BOOL: {
        npy_bool b;
        if (is_signed_int) b = (si != 0);
        else if (is_unsigned_int) b = (ui != 0);
        else if (is_complex) b = (re != 0.0 || im != 0.0);
        else b = (re != 0.0);
        memcpy(dst, &b, 1);
        return 1;
    }
    case NPY_BYTE: {
        int8_t v;
        if (is_signed_int) v = (int8_t)si;
        else if (is_unsigned_int) v = (int8_t)ui;
        else {
            if (!isfinite(re) || re <= -129.0 || re >= 128.0) return 0;
            v = (int8_t)re;
        }
        memcpy(dst, &v, 1);
        return 1;
    }
    case NPY_UBYTE: {
        uint8_t v;
        if (is_signed_int) v = (uint8_t)si;
        else if (is_unsigned_int) v = (uint8_t)ui;
        else {
            if (!isfinite(re) || re <= -1.0 || re >= 256.0) return 0;
            v = (uint8_t)re;
        }
        memcpy(dst, &v, 1);
        return 1;
    }
    case NPY_SHORT: {
        int16_t v;
        if (is_signed_int) v = (int16_t)si;
        else if (is_unsigned_int) v = (int16_t)ui;
        else {
            if (!isfinite(re) || re <= -32769.0 || re >= 32768.0) return 0;
            v = (int16_t)re;
        }
        memcpy(dst, &v, 2);
        return 1;
    }
    case NPY_USHORT: {
        uint16_t v;
        if (is_signed_int) v = (uint16_t)si;
        else if (is_unsigned_int) v = (uint16_t)ui;
        else {
            if (!isfinite(re) || re <= -1.0 || re >= 65536.0) return 0;
            v = (uint16_t)re;
        }
        memcpy(dst, &v, 2);
        return 1;
    }
    case NPY_INT32: {
        int32_t v;
        if (is_signed_int) v = (int32_t)si;
        else if (is_unsigned_int) v = (int32_t)ui;
        else {
            if (!isfinite(re) || re <= -2147483649.0 || re >= 2147483648.0) return 0;
            v = (int32_t)re;
        }
        memcpy(dst, &v, 4);
        return 1;
    }
    case NPY_UINT32: {
        uint32_t v;
        if (is_signed_int) v = (uint32_t)si;
        else if (is_unsigned_int) v = (uint32_t)ui;
        else {
            if (!isfinite(re) || re <= -1.0 || re >= 4294967296.0) return 0;
            v = (uint32_t)re;
        }
        memcpy(dst, &v, 4);
        return 1;
    }
    case NPY_INT64: {
        int64_t v;
        if (is_signed_int) v = si;
        else if (is_unsigned_int) v = (int64_t)ui;
        else {
            if (!isfinite(re) || re < -9223372036854775808.0 || re >= 9223372036854775808.0) return 0;
            v = (int64_t)re;
        }
        memcpy(dst, &v, 8);
        return 1;
    }
    case NPY_UINT64: {
        uint64_t v;
        if (is_signed_int) v = (uint64_t)si;
        else if (is_unsigned_int) v = ui;
        else {
            if (!isfinite(re) || re <= -1.0 || re >= 18446744073709551616.0) return 0;
            v = (uint64_t)re;
        }
        memcpy(dst, &v, 8);
        return 1;
    }
    case NPY_HALF: {
        uint16_t h;
        if (is_signed_int) h = replay_double_to_half((double)si);
        else if (is_unsigned_int) h = replay_double_to_half((double)ui);
        else if (src_is_f32) h = replay_float_to_half(fre);
        else h = replay_double_to_half(re);
        memcpy(dst, &h, 2);
        return 1;
    }
    case NPY_FLOAT: {
        float f;
        if (is_signed_int) f = (float)si;
        else if (is_unsigned_int) f = (float)ui;
        else if (src_is_f16) f = fre;
        else if (src_is_f32) f = fre;
        else f = (float)re;
        memcpy(dst, &f, 4);
        return 1;
    }
    case NPY_DOUBLE: {
        double d;
        if (is_signed_int) d = (double)si;
        else if (is_unsigned_int) d = (double)ui;
        else d = re;
        memcpy(dst, &d, 8);
        return 1;
    }
    case NPY_CFLOAT: {
        float cf[2];
        if (is_signed_int) { cf[0] = (float)si; cf[1] = 0.0f; }
        else if (is_unsigned_int) { cf[0] = (float)ui; cf[1] = 0.0f; }
        else if (src_is_f32 && is_complex) { cf[0] = fre; cf[1] = fim; }
        else if (src_is_f32 || src_is_f16) { cf[0] = fre; cf[1] = 0.0f; }
        else { cf[0] = (float)re; cf[1] = (float)im; }
        memcpy(dst, cf, 8);
        return 1;
    }
    case NPY_CDOUBLE: {
        double zd[2];
        if (is_signed_int) { zd[0] = (double)si; zd[1] = 0.0; }
        else if (is_unsigned_int) { zd[0] = (double)ui; zd[1] = 0.0; }
        else { zd[0] = re; zd[1] = is_complex ? im : 0.0; }
        memcpy(dst, zd, 16);
        return 1;
    }
    default: return 0;
    }
    (void)is_float;
}

/* 1 unless `src` is an integer that the integer type `typenum` cannot hold. */
static inline int
whole_number_fits(const ScalarVal *src, int typenum)
{
    int from = replay_normalize_typenum(src->typenum);
    int to = replay_normalize_typenum(typenum);
    if (from == to || !PyTypeNum_ISINTEGER(from) || !PyTypeNum_ISINTEGER(to)) {
        return 1;
    }
    unsigned char narrow[8];
    int64_t before = 0, after = 0;
    if (!replay_cast_bytes(&src->u, from, narrow, to) || !replay_cast_bytes(&src->u, from, &before, NPY_INT64) ||
        !replay_cast_bytes(narrow, to, &after, NPY_INT64)) {
        return 0;
    }
    /* Both casts through int64 keep the low 64 bits. Between int64 and uint64 the sign tells the rest. */
    return before == after && (before >= 0 || PyTypeNum_ISUNSIGNED(from) == PyTypeNum_ISUNSIGNED(to));
}

/* Convert a scalar to the type of an element or of a loop. Returns 0 when NumPy may raise an error or a
 * warning instead: for a number that the type cannot hold. NumPy raises `OverflowError` for an integer that
 * is stored in an array of a signed type and wraps it elsewhere, and the plain call does either. */
static inline int
scalar_to_bytes(const ScalarVal *src, int typenum, void *dst)
{
    if (src->typenum != typenum && !whole_number_fits(src, typenum)) {
        return 0;
    }
    return replay_cast_bytes(&src->u, src->typenum, dst, typenum);
}

typedef struct {
    int kind;              /* BUF_INPUT / BUF_SCRATCH / BUF_OUTPUT / BUF_VIEW / BUF_UNUSED */
    int typenum;           /* NumPy type number */
    int ndim;
    npy_intp dims[MAX_DIMS];
    npy_intp strides[MAX_DIMS]; /* byte strides relative to parent/base pointer */
    npy_intp nelems;
    size_t nbytes;
    void *scratch_ptr;     /* 64-byte aligned, non-NULL iff kind == BUF_SCRATCH */
    size_t scratch_offset; /* byte offset within Tape.scratch_arena for BUF_SCRATCH */
    int is_bound;          /* 1 if an input fills this BUF_INPUT buffer */
    int custom_strides;    /* 1 if a returned array of this shape needs these strides rather than C order */
    int owns_scratch;      /* 1 if scratch_ptr is a standalone malloc, 0 if inside scratch_arena */
    void *base_ptr;        /* working pointer during tape_execute */
    int parent;            /* parent buffer id for BUF_VIEW, else -1 */
    npy_intp offset;       /* byte offset from parent pointer for BUF_VIEW */
    int mutated;           /* 1 if this BUF_INPUT root is transactionally shadowed */
    int written_whole;     /* 1 if every call writes each element of this BUF_INPUT root */
    int shadow_strided;    /* 1 if mutated input root requires strided span shadow */
    npy_intp shadow_min_off; /* minimum byte offset relative to base pointer */
    size_t shadow_span;    /* total byte span [min_off, max_off + itemsize) */
    void *shadow_ptr;      /* transient shadow allocation during one tape_execute */
    void *before_ptr;      /* the shadow's first contents, kept inside its allocation, or NULL when not needed */
    void *orig_ptr;        /* caller's data pointer saved for commit during one execution */
    int is_dynamic;        /* 1 if the address of this BUF_VIEW (or of a view it is taken from) depends on dyn_ints */
    int out_of_bounds;     /* 1 while the dyn_ints put this BUF_VIEW partly outside its root buffer */
    int root;              /* buffer at the end of the parent chain (the buffer itself if it is no view) */
    npy_intp root_offset_lo; /* smallest and largest byte offset from the root's data pointer that keep */
    npy_intp root_offset_hi; /* every element of this BUF_VIEW inside the root */
    int dyn_nterms;        /* dynamic offset terms for a loop-dependent BUF_VIEW */
    int dyn_slots[MAX_DIM_TERMS];
    npy_intp dyn_coeffs[MAX_DIM_TERMS];
    int len_dyn_idx;       /* dyn_ints slot holding active length for 1D contiguous dynamic buffers, else -1 */
} BufSpec;

/* Lowest and highest byte offset, relative to the data pointer, that the elements of `b` cover:
 * the bytes are [*lo, *hi). Both are 0 for a buffer without elements. */
static inline void
buf_byte_extent(const BufSpec *b, npy_intp *lo, npy_intp *hi)
{
    *lo = 0;
    *hi = 0;
    if (b->nelems <= 0) {
        return;
    }
    for (int d = 0; d < b->ndim; d++) {
        npy_intp extent = (b->dims[d] - 1) * b->strides[d];
        if (extent < 0) {
            *lo += extent;
        } else {
            *hi += extent;
        }
    }
    *hi += (npy_intp)dtype_itemsize(b->typenum);
}

/* Run an elementwise loop of NumPy over one run of elements, with the steps NumPy gives it. For a single
 * element whose result goes over an operand, as in `x[:1] *= y[:1]`, NumPy uses its iterator, whose steps are
 * zero then, and some loops take another path for those, which can round differently.
 *   args   the operands, then the result
 *   nin    how many operands there are, at most 3 */
static inline void
replay_run_loop(PyUFuncGenericFunction fn, char **args, int nin, npy_intp n, const npy_intp *steps, void *data)
{
    static const npy_intp no_steps[4] = {0, 0, 0, 0};
    if (n == 1) {
        for (int i = 0; i < nin; i++) {
            if (args[i] == args[nin]) {
                steps = no_steps;
            }
        }
    }
    fn(args, &n, steps, data);
}

/* 1 if the strides of `b` are those of a contiguous array with its axes in some order. */
static inline int
buf_is_dense(const BufSpec *b)
{
    if (b->nelems <= 1) {
        return 1;
    }
    npy_intp expected = (npy_intp)dtype_itemsize(b->typenum);
    unsigned int placed = 0;
    for (int step = 0; step < b->ndim; step++) {
        int found = -1;
        for (int d = 0; d < b->ndim; d++) {
            if (!(placed & (1U << d)) && (b->dims[d] == 1 || b->strides[d] == expected)) {
                found = d;
                break;
            }
        }
        if (found < 0) {
            return 0;
        }
        placed |= 1U << found;
        expected *= b->dims[found];
    }
    return 1;
}

static inline int
buf_is_c_contiguous(const BufSpec *b)
{
    if (b->nelems == 0) {
        return 1;
    }
    npy_intp stride = (npy_intp)dtype_itemsize(b->typenum);
    for (int d = b->ndim - 1; d >= 0; d--) {
        if (b->dims[d] != 1 && b->strides[d] != stride) {
            return 0;
        }
        stride *= b->dims[d];
    }
    return 1;
}

enum {
    IN_ARG_ARRAY = 0,      /* direct ndarray argument localsplus[arg_idx] */
    IN_DICT_ARRAY = 1,     /* ndarray at localsplus[arg_idx][key] */
    IN_GLOBAL_ARRAY = 2,   /* ndarray at f_globals[key] */
    IN_INT_LIST = 3,       /* list[int] argument localsplus[arg_idx] -> dyn_ints */
    IN_SCALAR_INT = 4,     /* exact int argument == expected_int */
    IN_SCALAR_FLOAT = 5,   /* exact float argument == expected_float (bits) */
    IN_DICT_FAST = 6,      /* watched dict header for arg_idx */
    IN_MODULE = 7,         /* argument is the exact NumPy/LazyNumPy namespace object */
    IN_NP_FLOAT64 = 8,     /* np.float64 scalar argument (strong scalar, exact bits) */
    IN_LAZY_ARRAY = 9,     /* LazyArray leaf or ndarray extracted directly in C */
    IN_SCALAR_BOOL = 10,   /* exact Python bool argument == expected_bool */
    IN_SCALAR_COMPLEX = 11,/* exact Python complex argument == (expected_float_bits, expected_imag_bits) */
    IN_NP_SCALAR = 12,     /* exact NumPy scalar argument (type + raw bytes) */
    IN_DICT_LAZY_ARRAY = 13,   /* concrete LazyArray leaf or ndarray at localsplus[arg_idx][key] */
    IN_GLOBAL_LAZY_ARRAY = 14, /* concrete LazyArray leaf or ndarray at f_globals[key] */
    IN_DYN_INT = 15,           /* non-negative int arg stored into dyn_ints[dyn_offset] */
};

typedef struct {
    int kind;
    int arg_idx;
    int buf_id;            /* target buffer slot for array inputs */
    int typenum;           /* NumPy type number */
    int ndim;
    npy_intp dims[MAX_DIMS];
    npy_intp strides[MAX_DIMS];
    PyObject *key;         /* strong ref to str key for dict/global lookup; for IN_DICT_FAST the tuple of all keys */
    /* For IN_DICT_FAST: fast pointer+version check avoids dict lookups. */
    WatchedDict *dict_wd;
    uint64_t dict_ver;
    PyObject *cached_dict; /* borrowed; valid iff dict_wd->alive */
    int dict_fast_idx;     /* index into InputSpec of associated IN_DICT_FAST, or -1 */
    PyArrayObject *cached_arr; /* borrowed when fast dict matches */
    int required_flags;        /* NPY_ARRAY_* flags the array must have: aligned, and writeable if the tape writes it */
    int forbidden_flags;       /* NPY_ARRAY_* flags the array must not have */
    PyArrayObject *cur_arr;    /* array read by the current call; kept alive by cur_obj or cached_owned */
    PyObject *cur_obj;         /* strong ref during one call: the input object itself (may be a LazyArray) */
    /* For IN_INT_LIST: */
    int list_len;
    int dyn_offset;
    npy_intp *dyn_bounds;  /* array of length list_len; 0 means unchecked */
    /* For IN_SCALAR_INT / IN_SCALAR_FLOAT / IN_SCALAR_BOOL / IN_SCALAR_COMPLEX / IN_NP_SCALAR: */
    int64_t expected_int;  /* exact value, or the smallest accepted value of an IN_DYN_INT */
    int64_t max_int;       /* largest accepted value of an IN_DYN_INT (INT64_MAX: no limit) */
    uint64_t expected_float_bits;
    uint64_t expected_imag_bits;
    int expected_bool;
    PyObject *expected_scalar_type;
    unsigned char expected_scalar_bytes[16];
    int expected_scalar_size;
    PyObject *same_object;     /* strong ref to a NaN argument: `x in (y,)` tests identity before equality */
    /* For IN_MODULE: weakref or strong ref to the exact module/namespace object. */
    PyObject *expected_module;
    int expected_module_is_weakref;
    /* For IN_LAZY_ARRAY / IN_DICT_LAZY_ARRAY / IN_GLOBAL_LAZY_ARRAY:
     * cached LazyArray/_Cell/graph objects, borrowed cached lazy obj, and strong ref to extracted array. */
    PyObject *lazy_array_type;
    PyObject *lazy_cell_type;
    PyObject *lazy_graph_mod;
    PyObject *cached_lazy_obj; /* borrowed when watched dict matches */
    PyObject *cached_owned;    /* strong ref during one call to the array a lazy input holds */
} InputSpec;

/* `subop` of OP_MATMUL and OP_OUTER_ADD_K1. */
enum {
    MATMUL_PLUS_ZERO = 0,      /* a product starts from +0, as the `@` operator does */
    MATMUL_KEEP_ZERO_SIGN = 1, /* the product of one column and one row is a * b, which can be -0 */
};

enum {
    OP_MATMUL = 0,
    OP_UFUNC_UNARY = 1,
    OP_UFUNC_BINARY = 2,
    OP_UFUNC_TERNARY = 3,
    OP_UFUNC_SCALAR = 4,
    OP_REDUCE = 5,
    OP_ARGMIN = 6,
    OP_COPY = 7,
    OP_FILL = 8,
    OP_CAST = 9,
    OP_CONST_BYTES = 10,
    OP_WHERE = 11,
    OP_BUF_TO_SCALAR = 12,
    OP_GET_ELEM = 13,
    OP_SET_ELEM = 14,
    OP_TAKE_AXIS = 15,
    OP_GATHER_2D = 16,
    OP_SCATTER = 17,
    OP_MASK_ASSIGN = 18,
    OP_CHECK_COUNT = 19,
    OP_SET_DYN_CONST = 20,
    OP_LOOP_BEGIN = 21,
    OP_LOOP_END = 22,
    OP_FUSED_ELEM = 23,
    OP_FUSED_REDUCE = 24,
    OP_OUTER_ADD_K1 = 25,
    OP_FUSED_SCALAR_LOOP = 26,
    OP_FUSED_PROGRAM = 27,
    OP_ROTATE = 28,
    OP_DYN_TO_SCALAR = 29,
    OP_COPY_DYN = 30,
    OP_LOOP_BREAK_IF_ZERO = 31,
    OP_MGRID_2D = 32,
    OP_SCATTER_2D = 33,
    OP_BM_PACK = 34,
    OP_BM_UNPACK = 35,
    OP_BM_CMP_SCALAR = 36,
    OP_BM_CMP_ARRAY = 37,
    OP_BM_CMP_RANGE = 38,
    OP_BM_UNARY_PRED = 39,
    OP_BM_BINOP = 40,
    OP_BM_NOT = 41,
    OP_BM_REDUCE = 42,
    OP_BM_NONZERO = 43,
    OP_BM_COMPRESS = 44,
    OP_BM_WHERE = 45,
    OP_BM_MASKFILL = 46,
    OP_BM_SCATTER_2D = 47,
    OP_TEMPORAL_STENCIL = 48,
};

/* Temporal stencil step, boundary, and operand role codes. */
enum {
    TSTEP_FUSED = 0,
    TSTEP_COPY_2D = 1,
};

enum {
    TBOUND_FILL = 0,
    TBOUND_COPY = 1,
};

enum {
    TOPERAND_STATE_CUR = 0,
    TOPERAND_SCRATCH_2D = 1,
    TOPERAND_CONST_2D = 2,
};

enum {
    TOUT_STATE = 0,
    TOUT_SCRATCH_2D = 1,
};

#define TS_MAX_STATES 8
#define TS_MAX_CONSTS 8
#define TS_MAX_SCRATCH_2D 8
#define TS_MAX_STEPS 32
#define TS_MAX_BOUNDARIES 16
#define TS_MAX_HALO 4
#define TS_MAX_ROTATE 3
#define TS_MAX_OPERANDS 128

typedef int (*fused_exec_tile_fn)(
    const void *cp_ptr,
    const unsigned char **ptrs,
    const npy_intp *row_strides,
    const double *numbers,
    unsigned char *out_ptr,
    npy_intp out_row_stride,
    npy_intp n_rows,
    npy_intp n_cols,
    unsigned char *tile_scratch,
    unsigned int *out_hw_flags
);

typedef int (*fused_get_threads_fn)(void);

typedef struct {
    int kind;   /* TOPERAND_STATE_CUR / TOPERAND_SCRATCH_2D / TOPERAND_CONST_2D */
    int idx;
    int dr;
    int dc;
} TemporalOperandSpec;

typedef struct {
    int buf_id;
    int ping_buf_id;
    int seed_borders;
} TemporalStateSpec;

typedef struct {
    int buf_id;
    int r_off;
    int c_off;
} TemporalConstSpec;

typedef struct {
    int kind;               /* TSTEP_FUSED / TSTEP_COPY_2D */
    PyObject *prog_cap;     /* strong ref to `_fused.compile_program` capsule */
    void *cp_ptr;
    int cp_buffers;
    int out_target_kind;    /* TOUT_STATE / TOUT_SCRATCH_2D */
    int out_target_idx;
    int n_operands;
    TemporalOperandSpec *operands;
    int n_scalars;
    int *scalar_kinds;      /* 0 = const, 1 = scalar_slot, 2 = buf_0d */
    int *scalar_slots;
    double *scalar_consts;
    double *resolved_numbers; /* transient pre-resolved scalar doubles per execution */
    TemporalOperandSpec copy_src; /* used when kind == TSTEP_COPY_2D */
} TemporalStepSpec;

typedef struct {
    int kind;               /* TBOUND_FILL / TBOUND_COPY */
    int state_idx;
    int axis;               /* 0 = horizontal row band, 1 = vertical col band */
    int lo;
    int hi;
    int in_scalar0;         /* >= 0 for t->scalars[idx], -1 for c0v */
    ScalarVal c0v;
    int src_offset;         /* source row/col index for TBOUND_COPY */
    unsigned char resolved_fill[16]; /* transient pre-resolved typed fill bytes */
} TemporalBoundarySpec;

typedef struct {
    PyObject *exec_tile_cap;
    PyObject *get_threads_cap;
    fused_exec_tile_fn exec_tile_fn;
    fused_get_threads_fn get_threads_fn;
    int count_dyn_idx;
    npy_intp n;
    int height;
    int width;
    int typenum;
    int elem_bytes;
    int int_r0;
    int int_r1;
    int int_c0;
    int int_c1;
    int dy_minus;
    int dy_plus;
    int dx_minus;
    int dx_plus;
    int rotate_len;
    int rotate_ping_buf;
    int n_states;
    TemporalStateSpec states[TS_MAX_STATES];
    int n_scratch_2d;
    int n_consts;
    TemporalConstSpec consts[TS_MAX_CONSTS];
    int n_steps;
    TemporalStepSpec steps[TS_MAX_STEPS];
    int max_cp_buffers;
    int n_boundaries;
    TemporalBoundarySpec boundaries[TS_MAX_BOUNDARIES];
    void *tile_workspace;
    size_t tile_workspace_bytes;
} TemporalStencilSpec;

/* Reduction subop codes for OP_BM_REDUCE. */
enum {
    BM_RED_COUNT = 0,
    BM_RED_ANY = 1,
    BM_RED_ALL = 2,
};

#define MAX_ROTATE_BUFS 16

typedef struct {
    int count;
    int from_bufs[MAX_ROTATE_BUFS];
    int to_bufs[MAX_ROTATE_BUFS];
} RotateSpec;

enum {
    RED_FLAG_HAS_INITIAL = 1,
    RED_FLAG_KEEPDIMS = 2,
    RED_FLAG_WHERE_FALSE = 4,
    RED_FLAG_SCALAR_OUT = 8,
};

enum {
    ARGMIN_FLAG_KEEPDIMS = 1,
    ARGMIN_FLAG_DYN_OUT = 2,
};

enum {
    SET_STORE = 0,
    SET_ADD = 1,
};

enum {
    SCATTER_SET = 0,
    SCATTER_ADD_2D_ARANGE = 1,
};

enum {
    MASK_SET = 0,
    MASK_UFUNC = 1,
    MASK_ZERO_LE = 2,
};

enum {
    FAST_GENERIC = 0,
    FAST_UNARY_F64_CONTIG = 1,
    FAST_BIN_F64_CONTIG = 2,
    FAST_BIN_F64_SCALAR_L = 3,
    FAST_BIN_F64_SCALAR_R = 4,
    FAST_BIN_F64_ROW_L = 5,
    FAST_BIN_F64_ROW_R = 6,
    FAST_BIN_F64_COL_L = 7,
    FAST_BIN_F64_COL_R = 8,
    FAST_CLIP_INPLACE_F64 = 9,
    FAST_MATMUL_K1_F64 = 10,
    FAST_MATMUL_2D_F64 = 11,
    FAST_RED_SUM_ALL_F64 = 12,
    FAST_RED_MEAN_ALL_F64 = 13,
    FAST_RED_SUM_AXIS0_F64 = 14,
    FAST_RED_SUM_AXIS1_F64 = 15,
    FAST_RED_LAST = 17,
    FAST_COPY_MEMCPY = 18,
    FAST_COPY_STRIDED = 19,
    FAST_FILL_ZERO_CONTIG = 20,
    FAST_GET_ELEM_1D_AFFINE = 21,
    FAST_SET_ELEM_STATIC = 22,
    FAST_SET_ELEM_1D_AFFINE = 23,
    FAST_SET_ELEM_ADD_1D_AFFINE = 24,
    FAST_GATHER_2D_ARANGE_F64 = 25,
    FAST_UNARY_DYN_CONTIG = 26,
    FAST_BIN_DYN_CONTIG = 27,
    FAST_BIN_DYN_SCALAR_L = 28,
    FAST_BIN_DYN_SCALAR_R = 29,
    FAST_RED_DYN_ALL = 30,
};

enum {
    FLAP_LOAD = 0,
    FLAP_STORE = 1,
    FLAP_BINARY = 2,
    FLAP_UNARY = 3,
};

enum {
    FLAP_ADD = 0,
    FLAP_SUB = 1,
    FLAP_MUL = 2,
    FLAP_DIV = 3,
    FLAP_NEG = 4,
};

enum {
    RED_SUM = 0,
    RED_MEAN = 1,
    RED_MAX = 2,
    RED_MIN = 3,
    RED_VAR = 4,
};

enum {
    ARGMIN_SUB = 0,
    ARGMAX_SUB = 1,
};

enum {
    BCAST_CONTIG = 0,
    BCAST_SCALAR_L = 1,
    BCAST_SCALAR_R = 2,
    BCAST_ROW_R = 3,       /* (M, N) op (N,) */
    BCAST_ROW_L = 4,       /* (N,) op (M, N) */
    BCAST_COL_R = 5,       /* (M, N) op (M, 1) */
    BCAST_COL_L = 6,       /* (M, 1) op (M, N) */
};

typedef struct {
    int kind;              /* FLAP_LOAD / FLAP_STORE / FLAP_BINARY / FLAP_UNARY */
    int dst_reg;           /* destination register for LOAD/BINARY/UNARY */
    int src0_reg;          /* first operand register, or -1 for c0 */
    double c0;
    int src1_reg;          /* second operand register, or -1 for c1 */
    double c1;
    int op;                /* binary/unary opcode */
    int buf_id;            /* buffer id for LOAD/STORE */
    npy_intp base_offset;  /* byte offset of the first iteration's element */
    npy_intp step_bytes;   /* byte stride per target iteration */
    int nterms;            /* residual outer-slot affine terms */
    int term_slots[MAX_FLAP_TERMS];
    npy_intp term_coeffs[MAX_FLAP_TERMS];
} FlapStep;

typedef struct {
    int target_dyn;        /* induction slot of the lowered loop */
    int start;
    int count;
    int n_regs;
    int reg_slots[MAX_FLAP_REGS];
    int n_steps;
    FlapStep steps[MAX_FLAP_STEPS];
} FlapProgram;

/* Mirror of `_fused.c`'s `raw_op_desc` ABI for direct C execution of compiled DAGs. */
typedef struct {
    int is_array;
    char *data;
    int ndim;
    const npy_intp *dims;
    const npy_intp *strides;
    double number;
} FusedRawOpDesc;

typedef int (*fused_exec_compiled_fn)(
    void *cp_ptr,
    const void *op_descs,
    int n_op_descs,
    const void *out_desc,
    npy_intp block,
    long watched,
    unsigned int *out_flags
);

/* Kinds of a scalar operand of a fused program. */
enum {
    FUSED_SCALAR_CONST = 0,
    FUSED_SCALAR_SLOT = 1,
    FUSED_SCALAR_ARRAY = 2,
};

typedef struct {
    PyObject *prog_cap;            /* strong ref to `_fused.compile_program` capsule */
    void *cp_ptr;                  /* extracted `compiled_program *` */
    fused_exec_compiled_fn exec_fn;/* extracted `fused_exec_compiled_c` */
    int n_arrays;
    int *array_bufs;               /* buf_ids for array operands */
    int n_scalars;
    int *scalar_kinds;             /* FUSED_SCALAR_* */
    int *scalar_slots;             /* scalar slot or buf_id when kind != 0 */
    double *scalar_consts;         /* constant float value when kind == 0 */
    int out_buf;
    npy_intp block;
} FusedProgSpec;

typedef struct {
    int opcode;
    int subop;             /* bcast mode / reduce kind / argmin kind / set,scatter,mask mode */
    int fast_kind;         /* FAST_* specialization selected at tape-parse time */
    int out_buf;           /* destination buf_id (or scalar_id for scalar ops) */
    int writes_buf;        /* 1 if out_buf is a buf_id, 0 if it is a scalar or dyn_ints slot or unused */
    int in_bufs[MAX_FUSED_VECS];
    int in_scalar0;        /* >= 0 to read scalars[idx], -1 to use c0 */
    int in_scalar1;        /* >= 0 to read scalars[idx], -1 to use c1 */
    int in_scalar2;        /* >= 0 to read scalars[idx], -1 to use c2 */
    double c0;
    double c1;
    ScalarVal c0v;         /* typed constants for generic ops */
    ScalarVal c1v;
    ScalarVal c2v;
    int in_typenums[3];    /* resolved loop input typenums for generic ops */
    int out_typenum;       /* resolved output typenum for generic ops */
    npy_intp n;            /* element count or M */
    npy_intp k;            /* K (matmul) or N (2D ops) */
    npy_intp m;            /* N (matmul) or col offset */
    npy_intp strides[6];   /* matmul: sA0,sA1,sB0,sB1,sC0,sC1 */
    int dyn_idx;           /* index into tape->dyn_ints[] */
    PyUFuncObject *ufunc;  /* strong ref for ufunc/matmul ops */
    int ufunc_type_idx;    /* loop index inside ufunc->functions[] */
    void *fused_fn;        /* AOT fused kernel function pointer from _fused */
    PyObject *const_bytes; /* strong ref for OP_CONST_BYTES byte payload */
    int n_vecs;
    int n_scalars;
    int idx_ndim;          /* number of axes for dynamic element op */
    int idx_nterms[MAX_DIMS];
    int idx_slots[MAX_DIMS][MAX_DIM_TERMS];
    npy_intp idx_coeffs[MAX_DIMS][MAX_DIM_TERMS];
    npy_intp idx_const[MAX_DIMS];
    int flap_index;        /* index into Tape.flaps for OP_FUSED_SCALAR_LOOP, else -1 */
    int fused_prog_idx;    /* index into Tape.fused_progs for OP_FUSED_PROGRAM, else -1 */
    int count_dyn_idx;     /* dyn_ints slot holding dynamic trip count for OP_LOOP_BEGIN/END, else -1 */
    int rotate_idx;        /* index into Tape.rotates for OP_ROTATE, else -1 */
    int temporal_idx;      /* index into Tape.temporal_stencils for OP_TEMPORAL_STENCIL, else -1 */
    int bm_op2;            /* second comparison op for OP_BM_CMP_RANGE */
    int bm_combine;        /* combine op (BM_OP_AND/OR/XOR) for OP_BM_CMP_RANGE */
    int raises_no_flag;    /* 1 if NumPy never reports a floating-point flag of this operation */
    int runs_matter;       /* 1 if the result can depend on how the elements are divided into calls of the loop */
} TapeOp;

enum {
    RET_ARRAY = 0,
    RET_FLOAT = 1,
    RET_NP_FLOAT64 = 2,
    RET_CONST = 3,
    RET_TUPLE = 4,
    RET_LIST = 5,
    RET_DICT = 6,
    RET_NP_SCALAR = 7,
    RET_DYN_INT = 8,
    RET_INPUT_ARRAY = 9,
    RET_VIEW = 10,
};

typedef struct {
    int kind;
    int slot;              /* buf_id or scalar_id */
    int base_slot;         /* root buffer id for RET_VIEW; for RET_ARRAY, >= 0 if the array is a view of a column */
    int typenum;           /* NumPy type number for RET_NP_SCALAR */
    PyObject *const_obj;   /* strong ref for RET_CONST */
    int n_children;
    int *children;         /* child indices in tape->rets[] */
    PyObject **keys;       /* strong refs for RET_DICT */
} RetNode;

/* One name of the builtins or of the numpy module that the function uses, compared by identity when
 * the dictionary has changed. */
typedef struct {
    PyObject *key;         /* strong ref to the name */
    PyObject *obj;         /* strong ref to the expected object, or NULL if the name must be absent */
} NameGuard;

typedef struct Tape {
    int refs;                  /* code entries, code cache entries and running calls that hold the tape */
    struct Tape *next_unfreed; /* link in the list of tapes waiting to be freed */
    int cacheable;
    int in_use;                /* 1 from the first guard to the end of the call: buffers and slots belong to that call */
    unsigned int err_mask;     /* FP_* categories the running call does not ignore, set by the guards */
    int n_args;
    WatchedDict *globals_wd;
    uint64_t globals_ver;
    PyObject *expected_globals; /* borrowed; valid iff globals_wd->alive */
    int n_global_guards;
    int n_helper_guards;        /* the guards of kind GG_HELPER, which are the first ones */
    GlobalGuard *global_guards;
    WatchedDict *builtins_wd;
    uint64_t builtins_ver;
    PyObject *expected_builtins;
    int has_builtin_guards;    /* 0: any change of the builtins dictionary ends the tape */
    int n_builtin_guards;
    NameGuard *builtin_guards;
    WatchedDict *numpy_wd;     /* the numpy module's dictionary, or NULL if the function reads nothing from it */
    uint64_t numpy_ver;
    int n_numpy_guards;
    NameGuard *numpy_guards;
    unsigned int silent_flags; /* FP_ flags that the trace raised while its caller ignored them */

    int n_inputs;
    InputSpec *inputs;

    int n_bufs;
    BufSpec *bufs;
    void *scratch_arena;      /* single 64-byte-aligned arena shared by BUF_SCRATCH slots */
    size_t scratch_arena_bytes;
    void **live_ptrs;      /* working pointer table during replay */
    PyArrayObject **out_arrs; /* freshly allocated outputs for BUF_OUTPUT slots */

    int n_scalars;
    ScalarVal *scalars;

    int n_dyn_ints;
    npy_intp *dyn_ints;
    unsigned char *dyn_moves_views; /* per dyn_ints slot: 1 if the address of some view depends on it */
    int n_dyn_views;
    int *dyn_views;            /* buffer ids with is_dynamic, parents first */
    int n_out_of_bounds;       /* views with out_of_bounds set */

    int n_ops;
    TapeOp *ops;

    int n_flaps;
    FlapProgram *flaps;

    int n_fused_progs;
    FusedProgSpec *fused_progs;

    int n_rotates;
    RotateSpec *rotates;

    int n_temporal_stencils;
    TemporalStencilSpec *temporal_stencils;

    int n_rets;
    int ret_root;
    RetNode *rets;
} Tape;

typedef struct CodeEntry {
    uint64_t gen;
    uint32_t calls;
    uint8_t pending_skips;
    int rejected;
    int trace_fails;
    int n_tapes;
    Tape *tapes[MAX_TAPES];
    struct CodeEntry *prev;
    struct CodeEntry *next;
} CodeEntry;

typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t traces;
    uint64_t trace_rejects;
    uint64_t fp_fallbacks;
    uint64_t runtime_fallbacks;
    uint64_t tapes_compiled;
    uint64_t tape_ops;
    uint64_t code_cache_hits;
    uint64_t globals_rebinds;
} ReplayStats;

/* ------------------------------------------------------------------------- */
/* Shared global state (defined in `_replay.c`)                              */
/* ------------------------------------------------------------------------- */

extern int replay_replay_enabled;
extern PyThreadState *replay_tracing_tstate; /* thread state that runs the trace callback, or NULL */
extern uint64_t replay_generation;
extern Py_ssize_t replay_code_extra_index;
extern PyObject *replay_trace_callback;
extern PyObject *replay_numpy_module;
extern PyUFuncObject *replay_np_matmul_ufunc;
extern int replay_np_matmul_dd_idx;
extern PyObject *replay_np_add_ufunc;
extern PyObject *replay_np_sub_ufunc;
extern PyObject *replay_np_mul_ufunc;
extern PyObject *replay_np_div_ufunc;
extern PyObject *replay_trace_aborted_sentinel;
extern int replay_warmup_calls;
extern PyObject *replay_np_extobj_cvar;
extern PyObject *replay_np_get_extobj_dict;
extern int replay_dict_watcher_id;
extern ReplayStats replay_g_stats;
extern PyObject *replay_str__held;
extern PyObject *replay_str_node;
extern PyObject *replay_str_operation;
extern PyObject *replay_str_failure;
extern PyObject *replay_str_value;
extern PyObject *replay_str__steps;
extern PyObject *replay_str__seen;
extern PyObject *replay_str_strict;
extern PyObject *replay_str_doubted;
extern PyObject *replay_str_doubtful;
extern PyObject *replay_str_exposed;
extern PyObject *replay_str_observer;
extern size_t replay_total_scratch_bytes;
extern CodeEntry *replay_live_entries;
extern const hk_pool_api *replay_pool_api;

CodeEntry *replay_code_entry_alloc(void);

/* ------------------------------------------------------------------------- */
/* CPython 3.12-3.14 PEP 523 frame shim                                      */
/* ------------------------------------------------------------------------- */

#if REPLAY_SUPPORTED

#if PY_VERSION_HEX >= 0x030E0000
static inline PyCodeObject *
frame_get_code(struct _PyInterpreterFrame *frame)
{
    _PyStackRef executable = frame->f_executable;
    if (PyStackRef_IsNull(executable) || PyStackRef_IsTaggedInt(executable)) {
        return NULL;
    }
    PyObject *obj = PyStackRef_AsPyObjectBorrow(executable);
    if (obj == NULL || !PyCode_Check(obj)) {
        return NULL;
    }
    return (PyCodeObject *)obj;
}

static inline PyObject *
frame_get_func_new_ref(struct _PyInterpreterFrame *frame)
{
    _PyStackRef func = frame->f_funcobj;
    if (PyStackRef_IsNull(func) || PyStackRef_IsTaggedInt(func)) {
        return NULL;
    }
    return PyStackRef_AsPyObjectNew(func);
}

static inline PyObject *
frame_local_get(struct _PyInterpreterFrame *frame, int idx)
{
    _PyStackRef ref = frame->localsplus[idx];
    if (PyStackRef_IsNull(ref) || PyStackRef_IsTaggedInt(ref)) {
        return NULL;
    }
    return PyStackRef_AsPyObjectBorrow(ref);
}

static inline int
frame_local_get_tagged_int(struct _PyInterpreterFrame *frame, int idx, int64_t *out)
{
    _PyStackRef ref = frame->localsplus[idx];
    if (PyStackRef_IsTaggedInt(ref)) {
        *out = (int64_t)PyStackRef_UntagInt(ref);
        return 1;
    }
    return 0;
}

static inline PyObject *
frame_local_new_ref(struct _PyInterpreterFrame *frame, int idx)
{
    _PyStackRef ref = frame->localsplus[idx];
    if (PyStackRef_IsNull(ref)) {
        return NULL;
    }
    if (PyStackRef_IsTaggedInt(ref)) {
        return PyLong_FromLongLong((long long)PyStackRef_UntagInt(ref));
    }
    return PyStackRef_AsPyObjectNew(ref);
}
#else
static inline PyCodeObject *
frame_get_code(struct _PyInterpreterFrame *frame)
{
#if PY_VERSION_HEX >= 0x030D0000
    PyObject *executable = frame->f_executable;
    if (executable == NULL || !PyCode_Check(executable)) {
        return NULL;
    }
    return (PyCodeObject *)executable;
#else
    return frame->f_code;
#endif
}

static inline PyObject *
frame_get_func_new_ref(struct _PyInterpreterFrame *frame)
{
    return Py_XNewRef(frame->f_funcobj);
}

static inline PyObject *
frame_local_get(struct _PyInterpreterFrame *frame, int idx)
{
    return frame->localsplus[idx];
}

static inline int
frame_local_get_tagged_int(struct _PyInterpreterFrame *frame, int idx, int64_t *out)
{
    (void)frame;
    (void)idx;
    (void)out;
    return 0;
}

static inline PyObject *
frame_local_new_ref(struct _PyInterpreterFrame *frame, int idx)
{
    PyObject *v = frame->localsplus[idx];
    return v == NULL ? NULL : Py_NewRef(v);
}
#endif

static inline int
frame_can_pop_fast(PyThreadState *tstate, struct _PyInterpreterFrame *frame)
{
    if (frame->owner != FRAME_OWNED_BY_THREAD || frame->frame_obj != NULL) {
        return 0;
    }
    _PyStackChunk *chunk = tstate->datastack_chunk;
    if (chunk == NULL) {
        return 0;
    }
    return (PyObject **)frame > &chunk->data[0] && (PyObject **)frame < tstate->datastack_top;
}

/* Say whether a tool of `sys.monitoring` watches this code object, or one nested in it, by itself. */
static inline int
code_is_monitored(PyCodeObject *code)
{
    _PyCoMonitoringData *mon = code->_co_monitoring;
    if (mon != NULL) {
        const uint8_t *local_tools = mon->local_monitors.tools;
        for (size_t i = 0; i < sizeof(mon->local_monitors.tools); i++) {
            if (local_tools[i] != 0) {
                return 1;
            }
        }
    }
    PyObject *consts = code->co_consts;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(consts); i++) {
        PyObject *item = PyTuple_GET_ITEM(consts, i);
        if (PyCode_Check(item) && code_is_monitored((PyCodeObject *)item)) {
            return 1;
        }
    }
    return 0;
}

static inline int
monitoring_is_active(PyThreadState *tstate, PyCodeObject *code)
{
    const uint8_t *global_tools = tstate->interp->monitors.tools;
    for (size_t i = 0; i < sizeof(tstate->interp->monitors.tools); i++) {
        if (global_tools[i] != 0) {
            return 1;
        }
    }
    return code_is_monitored(code);
}

static inline int
frame_is_instrumented(PyThreadState *tstate, PyCodeObject *code)
{
    return tstate->c_tracefunc != NULL ||
           tstate->c_profilefunc != NULL ||
           tstate->tracing != 0 ||
           monitoring_is_active(tstate, code);
}

static inline void
frame_clear_and_pop_fast(PyThreadState *tstate, struct _PyInterpreterFrame *frame)
{
#if PY_VERSION_HEX >= 0x030E0000
    _PyStackRef *sp = frame->stackpointer;
    _PyStackRef *locals = frame->localsplus;
    frame->stackpointer = locals;
    while (sp > locals) {
        sp--;
        PyStackRef_XCLOSE(*sp);
    }
    Py_CLEAR(frame->f_locals);
    PyStackRef_CLEAR(frame->f_funcobj);
    PyStackRef_CLEAR(frame->f_executable);
#elif PY_VERSION_HEX >= 0x030D0000
    int stacktop = frame->stacktop;
    frame->stacktop = 0;
    for (int i = 0; i < stacktop; i++) {
        Py_CLEAR(frame->localsplus[i]);
    }
    Py_CLEAR(frame->f_locals);
    Py_CLEAR(frame->f_funcobj);
    Py_CLEAR(frame->f_executable);
#else
    int n = frame->f_code->co_nlocalsplus;
    for (int i = 0; i < n; i++) {
        Py_CLEAR(frame->localsplus[i]);
    }
    frame->stacktop = 0;
    Py_CLEAR(frame->f_funcobj);
    Py_CLEAR(frame->f_locals);
    Py_DECREF(frame->f_code);
#endif
    tstate->datastack_top = (PyObject **)frame;
}

/* Say whether the interpreter would run a signal handler, or raise an exception that another thread has
 * sent, at a backward jump. */
static inline int
interpreter_has_event(PyThreadState *tstate)
{
#if PY_VERSION_HEX >= 0x030D0000
    uintptr_t bits = _Py_atomic_load_uintptr_relaxed(&tstate->eval_breaker);
    return (bits & (_PY_SIGNALS_PENDING_BIT | _PY_ASYNC_EXCEPTION_BIT)) != 0;
#else
    PyInterpreterState *interp = tstate->interp;
    if (!_Py_atomic_load_relaxed(&interp->ceval.eval_breaker)) {
        return 0;
    }
    return tstate->async_exc != NULL ||
           (_Py_atomic_load_relaxed(&_PyRuntime.ceval.signals_pending) && _Py_ThreadCanHandleSignals(interp));
#endif
}

#else /* !REPLAY_SUPPORTED */

struct _PyInterpreterFrame;

static inline PyObject *
frame_local_get(struct _PyInterpreterFrame *frame, int idx)
{
    (void)frame;
    (void)idx;
    return NULL;
}

static inline int
frame_local_get_tagged_int(struct _PyInterpreterFrame *frame, int idx, int64_t *out)
{
    (void)frame;
    (void)idx;
    (void)out;
    return 0;
}

#endif /* REPLAY_SUPPORTED */

/* ------------------------------------------------------------------------- */
/* Cross-TU internal entry points                                            */
/* ------------------------------------------------------------------------- */

/* _replay_kernels.c */
double replay_numpy_pairwise_sum(const double *a, npy_intp n);
PyObject *replay_make_numpy_scalar_from_slot(const ScalarVal *s, int typenum);
void replay_exec_unary_gen(BufSpec *in, BufSpec *out, PyUFuncGenericFunction fn, void *data,
                           int in_type, int out_type);
void replay_exec_binary_gen(const BufSpec *in0, const BufSpec *in1, BufSpec *out,
                            const void *s0, const void *s1, int scalar0, int scalar1,
                            PyUFuncGenericFunction fn, void *data,
                            int t0, int t1, int tout);
int replay_exec_cast_gen(const BufSpec *src, BufSpec *dst, int src_type, int dst_type);
void replay_copy_strided_same_layout(const void *src_base, void *dst_base, const BufSpec *b);
int replay_exec_with_iterator(const BufSpec *const *in, const void *const *scalar, const int *types, int nin,
                              BufSpec *out, PyUFuncGenericFunction fn, void *data);
int replay_same_memory_order(const BufSpec *a, const BufSpec *b);
void replay_copy_changed(const BufSpec *b, const void *before, const void *after, void *dst);
void replay_exec_copy_view(const BufSpec *src, BufSpec *dst);
void replay_exec_copy_strided(const BufSpec *src, BufSpec *dst);
void replay_exec_where(const BufSpec *cond, const BufSpec *x, const BufSpec *y, BufSpec *out,
                       const void *sx, const void *sy, int scalar_x, int scalar_y, int out_type);
void replay_exec_ternary_gen(const BufSpec *in0, const BufSpec *in1, const BufSpec *in2, BufSpec *out,
                             const void *s0, const void *s1, const void *s2,
                             int scalar0, int scalar1, int scalar2,
                             PyUFuncGenericFunction fn, void *data,
                             int t0, int t1, int t2, int tout);
void replay_exec_fill_view(BufSpec *dst, const void *scalar_bytes, int itemsize);
void replay_exec_mask_set_scalar(const BufSpec *mask, BufSpec *dst, const void *scalar_bytes, int itemsize);
int replay_exec_mask_ufunc_scalar(const BufSpec *mask, BufSpec *dst, const void *scalar_bytes,
                                   PyUFuncGenericFunction fn, void *data, int dst_type);
int replay_exec_take_axis(const BufSpec *src, const BufSpec *idx, BufSpec *out, int axis);
int replay_exec_gather_2d(const BufSpec *src, const BufSpec *row_idx, const BufSpec *col_idx, BufSpec *out);
static inline npy_intp
buf_active_nelems(const Tape *t, const BufSpec *b)
{
    if (b->len_dyn_idx < 0) {
        return b->nelems;
    }
    if (b->len_dyn_idx >= t->n_dyn_ints) {
        return -1;
    }
    npy_intp cur = t->dyn_ints[b->len_dyn_idx];
    if (cur < 0 || cur > b->nelems) {
        return -1;
    }
    return cur;
}

int replay_exec_scatter_axis(const BufSpec *idx, const BufSpec *val, BufSpec *dst,
                             const void *scalar_bytes, int is_scalar);
int replay_exec_scatter_2d(const BufSpec *row_idx, const BufSpec *col_idx, const BufSpec *val,
                           BufSpec *dst, const void *scalar_bytes, int is_scalar, npy_intp L);
int replay_exec_bm_scatter_2d(const uint64_t *mask, const BufSpec *row_src, const BufSpec *col_src,
                              const BufSpec *val_src, BufSpec *dst, const void *scalar_bytes,
                              int is_scalar, npy_intp n);
void replay_exec_mgrid_2d(int64_t *dst, npy_intp rows, npy_intp cols, int axis,
                          int64_t start, int64_t step);
int replay_exec_reduce_dyn_all(const Tape *t, const TapeOp *op, const BufSpec *in0,
                               ScalarVal *out_scalar);
void replay_exec_matmul_gen(BufSpec *a, BufSpec *b, BufSpec *c, PyUFuncGenericFunction fn, void *data);
int replay_exec_reduce_last(BufSpec *in, BufSpec *out, int subop, int typenum, npy_intp rowlen);
int replay_argmin_all_c_order(const BufSpec *in, int subop, int typenum, npy_intp *out_idx);
int replay_exec_reduce_gen(const BufSpec *in, const BufSpec *where_buf, BufSpec *out,
                           int subop, int flags, int axis_mask, int in_typenum, int acc_typenum,
                           const unsigned char *init_bytes, PyUFuncGenericFunction fn, void *data);
int replay_exec_argmin_gen(const BufSpec *in, BufSpec *out, int subop, int typenum, int axis, int keepdims);
void replay_mask_zero_le_restrict(double * restrict dst, const double * restrict cond,
                                  npy_intp n, double thr, double rep);
void replay_clip_inplace_vec(double * restrict dst, npy_intp n, double lo, double hi);
void replay_outer_product_k1(const double * restrict a, const double * restrict b,
                             double * restrict c, npy_intp M, npy_intp N, double zero);
void replay_outer_add_k1(const double * restrict a, const double * restrict b,
                         double * restrict acc, npy_intp M, npy_intp N, double zero);
void replay_sum_axis0_vec(const double * restrict a, double * restrict out, npy_intp M, npy_intp N);
void replay_bcast_row_r_add(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N);
void replay_bcast_col_r_sub(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N);
void replay_bcast_col_r_div(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N);
void replay_dispatch_fused_elem(void *fn, int n_vecs, int n_scalars,
                                const double *v0, const double *v1, const double *v2, const double *v3,
                                double *out, size_t n, double s0, double s1);
void replay_dispatch_fused_elem_f32(void *fn, int n_vecs, int n_scalars,
                                    const float *v0, const float *v1, const float *v2, const float *v3,
                                    float *out, size_t n, float s0, float s1);
double replay_dispatch_fused_reduce(void *fn, int n_vecs, int n_scalars,
                                    const double *v0, const double *v1, size_t n, double s0);
int replay_exec_fused_scalar_loop(Tape *t, const FlapProgram *p, void **ptrs);
int replay_find_ufunc_dd_loop(PyUFuncObject *u, int nin);
int replay_find_ufunc_typed_loop(PyUFuncObject *u, const int *in_types, int out_type, int nin);

/* _replay_exec.c */
/* Results of replay_tape_check_guards. */
enum {
    GUARDS_FAILED = 0,         /* the call does not match the tape */
    GUARDS_PASSED = 1,         /* the tape is reserved for this call; replay_tape_execute must follow */
    GUARDS_BUSY = 2,           /* another call is running the tape */
};
int replay_tape_check_guards(Tape *t, struct _PyInterpreterFrame *frame, PyObject *f_globals, PyObject *f_builtins);
int replay_tape_execute(Tape *t, PyObject **out_result);

/* _replay_parse.c */
unsigned int replay_current_err_mask(void);
void replay_clear_err_cache(void);
void replay_watched_dict_decref(WatchedDict *wd);
WatchedDict *replay_watch_dict_acquire(PyObject *dict);
#if REPLAY_SUPPORTED
int replay_dict_watch_callback(PyDict_WatchEvent event, PyObject *dict, PyObject *key, PyObject *new_value);
#endif
void replay_tape_free(Tape *t);
void replay_tape_incref(Tape *t);
void replay_tape_decref(Tape *t);
void replay_tape_frees_hold(void);
void replay_tape_frees_release(void);
int replay_name_guards_match(const NameGuard *guards, int n, PyObject *dict);
int replay_builtin_guards_match(const Tape *t, PyObject *builtins);
int replay_tape_is_dead(const Tape *t);
void replay_code_entry_clear_tapes(CodeEntry *e);
void replay_code_entry_free(void *ptr);
PyObject *replay_py_register_tape(PyObject *self, PyObject *args);
PyObject *replay_py_reject_code(PyObject *self, PyObject *args);
PyObject *replay_py_make_view(PyObject *self, PyObject *args);

/* _replay_cache.c */
CodeKey *replay_code_key_build(PyCodeObject *code);
void replay_code_key_free(CodeKey *k);
int replay_code_key_equal(const CodeKey *a, const CodeKey *b);
int replay_is_immutable_primitive(PyObject *obj, int depth);
int replay_primitive_equal(PyObject *a, PyObject *b, int depth);
int replay_helper_snapshot_matches(const GlobalGuard *g, PyObject *cur, PyObject *f_globals, PyObject *f_builtins);
int replay_helper_note_seen(GlobalGuard *g, PyObject *cur);
int replay_helper_is_as_seen(GlobalGuard *g, PyObject *f_globals, PyObject *f_builtins);
size_t replay_cache_size(void);
void replay_cache_insert(PyCodeObject *code, Tape *t);
int replay_cache_attach(PyCodeObject *code, CodeEntry *entry);
void replay_cache_clear(void);

#endif /* HOTKERNELS_REPLAY_INTERNAL_H */
