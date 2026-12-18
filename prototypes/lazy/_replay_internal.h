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

#define MAX_TAPES 4
#define MAX_ARGS 16
#define MAX_DIMS 4
#define MAX_FUSED_VECS 4
#define MAX_FUSED_SCALARS 2
#define WARMUP_CALLS 2
#define MAX_TRACE_FAILS 2
#define SCRATCH_ALIGN 64
#define PW_BLOCKSIZE 128

/* Normalized 4-bit FP exception mask matching ARM64 FPSR bits 0..3. */
#define FP_INVALID   0x1U
#define FP_DIVBYZERO 0x2U
#define FP_OVERFLOW  0x4U
#define FP_UNDERFLOW 0x8U
#define FP_ALL       0xFU

/* Permanent sentinel stored in PyCodeObject extra slot for ineligible code. */
#define REJECTED_SENTINEL ((void *)(uintptr_t)1)
#define WATCH_TOMBSTONE ((PyObject *)(uintptr_t)1)

#define MAX_DIM_TERMS 4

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
    PyObject *key;    /* NULL = empty, TOMBSTONE = deleted */
    WatchedDict *val;
} WatchSlot;

enum {
    BUF_INPUT = 0,
    BUF_SCRATCH = 1,
    BUF_OUTPUT = 2,
    BUF_VIEW = 3,
    BUF_UNUSED = 4,
};

typedef struct {
    int typenum;
    union {
        double d;
        float f;
        struct { double re; double im; } z;
        int64_t i;
        npy_bool b;
    } u;
} ScalarVal;

static inline int
dtype_itemsize(int typenum)
{
    switch (typenum) {
    case NPY_BOOL: return 1;
    case NPY_FLOAT: return 4;
    case NPY_DOUBLE: return 8;
    case NPY_CDOUBLE: return 16;
    case NPY_INT64: return 8;
    default: return 8;
    }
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
    case NPY_DOUBLE: return s->u.d;
    case NPY_FLOAT: return (double)s->u.f;
    case NPY_INT64: return (double)s->u.i;
    case NPY_BOOL: return s->u.b ? 1.0 : 0.0;
    case NPY_CDOUBLE: return s->u.z.re;
    default: return 0.0;
    }
}

static inline void
scalar_to_bytes(const ScalarVal *src, int typenum, void *dst)
{
    memset(dst, 0, (size_t)dtype_itemsize(typenum));
    if (src->typenum == typenum) {
        memcpy(dst, &src->u, (size_t)dtype_itemsize(typenum));
        return;
    }
    double re = scalar_as_double(src);
    double im = (src->typenum == NPY_CDOUBLE) ? src->u.z.im : 0.0;
    switch (typenum) {
    case NPY_DOUBLE: { double d = re; memcpy(dst, &d, sizeof(d)); break; }
    case NPY_FLOAT: { float f = (float)re; memcpy(dst, &f, sizeof(f)); break; }
    case NPY_INT64: { int64_t i = (int64_t)re; memcpy(dst, &i, sizeof(i)); break; }
    case NPY_BOOL: { npy_bool b = (src->typenum == NPY_CDOUBLE) ? (re != 0.0 || im != 0.0) : (re != 0.0); memcpy(dst, &b, sizeof(b)); break; }
    case NPY_CDOUBLE: { double z[2] = {re, im}; memcpy(dst, z, sizeof(z)); break; }
    default: break;
    }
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
    void *base_ptr;        /* working pointer during tape_execute */
    int parent;            /* parent buffer id for BUF_VIEW, else -1 */
    npy_intp offset;       /* byte offset from parent pointer for BUF_VIEW */
    int mutated;           /* 1 if this BUF_INPUT root is transactionally shadowed */
    void *shadow_ptr;      /* transient shadow allocation during one tape_execute */
    void *orig_ptr;        /* caller's data pointer saved for commit during one execution */
    int dyn_nterms;        /* dynamic offset terms for a loop-dependent BUF_VIEW */
    int dyn_slots[MAX_DIM_TERMS];
    npy_intp dyn_coeffs[MAX_DIM_TERMS];
} BufSpec;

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
};

typedef struct {
    int kind;
    int arg_idx;
    int buf_id;            /* target buffer slot for array inputs */
    int typenum;           /* NPY_DOUBLE / NPY_INT64 */
    int ndim;
    npy_intp dims[MAX_DIMS];
    npy_intp strides[MAX_DIMS];
    PyObject *key;         /* strong ref to str key for dict/global lookup */
    /* For IN_DICT_FAST: fast pointer+version check avoids dict lookups. */
    WatchedDict *dict_wd;
    uint64_t dict_ver;
    PyObject *cached_dict; /* borrowed; valid iff dict_wd->alive */
    int dict_fast_idx;     /* index into InputSpec of associated IN_DICT_FAST, or -1 */
    PyArrayObject *cached_arr; /* borrowed when fast dict matches */
    PyArrayObject *cur_arr;    /* borrowed pointer for the current call only (for RET_INPUT_ARRAY) */
    /* For IN_INT_LIST: */
    int list_len;
    int dyn_offset;
    npy_intp *dyn_bounds;  /* array of length list_len; 0 means unchecked */
    /* For IN_SCALAR_INT / IN_SCALAR_FLOAT: */
    int64_t expected_int;
    uint64_t expected_float_bits;
    /* For IN_MODULE: strong ref to the exact module object passed at trace time. */
    PyObject *expected_module;
    /* For IN_LAZY_ARRAY: cached LazyArray/_Cell type objects and strong ref to last extracted array. */
    PyObject *lazy_array_type;
    PyObject *lazy_cell_type;
    PyObject *cached_owned;
} InputSpec;

enum {
    OP_MATMUL = 0,
    OP_UFUNC_UNARY = 1,
    OP_UFUNC_BINARY = 2,
    OP_FUSED_ELEM = 3,
    OP_FUSED_REDUCE = 4,
    OP_SUM_ALL = 5,
    OP_MEAN_ALL = 6,
    OP_SUM_AXIS0 = 7,
    OP_SUM_AXIS1 = 8,
    OP_MAX_AXIS1 = 9,
    OP_COPY = 10,
    OP_ZEROS = 11,
    OP_SET_DYN_IDX_CONST = 12,
    OP_ADD_DYN_IDX_CONST = 13,
    OP_GET_DYN_IDX_SCALAR = 14,
    OP_GATHER_2D_ARANGE = 15,
    OP_SCATTER_ADD_2D_ARANGE = 16,
    OP_MASK_ZERO_LE = 17,
    OP_CLIP_INPLACE = 18,
    OP_SCALAR_UNARY = 19,
    OP_SCALAR_BINARY = 20,
    OP_BUF_TO_SCALAR = 21,
    OP_OUTER_ADD_K1 = 22,
    OP_UFUNC_UNARY_GEN = 23,
    OP_UFUNC_BINARY_GEN = 24,
    OP_MATMUL_GEN = 25,
    OP_REDUCE_LAST = 26,
    OP_ARGMIN_LAST = 27,
    OP_COPY_STRIDED = 28,
    OP_CONST_BYTES = 29,
    OP_SET_DYN_IDX_SCALAR = 30,
    OP_CAST_GEN = 31,
    OP_SET_STATIC_IDX_SCALAR = 32,
    OP_UFUNC_SCALAR_GEN = 33,
    OP_GET_DYN_ELEM = 34,
    OP_SET_DYN_ELEM = 35,
    OP_SET_DYN_CONST = 36,
    OP_LOOP_BEGIN = 37,
    OP_LOOP_END = 38,
    OP_COPY_VIEW = 39,
    OP_FUSED_SCALAR_LOOP = 40,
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

enum {
    SUNARY_NEG = 0,
    SUNARY_LOG = 1,
    SUNARY_EXP = 2,
    SUNARY_SQRT = 3,
    SUNARY_TANH = 4,
};

enum {
    SBIN_ADD = 0,
    SBIN_SUB = 1,
    SBIN_MUL = 2,
    SBIN_DIV = 3,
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

typedef struct {
    int opcode;
    int subop;             /* bcast mode or scalar op kind */
    int out_buf;           /* destination buf_id (or scalar_id for scalar ops) */
    int in_bufs[MAX_FUSED_VECS];
    int in_scalar0;        /* >= 0 to read scalars[idx], -1 to use c0 */
    int in_scalar1;        /* >= 0 to read scalars[idx], -1 to use c1 */
    double c0;
    double c1;
    ScalarVal c0v;         /* typed constants for generic ops */
    ScalarVal c1v;
    int in_typenums[2];    /* resolved loop input typenums for generic ops */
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
};

typedef struct {
    int kind;
    int slot;              /* buf_id or scalar_id */
    int typenum;           /* NumPy type number for RET_NP_SCALAR */
    PyObject *const_obj;   /* strong ref for RET_CONST */
    int n_children;
    int *children;         /* child indices in tape->rets[] */
    PyObject **keys;       /* strong refs for RET_DICT */
} RetNode;

typedef struct Tape {
    int n_args;
    WatchedDict *globals_wd;
    uint64_t globals_ver;
    PyObject *expected_globals; /* borrowed; valid iff globals_wd->alive */
    int n_global_guards;
    PyObject **global_guard_keys; /* strong refs to str keys */
    PyObject **global_guard_vals; /* strong refs to expected values, or NULL if must be absent */
    WatchedDict *builtins_wd;
    uint64_t builtins_ver;
    PyObject *expected_builtins;

    int n_inputs;
    InputSpec *inputs;

    int n_bufs;
    BufSpec *bufs;
    void **live_ptrs;      /* working pointer table during replay */
    PyArrayObject **out_arrs; /* freshly allocated outputs for BUF_OUTPUT slots */

    int n_scalars;
    ScalarVal *scalars;

    int n_dyn_ints;
    npy_intp *dyn_ints;

    int n_ops;
    TapeOp *ops;

    int n_flaps;
    FlapProgram *flaps;

    int n_rets;
    int ret_root;
    RetNode *rets;
} Tape;

typedef struct CodeEntry {
    uint64_t gen;
    uint32_t calls;
    int rejected;
    int trace_fails;
    int n_tapes;
    Tape *tapes[MAX_TAPES];
    PyObject *outer_runner;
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
} ReplayStats;

/* ------------------------------------------------------------------------- */
/* Shared global state (defined in `_replay.c`)                              */
/* ------------------------------------------------------------------------- */

extern int replay_replay_enabled;
extern int replay_in_trace;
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

static inline int
monitoring_is_active(PyThreadState *tstate, PyCodeObject *code)
{
    const uint8_t *global_tools = tstate->interp->monitors.tools;
    for (size_t i = 0; i < sizeof(tstate->interp->monitors.tools); i++) {
        if (global_tools[i] != 0) {
            return 1;
        }
    }
    _PyCoMonitoringData *mon = code->_co_monitoring;
    if (mon != NULL) {
        const uint8_t *local_tools = mon->local_monitors.tools;
        for (size_t i = 0; i < sizeof(mon->local_monitors.tools); i++) {
            if (local_tools[i] != 0) {
                return 1;
            }
        }
    }
    return 0;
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
void replay_exec_cast_gen(const BufSpec *src, BufSpec *dst, int src_type, int dst_type);
void replay_exec_copy_view(const BufSpec *src, BufSpec *dst);
void replay_exec_copy_strided(const BufSpec *src, BufSpec *dst);
void replay_exec_matmul_gen(BufSpec *a, BufSpec *b, BufSpec *c, PyUFuncGenericFunction fn, void *data);
int replay_exec_reduce_last(BufSpec *in, BufSpec *out, int subop, int typenum, npy_intp rowlen);
int replay_exec_argmin_last(BufSpec *in, npy_intp *dyn_ints, int dyn_idx, int subop, int typenum);
void replay_mask_zero_le_restrict(double * restrict dst, const double * restrict cond,
                                  npy_intp n, double thr, double rep);
void replay_clip_inplace_vec(double * restrict dst, npy_intp n, double lo, double hi);
void replay_outer_product_k1(const double * restrict a, const double * restrict b,
                             double * restrict c, npy_intp M, npy_intp N);
void replay_outer_add_k1(const double * restrict a, const double * restrict b,
                         double * restrict acc, npy_intp M, npy_intp N);
void replay_sum_axis0_vec(const double * restrict a, double * restrict out, npy_intp M, npy_intp N);
void replay_bcast_row_r_add(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N);
void replay_bcast_col_r_sub(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N);
void replay_bcast_col_r_div(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N);
void replay_dispatch_fused_elem(void *fn, int n_vecs, int n_scalars,
                                const double *v0, const double *v1, const double *v2, const double *v3,
                                double *out, size_t n, double s0, double s1);
double replay_dispatch_fused_reduce(void *fn, int n_vecs, int n_scalars,
                                    const double *v0, const double *v1, size_t n, double s0);
int replay_exec_fused_scalar_loop(Tape *t, const TapeOp *op, void **ptrs);
int replay_find_ufunc_dd_loop(PyUFuncObject *u, int nin);
int replay_find_ufunc_typed_loop(PyUFuncObject *u, const int *in_types, int out_type, int nin);

/* _replay_exec.c */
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
void replay_code_entry_clear_tapes(CodeEntry *e);
void replay_code_entry_free(void *ptr);
PyObject *replay_py_register_tape(PyObject *self, PyObject *args);
PyObject *replay_py_reject_code(PyObject *self, PyObject *args);

#endif /* HOTKERNELS_REPLAY_INTERNAL_H */
