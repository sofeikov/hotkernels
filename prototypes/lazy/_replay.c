/* Zero-friction PEP 523 straight-line tape replay for small/medium NumPy functions.
 *
 * Targets CPython 3.12, 3.13 and 3.14 GIL builds and NumPy 2.x.
 * See docs/lazy-pep523-replay-design.md and issues #511, #528.
 *
 * Architecture:
 *   1. PEP 523 frame evaluation hook (`_PyInterpreterState_SetEvalFrameFunc`) intercepts
 *      Python function entries with ~6 ns cold-path overhead on rejected functions.
 *   2. Per-PyCodeObject state stored in `PyUnstable_Code_GetExtra` counts calls and
 *      holds up to MAX_TAPES shape-specialized compiled C tapes.
 *   3. `PyDict_Watch` (PEP 699) tracks modifications to watched `f_globals`, `f_builtins`,
 *      and `dict`-of-array argument containers in O(1) via monotonic version counters.
 *   4. Each Tape holds pre-allocated 64-byte-aligned scratch buffers and a flat array of
 *      TapeOp instructions calling NumPy's own ufunc/matmul inner loops, existing AOT fused
 *      kernels from `_fused.c`, and bit-exact C reduction/indexing loops.
 *   5. Execution is strictly transactional: input and global arrays are never mutated,
 *      and if any active `np.errstate` floating-point exception flag fires during replay,
 *      allocated outputs are discarded and the frame falls back to `_PyEval_EvalFrameDefault`.
 */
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
/* NumPy errstate active mask cache                                          */
/* ------------------------------------------------------------------------- */

static PyObject *np_extobj_cvar = NULL;    /* numpy._core._ufunc_config._extobj_contextvar */
static PyObject *np_get_extobj_dict = NULL; /* numpy._core._multiarray_umath._get_extobj_dict */
static PyObject *cached_extobj = NULL;     /* last seen capsule from _extobj_contextvar */
static unsigned int cached_err_mask = FP_INVALID | FP_DIVBYZERO | FP_OVERFLOW;

static unsigned int
refresh_err_mask(PyObject *cur_capsule)
{
    unsigned int mask = FP_ALL; /* conservative fallback */
    if (np_get_extobj_dict != NULL) {
        PyObject *d = PyObject_CallNoArgs(np_get_extobj_dict);
        if (d != NULL && PyDict_Check(d)) {
            mask = 0;
            static const char *const keys[4] = {"invalid", "divide", "over", "under"};
            static const unsigned int bits[4] = {FP_INVALID, FP_DIVBYZERO, FP_OVERFLOW, FP_UNDERFLOW};
            for (int i = 0; i < 4; i++) {
                PyObject *v = PyDict_GetItemString(d, keys[i]);
                if (v == NULL || !PyUnicode_Check(v) || PyUnicode_CompareWithASCIIString(v, "ignore") != 0) {
                    mask |= bits[i];
                }
            }
        } else {
            PyErr_Clear();
        }
        Py_XDECREF(d);
    }
    Py_XSETREF(cached_extobj, Py_XNewRef(cur_capsule));
    cached_err_mask = mask;
    return mask;
}

static inline unsigned int
current_err_mask(void)
{
    if (np_extobj_cvar == NULL) {
        return FP_ALL;
    }
    PyObject *cur = NULL;
    if (PyContextVar_Get(np_extobj_cvar, NULL, &cur) < 0) {
        PyErr_Clear();
        return FP_ALL;
    }
    if (cur == cached_extobj && cur != NULL) {
        Py_DECREF(cur);
        return cached_err_mask;
    }
    unsigned int m = refresh_err_mask(cur);
    Py_XDECREF(cur);
    return m;
}

/* ------------------------------------------------------------------------- */
/* PyDict_Watch version tracking (O(1) guard checks)                         */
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

#define WATCH_TOMBSTONE ((PyObject *)(uintptr_t)1)

static WatchSlot *watch_table = NULL;
static size_t watch_cap = 0;
static size_t watch_used = 0;
static int dict_watcher_id = -1;

static inline size_t
ptr_hash(const void *p)
{
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)x;
}

static void
watched_dict_decref(WatchedDict *wd)
{
    if (wd != NULL && --wd->refs == 0) {
        free(wd);
    }
}

static int
watch_table_grow(void)
{
    size_t new_cap = watch_cap ? watch_cap * 2 : 64;
    WatchSlot *nt = (WatchSlot *)calloc(new_cap, sizeof(WatchSlot));
    if (nt == NULL) {
        return -1;
    }
    size_t mask = new_cap - 1;
    size_t live = 0;
    for (size_t i = 0; i < watch_cap; i++) {
        PyObject *k = watch_table[i].key;
        if (k != NULL && k != WATCH_TOMBSTONE) {
            size_t idx = ptr_hash(k) & mask;
            while (nt[idx].key != NULL) {
                idx = (idx + 1) & mask;
            }
            nt[idx] = watch_table[i];
            live++;
        }
    }
    free(watch_table);
    watch_table = nt;
    watch_cap = new_cap;
    watch_used = live;
    return 0;
}

static WatchedDict *
watch_table_find(PyObject *dict)
{
    if (watch_cap == 0) {
        return NULL;
    }
    size_t mask = watch_cap - 1;
    size_t idx = ptr_hash(dict) & mask;
    for (;;) {
        PyObject *k = watch_table[idx].key;
        if (k == NULL) {
            return NULL;
        }
        if (k == dict) {
            return watch_table[idx].val;
        }
        idx = (idx + 1) & mask;
    }
}

static WatchedDict *
watch_dict_acquire(PyObject *dict)
{
    if (dict == NULL || !PyDict_Check(dict) || dict_watcher_id < 0) {
        return NULL;
    }
    WatchedDict *existing = watch_table_find(dict);
    if (existing != NULL) {
        existing->refs++;
        return existing;
    }
    if (watch_cap == 0 || (watch_used + 1) * 2 >= watch_cap) {
        if (watch_table_grow() < 0) {
            return NULL;
        }
    }
#if REPLAY_SUPPORTED
    if (PyDict_Watch(dict_watcher_id, dict) < 0) {
        PyErr_Clear();
        return NULL;
    }
#endif
    WatchedDict *wd = (WatchedDict *)malloc(sizeof(WatchedDict));
    if (wd == NULL) {
        return NULL;
    }
    wd->dict = dict;
    wd->ver = 1;
    wd->alive = 1;
    wd->refs = 2; /* 1 for table, 1 for caller */

    size_t mask = watch_cap - 1;
    size_t idx = ptr_hash(dict) & mask;
    while (watch_table[idx].key != NULL && watch_table[idx].key != WATCH_TOMBSTONE) {
        idx = (idx + 1) & mask;
    }
    if (watch_table[idx].key == NULL) {
        watch_used++;
    }
    watch_table[idx].key = dict;
    watch_table[idx].val = wd;
    return wd;
}

#if REPLAY_SUPPORTED
static int
dict_watch_callback(PyDict_WatchEvent event, PyObject *dict, PyObject *key, PyObject *new_value)
{
    (void)key;
    (void)new_value;
    if (watch_cap == 0) {
        return 0;
    }
    size_t mask = watch_cap - 1;
    size_t idx = ptr_hash(dict) & mask;
    for (;;) {
        PyObject *k = watch_table[idx].key;
        if (k == NULL) {
            return 0;
        }
        if (k == dict) {
            WatchedDict *wd = watch_table[idx].val;
            wd->ver++;
            if (event == PyDict_EVENT_DEALLOCATED) {
                wd->alive = 0;
                wd->dict = NULL;
                watch_table[idx].key = WATCH_TOMBSTONE;
                watch_table[idx].val = NULL;
                watched_dict_decref(wd);
            }
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}
#endif

/* ------------------------------------------------------------------------- */
/* Tape IR data structures                                                   */
/* ------------------------------------------------------------------------- */

enum {
    BUF_INPUT = 0,
    BUF_SCRATCH = 1,
    BUF_OUTPUT = 2,
    BUF_VIEW = 3,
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

static int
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

static void
scalar_set_double(ScalarVal *s, double v)
{
    memset(s, 0, sizeof(*s));
    s->typenum = NPY_DOUBLE;
    s->u.d = v;
}

#define MAX_DIM_TERMS 4

typedef struct {
    int kind;              /* BUF_INPUT / BUF_SCRATCH / BUF_OUTPUT / BUF_VIEW */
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
    IN_LAZY_ARRAY = 9,     /* LazyArray leaf or ndarray extracted by Python callback */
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
    /* For IN_LAZY_ARRAY: callback extracting the concrete ndarray, and a strong ref to the last one. */
    PyObject *extract;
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

/* Fused scalar dependent-loop program limits and step kinds. */
#define MAX_FLAP_STEPS 48
#define MAX_FLAP_REGS 32
#define MAX_FLAP_TERMS 8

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
} CodeEntry;

/* ------------------------------------------------------------------------- */
/* Global state & statistics                                                 */
/* ------------------------------------------------------------------------- */

static int replay_enabled = 0;
static int in_trace = 0;
static uint64_t replay_generation = 1;
static Py_ssize_t code_extra_index = -1;
static PyObject *trace_callback = NULL;
static PyObject *numpy_module = NULL;
static PyUFuncObject *np_matmul_ufunc = NULL;
static int np_matmul_dd_idx = -1;
static PyObject *np_add_ufunc = NULL;
static PyObject *np_sub_ufunc = NULL;
static PyObject *np_mul_ufunc = NULL;
static PyObject *np_div_ufunc = NULL;
static PyObject *trace_aborted_sentinel = NULL;
static int warmup_calls = WARMUP_CALLS;

#if REPLAY_SUPPORTED
static _PyFrameEvalFunction prev_eval_frame = NULL;
#endif

static struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t traces;
    uint64_t trace_rejects;
    uint64_t fp_fallbacks;
    uint64_t runtime_fallbacks;
    uint64_t tapes_compiled;
    uint64_t tape_ops;
} g_stats;

/* ------------------------------------------------------------------------- */
/* CPython 3.12–3.14 PEP 523 frame shim (isolated for portability)           */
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
/* Tape teardown                                                             */
/* ------------------------------------------------------------------------- */

static void
tape_free(Tape *t)
{
    if (t == NULL) {
        return;
    }
    watched_dict_decref(t->globals_wd);
    watched_dict_decref(t->builtins_wd);
    if (t->global_guard_keys != NULL) {
        for (int i = 0; i < t->n_global_guards; i++) {
            Py_XDECREF(t->global_guard_keys[i]);
            Py_XDECREF(t->global_guard_vals[i]);
        }
        free(t->global_guard_keys);
        free(t->global_guard_vals);
    }
    for (int i = 0; i < t->n_inputs; i++) {
        Py_XDECREF(t->inputs[i].key);
        Py_XDECREF(t->inputs[i].expected_module);
        Py_XDECREF(t->inputs[i].extract);
        Py_XDECREF(t->inputs[i].cached_owned);
        watched_dict_decref(t->inputs[i].dict_wd);
        free(t->inputs[i].dyn_bounds);
    }
    free(t->inputs);
    for (int i = 0; i < t->n_bufs; i++) {
        free(t->bufs[i].scratch_ptr);
    }
    free(t->bufs);
    free(t->live_ptrs);
    free(t->out_arrs);
    free(t->scalars);
    free(t->dyn_ints);
    free(t->flaps);
    for (int i = 0; i < t->n_ops; i++) {
        Py_XDECREF((PyObject *)t->ops[i].ufunc);
        Py_XDECREF(t->ops[i].const_bytes);
    }
    free(t->ops);
    for (int i = 0; i < t->n_rets; i++) {
        Py_XDECREF(t->rets[i].const_obj);
        free(t->rets[i].children);
        if (t->rets[i].keys != NULL) {
            for (int j = 0; j < t->rets[i].n_children; j++) {
                Py_XDECREF(t->rets[i].keys[j]);
            }
            free(t->rets[i].keys);
        }
    }
    free(t->rets);
    free(t);
}

static void
code_entry_clear_tapes(CodeEntry *e)
{
    for (int i = 0; i < e->n_tapes; i++) {
        tape_free(e->tapes[i]);
        e->tapes[i] = NULL;
    }
    e->n_tapes = 0;
}

static void
code_entry_free(void *ptr)
{
    if (ptr == NULL || ptr == REJECTED_SENTINEL) {
        return;
    }
    CodeEntry *e = (CodeEntry *)ptr;
    code_entry_clear_tapes(e);
    free(e);
}

/* ------------------------------------------------------------------------- */
/* Bit-exact NumPy pairwise sum and fused kernel dispatch                    */
/* ------------------------------------------------------------------------- */

/* Matches NumPy's `pairwise_sum_DOUBLE` (PW_BLOCKSIZE=128, 8-lane leaf). */
static double
numpy_pairwise_sum_raw(const double *a, npy_intp n)
{
    if (n < 8) {
        double s = 0.0;
        for (npy_intp i = 0; i < n; i++) {
            s += a[i];
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        double r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
        double r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            r0 += a[i + 0];
            r1 += a[i + 1];
            r2 += a[i + 2];
            r3 += a[i + 3];
            r4 += a[i + 4];
            r5 += a[i + 5];
            r6 += a[i + 6];
            r7 += a[i + 7];
        }
        double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; i++) {
            res += a[i];
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_raw(a, m) + numpy_pairwise_sum_raw(a + m, n - m);
}

static inline double
numpy_pairwise_sum(const double *a, npy_intp n)
{
    /* Adding 0.0 matches NumPy's identity init so sum([-0.0, ...]) -> +0.0. */
    return 0.0 + numpy_pairwise_sum_raw(a, n);
}


/* ------------------------------------------------------------------------- */
/* Typed generic operations (float32, complex128, bool, strided views)        */
/* ------------------------------------------------------------------------- */

static float
numpy_pairwise_sum_f32_raw(const float *a, npy_intp n)
{
    if (n < 8) {
        float s = 0.0f;
        for (npy_intp i = 0; i < n; i++) {
            s += a[i];
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        float r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
        float r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            r0 += a[i + 0];
            r1 += a[i + 1];
            r2 += a[i + 2];
            r3 += a[i + 3];
            r4 += a[i + 4];
            r5 += a[i + 5];
            r6 += a[i + 6];
            r7 += a[i + 7];
        }
        float res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; i++) {
            res += a[i];
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_f32_raw(a, m) + numpy_pairwise_sum_f32_raw(a + m, n - m);
}

static inline float
numpy_pairwise_sum_f32(const float *a, npy_intp n)
{
    return 0.0f + numpy_pairwise_sum_f32_raw(a, n);
}

static float
numpy_pairwise_sum_dev2_f32_raw(const float *a, npy_intp n, float mean)
{
    if (n < 8) {
        float s = 0.0f;
        for (npy_intp i = 0; i < n; i++) {
            float d = a[i] - mean;
            s += d * d;
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        float r[8];
        for (int k = 0; k < 8; k++) {
            float d = a[k] - mean;
            r[k] = d * d;
        }
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; k++) {
                float d = a[i + k] - mean;
                r[k] += d * d;
            }
        }
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            float d = a[i] - mean;
            res += d * d;
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_dev2_f32_raw(a, m, mean) +
           numpy_pairwise_sum_dev2_f32_raw(a + m, n - m, mean);
}

static double
numpy_pairwise_sum_dev2_d64_raw(const double *a, npy_intp n, double mean)
{
    if (n < 8) {
        double s = 0.0;
        for (npy_intp i = 0; i < n; i++) {
            double d = a[i] - mean;
            s += d * d;
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        double r[8];
        for (int k = 0; k < 8; k++) {
            double d = a[k] - mean;
            r[k] = d * d;
        }
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; k++) {
                double d = a[i + k] - mean;
                r[k] += d * d;
            }
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            double d = a[i] - mean;
            res += d * d;
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_dev2_d64_raw(a, m, mean) +
           numpy_pairwise_sum_dev2_d64_raw(a + m, n - m, mean);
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

static PyObject *
make_numpy_scalar_from_slot(const ScalarVal *s, int typenum)
{
    PyArray_Descr *descr = PyArray_DescrFromType(typenum);
    if (descr == NULL) {
        return NULL;
    }
    unsigned char buf[16];
    memset(buf, 0, sizeof(buf));
    scalar_to_bytes(s, typenum, buf);
    PyObject *out = PyArray_Scalar(buf, descr, NULL);
    Py_DECREF(descr);
    return out;
}

static void
aligned_strides(const BufSpec *in, const BufSpec *out, npy_intp *strides)
{
    int shift = out->ndim - in->ndim;
    for (int d = 0; d < out->ndim; d++) {
        int ia = d - shift;
        if (ia < 0 || ia >= in->ndim) {
            strides[d] = 0;
        } else if (in->dims[ia] == 1 && out->dims[d] != 1) {
            strides[d] = 0;
        } else if (in->dims[ia] != 1 && out->dims[d] == 1) {
            strides[d] = 0;
        } else {
            strides[d] = in->strides[ia];
        }
    }
}

static int
buf_is_c_contiguous(const BufSpec *b)
{
    npy_intp stride = (npy_intp)dtype_itemsize(b->typenum);
    for (int d = b->ndim - 1; d >= 0; d--) {
        if (b->dims[d] != 1 && b->strides[d] != stride) {
            return 0;
        }
        stride *= b->dims[d];
    }
    return 1;
}

static void
exec_unary_gen(BufSpec *in, BufSpec *out, PyUFuncGenericFunction fn, void *data,
               int in_type, int out_type)
{
    char *inp = (char *)in->base_ptr;
    char *outp = (char *)out->base_ptr;
    npy_intp in_step = (npy_intp)dtype_itemsize(in_type);
    npy_intp out_step = (npy_intp)dtype_itemsize(out_type);
    BufSpec tmp_in = *in;
    BufSpec tmp_out = *out;
    tmp_in.base_ptr = inp;
    tmp_out.base_ptr = outp;
    if (in->ndim == out->ndim && in->nelems == out->nelems &&
        buf_is_c_contiguous(&tmp_in) && buf_is_c_contiguous(&tmp_out)) {
        char *args[2] = {inp, outp};
        npy_intp dims[1] = {in->nelems};
        npy_intp steps[2] = {in_step, out_step};
        fn(args, dims, steps, data);
        return;
    }
    int nd = out->ndim;
    if (nd == 0) {
        char *args[2] = {inp, outp};
        npy_intp dims[1] = {1};
        npy_intp steps[2] = {0, 0};
        fn(args, dims, steps, data);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp ist[MAX_DIMS] = {0};
    aligned_strides(in, out, ist);
    npy_intp inner = out->dims[nd - 1];
    npy_intp out_inner = out->strides[nd - 1];
    npy_intp in_inner = ist[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= out->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi;
        npy_intp ioff = 0, ooff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % out->dims[d];
            rem /= out->dims[d];
            ioff += coord * ist[d];
            ooff += coord * out->strides[d];
        }
        char *args[2] = {inp + ioff, outp + ooff};
        npy_intp dims[1] = {inner};
        npy_intp steps[2] = {in_inner, out_inner};
        fn(args, dims, steps, data);
    }
}

static void
exec_binary_gen(const BufSpec *in0, const BufSpec *in1, BufSpec *out,
                const void *s0, const void *s1, int scalar0, int scalar1,
                PyUFuncGenericFunction fn, void *data,
                int t0, int t1, int tout)
{
    char *base0 = scalar0 ? (char *)s0 : (char *)in0->base_ptr;
    char *base1 = scalar1 ? (char *)s1 : (char *)in1->base_ptr;
    char *outp = (char *)out->base_ptr;
    npy_intp es0 = (npy_intp)dtype_itemsize(t0);
    npy_intp es1 = (npy_intp)dtype_itemsize(t1);
    npy_intp esout = (npy_intp)dtype_itemsize(tout);

    int fast = 1;
    if (!buf_is_c_contiguous(out)) fast = 0;
    if (!scalar0) {
        if (in0->nelems != out->nelems || in0->ndim != out->ndim || !buf_is_c_contiguous(in0)) fast = 0;
    }
    if (!scalar1) {
        if (in1->nelems != out->nelems || in1->ndim != out->ndim || !buf_is_c_contiguous(in1)) fast = 0;
    }
    if (fast) {
        if (scalar0 && scalar1) {
            /* Both scalar: only possible for length-1 output. */
        }
        char *args[3] = {base0, base1, outp};
        npy_intp dims[1] = {out->nelems};
        npy_intp steps[3] = {scalar0 ? 0 : es0, scalar1 ? 0 : es1, esout};
        fn(args, dims, steps, data);
        return;
    }
    int nd = out->ndim;
    if (nd == 0) {
        char *args[3] = {base0, base1, outp};
        npy_intp dims[1] = {1};
        npy_intp steps[3] = {0, 0, 0};
        fn(args, dims, steps, data);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp st0[MAX_DIMS] = {0};
    npy_intp st1[MAX_DIMS] = {0};
    if (scalar0) {
        for (int d = 0; d < nd; d++) st0[d] = 0;
    } else {
        aligned_strides(in0, out, st0);
    }
    if (scalar1) {
        for (int d = 0; d < nd; d++) st1[d] = 0;
    } else {
        aligned_strides(in1, out, st1);
    }
    npy_intp inner = out->dims[nd - 1];
    npy_intp out_inner = out->strides[nd - 1];
    npy_intp a_inner = st0[nd - 1];
    npy_intp b_inner = st1[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= out->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi;
        npy_intp ooff = 0, aoff = 0, boff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % out->dims[d];
            rem /= out->dims[d];
            aoff += coord * st0[d];
            boff += coord * st1[d];
            ooff += coord * out->strides[d];
        }
        char *args[3] = {base0 + aoff, base1 + boff, outp + ooff};
        npy_intp dims[1] = {inner};
        npy_intp steps[3] = {a_inner, b_inner, out_inner};
        fn(args, dims, steps, data);
    }
}

static void
cast_value(const void *src, int st, void *dst, int dt)
{
    if (st == dt) {
        memcpy(dst, src, (size_t)dtype_itemsize(dt));
        return;
    }
    double re = 0.0, im = 0.0;
    int is_complex = 0;
    switch (st) {
    case NPY_BOOL: re = (*(const npy_bool *)src) ? 1.0 : 0.0; break;
    case NPY_FLOAT: re = (double)(*(const float *)src); break;
    case NPY_DOUBLE: re = *(const double *)src; break;
    case NPY_INT64: re = (double)(*(const int64_t *)src); break;
    case NPY_CDOUBLE: {
        const double *p = (const double *)src;
        re = p[0]; im = p[1]; is_complex = 1; break;
    }
    default: break;
    }
    switch (dt) {
    case NPY_BOOL: { npy_bool b = (is_complex ? (re != 0.0 || im != 0.0) : re != 0.0); memcpy(dst, &b, 1); break; }
    case NPY_FLOAT: { float f = (float)re; memcpy(dst, &f, sizeof(f)); break; }
    case NPY_DOUBLE: { double d = re; memcpy(dst, &d, sizeof(d)); break; }
    case NPY_INT64: { int64_t i = (int64_t)re; memcpy(dst, &i, sizeof(i)); break; }
    case NPY_CDOUBLE: {
        double z[2] = {re, is_complex ? im : 0.0};
        memcpy(dst, z, sizeof(z));
        break;
    }
    default: break;
    }
}

static void
exec_cast_gen(const BufSpec *src, BufSpec *dst, int src_type, int dst_type)
{
    npy_intp se = (npy_intp)dtype_itemsize(src_type);
    npy_intp de = (npy_intp)dtype_itemsize(dst_type);
    const char *sp = (const char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    npy_intp n = src->nelems;
    if (src->ndim == 0 || n <= 0) {
        if (n > 0) cast_value(sp, src_type, dp, dst_type);
        return;
    }
    if (src->ndim == 1 && src->strides[0] == se) {
        for (npy_intp i = 0; i < n; i++) {
            cast_value(sp + i * se, src_type, dp + i * de, dst_type);
        }
        return;
    }
    if (src->strides[src->ndim - 1] == se && src->dims[src->ndim - 1] > 1) {
        npy_intp inner = src->dims[src->ndim - 1];
        npy_intp outer = n / inner;
        for (npy_intp oi = 0; oi < outer; oi++) {
            npy_intp rem = oi, off = 0;
            for (int d = (int)src->ndim - 2; d >= 0; d--) {
                npy_intp coord = rem % src->dims[d];
                rem /= src->dims[d];
                off += coord * src->strides[d];
            }
            for (npy_intp j = 0; j < inner; j++) {
                cast_value(sp + off + j * se, src_type, dp + (oi * inner + j) * de, dst_type);
            }
        }
        return;
    }
    for (npy_intp oi = 0; oi < n; oi++) {
        npy_intp rem = oi, off = 0;
        for (int d = (int)src->ndim - 1; d >= 0; d--) {
            npy_intp coord = rem % src->dims[d];
            rem /= src->dims[d];
            off += coord * src->strides[d];
        }
        cast_value(sp + off, src_type, dp + oi * de, dst_type);
    }
}

static void
exec_copy_view(const BufSpec *src, BufSpec *dst)
{
    npy_intp es = (npy_intp)dtype_itemsize(dst->typenum);
    int nd = dst->ndim;
    if (nd == 0) {
        memmove(dst->base_ptr, src->base_ptr, (size_t)es);
        return;
    }
    if (src->nelems != dst->nelems || nd > MAX_DIMS) return;
    npy_intp st[MAX_DIMS] = {0};
    aligned_strides(src, dst, st);
    npy_intp inner = dst->dims[nd - 1];
    npy_intp dst_inner = dst->strides[nd - 1];
    npy_intp src_inner = st[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= dst->dims[d];
    const char *sp = (const char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, soff = 0, doff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % dst->dims[d];
            rem /= dst->dims[d];
            soff += coord * st[d];
            doff += coord * dst->strides[d];
        }
        if (dst_inner == es && src_inner == es) {
            memmove(dp + doff, sp + soff, (size_t)inner * (size_t)es);
        } else {
            for (npy_intp j = 0; j < inner; j++) {
                memmove(dp + doff + j * dst_inner, sp + soff + j * src_inner, (size_t)es);
            }
        }
    }
}

static void
exec_copy_strided(const BufSpec *src, BufSpec *dst)
{
    npy_intp es = (npy_intp)dtype_itemsize(src->typenum);
    char *sp = (char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    if (src->nelems == 0) return;
    if (src->ndim == 0) {
        memcpy(dp, sp, (size_t)es);
        return;
    }
    /* Copy logical C-order elements of src into contiguous dst storage. */
    npy_intp nd = src->ndim;
    npy_intp inner = src->dims[nd - 1];
    npy_intp s_inner = src->strides[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= src->dims[d];
    npy_intp pos = 0;
    if (s_inner == es && buf_is_c_contiguous(src)) {
        memcpy(dp, sp, (size_t)src->nelems * (size_t)es);
        return;
    }
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi;
        npy_intp off = 0;
        for (int d = (int)nd - 2; d >= 0; d--) {
            npy_intp coord = rem % src->dims[d];
            rem /= src->dims[d];
            off += coord * src->strides[d];
        }
        if (s_inner == es) {
            memcpy(dp + pos, sp + off, (size_t)inner * (size_t)es);
            pos += inner * es;
        } else {
            for (npy_intp j = 0; j < inner; j++) {
                memcpy(dp + pos, sp + off + j * s_inner, (size_t)es);
                pos += es;
            }
        }
    }
}

static void
exec_matmul_gen(BufSpec *a, BufSpec *b, BufSpec *c, PyUFuncGenericFunction fn, void *data)
{
    int nd = c->ndim;
    if (nd < 2) return;
    npy_intp M = a->dims[a->ndim - 2];
    npy_intp K = a->dims[a->ndim - 1];
    npy_intp N = b->dims[b->ndim - 1];
    npy_intp batch_total = 1;
    for (int d = 0; d < nd - 2; d++) batch_total *= c->dims[d];
    npy_intp batch_dims[MAX_DIMS];
    for (int d = 0; d < nd - 2; d++) batch_dims[d] = c->dims[d];
    char *ap = (char *)a->base_ptr;
    char *bp = (char *)b->base_ptr;
    char *cp = (char *)c->base_ptr;
    npy_intp a_s0 = a->strides[a->ndim - 2], a_s1 = a->strides[a->ndim - 1];
    npy_intp b_s0 = b->strides[b->ndim - 2], b_s1 = b->strides[b->ndim - 1];
    npy_intp c_s0 = c->strides[nd - 2], c_s1 = c->strides[nd - 1];
    npy_intp steps[9] = {0, 0, 0, a_s0, a_s1, b_s0, b_s1, c_s0, c_s1};
    npy_intp dims[4] = {1, M, K, N};
    for (npy_intp bi = 0; bi < batch_total; bi++) {
        npy_intp rem = bi;
        npy_intp aoff = 0, boff = 0, coff = 0;
        for (int d = nd - 3; d >= 0; d--) {
            npy_intp coord = rem % batch_dims[d];
            rem /= batch_dims[d];
            aoff += coord * a->strides[d];
            boff += coord * b->strides[d];
            coff += coord * c->strides[d];
        }
        char *args[3] = {ap + aoff, bp + boff, cp + coff};
        fn(args, dims, steps, data);
    }
}

static int
exec_reduce_last(BufSpec *in, BufSpec *out, int subop, int typenum, npy_intp rowlen)
{
    if (rowlen <= 0) rowlen = in->nelems;
    if (in->nelems <= 0 || rowlen <= 0) return 0;
    npy_intp nrows = in->nelems / rowlen;
    npy_intp es = (npy_intp)dtype_itemsize(typenum);
    const char *base = (const char *)in->base_ptr;
    char *dst = (char *)out->base_ptr;
    int nd = in->ndim;
    int flat_all = (rowlen == in->nelems && buf_is_c_contiguous(in));
    int inner_contig = (nd > 0 && in->strides[nd - 1] == es && in->dims[nd - 1] == rowlen);
    char *tmp = NULL;
    int need_tmp = (!flat_all && !inner_contig && nd > 0);
    if (need_tmp) {
        tmp = (char *)malloc((size_t)rowlen * (size_t)es);
        if (tmp == NULL) return 0;
    }
    for (npy_intp r = 0; r < nrows; r++) {
        const char *row = NULL;
        if (flat_all) {
            row = base + r * rowlen * es;
        } else if (inner_contig) {
            npy_intp rem = r;
            npy_intp off = 0;
            for (int d = nd - 2; d >= 0; d--) {
                npy_intp coord = rem % in->dims[d];
                rem /= in->dims[d];
                off += coord * in->strides[d];
            }
            row = base + off;
        } else {
            npy_intp rem = r;
            npy_intp off = 0;
            for (int d = nd - 2; d >= 0; d--) {
                npy_intp coord = rem % in->dims[d];
                rem /= in->dims[d];
                off += coord * in->strides[d];
            }
            npy_intp inner_stride = in->strides[nd - 1];
            for (npy_intp j = 0; j < rowlen; j++) {
                memcpy(tmp + j * es, base + off + j * inner_stride, (size_t)es);
            }
            row = tmp;
        }
        if (subop == RED_SUM || subop == RED_MEAN || subop == RED_VAR) {
            if (typenum == NPY_FLOAT) {
                const float *rf = (const float *)row;
                float *df = (float *)(dst + r * (npy_intp)sizeof(float));
                if (subop == RED_SUM) {
                    *df = numpy_pairwise_sum_f32(rf, rowlen);
                } else if (subop == RED_MEAN) {
                    float s = numpy_pairwise_sum_f32(rf, rowlen);
                    *df = s / (float)rowlen;
                } else {
                    float mean = numpy_pairwise_sum_f32(rf, rowlen) / (float)rowlen;
                    *df = numpy_pairwise_sum_dev2_f32_raw(rf, rowlen, mean) / (float)rowlen;
                }
            } else if (typenum == NPY_DOUBLE) {
                const double *rd = (const double *)row;
                double *dd = (double *)(dst + r * (npy_intp)sizeof(double));
                if (subop == RED_SUM) {
                    *dd = numpy_pairwise_sum(rd, rowlen);
                } else if (subop == RED_MEAN) {
                    double s = numpy_pairwise_sum(rd, rowlen);
                    *dd = s / (double)rowlen;
                } else {
                    double mean = numpy_pairwise_sum(rd, rowlen) / (double)rowlen;
                    *dd = numpy_pairwise_sum_dev2_d64_raw(rd, rowlen, mean) / (double)rowlen;
                }
            }
        } else if (subop == RED_MAX || subop == RED_MIN) {
            if (typenum == NPY_FLOAT) {
                const float *rf = (const float *)row;
                float *df = (float *)(dst + r * (npy_intp)sizeof(float));
                float m = rf[0];
                if (!isnan(m)) {
                    for (npy_intp j = 1; j < rowlen; j++) {
                        float v = rf[j];
                        if (isnan(v)) { m = v; break; }
                        if (subop == RED_MAX) {
                            if (v > m || (v == 0.0f && m == 0.0f && !signbit(v))) m = v;
                        } else {
                            if (v < m || (v == 0.0f && m == 0.0f && signbit(v))) m = v;
                        }
                    }
                }
                *df = m;
            } else if (typenum == NPY_DOUBLE) {
                const double *rd = (const double *)row;
                double *dd = (double *)(dst + r * (npy_intp)sizeof(double));
                double m = rd[0];
                if (!isnan(m)) {
                    for (npy_intp j = 1; j < rowlen; j++) {
                        double v = rd[j];
                        if (isnan(v)) { m = v; break; }
                        if (subop == RED_MAX) {
                            if (v > m || (v == 0.0 && m == 0.0 && !signbit(v))) m = v;
                        } else {
                            if (v < m || (v == 0.0 && m == 0.0 && signbit(v))) m = v;
                        }
                    }
                }
                *dd = m;
            }
        }
    }
    free(tmp);
    return 1;
}

static int
exec_argmin_last(BufSpec *in, npy_intp *dyn_ints, int dyn_idx, int subop, int typenum)
{
    npy_intp n = in->nelems;
    if (n <= 0) return 0;
    npy_intp best = 0;
    if (typenum == NPY_FLOAT) {
        const float *src = (const float *)in->base_ptr;
        float bestv = src[0];
        if (!isnan(bestv)) {
            for (npy_intp j = 1; j < n; j++) {
                float v = src[j];
                if (isnan(v)) { best = j; goto done; }
                if ((subop == ARGMIN_SUB && v < bestv) || (subop == ARGMAX_SUB && v > bestv)) {
                    bestv = v; best = j;
                }
            }
        }
    } else if (typenum == NPY_DOUBLE) {
        const double *src = (const double *)in->base_ptr;
        double bestv = src[0];
        if (!isnan(bestv)) {
            for (npy_intp j = 1; j < n; j++) {
                double v = src[j];
                if (isnan(v)) { best = j; goto done; }
                if ((subop == ARGMIN_SUB && v < bestv) || (subop == ARGMAX_SUB && v > bestv)) {
                    bestv = v; best = j;
                }
            }
        }
    }
done:
    dyn_ints[dyn_idx] = best;
    return 1;
}

/* Branchless NEON/SIMD-friendly helpers (compiled with -ffp-contract=off).
 * Use C99 quiet comparisons (`islessequal`, `isless`, `isgreater`) so quiet NaNs
 * do not spuriously raise FE_INVALID, matching NumPy's comparison/clip semantics. */
static void
mask_zero_le_restrict(double * restrict dst, const double * restrict cond,
                      npy_intp n, double thr, double rep)
{
    for (npy_intp j = 0; j < n; j++) {
        double v = dst[j];
        dst[j] = islessequal(cond[j], thr) ? rep : v;
    }
}

static void
clip_inplace_vec(double * restrict dst, npy_intp n, double lo, double hi)
{
    for (npy_intp j = 0; j < n; j++) {
        double v = dst[j];
        v = isless(v, lo) ? lo : v;
        v = isgreater(v, hi) ? hi : v;
        dst[j] = v;
    }
}

static void
outer_product_k1(const double * restrict a, const double * restrict b,
                 double * restrict c, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double av = a[r];
        double * restrict cr = c + r * N;
        for (npy_intp j = 0; j < N; j++) {
            cr[j] = av * b[j];
        }
    }
}

static void
outer_add_k1(const double * restrict a, const double * restrict b,
             double * restrict acc, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double av = a[r];
        double * restrict cr = acc + r * N;
        for (npy_intp j = 0; j < N; j++) {
            double prod = av * b[j];
            cr[j] = cr[j] + prod;
        }
    }
}

static void
sum_axis0_vec(const double * restrict a, double * restrict out, npy_intp M, npy_intp N)
{
    memset(out, 0, (size_t)N * sizeof(double));
    for (npy_intp r = 0; r < M; r++) {
        const double * restrict row = a + r * N;
        for (npy_intp c = 0; c < N; c++) {
            out[c] += row[c];
        }
    }
}

static void
bcast_row_r_add(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        const double *ar = a + r * N;
        double *outr = out + r * N;
        for (npy_intp c = 0; c < N; c++) {
            outr[c] = ar[c] + b[c];
        }
    }
}

static void
bcast_col_r_sub(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double bv = b[r];
        const double *ar = a + r * N;
        double *outr = out + r * N;
        for (npy_intp c = 0; c < N; c++) {
            outr[c] = ar[c] - bv;
        }
    }
}

static void
bcast_col_r_div(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double bv = b[r];
        const double *ar = a + r * N;
        double *outr = out + r * N;
        for (npy_intp c = 0; c < N; c++) {
            outr[c] = ar[c] / bv;
        }
    }
}

/* Dispatch to AOT fused elementwise kernel from `_fused.c`. */
static inline void
dispatch_fused_elem(void *fn, int n_vecs, int n_scalars,
                    const double *v0, const double *v1, const double *v2, const double *v3,
                    double *out, size_t n, double s0, double s1)
{
    if (n_vecs == 1) {
        if (n_scalars == 0) {
            ((void (*)(const double *, double *, size_t))fn)(v0, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const double *, double *, size_t, double))fn)(v0, out, n, s0);
        } else {
            ((void (*)(const double *, double *, size_t, double, double))fn)(v0, out, n, s0, s1);
        }
    } else if (n_vecs == 2) {
        if (n_scalars == 0) {
            ((void (*)(const double *, const double *, double *, size_t))fn)(v0, v1, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const double *, const double *, double *, size_t, double))fn)(v0, v1, out, n, s0);
        } else {
            ((void (*)(const double *, const double *, double *, size_t, double, double))fn)(v0, v1, out, n, s0, s1);
        }
    } else if (n_vecs == 3) {
        if (n_scalars == 0) {
            ((void (*)(const double *, const double *, const double *, double *, size_t))fn)(v0, v1, v2, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const double *, const double *, const double *, double *, size_t, double))fn)(v0, v1, v2, out, n, s0);
        } else {
            ((void (*)(const double *, const double *, const double *, double *, size_t, double, double))fn)(v0, v1, v2, out, n, s0, s1);
        }
    } else if (n_vecs == 4) {
        if (n_scalars == 0) {
            ((void (*)(const double *, const double *, const double *, const double *, double *, size_t))fn)(v0, v1, v2, v3, out, n);
        } else {
            ((void (*)(const double *, const double *, const double *, const double *, double *, size_t, double))fn)(v0, v1, v2, v3, out, n, s0);
        }
    }
}

static inline double
dispatch_fused_reduce(void *fn, int n_vecs, int n_scalars,
                      const double *v0, const double *v1, size_t n, double s0)
{
    if (n_vecs == 1 && n_scalars == 0) {
        return ((double (*)(const double *, size_t))fn)(v0, n);
    }
    if (n_vecs == 2 && n_scalars == 0) {
        return ((double (*)(const double *, const double *, size_t))fn)(v0, v1, n);
    }
    if (n_vecs == 1 && n_scalars == 1) {
        return ((double (*)(const double *, size_t, double))fn)(v0, n, s0);
    }
    return 0.0;
}

/* ------------------------------------------------------------------------- */
/* Guard checking                                                            */
/* ------------------------------------------------------------------------- */

static inline int
check_ndarray(PyObject *obj, const InputSpec *in, void **out_data)
{
    if (obj == NULL || !PyArray_CheckExact(obj)) {
        return 0;
    }
    PyArrayObject *arr = (PyArrayObject *)obj;
    if (PyArray_TYPE(arr) != in->typenum || PyArray_NDIM(arr) != in->ndim) {
        return 0;
    }
    npy_intp *dims = PyArray_DIMS(arr);
    npy_intp *strides = PyArray_STRIDES(arr);
    for (int d = 0; d < in->ndim; d++) {
        if (dims[d] != in->dims[d] || strides[d] != in->strides[d]) {
            return 0;
        }
    }
    *out_data = PyArray_DATA(arr);
    return 1;
}

static void
buf_byte_span(const BufSpec *b, const void *data, uintptr_t *lo, uintptr_t *hi)
{
    if (b->nelems <= 0 || data == NULL) {
        *lo = 0;
        *hi = 0;
        return;
    }
    npy_intp min_off = 0;
    npy_intp max_off = 0;
    for (int d = 0; d < b->ndim; d++) {
        if (b->dims[d] <= 1) {
            continue;
        }
        npy_intp extent = (b->dims[d] - 1) * b->strides[d];
        if (extent < 0) {
            min_off += extent;
        } else {
            max_off += extent;
        }
    }
    uintptr_t base = (uintptr_t)data;
    *lo = (uintptr_t)((intptr_t)base + min_off);
    *hi = (uintptr_t)((intptr_t)base + max_off + (npy_intp)dtype_itemsize(b->typenum));
}

static void
tape_release_lazy_refs(Tape *t)
{
    for (int i = 0; i < t->n_inputs; i++) {
        Py_CLEAR(t->inputs[i].cached_owned);
        if (t->inputs[i].kind == IN_LAZY_ARRAY) {
            t->inputs[i].cur_arr = NULL;
        }
    }
}

static int
tape_check_guards_inner(Tape *t, struct _PyInterpreterFrame *frame, PyObject *f_globals, PyObject *f_builtins)
{
    /* 1. Globals & builtins dict watches.
     * Fast path: 1 integer compare when dict was untouched.
     * Slow path (e.g., top-level loop mutating unrelated globals like `n += 1`):
     * re-verify only the specific global keys referenced by this tape; if all
     * still match, advance `globals_ver` and hit! */
    if (t->globals_wd == NULL || !t->globals_wd->alive || f_globals != t->expected_globals) {
        return 0;
    }
    if (t->globals_wd->ver != t->globals_ver) {
        for (int i = 0; i < t->n_global_guards; i++) {
            PyObject *cur = PyDict_GetItemWithError(f_globals, t->global_guard_keys[i]);
            if (cur == NULL && PyErr_Occurred()) {
                PyErr_Clear();
                return 0;
            }
            if (cur != t->global_guard_vals[i]) {
                return 0;
            }
        }
        /* Also check IN_GLOBAL_ARRAY bindings still point to valid arrays. */
        for (int i = 0; i < t->n_inputs; i++) {
            if (t->inputs[i].kind == IN_GLOBAL_ARRAY) {
                PyObject *cur = PyDict_GetItemWithError(f_globals, t->inputs[i].key);
                if (cur == NULL || !PyArray_CheckExact(cur)) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    return 0;
                }
                t->inputs[i].cached_arr = (PyArrayObject *)cur;
            }
        }
        t->globals_ver = t->globals_wd->ver;
    }
    if (t->builtins_wd == NULL || !t->builtins_wd->alive ||
        f_builtins != t->expected_builtins || t->builtins_wd->ver != t->builtins_ver) {
        return 0;
    }

    /* Track which IN_DICT_FAST headers matched on fast path. */
    int dict_fast_ok[MAX_ARGS] = {0};
    for (int i = 0; i < t->n_inputs; i++) {
        InputSpec *in = &t->inputs[i];
        switch (in->kind) {
        case IN_ARG_ARRAY: {
            PyObject *arg = frame_local_get(frame, in->arg_idx);
            void *ptr = NULL;
            if (!check_ndarray(arg, in, &ptr)) {
                return 0;
            }
            t->live_ptrs[in->buf_id] = ptr;
            in->cur_arr = (PyArrayObject *)arg;
            break;
        }
        case IN_LAZY_ARRAY: {
            PyObject *arg = frame_local_get(frame, in->arg_idx);
            if (arg == NULL || in->extract == NULL) {
                return 0;
            }
            PyObject *arr = PyObject_CallOneArg(in->extract, arg);
            if (arr == NULL) {
                PyErr_Clear();
                return 0;
            }
            void *ptr = NULL;
            if (!PyArray_CheckExact(arr) || !check_ndarray(arr, in, &ptr)) {
                Py_DECREF(arr);
                return 0;
            }
            Py_XSETREF(in->cached_owned, arr);
            in->cached_arr = (PyArrayObject *)arr;
            in->cur_arr = (PyArrayObject *)arr;
            t->live_ptrs[in->buf_id] = ptr;
            break;
        }
        case IN_DICT_FAST: {
            PyObject *d = frame_local_get(frame, in->arg_idx);
            if (d == NULL || !PyDict_CheckExact(d)) {
                return 0;
            }
            int ok = (in->dict_wd != NULL && in->dict_wd->alive &&
                      d == in->cached_dict && in->dict_wd->ver == in->dict_ver);
            if (in->arg_idx < MAX_ARGS) {
                dict_fast_ok[in->arg_idx] = ok;
            }
            break;
        }
        case IN_DICT_ARRAY: {
            PyObject *obj;
            if (in->dict_fast_idx >= 0 && in->arg_idx < MAX_ARGS && dict_fast_ok[in->arg_idx]) {
                obj = (PyObject *)in->cached_arr;
            } else {
                PyObject *d = frame_local_get(frame, in->arg_idx);
                if (d == NULL || !PyDict_CheckExact(d)) {
                    return 0;
                }
                obj = PyDict_GetItemWithError(d, in->key);
                if (obj == NULL) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    return 0;
                }
            }
            void *ptr = NULL;
            if (!check_ndarray(obj, in, &ptr)) {
                return 0;
            }
            t->live_ptrs[in->buf_id] = ptr;
            in->cur_arr = (PyArrayObject *)obj;
            break;
        }
        case IN_GLOBAL_ARRAY: {
            /* Globals dict version matched, so cached_arr is still bound in f_globals. */
            void *ptr = NULL;
            if (!check_ndarray((PyObject *)in->cached_arr, in, &ptr)) {
                return 0;
            }
            t->live_ptrs[in->buf_id] = ptr;
            in->cur_arr = in->cached_arr;
            break;
        }
        case IN_INT_LIST: {
            PyObject *lst = frame_local_get(frame, in->arg_idx);
            if (lst == NULL || !PyList_CheckExact(lst) || PyList_GET_SIZE(lst) != in->list_len) {
                return 0;
            }
            for (int j = 0; j < in->list_len; j++) {
                PyObject *item = PyList_GET_ITEM(lst, j);
                if (!PyLong_CheckExact(item)) {
                    return 0;
                }
                int overflow = 0;
                long long v = PyLong_AsLongLongAndOverflow(item, &overflow);
                if (overflow) {
                    return 0;
                }
                npy_intp bound = in->dyn_bounds ? in->dyn_bounds[j] : 0;
                if (bound > 0 && (v < -bound || v >= bound)) {
                    return 0;
                }
                t->dyn_ints[in->dyn_offset + j] = (npy_intp)v;
            }
            break;
        }
        case IN_SCALAR_INT: {
            int64_t tagged = 0;
            if (frame_local_get_tagged_int(frame, in->arg_idx, &tagged)) {
                if (tagged != in->expected_int) {
                    return 0;
                }
                break;
            }
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || !PyLong_CheckExact(v)) {
                return 0;
            }
            int overflow = 0;
            long long iv = PyLong_AsLongLongAndOverflow(v, &overflow);
            if (overflow || (int64_t)iv != in->expected_int) {
                return 0;
            }
            break;
        }
        case IN_SCALAR_FLOAT: {
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || !PyFloat_CheckExact(v)) {
                return 0;
            }
            double dv = PyFloat_AS_DOUBLE(v);
            uint64_t bits;
            memcpy(&bits, &dv, sizeof(bits));
            if (bits != in->expected_float_bits) {
                return 0;
            }
            break;
        }
        case IN_MODULE: {
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || v != in->expected_module) {
                return 0;
            }
            break;
        }
        case IN_NP_FLOAT64: {
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || !PyArray_IsScalar(v, Double)) {
                return 0;
            }
            double dv = PyFloat_AsDouble(v);
            if (dv == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                return 0;
            }
            uint64_t bits;
            memcpy(&bits, &dv, sizeof(bits));
            if (bits != in->expected_float_bits) {
                return 0;
            }
            break;
        }
        }
    }
    /* A shadowed input root cannot be staged exactly if another input root
     * overlaps it at run time (the alias relation is not fixed by shape/strides). */
    for (int i = 0; i < t->n_bufs; i++) {
        const BufSpec *bi = &t->bufs[i];
        if (bi->kind != BUF_INPUT || !bi->mutated || bi->nelems <= 0) {
            continue;
        }
        uintptr_t ilo, ihi;
        buf_byte_span(bi, t->live_ptrs[i], &ilo, &ihi);
        for (int j = 0; j < t->n_bufs; j++) {
            if (j == i) {
                continue;
            }
            const BufSpec *bj = &t->bufs[j];
            if (bj->kind != BUF_INPUT || bj->nelems <= 0) {
                continue;
            }
            uintptr_t jlo, jhi;
            buf_byte_span(bj, t->live_ptrs[j], &jlo, &jhi);
            if (ilo < jhi && jlo < ihi) {
                return 0;
            }
        }
    }
    return 1;
}

static int
tape_check_guards(Tape *t, struct _PyInterpreterFrame *frame, PyObject *f_globals, PyObject *f_builtins)
{
    if (tape_check_guards_inner(t, frame, f_globals, f_builtins)) {
        return 1;
    }
    tape_release_lazy_refs(t);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Return value materialization                                              */
/* ------------------------------------------------------------------------- */

static PyObject *
build_return_node(Tape *t, int idx)
{
    const RetNode *r = &t->rets[idx];
    switch (r->kind) {
    case RET_ARRAY:
        return Py_NewRef((PyObject *)t->out_arrs[r->slot]);
    case RET_INPUT_ARRAY: {
        for (int i = 0; i < t->n_inputs; i++) {
            InputSpec *in = &t->inputs[i];
            if ((in->kind == IN_ARG_ARRAY || in->kind == IN_DICT_ARRAY || in->kind == IN_GLOBAL_ARRAY)
                    && in->buf_id == r->slot) {
                if (in->cur_arr == NULL) {
                    return NULL;
                }
                return Py_NewRef((PyObject *)in->cur_arr);
            }
        }
        return NULL;
    }
    case RET_FLOAT:
        return PyFloat_FromDouble(scalar_as_double(&t->scalars[r->slot]));
    case RET_NP_FLOAT64: {
        PyObject *s = PyArrayScalar_New(Double);
        if (s != NULL) {
            PyArrayScalar_ASSIGN(s, Double, t->scalars[r->slot].u.d);
        }
        return s;
    }
    case RET_NP_SCALAR: {
        int tn = r->typenum > 0 ? r->typenum : t->scalars[r->slot].typenum;
        return make_numpy_scalar_from_slot(&t->scalars[r->slot], tn);
    }
    case RET_DYN_INT: {
        int64_t v = (int64_t)t->dyn_ints[r->slot];
        if (r->typenum != 0) {
            ScalarVal sv;
            memset(&sv, 0, sizeof(sv));
            sv.typenum = NPY_INT64;
            sv.u.i = v;
            return make_numpy_scalar_from_slot(&sv, NPY_INT64);
        }
        return PyLong_FromLongLong((long long)v);
    }
    case RET_CONST:
        return Py_NewRef(r->const_obj);
    case RET_TUPLE: {
        PyObject *tup = PyTuple_New(r->n_children);
        if (tup == NULL) return NULL;
        for (int i = 0; i < r->n_children; i++) {
            PyObject *child = build_return_node(t, r->children[i]);
            if (child == NULL) {
                Py_DECREF(tup);
                return NULL;
            }
            PyTuple_SET_ITEM(tup, i, child);
        }
        return tup;
    }
    case RET_LIST: {
        PyObject *lst = PyList_New(r->n_children);
        if (lst == NULL) return NULL;
        for (int i = 0; i < r->n_children; i++) {
            PyObject *child = build_return_node(t, r->children[i]);
            if (child == NULL) {
                Py_DECREF(lst);
                return NULL;
            }
            PyList_SET_ITEM(lst, i, child);
        }
        return lst;
    }
    case RET_DICT: {
        PyObject *d = _PyDict_NewPresized(r->n_children);
        if (d == NULL) return NULL;
        for (int i = 0; i < r->n_children; i++) {
            PyObject *child = build_return_node(t, r->children[i]);
            if (child == NULL) {
                Py_DECREF(d);
                return NULL;
            }
            if (PyDict_SetItem(d, r->keys[i], child) < 0) {
                Py_DECREF(child);
                Py_DECREF(d);
                return NULL;
            }
            Py_DECREF(child);
        }
        return d;
    }
    default:
        return NULL;
    }
}

/* ------------------------------------------------------------------------- */
/* Flat C Tape VM execution                                                  */
/* ------------------------------------------------------------------------- */

static void
tape_free_shadows(Tape *t)
{
    for (int i = 0; i < t->n_bufs; i++) {
        BufSpec *b = &t->bufs[i];
        if (b->shadow_ptr != NULL) {
            free(b->shadow_ptr);
            b->shadow_ptr = NULL;
        }
        b->orig_ptr = NULL;
    }
}

static void
tape_discard_outputs(Tape *t)
{
    for (int i = 0; i < t->n_bufs; i++) {
        Py_CLEAR(t->out_arrs[i]);
    }
    tape_free_shadows(t);
    tape_release_lazy_refs(t);
}

static int
refresh_views(Tape *t)
{
    for (int i = 0; i < t->n_bufs; i++) {
        BufSpec *b = &t->bufs[i];
        if (b->kind != BUF_VIEW) continue;
        if (b->parent < 0 || b->parent >= i) return 0;
        intptr_t p = (intptr_t)t->live_ptrs[b->parent] + (intptr_t)b->offset;
        for (int k = 0; k < b->dyn_nterms; k++) {
            int slot = b->dyn_slots[k];
            if (slot < 0 || slot >= t->n_dyn_ints) return 0;
            p += (intptr_t)b->dyn_coeffs[k] * (intptr_t)t->dyn_ints[slot];
        }
        t->live_ptrs[i] = (void *)p;
        b->base_ptr = t->live_ptrs[i];
    }
    return 1;
}

static int
exec_fused_scalar_loop(Tape *t, const TapeOp *op, void **ptrs)
{
    if (op->flap_index < 0 || op->flap_index >= t->n_flaps) {
        return 0;
    }
    const FlapProgram *p = &t->flaps[op->flap_index];
    char *base_ptr[MAX_FLAP_STEPS];
    npy_intp base_off[MAX_FLAP_STEPS];
    npy_intp cur_off[MAX_FLAP_STEPS];
    npy_intp step_bytes[MAX_FLAP_STEPS];
    double regs[MAX_FLAP_REGS];
    unsigned char reg_written[MAX_FLAP_REGS] = {0};
    for (int r = 0; r < p->n_regs; r++) {
        int sid = p->reg_slots[r];
        regs[r] = (sid >= 0 && sid < t->n_scalars) ? scalar_as_double(&t->scalars[sid]) : 0.0;
    }
    for (int s = 0; s < p->n_steps; s++) {
        const FlapStep *st = &p->steps[s];
        if ((st->kind == FLAP_LOAD || st->kind == FLAP_BINARY || st->kind == FLAP_UNARY)
                && st->dst_reg >= 0 && st->dst_reg < p->n_regs) {
            reg_written[st->dst_reg] = 1;
        }
        if (st->kind != FLAP_LOAD && st->kind != FLAP_STORE) continue;
        npy_intp off = st->base_offset;
        for (int ti = 0; ti < st->nterms; ti++) {
            int slot = st->term_slots[ti];
            if (slot < 0 || slot >= t->n_dyn_ints) return 0;
            off += st->term_coeffs[ti] * t->dyn_ints[slot];
        }
        base_ptr[s] = (char *)ptrs[st->buf_id];
        base_off[s] = off;
        cur_off[s] = 0;
        step_bytes[s] = st->step_bytes;
    }
    npy_intp count = p->count;
    for (npy_intp it = 0; it < count; it++) {
        for (int s = 0; s < p->n_steps; s++) {
            const FlapStep *st = &p->steps[s];
            switch (st->kind) {
            case FLAP_LOAD: {
                double v = 0.0;
                memcpy(&v, base_ptr[s] + base_off[s] + cur_off[s], sizeof(double));
                regs[st->dst_reg] = v;
                cur_off[s] += step_bytes[s];
                break;
            }
            case FLAP_STORE: {
                double v = (st->src0_reg >= 0) ? regs[st->src0_reg] : st->c0;
                memcpy(base_ptr[s] + base_off[s] + cur_off[s], &v, sizeof(double));
                cur_off[s] += step_bytes[s];
                break;
            }
            case FLAP_BINARY: {
                double a = (st->src0_reg >= 0) ? regs[st->src0_reg] : st->c0;
                double b = (st->src1_reg >= 0) ? regs[st->src1_reg] : st->c1;
                double r = 0.0;
                switch (st->op) {
                case FLAP_ADD: r = a + b; break;
                case FLAP_SUB: r = a - b; break;
                case FLAP_MUL: r = a * b; break;
                case FLAP_DIV: r = a / b; break;
                }
                regs[st->dst_reg] = r;
                break;
            }
            case FLAP_UNARY: {
                double a = (st->src0_reg >= 0) ? regs[st->src0_reg] : st->c0;
                double r = 0.0;
                if (st->op == FLAP_NEG) r = -a;
                regs[st->dst_reg] = r;
                break;
            }
            }
        }
    }
    for (int r = 0; r < p->n_regs; r++) {
        int sid = p->reg_slots[r];
        if (reg_written[r] && sid >= 0 && sid < t->n_scalars) {
            scalar_set_double(&t->scalars[sid], regs[r]);
        }
    }
    if (p->target_dyn >= 0 && p->target_dyn < t->n_dyn_ints) {
        t->dyn_ints[p->target_dyn] = (count > 0) ? (p->start + p->count - 1) : p->start;
    }
    return 1;
}

/* Return codes for tape_execute:
 *   1 = success (result written to *out_result, shadows committed)
 *   0 = transactional fallback (FP exception or runtime bounds check, shadows discarded)
 *  -1 = allocation error (Python exception set, shadows discarded)
 */
static int
tape_execute(Tape *t, PyObject **out_result)
{
    unsigned int err_mask = current_err_mask();

    /* Prepare buffer pointers: scratch is pre-allocated, outputs get fresh ndarrays,
     * and mutated input roots get private shadow buffers copied from the caller. */
    for (int i = 0; i < t->n_bufs; i++) {
        BufSpec *b = &t->bufs[i];
        t->out_arrs[i] = NULL;
        b->shadow_ptr = NULL;
        b->orig_ptr = NULL;
        if (b->kind == BUF_SCRATCH) {
            t->live_ptrs[i] = b->scratch_ptr;
        } else if (b->kind == BUF_OUTPUT) {
            PyArrayObject *arr = (PyArrayObject *)PyArray_SimpleNew(b->ndim, b->dims, b->typenum);
            if (arr == NULL) {
                tape_discard_outputs(t);
                return -1;
            }
            t->out_arrs[i] = arr;
            t->live_ptrs[i] = PyArray_DATA(arr);
        } else if (b->kind == BUF_INPUT && b->mutated && b->nelems > 0) {
            size_t alloc_sz = ((b->nbytes + SCRATCH_ALIGN - 1) / SCRATCH_ALIGN) * SCRATCH_ALIGN;
            void *shadow = NULL;
            if (posix_memalign(&shadow, SCRATCH_ALIGN, alloc_sz) != 0 || shadow == NULL) {
                tape_discard_outputs(t);
                PyErr_NoMemory();
                return -1;
            }
            memcpy(shadow, t->live_ptrs[i], b->nbytes);
            b->orig_ptr = t->live_ptrs[i];
            b->shadow_ptr = shadow;
            t->live_ptrs[i] = shadow;
        }
        if (b->kind != BUF_VIEW) {
            b->base_ptr = t->live_ptrs[i];
        }
    }
    if (!refresh_views(t)) {
        tape_discard_outputs(t);
        return 0;
    }

    fp_flags_clear();

    void **ptrs = t->live_ptrs;
    ScalarVal *scalars = t->scalars;
    npy_intp *dyn = t->dyn_ints;

    int pc = 0;
    while (pc < t->n_ops) {
        const TapeOp *op = &t->ops[pc];
        switch (op->opcode) {
        case OP_SET_DYN_CONST: {
            dyn[op->dyn_idx] = op->m;
            pc += 1;
            continue;
        }
        case OP_LOOP_BEGIN: {
            dyn[op->dyn_idx] = op->m;
            if (op->n <= 0) {
                pc = (int)op->k + 1;
                continue;
            }
            if (!refresh_views(t)) goto runtime_fallback;
            pc += 1;
            continue;
        }
        case OP_LOOP_END: {
            npy_intp cur = dyn[op->dyn_idx];
            if (cur - op->m + 1 < op->n) {
                dyn[op->dyn_idx] = cur + 1;
                if (!refresh_views(t)) goto runtime_fallback;
                pc = (int)op->k + 1;
                continue;
            }
            pc += 1;
            continue;
        }
        case OP_GET_DYN_ELEM: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            if (op->idx_ndim != sb->ndim) goto runtime_fallback;
            intptr_t off = 0;
            for (int d = 0; d < sb->ndim; d++) {
                npy_intp idx = op->idx_const[d];
                for (int k = 0; k < op->idx_nterms[d]; k++) {
                    idx += op->idx_coeffs[d][k] * dyn[op->idx_slots[d][k]];
                }
                if (idx < 0) idx += sb->dims[d];
                if (idx < 0 || idx >= sb->dims[d]) goto runtime_fallback;
                off += (intptr_t)idx * (intptr_t)sb->strides[d];
            }
            const char *src = (const char *)ptrs[op->in_bufs[0]] + off;
            copy_scalar_bytes(&scalars[op->out_buf], src, sb->typenum);
            pc += 1;
            continue;
        }
        case OP_SET_DYN_ELEM: {
            const BufSpec *db = &t->bufs[op->out_buf];
            if (op->idx_ndim != db->ndim) goto runtime_fallback;
            intptr_t off = 0;
            for (int d = 0; d < db->ndim; d++) {
                npy_intp idx = op->idx_const[d];
                for (int k = 0; k < op->idx_nterms[d]; k++) {
                    idx += op->idx_coeffs[d][k] * dyn[op->idx_slots[d][k]];
                }
                if (idx < 0) idx += db->dims[d];
                if (idx < 0 || idx >= db->dims[d]) goto runtime_fallback;
                off += (intptr_t)idx * (intptr_t)db->strides[d];
            }
            char *dst = (char *)ptrs[op->out_buf] + off;
            if (op->in_scalar0 >= 0) {
                unsigned char tmp[16];
                scalar_to_bytes(&scalars[op->in_scalar0], db->typenum, tmp);
                memcpy(dst, tmp, (size_t)dtype_itemsize(db->typenum));
            } else {
                scalar_to_bytes(&op->c0v, db->typenum, dst);
            }
            pc += 1;
            continue;
        }
        case OP_MATMUL: {
            if (op->k == 1 &&
                op->strides[0] == (npy_intp)sizeof(double) &&
                op->strides[3] == (npy_intp)sizeof(double) &&
                op->strides[4] == op->m * (npy_intp)sizeof(double) &&
                op->strides[5] == (npy_intp)sizeof(double)) {
                outer_product_k1((const double *)ptrs[op->in_bufs[0]],
                                 (const double *)ptrs[op->in_bufs[1]],
                                 (double *)ptrs[op->out_buf], op->n, op->m);
                break;
            }
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            char *args[3] = {
                (char *)ptrs[op->in_bufs[0]],
                (char *)ptrs[op->in_bufs[1]],
                (char *)ptrs[op->out_buf],
            };
            npy_intp dims[4] = {1, op->n, op->k, op->m};
            npy_intp steps[9] = {
                0, 0, 0,
                op->strides[0], op->strides[1],
                op->strides[2], op->strides[3],
                op->strides[4], op->strides[5],
            };
            fn(args, dims, steps, data);
            break;
        }
        case OP_UFUNC_UNARY: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            char *args[2] = {(char *)ptrs[op->in_bufs[0]], (char *)ptrs[op->out_buf]};
            npy_intp dims[1] = {op->n};
            npy_intp steps[2] = {sizeof(double), sizeof(double)};
            fn(args, dims, steps, data);
            break;
        }
        case OP_UFUNC_BINARY: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            double sval;
            if (op->subop == BCAST_CONTIG) {
                char *args[3] = {
                    (char *)ptrs[op->in_bufs[0]],
                    (char *)ptrs[op->in_bufs[1]],
                    (char *)ptrs[op->out_buf],
                };
                npy_intp dims[1] = {op->n};
                npy_intp steps[3] = {sizeof(double), sizeof(double), sizeof(double)};
                fn(args, dims, steps, data);
            } else if (op->subop == BCAST_SCALAR_R) {
                sval = op->in_scalar1 >= 0 ? scalars[op->in_scalar1].u.d : op->c1;
                char *args[3] = {
                    (char *)ptrs[op->in_bufs[0]],
                    (char *)&sval,
                    (char *)ptrs[op->out_buf],
                };
                npy_intp dims[1] = {op->n};
                npy_intp steps[3] = {sizeof(double), 0, sizeof(double)};
                fn(args, dims, steps, data);
            } else if (op->subop == BCAST_SCALAR_L) {
                sval = op->in_scalar0 >= 0 ? scalars[op->in_scalar0].u.d : op->c0;
                char *args[3] = {
                    (char *)&sval,
                    (char *)ptrs[op->in_bufs[1]],
                    (char *)ptrs[op->out_buf],
                };
                npy_intp dims[1] = {op->n};
                npy_intp steps[3] = {0, sizeof(double), sizeof(double)};
                fn(args, dims, steps, data);
            } else if (op->subop == BCAST_ROW_R) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                if ((PyObject *)op->ufunc == np_add_ufunc && b != out) {
                    bcast_row_r_add(a, b, out, M, N);
                } else {
                    npy_intp dims[1] = {N};
                    npy_intp steps[3] = {sizeof(double), sizeof(double), sizeof(double)};
                    for (npy_intp r = 0; r < M; r++) {
                        char *args[3] = {(char *)(a + r * N), (char *)b, (char *)(out + r * N)};
                        fn(args, dims, steps, data);
                    }
                }
            } else if (op->subop == BCAST_ROW_L) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                npy_intp dims[1] = {N};
                npy_intp steps[3] = {sizeof(double), sizeof(double), sizeof(double)};
                for (npy_intp r = 0; r < M; r++) {
                    char *args[3] = {(char *)a, (char *)(b + r * N), (char *)(out + r * N)};
                    fn(args, dims, steps, data);
                }
            } else if (op->subop == BCAST_COL_R) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                if ((PyObject *)op->ufunc == np_sub_ufunc && b != out) {
                    bcast_col_r_sub(a, b, out, M, N);
                } else if ((PyObject *)op->ufunc == np_div_ufunc && b != out) {
                    bcast_col_r_div(a, b, out, M, N);
                } else {
                    npy_intp dims[1] = {N};
                    npy_intp steps[3] = {sizeof(double), 0, sizeof(double)};
                    for (npy_intp r = 0; r < M; r++) {
                        char *args[3] = {(char *)(a + r * N), (char *)(b + r), (char *)(out + r * N)};
                        fn(args, dims, steps, data);
                    }
                }
            } else if (op->subop == BCAST_COL_L) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                npy_intp dims[1] = {N};
                npy_intp steps[3] = {0, sizeof(double), sizeof(double)};
                for (npy_intp r = 0; r < M; r++) {
                    char *args[3] = {(char *)(a + r), (char *)(b + r * N), (char *)(out + r * N)};
                    fn(args, dims, steps, data);
                }
            }
            break;
        }
        case OP_FUSED_ELEM: {
            const double *v0 = op->n_vecs > 0 ? (const double *)ptrs[op->in_bufs[0]] : NULL;
            const double *v1 = op->n_vecs > 1 ? (const double *)ptrs[op->in_bufs[1]] : NULL;
            const double *v2 = op->n_vecs > 2 ? (const double *)ptrs[op->in_bufs[2]] : NULL;
            const double *v3 = op->n_vecs > 3 ? (const double *)ptrs[op->in_bufs[3]] : NULL;
            double s0 = op->in_scalar0 >= 0 ? scalars[op->in_scalar0].u.d : op->c0;
            double s1 = op->in_scalar1 >= 0 ? scalars[op->in_scalar1].u.d : op->c1;
            dispatch_fused_elem(op->fused_fn, op->n_vecs, op->n_scalars,
                                v0, v1, v2, v3, (double *)ptrs[op->out_buf], (size_t)op->n, s0, s1);
            break;
        }
        case OP_FUSED_REDUCE: {
            const double *v0 = (const double *)ptrs[op->in_bufs[0]];
            const double *v1 = op->n_vecs > 1 ? (const double *)ptrs[op->in_bufs[1]] : NULL;
            double s0 = op->in_scalar0 >= 0 ? scalars[op->in_scalar0].u.d : op->c0;
            scalar_set_double(&scalars[op->out_buf],
                              dispatch_fused_reduce(op->fused_fn, op->n_vecs, op->n_scalars,
                                                    v0, v1, (size_t)op->n, s0));
            break;
        }
        case OP_SUM_ALL: {
            scalar_set_double(&scalars[op->out_buf], numpy_pairwise_sum((const double *)ptrs[op->in_bufs[0]], op->n));
            break;
        }
        case OP_MEAN_ALL: {
            scalar_set_double(&scalars[op->out_buf], numpy_pairwise_sum((const double *)ptrs[op->in_bufs[0]], op->n) / (double)op->n);
            break;
        }
        case OP_SUM_AXIS0: {
            sum_axis0_vec((const double *)ptrs[op->in_bufs[0]],
                          (double *)ptrs[op->out_buf], op->n, op->k);
            break;
        }
        case OP_SUM_AXIS1: {
            npy_intp M = op->n, N = op->k;
            const double *a = (const double *)ptrs[op->in_bufs[0]];
            double *out = (double *)ptrs[op->out_buf];
            for (npy_intp r = 0; r < M; r++) {
                out[r] = numpy_pairwise_sum(a + r * N, N);
            }
            break;
        }
        case OP_MAX_AXIS1: {
            npy_intp M = op->n, N = op->k;
            const double *a = (const double *)ptrs[op->in_bufs[0]];
            double *out = (double *)ptrs[op->out_buf];
            for (npy_intp r = 0; r < M; r++) {
                const double *row = a + r * N;
                double m = row[0];
                if (!isnan(m)) {
                    for (npy_intp c = 1; c < N; c++) {
                        double v = row[c];
                        if (isnan(v)) {
                            m = v;
                            break;
                        }
                        if (v > m || (v == 0.0 && m == 0.0 && !signbit(v))) {
                            m = v;
                        }
                    }
                }
                out[r] = m;
            }
            break;
        }
        case OP_COPY: {
            memcpy(ptrs[op->out_buf], ptrs[op->in_bufs[0]], (size_t)op->n);
            break;
        }
        case OP_ZEROS: {
            memset(ptrs[op->out_buf], 0, (size_t)op->n);
            break;
        }
        case OP_SET_DYN_IDX_CONST: {
            double *dst = (double *)ptrs[op->out_buf];
            npy_intp idx = dyn[op->dyn_idx];
            if (idx < 0) idx += op->n;
            if ((uint64_t)idx >= (uint64_t)op->n) goto runtime_fallback;
            dst[idx * op->k + op->m] = op->c0;
            break;
        }
        case OP_ADD_DYN_IDX_CONST: {
            double *dst = (double *)ptrs[op->out_buf];
            npy_intp idx = dyn[op->dyn_idx];
            if (idx < 0) idx += op->n;
            if ((uint64_t)idx >= (uint64_t)op->n) goto runtime_fallback;
            dst[idx * op->k + op->m] += op->c0;
            break;
        }
        case OP_GET_DYN_IDX_SCALAR: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            npy_intp idx = dyn[op->dyn_idx];
            if (idx < 0) idx += op->n;
            if ((uint64_t)idx >= (uint64_t)op->n) goto runtime_fallback;
            npy_intp es = (npy_intp)dtype_itemsize(sb->typenum);
            const char *src = (const char *)ptrs[op->in_bufs[0]] + (idx * op->k + op->m) * es;
            copy_scalar_bytes(&scalars[op->out_buf], src, sb->typenum);
            break;
        }
        case OP_GATHER_2D_ARANGE: {
            npy_intp M = op->n, N = op->k;
            const double *src = (const double *)ptrs[op->in_bufs[0]];
            const int64_t *idx = (const int64_t *)ptrs[op->in_bufs[1]];
            double *out = (double *)ptrs[op->out_buf];
            for (npy_intp r = 0; r < M; r++) {
                int64_t c = idx[r];
                if (c < 0) c += N;
                if ((uint64_t)c >= (uint64_t)N) {
                    goto runtime_fallback;
                }
                out[r] = src[r * N + c];
            }
            break;
        }
        case OP_SCATTER_ADD_2D_ARANGE: {
            npy_intp M = op->n, N = op->k;
            double *dst = (double *)ptrs[op->out_buf];
            const int64_t *idx = (const int64_t *)ptrs[op->in_bufs[0]];
            double val = op->c0;
            for (npy_intp r = 0; r < M; r++) {
                int64_t c = idx[r];
                if (c < 0) c += N;
                if ((uint64_t)c >= (uint64_t)N) {
                    goto runtime_fallback;
                }
                dst[r * N + c] += val;
            }
            break;
        }
        case OP_MASK_ZERO_LE: {
            npy_intp n = op->n;
            double *dst = (double *)ptrs[op->out_buf];
            const double *cond = (const double *)ptrs[op->in_bufs[0]];
            double thr = op->c0;
            double rep = op->c1;
            if (dst != cond) {
                mask_zero_le_restrict(dst, cond, n, thr, rep);
            } else {
                for (npy_intp j = 0; j < n; j++) {
                    double v = dst[j];
                    dst[j] = islessequal(cond[j], thr) ? rep : v;
                }
            }
            break;
        }
        case OP_CLIP_INPLACE: {
            clip_inplace_vec((double *)ptrs[op->out_buf], op->n, op->c0, op->c1);
            break;
        }
        case OP_SCALAR_UNARY: {
            double v = op->in_scalar0 >= 0 ? scalars[op->in_scalar0].u.d : op->c0;
            double r = v;
            switch (op->subop) {
            case SUNARY_NEG:  r = -v; break;
            case SUNARY_LOG:  r = log(v); break;
            case SUNARY_EXP:  r = exp(v); break;
            case SUNARY_SQRT: r = sqrt(v); break;
            case SUNARY_TANH: r = tanh(v); break;
            }
            scalar_set_double(&scalars[op->out_buf], r);
            break;
        }
        case OP_SCALAR_BINARY: {
            double a = op->in_scalar0 >= 0 ? scalars[op->in_scalar0].u.d : op->c0;
            double b = op->in_scalar1 >= 0 ? scalars[op->in_scalar1].u.d : op->c1;
            double r = 0.0;
            switch (op->subop) {
            case SBIN_ADD: r = a + b; break;
            case SBIN_SUB: r = a - b; break;
            case SBIN_MUL: r = a * b; break;
            case SBIN_DIV: r = a / b; break;
            }
            scalar_set_double(&scalars[op->out_buf], r);
            break;
        }
        case OP_BUF_TO_SCALAR: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            copy_scalar_bytes(&scalars[op->out_buf], ptrs[op->in_bufs[0]], sb->typenum);
            break;
        }
        case OP_OUTER_ADD_K1: {
            outer_add_k1((const double *)ptrs[op->in_bufs[0]],
                         (const double *)ptrs[op->in_bufs[1]],
                         (double *)ptrs[op->out_buf], op->n, op->m);
            break;
        }
        case OP_UFUNC_UNARY_GEN: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            exec_unary_gen(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf], fn, data,
                           op->in_typenums[0], op->out_typenum);
            break;
        }
        case OP_UFUNC_BINARY_GEN: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            int scalar0 = op->in_bufs[0] < 0;
            int scalar1 = op->in_bufs[1] < 0;
            unsigned char s0buf[16], s1buf[16];
            const BufSpec *in0 = scalar0 ? NULL : &t->bufs[op->in_bufs[0]];
            const BufSpec *in1 = scalar1 ? NULL : &t->bufs[op->in_bufs[1]];
            if (scalar0) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                scalar_to_bytes(sv, op->in_typenums[0], s0buf);
            }
            if (scalar1) {
                const ScalarVal *sv = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                scalar_to_bytes(sv, op->in_typenums[1], s1buf);
            }
            exec_binary_gen(in0, in1, &t->bufs[op->out_buf],
                            s0buf, s1buf, scalar0, scalar1, fn, data,
                            op->in_typenums[0], op->in_typenums[1], op->out_typenum);
            break;
        }
        case OP_MATMUL_GEN: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            exec_matmul_gen(&t->bufs[op->in_bufs[0]], &t->bufs[op->in_bufs[1]],
                            &t->bufs[op->out_buf], fn, data);
            break;
        }
        case OP_REDUCE_LAST: {
            if (!exec_reduce_last(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf],
                                  op->subop, op->in_typenums[0], op->n)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_ARGMIN_LAST: {
            if (!exec_argmin_last(&t->bufs[op->in_bufs[0]], dyn, op->dyn_idx,
                                  op->subop, op->in_typenums[0])) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_COPY_STRIDED: {
            exec_copy_strided(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf]);
            break;
        }
        case OP_COPY_VIEW: {
            exec_copy_view(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf]);
            break;
        }
        case OP_CONST_BYTES: {
            if (op->const_bytes != NULL) {
                Py_ssize_t n = PyBytes_GET_SIZE(op->const_bytes);
                memcpy(ptrs[op->out_buf], PyBytes_AS_STRING(op->const_bytes), (size_t)n);
            }
            break;
        }
        case OP_UFUNC_SCALAR_GEN: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            int nin = op->subop;
            unsigned char inbuf[2][16];
            unsigned char outbuf[16];
            memset(outbuf, 0, sizeof(outbuf));
            char *args[3] = {NULL, NULL, NULL};
            if (nin == 1) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                scalar_to_bytes(sv, op->in_typenums[0], inbuf[0]);
                args[0] = (char *)inbuf[0];
                args[1] = (char *)outbuf;
            } else {
                const ScalarVal *sv0 = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                const ScalarVal *sv1 = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                scalar_to_bytes(sv0, op->in_typenums[0], inbuf[0]);
                scalar_to_bytes(sv1, op->in_typenums[1], inbuf[1]);
                args[0] = (char *)inbuf[0];
                args[1] = (char *)inbuf[1];
                args[2] = (char *)outbuf;
            }
            npy_intp dims[1] = {1};
            npy_intp steps[3] = {0, 0, 0};
            fn(args, dims, steps, data);
            copy_scalar_bytes(&scalars[op->out_buf], outbuf, op->out_typenum);
            break;
        }
        case OP_SET_STATIC_IDX_SCALAR: {
            const BufSpec *db = &t->bufs[op->out_buf];
            npy_intp es = (npy_intp)dtype_itemsize(db->typenum);
            char *dst = (char *)ptrs[op->out_buf] + op->m * es;
            if (op->in_scalar0 >= 0) {
                const ScalarVal *sv = &scalars[op->in_scalar0];
                unsigned char tmp[16];
                scalar_to_bytes(sv, db->typenum, tmp);
                memcpy(dst, tmp, (size_t)es);
            } else {
                scalar_to_bytes(&op->c0v, db->typenum, dst);
            }
            break;
        }
        case OP_CAST_GEN: {
            exec_cast_gen(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf],
                          op->in_typenums[0], op->out_typenum);
            break;
        }
        case OP_SET_DYN_IDX_SCALAR: {
            const BufSpec *db = &t->bufs[op->out_buf];
            npy_intp idx = dyn[op->dyn_idx];
            if (idx < 0) idx += op->n;
            if ((uint64_t)idx >= (uint64_t)op->n) goto runtime_fallback;
            npy_intp es = (npy_intp)dtype_itemsize(db->typenum);
            char *dst = (char *)ptrs[op->out_buf] + (idx * op->k + op->m) * es;
            if (op->in_scalar0 >= 0) {
                const ScalarVal *sv = &scalars[op->in_scalar0];
                unsigned char tmp[16];
                scalar_to_bytes(sv, db->typenum, tmp);
                memcpy(dst, tmp, (size_t)es);
            } else {
                scalar_to_bytes(&op->c0v, db->typenum, dst);
            }
            break;
        }
        case OP_FUSED_SCALAR_LOOP: {
            if (!exec_fused_scalar_loop(t, op, ptrs)) goto runtime_fallback;
            break;
        }
        }
        pc++;
    }

    /* Check hardware FP flags against active np.errstate mask. */
    if ((fp_flags_read() & err_mask) != 0) {
        fp_flags_clear();
        g_stats.fp_fallbacks++;
        goto discard_and_fallback;
    }

    PyObject *ret = build_return_node(t, t->ret_root);
    if (ret == NULL) {
        tape_discard_outputs(t);
        return -1;
    }
    /* Clean replay: commit mutated input roots and release all transient storage. */
    for (int i = 0; i < t->n_bufs; i++) {
        BufSpec *b = &t->bufs[i];
        if (b->kind == BUF_INPUT && b->mutated && b->shadow_ptr != NULL) {
            if (b->nelems > 0) {
                memcpy(b->orig_ptr, b->shadow_ptr, b->nbytes);
            }
            free(b->shadow_ptr);
            b->shadow_ptr = NULL;
            b->orig_ptr = NULL;
        }
    }
    for (int i = 0; i < t->n_bufs; i++) {
        Py_CLEAR(t->out_arrs[i]);
    }
    tape_release_lazy_refs(t);
    *out_result = ret;
    return 1;

runtime_fallback:
    g_stats.runtime_fallbacks++;
discard_and_fallback:
    tape_discard_outputs(t);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* CPython 3.12–3.14 PEP 523 frame evaluation hook                           */
/* ------------------------------------------------------------------------- */

#if REPLAY_SUPPORTED

static int
code_is_permanently_ineligible(PyCodeObject *code)
{
    if ((code->co_flags & CO_OPTIMIZED) == 0 ||
        (code->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR |
                           CO_ITERABLE_COROUTINE | CO_VARARGS | CO_VARKEYWORDS))) {
        return 1;
    }
    if (code->co_kwonlyargcount != 0 || code->co_argcount > MAX_ARGS) {
        return 1;
    }
    if (code->co_filename != NULL && PyUnicode_Check(code->co_filename)) {
        const char *fn = PyUnicode_AsUTF8(code->co_filename);
        if (fn != NULL) {
            if (strncmp(fn, "<frozen", 7) == 0 ||
                strstr(fn, "/numpy/") != NULL ||
                (strstr(fn, "/prototypes/lazy/") != NULL &&
                 strstr(fn, "/prototypes/lazy/programs/") == NULL) ||
                strstr(fn, "/lib/python") != NULL ||
                strstr(fn, "/hotkernels/src/") != NULL) {
                return 1;
            }
        }
    }
    return 0;
}

static int
is_lazy_array_object(PyObject *v)
{
    if (v == NULL) {
        return 0;
    }
    const char *name = Py_TYPE(v)->tp_name;
    return strcmp(name, "LazyArray") == 0 || strcmp(name, "prototypes.lazy.LazyArray") == 0;
}

static int
args_or_globals_suggest_numpy(PyCodeObject *code, struct _PyInterpreterFrame *frame, PyObject *f_globals)
{
    for (int i = 0; i < code->co_argcount; i++) {
        PyObject *v = frame_local_get(frame, i);
        if (v != NULL && (PyArray_CheckExact(v) || PyDict_CheckExact(v) || PyList_CheckExact(v)
                          || is_lazy_array_object(v))) {
            return 1;
        }
    }
    if (f_globals != NULL && PyDict_Check(f_globals) && numpy_module != NULL) {
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(f_globals, &pos, &k, &v)) {
            if (v == numpy_module || PyArray_CheckExact(v) || is_lazy_array_object(v)) {
                return 1;
            }
        }
    }
    return 0;
}

static PyObject *
invoke_trace_callback(PyThreadState *tstate, struct _PyInterpreterFrame *frame, CodeEntry *entry)
{
    PyCodeObject *code = frame_get_code(frame);
    int nargs = code->co_argcount;
    PyObject *func = frame_get_func_new_ref(frame);
    if (func == NULL || !PyFunction_Check(func) || trace_callback == NULL) {
        Py_XDECREF(func);
        entry->rejected = 1;
        return _PyEval_EvalFrameDefault(tstate, frame, 0);
    }

    PyObject *args_tup = PyTuple_New(nargs);
    if (args_tup == NULL) {
        Py_DECREF(func);
        return NULL;
    }
    for (int i = 0; i < nargs; i++) {
        PyObject *v = frame_local_new_ref(frame, i);
        if (v == NULL) {
            Py_DECREF(args_tup);
            Py_DECREF(func);
            if (PyErr_Occurred()) {
                return NULL;
            }
            entry->rejected = 1;
            return _PyEval_EvalFrameDefault(tstate, frame, 0);
        }
        PyTuple_SET_ITEM(args_tup, i, v);
    }

    PyObject *f_globals = frame->f_globals;
    PyObject *f_builtins = frame->f_builtins;
    Py_XINCREF(f_globals);
    Py_XINCREF(f_builtins);

    /* Clear & pop the frame BEFORE calling trace_callback so Python's stack is clean. */
    frame_clear_and_pop_fast(tstate, frame);

    g_stats.traces++;
    in_trace = 1;
    PyObject *cb_args[4] = {func, args_tup, f_globals ? f_globals : Py_None, f_builtins ? f_builtins : Py_None};
    PyObject *res = PyObject_Vectorcall(trace_callback, cb_args, 4, NULL);
    in_trace = 0;

    if (res == trace_aborted_sentinel) {
        Py_DECREF(res);
        /* Run the original call AFTER resetting in_trace so nested hot functions still replay! */
        res = PyObject_CallObject(func, args_tup);
    }

    Py_DECREF(func);
    Py_DECREF(args_tup);
    Py_XDECREF(f_globals);
    Py_XDECREF(f_builtins);
    return res;
}

static PyObject *
replay_eval_frame(PyThreadState *tstate, struct _PyInterpreterFrame *frame, int throwflag)
{
    if (throwflag || in_trace || !replay_enabled) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    PyCodeObject *code = frame_get_code(frame);
    if (code == NULL) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    void *extra = NULL;
    if (PyUnstable_Code_GetExtra((PyObject *)code, code_extra_index, &extra) < 0) {
        PyErr_Clear();
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    if (extra == REJECTED_SENTINEL) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    if (frame_is_instrumented(tstate, code) || !frame_can_pop_fast(tstate, frame)) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    CodeEntry *entry = (CodeEntry *)extra;
    if (entry == NULL) {
        if (code_is_permanently_ineligible(code)) {
            PyUnstable_Code_SetExtra((PyObject *)code, code_extra_index, REJECTED_SENTINEL);
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        entry = (CodeEntry *)calloc(1, sizeof(CodeEntry));
        if (entry == NULL) {
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        entry->gen = replay_generation;
        if (PyUnstable_Code_SetExtra((PyObject *)code, code_extra_index, entry) < 0) {
            PyErr_Clear();
            free(entry);
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        if (!args_or_globals_suggest_numpy(code, frame, frame->f_globals)) {
            entry->rejected = 1;
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        entry->calls = 1;
        if (warmup_calls > 1) {
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        return invoke_trace_callback(tstate, frame, entry);
    }

    if (entry->gen != replay_generation) {
        code_entry_clear_tapes(entry);
        entry->gen = replay_generation;
        entry->calls = 0;
        entry->rejected = 0;
        entry->trace_fails = 0;
    }

    if (entry->rejected) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    /* Fast path: try compiled tapes first. */
    if (entry->n_tapes > 0) {
        for (int i = 0; i < entry->n_tapes; i++) {
            Tape *tape = entry->tapes[i];
            if (tape_check_guards(tape, frame, frame->f_globals, frame->f_builtins)) {
                PyObject *res = NULL;
                int rc = tape_execute(tape, &res);
                if (rc == 1) {
                    g_stats.hits++;
                    frame_clear_and_pop_fast(tstate, frame);
                    return res;
                }
                if (rc < 0) {
                    frame_clear_and_pop_fast(tstate, frame);
                    return NULL;
                }
                /* Transactional FP/bounds fallback -> run normal Python frame! */
                return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
            }
        }
        g_stats.misses++;
        int has_dead = 0;
        for (int i = 0; i < entry->n_tapes; i++) {
            if (entry->tapes[i]->globals_wd == NULL || !entry->tapes[i]->globals_wd->alive) {
                has_dead = 1;
                break;
            }
        }
        if ((entry->n_tapes < MAX_TAPES || has_dead) && entry->trace_fails < MAX_TRACE_FAILS) {
            return invoke_trace_callback(tstate, frame, entry);
        }
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    /* Warmup counter: trigger trace once calls reaches warmup_calls. */
    entry->calls++;
    if (entry->calls == (uint32_t)warmup_calls) {
        return invoke_trace_callback(tstate, frame, entry);
    }
    return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
}

#endif /* REPLAY_SUPPORTED */

/* ------------------------------------------------------------------------- */
/* Tape compilation from Python spec dict                                    */
/* ------------------------------------------------------------------------- */

static int
find_ufunc_dd_loop(PyUFuncObject *u, int nin)
{
    for (int i = 0; i < u->ntypes; i++) {
        const char *t = u->types + i * u->nargs;
        if (nin == 1 && t[0] == NPY_DOUBLE && t[1] == NPY_DOUBLE) {
            return i;
        }
        if (nin == 2 && t[0] == NPY_DOUBLE && t[1] == NPY_DOUBLE && t[2] == NPY_DOUBLE) {
            return i;
        }
    }
    return -1;
}

static int
find_ufunc_typed_loop(PyUFuncObject *u, const int *in_types, int out_type, int nin)
{
    for (int i = 0; i < u->ntypes; i++) {
        const char *t = u->types + i * u->nargs;
        int ok = ((int)(unsigned char)t[nin] == out_type);
        for (int j = 0; ok && j < nin; j++) {
            if ((int)(unsigned char)t[j] != in_types[j]) ok = 0;
        }
        if (ok) return i;
    }
    return -1;
}

static int
parse_scalar_value(PyObject *obj, int typenum, ScalarVal *out)
{
    memset(out, 0, sizeof(*out));
    out->typenum = typenum;
    switch (typenum) {
    case NPY_DOUBLE:
        out->u.d = PyFloat_AsDouble(obj);
        if (out->u.d == -1.0 && PyErr_Occurred()) return -1;
        return 0;
    case NPY_FLOAT: {
        double v = PyFloat_AsDouble(obj);
        if (v == -1.0 && PyErr_Occurred()) return -1;
        out->u.f = (float)v;
        return 0;
    }
    case NPY_CDOUBLE: {
        Py_complex z;
        if (PyComplex_Check(obj)) {
            z = PyComplex_AsCComplex(obj);
        } else {
            double re = PyFloat_AsDouble(obj);
            if (re == -1.0 && PyErr_Occurred()) return -1;
            z.real = re; z.imag = 0.0;
        }
        if (PyErr_Occurred()) return -1;
        out->u.z.re = z.real;
        out->u.z.im = z.imag;
        return 0;
    }
    case NPY_INT64:
        out->u.i = (int64_t)PyLong_AsLongLong(obj);
        if (out->u.i == -1 && PyErr_Occurred()) return -1;
        return 0;
    case NPY_BOOL: {
        int b = PyObject_IsTrue(obj);
        if (b < 0) return -1;
        out->u.b = (npy_bool)b;
        return 0;
    }
    default:
        return -1;
    }
}

static int
parse_int_tuple(PyObject *seq, npy_intp *out, int max_n)
{
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n > max_n) return -1;
    for (Py_ssize_t i = 0; i < n; i++) {
        out[i] = PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(seq, i));
        if (out[i] == -1 && PyErr_Occurred()) return -1;
    }
    return (int)n;
}

static PyObject *
py_register_tape(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *code_obj, *spec;
    if (!PyArg_ParseTuple(args, "O!O!", &PyCode_Type, &code_obj, &PyDict_Type, &spec)) {
        return NULL;
    }
#if !REPLAY_SUPPORTED
    Py_RETURN_FALSE;
#else
    void *extra = NULL;
    if (PyUnstable_Code_GetExtra(code_obj, code_extra_index, &extra) < 0) {
        return NULL;
    }
    CodeEntry *entry = (extra == NULL || extra == REJECTED_SENTINEL) ? NULL : (CodeEntry *)extra;
    if (entry == NULL) {
        entry = (CodeEntry *)calloc(1, sizeof(CodeEntry));
        if (entry == NULL) return PyErr_NoMemory();
        entry->gen = replay_generation;
        if (PyUnstable_Code_SetExtra(code_obj, code_extra_index, entry) < 0) {
            free(entry);
            return NULL;
        }
    }
    if (entry->n_tapes >= MAX_TAPES) {
        /* Evict any stale tape whose globals dict died, or oldest tape (FIFO). */
        int evict = 0;
        for (int i = 0; i < entry->n_tapes; i++) {
            if (entry->tapes[i]->globals_wd == NULL || !entry->tapes[i]->globals_wd->alive) {
                evict = i;
                break;
            }
        }
        tape_free(entry->tapes[evict]);
        for (int i = evict; i < entry->n_tapes - 1; i++) {
            entry->tapes[i] = entry->tapes[i + 1];
        }
        entry->n_tapes--;
    }

    Tape *t = (Tape *)calloc(1, sizeof(Tape));
    if (t == NULL) return PyErr_NoMemory();

    PyObject *f_globals = PyDict_GetItemString(spec, "globals");
    PyObject *f_builtins = PyDict_GetItemString(spec, "builtins");
    t->globals_wd = watch_dict_acquire(f_globals);
    t->builtins_wd = watch_dict_acquire(f_builtins);
    if (t->globals_wd == NULL || t->builtins_wd == NULL) {
        tape_free(t);
        Py_RETURN_FALSE;
    }
    t->globals_ver = t->globals_wd->ver;
    t->expected_globals = f_globals;
    PyObject *gg = PyDict_GetItemString(spec, "global_guards");
    if (gg != NULL && PyList_Check(gg)) {
        t->n_global_guards = (int)PyList_GET_SIZE(gg);
        if (t->n_global_guards > 0) {
            t->global_guard_keys = (PyObject **)calloc((size_t)t->n_global_guards, sizeof(PyObject *));
            t->global_guard_vals = (PyObject **)calloc((size_t)t->n_global_guards, sizeof(PyObject *));
            if (!t->global_guard_keys || !t->global_guard_vals) goto oom;
            for (int i = 0; i < t->n_global_guards; i++) {
                PyObject *pair = PyList_GET_ITEM(gg, i);
                PyObject *k = PyTuple_GET_ITEM(pair, 0);
                PyObject *v = PyTuple_GET_ITEM(pair, 1);
                t->global_guard_keys[i] = Py_NewRef(k);
                /* Sentinel Py_NotImplemented means key must be absent from f_globals. */
                t->global_guard_vals[i] = (v == Py_NotImplemented) ? NULL : Py_NewRef(v);
            }
        }
    }
    t->builtins_ver = t->builtins_wd->ver;
    t->expected_builtins = f_builtins;
    t->n_args = (int)PyLong_AsLong(PyDict_GetItemString(spec, "n_args"));
    t->n_scalars = (int)PyLong_AsLong(PyDict_GetItemString(spec, "n_scalars"));
    t->n_dyn_ints = (int)PyLong_AsLong(PyDict_GetItemString(spec, "n_dyn_ints"));
    if (t->n_scalars > 0) {
        t->scalars = (ScalarVal *)calloc((size_t)t->n_scalars, sizeof(ScalarVal));
        if (t->scalars == NULL) goto oom;
        for (int si = 0; si < t->n_scalars; si++) scalar_set_double(&t->scalars[si], 0.0);
    }
    if (t->n_dyn_ints > 0) {
        t->dyn_ints = (npy_intp *)calloc((size_t)t->n_dyn_ints, sizeof(npy_intp));
        if (t->dyn_ints == NULL) goto oom;
    }

    /* Buffers */
    PyObject *bufs_list = PyDict_GetItemString(spec, "bufs");
    t->n_bufs = (int)PyList_GET_SIZE(bufs_list);
    t->bufs = (BufSpec *)calloc((size_t)(t->n_bufs ? t->n_bufs : 1), sizeof(BufSpec));
    t->live_ptrs = (void **)calloc((size_t)(t->n_bufs ? t->n_bufs : 1), sizeof(void *));
    t->out_arrs = (PyArrayObject **)calloc((size_t)(t->n_bufs ? t->n_bufs : 1), sizeof(PyArrayObject *));
    if (!t->bufs || !t->live_ptrs || !t->out_arrs) goto oom;
    PyObject *tmp_kind = NULL;
    for (int i = 0; i < t->n_bufs; i++) {
        PyObject *b = PyList_GET_ITEM(bufs_list, i);
        BufSpec *bs = &t->bufs[i];
        bs->kind = (int)PyLong_AsLong(PyDict_GetItemString(b, "kind"));
        bs->typenum = (int)PyLong_AsLong(PyDict_GetItemString(b, "typenum"));
        bs->parent = -1;
        bs->offset = 0;
        PyObject *shape = PyDict_GetItemString(b, "shape");
        bs->ndim = parse_int_tuple(shape, bs->dims, MAX_DIMS);
        if (bs->ndim < 0) goto fail;
        npy_intp ne = 1;
        for (int d = 0; d < bs->ndim; d++) ne *= bs->dims[d];
        bs->nelems = ne;
        size_t esz = (size_t)dtype_itemsize(bs->typenum);
        bs->nbytes = (size_t)(ne > 0 ? ne : 1) * esz;
        PyObject *bstrides = PyDict_GetItemString(b, "strides");
        if (bstrides != NULL && bstrides != Py_None) {
            if (parse_int_tuple(bstrides, bs->strides, MAX_DIMS) != bs->ndim) goto fail;
        } else {
            npy_intp stride = (npy_intp)esz;
            for (int d = bs->ndim - 1; d >= 0; d--) {
                bs->strides[d] = stride;
                stride *= bs->dims[d];
            }
        }
        if ((tmp_kind = PyDict_GetItemString(b, "parent")) != NULL) bs->parent = (int)PyLong_AsLong(tmp_kind);
        if ((tmp_kind = PyDict_GetItemString(b, "offset")) != NULL) bs->offset = PyLong_AsSsize_t(tmp_kind);
        if ((tmp_kind = PyDict_GetItemString(b, "mutated")) != NULL) bs->mutated = PyObject_IsTrue(tmp_kind);
        bs->dyn_nterms = 0;
        PyObject *dyn_terms = PyDict_GetItemString(b, "dyn_terms");
        if (dyn_terms != NULL && dyn_terms != Py_None) {
            PyObject *terms_seq = PySequence_Fast(dyn_terms, "dyn_terms must be a sequence");
            if (terms_seq == NULL) goto fail;
            Py_ssize_t nt = PySequence_Fast_GET_SIZE(terms_seq);
            if (nt > MAX_DIM_TERMS) {
                Py_DECREF(terms_seq);
                goto fail;
            }
            for (Py_ssize_t ti = 0; ti < nt; ti++) {
                PyObject *pair = PySequence_Fast_GET_ITEM(terms_seq, ti);
                PyObject *slot_obj = PySequence_GetItem(pair, 0);
                PyObject *coeff_obj = PySequence_GetItem(pair, 1);
                if (slot_obj == NULL || coeff_obj == NULL) {
                    Py_XDECREF(slot_obj);
                    Py_XDECREF(coeff_obj);
                    Py_DECREF(terms_seq);
                    goto fail;
                }
                bs->dyn_slots[ti] = (int)PyLong_AsLong(slot_obj);
                bs->dyn_coeffs[ti] = PyLong_AsSsize_t(coeff_obj);
                Py_DECREF(slot_obj);
                Py_DECREF(coeff_obj);
                bs->dyn_nterms = ti + 1;
            }
            Py_DECREF(terms_seq);
        }
        if (bs->kind == BUF_SCRATCH) {
            size_t alloc_sz = ((bs->nbytes + SCRATCH_ALIGN - 1) / SCRATCH_ALIGN) * SCRATCH_ALIGN;
            if (posix_memalign(&bs->scratch_ptr, SCRATCH_ALIGN, alloc_sz) != 0) {
                bs->scratch_ptr = NULL;
                goto oom;
            }
            memset(bs->scratch_ptr, 0, alloc_sz);
        }
    }

    /* Inputs */
    PyObject *ins_list = PyDict_GetItemString(spec, "inputs");
    t->n_inputs = (int)PyList_GET_SIZE(ins_list);
    t->inputs = (InputSpec *)calloc((size_t)(t->n_inputs ? t->n_inputs : 1), sizeof(InputSpec));
    if (!t->inputs) goto oom;
    for (int i = 0; i < t->n_inputs; i++) {
        PyObject *d = PyList_GET_ITEM(ins_list, i);
        InputSpec *in = &t->inputs[i];
        in->kind = (int)PyLong_AsLong(PyDict_GetItemString(d, "kind"));
        in->arg_idx = (int)PyLong_AsLong(PyDict_GetItemString(d, "arg_idx"));
        in->dict_fast_idx = -1;
        if (in->kind == IN_ARG_ARRAY || in->kind == IN_DICT_ARRAY || in->kind == IN_GLOBAL_ARRAY
                || in->kind == IN_LAZY_ARRAY) {
            in->buf_id = (int)PyLong_AsLong(PyDict_GetItemString(d, "buf_id"));
            in->typenum = (int)PyLong_AsLong(PyDict_GetItemString(d, "typenum"));
            in->ndim = parse_int_tuple(PyDict_GetItemString(d, "shape"), in->dims, MAX_DIMS);
            if (in->ndim < 0) goto fail;
            if (parse_int_tuple(PyDict_GetItemString(d, "strides"), in->strides, MAX_DIMS) != in->ndim) goto fail;
            PyObject *key = PyDict_GetItemString(d, "key");
            if (key != NULL && key != Py_None) {
                in->key = Py_NewRef(key);
            }
            PyObject *dfi = PyDict_GetItemString(d, "dict_fast_idx");
            if (dfi != NULL && dfi != Py_None) {
                in->dict_fast_idx = (int)PyLong_AsLong(dfi);
            }
            PyObject *carr = PyDict_GetItemString(d, "cached_arr");
            if (carr != NULL && PyArray_CheckExact(carr)) {
                in->cached_arr = (PyArrayObject *)carr; /* borrowed; valid while watched dict matches */
            }
            if (in->kind == IN_LAZY_ARRAY) {
                PyObject *extract = PyDict_GetItemString(d, "extract");
                if (extract == NULL) goto fail;
                in->extract = Py_NewRef(extract);
            }
        } else if (in->kind == IN_DICT_FAST) {
            PyObject *dobj = PyDict_GetItemString(d, "dict_obj");
            in->dict_wd = watch_dict_acquire(dobj);
            if (in->dict_wd != NULL) {
                in->dict_ver = in->dict_wd->ver;
                in->cached_dict = dobj;
            }
        } else if (in->kind == IN_MODULE) {
            PyObject *mobj = PyDict_GetItemString(d, "module_obj");
            if (mobj == NULL) goto fail;
            in->expected_module = Py_NewRef(mobj);
        } else if (in->kind == IN_INT_LIST) {
            in->list_len = (int)PyLong_AsLong(PyDict_GetItemString(d, "list_len"));
            in->dyn_offset = (int)PyLong_AsLong(PyDict_GetItemString(d, "dyn_offset"));
            PyObject *bounds = PyDict_GetItemString(d, "bounds");
            if (bounds != NULL && PySequence_Check(bounds)) {
                in->dyn_bounds = (npy_intp *)calloc((size_t)(in->list_len ? in->list_len : 1), sizeof(npy_intp));
                if (!in->dyn_bounds) goto oom;
                for (int j = 0; j < in->list_len; j++) {
                    PyObject *item = PySequence_Fast_GET_ITEM(bounds, j);
                    in->dyn_bounds[j] = PyLong_AsSsize_t(item);
                }
            }
        } else if (in->kind == IN_SCALAR_INT) {
            in->expected_int = (int64_t)PyLong_AsLongLong(PyDict_GetItemString(d, "value"));
        } else if (in->kind == IN_SCALAR_FLOAT || in->kind == IN_NP_FLOAT64) {
            double dv = PyFloat_AsDouble(PyDict_GetItemString(d, "value"));
            memcpy(&in->expected_float_bits, &dv, sizeof(dv));
        }
    }

    /* Ops */
    PyObject *ops_list = PyDict_GetItemString(spec, "ops");
    t->n_ops = (int)PyList_GET_SIZE(ops_list);
    t->ops = (TapeOp *)calloc((size_t)(t->n_ops ? t->n_ops : 1), sizeof(TapeOp));
    if (!t->ops) goto oom;
    for (int i = 0; i < t->n_ops; i++) {
        PyObject *o = PyList_GET_ITEM(ops_list, i);
        TapeOp *op = &t->ops[i];
        op->opcode = (int)PyLong_AsLong(PyDict_GetItemString(o, "opcode"));
        op->flap_index = -1;
        PyObject *tmp;
        if ((tmp = PyDict_GetItemString(o, "subop")) != NULL) op->subop = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "out")) != NULL) op->out_buf = (int)PyLong_AsLong(tmp);
        op->in_scalar0 = -1;
        op->in_scalar1 = -1;
        if ((tmp = PyDict_GetItemString(o, "in_scalar0")) != NULL && tmp != Py_None) op->in_scalar0 = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "in_scalar1")) != NULL && tmp != Py_None) op->in_scalar1 = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "c0")) != NULL) {
            op->c0 = PyFloat_AsDouble(tmp);
            scalar_set_double(&op->c0v, op->c0);
        }
        if ((tmp = PyDict_GetItemString(o, "c1")) != NULL) {
            op->c1 = PyFloat_AsDouble(tmp);
            scalar_set_double(&op->c1v, op->c1);
        }
        if ((tmp = PyDict_GetItemString(o, "c0_typenum")) != NULL && tmp != Py_None) {
            int tn = (int)PyLong_AsLong(tmp);
            if (parse_scalar_value(PyDict_GetItemString(o, "c0v"), tn, &op->c0v) < 0) goto fail;
        }
        if ((tmp = PyDict_GetItemString(o, "c1_typenum")) != NULL && tmp != Py_None) {
            int tn = (int)PyLong_AsLong(tmp);
            if (parse_scalar_value(PyDict_GetItemString(o, "c1v"), tn, &op->c1v) < 0) goto fail;
        }
        if ((tmp = PyDict_GetItemString(o, "in_typenums")) != NULL) {
            Py_ssize_t nb = PySequence_Fast_GET_SIZE(tmp);
            if (nb > 2) goto fail;
            for (Py_ssize_t j = 0; j < nb; j++) {
                op->in_typenums[j] = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(tmp, j));
            }
        }
        if ((tmp = PyDict_GetItemString(o, "out_typenum")) != NULL && tmp != Py_None) {
            op->out_typenum = (int)PyLong_AsLong(tmp);
        }
        if ((tmp = PyDict_GetItemString(o, "data")) != NULL && tmp != Py_None) {
            if (!PyBytes_Check(tmp)) goto fail;
            op->const_bytes = Py_NewRef(tmp);
        }
        if ((tmp = PyDict_GetItemString(o, "n")) != NULL) op->n = PyLong_AsSsize_t(tmp);
        if ((tmp = PyDict_GetItemString(o, "k")) != NULL) op->k = PyLong_AsSsize_t(tmp);
        if ((tmp = PyDict_GetItemString(o, "m")) != NULL) op->m = PyLong_AsSsize_t(tmp);
        if ((tmp = PyDict_GetItemString(o, "dyn_idx")) != NULL) op->dyn_idx = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "n_vecs")) != NULL) op->n_vecs = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "n_scalars")) != NULL) op->n_scalars = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "in_bufs")) != NULL) {
            Py_ssize_t nb = PySequence_Fast_GET_SIZE(tmp);
            if (nb > MAX_FUSED_VECS) goto fail;
            for (Py_ssize_t j = 0; j < nb; j++) {
                op->in_bufs[j] = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(tmp, j));
            }
        }
        if ((tmp = PyDict_GetItemString(o, "strides")) != NULL) {
            if (parse_int_tuple(tmp, op->strides, 6) < 0) goto fail;
        }
        op->idx_ndim = 0;
        PyObject *idx_exprs = PyDict_GetItemString(o, "idx_exprs");
        if (idx_exprs != NULL && idx_exprs != Py_None) {
            PyObject *axes = PySequence_Fast(idx_exprs, "idx_exprs must be a sequence");
            if (axes == NULL) goto fail;
            Py_ssize_t na = PySequence_Fast_GET_SIZE(axes);
            if (na > MAX_DIMS) {
                Py_DECREF(axes);
                goto fail;
            }
            op->idx_ndim = (int)na;
            for (Py_ssize_t ax = 0; ax < na; ax++) {
                PyObject *item = PySequence_Fast_GET_ITEM(axes, ax);
                PyObject *const_obj = PySequence_GetItem(item, 0);
                PyObject *terms_obj = PySequence_GetItem(item, 1);
                if (const_obj == NULL || terms_obj == NULL) {
                    Py_XDECREF(const_obj);
                    Py_XDECREF(terms_obj);
                    Py_DECREF(axes);
                    goto fail;
                }
                op->idx_const[ax] = PyLong_AsSsize_t(const_obj);
                Py_DECREF(const_obj);
                PyObject *terms = PySequence_Fast(terms_obj, "idx terms must be a sequence");
                Py_DECREF(terms_obj);
                if (terms == NULL) {
                    Py_DECREF(axes);
                    goto fail;
                }
                Py_ssize_t nt = PySequence_Fast_GET_SIZE(terms);
                if (nt > MAX_DIM_TERMS) {
                    Py_DECREF(terms);
                    Py_DECREF(axes);
                    goto fail;
                }
                op->idx_nterms[ax] = (int)nt;
                for (Py_ssize_t ti = 0; ti < nt; ti++) {
                    PyObject *pair = PySequence_Fast_GET_ITEM(terms, ti);
                    PyObject *slot_obj = PySequence_GetItem(pair, 0);
                    PyObject *coeff_obj = PySequence_GetItem(pair, 1);
                    if (slot_obj == NULL || coeff_obj == NULL) {
                        Py_XDECREF(slot_obj);
                        Py_XDECREF(coeff_obj);
                        Py_DECREF(terms);
                        Py_DECREF(axes);
                        goto fail;
                    }
                    op->idx_slots[ax][ti] = (int)PyLong_AsLong(slot_obj);
                    op->idx_coeffs[ax][ti] = PyLong_AsSsize_t(coeff_obj);
                    Py_DECREF(slot_obj);
                    Py_DECREF(coeff_obj);
                }
                Py_DECREF(terms);
            }
            Py_DECREF(axes);
        }
        if (op->opcode == OP_MATMUL) {
            if (np_matmul_ufunc == NULL || np_matmul_dd_idx < 0) goto fail;
            op->ufunc = (PyUFuncObject *)Py_NewRef((PyObject *)np_matmul_ufunc);
            op->ufunc_type_idx = np_matmul_dd_idx;
        } else if (op->opcode == OP_MATMUL_GEN) {
            PyObject *uobj = PyDict_GetItemString(o, "ufunc");
            if (uobj == NULL || !PyObject_TypeCheck(uobj, &PyUFunc_Type)) goto fail;
            PyUFuncObject *u = (PyUFuncObject *)uobj;
            int idx = find_ufunc_typed_loop(u, op->in_typenums, op->out_typenum, 2);
            if (idx < 0) goto fail;
            op->ufunc = (PyUFuncObject *)Py_NewRef(uobj);
            op->ufunc_type_idx = idx;
        } else if (op->opcode == OP_UFUNC_UNARY || op->opcode == OP_UFUNC_BINARY) {
            PyObject *uobj = PyDict_GetItemString(o, "ufunc");
            if (uobj == NULL || !PyObject_TypeCheck(uobj, &PyUFunc_Type)) goto fail;
            PyUFuncObject *u = (PyUFuncObject *)uobj;
            int idx = find_ufunc_dd_loop(u, op->opcode == OP_UFUNC_UNARY ? 1 : 2);
            if (idx < 0) goto fail;
            op->ufunc = (PyUFuncObject *)Py_NewRef(uobj);
            op->ufunc_type_idx = idx;
        } else if (op->opcode == OP_UFUNC_UNARY_GEN || op->opcode == OP_UFUNC_BINARY_GEN ||
                   op->opcode == OP_UFUNC_SCALAR_GEN) {
            PyObject *uobj = PyDict_GetItemString(o, "ufunc");
            if (uobj == NULL || !PyObject_TypeCheck(uobj, &PyUFunc_Type)) goto fail;
            PyUFuncObject *u = (PyUFuncObject *)uobj;
            int nin = (op->opcode == OP_UFUNC_UNARY_GEN) ? 1 : 2;
            if (op->opcode == OP_UFUNC_SCALAR_GEN) nin = op->subop;
            int idx = find_ufunc_typed_loop(u, op->in_typenums, op->out_typenum, nin);
            if (idx < 0) goto fail;
            op->ufunc = (PyUFuncObject *)Py_NewRef(uobj);
            op->ufunc_type_idx = idx;
        } else if (op->opcode == OP_FUSED_ELEM || op->opcode == OP_FUSED_REDUCE) {
            PyObject *cap = PyDict_GetItemString(o, "fused_cap");
            if (cap == NULL || !PyCapsule_IsValid(cap, "hotkernels_fused_fn")) goto fail;
            op->fused_fn = PyCapsule_GetPointer(cap, "hotkernels_fused_fn");
            if (op->fused_fn == NULL) goto fail;
        } else if (op->opcode == OP_FUSED_SCALAR_LOOP) {
            PyObject *fd = PyDict_GetItemString(o, "flap");
            if (fd == NULL || !PyDict_Check(fd)) goto fail;
            FlapProgram *grown = (FlapProgram *)realloc(
                t->flaps, (size_t)(t->n_flaps + 1) * sizeof(FlapProgram));
            if (grown == NULL) goto oom;
            t->flaps = grown;
            FlapProgram *fp = &t->flaps[t->n_flaps];
            memset(fp, 0, sizeof(*fp));
            op->flap_index = t->n_flaps;
            t->n_flaps++;
            PyObject *fv = PyDict_GetItemString(fd, "target_dyn");
            if (fv == NULL) goto fail;
            fp->target_dyn = (int)PyLong_AsLong(fv);
            fv = PyDict_GetItemString(fd, "start");
            if (fv == NULL) goto fail;
            fp->start = (int)PyLong_AsLong(fv);
            fv = PyDict_GetItemString(fd, "count");
            if (fv == NULL) goto fail;
            fp->count = (int)PyLong_AsLong(fv);
            fv = PyDict_GetItemString(fd, "reg_slots");
            if (fv == NULL) goto fail;
            PyObject *regs = PySequence_Fast(fv, "flap reg_slots must be a sequence");
            if (regs == NULL) goto fail;
            Py_ssize_t nregs = PySequence_Fast_GET_SIZE(regs);
            if (nregs > MAX_FLAP_REGS) {
                Py_DECREF(regs);
                goto fail;
            }
            fp->n_regs = (int)nregs;
            for (Py_ssize_t ri = 0; ri < nregs; ri++) {
                fp->reg_slots[ri] = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(regs, ri));
            }
            Py_DECREF(regs);
            fv = PyDict_GetItemString(fd, "steps");
            if (fv == NULL) goto fail;
            PyObject *steps = PySequence_Fast(fv, "flap steps must be a sequence");
            if (steps == NULL) goto fail;
            Py_ssize_t nsteps = PySequence_Fast_GET_SIZE(steps);
            if (nsteps > MAX_FLAP_STEPS) {
                Py_DECREF(steps);
                goto fail;
            }
            fp->n_steps = (int)nsteps;
            for (Py_ssize_t si = 0; si < nsteps; si++) {
                PyObject *sd = PySequence_Fast_GET_ITEM(steps, si);
                if (!PyDict_Check(sd)) {
                    Py_DECREF(steps);
                    goto fail;
                }
                FlapStep *st = &fp->steps[si];
                memset(st, 0, sizeof(*st));
                st->src0_reg = -1;
                st->src1_reg = -1;
                PyObject *sv = PyDict_GetItemString(sd, "kind");
                if (sv == NULL) { Py_DECREF(steps); goto fail; }
                st->kind = (int)PyLong_AsLong(sv);
                if ((sv = PyDict_GetItemString(sd, "dst")) != NULL) st->dst_reg = (int)PyLong_AsLong(sv);
                if ((sv = PyDict_GetItemString(sd, "src0")) != NULL) st->src0_reg = (int)PyLong_AsLong(sv);
                if ((sv = PyDict_GetItemString(sd, "c0")) != NULL) st->c0 = PyFloat_AsDouble(sv);
                if ((sv = PyDict_GetItemString(sd, "src1")) != NULL) st->src1_reg = (int)PyLong_AsLong(sv);
                if ((sv = PyDict_GetItemString(sd, "c1")) != NULL) st->c1 = PyFloat_AsDouble(sv);
                if ((sv = PyDict_GetItemString(sd, "op")) != NULL) st->op = (int)PyLong_AsLong(sv);
                if ((sv = PyDict_GetItemString(sd, "buf")) != NULL) st->buf_id = (int)PyLong_AsLong(sv);
                if ((sv = PyDict_GetItemString(sd, "base")) != NULL) st->base_offset = PyLong_AsSsize_t(sv);
                if ((sv = PyDict_GetItemString(sd, "step")) != NULL) st->step_bytes = PyLong_AsSsize_t(sv);
                PyObject *terms = PyDict_GetItemString(sd, "terms");
                if (terms != NULL && terms != Py_None) {
                    PyObject *terms_seq = PySequence_Fast(terms, "flap step terms must be a sequence");
                    if (terms_seq == NULL) { Py_DECREF(steps); goto fail; }
                    Py_ssize_t nterms = PySequence_Fast_GET_SIZE(terms_seq);
                    if (nterms > MAX_FLAP_TERMS) {
                        Py_DECREF(terms_seq);
                        Py_DECREF(steps);
                        goto fail;
                    }
                    st->nterms = (int)nterms;
                    for (Py_ssize_t ti = 0; ti < nterms; ti++) {
                        PyObject *pair = PySequence_Fast_GET_ITEM(terms_seq, ti);
                        PyObject *slot_obj = PySequence_GetItem(pair, 0);
                        PyObject *coeff_obj = PySequence_GetItem(pair, 1);
                        if (slot_obj == NULL || coeff_obj == NULL) {
                            Py_XDECREF(slot_obj);
                            Py_XDECREF(coeff_obj);
                            Py_DECREF(terms_seq);
                            Py_DECREF(steps);
                            goto fail;
                        }
                        st->term_slots[ti] = (int)PyLong_AsLong(slot_obj);
                        st->term_coeffs[ti] = PyLong_AsSsize_t(coeff_obj);
                        Py_DECREF(slot_obj);
                        Py_DECREF(coeff_obj);
                    }
                    Py_DECREF(terms_seq);
                }
                if (st->kind == FLAP_LOAD || st->kind == FLAP_STORE) {
                    if (st->buf_id < 0 || st->buf_id >= t->n_bufs) {
                        Py_DECREF(steps);
                        goto fail;
                    }
                }
            }
            Py_DECREF(steps);
            if (PyErr_Occurred()) goto fail;
        }
    }

    /* Return template */
    PyObject *rets_list = PyDict_GetItemString(spec, "rets");
    t->ret_root = (int)PyLong_AsLong(PyDict_GetItemString(spec, "ret_root"));
    t->n_rets = (int)PyList_GET_SIZE(rets_list);
    t->rets = (RetNode *)calloc((size_t)(t->n_rets ? t->n_rets : 1), sizeof(RetNode));
    if (!t->rets) goto oom;
    for (int i = 0; i < t->n_rets; i++) {
        PyObject *r = PyList_GET_ITEM(rets_list, i);
        RetNode *rn = &t->rets[i];
        rn->kind = (int)PyLong_AsLong(PyDict_GetItemString(r, "kind"));
        PyObject *tmp;
        if ((tmp = PyDict_GetItemString(r, "slot")) != NULL) rn->slot = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(r, "typenum")) != NULL && tmp != Py_None) rn->typenum = (int)PyLong_AsLong(tmp);
        if (rn->kind == RET_CONST) {
            rn->const_obj = Py_NewRef(PyDict_GetItemString(r, "value"));
        } else if (rn->kind == RET_TUPLE || rn->kind == RET_LIST || rn->kind == RET_DICT) {
            PyObject *ch = PyDict_GetItemString(r, "children");
            rn->n_children = (int)PySequence_Fast_GET_SIZE(ch);
            rn->children = (int *)calloc((size_t)(rn->n_children ? rn->n_children : 1), sizeof(int));
            if (!rn->children) goto oom;
            for (int j = 0; j < rn->n_children; j++) {
                rn->children[j] = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(ch, j));
            }
            if (rn->kind == RET_DICT) {
                PyObject *ks = PyDict_GetItemString(r, "keys");
                rn->keys = (PyObject **)calloc((size_t)(rn->n_children ? rn->n_children : 1), sizeof(PyObject *));
                if (!rn->keys) goto oom;
                for (int j = 0; j < rn->n_children; j++) {
                    rn->keys[j] = Py_NewRef(PySequence_Fast_GET_ITEM(ks, j));
                }
            }
        }
    }

    if (PyErr_Occurred()) goto fail;
    entry->tapes[entry->n_tapes++] = t;
    g_stats.tapes_compiled++;
    g_stats.tape_ops += (uint64_t)t->n_ops;
    Py_RETURN_TRUE;

oom:
    tape_free(t);
    return PyErr_NoMemory();
fail:
    tape_free(t);
    if (PyErr_Occurred()) PyErr_Clear();
    Py_RETURN_FALSE;
#endif
}

static PyObject *
py_reject_code(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *code_obj;
    int permanent = 0;
    if (!PyArg_ParseTuple(args, "O!|p", &PyCode_Type, &code_obj, &permanent)) {
        return NULL;
    }
#if REPLAY_SUPPORTED
    void *extra = NULL;
    if (PyUnstable_Code_GetExtra(code_obj, code_extra_index, &extra) == 0) {
        if (extra != NULL && extra != REJECTED_SENTINEL) {
            CodeEntry *e = (CodeEntry *)extra;
            e->trace_fails++;
            if (permanent || e->trace_fails >= MAX_TRACE_FAILS) {
                e->rejected = 1;
            }
        } else if (extra == NULL && permanent) {
            PyUnstable_Code_SetExtra(code_obj, code_extra_index, REJECTED_SENTINEL);
        }
        g_stats.trace_rejects++;
    } else {
        PyErr_Clear();
    }
#endif
    Py_RETURN_NONE;
}

static PyObject *
py_enable(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *cb;
    int warmup = WARMUP_CALLS;
    if (!PyArg_ParseTuple(args, "O|i", &cb, &warmup)) {
        return NULL;
    }
#if !REPLAY_SUPPORTED
    Py_RETURN_FALSE;
#else
    if (!PyCallable_Check(cb)) {
        PyErr_SetString(PyExc_TypeError, "trace callback must be callable");
        return NULL;
    }
    warmup_calls = warmup > 0 ? warmup : 1;
    Py_XSETREF(trace_callback, Py_NewRef(cb));
    if (!replay_enabled) {
        PyInterpreterState *interp = PyInterpreterState_Get();
        prev_eval_frame = _PyInterpreterState_GetEvalFrameFunc(interp);
        _PyInterpreterState_SetEvalFrameFunc(interp, replay_eval_frame);
        replay_enabled = 1;
    }
    Py_RETURN_TRUE;
#endif
}

static PyObject *
py_disable(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
#if REPLAY_SUPPORTED
    if (replay_enabled) {
        PyInterpreterState *interp = PyInterpreterState_Get();
        _PyInterpreterState_SetEvalFrameFunc(interp, prev_eval_frame);
        prev_eval_frame = NULL;
        replay_enabled = 0;
    }
    Py_CLEAR(trace_callback);
    Py_CLEAR(cached_extobj);
#endif
    Py_RETURN_NONE;
}

static PyObject *
py_clear(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
    replay_generation++;
    memset(&g_stats, 0, sizeof(g_stats));
    Py_CLEAR(cached_extobj);
    Py_RETURN_NONE;
}

static PyObject *
py_is_enabled(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
    return PyBool_FromLong(replay_enabled);
}

static PyObject *
py_supported(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
    return PyBool_FromLong(REPLAY_SUPPORTED);
}

static PyObject *
py_stats(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "hits", (unsigned long long)g_stats.hits,
        "misses", (unsigned long long)g_stats.misses,
        "traces", (unsigned long long)g_stats.traces,
        "trace_rejects", (unsigned long long)g_stats.trace_rejects,
        "fp_fallbacks", (unsigned long long)g_stats.fp_fallbacks,
        "runtime_fallbacks", (unsigned long long)g_stats.runtime_fallbacks,
        "tapes_compiled", (unsigned long long)g_stats.tapes_compiled,
        "tape_ops", (unsigned long long)g_stats.tape_ops);
}

static PyMethodDef replay_methods[] = {
    {"enable", py_enable, METH_VARARGS, "enable(trace_callback, warmup=2) -> bool"},
    {"disable", py_disable, METH_NOARGS, "disable() -> None"},
    {"clear", py_clear, METH_NOARGS, "clear() -> None"},
    {"is_enabled", py_is_enabled, METH_NOARGS, "is_enabled() -> bool"},
    {"supported", py_supported, METH_NOARGS, "supported() -> bool"},
    {"register_tape", py_register_tape, METH_VARARGS, "register_tape(code, spec) -> bool"},
    {"reject_code", py_reject_code, METH_VARARGS, "reject_code(code, permanent=False) -> None"},
    {"stats", py_stats, METH_NOARGS, "stats() -> dict"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef replay_module = {
    PyModuleDef_HEAD_INIT,
    "_replay",
    "Zero-friction PEP 523 straight-line tape replay for CPython 3.12-3.14 GIL builds and NumPy 2.x.",
    -1,
    replay_methods,
};

PyMODINIT_FUNC
PyInit__replay(void)
{
    import_array();
    import_ufunc();

    /* Cache numpy module, np.matmul gufunc, and errstate internals. */
    numpy_module = PyImport_ImportModule("numpy");
    if (numpy_module != NULL) {
        PyObject *mm = PyObject_GetAttrString(numpy_module, "matmul");
        if (mm != NULL && PyObject_TypeCheck(mm, &PyUFunc_Type)) {
            np_matmul_ufunc = (PyUFuncObject *)mm;
            np_matmul_dd_idx = find_ufunc_dd_loop(np_matmul_ufunc, 2);
        } else {
            Py_XDECREF(mm);
            PyErr_Clear();
        }
        np_add_ufunc = PyObject_GetAttrString(numpy_module, "add");
        np_sub_ufunc = PyObject_GetAttrString(numpy_module, "subtract");
        np_mul_ufunc = PyObject_GetAttrString(numpy_module, "multiply");
        np_div_ufunc = PyObject_GetAttrString(numpy_module, "true_divide");
        if (PyErr_Occurred()) PyErr_Clear();
    } else {
        PyErr_Clear();
    }
    trace_aborted_sentinel = PyObject_CallNoArgs((PyObject *)&PyBaseObject_Type);

    PyObject *uc = PyImport_ImportModule("numpy._core._ufunc_config");
    if (uc != NULL) {
        np_extobj_cvar = PyObject_GetAttrString(uc, "_extobj_contextvar");
        Py_DECREF(uc);
        if (np_extobj_cvar == NULL) PyErr_Clear();
    } else {
        PyErr_Clear();
    }

    PyObject *mu = PyImport_ImportModule("numpy._core._multiarray_umath");
    if (mu != NULL) {
        np_get_extobj_dict = PyObject_GetAttrString(mu, "_get_extobj_dict");
        Py_DECREF(mu);
        if (np_get_extobj_dict == NULL) PyErr_Clear();
    } else {
        PyErr_Clear();
    }

#if REPLAY_SUPPORTED
    code_extra_index = PyUnstable_Eval_RequestCodeExtraIndex(code_entry_free);
    if (code_extra_index < 0) {
        return NULL;
    }
    dict_watcher_id = PyDict_AddWatcher(dict_watch_callback);
    if (dict_watcher_id < 0) {
        return NULL;
    }
#endif

    PyObject *m = PyModule_Create(&replay_module);
    if (m == NULL) {
        return NULL;
    }

    /* Export enum constants for replay.py */
    if (PyModule_AddIntConstant(m, "BUF_INPUT", BUF_INPUT) < 0 ||
        PyModule_AddIntConstant(m, "BUF_SCRATCH", BUF_SCRATCH) < 0 ||
        PyModule_AddIntConstant(m, "BUF_OUTPUT", BUF_OUTPUT) < 0 ||
        PyModule_AddIntConstant(m, "BUF_VIEW", BUF_VIEW) < 0 ||
        PyModule_AddIntConstant(m, "IN_ARG_ARRAY", IN_ARG_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_DICT_ARRAY", IN_DICT_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_GLOBAL_ARRAY", IN_GLOBAL_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_INT_LIST", IN_INT_LIST) < 0 ||
        PyModule_AddIntConstant(m, "IN_SCALAR_INT", IN_SCALAR_INT) < 0 ||
        PyModule_AddIntConstant(m, "IN_SCALAR_FLOAT", IN_SCALAR_FLOAT) < 0 ||
        PyModule_AddIntConstant(m, "IN_DICT_FAST", IN_DICT_FAST) < 0 ||
        PyModule_AddIntConstant(m, "IN_MODULE", IN_MODULE) < 0 ||
        PyModule_AddIntConstant(m, "IN_NP_FLOAT64", IN_NP_FLOAT64) < 0 ||
        PyModule_AddIntConstant(m, "IN_LAZY_ARRAY", IN_LAZY_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "OP_MATMUL", OP_MATMUL) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_UNARY", OP_UFUNC_UNARY) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_BINARY", OP_UFUNC_BINARY) < 0 ||
        PyModule_AddIntConstant(m, "OP_FUSED_ELEM", OP_FUSED_ELEM) < 0 ||
        PyModule_AddIntConstant(m, "OP_FUSED_REDUCE", OP_FUSED_REDUCE) < 0 ||
        PyModule_AddIntConstant(m, "OP_SUM_ALL", OP_SUM_ALL) < 0 ||
        PyModule_AddIntConstant(m, "OP_MEAN_ALL", OP_MEAN_ALL) < 0 ||
        PyModule_AddIntConstant(m, "OP_SUM_AXIS0", OP_SUM_AXIS0) < 0 ||
        PyModule_AddIntConstant(m, "OP_SUM_AXIS1", OP_SUM_AXIS1) < 0 ||
        PyModule_AddIntConstant(m, "OP_MAX_AXIS1", OP_MAX_AXIS1) < 0 ||
        PyModule_AddIntConstant(m, "OP_COPY", OP_COPY) < 0 ||
        PyModule_AddIntConstant(m, "OP_ZEROS", OP_ZEROS) < 0 ||
        PyModule_AddIntConstant(m, "OP_SET_DYN_IDX_CONST", OP_SET_DYN_IDX_CONST) < 0 ||
        PyModule_AddIntConstant(m, "OP_ADD_DYN_IDX_CONST", OP_ADD_DYN_IDX_CONST) < 0 ||
        PyModule_AddIntConstant(m, "OP_GET_DYN_IDX_SCALAR", OP_GET_DYN_IDX_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_GATHER_2D_ARANGE", OP_GATHER_2D_ARANGE) < 0 ||
        PyModule_AddIntConstant(m, "OP_SCATTER_ADD_2D_ARANGE", OP_SCATTER_ADD_2D_ARANGE) < 0 ||
        PyModule_AddIntConstant(m, "OP_MASK_ZERO_LE", OP_MASK_ZERO_LE) < 0 ||
        PyModule_AddIntConstant(m, "OP_CLIP_INPLACE", OP_CLIP_INPLACE) < 0 ||
        PyModule_AddIntConstant(m, "OP_SCALAR_UNARY", OP_SCALAR_UNARY) < 0 ||
        PyModule_AddIntConstant(m, "OP_SCALAR_BINARY", OP_SCALAR_BINARY) < 0 ||
        PyModule_AddIntConstant(m, "OP_BUF_TO_SCALAR", OP_BUF_TO_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_OUTER_ADD_K1", OP_OUTER_ADD_K1) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_UNARY_GEN", OP_UFUNC_UNARY_GEN) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_BINARY_GEN", OP_UFUNC_BINARY_GEN) < 0 ||
        PyModule_AddIntConstant(m, "OP_MATMUL_GEN", OP_MATMUL_GEN) < 0 ||
        PyModule_AddIntConstant(m, "OP_REDUCE_LAST", OP_REDUCE_LAST) < 0 ||
        PyModule_AddIntConstant(m, "OP_ARGMIN_LAST", OP_ARGMIN_LAST) < 0 ||
        PyModule_AddIntConstant(m, "OP_COPY_STRIDED", OP_COPY_STRIDED) < 0 ||
        PyModule_AddIntConstant(m, "OP_CONST_BYTES", OP_CONST_BYTES) < 0 ||
        PyModule_AddIntConstant(m, "OP_SET_DYN_IDX_SCALAR", OP_SET_DYN_IDX_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_CAST_GEN", OP_CAST_GEN) < 0 ||
        PyModule_AddIntConstant(m, "OP_SET_STATIC_IDX_SCALAR", OP_SET_STATIC_IDX_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_SCALAR_GEN", OP_UFUNC_SCALAR_GEN) < 0 ||
        PyModule_AddIntConstant(m, "OP_GET_DYN_ELEM", OP_GET_DYN_ELEM) < 0 ||
        PyModule_AddIntConstant(m, "OP_SET_DYN_ELEM", OP_SET_DYN_ELEM) < 0 ||
        PyModule_AddIntConstant(m, "OP_SET_DYN_CONST", OP_SET_DYN_CONST) < 0 ||
        PyModule_AddIntConstant(m, "OP_LOOP_BEGIN", OP_LOOP_BEGIN) < 0 ||
        PyModule_AddIntConstant(m, "OP_LOOP_END", OP_LOOP_END) < 0 ||
        PyModule_AddIntConstant(m, "OP_COPY_VIEW", OP_COPY_VIEW) < 0 ||
        PyModule_AddIntConstant(m, "OP_FUSED_SCALAR_LOOP", OP_FUSED_SCALAR_LOOP) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_LOAD", FLAP_LOAD) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_STORE", FLAP_STORE) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_BINARY", FLAP_BINARY) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_UNARY", FLAP_UNARY) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_ADD", FLAP_ADD) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_SUB", FLAP_SUB) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_MUL", FLAP_MUL) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_DIV", FLAP_DIV) < 0 ||
        PyModule_AddIntConstant(m, "FLAP_NEG", FLAP_NEG) < 0 ||
        PyModule_AddIntConstant(m, "RED_SUM", RED_SUM) < 0 ||
        PyModule_AddIntConstant(m, "RED_MEAN", RED_MEAN) < 0 ||
        PyModule_AddIntConstant(m, "RED_MAX", RED_MAX) < 0 ||
        PyModule_AddIntConstant(m, "RED_MIN", RED_MIN) < 0 ||
        PyModule_AddIntConstant(m, "RED_VAR", RED_VAR) < 0 ||
        PyModule_AddIntConstant(m, "ARG_MIN", ARGMIN_SUB) < 0 ||
        PyModule_AddIntConstant(m, "ARG_MAX", ARGMAX_SUB) < 0 ||
        PyModule_AddIntConstant(m, "BCAST_CONTIG", BCAST_CONTIG) < 0 ||
        PyModule_AddIntConstant(m, "BCAST_SCALAR_L", BCAST_SCALAR_L) < 0 ||
        PyModule_AddIntConstant(m, "BCAST_SCALAR_R", BCAST_SCALAR_R) < 0 ||
        PyModule_AddIntConstant(m, "BCAST_ROW_R", BCAST_ROW_R) < 0 ||
        PyModule_AddIntConstant(m, "BCAST_ROW_L", BCAST_ROW_L) < 0 ||
        PyModule_AddIntConstant(m, "BCAST_COL_R", BCAST_COL_R) < 0 ||
        PyModule_AddIntConstant(m, "BCAST_COL_L", BCAST_COL_L) < 0 ||
        PyModule_AddIntConstant(m, "SUNARY_NEG", SUNARY_NEG) < 0 ||
        PyModule_AddIntConstant(m, "SUNARY_LOG", SUNARY_LOG) < 0 ||
        PyModule_AddIntConstant(m, "SUNARY_EXP", SUNARY_EXP) < 0 ||
        PyModule_AddIntConstant(m, "SUNARY_SQRT", SUNARY_SQRT) < 0 ||
        PyModule_AddIntConstant(m, "SUNARY_TANH", SUNARY_TANH) < 0 ||
        PyModule_AddIntConstant(m, "SBIN_ADD", SBIN_ADD) < 0 ||
        PyModule_AddIntConstant(m, "SBIN_SUB", SBIN_SUB) < 0 ||
        PyModule_AddIntConstant(m, "SBIN_MUL", SBIN_MUL) < 0 ||
        PyModule_AddIntConstant(m, "SBIN_DIV", SBIN_DIV) < 0 ||
        PyModule_AddIntConstant(m, "RET_ARRAY", RET_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "RET_INPUT_ARRAY", RET_INPUT_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "RET_FLOAT", RET_FLOAT) < 0 ||
        PyModule_AddIntConstant(m, "RET_NP_FLOAT64", RET_NP_FLOAT64) < 0 ||
        PyModule_AddIntConstant(m, "RET_CONST", RET_CONST) < 0 ||
        PyModule_AddIntConstant(m, "RET_TUPLE", RET_TUPLE) < 0 ||
        PyModule_AddIntConstant(m, "RET_LIST", RET_LIST) < 0 ||
        PyModule_AddIntConstant(m, "RET_DICT", RET_DICT) < 0 ||
        PyModule_AddIntConstant(m, "RET_NP_SCALAR", RET_NP_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "RET_DYN_INT", RET_DYN_INT) < 0 ||
        PyModule_AddIntConstant(m, "NPY_BOOL", NPY_BOOL) < 0 ||
        PyModule_AddIntConstant(m, "NPY_FLOAT", NPY_FLOAT) < 0 ||
        PyModule_AddIntConstant(m, "NPY_DOUBLE", NPY_DOUBLE) < 0 ||
        PyModule_AddIntConstant(m, "NPY_CDOUBLE", NPY_CDOUBLE) < 0 ||
        PyModule_AddIntConstant(m, "NPY_INT64", NPY_INT64) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    if (PyModule_AddObjectRef(m, "TRACE_ABORTED", trace_aborted_sentinel) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    return m;
}
