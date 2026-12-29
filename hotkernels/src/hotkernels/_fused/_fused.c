/* Calls the lazy layer's fused kernels on NumPy arrays.
 *
 * A fused kernel (prototypes/lazy/kernels/) is a leaf function over
 * contiguous runs of float64: `f(v0, ..., out, n, s0, ...)`. This module
 * stands between it and an expression on arrays of any shape. It checks that
 * the arrays are ones the kernel can read, walks the outer dimensions, and
 * calls the kernel once per contiguous run along the innermost ones. Outer
 * and innermost are as the arrays lie in memory, not as their dimensions are
 * written: see `walk_order`. It
 * decides nothing about what is fused: `fuse.py` does, and hands over a
 * kernel's place in the table with the operands in the kernel's order.
 *
 * Four entry points:
 *
 *   program(steps, arrays, operands, out, block) -> flags, or DECLINED
 *   elementwise(kernel, operands, out)           -> flags, or DECLINED
 *   reduce(kernel, operands)                     -> (value, flags), or DECLINED
 *   row_sums(out, first, second, count)          -> flags, or DECLINED
 *
 * `row_sums` calls no kernel: it adds rows of a few elements along the last
 * axis, of an array or of the product of two, by a loop of its own.
 *
 * `program` is what `fuse.py` calls for an expression: several kernels, each
 * a step, all made on one block of elements before any is made on the next,
 * so that what one step gives another is a buffer that stays in the cache.
 * `elementwise` is one kernel by itself on whole runs.
 *
 * An operand is a float64 array, or a Python float for a number. `flags`
 * are the floating-point exceptions the kernel raised, as the FE_* bits of
 * <fenv.h>: the caller compares them with the `np.errstate` the operations
 * were written under, and computes the expression with NumPy's own calls
 * when NumPy would have warned or raised. DECLINED means the arrays are
 * laid out in a way this module does not walk; the caller does the same.
 *
 * The table of kernels is generated from their specs by `build_fused.py`,
 * which also assembles them into this module.
 */
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <fenv.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <numpy/arrayobject.h>
#include "_bitmask.h"
#include "_symbolic.h"
#include "_dict_rle.h"
#include "_bitpacked.h"
#include "_bp256.h"
#include "_decimal.h"
#include "_alp_spike.h"
#include "hk_pool.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if !defined(_WIN32)
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <unistd.h>
#if !defined(MAP_ANONYMOUS) && defined(MAP_ANON)
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

/* The most dimensions an expression may have here. More are declined. */
#define MOST_DIMENSIONS 8
/* A kernel takes its pointers and its length in integer registers and its
 * numbers in floating-point ones. Both ARM64 and x86-64 pass eight of each
 * kind in registers or, for integers past the sixth on x86-64, on the stack
 * in order, so one call with eight of each reaches any kernel: the kernel
 * reads the ones it has and the rest are ignored. */
#define MOST_INTEGERS 8
#define MOST_NUMBERS 8
/* Bytes in a float64. */
#define ELEMENT 8
/* Elements a kernel computes in one step of its loop: it loads these from every array before it stores them. */
#define BLOCK 8
/* A program: the most steps, the most arrays and the most numbers it reads, and the most buffers it keeps. */
#define MOST_STEPS 512
#define MOST_OPERANDS 128
#define MOST_BUFFERS 64
/* The longest stretch of an array that a program repeats into a buffer of its own; see `fused_program`. */
#define LONGEST_PERIOD 8192
/* Where a program's last step writes: the program's result, not a buffer. */
#define RESULT (-1)
/* The shortest inner run that is worth copying arrays into row order for, and below which rows at one pitch are
 * walked straight through instead of one by one. */
#define SHORTEST_RUN 32
/* The shortest row a program of one step is run on by itself: on rows of one element, which a slice `x[:, :1]`
 * has, a call for each takes 3 to 9 times what NumPy's pass does, and on rows of two it is 1.3 times as fast. */
#define SHORTEST_CALL 2
/* The fewest arrays and numbers a kernel reads for a program of that one kernel to be run on rows shorter than
 * `SHORTEST_ROW`, a call for each. A kernel that reads fewer is one operation, or two at most, and NumPy's one
 * pass over rows of 2 to 15 elements is then 1.6 to 4.3 times as fast as a call for each row: `table *
 * column[:, None]` on 100,000 rows. A kernel of two operations on three arrays is 1.2 to 2 times NumPy's two. */
#define FEWEST_READ 3
/* The longest row such a program is walked straight through on with more than `MOST_BETWEEN` between the rows:
 * `wide[:, half:] * 0.1` on 100,000 rows with as much again between them is 1.4 to 1.5 times NumPy's pass for rows
 * of 2, 4 and 8 elements, and 0.64 for rows of 15, where NumPy's pass costs little more than the arithmetic. */
#define SLIGHT_ROW 8
/* The shortest row a program of several steps is run on by itself, every step a call for that row: two of the
 * kernels' blocks of eight. Timed on `(a + b) * c - d` with rows at two pitches, four million elements, against
 * NumPy's three passes: 1.06 to 1.21 times as fast for rows of 16 to 28, and 0.70 to 0.88 for rows of 4 to 12, where
 * leaving the expression to NumPy costs 0.96. */
#define SHORTEST_ROW 16
/* What the entry points return when they will not make the call. */
#define DECLINED (-1)
/* The exceptions a caller is told of. Inexact is not one: nearly every operation raises it. */
#define REPORTED (FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW)

/* Hardware FP flag helpers live in `hk_pool.h` so `_binding` and `_fused` share them. */
#define hw_flags_clear hk_hw_flags_clear
#define hw_flags_mask hk_hw_flags_mask
#define hw_flags_to_fe hk_hw_flags_to_fe
#define hw_flags_read hk_hw_flags_read

/* What a block-guarded in-place walk records when a watched FP flag fires before committing a block. */
typedef struct {
    int raised;                       /* Non-zero FE_* flags raised. */
    int committed;                    /* 1 if at least one earlier block was committed into `out`. */
    npy_intp index[MOST_DIMENSIONS];  /* First untouched element in `walk_order`, when `committed == 1`. */
} fault_info;

/* Converts a linear element offset within `shape[from_axis .. dimensions - 1]` to its multi-index. */
static void
linear_to_index(npy_intp linear, int from_axis, int dimensions, const npy_intp *shape, npy_intp *index)
{
    for (int axis = dimensions - 1; axis >= from_axis; axis--) {
        index[axis] = linear % shape[axis];
        linear /= shape[axis];
    }
}

/* Builds the Python return value for `fused_program`: a plain int of FE_* flags when complete or when nothing was
 * committed yet, or `(flags, order_tuple, index_tuple)` when a guarded walk stopped after committing earlier blocks. */
static PyObject *
program_result(const fault_info *fault, int dimensions, const int *order)
{
    if (fault->raised) {
        hw_flags_clear();
    }
    if (!fault->committed) {
        return PyLong_FromLong(fault->raised);
    }
    PyObject *ord = PyTuple_New(dimensions);
    PyObject *idx = PyTuple_New(dimensions);
    if (ord == NULL || idx == NULL) {
        Py_XDECREF(ord);
        Py_XDECREF(idx);
        return NULL;
    }
    for (int axis = 0; axis < dimensions; axis++) {
        PyObject *a = PyLong_FromLong(order[axis]);
        PyObject *p = PyLong_FromSsize_t(fault->index[axis]);
        if (a == NULL || p == NULL) {
            Py_XDECREF(a);
            Py_XDECREF(p);
            Py_DECREF(ord);
            Py_DECREF(idx);
            return NULL;
        }
        PyTuple_SET_ITEM(ord, axis, a);
        PyTuple_SET_ITEM(idx, axis, p);
    }
    return Py_BuildValue("(iNN)", fault->raised, ord, idx);
}

/* Thread-pool dispatch delegates to the shared `hotkernels._pool` worker pool.
 *
 * Workers never touch Python objects or `PyMem_*`: each slot owns plain `malloc`-backed,
 * 64-byte-aligned scratch memory and a `resolved_step` buffer. Callers release the GIL
 * before calling `dispatch_nogil`. When `configured_threads <= 1`, callers stay on the
 * single-threaded path with zero overhead. */
#define POOL_MAX_THREADS HK_POOL_MAX_THREADS
#define DEFAULT_PARALLEL_MIN_ELEMENTS 131072
#define PARALLEL_MIN_CHUNK 16384

#if !defined(_WIN32)
typedef hk_pool_job_fn pool_job_fn;

typedef struct {
    _Alignas(64) void *scratch_raw;
    double *scratch;
    size_t scratch_cap;
    void *resolved_buf;
    Py_ssize_t resolved_cap;
} worker_slot;

typedef struct {
    _Alignas(64) _Atomic int configured_threads;
    _Alignas(64) _Atomic npy_intp min_elements;
    _Alignas(64) _Atomic int local_job_error;
    worker_slot slots[POOL_MAX_THREADS];
} fused_thread_pool;

static const hk_pool_api *g_shared_pool = NULL;

static fused_thread_pool g_pool = {
    .configured_threads = 1,
    .min_elements = DEFAULT_PARALLEL_MIN_ELEMENTS,
    .local_job_error = 0,
};

static inline void
pool_record_error(void)
{
    if (g_shared_pool != NULL) {
        g_shared_pool->set_error();
    } else {
        atomic_store_explicit(&g_pool.local_job_error, 1, memory_order_relaxed);
    }
}

static double *
worker_scratch_get(int tid, size_t count)
{
    worker_slot *slot = &g_pool.slots[tid];
    if (count > slot->scratch_cap) {
        size_t grown = count < 16384 ? 16384 : count;
        void *raw = malloc(grown * sizeof(double) + 64);
        if (raw == NULL) {
            pool_record_error();
            return NULL;
        }
        free(slot->scratch_raw);
        slot->scratch_raw = raw;
        slot->scratch = (double *)(((uintptr_t)raw + 63) & ~(uintptr_t)63);
        slot->scratch_cap = grown;
    }
    return slot->scratch;
}

static void *
worker_resolved_get(int tid, Py_ssize_t count, size_t elem_size)
{
    worker_slot *slot = &g_pool.slots[tid];
    if (count > slot->resolved_cap) {
        void *grown = realloc(slot->resolved_buf, (size_t)count * elem_size);
        if (grown == NULL) {
            pool_record_error();
            return NULL;
        }
        slot->resolved_buf = grown;
        slot->resolved_cap = count;
    }
    return slot->resolved_buf;
}

#if !defined(_WIN32)
static void async_drain_internal(void);
static void async_atfork_prepare(void);
static void async_atfork_parent(void);
static void async_atfork_child(void);
static void async_shutdown(void);
#endif

/* Declared early so `pool_atfork_*` guards the buffer pool mutex beside `g_async`.
 * Because `_fused` imports `hotkernels._pool` before calling `fused_register_atfork()`,
 * LIFO prepare ordering drains `async` and locks `pool_lock` before `_pool` locks workers. */
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t fused_atfork_once = PTHREAD_ONCE_INIT;

static void
pool_atfork_prepare(void)
{
    async_atfork_prepare();
    pthread_mutex_lock(&pool_lock);
}

static void
pool_atfork_parent(void)
{
    pthread_mutex_unlock(&pool_lock);
    async_atfork_parent();
}

static void
pool_atfork_child(void)
{
    async_atfork_child();
    pthread_mutex_init(&pool_lock, NULL);
    atomic_store_explicit(&g_pool.local_job_error, 0, memory_order_relaxed);
    for (int i = 0; i < POOL_MAX_THREADS; i++) {
        g_pool.slots[i].scratch_raw = NULL;
        g_pool.slots[i].scratch = NULL;
        g_pool.slots[i].scratch_cap = 0;
        g_pool.slots[i].resolved_buf = NULL;
        g_pool.slots[i].resolved_cap = 0;
    }
}

static void
fused_register_atfork_impl(void)
{
    pthread_atfork(pool_atfork_prepare, pool_atfork_parent, pool_atfork_child);
}

static void
fused_register_atfork(void)
{
    pthread_once(&fused_atfork_once, fused_register_atfork_impl);
}

static void
pool_shutdown(void)
{
    async_shutdown();
    for (int i = 0; i < POOL_MAX_THREADS; i++) {
        free(g_pool.slots[i].scratch_raw);
        g_pool.slots[i].scratch_raw = NULL;
        g_pool.slots[i].scratch = NULL;
        g_pool.slots[i].scratch_cap = 0;
        free(g_pool.slots[i].resolved_buf);
        g_pool.slots[i].resolved_buf = NULL;
        g_pool.slots[i].resolved_cap = 0;
    }
}

static inline int
choose_threads_for(int cfg, npy_intp total, npy_intp units)
{
    if (cfg <= 1 || units < 2 || g_shared_pool == NULL) {
        return 1;
    }
    npy_intp min_el = atomic_load_explicit(&g_pool.min_elements, memory_order_relaxed);
    if (total < min_el) {
        return 1;
    }
    npy_intp n = cfg;
    if (n > units) {
        n = units;
    }
    npy_intp per_thread = min_el < PARALLEL_MIN_CHUNK ? 1 : PARALLEL_MIN_CHUNK;
    npy_intp by_size = total / per_thread;
    if (by_size < n) {
        n = by_size;
    }
    return (int)(n < 1 ? 1 : n);
}

static inline int
choose_threads(npy_intp total, npy_intp units)
{
    int cfg = atomic_load_explicit(&g_pool.configured_threads, memory_order_relaxed);
    return choose_threads_for(cfg, total, units);
}

/* Executes `fn(tid, actual_threads, ctx)` across up to `n_threads` threads (main runs `tid == 0`)
 * assuming the caller does NOT hold the GIL. OR-reduces hardware FP flags from all threads.
 * Returns 0 on success or -1 if any worker encountered an allocation failure. */
static int
pool_dispatch_nogil(int n_threads, pool_job_fn fn, void *ctx, unsigned int *out_hw)
{
    if (g_shared_pool != NULL) {
        return g_shared_pool->dispatch_nogil(n_threads, fn, ctx, out_hw);
    }
    hw_flags_clear();
    atomic_store_explicit(&g_pool.local_job_error, 0, memory_order_relaxed);
    fn(0, 1, ctx);
    unsigned int all_hw = hw_flags_read();
    if (all_hw) {
        hw_flags_clear();
    }
    *out_hw = all_hw;
    return atomic_load_explicit(&g_pool.local_job_error, memory_order_relaxed) ? -1 : 0;
}

/* Executes `fn(tid, actual_threads, ctx)` across up to `n_threads` threads (main runs `tid == 0`).
 * Releases the GIL for the duration of the dispatch and OR-reduces hardware FP flags from all threads.
 * Returns 0 on success or -1 if any worker encountered an allocation failure. */
static int
pool_dispatch(int n_threads, pool_job_fn fn, void *ctx, unsigned int *out_hw)
{
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = pool_dispatch_nogil(n_threads, fn, ctx, out_hw);
    Py_END_ALLOW_THREADS
    return rc;
}
#else
static inline int
choose_threads(npy_intp total, npy_intp units)
{
    (void)total; (void)units;
    return 1;
}
#endif

static PyObject *
fused_set_threads(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyLong_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "set_threads(n) takes an int");
        return NULL;
    }
    long n = PyLong_AsLong(arg);
    if (n == -1 && PyErr_Occurred()) {
        return NULL;
    }
    if (n < 1) {
        PyErr_SetString(PyExc_ValueError, "set_threads(n): n must be >= 1");
        return NULL;
    }
#if !defined(_WIN32)
    if (n > POOL_MAX_THREADS) {
        n = POOL_MAX_THREADS;
    }
    atomic_store_explicit(&g_pool.configured_threads, (int)n, memory_order_relaxed);
    return PyLong_FromLong(n);
#else
    return PyLong_FromLong(1);
#endif
}

static PyObject *
fused_get_threads(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
#if !defined(_WIN32)
    return PyLong_FromLong(atomic_load_explicit(&g_pool.configured_threads, memory_order_relaxed));
#else
    return PyLong_FromLong(1);
#endif
}

static PyObject *
fused_set_parallel_threshold(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyLong_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "set_parallel_threshold(min_elements) takes an int");
        return NULL;
    }
    npy_intp min_el = PyLong_AsSsize_t(arg);
    if (min_el == -1 && PyErr_Occurred()) {
        return NULL;
    }
    if (min_el < 1) {
        PyErr_SetString(PyExc_ValueError, "set_parallel_threshold(min_elements): must be >= 1");
        return NULL;
    }
#if !defined(_WIN32)
    atomic_store_explicit(&g_pool.min_elements, min_el, memory_order_relaxed);
    return PyLong_FromSsize_t(min_el);
#else
    return PyLong_FromSsize_t(min_el);
#endif
}

static PyObject *
fused_get_parallel_threshold(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
#if !defined(_WIN32)
    return PyLong_FromSsize_t(atomic_load_explicit(&g_pool.min_elements, memory_order_relaxed));
#else
    return PyLong_FromSsize_t(DEFAULT_PARALLEL_MIN_ELEMENTS);
#endif
}

typedef void (*elementwise_kernel)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                                   double, double, double, double, double, double, double, double);
typedef void (*elementwise_kernel_f32)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                                       float, float, float, float, float, float, float, float);
typedef double (*reduction_kernel)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                                   double, double, double, double, double, double, double, double);

/* Runtime gate for clean-room inexact math steps in `_fused`.
 * Default 0 keeps `_fused` strictly bit-identical to NumPy unless explicitly enabled. */
#if !defined(_WIN32)
static _Atomic int g_inexact_enabled = 0;

static inline int
fused_inexact_allowed(void)
{
    return atomic_load_explicit(&g_inexact_enabled, memory_order_acquire);
}

static inline void
fused_set_inexact_flag(int flag)
{
    atomic_store_explicit(&g_inexact_enabled, flag ? 1 : 0, memory_order_release);
}
#else
static int g_inexact_enabled = 0;

static inline int
fused_inexact_allowed(void)
{
    return g_inexact_enabled;
}

static inline void
fused_set_inexact_flag(int flag)
{
    g_inexact_enabled = flag ? 1 : 0;
}
#endif

static PyObject *
fused_set_inexact(PyObject *module, PyObject *arg)
{
    (void)module;
    int flag = PyObject_IsTrue(arg);
    if (flag < 0) {
        return NULL;
    }
    fused_set_inexact_flag(flag);
    return PyBool_FromLong(flag);
}

static PyObject *
fused_get_inexact(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
    return PyBool_FromLong(fused_inexact_allowed());
}

/* One row of the table: a kernel and how many arrays and numbers it reads. */
typedef struct {
    const char *name;
    void (*function)(void);
    int vectors;
    int scalars;
    int reduces;    /* 1 for a kernel that returns one number, 0 for one that fills `out`. */
    int is_f32;     /* 1 for float32 kernels (16-elem block, float scalars), 0 for float64 (8-elem block, double scalars). */
    int is_inexact; /* 1 for clean-room inexact math steps gated by `g_inexact_enabled`. */
} fused_kernel;

static inline void
call_kernel_step(const fused_kernel *kernel, const uintptr_t *integers, const double *values)
{
    if (kernel->is_f32) {
        ((elementwise_kernel_f32)kernel->function)(
            integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6], integers[7],
            (float)values[0], (float)values[1], (float)values[2], (float)values[3],
            (float)values[4], (float)values[5], (float)values[6], (float)values[7]);
    } else {
        ((elementwise_kernel)kernel->function)(
            integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6], integers[7],
            values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]);
    }
}

static inline double
read_scalar_elem(const char *data, int is_f32)
{
    return is_f32 ? (double)*(const float *)data : *(const double *)data;
}

static inline char *
slot_ptr(char *base, size_t slot, npy_intp block, npy_intp elem)
{
    return base + slot * (size_t)block * (size_t)elem;
}

#include "../_x86_caps.h"
#include "_fused_kernels.h" /* KERNELS and KERNEL_COUNT, generated. */

/* One operand as the walk sees it: where it is now, and how far it moves per step along each dimension. */
typedef struct {
    char *data;
    npy_intp strides[MOST_DIMENSIONS];
    int is_array; /* 0 for a number, whose value is in `number`. */
    double number;
    /* 1 for an array a kernel cannot read where it lies: along the innermost dimension it steps over elements
     * (a column of a grid). A program gathers it into a block first; `elementwise` declines it. */
    int stepped;
} operand;

/* Finds the order in which the dimensions of `out` are walked: the order its elements lie in memory.
 *
 * Args:
 *   out: The array a call fills.
 *   dimensions: How many dimensions it has.
 *   order: Filled in: for each dimension of the walk, outermost first, which dimension of `out` it is.
 *   shape: Filled in: the length of each dimension of the walk.
 *   sorted: Set to 1 when the walk is in another order than the dimensions are written in, else to 0.
 *
 * Returns 1, or 0 when the call is to be declined.
 * NumPy's loops walk the operands of an operation in the order of memory: its iterator sorts the dimensions by
 * stride, largest outermost, and leaves two of one stride in the order they are written in. So does this, for
 * `out`: `np.mgrid[...].transpose(1, 2, 0) % 1` is an array of shape (m, n, 2) whose last dimension is the slowest
 * in memory, and it is walked as one run of 2 * m * n elements and not as m * n rows of two. Where the strides
 * already fall from each dimension to the next the order is the one written, whatever the strides are, and
 * `read_operand` has the rest of the rule. Where they do not, an empty array, a stride below zero and a dimension
 * of length one are declined. NumPy gives a dimension of length one no stride when it sorts, the place of such a
 * dimension in the order then depends on which of its loops an operation takes, and with it the strides of the
 * result: not something to get nearly right.
 */
/* Raw layout helpers shared by `fused_program`, `compiled_program`, and `compiled_loop`. */
typedef struct {
    int is_array;
    char *data;
    int ndim;
    const npy_intp *dims;
    const npy_intp *strides;
    double number;
} raw_op_desc;

/* Finds the walk order of an output array from its raw shape and strides. */
static int
walk_order_raw(int dimensions, const npy_intp *dims, const npy_intp *strides, int *order, npy_intp *shape, int *sorted)
{
    int rises = 0;
    npy_intp previous = NPY_MAX_INTP;
    for (int axis = 0; axis < dimensions; axis++) {
        order[axis] = axis;
        shape[axis] = dims[axis];
        if (shape[axis] == 0) {
            return 0;
        }
        if (shape[axis] != 1) {
            npy_intp stride = strides[axis];
            rises = rises || stride > previous;
            previous = stride;
        }
    }
    *sorted = rises;
    if (!rises) {
        return 1;
    }
    for (int axis = 0; axis < dimensions; axis++) {
        if (shape[axis] == 1 || strides[axis] <= 0) {
            return 0;
        }
    }
    for (int place = 1; place < dimensions; place++) {
        int axis = order[place], at = place;
        npy_intp stride = strides[axis];
        for (; at > 0 && strides[order[at - 1]] < stride; at--) {
            order[at] = order[at - 1];
        }
        order[at] = axis;
    }
    for (int axis = 0; axis < dimensions; axis++) {
        shape[axis] = dims[order[axis]];
    }
    return 1;
}

static int
walk_order(PyArrayObject *out, int dimensions, int *order, npy_intp *shape, int *sorted)
{
    return walk_order_raw(dimensions, PyArray_DIMS(out), PyArray_STRIDES(out), order, shape, sorted);
}

/* Validates and fills an `operand` from raw array metadata against the walk shape. */
static int
read_array_raw_elem(char *data, int own, const npy_intp *dims, const npy_intp *strides, int dimensions,
                    const npy_intp *shape, const int *order, int sorted, int vector, npy_intp elem, operand *read)
{
    if (own > dimensions) {
        return 0;
    }
    read->is_array = 1;
    read->stepped = 0;
    read->data = data;
    npy_intp previous = NPY_MAX_INTP;
    int same = 0;
    for (int axis = 0; axis < dimensions; axis++) {
        int theirs = order[axis] - (dimensions - own);
        npy_intp length = theirs < 0 ? 1 : dims[theirs];
        if (length == 1) {
            read->strides[axis] = 0;
            same++;
            continue;
        }
        if (length != shape[axis]) {
            return 0;
        }
        npy_intp stride = strides[theirs];
        if (stride <= 0 || stride > previous) {
            return 0;
        }
        if (sorted && axis > 0 && stride == previous && order[axis - 1] > order[axis]) {
            return 0;
        }
        previous = stride;
        read->strides[axis] = stride;
    }
    if (sorted && same != 0 && same != dimensions) {
        return 0;
    }
    npy_intp inner = read->strides[dimensions - 1];
    if (vector) {
        read->stepped = inner != elem && inner != 0 && shape[dimensions - 1] != 1;
        return 1;
    }
    return inner == 0;
}

static int
read_array_raw(char *data, int own, const npy_intp *dims, const npy_intp *strides, int dimensions,
               const npy_intp *shape, const int *order, int sorted, int vector, operand *read)
{
    return read_array_raw_elem(data, own, dims, strides, dimensions, shape, order, sorted, vector, ELEMENT, read);
}

static int
read_operand_elem(PyObject *object, int dimensions, const npy_intp *shape, const int *order, int sorted, int vector,
                  int is_f32, operand *read)
{
    if (PyFloat_CheckExact(object)) {
        if (vector) {
            return 0;
        }
        read->is_array = 0;
        read->stepped = 0;
        read->number = PyFloat_AS_DOUBLE(object);
        return 1;
    }
    if (!PyArray_CheckExact(object)) {
        return 0;
    }
    PyArrayObject *array = (PyArrayObject *)object;
    int expected = is_f32 ? NPY_FLOAT : NPY_DOUBLE;
    if (PyArray_TYPE(array) != expected || !PyArray_ISBEHAVED_RO(array)) {
        return 0;
    }
    return read_array_raw_elem(PyArray_BYTES(array), PyArray_NDIM(array), PyArray_DIMS(array), PyArray_STRIDES(array),
                               dimensions, shape, order, sorted, vector, is_f32 ? 4 : 8, read);
}

static int
read_operand(PyObject *object, int dimensions, const npy_intp *shape, const int *order, int sorted, int vector,
             operand *read)
{
    return read_operand_elem(object, dimensions, shape, order, sorted, vector, 0, read);
}

/* Says whether the last outer dimension can be walked as part of the inner run.
 *
 * It can when stepping once along it lands where the inner run ended: for a
 * vector, a stride of the run's length in bytes; for a number, no stride at
 * all, so it is the same number for the whole longer run.
 */
static int
joins_elem(const operand *read, int vector, int axis, npy_intp run, npy_intp elem)
{
    if (!read->is_array) {
        return 1;
    }
    return read->strides[axis] == (vector ? run * elem : 0);
}

static int
joins(const operand *read, int vector, int axis, npy_intp run)
{
    return joins_elem(read, vector, axis, run, ELEMENT);
}

/* Returns 1 when two strided arrays occupy strictly disjoint column ranges in every row
 * (e.g. `particles[:, :2]` and `particles[:, 2:]`) or strictly disjoint interleaved channels
 * (e.g. `lab[..., 0]` and `lab[..., 1]`), so they share zero bytes. */
static int
disjoint_columns_elem(const operand *first, const operand *second, int dimensions, const npy_intp *shape, npy_intp elem)
{
    int last = dimensions - 1;
    if (dimensions >= 2) {
        int along = dimensions - 2;
        npy_intp pitch = first->strides[along];
        npy_intp row_bytes = shape[last] * elem;
        if (first->strides[last] == elem && second->strides[last] == elem
            && pitch > 0 && second->strides[along] == pitch && row_bytes * 2 <= pitch) {
            int aligned = 1;
            for (int axis = 0; axis < along; axis++) {
                if (first->strides[axis] % pitch != 0 || second->strides[axis] % pitch != 0) {
                    aligned = 0;
                    break;
                }
            }
            if (aligned) {
                npy_intp diff = (npy_intp)(second->data - first->data);
                npy_intp rem = diff % pitch;
                if (rem < 0) {
                    rem += pitch;
                }
                if (rem >= row_bytes && rem + row_bytes <= pitch) {
                    return 1;
                }
            }
        }
    }
    if (memcmp(first->strides, second->strides, (size_t)dimensions * sizeof(npy_intp)) == 0) {
        npy_intp step = first->strides[last];
        if (step >= 2 * elem) {
            int aligned = 1;
            for (int axis = 0; axis < last; axis++) {
                if (first->strides[axis] % step != 0) {
                    aligned = 0;
                    break;
                }
            }
            if (aligned) {
                npy_intp diff = (npy_intp)(second->data - first->data);
                npy_intp rem = diff % step;
                if (rem < 0) {
                    rem += step;
                }
                return rem >= elem && rem + elem <= step;
            }
        }
    }
    return 0;
}

static int
disjoint_columns(const operand *first, const operand *second, int dimensions, const npy_intp *shape)
{
    return disjoint_columns_elem(first, second, dimensions, shape, ELEMENT);
}

/* The first and the last byte an operand's walk touches, for an operand `read_operand` took: its strides are
 * positive or zero, so the walk starts at `data` and ends at the last element of the last step. */
static void
extent_elem(const operand *read, int dimensions, const npy_intp *shape, npy_intp elem, const char **low, const char **high)
{
    npy_intp span = 0;
    for (int axis = 0; axis < dimensions; axis++) {
        span += read->strides[axis] * (shape[axis] - 1);
    }
    *low = read->data;
    *high = read->data + span + elem;
}

static void
extent(const operand *read, int dimensions, const npy_intp *shape, const char **low, const char **high)
{
    extent_elem(read, dimensions, shape, ELEMENT, low, high);
}

/* elementwise(kernel, operands, out) -> flags, or DECLINED.
 *
 * Args:
 *   kernel: The kernel's place in the table.
 *   operands: A tuple, the kernel's arrays and then its numbers, in the order of its arguments.
 *   out: A writable float64 array of the expression's shape. It is filled.
 *
 * `out` may be one of the operands exactly, element for element: `x -= s * y`
 * made where `x` is. A kernel loads the eight elements of a block from every
 * array before it stores the block, so a block may be written where it was
 * read. Only its last block is different: for a length that is no multiple
 * of eight it is a block that ends with the array and overlaps the one
 * before, which would then be read after it was written. So with such an
 * operand each run is made as two calls: the whole blocks, and then the
 * fewer than eight elements left, which every kernel computes one at a time.
 * An operand that overlaps `out` in any other way is declined.
 */
/* Shared indexing helpers for splitting outer axes and row walks across worker threads. */
static inline npy_intp
outer_total(int outer, const npy_intp *shape)
{
    npy_intp total = 1;
    for (int axis = 0; axis < outer; axis++) {
        total *= shape[axis];
    }
    return total;
}

static inline void
split_range(npy_intp total, int tid, int n_threads, npy_intp *lo, npy_intp *hi)
{
    npy_intp base = total / n_threads;
    npy_intp rem = total % n_threads;
    *lo = (npy_intp)tid * base + (tid < rem ? tid : rem);
    *hi = *lo + base + (tid < rem ? 1 : 0);
}

static void
seek_outer_pos(operand *reads, int count, int outer, const npy_intp *shape, npy_intp linear, npy_intp *pos)
{
    npy_intp rem = linear;
    for (int axis = outer - 1; axis >= 0; axis--) {
        npy_intp idx = rem % shape[axis];
        rem /= shape[axis];
        pos[axis] = idx;
        if (idx != 0) {
            for (int place = 0; place < count; place++) {
                if (reads[place].is_array) {
                    reads[place].data += reads[place].strides[axis] * idx;
                }
            }
        }
    }
}

#if !defined(_WIN32)
typedef struct {
    const fused_kernel *kernel;
    int vectors;
    int scalars;
    int outer;
    int dimensions;
    npy_intp run;
    npy_intp outer_count;
    const npy_intp *shape;
    const operand *reads;
    int in_place;
} ew_par_ctx;

static void
ew_par_job(int tid, int n_threads, void *opaque)
{
    const ew_par_ctx *ctx = (const ew_par_ctx *)opaque;
    int is_f32 = ctx->kernel->is_f32;
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp kblock = is_f32 ? 16 : 8;
    int vectors = ctx->vectors, scalars = ctx->scalars, outer = ctx->outer;
    uintptr_t integers[MOST_INTEGERS] = {0};
    double floats[MOST_NUMBERS] = {0};
    if (ctx->outer_count >= 2) {
        npy_intp lo, hi;
        split_range(ctx->outer_count, tid, n_threads, &lo, &hi);
        if (lo >= hi) {
            return;
        }
        operand reads[MOST_INTEGERS + MOST_NUMBERS];
        memcpy(reads, ctx->reads, (size_t)(vectors + 1 + scalars) * sizeof(operand));
        npy_intp position[MOST_DIMENSIONS] = {0};
        seek_outer_pos(reads, vectors + 1 + scalars, outer, ctx->shape, lo, position);
        npy_intp run = ctx->run;
        npy_intp whole = ctx->in_place ? run - run % kblock : run;
        npy_intp lengths[2] = {whole, run - whole};
        for (npy_intp item = lo; item < hi; item++) {
            for (int place = 0; place < scalars; place++) {
                const operand *num = &reads[vectors + 1 + place];
                floats[place] = num->is_array ? read_scalar_elem(num->data, is_f32) : num->number;
            }
            npy_intp done = 0;
            for (int part = 0; part < 2; part++) {
                if (lengths[part] == 0) {
                    continue;
                }
                for (int place = 0; place <= vectors; place++) {
                    integers[place] = (uintptr_t)(reads[place].data + done * elem);
                }
                integers[vectors + 1] = (uintptr_t)lengths[part];
                call_kernel_step(ctx->kernel, integers, floats);
                done += lengths[part];
            }
            if (item + 1 < hi) {
                for (int axis = outer - 1; axis >= 0; axis--) {
                    if (++position[axis] < ctx->shape[axis]) {
                        for (int place = 0; place <= vectors + scalars; place++) {
                            if (reads[place].is_array) {
                                reads[place].data += reads[place].strides[axis];
                            }
                        }
                        break;
                    }
                    for (int place = 0; place <= vectors + scalars; place++) {
                        if (reads[place].is_array) {
                            reads[place].data -= reads[place].strides[axis] * (ctx->shape[axis] - 1);
                        }
                    }
                    position[axis] = 0;
                }
            }
        }
    } else {
        npy_intp chunks = (ctx->run + kblock - 1) / kblock;
        npy_intp c_lo, c_hi;
        split_range(chunks, tid, n_threads, &c_lo, &c_hi);
        npy_intp start = c_lo * kblock;
        npy_intp end = c_hi * kblock;
        if (end > ctx->run) {
            end = ctx->run;
        }
        if (start >= end) {
            return;
        }
        for (int place = 0; place < scalars; place++) {
            const operand *num = &ctx->reads[vectors + 1 + place];
            floats[place] = num->is_array ? read_scalar_elem(num->data, is_f32) : num->number;
        }
        npy_intp length = end - start;
        npy_intp whole = ctx->in_place ? length - length % kblock : length;
        npy_intp lengths[2] = {whole, length - whole};
        npy_intp done = start;
        for (int part = 0; part < 2; part++) {
            if (lengths[part] == 0) {
                continue;
            }
            for (int place = 0; place <= vectors; place++) {
                integers[place] = (uintptr_t)(ctx->reads[place].data + done * elem);
            }
            integers[vectors + 1] = (uintptr_t)lengths[part];
            call_kernel_step(ctx->kernel, integers, floats);
            done += lengths[part];
        }
    }
}
#endif

static PyObject *
fused_elementwise(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    if (count != 3 || !PyLong_CheckExact(args[0]) || !PyTuple_CheckExact(args[1]) || !PyArray_CheckExact(args[2])) {
        PyErr_SetString(PyExc_TypeError, "elementwise(kernel, operands, out)");
        return NULL;
    }
    long index = PyLong_AsLong(args[0]);
    if (index < 0 || index >= KERNEL_COUNT || KERNELS[index].reduces) {
        PyErr_SetString(PyExc_ValueError, "no such elementwise kernel");
        return NULL;
    }
    const fused_kernel *kernel = &KERNELS[index];
    if (kernel->is_inexact && !fused_inexact_allowed()) {
        return PyLong_FromLong(DECLINED);
    }
    int is_f32 = kernel->is_f32;
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp kblock = is_f32 ? 16 : 8;
    int expected_type = is_f32 ? NPY_FLOAT : NPY_DOUBLE;
    PyArrayObject *out = (PyArrayObject *)args[2];
    int dimensions = PyArray_NDIM(out);
    int vectors = kernel->vectors, scalars = kernel->scalars;
    if (PyTuple_GET_SIZE(args[1]) != vectors + scalars) {
        PyErr_SetString(PyExc_ValueError, "the kernel takes another number of operands");
        return NULL;
    }
    if (dimensions < 1 || dimensions > MOST_DIMENSIONS || vectors + 2 > MOST_INTEGERS || scalars > MOST_NUMBERS
        || PyArray_TYPE(out) != expected_type || !PyArray_ISBEHAVED(out)) {
        return PyLong_FromLong(DECLINED);
    }
    npy_intp shape[MOST_DIMENSIONS];
    int order[MOST_DIMENSIONS], sorted;
    if (!walk_order(out, dimensions, order, shape, &sorted)) {
        return PyLong_FromLong(DECLINED);
    }
    /* The operands, the kernel's arrays first, then `out`, then its numbers. */
    operand reads[MOST_INTEGERS + MOST_NUMBERS];
    for (int place = 0; place < vectors; place++) {
        if (!read_operand_elem(PyTuple_GET_ITEM(args[1], place), dimensions, shape, order, sorted, 1, is_f32, &reads[place]) || reads[place].stepped) {
            return PyLong_FromLong(DECLINED);
        }
    }
    operand *target = &reads[vectors];
    if (!read_operand_elem((PyObject *)out, dimensions, shape, order, sorted, 1, is_f32, target) || target->stepped) {
        return PyLong_FromLong(DECLINED);
    }
    operand *numbers = &reads[vectors + 1];
    for (int place = 0; place < scalars; place++) {
        if (!read_operand_elem(PyTuple_GET_ITEM(args[1], vectors + place), dimensions, shape, order, sorted, 0, is_f32, &numbers[place])) {
            return PyLong_FromLong(DECLINED);
        }
    }
    /* Where `out` lies against each array read: apart from it, or the very same elements. */
    int in_place = 0;
    {
        const char *out_low, *out_high;
        extent_elem(target, dimensions, shape, elem, &out_low, &out_high);
        for (int place = 0; place < vectors + 1 + scalars; place++) {
            const operand *read = &reads[place];
            if (place == vectors || !read->is_array) {
                continue;
            }
            const char *low, *high;
            extent_elem(read, dimensions, shape, elem, &low, &high);
            if (low >= out_high || out_low >= high) {
                continue;
            }
            if (place > vectors || read->data != target->data
                || memcmp(read->strides, target->strides, (size_t)dimensions * sizeof(npy_intp)) != 0) {
                return PyLong_FromLong(DECLINED);
            }
            in_place = 1;
        }
    }
    /* Lengthen the inner run by every outer dimension that every operand walks straight through. */
    int outer = dimensions - 1;
    npy_intp run = shape[outer];
    while (outer > 0) {
        int axis = outer - 1, joined = 1;
        if (shape[axis] != 1) {
            for (int place = 0; place <= vectors && joined; place++) {
                joined = joins_elem(&reads[place], 1, axis, run, elem);
            }
            for (int place = 0; place < scalars && joined; place++) {
                joined = joins_elem(&numbers[place], 0, axis, run, elem);
            }
        }
        if (!joined) {
            break;
        }
        run *= shape[axis];
        outer = axis;
    }
#if !defined(_WIN32)
    {
        npy_intp o_count = outer > 0 ? outer_total(outer, shape) : 1;
        npy_intp total = o_count * run;
        npy_intp units = o_count >= 2 ? o_count : (run + kblock - 1) / kblock;
        int n_threads = choose_threads(total, units);
        if (n_threads > 1) {
            ew_par_ctx ctx = {kernel, vectors, scalars, outer, dimensions, run, o_count, shape, reads, in_place};
            unsigned int hw = 0;
            pool_dispatch(n_threads, ew_par_job, &ctx, &hw);
            return PyLong_FromLong(hw_flags_to_fe(hw));
        }
    }
#endif
    uintptr_t integers[MOST_INTEGERS] = {0};
    double floats[MOST_NUMBERS] = {0};
    /* The lengths of the calls of one run: the run, or its whole blocks and then the elements left over. */
    npy_intp whole = in_place ? run - run % kblock : run;
    npy_intp lengths[2] = {whole, run - whole};
    npy_intp position[MOST_DIMENSIONS] = {0};
    hw_flags_clear();
    for (;;) {
        for (int place = 0; place < scalars; place++) {
            floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
        }
        npy_intp done = 0;
        for (int part = 0; part < 2; part++) {
            if (lengths[part] == 0) {
                continue;
            }
            for (int place = 0; place <= vectors; place++) {
                /* Within a run every array is walked an element at a time: that is what joined its dimensions. */
                integers[place] = (uintptr_t)(reads[place].data + done * elem);
            }
            integers[vectors + 1] = (uintptr_t)lengths[part];
            call_kernel_step(kernel, integers, floats);
            done += lengths[part];
        }
        /* Step the outer dimensions as an odometer: the last one first, carrying into the one before. */
        int axis = outer - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                for (int place = 0; place <= vectors + scalars; place++) {
                    if (reads[place].is_array) {
                        reads[place].data += reads[place].strides[axis];
                    }
                }
                break;
            }
            /* This dimension is done: go back to its start, and step the one before. */
            for (int place = 0; place <= vectors + scalars; place++) {
                if (reads[place].is_array) {
                    reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                }
            }
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    int raised = hw_flags_to_fe(hw_flags_read());
    if (raised) {
        hw_flags_clear(); /* So that nothing that runs next finds them and takes them for its own. */
    }
    return PyLong_FromLong(raised);
}

/* Says in which order an array's dimensions lie in memory, for an array whose elements are one run.
 *
 * Args:
 *   array: A float64 array.
 *   order: Filled in: its dimensions, the one that steps by one element first.
 *
 * Returns how many dimensions it has, or -1 for an array that is not one run of elements side by side, has no
 * elements, or has a dimension of length one, which `walk_order` leaves out for the same reason.
 * `np.ones((3, 4)).T` is one run, its first dimension the quickest; so is a `transpose` of any contiguous array.
 */
static int
one_run(PyArrayObject *array, int *order)
{
    int dimensions = PyArray_NDIM(array);
    if (dimensions < 1 || dimensions > MOST_DIMENSIONS) {
        return -1;
    }
    char placed[MOST_DIMENSIONS] = {0};
    npy_intp expected = ELEMENT; /* The stride of the next dimension outwards: the bytes of everything inside it. */
    for (int place = 0; place < dimensions; place++) {
        int found = -1;
        for (int axis = dimensions - 1; axis >= 0 && found < 0; axis--) {
            if (!placed[axis] && PyArray_STRIDE(array, axis) == expected) {
                found = axis;
            }
        }
        if (found < 0 || PyArray_DIM(array, found) < 2) {
            return -1;
        }
        placed[found] = 1;
        order[place] = found;
        expected *= PyArray_DIM(array, found);
    }
    return dimensions;
}

/* reduce(kernel, operands) -> (value, flags), or DECLINED.
 *
 * Args:
 *   kernel: The kernel's place in the table.
 *   operands: A tuple, the kernel's arrays and then its numbers, in the order of its arguments.
 *
 * NumPy adds the elements of an array that lies in one run in the order they
 * lie in memory, whatever its shape and whichever of its dimensions is the
 * slowest, and a reduction kernel adds in that order. So every array has to
 * lie in one run and be of one shape, and every number a Python float;
 * anything else is declined. The arrays are all C-contiguous, or all left in
 * one other order by the calls that made them (`a.T`, see `one_run`): what
 * NumPy computes of them before it adds then lies in that order too.
 */
/* Pairwise top-level splitting and folding for bit-identical multi-core reductions. */
#define REDUCE_MAX_TASKS 16

typedef struct {
    npy_intp off;
    npy_intp len;
} reduce_subtree;

static int
pairwise_split_top(npy_intp total, int target_threads, reduce_subtree *out_tasks)
{
    int max_depth = 0;
    int wanted = target_threads < 1 ? 1 : target_threads;
    if (wanted > REDUCE_MAX_TASKS) {
        wanted = REDUCE_MAX_TASKS;
    }
    while ((1 << max_depth) < wanted && (1 << (max_depth + 1)) <= REDUCE_MAX_TASKS) {
        max_depth++;
    }
    for (int depth = max_depth; depth >= 1; depth--) {
        int count = 1 << depth;
        out_tasks[0].off = 0;
        out_tasks[0].len = total;
        int cur = 1;
        int ok = 1;
        for (int lvl = 0; lvl < depth && ok; lvl++) {
            reduce_subtree next[REDUCE_MAX_TASKS];
            for (int i = 0; i < cur; i++) {
                npy_intp len = out_tasks[i].len;
                if (len <= 128) {
                    ok = 0;
                    break;
                }
                npy_intp half = len / 2;
                half -= half % 8;
                if (half <= 128 || len - half <= 128) {
                    ok = 0;
                    break;
                }
                next[2 * i].off = out_tasks[i].off;
                next[2 * i].len = half;
                next[2 * i + 1].off = out_tasks[i].off + half;
                next[2 * i + 1].len = len - half;
            }
            if (ok) {
                cur *= 2;
                memcpy(out_tasks, next, (size_t)cur * sizeof(reduce_subtree));
            }
        }
        if (ok) {
            return count;
        }
    }
    out_tasks[0].off = 0;
    out_tasks[0].len = total;
    return 1;
}

static inline double
pairwise_fold_top(double *partials, int count)
{
    while (count > 1) {
        int next = count / 2;
        for (int i = 0; i < next; i++) {
            partials[i] = partials[2 * i] + partials[2 * i + 1];
        }
        count = next;
    }
    return 0.0 + partials[0];
}

#if !defined(_WIN32)
typedef struct {
    reduction_kernel call;
    int vectors;
    uintptr_t bases[MOST_INTEGERS];
    double floats[MOST_NUMBERS];
    reduce_subtree tasks[REDUCE_MAX_TASKS];
    int task_count;
    double partials[REDUCE_MAX_TASKS];
} reduce_kernel_par_ctx;

static void
reduce_kernel_par_job(int tid, int n_threads, void *opaque)
{
    reduce_kernel_par_ctx *ctx = (reduce_kernel_par_ctx *)opaque;
    for (int i = tid; i < ctx->task_count; i += n_threads) {
        uintptr_t integers[MOST_INTEGERS] = {0};
        for (int place = 0; place < ctx->vectors; place++) {
            integers[place] = ctx->bases[place] + (uintptr_t)(ctx->tasks[i].off * ELEMENT);
        }
        integers[ctx->vectors] = (uintptr_t)ctx->tasks[i].len;
        ctx->partials[i] = ctx->call(
            integers[0], integers[1], integers[2], integers[3],
            integers[4], integers[5], integers[6], integers[7],
            ctx->floats[0], ctx->floats[1], ctx->floats[2], ctx->floats[3],
            ctx->floats[4], ctx->floats[5], ctx->floats[6], ctx->floats[7]);
    }
}
#endif

static PyObject *
fused_reduce(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    if (count != 2 || !PyLong_CheckExact(args[0]) || !PyTuple_CheckExact(args[1])) {
        PyErr_SetString(PyExc_TypeError, "reduce(kernel, operands)");
        return NULL;
    }
    long index = PyLong_AsLong(args[0]);
    if (index < 0 || index >= KERNEL_COUNT || !KERNELS[index].reduces) {
        PyErr_SetString(PyExc_ValueError, "no such reduction kernel");
        return NULL;
    }
    const fused_kernel *kernel = &KERNELS[index];
    int vectors = kernel->vectors, scalars = kernel->scalars;
    if (PyTuple_GET_SIZE(args[1]) != vectors + scalars) {
        PyErr_SetString(PyExc_ValueError, "the kernel takes another number of operands");
        return NULL;
    }
    if (vectors < 1 || vectors + 1 > MOST_INTEGERS || scalars > MOST_NUMBERS) {
        return PyLong_FromLong(DECLINED);
    }
    uintptr_t integers[MOST_INTEGERS] = {0};
    double floats[MOST_NUMBERS] = {0};
    PyArrayObject *first = NULL;
    int in_c_order = 1;
    for (int place = 0; place < vectors; place++) {
        PyObject *object = PyTuple_GET_ITEM(args[1], place);
        if (!PyArray_CheckExact(object)) {
            return PyLong_FromLong(DECLINED);
        }
        PyArrayObject *array = (PyArrayObject *)object;
        if (PyArray_TYPE(array) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(array)) {
            return PyLong_FromLong(DECLINED);
        }
        in_c_order = in_c_order && PyArray_IS_C_CONTIGUOUS(array);
        if (first == NULL) {
            first = array;
        } else if (!PyArray_SAMESHAPE(array, first)) {
            return PyLong_FromLong(DECLINED);
        }
        integers[place] = (uintptr_t)PyArray_BYTES(array);
    }
    if (!in_c_order) {
        /* One of them is not C-contiguous: then each is one run in the same order of its dimensions, or the
         * elements one call reads side by side are not the elements of one place. */
        int order[MOST_DIMENSIONS], other[MOST_DIMENSIONS];
        int dimensions = one_run(first, order);
        if (dimensions < 0) {
            return PyLong_FromLong(DECLINED);
        }
        for (int place = 1; place < vectors; place++) {
            PyArrayObject *array = (PyArrayObject *)PyTuple_GET_ITEM(args[1], place);
            if (one_run(array, other) != dimensions || memcmp(order, other, (size_t)dimensions * sizeof(int)) != 0) {
                return PyLong_FromLong(DECLINED);
            }
        }
    }
    for (int place = 0; place < scalars; place++) {
        PyObject *object = PyTuple_GET_ITEM(args[1], vectors + place);
        if (!PyFloat_CheckExact(object)) {
            return PyLong_FromLong(DECLINED);
        }
        floats[place] = PyFloat_AS_DOUBLE(object);
    }
    npy_intp total = PyArray_SIZE(first);
    integers[vectors] = (uintptr_t)total;
    reduction_kernel call = (reduction_kernel)kernel->function;
#if !defined(_WIN32)
    int n_threads = choose_threads(total, REDUCE_MAX_TASKS);
    if (n_threads > 1) {
        reduce_kernel_par_ctx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.call = call;
        ctx.vectors = vectors;
        for (int place = 0; place < vectors; place++) {
            ctx.bases[place] = integers[place];
        }
        for (int place = 0; place < scalars; place++) {
            ctx.floats[place] = floats[place];
        }
        ctx.task_count = pairwise_split_top(total, n_threads, ctx.tasks);
        if (ctx.task_count > 1) {
            if (n_threads > ctx.task_count) {
                n_threads = ctx.task_count;
            }
            unsigned int hw = 0;
            if (pool_dispatch(n_threads, reduce_kernel_par_job, &ctx, &hw) < 0) {
                PyErr_NoMemory();
                return NULL;
            }
            hw_flags_clear();
            double value = pairwise_fold_top(ctx.partials, ctx.task_count);
            unsigned int fold_hw = hw_flags_read();
            if (fold_hw) {
                hw_flags_clear();
            }
            return Py_BuildValue("(di)", value, hw_flags_to_fe(hw | fold_hw));
        }
    }
#endif
    hw_flags_clear();
    double value = call(integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6],
                        integers[7], floats[0], floats[1], floats[2], floats[3], floats[4], floats[5], floats[6],
                        floats[7]);
    int raised = hw_flags_to_fe(hw_flags_read());
    if (raised) {
        hw_flags_clear();
    }
    return Py_BuildValue("(di)", value, raised);
}

/* Persistent scratch buffers shared across `_fused.program` calls (protected by the GIL), avoiding repeated
 * `PyMem_Malloc` / `PyMem_Free` (and OS `mmap`/page-fault round-trips at >= 128 KiB) on every call. */
static double *scratch_memory = NULL;
static size_t scratch_capacity = 0;

static double *
scratch_get(size_t count)
{
    if (count > scratch_capacity) {
        size_t grown = count < 16384 ? 16384 : count;
        double *fresh = PyMem_Realloc(scratch_memory, grown * sizeof(double));
        if (fresh == NULL) {
            PyErr_NoMemory();
            return NULL;
        }
        scratch_memory = fresh;
        scratch_capacity = grown;
    }
    return scratch_memory;
}

/* One step of a program: a kernel, where it reads and where it writes. */
typedef struct {
    const fused_kernel *kernel;
    /* Where each array the kernel reads is: an operand's place, or MOST_OPERANDS and up for a block's buffer. */
    int reads[MOST_INTEGERS];
    /* The buffer the result goes to, counted like `reads`; or RESULT for the program's own result. */
    int writes;
    /* Which of the program's numbers each number of the kernel is. */
    int numbers[MOST_NUMBERS];
} program_step;

/* Copies `count` float64 elements that lie `step` bytes apart into a contiguous buffer.
 * Uses NEON `vld2q`/`vld3q`/`vld4q` on ARM64 strictly while `each + 2 < count` so zero bytes past
 * `from + (count - 1) * step` are ever accessed. */
static inline void
gather_run_f64(double *to, const char *from, npy_intp count, npy_intp step)
{
    if (step == 8) {
        memcpy(to, from, (size_t)count * sizeof(double));
        return;
    }
    if (step == 0) {
        double value = *(const double *)from;
        for (npy_intp each = 0; each < count; each++) {
            to[each] = value;
        }
        return;
    }
#if defined(__aarch64__)
    if (step == 16) {
        npy_intp each = 0;
        for (; each + 2 < count; each += 2) {
            float64x2x2_t v = vld2q_f64((const double *)(from + each * 16));
            vst1q_f64(to + each, v.val[0]);
        }
        for (; each < count; each++) {
            to[each] = *(const double *)(from + each * 16);
        }
        return;
    }
    if (step == 24) {
        npy_intp each = 0;
        for (; each + 2 < count; each += 2) {
            float64x2x3_t v = vld3q_f64((const double *)(from + each * 24));
            vst1q_f64(to + each, v.val[0]);
        }
        for (; each < count; each++) {
            to[each] = *(const double *)(from + each * 24);
        }
        return;
    }
    if (step == 32) {
        npy_intp each = 0;
        for (; each + 2 < count; each += 2) {
            float64x2x4_t v = vld4q_f64((const double *)(from + each * 32));
            vst1q_f64(to + each, v.val[0]);
        }
        for (; each < count; each++) {
            to[each] = *(const double *)(from + each * 32);
        }
        return;
    }
#else
    if (step == 16 || step == 24 || step == 32) {
        npy_intp each = 0;
        for (; each + 3 < count; each += 4) {
            to[each] = *(const double *)(from + each * step);
            to[each + 1] = *(const double *)(from + (each + 1) * step);
            to[each + 2] = *(const double *)(from + (each + 2) * step);
            to[each + 3] = *(const double *)(from + (each + 3) * step);
        }
        for (; each < count; each++) {
            to[each] = *(const double *)(from + each * step);
        }
        return;
    }
#endif
    npy_intp each = 0;
    for (; each + 3 < count; each += 4) {
        to[each] = *(const double *)(from + each * step);
        to[each + 1] = *(const double *)(from + (each + 1) * step);
        to[each + 2] = *(const double *)(from + (each + 2) * step);
        to[each + 3] = *(const double *)(from + (each + 3) * step);
    }
    for (; each < count; each++) {
        to[each] = *(const double *)(from + each * step);
    }
}

/* Copies `count` float32 elements that lie `step` bytes apart into a contiguous buffer.
 * Uses NEON `vld2q`/`vld3q`/`vld4q` on ARM64 strictly while `each + 4 < count` so zero bytes past
 * `from + (count - 1) * step` are ever accessed. */
static inline void
gather_run_f32(float *to, const char *from, npy_intp count, npy_intp step)
{
    if (step == 4) {
        memcpy(to, from, (size_t)count * sizeof(float));
        return;
    }
    if (step == 0) {
        float value = *(const float *)from;
        for (npy_intp each = 0; each < count; each++) {
            to[each] = value;
        }
        return;
    }
#if defined(__aarch64__)
    if (step == 8) {
        npy_intp each = 0;
        for (; each + 4 < count; each += 4) {
            float32x4x2_t v = vld2q_f32((const float *)(from + each * 8));
            vst1q_f32(to + each, v.val[0]);
        }
        for (; each < count; each++) {
            to[each] = *(const float *)(from + each * 8);
        }
        return;
    }
    if (step == 12) {
        npy_intp each = 0;
        for (; each + 4 < count; each += 4) {
            float32x4x3_t v = vld3q_f32((const float *)(from + each * 12));
            vst1q_f32(to + each, v.val[0]);
        }
        for (; each < count; each++) {
            to[each] = *(const float *)(from + each * 12);
        }
        return;
    }
    if (step == 16) {
        npy_intp each = 0;
        for (; each + 4 < count; each += 4) {
            float32x4x4_t v = vld4q_f32((const float *)(from + each * 16));
            vst1q_f32(to + each, v.val[0]);
        }
        for (; each < count; each++) {
            to[each] = *(const float *)(from + each * 16);
        }
        return;
    }
#endif
    npy_intp each = 0;
    for (; each + 3 < count; each += 4) {
        to[each] = *(const float *)(from + each * step);
        to[each + 1] = *(const float *)(from + (each + 1) * step);
        to[each + 2] = *(const float *)(from + (each + 2) * step);
        to[each + 3] = *(const float *)(from + (each + 3) * step);
    }
    for (; each < count; each++) {
        to[each] = *(const float *)(from + each * step);
    }
}

static inline void
scatter_run_f64(char *to, const double *from, npy_intp count, npy_intp step)
{
    if (step == 8) {
        memcpy(to, from, (size_t)count * sizeof(double));
        return;
    }
    npy_intp each = 0;
    for (; each + 3 < count; each += 4) {
        *(double *)(to + each * step) = from[each];
        *(double *)(to + (each + 1) * step) = from[each + 1];
        *(double *)(to + (each + 2) * step) = from[each + 2];
        *(double *)(to + (each + 3) * step) = from[each + 3];
    }
    for (; each < count; each++) {
        *(double *)(to + each * step) = from[each];
    }
}

static inline void
scatter_run_f32(char *to, const float *from, npy_intp count, npy_intp step)
{
    if (step == 4) {
        memcpy(to, from, (size_t)count * sizeof(float));
        return;
    }
    npy_intp each = 0;
    for (; each + 3 < count; each += 4) {
        *(float *)(to + each * step) = from[each];
        *(float *)(to + (each + 1) * step) = from[each + 1];
        *(float *)(to + (each + 2) * step) = from[each + 2];
        *(float *)(to + (each + 3) * step) = from[each + 3];
    }
    for (; each < count; each++) {
        *(float *)(to + each * step) = from[each];
    }
}

static inline void
gather_run_elem(char *to, const char *from, npy_intp count, npy_intp step, int is_f32)
{
    if (is_f32) {
        gather_run_f32((float *)to, from, count, step);
    } else {
        gather_run_f64((double *)to, from, count, step);
    }
}

static inline void
scatter_run_elem(char *to, const char *from, npy_intp count, npy_intp step, int is_f32)
{
    if (is_f32) {
        scatter_run_f32(to, (const float *)from, count, step);
    } else {
        scatter_run_f64(to, (const double *)from, count, step);
    }
}

/* Deinterleaves 2 to 4 channels sharing one base pointer and inner stride `k * 8` in one sequential pass. */
static void
gather_group_f64(double *const *tos, const char *base, npy_intp count, int k, const int *chs, int gcount)
{
    npy_intp step = (npy_intp)k * 8;
    npy_intp each = 0;
#if defined(__aarch64__)
    if (k == 2) {
        for (; each + 2 < count; each += 2) {
            float64x2x2_t v = vld2q_f64((const double *)(base + each * 16));
            for (int m = 0; m < gcount; m++) {
                vst1q_f64(tos[m] + each, v.val[chs[m]]);
            }
        }
    } else if (k == 3) {
        for (; each + 2 < count; each += 2) {
            float64x2x3_t v = vld3q_f64((const double *)(base + each * 24));
            for (int m = 0; m < gcount; m++) {
                vst1q_f64(tos[m] + each, v.val[chs[m]]);
            }
        }
    } else if (k == 4) {
        for (; each + 2 < count; each += 2) {
            float64x2x4_t v = vld4q_f64((const double *)(base + each * 32));
            for (int m = 0; m < gcount; m++) {
                vst1q_f64(tos[m] + each, v.val[chs[m]]);
            }
        }
    }
#endif
    for (; each < count; each++) {
        const double *px = (const double *)(base + each * step);
        for (int m = 0; m < gcount; m++) {
            tos[m][each] = px[chs[m]];
        }
    }
}

/* Deinterleaves 2 to 4 channels sharing one base pointer and inner stride `k * 4` in one sequential pass. */
static void
gather_group_f32(float *const *tos, const char *base, npy_intp count, int k, const int *chs, int gcount)
{
    npy_intp step = (npy_intp)k * 4;
    npy_intp each = 0;
#if defined(__aarch64__)
    if (k == 2) {
        for (; each + 4 < count; each += 4) {
            float32x4x2_t v = vld2q_f32((const float *)(base + each * 8));
            for (int m = 0; m < gcount; m++) {
                vst1q_f32(tos[m] + each, v.val[chs[m]]);
            }
        }
    } else if (k == 3) {
        for (; each + 4 < count; each += 4) {
            float32x4x3_t v = vld3q_f32((const float *)(base + each * 12));
            for (int m = 0; m < gcount; m++) {
                vst1q_f32(tos[m] + each, v.val[chs[m]]);
            }
        }
    } else if (k == 4) {
        for (; each + 4 < count; each += 4) {
            float32x4x4_t v = vld4q_f32((const float *)(base + each * 16));
            for (int m = 0; m < gcount; m++) {
                vst1q_f32(tos[m] + each, v.val[chs[m]]);
            }
        }
    }
#endif
    for (; each < count; each++) {
        const float *px = (const float *)(base + each * step);
        for (int m = 0; m < gcount; m++) {
            tos[m][each] = px[chs[m]];
        }
    }
}

/* Fills `rows` rows of `width` elements, one after the other, each with one value: the values lie `stride` bytes
 * apart. It is `gather_run` with a step of no bytes for many rows at once, with nothing between two rows but the
 * next value: for rows of a few elements the walk from one row to the next costs more than the row. The lengths a
 * colour image has are written out so that the compiler knows the inner loop's count. */
static void
fill_rows_elem(char *to_raw, const char *from, npy_intp rows, npy_intp width, npy_intp stride, int is_f32)
{
    if (is_f32) {
        float *to = (float *)to_raw;
#define FILL32(count) \
    for (npy_intp row = 0; row < rows; row++, from += stride, to += (count)) { \
        float value = *(const float *)from; \
        for (npy_intp each = 0; each < (count); each++) { \
            to[each] = value; \
        } \
    }
        switch (width) {
        case 2: FILL32(2) break;
        case 3: FILL32(3) break;
        case 4: FILL32(4) break;
        default: FILL32(width)
        }
#undef FILL32
        return;
    }
    double *to = (double *)to_raw;
#define FILL64(count) \
    for (npy_intp row = 0; row < rows; row++, from += stride, to += (count)) { \
        double value = *(const double *)from; \
        for (npy_intp each = 0; each < (count); each++) { \
            to[each] = value; \
        } \
    }
    switch (width) {
    case 2:
        FILL64(2)
        break;
    case 3:
        FILL64(3)
        break;
    case 4:
        FILL64(4)
        break;
    default:
        FILL64(width)
    }
#undef FILL64
}

/* Describes a group of 2 to 4 gathered operands occupying distinct channels of one interleaved array. */
typedef struct {
    int k;            /* Channel count / inner stride in elements (2, 3, or 4). */
    int count;        /* Number of active gathered members in this group (2..k). */
    int members[4];   /* Indices into `gathered[]`. */
    int channels[4];  /* Channel offset (0..k-1) from group base pointer for each member. */
    int leader;       /* `members[0]`, whose row walk advances the group in lockstep. */
} ch_group;

/* Where the rows of one array are while the shape is walked row by row: the row the walk is at, as a position
 * along each outer dimension, where it lies in memory, and at which element of the walk it starts. */
typedef struct {
    npy_intp position[MOST_DIMENSIONS];
    npy_intp start;
    int done;
} row_walk;

/* Moves a walk of rows to the next row: the position, and the place in memory of each of `count` arrays. A row is
 * the dimensions from `inner` inwards, `width` elements, and the dimensions outside it are stepped. */
static void
next_row(row_walk *walk, operand **arrays, char **rows, int count, int inner, npy_intp width, const npy_intp *shape)
{
    int axis = inner - 1;
    for (; axis >= 0; axis--) {
        if (++walk->position[axis] < shape[axis]) {
            for (int each = 0; each < count; each++) {
                rows[each] += arrays[each]->strides[axis];
            }
            break;
        }
        for (int each = 0; each < count; each++) {
            rows[each] -= arrays[each]->strides[axis] * (shape[axis] - 1);
        }
        walk->position[axis] = 0;
    }
    walk->start += width;
    walk->done = axis < 0;
}

/* The outermost dimension from which every one of `count` arrays walks at one step to the end of its innermost:
 * each dimension's stride is the length of the one inside it times that one's stride, so the elements of those
 * dimensions lie a fixed step apart, as a row's do. `tke[:, :, :, tau]` of a grid with three time levels is all
 * its elements, three apart. Returns the dimension; the innermost when no other joins it. */
static int
joined_from(operand **arrays, int count, int dimensions, const npy_intp *shape)
{
    int inner = dimensions - 1;
    for (; inner > 0; inner--) {
        for (int each = 0; each < count; each++) {
            if (arrays[each]->strides[inner - 1] != arrays[each]->strides[inner] * shape[inner]) {
                return inner;
            }
        }
    }
    return inner;
}

/* A program on arrays of which one steps over elements (a column of a table), which no kernel can read where it
 * lies.
 *
 * The shape is walked element by element in the order of its rows, a block at a time. An array that lies in that
 * order, one row after the other, is read where it is. Any other is gathered: the rows of the block are copied
 * into a buffer of the array's own, by a loop written here and not a call for each row. The result is written
 * where it belongs when it lies in the order of the rows, and otherwise into a buffer whose rows are copied out,
 * as it is when it is one of the arrays read, so that every row of a block is read before one is written.
 *
 * A row is as many of the innermost dimensions as every array gathered walks at one step (`joined_from`): an
 * array that steps the same way through all of them is copied by one loop over the lot. An array that is read in
 * two places of the program, `vel[s]` in both halves of a flux, is gathered once. Where a row is shorter than
 * `SHORTEST_RUN`, in the arrays gathered or in a result copied out, nothing is done: the copies of rows that
 * short cost what they save.
 *
 * A copy for each array that lies otherwise, within the cache, in place of a pass over memory for each step.
 * Returns 1 when the program was made, 0 when it was not and nothing was done, or -1 with an error set. */
static void
seek_row_walk(row_walk *walk, const operand *arr, char **row_ptr, npy_intp start_el,
              int inner, npy_intp width, const npy_intp *shape)
{
    npy_intp row_idx = start_el / width;
    walk->start = row_idx * width;
    walk->done = 0;
    *row_ptr = arr->data;
    npy_intp rem = row_idx;
    for (int axis = inner - 1; axis >= 0; axis--) {
        npy_intp idx = rem % shape[axis];
        rem /= shape[axis];
        walk->position[axis] = idx;
        if (idx != 0) {
            *row_ptr += arr->strides[axis] * idx;
        }
    }
    if (rem != 0) {
        walk->done = 1;
    }
}

/* Finds co-located interleaved channel groups among `gathered[0..gathered_count-1]`. */
static int
build_channel_groups(operand **gathered, int gathered_count, const int *inner_of, const npy_intp *width_of,
                     int dimensions, npy_intp elem, ch_group *groups, int *in_group)
{
    int group_count = 0;
    int last = dimensions - 1;
    for (int i = 0; i < gathered_count; i++) {
        in_group[i] = -1;
    }
    for (int i = 0; i < gathered_count; i++) {
        if (in_group[i] >= 0) {
            continue;
        }
        npy_intp step = gathered[i]->strides[last];
        if (step != 2 * elem && step != 3 * elem && step != 4 * elem) {
            continue;
        }
        int k = (int)(step / elem);
        int members[4] = {i, 0, 0, 0};
        int rel[4] = {0, 0, 0, 0};
        int found = 1;
        int min_rel = 0, max_rel = 0;
        for (int j = i + 1; j < gathered_count && found < k; j++) {
            if (in_group[j] >= 0 || inner_of[j] != inner_of[i] || width_of[j] != width_of[i]) {
                continue;
            }
            if (memcmp(gathered[j]->strides, gathered[i]->strides, (size_t)dimensions * sizeof(npy_intp)) != 0) {
                continue;
            }
            ptrdiff_t diff = gathered[j]->data - gathered[i]->data;
            if (diff % elem != 0) {
                continue;
            }
            npy_intp r = (npy_intp)(diff / elem);
            /* Two unrelated arrays can lie farther apart than an `int` counts, so this comes before the cast. */
            if (r <= -k || r >= k) {
                continue;
            }
            int lo = r < min_rel ? (int)r : min_rel;
            int hi = r > max_rel ? (int)r : max_rel;
            if (hi - lo >= k) {
                continue;
            }
            int dup = 0;
            for (int m = 0; m < found; m++) {
                if (rel[m] == (int)r) {
                    dup = 1;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            members[found] = j;
            rel[found] = (int)r;
            found++;
            min_rel = lo;
            max_rel = hi;
        }
        if (found >= 2) {
            ch_group *g = &groups[group_count];
            g->k = k;
            g->count = found;
            g->leader = members[0];
            for (int m = 0; m < found; m++) {
                g->members[m] = members[m];
                g->channels[m] = rel[m] - min_rel;
                in_group[members[m]] = group_count;
            }
            group_count++;
        }
    }
    return group_count;
}

static void
flat_gather_block(int is_f32, npy_intp elem, npy_intp block, npy_intp start, npy_intp length,
                  int dimensions, const npy_intp *shape, operand **gathered, int gathered_count,
                  const int *inner_of, const npy_intp *width_of, const ch_group *groups, int group_count,
                  const int *in_group, row_walk *reading, char **rows, char *copies)
{
    int last = dimensions - 1;
    for (int gidx = 0; gidx < group_count; gidx++) {
        const ch_group *g = &groups[gidx];
        int leader = g->leader;
        row_walk *walk = &reading[leader];
        npy_intp step = gathered[leader]->strides[last], width = width_of[leader];
        int leader_ch = g->channels[0];
        while (!walk->done && walk->start < start + length) {
            npy_intp from = walk->start > start ? walk->start : start;
            npy_intp upto = walk->start + width < start + length ? walk->start + width : start + length;
            npy_intp cnt = upto - from;
            const char *base = rows[leader] + (from - walk->start) * step - (npy_intp)leader_ch * elem;
            if (is_f32) {
                float *tos[4];
                for (int m = 0; m < g->count; m++) {
                    tos[m] = (float *)(slot_ptr(copies, (size_t)g->members[m], block, elem) + (from - start) * elem);
                }
                gather_group_f32(tos, base, cnt, g->k, g->channels, g->count);
            } else {
                double *tos[4];
                for (int m = 0; m < g->count; m++) {
                    tos[m] = (double *)(slot_ptr(copies, (size_t)g->members[m], block, elem) + (from - start) * elem);
                }
                gather_group_f64(tos, base, cnt, g->k, g->channels, g->count);
            }
            if (walk->start + width > start + length) {
                break;
            }
            next_row(walk, &gathered[leader], &rows[leader], 1, inner_of[leader], width, shape);
        }
    }
    for (int each = 0; each < gathered_count; each++) {
        if (in_group[each] >= 0) {
            continue;
        }
        row_walk *walk = &reading[each];
        npy_intp step = gathered[each]->strides[last], width = width_of[each];
        char *copy = slot_ptr(copies, (size_t)each, block, elem);
        while (!walk->done && walk->start < start + length) {
            if (step == 0 && inner_of[each] > 0 && walk->start >= start) {
                int line = inner_of[each] - 1;
                npy_intp fit = (start + length - walk->start) / width;
                npy_intp left = shape[line] - 1 - walk->position[line];
                npy_intp many = fit < left ? fit : left;
                if (many > 0) {
                    npy_intp apart = gathered[each]->strides[line];
                    fill_rows_elem(copy + (walk->start - start) * elem, rows[each], many, width, apart, is_f32);
                    walk->position[line] += many;
                    rows[each] += many * apart;
                    walk->start += many * width;
                    continue;
                }
            }
            npy_intp from = walk->start > start ? walk->start : start;
            npy_intp upto = walk->start + width < start + length ? walk->start + width : start + length;
            gather_run_elem(copy + (from - start) * elem, rows[each] + (from - walk->start) * step, upto - from, step, is_f32);
            if (walk->start + width > start + length) {
                break;
            }
            next_row(walk, &gathered[each], &rows[each], 1, inner_of[each], width, shape);
        }
    }
}

#if !defined(_WIN32)
typedef struct {
    const program_step *steps;
    Py_ssize_t step_count;
    operand *reads;
    int arrays;
    const double *floats;
    int dimensions;
    const npy_intp *shape;
    npy_intp block;
    int buffers;
    int scattered;
    int is_f32;
    npy_intp total;
    const int *direct;
    operand **gathered;
    const int *gathered_at;
    int gathered_count;
    const int *inner_of;
    const npy_intp *width_of;
    const ch_group *groups;
    int group_count;
    const int *in_group;
    int inner_out;
    npy_intp width_out;
} flat_par_ctx;

static void
flat_par_job(int tid, int n_threads, void *opaque)
{
    const flat_par_ctx *ctx = (const flat_par_ctx *)opaque;
    int is_f32 = ctx->is_f32;
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp block = ctx->block, total = ctx->total;
    npy_intp num_blocks = (total + block - 1) / block;
    npy_intp b_lo, b_hi;
    split_range(num_blocks, tid, n_threads, &b_lo, &b_hi);
    npy_intp start_lo = b_lo * block;
    npy_intp start_hi = b_hi * block;
    if (start_hi > total) {
        start_hi = total;
    }
    if (start_lo >= start_hi) {
        return;
    }
    size_t scratch_elems = ((size_t)(ctx->buffers + 1 + ctx->gathered_count) * (size_t)block * (size_t)elem + 7) / 8;
    char *memory = (char *)worker_scratch_get(tid, scratch_elems);
    if (memory == NULL) {
        return;
    }
    char *result = slot_ptr(memory, (size_t)ctx->buffers, block, elem);
    char *copies = slot_ptr(result, 1, block, elem);
    operand *target = &ctx->reads[ctx->arrays];
    char *rows[MOST_OPERANDS], *out_row = NULL;
    row_walk reading[MOST_OPERANDS], writing;
    for (int each = 0; each < ctx->gathered_count; each++) {
        if (ctx->in_group[each] >= 0 && ctx->groups[ctx->in_group[each]].leader != each) {
            continue;
        }
        seek_row_walk(&reading[each], ctx->gathered[each], &rows[each], start_lo,
                      ctx->inner_of[each], ctx->width_of[each], ctx->shape);
    }
    if (ctx->scattered) {
        seek_row_walk(&writing, target, &out_row, start_lo, ctx->inner_out, ctx->width_out, ctx->shape);
    } else {
        memset(&writing, 0, sizeof(writing));
        writing.done = 1;
    }
    int last = ctx->dimensions - 1;
    for (npy_intp start = start_lo; start < start_hi; start += block) {
        npy_intp length = start_hi - start < block ? start_hi - start : block;
        flat_gather_block(is_f32, elem, block, start, length, ctx->dimensions, ctx->shape,
                          ctx->gathered, ctx->gathered_count, ctx->inner_of, ctx->width_of,
                          ctx->groups, ctx->group_count, ctx->in_group, reading, rows, copies);
        for (Py_ssize_t each = 0; each < ctx->step_count; each++) {
            const program_step *step = &ctx->steps[each];
            int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
            uintptr_t integers[MOST_INTEGERS] = {0};
            double values[MOST_NUMBERS] = {0};
            for (int place = 0; place < vectors; place++) {
                int from = step->reads[place];
                if (from >= MOST_OPERANDS) {
                    integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), block, elem);
                } else if (ctx->direct[from]) {
                    integers[place] = (uintptr_t)(ctx->reads[from].data + start * elem);
                } else {
                    integers[place] = (uintptr_t)slot_ptr(copies, (size_t)ctx->gathered_at[from], block, elem);
                }
            }
            if (step->writes != RESULT) {
                integers[vectors] = (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), block, elem);
            } else {
                integers[vectors] = ctx->scattered ? (uintptr_t)result : (uintptr_t)(target->data + start * elem);
            }
            integers[vectors + 1] = (uintptr_t)length;
            for (int place = 0; place < scalars; place++) {
                values[place] = ctx->floats[step->numbers[place]];
            }
            call_kernel_step(step->kernel, integers, values);
        }
        while (ctx->scattered && !writing.done && writing.start < start + length) {
            npy_intp from = writing.start > start ? writing.start : start;
            npy_intp upto = writing.start + ctx->width_out < start + length ? writing.start + ctx->width_out : start + length;
            npy_intp step = target->strides[last];
            char *to = out_row + (from - writing.start) * step;
            const char *source = result + (from - start) * elem;
            scatter_run_elem(to, source, upto - from, step, is_f32);
            if (writing.start + ctx->width_out > start + length) {
                break;
            }
            next_row(&writing, &target, &out_row, 1, ctx->inner_out, ctx->width_out, ctx->shape);
        }
    }
}
#endif

static int
program_flat(const program_step *steps, Py_ssize_t step_count, operand *reads, int arrays, const double *floats,
             int dimensions, const npy_intp *shape, npy_intp block, int buffers, int in_place,
             int is_f32, unsigned int guarded_hw, fault_info *fault)
{
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp kblock = is_f32 ? 16 : 8;
    operand *target = &reads[arrays];
    int last = dimensions - 1;
    npy_intp total = 1;
    for (int axis = 0; axis < dimensions; axis++) {
        total *= shape[axis];
    }
    int direct[MOST_OPERANDS + 1];
    operand *gathered[MOST_OPERANDS];
    int gathered_at[MOST_OPERANDS], gathered_count = 0;
    for (int place = 0; place <= arrays; place++) {
        npy_intp inside = elem;
        direct[place] = 1;
        for (int axis = last; axis >= 0; axis--) {
            direct[place] = direct[place] && (shape[axis] == 1 || reads[place].strides[axis] == inside);
            inside *= shape[axis];
        }
        if (place < arrays && !direct[place]) {
            int known = -1;
            for (int each = 0; each < gathered_count && known < 0; each++) {
                if (gathered[each]->data == reads[place].data
                    && memcmp(gathered[each]->strides, reads[place].strides, (size_t)dimensions * sizeof(npy_intp)) == 0) {
                    known = each;
                }
            }
            if (known >= 0) {
                gathered_at[place] = known;
            } else {
                gathered_at[place] = gathered_count;
                gathered[gathered_count++] = &reads[place];
            }
        }
    }
    int scattered = !direct[arrays] || in_place;
    int inner_of[MOST_OPERANDS], inner_out = joined_from(&target, 1, dimensions, shape);
    npy_intp width_of[MOST_OPERANDS], width_out = 1;
    for (int axis = last; axis >= 0; axis--) {
        width_out *= axis >= inner_out ? shape[axis] : 1;
    }
    for (int each = 0; each < gathered_count; each++) {
        inner_of[each] = joined_from(&gathered[each], 1, dimensions, shape);
        width_of[each] = 1;
        for (int axis = last; axis >= inner_of[each]; axis--) {
            width_of[each] *= shape[axis];
        }
        if (gathered[each]->strides[last] != 0 && width_of[each] < SHORTEST_RUN) {
            return 0;
        }
    }
    if (!direct[arrays] && width_out < SHORTEST_RUN) {
        return 0;
    }
    ch_group groups[MOST_OPERANDS];
    int in_group[MOST_OPERANDS];
    int group_count = build_channel_groups(gathered, gathered_count, inner_of, width_of, dimensions, elem, groups, in_group);
    if (block > total) {
        block = total + (kblock - total % kblock) % kblock;
    }
#if !defined(_WIN32)
    if (!guarded_hw && !in_place) {
        npy_intp num_blocks = (total + block - 1) / block;
        int n_threads = choose_threads(total, num_blocks);
        if (n_threads > 1) {
            flat_par_ctx ctx = {
                steps, step_count, reads, arrays, floats, dimensions, shape, block, buffers, scattered, is_f32, total,
                direct, gathered, gathered_at, gathered_count, inner_of, width_of, groups, group_count, in_group,
                inner_out, width_out
            };
            unsigned int hw = 0;
            if (pool_dispatch(n_threads, flat_par_job, &ctx, &hw) < 0) {
                PyErr_NoMemory();
                return -1;
            }
            fault->raised = hw_flags_to_fe(hw);
            return 1;
        }
    }
#endif
    size_t scratch_elems = ((size_t)(buffers + 1 + gathered_count) * (size_t)block * (size_t)elem + 7) / 8;
    char *memory = (char *)scratch_get(scratch_elems);
    if (memory == NULL) {
        return -1;
    }
    char *result = slot_ptr(memory, (size_t)buffers, block, elem);
    char *copies = slot_ptr(result, 1, block, elem);
    char *rows[MOST_OPERANDS], *out_row = target->data;
    for (int each = 0; each < gathered_count; each++) {
        rows[each] = gathered[each]->data;
    }
    row_walk reading[MOST_OPERANDS], writing = {{0}, 0, 0};
    memset(reading, 0, sizeof reading);
    for (npy_intp start = 0; start < total; start += block) {
        npy_intp length = total - start < block ? total - start : block;
        flat_gather_block(is_f32, elem, block, start, length, dimensions, shape,
                          gathered, gathered_count, inner_of, width_of,
                          groups, group_count, in_group, reading, rows, copies);
        for (Py_ssize_t each = 0; each < step_count; each++) {
            const program_step *step = &steps[each];
            int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
            uintptr_t integers[MOST_INTEGERS] = {0};
            double values[MOST_NUMBERS] = {0};
            for (int place = 0; place < vectors; place++) {
                int from = step->reads[place];
                if (from >= MOST_OPERANDS) {
                    integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), block, elem);
                } else if (direct[from]) {
                    integers[place] = (uintptr_t)(reads[from].data + start * elem);
                } else {
                    integers[place] = (uintptr_t)slot_ptr(copies, (size_t)gathered_at[from], block, elem);
                }
            }
            if (step->writes != RESULT) {
                integers[vectors] = (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), block, elem);
            } else {
                integers[vectors] = scattered ? (uintptr_t)result : (uintptr_t)(target->data + start * elem);
            }
            integers[vectors + 1] = (uintptr_t)length;
            for (int place = 0; place < scalars; place++) {
                values[place] = floats[step->numbers[place]];
            }
            call_kernel_step(step->kernel, integers, values);
        }
        if (guarded_hw) {
            unsigned int hw = hw_flags_read();
            if (hw & guarded_hw) {
                fault->raised = hw_flags_to_fe(hw);
                if (start > 0) {
                    fault->committed = 1;
                    linear_to_index(start, 0, dimensions, shape, fault->index);
                }
                return 1;
            }
        }
        while (scattered && !writing.done && writing.start < start + length) {
            npy_intp from = writing.start > start ? writing.start : start;
            npy_intp upto = writing.start + width_out < start + length ? writing.start + width_out : start + length;
            npy_intp step = target->strides[last];
            char *to = out_row + (from - writing.start) * step;
            const char *source = result + (from - start) * elem;
            scatter_run_elem(to, source, upto - from, step, is_f32);
            if (writing.start + width_out > start + length) {
                break;
            }
            next_row(&writing, &target, &out_row, 1, inner_out, width_out, shape);
        }
    }
    return 1;
}

/* The most of a walk that may be elements between rows, as a divisor: a quarter. More than that and the rows are
 * not walked as one stretch, since the steps would mostly compute what nobody asked for, and a row of
 * `SHORTEST_ROW` elements or more is quicker as a program of its own. */
#define MOST_BETWEEN 4
/* For rows shorter than `SHORTEST_ROW`, how many times a row's length the rows may lie apart and still be walked
 * straight through. NumPy's own loop is called once for each such row, which costs it more than the row's
 * arithmetic does: `particles[:, :2] += particles[:, 2:] * dt` on 100,000 rows takes it 1,255 µs, and the same
 * arithmetic on 200,000 elements in one run 82 µs. So a walk that computes eight times what was asked for still
 * wins. Timed on 400,000 elements in rows of 2 to 15, every 1.25 to 8 times their length, a program of one kernel
 * is 1.3 to 2.9 times NumPy's passes and one of two kernels 1.05 to 3.2 times, but for one layout of the 98 that
 * is 0.93. Not timed farther apart. */
#define MOST_SPREAD 8

/* A program on rows too short to be worth a call each, where the rows lie at one pitch in every array: slices that
 * cut the innermost dimension, `x[2:-2, 2:-2, :-1]` of a grid 26 deep, are rows of 25 elements every 26.
 *
 * Such rows cannot be joined, since a row does not end where the next begins. But every array has the same
 * elements between its rows as it has rows, so the steps can walk each array straight through, from its first
 * element to its last, the elements between the rows included: element for element the arrays still correspond.
 * What the steps make of the elements between rows is never looked at. The last step writes a buffer of a block,
 * and only the rows are copied from it to where the result belongs, which may be laid out any way. So the arrays
 * are read where they lie, with no copy, at the cost of the arithmetic on the elements between rows.
 *
 * An array that is the same along a dimension walked this way (`dzt[None, None, :-1]`) is read from a buffer that
 * holds its stretch at the others' pitch, over and over. Dimensions are taken from the innermost outwards for as
 * long as the arrays agree; the ones left are stepped one position at a time, as everywhere.
 *
 * The elements between rows are other elements of the same arrays, so they are numbers like any, and are read
 * within the arrays' memory. Their arithmetic can raise a floating-point flag that no row raised; the result is
 * then dropped like any that raised one, and NumPy's calls made.
 *
 * How much may lie between rows is `MOST_BETWEEN` of the walk, and for rows of a few elements `MOST_SPREAD` times
 * the row: rows shorter than `SHORTEST_ROW`, or `SLIGHT_ROW` at most for a program of one kernel that reads fewer
 * than `FEWEST_READ`.
 *
 * Returns 1 when the program was made this way, 0 when it does not apply and nothing was done, -1 with an error. */
#if !defined(_WIN32)
typedef struct {
    const program_step *steps;
    Py_ssize_t step_count;
    const operand *reads;
    int arrays;
    int numbers_given;
    int dimensions;
    const npy_intp *shape;
    npy_intp block;
    int buffers;
    int first;
    const npy_intp *pitch;
    const npy_intp *period;
    const npy_intp *own;
    const npy_intp *tile_at;
    size_t needed;
    npy_intp extent;
    npy_intp outer_count;
    int split_first;
    int is_f32;
    const double *shared_floats;
    const char *shared_tiles;
} spanned_par_ctx;

static void
spanned_fill_tiles(char *memory, const operand *reads, int arrays, const npy_intp *period,
                   const npy_intp *own, const npy_intp *tile_at, npy_intp block, npy_intp elem, const char **copied)
{
    for (int place = 0; place < arrays; place++) {
        if (!period[place] || reads[place].data == copied[place]) {
            continue;
        }
        char *tile = memory + tile_at[place] * elem;
        npy_intp held = period[place], length = block + period[place];
        memcpy(tile, reads[place].data, (size_t)own[place] * (size_t)elem);
        for (npy_intp each = own[place]; each < held; each++) {
            memcpy(tile + each * elem, tile, (size_t)elem);
        }
        while (held < length) {
            npy_intp more = held < length - held ? held : length - held;
            memcpy(tile + held * elem, tile, (size_t)more * (size_t)elem);
            held += more;
        }
        copied[place] = reads[place].data;
    }
}

static void
spanned_run_range(char *memory, const char *tile_base, const operand *reads, int arrays,
                  const double *floats, const program_step *steps, Py_ssize_t step_count,
                  int dimensions, const npy_intp *shape, npy_intp block, int buffers, int is_f32,
                  int first, const npy_intp *pitch, const npy_intp *period, const npy_intp *tile_at,
                  npy_intp r_lo, npy_intp r_hi, npy_intp full_extent)
{
    npy_intp elem = is_f32 ? 4 : 8;
    const operand *target = &reads[arrays];
    int last = dimensions - 1;
    npy_intp width = shape[last];
    npy_intp out_step = target->strides[last];
    char *result = slot_ptr(memory, (size_t)buffers, block, elem);
    npy_intp row_base = r_lo * pitch[first];
    npy_intp inner_extent = full_extent - (shape[first] - 1) * pitch[first];
    npy_intp sub_extent = (r_hi - r_lo - 1) * pitch[first] + inner_extent;
    npy_intp sub_rows_first = r_hi - r_lo;
    npy_intp row[MOST_DIMENSIONS] = {0};
    npy_intp row_at = 0;
    char *row_out = target->data + r_lo * target->strides[first];
    int rows_left = 1;
    for (npy_intp start = 0; start < sub_extent; start += block) {
        npy_intp length = sub_extent - start < block ? sub_extent - start : block;
        for (Py_ssize_t each = 0; each < step_count; each++) {
            const program_step *step = &steps[each];
            int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
            uintptr_t integers[MOST_INTEGERS] = {0};
            double values[MOST_NUMBERS] = {0};
            for (int place = 0; place < vectors; place++) {
                int from = step->reads[place];
                if (from >= MOST_OPERANDS) {
                    integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), block, elem);
                } else if (period[from]) {
                    integers[place] = (uintptr_t)(tile_base + (tile_at[from] + (row_base + start) % period[from]) * elem);
                } else {
                    integers[place] = (uintptr_t)(reads[from].data + (row_base + start) * elem);
                }
            }
            integers[vectors] = step->writes == RESULT ? (uintptr_t)result
                                                       : (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), block, elem);
            integers[vectors + 1] = (uintptr_t)length;
            for (int place = 0; place < scalars; place++) {
                values[place] = floats[step->numbers[place]];
            }
            call_kernel_step(step->kernel, integers, values);
        }
        while (rows_left && row_at < start + length) {
            npy_intp from = row_at > start ? row_at : start;
            npy_intp upto = row_at + width < start + length ? row_at + width : start + length;
            scatter_run_elem(row_out + (from - row_at) * out_step, result + (from - start) * elem,
                             upto - from, out_step, is_f32);
            if (row_at + width > start + length) {
                break;
            }
            int axis = last - 1;
            for (; axis >= first; axis--) {
                npy_intp limit = (axis == first) ? sub_rows_first : shape[axis];
                if (++row[axis] < limit) {
                    row_at += pitch[axis];
                    row_out += target->strides[axis];
                    break;
                }
                row_at -= (limit - 1) * pitch[axis];
                row_out -= (limit - 1) * target->strides[axis];
                row[axis] = 0;
            }
            rows_left = axis >= first;
        }
    }
}

static void
spanned_par_job(int tid, int n_threads, void *opaque)
{
    const spanned_par_ctx *ctx = (const spanned_par_ctx *)opaque;
    int is_f32 = ctx->is_f32;
    npy_intp elem = is_f32 ? 4 : 8;
    if (ctx->split_first) {
        npy_intp r_lo, r_hi;
        split_range(ctx->shape[ctx->first], tid, n_threads, &r_lo, &r_hi);
        if (r_lo >= r_hi) {
            return;
        }
        size_t local_needed = ((size_t)(ctx->buffers + 1) * (size_t)ctx->block * (size_t)elem + 7) / 8;
        char *memory = (char *)worker_scratch_get(tid, local_needed);
        if (memory == NULL) {
            return;
        }
        spanned_run_range(memory, ctx->shared_tiles, ctx->reads, ctx->arrays, ctx->shared_floats,
                          ctx->steps, ctx->step_count, ctx->dimensions, ctx->shape, ctx->block, ctx->buffers, is_f32,
                          ctx->first, ctx->pitch, ctx->period, ctx->tile_at, r_lo, r_hi, ctx->extent);
    } else {
        npy_intp lo, hi;
        split_range(ctx->outer_count, tid, n_threads, &lo, &hi);
        if (lo >= hi) {
            return;
        }
        size_t local_needed = (ctx->needed * (size_t)elem + 7) / 8;
        char *memory = (char *)worker_scratch_get(tid, local_needed);
        if (memory == NULL) {
            return;
        }
        operand reads[2 * MOST_OPERANDS + 1];
        memcpy(reads, ctx->reads, (size_t)(ctx->arrays + 1 + ctx->numbers_given) * sizeof(operand));
        const operand *numbers = &reads[ctx->arrays + 1];
        npy_intp position[MOST_DIMENSIONS] = {0};
        seek_outer_pos(reads, ctx->arrays + 1 + ctx->numbers_given, ctx->first, ctx->shape, lo, position);
        double floats[MOST_OPERANDS];
        const char *copied[MOST_OPERANDS] = {NULL};
        for (npy_intp item = lo; item < hi; item++) {
            for (int place = 0; place < ctx->numbers_given; place++) {
                floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
            }
            spanned_fill_tiles(memory, reads, ctx->arrays, ctx->period, ctx->own, ctx->tile_at, ctx->block, elem, copied);
            spanned_run_range(memory, memory, reads, ctx->arrays, floats, ctx->steps, ctx->step_count,
                              ctx->dimensions, ctx->shape, ctx->block, ctx->buffers, is_f32, ctx->first,
                              ctx->pitch, ctx->period, ctx->tile_at, 0, ctx->shape[ctx->first], ctx->extent);
            if (item + 1 < hi) {
                for (int axis = ctx->first - 1; axis >= 0; axis--) {
                    if (++position[axis] < ctx->shape[axis]) {
                        for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                            if (reads[place].is_array) {
                                reads[place].data += reads[place].strides[axis];
                            }
                        }
                        break;
                    }
                    for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                        if (reads[place].is_array) {
                            reads[place].data -= reads[place].strides[axis] * (ctx->shape[axis] - 1);
                        }
                    }
                    position[axis] = 0;
                }
            }
        }
    }
}
#endif

static int
program_spanned(const program_step *steps, Py_ssize_t step_count, operand *reads, int arrays, operand *numbers,
                int numbers_given, int dimensions, const npy_intp *shape, npy_intp block, int buffers,
                int is_f32, unsigned int guarded_hw, fault_info *fault)
{
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp kblock = is_f32 ? 16 : 8;
    /* The longest row that may have more than `MOST_BETWEEN` between it and the next. */
    int slight = step_count == 1 && steps[0].kernel->vectors + steps[0].kernel->scalars < FEWEST_READ;
    npy_intp spread_below = slight ? SLIGHT_ROW + 1 : SHORTEST_ROW;
    operand *target = &reads[arrays];
    int last = dimensions - 1;
    npy_intp width = shape[last];
    if (dimensions < 2 || arrays == 0) {
        return 0;
    }
    for (int place = 0; place < arrays; place++) {
        if (reads[place].strides[last] != elem) {
            return 0;
        }
    }
    npy_intp pitch[MOST_DIMENSIONS] = {0}, period[MOST_OPERANDS] = {0}, own[MOST_OPERANDS] = {0};
    npy_intp extent = width;
    int first = last;
    for (int axis = last - 1; axis >= 0; axis--) {
        if (shape[axis] == 1) {
            first = axis;
            continue;
        }
        npy_intp common = 0;
        int agreed = 1;
        for (int place = 0; place < arrays && agreed; place++) {
            npy_intp stride = reads[place].strides[axis];
            if (period[place]) {
                agreed = stride == 0;
            } else if (stride != 0) {
                agreed = stride % elem == 0 && (common == 0 || stride == common);
                common = stride;
            }
        }
        for (int place = 0; place < numbers_given && agreed; place++) {
            agreed = !numbers[place].is_array || numbers[place].strides[axis] == 0;
        }
        npy_intp step = common / elem;
        if (!agreed || common == 0 || step < extent) {
            break;
        }
        if (axis == last - 1 && width < spread_below ? step > width * MOST_SPREAD : (step - extent) * MOST_BETWEEN > step) {
            break;
        }
        int fits = 1;
        for (int place = 0; place < arrays; place++) {
            fits = fits && (period[place] || reads[place].strides[axis] != 0 || step <= LONGEST_PERIOD);
        }
        if (!fits) {
            break;
        }
        for (int place = 0; place < arrays; place++) {
            if (!period[place] && reads[place].strides[axis] == 0) {
                period[place] = step;
                own[place] = extent;
            }
        }
        pitch[axis] = step;
        extent += (shape[axis] - 1) * step;
        first = axis;
    }
    if (first == last || extent < SHORTEST_RUN) {
        return 0;
    }
    if (block > extent) {
        block = extent + (kblock - extent % kblock) % kblock;
    }
    size_t needed = (size_t)(buffers + 1) * (size_t)block;
    npy_intp tile_at[MOST_OPERANDS];
    for (int place = 0; place < arrays; place++) {
        tile_at[place] = (npy_intp)needed;
        if (period[place]) {
            needed += (size_t)(block + period[place]);
        }
    }
    char *memory = (char *)scratch_get((needed * (size_t)elem + 7) / 8);
    if (memory == NULL) {
        return -1;
    }
#if !defined(_WIN32)
    if (!guarded_hw) {
        npy_intp o_count = first > 0 ? outer_total(first, shape) : 1;
        npy_intp total = 1;
        for (int axis = 0; axis < dimensions; axis++) {
            total *= shape[axis];
        }
        int cfg_t = choose_threads(total, o_count >= shape[first] ? o_count : shape[first]);
        if (cfg_t > 1) {
            if (o_count >= cfg_t) {
                int n_threads = choose_threads(total, o_count);
                spanned_par_ctx ctx = {
                    steps, step_count, reads, arrays, numbers_given, dimensions, shape, block, buffers,
                    first, pitch, period, own, tile_at, needed, extent, o_count, 0, is_f32, NULL, NULL
                };
                unsigned int hw = 0;
                if (pool_dispatch(n_threads, spanned_par_job, &ctx, &hw) < 0) {
                    PyErr_NoMemory();
                    return -1;
                }
                fault->raised = hw_flags_to_fe(hw);
                return 1;
            }
            if (shape[first] >= 2) {
                int n_threads = choose_threads(total, shape[first]);
                if (n_threads > 1) {
                    npy_intp position[MOST_DIMENSIONS] = {0};
                    double floats[MOST_OPERANDS];
                    const char *copied[MOST_OPERANDS] = {NULL};
                    unsigned int all_hw = 0;
                    for (npy_intp item = 0; item < o_count; item++) {
                        for (int place = 0; place < numbers_given; place++) {
                            floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
                        }
                        spanned_fill_tiles(memory, reads, arrays, period, own, tile_at, block, elem, copied);
                        spanned_par_ctx ctx = {
                            steps, step_count, reads, arrays, numbers_given, dimensions, shape, block, buffers,
                            first, pitch, period, own, tile_at, needed, extent, 1, 1, is_f32, floats, memory
                        };
                        unsigned int hw = 0;
                        if (pool_dispatch(n_threads, spanned_par_job, &ctx, &hw) < 0) {
                            PyErr_NoMemory();
                            return -1;
                        }
                        all_hw |= hw;
                        if (item + 1 < o_count) {
                            for (int axis = first - 1; axis >= 0; axis--) {
                                if (++position[axis] < shape[axis]) {
                                    for (int place = 0; place <= arrays + numbers_given; place++) {
                                        if (reads[place].is_array) {
                                            reads[place].data += reads[place].strides[axis];
                                        }
                                    }
                                    break;
                                }
                                for (int place = 0; place <= arrays + numbers_given; place++) {
                                    if (reads[place].is_array) {
                                        reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                                    }
                                }
                                position[axis] = 0;
                            }
                        }
                    }
                    fault->raised = hw_flags_to_fe(all_hw);
                    return 1;
                }
            }
        }
    }
#endif
    char *result = slot_ptr(memory, (size_t)buffers, block, elem);
    npy_intp out_step = target->strides[last];
    npy_intp position[MOST_DIMENSIONS] = {0};
    double floats[MOST_OPERANDS];
    const char *copied[MOST_OPERANDS] = {NULL};
    int committed_any = 0;
    for (;;) {
        for (int place = 0; place < numbers_given; place++) {
            floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
        }
        spanned_fill_tiles(memory, reads, arrays, period, own, tile_at, block, elem, copied);
        npy_intp row[MOST_DIMENSIONS] = {0};
        npy_intp row_at = 0;
        char *row_out = target->data;
        int rows_left = 1;
        for (npy_intp start = 0; start < extent; start += block) {
            npy_intp length = extent - start < block ? extent - start : block;
            for (Py_ssize_t each = 0; each < step_count; each++) {
                const program_step *step = &steps[each];
                int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
                uintptr_t integers[MOST_INTEGERS] = {0};
                double values[MOST_NUMBERS] = {0};
                for (int place = 0; place < vectors; place++) {
                    int from = step->reads[place];
                    if (from >= MOST_OPERANDS) {
                        integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), block, elem);
                    } else if (period[from]) {
                        integers[place] = (uintptr_t)(memory + (tile_at[from] + start % period[from]) * elem);
                    } else {
                        integers[place] = (uintptr_t)(reads[from].data + start * elem);
                    }
                }
                integers[vectors] = step->writes == RESULT ? (uintptr_t)result
                                                           : (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), block, elem);
                integers[vectors + 1] = (uintptr_t)length;
                for (int place = 0; place < scalars; place++) {
                    values[place] = floats[step->numbers[place]];
                }
                call_kernel_step(step->kernel, integers, values);
            }
            if (guarded_hw) {
                unsigned int hw = hw_flags_read();
                if (hw & guarded_hw) {
                    fault->raised = hw_flags_to_fe(hw);
                    if (committed_any) {
                        fault->committed = 1;
                        for (int a = 0; a < first; a++) {
                            fault->index[a] = position[a];
                        }
                        for (int a = first; a < last; a++) {
                            fault->index[a] = row[a];
                        }
                        fault->index[last] = row_at < start ? start - row_at : 0;
                    }
                    return 1;
                }
            }
            while (rows_left && row_at < start + length) {
                npy_intp from = row_at > start ? row_at : start;
                npy_intp upto = row_at + width < start + length ? row_at + width : start + length;
                if (upto > from) {
                    committed_any = 1;
                }
                scatter_run_elem(row_out + (from - row_at) * out_step, result + (from - start) * elem,
                                 upto - from, out_step, is_f32);
                if (row_at + width > start + length) {
                    break;
                }
                int axis = last - 1;
                for (; axis >= first; axis--) {
                    if (++row[axis] < shape[axis]) {
                        row_at += pitch[axis];
                        row_out += target->strides[axis];
                        break;
                    }
                    row_at -= (shape[axis] - 1) * pitch[axis];
                    row_out -= (shape[axis] - 1) * target->strides[axis];
                    row[axis] = 0;
                }
                rows_left = axis >= first;
            }
        }
        int axis = first - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                for (int place = 0; place <= arrays + numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data += reads[place].strides[axis];
                    }
                }
                break;
            }
            for (int place = 0; place <= arrays + numbers_given; place++) {
                if (reads[place].is_array) {
                    reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                }
            }
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    return 1;
}

/* The kernels that are one operation of arithmetic on two arrays, or on an array and a number: what `program_rows`
 * makes by a loop of its own. `left` and `right` say which side is the kernel's number. */
typedef struct {
    const char *name;
    char operation;
    int left, right;
} row_kernel;
static const row_kernel ROW_KERNELS[] = {
    {"fuse_add_v_v_f64", '+', 0, 0}, {"fuse_sub_v_v_f64", '-', 0, 0}, {"fuse_mul_v_v_f64", '*', 0, 0}, {"fuse_div_v_v_f64", '/', 0, 0},
    {"fuse_add_s_v_f64", '+', 1, 0}, {"fuse_mul_s_v_f64", '*', 1, 0}, {"fuse_sub_s_v_f64", '-', 1, 0}, {"fuse_div_s_v_f64", '/', 1, 0},
    {"fuse_sub_v_s_f64", '-', 0, 1}, {"fuse_div_v_s_f64", '/', 0, 1},
};

/* The entry of `ROW_KERNELS` for a kernel, or NULL when it is none of them. */
static const row_kernel *
row_kernel_of(const fused_kernel *kernel)
{
    for (size_t each = 0; each < sizeof ROW_KERNELS / sizeof ROW_KERNELS[0]; each++) {
        if (strcmp(kernel->name, ROW_KERNELS[each].name) == 0) {
            return &ROW_KERNELS[each];
        }
    }
    return NULL;
}

/* The rows along one dimension of one operation: `rows` of them, `width` elements each, of the arrays at `pa` and
 * `pb` or of one of them and a number, into the rows at `po`. From one row to the next each moves by its own count
 * of bytes: `sa`, `sb`, `so`, and `sx` for the number at `px`, which is nothing for a number that is the same for
 * every row. Each element is the processor's one instruction for the operation, which is what NumPy's loop and the
 * kernel make. */
static void
rows_made(const row_kernel *made, const char *pa, const char *pb, const char *px, char *po, npy_intp rows, npy_intp width,
          npy_intp sa, npy_intp sb, npy_intp sx, npy_intp so)
{
#define ROWS(expression) \
    for (npy_intp row = 0; row < rows; row++) { \
        const double *a = (const double *)(pa + row * sa), *b = (const double *)(pb + row * sb); \
        const double x = *(const double *)(px + row * sx); \
        double *out = (double *)(po + row * so); \
        for (npy_intp each = 0; each < width; each++) { \
            out[each] = expression; \
        } \
        (void)b; \
        (void)x; \
    }
    switch (made->operation) {
    case '+':
        if (made->left) { ROWS(x + a[each]) } else { ROWS(a[each] + b[each]) }
        break;
    case '*':
        if (made->left) { ROWS(x * a[each]) } else { ROWS(a[each] * b[each]) }
        break;
    case '-':
        if (made->left) { ROWS(x - a[each]) } else if (made->right) { ROWS(a[each] - x) } else { ROWS(a[each] - b[each]) }
        break;
    default:
        if (made->left) { ROWS(x / a[each]) } else if (made->right) { ROWS(a[each] / x) } else { ROWS(a[each] / b[each]) }
        break;
    }
#undef ROWS
}

/* A program that is one kernel of one operation, on rows too short for a call each. NumPy's loop is called once for
 * each row of arrays it cannot walk as one run, which costs it more than a short row's arithmetic: `table *
 * weights[:, None]` on 100,000 rows of four takes it 294 µs and `table[:, :2] += made` on rows of two 861 µs. A
 * call of the kernel for each row costs as much. So the operation is made here, by two loops with nothing in them
 * but the rows' arithmetic: 105 µs and 90 µs for those two, written out by themselves. The arrays may lie at any
 * pitch, a number may be another for each row, and the result may be one of the arrays, element for element.
 *
 * `made` is the kernel's entry and `step` the program's one step. The dimension outside the rows is walked by
 * `rows_made`, and the ones outside that are stepped here. Returns 0. */
static int
program_rows(const row_kernel *made, const program_step *step, operand *reads, int arrays, int numbers_given, int dimensions,
             const npy_intp *shape, npy_intp block, unsigned int guarded_hw, fault_info *fault)
{
    operand *target = &reads[arrays], *numbers = &reads[arrays + 1];
    const operand *first = &reads[step->reads[0]];
    const operand *second = step->kernel->vectors > 1 ? &reads[step->reads[1]] : first;
    const operand *number = step->kernel->scalars ? &numbers[step->numbers[0]] : NULL;
    int last = dimensions - 1, along = dimensions - 2;
    /* One value for each row that the planner had read as an array (`weights[:, None]` beside rows this short) is
     * the operation's number here: the kernel of two arrays is made as its like of an array and a number. */
    row_kernel as_made = *made;
    if (step->kernel->vectors > 1 && first->strides[last] == 0) {
        as_made.left = 1;
        number = first;
        first = second;
    } else if (step->kernel->vectors > 1 && second->strides[last] == 0) {
        if (as_made.operation == '+' || as_made.operation == '*') {
            as_made.left = 1; /* Either order gives the same sum and the same product. */
        } else {
            as_made.right = 1;
        }
        number = second;
        second = first;
    }
    made = &as_made;
    double same = number != NULL && !number->is_array ? number->number : 0.0;
    npy_intp width = shape[last], rows = shape[along];
    npy_intp batch_rows = guarded_hw ? (block / width > 0 ? block / width : 1) : 0;
    double *tmp = guarded_hw ? scratch_get((size_t)batch_rows * (size_t)width) : NULL;
    if (guarded_hw && tmp == NULL) {
        return -1;
    }
    int committed_any = 0;
    npy_intp position[MOST_DIMENSIONS] = {0};
    for (;;) {
        const char *px = number != NULL && number->is_array ? number->data : (const char *)&same;
        npy_intp sx = number != NULL && number->is_array ? number->strides[along] : 0;
        if (!guarded_hw) {
            rows_made(made, first->data, second->data, px, target->data, rows, width, first->strides[along],
                      second->strides[along], sx, target->strides[along]);
        } else {
            for (npy_intp r = 0; r < rows; r += batch_rows) {
                npy_intp take = rows - r < batch_rows ? rows - r : batch_rows;
                rows_made(made, first->data + r * first->strides[along], second->data + r * second->strides[along],
                          px + r * sx, (char *)tmp, take, width, first->strides[along], second->strides[along], sx,
                          width * ELEMENT);
                unsigned int hw = hw_flags_read();
                if (hw & guarded_hw) {
                    fault->raised = hw_flags_to_fe(hw);
                    if (committed_any) {
                        fault->committed = 1;
                        for (int a = 0; a < along; a++) {
                            fault->index[a] = position[a];
                        }
                        fault->index[along] = r;
                        fault->index[last] = 0;
                    }
                    return 0;
                }
                char *po = target->data + r * target->strides[along];
                npy_intp so = target->strides[along];
                for (npy_intp row = 0; row < take; row++) {
                    double *dst = (double *)(po + row * so);
                    const double *src = tmp + row * width;
                    for (npy_intp each = 0; each < width; each++) {
                        dst[each] = src[each];
                    }
                }
                committed_any = 1;
            }
        }
        int axis = along - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                for (int place = 0; place <= arrays + numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data += reads[place].strides[axis];
                    }
                }
                break;
            }
            for (int place = 0; place <= arrays + numbers_given; place++) {
                if (reads[place].is_array) {
                    reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                }
            }
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    return 0;
}

/* The kernel `program_stored` makes by a loop of its own: a product of three arrays. */
#define STORED_KERNEL "fuse_product3_f64"

/* A program that is one product of three arrays, stored into a result that steps over elements, in rows shorter
 * than `SHORTEST_RUN` that the arrays read hold as runs: isoneutral mixing's `Ai_bx[2:-2, 2:-2, :-1, ip, kr] =
 * taper * sxb * maskW[2:-2, 2:-2, :-1]`, sixteen such lines on a result with two more axes after its grid.
 *
 * NumPy makes the two products a row at a time and stores the rows at the step: 1,537 µs for a million elements in
 * rows of 25, of which 731 µs the products. Rows that short are not worth gathering (`program_flat`), and a call
 * of the kernel for each row with the row stored afterwards was built and took 1,632 µs: the call costs what the
 * second pass did. Here each row is made into a buffer on the stack by a loop with nothing in it but the two
 * multiplications, in the kernel's order, `a * (b * c)`, and stored from there: 985 µs for that statement written
 * out by itself.
 *
 * `step` is the program's one step. The dimension outside the rows is walked here with the rows, and the ones
 * outside that are stepped. Returns 0. */
#if !defined(_WIN32)
typedef struct {
    const program_step *step;
    const operand *reads;
    int arrays;
    int numbers_given;
    int dimensions;
    const npy_intp *shape;
    npy_intp outer_count;
} stored_par_ctx;

static void
stored_par_job(int tid, int n_threads, void *opaque)
{
    const stored_par_ctx *ctx = (const stored_par_ctx *)opaque;
    int last = ctx->dimensions - 1, along = ctx->dimensions - 2;
    npy_intp rows = ctx->shape[along], width = ctx->shape[last];
    npy_intp total_rows = ctx->outer_count * rows;
    npy_intp lo, hi;
    split_range(total_rows, tid, n_threads, &lo, &hi);
    if (lo >= hi) {
        return;
    }
    operand reads[2 * MOST_OPERANDS + 1];
    memcpy(reads, ctx->reads, (size_t)(ctx->arrays + 1 + ctx->numbers_given) * sizeof(operand));
    operand *target = &reads[ctx->arrays];
    const operand *first = &reads[ctx->step->reads[0]];
    const operand *second = &reads[ctx->step->reads[1]];
    const operand *third = &reads[ctx->step->reads[2]];
    npy_intp spread = target->strides[last];
    npy_intp position[MOST_DIMENSIONS] = {0};
    npy_intp outer_idx = lo / rows;
    npy_intp row = lo % rows;
    if (along > 0 && outer_idx > 0) {
        seek_outer_pos(reads, ctx->arrays + 1 + ctx->numbers_given, along, ctx->shape, outer_idx, position);
    }
    double made[SHORTEST_RUN];
    for (npy_intp done = lo; done < hi; done++) {
        const double *a = (const double *)(first->data + row * first->strides[along]);
        const double *b = (const double *)(second->data + row * second->strides[along]);
        const double *c = (const double *)(third->data + row * third->strides[along]);
        char *out = target->data + row * target->strides[along];
        for (npy_intp each = 0; each < width; each++) {
            made[each] = a[each] * (b[each] * c[each]);
        }
        for (npy_intp each = 0; each < width; each++) {
            *(double *)(out + each * spread) = made[each];
        }
        if (done + 1 < hi && ++row >= rows) {
            row = 0;
            for (int axis = along - 1; axis >= 0; axis--) {
                if (++position[axis] < ctx->shape[axis]) {
                    for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                        if (reads[place].is_array) {
                            reads[place].data += reads[place].strides[axis];
                        }
                    }
                    break;
                }
                for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data -= reads[place].strides[axis] * (ctx->shape[axis] - 1);
                    }
                }
                position[axis] = 0;
            }
        }
    }
}
#endif

static int
program_stored(const program_step *step, operand *reads, int arrays, int numbers_given, int dimensions, const npy_intp *shape)
{
    operand *target = &reads[arrays];
    const operand *first = &reads[step->reads[0]], *second = &reads[step->reads[1]], *third = &reads[step->reads[2]];
    int last = dimensions - 1, along = dimensions - 2;
    npy_intp rows = shape[along], width = shape[last], spread = target->strides[last];
#if !defined(_WIN32)
    {
        npy_intp o_count = along > 0 ? outer_total(along, shape) : 1;
        npy_intp total_rows = o_count * rows;
        npy_intp total = total_rows * width;
        int n_threads = choose_threads(total, total_rows);
        if (n_threads > 1) {
            stored_par_ctx ctx = {step, reads, arrays, numbers_given, dimensions, shape, o_count};
            unsigned int hw = 0;
            pool_dispatch(n_threads, stored_par_job, &ctx, &hw);
            return (int)hw;
        }
    }
#endif
    npy_intp position[MOST_DIMENSIONS] = {0};
    double made[SHORTEST_RUN];
    for (;;) {
        for (npy_intp row = 0; row < rows; row++) {
            const double *a = (const double *)(first->data + row * first->strides[along]);
            const double *b = (const double *)(second->data + row * second->strides[along]);
            const double *c = (const double *)(third->data + row * third->strides[along]);
            char *out = target->data + row * target->strides[along];
            for (npy_intp each = 0; each < width; each++) {
                made[each] = a[each] * (b[each] * c[each]); /* The kernel's order, which is the expression's. */
            }
            for (npy_intp each = 0; each < width; each++) {
                *(double *)(out + each * spread) = made[each];
            }
        }
        int axis = along - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                for (int place = 0; place <= arrays + numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data += reads[place].strides[axis];
                    }
                }
                break;
            }
            for (int place = 0; place <= arrays + numbers_given; place++) {
                if (reads[place].is_array) {
                    reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                }
            }
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    return 0;
}

/* One step of a program with everything about it that does not change from run to run worked out: the kernel, and
 * for each array it reads and for its result the address of the pointer that says where that is now. An operand's
 * pointer moves as the walk steps; a buffer's stays. */
typedef struct {
    const fused_kernel *kernel;
    int vectors, scalars;
    char **from[MOST_INTEGERS];
    char **into;
    int numbers[MOST_NUMBERS];
} resolved_step;

/* A program whose every run is one block: rows shorter than a block, each row a call of every step. This is where
 * a slice that cuts the innermost dimension ends up when its arrays do not share a pitch, 25 elements to a row,
 * and what a step costs beside its kernel is then much of what the program costs. So everything that is the same
 * for every run is worked out once, and a run is the kernels' calls and the pointers moved on. Against the general
 * walk, on `(a + b) * c - d` over four million elements: 3.9 ms for 4.5 ms on rows of 32, 3.0 to 3.2 for 3.3 on rows
 * of 64, and the same from 128 up.
 *
 * `outer` is how many dimensions are stepped, `run` the elements of a run, `memory` the steps' buffers and `copies`
 * the buffers of the arrays that repeat, each a block. The result is never one of the arrays read: the caller has
 * the general walk for that. Returns 0, or -1 with an error set. */
#if !defined(_WIN32)
typedef struct {
    const program_step *steps;
    Py_ssize_t step_count;
    const operand *reads;
    int arrays;
    int numbers_given;
    const npy_intp *period;
    const int *repeating;
    int repeated;
    int buffers;
    npy_intp block;
    npy_intp run;
    int outer;
    const npy_intp *shape;
    npy_intp outer_count;
    int is_f32;
} runs_par_ctx;

static void
runs_par_job(int tid, int n_threads, void *opaque)
{
    const runs_par_ctx *ctx = (const runs_par_ctx *)opaque;
    int is_f32 = ctx->is_f32;
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp lo, hi;
    split_range(ctx->outer_count, tid, n_threads, &lo, &hi);
    if (lo >= hi) {
        return;
    }
    size_t scratch_elems = ((size_t)(ctx->buffers + ctx->repeated) * (size_t)ctx->block * (size_t)elem + 7) / 8;
    char *memory = scratch_elems ? (char *)worker_scratch_get(tid, scratch_elems) : NULL;
    if (scratch_elems && memory == NULL) {
        return;
    }
    char *copies = slot_ptr(memory, (size_t)ctx->buffers, ctx->block, elem);
    resolved_step *resolved = (resolved_step *)worker_resolved_get(tid, ctx->step_count, sizeof(resolved_step));
    if (resolved == NULL) {
        return;
    }
    operand reads[2 * MOST_OPERANDS + 1];
    memcpy(reads, ctx->reads, (size_t)(ctx->arrays + 1 + ctx->numbers_given) * sizeof(operand));
    operand *target = &reads[ctx->arrays];
    operand *numbers = &reads[ctx->arrays + 1];
    npy_intp position[MOST_DIMENSIONS] = {0};
    seek_outer_pos(reads, ctx->arrays + 1 + ctx->numbers_given, ctx->outer, ctx->shape, lo, position);

    char *fixed[MOST_BUFFERS + MOST_OPERANDS];
    for (Py_ssize_t each = 0; each < ctx->step_count; each++) {
        const program_step *step = &ctx->steps[each];
        resolved_step *made = &resolved[each];
        made->kernel = step->kernel;
        made->vectors = step->kernel->vectors;
        made->scalars = step->kernel->scalars;
        for (int place = 0; place < made->vectors; place++) {
            int from = step->reads[place];
            if (from >= MOST_OPERANDS) {
                fixed[from - MOST_OPERANDS] = slot_ptr(memory, (size_t)(from - MOST_OPERANDS), ctx->block, elem);
                made->from[place] = &fixed[from - MOST_OPERANDS];
            } else if (ctx->period[from]) {
                fixed[MOST_BUFFERS + ctx->repeating[from]] = slot_ptr(copies, (size_t)ctx->repeating[from], ctx->block, elem);
                made->from[place] = &fixed[MOST_BUFFERS + ctx->repeating[from]];
            } else {
                made->from[place] = &reads[from].data;
            }
        }
        if (step->writes == RESULT) {
            made->into = &target->data;
        } else {
            fixed[step->writes - MOST_OPERANDS] = slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), ctx->block, elem);
            made->into = &fixed[step->writes - MOST_OPERANDS];
        }
        for (int place = 0; place < made->scalars; place++) {
            made->numbers[place] = step->numbers[place];
        }
    }
    double floats[MOST_OPERANDS];
    int moving = 0;
    for (int place = 0; place < ctx->numbers_given; place++) {
        floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
        moving = moving || numbers[place].is_array;
    }
    const char *copied[MOST_OPERANDS] = {NULL};
    uintptr_t integers[MOST_INTEGERS] = {0};
    double values[MOST_NUMBERS] = {0};
    for (npy_intp item = lo; item < hi; item++) {
        for (int place = 0; moving && place < ctx->numbers_given; place++) {
            if (numbers[place].is_array) {
                floats[place] = read_scalar_elem(numbers[place].data, is_f32);
            }
        }
        for (int place = 0; place < ctx->arrays; place++) {
            if (ctx->period[place] && reads[place].data != copied[place]) {
                char *copy = slot_ptr(copies, (size_t)ctx->repeating[place], ctx->block, elem);
                npy_intp held = ctx->period[place] < ctx->block ? ctx->period[place] : ctx->block;
                memcpy(copy, reads[place].data, (size_t)held * (size_t)elem);
                while (held < ctx->block) {
                    npy_intp more = held < ctx->block - held ? held : ctx->block - held;
                    memcpy(copy + held * elem, copy, (size_t)more * (size_t)elem);
                    held += more;
                }
                copied[place] = reads[place].data;
            }
        }
        for (Py_ssize_t each = 0; each < ctx->step_count; each++) {
            const resolved_step *step = &resolved[each];
            int vectors = step->vectors;
            for (int place = 0; place < vectors; place++) {
                integers[place] = (uintptr_t)*step->from[place];
            }
            integers[vectors] = (uintptr_t)*step->into;
            integers[vectors + 1] = (uintptr_t)ctx->run;
            for (int place = 0; place < step->scalars; place++) {
                values[place] = floats[step->numbers[place]];
            }
            call_kernel_step(step->kernel, integers, values);
        }
        if (item + 1 < hi) {
            for (int axis = ctx->outer - 1; axis >= 0; axis--) {
                if (++position[axis] < ctx->shape[axis]) {
                    for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                        if (reads[place].is_array) {
                            reads[place].data += reads[place].strides[axis];
                        }
                    }
                    break;
                }
                for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data -= reads[place].strides[axis] * (ctx->shape[axis] - 1);
                    }
                }
                position[axis] = 0;
            }
        }
    }
}
#endif

static int
program_runs(const program_step *steps, Py_ssize_t step_count, operand *reads, int arrays, int numbers_given, const npy_intp *period,
             const int *repeating, char *memory, char *copies, npy_intp block, npy_intp run, int outer, const npy_intp *shape, int is_f32)
{
    npy_intp elem = is_f32 ? 4 : 8;
    operand *target = &reads[arrays], *numbers = &reads[arrays + 1];
    static resolved_step *resolved_buf = NULL;
    static Py_ssize_t resolved_cap = 0;
    if (step_count > resolved_cap) {
        resolved_step *grown = PyMem_Realloc(resolved_buf, (size_t)step_count * sizeof(resolved_step));
        if (grown == NULL) {
            PyErr_NoMemory();
            return -1;
        }
        resolved_buf = grown;
        resolved_cap = step_count;
    }
    resolved_step *resolved = resolved_buf;
    char *fixed[MOST_BUFFERS + MOST_OPERANDS];
    for (Py_ssize_t each = 0; each < step_count; each++) {
        const program_step *step = &steps[each];
        resolved_step *made = &resolved[each];
        made->kernel = step->kernel;
        made->vectors = step->kernel->vectors;
        made->scalars = step->kernel->scalars;
        for (int place = 0; place < made->vectors; place++) {
            int from = step->reads[place];
            if (from >= MOST_OPERANDS) {
                fixed[from - MOST_OPERANDS] = slot_ptr(memory, (size_t)(from - MOST_OPERANDS), block, elem);
                made->from[place] = &fixed[from - MOST_OPERANDS];
            } else if (period[from]) {
                fixed[MOST_BUFFERS + repeating[from]] = slot_ptr(copies, (size_t)repeating[from], block, elem);
                made->from[place] = &fixed[MOST_BUFFERS + repeating[from]];
            } else {
                made->from[place] = &reads[from].data;
            }
        }
        if (step->writes == RESULT) {
            made->into = &target->data;
        } else {
            fixed[step->writes - MOST_OPERANDS] = slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), block, elem);
            made->into = &fixed[step->writes - MOST_OPERANDS];
        }
        for (int place = 0; place < made->scalars; place++) {
            made->numbers[place] = step->numbers[place];
        }
    }
    double floats[MOST_OPERANDS];
    int moving = 0;
    for (int place = 0; place < numbers_given; place++) {
        floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
        moving = moving || numbers[place].is_array;
    }
    const char *copied[MOST_OPERANDS] = {NULL};
    npy_intp position[MOST_DIMENSIONS] = {0};
    uintptr_t integers[MOST_INTEGERS] = {0};
    double values[MOST_NUMBERS] = {0};
    for (;;) {
        for (int place = 0; moving && place < numbers_given; place++) {
            if (numbers[place].is_array) {
                floats[place] = read_scalar_elem(numbers[place].data, is_f32);
            }
        }
        for (int place = 0; place < arrays; place++) {
            if (period[place] && reads[place].data != copied[place]) {
                char *copy = slot_ptr(copies, (size_t)repeating[place], block, elem);
                npy_intp held = period[place] < block ? period[place] : block;
                memcpy(copy, reads[place].data, (size_t)held * (size_t)elem);
                while (held < block) {
                    npy_intp more = held < block - held ? held : block - held;
                    memcpy(copy + held * elem, copy, (size_t)more * (size_t)elem);
                    held += more;
                }
                copied[place] = reads[place].data;
            }
        }
        for (Py_ssize_t each = 0; each < step_count; each++) {
            const resolved_step *step = &resolved[each];
            int vectors = step->vectors;
            for (int place = 0; place < vectors; place++) {
                integers[place] = (uintptr_t)*step->from[place];
            }
            integers[vectors] = (uintptr_t)*step->into;
            integers[vectors + 1] = (uintptr_t)run;
            for (int place = 0; place < step->scalars; place++) {
                values[place] = floats[step->numbers[place]];
            }
            call_kernel_step(step->kernel, integers, values);
        }
        int axis = outer - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                for (int place = 0; place <= arrays + numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data += reads[place].strides[axis];
                    }
                }
                break;
            }
            for (int place = 0; place <= arrays + numbers_given; place++) {
                if (reads[place].is_array) {
                    reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                }
            }
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    return 0;
}

/* program(steps, arrays, operands, out, block[, watched]) -> flags, or DECLINED, or (flags, order, index).
 *
 * An expression computed block by block. Every operation of it is a step, a
 * kernel call; a step reads the expression's operands or what earlier steps
 * gave, and writes a buffer of one block, but for the last, which writes
 * `out`. All the steps are made on one block before any is made on the
 * next, so what passes from step to step never leaves the cache: only the
 * operands are read from memory and only the result written to it, however
 * many operations lie between.
 *
 * When `out` aliases an input operand (`in_place == 1`) and `watched` is
 * non-zero, each block's final step writes into an L1 scratch buffer, checks
 * the watched hardware FP flags inline before committing that block to `out`,
 * and stops on the first faulting block. If nothing has been committed yet it
 * returns the plain integer flags; otherwise it returns `(flags, order, index)`
 * giving the first untouched multi-index in `order` so the caller can replay
 * only the untouched suffix through NumPy.
 *
 * Args:
 *   steps: A tuple of steps, each a tuple of whole numbers: the kernel's place in the table, where the result
 *       goes, then where each of the kernel's arrays is read, then which number each of its numbers is. A place
 *       below `arrays` is an operand; `arrays` and up is a buffer, numbered from `arrays`; -1, for a result
 *       only, is `out`. A step reads only operands and buffers that an earlier step wrote, and never the
 *       buffer it writes.
 *   arrays: How many of the operands are arrays.
 *   operands: A tuple, the arrays and then the numbers.
 *   out: A writable float64 array of the expression's shape. It is filled. It may be one of the operands
 *       exactly, as for `elementwise`, and is declined where it overlaps one otherwise.
 *   block: The elements of a block: a multiple of eight.
 *   watched: Optional FE_* bitmask of exceptions to guard per block when `out` aliases an input. Default 0.
 */
/* Persistent scratch buffer for a `compiled_program`, aligned to 64 bytes. */
typedef struct {
    int valid;
    npy_intp block;
    int dimensions;
    npy_intp out_shape[MOST_DIMENSIONS];
    npy_intp out_strides[MOST_DIMENSIONS];
    int op_is_array[2 * MOST_OPERANDS + 1];
    int op_ndim[2 * MOST_OPERANDS + 1];
    npy_intp op_shape[2 * MOST_OPERANDS + 1][MOST_DIMENSIONS];
    npy_intp op_strides[2 * MOST_OPERANDS + 1][MOST_DIMENSIONS];
    int order[MOST_DIMENSIONS];
    npy_intp walk_shape[MOST_DIMENSIONS];
    int sorted;
    int orig_dimensions;
    int orig_order[MOST_DIMENSIONS];
    int squeezed;
    int kept_count;
    int kept_axes[MOST_DIMENSIONS];
    operand template_reads[2 * MOST_OPERANDS + 1];
    int outer;
    npy_intp run;
    npy_intp period[MOST_OPERANDS];
    npy_intp longest;
    int valued;
    int stepped;
} program_layout_cache;

typedef struct {
    Py_ssize_t step_count;
    int arrays;
    int numbers_given;
    int buffers;
    int is_f32;
    int has_inexact;
    program_step steps[MOST_STEPS];
    void *scratch_raw;
    double *scratch;
    size_t scratch_cap;
    program_layout_cache cache;
} compiled_program;

static const char *COMPILED_PROGRAM_CAPSULE = "hotkernels_fused_program";

static void
compiled_program_destructor(PyObject *capsule)
{
    compiled_program *cp = (compiled_program *)PyCapsule_GetPointer(capsule, COMPILED_PROGRAM_CAPSULE);
    if (cp != NULL) {
        PyMem_Free(cp->scratch_raw);
        PyMem_Free(cp);
    }
}

static double *
cp_scratch_get(compiled_program *cp, size_t count)
{
    if (cp == NULL) {
        return scratch_get(count);
    }
    if (count > cp->scratch_cap) {
        size_t grown = count < 16384 ? 16384 : count;
        /* Allocate 64 extra bytes to align the base pointer to a 64-byte cache line. */
        void *raw = PyMem_Malloc(grown * sizeof(double) + 64);
        if (raw == NULL) {
            PyErr_NoMemory();
            return NULL;
        }
        PyMem_Free(cp->scratch_raw);
        cp->scratch_raw = raw;
        cp->scratch = (double *)(((uintptr_t)raw + 63) & ~(uintptr_t)63);
        cp->scratch_cap = grown;
    }
    return cp->scratch;
}

static int
parse_program_steps(PyObject *steps_obj, long arrays, int numbers_given, Py_ssize_t *out_step_count,
                    program_step *steps, int *out_buffers, int *out_is_f32, int *out_has_inexact)
{
    Py_ssize_t step_count = PyTuple_GET_SIZE(steps_obj);
    if (step_count < 1 || step_count > MOST_STEPS || arrays < 0 || arrays > MOST_OPERANDS
        || numbers_given < 0 || numbers_given > MOST_OPERANDS) {
        PyErr_SetString(PyExc_ValueError, "program: too many steps or operands");
        return -1;
    }
    int buffers = 0;
    int is_f32 = -1;
    int has_inexact = 0;
    for (Py_ssize_t place = 0; place < step_count; place++) {
        PyObject *written = PyTuple_GET_ITEM(steps_obj, place);
        program_step *step = &steps[place];
        long index = PyTuple_CheckExact(written) && PyTuple_GET_SIZE(written) >= 2
            ? PyLong_AsLong(PyTuple_GET_ITEM(written, 0)) : -1;
        if (index < 0 || index >= KERNEL_COUNT || KERNELS[index].reduces) {
            PyErr_SetString(PyExc_ValueError, "program: a step names no elementwise kernel");
            return -1;
        }
        step->kernel = &KERNELS[index];
        if (step->kernel->is_inexact) {
            has_inexact = 1;
        }
        if (is_f32 < 0) {
            is_f32 = step->kernel->is_f32;
        } else if (step->kernel->is_f32 != is_f32) {
            PyErr_SetString(PyExc_ValueError, "program: all steps must share one element type");
            return -1;
        }
        int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
        if (PyTuple_GET_SIZE(written) != 2 + vectors + scalars || vectors + 2 > MOST_INTEGERS || scalars > MOST_NUMBERS) {
            PyErr_SetString(PyExc_ValueError, "program: a step has another number of operands than its kernel");
            return -1;
        }
        long writes = PyLong_AsLong(PyTuple_GET_ITEM(written, 1));
        int last = place == step_count - 1;
        if ((last && writes != RESULT) || (!last && (writes < arrays || writes >= arrays + MOST_BUFFERS))) {
            PyErr_SetString(PyExc_ValueError, "program: only the last step writes the result, and every other a buffer");
            return -1;
        }
        step->writes = last ? RESULT : (int)(writes - arrays) + MOST_OPERANDS;
        if (!last && writes - arrays + 1 > buffers) {
            buffers = (int)(writes - arrays) + 1;
        }
        for (int each = 0; each < vectors; each++) {
            long reads = PyLong_AsLong(PyTuple_GET_ITEM(written, 2 + each));
            if (reads < 0 || reads >= arrays + buffers || reads == writes) {
                PyErr_SetString(PyExc_ValueError, "program: a step reads what is not there, or what it writes");
                return -1;
            }
            step->reads[each] = reads < arrays ? (int)reads : (int)(reads - arrays) + MOST_OPERANDS;
        }
        for (int each = 0; each < scalars; each++) {
            long number = PyLong_AsLong(PyTuple_GET_ITEM(written, 2 + vectors + each));
            if (number < 0 || number >= numbers_given) {
                PyErr_SetString(PyExc_ValueError, "program: a step names a number that is not there");
                return -1;
            }
            step->numbers[each] = (int)number;
        }
    }
    *out_step_count = step_count;
    *out_buffers = buffers;
    *out_is_f32 = is_f32 < 0 ? 0 : is_f32;
    if (out_has_inexact != NULL) {
        *out_has_inexact = has_inexact;
    }
    return 0;
}

static int
program_cache_matches(const compiled_program *cp, npy_intp block, int arrays, int numbers_given,
                      const raw_op_desc *op_descs, const raw_op_desc *out_desc)
{
    const program_layout_cache *c = &cp->cache;
    if (!c->valid || c->block != block || c->orig_dimensions != out_desc->ndim) {
        return 0;
    }
    int dimensions = out_desc->ndim;
    for (int d = 0; d < dimensions; d++) {
        if (c->out_shape[d] != out_desc->dims[d] || c->out_strides[d] != out_desc->strides[d]) {
            return 0;
        }
    }
    for (int place = 0; place < arrays; place++) {
        if (op_descs[place].is_array != c->op_is_array[place] || op_descs[place].ndim != c->op_ndim[place]) {
            return 0;
        }
        for (int d = 0; d < op_descs[place].ndim; d++) {
            if (op_descs[place].dims[d] != c->op_shape[place][d]
                || op_descs[place].strides[d] != c->op_strides[place][d]) {
                return 0;
            }
        }
    }
    for (int place = 0; place < numbers_given; place++) {
        int idx = arrays + 1 + place;
        if (op_descs[idx].is_array != c->op_is_array[idx]) {
            return 0;
        }
        if (op_descs[idx].is_array) {
            if (op_descs[idx].ndim != c->op_ndim[idx]) {
                return 0;
            }
            for (int d = 0; d < op_descs[idx].ndim; d++) {
                if (op_descs[idx].dims[d] != c->op_shape[idx][d]
                    || op_descs[idx].strides[d] != c->op_strides[idx][d]) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

/* Executes a parsed fused program on raw operand descriptors.
 * Returns 1 on success (with `fault->raised` set), 0 on DECLINED, or -1 on Python error. */
#if !defined(_WIN32)
typedef struct {
    const program_step *steps;
    Py_ssize_t step_count;
    const operand *reads;
    int arrays;
    int numbers_given;
    int buffers;
    const npy_intp *period;
    const int *repeating;
    int repeated;
    npy_intp block;
    npy_intp run;
    int outer;
    const npy_intp *shape;
    npy_intp outer_count;
    int in_place;
    int split_inner;
    int split_by_block;
    int is_f32;
    const double *shared_floats;
    const char *shared_copies;
} prog_par_ctx;

static void
prog_par_job(int tid, int n_threads, void *opaque)
{
    const prog_par_ctx *ctx = (const prog_par_ctx *)opaque;
    int is_f32 = ctx->is_f32;
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp kblock = is_f32 ? 16 : 8;
    if (ctx->split_inner) {
        size_t scratch_elems = ctx->buffers ? ((size_t)ctx->buffers * (size_t)ctx->block * (size_t)elem + 7) / 8 : 0;
        char *memory = scratch_elems ? (char *)worker_scratch_get(tid, scratch_elems) : NULL;
        if (scratch_elems && memory == NULL) {
            return;
        }
        const operand *target = &ctx->reads[ctx->arrays];
        npy_intp unit = ctx->split_by_block ? ctx->block : kblock;
        npy_intp num_units = (ctx->run + unit - 1) / unit;
        npy_intp u_lo, u_hi;
        split_range(num_units, tid, n_threads, &u_lo, &u_hi);
        npy_intp start_lo = u_lo * unit;
        npy_intp start_hi = u_hi * unit;
        if (start_hi > ctx->run) {
            start_hi = ctx->run;
        }
        for (npy_intp start = start_lo; start < start_hi; start += unit) {
            npy_intp length = start_hi - start < unit ? start_hi - start : unit;
            npy_intp whole = ctx->in_place ? length - length % kblock : length;
            npy_intp lengths[2] = {whole, length - whole};
            npy_intp done = start;
            for (int part = 0; part < 2; part++) {
                if (lengths[part] == 0) {
                    continue;
                }
                for (Py_ssize_t each = 0; each < ctx->step_count; each++) {
                    const program_step *step = &ctx->steps[each];
                    int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
                    uintptr_t integers[MOST_INTEGERS] = {0};
                    double values[MOST_NUMBERS] = {0};
                    for (int place = 0; place < vectors; place++) {
                        int from = step->reads[place];
                        if (from >= MOST_OPERANDS) {
                            integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), ctx->block, elem);
                        } else if (ctx->period[from]) {
                            integers[place] = (uintptr_t)(ctx->shared_copies + ((size_t)ctx->repeating[from] * (size_t)ctx->block + (size_t)(done - start)) * (size_t)elem);
                        } else {
                            integers[place] = (uintptr_t)(ctx->reads[from].data + done * elem);
                        }
                    }
                    integers[vectors] = step->writes == RESULT ? (uintptr_t)(target->data + done * elem)
                                                               : (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), ctx->block, elem);
                    integers[vectors + 1] = (uintptr_t)lengths[part];
                    for (int place = 0; place < scalars; place++) {
                        values[place] = ctx->shared_floats[step->numbers[place]];
                    }
                    call_kernel_step(step->kernel, integers, values);
                }
                done += lengths[part];
            }
        }
    } else {
        npy_intp lo, hi;
        split_range(ctx->outer_count, tid, n_threads, &lo, &hi);
        if (lo >= hi) {
            return;
        }
        size_t scratch_elems = ((size_t)(ctx->buffers + ctx->repeated) * (size_t)ctx->block * (size_t)elem + 7) / 8;
        char *memory = scratch_elems ? (char *)worker_scratch_get(tid, scratch_elems) : NULL;
        if (scratch_elems && memory == NULL) {
            return;
        }
        char *copies = slot_ptr(memory, (size_t)ctx->buffers, ctx->block, elem);
        operand reads[2 * MOST_OPERANDS + 1];
        memcpy(reads, ctx->reads, (size_t)(ctx->arrays + 1 + ctx->numbers_given) * sizeof(operand));
        operand *target = &reads[ctx->arrays];
        operand *numbers = &reads[ctx->arrays + 1];
        npy_intp position[MOST_DIMENSIONS] = {0};
        seek_outer_pos(reads, ctx->arrays + 1 + ctx->numbers_given, ctx->outer, ctx->shape, lo, position);
        double floats[MOST_OPERANDS];
        const char *copied[MOST_OPERANDS] = {NULL};
        for (npy_intp item = lo; item < hi; item++) {
            for (int place = 0; place < ctx->numbers_given; place++) {
                floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
            }
            for (int place = 0; place < ctx->arrays; place++) {
                if (ctx->period[place] && reads[place].data != copied[place]) {
                    char *copy = slot_ptr(copies, (size_t)ctx->repeating[place], ctx->block, elem);
                    npy_intp held = ctx->period[place] < ctx->block ? ctx->period[place] : ctx->block;
                    memcpy(copy, reads[place].data, (size_t)held * (size_t)elem);
                    while (held < ctx->block) {
                        npy_intp more = held < ctx->block - held ? held : ctx->block - held;
                        memcpy(copy + held * elem, copy, (size_t)more * (size_t)elem);
                        held += more;
                    }
                    copied[place] = reads[place].data;
                }
            }
            for (npy_intp start = 0; start < ctx->run; start += ctx->block) {
                npy_intp length = ctx->run - start < ctx->block ? ctx->run - start : ctx->block;
                npy_intp whole = ctx->in_place ? length - length % kblock : length;
                npy_intp lengths[2] = {whole, length - whole};
                npy_intp done = start;
                for (int part = 0; part < 2; part++) {
                    if (lengths[part] == 0) {
                        continue;
                    }
                    for (Py_ssize_t each = 0; each < ctx->step_count; each++) {
                        const program_step *step = &ctx->steps[each];
                        int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
                        uintptr_t integers[MOST_INTEGERS] = {0};
                        double values[MOST_NUMBERS] = {0};
                        for (int place = 0; place < vectors; place++) {
                            int from = step->reads[place];
                            if (from >= MOST_OPERANDS) {
                                integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), ctx->block, elem);
                            } else if (ctx->period[from]) {
                                integers[place] = (uintptr_t)(slot_ptr(copies, (size_t)ctx->repeating[from], ctx->block, elem) + (done - start) * elem);
                            } else {
                                integers[place] = (uintptr_t)(reads[from].data + done * elem);
                            }
                        }
                        integers[vectors] = step->writes == RESULT ? (uintptr_t)(target->data + done * elem)
                                                                   : (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), ctx->block, elem);
                        integers[vectors + 1] = (uintptr_t)lengths[part];
                        for (int place = 0; place < scalars; place++) {
                            values[place] = floats[step->numbers[place]];
                        }
                        call_kernel_step(step->kernel, integers, values);
                    }
                    done += lengths[part];
                }
            }
            if (item + 1 < hi) {
                for (int axis = ctx->outer - 1; axis >= 0; axis--) {
                    if (++position[axis] < ctx->shape[axis]) {
                        for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                            if (reads[place].is_array) {
                                reads[place].data += reads[place].strides[axis];
                            }
                        }
                        break;
                    }
                    for (int place = 0; place <= ctx->arrays + ctx->numbers_given; place++) {
                        if (reads[place].is_array) {
                            reads[place].data -= reads[place].strides[axis] * (ctx->shape[axis] - 1);
                        }
                    }
                    position[axis] = 0;
                }
            }
        }
    }
}
#endif

static int
exec_program_raw(compiled_program *cp, const program_step *steps, Py_ssize_t step_count, int arrays, int numbers_given,
                 int buffers, int is_f32, int has_inexact, const raw_op_desc *op_descs, const raw_op_desc *out_desc,
                 npy_intp block, long watched, fault_info *fault, int *out_dimensions, int *out_order)
{
    if (has_inexact && !fused_inexact_allowed()) {
        return 0;
    }
    npy_intp elem = is_f32 ? 4 : 8;
    npy_intp kblock = is_f32 ? 16 : 8;
    int orig_dimensions = out_desc->ndim;
    if (orig_dimensions < 1 || orig_dimensions > MOST_DIMENSIONS) {
        return 0;
    }
    int dimensions = orig_dimensions;
    int squeezed = 0, kept_count = orig_dimensions;
    int kept_axes[MOST_DIMENSIONS] = {0};
    npy_intp shape[MOST_DIMENSIONS];
    int order[MOST_DIMENSIONS], orig_order[MOST_DIMENSIONS], sorted;
    operand reads[2 * MOST_OPERANDS + 1];
    operand *target = &reads[arrays];
    operand *numbers = &reads[arrays + 1];
    int outer, valued, stepped;
    npy_intp run, period[MOST_OPERANDS], longest;

    if (cp != NULL && program_cache_matches(cp, block, arrays, numbers_given, op_descs, out_desc)) {
        const program_layout_cache *c = &cp->cache;
        orig_dimensions = c->orig_dimensions;
        dimensions = c->dimensions;
        squeezed = c->squeezed;
        kept_count = c->kept_count;
        memcpy(kept_axes, c->kept_axes, (size_t)kept_count * sizeof(int));
        memcpy(order, c->order, (size_t)dimensions * sizeof(int));
        memcpy(orig_order, c->orig_order, (size_t)orig_dimensions * sizeof(int));
        memcpy(shape, c->walk_shape, (size_t)dimensions * sizeof(npy_intp));
        sorted = c->sorted;
        outer = c->outer;
        run = c->run;
        memcpy(period, c->period, (size_t)arrays * sizeof(npy_intp));
        longest = c->longest;
        valued = c->valued;
        stepped = c->stepped;
        memcpy(reads, c->template_reads, (size_t)(arrays + 1 + numbers_given) * sizeof(operand));
        for (int place = 0; place < arrays; place++) {
            reads[place].data = op_descs[place].data;
        }
        target->data = out_desc->data;
        for (int place = 0; place < numbers_given; place++) {
            int idx = arrays + 1 + place;
            if (op_descs[idx].is_array) {
                numbers[place].data = op_descs[idx].data;
            } else {
                numbers[place].number = op_descs[idx].number;
            }
        }
    } else {
        if (!walk_order_raw(orig_dimensions, out_desc->dims, out_desc->strides, orig_order, shape, &sorted)) {
            return 0;
        }
        memcpy(order, orig_order, (size_t)orig_dimensions * sizeof(int));
        for (int place = 0; place < arrays; place++) {
            if (!op_descs[place].is_array ||
                !read_array_raw_elem(op_descs[place].data, op_descs[place].ndim, op_descs[place].dims,
                                     op_descs[place].strides, orig_dimensions, shape, orig_order, sorted, 1, elem, &reads[place])) {
                return 0;
            }
        }
        if (!read_array_raw_elem(out_desc->data, out_desc->ndim, out_desc->dims, out_desc->strides,
                                 orig_dimensions, shape, orig_order, sorted, 1, elem, target)) {
            return 0;
        }
        for (int place = 0; place < numbers_given; place++) {
            int idx = arrays + 1 + place;
            if (!op_descs[idx].is_array) {
                numbers[place].is_array = 0;
                numbers[place].stepped = 0;
                numbers[place].number = op_descs[idx].number;
            } else if (!read_array_raw_elem(op_descs[idx].data, op_descs[idx].ndim, op_descs[idx].dims,
                                            op_descs[idx].strides, orig_dimensions, shape, orig_order, sorted, 0, elem, &numbers[place])) {
                return 0;
            }
        }
        /* Squeeze size-1 axes so trailing `np.newaxis` (e.g. `(2048, 2048, 1)`) exposes the true inner stride. */
        kept_count = 0;
        for (int axis = 0; axis < orig_dimensions; axis++) {
            kept_axes[axis] = axis;
            if (shape[axis] > 1) {
                kept_axes[kept_count++] = axis;
            }
        }
        if (kept_count > 0 && kept_count < orig_dimensions) {
            int can_squeeze = 1;
            int new_last = kept_axes[kept_count - 1];
            for (int place = 0; place < numbers_given; place++) {
                if (numbers[place].is_array && numbers[place].strides[new_last] != 0) {
                    can_squeeze = 0;
                    break;
                }
            }
            if (can_squeeze) {
                squeezed = 1;
                npy_intp new_shape[MOST_DIMENSIONS];
                int new_order[MOST_DIMENSIONS];
                for (int i = 0; i < kept_count; i++) {
                    new_shape[i] = shape[kept_axes[i]];
                    new_order[i] = orig_order[kept_axes[i]];
                }
                memcpy(shape, new_shape, (size_t)kept_count * sizeof(npy_intp));
                memcpy(order, new_order, (size_t)kept_count * sizeof(int));
                for (int place = 0; place <= arrays + numbers_given; place++) {
                    if (!reads[place].is_array) {
                        continue;
                    }
                    npy_intp new_strides[MOST_DIMENSIONS];
                    for (int i = 0; i < kept_count; i++) {
                        new_strides[i] = reads[place].strides[kept_axes[i]];
                    }
                    memcpy(reads[place].strides, new_strides, (size_t)kept_count * sizeof(npy_intp));
                }
                dimensions = kept_count;
                for (int place = 0; place <= arrays; place++) {
                    npy_intp inner = reads[place].strides[dimensions - 1];
                    reads[place].stepped = inner != elem && inner != 0 && shape[dimensions - 1] != 1;
                }
            }
        }
        if (!squeezed) {
            kept_count = orig_dimensions;
            for (int axis = 0; axis < orig_dimensions; axis++) {
                kept_axes[axis] = axis;
            }
        }
        outer = dimensions - 1;
        run = shape[outer];
        memset(period, 0, (size_t)arrays * sizeof(npy_intp));
        longest = 0;
        valued = 0;
        for (int place = 0; place < arrays; place++) {
            if (reads[place].strides[outer] == 0 && shape[outer] != 1) {
                period[place] = 1;
                longest = 1;
                valued = 1;
            }
        }
        while (outer > 0) {
            int axis = outer - 1, joined = 1;
            npy_intp repeats[MOST_OPERANDS] = {0};
            if (shape[axis] != 1) {
                joined = joins_elem(target, 1, axis, run, elem);
                for (int place = 0; place < arrays && joined; place++) {
                    if (period[place]) {
                        joined = reads[place].strides[axis] == 0;
                    } else if (!joins_elem(&reads[place], 1, axis, run, elem)) {
                        if (reads[place].strides[axis] == 0 && run <= LONGEST_PERIOD) {
                            repeats[place] = run;
                        } else {
                            joined = 0;
                        }
                    }
                }
                for (int place = 0; place < numbers_given && joined; place++) {
                    joined = joins_elem(&numbers[place], 0, axis, run, elem);
                }
            }
            if (!joined) {
                break;
            }
            for (int place = 0; place < arrays; place++) {
                if (repeats[place]) {
                    period[place] = repeats[place];
                    longest = repeats[place] > longest ? repeats[place] : longest;
                }
            }
            run *= shape[axis];
            outer = axis;
        }
        stepped = target->stepped;
        for (int place = 0; place < arrays; place++) {
            stepped = stepped || reads[place].stepped;
        }
        if (cp != NULL) {
            program_layout_cache *c = &cp->cache;
            c->valid = 1;
            c->block = block;
            c->orig_dimensions = orig_dimensions;
            c->dimensions = dimensions;
            c->squeezed = squeezed;
            c->kept_count = kept_count;
            memcpy(c->kept_axes, kept_axes, (size_t)kept_count * sizeof(int));
            for (int d = 0; d < orig_dimensions; d++) {
                c->out_shape[d] = out_desc->dims[d];
                c->out_strides[d] = out_desc->strides[d];
            }
            for (int place = 0; place < arrays; place++) {
                c->op_is_array[place] = 1;
                c->op_ndim[place] = op_descs[place].ndim;
                for (int d = 0; d < op_descs[place].ndim; d++) {
                    c->op_shape[place][d] = op_descs[place].dims[d];
                    c->op_strides[place][d] = op_descs[place].strides[d];
                }
            }
            c->op_is_array[arrays] = 1;
            for (int place = 0; place < numbers_given; place++) {
                int idx = arrays + 1 + place;
                c->op_is_array[idx] = op_descs[idx].is_array;
                if (op_descs[idx].is_array) {
                    c->op_ndim[idx] = op_descs[idx].ndim;
                    for (int d = 0; d < op_descs[idx].ndim; d++) {
                        c->op_shape[idx][d] = op_descs[idx].dims[d];
                        c->op_strides[idx][d] = op_descs[idx].strides[d];
                    }
                }
            }
            memcpy(c->order, order, (size_t)dimensions * sizeof(int));
            memcpy(c->orig_order, orig_order, (size_t)orig_dimensions * sizeof(int));
            memcpy(c->walk_shape, shape, (size_t)dimensions * sizeof(npy_intp));
            c->sorted = sorted;
            memcpy(c->template_reads, reads, (size_t)(arrays + 1 + numbers_given) * sizeof(operand));
            c->outer = outer;
            c->run = run;
            memcpy(c->period, period, (size_t)arrays * sizeof(npy_intp));
            c->longest = longest;
            c->valued = valued;
            c->stepped = stepped;
        }
    }
    *out_dimensions = orig_dimensions;
    memcpy(out_order, orig_order, (size_t)orig_dimensions * sizeof(int));

    int in_place = 0;
    {
        const char *out_low, *out_high;
        extent_elem(target, dimensions, shape, elem, &out_low, &out_high);
        for (int place = 0; place < arrays + 1 + numbers_given; place++) {
            const operand *read = &reads[place];
            if (place == arrays || !read->is_array) {
                continue;
            }
            const char *low, *high;
            extent_elem(read, dimensions, shape, elem, &low, &high);
            if (low >= out_high || out_low >= high || disjoint_columns_elem(target, read, dimensions, shape, elem)) {
                continue;
            }
            if (place > arrays || read->data != target->data
                || memcmp(read->strides, target->strides, (size_t)dimensions * sizeof(npy_intp)) != 0) {
                return 0;
            }
            in_place = 1;
        }
    }

    int by_rows = !is_f32 && run < SHORTEST_ROW && outer > 0 && step_count == 1 && !target->stepped && row_kernel_of(steps[0].kernel) != NULL;
    if (by_rows) {
        int values = 0;
        for (int place = 0; place < steps[0].kernel->vectors; place++) {
            npy_intp inner = reads[steps[0].reads[place]].strides[dimensions - 1];
            values += inner == 0;
            by_rows = by_rows && (inner == ELEMENT || inner == 0);
        }
        by_rows = by_rows && values < steps[0].kernel->vectors;
    }
    unsigned int guarded_hw = (in_place && watched) ? hw_flags_mask((int)watched) : 0;
    memset(fault, 0, sizeof(*fault));
    if (by_rows) {
        hw_flags_clear();
        if (program_rows(row_kernel_of(steps[0].kernel), &steps[0], reads, arrays, numbers_given, dimensions, shape,
                         block, guarded_hw, fault) < 0) {
            return -1;
        }
        if (!fault->raised) {
            fault->raised = hw_flags_to_fe(hw_flags_read());
        }
        goto unpack_fault;
    }
    int by_stored = !is_f32 && step_count == 1 && target->stepped && !in_place && dimensions > 1 && outer == dimensions - 1
                    && run < SHORTEST_RUN && strcmp(steps[0].kernel->name, STORED_KERNEL) == 0;
    for (int place = 0; by_stored && place < steps[0].kernel->vectors; place++) {
        by_stored = reads[steps[0].reads[place]].strides[dimensions - 1] == ELEMENT;
    }
    if (by_stored) {
        hw_flags_clear();
        int stored_hw = program_stored(&steps[0], reads, arrays, numbers_given, dimensions, shape);
        fault->raised = hw_flags_to_fe((unsigned int)stored_hw | hw_flags_read());
        return 1;
    }
    if (!stepped && run < SHORTEST_RUN) {
        hw_flags_clear();
        int spanned = program_spanned(steps, step_count, reads, arrays, numbers, numbers_given, dimensions, shape, block,
                                      buffers, is_f32, guarded_hw, fault);
        if (spanned < 0) {
            return -1;
        }
        if (spanned) {
            if (!fault->raised) {
                fault->raised = hw_flags_to_fe(hw_flags_read());
            }
            goto unpack_fault;
        }
    }
    int slight = step_count == 1 && outer > 0 && steps[0].kernel->vectors + steps[0].kernel->scalars < FEWEST_READ;
    if (stepped || (run < SHORTEST_ROW && (step_count > 1 || slight)) || (run < SHORTEST_CALL && outer > 0)) {
        if (!stepped && !(valued && step_count > 1)) {
            return 0;
        }
        for (int place = 0; place < numbers_given; place++) {
            if (!numbers[place].is_array) {
                continue;
            }
            for (int axis = 0; axis < dimensions; axis++) {
                if (numbers[place].strides[axis] != 0) {
                    return 0;
                }
            }
        }
        double constants[MOST_OPERANDS];
        for (int place = 0; place < numbers_given; place++) {
            constants[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
        }
        hw_flags_clear();
        int made = program_flat(steps, step_count, reads, arrays, constants, dimensions, shape, block, buffers, in_place,
                                is_f32, guarded_hw, fault);
        if (made < 0) {
            return -1;
        }
        if (!made) {
            return 0;
        }
        if (!fault->raised) {
            fault->raised = hw_flags_to_fe(hw_flags_read());
        }
        goto unpack_fault;
    }
    if (block > run || (step_count == 1 && !longest && !guarded_hw)) {
        block = run + (kblock - run % kblock) % kblock;
    }
    if (longest) {
        block = block > longest ? block - block % longest : longest;
    }
    int repeating[MOST_OPERANDS];
    int repeated = 0;
    for (int place = 0; place < arrays; place++) {
        repeating[place] = period[place] ? repeated++ : -1;
    }
    int need_result = guarded_hw != 0;
    size_t scratch_elems = (buffers + need_result + repeated)
        ? ((size_t)(buffers + need_result + repeated) * (size_t)block * (size_t)elem + 7) / 8 : 0;
    char *memory = scratch_elems ? (char *)cp_scratch_get(cp, scratch_elems) : NULL;
    if (scratch_elems && memory == NULL) {
        return -1;
    }
    char *result = slot_ptr(memory, (size_t)buffers, block, elem);
    char *copies = slot_ptr(memory, (size_t)(buffers + need_result), block, elem);
    double floats[MOST_OPERANDS];
    const char *copied[MOST_OPERANDS] = {NULL};
    npy_intp position[MOST_DIMENSIONS] = {0};
    hw_flags_clear();
    if (!in_place && block >= run && outer > 0) {
#if !defined(_WIN32)
        npy_intp o_count = outer_total(outer, shape);
        npy_intp total = o_count * run;
        int n_threads = choose_threads(total, o_count);
        if (n_threads > 1) {
            runs_par_ctx ctx = {
                steps, step_count, reads, arrays, numbers_given, period, repeating, repeated, buffers,
                block, run, outer, shape, o_count, is_f32
            };
            unsigned int hw = 0;
            if (pool_dispatch(n_threads, runs_par_job, &ctx, &hw) < 0) {
                PyErr_NoMemory();
                return -1;
            }
            fault->raised = hw_flags_to_fe(hw);
            return 1;
        }
#endif
        int walked = program_runs(steps, step_count, reads, arrays, numbers_given, period, repeating, memory, copies,
                                  block, run, outer, shape, is_f32);
        if (walked < 0) {
            return -1;
        }
        fault->raised = hw_flags_to_fe(hw_flags_read());
        return 1;
    }
#if !defined(_WIN32)
    if (!guarded_hw) {
        npy_intp o_count = outer > 0 ? outer_total(outer, shape) : 1;
        npy_intp total = o_count * run;
        if (o_count >= 2) {
            int n_threads = choose_threads(total, o_count);
            if (n_threads > 1) {
                prog_par_ctx ctx = {
                    steps, step_count, reads, arrays, numbers_given, buffers, period, repeating, repeated,
                    block, run, outer, shape, o_count, in_place, 0, 0, is_f32, NULL, NULL
                };
                unsigned int hw = 0;
                if (pool_dispatch(n_threads, prog_par_job, &ctx, &hw) < 0) {
                    PyErr_NoMemory();
                    return -1;
                }
                fault->raised = hw_flags_to_fe(hw);
                return 1;
            }
        } else {
            int split_by_block = (step_count > 1 || longest > 0);
            npy_intp unit = split_by_block ? block : kblock;
            npy_intp num_units = (run + unit - 1) / unit;
            int n_threads = choose_threads(total, num_units);
            if (n_threads > 1) {
                for (int place = 0; place < numbers_given; place++) {
                    floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
                }
                for (int place = 0; place < arrays; place++) {
                    if (period[place]) {
                        char *copy = slot_ptr(copies, (size_t)repeating[place], block, elem);
                        npy_intp held = period[place] < block ? period[place] : block;
                        memcpy(copy, reads[place].data, (size_t)held * (size_t)elem);
                        while (held < block) {
                            npy_intp more = held < block - held ? held : block - held;
                            memcpy(copy + held * elem, copy, (size_t)more * (size_t)elem);
                            held += more;
                        }
                    }
                }
                prog_par_ctx ctx = {
                    steps, step_count, reads, arrays, numbers_given, buffers, period, repeating, repeated,
                    block, run, outer, shape, 1, in_place, 1, split_by_block, is_f32, floats, copies
                };
                unsigned int hw = 0;
                if (pool_dispatch(n_threads, prog_par_job, &ctx, &hw) < 0) {
                    PyErr_NoMemory();
                    return -1;
                }
                fault->raised = hw_flags_to_fe(hw);
                return 1;
            }
        }
    }
#endif
    int committed_any = 0;
    for (;;) {
        for (int place = 0; place < numbers_given; place++) {
            floats[place] = numbers[place].is_array ? read_scalar_elem(numbers[place].data, is_f32) : numbers[place].number;
        }
        for (int place = 0; place < arrays; place++) {
            if (period[place] && reads[place].data != copied[place]) {
                char *copy = slot_ptr(copies, (size_t)repeating[place], block, elem);
                npy_intp held = period[place] < block ? period[place] : block;
                memcpy(copy, reads[place].data, (size_t)held * (size_t)elem);
                while (held < block) {
                    npy_intp more = held < block - held ? held : block - held;
                    memcpy(copy + held * elem, copy, (size_t)more * (size_t)elem);
                    held += more;
                }
                copied[place] = reads[place].data;
            }
        }
        if (guarded_hw) {
            for (npy_intp start = 0; start < run; start += block) {
                npy_intp length = run - start < block ? run - start : block;
                for (Py_ssize_t each = 0; each < step_count; each++) {
                    const program_step *step = &steps[each];
                    int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
                    uintptr_t integers[MOST_INTEGERS] = {0};
                    double values[MOST_NUMBERS] = {0};
                    for (int place = 0; place < vectors; place++) {
                        int from = step->reads[place];
                        if (from >= MOST_OPERANDS) {
                            integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), block, elem);
                        } else if (period[from]) {
                            integers[place] = (uintptr_t)slot_ptr(copies, (size_t)repeating[from], block, elem);
                        } else {
                            integers[place] = (uintptr_t)(reads[from].data + start * elem);
                        }
                    }
                    integers[vectors] = step->writes == RESULT
                        ? (uintptr_t)result
                        : (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), block, elem);
                    integers[vectors + 1] = (uintptr_t)length;
                    for (int place = 0; place < scalars; place++) {
                        values[place] = floats[step->numbers[place]];
                    }
                    call_kernel_step(step->kernel, integers, values);
                }
                unsigned int hw = hw_flags_read();
                if (hw & guarded_hw) {
                    fault->raised = hw_flags_to_fe(hw);
                    if (committed_any) {
                        fault->committed = 1;
                        for (int a = 0; a < outer; a++) {
                            fault->index[a] = position[a];
                        }
                        linear_to_index(start, outer, dimensions, shape, fault->index);
                    }
                    goto unpack_fault;
                }
                memcpy(target->data + start * elem, result, (size_t)length * (size_t)elem);
                committed_any = 1;
            }
        } else {
            for (npy_intp start = 0; start < run; start += block) {
                npy_intp length = run - start < block ? run - start : block;
                npy_intp whole = in_place ? length - length % kblock : length;
                npy_intp lengths[2] = {whole, length - whole};
                npy_intp done = start;
                for (int part = 0; part < 2; part++) {
                    if (lengths[part] == 0) {
                        continue;
                    }
                    for (Py_ssize_t each = 0; each < step_count; each++) {
                        const program_step *step = &steps[each];
                        int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
                        uintptr_t integers[MOST_INTEGERS] = {0};
                        double values[MOST_NUMBERS] = {0};
                        for (int place = 0; place < vectors; place++) {
                            int from = step->reads[place];
                            if (from >= MOST_OPERANDS) {
                                integers[place] = (uintptr_t)slot_ptr(memory, (size_t)(from - MOST_OPERANDS), block, elem);
                            } else if (period[from]) {
                                integers[place] = (uintptr_t)(slot_ptr(copies, (size_t)repeating[from], block, elem) + (done - start) * elem);
                            } else {
                                integers[place] = (uintptr_t)(reads[from].data + done * elem);
                            }
                        }
                        integers[vectors] = step->writes == RESULT ? (uintptr_t)(target->data + done * elem)
                                                                   : (uintptr_t)slot_ptr(memory, (size_t)(step->writes - MOST_OPERANDS), block, elem);
                        integers[vectors + 1] = (uintptr_t)lengths[part];
                        for (int place = 0; place < scalars; place++) {
                            values[place] = floats[step->numbers[place]];
                        }
                        call_kernel_step(step->kernel, integers, values);
                    }
                    done += lengths[part];
                }
            }
        }
        int axis = outer - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                for (int place = 0; place <= arrays + numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data += reads[place].strides[axis];
                    }
                }
                break;
            }
            for (int place = 0; place <= arrays + numbers_given; place++) {
                if (reads[place].is_array) {
                    reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                }
            }
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    fault->raised = hw_flags_to_fe(hw_flags_read());
    return 1;
unpack_fault:
    if (fault->committed && squeezed) {
        npy_intp unpacked[MOST_DIMENSIONS] = {0};
        for (int i = 0; i < dimensions; i++) {
            unpacked[kept_axes[i]] = fault->index[i];
        }
        memcpy(fault->index, unpacked, (size_t)orig_dimensions * sizeof(npy_intp));
    }
    return 1;
}

/* Extracts raw operand descriptors from Python operands and out array; returns 1, or 0 for DECLINED. */
static int
extract_py_op_descs(PyObject *operands_tup, int arrays, int numbers_given, PyArrayObject *out,
                    int is_f32, raw_op_desc *op_descs, raw_op_desc *out_desc)
{
    int expected_type = is_f32 ? NPY_FLOAT : NPY_DOUBLE;
    int dimensions = PyArray_NDIM(out);
    if (dimensions < 1 || dimensions > MOST_DIMENSIONS || PyArray_TYPE(out) != expected_type || !PyArray_ISBEHAVED(out)) {
        return 0;
    }
    out_desc->is_array = 1;
    out_desc->data = PyArray_BYTES(out);
    out_desc->ndim = dimensions;
    out_desc->dims = PyArray_DIMS(out);
    out_desc->strides = PyArray_STRIDES(out);
    out_desc->number = 0.0;
    for (int place = 0; place < arrays; place++) {
        PyObject *obj = PyTuple_GET_ITEM(operands_tup, place);
        if (!PyArray_CheckExact(obj)) {
            return 0;
        }
        PyArrayObject *arr = (PyArrayObject *)obj;
        if (PyArray_TYPE(arr) != expected_type || !PyArray_ISBEHAVED_RO(arr)) {
            return 0;
        }
        op_descs[place].is_array = 1;
        op_descs[place].data = PyArray_BYTES(arr);
        op_descs[place].ndim = PyArray_NDIM(arr);
        op_descs[place].dims = PyArray_DIMS(arr);
        op_descs[place].strides = PyArray_STRIDES(arr);
        op_descs[place].number = 0.0;
    }
    for (int place = 0; place < numbers_given; place++) {
        PyObject *obj = PyTuple_GET_ITEM(operands_tup, arrays + place);
        int idx = arrays + 1 + place;
        if (PyFloat_CheckExact(obj)) {
            op_descs[idx].is_array = 0;
            op_descs[idx].data = NULL;
            op_descs[idx].ndim = 0;
            op_descs[idx].dims = NULL;
            op_descs[idx].strides = NULL;
            op_descs[idx].number = PyFloat_AS_DOUBLE(obj);
        } else if (PyArray_CheckExact(obj)) {
            PyArrayObject *arr = (PyArrayObject *)obj;
            if (PyArray_TYPE(arr) != expected_type || !PyArray_ISBEHAVED_RO(arr)) {
                return 0;
            }
            op_descs[idx].is_array = 1;
            op_descs[idx].data = PyArray_BYTES(arr);
            op_descs[idx].ndim = PyArray_NDIM(arr);
            op_descs[idx].dims = PyArray_DIMS(arr);
            op_descs[idx].strides = PyArray_STRIDES(arr);
            op_descs[idx].number = 0.0;
        } else {
            return 0;
        }
    }
    return 1;
}

static PyObject *
fused_program(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    if ((count != 5 && count != 6) || !PyTuple_CheckExact(args[0]) || !PyLong_CheckExact(args[1]) || !PyTuple_CheckExact(args[2])
        || !PyArray_CheckExact(args[3]) || !PyLong_CheckExact(args[4]) || (count == 6 && !PyLong_CheckExact(args[5]))) {
        PyErr_SetString(PyExc_TypeError, "program(steps, arrays, operands, out, block[, watched])");
        return NULL;
    }
    long watched = count == 6 ? PyLong_AsLong(args[5]) : 0;
    if (watched == -1 && PyErr_Occurred()) {
        return NULL;
    }
    long arrays = PyLong_AsLong(args[1]);
    Py_ssize_t given = PyTuple_GET_SIZE(args[2]);
    npy_intp block = PyLong_AsSsize_t(args[4]);
    if (arrays < 0 || arrays > MOST_OPERANDS || given - arrays < 0 || given - arrays > MOST_OPERANDS
        || block < BLOCK || block % BLOCK) {
        PyErr_SetString(PyExc_ValueError, "program: too many steps or operands, or a block that is no multiple of eight");
        return NULL;
    }
    int numbers_given = (int)(given - arrays);
    program_step steps[MOST_STEPS];
    Py_ssize_t step_count = 0;
    int buffers = 0, is_f32 = 0, has_inexact = 0;
    if (parse_program_steps(args[0], arrays, numbers_given, &step_count, steps, &buffers, &is_f32, &has_inexact) < 0) {
        return NULL;
    }
    if (has_inexact && !fused_inexact_allowed()) {
        return PyLong_FromLong(DECLINED);
    }
    raw_op_desc op_descs[2 * MOST_OPERANDS + 1];
    raw_op_desc out_desc;
    if (!extract_py_op_descs(args[2], (int)arrays, numbers_given, (PyArrayObject *)args[3], is_f32, op_descs, &out_desc)) {
        return PyLong_FromLong(DECLINED);
    }
    fault_info fault;
    int dimensions = 0, order[MOST_DIMENSIONS] = {0};
    int rc = exec_program_raw(NULL, steps, step_count, (int)arrays, numbers_given, buffers, is_f32, has_inexact,
                              op_descs, &out_desc, block, watched, &fault, &dimensions, order);
    if (rc < 0) {
        return NULL;
    }
    if (rc == 0) {
        return PyLong_FromLong(DECLINED);
    }
    return program_result(&fault, dimensions, order);
}

/* compile_program(steps, arrays, numbers_given) -> capsule holding pre-parsed steps & layout/scratch cache. */
static PyObject *
fused_compile_program(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if (count != 3 || !PyTuple_CheckExact(args[0]) || !PyLong_CheckExact(args[1]) || !PyLong_CheckExact(args[2])) {
        PyErr_SetString(PyExc_TypeError, "compile_program(steps, arrays, numbers_given)");
        return NULL;
    }
    long arrays = PyLong_AsLong(args[1]);
    long numbers_given = PyLong_AsLong(args[2]);
    if ((arrays == -1 || numbers_given == -1) && PyErr_Occurred()) {
        return NULL;
    }
    if (arrays < 0 || arrays > MOST_OPERANDS || numbers_given < 0 || numbers_given > MOST_OPERANDS) {
        PyErr_SetString(PyExc_ValueError, "compile_program: operand count out of range");
        return NULL;
    }
    compiled_program *cp = (compiled_program *)PyMem_Calloc(1, sizeof(compiled_program));
    if (cp == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    cp->arrays = (int)arrays;
    cp->numbers_given = (int)numbers_given;
    if (parse_program_steps(args[0], arrays, (int)numbers_given, &cp->step_count, cp->steps, &cp->buffers,
                            &cp->is_f32, &cp->has_inexact) < 0) {
        PyMem_Free(cp);
        return NULL;
    }
    PyObject *cap = PyCapsule_New(cp, COMPILED_PROGRAM_CAPSULE, compiled_program_destructor);
    if (cap == NULL) {
        PyMem_Free(cp);
        return NULL;
    }
    return cap;
}

/* run_compiled(capsule, operands, out, block[, watched]) -> flags, DECLINED, or (flags, order, index). */
static PyObject *
fused_run_compiled(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if ((count != 4 && count != 5) || !PyCapsule_CheckExact(args[0]) || !PyTuple_CheckExact(args[1])
        || !PyArray_CheckExact(args[2]) || !PyLong_CheckExact(args[3]) || (count == 5 && !PyLong_CheckExact(args[4]))) {
        PyErr_SetString(PyExc_TypeError, "run_compiled(capsule, operands, out, block[, watched])");
        return NULL;
    }
    compiled_program *cp = (compiled_program *)PyCapsule_GetPointer(args[0], COMPILED_PROGRAM_CAPSULE);
    if (cp == NULL) {
        return NULL;
    }
    long watched = count == 5 ? PyLong_AsLong(args[4]) : 0;
    if (watched == -1 && PyErr_Occurred()) {
        return NULL;
    }
    npy_intp block = PyLong_AsSsize_t(args[3]);
    if (block < BLOCK || block % BLOCK) {
        PyErr_SetString(PyExc_ValueError, "run_compiled: block must be a multiple of eight");
        return NULL;
    }
    if (PyTuple_GET_SIZE(args[1]) != (Py_ssize_t)(cp->arrays + cp->numbers_given)) {
        PyErr_SetString(PyExc_ValueError, "run_compiled: operand count mismatch");
        return NULL;
    }
    if (cp->has_inexact && !fused_inexact_allowed()) {
        return PyLong_FromLong(DECLINED);
    }
    raw_op_desc op_descs[2 * MOST_OPERANDS + 1];
    raw_op_desc out_desc;
    if (!extract_py_op_descs(args[1], cp->arrays, cp->numbers_given, (PyArrayObject *)args[2], cp->is_f32, op_descs, &out_desc)) {
        return PyLong_FromLong(DECLINED);
    }
    fault_info fault;
    int dimensions = 0, order[MOST_DIMENSIONS] = {0};
    int rc = exec_program_raw(cp, cp->steps, cp->step_count, cp->arrays, cp->numbers_given, cp->buffers, cp->is_f32,
                              cp->has_inexact, op_descs, &out_desc, block, watched, &fault, &dimensions, order);
    if (rc < 0) {
        return NULL;
    }
    if (rc == 0) {
        return PyLong_FromLong(DECLINED);
    }
    return program_result(&fault, dimensions, order);
}

/* kernels() -> a tuple of (name, arrays, numbers, reduces, is_f32, is_inexact), one per row of the table, in its order. */
static PyObject *
fused_kernels(PyObject *module, PyObject *unused)
{
    PyObject *rows = PyTuple_New(KERNEL_COUNT);
    if (rows == NULL) {
        return NULL;
    }
    for (int index = 0; index < KERNEL_COUNT; index++) {
        PyObject *row = Py_BuildValue("(siiiii)", KERNELS[index].name, KERNELS[index].vectors, KERNELS[index].scalars,
                                      KERNELS[index].reduces, KERNELS[index].is_f32, KERNELS[index].is_inexact);
        if (row == NULL) {
            Py_DECREF(rows);
            return NULL;
        }
        PyTuple_SET_ITEM(rows, index, row);
    }
    return rows;
}

/* assign(part, values) -> True, or False when it was not done.
 *
 * `part[...] = values` for two float64 arrays of one shape and two dimensions or more, of which `values` lies in
 * one run and `part` need not: the rows of a result that was computed into memory of its own, copied to where they
 * belong. NumPy's assignment is a call of its copying loop for each row, 419 µs for 100,000 rows of two elements.
 * Nothing is done, and False returned, for arrays that are anything else or that may share memory. */
static PyObject *
fused_assign(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    if (count != 2 || !PyArray_CheckExact(args[0]) || !PyArray_CheckExact(args[1])) {
        PyErr_SetString(PyExc_TypeError, "assign(part, values) takes two arrays");
        return NULL;
    }
    PyArrayObject *part = (PyArrayObject *)args[0], *values = (PyArrayObject *)args[1];
    int dimensions = PyArray_NDIM(part);
    if (dimensions < 2 || dimensions > MOST_DIMENSIONS || PyArray_NDIM(values) != dimensions || PyArray_TYPE(part) != NPY_DOUBLE
        || PyArray_TYPE(values) != NPY_DOUBLE || !PyArray_ISBEHAVED(part) || !PyArray_ISBEHAVED_RO(values)
        || !PyArray_IS_C_CONTIGUOUS(values) || !PyArray_SAMESHAPE(part, values) || PyArray_SIZE(part) == 0) {
        Py_RETURN_FALSE;
    }
    npy_intp shape[MOST_DIMENSIONS], position[MOST_DIMENSIONS] = {0};
    const npy_intp *strides = PyArray_STRIDES(part);
    const char *low = PyArray_BYTES(part), *high = PyArray_BYTES(part) + ELEMENT;
    for (int axis = 0; axis < dimensions; axis++) {
        shape[axis] = PyArray_DIM(part, axis);
        if (strides[axis] < 0) {
            Py_RETURN_FALSE;
        }
        high += strides[axis] * (shape[axis] - 1);
    }
    const char *from_low = PyArray_BYTES(values), *from_high = from_low + PyArray_NBYTES(values);
    if (strides[dimensions - 1] != ELEMENT || (low < from_high && from_low < high)) {
        Py_RETURN_FALSE; /* Rows that step, or arrays that may share memory: NumPy's assignment knows what to do. */
    }
    int last = dimensions - 1, along = dimensions - 2;
    npy_intp width = shape[last], rows = shape[along], pitch = strides[along];
    const double *source = (const double *)PyArray_BYTES(values);
    char *at = PyArray_BYTES(part);
    for (;;) {
        if (width >= SHORTEST_ROW) {
            size_t row_bytes = (size_t)width * sizeof(double);
            for (npy_intp row = 0; row < rows; row++) {
                memcpy(at + row * pitch, source, row_bytes);
                source += width;
            }
        } else {
            for (npy_intp row = 0; row < rows; row++) {
                double *to = (double *)(at + row * pitch);
                for (npy_intp each = 0; each < width; each++) {
                    to[each] = source[each];
                }
                source += width;
            }
        }
        int axis = along - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                at += strides[axis];
                break;
            }
            at -= strides[axis] * (shape[axis] - 1);
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    Py_RETURN_TRUE;
}

/* The longest row `row_sums` adds. NumPy adds a row of fewer than eight elements from left to right, starting from
 * 0.0; from eight it adds pairwise, in another order. */
#define LONGEST_SUMMED_ROW 7

/* Each product is rounded before it is added, as NumPy's two passes round it: no fused multiply-add. */
#pragma STDC FP_CONTRACT OFF

/* The sums of `rows` rows of `width` elements into `to`, one after the other: the row at `pa` (and the row at `pb`,
 * element by element times it, when `pb` is not NULL) moves by `sa` (`sb`) bytes from one row to the next and by
 * `ea` (`eb`) from one element to the next. Each sum starts from 0.0 and adds from left to right, so a row of
 * `-0.0` gives 0.0, as NumPy's does. Inlined with a constant `width`, so that each length has a loop of its own. */
static inline __attribute__((always_inline)) void
sum_rows(double *to, const char *pa, const char *pb, npy_intp rows, int width, npy_intp sa, npy_intp sb, npy_intp ea,
         npy_intp eb, int divide, double by)
{
    if (pb == NULL) {
        for (npy_intp row = 0; row < rows; row++) {
            double total = 0.0;
            for (int each = 0; each < width; each++) {
                total += *(const double *)(pa + each * ea);
            }
            if (divide) {
                to[row] = total / by;
            } else {
                to[row] = total;
            }
            pa += sa;
        }
        return;
    }
    for (npy_intp row = 0; row < rows; row++) {
        double total = 0.0;
        for (int each = 0; each < width; each++) {
            double product = *(const double *)(pa + each * ea) * *(const double *)(pb + each * eb);
            total += product;
        }
        if (divide) {
            to[row] = total / by;
        } else {
            to[row] = total;
        }
        pa += sa;
        pb += sb;
    }
}

#if defined(__aarch64__)
/* The sums of `rows` rows of `width` elements, as `sum_rows` gives them, for rows whose elements are adjacent
 * (`ea` and `eb` are one element), at any distance between rows. NEON on ARM64: two rows at a time, one in each lane
 * of a vector of two. Multiplying row pairs before `trn1`/`trn2` saves half the transposes while keeping the exact
 * same rounded products and left-to-right additions. */
static inline __attribute__((always_inline)) void
sum_adjacent_rows(double *to, const char *pa, const char *pb, npy_intp rows, int width, npy_intp sa, npy_intp sb,
                  int divide, double by)
{
    float64x2_t vby = vdupq_n_f64(by);
    npy_intp row = 0;
    for (; row + 2 <= rows; row += 2) {
        const double *a0 = (const double *)pa, *a1 = (const double *)(pa + sa);
        /* With no second operand these are never read; they are the first's, so no offset is added to NULL. */
        const double *b0 = pb != NULL ? (const double *)pb : a0, *b1 = pb != NULL ? (const double *)(pb + sb) : a1;
        float64x2_t total = vdupq_n_f64(0.0);
        for (int each = 0; each < width; each += 2) {
            float64x2_t first, second = vdupq_n_f64(0.0);
            int pair = each + 1 < width;
            if (pair) {
                float64x2_t x0 = vld1q_f64(a0 + each), x1 = vld1q_f64(a1 + each);
                if (pb != NULL) {
                    float64x2_t y0 = vld1q_f64(b0 + each), y1 = vld1q_f64(b1 + each);
                    x0 = vmulq_f64(x0, y0);
                    x1 = vmulq_f64(x1, y1);
                }
                first = vtrn1q_f64(x0, x1);
                second = vtrn2q_f64(x0, x1);
            } else {
                first = vcombine_f64(vld1_f64(a0 + each), vld1_f64(a1 + each));
                if (pb != NULL) {
                    first = vmulq_f64(first, vcombine_f64(vld1_f64(b0 + each), vld1_f64(b1 + each)));
                }
            }
            total = vaddq_f64(total, first);
            if (pair) {
                total = vaddq_f64(total, second);
            }
        }
        if (divide) {
            total = vdivq_f64(total, vby);
        }
        vst1q_f64(to + row, total);
        pa += 2 * sa;
        if (pb != NULL) {
            pb += 2 * sb;
        }
    }
    if (row < rows) {
        sum_rows(to + row, pa, pb, 1, width, sa, sb, sizeof(double), sizeof(double), divide, by);
    }
}
#endif

/* The shortest row of one array, not a product, that the NEON loop adds. clang's scalar loop for rows of two and three
 * elements is quicker on the M1 Pro (1.1 µs against 1.5 µs for 4,096 rows of two, 1.5 µs against 1.6 µs for rows of
 * three); for rows of four it is 1.1 times slower, and 2.6 to 3 times from five. A product is the NEON loop's from
 * two, 1.2 to 1.6 times the scalar loop. */
#define SHORTEST_PLAIN_NEON_ROW 4

/* `row_sums(out, first, second, count)`: the sum along the last axis of `first`, or of `first * second` element by
 * element, into `out`, with no array of products; and each sum divided by `count` after, unless it is 0. A mean is
 * NumPy's sum divided by the count, by `np.true_divide`. `first` and `second` are float64 arrays of one shape, of two to
 * MOST_DIMENSIONS dimensions, whose last is 1 to LONGEST_SUMMED_ROW long, at any strides; `second` may be None.
 * `out` is a C-contiguous float64 array of as many elements as they have rows. NumPy's `np.sum(x, axis=-1)` calls
 * its loop once for each row of such an array, which costs more than a short row's arithmetic: 38 ms for four
 * million rows of two. Returns the exceptions raised, or DECLINED for arrays it does not take. */
#if !defined(_WIN32)
typedef struct {
    double *to;
    const char *pa;
    const char *pb;
    int dimensions;
    int along;
    int width;
    npy_intp rows;
    const npy_intp *shape;
    const npy_intp *sa;
    const npy_intp *sb;
    int adjacent;
    int divide;
    double by;
    npy_intp outer_count;
} row_sums_par_ctx;

static void
row_sums_dispatch_slice(double *to, const char *pa, const char *pb, npy_intp rows, int width,
                        npy_intp sa_along, npy_intp sb_along, npy_intp sa_last, npy_intp sb_last,
                        int adjacent, int divide, double by)
{
#if defined(__aarch64__)
    if (adjacent) {
        if (!divide) {
            switch (width) {
            case 2: sum_adjacent_rows(to, pa, pb, rows, 2, sa_along, sb_along, 0, 1.0); break;
            case 3: sum_adjacent_rows(to, pa, pb, rows, 3, sa_along, sb_along, 0, 1.0); break;
            case 4: sum_adjacent_rows(to, pa, pb, rows, 4, sa_along, sb_along, 0, 1.0); break;
            case 5: sum_adjacent_rows(to, pa, pb, rows, 5, sa_along, sb_along, 0, 1.0); break;
            case 6: sum_adjacent_rows(to, pa, pb, rows, 6, sa_along, sb_along, 0, 1.0); break;
            default: sum_adjacent_rows(to, pa, pb, rows, 7, sa_along, sb_along, 0, 1.0); break;
            }
        } else {
            switch (width) {
            case 2: sum_adjacent_rows(to, pa, pb, rows, 2, sa_along, sb_along, 1, by); break;
            case 3: sum_adjacent_rows(to, pa, pb, rows, 3, sa_along, sb_along, 1, by); break;
            case 4: sum_adjacent_rows(to, pa, pb, rows, 4, sa_along, sb_along, 1, by); break;
            case 5: sum_adjacent_rows(to, pa, pb, rows, 5, sa_along, sb_along, 1, by); break;
            case 6: sum_adjacent_rows(to, pa, pb, rows, 6, sa_along, sb_along, 1, by); break;
            default: sum_adjacent_rows(to, pa, pb, rows, 7, sa_along, sb_along, 1, by); break;
            }
        }
        return;
    }
#else
    if (adjacent) {
        if (!divide) {
            switch (width) {
            case 1: sum_rows(to, pa, pb, rows, 1, sa_along, sb_along, sizeof(double), sizeof(double), 0, 1.0); break;
            case 2: sum_rows(to, pa, pb, rows, 2, sa_along, sb_along, sizeof(double), sizeof(double), 0, 1.0); break;
            case 3: sum_rows(to, pa, pb, rows, 3, sa_along, sb_along, sizeof(double), sizeof(double), 0, 1.0); break;
            case 4: sum_rows(to, pa, pb, rows, 4, sa_along, sb_along, sizeof(double), sizeof(double), 0, 1.0); break;
            case 5: sum_rows(to, pa, pb, rows, 5, sa_along, sb_along, sizeof(double), sizeof(double), 0, 1.0); break;
            case 6: sum_rows(to, pa, pb, rows, 6, sa_along, sb_along, sizeof(double), sizeof(double), 0, 1.0); break;
            default: sum_rows(to, pa, pb, rows, 7, sa_along, sb_along, sizeof(double), sizeof(double), 0, 1.0); break;
            }
        } else {
            switch (width) {
            case 1: sum_rows(to, pa, pb, rows, 1, sa_along, sb_along, sizeof(double), sizeof(double), 1, by); break;
            case 2: sum_rows(to, pa, pb, rows, 2, sa_along, sb_along, sizeof(double), sizeof(double), 1, by); break;
            case 3: sum_rows(to, pa, pb, rows, 3, sa_along, sb_along, sizeof(double), sizeof(double), 1, by); break;
            case 4: sum_rows(to, pa, pb, rows, 4, sa_along, sb_along, sizeof(double), sizeof(double), 1, by); break;
            case 5: sum_rows(to, pa, pb, rows, 5, sa_along, sb_along, sizeof(double), sizeof(double), 1, by); break;
            case 6: sum_rows(to, pa, pb, rows, 6, sa_along, sb_along, sizeof(double), sizeof(double), 1, by); break;
            default: sum_rows(to, pa, pb, rows, 7, sa_along, sb_along, sizeof(double), sizeof(double), 1, by); break;
            }
        }
        return;
    }
#endif
    if (!divide) {
        switch (width) {
        case 1: sum_rows(to, pa, pb, rows, 1, sa_along, sb_along, sa_last, sb_last, 0, 1.0); break;
        case 2: sum_rows(to, pa, pb, rows, 2, sa_along, sb_along, sa_last, sb_last, 0, 1.0); break;
        case 3: sum_rows(to, pa, pb, rows, 3, sa_along, sb_along, sa_last, sb_last, 0, 1.0); break;
        case 4: sum_rows(to, pa, pb, rows, 4, sa_along, sb_along, sa_last, sb_last, 0, 1.0); break;
        case 5: sum_rows(to, pa, pb, rows, 5, sa_along, sb_along, sa_last, sb_last, 0, 1.0); break;
        case 6: sum_rows(to, pa, pb, rows, 6, sa_along, sb_along, sa_last, sb_last, 0, 1.0); break;
        default: sum_rows(to, pa, pb, rows, 7, sa_along, sb_along, sa_last, sb_last, 0, 1.0); break;
        }
    } else {
        switch (width) {
        case 1: sum_rows(to, pa, pb, rows, 1, sa_along, sb_along, sa_last, sb_last, 1, by); break;
        case 2: sum_rows(to, pa, pb, rows, 2, sa_along, sb_along, sa_last, sb_last, 1, by); break;
        case 3: sum_rows(to, pa, pb, rows, 3, sa_along, sb_along, sa_last, sb_last, 1, by); break;
        case 4: sum_rows(to, pa, pb, rows, 4, sa_along, sb_along, sa_last, sb_last, 1, by); break;
        case 5: sum_rows(to, pa, pb, rows, 5, sa_along, sb_along, sa_last, sb_last, 1, by); break;
        case 6: sum_rows(to, pa, pb, rows, 6, sa_along, sb_along, sa_last, sb_last, 1, by); break;
        default: sum_rows(to, pa, pb, rows, 7, sa_along, sb_along, sa_last, sb_last, 1, by); break;
        }
    }
}

static void
row_sums_par_job(int tid, int n_threads, void *opaque)
{
    const row_sums_par_ctx *ctx = (const row_sums_par_ctx *)opaque;
    int last = ctx->dimensions - 1, along = ctx->along;
    if (ctx->outer_count >= 2) {
        npy_intp lo, hi;
        split_range(ctx->outer_count, tid, n_threads, &lo, &hi);
        if (lo >= hi) {
            return;
        }
        const char *pa = ctx->pa, *pb = ctx->pb;
        npy_intp position[MOST_DIMENSIONS] = {0};
        npy_intp rem = lo;
        for (int axis = along - 1; axis >= 0; axis--) {
            npy_intp idx = rem % ctx->shape[axis];
            rem /= ctx->shape[axis];
            position[axis] = idx;
            if (idx != 0) {
                pa += ctx->sa[axis] * idx;
                if (pb != NULL) {
                    pb += ctx->sb[axis] * idx;
                }
            }
        }
        double *to = ctx->to + lo * ctx->rows;
        for (npy_intp item = lo; item < hi; item++) {
            row_sums_dispatch_slice(to, pa, pb, ctx->rows, ctx->width, ctx->sa[along], ctx->sb[along],
                                    ctx->sa[last], ctx->sb[last], ctx->adjacent, ctx->divide, ctx->by);
            to += ctx->rows;
            if (item + 1 < hi) {
                for (int axis = along - 1; axis >= 0; axis--) {
                    if (++position[axis] < ctx->shape[axis]) {
                        pa += ctx->sa[axis];
                        if (pb != NULL) {
                            pb += ctx->sb[axis];
                        }
                        break;
                    }
                    pa -= ctx->sa[axis] * (ctx->shape[axis] - 1);
                    if (pb != NULL) {
                        pb -= ctx->sb[axis] * (ctx->shape[axis] - 1);
                    }
                    position[axis] = 0;
                }
            }
        }
    } else {
        npy_intp r_lo, r_hi;
        split_range(ctx->rows, tid, n_threads, &r_lo, &r_hi);
        if (r_lo >= r_hi) {
            return;
        }
        const char *pa = ctx->pa + r_lo * ctx->sa[along];
        const char *pb = ctx->pb != NULL ? ctx->pb + r_lo * ctx->sb[along] : NULL;
        row_sums_dispatch_slice(ctx->to + r_lo, pa, pb, r_hi - r_lo, ctx->width, ctx->sa[along], ctx->sb[along],
                                ctx->sa[last], ctx->sb[last], ctx->adjacent, ctx->divide, ctx->by);
    }
}
#endif

static PyObject *
fused_row_sums(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    if (count != 4 || !PyArray_CheckExact(args[0]) || !PyArray_CheckExact(args[1])
        || (args[2] != Py_None && !PyArray_CheckExact(args[2])) || !PyLong_CheckExact(args[3])) {
        PyErr_SetString(PyExc_TypeError, "row_sums(out, first, second, count)");
        return NULL;
    }
    long divisor = PyLong_AsLong(args[3]);
    if (divisor == -1 && PyErr_Occurred()) {
        return NULL;
    }
    PyArrayObject *out = (PyArrayObject *)args[0], *first = (PyArrayObject *)args[1];
    PyArrayObject *second = args[2] == Py_None ? NULL : (PyArrayObject *)args[2];
    int dimensions = PyArray_NDIM(first);
    if (PyArray_TYPE(first) != NPY_DOUBLE || !PyArray_ISALIGNED(first) || dimensions < 2 || dimensions > MOST_DIMENSIONS
        || (second != NULL && (PyArray_TYPE(second) != NPY_DOUBLE || !PyArray_ISALIGNED(second)
                               || !PyArray_SAMESHAPE(first, second)))
        || PyArray_TYPE(out) != NPY_DOUBLE || !PyArray_IS_C_CONTIGUOUS(out) || !PyArray_ISWRITEABLE(out)) {
        return PyLong_FromLong(DECLINED);
    }
    const npy_intp *shape = PyArray_DIMS(first);
    int last = dimensions - 1, along = dimensions - 2;
    int width = (int)shape[last];
    if (shape[last] < 1 || shape[last] > LONGEST_SUMMED_ROW || PyArray_SIZE(out) * shape[last] != PyArray_SIZE(first)) {
        return PyLong_FromLong(DECLINED);
    }
    if (PyArray_SIZE(out) == 0) {
        return PyLong_FromLong(0);
    }
    const npy_intp *sa = PyArray_STRIDES(first), *sb = second != NULL ? PyArray_STRIDES(second) : sa;
    const char *pa = PyArray_BYTES(first), *pb = second != NULL ? PyArray_BYTES(second) : NULL;
    double *to = (double *)PyArray_BYTES(out);
    npy_intp rows = shape[along], position[MOST_DIMENSIONS] = {0};
    int divide = divisor != 0;
    double by = divide ? (double)divisor : 1.0;
#if defined(__aarch64__)
    /* The NEON loop, where each row's elements are adjacent in both operands and the row is long enough. */
    int adjacent = width >= (pb == NULL ? SHORTEST_PLAIN_NEON_ROW : 2) && sa[last] == sizeof(double)
                   && (pb == NULL || sb[last] == sizeof(double));
#else
    int adjacent = sa[last] == sizeof(double) && (pb == NULL || sb[last] == sizeof(double));
#endif
#if !defined(_WIN32)
    {
        npy_intp o_count = along > 0 ? outer_total(along, shape) : 1;
        npy_intp total = PyArray_SIZE(first);
        npy_intp units = o_count >= 2 ? o_count : rows;
        int n_threads = choose_threads(total, units);
        if (n_threads > 1) {
            row_sums_par_ctx ctx = {to, pa, pb, dimensions, along, width, rows, shape, sa, sb, adjacent, divide, by, o_count};
            unsigned int hw = 0;
            pool_dispatch(n_threads, row_sums_par_job, &ctx, &hw);
            return PyLong_FromLong(hw_flags_to_fe(hw));
        }
    }
#endif
    hw_flags_clear();
    for (;;) {
#if defined(__aarch64__)
        if (adjacent) {
            if (!divide) {
                switch (width) {
                case 2: sum_adjacent_rows(to, pa, pb, rows, 2, sa[along], sb[along], 0, 1.0); break;
                case 3: sum_adjacent_rows(to, pa, pb, rows, 3, sa[along], sb[along], 0, 1.0); break;
                case 4: sum_adjacent_rows(to, pa, pb, rows, 4, sa[along], sb[along], 0, 1.0); break;
                case 5: sum_adjacent_rows(to, pa, pb, rows, 5, sa[along], sb[along], 0, 1.0); break;
                case 6: sum_adjacent_rows(to, pa, pb, rows, 6, sa[along], sb[along], 0, 1.0); break;
                default: sum_adjacent_rows(to, pa, pb, rows, 7, sa[along], sb[along], 0, 1.0); break;
                }
            } else {
                switch (width) {
                case 2: sum_adjacent_rows(to, pa, pb, rows, 2, sa[along], sb[along], 1, by); break;
                case 3: sum_adjacent_rows(to, pa, pb, rows, 3, sa[along], sb[along], 1, by); break;
                case 4: sum_adjacent_rows(to, pa, pb, rows, 4, sa[along], sb[along], 1, by); break;
                case 5: sum_adjacent_rows(to, pa, pb, rows, 5, sa[along], sb[along], 1, by); break;
                case 6: sum_adjacent_rows(to, pa, pb, rows, 6, sa[along], sb[along], 1, by); break;
                default: sum_adjacent_rows(to, pa, pb, rows, 7, sa[along], sb[along], 1, by); break;
                }
            }
        } else
#else
        if (adjacent) {
            if (!divide) {
                switch (width) {
                case 1: sum_rows(to, pa, pb, rows, 1, sa[along], sb[along], sizeof(double), sizeof(double), 0, 1.0); break;
                case 2: sum_rows(to, pa, pb, rows, 2, sa[along], sb[along], sizeof(double), sizeof(double), 0, 1.0); break;
                case 3: sum_rows(to, pa, pb, rows, 3, sa[along], sb[along], sizeof(double), sizeof(double), 0, 1.0); break;
                case 4: sum_rows(to, pa, pb, rows, 4, sa[along], sb[along], sizeof(double), sizeof(double), 0, 1.0); break;
                case 5: sum_rows(to, pa, pb, rows, 5, sa[along], sb[along], sizeof(double), sizeof(double), 0, 1.0); break;
                case 6: sum_rows(to, pa, pb, rows, 6, sa[along], sb[along], sizeof(double), sizeof(double), 0, 1.0); break;
                default: sum_rows(to, pa, pb, rows, 7, sa[along], sb[along], sizeof(double), sizeof(double), 0, 1.0); break;
                }
            } else {
                switch (width) {
                case 1: sum_rows(to, pa, pb, rows, 1, sa[along], sb[along], sizeof(double), sizeof(double), 1, by); break;
                case 2: sum_rows(to, pa, pb, rows, 2, sa[along], sb[along], sizeof(double), sizeof(double), 1, by); break;
                case 3: sum_rows(to, pa, pb, rows, 3, sa[along], sb[along], sizeof(double), sizeof(double), 1, by); break;
                case 4: sum_rows(to, pa, pb, rows, 4, sa[along], sb[along], sizeof(double), sizeof(double), 1, by); break;
                case 5: sum_rows(to, pa, pb, rows, 5, sa[along], sb[along], sizeof(double), sizeof(double), 1, by); break;
                case 6: sum_rows(to, pa, pb, rows, 6, sa[along], sb[along], sizeof(double), sizeof(double), 1, by); break;
                default: sum_rows(to, pa, pb, rows, 7, sa[along], sb[along], sizeof(double), sizeof(double), 1, by); break;
                }
            }
        } else
#endif
        if (!divide) {
            switch (width) {
            case 1: sum_rows(to, pa, pb, rows, 1, sa[along], sb[along], sa[last], sb[last], 0, 1.0); break;
            case 2: sum_rows(to, pa, pb, rows, 2, sa[along], sb[along], sa[last], sb[last], 0, 1.0); break;
            case 3: sum_rows(to, pa, pb, rows, 3, sa[along], sb[along], sa[last], sb[last], 0, 1.0); break;
            case 4: sum_rows(to, pa, pb, rows, 4, sa[along], sb[along], sa[last], sb[last], 0, 1.0); break;
            case 5: sum_rows(to, pa, pb, rows, 5, sa[along], sb[along], sa[last], sb[last], 0, 1.0); break;
            case 6: sum_rows(to, pa, pb, rows, 6, sa[along], sb[along], sa[last], sb[last], 0, 1.0); break;
            default: sum_rows(to, pa, pb, rows, 7, sa[along], sb[along], sa[last], sb[last], 0, 1.0); break;
            }
        } else {
            switch (width) {
            case 1: sum_rows(to, pa, pb, rows, 1, sa[along], sb[along], sa[last], sb[last], 1, by); break;
            case 2: sum_rows(to, pa, pb, rows, 2, sa[along], sb[along], sa[last], sb[last], 1, by); break;
            case 3: sum_rows(to, pa, pb, rows, 3, sa[along], sb[along], sa[last], sb[last], 1, by); break;
            case 4: sum_rows(to, pa, pb, rows, 4, sa[along], sb[along], sa[last], sb[last], 1, by); break;
            case 5: sum_rows(to, pa, pb, rows, 5, sa[along], sb[along], sa[last], sb[last], 1, by); break;
            case 6: sum_rows(to, pa, pb, rows, 6, sa[along], sb[along], sa[last], sb[last], 1, by); break;
            default: sum_rows(to, pa, pb, rows, 7, sa[along], sb[along], sa[last], sb[last], 1, by); break;
            }
        }
        to += rows;
        int axis = along - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < shape[axis]) {
                pa += sa[axis];
                if (pb != NULL) {
                    pb += sb[axis];
                }
                break;
            }
            pa -= sa[axis] * (shape[axis] - 1);
            if (pb != NULL) {
                pb -= sb[axis] * (shape[axis] - 1);
            }
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
    int raised = hw_flags_to_fe(hw_flags_read());
    if (raised) {
        hw_flags_clear();
    }
    return PyLong_FromLong(raised);
}

#if defined(__aarch64__)
/* A rounded product and a rounded sum with their operands in the order given. To the compiler both operations are
 * commutative, and it may swap the operands of `a * b`: it did, in the loop of `sum_stacked_rows` for `g * stack`.
 * On ARM64 that changes which of two NaNs the result has, the first operand's, a signalling NaN before a quiet one.
 * These are the instructions themselves, which it does not swap. Not `volatile`: the compiler may still schedule
 * them, and they are read before the exceptions are. */
static inline double
multiplied_in_order(double left, double right)
{
    double result;
    __asm__("fmul %d0, %d1, %d2" : "=w"(result) : "w"(left), "w"(right));
    return result;
}

static inline double
added_in_order(double left, double right)
{
    double result;
    __asm__("fadd %d0, %d1, %d2" : "=w"(result) : "w"(left), "w"(right));
    return result;
}
#else
/* On x86-64 which of two NaNs a result has is not specified (prototypes/lazy/kernels/README.md): plain C. */
#define multiplied_in_order(left, right) ((left) * (right))
#define added_in_order(left, right) ((left) + (right))
#endif

/* The sums of `rows` rows of `width` products into `to`: the k-th element of a row is at `columns[k]` in an array of
 * its own, which moves by `steps[k]` bytes from one row to the next, plus `added[k]` when `adding` is 1, and is
 * multiplied by the k-th element of the row at `pb`, which moves by `sb` from one row to the next and by `eb` from one
 * element to the next. `first` says which side of the product the column's element is on, as the program wrote it.
 * Each addition and product is rounded, and each row added from left to right starting from 0.0, as `sum_rows`
 * does, with the operands in the program's order: the loop is not made into vectors either way, so the instructions
 * written out cost nothing here, where a test of each sum for NaN cost a tenth. With `adding`, a column read as it
 * is has -0.0 added, which gives back every float64 but a signalling NaN, made quiet before the product, which then
 * may have the other operand's NaN. So on ARM64 it then returns whether any sum is NaN, for `redo_not_a_number_rows`;
 * a test of which columns to add to, element by element, cost more. Inlined with constant `width`, `first`, `adding`
 * and `divide`. */
static inline __attribute__((always_inline)) int
sum_stacked_rows(double *to, const char *const *columns, const npy_intp *steps, const double *added, const char *pb,
                 npy_intp rows, int width, npy_intp sb, npy_intp eb, int first, int adding, int divide, double by)
{
    /* Copies the compiler keeps in registers. */
    const char *at[LONGEST_SUMMED_ROW];
    npy_intp step[LONGEST_SUMMED_ROW];
    double add[LONGEST_SUMMED_ROW];
    for (int each = 0; each < width; each++) {
        at[each] = columns[each];
        step[each] = steps[each];
        add[each] = added[each];
    }
    int unordered = 0;
    for (npy_intp row = 0; row < rows; row++) {
        double total = 0.0;
        for (int each = 0; each < width; each++) {
            double stacked = *(const double *)at[each], other = *(const double *)(pb + each * eb);
            if (adding) {
                /* The number is never NaN (`fuse._folded_column`), so either order gives the column's NaN. */
                stacked += add[each];
            }
            double product = first ? multiplied_in_order(stacked, other) : multiplied_in_order(other, stacked);
            total = added_in_order(total, product);
            at[each] += step[each];
        }
        to[row] = divide ? total / by : total;
#if defined(__aarch64__)
        if (adding) {
            unordered |= total != total;
        }
#endif
        pb += sb;
    }
    return unordered;
}

/* What `sum_stacked_rows` gives for rows of two, where each column's elements are adjacent and so are the other
 * operand's: a loop of constant strides, which the compiler turns into vectors. The arithmetic of each row is the
 * same: `t0` and `t1` added to the columns' elements when `adding` is 1, two rounded products and two rounded
 * additions, in the program's order as written, but the compiler may swap the operands of a product, which changes
 * only which of two NaNs a result has. So on ARM64 it returns whether any sum is NaN, a test the vectors make at no
 * cost here, and `redo_not_a_number_rows` makes such a row again. Inlined with constant `adding` and `divide`. */
static inline __attribute__((always_inline)) int
sum_stacked_pairs(double *to, const double *c0, const double *c1, double t0, double t1, const double *other,
                  npy_intp rows, int first, int adding, int divide, double by)
{
    int unordered = 0;
    if (first) {
        for (npy_intp row = 0; row < rows; row++) {
            double a = c0[row], b = c1[row];
            if (adding) {
                a += t0;
                b += t1;
            }
            double total = 0.0;
            double product = a * other[2 * row];
            total += product;
            product = b * other[2 * row + 1];
            total += product;
            to[row] = divide ? total / by : total;
#if defined(__aarch64__)
            unordered |= total != total;
#endif
        }
        return unordered;
    }
    for (npy_intp row = 0; row < rows; row++) {
        double a = c0[row], b = c1[row];
        if (adding) {
            a += t0;
            b += t1;
        }
        double total = 0.0;
        double product = other[2 * row] * a;
        total += product;
        product = other[2 * row + 1] * b;
        total += product;
        to[row] = divide ? total / by : total;
#if defined(__aarch64__)
        unordered |= total != total;
#endif
    }
    return unordered;
}

/* `sum_stacked_rows` for a `width` that is not constant: a loop for each. Inlined with constant `first`, `adding`
 * and `divide`. */
static inline __attribute__((always_inline)) int
sum_stacked_widths(double *to, const char *const *columns, const npy_intp *steps, const double *added,
                   const char *pb, npy_intp rows, int width, npy_intp sb, npy_intp eb, int first, int adding,
                   int divide, double by)
{
    switch (width) {
    case 2: return sum_stacked_rows(to, columns, steps, added, pb, rows, 2, sb, eb, first, adding, divide, by);
    case 3: return sum_stacked_rows(to, columns, steps, added, pb, rows, 3, sb, eb, first, adding, divide, by);
    case 4: return sum_stacked_rows(to, columns, steps, added, pb, rows, 4, sb, eb, first, adding, divide, by);
    case 5: return sum_stacked_rows(to, columns, steps, added, pb, rows, 5, sb, eb, first, adding, divide, by);
    case 6: return sum_stacked_rows(to, columns, steps, added, pb, rows, 6, sb, eb, first, adding, divide, by);
    default: return sum_stacked_rows(to, columns, steps, added, pb, rows, 7, sb, eb, first, adding, divide, by);
    }
}

/* One line of `stacked_row_sums`: the rows of a column's first axis, by the loop for `width`, `adding` and `divide`,
 * each constant where it is inlined. Returns whether any sum is to be made again (`sum_stacked_pairs`). */
static inline __attribute__((always_inline)) int
sum_stacked_line(double *to, const char *const *columns, const npy_intp *steps, const double *added, const char *pb,
                 npy_intp rows, int width, npy_intp sb, npy_intp eb, int first, int adjacent, int adding,
                 int divide, double by)
{
    if (adjacent) {
        return sum_stacked_pairs(to, (const double *)columns[0], (const double *)columns[1], added[0], added[1],
                                 (const double *)pb, rows, first, adding, divide, by);
    }
    /* `first` constant in each loop: with it a variable, the compiler made both products of every element, which it
     * may do with instructions that only compute, and chose one. */
    return first ? sum_stacked_widths(to, columns, steps, added, pb, rows, width, sb, eb, 1, adding, divide, by)
                 : sum_stacked_widths(to, columns, steps, added, pb, rows, width, sb, eb, 0, adding, divide, by);
}

/* Each row of one line whose sum is NaN made again, its products and sums with their operands in the program's
 * order, so that the NaN has NumPy's bits: for `sum_stacked_pairs`, whose vectors the compiler may make with the
 * operands of a product swapped, and for `sum_stacked_rows` with numbers added. The arguments are those of
 * `sum_stacked_rows`, but for `folded`, which has bit k set where the k-th column is made with its addend and clear
 * where it is read as it is: a column read as it is gets no addition here, which would make a signalling NaN quiet
 * before the product. A result that is not NaN is the same whichever way round its operations are written, and so
 * are the exceptions, which this raises a second time and which are kept as the first raised them. On x86-64 which
 * of two NaNs a result has is not specified (prototypes/lazy/kernels/README.md), and nothing is done. */
static void
redo_not_a_number_rows(double *to, const char *const *columns, const npy_intp *steps, const double *added,
                       const char *pb, npy_intp rows, int width, npy_intp sb, npy_intp eb, int first, int folded,
                       int divide, double by)
{
#if defined(__aarch64__)
    for (npy_intp row = 0; row < rows; row++) {
        if (to[row] == to[row]) {
            continue;
        }
        const char *line = pb + row * sb;
        double total = 0.0;
        for (int each = 0; each < width; each++) {
            double stacked = *(const double *)(columns[each] + row * steps[each]);
            double other = *(const double *)(line + each * eb);
            if (folded & (1 << each)) {
                /* The number is never NaN (`fuse._folded_column`), so either order gives the column's NaN. */
                stacked = added_in_order(stacked, added[each]);
            }
            double product = first ? multiplied_in_order(stacked, other) : multiplied_in_order(other, stacked);
            total = added_in_order(total, product);
        }
        to[row] = divide ? total / by : total;
    }
#else
    (void)to; (void)columns; (void)steps; (void)added; (void)pb; (void)rows; (void)width; (void)sb; (void)eb;
    (void)first; (void)folded; (void)divide; (void)by;
#endif
}

/* `stacked_row_sums(out, columns, other, first, count, addends)`: the sum along the last axis of
 * `np.dstack(columns) * other`, or of `other * np.dstack(columns)` when `first` is 0, into `out`, with no array of
 * the columns side by side and none of products; and each sum divided by `count` after, unless it is 0. `columns` is
 * a tuple of 2 to LONGEST_SUMMED_ROW float64 arrays of two dimensions and one shape, at any strides; `other` is a
 * float64 array of that shape with one more axis, as long as there are columns; `out` is a C-contiguous float64
 * array of as many elements as a column has. `addends` is None, or a tuple of a float or None for each column: a
 * float is added to each of the column's elements as it is read, and rounded, and None reads them as they are.
 * `np.dstack((x - 1, y))` is the columns `x` and `y` with the addends -1.0 and None, and no array of `x - 1`.
 * Returns the exceptions raised, the additions' among them, or DECLINED for arrays it does not take. */
#if !defined(_WIN32)
typedef struct {
    double *to;
    const char *const *columns;
    const npy_intp *lines;
    const npy_intp *steps;
    const double *added;
    const char *pb;
    npy_intp n_lines;
    npy_intp rows;
    int width;
    npy_intp sb0;
    npy_intp sb1;
    npy_intp sb2;
    int first;
    int folded;
    int adjacent;
    int adding;
    int divide;
    double by;
} stacked_par_ctx;

static void
stacked_par_job(int tid, int n_threads, void *opaque)
{
    const stacked_par_ctx *ctx = (const stacked_par_ctx *)opaque;
    npy_intp lo, hi;
    split_range(ctx->n_lines, tid, n_threads, &lo, &hi);
    if (lo >= hi) {
        return;
    }
    const char *cols[LONGEST_SUMMED_ROW];
    for (int each = 0; each < ctx->width; each++) {
        cols[each] = ctx->columns[each] + lo * ctx->lines[each];
    }
    const char *pb = ctx->pb + lo * ctx->sb0;
    double *to = ctx->to + lo * ctx->rows;
    for (npy_intp line = lo; line < hi; line++) {
        int unordered;
        if (!ctx->divide) {
            unordered = ctx->adding
                ? sum_stacked_line(to, cols, ctx->steps, ctx->added, pb, ctx->rows, ctx->width, ctx->sb1, ctx->sb2,
                                   ctx->first, ctx->adjacent, 1, 0, 1.0)
                : sum_stacked_line(to, cols, ctx->steps, ctx->added, pb, ctx->rows, ctx->width, ctx->sb1, ctx->sb2,
                                   ctx->first, ctx->adjacent, 0, 0, 1.0);
        } else {
            unordered = ctx->adding
                ? sum_stacked_line(to, cols, ctx->steps, ctx->added, pb, ctx->rows, ctx->width, ctx->sb1, ctx->sb2,
                                   ctx->first, ctx->adjacent, 1, 1, ctx->by)
                : sum_stacked_line(to, cols, ctx->steps, ctx->added, pb, ctx->rows, ctx->width, ctx->sb1, ctx->sb2,
                                   ctx->first, ctx->adjacent, 0, 1, ctx->by);
        }
        if (unordered) {
            redo_not_a_number_rows(to, cols, ctx->steps, ctx->added, pb, ctx->rows, ctx->width, ctx->sb1, ctx->sb2,
                                   ctx->first, ctx->folded, ctx->divide, ctx->by);
        }
        to += ctx->rows;
        pb += ctx->sb0;
        for (int each = 0; each < ctx->width; each++) {
            cols[each] += ctx->lines[each];
        }
    }
}
#endif

static PyObject *
fused_stacked_row_sums(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    if (count != 6 || !PyArray_CheckExact(args[0]) || !PyTuple_CheckExact(args[1]) || !PyArray_CheckExact(args[2])
        || !PyLong_CheckExact(args[3]) || !PyLong_CheckExact(args[4])
        || (args[5] != Py_None && !PyTuple_CheckExact(args[5]))) {
        PyErr_SetString(PyExc_TypeError, "stacked_row_sums(out, columns, other, first, count, addends)");
        return NULL;
    }
    long first = PyLong_AsLong(args[3]), divisor = PyLong_AsLong(args[4]);
    if ((first == -1 || divisor == -1) && PyErr_Occurred()) {
        return NULL;
    }
    PyArrayObject *out = (PyArrayObject *)args[0], *other = (PyArrayObject *)args[2];
    Py_ssize_t stacked = PyTuple_GET_SIZE(args[1]);
    if (stacked < 2 || stacked > LONGEST_SUMMED_ROW || PyArray_TYPE(other) != NPY_DOUBLE || !PyArray_ISALIGNED(other)
        || PyArray_NDIM(other) != 3 || PyArray_DIMS(other)[2] != stacked || PyArray_TYPE(out) != NPY_DOUBLE
        || !PyArray_IS_C_CONTIGUOUS(out) || !PyArray_ISWRITEABLE(out) || PyArray_SIZE(out) * stacked != PyArray_SIZE(other)) {
        return PyLong_FromLong(DECLINED);
    }
    int width = (int)stacked, adding = args[5] != Py_None, folded = 0;
    double added[LONGEST_SUMMED_ROW];
    if (adding && PyTuple_GET_SIZE(args[5]) != stacked) {
        return PyLong_FromLong(DECLINED);
    }
    for (int each = 0; each < width; each++) {
        PyObject *addend = adding ? PyTuple_GET_ITEM(args[5], each) : Py_None;
        if (addend == Py_None) {
            /* -0.0: its addition gives back every float64 with its bits, a zero of either sign included, but for
             * a signalling NaN, which comes back quiet. A product of it then has another NaN's bits, if the other
             * operand is one, and `redo_not_a_number_rows` makes such a row again without the addition. */
            added[each] = -0.0;
            continue;
        }
        added[each] = PyFloat_AsDouble(addend);
        if (added[each] == -1.0 && PyErr_Occurred()) {
            return NULL;
        }
        folded |= 1 << each;
    }
    const npy_intp *shape = PyArray_DIMS(other), *sb = PyArray_STRIDES(other);
    const char *columns[LONGEST_SUMMED_ROW];
    npy_intp steps[LONGEST_SUMMED_ROW], lines[LONGEST_SUMMED_ROW];
    int adjacent = width == 2 && sb[2] == sizeof(double) && sb[1] == 2 * sizeof(double);
    for (int each = 0; each < width; each++) {
        PyObject *item = PyTuple_GET_ITEM(args[1], each);
        if (!PyArray_CheckExact(item)) {
            return PyLong_FromLong(DECLINED);
        }
        PyArrayObject *column = (PyArrayObject *)item;
        if (PyArray_TYPE(column) != NPY_DOUBLE || !PyArray_ISALIGNED(column) || PyArray_NDIM(column) != 2
            || PyArray_DIMS(column)[0] != shape[0] || PyArray_DIMS(column)[1] != shape[1]) {
            return PyLong_FromLong(DECLINED);
        }
        columns[each] = PyArray_BYTES(column);
        lines[each] = PyArray_STRIDES(column)[0];
        steps[each] = PyArray_STRIDES(column)[1];
        adjacent = adjacent && steps[each] == sizeof(double);
    }
    if (PyArray_SIZE(out) == 0) {
        return PyLong_FromLong(0);
    }
    const char *pb = PyArray_BYTES(other);
    double *to = (double *)PyArray_BYTES(out);
    npy_intp rows = shape[1];
    int divide = divisor != 0;
    double by = divide ? (double)divisor : 1.0;
#if !defined(_WIN32)
    {
        npy_intp total = shape[0] * shape[1];
        int n_threads = choose_threads(total, shape[0]);
        if (n_threads > 1) {
            stacked_par_ctx ctx = {to, columns, lines, steps, added, pb, shape[0], rows, width,
                                   sb[0], sb[1], sb[2], (int)first, folded, adjacent, adding, divide, by};
            unsigned int hw = 0;
            pool_dispatch(n_threads, stacked_par_job, &ctx, &hw);
            return PyLong_FromLong(hw_flags_to_fe(hw));
        }
    }
#endif
    hw_flags_clear();
    for (npy_intp line = 0; line < shape[0]; line++) {
        int unordered;
        if (!divide) {
            unordered = adding
                ? sum_stacked_line(to, columns, steps, added, pb, rows, width, sb[1], sb[2], (int)first, adjacent, 1, 0, 1.0)
                : sum_stacked_line(to, columns, steps, added, pb, rows, width, sb[1], sb[2], (int)first, adjacent, 0, 0, 1.0);
        } else {
            unordered = adding
                ? sum_stacked_line(to, columns, steps, added, pb, rows, width, sb[1], sb[2], (int)first, adjacent, 1, 1, by)
                : sum_stacked_line(to, columns, steps, added, pb, rows, width, sb[1], sb[2], (int)first, adjacent, 0, 1, by);
        }
        if (unordered) {
            /* Rare: a line with a NaN among its sums, where the loop could not keep the program's order. A second
             * pass over every line to find them cost a line of perlin-numpy half as much again. */
            redo_not_a_number_rows(to, columns, steps, added, pb, rows, width, sb[1], sb[2], (int)first, folded,
                                   divide, by);
        }
        to += rows;
        pb += sb[0];
        for (int each = 0; each < width; each++) {
            columns[each] += lines[each];
        }
    }
    int raised = hw_flags_to_fe(hw_flags_read());
    if (raised) {
        hw_flags_clear();
    }
    return PyLong_FromLong(raised);
}

/* Pairwise leaf summation matching NumPy's exact `pairwise_sum` order for 1 <= len <= 128 elements. */
static inline double
pairwise_leaf(const double *p, npy_intp len)
{
    if (len < 8) {
        double s = 0.0;
        for (npy_intp i = 0; i < len; i++) {
            s += p[i];
        }
        return s;
    }
#if defined(__aarch64__)
    float64x2_t r0 = vld1q_f64(p);
    float64x2_t r1 = vld1q_f64(p + 2);
    float64x2_t r2 = vld1q_f64(p + 4);
    float64x2_t r3 = vld1q_f64(p + 6);
    npy_intp i = 8;
    for (; i <= len - 8; i += 8) {
        r0 = vaddq_f64(r0, vld1q_f64(p + i));
        r1 = vaddq_f64(r1, vld1q_f64(p + i + 2));
        r2 = vaddq_f64(r2, vld1q_f64(p + i + 4));
        r3 = vaddq_f64(r3, vld1q_f64(p + i + 6));
    }
    double s = (vpaddd_f64(r0) + vpaddd_f64(r1)) + (vpaddd_f64(r2) + vpaddd_f64(r3));
    for (; i < len; i++) {
        s += p[i];
    }
    return s;
#else
    double r[8];
    for (int k = 0; k < 8; k++) {
        r[k] = p[k];
    }
    npy_intp i = 8;
    for (; i < len - len % 8; i += 8) {
        for (int k = 0; k < 8; k++) {
            r[k] += p[i + k];
        }
    }
    double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < len; i++) {
        s += p[i];
    }
    return s;
#endif
}

/* `reduce_program(steps, arrays, operands, block) -> (value, flags), or DECLINED`.
 *
 * Runs any multi-step elementwise program into a single block-sized L1 buffer and accumulates the result in
 * NumPy's exact pairwise summation order, with zero full-array allocation and a single pass over input memory. */
static double
reduce_program_subtree(const program_step *steps, Py_ssize_t step_count, const char *const *bases,
                       const double *floats, int buffers, npy_intp block, double *memory,
                       npy_intp start_off, npy_intp total_len)
{
    double *result = memory + (size_t)buffers * (size_t)block;
    npy_intp w_off[128], w_len[128];
    double s_val[64];
    int w_top = 0, s_top = 0;
    w_off[w_top] = start_off;
    w_len[w_top++] = total_len;
    npy_intp win_start = start_off, win_end = start_off;
    npy_intp limit = start_off + total_len;
    while (w_top > 0) {
        npy_intp off = w_off[--w_top];
        npy_intp len = w_len[w_top];
        if (len == 0) {
            double right = s_val[--s_top];
            double left = s_val[--s_top];
            s_val[s_top++] = left + right;
            continue;
        }
        if (len > 128) {
            npy_intp half = len / 2;
            half -= half % 8;
            w_off[w_top] = 0;
            w_len[w_top++] = 0;
            w_off[w_top] = off + half;
            w_len[w_top++] = len - half;
            w_off[w_top] = off;
            w_len[w_top++] = half;
            continue;
        }
        if (off + len > win_end) {
            win_start = off;
            npy_intp run_len = limit - win_start < block ? limit - win_start : block;
            win_end = win_start + run_len;
            for (Py_ssize_t each = 0; each < step_count; each++) {
                const program_step *step = &steps[each];
                int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
                uintptr_t integers[MOST_INTEGERS] = {0};
                double values[MOST_NUMBERS] = {0};
                for (int place = 0; place < vectors; place++) {
                    int from = step->reads[place];
                    if (from >= MOST_OPERANDS) {
                        integers[place] = (uintptr_t)(memory + (size_t)(from - MOST_OPERANDS) * (size_t)block);
                    } else {
                        integers[place] = (uintptr_t)(bases[from] + win_start * ELEMENT);
                    }
                }
                integers[vectors] = step->writes == RESULT
                    ? (uintptr_t)result
                    : (uintptr_t)(memory + (size_t)(step->writes - MOST_OPERANDS) * (size_t)block);
                integers[vectors + 1] = (uintptr_t)run_len;
                for (int place = 0; place < scalars; place++) {
                    values[place] = floats[step->numbers[place]];
                }
                ((elementwise_kernel)step->kernel->function)(
                    integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6], integers[7],
                    values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]);
            }
        }
        s_val[s_top++] = pairwise_leaf(result + (off - win_start), len);
    }
    return s_val[0];
}

#if !defined(_WIN32)
typedef struct {
    const program_step *steps;
    Py_ssize_t step_count;
    const char *const *bases;
    const double *floats;
    int buffers;
    npy_intp block;
    reduce_subtree tasks[REDUCE_MAX_TASKS];
    int task_count;
    double partials[REDUCE_MAX_TASKS];
} reduce_prog_par_ctx;

static void
reduce_prog_par_job(int tid, int n_threads, void *opaque)
{
    reduce_prog_par_ctx *ctx = (reduce_prog_par_ctx *)opaque;
    size_t scratch_elems = (size_t)(ctx->buffers + 1) * (size_t)ctx->block;
    double *memory = worker_scratch_get(tid, scratch_elems);
    if (memory == NULL) {
        return;
    }
    for (int i = tid; i < ctx->task_count; i += n_threads) {
        ctx->partials[i] = reduce_program_subtree(
            ctx->steps, ctx->step_count, ctx->bases, ctx->floats,
            ctx->buffers, ctx->block, memory,
            ctx->tasks[i].off, ctx->tasks[i].len);
    }
}
#endif

static PyObject *
fused_reduce_program(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    if (count != 4 || !PyTuple_CheckExact(args[0]) || !PyLong_CheckExact(args[1]) || !PyTuple_CheckExact(args[2])
        || !PyLong_CheckExact(args[3])) {
        PyErr_SetString(PyExc_TypeError, "reduce_program(steps, arrays, operands, block)");
        return NULL;
    }
    Py_ssize_t step_count = PyTuple_GET_SIZE(args[0]);
    long arrays = PyLong_AsLong(args[1]);
    Py_ssize_t given = PyTuple_GET_SIZE(args[2]);
    npy_intp block = PyLong_AsSsize_t(args[3]);
    if (step_count < 1 || step_count > MOST_STEPS || arrays < 1 || arrays > MOST_OPERANDS || given - arrays < 0
        || given - arrays > MOST_OPERANDS || block < 128 || block % BLOCK) {
        PyErr_SetString(PyExc_ValueError, "reduce_program: bad steps, operands, or block");
        return NULL;
    }
    int numbers_given = (int)(given - arrays);
    program_step steps[MOST_STEPS];
    int buffers = 0;
    for (Py_ssize_t place = 0; place < step_count; place++) {
        PyObject *written = PyTuple_GET_ITEM(args[0], place);
        program_step *step = &steps[place];
        long index = PyTuple_CheckExact(written) && PyTuple_GET_SIZE(written) >= 2
            ? PyLong_AsLong(PyTuple_GET_ITEM(written, 0)) : -1;
        if (index < 0 || index >= KERNEL_COUNT || KERNELS[index].reduces || KERNELS[index].is_f32) {
            PyErr_SetString(PyExc_ValueError, "reduce_program: a step names no float64 elementwise kernel");
            return NULL;
        }
        if (KERNELS[index].is_inexact && !fused_inexact_allowed()) {
            return PyLong_FromLong(DECLINED);
        }
        step->kernel = &KERNELS[index];
        int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
        if (PyTuple_GET_SIZE(written) != 2 + vectors + scalars || vectors + 2 > MOST_INTEGERS || scalars > MOST_NUMBERS) {
            PyErr_SetString(PyExc_ValueError, "reduce_program: a step has another number of operands than its kernel");
            return NULL;
        }
        long writes = PyLong_AsLong(PyTuple_GET_ITEM(written, 1));
        int last = place == step_count - 1;
        if ((last && writes != RESULT) || (!last && (writes < arrays || writes >= arrays + MOST_BUFFERS))) {
            PyErr_SetString(PyExc_ValueError, "reduce_program: only the last step writes the result, and every other a buffer");
            return NULL;
        }
        step->writes = last ? RESULT : (int)(writes - arrays) + MOST_OPERANDS;
        if (!last && writes - arrays + 1 > buffers) {
            buffers = (int)(writes - arrays) + 1;
        }
        for (int each = 0; each < vectors; each++) {
            long reads = PyLong_AsLong(PyTuple_GET_ITEM(written, 2 + each));
            if (reads < 0 || reads >= arrays + buffers || reads == writes) {
                PyErr_SetString(PyExc_ValueError, "reduce_program: a step reads what is not there, or what it writes");
                return NULL;
            }
            step->reads[each] = reads < arrays ? (int)reads : (int)(reads - arrays) + MOST_OPERANDS;
        }
        for (int each = 0; each < scalars; each++) {
            long number = PyLong_AsLong(PyTuple_GET_ITEM(written, 2 + vectors + each));
            if (number < 0 || number >= numbers_given) {
                PyErr_SetString(PyExc_ValueError, "reduce_program: a step names a number that is not there");
                return NULL;
            }
            step->numbers[each] = (int)number;
        }
    }
    const char *bases[MOST_OPERANDS];
    PyArrayObject *first = NULL;
    int in_c_order = 1;
    for (int place = 0; place < arrays; place++) {
        PyObject *object = PyTuple_GET_ITEM(args[2], place);
        if (!PyArray_CheckExact(object)) {
            return PyLong_FromLong(DECLINED);
        }
        PyArrayObject *array = (PyArrayObject *)object;
        if (PyArray_TYPE(array) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(array)) {
            return PyLong_FromLong(DECLINED);
        }
        in_c_order = in_c_order && PyArray_IS_C_CONTIGUOUS(array);
        if (first == NULL) {
            first = array;
        } else if (!PyArray_SAMESHAPE(array, first)) {
            return PyLong_FromLong(DECLINED);
        }
        bases[place] = PyArray_BYTES(array);
    }
    if (!in_c_order) {
        int order[MOST_DIMENSIONS], other[MOST_DIMENSIONS];
        int dimensions = one_run(first, order);
        if (dimensions < 0) {
            return PyLong_FromLong(DECLINED);
        }
        for (int place = 1; place < arrays; place++) {
            PyArrayObject *array = (PyArrayObject *)PyTuple_GET_ITEM(args[2], place);
            if (one_run(array, other) != dimensions || memcmp(order, other, (size_t)dimensions * sizeof(int)) != 0) {
                return PyLong_FromLong(DECLINED);
            }
        }
    }
    double floats[MOST_OPERANDS];
    for (int place = 0; place < numbers_given; place++) {
        PyObject *object = PyTuple_GET_ITEM(args[2], arrays + place);
        if (!PyFloat_CheckExact(object)) {
            return PyLong_FromLong(DECLINED);
        }
        floats[place] = PyFloat_AS_DOUBLE(object);
    }
    npy_intp total = PyArray_SIZE(first);
    if (total == 0) {
        return Py_BuildValue("(di)", 0.0, 0);
    }
    if (block > total) {
        block = total + (BLOCK - total % BLOCK) % BLOCK;
    }
#if !defined(_WIN32)
    int n_threads = choose_threads(total, REDUCE_MAX_TASKS);
    if (n_threads > 1) {
        reduce_prog_par_ctx ctx;
        ctx.steps = steps;
        ctx.step_count = step_count;
        ctx.bases = (const char *const *)bases;
        ctx.floats = floats;
        ctx.buffers = buffers;
        ctx.block = block;
        ctx.task_count = pairwise_split_top(total, n_threads, ctx.tasks);
        if (ctx.task_count > 1) {
            if (n_threads > ctx.task_count) {
                n_threads = ctx.task_count;
            }
            unsigned int hw = 0;
            if (pool_dispatch(n_threads, reduce_prog_par_job, &ctx, &hw) < 0) {
                PyErr_NoMemory();
                return NULL;
            }
            hw_flags_clear();
            double answer = pairwise_fold_top(ctx.partials, ctx.task_count);
            unsigned int fold_hw = hw_flags_read();
            if (fold_hw) {
                hw_flags_clear();
            }
            return Py_BuildValue("(di)", answer, hw_flags_to_fe(hw | fold_hw));
        }
    }
#endif
    double *memory = scratch_get((size_t)(buffers + 1) * (size_t)block);
    if (memory == NULL) {
        return NULL;
    }
    hw_flags_clear();
    double answer = 0.0 + reduce_program_subtree(
        steps, step_count, (const char *const *)bases, floats, buffers, block, memory, 0, total);
    int raised = hw_flags_to_fe(hw_flags_read());
    if (raised) {
        hw_flags_clear();
    }
    return Py_BuildValue("(di)", answer, raised);
}

/* ---- Asynchronous background dispatch of closed fused groups (issue 590) ----
 *
 * A single persistent POSIX worker thread consumes a FIFO queue of pre-validated
 * fused jobs with the GIL released. Jobs copy operand shapes/strides by value on
 * the main thread, use worker-private malloc-backed scratch (never PyMem_* or
 * cp->scratch), and never touch Python objects or CPython APIs from the worker.
 * Kept Python object references are released strictly on the main thread inside
 * the capsule destructor after waiting for completion.
 */

static const char *ASYNC_JOB_CAPSULE = "hotkernels_async_job";

#define ASYNC_OP_PROGRAM 1
#define ASYNC_OP_REDUCE 2
#define ASYNC_OP_REDUCE_PROGRAM 3

#if !defined(_WIN32)

typedef struct {
    int is_array;
    char *data;
    int ndim;
    npy_intp dims[MOST_DIMENSIONS];
    npy_intp strides[MOST_DIMENSIONS];
    double number;
} async_op_desc;

typedef struct async_job {
    struct async_job *next;
    int kind;
    _Atomic int done;
    int dep_count;
    struct async_job *deps[MOST_OPERANDS];
    PyObject *dep_capsules[MOST_OPERANDS];
    /* Pre-extracted execution payload (read-only on worker). */
    int kernel_index;
    program_step steps[MOST_STEPS];
    Py_ssize_t step_count;
    int arrays;
    int numbers_given;
    int buffers;
    npy_intp block;
    long watched;
    int use_threads;
    async_op_desc op_descs[2 * MOST_OPERANDS + 1];
    async_op_desc out_desc;
    int has_commit;
    async_op_desc commit_desc;
    npy_intp reduce_total_elems;
    /* Pre-validated layout metadata (computed on main thread, read-only on worker). */
    int dimensions;
    int order[MOST_DIMENSIONS];
    npy_intp walk_shape[MOST_DIMENSIONS];
    int sorted;
    int outer;
    npy_intp run;
    npy_intp period[MOST_OPERANDS];
    npy_intp longest;
    int in_place;
    operand reads[2 * MOST_OPERANDS + 1];
    /* Worker-written results (read on main thread after done == 1 acquire). */
    int declined;
    int raised;
    int faulted;
    int dep_faulted;
    int committed;
    int oom;
    double reduce_total;
    /* Main-thread-only references keeping operand/out/commit buffers alive. */
    PyObject *kept_refs;
} async_job;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    pthread_t thread;
    int started;
    int shutting_down;
    int busy;
    int queued;
    async_job *head;
    async_job *tail;
    /* Worker-private 64-byte-aligned scratch (malloc-backed, never PyMem_*). */
    void *scratch_raw;
    double *scratch;
    size_t scratch_cap;
} async_state;

static async_state g_async = {
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .thread = 0,
    .started = 0,
    .shutting_down = 0,
    .busy = 0,
    .queued = 0,
    .head = NULL,
    .tail = NULL,
    .scratch_raw = NULL,
    .scratch = NULL,
    .scratch_cap = 0,
};

static double *
async_scratch_get(size_t count)
{
    if (count > g_async.scratch_cap) {
        size_t grown = count < 16384 ? 16384 : count;
        void *raw = malloc(grown * sizeof(double) + 64);
        if (raw == NULL) {
            return NULL;
        }
        free(g_async.scratch_raw);
        g_async.scratch_raw = raw;
        g_async.scratch = (double *)(((uintptr_t)raw + 63) & ~(uintptr_t)63);
        g_async.scratch_cap = grown;
    }
    return g_async.scratch;
}

static int
async_is_c_contig_desc(const async_op_desc *d)
{
    if (!d->is_array || d->ndim < 1) {
        return 0;
    }
    npy_intp expected = ELEMENT;
    for (int axis = d->ndim - 1; axis >= 0; axis--) {
        if (d->dims[axis] > 1 && d->strides[axis] != expected) {
            return 0;
        }
        expected *= d->dims[axis];
    }
    return 1;
}

static int
async_can_copy_rows(const async_op_desc *values, const async_op_desc *part)
{
    if (!values->is_array || !part->is_array || values->ndim != part->ndim || values->ndim < 1
        || values->ndim > MOST_DIMENSIONS) {
        return 0;
    }
    npy_intp total = 1;
    for (int axis = 0; axis < part->ndim; axis++) {
        if (values->dims[axis] != part->dims[axis] || part->strides[axis] < 0) {
            return 0;
        }
        total *= part->dims[axis];
    }
    if (total == 0) {
        return 1;
    }
    if (!async_is_c_contig_desc(values)) {
        return 0;
    }
    if (async_is_c_contig_desc(part)) {
        return 1;
    }
    if (part->ndim < 2 || part->strides[part->ndim - 1] != ELEMENT) {
        return 0;
    }
    const char *low = part->data, *high = part->data + ELEMENT;
    for (int axis = 0; axis < part->ndim; axis++) {
        high += part->strides[axis] * (part->dims[axis] - 1);
    }
    const char *from_low = values->data;
    const char *from_high = from_low + (size_t)total * sizeof(double);
    if (low < from_high && from_low < high) {
        return 0;
    }
    return 1;
}

static void
async_copy_rows(const async_op_desc *values, const async_op_desc *part)
{
    int dimensions = part->ndim;
    npy_intp total = 1;
    for (int axis = 0; axis < dimensions; axis++) {
        total *= part->dims[axis];
    }
    if (total == 0) {
        return;
    }
    if (async_is_c_contig_desc(part)) {
        memcpy(part->data, values->data, (size_t)total * sizeof(double));
        return;
    }
    int last = dimensions - 1, along = dimensions - 2;
    npy_intp width = part->dims[last], rows = part->dims[along], pitch = part->strides[along];
    const double *source = (const double *)values->data;
    char *at = part->data;
    npy_intp position[MOST_DIMENSIONS] = {0};
    for (;;) {
        if (width >= SHORTEST_ROW) {
            size_t row_bytes = (size_t)width * sizeof(double);
            for (npy_intp row = 0; row < rows; row++) {
                memcpy(at + row * pitch, source, row_bytes);
                source += width;
            }
        } else {
            for (npy_intp row = 0; row < rows; row++) {
                double *to = (double *)(at + row * pitch);
                for (npy_intp each = 0; each < width; each++) {
                    to[each] = source[each];
                }
                source += width;
            }
        }
        int axis = along - 1;
        for (; axis >= 0; axis--) {
            if (++position[axis] < part->dims[axis]) {
                at += part->strides[axis];
                break;
            }
            at -= part->strides[axis] * (part->dims[axis] - 1);
            position[axis] = 0;
        }
        if (axis < 0) {
            break;
        }
    }
}

typedef struct {
    const async_op_desc *values;
    const async_op_desc *part;
    npy_intp total;
    npy_intp width;
    npy_intp total_rows;
    int is_contig;
} async_copy_rows_par_ctx;

static void
async_copy_rows_par_job(int tid, int n_threads, void *opaque)
{
    const async_copy_rows_par_ctx *ctx = (const async_copy_rows_par_ctx *)opaque;
    const async_op_desc *values = ctx->values;
    const async_op_desc *part = ctx->part;
    if (ctx->is_contig) {
        npy_intp lo, hi;
        split_range(ctx->total, tid, n_threads, &lo, &hi);
        if (lo < hi) {
            memcpy((double *)part->data + lo, (const double *)values->data + lo,
                   (size_t)(hi - lo) * sizeof(double));
        }
        return;
    }
    int dimensions = part->ndim;
    npy_intp width = ctx->width;
    npy_intp lo, hi;
    split_range(ctx->total_rows, tid, n_threads, &lo, &hi);
    if (lo >= hi) {
        return;
    }
    const double *source = (const double *)values->data + lo * width;
    size_t row_bytes = (size_t)width * sizeof(double);
    if (dimensions == 2) {
        npy_intp pitch = part->strides[0];
        char *at = part->data + lo * pitch;
        if (width >= SHORTEST_ROW) {
            for (npy_intp row = lo; row < hi; row++) {
                memcpy(at, source, row_bytes);
                source += width;
                at += pitch;
            }
        } else {
            for (npy_intp row = lo; row < hi; row++) {
                double *to = (double *)at;
                for (npy_intp each = 0; each < width; each++) {
                    to[each] = source[each];
                }
                source += width;
                at += pitch;
            }
        }
        return;
    }
    npy_intp position[MOST_DIMENSIONS] = {0};
    char *at = part->data;
    npy_intp rem = lo;
    for (int axis = dimensions - 2; axis >= 0; axis--) {
        npy_intp coord = rem % part->dims[axis];
        rem /= part->dims[axis];
        position[axis] = coord;
        at += coord * part->strides[axis];
    }
    for (npy_intp row = lo; row < hi; row++) {
        if (width >= SHORTEST_ROW) {
            memcpy(at, source, row_bytes);
        } else {
            double *to = (double *)at;
            for (npy_intp each = 0; each < width; each++) {
                to[each] = source[each];
            }
        }
        source += width;
        if (row + 1 < hi) {
            for (int axis = dimensions - 2; axis >= 0; axis--) {
                if (++position[axis] < part->dims[axis]) {
                    at += part->strides[axis];
                    break;
                }
                at -= part->strides[axis] * (part->dims[axis] - 1);
                position[axis] = 0;
            }
        }
    }
}

static void
async_copy_rows_maybe_parallel(const async_op_desc *values, const async_op_desc *part, int use_threads)
{
    int dimensions = part->ndim;
    npy_intp total = 1;
    for (int axis = 0; axis < dimensions; axis++) {
        total *= part->dims[axis];
    }
    if (total == 0) {
        return;
    }
    int is_contig = async_is_c_contig_desc(part);
    if (use_threads > 1) {
        npy_intp width = is_contig ? total : part->dims[dimensions - 1];
        npy_intp total_rows = is_contig ? 1 : (total / width);
        npy_intp units = is_contig ? total : total_rows;
        int n_threads = choose_threads_for(use_threads, total, units);
        if (n_threads > 1) {
            async_copy_rows_par_ctx ctx = {values, part, total, width, total_rows, is_contig};
            unsigned int copy_hw = 0;
            pool_dispatch_nogil(n_threads, async_copy_rows_par_job, &ctx, &copy_hw);
            return;
        }
    }
    async_copy_rows(values, part);
}

static int
async_thread_budget(void)
{
    int cfg = atomic_load_explicit(&g_pool.configured_threads, memory_order_relaxed);
    if (cfg <= 1) {
        return 1;
    }
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 1 && cfg > (int)(cpus - 1)) {
        cfg = (int)(cpus - 1);
    }
    return cfg < 1 ? 1 : cfg;
}

static void
async_exec_program_single(async_job *job, unsigned int *out_hw)
{
    npy_intp block = job->block;
    npy_intp run = job->run;
    int outer = job->outer;
    int arrays = job->arrays;
    int numbers_given = job->numbers_given;
    int buffers = job->buffers;
    const program_step *steps = job->steps;
    Py_ssize_t step_count = job->step_count;
    const npy_intp *shape = job->walk_shape;
    const npy_intp *period = job->period;
    int repeating[MOST_OPERANDS];
    int repeated = 0;
    for (int place = 0; place < arrays; place++) {
        repeating[place] = period[place] ? repeated++ : -1;
    }
    size_t scratch_elems = (size_t)(buffers + repeated) * (size_t)block;
    double *memory = scratch_elems ? async_scratch_get(scratch_elems) : NULL;
    if (scratch_elems && memory == NULL) {
        job->oom = 1;
        *out_hw = 0;
        return;
    }
    double *copies = memory + (size_t)buffers * (size_t)block;
    operand reads[2 * MOST_OPERANDS + 1];
    memcpy(reads, job->reads, (size_t)(arrays + 1 + numbers_given) * sizeof(operand));
    operand *target = &reads[arrays];
    operand *numbers = &reads[arrays + 1];
    double floats[MOST_OPERANDS];
    const char *copied[MOST_OPERANDS] = {NULL};
    npy_intp position[MOST_DIMENSIONS] = {0};
    npy_intp o_count = outer > 0 ? outer_total(outer, shape) : 1;
    hw_flags_clear();
    for (npy_intp item = 0; item < o_count; item++) {
        for (int place = 0; place < numbers_given; place++) {
            floats[place] = numbers[place].is_array ? *(const double *)numbers[place].data : numbers[place].number;
        }
        for (int place = 0; place < arrays; place++) {
            if (period[place] && reads[place].data != copied[place]) {
                double *copy = copies + (size_t)repeating[place] * (size_t)block;
                npy_intp held = period[place] < block ? period[place] : block;
                memcpy(copy, reads[place].data, (size_t)held * sizeof(double));
                while (held < block) {
                    npy_intp more = held < block - held ? held : block - held;
                    memcpy(copy + held, copy, (size_t)more * sizeof(double));
                    held += more;
                }
                copied[place] = reads[place].data;
            }
        }
        for (npy_intp start = 0; start < run; start += block) {
            npy_intp length = run - start < block ? run - start : block;
            npy_intp whole = job->in_place ? length - length % BLOCK : length;
            npy_intp lengths[2] = {whole, length - whole};
            npy_intp done = start;
            for (int part = 0; part < 2; part++) {
                if (lengths[part] == 0) {
                    continue;
                }
                for (Py_ssize_t each = 0; each < step_count; each++) {
                    const program_step *step = &steps[each];
                    int vectors = step->kernel->vectors, scalars = step->kernel->scalars;
                    uintptr_t integers[MOST_INTEGERS] = {0};
                    double values[MOST_NUMBERS] = {0};
                    for (int place = 0; place < vectors; place++) {
                        int from = step->reads[place];
                        if (from >= MOST_OPERANDS) {
                            integers[place] = (uintptr_t)(memory + (size_t)(from - MOST_OPERANDS) * (size_t)block);
                        } else if (period[from]) {
                            integers[place] = (uintptr_t)(copies + (size_t)repeating[from] * (size_t)block + (done - start));
                        } else {
                            integers[place] = (uintptr_t)(reads[from].data + done * ELEMENT);
                        }
                    }
                    integers[vectors] = step->writes == RESULT
                        ? (uintptr_t)(target->data + done * ELEMENT)
                        : (uintptr_t)(memory + (size_t)(step->writes - MOST_OPERANDS) * (size_t)block);
                    integers[vectors + 1] = (uintptr_t)lengths[part];
                    for (int place = 0; place < scalars; place++) {
                        values[place] = floats[step->numbers[place]];
                    }
                    ((elementwise_kernel)step->kernel->function)(
                        integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6], integers[7],
                        values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]);
                }
                done += lengths[part];
            }
        }
        if (item + 1 < o_count) {
            for (int axis = outer - 1; axis >= 0; axis--) {
                if (++position[axis] < shape[axis]) {
                    for (int place = 0; place <= arrays + numbers_given; place++) {
                        if (reads[place].is_array) {
                            reads[place].data += reads[place].strides[axis];
                        }
                    }
                    break;
                }
                for (int place = 0; place <= arrays + numbers_given; place++) {
                    if (reads[place].is_array) {
                        reads[place].data -= reads[place].strides[axis] * (shape[axis] - 1);
                    }
                }
                position[axis] = 0;
            }
        }
    }
    unsigned int hw = hw_flags_read();
    if (hw) {
        hw_flags_clear();
    }
    *out_hw = hw;
}

static void
async_exec_program(async_job *job)
{
    unsigned int hw = 0;
    npy_intp block = job->block;
    npy_intp run = job->run;
    int outer = job->outer;
    int arrays = job->arrays;
    int numbers_given = job->numbers_given;
    int buffers = job->buffers;
    const program_step *steps = job->steps;
    Py_ssize_t step_count = job->step_count;
    const npy_intp *shape = job->walk_shape;
    const npy_intp *period = job->period;
    int repeating[MOST_OPERANDS];
    int repeated = 0;
    for (int place = 0; place < arrays; place++) {
        repeating[place] = period[place] ? repeated++ : -1;
    }
    npy_intp o_count = outer > 0 ? outer_total(outer, shape) : 1;
    npy_intp total = o_count * run;
    if (job->use_threads > 1 && !job->in_place && block >= run && outer > 0) {
        int n_threads = choose_threads_for(job->use_threads, total, o_count);
        if (n_threads > 1) {
            runs_par_ctx ctx = {
                steps, step_count, job->reads, arrays, numbers_given, period, repeating, repeated, buffers,
                block, run, outer, shape, o_count, 0
            };
            if (pool_dispatch_nogil(n_threads, runs_par_job, &ctx, &hw) < 0) {
                job->oom = 1;
                return;
            }
            goto done;
        }
    }
    if (job->use_threads > 1) {
        if (o_count >= 2) {
            int n_threads = choose_threads_for(job->use_threads, total, o_count);
            if (n_threads > 1) {
                prog_par_ctx ctx = {
                    steps, step_count, job->reads, arrays, numbers_given, buffers, period, repeating, repeated,
                    block, run, outer, shape, o_count, job->in_place, 0, 0, 0, NULL, NULL
                };
                if (pool_dispatch_nogil(n_threads, prog_par_job, &ctx, &hw) < 0) {
                    job->oom = 1;
                    return;
                }
                goto done;
            }
        } else {
            int split_by_block = (step_count > 1 || job->longest > 0);
            npy_intp unit = split_by_block ? block : BLOCK;
            npy_intp num_units = (run + unit - 1) / unit;
            int n_threads = choose_threads_for(job->use_threads, total, num_units);
            if (n_threads > 1) {
                double floats[MOST_OPERANDS];
                const operand *numbers = &job->reads[arrays + 1];
                for (int place = 0; place < numbers_given; place++) {
                    floats[place] = numbers[place].is_array ? *(const double *)numbers[place].data : numbers[place].number;
                }
                double *copies = NULL;
                if (repeated > 0) {
                    copies = async_scratch_get((size_t)repeated * (size_t)block);
                    if (copies == NULL) {
                        job->oom = 1;
                        return;
                    }
                    for (int place = 0; place < arrays; place++) {
                        if (period[place]) {
                            double *copy = copies + (size_t)repeating[place] * (size_t)block;
                            npy_intp held = period[place] < block ? period[place] : block;
                            memcpy(copy, job->reads[place].data, (size_t)held * sizeof(double));
                            while (held < block) {
                                npy_intp more = held < block - held ? held : block - held;
                                memcpy(copy + held, copy, (size_t)more * sizeof(double));
                                held += more;
                            }
                        }
                    }
                }
                prog_par_ctx ctx = {
                    steps, step_count, job->reads, arrays, numbers_given, buffers, period, repeating, repeated,
                    block, run, outer, shape, 1, job->in_place, 1, split_by_block, 0, floats, (const char *)copies
                };
                if (pool_dispatch_nogil(n_threads, prog_par_job, &ctx, &hw) < 0) {
                    job->oom = 1;
                    return;
                }
                goto done;
            }
        }
    }
    async_exec_program_single(job, &hw);
    if (job->oom) {
        return;
    }
done:
    job->raised = hw_flags_to_fe(hw);
    if (job->raised & (int)job->watched) {
        job->faulted = 1;
        return;
    }
    if (job->has_commit) {
        async_copy_rows_maybe_parallel(&job->out_desc, &job->commit_desc, job->use_threads);
        job->committed = 1;
    }
}

static void
async_exec_reduce(async_job *job)
{
    const fused_kernel *kernel = &KERNELS[job->kernel_index];
    int vectors = kernel->vectors, scalars = kernel->scalars;
    uintptr_t integers[MOST_INTEGERS] = {0};
    double floats[MOST_NUMBERS] = {0};
    for (int place = 0; place < vectors; place++) {
        integers[place] = (uintptr_t)job->op_descs[place].data;
    }
    integers[vectors] = (uintptr_t)job->reduce_total_elems;
    for (int place = 0; place < scalars; place++) {
        floats[place] = job->op_descs[vectors + place].number;
    }
    reduction_kernel call = (reduction_kernel)kernel->function;
    npy_intp total = job->reduce_total_elems;
    int n_threads = choose_threads_for(job->use_threads, total, REDUCE_MAX_TASKS);
    if (n_threads > 1) {
        reduce_kernel_par_ctx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.call = call;
        ctx.vectors = vectors;
        for (int place = 0; place < vectors; place++) {
            ctx.bases[place] = integers[place];
        }
        for (int place = 0; place < scalars; place++) {
            ctx.floats[place] = floats[place];
        }
        ctx.task_count = pairwise_split_top(total, n_threads, ctx.tasks);
        if (ctx.task_count > 1) {
            if (n_threads > ctx.task_count) {
                n_threads = ctx.task_count;
            }
            unsigned int hw = 0;
            if (pool_dispatch_nogil(n_threads, reduce_kernel_par_job, &ctx, &hw) < 0) {
                job->oom = 1;
                return;
            }
            hw_flags_clear();
            double value = pairwise_fold_top(ctx.partials, ctx.task_count);
            unsigned int fold_hw = hw_flags_read();
            if (fold_hw) {
                hw_flags_clear();
            }
            job->reduce_total = value;
            job->raised = hw_flags_to_fe(hw | fold_hw);
            if (job->raised & (int)job->watched) {
                job->faulted = 1;
            }
            return;
        }
    }
    hw_flags_clear();
    double value = call(integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6],
                        integers[7], floats[0], floats[1], floats[2], floats[3], floats[4], floats[5], floats[6],
                        floats[7]);
    unsigned int hw = hw_flags_read();
    if (hw) {
        hw_flags_clear();
    }
    job->reduce_total = value;
    job->raised = hw_flags_to_fe(hw);
    if (job->raised & (int)job->watched) {
        job->faulted = 1;
    }
}

static void
async_exec_reduce_program(async_job *job)
{
    npy_intp total = job->reduce_total_elems;
    if (total == 0) {
        job->reduce_total = 0.0;
        job->raised = 0;
        return;
    }
    npy_intp block = job->block;
    if (block > total) {
        block = total + (BLOCK - total % BLOCK) % BLOCK;
    }
    const char *bases[MOST_OPERANDS];
    for (int place = 0; place < job->arrays; place++) {
        bases[place] = job->op_descs[place].data;
    }
    double floats[MOST_OPERANDS];
    for (int place = 0; place < job->numbers_given; place++) {
        floats[place] = job->op_descs[job->arrays + place].number;
    }
    int n_threads = choose_threads_for(job->use_threads, total, REDUCE_MAX_TASKS);
    if (n_threads > 1) {
        reduce_prog_par_ctx ctx;
        ctx.steps = job->steps;
        ctx.step_count = job->step_count;
        ctx.bases = bases;
        ctx.floats = floats;
        ctx.buffers = job->buffers;
        ctx.block = block;
        ctx.task_count = pairwise_split_top(total, n_threads, ctx.tasks);
        if (ctx.task_count > 1) {
            if (n_threads > ctx.task_count) {
                n_threads = ctx.task_count;
            }
            unsigned int hw = 0;
            if (pool_dispatch_nogil(n_threads, reduce_prog_par_job, &ctx, &hw) < 0) {
                job->oom = 1;
                return;
            }
            hw_flags_clear();
            double answer = pairwise_fold_top(ctx.partials, ctx.task_count);
            unsigned int fold_hw = hw_flags_read();
            if (fold_hw) {
                hw_flags_clear();
            }
            job->reduce_total = answer;
            job->raised = hw_flags_to_fe(hw | fold_hw);
            if (job->raised & (int)job->watched) {
                job->faulted = 1;
            }
            return;
        }
    }
    double *memory = async_scratch_get((size_t)(job->buffers + 1) * (size_t)block);
    if (memory == NULL) {
        job->oom = 1;
        return;
    }
    hw_flags_clear();
    double answer = 0.0 + reduce_program_subtree(
        job->steps, job->step_count, bases, floats, job->buffers, block, memory, 0, total);
    unsigned int hw = hw_flags_read();
    if (hw) {
        hw_flags_clear();
    }
    job->reduce_total = answer;
    job->raised = hw_flags_to_fe(hw);
    if (job->raised & (int)job->watched) {
        job->faulted = 1;
    }
}

static void *
async_worker_main(void *arg)
{
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_async.lock);
        while (g_async.head == NULL && !g_async.shutting_down) {
            pthread_cond_wait(&g_async.work_cv, &g_async.lock);
        }
        if (g_async.head == NULL && g_async.shutting_down) {
            pthread_mutex_unlock(&g_async.lock);
            return NULL;
        }
        async_job *job = g_async.head;
        g_async.head = job->next;
        if (g_async.head == NULL) {
            g_async.tail = NULL;
        }
        job->next = NULL;
        g_async.queued--;
        g_async.busy = 1;
        pthread_mutex_unlock(&g_async.lock);

        int dep_bad = 0;
        for (int i = 0; i < job->dep_count; i++) {
            const async_job *dep = job->deps[i];
            if (dep->faulted || dep->declined || dep->oom) {
                dep_bad = 1;
                break;
            }
        }
        if (dep_bad) {
            job->faulted = 1;
            job->dep_faulted = 1;
        } else if (job->kind == ASYNC_OP_PROGRAM) {
            async_exec_program(job);
        } else if (job->kind == ASYNC_OP_REDUCE) {
            async_exec_reduce(job);
        } else if (job->kind == ASYNC_OP_REDUCE_PROGRAM) {
            async_exec_reduce_program(job);
        }

        pthread_mutex_lock(&g_async.lock);
        atomic_store_explicit(&job->done, 1, memory_order_release);
        g_async.busy = 0;
        pthread_cond_broadcast(&g_async.done_cv);
        pthread_mutex_unlock(&g_async.lock);
    }
}

static int
async_ensure_worker_locked(void)
{
    fused_register_atfork();
    if (g_async.started) {
        return 0;
    }
    g_async.shutting_down = 0;
    if (pthread_create(&g_async.thread, NULL, async_worker_main, NULL) != 0) {
        return -1;
    }
    g_async.started = 1;
    return 0;
}

static void
async_wait_job_nogil(async_job *job)
{
    if (atomic_load_explicit(&job->done, memory_order_acquire)) {
        return;
    }
    pthread_mutex_lock(&g_async.lock);
    while (!atomic_load_explicit(&job->done, memory_order_acquire)) {
        pthread_cond_wait(&g_async.done_cv, &g_async.lock);
    }
    pthread_mutex_unlock(&g_async.lock);
}

static void
async_drain_internal(void)
{
    pthread_mutex_lock(&g_async.lock);
    while (g_async.head != NULL || g_async.busy) {
        pthread_cond_wait(&g_async.done_cv, &g_async.lock);
    }
    pthread_mutex_unlock(&g_async.lock);
}

static void
async_atfork_prepare(void)
{
    pthread_mutex_lock(&g_async.lock);
    while (g_async.head != NULL || g_async.busy) {
        pthread_cond_wait(&g_async.done_cv, &g_async.lock);
    }
}

static void
async_atfork_parent(void)
{
    pthread_mutex_unlock(&g_async.lock);
}

static void
async_atfork_child(void)
{
    pthread_mutex_init(&g_async.lock, NULL);
    pthread_cond_init(&g_async.work_cv, NULL);
    pthread_cond_init(&g_async.done_cv, NULL);
    g_async.thread = 0;
    g_async.started = 0;
    g_async.shutting_down = 0;
    g_async.busy = 0;
    g_async.queued = 0;
    g_async.head = NULL;
    g_async.tail = NULL;
    g_async.scratch_raw = NULL;
    g_async.scratch = NULL;
    g_async.scratch_cap = 0;
}

static void
async_shutdown(void)
{
    pthread_mutex_lock(&g_async.lock);
    if (g_async.started) {
        while (g_async.head != NULL || g_async.busy) {
            pthread_cond_wait(&g_async.done_cv, &g_async.lock);
        }
        g_async.shutting_down = 1;
        pthread_cond_broadcast(&g_async.work_cv);
        pthread_t th = g_async.thread;
        g_async.started = 0;
        pthread_mutex_unlock(&g_async.lock);
        pthread_join(th, NULL);
        pthread_mutex_lock(&g_async.lock);
        g_async.shutting_down = 0;
    }
    free(g_async.scratch_raw);
    g_async.scratch_raw = NULL;
    g_async.scratch = NULL;
    g_async.scratch_cap = 0;
    pthread_mutex_unlock(&g_async.lock);
}

static void
async_job_destructor(PyObject *capsule)
{
    async_job *job = (async_job *)PyCapsule_GetPointer(capsule, ASYNC_JOB_CAPSULE);
    if (job == NULL) {
        return;
    }
    if (!atomic_load_explicit(&job->done, memory_order_acquire)) {
        Py_BEGIN_ALLOW_THREADS
        async_wait_job_nogil(job);
        Py_END_ALLOW_THREADS
    }
    for (int i = 0; i < job->dep_count; i++) {
        Py_XDECREF(job->dep_capsules[i]);
    }
    Py_XDECREF(job->kept_refs);
    free(job);
}

static int
async_parse_deps(PyObject *deps_obj, async_job *job)
{
    if (deps_obj == Py_None) {
        job->dep_count = 0;
        return 0;
    }
    if (!PyTuple_CheckExact(deps_obj)) {
        PyErr_SetString(PyExc_TypeError, "deps must be a tuple of async capsules or None");
        return -1;
    }
    Py_ssize_t n = PyTuple_GET_SIZE(deps_obj);
    if (n > MOST_OPERANDS) {
        PyErr_SetString(PyExc_ValueError, "too many async dependencies");
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PyTuple_GET_ITEM(deps_obj, i);
        if (!PyCapsule_CheckExact(item)) {
            PyErr_SetString(PyExc_TypeError, "each dependency must be an async job capsule");
            return -1;
        }
        async_job *dep = (async_job *)PyCapsule_GetPointer(item, ASYNC_JOB_CAPSULE);
        if (dep == NULL) {
            return -1;
        }
        job->deps[i] = dep;
        job->dep_capsules[i] = Py_NewRef(item);
    }
    job->dep_count = (int)n;
    return 0;
}

static int
async_fill_array_desc(PyArrayObject *arr, async_op_desc *desc)
{
    int ndim = PyArray_NDIM(arr);
    if (ndim < 1 || ndim > MOST_DIMENSIONS) {
        return 0;
    }
    desc->is_array = 1;
    desc->data = PyArray_BYTES(arr);
    desc->ndim = ndim;
    memcpy(desc->dims, PyArray_DIMS(arr), (size_t)ndim * sizeof(npy_intp));
    memcpy(desc->strides, PyArray_STRIDES(arr), (size_t)ndim * sizeof(npy_intp));
    desc->number = 0.0;
    return 1;
}

static PyObject *
async_enqueue_job(async_job *job)
{
    PyObject *cap = PyCapsule_New(job, ASYNC_JOB_CAPSULE, async_job_destructor);
    if (cap == NULL) {
        for (int i = 0; i < job->dep_count; i++) {
            Py_XDECREF(job->dep_capsules[i]);
        }
        Py_XDECREF(job->kept_refs);
        free(job);
        return NULL;
    }
    pthread_mutex_lock(&g_async.lock);
    if (async_ensure_worker_locked() < 0) {
        pthread_mutex_unlock(&g_async.lock);
        atomic_store_explicit(&job->done, 1, memory_order_relaxed);
        Py_DECREF(cap);
        Py_RETURN_NONE;
    }
    job->next = NULL;
    if (g_async.tail != NULL) {
        g_async.tail->next = job;
    } else {
        g_async.head = job;
    }
    g_async.tail = job;
    g_async.queued++;
    pthread_cond_signal(&g_async.work_cv);
    pthread_mutex_unlock(&g_async.lock);
    return cap;
}

static void
async_free_unsubmitted(async_job *job)
{
    for (int i = 0; i < job->dep_count; i++) {
        Py_XDECREF(job->dep_capsules[i]);
    }
    Py_XDECREF(job->kept_refs);
    free(job);
}

/* async_submit_program(capsule, operands, out, block, watched, deps[, commit_view, commit_base]) -> capsule | None */
static PyObject *
fused_async_submit_program(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if ((count != 6 && count != 8) || !PyCapsule_CheckExact(args[0]) || !PyTuple_CheckExact(args[1])
        || !PyArray_CheckExact(args[2]) || !PyLong_CheckExact(args[3]) || !PyLong_CheckExact(args[4])) {
        PyErr_SetString(PyExc_TypeError,
                        "async_submit_program(capsule, operands, out, block, watched, deps[, commit_view, commit_base])");
        return NULL;
    }
    compiled_program *cp = (compiled_program *)PyCapsule_GetPointer(args[0], COMPILED_PROGRAM_CAPSULE);
    if (cp == NULL) {
        return NULL;
    }
    npy_intp block = PyLong_AsSsize_t(args[3]);
    long watched = PyLong_AsLong(args[4]);
    if ((block == -1 || watched == -1) && PyErr_Occurred()) {
        return NULL;
    }
    if (block < BLOCK || block % BLOCK) {
        PyErr_SetString(PyExc_ValueError, "async_submit_program: block must be a multiple of eight");
        return NULL;
    }
    if (PyTuple_GET_SIZE(args[1]) != (Py_ssize_t)(cp->arrays + cp->numbers_given)) {
        PyErr_SetString(PyExc_ValueError, "async_submit_program: operand count mismatch");
        return NULL;
    }
    if (cp->is_f32 || (cp->has_inexact && !fused_inexact_allowed())) {
        Py_RETURN_NONE;
    }
    PyArrayObject *out = (PyArrayObject *)args[2];
    if (PyArray_NDIM(out) < 1 || PyArray_NDIM(out) > MOST_DIMENSIONS
        || PyArray_TYPE(out) != NPY_DOUBLE || !PyArray_ISBEHAVED(out)) {
        Py_RETURN_NONE;
    }
    async_job *job = (async_job *)calloc(1, sizeof(async_job));
    if (job == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    job->kind = ASYNC_OP_PROGRAM;
    job->arrays = cp->arrays;
    job->numbers_given = cp->numbers_given;
    job->buffers = cp->buffers;
    job->step_count = cp->step_count;
    memcpy(job->steps, cp->steps, (size_t)cp->step_count * sizeof(program_step));
    job->watched = watched;
    job->use_threads = async_thread_budget();
    if (!async_fill_array_desc(out, &job->out_desc)) {
        free(job);
        Py_RETURN_NONE;
    }
    for (int place = 0; place < cp->arrays; place++) {
        PyObject *obj = PyTuple_GET_ITEM(args[1], place);
        if (!PyArray_CheckExact(obj)) {
            free(job);
            Py_RETURN_NONE;
        }
        PyArrayObject *arr = (PyArrayObject *)obj;
        if (PyArray_TYPE(arr) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(arr)
            || !async_fill_array_desc(arr, &job->op_descs[place])) {
            free(job);
            Py_RETURN_NONE;
        }
    }
    for (int place = 0; place < cp->numbers_given; place++) {
        PyObject *obj = PyTuple_GET_ITEM(args[1], cp->arrays + place);
        int idx = cp->arrays + 1 + place;
        if (PyFloat_CheckExact(obj)) {
            job->op_descs[idx].is_array = 0;
            job->op_descs[idx].number = PyFloat_AS_DOUBLE(obj);
        } else if (PyArray_CheckExact(obj)) {
            PyArrayObject *arr = (PyArrayObject *)obj;
            if (PyArray_TYPE(arr) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(arr)
                || !async_fill_array_desc(arr, &job->op_descs[idx])) {
                free(job);
                Py_RETURN_NONE;
            }
        } else {
            free(job);
            Py_RETURN_NONE;
        }
    }
    int dimensions = job->out_desc.ndim;
    job->dimensions = dimensions;
    if (!walk_order_raw(dimensions, job->out_desc.dims, job->out_desc.strides,
                        job->order, job->walk_shape, &job->sorted)) {
        free(job);
        Py_RETURN_NONE;
    }
    for (int place = 0; place < cp->arrays; place++) {
        if (!read_array_raw(job->op_descs[place].data, job->op_descs[place].ndim,
                            job->op_descs[place].dims, job->op_descs[place].strides,
                            dimensions, job->walk_shape, job->order, job->sorted, 1, &job->reads[place])) {
            free(job);
            Py_RETURN_NONE;
        }
    }
    operand *target = &job->reads[cp->arrays];
    operand *numbers = &job->reads[cp->arrays + 1];
    if (!read_array_raw(job->out_desc.data, job->out_desc.ndim, job->out_desc.dims, job->out_desc.strides,
                        dimensions, job->walk_shape, job->order, job->sorted, 1, target)) {
        free(job);
        Py_RETURN_NONE;
    }
    for (int place = 0; place < cp->numbers_given; place++) {
        int idx = cp->arrays + 1 + place;
        if (!job->op_descs[idx].is_array) {
            numbers[place].is_array = 0;
            numbers[place].stepped = 0;
            numbers[place].number = job->op_descs[idx].number;
        } else if (!read_array_raw(job->op_descs[idx].data, job->op_descs[idx].ndim,
                                   job->op_descs[idx].dims, job->op_descs[idx].strides,
                                   dimensions, job->walk_shape, job->order, job->sorted, 0, &numbers[place])) {
            free(job);
            Py_RETURN_NONE;
        }
    }
    int outer = dimensions - 1;
    npy_intp run = job->walk_shape[outer];
    memset(job->period, 0, (size_t)cp->arrays * sizeof(npy_intp));
    npy_intp longest = 0;
    for (int place = 0; place < cp->arrays; place++) {
        if (job->reads[place].strides[outer] == 0 && job->walk_shape[outer] != 1) {
            job->period[place] = 1;
            longest = 1;
        }
    }
    while (outer > 0) {
        int axis = outer - 1, joined = 1;
        npy_intp repeats[MOST_OPERANDS] = {0};
        if (job->walk_shape[axis] != 1) {
            joined = joins(target, 1, axis, run);
            for (int place = 0; place < cp->arrays && joined; place++) {
                if (job->period[place]) {
                    joined = job->reads[place].strides[axis] == 0;
                } else if (!joins(&job->reads[place], 1, axis, run)) {
                    if (job->reads[place].strides[axis] == 0 && run <= LONGEST_PERIOD) {
                        repeats[place] = run;
                    } else {
                        joined = 0;
                    }
                }
            }
            for (int place = 0; place < cp->numbers_given && joined; place++) {
                joined = joins(&numbers[place], 0, axis, run);
            }
        }
        if (!joined) {
            break;
        }
        for (int place = 0; place < cp->arrays; place++) {
            if (repeats[place]) {
                job->period[place] = repeats[place];
                longest = repeats[place] > longest ? repeats[place] : longest;
            }
        }
        run *= job->walk_shape[axis];
        outer = axis;
    }
    int stepped = target->stepped;
    for (int place = 0; place < cp->arrays; place++) {
        stepped = stepped || job->reads[place].stepped;
    }
    if (stepped || run < SHORTEST_CALL) {
        free(job);
        Py_RETURN_NONE;
    }
    int in_place = 0;
    {
        const char *out_low, *out_high;
        extent(target, dimensions, job->walk_shape, &out_low, &out_high);
        for (int place = 0; place < cp->arrays + 1 + cp->numbers_given; place++) {
            const operand *read = &job->reads[place];
            if (place == cp->arrays || !read->is_array) {
                continue;
            }
            const char *low, *high;
            extent(read, dimensions, job->walk_shape, &low, &high);
            if (low >= out_high || out_low >= high || disjoint_columns(target, read, dimensions, job->walk_shape)) {
                continue;
            }
            if (place > cp->arrays || read->data != target->data
                || memcmp(read->strides, target->strides, (size_t)dimensions * sizeof(npy_intp)) != 0) {
                free(job);
                Py_RETURN_NONE;
            }
            in_place = 1;
        }
    }
    if (block > run || (cp->step_count == 1 && !longest)) {
        block = run + (BLOCK - run % BLOCK) % BLOCK;
    }
    if (longest) {
        block = block > longest ? block - block % longest : longest;
    }
    job->outer = outer;
    job->run = run;
    job->longest = longest;
    job->in_place = in_place;
    job->block = block;

    if (count == 8 && args[6] != Py_None) {
        if (!PyArray_CheckExact(args[6]) || !PyArray_CheckExact(args[7])) {
            free(job);
            PyErr_SetString(PyExc_TypeError, "commit_view and commit_base must be ndarrays or None");
            return NULL;
        }
        PyArrayObject *cv = (PyArrayObject *)args[6];
        if (PyArray_TYPE(cv) == NPY_DOUBLE && PyArray_ISBEHAVED(cv)
            && async_fill_array_desc(cv, &job->commit_desc)
            && async_can_copy_rows(&job->out_desc, &job->commit_desc)) {
            job->has_commit = 1;
        }
    }
    if (async_parse_deps(args[5], job) < 0) {
        free(job);
        return NULL;
    }
    PyObject *kept = job->has_commit
        ? PyTuple_Pack(4, args[1], args[2], args[6], args[7])
        : PyTuple_Pack(2, args[1], args[2]);
    if (kept == NULL) {
        async_free_unsubmitted(job);
        return NULL;
    }
    job->kept_refs = kept;
    return async_enqueue_job(job);
}

/* async_submit_reduce(kernel_index, operands, watched, deps) -> capsule | None */
static PyObject *
fused_async_submit_reduce(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if (count != 4 || !PyLong_CheckExact(args[0]) || !PyTuple_CheckExact(args[1]) || !PyLong_CheckExact(args[2])) {
        PyErr_SetString(PyExc_TypeError, "async_submit_reduce(kernel_index, operands, watched, deps)");
        return NULL;
    }
    long index = PyLong_AsLong(args[0]);
    long watched = PyLong_AsLong(args[2]);
    if ((index == -1 || watched == -1) && PyErr_Occurred()) {
        return NULL;
    }
    if (index < 0 || index >= KERNEL_COUNT || !KERNELS[index].reduces) {
        PyErr_SetString(PyExc_ValueError, "no such reduction kernel");
        return NULL;
    }
    const fused_kernel *kernel = &KERNELS[index];
    int vectors = kernel->vectors, scalars = kernel->scalars;
    if (PyTuple_GET_SIZE(args[1]) != vectors + scalars) {
        PyErr_SetString(PyExc_ValueError, "the kernel takes another number of operands");
        return NULL;
    }
    if (vectors < 1 || vectors + 1 > MOST_INTEGERS || scalars > MOST_NUMBERS) {
        Py_RETURN_NONE;
    }
    async_job *job = (async_job *)calloc(1, sizeof(async_job));
    if (job == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    job->kind = ASYNC_OP_REDUCE;
    job->kernel_index = (int)index;
    job->watched = watched;
    job->use_threads = async_thread_budget();
    PyArrayObject *first = NULL;
    int in_c_order = 1;
    for (int place = 0; place < vectors; place++) {
        PyObject *obj = PyTuple_GET_ITEM(args[1], place);
        if (!PyArray_CheckExact(obj)) {
            free(job);
            Py_RETURN_NONE;
        }
        PyArrayObject *arr = (PyArrayObject *)obj;
        if (PyArray_TYPE(arr) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(arr)) {
            free(job);
            Py_RETURN_NONE;
        }
        in_c_order = in_c_order && PyArray_IS_C_CONTIGUOUS(arr);
        if (first == NULL) {
            first = arr;
        } else if (!PyArray_SAMESHAPE(arr, first)) {
            free(job);
            Py_RETURN_NONE;
        }
        job->op_descs[place].is_array = 1;
        job->op_descs[place].data = PyArray_BYTES(arr);
    }
    if (!in_c_order) {
        int order[MOST_DIMENSIONS], other[MOST_DIMENSIONS];
        int dimensions = one_run(first, order);
        if (dimensions < 0) {
            free(job);
            Py_RETURN_NONE;
        }
        for (int place = 1; place < vectors; place++) {
            PyArrayObject *arr = (PyArrayObject *)PyTuple_GET_ITEM(args[1], place);
            if (one_run(arr, other) != dimensions || memcmp(order, other, (size_t)dimensions * sizeof(int)) != 0) {
                free(job);
                Py_RETURN_NONE;
            }
        }
    }
    for (int place = 0; place < scalars; place++) {
        PyObject *obj = PyTuple_GET_ITEM(args[1], vectors + place);
        if (!PyFloat_CheckExact(obj)) {
            free(job);
            Py_RETURN_NONE;
        }
        job->op_descs[vectors + place].is_array = 0;
        job->op_descs[vectors + place].number = PyFloat_AS_DOUBLE(obj);
    }
    job->reduce_total_elems = PyArray_SIZE(first);
    if (async_parse_deps(args[3], job) < 0) {
        free(job);
        return NULL;
    }
    job->kept_refs = Py_NewRef(args[1]);
    return async_enqueue_job(job);
}

/* async_submit_reduce_program(steps, arrays, operands, block, watched, deps) -> capsule | None */
static PyObject *
fused_async_submit_reduce_program(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if (count != 6 || !PyTuple_CheckExact(args[0]) || !PyLong_CheckExact(args[1]) || !PyTuple_CheckExact(args[2])
        || !PyLong_CheckExact(args[3]) || !PyLong_CheckExact(args[4])) {
        PyErr_SetString(PyExc_TypeError,
                        "async_submit_reduce_program(steps, arrays, operands, block, watched, deps)");
        return NULL;
    }
    long arrays = PyLong_AsLong(args[1]);
    npy_intp block = PyLong_AsSsize_t(args[3]);
    long watched = PyLong_AsLong(args[4]);
    if ((arrays == -1 || block == -1 || watched == -1) && PyErr_Occurred()) {
        return NULL;
    }
    Py_ssize_t given = PyTuple_GET_SIZE(args[2]);
    if (arrays < 1 || arrays > MOST_OPERANDS || given - arrays < 0 || given - arrays > MOST_OPERANDS
        || block < 128 || block % BLOCK) {
        PyErr_SetString(PyExc_ValueError, "async_submit_reduce_program: bad operands or block");
        return NULL;
    }
    int numbers_given = (int)(given - arrays);
    async_job *job = (async_job *)calloc(1, sizeof(async_job));
    if (job == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    job->kind = ASYNC_OP_REDUCE_PROGRAM;
    job->arrays = (int)arrays;
    job->numbers_given = numbers_given;
    job->block = block;
    job->watched = watched;
    job->use_threads = async_thread_budget();
    int is_f32 = 0, has_inexact = 0;
    if (parse_program_steps(args[0], arrays, numbers_given, &job->step_count, job->steps, &job->buffers,
                            &is_f32, &has_inexact) < 0) {
        free(job);
        return NULL;
    }
    if (is_f32 || (has_inexact && !fused_inexact_allowed())) {
        free(job);
        Py_RETURN_NONE;
    }
    PyArrayObject *first = NULL;
    int in_c_order = 1;
    for (int place = 0; place < arrays; place++) {
        PyObject *obj = PyTuple_GET_ITEM(args[2], place);
        if (!PyArray_CheckExact(obj)) {
            free(job);
            Py_RETURN_NONE;
        }
        PyArrayObject *arr = (PyArrayObject *)obj;
        if (PyArray_TYPE(arr) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(arr)) {
            free(job);
            Py_RETURN_NONE;
        }
        in_c_order = in_c_order && PyArray_IS_C_CONTIGUOUS(arr);
        if (first == NULL) {
            first = arr;
        } else if (!PyArray_SAMESHAPE(arr, first)) {
            free(job);
            Py_RETURN_NONE;
        }
        job->op_descs[place].is_array = 1;
        job->op_descs[place].data = PyArray_BYTES(arr);
    }
    if (!in_c_order) {
        int order[MOST_DIMENSIONS], other[MOST_DIMENSIONS];
        int dimensions = one_run(first, order);
        if (dimensions < 0) {
            free(job);
            Py_RETURN_NONE;
        }
        for (int place = 1; place < arrays; place++) {
            PyArrayObject *arr = (PyArrayObject *)PyTuple_GET_ITEM(args[2], place);
            if (one_run(arr, other) != dimensions || memcmp(order, other, (size_t)dimensions * sizeof(int)) != 0) {
                free(job);
                Py_RETURN_NONE;
            }
        }
    }
    for (int place = 0; place < numbers_given; place++) {
        PyObject *obj = PyTuple_GET_ITEM(args[2], arrays + place);
        if (!PyFloat_CheckExact(obj)) {
            free(job);
            Py_RETURN_NONE;
        }
        job->op_descs[arrays + place].is_array = 0;
        job->op_descs[arrays + place].number = PyFloat_AS_DOUBLE(obj);
    }
    job->reduce_total_elems = PyArray_SIZE(first);
    if (async_parse_deps(args[5], job) < 0) {
        free(job);
        return NULL;
    }
    job->kept_refs = Py_NewRef(args[2]);
    return async_enqueue_job(job);
}

/* async_wait(capsule) -> (raised, faulted, dep_faulted, declined, committed, reduce_total) */
static PyObject *
fused_async_wait(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyCapsule_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "async_wait(capsule) takes an async job capsule");
        return NULL;
    }
    async_job *job = (async_job *)PyCapsule_GetPointer(arg, ASYNC_JOB_CAPSULE);
    if (job == NULL) {
        return NULL;
    }
    if (!atomic_load_explicit(&job->done, memory_order_acquire)) {
        Py_BEGIN_ALLOW_THREADS
        async_wait_job_nogil(job);
        Py_END_ALLOW_THREADS
    }
    if (job->oom) {
        PyErr_NoMemory();
        return NULL;
    }
    return Py_BuildValue("(iiiiid)", job->raised, job->faulted, job->dep_faulted,
                         job->declined, job->committed, job->reduce_total);
}

static PyObject *
fused_async_is_done(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyCapsule_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "async_is_done(capsule) takes an async job capsule");
        return NULL;
    }
    async_job *job = (async_job *)PyCapsule_GetPointer(arg, ASYNC_JOB_CAPSULE);
    if (job == NULL) {
        return NULL;
    }
    return PyBool_FromLong(atomic_load_explicit(&job->done, memory_order_acquire));
}

static PyObject *
fused_async_kept_refs(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyCapsule_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "async_kept_refs(capsule) takes an async job capsule");
        return NULL;
    }
    async_job *job = (async_job *)PyCapsule_GetPointer(arg, ASYNC_JOB_CAPSULE);
    if (job == NULL) {
        return NULL;
    }
    if (job->kept_refs == NULL) {
        Py_RETURN_NONE;
    }
    return Py_NewRef(job->kept_refs);
}

static PyObject *
fused_async_has_commit(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyCapsule_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "async_has_commit(capsule) takes an async job capsule");
        return NULL;
    }
    async_job *job = (async_job *)PyCapsule_GetPointer(arg, ASYNC_JOB_CAPSULE);
    if (job == NULL) {
        return NULL;
    }
    return PyBool_FromLong(job->has_commit);
}

static PyObject *
fused_async_reap_done(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyCapsule_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "async_reap_done(capsule) takes an async job capsule");
        return NULL;
    }
    async_job *job = (async_job *)PyCapsule_GetPointer(arg, ASYNC_JOB_CAPSULE);
    if (job == NULL) {
        return NULL;
    }
    if (!atomic_load_explicit(&job->done, memory_order_acquire)) {
        return Py_BuildValue("(iiii)", 0, 0, 0, 0);
    }
    for (int i = 0; i < job->dep_count; i++) {
        Py_CLEAR(job->dep_capsules[i]);
        job->deps[i] = NULL;
    }
    job->dep_count = 0;
    Py_CLEAR(job->kept_refs);
    return Py_BuildValue("(iiii)", 1, job->committed, job->faulted, job->declined);
}

static PyObject *
fused_async_drain(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
    Py_BEGIN_ALLOW_THREADS
    async_drain_internal();
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject *
fused_async_queue_depth(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
    pthread_mutex_lock(&g_async.lock);
    int depth = g_async.queued + g_async.busy;
    pthread_mutex_unlock(&g_async.lock);
    return PyLong_FromLong(depth);
}

#else /* _WIN32 stubs */

static PyObject *
fused_async_submit_program(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module; (void)args; (void)count;
    Py_RETURN_NONE;
}

static PyObject *
fused_async_submit_reduce(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module; (void)args; (void)count;
    Py_RETURN_NONE;
}

static PyObject *
fused_async_submit_reduce_program(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module; (void)args; (void)count;
    Py_RETURN_NONE;
}

static PyObject *
fused_async_wait(PyObject *module, PyObject *arg)
{
    (void)module; (void)arg;
    PyErr_SetString(PyExc_NotImplementedError, "async dispatch is not supported on Windows");
    return NULL;
}

static PyObject *
fused_async_is_done(PyObject *module, PyObject *arg)
{
    (void)module; (void)arg;
    Py_RETURN_TRUE;
}

static PyObject *
fused_async_kept_refs(PyObject *module, PyObject *arg)
{
    (void)module; (void)arg;
    Py_RETURN_NONE;
}

static PyObject *
fused_async_has_commit(PyObject *module, PyObject *arg)
{
    (void)module; (void)arg;
    Py_RETURN_FALSE;
}

static PyObject *
fused_async_reap_done(PyObject *module, PyObject *arg)
{
    (void)module; (void)arg;
    return Py_BuildValue("(iiii)", 1, 0, 0, 0);
}

static PyObject *
fused_async_drain(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
    Py_RETURN_NONE;
}

static PyObject *
fused_async_queue_depth(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
    return PyLong_FromLong(0);
}

#endif

/* async_set_writeable(arr, writeable) -> previous writeable state as bool.
 *
 * Temporarily clears NPY_ARRAY_WRITEABLE on plain ndarray inputs while a background
 * worker reads them, preventing user mutation races without copying. */
static PyObject *
fused_async_set_writeable(PyObject *module, PyObject *const *args, Py_ssize_t count)
{
    (void)module;
    if (count != 2 || !PyArray_CheckExact(args[0]) || !PyBool_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "async_set_writeable(arr, writeable) takes (ndarray, bool)");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    int prev = (PyArray_FLAGS(arr) & NPY_ARRAY_WRITEABLE) != 0;
    if (args[1] == Py_True) {
        PyArray_ENABLEFLAGS(arr, NPY_ARRAY_WRITEABLE);
    } else {
        PyArray_CLEARFLAGS(arr, NPY_ARRAY_WRITEABLE);
    }
    return PyBool_FromLong(prev);
}

/* ---- Capped mmap buffer pool for NumPy array allocations (issue 326) ----
 *
 * On Linux with glibc, freeing large temporary arrays (>= mmap_threshold or at
 * the top of the brk heap) returns their pages to the OS, so the next array of
 * that size pays kernel zero-fill minor page faults (a quarter of `veros_eos`,
 * a third of `hdiff`, a fifth of `prysm_zernike` and `veros_tke`).
 *
 * Installed as a NumPy `PyDataMem_Handler` while `fuse.enable()` is active,
 * this pool backs allocations of `POOL_MIN_BYTES` (256 KiB) or more with
 * anonymous `mmap` regions and caches freed regions up to `pool_cap_bytes`
 * (LRU eviction via `munmap`). Using `mmap` directly instead of `malloc` keeps
 * the pool completely isolated from glibc's `brk` heap (so alternating with
 * plain NumPy does not pin glibc's heap top), handles arrays of any size
 * (including > 32 MiB like `hdiff`), and keeps `arr.flags.owndata == True` and
 * `arr.base is None` on every returned array. Each region gets a staggered
 * 512-byte offset inside an extra 4 KiB page to avoid Intel 1 MiB store-to-load
 * aliasing and L2-resident 256-byte stalls while staying 512-byte aligned
 * (issue 339). On Linux, non-pooled allocations >= 64 KiB (both sub-pool
 * 64-256 KiB arrays and cap-overflow fallbacks) use posix_memalign(512, size)
 * so glibc's 16-byte chunk header never puts consecutive MiB-multiple arrays
 * 16 bytes apart mod 1 MiB.
 */

#define POOL_MIN_BYTES ((size_t)256U * 1024U)
#define POOL_ALIGN_BYTES ((size_t)512U)
#define POOL_ALIGN_MIN_BYTES ((size_t)64U * 1024U)
#define POOL_DEFAULT_CAP_BYTES ((size_t)512U * 1024U * 1024U)
#define POOL_STAGGER_BYTES ((size_t)4096U)
#define POOL_STAGGER_SLOTS 8U
#define POOL_STAGGER_STEP ((size_t)512U)
#define POOL_SLACK_DENOM 4U
#define POOL_MAX_BLOCKS 512U
#define LIVE_INITIAL_CAP 256U
#define LIVE_TOMBSTONE ((void *)(uintptr_t)1)

#if !defined(_WIN32)

typedef struct {
    void *ptr;
    void *base;
    size_t mmap_size;
    size_t offset;
} pool_live_entry;

typedef struct {
    void *base;
    size_t mmap_size;
    size_t offset;
} pool_cached_block;

static size_t pool_page_size = 4096U;
static size_t pool_cap_bytes = POOL_DEFAULT_CAP_BYTES;
static int pool_caching = 0;
static int pool_installed = 0;
static PyObject *pool_capsule = NULL;
static PyObject *pool_prev_handler = NULL;

static pool_cached_block pool_cached[POOL_MAX_BLOCKS];
static size_t pool_cached_count = 0;
static size_t pool_cached_bytes = 0;
static size_t pool_live_bytes = 0;
static unsigned int pool_stagger = 0;

static pool_live_entry *pool_live = NULL;
static size_t pool_live_cap = 0;
static size_t pool_live_count = 0;
static size_t pool_live_used = 0;

static unsigned long long pool_stat_hits = 0;
static unsigned long long pool_stat_misses = 0;
static unsigned long long pool_stat_returned = 0;
static unsigned long long pool_stat_evicted = 0;
static size_t pool_stat_peak_bytes = 0;

static size_t
pool_hash_ptr(void *ptr)
{
    uint64_t x = (uint64_t)(uintptr_t)ptr;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (size_t)x;
}

static int
pool_live_rehash(size_t new_cap)
{
    pool_live_entry *fresh = (pool_live_entry *)calloc(new_cap, sizeof(pool_live_entry));
    if (fresh == NULL) {
        return 0;
    }
    size_t mask = new_cap - 1U;
    for (size_t i = 0; i < pool_live_cap; i++) {
        void *p = pool_live[i].ptr;
        if (p == NULL || p == LIVE_TOMBSTONE) {
            continue;
        }
        size_t slot = pool_hash_ptr(p) & mask;
        while (fresh[slot].ptr != NULL) {
            slot = (slot + 1U) & mask;
        }
        fresh[slot] = pool_live[i];
    }
    free(pool_live);
    pool_live = fresh;
    pool_live_cap = new_cap;
    pool_live_used = pool_live_count;
    return 1;
}

static int
pool_live_insert(void *ptr, void *base, size_t mmap_size, size_t offset)
{
    if (pool_live_cap == 0) {
        if (!pool_live_rehash(LIVE_INITIAL_CAP)) {
            return 0;
        }
    } else if ((pool_live_used + 1U) * 2U > pool_live_cap) {
        size_t new_cap = (pool_live_count * 4U >= pool_live_cap) ? (pool_live_cap * 2U) : pool_live_cap;
        if (!pool_live_rehash(new_cap)) {
            return 0;
        }
    }
    size_t mask = pool_live_cap - 1U;
    size_t slot = pool_hash_ptr(ptr) & mask;
    size_t first_tomb = pool_live_cap;
    while (pool_live[slot].ptr != NULL) {
        if (pool_live[slot].ptr == LIVE_TOMBSTONE && first_tomb == pool_live_cap) {
            first_tomb = slot;
        }
        slot = (slot + 1U) & mask;
    }
    if (first_tomb != pool_live_cap) {
        slot = first_tomb;
    } else {
        pool_live_used++;
    }
    pool_live[slot].ptr = ptr;
    pool_live[slot].base = base;
    pool_live[slot].mmap_size = mmap_size;
    pool_live[slot].offset = offset;
    pool_live_count++;
    return 1;
}

static int
pool_live_find(void *ptr, pool_live_entry *out, int remove)
{
    if (pool_live_cap == 0 || pool_live_count == 0) {
        return 0;
    }
    size_t mask = pool_live_cap - 1U;
    size_t slot = pool_hash_ptr(ptr) & mask;
    for (size_t probed = 0; probed < pool_live_cap; probed++) {
        void *p = pool_live[slot].ptr;
        if (p == NULL) {
            return 0;
        }
        if (p == ptr) {
            *out = pool_live[slot];
            if (remove) {
                pool_live[slot].ptr = LIVE_TOMBSTONE;
                pool_live_count--;
            }
            return 1;
        }
        slot = (slot + 1U) & mask;
    }
    return 0;
}

static void
pool_madvise_hugepage(void *ptr, size_t size)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    /* Match NumPy's default allocator (`alloc.c`): advise 2 MiB transparent huge pages
     * on the 2 MiB-aligned interior of allocations >= 4 MiB so overflow blocks do not
     * fall back to 4 KiB page faults on Linux systems with THP set to `madvise`. */
    const size_t huge = (size_t)2U * 1024U * 1024U;
    if (ptr == NULL || size < 2U * huge) {
        return;
    }
    uintptr_t start = ((uintptr_t)ptr + huge - 1U) & ~(uintptr_t)(huge - 1U);
    uintptr_t end = ((uintptr_t)ptr + size) & ~(uintptr_t)(huge - 1U);
    if (end > start) {
        (void)madvise((void *)start, (size_t)(end - start), MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)size;
#endif
}

static void *
pool_sys_malloc(size_t size)
{
#if defined(__linux__)
    /* On Linux/glibc, align allocations >= 64 KiB to 512 bytes so consecutive
     * MiB-multiple arrays never land +16 bytes apart mod 1 MiB (issue 339). */
    if (size >= POOL_ALIGN_MIN_BYTES) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, POOL_ALIGN_BYTES, size) != 0) {
            return NULL;
        }
        pool_madvise_hugepage(ptr, size);
        return ptr;
    }
#endif
    return malloc(size);
}

static void *
pool_alloc_internal(size_t size, int zeroed)
{
    if (size < POOL_MIN_BYTES) {
        return zeroed ? calloc(1U, size == 0 ? 1U : size) : malloc(size == 0 ? 1U : size);
    }
    size_t slack = size / POOL_SLACK_DENOM;
    size_t max_usable = (size <= SIZE_MAX - slack) ? (size + slack) : SIZE_MAX;

    pthread_mutex_lock(&pool_lock);
    Py_ssize_t best = -1;
    size_t best_usable = SIZE_MAX;
    /* Scan from MRU (end) to LRU (0) so hot cache lines are reused first. */
    for (Py_ssize_t i = (Py_ssize_t)pool_cached_count - 1; i >= 0; i--) {
        size_t usable = pool_cached[i].mmap_size - pool_cached[i].offset;
        if (usable >= size && usable <= max_usable) {
            if (usable == size) {
                best = i;
                break;
            }
            if (best < 0 || usable < best_usable) {
                best = i;
                best_usable = usable;
            }
        }
    }
    if (best >= 0) {
        pool_cached_block block = pool_cached[best];
        if ((size_t)best + 1U < pool_cached_count) {
            memmove(&pool_cached[best], &pool_cached[best + 1],
                    (pool_cached_count - (size_t)best - 1U) * sizeof(pool_cached_block));
        }
        pool_cached_count--;
        pool_cached_bytes -= block.mmap_size;
        void *ptr = (char *)block.base + block.offset;
        if (!pool_live_insert(ptr, block.base, block.mmap_size, block.offset)) {
            pthread_mutex_unlock(&pool_lock);
            munmap(block.base, block.mmap_size);
            return NULL;
        }
        pool_live_bytes += block.mmap_size;
        pool_stat_hits++;
        pthread_mutex_unlock(&pool_lock);
        if (zeroed) {
            memset(ptr, 0, size);
        }
        return ptr;
    }

    size_t page = pool_page_size;
    if (size > SIZE_MAX - POOL_STAGGER_BYTES - page) {
        pthread_mutex_unlock(&pool_lock);
        return NULL;
    }
    size_t mmap_size = (size + POOL_STAGGER_BYTES + page - 1U) & ~(page - 1U);

    /* Keep `pool_live_bytes + pool_cached_bytes <= pool_cap_bytes`. If live pooled
     * blocks already fill the cap, fall through to the system allocator instead of
     * mmap/munmap thrashing. When cached blocks of other sizes occupy the budget,
     * evict LRU cached blocks to make room for the new size. */
    if (!pool_caching || mmap_size > pool_cap_bytes || pool_live_bytes > pool_cap_bytes - mmap_size) {
        pthread_mutex_unlock(&pool_lock);
        if (zeroed) {
            void *fallback = calloc(1U, size);
            pool_madvise_hugepage(fallback, size);
            return fallback;
        }
        return pool_sys_malloc(size);
    }

    pool_cached_block evicted[POOL_MAX_BLOCKS];
    size_t evicted_count = 0;
    while (pool_cached_count > 0 && pool_live_bytes + pool_cached_bytes + mmap_size > pool_cap_bytes) {
        evicted[evicted_count++] = pool_cached[0];
        pool_cached_bytes -= pool_cached[0].mmap_size;
        pool_cached_count--;
        if (pool_cached_count > 0) {
            memmove(&pool_cached[0], &pool_cached[1], pool_cached_count * sizeof(pool_cached_block));
        }
        pool_stat_evicted++;
    }
    size_t offset = (size_t)(pool_stagger++ & (POOL_STAGGER_SLOTS - 1U)) * POOL_STAGGER_STEP;
    /* Reserve the budget before releasing the lock so concurrent allocations honor the cap. */
    pool_live_bytes += mmap_size;
    pool_stat_misses++;
    pthread_mutex_unlock(&pool_lock);

    for (size_t i = 0; i < evicted_count; i++) {
        munmap(evicted[i].base, evicted[i].mmap_size);
    }

    void *base = mmap(NULL, mmap_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        pthread_mutex_lock(&pool_lock);
        pool_live_bytes -= mmap_size;
        pthread_mutex_unlock(&pool_lock);
        return NULL;
    }
    pool_madvise_hugepage(base, mmap_size);
    void *ptr = (char *)base + offset;
    pthread_mutex_lock(&pool_lock);
    if (!pool_live_insert(ptr, base, mmap_size, offset)) {
        pool_live_bytes -= mmap_size;
        pthread_mutex_unlock(&pool_lock);
        munmap(base, mmap_size);
        return NULL;
    }
    pthread_mutex_unlock(&pool_lock);
    /* Anonymous mmap pages from the OS are already zero-filled, so `zeroed` needs no memset. */
    return ptr;
}

static void *
pool_malloc(void *ctx, size_t size)
{
    (void)ctx;
    if (size < POOL_MIN_BYTES) {
        return pool_sys_malloc(size);
    }
    return pool_alloc_internal(size, 0);
}

static void *
pool_calloc(void *ctx, size_t nelem, size_t elsize)
{
    (void)ctx;
    if (nelem != 0 && elsize > SIZE_MAX / nelem) {
        return NULL;
    }
    size_t size = nelem * elsize;
    if (size < POOL_MIN_BYTES) {
        return calloc(nelem, elsize);
    }
    return pool_alloc_internal(size, 1);
}

static void
pool_free(void *ctx, void *ptr, size_t size)
{
    (void)ctx;
    if (ptr == NULL) {
        return;
    }
    if (size > 0 && size < POOL_MIN_BYTES) {
        free(ptr);
        return;
    }
    pool_live_entry entry;
    pthread_mutex_lock(&pool_lock);
    int found = pool_live_find(ptr, &entry, 1);
    if (!found) {
        pthread_mutex_unlock(&pool_lock);
        free(ptr);
        return;
    }
    pool_live_bytes -= entry.mmap_size;
    if (!pool_caching || entry.mmap_size > pool_cap_bytes
        || pool_cached_count >= POOL_MAX_BLOCKS
        || pool_live_bytes + pool_cached_bytes + entry.mmap_size > pool_cap_bytes) {
        pthread_mutex_unlock(&pool_lock);
        munmap(entry.base, entry.mmap_size);
        return;
    }
    pool_cached[pool_cached_count].base = entry.base;
    pool_cached[pool_cached_count].mmap_size = entry.mmap_size;
    pool_cached[pool_cached_count].offset = entry.offset;
    pool_cached_count++;
    pool_cached_bytes += entry.mmap_size;
    pool_stat_returned++;
    if (pool_cached_bytes > pool_stat_peak_bytes) {
        pool_stat_peak_bytes = pool_cached_bytes;
    }
    pthread_mutex_unlock(&pool_lock);
}

static void *
pool_realloc(void *ctx, void *ptr, size_t new_size)
{
    if (ptr == NULL) {
        return pool_malloc(ctx, new_size);
    }
    if (new_size == 0) {
        pool_free(ctx, ptr, 0);
        return NULL;
    }
    pool_live_entry entry;
    pthread_mutex_lock(&pool_lock);
    int found = pool_live_find(ptr, &entry, 0);
    pthread_mutex_unlock(&pool_lock);
    if (!found) {
        return realloc(ptr, new_size);
    }
    size_t old_usable = entry.mmap_size - entry.offset;
    void *fresh = pool_malloc(ctx, new_size);
    if (fresh == NULL) {
        return NULL;
    }
    memcpy(fresh, ptr, old_usable < new_size ? old_usable : new_size);
    pool_free(ctx, ptr, 0);
    return fresh;
}

static void
pool_drain_locked_to(size_t max_bytes, pool_cached_block *evicted, size_t *evicted_count)
{
    size_t n = 0;
    while (pool_cached_count > 0 && pool_cached_bytes > max_bytes) {
        evicted[n++] = pool_cached[0];
        pool_cached_bytes -= pool_cached[0].mmap_size;
        pool_cached_count--;
        if (pool_cached_count > 0) {
            memmove(&pool_cached[0], &pool_cached[1], pool_cached_count * sizeof(pool_cached_block));
        }
        pool_stat_evicted++;
    }
    *evicted_count = n;
}

static PyDataMem_Handler pool_handler = {
    "hotkernels_lazy_pool",
    1,
    {NULL, pool_malloc, pool_calloc, pool_realloc, pool_free}
};

static PyObject *
fused_pool_enable(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    size_t cap = POOL_DEFAULT_CAP_BYTES;
    if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "pool_enable([cap_bytes])");
        return NULL;
    }
    if (nargs == 1 && args[0] != Py_None) {
        Py_ssize_t given = PyLong_AsSsize_t(args[0]);
        if (given == -1 && PyErr_Occurred()) {
            return NULL;
        }
        if (given < 0) {
            PyErr_SetString(PyExc_ValueError, "cap_bytes must be non-negative");
            return NULL;
        }
        cap = (size_t)given;
    }
    fused_register_atfork();
    pool_cached_block evicted[POOL_MAX_BLOCKS];
    size_t evicted_count = 0;
    pthread_mutex_lock(&pool_lock);
    pool_cap_bytes = cap;
    pool_caching = cap > 0 ? 1 : 0;
    size_t cached_limit = cap > pool_live_bytes ? cap - pool_live_bytes : 0;
    pool_drain_locked_to(cached_limit, evicted, &evicted_count);
    pthread_mutex_unlock(&pool_lock);
    for (size_t i = 0; i < evicted_count; i++) {
        munmap(evicted[i].base, evicted[i].mmap_size);
    }
    if (cap == 0) {
        if (pool_installed) {
            PyObject *prev = pool_prev_handler == Py_None ? NULL : pool_prev_handler;
            PyObject *cur = PyDataMem_SetHandler(prev);
            if (cur == NULL) {
                return NULL;
            }
            Py_DECREF(cur);
            Py_CLEAR(pool_prev_handler);
            pool_installed = 0;
        }
        Py_RETURN_FALSE;
    }
    if (!pool_installed) {
        PyObject *old = PyDataMem_SetHandler(pool_capsule);
        if (old == NULL) {
            return NULL;
        }
        pool_prev_handler = old;
        pool_installed = 1;
    }
    Py_RETURN_TRUE;
}

static PyObject *
fused_pool_disable(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    int keep_cached = 0;
    if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "pool_disable([keep_cached])");
        return NULL;
    }
    if (nargs == 1) {
        keep_cached = PyObject_IsTrue(args[0]);
        if (keep_cached < 0) {
            return NULL;
        }
    }
    if (pool_installed) {
        PyObject *prev = pool_prev_handler == Py_None ? NULL : pool_prev_handler;
        PyObject *cur = PyDataMem_SetHandler(prev);
        if (cur == NULL) {
            return NULL;
        }
        Py_DECREF(cur);
        Py_CLEAR(pool_prev_handler);
        pool_installed = 0;
    }
    if (!keep_cached) {
        pool_cached_block evicted[POOL_MAX_BLOCKS];
        size_t evicted_count = 0;
        pthread_mutex_lock(&pool_lock);
        pool_caching = 0;
        for (size_t i = 0; i < pool_cached_count; i++) {
            evicted[i] = pool_cached[i];
        }
        evicted_count = pool_cached_count;
        pool_cached_count = 0;
        pool_cached_bytes = 0;
        pthread_mutex_unlock(&pool_lock);
        for (size_t i = 0; i < evicted_count; i++) {
            munmap(evicted[i].base, evicted[i].mmap_size);
        }
    }
    Py_RETURN_NONE;
}

static PyObject *
fused_pool_clear(PyObject *module, PyObject *unused)
{
    (void)module;
    (void)unused;
    pool_cached_block evicted[POOL_MAX_BLOCKS];
    size_t evicted_count = 0;
    pthread_mutex_lock(&pool_lock);
    if (!pool_installed) {
        pool_caching = 0;
    }
    for (size_t i = 0; i < pool_cached_count; i++) {
        evicted[i] = pool_cached[i];
    }
    evicted_count = pool_cached_count;
    pool_cached_count = 0;
    pool_cached_bytes = 0;
    pthread_mutex_unlock(&pool_lock);
    for (size_t i = 0; i < evicted_count; i++) {
        munmap(evicted[i].base, evicted[i].mmap_size);
    }
    Py_RETURN_NONE;
}

static PyObject *
fused_pool_stats(PyObject *module, PyObject *unused)
{
    (void)module;
    (void)unused;
    pthread_mutex_lock(&pool_lock);
    unsigned long long hits = pool_stat_hits;
    unsigned long long misses = pool_stat_misses;
    unsigned long long returned = pool_stat_returned;
    unsigned long long evicted = pool_stat_evicted;
    size_t cached_bytes = pool_cached_bytes;
    size_t cached_blocks = pool_cached_count;
    size_t peak_bytes = pool_stat_peak_bytes;
    size_t live_blocks = pool_live_count;
    size_t cap_bytes = pool_cap_bytes;
    int caching = pool_caching;
    int active = pool_installed;
    pthread_mutex_unlock(&pool_lock);
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:n,s:n,s:n,s:n,s:n,s:O,s:O}",
        "hits", hits, "misses", misses, "returned", returned, "evicted", evicted,
        "cached_bytes", (Py_ssize_t)cached_bytes, "cached_blocks", (Py_ssize_t)cached_blocks,
        "peak_bytes", (Py_ssize_t)peak_bytes, "live_blocks", (Py_ssize_t)live_blocks,
        "cap_bytes", (Py_ssize_t)cap_bytes,
        "active", active ? Py_True : Py_False, "caching", caching ? Py_True : Py_False);
}

static PyObject *
fused_pool_reset_stats(PyObject *module, PyObject *unused)
{
    (void)module;
    (void)unused;
    pthread_mutex_lock(&pool_lock);
    pool_stat_hits = 0;
    pool_stat_misses = 0;
    pool_stat_returned = 0;
    pool_stat_evicted = 0;
    pool_stat_peak_bytes = pool_cached_bytes;
    pthread_mutex_unlock(&pool_lock);
    Py_RETURN_NONE;
}

#else

static PyObject *
fused_pool_enable(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module; (void)args; (void)nargs;
    Py_RETURN_FALSE;
}

static PyObject *
fused_pool_disable(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module; (void)args; (void)nargs;
    Py_RETURN_NONE;
}

static PyObject *
fused_pool_clear(PyObject *module, PyObject *unused)
{
    (void)module; (void)unused;
    Py_RETURN_NONE;
}

static PyObject *
fused_pool_stats(PyObject *module, PyObject *unused)
{
    (void)module; (void)unused;
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:n,s:n,s:n,s:n,s:n,s:O,s:O}",
        "hits", 0ULL, "misses", 0ULL, "returned", 0ULL, "evicted", 0ULL,
        "cached_bytes", (Py_ssize_t)0, "cached_blocks", (Py_ssize_t)0,
        "peak_bytes", (Py_ssize_t)0, "live_blocks", (Py_ssize_t)0,
        "cap_bytes", (Py_ssize_t)0, "active", Py_False, "caching", Py_False);
}

static PyObject *
fused_pool_reset_stats(PyObject *module, PyObject *unused)
{
    (void)module; (void)unused;
    Py_RETURN_NONE;
}

#endif

static PyObject *
fused_kernel_ptr(PyObject *module, PyObject *arg)
{
    (void)module;
    long index = PyLong_AsLong(arg);
    if (index == -1 && PyErr_Occurred()) {
        return NULL;
    }
    if (index < 0 || index >= KERNEL_COUNT) {
        PyErr_SetString(PyExc_ValueError, "no such fused kernel index");
        return NULL;
    }
    return PyCapsule_New((void *)(uintptr_t)KERNELS[index].function, "hotkernels_fused_fn", NULL);
}

/* C-callable wrapper for executing a `compiled_program` without Python tuple overhead.
 *
 * Args:
 *   cp_ptr: Pointer extracted from a `"hotkernels_fused_program"` capsule.
 *   op_descs_ptr: Array of `raw_op_desc` with length `cp->arrays + 1 + cp->numbers_given`
 *     (`op_descs[cp->arrays]` unused; scalars start at `cp->arrays + 1`).
 *   n_op_descs: Length of `op_descs_ptr` for bounds checking.
 *   out_desc_ptr: Pointer to `raw_op_desc` describing the destination array.
 *   block: Block length (multiple of `BLOCK`).
 *   watched: Bitmask of watched `FE_*` flags.
 *   out_flags: Optional output pointer receiving `fault.raised`.
 *
 * Returns:
 *   1 on clean execution, 0 if declined or watched FP flag fired, -1 on error. */
static int
fused_exec_compiled_c(void *cp_ptr, const void *op_descs_ptr, int n_op_descs,
                      const void *out_desc_ptr, npy_intp block, long watched,
                      unsigned int *out_flags)
{
    if (out_flags != NULL) {
        *out_flags = 0;
    }
    if (cp_ptr == NULL || op_descs_ptr == NULL || out_desc_ptr == NULL) {
        return 0;
    }
    compiled_program *cp = (compiled_program *)cp_ptr;
    if (n_op_descs < cp->arrays + 1 + cp->numbers_given || block < BLOCK || block % BLOCK) {
        return 0;
    }
    const raw_op_desc *op_descs = (const raw_op_desc *)op_descs_ptr;
    const raw_op_desc *out_desc = (const raw_op_desc *)out_desc_ptr;
    fault_info fault;
    int dimensions = 0, order[MOST_DIMENSIONS] = {0};
    int rc = exec_program_raw(cp, cp->steps, cp->step_count, cp->arrays, cp->numbers_given,
                              cp->buffers, cp->is_f32, cp->has_inexact, op_descs, out_desc, block, watched,
                              &fault, &dimensions, order);
    if (rc < 0) {
        return -1;
    }
    if (rc == 0) {
        return 0;
    }
    if (out_flags != NULL) {
        *out_flags = (unsigned int)fault.raised;
    }
    if (fault.raised & (int)watched) {
        return 0;
    }
    return 1;
}

static PyObject *
fused_exec_compiled_ptr(PyObject *module, PyObject *Py_UNUSED(ignored))
{
    (void)module;
    return PyCapsule_New((void *)(uintptr_t)fused_exec_compiled_c,
                         "hotkernels_fused_exec_compiled", NULL);
}

/* ---- Python wrappers for bitpacked boolean mask kernels (issue 594) ---- */

#define BM_GIL_THRESHOLD ((size_t)32768U)

static int
bm_check_words(PyObject *obj, size_t n, const uint64_t **out_ptr)
{
    if (!PyArray_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "bitmask words must be an ndarray");
        return -1;
    }
    PyArrayObject *arr = (PyArrayObject *)obj;
    if (PyArray_TYPE(arr) != NPY_UINT64 || PyArray_NDIM(arr) != 1 || !PyArray_IS_C_CONTIGUOUS(arr)) {
        PyErr_SetString(PyExc_ValueError, "bitmask words must be a 1D C-contiguous uint64 array");
        return -1;
    }
    size_t expected = bm_word_count(n);
    if ((size_t)PyArray_SIZE(arr) != expected) {
        PyErr_Format(PyExc_ValueError, "bitmask words length %zd != expected %zu for n=%zu",
                     PyArray_SIZE(arr), expected, n);
        return -1;
    }
    *out_ptr = (const uint64_t *)PyArray_DATA(arr);
    return 0;
}

static PyArrayObject *
bm_alloc_words(size_t n)
{
    npy_intp dim = (npy_intp)bm_word_count(n);
    return (PyArrayObject *)PyArray_SimpleNew(1, &dim, NPY_UINT64);
}

static int
bm_dtype_code(PyArrayObject *arr)
{
    switch (PyArray_TYPE(arr)) {
    case NPY_DOUBLE: return BM_DT_F64;
    case NPY_FLOAT:  return BM_DT_F32;
    case NPY_INT64:  return BM_DT_I64;
    case NPY_INT32:  return BM_DT_I32;
    default:         return -1;
    }
}

static int
bm_scalar_bits(PyObject *obj, int type_num, void *out)
{
    switch (type_num) {
    case NPY_DOUBLE: {
        double v = PyFloat_AsDouble(obj);
        if (v == -1.0 && PyErr_Occurred()) return -1;
        memcpy(out, &v, sizeof(v));
        return 0;
    }
    case NPY_FLOAT: {
        double dv = PyFloat_AsDouble(obj);
        if (dv == -1.0 && PyErr_Occurred()) return -1;
        float v = (float)dv;
        memcpy(out, &v, sizeof(v));
        return 0;
    }
    case NPY_INT64: {
        long long lv = PyLong_AsLongLong(obj);
        if (lv == -1 && PyErr_Occurred()) return -1;
        int64_t v = (int64_t)lv;
        memcpy(out, &v, sizeof(v));
        return 0;
    }
    case NPY_INT32: {
        long lv = PyLong_AsLong(obj);
        if (lv == -1 && PyErr_Occurred()) return -1;
        int32_t v = (int32_t)lv;
        memcpy(out, &v, sizeof(v));
        return 0;
    }
    default:
        PyErr_SetString(PyExc_TypeError, "unsupported scalar dtype for bitmask kernel");
        return -1;
    }
}

static PyObject *
py_bitmask_pack(PyObject *module, PyObject *arg)
{
    (void)module;
    if (!PyArray_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "bitmask_pack expects a bool ndarray");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)arg;
    if (PyArray_TYPE(arr) != NPY_BOOL || !PyArray_IS_C_CONTIGUOUS(arr)) {
        PyErr_SetString(PyExc_ValueError, "bitmask_pack expects a C-contiguous bool ndarray");
        return NULL;
    }
    size_t n = (size_t)PyArray_SIZE(arr);
    PyArrayObject *out = bm_alloc_words(n);
    if (out == NULL) return NULL;
    const uint8_t *src = (const uint8_t *)PyArray_DATA(arr);
    uint64_t *dst = (uint64_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        bm_pack(src, dst, n);
        Py_END_ALLOW_THREADS
    } else {
        bm_pack(src, dst, n);
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_unpack(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "bitmask_unpack(words, n)");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[1]);
    if (sn < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    size_t n = (size_t)sn;
    const uint64_t *src = NULL;
    if (bm_check_words(args[0], n, &src) < 0) return NULL;
    npy_intp dim = sn;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &dim, NPY_BOOL);
    if (out == NULL) return NULL;
    uint8_t *dst = (uint8_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        bm_unpack(src, dst, n);
        Py_END_ALLOW_THREADS
    } else {
        bm_unpack(src, dst, n);
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_cmp_scalar(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "bitmask_cmp_scalar(arr, op, scalar)");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "arr must be an ndarray");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    int dt = bm_dtype_code(arr);
    if (dt < 0 || !PyArray_IS_C_CONTIGUOUS(arr)) {
        Py_RETURN_NONE;
    }
    long op = PyLong_AsLong(args[1]);
    if (op < 0 || op > 5) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid comparison op");
        return NULL;
    }
    uint8_t sbuf[8];
    if (bm_scalar_bits(args[2], PyArray_TYPE(arr), sbuf) < 0) return NULL;
    size_t n = (size_t)PyArray_SIZE(arr);
    PyArrayObject *out = bm_alloc_words(n);
    if (out == NULL) return NULL;
    const void *src = PyArray_DATA(arr);
    uint64_t *dst = (uint64_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        if (dt == BM_DT_F64) { double c; memcpy(&c, sbuf, 8); bm_cmp_scalar_f64((const double *)src, dst, n, (int)op, c); }
        else if (dt == BM_DT_F32) { float c; memcpy(&c, sbuf, 4); bm_cmp_scalar_f32((const float *)src, dst, n, (int)op, c); }
        else if (dt == BM_DT_I64) { int64_t c; memcpy(&c, sbuf, 8); bm_cmp_scalar_i64((const int64_t *)src, dst, n, (int)op, c); }
        else { int32_t c; memcpy(&c, sbuf, 4); bm_cmp_scalar_i32((const int32_t *)src, dst, n, (int)op, c); }
        Py_END_ALLOW_THREADS
    } else {
        if (dt == BM_DT_F64) { double c; memcpy(&c, sbuf, 8); bm_cmp_scalar_f64((const double *)src, dst, n, (int)op, c); }
        else if (dt == BM_DT_F32) { float c; memcpy(&c, sbuf, 4); bm_cmp_scalar_f32((const float *)src, dst, n, (int)op, c); }
        else if (dt == BM_DT_I64) { int64_t c; memcpy(&c, sbuf, 8); bm_cmp_scalar_i64((const int64_t *)src, dst, n, (int)op, c); }
        else { int32_t c; memcpy(&c, sbuf, 4); bm_cmp_scalar_i32((const int32_t *)src, dst, n, (int)op, c); }
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_cmp_array(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "bitmask_cmp_array(a, b, op)");
        return NULL;
    }
    if (!PyArray_Check(args[0]) || !PyArray_Check(args[1])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *a = (PyArrayObject *)args[0];
    PyArrayObject *b = (PyArrayObject *)args[1];
    int dt = bm_dtype_code(a);
    if (dt < 0 || PyArray_TYPE(a) != PyArray_TYPE(b) || !PyArray_IS_C_CONTIGUOUS(a)
        || !PyArray_IS_C_CONTIGUOUS(b) || PyArray_SIZE(a) != PyArray_SIZE(b)) {
        Py_RETURN_NONE;
    }
    long op = PyLong_AsLong(args[2]);
    if (op < 0 || op > 5) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid comparison op");
        return NULL;
    }
    size_t n = (size_t)PyArray_SIZE(a);
    PyArrayObject *out = bm_alloc_words(n);
    if (out == NULL) return NULL;
    const void *pa = PyArray_DATA(a);
    const void *pb = PyArray_DATA(b);
    uint64_t *dst = (uint64_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        if (dt == BM_DT_F64) bm_cmp_array_f64((const double *)pa, (const double *)pb, dst, n, (int)op);
        else if (dt == BM_DT_F32) bm_cmp_array_f32((const float *)pa, (const float *)pb, dst, n, (int)op);
        else if (dt == BM_DT_I64) bm_cmp_array_i64((const int64_t *)pa, (const int64_t *)pb, dst, n, (int)op);
        else bm_cmp_array_i32((const int32_t *)pa, (const int32_t *)pb, dst, n, (int)op);
        Py_END_ALLOW_THREADS
    } else {
        if (dt == BM_DT_F64) bm_cmp_array_f64((const double *)pa, (const double *)pb, dst, n, (int)op);
        else if (dt == BM_DT_F32) bm_cmp_array_f32((const float *)pa, (const float *)pb, dst, n, (int)op);
        else if (dt == BM_DT_I64) bm_cmp_array_i64((const int64_t *)pa, (const int64_t *)pb, dst, n, (int)op);
        else bm_cmp_array_i32((const int32_t *)pa, (const int32_t *)pb, dst, n, (int)op);
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_cmp_range(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "bitmask_cmp_range(arr, op1, c1, op2, c2, combine)");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    int dt = bm_dtype_code(arr);
    if (dt < 0 || !PyArray_IS_C_CONTIGUOUS(arr)) {
        Py_RETURN_NONE;
    }
    long op1 = PyLong_AsLong(args[1]);
    long op2 = PyLong_AsLong(args[3]);
    long comb = PyLong_AsLong(args[5]);
    if (op1 < 0 || op1 > 5 || op2 < 0 || op2 > 5 || comb < 0 || comb > 2) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid range comparison code");
        return NULL;
    }
    uint8_t s1[8], s2[8];
    if (bm_scalar_bits(args[2], PyArray_TYPE(arr), s1) < 0) return NULL;
    if (bm_scalar_bits(args[4], PyArray_TYPE(arr), s2) < 0) return NULL;
    size_t n = (size_t)PyArray_SIZE(arr);
    PyArrayObject *out = bm_alloc_words(n);
    if (out == NULL) return NULL;
    const void *src = PyArray_DATA(arr);
    uint64_t *dst = (uint64_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        if (dt == BM_DT_F64) { double c1, c2; memcpy(&c1, s1, 8); memcpy(&c2, s2, 8); bm_cmp_range_f64((const double *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
        else if (dt == BM_DT_F32) { float c1, c2; memcpy(&c1, s1, 4); memcpy(&c2, s2, 4); bm_cmp_range_f32((const float *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
        else if (dt == BM_DT_I64) { int64_t c1, c2; memcpy(&c1, s1, 8); memcpy(&c2, s2, 8); bm_cmp_range_i64((const int64_t *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
        else { int32_t c1, c2; memcpy(&c1, s1, 4); memcpy(&c2, s2, 4); bm_cmp_range_i32((const int32_t *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
        Py_END_ALLOW_THREADS
    } else {
        if (dt == BM_DT_F64) { double c1, c2; memcpy(&c1, s1, 8); memcpy(&c2, s2, 8); bm_cmp_range_f64((const double *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
        else if (dt == BM_DT_F32) { float c1, c2; memcpy(&c1, s1, 4); memcpy(&c2, s2, 4); bm_cmp_range_f32((const float *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
        else if (dt == BM_DT_I64) { int64_t c1, c2; memcpy(&c1, s1, 8); memcpy(&c2, s2, 8); bm_cmp_range_i64((const int64_t *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
        else { int32_t c1, c2; memcpy(&c1, s1, 4); memcpy(&c2, s2, 4); bm_cmp_range_i32((const int32_t *)src, dst, n, (int)op1, c1, (int)op2, c2, (int)comb); }
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_unary_pred(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "bitmask_unary_pred(arr, pred)");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    int tnum = PyArray_TYPE(arr);
    if ((tnum != NPY_DOUBLE && tnum != NPY_FLOAT) || !PyArray_IS_C_CONTIGUOUS(arr)) {
        Py_RETURN_NONE;
    }
    long pred = PyLong_AsLong(args[1]);
    if (pred < 0 || pred > 2) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid predicate code");
        return NULL;
    }
    size_t n = (size_t)PyArray_SIZE(arr);
    PyArrayObject *out = bm_alloc_words(n);
    if (out == NULL) return NULL;
    const void *src = PyArray_DATA(arr);
    uint64_t *dst = (uint64_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        if (tnum == NPY_DOUBLE) bm_unary_pred_f64((const double *)src, dst, n, (int)pred);
        else bm_unary_pred_f32((const float *)src, dst, n, (int)pred);
        Py_END_ALLOW_THREADS
    } else {
        if (tnum == NPY_DOUBLE) bm_unary_pred_f64((const double *)src, dst, n, (int)pred);
        else bm_unary_pred_f32((const float *)src, dst, n, (int)pred);
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_binop(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs < 4 || nargs > 5) {
        PyErr_SetString(PyExc_TypeError, "bitmask_binop(w1, w2, op, n[, out])");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[3]);
    if (sn < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    size_t n = (size_t)sn;
    const uint64_t *a = NULL, *b = NULL;
    if (bm_check_words(args[0], n, &a) < 0 || bm_check_words(args[1], n, &b) < 0) return NULL;
    long op = PyLong_AsLong(args[2]);
    if (op < 0 || op > 2) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid binop code");
        return NULL;
    }
    PyArrayObject *out = NULL;
    if (nargs == 5 && args[4] != Py_None) {
        const uint64_t *chk = NULL;
        if (bm_check_words(args[4], n, &chk) < 0) return NULL;
        out = (PyArrayObject *)Py_NewRef(args[4]);
    } else {
        out = bm_alloc_words(n);
        if (out == NULL) return NULL;
    }
    uint64_t *dst = (uint64_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        bm_binop(a, b, dst, n, (int)op);
        Py_END_ALLOW_THREADS
    } else {
        bm_binop(a, b, dst, n, (int)op);
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_not(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs < 2 || nargs > 3) {
        PyErr_SetString(PyExc_TypeError, "bitmask_not(w, n[, out])");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[1]);
    if (sn < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    size_t n = (size_t)sn;
    const uint64_t *src = NULL;
    if (bm_check_words(args[0], n, &src) < 0) return NULL;
    PyArrayObject *out = NULL;
    if (nargs == 3 && args[2] != Py_None) {
        const uint64_t *chk = NULL;
        if (bm_check_words(args[2], n, &chk) < 0) return NULL;
        out = (PyArrayObject *)Py_NewRef(args[2]);
    } else {
        out = bm_alloc_words(n);
        if (out == NULL) return NULL;
    }
    uint64_t *dst = (uint64_t *)PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        bm_not(src, dst, n);
        Py_END_ALLOW_THREADS
    } else {
        bm_not(src, dst, n);
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_any(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "bitmask_any(words, n)");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[1]);
    if (sn < 0) return NULL;
    size_t n = (size_t)sn;
    const uint64_t *src = NULL;
    if (bm_check_words(args[0], n, &src) < 0) return NULL;
    int res;
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        res = bm_any(src, n);
        Py_END_ALLOW_THREADS
    } else {
        res = bm_any(src, n);
    }
    return PyBool_FromLong(res);
}

static PyObject *
py_bitmask_all(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "bitmask_all(words, n)");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[1]);
    if (sn < 0) return NULL;
    size_t n = (size_t)sn;
    const uint64_t *src = NULL;
    if (bm_check_words(args[0], n, &src) < 0) return NULL;
    int res;
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        res = bm_all(src, n);
        Py_END_ALLOW_THREADS
    } else {
        res = bm_all(src, n);
    }
    return PyBool_FromLong(res);
}

static PyObject *
py_bitmask_count(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "bitmask_count(words, n)");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[1]);
    if (sn < 0) return NULL;
    size_t n = (size_t)sn;
    const uint64_t *src = NULL;
    if (bm_check_words(args[0], n, &src) < 0) return NULL;
    size_t res;
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        res = bm_count(src, n);
        Py_END_ALLOW_THREADS
    } else {
        res = bm_count(src, n);
    }
    return PyLong_FromSize_t(res);
}

static PyObject *
py_bitmask_nonzero(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "bitmask_nonzero(words, n)");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[1]);
    if (sn < 0) return NULL;
    size_t n = (size_t)sn;
    const uint64_t *src = NULL;
    if (bm_check_words(args[0], n, &src) < 0) return NULL;
    size_t cnt;
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        cnt = bm_count(src, n);
        Py_END_ALLOW_THREADS
    } else {
        cnt = bm_count(src, n);
    }
    npy_intp dim = (npy_intp)cnt;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &dim, NPY_INT64);
    if (out == NULL) return NULL;
    if (cnt > 0) {
        int64_t *dst = (int64_t *)PyArray_DATA(out);
        if (n >= BM_GIL_THRESHOLD) {
            Py_BEGIN_ALLOW_THREADS
            bm_nonzero(src, dst, n, cnt);
            Py_END_ALLOW_THREADS
        } else {
            bm_nonzero(src, dst, n, cnt);
        }
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_compress(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "bitmask_compress(data, words, n)");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *data = (PyArrayObject *)args[0];
    Py_ssize_t sn = PyLong_AsSsize_t(args[2]);
    if (sn < 0) return NULL;
    size_t n = (size_t)sn;
    if (!PyArray_IS_C_CONTIGUOUS(data) || (size_t)PyArray_SIZE(data) != n) {
        Py_RETURN_NONE;
    }
    size_t itemsize = (size_t)PyArray_ITEMSIZE(data);
    int tnum = PyArray_TYPE(data);
    if (tnum != NPY_DOUBLE && tnum != NPY_FLOAT && tnum != NPY_INT64 && tnum != NPY_INT32
        && tnum != NPY_CDOUBLE && tnum != NPY_UINT8 && tnum != NPY_BOOL) {
        Py_RETURN_NONE;
    }
    const uint64_t *mask = NULL;
    if (bm_check_words(args[1], n, &mask) < 0) return NULL;
    size_t cnt;
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        cnt = bm_count(mask, n);
        Py_END_ALLOW_THREADS
    } else {
        cnt = bm_count(mask, n);
    }
    npy_intp dim = (npy_intp)cnt;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &dim, tnum);
    if (out == NULL) return NULL;
    if (cnt > 0) {
        const void *src = PyArray_DATA(data);
        void *dst = PyArray_DATA(out);
        if (n >= BM_GIL_THRESHOLD) {
            Py_BEGIN_ALLOW_THREADS
            bm_compress(src, mask, dst, n, itemsize);
            Py_END_ALLOW_THREADS
        } else {
            bm_compress(src, mask, dst, n, itemsize);
        }
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_where(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "bitmask_where(words, a, b, n, dtype)");
        return NULL;
    }
    Py_ssize_t sn = PyLong_AsSsize_t(args[3]);
    if (sn < 0) return NULL;
    size_t n = (size_t)sn;
    const uint64_t *mask = NULL;
    if (bm_check_words(args[0], n, &mask) < 0) return NULL;
    PyArray_Descr *descr = NULL;
    if (!PyArray_DescrConverter(args[4], &descr)) return NULL;
    int tnum = descr->type_num;
    size_t itemsize = (size_t)PyDataType_ELSIZE(descr);
    Py_DECREF(descr);
    if (tnum != NPY_DOUBLE && tnum != NPY_FLOAT && tnum != NPY_INT64 && tnum != NPY_INT32) {
        Py_RETURN_NONE;
    }
    uint8_t abuf[8] = {0}, bbuf[8] = {0};
    const void *ap = NULL, *bp = NULL;
    int a_sc = 0, b_sc = 0;
    if (PyArray_Check(args[1]) && PyArray_NDIM((PyArrayObject *)args[1]) > 0) {
        PyArrayObject *aa = (PyArrayObject *)args[1];
        if (PyArray_TYPE(aa) != tnum || !PyArray_IS_C_CONTIGUOUS(aa) || (size_t)PyArray_SIZE(aa) != n) {
            Py_RETURN_NONE;
        }
        ap = PyArray_DATA(aa);
    } else {
        if (bm_scalar_bits(args[1], tnum, abuf) < 0) return NULL;
        ap = abuf;
        a_sc = 1;
    }
    if (PyArray_Check(args[2]) && PyArray_NDIM((PyArrayObject *)args[2]) > 0) {
        PyArrayObject *bb = (PyArrayObject *)args[2];
        if (PyArray_TYPE(bb) != tnum || !PyArray_IS_C_CONTIGUOUS(bb) || (size_t)PyArray_SIZE(bb) != n) {
            Py_RETURN_NONE;
        }
        bp = PyArray_DATA(bb);
    } else {
        if (bm_scalar_bits(args[2], tnum, bbuf) < 0) return NULL;
        bp = bbuf;
        b_sc = 1;
    }
    npy_intp dim = sn;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &dim, tnum);
    if (out == NULL) return NULL;
    void *dst = PyArray_DATA(out);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        bm_where(mask, ap, a_sc, bp, b_sc, dst, n, itemsize);
        Py_END_ALLOW_THREADS
    } else {
        bm_where(mask, ap, a_sc, bp, b_sc, dst, n, itemsize);
    }
    return (PyObject *)out;
}

static PyObject *
py_bitmask_maskfill(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "bitmask_maskfill(target, words, val, n)");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        Py_RETURN_FALSE;
    }
    PyArrayObject *target = (PyArrayObject *)args[0];
    Py_ssize_t sn = PyLong_AsSsize_t(args[3]);
    if (sn < 0) return NULL;
    size_t n = (size_t)sn;
    int tnum = PyArray_TYPE(target);
    if ((tnum != NPY_DOUBLE && tnum != NPY_FLOAT && tnum != NPY_INT64 && tnum != NPY_INT32)
        || !PyArray_IS_C_CONTIGUOUS(target) || !PyArray_ISWRITEABLE(target)
        || (size_t)PyArray_SIZE(target) != n) {
        Py_RETURN_FALSE;
    }
    const uint64_t *mask = NULL;
    if (bm_check_words(args[1], n, &mask) < 0) return NULL;
    size_t itemsize = (size_t)PyArray_ITEMSIZE(target);
    uint8_t vbuf[8] = {0};
    const void *vp = NULL;
    int mode = BM_VAL_SCALAR;
    if (PyArray_Check(args[2]) && PyArray_NDIM((PyArrayObject *)args[2]) > 0) {
        PyArrayObject *va = (PyArrayObject *)args[2];
        if (PyArray_TYPE(va) != tnum || !PyArray_IS_C_CONTIGUOUS(va) || PyArray_DATA(va) == PyArray_DATA(target)) {
            Py_RETURN_FALSE;
        }
        size_t vsz = (size_t)PyArray_SIZE(va);
        if (vsz == n) {
            mode = BM_VAL_FULL;
        } else {
            size_t cnt = bm_count(mask, n);
            if (vsz == cnt) {
                mode = BM_VAL_COMPRESSED;
            } else {
                Py_RETURN_FALSE;
            }
        }
        vp = PyArray_DATA(va);
    } else {
        if (bm_scalar_bits(args[2], tnum, vbuf) < 0) return NULL;
        vp = vbuf;
        mode = BM_VAL_SCALAR;
    }
    void *dst = PyArray_DATA(target);
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        bm_maskfill(dst, mask, vp, mode, n, itemsize);
        Py_END_ALLOW_THREADS
    } else {
        bm_maskfill(dst, mask, vp, mode, n, itemsize);
    }
    Py_RETURN_TRUE;
}

/* Python bindings for pure C11/SIMD symbolic array kernels (`_symbolic.c`). */

static PyObject *
py_symbolic_arange_binop(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "symbolic_arange_binop(arr, start, step, op, reverse) expects 5 args");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    if (!PyArray_IS_C_CONTIGUOUS(arr)) {
        Py_RETURN_NONE;
    }
    int op = (int)PyLong_AsLong(args[3]);
    int reverse = (int)PyLong_AsLong(args[4]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    int typenum = PyArray_TYPE(arr);
    size_t n = (size_t)PyArray_SIZE(arr);
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(PyArray_NDIM(arr), PyArray_DIMS(arr), typenum);
    if (out == NULL) {
        return NULL;
    }
    if (typenum == NPY_DOUBLE) {
        double start = PyFloat_AsDouble(args[1]);
        double step = PyFloat_AsDouble(args[2]);
        if (PyErr_Occurred()) {
            Py_DECREF(out);
            return NULL;
        }
        int flags = 0;
        Py_BEGIN_ALLOW_THREADS
        flags = sym_arange_binop_f64((const double *)PyArray_DATA(arr), start, step, op, reverse,
                                     (double *)PyArray_DATA(out), n);
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(Ni)", out, flags);
    }
    if (typenum == NPY_INT64 && op != SYM_OP_DIV) {
        long long start = PyLong_AsLongLong(args[1]);
        long long step = PyLong_AsLongLong(args[2]);
        if (PyErr_Occurred()) {
            Py_DECREF(out);
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        sym_arange_binop_i64((const int64_t *)PyArray_DATA(arr), (int64_t)start, (int64_t)step,
                             op, reverse, (int64_t *)PyArray_DATA(out), n);
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(Ni)", out, 0);
    }
    if (typenum == NPY_INT32 && op != SYM_OP_DIV) {
        long start = PyLong_AsLong(args[1]);
        long step = PyLong_AsLong(args[2]);
        if (PyErr_Occurred()) {
            Py_DECREF(out);
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        sym_arange_binop_i32((const int32_t *)PyArray_DATA(arr), (int32_t)start, (int32_t)step,
                             op, reverse, (int32_t *)PyArray_DATA(out), n);
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(Ni)", out, 0);
    }
    Py_DECREF(out);
    Py_RETURN_NONE;
}

static PyObject *
py_symbolic_arange_affine(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "symbolic_arange_affine(arr, start, step, scale, offset, op) expects 6 args");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    if (!PyArray_IS_C_CONTIGUOUS(arr) || PyArray_TYPE(arr) != NPY_DOUBLE) {
        Py_RETURN_NONE;
    }
    double start = PyFloat_AsDouble(args[1]);
    double step = PyFloat_AsDouble(args[2]);
    double scale = PyFloat_AsDouble(args[3]);
    double offset = PyFloat_AsDouble(args[4]);
    int op = (int)PyLong_AsLong(args[5]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    size_t n = (size_t)PyArray_SIZE(arr);
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(PyArray_NDIM(arr), PyArray_DIMS(arr), NPY_DOUBLE);
    if (out == NULL) {
        return NULL;
    }
    int flags = 0;
    Py_BEGIN_ALLOW_THREADS
    flags = sym_arange_affine_f64((const double *)PyArray_DATA(arr), start, step, scale, offset,
                                  op, (double *)PyArray_DATA(out), n);
    Py_END_ALLOW_THREADS
    return Py_BuildValue("(Ni)", out, flags);
}

static PyObject *
py_symbolic_arange_cmp_bitmask(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "symbolic_arange_cmp_bitmask(arr, start, step, cmp_op, reverse) expects 5 args");
        return NULL;
    }
    if (!PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    if (!PyArray_IS_C_CONTIGUOUS(arr)) {
        Py_RETURN_NONE;
    }
    int cmp_op = (int)PyLong_AsLong(args[3]);
    int reverse = (int)PyLong_AsLong(args[4]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    int typenum = PyArray_TYPE(arr);
    size_t n = (size_t)PyArray_SIZE(arr);
    npy_intp nwords = (npy_intp)((n + 63) / 64);
    PyArrayObject *words = (PyArrayObject *)PyArray_SimpleNew(1, &nwords, NPY_UINT64);
    if (words == NULL) {
        return NULL;
    }
    if (typenum == NPY_DOUBLE) {
        double start = PyFloat_AsDouble(args[1]);
        double step = PyFloat_AsDouble(args[2]);
        if (PyErr_Occurred()) {
            Py_DECREF(words);
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        sym_arange_cmp_bitmask_f64((const double *)PyArray_DATA(arr), start, step, cmp_op, reverse,
                                   (uint64_t *)PyArray_DATA(words), n);
        Py_END_ALLOW_THREADS
        return (PyObject *)words;
    }
    if (typenum == NPY_INT64) {
        long long start = PyLong_AsLongLong(args[1]);
        long long step = PyLong_AsLongLong(args[2]);
        if (PyErr_Occurred()) {
            Py_DECREF(words);
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        sym_arange_cmp_bitmask_i64((const int64_t *)PyArray_DATA(arr), (int64_t)start, (int64_t)step,
                                   cmp_op, reverse, (uint64_t *)PyArray_DATA(words), n);
        Py_END_ALLOW_THREADS
        return (PyObject *)words;
    }
    Py_DECREF(words);
    Py_RETURN_NONE;
}

static PyObject *
py_symbolic_repeat_binop(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "symbolic_repeat_binop(arr, src, repeats, axis, op, reverse) expects 6 args");
        return NULL;
    }
    if (!PyArray_Check(args[0]) || !PyArray_Check(args[1])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    PyArrayObject *src = (PyArrayObject *)args[1];
    if (!PyArray_IS_C_CONTIGUOUS(arr) || !PyArray_IS_C_CONTIGUOUS(src)
        || PyArray_TYPE(arr) != NPY_DOUBLE || PyArray_TYPE(src) != NPY_DOUBLE) {
        Py_RETURN_NONE;
    }
    size_t repeats = (size_t)PyLong_AsSize_t(args[2]);
    int op = (int)PyLong_AsLong(args[4]);
    int reverse = (int)PyLong_AsLong(args[5]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(PyArray_NDIM(arr), PyArray_DIMS(arr), NPY_DOUBLE);
    if (out == NULL) {
        return NULL;
    }
    int flags = 0;
    if (args[3] == Py_None) {
        size_t src_n = (size_t)PyArray_SIZE(src);
        Py_BEGIN_ALLOW_THREADS
        flags = sym_repeat_binop_f64((const double *)PyArray_DATA(arr), (const double *)PyArray_DATA(src),
                                     src_n, repeats, op, reverse, (double *)PyArray_DATA(out));
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(Ni)", out, flags);
    }
    int axis = (int)PyLong_AsLong(args[3]);
    if (PyErr_Occurred()) {
        Py_DECREF(out);
        return NULL;
    }
    if (PyArray_NDIM(src) == 2 && (axis == 0 || axis == 1)) {
        size_t rows = (size_t)PyArray_DIM(src, 0);
        size_t cols = (size_t)PyArray_DIM(src, 1);
        Py_BEGIN_ALLOW_THREADS
        if (axis == 1) {
            flags = sym_repeat_axis1_binop_f64((const double *)PyArray_DATA(arr), (const double *)PyArray_DATA(src),
                                               rows, cols, repeats, op, reverse, (double *)PyArray_DATA(out));
        } else {
            flags = sym_repeat_axis0_binop_f64((const double *)PyArray_DATA(arr), (const double *)PyArray_DATA(src),
                                               rows, cols, repeats, op, reverse, (double *)PyArray_DATA(out));
        }
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(Ni)", out, flags);
    }
    Py_DECREF(out);
    Py_RETURN_NONE;
}

/* Python bindings for pure C11/SIMD Dictionary and RLE kernels (`_dict_rle.c`). */

static PyObject *
py_dict_materialize(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0]) || !PyArray_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "dict_materialize(codes, palette) expects two ndarrays");
        return NULL;
    }
    PyArrayObject *codes = (PyArrayObject *)args[0];
    PyArrayObject *palette = (PyArrayObject *)args[1];
    if (!PyArray_IS_C_CONTIGUOUS(codes) || !PyArray_ISNOTSWAPPED(codes)
        || !PyArray_IS_C_CONTIGUOUS(palette) || PyArray_NDIM(palette) != 1) {
        Py_RETURN_NONE;
    }
    int ctype = PyArray_TYPE(codes);
    if (ctype != NPY_UINT8 && ctype != NPY_UINT16) {
        Py_RETURN_NONE;
    }
    size_t n = (size_t)PyArray_SIZE(codes);
    if (n > 0 && PyArray_SIZE(palette) == 0) {
        Py_RETURN_NONE;
    }
    npy_intp itemsize = PyArray_ITEMSIZE(palette);
    if (itemsize != 8 && itemsize != 4 && itemsize != 1) {
        Py_RETURN_NONE;
    }
    PyArray_Descr *descr = PyArray_DESCR(palette);
    if (PyDataType_REFCHK(descr)) {
        Py_RETURN_NONE;
    }
    /* PyArray_NewFromDescr steals the descr reference even on failure. */
    Py_INCREF(descr);
    PyArrayObject *out = (PyArrayObject *)PyArray_NewFromDescr(
        &PyArray_Type, descr, PyArray_NDIM(codes), PyArray_DIMS(codes),
        NULL, NULL, 0, NULL);
    if (out == NULL) {
        return NULL;
    }
    const void *cptr = PyArray_DATA(codes);
    const void *pptr = PyArray_DATA(palette);
    void *optr = PyArray_DATA(out);
    if (itemsize == 8) {
        Py_BEGIN_ALLOW_THREADS
        if (ctype == NPY_UINT8) dict_mat_u8_8B((const uint8_t *)cptr, (const uint64_t *)pptr, (uint64_t *)optr, n);
        else dict_mat_u16_8B((const uint16_t *)cptr, (const uint64_t *)pptr, (uint64_t *)optr, n);
        Py_END_ALLOW_THREADS
        return (PyObject *)out;
    }
    if (itemsize == 4) {
        Py_BEGIN_ALLOW_THREADS
        if (ctype == NPY_UINT8) dict_mat_u8_4B((const uint8_t *)cptr, (const uint32_t *)pptr, (uint32_t *)optr, n);
        else dict_mat_u16_4B((const uint16_t *)cptr, (const uint32_t *)pptr, (uint32_t *)optr, n);
        Py_END_ALLOW_THREADS
        return (PyObject *)out;
    }
    Py_BEGIN_ALLOW_THREADS
    if (ctype == NPY_UINT8) dict_mat_u8_1B((const uint8_t *)cptr, (const uint8_t *)pptr, (uint8_t *)optr, n);
    else dict_mat_u16_1B((const uint16_t *)cptr, (const uint8_t *)pptr, (uint8_t *)optr, n);
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

static PyObject *
py_dict_bincount(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "dict_bincount(codes, n_palette) expects (ndarray, int)");
        return NULL;
    }
    PyArrayObject *codes = (PyArrayObject *)args[0];
    if (!PyArray_IS_C_CONTIGUOUS(codes) || !PyArray_ISNOTSWAPPED(codes)) {
        Py_RETURN_NONE;
    }
    int ctype = PyArray_TYPE(codes);
    if (ctype != NPY_UINT8 && ctype != NPY_UINT16) {
        Py_RETURN_NONE;
    }
    npy_intp npal = (npy_intp)PyLong_AsSsize_t(args[1]);
    if (PyErr_Occurred() || npal < 0) {
        return NULL;
    }
    PyArrayObject *counts = (PyArrayObject *)PyArray_ZEROS(1, &npal, NPY_INT64, 0);
    if (counts == NULL) {
        return NULL;
    }
    size_t n = (size_t)PyArray_SIZE(codes);
    Py_BEGIN_ALLOW_THREADS
    if (ctype == NPY_UINT8) dict_bincount_u8((const uint8_t *)PyArray_DATA(codes), n, (int64_t *)PyArray_DATA(counts), (size_t)npal);
    else dict_bincount_u16((const uint16_t *)PyArray_DATA(codes), n, (int64_t *)PyArray_DATA(counts), (size_t)npal);
    Py_END_ALLOW_THREADS
    return (PyObject *)counts;
}

static PyObject *
py_dict_sum_i64_small(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0]) || !PyArray_Check(args[1])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *codes = (PyArrayObject *)args[0];
    PyArrayObject *palette = (PyArrayObject *)args[1];
    if (!PyArray_IS_C_CONTIGUOUS(codes) || !PyArray_IS_C_CONTIGUOUS(palette)
        || !PyArray_ISBEHAVED_RO(codes) || !PyArray_ISBEHAVED_RO(palette)
        || PyArray_TYPE(palette) != NPY_INT64 || PyArray_TYPE(codes) != NPY_UINT8) {
        Py_RETURN_NONE;
    }
    size_t n = (size_t)PyArray_SIZE(codes);
    size_t npal = (size_t)PyArray_SIZE(palette);
    int64_t total = 0;
    int served;
    Py_BEGIN_ALLOW_THREADS
    served = dict_sum_i64_small_u8((const uint8_t *)PyArray_DATA(codes), (const int64_t *)PyArray_DATA(palette), n, npal, &total);
    Py_END_ALLOW_THREADS
    if (!served) {
        Py_RETURN_NONE;
    }
    return PyLong_FromLongLong((long long)total);
}

static PyObject *
py_dict_cmp_bitmask(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0]) || !PyArray_Check(args[1])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *codes = (PyArrayObject *)args[0];
    PyArrayObject *bpal = (PyArrayObject *)args[1];
    if (!PyArray_IS_C_CONTIGUOUS(codes) || !PyArray_IS_C_CONTIGUOUS(bpal) || PyArray_NDIM(bpal) != 1
        || !PyArray_ISBEHAVED_RO(codes) || !PyArray_ISBEHAVED_RO(bpal) || PyArray_TYPE(bpal) != NPY_BOOL) {
        Py_RETURN_NONE;
    }
    int ctype = PyArray_TYPE(codes);
    if (ctype != NPY_UINT8 && ctype != NPY_UINT16) {
        Py_RETURN_NONE;
    }
    size_t n = (size_t)PyArray_SIZE(codes);
    size_t npal = (size_t)PyArray_SIZE(bpal);
    npy_intp nwords = (npy_intp)((n + 63) / 64);
    PyArrayObject *words = (PyArrayObject *)PyArray_SimpleNew(1, &nwords, NPY_UINT64);
    if (words == NULL) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    if (ctype == NPY_UINT8) dict_cmp_bitmask_u8((const uint8_t *)PyArray_DATA(codes), (const uint8_t *)PyArray_DATA(bpal), npal, (uint64_t *)PyArray_DATA(words), n);
    else dict_cmp_bitmask_u16((const uint16_t *)PyArray_DATA(codes), (const uint8_t *)PyArray_DATA(bpal), npal, (uint64_t *)PyArray_DATA(words), n);
    Py_END_ALLOW_THREADS
    return (PyObject *)words;
}

static PyObject *
py_rle_materialize(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 3 || !PyArray_Check(args[0]) || !PyArray_Check(args[1])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *values = (PyArrayObject *)args[0];
    PyArrayObject *run_ends = (PyArrayObject *)args[1];
    npy_intp n = (npy_intp)PyLong_AsSsize_t(args[2]);
    if (PyErr_Occurred() || !PyArray_IS_C_CONTIGUOUS(values) || !PyArray_IS_C_CONTIGUOUS(run_ends)
        || !PyArray_ISNOTSWAPPED(run_ends) || PyArray_TYPE(run_ends) != NPY_INT64) {
        return PyErr_Occurred() ? NULL : Py_NewRef(Py_None);
    }
    size_t num_runs = (size_t)PyArray_SIZE(values);
    npy_intp itemsize = PyArray_ITEMSIZE(values);
    if (itemsize != 8 && itemsize != 4 && itemsize != 1) {
        Py_RETURN_NONE;
    }
    PyArray_Descr *descr = PyArray_DESCR(values);
    if (PyDataType_REFCHK(descr)) {
        Py_RETURN_NONE;
    }
    /* PyArray_NewFromDescr steals the descr reference even on failure. */
    Py_INCREF(descr);
    PyArrayObject *out = (PyArrayObject *)PyArray_NewFromDescr(
        &PyArray_Type, descr, 1, &n, NULL, NULL, 0, NULL);
    if (out == NULL) {
        return NULL;
    }
    const int64_t *ends = (const int64_t *)PyArray_DATA(run_ends);
    if (itemsize == 8) {
        Py_BEGIN_ALLOW_THREADS
        rle_mat_8B((const uint64_t *)PyArray_DATA(values), ends, num_runs, (uint64_t *)PyArray_DATA(out), (size_t)n);
        Py_END_ALLOW_THREADS
        return (PyObject *)out;
    }
    if (itemsize == 4) {
        Py_BEGIN_ALLOW_THREADS
        rle_mat_4B((const uint32_t *)PyArray_DATA(values), ends, num_runs, (uint32_t *)PyArray_DATA(out), (size_t)n);
        Py_END_ALLOW_THREADS
        return (PyObject *)out;
    }
    Py_BEGIN_ALLOW_THREADS
    rle_mat_1B((const uint8_t *)PyArray_DATA(values), ends, num_runs, (uint8_t *)PyArray_DATA(out), (size_t)n);
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

static PyObject *
py_rle_cumsum_materialize(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 4 || !PyArray_Check(args[0]) || !PyArray_Check(args[1]) || !PyArray_Check(args[2])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *bases = (PyArrayObject *)args[0];
    PyArrayObject *steps = (PyArrayObject *)args[1];
    PyArrayObject *run_ends = (PyArrayObject *)args[2];
    npy_intp n = (npy_intp)PyLong_AsSsize_t(args[3]);
    if (PyErr_Occurred() || !PyArray_IS_C_CONTIGUOUS(bases) || !PyArray_IS_C_CONTIGUOUS(steps)
        || !PyArray_IS_C_CONTIGUOUS(run_ends) || PyArray_TYPE(bases) != NPY_INT64
        || PyArray_TYPE(steps) != NPY_INT64 || PyArray_TYPE(run_ends) != NPY_INT64) {
        return PyErr_Occurred() ? NULL : Py_NewRef(Py_None);
    }
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &n, NPY_INT64);
    if (out == NULL) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    rle_cumsum_mat_i64((const int64_t *)PyArray_DATA(bases), (const int64_t *)PyArray_DATA(steps),
                       (const int64_t *)PyArray_DATA(run_ends), (size_t)PyArray_SIZE(bases),
                       (int64_t *)PyArray_DATA(out), (size_t)n);
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

static PyObject *
py_prefix_probe_dict(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 3 || !PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    if (!PyArray_IS_C_CONTIGUOUS(arr) || PyArray_ITEMSIZE(arr) != 8) {
        Py_RETURN_NONE;
    }
    size_t probe_n = (size_t)PyLong_AsSize_t(args[1]);
    size_t max_card = (size_t)PyLong_AsSize_t(args[2]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    size_t avail = (size_t)PyArray_SIZE(arr);
    if (probe_n > avail) {
        probe_n = avail;
    }
    return PyLong_FromSize_t(prefix_probe_distinct_8B((const uint64_t *)PyArray_DATA(arr), probe_n, max_card));
}

static PyObject *
py_prefix_probe_rle(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0])) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    if (!PyArray_IS_C_CONTIGUOUS(arr) || PyArray_ITEMSIZE(arr) != 8) {
        Py_RETURN_NONE;
    }
    size_t probe_n = (size_t)PyLong_AsSize_t(args[1]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    size_t avail = (size_t)PyArray_SIZE(arr);
    if (probe_n > avail) {
        probe_n = avail;
    }
    return PyLong_FromSize_t(prefix_probe_runs_8B((const uint64_t *)PyArray_DATA(arr), probe_n));
}

/* Python bindings for the bit-packed integer columns of `_bitpacked.c`.
 *
 * A column is passed as its buffers in the order of `bp_col`, then its element count:
 * payload, bases, steps, mins, maxs, widths, modes, offsets, patch_ends, patch_at, patch_values, n. */
#define BP_COLUMN_ARGS 12

/* The data of a 1-D C-contiguous array of one type and at least `len` elements, or NULL with an
 * exception set. */
static void *
bp_buffer(PyObject *obj, int type, size_t len, const char *name)
{
    if (!PyArray_Check(obj) || PyArray_TYPE((PyArrayObject *)obj) != type
        || !PyArray_IS_C_CONTIGUOUS((PyArrayObject *)obj) || !PyArray_ISBEHAVED_RO((PyArrayObject *)obj)
        || (size_t)PyArray_SIZE((PyArrayObject *)obj) < len) {
        PyErr_Format(PyExc_ValueError, "bit-packed column: bad `%s` buffer", name);
        return NULL;
    }
    return PyArray_DATA((PyArrayObject *)obj);
}

/* Read a column from the first BP_COLUMN_ARGS arguments of a call that takes `extra` more. */
static int
bp_parse_column(PyObject *const *args, Py_ssize_t nargs, Py_ssize_t extra, bp_col *c)
{
    if (nargs != BP_COLUMN_ARGS + extra) {
        PyErr_Format(PyExc_TypeError, "expected %zd arguments, got %zd", BP_COLUMN_ARGS + extra, nargs);
        return 0;
    }
    Py_ssize_t n = PyLong_AsSsize_t(args[BP_COLUMN_ARGS - 1]);
    if (n < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "bit-packed column: negative size");
        return 0;
    }
    size_t nblocks = ((size_t)n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    c->n = (size_t)n;
    if (!(c->bases = bp_buffer(args[1], NPY_INT64, nblocks, "bases"))
        || !(c->steps = bp_buffer(args[2], NPY_INT64, nblocks, "steps"))
        || !(c->mins = bp_buffer(args[3], NPY_INT64, nblocks, "mins"))
        || !(c->maxs = bp_buffer(args[4], NPY_INT64, nblocks, "maxs"))
        || !(c->widths = bp_buffer(args[5], NPY_UINT8, nblocks, "widths"))
        || !(c->modes = bp_buffer(args[6], NPY_UINT8, nblocks, "modes"))
        || !(c->offsets = bp_buffer(args[7], NPY_UINT64, nblocks + 1, "offsets"))
        || !(c->payload = bp_buffer(args[0], NPY_UINT8, c->offsets[nblocks], "payload"))
        || !(c->patch_ends = bp_buffer(args[8], NPY_UINT64, nblocks + 1, "patch_ends"))
        || !(c->patch_at = bp_buffer(args[9], NPY_UINT16, c->patch_ends[nblocks], "patch_at"))
        || !(c->patch_values = bp_buffer(args[10], NPY_UINT64, c->patch_ends[nblocks], "patch_values"))) {
        return 0;
    }
    return 1;
}

/* The element type of a dense array in the terms of `_bitpacked.h`, or -1 for one that is not
 * packed. */
static int
bp_type_of(PyArrayObject *arr)
{
    if (!PyArray_IS_C_CONTIGUOUS(arr) || !PyArray_ISBEHAVED_RO(arr)) return -1;
    int size = (int)PyArray_ITEMSIZE(arr), type = PyArray_TYPE(arr);
    if (PyTypeNum_ISSIGNED(type)) return size == 8 ? BP_INT64 : size == 4 ? BP_INT32 : -1;
    return PyTypeNum_ISUNSIGNED(type) && size == 4 ? BP_UINT32 : -1;
}

/* A new 1-D array for the result of a call whose argument `code` is an element type, or NULL. */
static PyArrayObject *
bp_new_dense(PyObject *code, size_t n, int *type)
{
    static const int numpy_types[3] = {NPY_INT64, NPY_INT32, NPY_UINT32};
    long value = PyLong_AsLong(code);
    if (value < 0 || value > 2) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "bit-packed column: unknown element type");
        return NULL;
    }
    npy_intp len = (npy_intp)n;
    *type = (int)value;
    return (PyArrayObject *)PyArray_SimpleNew(1, &len, numpy_types[value]);
}

static PyObject *
py_bitpacked_encode(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "bitpacked_encode(arr, mode) expects (ndarray, int)");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    int mode = (int)PyLong_AsLong(args[1]);
    if (PyErr_Occurred()) return NULL;
    int type = bp_type_of(arr);
    if (type < 0) Py_RETURN_NONE;
    const void *x = PyArray_DATA(arr);
    size_t n = (size_t)PyArray_SIZE(arr);
    npy_intp nblocks = (npy_intp)((n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE), noffsets = nblocks + 1;
    /* In the order of `bp_col`. The payload and the patches are made once their sizes are known. */
    static const int types[11] = {NPY_UINT8, NPY_INT64, NPY_INT64, NPY_INT64, NPY_INT64, NPY_UINT8, NPY_UINT8,
                                  NPY_UINT64, NPY_UINT64, NPY_UINT16, NPY_UINT64};
    PyObject *made[11] = {NULL}, *result = NULL;
    for (int k = 1; k < 9; k++) {
        made[k] = PyArray_SimpleNew(1, k >= 7 ? &noffsets : &nblocks, types[k]);
        if (made[k] == NULL) goto done;
    }
#define BP_MADE(k) PyArray_DATA((PyArrayObject *)made[k])
    bp_header h = {BP_MADE(1), BP_MADE(2), BP_MADE(3), BP_MADE(4), BP_MADE(5), BP_MADE(6), BP_MADE(7), BP_MADE(8)};
    int sorted;
    Py_BEGIN_ALLOW_THREADS
    sorted = bp_plan(x, type, n, mode, &h);
    Py_END_ALLOW_THREADS
    npy_intp nbytes = (npy_intp)h.offsets[nblocks], npatches = (npy_intp)h.patch_ends[nblocks];
    static const int late[3] = {0, 9, 10};
    for (int k = 0; k < 3; k++) {
        made[late[k]] = PyArray_SimpleNew(1, k == 0 ? &nbytes : &npatches, types[late[k]]);
        if (made[late[k]] == NULL) goto done;
    }
    bp_col c = {n, NULL, h.bases, h.steps, h.mins, h.maxs, h.widths, h.modes, h.offsets, h.patch_ends, NULL, NULL};
    Py_BEGIN_ALLOW_THREADS
    bp_pack(x, type, &c, BP_MADE(0), BP_MADE(9), BP_MADE(10));
    Py_END_ALLOW_THREADS
#undef BP_MADE
    result = Py_BuildValue("((OOOOOOOOOOO)O)", made[0], made[1], made[2], made[3], made[4], made[5], made[6], made[7],
                           made[8], made[9], made[10], sorted ? Py_True : Py_False);
done:
    for (int k = 0; k < 11; k++) Py_XDECREF(made[k]);
    return result;
}

static PyObject *
py_bitpacked_decode(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    bp_col c;
    int type;
    if (!bp_parse_column(args, nargs, 1, &c)) return NULL;
    PyArrayObject *out = bp_new_dense(args[BP_COLUMN_ARGS], c.n, &type);
    if (out == NULL) return NULL;
    Py_BEGIN_ALLOW_THREADS
    bp_decode(&c, type, PyArray_DATA(out));
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

/* The operations that map a column to one integer. */
#define BP_REDUCTION(name, kernel, needs_elements)                                                  \
    static PyObject *                                                                               \
    name(PyObject *module, PyObject *const *args, Py_ssize_t nargs)                                 \
    {                                                                                               \
        bp_col c;                                                                                   \
        int64_t result;                                                                             \
        if (!bp_parse_column(args, nargs, 0, &c)) return NULL;                                      \
        if (needs_elements && c.n == 0) {                                                           \
            PyErr_SetString(PyExc_ValueError, "bit-packed column: no elements");                    \
            return NULL;                                                                            \
        }                                                                                           \
        Py_BEGIN_ALLOW_THREADS                                                                      \
        result = kernel(&c);                                                                        \
        Py_END_ALLOW_THREADS                                                                        \
        return PyLong_FromLongLong((long long)result);                                              \
    }
BP_REDUCTION(py_bitpacked_sum_i64, bp_sum_i64, 0)
BP_REDUCTION(py_bitpacked_argmin_i64, bp_argmin_i64, 1)
BP_REDUCTION(py_bitpacked_argmax_i64, bp_argmax_i64, 1)

static PyObject *
py_bitpacked_cmp_bitmask_i64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    bp_col c;
    if (!bp_parse_column(args, nargs, 2, &c)) return NULL;
    int op = (int)PyLong_AsLong(args[BP_COLUMN_ARGS]);
    long long scalar = PyLong_AsLongLong(args[BP_COLUMN_ARGS + 1]);
    if (PyErr_Occurred()) return NULL;
    if (op < 0 || op > 5) {
        PyErr_SetString(PyExc_ValueError, "bit-packed column: bad comparison op");
        return NULL;
    }
    npy_intp nwords = (npy_intp)((c.n + 63) / 64);
    PyArrayObject *words = (PyArrayObject *)PyArray_SimpleNew(1, &nwords, NPY_UINT64);
    if (words == NULL) return NULL;
    Py_BEGIN_ALLOW_THREADS
    bp_cmp_bitmask_i64(&c, op, (int64_t)scalar, PyArray_DATA(words));
    Py_END_ALLOW_THREADS
    return (PyObject *)words;
}

static PyObject *
py_bitpacked_clip(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    bp_col c;
    int type;
    if (!bp_parse_column(args, nargs, 3, &c)) return NULL;
    long long lo = PyLong_AsLongLong(args[BP_COLUMN_ARGS]);
    long long hi = PyLong_AsLongLong(args[BP_COLUMN_ARGS + 1]);
    if (PyErr_Occurred()) return NULL;
    if (lo > hi) {
        PyErr_SetString(PyExc_ValueError, "bit-packed column: lo > hi");
        return NULL;
    }
    PyArrayObject *out = bp_new_dense(args[BP_COLUMN_ARGS + 2], c.n, &type);
    if (out == NULL) return NULL;
    Py_BEGIN_ALLOW_THREADS
    bp_clip(&c, (int64_t)lo, (int64_t)hi, type, PyArray_DATA(out));
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

static PyObject *
py_bitpacked_searchsorted_i64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    bp_col c;
    if (!bp_parse_column(args, nargs, 2, &c)) return NULL;
    PyArrayObject *needles = (PyArrayObject *)args[BP_COLUMN_ARGS];
    int side_right = (int)PyLong_AsLong(args[BP_COLUMN_ARGS + 1]);
    if (PyErr_Occurred()) return NULL;
    if (!PyArray_Check(needles) || PyArray_TYPE(needles) != NPY_INT64
        || !PyArray_IS_C_CONTIGUOUS(needles) || !PyArray_ISBEHAVED_RO(needles)) {
        Py_RETURN_NONE;
    }
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(PyArray_NDIM(needles), PyArray_DIMS(needles), NPY_INT64);
    if (out == NULL) return NULL;
    Py_BEGIN_ALLOW_THREADS
    bp_searchsorted_i64(&c, PyArray_DATA(needles), (size_t)PyArray_SIZE(needles), side_right, PyArray_DATA(out));
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

static PyObject *
py_bitpacked_probe_bits(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 3 || !PyArray_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "bitpacked_probe_bits(arr, mode, samples) expects (ndarray, int, int)");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    int mode = (int)PyLong_AsLong(args[1]);
    size_t samples = PyLong_AsSize_t(args[2]);
    if (PyErr_Occurred()) return NULL;
    int type = bp_type_of(arr);
    if (type < 0) Py_RETURN_NONE;
    return PyFloat_FromDouble(bp_probe_bits(PyArray_DATA(arr), type, (size_t)PyArray_SIZE(arr), mode, samples));
}

/* Tests only: run the portable code where the vector code would run. Returns the old setting. */
static PyObject *
py_bitpacked_force_portable(PyObject *module, PyObject *obj)
{
    int on = PyObject_IsTrue(obj);
    if (on < 0) return NULL;
    int old = bp256_force_portable;
    bp256_force_portable = on;
    return PyBool_FromLong(old);
}

/* Python bindings for decimal float64 columns compared without decoding (`_decimal.c`).
 *
 * A column is passed as its buffers in the order of `dec_col`, then its element count:
 * payload, bases, q_maxs, widths, modes, scales, offsets, exc_ends, exc_pos, exc_bits, n. */
#define DEC_COLUMN_ARGS 11

static void
dec_buf_destructor(PyObject *cap)
{
    void *ptr = PyCapsule_GetPointer(cap, "dec_buf");
    free(ptr);
}

/* Wrap a malloc'd buffer as a 1-D NumPy array transferring ownership via PyCapsule.
 * Takes ownership of `ptr` on both success and failure. */
static PyObject *
dec_wrap_owned(void *ptr, size_t len, int typenum)
{
    npy_intp n = (npy_intp)len;
    if (len == 0 || ptr == NULL) {
        free(ptr);
        return PyArray_SimpleNew(1, &n, typenum);
    }
    PyObject *arr = PyArray_SimpleNewFromData(1, &n, typenum, ptr);
    if (arr == NULL) {
        free(ptr);
        return NULL;
    }
    PyObject *cap = PyCapsule_New(ptr, "dec_buf", dec_buf_destructor);
    if (cap == NULL) {
        /* Transfer failed: free via manual call before decref since no base owns `ptr` yet. */
        free(ptr);
        Py_DECREF(arr);
        return NULL;
    }
    if (PyArray_SetBaseObject((PyArrayObject *)arr, cap) < 0) {
        /* PyArray_SetBaseObject steals `cap`, which frees `ptr` when decref'd. */
        Py_DECREF(arr);
        return NULL;
    }
    return arr;
}

static int
dec_parse_column(PyObject *const *args, Py_ssize_t nargs, Py_ssize_t extra, dec_col *c)
{
    if (nargs != DEC_COLUMN_ARGS + extra) {
        PyErr_Format(PyExc_TypeError, "expected %zd arguments, got %zd", DEC_COLUMN_ARGS + extra, nargs);
        return 0;
    }
    Py_ssize_t n = PyLong_AsSsize_t(args[DEC_COLUMN_ARGS - 1]);
    if (n < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "decimal column: negative size");
        return 0;
    }
    size_t nblocks = ((size_t)n + DEC_BLOCK_SIZE - 1) / DEC_BLOCK_SIZE;
    c->n = (size_t)n;
    if (!(c->bases = bp_buffer(args[1], NPY_INT64, nblocks, "bases"))
        || !(c->q_maxs = bp_buffer(args[2], NPY_INT64, nblocks, "q_maxs"))
        || !(c->widths = bp_buffer(args[3], NPY_UINT8, nblocks, "widths"))
        || !(c->modes = bp_buffer(args[4], NPY_UINT8, nblocks, "modes"))
        || !(c->scales = bp_buffer(args[5], NPY_UINT8, nblocks, "scales"))
        || !(c->offsets = bp_buffer(args[6], NPY_UINT64, nblocks + 1, "offsets"))
        || !(c->payload = bp_buffer(args[0], NPY_UINT8, c->offsets[nblocks], "payload"))
        || !(c->exc_ends = bp_buffer(args[7], NPY_UINT64, nblocks + 1, "exc_ends"))
        || !(c->exc_pos = bp_buffer(args[8], NPY_UINT16, c->exc_ends[nblocks], "exc_pos"))
        || !(c->exc_bits = bp_buffer(args[9], NPY_UINT64, c->exc_ends[nblocks], "exc_bits"))) {
        return 0;
    }
    return 1;
}

static PyObject *
py_decimal_probe_bits(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "decimal_probe_bits(arr, samples) expects (ndarray, int)");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    size_t samples = PyLong_AsSize_t(args[1]);
    if (PyErr_Occurred()) return NULL;
    if (PyArray_TYPE(arr) != NPY_DOUBLE || !PyArray_IS_C_CONTIGUOUS(arr) || !PyArray_ISBEHAVED_RO(arr)) {
        Py_RETURN_NONE;
    }
    return PyFloat_FromDouble(dec_probe_bits((const double *)PyArray_DATA(arr), (size_t)PyArray_SIZE(arr), samples));
}

static PyObject *
py_decimal_encode(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2 || !PyArray_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "decimal_encode(arr, samples) expects (ndarray, int)");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)args[0];
    size_t samples = PyLong_AsSize_t(args[1]);
    if (PyErr_Occurred()) return NULL;
    if (PyArray_TYPE(arr) != NPY_DOUBLE || !PyArray_IS_C_CONTIGUOUS(arr) || !PyArray_ISBEHAVED_RO(arr)) {
        Py_RETURN_NONE;
    }
    size_t n = (size_t)PyArray_SIZE(arr);
    const double *src = (const double *)PyArray_DATA(arr);
    dec_owned enc;
    int ok;
    if (n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        ok = dec_encode(src, n, samples, &enc);
        Py_END_ALLOW_THREADS
    } else {
        ok = dec_encode(src, n, samples, &enc);
    }
    if (!ok) return PyErr_NoMemory();

    /* Transfer ownership of each buffer directly to its NumPy array (zero-copy). */
    PyObject *made[10] = {NULL};
    made[0] = dec_wrap_owned(enc.payload, enc.payload_bytes, NPY_UINT8);   enc.payload = NULL;
    made[1] = dec_wrap_owned(enc.bases, enc.nblocks, NPY_INT64);           enc.bases = NULL;
    made[2] = dec_wrap_owned(enc.q_maxs, enc.nblocks, NPY_INT64);          enc.q_maxs = NULL;
    made[3] = dec_wrap_owned(enc.widths, enc.nblocks, NPY_UINT8);          enc.widths = NULL;
    made[4] = dec_wrap_owned(enc.modes, enc.nblocks, NPY_UINT8);           enc.modes = NULL;
    made[5] = dec_wrap_owned(enc.scales, enc.nblocks, NPY_UINT8);          enc.scales = NULL;
    made[6] = dec_wrap_owned(enc.offsets, enc.nblocks + 1, NPY_UINT64);    enc.offsets = NULL;
    made[7] = dec_wrap_owned(enc.exc_ends, enc.nblocks + 1, NPY_UINT64);   enc.exc_ends = NULL;
    made[8] = dec_wrap_owned(enc.exc_pos, enc.total_exc, NPY_UINT16);      enc.exc_pos = NULL;
    made[9] = dec_wrap_owned(enc.exc_bits, enc.total_exc, NPY_UINT64);     enc.exc_bits = NULL;
    for (int k = 0; k < 10; k++) {
        if (made[k] == NULL) {
            for (int j = 0; j < 10; j++) Py_XDECREF(made[j]);
            return NULL;
        }
    }
    PyObject *tup = Py_BuildValue("(OOOOOOOOOO)", made[0], made[1], made[2], made[3], made[4],
                                  made[5], made[6], made[7], made[8], made[9]);
    for (int k = 0; k < 10; k++) Py_DECREF(made[k]);
    return tup;
}

static PyObject *
py_decimal_decode(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    dec_col c;
    if (!dec_parse_column(args, nargs, 0, &c)) return NULL;
    npy_intp n = (npy_intp)c.n;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &n, NPY_DOUBLE);
    if (out == NULL) return NULL;
    double *dst = (double *)PyArray_DATA(out);
    if (c.n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        dec_decode(&c, dst);
        Py_END_ALLOW_THREADS
    } else {
        dec_decode(&c, dst);
    }
    return (PyObject *)out;
}

static PyObject *
py_decimal_cmp_bitmask_f64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    dec_col c;
    if (!dec_parse_column(args, nargs, 2, &c)) return NULL;
    int op = (int)PyLong_AsLong(args[DEC_COLUMN_ARGS]);
    double scalar = PyFloat_AsDouble(args[DEC_COLUMN_ARGS + 1]);
    if (PyErr_Occurred()) return NULL;
    if (op < 0 || op > 5) {
        PyErr_SetString(PyExc_ValueError, "decimal column: bad comparison op");
        return NULL;
    }
    npy_intp nwords = (npy_intp)((c.n + 63) / 64);
    PyArrayObject *words = (PyArrayObject *)PyArray_SimpleNew(1, &nwords, NPY_UINT64);
    if (words == NULL) return NULL;
    uint64_t *dst = (uint64_t *)PyArray_DATA(words);
    if (c.n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        dec_cmp_bitmask_f64(&c, op, scalar, dst);
        Py_END_ALLOW_THREADS
    } else {
        dec_cmp_bitmask_f64(&c, op, scalar, dst);
    }
    return (PyObject *)words;
}

static PyObject *
py_decimal_cmp_range_f64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    dec_col c;
    if (!dec_parse_column(args, nargs, 5, &c)) return NULL;
    int op1 = (int)PyLong_AsLong(args[DEC_COLUMN_ARGS]);
    double c1 = PyFloat_AsDouble(args[DEC_COLUMN_ARGS + 1]);
    int op2 = (int)PyLong_AsLong(args[DEC_COLUMN_ARGS + 2]);
    double c2 = PyFloat_AsDouble(args[DEC_COLUMN_ARGS + 3]);
    int combine = (int)PyLong_AsLong(args[DEC_COLUMN_ARGS + 4]);
    if (PyErr_Occurred()) return NULL;
    if (op1 < 0 || op1 > 5 || op2 < 0 || op2 > 5 || combine < 0 || combine > 2) {
        PyErr_SetString(PyExc_ValueError, "decimal column: bad range op or combine code");
        return NULL;
    }
    npy_intp nwords = (npy_intp)((c.n + 63) / 64);
    PyArrayObject *words = (PyArrayObject *)PyArray_SimpleNew(1, &nwords, NPY_UINT64);
    if (words == NULL) return NULL;
    uint64_t *dst = (uint64_t *)PyArray_DATA(words);
    if (c.n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        dec_cmp_range_f64(&c, op1, c1, op2, c2, combine, dst);
        Py_END_ALLOW_THREADS
    } else {
        dec_cmp_range_f64(&c, op1, c1, op2, c2, combine, dst);
    }
    return (PyObject *)words;
}

static PyObject *
py_decimal_unary_pred_f64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    dec_col c;
    if (!dec_parse_column(args, nargs, 1, &c)) return NULL;
    int pred = (int)PyLong_AsLong(args[DEC_COLUMN_ARGS]);
    if (PyErr_Occurred()) return NULL;
    if (pred < 0 || pred > 2) {
        PyErr_SetString(PyExc_ValueError, "decimal column: bad unary predicate code");
        return NULL;
    }
    npy_intp nwords = (npy_intp)((c.n + 63) / 64);
    PyArrayObject *words = (PyArrayObject *)PyArray_SimpleNew(1, &nwords, NPY_UINT64);
    if (words == NULL) return NULL;
    uint64_t *dst = (uint64_t *)PyArray_DATA(words);
    if (c.n >= BM_GIL_THRESHOLD) {
        Py_BEGIN_ALLOW_THREADS
        dec_unary_pred_f64(&c, pred, dst);
        Py_END_ALLOW_THREADS
    } else {
        dec_unary_pred_f64(&c, pred, dst);
    }
    return (PyObject *)words;
}

/* Python bindings for the time-boxed ALP lossless float64 spike (`_alp_spike.c`). */

static void
alp_capsule_destructor(PyObject *cap)
{
    alp_encoded_t *enc = (alp_encoded_t *)PyCapsule_GetPointer(cap, "alp_encoded_t");
    if (enc != NULL) alp_free(enc);
}

static PyObject *
py_alp_encode_f64(PyObject *module, PyObject *obj)
{
    if (!PyArray_Check(obj)) Py_RETURN_NONE;
    PyArrayObject *arr = (PyArrayObject *)obj;
    if (!PyArray_IS_C_CONTIGUOUS(arr) || PyArray_TYPE(arr) != NPY_DOUBLE) Py_RETURN_NONE;
    alp_encoded_t *enc = NULL;
    Py_BEGIN_ALLOW_THREADS
    enc = alp_encode_f64((const double *)PyArray_DATA(arr), (size_t)PyArray_SIZE(arr));
    Py_END_ALLOW_THREADS
    if (!enc) return PyErr_NoMemory();
    return PyCapsule_New(enc, "alp_encoded_t", alp_capsule_destructor);
}

static PyObject *
py_alp_physical_bytes(PyObject *module, PyObject *cap)
{
    alp_encoded_t *enc = (alp_encoded_t *)PyCapsule_GetPointer(cap, "alp_encoded_t");
    if (!enc) return NULL;
    return PyLong_FromSize_t(alp_physical_bytes(enc));
}

static PyObject *
py_alp_decode_f64(PyObject *module, PyObject *cap)
{
    alp_encoded_t *enc = (alp_encoded_t *)PyCapsule_GetPointer(cap, "alp_encoded_t");
    if (!enc) return NULL;
    npy_intp n = (npy_intp)enc->n;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &n, NPY_DOUBLE);
    if (!out) return NULL;
    Py_BEGIN_ALLOW_THREADS
    alp_decode_f64(enc, (double *)PyArray_DATA(out));
    Py_END_ALLOW_THREADS
    return (PyObject *)out;
}

static PyObject *
py_alp_sum_f64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2) return NULL;
    alp_encoded_t *enc = (alp_encoded_t *)PyCapsule_GetPointer(args[0], "alp_encoded_t");
    int threads = (int)PyLong_AsLong(args[1]);
    if (!enc || PyErr_Occurred()) return NULL;
    double res = 0.0;
    Py_BEGIN_ALLOW_THREADS
    res = alp_sum_f64(enc, threads);
    Py_END_ALLOW_THREADS
    return PyFloat_FromDouble(res);
}

static PyObject *
py_alp_argmax_f64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 2) return NULL;
    alp_encoded_t *enc = (alp_encoded_t *)PyCapsule_GetPointer(args[0], "alp_encoded_t");
    int threads = (int)PyLong_AsLong(args[1]);
    if (!enc || PyErr_Occurred()) return NULL;
    int64_t idx = 0;
    Py_BEGIN_ALLOW_THREADS
    idx = alp_argmax_f64(enc, threads);
    Py_END_ALLOW_THREADS
    return PyLong_FromLongLong((long long)idx);
}

static PyObject *
py_alp_cmp_bitmask_f64(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 4) return NULL;
    alp_encoded_t *enc = (alp_encoded_t *)PyCapsule_GetPointer(args[0], "alp_encoded_t");
    int cmp_op = (int)PyLong_AsLong(args[1]);
    double scalar = PyFloat_AsDouble(args[2]);
    int threads = (int)PyLong_AsLong(args[3]);
    if (!enc || PyErr_Occurred()) return NULL;
    npy_intp nwords = (npy_intp)((enc->n + 63) / 64);
    PyArrayObject *words = (PyArrayObject *)PyArray_SimpleNew(1, &nwords, NPY_UINT64);
    if (!words) return NULL;
    Py_BEGIN_ALLOW_THREADS
    alp_cmp_bitmask_f64(enc, cmp_op, scalar, (uint64_t *)PyArray_DATA(words), threads);
    Py_END_ALLOW_THREADS
    return (PyObject *)words;
}

static PyMethodDef methods[] = {
    {"stacked_row_sums", (PyCFunction)(void (*)(void))fused_stacked_row_sums, METH_FASTCALL,
     "stacked_row_sums(out, columns, other, first, count, addends) -> the exceptions raised, or DECLINED"},
    {"assign",(PyCFunction)(void (*)(void))fused_assign, METH_FASTCALL,
     "assign(part, values) -> whether the rows of `values` were copied into `part`"},
    {"elementwise", (PyCFunction)(void (*)(void))fused_elementwise, METH_FASTCALL,
     "elementwise(kernel, operands, out) -> the exceptions raised, or DECLINED"},
    {"program", (PyCFunction)(void (*)(void))fused_program, METH_FASTCALL,
     "program(steps, arrays, operands, out, block[, watched]) -> flags, DECLINED, or (flags, order, index)"},
    {"compile_program", (PyCFunction)(void (*)(void))fused_compile_program, METH_FASTCALL,
     "compile_program(steps, arrays, numbers_given) -> capsule holding pre-parsed steps & layout/scratch cache"},
    {"run_compiled", (PyCFunction)(void (*)(void))fused_run_compiled, METH_FASTCALL,
     "run_compiled(capsule, operands, out, block[, watched]) -> flags, DECLINED, or (flags, order, index)"},
    {"reduce_program", (PyCFunction)(void (*)(void))fused_reduce_program, METH_FASTCALL,
     "reduce_program(steps, arrays, operands, block) -> (value, the exceptions raised), or DECLINED"},
    {"reduce", (PyCFunction)(void (*)(void))fused_reduce, METH_FASTCALL,
     "reduce(kernel, operands) -> (value, the exceptions raised), or DECLINED"},
    {"row_sums", (PyCFunction)(void (*)(void))fused_row_sums, METH_FASTCALL,
     "row_sums(out, first, second, count) -> the exceptions raised, or DECLINED"},
    {"kernels", fused_kernels, METH_NOARGS, "kernels() -> ((name, arrays, numbers, reduces, is_f32, is_inexact), ...)"},
    {"set_inexact", fused_set_inexact, METH_O,
     "set_inexact(flag) -> enable or disable execution of inexact clean-room math step kernels"},
    {"get_inexact", fused_get_inexact, METH_NOARGS,
     "get_inexact() -> whether inexact clean-room math step kernels are enabled"},
    {"kernel_ptr", fused_kernel_ptr, METH_O, "kernel_ptr(index) -> PyCapsule holding the kernel's C function pointer"},
    {"exec_compiled_ptr", fused_exec_compiled_ptr, METH_NOARGS,
     "exec_compiled_ptr() -> PyCapsule holding fused_exec_compiled_c"},
    {"pool_enable", (PyCFunction)(void (*)(void))fused_pool_enable, METH_FASTCALL,
     "pool_enable([cap_bytes]) -> whether the mmap buffer pool is active"},
    {"pool_disable", (PyCFunction)(void (*)(void))fused_pool_disable, METH_FASTCALL,
     "pool_disable([keep_cached]) -> restore the previous NumPy data allocator and optionally drain the pool"},
    {"pool_clear", fused_pool_clear, METH_NOARGS,
     "pool_clear() -> unmap every cached block in the buffer pool"},
    {"pool_stats", fused_pool_stats, METH_NOARGS,
     "pool_stats() -> dict of buffer pool hits, misses, cached bytes, and live blocks"},
    {"pool_reset_stats", fused_pool_reset_stats, METH_NOARGS,
     "pool_reset_stats() -> reset buffer pool hit/miss/eviction counters"},
    {"set_threads", fused_set_threads, METH_O,
     "set_threads(n) -> configure worker thread count for data-parallel fused execution"},
    {"get_threads", fused_get_threads, METH_NOARGS,
     "get_threads() -> current configured worker thread count"},
    {"set_parallel_threshold", fused_set_parallel_threshold, METH_O,
     "set_parallel_threshold(min_elements) -> configure minimum element count to parallelize"},
    {"get_parallel_threshold", fused_get_parallel_threshold, METH_NOARGS,
     "get_parallel_threshold() -> current minimum element count to parallelize"},
    {"async_submit_program", (PyCFunction)(void (*)(void))fused_async_submit_program, METH_FASTCALL,
     "async_submit_program(capsule, operands, out, block, watched, deps[, commit_view, commit_base]) -> capsule | None"},
    {"async_submit_reduce", (PyCFunction)(void (*)(void))fused_async_submit_reduce, METH_FASTCALL,
     "async_submit_reduce(kernel_index, operands, watched, deps) -> capsule | None"},
    {"async_submit_reduce_program", (PyCFunction)(void (*)(void))fused_async_submit_reduce_program, METH_FASTCALL,
     "async_submit_reduce_program(steps, arrays, operands, block, watched, deps) -> capsule | None"},
    {"async_wait", fused_async_wait, METH_O,
     "async_wait(capsule) -> (raised, faulted, dep_faulted, declined, committed, reduce_total)"},
    {"async_is_done", fused_async_is_done, METH_O,
     "async_is_done(capsule) -> bool"},
    {"async_kept_refs", fused_async_kept_refs, METH_O,
     "async_kept_refs(capsule) -> tuple of kept references or None"},
    {"async_has_commit", fused_async_has_commit, METH_O,
     "async_has_commit(capsule) -> bool"},
    {"async_reap_done", fused_async_reap_done, METH_O,
     "async_reap_done(capsule) -> (done, committed, faulted, declined)"},
    {"async_drain", fused_async_drain, METH_NOARGS,
     "async_drain() -> block until the background async worker queue is empty"},
    {"async_queue_depth", fused_async_queue_depth, METH_NOARGS,
     "async_queue_depth() -> number of queued plus running async jobs"},
    {"async_set_writeable", (PyCFunction)(void (*)(void))fused_async_set_writeable, METH_FASTCALL,
     "async_set_writeable(arr, writeable) -> previous writeable state"},
    {"bitmask_pack", py_bitmask_pack, METH_O, "bitmask_pack(bool_arr) -> 1D uint64 packed words"},
    {"bitmask_unpack", (PyCFunction)(void (*)(void))py_bitmask_unpack, METH_FASTCALL,
     "bitmask_unpack(words, n) -> 1D bool array"},
    {"bitmask_cmp_scalar", (PyCFunction)(void (*)(void))py_bitmask_cmp_scalar, METH_FASTCALL,
     "bitmask_cmp_scalar(arr, op, scalar) -> 1D uint64 packed words or None"},
    {"bitmask_cmp_array", (PyCFunction)(void (*)(void))py_bitmask_cmp_array, METH_FASTCALL,
     "bitmask_cmp_array(a, b, op) -> 1D uint64 packed words or None"},
    {"bitmask_cmp_range", (PyCFunction)(void (*)(void))py_bitmask_cmp_range, METH_FASTCALL,
     "bitmask_cmp_range(arr, op1, c1, op2, c2, combine) -> 1D uint64 packed words or None"},
    {"bitmask_unary_pred", (PyCFunction)(void (*)(void))py_bitmask_unary_pred, METH_FASTCALL,
     "bitmask_unary_pred(arr, pred) -> 1D uint64 packed words or None"},
    {"bitmask_binop", (PyCFunction)(void (*)(void))py_bitmask_binop, METH_FASTCALL,
     "bitmask_binop(w1, w2, op, n[, out]) -> 1D uint64 packed words"},
    {"bitmask_not", (PyCFunction)(void (*)(void))py_bitmask_not, METH_FASTCALL,
     "bitmask_not(w, n[, out]) -> 1D uint64 packed words"},
    {"bitmask_any", (PyCFunction)(void (*)(void))py_bitmask_any, METH_FASTCALL,
     "bitmask_any(words, n) -> bool"},
    {"bitmask_all", (PyCFunction)(void (*)(void))py_bitmask_all, METH_FASTCALL,
     "bitmask_all(words, n) -> bool"},
    {"bitmask_count", (PyCFunction)(void (*)(void))py_bitmask_count, METH_FASTCALL,
     "bitmask_count(words, n) -> int"},
    {"bitmask_nonzero", (PyCFunction)(void (*)(void))py_bitmask_nonzero, METH_FASTCALL,
     "bitmask_nonzero(words, n) -> 1D int64 array"},
    {"bitmask_compress", (PyCFunction)(void (*)(void))py_bitmask_compress, METH_FASTCALL,
     "bitmask_compress(data, words, n) -> 1D array or None"},
    {"bitmask_where", (PyCFunction)(void (*)(void))py_bitmask_where, METH_FASTCALL,
     "bitmask_where(words, a, b, n, dtype) -> 1D array or None"},
    {"bitmask_maskfill", (PyCFunction)(void (*)(void))py_bitmask_maskfill, METH_FASTCALL,
     "bitmask_maskfill(target, words, val, n) -> bool"},
    {"symbolic_arange_binop", (PyCFunction)(void (*)(void))py_symbolic_arange_binop, METH_FASTCALL,
     "symbolic_arange_binop(arr, start, step, op, reverse) -> (ndarray, fp_flags) or None"},
    {"symbolic_arange_affine", (PyCFunction)(void (*)(void))py_symbolic_arange_affine, METH_FASTCALL,
     "symbolic_arange_affine(arr, start, step, scale, offset, op) -> (ndarray, fp_flags) or None"},
    {"symbolic_arange_cmp_bitmask", (PyCFunction)(void (*)(void))py_symbolic_arange_cmp_bitmask, METH_FASTCALL,
     "symbolic_arange_cmp_bitmask(arr, start, step, cmp_op, reverse) -> 1D uint64 packed words or None"},
    {"symbolic_repeat_binop", (PyCFunction)(void (*)(void))py_symbolic_repeat_binop, METH_FASTCALL,
     "symbolic_repeat_binop(arr, src, repeats, axis, op, reverse) -> (ndarray, fp_flags) or None"},
    {"dict_materialize", (PyCFunction)(void (*)(void))py_dict_materialize, METH_FASTCALL,
     "dict_materialize(codes, palette) -> ndarray or None"},
    {"dict_bincount", (PyCFunction)(void (*)(void))py_dict_bincount, METH_FASTCALL,
     "dict_bincount(codes, n_palette) -> int64 counts array or None"},
    {"dict_sum_i64_small", (PyCFunction)(void (*)(void))py_dict_sum_i64_small, METH_FASTCALL,
     "dict_sum_i64_small(codes, palette) -> int, or None unless uint8 codes, |D| <= 16 and span <= 255"},
    {"dict_cmp_bitmask", (PyCFunction)(void (*)(void))py_dict_cmp_bitmask, METH_FASTCALL,
     "dict_cmp_bitmask(codes, bool_palette) -> 1D uint64 words or None"},
    {"rle_materialize", (PyCFunction)(void (*)(void))py_rle_materialize, METH_FASTCALL,
     "rle_materialize(values, run_ends, n) -> 1D ndarray or None"},
    {"rle_cumsum_materialize", (PyCFunction)(void (*)(void))py_rle_cumsum_materialize, METH_FASTCALL,
     "rle_cumsum_materialize(bases, steps, run_ends, n) -> 1D int64 ndarray or None"},
    {"prefix_probe_dict", (PyCFunction)(void (*)(void))py_prefix_probe_dict, METH_FASTCALL,
     "prefix_probe_dict(arr, probe_n, max_card) -> int or None"},
    {"prefix_probe_rle", (PyCFunction)(void (*)(void))py_prefix_probe_rle, METH_FASTCALL,
     "prefix_probe_rle(arr, probe_n) -> int or None"},
    {"bitpacked_force_portable", (PyCFunction)py_bitpacked_force_portable, METH_O,
     "bitpacked_force_portable(on) -> bool: tests only, run the portable code; returns the old setting"},
    {"bitpacked_encode", (PyCFunction)(void (*)(void))py_bitpacked_encode, METH_FASTCALL,
     "bitpacked_encode(arr, mode) -> (column, sorted), column being the buffers of `bp_col` in order"},
    {"bitpacked_decode", (PyCFunction)(void (*)(void))py_bitpacked_decode, METH_FASTCALL,
     "bitpacked_decode(*column, n, type) -> 1D ndarray"},
    {"bitpacked_sum_i64", (PyCFunction)(void (*)(void))py_bitpacked_sum_i64, METH_FASTCALL,
     "bitpacked_sum_i64(*column, n) -> int"},
    {"bitpacked_argmin_i64", (PyCFunction)(void (*)(void))py_bitpacked_argmin_i64, METH_FASTCALL,
     "bitpacked_argmin_i64(*column, n) -> int"},
    {"bitpacked_argmax_i64", (PyCFunction)(void (*)(void))py_bitpacked_argmax_i64, METH_FASTCALL,
     "bitpacked_argmax_i64(*column, n) -> int"},
    {"bitpacked_cmp_bitmask_i64", (PyCFunction)(void (*)(void))py_bitpacked_cmp_bitmask_i64, METH_FASTCALL,
     "bitpacked_cmp_bitmask_i64(*column, n, op, scalar) -> uint64 words"},
    {"bitpacked_clip", (PyCFunction)(void (*)(void))py_bitpacked_clip, METH_FASTCALL,
     "bitpacked_clip(*column, n, lo, hi, type) -> 1D ndarray"},
    {"bitpacked_searchsorted_i64", (PyCFunction)(void (*)(void))py_bitpacked_searchsorted_i64, METH_FASTCALL,
     "bitpacked_searchsorted_i64(*column, n, needles, side_right) -> int64 ndarray"},
    {"bitpacked_probe_bits", (PyCFunction)(void (*)(void))py_bitpacked_probe_bits, METH_FASTCALL,
     "bitpacked_probe_bits(arr, mode, samples) -> bits for each value over that many blocks"},
    {"decimal_probe_bits", (PyCFunction)(void (*)(void))py_decimal_probe_bits, METH_FASTCALL,
     "decimal_probe_bits(arr, samples) -> estimated bits per value over that many blocks"},
    {"decimal_encode", (PyCFunction)(void (*)(void))py_decimal_encode, METH_FASTCALL,
     "decimal_encode(arr, samples) -> 10-tuple of buffers in the order of `dec_col`"},
    {"decimal_decode", (PyCFunction)(void (*)(void))py_decimal_decode, METH_FASTCALL,
     "decimal_decode(*column, n) -> 1D float64 ndarray"},
    {"decimal_cmp_bitmask_f64", (PyCFunction)(void (*)(void))py_decimal_cmp_bitmask_f64, METH_FASTCALL,
     "decimal_cmp_bitmask_f64(*column, n, op, scalar) -> uint64 words"},
    {"decimal_cmp_range_f64", (PyCFunction)(void (*)(void))py_decimal_cmp_range_f64, METH_FASTCALL,
     "decimal_cmp_range_f64(*column, n, op1, c1, op2, c2, combine) -> uint64 words"},
    {"decimal_unary_pred_f64", (PyCFunction)(void (*)(void))py_decimal_unary_pred_f64, METH_FASTCALL,
     "decimal_unary_pred_f64(*column, n, pred) -> uint64 words"},
    {"alp_encode_f64", py_alp_encode_f64, METH_O,
     "alp_encode_f64(arr) -> capsule"},
    {"alp_physical_bytes", py_alp_physical_bytes, METH_O,
     "alp_physical_bytes(capsule) -> int"},
    {"alp_decode_f64", py_alp_decode_f64, METH_O,
     "alp_decode_f64(capsule) -> 1D float64 ndarray"},
    {"alp_sum_f64", (PyCFunction)(void (*)(void))py_alp_sum_f64, METH_FASTCALL,
     "alp_sum_f64(capsule, threads) -> float"},
    {"alp_argmax_f64", (PyCFunction)(void (*)(void))py_alp_argmax_f64, METH_FASTCALL,
     "alp_argmax_f64(capsule, threads) -> int"},
    {"alp_cmp_bitmask_f64", (PyCFunction)(void (*)(void))py_alp_cmp_bitmask_f64, METH_FASTCALL,
     "alp_cmp_bitmask_f64(capsule, op, scalar, threads) -> uint64 words"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_fused", "Calls the lazy layer's fused kernels on NumPy arrays.", -1, methods,
};

PyMODINIT_FUNC
PyInit__fused(void)
{
    import_array();
#ifdef HK_HAS_FUSED_DISPATCH
    hk_fused_init_dispatch();
#endif
#if !defined(_WIN32)
    long page = sysconf(_SC_PAGESIZE);
    if (page > 0) {
        pool_page_size = (size_t)page;
    }
    if (pool_capsule == NULL) {
        pool_capsule = PyCapsule_New(&pool_handler, "mem_handler", NULL);
        if (pool_capsule == NULL) {
            return NULL;
        }
    }
#endif
    PyObject *module = PyModule_Create(&definition);
    if (module == NULL) {
        return NULL;
    }
#if !defined(_WIN32)
    /* Import the shared thread pool before registering `_fused`'s atfork/AtExit handlers
     * so LIFO prepare/shutdown ordering drains `async` before `_pool` locks or joins workers. */
    PyObject *pool_mod = PyImport_ImportModule("hotkernels._pool");
    if (pool_mod != NULL) {
        PyObject *cap = PyObject_GetAttrString(pool_mod, "_C_API");
        if (cap != NULL && PyCapsule_IsValid(cap, HK_POOL_CAPSULE_NAME)) {
            const hk_pool_api *pool_api = (const hk_pool_api *)PyCapsule_GetPointer(cap, HK_POOL_CAPSULE_NAME);
            if (pool_api != NULL && pool_api->version == HK_POOL_API_VERSION) {
                g_shared_pool = pool_api;
            }
        }
        Py_XDECREF(cap);
        Py_DECREF(pool_mod);
    }
    if (PyErr_Occurred()) PyErr_Clear();
    fused_register_atfork();
    if (Py_AtExit(pool_shutdown) < 0) {
        Py_DECREF(module);
        return NULL;
    }
#endif
    /* What `fuse.py` compares the answers with. */
    if (PyModule_AddIntConstant(module, "DECLINED", DECLINED) < 0
        || PyModule_AddIntConstant(module, "INVALID", FE_INVALID) < 0
        || PyModule_AddIntConstant(module, "DIVIDE", FE_DIVBYZERO) < 0
        || PyModule_AddIntConstant(module, "OVER", FE_OVERFLOW) < 0
        || PyModule_AddIntConstant(module, "UNDER", FE_UNDERFLOW) < 0
        || PyModule_AddIntConstant(module, "POOL_MIN_BYTES", (long)POOL_MIN_BYTES) < 0
        || PyModule_AddIntConstant(module, "POOL_DEFAULT_CAP_BYTES", (long)POOL_DEFAULT_CAP_BYTES) < 0) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
