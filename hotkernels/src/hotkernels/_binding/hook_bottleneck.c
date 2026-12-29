// Bottleneck hook: the call pointer inside bottleneck's own function objects.
//
// bottleneck's `nanmean`, `nanstd`, `nanmin`, `nanmax` and `nanmedian` are C
// functions of the module `bottleneck.reduce`, objects of CPython's type
// `builtin_function_or_method`. Libraries hold on to these objects: empyrical
// wraps them in closures when it is imported, pandas' nanops looks them up
// once. CPython calls such an object through a pointer inside it, at the
// offset its type publishes as `tp_vectorcall_offset`, as it calls NumPy's
// functions; this is the function hook of hook_function.c on an object of
// another library. bottleneck defines the five with METH_VARARGS |
// METH_KEYWORDS, for which the pointer is NULL and CPython calls the type's
// `tp_call` with a tuple and a dictionary. Setting the pointer sends every
// call of the object to the wrapper below, however the object was found.
//
// A call that takes no kernel goes on to the type's `tp_call` with the
// caller's arguments, which is what CPython does for it without the hook, so
// bottleneck parses them, converts them and raises its own errors.
//
// For nanmean, nanstd, nanmin and nanmax, three forms of call take a kernel,
// each with bottleneck's order of additions and so its bits: along an axis of
// a matrix whose other axis is contiguous (`bn.nanstd(a, axis=0)` on a C-ordered array, empyrical's
// windows), along the contiguous axis (`axis=1` on a C-ordered array, what
// pandas sends for a DataFrame), and every element of a contiguous array
// (`axis=None`, or a one-dimensional array: pandas' Series, Astropy's
// sigma_clip). The last returns a Python float, as bottleneck does.
//
// The hook is applied only when bottleneck is already imported: hotkernels
// never imports it. See docs/bottleneck-design.md.
#include "binding.h"

// The arguments of a vectorcall: the callable, the positional arguments
// followed by the keyword values, the positional count with a flag bit, and
// the keyword names.
#define HK_VECTORCALL_PARAMETERS \
    PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames

// The module that defines the functions. Looked up in sys.modules, never imported.
#define BOTTLENECK_REDUCE "bottleneck.reduce"
// The calling convention bottleneck 1.3 to 1.6 define the five functions
// with. Another one means a bottleneck this hook was not written for.
#define BOTTLENECK_FLAGS (METH_VARARGS | METH_KEYWORDS)
// Bytes of one float64.
#define F64_BYTES 8

// The hooked functions, as indices into `functions`.
enum { B_NANMEAN, B_NANSTD, B_NANMIN, B_NANMAX, B_NANMEDIAN, B_COUNT };

// A kernel of a matrix form: reduce each column (nanmean_cols_f64) or each
// row (nanmean_rows_f64) of the matrix whose element (i, j) is
// a[i * step + j]. See kernels/nanmean_cols_f64/spec.py.
typedef size_t (*matrix_kernel)(const double *a, double *out, size_t n, size_t cols, size_t step);
// A kernel of every element of contiguous data, in memory order. See
// kernels/nanmean_all_f64/spec.py.
typedef double (*all_kernel)(const double *a, size_t n);

// One hooked function.
typedef struct {
    // Attribute of `bottleneck.reduce` that holds the function object.
    const char *attribute;
    // The binding's call function.
    vectorcallfunc wrapper;
    // The function object, kept alive while the hook is applied.
    PyObject *object;
} bn_function;

static PyObject *call_nanmean(HK_VECTORCALL_PARAMETERS);
static PyObject *call_nanstd(HK_VECTORCALL_PARAMETERS);
static PyObject *call_nanmin(HK_VECTORCALL_PARAMETERS);
static PyObject *call_nanmax(HK_VECTORCALL_PARAMETERS);
static PyObject *call_nanmedian(HK_VECTORCALL_PARAMETERS);

static bn_function functions[B_COUNT] = {
    [B_NANMEAN] = {"nanmean", call_nanmean, NULL},
    [B_NANSTD] = {"nanstd", call_nanstd, NULL},
    [B_NANMIN] = {"nanmin", call_nanmin, NULL},
    [B_NANMAX] = {"nanmax", call_nanmax, NULL},
    [B_NANMEDIAN] = {"nanmedian", call_nanmedian, NULL},
};

// ------------------------------------------------------------- passing on

// Call the function as CPython calls it without the hook: its type's
// `tp_call`, with the positional arguments as a tuple and the keywords as a
// dictionary. `tp_call` does not go through the call pointer, so it does not
// come back here. Returns what bottleneck returns, or NULL with its exception.
static PyObject *pass_on(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    PyObject *positional = PyTuple_New(nargs);
    if (positional == NULL) HK_DECLINE(NULL);
    for (Py_ssize_t i = 0; i < nargs; i++) {
        Py_INCREF(args[i]);
        PyTuple_SET_ITEM(positional, i, args[i]);
    }
    PyObject *keywords = NULL;
    const Py_ssize_t count = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    if (count > 0) {
        keywords = PyDict_New();
        for (Py_ssize_t k = 0; keywords != NULL && k < count; k++) {
            if (PyDict_SetItem(keywords, PyTuple_GET_ITEM(kwnames, k), args[nargs + k]) != 0) Py_CLEAR(keywords);
        }
        if (keywords == NULL) {
            Py_DECREF(positional);
            HK_DECLINE(NULL);
        }
    }
    PyObject *result = Py_TYPE(callable)->tp_call(callable, positional, keywords);
    Py_DECREF(positional);
    Py_XDECREF(keywords);
    return result;
}

// --------------------------------------------------------- taking a kernel

// The three forms of a call a kernel takes.
typedef enum {
    // Along an axis of a matrix whose other, kept axis is contiguous: one
    // result per column of the kernel's matrix (nanmean_cols_f64).
    BN_COLS,
    // Along the contiguous axis of a matrix: one result per row of the
    // kernel's matrix (nanmean_rows_f64).
    BN_ROWS,
    // Every element of a contiguous array, in memory order: one Python float
    // (nanmean_all_f64).
    BN_ALL,
} bn_form;

// What a kernel reduces, read from a call's array and axis.
typedef struct {
    // Which kernel takes the call.
    bn_form form;
    // First element.
    const double *data;
    // Elements the kernel may read: (rows - 1) * step + cols for a matrix,
    // the array's size for BN_ALL.
    size_t n;
    // Elements in a row of the kernel's matrix: adjacent in memory.
    size_t cols;
    // Elements from one row of the kernel's matrix to the next.
    size_t step;
    // Rows of the kernel's matrix.
    size_t rows;
} bn_call;

// Read a two-dimensional `a` and the Python int `axis` as a matrix whose
// rows' elements are adjacent. The kernel's matrix has the contiguous axis as
// its rows; when that is the kept axis the call is BN_COLS (the kernel
// reduces down the columns), when it is the reduced axis BN_ROWS. The other
// axis must have a positive stride that is a whole number of elements. When
// both axes have a stride of one element (rolling windows), BN_COLS.
static bool read_matrix(PyArrayObject *a, PyObject *axis, bn_call *c) {
    int overflow = 0;
    long reduced = PyLong_AsLongAndOverflow(axis, &overflow);
    if (overflow != 0 || reduced < -2 || reduced > 1) HK_DECLINE(false);
    if (reduced < 0) reduced += 2;
    const int kept = 1 - (int)reduced;
    const npy_intp *shape = PyArray_DIMS(a), *strides = PyArray_STRIDES(a);
    if (shape[0] < 1 || shape[1] < 1) HK_DECLINE(false);
    // `along` is the axis whose elements are adjacent, `across` the other.
    int along, across;
    if (strides[kept] == F64_BYTES) {
        c->form = BN_COLS;
        along = kept;
        across = (int)reduced;
    } else if (strides[reduced] == F64_BYTES) {
        c->form = BN_ROWS;
        along = (int)reduced;
        across = kept;
    } else {
        HK_DECLINE(false);
    }
    if (strides[across] <= 0 || strides[across] % F64_BYTES != 0) HK_DECLINE(false);
    c->data = (const double *)PyArray_DATA(a);
    c->rows = (size_t)shape[across];
    c->cols = (size_t)shape[along];
    c->step = (size_t)(strides[across] / F64_BYTES);
    c->n = (c->rows - 1) * c->step + c->cols;
    return true;
}

// Read a call as one of the forms a kernel takes. True when `array` is
// exactly an ndarray of float64 in native byte order and either
//   - `axis` is absent or None, or the array has one dimension and `axis` is
//     a Python int naming it (0 or -1): bottleneck then reduces every element
//     in one loop, which visits a C- or Fortran-contiguous array of at least
//     one element in memory order (BN_ALL); or
//   - the array has two dimensions of at least one element each and `axis` is
//     a Python int naming one of them, as read_matrix takes it.
// A bool, a NumPy integer or anything else as `axis` is bottleneck's to
// interpret, and so is an empty array: nanmin and nanmax raise on it.
static bool read_call(PyObject *array, PyObject *axis, bn_call *c) {
    if (!hk_is_plain_array(array)) HK_DECLINE(false);
    PyArrayObject *a = (PyArrayObject *)array;
    if (PyArray_TYPE(a) != NPY_DOUBLE || !PyArray_ISNOTSWAPPED(a)) HK_DECLINE(false);
    const int ndim = PyArray_NDIM(a);
    if (axis != NULL && axis != Py_None) {
        if (!PyLong_CheckExact(axis)) HK_DECLINE(false);
        if (ndim == 2) return read_matrix(a, axis, c);
        if (ndim != 1) HK_DECLINE(false);
        int overflow = 0;
        const long named = PyLong_AsLongAndOverflow(axis, &overflow);
        if (overflow != 0 || (named != 0 && named != -1)) HK_DECLINE(false);
    }
    if (ndim < 1 || PyArray_SIZE(a) < 1) HK_DECLINE(false);
    if (!PyArray_IS_C_CONTIGUOUS(a) && !PyArray_IS_F_CONTIGUOUS(a)) HK_DECLINE(false);
    c->form = BN_ALL;
    c->data = (const double *)PyArray_DATA(a);
    c->n = (size_t)PyArray_SIZE(a);
    c->cols = c->n;
    c->step = c->n;
    c->rows = 1;
    return true;
}

// A new one-dimensional float64 array of `length` elements, as bottleneck
// allocates its result, or NULL with no exception set.
static PyArrayObject *new_result(size_t length) {
    npy_intp dims = (npy_intp)length;
    PyObject *result = PyArray_SimpleNew(1, &dims, NPY_DOUBLE);
    if (result == NULL) PyErr_Clear();
    return (PyArrayObject *)result;
}

// A Python float, as bottleneck returns for a reduction of every element, or
// NULL with no exception set.
static PyObject *new_float(double value) {
    PyObject *result = PyFloat_FromDouble(value);
    if (result == NULL) PyErr_Clear();
    return result;
}

// bottleneck's parameters, in its order. `ddof` exists only for nanstd.
enum { P_A, P_AXIS, P_DDOF, PARAMETERS };
static const char *const PARAMETER_NAMES[PARAMETERS] = {"a", "axis", "ddof"};

// The kernels of `nanmean`, `nanmin` or `nanmax`, one per form.
typedef struct {
    // Down the columns of a matrix (BN_COLS).
    matrix_kernel cols;
    hk_kernel cols_counter;
    // Along the rows of a matrix (BN_ROWS).
    matrix_kernel rows;
    hk_kernel rows_counter;
    // Every element (BN_ALL).
    all_kernel all;
    hk_kernel all_counter;
} bn_kernels;

static const bn_kernels NANMEAN_KERNELS = {nanmean_cols_f64, HK_NANMEAN_COLS_F64, nanmean_rows_f64,
                                           HK_NANMEAN_ROWS_F64, nanmean_all_f64, HK_NANMEAN_ALL_F64};
static const bn_kernels NANMIN_KERNELS = {nanmin_cols_f64, HK_NANMIN_COLS_F64, nanmin_rows_f64,
                                          HK_NANMIN_ROWS_F64, nanmin_all_f64, HK_NANMIN_ALL_F64};
static const bn_kernels NANMAX_KERNELS = {nanmax_cols_f64, HK_NANMAX_COLS_F64, nanmax_rows_f64,
                                          HK_NANMAX_ROWS_F64, nanmax_all_f64, HK_NANMAX_ALL_F64};

typedef struct {
    const double *data;
    double *out;
    size_t rows;
    size_t cols;
    size_t step;
    size_t align;
    bool is_cols;
    bool is_std;
    matrix_kernel kernel;
    int64_t ddof;
} bn_par_ctx;

static void bn_par_job(int tid, int n_threads, void *opaque) {
    const bn_par_ctx *p = (const bn_par_ctx *)opaque;
    if (p->is_cols) {
        size_t j0, j1;
        hk_split_range(p->cols, p->align, tid, n_threads, &j0, &j1);
        if (j0 >= j1) return;
        const size_t w = j1 - j0;
        const size_t n_t = (p->rows - 1u) * p->step + w;
        if (p->is_std)
            nanstd_cols_f64(p->data + j0, p->out + j0, n_t, w, p->step, p->ddof);
        else
            p->kernel(p->data + j0, p->out + j0, n_t, w, p->step);
    } else {
        size_t r0, r1;
        hk_split_range(p->rows, p->align, tid, n_threads, &r0, &r1);
        if (r0 >= r1) return;
        const size_t h = r1 - r0;
        const size_t n_t = (h - 1u) * p->step + p->cols;
        if (p->is_std)
            nanstd_rows_f64(p->data + r0 * p->step, p->out + r0, n_t, p->cols, p->step, p->ddof);
        else
            p->kernel(p->data + r0 * p->step, p->out + r0, n_t, p->cols, p->step);
    }
}

static size_t bn_choose_align(size_t units, size_t n_threads, size_t preferred) {
    if (units >= preferred * n_threads) return preferred;
    if (units >= 8u * n_threads) return 8u;
    return 1u;
}

// The result of `nanmean`, `nanmin` or `nanmax` from one of its kernels, or
// NULL with no exception set when the call is bottleneck's.
static HK_NOINLINE PyObject *try_reduce(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                        const bn_kernels *k) {
    PyObject *bound[PARAMETERS];
    // Two parameters, a and axis: a third is bottleneck's to reject.
    if (!hk_bind_arguments(args, nargs, kwnames, PARAMETER_NAMES, P_DDOF, P_DDOF, bound)) HK_DECLINE(NULL);
    bn_call c;
    if (bound[P_A] == NULL || !read_call(bound[P_A], bound[P_AXIS], &c)) HK_DECLINE(NULL);
    if (c.form == BN_ALL) {
        double value;
        HK_BEGIN_NOGIL(c.n)
        value = k->all(c.data, c.n);
        HK_END_NOGIL
        PyObject *result = new_float(value);
        if (result != NULL) hk_take(k->all_counter);
        return result;
    }
    const bool cols = c.form == BN_COLS;
    PyArrayObject *result = new_result(cols ? c.cols : c.rows);
    if (result == NULL) HK_DECLINE(NULL);
    double *out = (double *)PyArray_DATA(result);
    const size_t total = c.rows * c.cols;
    const size_t units = cols ? c.cols : c.rows;
    const int nt = hk_choose_threads(total, units, HK_PAR_MIN_REDUCE, HK_PAR_CHUNK_REDUCE);
    if (nt <= 1) {
        HK_BEGIN_NOGIL(total)
        (cols ? k->cols : k->rows)(c.data, out, c.n, c.cols, c.step);
        HK_END_NOGIL
    } else {
        bn_par_ctx ctx = {
            .data = c.data,
            .out = out,
            .rows = c.rows,
            .cols = c.cols,
            .step = c.step,
            .align = bn_choose_align(units, (size_t)nt, cols ? 32u : 8u),
            .is_cols = cols,
            .is_std = false,
            .kernel = cols ? k->cols : k->rows,
            .ddof = 0,
        };
        hk_pool_dispatch_auto(nt, bn_par_job, &ctx, NULL);
    }
    hk_take(cols ? k->cols_counter : k->rows_counter);
    return (PyObject *)result;
}

// The result of `nanstd` from one of its kernels, or NULL with no exception
// set when the call is bottleneck's. `ddof` must be absent or a Python int
// that bottleneck's conversion to a C int accepts.
static HK_NOINLINE PyObject *try_nanstd(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, PARAMETER_NAMES, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    long ddof = 0;
    if (bound[P_DDOF] != NULL) {
        if (!PyLong_CheckExact(bound[P_DDOF])) HK_DECLINE(NULL);
        int overflow = 0;
        ddof = PyLong_AsLongAndOverflow(bound[P_DDOF], &overflow);
        if (overflow != 0 || ddof < INT_MIN || ddof > INT_MAX) HK_DECLINE(NULL);
    }
    bn_call c;
    if (bound[P_A] == NULL || !read_call(bound[P_A], bound[P_AXIS], &c)) HK_DECLINE(NULL);
    if (c.form == BN_ALL) {
        double value;
        HK_BEGIN_NOGIL(c.n)
        value = nanstd_all_f64(c.data, c.n, (int64_t)ddof);
        HK_END_NOGIL
        PyObject *result = new_float(value);
        if (result != NULL) hk_take(HK_NANSTD_ALL_F64);
        return result;
    }
    const bool cols = c.form == BN_COLS;
    PyArrayObject *result = new_result(cols ? c.cols : c.rows);
    if (result == NULL) HK_DECLINE(NULL);
    double *out = (double *)PyArray_DATA(result);
    const size_t total = c.rows * c.cols;
    const size_t units = cols ? c.cols : c.rows;
    const int nt = hk_choose_threads(total, units, HK_PAR_MIN_REDUCE, HK_PAR_CHUNK_REDUCE);
    if (nt <= 1) {
        HK_BEGIN_NOGIL(total)
        if (cols) {
            nanstd_cols_f64(c.data, out, c.n, c.cols, c.step, (int64_t)ddof);
        } else {
            nanstd_rows_f64(c.data, out, c.n, c.cols, c.step, (int64_t)ddof);
        }
        HK_END_NOGIL
    } else {
        bn_par_ctx ctx = {
            .data = c.data,
            .out = out,
            .rows = c.rows,
            .cols = c.cols,
            .step = c.step,
            .align = bn_choose_align(units, (size_t)nt, cols ? 32u : 8u),
            .is_cols = cols,
            .is_std = true,
            .kernel = NULL,
            .ddof = (int64_t)ddof,
        };
        hk_pool_dispatch_auto(nt, bn_par_job, &ctx, NULL);
    }
    hk_take(cols ? HK_NANSTD_COLS_F64 : HK_NANSTD_ROWS_F64);
    return (PyObject *)result;
}

// The result of `nanmedian` over every element, bn.nanmedian(a) and
// bn.nanmedian(a, axis=None), as the Python float bottleneck returns, or NULL
// with no exception set when the call is bottleneck's. `a` must be exactly
// an ndarray of float64 in native byte order, C-contiguous, of any number of
// dimensions and at least one element. See hk_nanmedian_f64.
static HK_NOINLINE PyObject *try_nanmedian(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *bound[PARAMETERS];
    // Two parameters, a and axis: a third is bottleneck's to reject.
    if (!hk_bind_arguments(args, nargs, kwnames, PARAMETER_NAMES, P_DDOF, P_DDOF, bound)) HK_DECLINE(NULL);
    if (bound[P_A] == NULL || !hk_is_flat(bound[P_A], NPY_DOUBLE)) HK_DECLINE(NULL);
    if (bound[P_AXIS] != NULL && bound[P_AXIS] != Py_None) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)bound[P_A];
    double median;
    if (!hk_nanmedian_f64(PyArray_DATA(a), (size_t)PyArray_SIZE(a), &median)) HK_DECLINE(NULL);
    PyObject *result = PyFloat_FromDouble(median);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    hk_take(HK_NANMEDIAN_F64);
    return result;
}

// The five wrappers: a kernel or the binding's own loop if the call is one,
// bottleneck otherwise. Every call not taken is counted.
static PyObject *call_nanmean(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_reduce(args, PyVectorcall_NARGS(nargsf), kwnames, &NANMEAN_KERNELS);
    if (result != NULL) return result;
    hk_pass(HK_OP_BN_NANMEAN);
    return pass_on(callable, args, nargsf, kwnames);
}

static PyObject *call_nanstd(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_nanstd(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_BN_NANSTD);
    return pass_on(callable, args, nargsf, kwnames);
}

static PyObject *call_nanmin(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_reduce(args, PyVectorcall_NARGS(nargsf), kwnames, &NANMIN_KERNELS);
    if (result != NULL) return result;
    hk_pass(HK_OP_BN_NANMIN);
    return pass_on(callable, args, nargsf, kwnames);
}

static PyObject *call_nanmax(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_reduce(args, PyVectorcall_NARGS(nargsf), kwnames, &NANMAX_KERNELS);
    if (result != NULL) return result;
    hk_pass(HK_OP_BN_NANMAX);
    return pass_on(callable, args, nargsf, kwnames);
}

static PyObject *call_nanmedian(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_nanmedian(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_BN_NANMEDIAN);
    return pass_on(callable, args, nargsf, kwnames);
}

// ------------------------------------------------------- apply and remove

// The address of the call pointer inside a `builtin_function_or_method`.
static vectorcallfunc *call_pointer(PyObject *object) {
    return (vectorcallfunc *)((char *)object + Py_TYPE(object)->tp_vectorcall_offset);
}

// Point one of bottleneck's functions at the binding. See hk_hook.apply.
//
// Refuses, changing nothing, unless the object is exactly what the wrapper
// was written for: a `builtin_function_or_method` (whose type keeps a call
// pointer and calls a function of these flags through `tp_call`, not through
// that pointer), defined with METH_VARARGS | METH_KEYWORDS, with its call
// pointer still NULL. A bottleneck that defines the function otherwise, or
// something else that has changed the pointer, leaves the hook off.
static int bottleneck_apply(int index) {
    PyObject *name = PyUnicode_FromString(BOTTLENECK_REDUCE);
    if (name == NULL) return -1;
    // A plain sys.modules lookup avoids acquiring Python's per-module import
    // lock while hotkernels' installation lock is held, and never imports.
    PyObject *module = PyDict_GetItemWithError(PyImport_GetModuleDict(), name);
    Py_DECREF(name);
    if (module == NULL) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "bottleneck is not imported");
        return -1;
    }
    Py_INCREF(module);
    PyObject *object = PyObject_GetAttrString(module, functions[index].attribute);
    Py_DECREF(module);
    if (object == NULL) return -1;
    const char *problem = NULL;
    if (!PyCFunction_CheckExact(object)) problem = "is not a builtin function";
    else if (!PyType_HasFeature(Py_TYPE(object), Py_TPFLAGS_HAVE_VECTORCALL) ||
             Py_TYPE(object)->tp_vectorcall_offset <= 0 || Py_TYPE(object)->tp_call == NULL ||
             Py_TYPE(object)->tp_call == PyVectorcall_Call)
        problem = "has a type that is not called as expected";
    else if (PyCFunction_GET_FLAGS(object) != BOTTLENECK_FLAGS) problem = "takes its arguments another way";
    else if (*call_pointer(object) != NULL) problem = "already has a call pointer";
    if (problem != NULL) {
        PyErr_Format(PyExc_RuntimeError, "bottleneck's %s %s", functions[index].attribute, problem);
        Py_DECREF(object);
        return -1;
    }
    functions[index].object = object;
    *call_pointer(object) = functions[index].wrapper;
    return 0;
}

// Put NULL back in the function's call pointer. See hk_hook.remove.
static int bottleneck_remove(int index) {
    PyObject *object = functions[index].object;
    if (object == NULL) return 0;
    if (*call_pointer(object) != functions[index].wrapper) return 0;
    *call_pointer(object) = NULL;
    functions[index].object = NULL;
    Py_DECREF(object);
    return 1;
}

hk_hook hk_bottleneck_hooks[] = {
    {"bottleneck.nanmean", bottleneck_apply, bottleneck_remove, B_NANMEAN, false},
    {"bottleneck.nanstd", bottleneck_apply, bottleneck_remove, B_NANSTD, false},
    {"bottleneck.nanmin", bottleneck_apply, bottleneck_remove, B_NANMIN, false},
    {"bottleneck.nanmax", bottleneck_apply, bottleneck_remove, B_NANMAX, false},
    {"bottleneck.nanmedian", bottleneck_apply, bottleneck_remove, B_NANMEDIAN, false},
    {NULL, NULL, NULL, 0, false},
};
