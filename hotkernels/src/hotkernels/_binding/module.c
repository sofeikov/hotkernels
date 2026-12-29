// The extension module `hotkernels._binding`: the hook table and the
// counters, exposed to Python. The policy lives in Python (which hooks to
// apply, the self-test after each, the report); this file only switches
// pointers and counts.
#define HK_DEFINE_NUMPY_API
#define HK_DEFINE_KERNEL_DISPATCH
#include "binding.h"

_Atomic uint64_t hk_taken[HK_KERNEL_COUNT];
_Atomic uint64_t hk_passed[HK_OPERATION_COUNT];
bool hk_inexact = false;
const hk_pool_api *hk_pool = NULL;
_Atomic int hk_threads = 1;
_Atomic npy_intp hk_parallel_threshold_override = 0;
_Thread_local hk_argext_call hk_argext_mark;
PyTypeObject *hk_ndarray_type;

// Kernel names, in the order of hk_kernel.
const char *const hk_kernel_names[HK_KERNEL_COUNT] = {
    "argmax_f32", "argmax_f64", "argmin_f32", "argmin_f64",
    "clip_f32", "clip_f64",
    "compress_f32", "compress_f64", "maskfill_f64", "maskfill_f32", "nonzero_bool",
    "cumsum_i64", "cumsum_f32", "cumsum_f64", "cumsum_bool",
    "cast_u8_f32", "sum_u8", "count_nonzero_i64", "count_nonzero_f64",
    "histogram_f64", "bincount_u8", "isin_i64",
    "searchsorted_f64", "searchsorted_right_f64", "interp_f64",
    "where_f64", "cummax_i64", "cumfmax_f64", "fmax_reduce_f64", "any_rows_bool",
    "bincount_i16", "bincount_i64",
    "bincount_weights_i64", "bincount_weights_i32", "bincount_weights_i16", "bincount_weights_u8",
    "unique_i64", "unique_i32",
    "argsort_f64", "argsort_i64", "argsort_u64",
    "argsort_f32", "argsort_i32", "argsort_u32",
    "sort_stable_f64", "sort_stable_i64", "sort_stable_u64",
    "sort_stable_f32", "sort_stable_i32", "sort_stable_u32",
    "lexsort_f64", "lexsort_i64", "lexsort_u64",
    "lexsort_f32", "lexsort_i32", "lexsort_u32",
    "searchsorted_i64", "searchsorted_right_i64", "any_cols_bool", "sum_f32",
    "nonzero_2d_bool", "sum_f64", "isin_i32", "compress_u8", "compress_i16", "where_f32",
    "searchsorted_f32", "searchsorted_right_f32",
    "fmin_reduce_f64", "maximum_reduce_f64", "minimum_reduce_f64", "fmax_reduce_f32", "fmin_reduce_f32",
    "cummax_f64",
    "nanmean_f64", "nanvar_f64",
    "unique_counts_i64", "unique_inverse_i64",
    "unique_counts_i32", "unique_inverse_i32",
    "unique_radix_i64", "unique_radix_i32",
    "atan2_f64", "atan2_inexact_f64",
    "cos_inexact_f64", "sin_inexact_f64", "exp_inexact_f64", "cbrt_inexact_f64",
    "tanh_inexact_f64", "log_inexact_f64", "log1p_inexact_f64", "tan_inexact_f64",
    "hypot_inexact_f64",
    "cos_inexact_f32", "sin_inexact_f32", "exp_inexact_f32", "log_inexact_f32", "tanh_inexact_f32",
    "arctan2_inexact_f32",
    "pow_int_inexact_f64", "pow_inexact_f64",
    "erf_inexact_f64", "erfc_inexact_f64", "expit_inexact_f64",
    "erf_inexact_f32", "erfc_inexact_f32", "expit_inexact_f32",
    "fft_inexact_c128", "ifft_inexact_c128", "rfft_inexact_f64", "irfft_inexact_c128",
    "fft_cols_inexact_c128", "ifft_cols_inexact_c128",
    "fft_smooth_inexact_c128", "ifft_smooth_inexact_c128",
    "rfft_smooth_inexact_f64", "irfft_smooth_inexact_c128",
    "fft_inexact_c64", "ifft_inexact_c64", "rfft_inexact_f32", "irfft_inexact_c64",
    "rfft_cols_inexact_f64", "irfft_cols_inexact_c128",
    "fft2_inexact_c128", "ifft2_inexact_c128", "rfft2_inexact_f64", "irfft2_inexact_c128",
    "fft2_inexact_c64", "ifft2_inexact_c64", "rfft2_inexact_f32", "irfft2_inexact_c64",
    "nonzero_from_bool",
    // Served through bottleneck's functions.
    "nanmean_cols_f64", "nanstd_cols_f64", "nanmin_cols_f64", "nanmax_cols_f64",
    "nanmean_rows_f64", "nanstd_rows_f64", "nanmin_rows_f64", "nanmax_rows_f64",
    "nanmean_all_f64", "nanstd_all_f64", "nanmin_all_f64", "nanmax_all_f64",
    // Built into the binding.
    "clip_i64", "round_f64", "median_f64", "median_f32", "quantile_f64", "quantile_f32",
    "percentile_f64", "percentile_f32", "nanmedian_f64",
    "cumsum_rows_f64", "cumprod_rows_f64", "cummax_rows_f64", "cumfmax_rows_f64",
    "argmax_rows_f32", "argmax_rows_f64", "argmin_rows_f32", "argmin_rows_f64",
    "sort_rows_f64", "sort_rows_i64", "argsort_rows_f64", "argsort_rows_i64",
    "add_inplace_f64", "subtract_inplace_f64", "add_inplace_f32", "subtract_inplace_f32",
    "multiply_inplace_f64", "divide_inplace_f64",
    "less_f64", "less_equal_f64", "greater_f64", "greater_equal_f64", "equal_f64", "not_equal_f64",
    "sum_rows_f64", "sum_rows_f32",
    "remainder_f64",
    "take_32", "take_64",
    "take_along_axis_32", "take_along_axis_64",
    "maskscatter_32", "maskscatter_64",
    "scatter_f64", "scatter_f32",
    "searchsorted_edges_f64", "searchsorted_edges_f32", "searchsorted_edges_i64",
    "ufunc_lane",
    "nanargmax_f32", "nanargmax_f64", "mean_f64", "mean_f32", "var_f64", "var_f32", "std_f64", "std_f32",
    "flatnonzero_bool", "ix_i64",
    "sum_i64", "cast_f64_f32", "cast_i16_i64",
    "argsort_default_f64", "argsort_default_i64", "argsort_default_u64",
    "argsort_default_f32", "argsort_default_i32", "argsort_default_u32",
    "argsort_datetime", "argsort_timedelta", "argsort_default_datetime", "argsort_default_timedelta",
    "standard_normal_f64", "standard_normal_f32", "normal_f64", "random_f64", "random_f32", "uniform_f64",
    "standard_exponential_f64", "standard_exponential_f32", "exponential_f64",
    "integers_i64", "integers_i32", "integers_i16", "integers_i8",
    "integers_u64", "integers_u32", "integers_u16", "integers_u8", "integers_bool",
    "legacy_random_sample_f64", "legacy_standard_normal_f64",
};

// Operation names, in the order of hk_operation.
const char *const hk_operation_names[HK_OPERATION_COUNT] = {
    "argmax", "argmin", "clip", "compress", "maskfill",
    "nonzero", "cumsum", "astype", "sum", "count_nonzero",
    "histogram", "bincount", "isin", "searchsorted", "interp",
    "where", "accumulate", "reduceat", "any", "round", "median", "quantile", "percentile",
    "unique", "argsort", "ufunc", "compare", "sort", "take", "take_along_axis", "nanmean", "nanvar", "scatter", "lexsort",
    "nanargmax", "mean", "var", "std", "flatnonzero", "ix_",
    "fft", "ifft", "rfft", "irfft",
    "fft2", "ifft2", "rfft2", "irfft2",
    "bn.nanmean", "bn.nanstd", "bn.nanmin", "bn.nanmax", "bn.nanmedian",
    "standard_normal", "normal", "random", "uniform", "standard_exponential", "exponential", "integers",
    "legacy_random_sample", "legacy_standard_normal",
};

// Every table of hooks, in the order hooks are listed to Python: deepest first.
static hk_hook *const HK_HOOK_TABLES[] = {
    hk_slot_hooks, hk_loop_hooks, hk_function_hooks, hk_method_hooks, hk_index_hooks, hk_bottleneck_hooks,
    hk_random_hooks, hk_ufunc_hooks,
};
#define HK_HOOK_TABLE_COUNT (sizeof HK_HOOK_TABLES / sizeof HK_HOOK_TABLES[0])

// Find a hook by name. Returns NULL with KeyError set if there is none.
static hk_hook *find_hook(PyObject *name) {
    for (size_t t = 0; t < HK_HOOK_TABLE_COUNT; t++) {
        for (hk_hook *hook = HK_HOOK_TABLES[t]; hook->name != NULL; hook++) {
            if (PyUnicode_CompareWithASCIIString(name, hook->name) == 0) return hook;
        }
    }
    PyErr_SetObject(PyExc_KeyError, name);
    return NULL;
}

// hooks() -> tuple of every hook name, deepest hooks first.
static PyObject *binding_hooks(PyObject *module, PyObject *unused) {
    PyObject *names = PyList_New(0);
    if (names == NULL) return NULL;
    for (size_t t = 0; t < HK_HOOK_TABLE_COUNT; t++) {
        for (hk_hook *hook = HK_HOOK_TABLES[t]; hook->name != NULL; hook++) {
            PyObject *name = PyUnicode_FromString(hook->name);
            if (name == NULL || PyList_Append(names, name) != 0) {
                Py_XDECREF(name);
                Py_DECREF(names);
                return NULL;
            }
            Py_DECREF(name);
        }
    }
    PyObject *result = PyList_AsTuple(names);
    Py_DECREF(names);
    return result;
}

// apply(name): point NumPy at the binding for one hook. Raises if NumPy is
// not shaped as the hook expects; nothing is changed then. Applying a hook
// that is already applied does nothing.
static PyObject *binding_apply(PyObject *module, PyObject *name) {
    hk_hook *hook = find_hook(name);
    if (hook == NULL) return NULL;
    if (!hook->applied) {
        if (hook->apply(hook->index) != 0) return NULL;
        hook->applied = true;
    }
    Py_RETURN_NONE;
}

// remove(name) -> bool: put NumPy's own pointer back. False when the pointer
// no longer held the binding's function, in which case it was left alone.
// Removing a hook that is not applied returns True.
static PyObject *binding_remove(PyObject *module, PyObject *name) {
    hk_hook *hook = find_hook(name);
    if (hook == NULL) return NULL;
    if (!hook->applied) Py_RETURN_TRUE;
    const int restored = hook->remove(hook->index);
    hook->applied = false;
    return PyBool_FromLong(restored);
}

// applied(name) -> bool: whether a hook is in place.
static PyObject *binding_applied(PyObject *module, PyObject *name) {
    hk_hook *hook = find_hook(name);
    if (hook == NULL) return NULL;
    return PyBool_FromLong(hook->applied);
}

// Build a dict of name -> count from an array of counters.
static PyObject *counter_dict(const char *const *names, _Atomic uint64_t *counters, int count) {
    PyObject *result = PyDict_New();
    if (result == NULL) return NULL;
    for (int i = 0; i < count; i++) {
        PyObject *value = PyLong_FromUnsignedLongLong(atomic_load_explicit(&counters[i], memory_order_relaxed));
        if (value == NULL || PyDict_SetItemString(result, names[i], value) != 0) {
            Py_XDECREF(value);
            Py_DECREF(result);
            return NULL;
        }
        Py_DECREF(value);
    }
    return result;
}

// kernel_names() -> tuple[str, ...]: the names of all kernel counters, in index order.
static PyObject *binding_kernel_names(PyObject *module, PyObject *unused) {
    PyObject *result = PyTuple_New(HK_KERNEL_COUNT);
    if (result == NULL) return NULL;
    for (int i = 0; i < HK_KERNEL_COUNT; i++) {
        PyObject *name = PyUnicode_FromString(hk_kernel_names[i]);
        if (name == NULL) {
            Py_DECREF(result);
            return NULL;
        }
        PyTuple_SET_ITEM(result, i, name);
    }
    return result;
}

// taken_at(indices) -> tuple[int, ...]: read hk_taken for the requested tuple of kernel indices.
static PyObject *binding_taken_at(PyObject *module, PyObject *indices) {
    if (!PyTuple_Check(indices)) {
        PyErr_SetString(PyExc_TypeError, "taken_at() expects a tuple of kernel indices");
        return NULL;
    }
    const Py_ssize_t count = PyTuple_GET_SIZE(indices);
    PyObject *result = PyTuple_New(count);
    if (result == NULL) return NULL;
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *item = PyTuple_GET_ITEM(indices, i);
        const long index = PyLong_AsLong(item);
        if (index == -1 && PyErr_Occurred()) {
            Py_DECREF(result);
            return NULL;
        }
        if (index < 0 || index >= HK_KERNEL_COUNT) {
            PyErr_Format(PyExc_IndexError, "kernel index %ld out of range (0..%d)", index, HK_KERNEL_COUNT - 1);
            Py_DECREF(result);
            return NULL;
        }
        PyObject *value = PyLong_FromUnsignedLongLong(atomic_load_explicit(&hk_taken[index], memory_order_relaxed));
        if (value == NULL) {
            Py_DECREF(result);
            return NULL;
        }
        PyTuple_SET_ITEM(result, i, value);
    }
    return result;
}

// counters() -> (taken, passed): calls each kernel took, by kernel name, and
// calls each operation's hooks passed on to NumPy, by operation name.
static PyObject *binding_counters(PyObject *module, PyObject *unused) {
    PyObject *taken = counter_dict(hk_kernel_names, hk_taken, HK_KERNEL_COUNT);
    PyObject *passed = counter_dict(hk_operation_names, hk_passed, HK_OPERATION_COUNT);
    PyObject *result = taken && passed ? PyTuple_Pack(2, taken, passed) : NULL;
    Py_XDECREF(taken);
    Py_XDECREF(passed);
    return result;
}

// reset_counters(): set every counter to zero.
static PyObject *binding_reset_counters(PyObject *module, PyObject *unused) {
    for (int i = 0; i < HK_KERNEL_COUNT; i++) atomic_store_explicit(&hk_taken[i], 0, memory_order_relaxed);
    for (int i = 0; i < HK_OPERATION_COUNT; i++) atomic_store_explicit(&hk_passed[i], 0, memory_order_relaxed);
    Py_RETURN_NONE;
}

// forget(kernel, calls): take `calls` off a kernel's counter, which then stays
// at zero or above. For the self-test of a hook applied after install() has
// reset the counters, so that its probe's calls are not reported as the
// program's.
static PyObject *binding_forget(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "forget() takes a kernel name and a count");
        return NULL;
    }
    const unsigned long long calls = PyLong_AsUnsignedLongLong(args[1]);
    if (PyErr_Occurred()) return NULL;
    for (int i = 0; i < HK_KERNEL_COUNT; i++) {
        if (PyUnicode_CompareWithASCIIString(args[0], hk_kernel_names[i]) == 0) {
            const uint64_t now = atomic_load_explicit(&hk_taken[i], memory_order_relaxed);
            atomic_store_explicit(&hk_taken[i], now > calls ? now - calls : 0, memory_order_relaxed);
            Py_RETURN_NONE;
        }
    }
    PyErr_SetObject(PyExc_KeyError, args[0]);
    return NULL;
}

// forget_passed(operation, calls): take `calls` off an operation's passed-on
// counter, which then stays at zero or above. For the self-test of a hook
// applied after install() has reset the counters, so that its probe's calls
// left to NumPy are not reported as the program's.
static PyObject *binding_forget_passed(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "forget_passed() takes an operation name and a count");
        return NULL;
    }
    const unsigned long long calls = PyLong_AsUnsignedLongLong(args[1]);
    if (PyErr_Occurred()) return NULL;
    for (int i = 0; i < HK_OPERATION_COUNT; i++) {
        if (PyUnicode_CompareWithASCIIString(args[0], hk_operation_names[i]) == 0) {
            const uint64_t now = atomic_load_explicit(&hk_passed[i], memory_order_relaxed);
            atomic_store_explicit(&hk_passed[i], now > calls ? now - calls : 0, memory_order_relaxed);
            Py_RETURN_NONE;
        }
    }
    PyErr_SetObject(PyExc_KeyError, args[0]);
    return NULL;
}

// set_inexact(flag): allow or forbid kernels that are not bit-identical to NumPy.
static PyObject *binding_set_inexact(PyObject *module, PyObject *flag) {
    const int truth = PyObject_IsTrue(flag);
    if (truth < 0) return NULL;
    hk_inexact = truth != 0;
    if (!hk_inexact) {
        hk_fft_clear_caches();
    }
    Py_RETURN_NONE;
}

// set_threads(n) -> int: configure worker threads for compute-bound eager kernels.
static PyObject *binding_set_threads(PyObject *module, PyObject *arg) {
    (void)module;
    if (!PyLong_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "set_threads(n) takes an int");
        return NULL;
    }
    long n = PyLong_AsLong(arg);
    if (n == -1 && PyErr_Occurred()) return NULL;
    if (n < 1) {
        PyErr_SetString(PyExc_ValueError, "set_threads(n): n must be >= 1");
        return NULL;
    }
    if (n > HK_POOL_MAX_THREADS) n = HK_POOL_MAX_THREADS;
    if (hk_pool == NULL) n = 1;
    atomic_store_explicit(&hk_threads, (int)n, memory_order_relaxed);
    return PyLong_FromLong(n);
}

// get_threads() -> int: return the configured worker thread count.
static PyObject *binding_get_threads(PyObject *module, PyObject *unused) {
    (void)module;
    (void)unused;
    return PyLong_FromLong(atomic_load_explicit(&hk_threads, memory_order_relaxed));
}

// set_parallel_threshold(n) -> int: override per-family min elements (0 restores defaults).
static PyObject *binding_set_parallel_threshold(PyObject *module, PyObject *arg) {
    (void)module;
    if (!PyLong_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "set_parallel_threshold(min_elements) takes an int");
        return NULL;
    }
    const npy_intp min_el = PyLong_AsSsize_t(arg);
    if (min_el == -1 && PyErr_Occurred()) return NULL;
    if (min_el < 0) {
        PyErr_SetString(PyExc_ValueError, "set_parallel_threshold(min_elements): must be >= 0");
        return NULL;
    }
    atomic_store_explicit(&hk_parallel_threshold_override, min_el, memory_order_relaxed);
    return PyLong_FromSsize_t(min_el);
}

// get_parallel_threshold() -> int: return the override threshold (0 means family defaults).
static PyObject *binding_get_parallel_threshold(PyObject *module, PyObject *unused) {
    (void)module;
    (void)unused;
    return PyLong_FromSsize_t(atomic_load_explicit(&hk_parallel_threshold_override, memory_order_relaxed));
}

// isa_info() -> dict: active runtime ISA tier and x86-64 capability metadata.
static PyObject *binding_isa_info(PyObject *module, PyObject *unused) {
    (void)module;
    (void)unused;
    const hk_x86_caps_info *caps = hk_x86_caps();
#if defined(__aarch64__)
    const char *arch = "arm64";
#elif defined(__x86_64__)
    const char *arch = "x86_64";
#else
    const char *arch = "other";
#endif
    const char *label = caps->label != NULL ? caps->label : "";
    const char *note = caps->note != NULL ? caps->note : "";
    return Py_BuildValue(
        "{s:s,s:i,s:i,s:O,s:O,s:s,s:s}",
        "arch", arch,
        "level", (int)caps->level,
        "hw_level", (int)caps->hw_level,
        "throttled_intel", caps->throttled_intel ? Py_True : Py_False,
        "forced_override", caps->forced_override ? Py_True : Py_False,
        "label", label,
        "note", note
    );
}

static PyMethodDef binding_methods[] = {
    {"hooks", binding_hooks, METH_NOARGS, "Return the name of every hook, deepest first."},
    {"apply", binding_apply, METH_O, "Point NumPy at the binding for one hook."},
    {"remove", binding_remove, METH_O, "Put NumPy's own pointer back for one hook."},
    {"applied", binding_applied, METH_O, "Return whether a hook is in place."},
    {"kernel_names", binding_kernel_names, METH_NOARGS, "Return kernel counter names in index order."},
    {"taken_at", binding_taken_at, METH_O, "Return taken counts for a tuple of kernel indices."},
    {"counters", binding_counters, METH_NOARGS, "Return (calls taken per kernel, calls passed on per operation)."},
    {"reset_counters", binding_reset_counters, METH_NOARGS, "Set every counter to zero."},
    {"forget", (PyCFunction)(void (*)(void))binding_forget, METH_FASTCALL, "Take calls off a kernel's counter."},
    {"forget_passed", (PyCFunction)(void (*)(void))binding_forget_passed, METH_FASTCALL,
     "Take calls off an operation's passed-on counter."},
    {"set_inexact", binding_set_inexact, METH_O, "Allow or forbid kernels that are not bit-identical to NumPy."},
    {"set_threads", binding_set_threads, METH_O, "Configure worker threads for eager multi-core execution."},
    {"get_threads", binding_get_threads, METH_NOARGS, "Return the configured eager worker thread count."},
    {"set_parallel_threshold", binding_set_parallel_threshold, METH_O, "Override per-family parallel threshold (0 = default)."},
    {"get_parallel_threshold", binding_get_parallel_threshold, METH_NOARGS, "Return the parallel threshold override (0 = default)."},
    {"isa_info", binding_isa_info, METH_NOARGS, "Return the active runtime ISA tier and capability metadata."},
    {"set_profiling", hk_binding_set_profiling, METH_O, "Start or stop recording why calls are left to NumPy."},
    {"profile_mark", hk_binding_profile_mark, METH_NOARGS, "Open a watched call on this thread."},
    {"profile_outcome", hk_binding_profile_outcome, METH_NOARGS, "Close this thread's innermost watched call and say what it came to."},
    {"profile_passes", hk_binding_profile_passes, METH_NOARGS, "Return the calls left to NumPy, by operation and trail."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef binding_module = {
    PyModuleDef_HEAD_INIT, "_binding", "Pointer switching and counters for hotkernels.", -1, binding_methods,
    NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__binding(void) {
    import_array();
    import_umath();
    hk_ndarray_type = &PyArray_Type;
    hk_init_kernel_dispatch(hk_x86_caps());
    PyObject *pool_mod = PyImport_ImportModule("hotkernels._pool");
    if (pool_mod != NULL) {
        PyObject *cap = PyObject_GetAttrString(pool_mod, "_C_API");
        if (cap != NULL && PyCapsule_IsValid(cap, HK_POOL_CAPSULE_NAME)) {
            const hk_pool_api *pool_api = (const hk_pool_api *)PyCapsule_GetPointer(cap, HK_POOL_CAPSULE_NAME);
            if (pool_api != NULL && pool_api->version == HK_POOL_API_VERSION) {
                hk_pool = pool_api;
            }
        }
        Py_XDECREF(cap);
        Py_DECREF(pool_mod);
    }
    if (PyErr_Occurred()) PyErr_Clear();
    return PyModule_Create(&binding_module);
}
