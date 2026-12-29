/* Tape guard verification, return materialization, and VM execution. */
#include "_replay_internal.h"
#include "_fused_internal.h"
#include <stdatomic.h>

/* ------------------------------------------------------------------------- */
/* Guard checking                                                            */
/* ------------------------------------------------------------------------- */

/* Accept `obj` only if the engine can read (and, where the tape writes it, write) its elements
 * exactly as recorded: type, shape, strides, native byte order, alignment, writeable flag.
 * A refused array makes the call run in plain NumPy, which raises NumPy's own error if there is one. */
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
    /* Views and copies keep the metadata of a dtype, and the results of a tape have none. */
    if (PyDataType_METADATA(PyArray_DESCR(arr)) != NULL) {
        return 0;
    }
    int flags = PyArray_FLAGS(arr);
    if ((flags & in->required_flags) != in->required_flags || (flags & in->forbidden_flags) != 0 ||
        !PyArray_ISNOTSWAPPED(arr)) {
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
    buf_byte_extent(b, &min_off, &max_off);
    *lo = (uintptr_t)((intptr_t)data + min_off);
    *hi = (uintptr_t)((intptr_t)data + max_off);
}

static int
lazy_observer_active(const InputSpec *in)
{
    if (in->lazy_graph_mod == NULL) {
        return 1;
    }
    PyObject *obs = PyObject_GetAttr(in->lazy_graph_mod, replay_str_observer);
    if (obs == NULL) {
        PyErr_Clear();
        return 1;
    }
    int active = (obs != Py_None);
    Py_DECREF(obs);
    return active;
}

/* C mirror of `prototypes.lazy.array.concrete_leaf` / `mutable_concrete_leaf`.
 * Keep checks aligned with that single ownership contract in `array.py`. */
static PyObject *
extract_lazy_array_c(PyObject *arg, const InputSpec *in, int require_mutable)
{
    if (PyArray_CheckExact(arg)) {
        if (require_mutable && !PyArray_ISWRITEABLE((PyArrayObject *)arg)) {
            return NULL;
        }
        return Py_NewRef(arg);
    }
    if (in->lazy_array_type == NULL || !PyObject_TypeCheck(arg, (PyTypeObject *)in->lazy_array_type)) {
        return NULL;
    }
    PyObject *steps = PyObject_GetAttr(arg, replay_str__steps);
    if (steps == NULL) {
        PyErr_Clear();
        return NULL;
    }
    int no_steps = (PyTuple_CheckExact(steps) && PyTuple_GET_SIZE(steps) == 0);
    Py_DECREF(steps);
    if (!no_steps) {
        return NULL;
    }
    if (require_mutable && lazy_observer_active(in)) {
        return NULL;
    }
    PyObject *held = PyObject_GetAttr(arg, replay_str__held);
    if (held == NULL) {
        PyErr_Clear();
        return NULL;
    }
    if (PyArray_CheckExact(held)) {
        PyObject *seen = PyObject_GetAttr(arg, replay_str__seen);
        if (seen == NULL) {
            PyErr_Clear();
            Py_DECREF(held);
            return NULL;
        }
        int not_strict = (seen == Py_None) ||
            (PyTuple_CheckExact(seen) && PyTuple_GET_SIZE(seen) >= 2 &&
             PyTuple_GET_ITEM(seen, 1) == Py_False);
        Py_DECREF(seen);
        if (!not_strict) {
            Py_DECREF(held);
            return NULL;
        }
        if (require_mutable && !PyArray_ISWRITEABLE((PyArrayObject *)held)) {
            Py_DECREF(held);
            return NULL;
        }
        return held;
    }
    if (in->lazy_cell_type != NULL && (PyObject *)Py_TYPE(held) == in->lazy_cell_type) {
        PyObject *node = PyObject_GetAttr(held, replay_str_node);
        if (node == NULL) {
            PyErr_Clear();
            Py_DECREF(held);
            return NULL;
        }
        PyObject *op = PyObject_GetAttr(node, replay_str_operation);
        if (op == NULL) {
            PyErr_Clear();
            Py_DECREF(node);
            Py_DECREF(held);
            return NULL;
        }
        int op_ok = (op == Py_None);
        Py_DECREF(op);
        if (!op_ok) {
            Py_DECREF(node);
            Py_DECREF(held);
            return NULL;
        }
        PyObject *fail = PyObject_GetAttr(node, replay_str_failure);
        if (fail == NULL) {
            PyErr_Clear();
            Py_DECREF(node);
            Py_DECREF(held);
            return NULL;
        }
        int fail_ok = (fail == Py_None);
        Py_DECREF(fail);
        if (!fail_ok) {
            Py_DECREF(node);
            Py_DECREF(held);
            return NULL;
        }
        PyObject *strict = PyObject_GetAttr(node, replay_str_strict);
        if (strict == NULL) {
            PyErr_Clear();
            Py_DECREF(node);
            Py_DECREF(held);
            return NULL;
        }
        int not_strict = (strict == Py_False);
        Py_DECREF(strict);
        if (!not_strict) {
            Py_DECREF(node);
            Py_DECREF(held);
            return NULL;
        }
        if (require_mutable) {
            /* Exclusive ownership: held is referenced only by arg._held + local held,
             * and node is referenced only by held.node + local node. */
            if (Py_REFCNT(held) != 2 || Py_REFCNT(node) != 2) {
                Py_DECREF(node);
                Py_DECREF(held);
                return NULL;
            }
            PyObject *doubted = PyObject_GetAttr(held, replay_str_doubted);
            if (doubted == NULL) {
                PyErr_Clear();
                Py_DECREF(node);
                Py_DECREF(held);
                return NULL;
            }
            int doubted_ok = (doubted == Py_False);
            Py_DECREF(doubted);
            if (!doubted_ok) {
                Py_DECREF(node);
                Py_DECREF(held);
                return NULL;
            }
            PyObject *exposed = PyObject_GetAttr(node, replay_str_exposed);
            if (exposed == NULL) {
                PyErr_Clear();
                Py_DECREF(node);
                Py_DECREF(held);
                return NULL;
            }
            int not_exposed = (exposed == Py_False);
            Py_DECREF(exposed);
            if (!not_exposed) {
                Py_DECREF(node);
                Py_DECREF(held);
                return NULL;
            }
            PyObject *doubtful = PyObject_GetAttr(held, replay_str_doubtful);
            if (doubtful == NULL) {
                PyErr_Clear();
                Py_DECREF(node);
                Py_DECREF(held);
                return NULL;
            }
            int doubtful_ok = (doubtful == Py_None);
            if (!doubtful_ok && PyList_CheckExact(doubtful)) {
                doubtful_ok = 1;
                Py_ssize_t n_d = PyList_GET_SIZE(doubtful);
                for (Py_ssize_t di = 0; di < n_d; di++) {
                    if (!weakref_is_dead(PyList_GET_ITEM(doubtful, di))) {
                        doubtful_ok = 0;
                        break;
                    }
                }
            }
            Py_DECREF(doubtful);
            if (!doubtful_ok) {
                Py_DECREF(node);
                Py_DECREF(held);
                return NULL;
            }
        }
        Py_DECREF(held);
        PyObject *val = PyObject_GetAttr(node, replay_str_value);
        Py_DECREF(node);
        if (val == NULL) {
            PyErr_Clear();
            return NULL;
        }
        /* Mirror `mutable_concrete_leaf`: reject if a direct ndarray view shares `node.value`. */
        if (require_mutable && Py_REFCNT(val) != 2) {
            Py_DECREF(val);
            return NULL;
        }
        if (PyArray_CheckExact(val) && (!require_mutable || PyArray_ISWRITEABLE((PyArrayObject *)val))) {
            return val;
        }
        Py_DECREF(val);
        return NULL;
    }
    Py_DECREF(held);
    return NULL;
}

/* Bind an array input to this call. The strong reference to `obj` (and `cached_owned` for the
 * array inside a lazy input) keeps the data pointer valid while a kernel runs without the
 * interpreter lock: another thread can rebind a dictionary entry or resize the array then. */
static inline void
bind_input_array(Tape *t, InputSpec *in, PyObject *obj, PyArrayObject *arr, void *data)
{
    Py_XSETREF(in->cur_obj, Py_NewRef(obj));
    in->cur_arr = arr;
    t->live_ptrs[in->buf_id] = data;
}

static void
tape_release_inputs(Tape *t)
{
    for (int i = 0; i < t->n_inputs; i++) {
        t->inputs[i].cur_arr = NULL;
        Py_CLEAR(t->inputs[i].cached_owned);
        Py_CLEAR(t->inputs[i].cur_obj);
    }
}

/* Extract the array of a lazy input, check it, and bind it to this call. */
static int
bind_lazy_input(Tape *t, InputSpec *in, PyObject *obj)
{
    if (obj == NULL) {
        return 0;
    }
    /* Reading the attributes of a lazy array can run Python code, so hold `obj` first. */
    Py_XSETREF(in->cur_obj, Py_NewRef(obj));
    PyObject *arr = extract_lazy_array_c(obj, in, t->bufs[in->buf_id].mutated);
    if (arr == NULL) {
        return 0;
    }
    void *ptr = NULL;
    if (!check_ndarray(arr, in, &ptr)) {
        Py_DECREF(arr);
        return 0;
    }
    Py_XSETREF(in->cached_owned, arr);
    bind_input_array(t, in, obj, (PyArrayObject *)arr, ptr);
    return 1;
}

/* Say whether a dictionary holds exactly these keys in this order. The traced function may have
 * iterated over it, or asked for its length. */
static int
dict_has_keys(PyObject *dict, PyObject *keys)
{
    if (PyDict_GET_SIZE(dict) != PyTuple_GET_SIZE(keys)) {
        return 0;
    }
    PyObject *key, *value;
    Py_ssize_t pos = 0, i = 0;
    while (PyDict_Next(dict, &pos, &key, &value)) {
        PyObject *want = PyTuple_GET_ITEM(keys, i++);
        if (key != want && !(PyUnicode_CheckExact(key) && PyUnicode_Compare(key, want) == 0)) {
            return 0;
        }
    }
    return 1;
}

static int
tape_check_guards_inner(Tape *t, struct _PyInterpreterFrame *frame, PyObject *f_globals, PyObject *f_builtins)
{
    t->err_mask = replay_current_err_mask();
    if ((t->err_mask & FP_OTHER_BUFFER) != 0) {
        return 0;
    }
    /* 1. Builtins & globals dict watches.
     * Fast path: 1 integer compare when dict was untouched.
     * Slow path (fresh exec scope or mutated globals): two-pass validation and
     * atomic rebind so a failed guard check never mutates t. */
    if (t->builtins_wd == NULL || !t->builtins_wd->alive ||
        f_builtins != t->expected_builtins) {
        return 0;
    }
    if (t->builtins_wd->ver != t->builtins_ver) {
        uint64_t ver = t->builtins_wd->ver;
        if (!replay_builtin_guards_match(t, f_builtins)) {
            return 0;
        }
        t->builtins_ver = ver;
    }
    if (t->numpy_wd != NULL && t->numpy_wd->ver != t->numpy_ver) {
        uint64_t ver = t->numpy_wd->ver;
        if (!t->numpy_wd->alive || !replay_name_guards_match(t->numpy_guards, t->n_numpy_guards, t->numpy_wd->dict)) {
            return 0;
        }
        t->numpy_ver = ver;
    }
    /* The trace raised one of these flags, perhaps in an operation between constants that left nothing
     * on the tape. That was silent then, and would not be now. */
    if (t->silent_flags != 0 && (t->silent_flags & t->err_mask) != 0) {
        return 0;
    }

    int globals_rebind = (t->globals_wd == NULL || !t->globals_wd->alive || f_globals != t->expected_globals);
    if (globals_rebind || t->globals_wd->ver != t->globals_ver) {
        if (f_globals == NULL || !PyDict_Check(f_globals)) {
            return 0;
        }
        /* Pass 1: read-only validation of the array inputs, then of all global guards. Reading a
         * lazy array can run Python code that changes the globals, so nothing that can do so may
         * come between the guards and the version stored in pass 2. */
        for (int i = 0; i < t->n_inputs; i++) {
            const InputSpec *in = &t->inputs[i];
            if (in->kind != IN_GLOBAL_ARRAY && in->kind != IN_GLOBAL_LAZY_ARRAY) {
                continue;
            }
            PyObject *cur = PyDict_GetItemWithError(f_globals, in->key);
            if (cur == NULL) {
                if (PyErr_Occurred()) PyErr_Clear();
                return 0;
            }
            PyObject *arr;
            if (in->kind == IN_GLOBAL_ARRAY) {
                arr = Py_NewRef(cur);
            } else {
                Py_INCREF(cur);
                arr = extract_lazy_array_c(cur, in, t->bufs[in->buf_id].mutated);
                Py_DECREF(cur);
                if (arr == NULL) {
                    return 0;
                }
            }
            void *ptr = NULL;
            int ok = check_ndarray(arr, in, &ptr);
            Py_DECREF(arr);
            if (!ok) {
                return 0;
            }
        }
        for (int i = 0; i < t->n_global_guards; i++) {
            const GlobalGuard *g = &t->global_guards[i];
            PyObject *cur = PyDict_GetItemWithError(f_globals, g->key);
            if (cur == NULL && PyErr_Occurred()) {
                PyErr_Clear();
                return 0;
            }
            switch (g->kind) {
            case GG_ABSENT:
                if (cur != NULL) {
                    return 0;
                }
                break;
            case GG_EXACT_REF:
                if (cur == NULL) {
                    return 0;
                }
                if (cur != g->obj && !replay_primitive_equal(cur, g->obj, 0)) {
                    return 0;
                }
                break;
            case GG_WEAKREF:
                if (!weakref_matches_ptr(g->obj, cur)) {
                    return 0;
                }
                break;
            case GG_HELPER:
                if (!replay_helper_snapshot_matches(g, cur, f_globals, f_builtins)) {
                    return 0;
                }
                break;
            case GG_BOUND:
                if (cur == NULL || cur == Py_None || PyBool_Check(cur) || cur == Py_Ellipsis) {
                    return 0;
                }
                break;
            default:
                return 0;
            }
        }
        /* Pass 2: atomic rebind once all checks passed. Until the new version is stored, a helper that
         * cannot be noted only makes the next call compare everything again. */
        t->globals_ver = t->globals_wd != NULL ? t->globals_wd->ver - 1 : 0;
        for (int i = 0; i < t->n_helper_guards; i++) {
            PyObject *cur = PyDict_GetItemWithError(f_globals, t->global_guards[i].key);
            if (cur == NULL || !replay_helper_note_seen(&t->global_guards[i], cur)) {
                if (PyErr_Occurred()) PyErr_Clear();
                return 0;
            }
        }
        if (globals_rebind) {
            WatchedDict *new_wd = replay_watch_dict_acquire(f_globals);
            if (new_wd == NULL) {
                return 0;
            }
            replay_watched_dict_decref(t->globals_wd);
            t->globals_wd = new_wd;
            t->expected_globals = f_globals;
            t->globals_ver = new_wd->ver;
            replay_g_stats.globals_rebinds++;
        } else {
            t->globals_ver = t->globals_wd->ver;
        }
        for (int i = 0; i < t->n_inputs; i++) {
            if (t->inputs[i].kind == IN_GLOBAL_ARRAY) {
                PyObject *cur = PyDict_GetItemWithError(f_globals, t->inputs[i].key);
                if (cur == NULL) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    return 0;
                }
                t->inputs[i].cached_arr = (PyArrayObject *)cur;
            } else if (t->inputs[i].kind == IN_GLOBAL_LAZY_ARRAY) {
                PyObject *cur = PyDict_GetItemWithError(f_globals, t->inputs[i].key);
                if (cur == NULL) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    return 0;
                }
                t->inputs[i].cached_lazy_obj = cur;
            }
        }
    } else {
        for (int i = 0; i < t->n_helper_guards; i++) {
            if (!replay_helper_is_as_seen(&t->global_guards[i], f_globals, f_builtins)) {
                return 0;
            }
        }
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
            bind_input_array(t, in, arg, (PyArrayObject *)arg, ptr);
            break;
        }
        case IN_LAZY_ARRAY: {
            if (!bind_lazy_input(t, in, frame_local_get(frame, in->arg_idx))) {
                return 0;
            }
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
            if (!ok && !dict_has_keys(d, in->key)) {
                return 0;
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
            bind_input_array(t, in, obj, (PyArrayObject *)obj, ptr);
            break;
        }
        case IN_DICT_LAZY_ARRAY: {
            PyObject *obj;
            if (in->dict_fast_idx >= 0 && in->arg_idx < MAX_ARGS && dict_fast_ok[in->arg_idx]) {
                obj = in->cached_lazy_obj;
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
            if (!bind_lazy_input(t, in, obj)) {
                return 0;
            }
            break;
        }
        case IN_GLOBAL_ARRAY: {
            /* While the version holds, cached_arr is still bound in f_globals. It is compared again
             * because an earlier lazy input can have run Python code. */
            void *ptr = NULL;
            if (t->globals_wd->ver != t->globals_ver || !check_ndarray((PyObject *)in->cached_arr, in, &ptr)) {
                return 0;
            }
            bind_input_array(t, in, (PyObject *)in->cached_arr, in->cached_arr, ptr);
            break;
        }
        case IN_GLOBAL_LAZY_ARRAY: {
            if (t->globals_wd->ver != t->globals_ver || !bind_lazy_input(t, in, in->cached_lazy_obj)) {
                return 0;
            }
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
        case IN_DYN_INT: {
            int64_t val = 0;
            int64_t tagged = 0;
            if (frame_local_get_tagged_int(frame, in->arg_idx, &tagged)) {
                val = tagged;
            } else {
                PyObject *v = frame_local_get(frame, in->arg_idx);
                if (v == NULL || !PyLong_CheckExact(v)) {
                    return 0;
                }
                int overflow = 0;
                long long iv = PyLong_AsLongLongAndOverflow(v, &overflow);
                if (overflow) {
                    return 0;
                }
                val = (int64_t)iv;
            }
            if (val < in->expected_int || val > in->max_int) {
                return 0;
            }
            t->dyn_ints[in->dyn_offset] = (npy_intp)val;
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
            if (v == NULL || !PyFloat_CheckExact(v) || (in->same_object != NULL && v != in->same_object)) {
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
            if (v == NULL) {
                return 0;
            }
            if (in->expected_module_is_weakref) {
                if (!weakref_matches_ptr(in->expected_module, v)) {
                    return 0;
                }
            } else if (v != in->expected_module) {
                return 0;
            }
            break;
        }
        case IN_NP_FLOAT64: {
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || Py_TYPE(v) != &PyDoubleArrType_Type ||
                (in->same_object != NULL && v != in->same_object)) {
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
        case IN_SCALAR_BOOL: {
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || !PyBool_Check(v)) {
                return 0;
            }
            int b = (v == Py_True) ? 1 : 0;
            if (b != in->expected_bool) {
                return 0;
            }
            break;
        }
        case IN_SCALAR_COMPLEX: {
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || !PyComplex_CheckExact(v) || (in->same_object != NULL && v != in->same_object)) {
                return 0;
            }
            Py_complex z = PyComplex_AsCComplex(v);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return 0;
            }
            uint64_t rb, ib;
            memcpy(&rb, &z.real, sizeof(rb));
            memcpy(&ib, &z.imag, sizeof(ib));
            if (rb != in->expected_float_bits || ib != in->expected_imag_bits) {
                return 0;
            }
            break;
        }
        case IN_NP_SCALAR: {
            PyObject *v = frame_local_get(frame, in->arg_idx);
            if (v == NULL || (PyObject *)Py_TYPE(v) != in->expected_scalar_type ||
                (in->same_object != NULL && v != in->same_object)) {
                return 0;
            }
            unsigned char buf[16] = {0};
            PyArray_ScalarAsCtype(v, buf);
            if (memcmp(buf, in->expected_scalar_bytes, (size_t)in->expected_scalar_size) != 0) {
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

/* Check the guards and, when they pass, reserve the tape for the calling thread. A guard can run
 * Python code and so let another thread in, therefore the tape is reserved before the first one. */
int
replay_tape_check_guards(Tape *t, struct _PyInterpreterFrame *frame, PyObject *f_globals, PyObject *f_builtins)
{
    if (t->in_use) {
        return GUARDS_BUSY;
    }
    t->in_use = 1;
    if (tape_check_guards_inner(t, frame, f_globals, f_builtins)) {
        return GUARDS_PASSED;
    }
    tape_release_inputs(t);
    t->in_use = 0;
    return GUARDS_FAILED;
}

/* ------------------------------------------------------------------------- */
/* Return value materialization                                              */
/* ------------------------------------------------------------------------- */

/* New array for a buffer whose elements the engine writes with the strides recorded in `b`. */
static PyArrayObject *
new_output_array(const BufSpec *b)
{
    if (!b->custom_strides) {
        return (PyArrayObject *)PyArray_SimpleNew(b->ndim, b->dims, b->typenum);
    }
    return (PyArrayObject *)PyArray_New(&PyArray_Type, b->ndim, (npy_intp *)b->dims, b->typenum,
                                        (npy_intp *)b->strides, NULL, 0, 0, NULL);
}

/* New one-dimensional array of `n` elements that is a view of an array of shape (n, 1), as `np.nonzero`
 * returns it. */
static PyArrayObject *
new_column_view(npy_intp n, int typenum)
{
    npy_intp column[2] = {n, 1};
    PyObject *base = PyArray_SimpleNew(2, column, typenum);
    if (base == NULL) {
        return NULL;
    }
    npy_intp stride = (npy_intp)dtype_itemsize(typenum);
    PyObject *view = PyArray_New(&PyArray_Type, 1, &n, typenum, &stride, PyArray_DATA((PyArrayObject *)base), 0,
                                 NPY_ARRAY_WRITEABLE, NULL);
    if (view == NULL) {
        Py_DECREF(base);
        return NULL;
    }
    /* Takes the reference to `base`, also when it fails. */
    if (PyArray_SetBaseObject((PyArrayObject *)view, base) < 0) {
        Py_DECREF(view);
        return NULL;
    }
    return (PyArrayObject *)view;
}

/* Build one node of the return value. NULL without a Python exception means that this call has no
 * exact result here, and the caller runs the function in plain Python instead. */
static PyObject *
build_return_node(Tape *t, int idx)
{
    const RetNode *r = &t->rets[idx];
    switch (r->kind) {
    case RET_ARRAY: {
        const BufSpec *b = &t->bufs[r->slot];
        /* The array of a slot whose length depends on the data has room for the longest result, so it is
         * never returned itself. */
        if (b->len_dyn_idx < 0 && t->out_arrs[r->slot] != NULL) {
            return Py_NewRef((PyObject *)t->out_arrs[r->slot]);
        }
        if (b->len_dyn_idx < 0) {
            /* A rotation can leave the memory of a scratch buffer in this slot. */
            PyArrayObject *copy = new_output_array(b);
            if (copy == NULL) {
                return NULL;
            }
            if (b->nelems > 0) {
                replay_copy_strided_same_layout(t->live_ptrs[r->slot], PyArray_DATA(copy), b);
            }
            t->out_arrs[r->slot] = copy;
            return Py_NewRef((PyObject *)copy);
        }
        npy_intp cur_len = buf_active_nelems(t, b);
        if (cur_len < 0) {
            return NULL;
        }
        PyArrayObject *arr = r->base_slot >= 0 ? new_column_view(cur_len, b->typenum)
                                               : (PyArrayObject *)PyArray_SimpleNew(1, &cur_len, b->typenum);
        if (arr == NULL) {
            return NULL;
        }
        if (cur_len > 0) {
            memcpy(PyArray_DATA(arr), t->live_ptrs[r->slot],
                   (size_t)cur_len * (size_t)dtype_itemsize(b->typenum));
        }
        return (PyObject *)arr;
    }
    case RET_INPUT_ARRAY: {
        for (int i = 0; i < t->n_inputs; i++) {
            InputSpec *in = &t->inputs[i];
            if ((in->kind == IN_ARG_ARRAY || in->kind == IN_DICT_ARRAY || in->kind == IN_GLOBAL_ARRAY ||
                 in->kind == IN_LAZY_ARRAY || in->kind == IN_DICT_LAZY_ARRAY || in->kind == IN_GLOBAL_LAZY_ARRAY)
                    && in->buf_id == r->slot) {
                PyObject *ret_obj = in->cur_obj != NULL ? in->cur_obj : (PyObject *)in->cur_arr;
                if (ret_obj == NULL) {
                    return NULL;
                }
                return Py_NewRef(ret_obj);
            }
        }
        return NULL;
    }
    case RET_FLOAT:
        return PyFloat_FromDouble(scalar_as_double(&t->scalars[r->slot]));
    case RET_NP_FLOAT64: {
        PyObject *s = PyArrayScalar_New(Double);
        if (s != NULL) {
            PyArrayScalar_ASSIGN(s, Double, scalar_as_double(&t->scalars[r->slot]));
        }
        return s;
    }
    case RET_NP_SCALAR: {
        int tn = r->typenum > 0 ? r->typenum : t->scalars[r->slot].typenum;
        return replay_make_numpy_scalar_from_slot(&t->scalars[r->slot], tn);
    }
    case RET_DYN_INT: {
        int64_t v = (int64_t)t->dyn_ints[r->slot];
        if (r->typenum != 0) {
            ScalarVal sv;
            memset(&sv, 0, sizeof(sv));
            sv.typenum = NPY_INT64;
            sv.u.i64 = v;
            return replay_make_numpy_scalar_from_slot(&sv, NPY_INT64);
        }
        return PyLong_FromLongLong((long long)v);
    }
    case RET_VIEW: {
        if (r->slot < 0 || r->slot >= t->n_bufs || r->base_slot < 0 || r->base_slot >= t->n_bufs) {
            return NULL;
        }
        if (t->bufs[r->slot].out_of_bounds) {
            return NULL;
        }
        PyObject *base_obj = NULL;
        const BufSpec *base_spec = &t->bufs[r->base_slot];
        if (base_spec->kind == BUF_INPUT) {
            for (int i = 0; i < t->n_inputs; i++) {
                InputSpec *in = &t->inputs[i];
                if ((in->kind == IN_ARG_ARRAY || in->kind == IN_DICT_ARRAY || in->kind == IN_GLOBAL_ARRAY)
                        && in->buf_id == r->base_slot) {
                    base_obj = (PyObject *)in->cur_arr;
                    break;
                }
            }
        } else if (base_spec->kind == BUF_OUTPUT || base_spec->kind == BUF_LARGE_SCRATCH) {
            base_obj = (PyObject *)t->out_arrs[r->base_slot];
        }
        if (base_obj == NULL) {
            return NULL;
        }
        intptr_t total_off = 0;
        int cur = r->slot;
        int steps_guard = 0;
        while (cur != r->base_slot) {
            if (cur < 0 || cur >= t->n_bufs || steps_guard++ > t->n_bufs) {
                return NULL;
            }
            const BufSpec *bs = &t->bufs[cur];
            total_off += (intptr_t)bs->offset;
            for (int k = 0; k < bs->dyn_nterms; k++) {
                int slot = bs->dyn_slots[k];
                if (slot < 0 || slot >= t->n_dyn_ints) {
                    return NULL;
                }
                total_off += (intptr_t)bs->dyn_coeffs[k] * (intptr_t)t->dyn_ints[slot];
            }
            cur = bs->parent;
        }
        const BufSpec *vb = &t->bufs[r->slot];
        PyArray_Descr *descr = PyArray_DescrFromType(vb->typenum);
        if (descr == NULL) {
            return NULL;
        }
        int writeable = (PyArray_FLAGS((PyArrayObject *)base_obj) & NPY_ARRAY_WRITEABLE)
                            ? NPY_ARRAY_WRITEABLE : 0;
        char *data_ptr = (char *)PyArray_DATA((PyArrayObject *)base_obj) + total_off;
        PyObject *view_arr = PyArray_NewFromDescr(
            &PyArray_Type,
            descr,
            vb->ndim,
            vb->ndim > 0 ? (npy_intp *)vb->dims : NULL,
            vb->ndim > 0 ? (npy_intp *)vb->strides : NULL,
            data_ptr,
            writeable,
            NULL);
        if (view_arr == NULL) {
            return NULL;
        }
        if (PyArray_SetBaseObject((PyArrayObject *)view_arr, Py_NewRef(base_obj)) < 0) {
            Py_DECREF(view_arr);
            return NULL;
        }
        return view_arr;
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
    tape_release_inputs(t);
}

/* Recompute the address of one view from its parent. A dynamic view that leaves its root buffer
 * is marked instead of refused: a view can be stale before the loop that moves it has started, and
 * only an operation that uses it then has to give up. Returns 1 if the view is inside its root. */
static int
refresh_view(Tape *t, int i)
{
    BufSpec *b = &t->bufs[i];
    const BufSpec *parent = &t->bufs[b->parent];
    void *root_ptr = t->live_ptrs[b->root];
    int inside = !parent->out_of_bounds;
    npy_intp off = (npy_intp)((intptr_t)t->live_ptrs[b->parent] - (intptr_t)root_ptr) + b->offset;
    for (int k = 0; inside && k < b->dyn_nterms; k++) {
        npy_intp term;
        if (__builtin_mul_overflow(b->dyn_coeffs[k], t->dyn_ints[b->dyn_slots[k]], &term) ||
            __builtin_add_overflow(off, term, &off)) {
            inside = 0;
        }
    }
    if (inside && b->is_dynamic && b->nelems > 0) {
        inside = off >= b->root_offset_lo && off <= b->root_offset_hi;
    }
    b->out_of_bounds = !inside;
    t->live_ptrs[i] = inside ? (void *)((intptr_t)root_ptr + (intptr_t)off) : root_ptr;
    b->base_ptr = t->live_ptrs[i];
    return inside;
}

/* Recompute every view: at the start of a call and after a rotation moved root buffers. */
static void
refresh_views(Tape *t)
{
    t->n_out_of_bounds = 0;
    for (int i = 0; i < t->n_bufs; i++) {
        if (t->bufs[i].kind == BUF_VIEW) {
            t->n_out_of_bounds += !refresh_view(t, i);
        }
    }
}

/* Store a dynamic integer and move the views whose address depends on it. Every operation that
 * writes a `dyn_ints` slot goes through here. */
static inline void
set_dyn_int(Tape *t, int slot, npy_intp value)
{
    t->dyn_ints[slot] = value;
    if (!t->dyn_moves_views[slot]) {
        return;
    }
    t->n_out_of_bounds = 0;
    for (int i = 0; i < t->n_dyn_views; i++) {
        t->n_out_of_bounds += !refresh_view(t, t->dyn_views[i]);
    }
}

/* Value of the affine expression `const + sum(coeff * dyn[slot])` of axis `d`. Returns 0 when it
 * does not fit: a wrapped value could look like a valid index. */
static inline int
affine_index(const TapeOp *op, int d, const npy_intp *dyn, npy_intp *out)
{
    npy_intp idx = op->idx_const[d];
    for (int k = 0; k < op->idx_nterms[d]; k++) {
        npy_intp term;
        if (__builtin_mul_overflow(op->idx_coeffs[d][k], dyn[op->idx_slots[d][k]], &term) ||
            __builtin_add_overflow(idx, term, &idx)) {
            return 0;
        }
    }
    *out = idx;
    return 1;
}

static int
buf_out_of_bounds(const Tape *t, int buf_id)
{
    return buf_id >= 0 && t->bufs[buf_id].out_of_bounds;
}

/* 1 if `op` reads or writes a view that currently leaves its root buffer. */
static int
op_uses_out_of_bounds_view(const Tape *t, const TapeOp *op)
{
    if (op->opcode == OP_FUSED_PROGRAM) {
        const FusedProgSpec *fp = &t->fused_progs[op->fused_prog_idx];
        for (int j = 0; j < fp->n_arrays; j++) {
            if (buf_out_of_bounds(t, fp->array_bufs[j])) return 1;
        }
        for (int j = 0; j < fp->n_scalars; j++) {
            if (fp->scalar_kinds[j] == FUSED_SCALAR_ARRAY && buf_out_of_bounds(t, fp->scalar_slots[j])) return 1;
        }
    }
    if (op->opcode == OP_FUSED_SCALAR_LOOP) {
        const FlapProgram *p = &t->flaps[op->flap_index];
        for (int j = 0; j < p->n_steps; j++) {
            if ((p->steps[j].kind == FLAP_LOAD || p->steps[j].kind == FLAP_STORE) &&
                buf_out_of_bounds(t, p->steps[j].buf_id)) return 1;
        }
        return 0;
    }
    if (op->opcode == OP_TEMPORAL_STENCIL) {
        const TemporalStencilSpec *ts = &t->temporal_stencils[op->temporal_idx];
        for (int s = 0; s < ts->n_states; s++) {
            if (buf_out_of_bounds(t, ts->states[s].buf_id) ||
                buf_out_of_bounds(t, ts->states[s].ping_buf_id)) {
                return 1;
            }
        }
        if (buf_out_of_bounds(t, ts->rotate_ping_buf)) return 1;
        for (int c = 0; c < ts->n_consts; c++) {
            if (buf_out_of_bounds(t, ts->consts[c].buf_id)) return 1;
        }
        for (int si = 0; si < ts->n_steps; si++) {
            const TemporalStepSpec *st = &ts->steps[si];
            if (st->kind != TSTEP_FUSED) continue;
            for (int j = 0; j < st->n_scalars; j++) {
                if (st->scalar_kinds[j] == 2 && buf_out_of_bounds(t, st->scalar_slots[j])) {
                    return 1;
                }
            }
        }
        return 0;
    }
    for (int j = 0; j < MAX_FUSED_VECS; j++) {
        if (buf_out_of_bounds(t, op->in_bufs[j])) return 1;
    }
    return op->writes_buf && buf_out_of_bounds(t, op->out_buf);
}

/* End a call without a result: drop its outputs, shadows and references, and free the tape for
 * the next call. */
static void
tape_abandon(Tape *t)
{
    tape_discard_outputs(t);
    t->in_use = 0;
}

/* ------------------------------------------------------------------------- */
/* Temporal stencil tile scheduler and VM executor                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    const unsigned char *base_ptr;
    npy_intp row_stride;
    int r_off;
    int c_off;
} TemporalConstInfo;

typedef struct {
    const TemporalStencilSpec *ts;
    const unsigned char *in_ptrs[TS_MAX_STATES];
    unsigned char *out_ptrs[TS_MAX_STATES];
    unsigned char *out_cur_ptr;
    TemporalConstInfo consts[TS_MAX_CONSTS];
    int B_wave;
    int th_core;
    int tw_core;
    int n_tile_rows;
    int n_tile_cols;
    int num_tiles;
    size_t per_thread_bytes;
    size_t cp_scratch_bytes;
    int total_live_tile_arrays;
    int use_pool;
    _Atomic int next_tile;
    _Atomic int error_flag;
} TemporalTileCtx;

static inline int
ts_count_tiles(int total_sz, int core_sz)
{
    if (total_sz <= core_sz + 3) {
        return 1;
    }
    int q = total_sz / core_sz;
    int rem = total_sz % core_sz;
    return (rem >= 4) ? (q + 1) : q;
}

static inline void
ts_tile_bounds(int idx, int n_tiles, int core_sz, int total_sz, int *out_c0, int *out_c1)
{
    int c0 = idx * core_sz;
    int c1 = (idx + 1 == n_tiles) ? total_sz : (c0 + core_sz);
    *out_c0 = c0;
    *out_c1 = c1;
}

static inline int
ts_max_core_dim(int total_sz, int core_sz)
{
    if (total_sz <= core_sz + 3) {
        return total_sz;
    }
    int rem = total_sz % core_sz;
    if (rem > 0 && rem < 4) {
        return core_sz + rem;
    }
    return core_sz;
}

static inline int
ts_state_tile_arrays(const TemporalStencilSpec *ts, int B)
{
    if (B <= 1) {
        return 0;
    }
    if (ts->rotate_len == 0) {
        int depth = (B == 2) ? 1 : 2;
        return depth * ts->n_states;
    }
    if (ts->rotate_len == 2) {
        return (B == 2) ? 1 : 2;
    }
    if (B == 2) return 1;
    if (B == 3) return 2;
    return 3;
}

static int
ts_fits_budget(const TemporalStencilSpec *ts, int th_core, int tw_core,
               int B, size_t budget)
{
    const int H = ts->height;
    const int W = ts->width;
    const int elem = ts->elem_bytes;
    const int dy = ts->dy_minus + ts->dy_plus;
    const int dx = ts->dx_minus + ts->dx_plus;
    const int total_arrs = ts_state_tile_arrays(ts, B) + ts->n_scratch_2d;
    int max_th = ts_max_core_dim(H, th_core);
    int max_tw = ts_max_core_dim(W, tw_core);
    int halo_b = (B > 1) ? (B - 1) : 0;
    int th_a = max_th + halo_b * dy;
    int tw_a = max_tw + halo_b * dx;
    if (th_a > H) th_a = H;
    if (tw_a > W) tw_a = W;
    size_t row_b = (((size_t)tw_a * (size_t)elem) + 63U) & ~(size_t)63U;
    size_t total = (size_t)total_arrs * (size_t)th_a * row_b + (size_t)ts->max_cp_buffers * row_b;
    return total <= budget;
}

static void
choose_temporal_tile_params(const TemporalStencilSpec *ts, npy_intp trip, int eff_threads,
                            int *out_B, int *out_th, int *out_tw)
{
    const int H = ts->height;
    const int W = ts->width;
    const int dy = ts->dy_minus + ts->dy_plus;
    const int dx = ts->dx_minus + ts->dx_plus;

#if defined(__aarch64__)
    const size_t strip_budget = 512U * 1024U;
#else
    const size_t strip_budget = 384U * 1024U;
#endif

    static const int b_cands[7] = {8, 6, 5, 4, 3, 2, 1};
    static const int strip_th_cands[8] = {64, 48, 32, 24, 16, 12, 8, 4};
    static const int tile_tw_cands[14] = {512, 512, 256, 256, 256, 128, 128, 128, 64, 64, 64, 32, 16, 4};
    static const int tile_th_cands[14] = {48,  24,  48,  32,  16,  48,  32,  16,  32, 16, 8,  16, 8,  4};

    /* For t=1, prefer wide/tall 1D strips so halo recomputation and per-row dispatch stay tiny. */
    int min_strips = (eff_threads > 1) ? (eff_threads * 2) : 1;
    for (int spass = 0; spass < 2; spass++) {
        int req_strips = (spass == 0) ? min_strips : ((eff_threads > 1) ? eff_threads : 1);
        for (int bi = 0; bi < 7; bi++) {
            int B = b_cands[bi];
            if ((npy_intp)B > trip) continue;
            if (B == 1 && trip >= 2) continue;
            int min_halo_th = 2 * ((B > 1) ? (B - 1) : 0) * dy;
            for (int hi = 0; hi < 8; hi++) {
                int th_c = strip_th_cands[hi];
                if (th_c > H) th_c = H;
                if (th_c < 4) continue;
                if (H > 32 && th_c < min_halo_th) continue;
                int n_strips = ts_count_tiles(H, th_c);
                if (n_strips < req_strips && H > th_c + 3) continue;
                if (ts_fits_budget(ts, th_c, W, B, strip_budget)) {
                    *out_B = B;
                    *out_th = th_c;
                    *out_tw = W;
                    return;
                }
            }
        }
    }

    int min_tiles = (eff_threads > 1) ? eff_threads : 1;
    for (int pass = 0; pass < 2; pass++) {
        for (int bi = 0; bi < 7; bi++) {
            int B = b_cands[bi];
            if ((npy_intp)B > trip) continue;
            if (B == 1 && trip >= 2) continue;
            int min_halo_th = 2 * ((B > 1) ? (B - 1) : 0) * dy;
            int min_halo_tw = 2 * ((B > 1) ? (B - 1) : 0) * dx;
            for (int ti = 0; ti < 14; ti++) {
                int tw_c = tile_tw_cands[ti];
                int th_c = tile_th_cands[ti];
                if (tw_c > W) tw_c = W;
                if (th_c > H) th_c = H;
                if (tw_c < 4 || th_c < 4) continue;
                if (pass == 0) {
                    if (H > 32 && th_c < min_halo_th) continue;
                    if (W > 32 && tw_c < min_halo_tw) continue;
                    if (H >= 8 && W >= 8) {
                        int nt = ts_count_tiles(H, th_c) * ts_count_tiles(W, tw_c);
                        if (nt < min_tiles) continue;
                    }
                }
                if (ts_fits_budget(ts, th_c, tw_c, B, strip_budget)) {
                    *out_B = B;
                    *out_th = th_c;
                    *out_tw = tw_c;
                    return;
                }
            }
        }
    }

    *out_B = (trip >= 2) ? 2 : 1;
    *out_th = (H < 32) ? H : 32;
    *out_tw = (W < 256) ? W : 256;
}

static inline void
ts_copy_border_box(const TemporalStencilSpec *ts,
                   const unsigned char *src_base, int src_r0, int src_c0, size_t src_stride,
                   unsigned char *dst_base, int dst_r0, int dst_c0, size_t dst_stride,
                   int box_r0, int box_r1, int box_c0, int box_c1)
{
    if (box_r0 >= ts->int_r0 && box_r1 <= ts->int_r1 &&
        box_c0 >= ts->int_c0 && box_c1 <= ts->int_c1) {
        return;
    }
    const size_t elem = (size_t)ts->elem_bytes;
    const size_t full_row_bytes = (size_t)(box_c1 - box_c0) * elem;

    /* Top border rows [box_r0 .. min(box_r1, int_r0)) */
    int top_r1 = (box_r1 < ts->int_r0) ? box_r1 : ts->int_r0;
    for (int rr = box_r0; rr < top_r1; rr++) {
        memcpy(dst_base + (size_t)(rr - dst_r0) * dst_stride + (size_t)(box_c0 - dst_c0) * elem,
               src_base + (size_t)(rr - src_r0) * src_stride + (size_t)(box_c0 - src_c0) * elem,
               full_row_bytes);
    }

    /* Bottom border rows [max(box_r0, int_r1) .. box_r1) */
    int bot_r0 = (box_r0 > ts->int_r1) ? box_r0 : ts->int_r1;
    for (int rr = bot_r0; rr < box_r1; rr++) {
        memcpy(dst_base + (size_t)(rr - dst_r0) * dst_stride + (size_t)(box_c0 - dst_c0) * elem,
               src_base + (size_t)(rr - src_r0) * src_stride + (size_t)(box_c0 - src_c0) * elem,
               full_row_bytes);
    }

    /* Side border columns on interior rows [mid_r0 .. mid_r1) */
    int mid_r0 = (box_r0 > ts->int_r0) ? box_r0 : ts->int_r0;
    int mid_r1 = (box_r1 < ts->int_r1) ? box_r1 : ts->int_r1;
    if (mid_r0 < mid_r1) {
        if (box_c0 < ts->int_c0) {
            int left_c1 = (box_c1 < ts->int_c0) ? box_c1 : ts->int_c0;
            size_t lbytes = (size_t)(left_c1 - box_c0) * elem;
            for (int rr = mid_r0; rr < mid_r1; rr++) {
                memcpy(dst_base + (size_t)(rr - dst_r0) * dst_stride + (size_t)(box_c0 - dst_c0) * elem,
                       src_base + (size_t)(rr - src_r0) * src_stride + (size_t)(box_c0 - src_c0) * elem,
                       lbytes);
            }
        }
        if (box_c1 > ts->int_c1) {
            int right_c0 = (box_c0 > ts->int_c1) ? box_c0 : ts->int_c1;
            size_t rbytes = (size_t)(box_c1 - right_c0) * elem;
            for (int rr = mid_r0; rr < mid_r1; rr++) {
                memcpy(dst_base + (size_t)(rr - dst_r0) * dst_stride + (size_t)(right_c0 - dst_c0) * elem,
                       src_base + (size_t)(rr - src_r0) * src_stride + (size_t)(right_c0 - src_c0) * elem,
                       rbytes);
            }
        }
    }
}

static inline const unsigned char *
ts_resolve_operand(const TemporalStencilSpec *ts,
                   const TemporalTileCtx *ctx,
                   const TemporalOperandSpec *opd,
                   int sub,
                   unsigned char *const ring[TS_MAX_STATES][2],
                   unsigned char *const ring_rot[TS_MAX_ROTATE],
                   unsigned char *const scratch_2d[TS_MAX_SCRATCH_2D],
                   int tile_r0, int tile_c0, size_t tile_row_bytes,
                   size_t g_row_bytes,
                   int ir0, int ic0, npy_intp *out_stride)
{
    const size_t elem = (size_t)ts->elem_bytes;
    if (opd->kind == TOPERAND_STATE_CUR) {
        const unsigned char *base;
        int base_r0, base_c0;
        size_t stride;
        if (ts->rotate_len == 0) {
            if (sub == 0) {
                base = ctx->in_ptrs[opd->idx];
                base_r0 = 0;
                base_c0 = 0;
                stride = g_row_bytes;
            } else {
                base = ring[opd->idx][(sub - 1) & 1];
                base_r0 = tile_r0;
                base_c0 = tile_c0;
                stride = tile_row_bytes;
            }
        } else {
            int step_src = sub - (ts->rotate_len - 1 - opd->idx);
            if (step_src < 0) {
                base = ctx->in_ptrs[opd->idx + sub];
                base_r0 = 0;
                base_c0 = 0;
                stride = g_row_bytes;
            } else {
                base = ring_rot[step_src % ts->rotate_len];
                base_r0 = tile_r0;
                base_c0 = tile_c0;
                stride = tile_row_bytes;
            }
        }
        *out_stride = (npy_intp)stride;
        return base + (size_t)(ir0 + opd->dr - base_r0) * stride
                    + (size_t)(ic0 + opd->dc - base_c0) * elem;
    }
    if (opd->kind == TOPERAND_SCRATCH_2D) {
        const unsigned char *base = scratch_2d[opd->idx];
        *out_stride = (npy_intp)tile_row_bytes;
        return base + (size_t)(ir0 + opd->dr - tile_r0) * tile_row_bytes
                    + (size_t)(ic0 + opd->dc - tile_c0) * elem;
    }
    const TemporalConstInfo *ci = &ctx->consts[opd->idx];
    *out_stride = ci->row_stride;
    return ci->base_ptr + (npy_intp)(ir0 + opd->dr - ci->r_off) * ci->row_stride
                        + (npy_intp)(ic0 + opd->dc - ci->c_off) * (npy_intp)elem;
}

static int
ts_exec_one_tile(int tid, int tile_idx, TemporalTileCtx *ctx)
{
    const TemporalStencilSpec *ts = ctx->ts;
    const int H = ts->height;
    const int W = ts->width;
    const size_t elem = (size_t)ts->elem_bytes;
    const int B_wave = ctx->B_wave;

    int tr = tile_idx / ctx->n_tile_cols;
    int tc = tile_idx % ctx->n_tile_cols;
    int core_r0, core_r1, core_c0, core_c1;
    ts_tile_bounds(tr, ctx->n_tile_rows, ctx->th_core, H, &core_r0, &core_r1);
    ts_tile_bounds(tc, ctx->n_tile_cols, ctx->tw_core, W, &core_c0, &core_c1);

    const int halo_b = (B_wave > 1) ? (B_wave - 1) : 0;
    int tile_r0 = core_r0 - halo_b * ts->dy_minus;
    int tile_r1 = core_r1 + halo_b * ts->dy_plus;
    int tile_c0 = core_c0 - halo_b * ts->dx_minus;
    int tile_c1 = core_c1 + halo_b * ts->dx_plus;
    if (tile_r0 < 0) tile_r0 = 0;
    if (tile_r1 > H) tile_r1 = H;
    if (tile_c0 < 0) tile_c0 = 0;
    if (tile_c1 > W) tile_c1 = W;

    const int th_alloc = tile_r1 - tile_r0;
    const int tw_alloc = tile_c1 - tile_c0;
    const size_t tile_row_bytes = (((size_t)tw_alloc * elem) + 63U) & ~(size_t)63U;
    const size_t tile_bytes = (size_t)th_alloc * tile_row_bytes;
    const size_t g_row_bytes = (size_t)W * elem;

    unsigned char *ws = (ts->tile_workspace != NULL)
        ? (unsigned char *)ts->tile_workspace + (size_t)tid * ctx->per_thread_bytes
        : NULL;
    unsigned char *ring[TS_MAX_STATES][2] = {{NULL}};
    unsigned char *ring_rot[TS_MAX_ROTATE] = {NULL};
    unsigned char *scratch_2d[TS_MAX_SCRATCH_2D] = {NULL};

    if (B_wave >= 2) {
        if (ts->rotate_len == 0) {
            int depth = (B_wave == 2) ? 1 : 2;
            for (int s = 0; s < ts->n_states; s++) {
                for (int d = 0; d < depth; d++) {
                    ring[s][d] = ws; ws += tile_bytes;
                }
            }
        } else {
            int depth = ts_state_tile_arrays(ts, B_wave);
            for (int d = 0; d < depth; d++) {
                ring_rot[d] = ws; ws += tile_bytes;
            }
        }
    }
    for (int sc = 0; sc < ts->n_scratch_2d; sc++) {
        scratch_2d[sc] = ws; ws += tile_bytes;
    }
    unsigned char *cp_scratch = ws;

    int any_seed = 0;
    for (int s = 0; s < ts->n_states; s++) {
        if (ts->states[s].seed_borders) {
            any_seed = 1;
            break;
        }
    }

    if (B_wave >= 2 && any_seed) {
        if (ts->rotate_len == 0) {
            int depth = (B_wave == 2) ? 1 : 2;
            for (int s = 0; s < ts->n_states; s++) {
                if (!ts->states[s].seed_borders) continue;
                for (int d = 0; d < depth; d++) {
                    ts_copy_border_box(
                        ts, ctx->in_ptrs[s], 0, 0, g_row_bytes,
                        ring[s][d], tile_r0, tile_c0, tile_row_bytes,
                        tile_r0, tile_r1, tile_c0, tile_c1);
                }
            }
        } else {
            int depth = ts_state_tile_arrays(ts, B_wave);
            const unsigned char *g_src = ctx->in_ptrs[ts->rotate_len - 2];
            for (int d = 0; d < depth; d++) {
                ts_copy_border_box(
                    ts, g_src, 0, 0, g_row_bytes,
                    ring_rot[d], tile_r0, tile_c0, tile_row_bytes,
                    tile_r0, tile_r1, tile_c0, tile_c1);
            }
        }
    }

    const unsigned char *op_ptrs[TS_MAX_OPERANDS];
    npy_intp op_strides[TS_MAX_OPERANDS];

    for (int sub = 0; sub < B_wave; sub++) {
        const int rem_s = B_wave - 1 - sub;
        const int is_last = (sub == B_wave - 1);
        int act_r0 = core_r0 - rem_s * ts->dy_minus;
        int act_r1 = core_r1 + rem_s * ts->dy_plus;
        int act_c0 = core_c0 - rem_s * ts->dx_minus;
        int act_c1 = core_c1 + rem_s * ts->dx_plus;
        if (act_r0 < 0) act_r0 = 0;
        if (act_r1 > H) act_r1 = H;
        if (act_c0 < 0) act_c0 = 0;
        if (act_c1 > W) act_c1 = W;

        if (is_last && any_seed) {
            if (ts->rotate_len == 0) {
                for (int s = 0; s < ts->n_states; s++) {
                    if (!ts->states[s].seed_borders) continue;
                    if (B_wave == 1) {
                        ts_copy_border_box(
                            ts, ctx->in_ptrs[s], 0, 0, g_row_bytes,
                            ctx->out_ptrs[s], 0, 0, g_row_bytes,
                            core_r0, core_r1, core_c0, core_c1);
                    } else {
                        const unsigned char *t_src = ring[s][(B_wave - 2) & 1];
                        ts_copy_border_box(
                            ts, t_src, tile_r0, tile_c0, tile_row_bytes,
                            ctx->out_ptrs[s], 0, 0, g_row_bytes,
                            core_r0, core_r1, core_c0, core_c1);
                    }
                }
            } else {
                unsigned char *g_dst = (ts->rotate_len == 3 && B_wave >= 2)
                    ? ctx->out_cur_ptr : ctx->out_ptrs[0];
                if (B_wave == 1) {
                    ts_copy_border_box(
                        ts, ctx->in_ptrs[ts->rotate_len - 2], 0, 0, g_row_bytes,
                        g_dst, 0, 0, g_row_bytes,
                        core_r0, core_r1, core_c0, core_c1);
                } else {
                    const unsigned char *t_src = ring_rot[(B_wave - 2) % ts->rotate_len];
                    ts_copy_border_box(
                        ts, t_src, tile_r0, tile_c0, tile_row_bytes,
                        g_dst, 0, 0, g_row_bytes,
                        core_r0, core_r1, core_c0, core_c1);
                }
            }
        }

        int ir0 = (act_r0 > ts->int_r0) ? act_r0 : ts->int_r0;
        int ir1 = (act_r1 < ts->int_r1) ? act_r1 : ts->int_r1;
        int ic0 = (act_c0 > ts->int_c0) ? act_c0 : ts->int_c0;
        int ic1 = (act_c1 < ts->int_c1) ? act_c1 : ts->int_c1;

        if (ir0 < ir1 && ic0 < ic1) {
            npy_intp n_rows = (npy_intp)(ir1 - ir0);
            npy_intp n_cols = (npy_intp)(ic1 - ic0);

            for (int si = 0; si < ts->n_steps; si++) {
                const TemporalStepSpec *st = &ts->steps[si];
                unsigned char *out_base;
                int out_r0, out_c0;
                size_t out_row_stride;
                if (st->out_target_kind == TOUT_SCRATCH_2D) {
                    out_base = scratch_2d[st->out_target_idx];
                    out_r0 = tile_r0;
                    out_c0 = tile_c0;
                    out_row_stride = tile_row_bytes;
                } else if (is_last) {
                    out_base = (ts->rotate_len == 0)
                        ? ctx->out_ptrs[st->out_target_idx]
                        : ((ts->rotate_len == 3 && B_wave >= 2)
                           ? ctx->out_cur_ptr : ctx->out_ptrs[0]);
                    out_r0 = 0;
                    out_c0 = 0;
                    out_row_stride = g_row_bytes;
                } else {
                    out_base = (ts->rotate_len == 0)
                        ? ring[st->out_target_idx][sub & 1]
                        : ring_rot[sub % ts->rotate_len];
                    out_r0 = tile_r0;
                    out_c0 = tile_c0;
                    out_row_stride = tile_row_bytes;
                }
                unsigned char *out_ptr = out_base
                    + (size_t)(ir0 - out_r0) * out_row_stride
                    + (size_t)(ic0 - out_c0) * elem;

                if (st->kind == TSTEP_FUSED) {
                    for (int oi = 0; oi < st->n_operands; oi++) {
                        op_ptrs[oi] = ts_resolve_operand(
                            ts, ctx, &st->operands[oi], sub,
                            ring, ring_rot, scratch_2d,
                            tile_r0, tile_c0, tile_row_bytes, g_row_bytes,
                            ir0, ic0, &op_strides[oi]);
                    }
                    if (!ts->exec_tile_fn(st->cp_ptr, op_ptrs, op_strides,
                                          st->resolved_numbers, out_ptr,
                                          (npy_intp)out_row_stride, n_rows, n_cols,
                                          cp_scratch, NULL)) {
                        return 1; /* declined (e.g., has_inexact gated off) */
                    }
                } else {
                    npy_intp src_stride = 0;
                    const unsigned char *src_ptr = ts_resolve_operand(
                        ts, ctx, &st->copy_src, sub,
                        ring, ring_rot, scratch_2d,
                        tile_r0, tile_c0, tile_row_bytes, g_row_bytes,
                        ir0, ic0, &src_stride);
                    size_t cbytes = (size_t)n_cols * elem;
                    for (npy_intp r = 0; r < n_rows; r++) {
                        memmove(out_ptr + (size_t)r * out_row_stride,
                                src_ptr + r * src_stride,
                                cbytes);
                    }
                }
            }
        }

        for (int bi = 0; bi < ts->n_boundaries; bi++) {
            const TemporalBoundarySpec *bd = &ts->boundaries[bi];
            unsigned char *dst_base;
            int dst_r0, dst_c0;
            size_t dst_row_stride;
            if (is_last) {
                dst_base = (ts->rotate_len == 0)
                    ? ctx->out_ptrs[bd->state_idx]
                    : ((ts->rotate_len == 3 && B_wave >= 2)
                       ? ctx->out_cur_ptr : ctx->out_ptrs[0]);
                dst_r0 = 0;
                dst_c0 = 0;
                dst_row_stride = g_row_bytes;
            } else {
                dst_base = (ts->rotate_len == 0)
                    ? ring[bd->state_idx][sub & 1]
                    : ring_rot[sub % ts->rotate_len];
                dst_r0 = tile_r0;
                dst_c0 = tile_c0;
                dst_row_stride = tile_row_bytes;
            }

            if (bd->axis == 0) {
                int br0 = (bd->lo > act_r0) ? bd->lo : act_r0;
                int br1 = (bd->hi < act_r1) ? bd->hi : act_r1;
                if (br0 < br1 && act_c0 < act_c1) {
                    int ncols = act_c1 - act_c0;
                    size_t coff = (size_t)(act_c0 - dst_c0) * elem;
                    if (bd->kind == TBOUND_FILL) {
                        if (elem == 8) {
                            uint64_t val64;
                            memcpy(&val64, bd->resolved_fill, 8);
                            for (int rr = br0; rr < br1; rr++) {
                                unsigned char *rowp = dst_base + (size_t)(rr - dst_r0) * dst_row_stride + coff;
                                if (val64 == 0) {
                                    memset(rowp, 0, (size_t)ncols * 8U);
                                } else {
                                    for (int c = 0; c < ncols; c++) {
                                        memcpy(rowp + (size_t)c * 8U, &val64, 8);
                                    }
                                }
                            }
                        } else {
                            uint32_t val32;
                            memcpy(&val32, bd->resolved_fill, 4);
                            for (int rr = br0; rr < br1; rr++) {
                                unsigned char *rowp = dst_base + (size_t)(rr - dst_r0) * dst_row_stride + coff;
                                if (val32 == 0) {
                                    memset(rowp, 0, (size_t)ncols * 4U);
                                } else {
                                    for (int c = 0; c < ncols; c++) {
                                        memcpy(rowp + (size_t)c * 4U, &val32, 4);
                                    }
                                }
                            }
                        }
                    } else {
                        if (bd->src_offset < act_r0 || bd->src_offset >= act_r1) {
                            return 2;
                        }
                        const unsigned char *src_row = dst_base
                            + (size_t)(bd->src_offset - dst_r0) * dst_row_stride + coff;
                        size_t cbytes = (size_t)ncols * elem;
                        for (int rr = br0; rr < br1; rr++) {
                            unsigned char *dst_row = dst_base
                                + (size_t)(rr - dst_r0) * dst_row_stride + coff;
                            memmove(dst_row, src_row, cbytes);
                        }
                    }
                }
            } else {
                int bc0 = (bd->lo > act_c0) ? bd->lo : act_c0;
                int bc1 = (bd->hi < act_c1) ? bd->hi : act_c1;
                if (bc0 < bc1 && act_r0 < act_r1) {
                    if (bd->kind == TBOUND_FILL) {
                        if (elem == 8) {
                            uint64_t val64;
                            memcpy(&val64, bd->resolved_fill, 8);
                            for (int rr = act_r0; rr < act_r1; rr++) {
                                unsigned char *rowp = dst_base + (size_t)(rr - dst_r0) * dst_row_stride;
                                for (int cc = bc0; cc < bc1; cc++) {
                                    memcpy(rowp + (size_t)(cc - dst_c0) * 8U, &val64, 8);
                                }
                            }
                        } else {
                            uint32_t val32;
                            memcpy(&val32, bd->resolved_fill, 4);
                            for (int rr = act_r0; rr < act_r1; rr++) {
                                unsigned char *rowp = dst_base + (size_t)(rr - dst_r0) * dst_row_stride;
                                for (int cc = bc0; cc < bc1; cc++) {
                                    memcpy(rowp + (size_t)(cc - dst_c0) * 4U, &val32, 4);
                                }
                            }
                        }
                    } else {
                        if (bd->src_offset < act_c0 || bd->src_offset >= act_c1) {
                            return 2;
                        }
                        size_t src_coff = (size_t)(bd->src_offset - dst_c0) * elem;
                        for (int rr = act_r0; rr < act_r1; rr++) {
                            unsigned char *rowp = dst_base + (size_t)(rr - dst_r0) * dst_row_stride;
                            unsigned char tmp[8];
                            memcpy(tmp, rowp + src_coff, elem);
                            for (int cc = bc0; cc < bc1; cc++) {
                                memcpy(rowp + (size_t)(cc - dst_c0) * elem, tmp, elem);
                            }
                        }
                    }
                }
            }
        }
    }

    if (ts->rotate_len == 3 && B_wave >= 2) {
        const size_t core_copy_bytes = (size_t)(core_c1 - core_c0) * elem;
        const size_t core_tile_off = (size_t)(core_c0 - tile_c0) * elem;
        const size_t core_g_off = (size_t)core_c0 * elem;
        const unsigned char *src_prev = ring_rot[(B_wave - 2) % 3];
        unsigned char *g_prev = ctx->out_ptrs[0];
        for (int rr = core_r0; rr < core_r1; rr++) {
            memcpy(g_prev + (size_t)rr * g_row_bytes + core_g_off,
                   src_prev + (size_t)(rr - tile_r0) * tile_row_bytes + core_tile_off,
                   core_copy_bytes);
        }
    }
    return 0;
}

static void
ts_pool_worker_fn(int tid, int n_threads, void *vctx)
{
    (void)n_threads;
    TemporalTileCtx *ctx = (TemporalTileCtx *)vctx;
    for (;;) {
        if (atomic_load_explicit(&ctx->error_flag, memory_order_relaxed) != 0) {
            return;
        }
        int idx = atomic_fetch_add_explicit(&ctx->next_tile, 1, memory_order_relaxed);
        if (idx >= ctx->num_tiles) {
            return;
        }
        int rc = ts_exec_one_tile(tid, idx, ctx);
        if (rc != 0) {
            atomic_store_explicit(&ctx->error_flag, rc, memory_order_release);
            if (replay_pool_api != NULL) {
                replay_pool_api->set_error();
            }
            return;
        }
    }
}

/* Convert a scalar operand to the type that an operation reads. NumPy reports the flags of this conversion,
 * such as "overflow" of 1e300 beside a float32 array, also where it reports none of the operation itself.
 * Some loops, such as those of the comparisons, clear the flags, so they are read before the loop runs.
 *
 *   acc  flags of the call so far
 *
 * Returns 0 if there is no such conversion. */
static inline int
load_scalar(const ScalarVal *src, int typenum, void *dst, unsigned int *acc)
{
    if (!scalar_to_bytes(src, typenum, dst)) return 0;
    if (src->typenum != typenum) {
        /* The compiler must not move the conversion behind the reading of the flags. */
        __asm__ __volatile__("" : : "r"(dst) : "memory");
        *acc |= fp_flags_read();
    }
    return 1;
}

/* Returns: 1 = ok, 0 = runtime_fallback, -1 = OOM, -2 = fp_fallback. */
static int
exec_temporal_stencil(Tape *t, const TapeOp *op, PyThreadState *tstate,
                      unsigned int *acc_fp_flags, unsigned int err_mask)
{
    TemporalStencilSpec *ts = &t->temporal_stencils[op->temporal_idx];
    const npy_intp trip = (ts->count_dyn_idx >= 0) ? t->dyn_ints[ts->count_dyn_idx] : ts->n;
    if (trip <= 0) {
        return 1;
    }

    int n_threads = ts->get_threads_fn();
    if (n_threads < 1) n_threads = 1;
    if (n_threads > HK_POOL_MAX_THREADS) n_threads = HK_POOL_MAX_THREADS;
    if (replay_pool_api == NULL) n_threads = 1;

    int can_pool = (n_threads > 1 && replay_pool_api != NULL &&
                    (trip >= 4096 || (npy_intp)ts->height * (npy_intp)ts->width * trip >= 65536));
    int eff_threads = can_pool ? n_threads : 1;

    int B, th_core, tw_core;
    choose_temporal_tile_params(ts, trip, eff_threads, &B, &th_core, &tw_core);

    const int n_tile_rows = ts_count_tiles(ts->height, th_core);
    const int n_tile_cols = ts_count_tiles(ts->width, tw_core);
    const int num_tiles = n_tile_rows * n_tile_cols;

    int use_pool = (can_pool && num_tiles >= 2);
    int actual_threads = use_pool ? n_threads : 1;

    const int max_th_c = ts_max_core_dim(ts->height, th_core);
    const int max_tw_c = ts_max_core_dim(ts->width, tw_core);
    const int halo_b = (B > 1) ? (B - 1) : 0;
    int max_th_alloc = max_th_c + halo_b * (ts->dy_minus + ts->dy_plus);
    int max_tw_alloc = max_tw_c + halo_b * (ts->dx_minus + ts->dx_plus);
    if (max_th_alloc > ts->height) max_th_alloc = ts->height;
    if (max_tw_alloc > ts->width) max_tw_alloc = ts->width;

    const size_t elem = (size_t)ts->elem_bytes;
    const size_t max_row_bytes = (((size_t)max_tw_alloc * elem) + 63U) & ~(size_t)63U;
    const size_t one_tile_bytes = (size_t)max_th_alloc * max_row_bytes;
    const size_t span_row_bytes = (((size_t)FUSED_TILE_SPAN_BLOCK * elem) + 63U) & ~(size_t)63U;
    const size_t cp_slot_bytes = (max_row_bytes > span_row_bytes) ? max_row_bytes : span_row_bytes;
    const size_t cp_scratch_bytes = (size_t)ts->max_cp_buffers * cp_slot_bytes;
    const int total_live_tile_arrays = ts_state_tile_arrays(ts, B) + ts->n_scratch_2d;
    const size_t per_thread_bytes =
        ((size_t)total_live_tile_arrays * one_tile_bytes + cp_scratch_bytes + 63U) & ~(size_t)63U;
    const size_t need_bytes = (size_t)actual_threads * per_thread_bytes;

    if (need_bytes > 0 && ts->tile_workspace_bytes < need_bytes) {
        void *nw = NULL;
        if (posix_memalign(&nw, SCRATCH_ALIGN, need_bytes) != 0 || nw == NULL) {
            PyErr_NoMemory();
            return -1;
        }
        free(ts->tile_workspace);
        ts->tile_workspace = nw;
        ts->tile_workspace_bytes = need_bytes;
    }

    /* Pre-resolve invariant scalars and boundary fill values once before GIL release. */
    for (int si = 0; si < ts->n_steps; si++) {
        TemporalStepSpec *st = &ts->steps[si];
        if (st->kind != TSTEP_FUSED) continue;
        for (int sci = 0; sci < st->n_scalars; sci++) {
            int sk = st->scalar_kinds[sci];
            if (sk == 0) {
                st->resolved_numbers[sci] = st->scalar_consts[sci];
            } else if (sk == 1) {
                st->resolved_numbers[sci] = scalar_as_double(&t->scalars[st->scalar_slots[sci]]);
            } else {
                int slot = st->scalar_slots[sci];
                ScalarVal sv;
                copy_scalar_bytes(&sv, t->live_ptrs[slot], t->bufs[slot].typenum);
                st->resolved_numbers[sci] = scalar_as_double(&sv);
            }
        }
    }
    for (int bi = 0; bi < ts->n_boundaries; bi++) {
        TemporalBoundarySpec *bd = &ts->boundaries[bi];
        if (bd->kind == TBOUND_FILL) {
            const ScalarVal *sv = (bd->in_scalar0 >= 0) ? &t->scalars[bd->in_scalar0] : &bd->c0v;
            if (!load_scalar(sv, ts->typenum, bd->resolved_fill, acc_fp_flags)) {
                return 0;
            }
        }
    }

    TemporalTileCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ts = ts;
    ctx.th_core = th_core;
    ctx.tw_core = tw_core;
    ctx.n_tile_rows = n_tile_rows;
    ctx.n_tile_cols = n_tile_cols;
    ctx.num_tiles = num_tiles;
    ctx.per_thread_bytes = per_thread_bytes;
    ctx.cp_scratch_bytes = cp_scratch_bytes;
    ctx.total_live_tile_arrays = total_live_tile_arrays;
    ctx.use_pool = use_pool;
    for (int ci = 0; ci < ts->n_consts; ci++) {
        int bid = ts->consts[ci].buf_id;
        ctx.consts[ci].base_ptr = (const unsigned char *)t->live_ptrs[bid];
        ctx.consts[ci].row_stride = t->bufs[bid].strides[0];
        ctx.consts[ci].r_off = ts->consts[ci].r_off;
        ctx.consts[ci].c_off = ts->consts[ci].c_off;
    }

    /* Flush any pre-existing FP flags before running waves. */
    *acc_fp_flags |= fp_flags_read();
    fp_flags_clear();

    void **ptrs = t->live_ptrs;
    unsigned char *orig_ptrs[TS_MAX_STATES] = {NULL};
    unsigned char *cur_ptrs[TS_MAX_STATES] = {NULL};
    unsigned char *nxt_ptrs[TS_MAX_STATES] = {NULL};
    if (ts->rotate_len == 0) {
        for (int s = 0; s < ts->n_states; s++) {
            orig_ptrs[s] = (unsigned char *)ptrs[ts->states[s].buf_id];
            cur_ptrs[s] = orig_ptrs[s];
            nxt_ptrs[s] = (unsigned char *)ptrs[ts->states[s].ping_buf_id];
        }
    }

    npy_intp rem = trip;
    int wave_idx = 0;
    while (rem > 0) {
        if (interpreter_has_event(tstate)) {
            return 0;
        }
        int B_wave = (rem < (npy_intp)B) ? (int)rem : B;
        ctx.B_wave = B_wave;
        atomic_store_explicit(&ctx.next_tile, 0, memory_order_relaxed);
        atomic_store_explicit(&ctx.error_flag, 0, memory_order_relaxed);

        if (ts->rotate_len == 0) {
            for (int s = 0; s < ts->n_states; s++) {
                ctx.in_ptrs[s] = cur_ptrs[s];
                ctx.out_ptrs[s] = nxt_ptrs[s];
            }
        } else if (ts->rotate_len == 2) {
            ctx.in_ptrs[0] = (const unsigned char *)ptrs[ts->states[0].buf_id];
            ctx.out_ptrs[0] = (unsigned char *)ptrs[ts->states[1].buf_id];
        } else {
            ctx.in_ptrs[0] = (const unsigned char *)ptrs[ts->states[0].buf_id];
            ctx.in_ptrs[1] = (const unsigned char *)ptrs[ts->states[1].buf_id];
            ctx.out_ptrs[0] = (unsigned char *)ptrs[ts->states[2].buf_id];
            ctx.out_cur_ptr = (B_wave >= 2) ? (unsigned char *)ptrs[ts->rotate_ping_buf] : NULL;
        }

        unsigned int wave_norm_flags = 0;
        if (use_pool) {
            unsigned int hw = 0;
            int drc = 0;
            Py_BEGIN_ALLOW_THREADS
            drc = replay_pool_api->dispatch_nogil(actual_threads, ts_pool_worker_fn, &ctx, &hw);
            Py_END_ALLOW_THREADS
            int ef = atomic_load_explicit(&ctx.error_flag, memory_order_acquire);
            if (drc < 0 || ef != 0) {
                fp_flags_clear();
                return 0;
            }
            wave_norm_flags = fp_mask_from_fe((unsigned int)hk_hw_flags_to_fe(hw));
        } else {
            for (int idx = 0; idx < num_tiles; idx++) {
                int rc = ts_exec_one_tile(0, idx, &ctx);
                if (rc != 0) {
                    fp_flags_clear();
                    return 0;
                }
            }
            wave_norm_flags = fp_flags_read();
            fp_flags_clear();
        }

        *acc_fp_flags |= wave_norm_flags;
        if ((*acc_fp_flags & err_mask) != 0) {
            return -2;
        }

        if (ts->rotate_len == 0) {
            for (int s = 0; s < ts->n_states; s++) {
                unsigned char *tmp = cur_ptrs[s];
                cur_ptrs[s] = nxt_ptrs[s];
                nxt_ptrs[s] = tmp;
            }
        } else if (ts->rotate_len == 2) {
            int b0 = ts->states[0].buf_id;
            int b1 = ts->states[1].buf_id;
            void *p0 = ptrs[b0], *p1 = ptrs[b1];
            PyArrayObject *a0 = t->out_arrs[b0], *a1 = t->out_arrs[b1];
            ptrs[b0] = p1; t->out_arrs[b0] = a1; t->bufs[b0].base_ptr = p1;
            ptrs[b1] = p0; t->out_arrs[b1] = a0; t->bufs[b1].base_ptr = p0;
        } else {
            int b0 = ts->states[0].buf_id;
            int b1 = ts->states[1].buf_id;
            int b2 = ts->states[2].buf_id;
            if (B_wave == 1) {
                void *p0 = ptrs[b0], *p1 = ptrs[b1], *p2 = ptrs[b2];
                PyArrayObject *a0 = t->out_arrs[b0], *a1 = t->out_arrs[b1], *a2 = t->out_arrs[b2];
                ptrs[b0] = p1; t->out_arrs[b0] = a1; t->bufs[b0].base_ptr = p1;
                ptrs[b1] = p2; t->out_arrs[b1] = a2; t->bufs[b1].base_ptr = p2;
                ptrs[b2] = p0; t->out_arrs[b2] = a0; t->bufs[b2].base_ptr = p0;
            } else {
                int bp = ts->rotate_ping_buf;
                void *p0 = ptrs[b0], *p1 = ptrs[b1], *p2 = ptrs[b2], *pp = ptrs[bp];
                PyArrayObject *a0 = t->out_arrs[b0], *a1 = t->out_arrs[b1];
                PyArrayObject *a2 = t->out_arrs[b2], *ap = t->out_arrs[bp];
                ptrs[b0] = p2; t->out_arrs[b0] = a2; t->bufs[b0].base_ptr = p2;
                ptrs[b1] = pp; t->out_arrs[b1] = ap; t->bufs[b1].base_ptr = pp;
                ptrs[b2] = p0; t->out_arrs[b2] = a0; t->bufs[b2].base_ptr = p0;
                ptrs[bp] = p1; t->out_arrs[bp] = a1; t->bufs[bp].base_ptr = p1;
            }
        }

        rem -= (npy_intp)B_wave;
        wave_idx++;
    }

    if (ts->rotate_len == 0 && (wave_idx % 2) == 1) {
        size_t grid_bytes = (size_t)ts->height * (size_t)ts->width * elem;
        for (int s = 0; s < ts->n_states; s++) {
            memcpy(orig_ptrs[s], cur_ptrs[s], grid_bytes);
        }
    } else if (ts->rotate_len > 0) {
        refresh_views(t);
    }

    return 1;
}

/* Return codes for tape_execute:
 *   1 = success (result written to *out_result, shadows committed)
 *   0 = transactional fallback (FP exception or runtime bounds check, shadows discarded)
 *  -1 = allocation error (Python exception set, shadows discarded)
 */
/* Add the floating-point flags of the operation that just ran to those of the call. A comparison or a
 * maximum of a NaN raises "invalid" on some processors, and NumPy clears it, so it is cleared here too.
 *
 *   acc            flags of the call so far
 *   raises_no_flag whether NumPy reports no flag of that operation */
static inline void
keep_flags(unsigned int *acc, int raises_no_flag)
{
    unsigned int raised = fp_flags_read();
    if (raised == 0) return;
    if (raises_no_flag) {
        fp_flags_clear();
    } else {
        *acc |= raised;
    }
}

/* Say whether another thread could write to an array while a tape runs. The tape holds the
 * interpreter lock, but a loop of NumPy that another thread is in may have released it. */
static int
other_threads_exist(void)
{
    PyThreadState *head = PyInterpreterState_ThreadHead(PyInterpreterState_Get());
    return head != NULL && PyThreadState_Next(head) != NULL;
}

int
replay_tape_execute(Tape *t, PyObject **out_result)
{
    unsigned int err_mask = t->err_mask;
    PyThreadState *tstate = PyThreadState_Get();

    int may_race = other_threads_exist();

    /* Prepare buffer pointers: scratch is pre-allocated, outputs get fresh ndarrays,
     * and mutated input roots get private shadow buffers copied from the caller. */
    for (int i = 0; i < t->n_bufs; i++) {
        BufSpec *b = &t->bufs[i];
        t->out_arrs[i] = NULL;
        b->shadow_ptr = NULL;
        b->before_ptr = NULL;
        b->orig_ptr = NULL;
        if (b->kind == BUF_SCRATCH || b->kind == BUF_BITMASK) {
            t->live_ptrs[i] = b->scratch_ptr;
        } else if (b->kind == BUF_OUTPUT || b->kind == BUF_LARGE_SCRATCH) {
            PyArrayObject *arr = new_output_array(b);
            if (arr == NULL) {
                tape_abandon(t);
                return -1;
            }
            t->out_arrs[i] = arr;
            t->live_ptrs[i] = PyArray_DATA(arr);
        } else if (b->kind == BUF_INPUT && b->mutated && b->nelems > 0) {
            size_t raw_sz = b->shadow_strided ? b->shadow_span : b->nbytes;
            size_t alloc_sz = ((raw_sz + SCRATCH_ALIGN - 1) / SCRATCH_ALIGN) * SCRATCH_ALIGN;
            if (alloc_sz == 0) alloc_sz = SCRATCH_ALIGN;
            /* Another thread may be writing other elements of this array at this moment, in a loop of
             * NumPy that released the interpreter lock. The first contents tell what the tape changed. */
            int keep_before = may_race && !b->written_whole;
            void *shadow = NULL;
            if (posix_memalign(&shadow, SCRATCH_ALIGN, keep_before ? 2 * alloc_sz : alloc_sz) != 0 || shadow == NULL) {
                tape_abandon(t);
                PyErr_NoMemory();
                return -1;
            }
            if (b->shadow_strided) {
                void *shadow_base = (char *)shadow - b->shadow_min_off;
                replay_copy_strided_same_layout(t->live_ptrs[i], shadow_base, b);
                b->orig_ptr = t->live_ptrs[i];
                b->shadow_ptr = shadow;
                t->live_ptrs[i] = shadow_base;
            } else {
                memcpy(shadow, t->live_ptrs[i], b->nbytes);
                b->orig_ptr = t->live_ptrs[i];
                b->shadow_ptr = shadow;
                t->live_ptrs[i] = shadow;
            }
            if (keep_before) {
                b->before_ptr = (char *)shadow + alloc_sz;
                memcpy(b->before_ptr, shadow, raw_sz);
            }
        }
        if (b->kind != BUF_VIEW) {
            b->base_ptr = t->live_ptrs[i];
        }
    }
    refresh_views(t);

    fp_flags_clear();
    unsigned int acc_fp_flags = 0;

    void **ptrs = t->live_ptrs;
    ScalarVal *scalars = t->scalars;
    npy_intp *dyn = t->dyn_ints;

    int last_raises_no_flag = 0;
    int pc = 0;
    while (pc < t->n_ops) {
        const TapeOp *op = &t->ops[pc];
        if (t->n_out_of_bounds > 0 && op_uses_out_of_bounds_view(t, op)) goto runtime_fallback;
        /* Some of NumPy's loops (comparisons, negative, absolute) clear the flags when they start or
         * end, so what earlier operations raised is kept here before each one. */
        keep_flags(&acc_fp_flags, last_raises_no_flag);
        /* A few loops report an error as a Python exception, as an integer to a negative power. */
        if (PyErr_Occurred()) goto runtime_fallback;
        last_raises_no_flag = op->raises_no_flag;
        switch (op->opcode) {
        case OP_SET_DYN_CONST: {
            set_dyn_int(t, op->dyn_idx, op->m);
            pc += 1;
            continue;
        }
        case OP_LOOP_BEGIN: {
            set_dyn_int(t, op->dyn_idx, op->m);
            npy_intp trip = (op->count_dyn_idx >= 0) ? dyn[op->count_dyn_idx] : op->n;
            if (trip <= 0) {
                pc = (int)op->k + 1;
                continue;
            }
            pc += 1;
            continue;
        }
        case OP_LOOP_END: {
            npy_intp cur = dyn[op->dyn_idx];
            npy_intp trip = (op->count_dyn_idx >= 0) ? dyn[op->count_dyn_idx] : op->n;
            if (cur - op->m + 1 < trip) {
                /* A plain loop lets signal handlers run at each backward jump. A handler may raise, so the
                 * call starts again as plain Python, with the arrays as they were. Other threads wait until
                 * the loop is over: the tape works on copies, so what they wrote meanwhile would be lost. */
                if (interpreter_has_event(tstate)) goto runtime_fallback;
                set_dyn_int(t, op->dyn_idx, cur + 1);
                pc = (int)op->k + 1;
                continue;
            }
            pc += 1;
            continue;
        }
        case OP_ROTATE: {
            const RotateSpec *rs = &t->rotates[op->rotate_idx];
            void *old_ptrs[MAX_ROTATE_BUFS];
            PyArrayObject *old_arrs[MAX_ROTATE_BUFS];
            for (int r = 0; r < rs->count; r++) {
                int fb = rs->from_bufs[r];
                old_ptrs[r] = ptrs[fb];
                old_arrs[r] = t->out_arrs[fb];
            }
            for (int r = 0; r < rs->count; r++) {
                int tb = rs->to_bufs[r];
                ptrs[tb] = old_ptrs[r];
                t->out_arrs[tb] = old_arrs[r];
                t->bufs[tb].base_ptr = old_ptrs[r];
            }
            refresh_views(t);
            break;
        }
        case OP_GET_ELEM: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            if (op->fast_kind == FAST_GET_ELEM_1D_AFFINE) {
                npy_intp idx = dyn[op->dyn_idx];
                if (idx < 0) idx += op->n;
                if ((uint64_t)idx >= (uint64_t)op->n) goto runtime_fallback;
                npy_intp es = (npy_intp)dtype_itemsize(sb->typenum);
                const char *src = (const char *)ptrs[op->in_bufs[0]] + (idx * op->k + op->m) * es;
                copy_scalar_bytes(&scalars[op->out_buf], src, sb->typenum);
                break;
            }
            if (op->idx_ndim != sb->ndim) goto runtime_fallback;
            intptr_t off = 0;
            for (int d = 0; d < sb->ndim; d++) {
                npy_intp idx;
                if (!affine_index(op, d, dyn, &idx)) goto runtime_fallback;
                if (idx < 0) idx += sb->dims[d];
                if (idx < 0 || idx >= sb->dims[d]) goto runtime_fallback;
                off += (intptr_t)idx * (intptr_t)sb->strides[d];
            }
            const char *src = (const char *)ptrs[op->in_bufs[0]] + off;
            copy_scalar_bytes(&scalars[op->out_buf], src, sb->typenum);
            pc += 1;
            continue;
        }
        case OP_SET_ELEM: {
            const BufSpec *db = &t->bufs[op->out_buf];
            if (op->fast_kind == FAST_SET_ELEM_ADD_1D_AFFINE) {
                double *dst = (double *)ptrs[op->out_buf];
                npy_intp idx = dyn[op->dyn_idx];
                if (idx < 0) idx += op->n;
                if ((uint64_t)idx >= (uint64_t)op->n) goto runtime_fallback;
                dst[idx * op->k + op->m] += op->c0;
                break;
            }
            if (op->fast_kind == FAST_SET_ELEM_STATIC) {
                npy_intp es = (npy_intp)dtype_itemsize(db->typenum);
                char *dst = (char *)ptrs[op->out_buf] + op->m * es;
                if (op->in_scalar0 >= 0) {
                    unsigned char tmp[16];
                    if (!scalar_to_bytes(&scalars[op->in_scalar0], db->typenum, tmp)) goto runtime_fallback;
                    memcpy(dst, tmp, (size_t)es);
                } else {
                    if (!scalar_to_bytes(&op->c0v, db->typenum, dst)) goto runtime_fallback;
                }
                break;
            }
            if (op->fast_kind == FAST_SET_ELEM_1D_AFFINE) {
                double *dst = (double *)ptrs[op->out_buf];
                npy_intp idx = dyn[op->dyn_idx];
                if (idx < 0) idx += op->n;
                if ((uint64_t)idx >= (uint64_t)op->n) goto runtime_fallback;
                dst[idx * op->k + op->m] = op->c0;
                break;
            }
            if (op->idx_ndim != db->ndim) goto runtime_fallback;
            intptr_t off = 0;
            for (int d = 0; d < db->ndim; d++) {
                npy_intp idx;
                if (!affine_index(op, d, dyn, &idx)) goto runtime_fallback;
                if (idx < 0) idx += db->dims[d];
                if (idx < 0 || idx >= db->dims[d]) goto runtime_fallback;
                off += (intptr_t)idx * (intptr_t)db->strides[d];
            }
            char *dst = (char *)ptrs[op->out_buf] + off;
            if (op->in_scalar0 >= 0) {
                unsigned char tmp[16];
                if (!scalar_to_bytes(&scalars[op->in_scalar0], db->typenum, tmp)) goto runtime_fallback;
                memcpy(dst, tmp, (size_t)dtype_itemsize(db->typenum));
            } else {
                if (!scalar_to_bytes(&op->c0v, db->typenum, dst)) goto runtime_fallback;
            }
            pc += 1;
            continue;
        }
        case OP_MATMUL: {
            if (op->fast_kind == FAST_MATMUL_K1_F64) {
                /* `acc_fp_flags` has what the earlier operations raised. */
                fp_flags_clear();
                replay_outer_product_k1((const double *)ptrs[op->in_bufs[0]],
                                        (const double *)ptrs[op->in_bufs[1]],
                                        (double *)ptrs[op->out_buf], op->n, op->m,
                                        op->subop == MATMUL_KEEP_ZERO_SIGN ? -0.0 : 0.0);
                /* BLAS may round `0 + a * b` once, which gives a negative product that underflows another
                 * zero than two roundings do. */
                if (fp_flags_read() & FP_UNDERFLOW) goto runtime_fallback;
                break;
            }
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            if (op->fast_kind == FAST_MATMUL_2D_F64) {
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
            replay_exec_matmul_gen(&t->bufs[op->in_bufs[0]], &t->bufs[op->in_bufs[1]],
                                   &t->bufs[op->out_buf], fn, data);
            break;
        }
        case OP_UFUNC_UNARY: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            if (op->fast_kind == FAST_UNARY_DYN_CONTIG) {
                npy_intp cur_n = buf_active_nelems(t, &t->bufs[op->in_bufs[0]]);
                if (cur_n < 0 || cur_n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
                if (cur_n > 0) {
                    char *args[2] = {(char *)ptrs[op->in_bufs[0]], (char *)ptrs[op->out_buf]};
                    npy_intp dims[1] = {cur_n};
                    npy_intp es_in = (npy_intp)dtype_itemsize(op->in_typenums[0]);
                    npy_intp es_out = (npy_intp)dtype_itemsize(op->out_typenum);
                    npy_intp steps[2] = {es_in, es_out};
                    replay_run_loop(fn, args, 1, dims[0], steps, data);
                }
                break;
            }
            if (op->fast_kind == FAST_UNARY_F64_CONTIG) {
                char *args[2] = {(char *)ptrs[op->in_bufs[0]], (char *)ptrs[op->out_buf]};
                npy_intp dims[1] = {op->n};
                npy_intp steps[2] = {sizeof(double), sizeof(double)};
                replay_run_loop(fn, args, 1, dims[0], steps, data);
                break;
            }
            const BufSpec *in = &t->bufs[op->in_bufs[0]];
            if (op->runs_matter && t->bufs[op->out_buf].ndim > 1 &&
                !replay_same_memory_order(in, &t->bufs[op->out_buf])) {
                const void *no_scalar = NULL;
                if (!replay_exec_with_iterator(&in, &no_scalar, op->in_typenums, 1, &t->bufs[op->out_buf], fn, data)) {
                    goto runtime_fallback;
                }
                break;
            }
            replay_exec_unary_gen(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf], fn, data,
                                  op->in_typenums[0], op->out_typenum);
            break;
        }
        case OP_UFUNC_BINARY: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            double sval;
            if (op->fast_kind == FAST_BIN_DYN_CONTIG) {
                npy_intp n0 = buf_active_nelems(t, &t->bufs[op->in_bufs[0]]);
                npy_intp n1 = buf_active_nelems(t, &t->bufs[op->in_bufs[1]]);
                if (n0 < 0 || n1 < 0 || n0 != n1 || n0 > t->bufs[op->out_buf].nelems) goto runtime_fallback;
                if (n0 > 0) {
                    char *args[3] = {
                        (char *)ptrs[op->in_bufs[0]],
                        (char *)ptrs[op->in_bufs[1]],
                        (char *)ptrs[op->out_buf],
                    };
                    npy_intp dims[1] = {n0};
                    npy_intp steps[3] = {
                        (npy_intp)dtype_itemsize(op->in_typenums[0]),
                        (npy_intp)dtype_itemsize(op->in_typenums[1]),
                        (npy_intp)dtype_itemsize(op->out_typenum),
                    };
                    replay_run_loop(fn, args, 2, dims[0], steps, data);
                }
                break;
            } else if (op->fast_kind == FAST_BIN_DYN_SCALAR_R) {
                npy_intp cur_n = buf_active_nelems(t, &t->bufs[op->in_bufs[0]]);
                if (cur_n < 0 || cur_n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
                if (cur_n > 0) {
                    unsigned char s1b[16];
                    const ScalarVal *sv = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                    if (!load_scalar(sv, op->in_typenums[1], s1b, &acc_fp_flags)) goto runtime_fallback;
                    char *args[3] = {
                        (char *)ptrs[op->in_bufs[0]],
                        (char *)s1b,
                        (char *)ptrs[op->out_buf],
                    };
                    npy_intp dims[1] = {cur_n};
                    npy_intp steps[3] = {
                        (npy_intp)dtype_itemsize(op->in_typenums[0]),
                        0,
                        (npy_intp)dtype_itemsize(op->out_typenum),
                    };
                    replay_run_loop(fn, args, 2, dims[0], steps, data);
                }
                break;
            } else if (op->fast_kind == FAST_BIN_DYN_SCALAR_L) {
                npy_intp cur_n = buf_active_nelems(t, &t->bufs[op->in_bufs[1]]);
                if (cur_n < 0 || cur_n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
                if (cur_n > 0) {
                    unsigned char s0b[16];
                    const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                    if (!load_scalar(sv, op->in_typenums[0], s0b, &acc_fp_flags)) goto runtime_fallback;
                    char *args[3] = {
                        (char *)s0b,
                        (char *)ptrs[op->in_bufs[1]],
                        (char *)ptrs[op->out_buf],
                    };
                    npy_intp dims[1] = {cur_n};
                    npy_intp steps[3] = {
                        0,
                        (npy_intp)dtype_itemsize(op->in_typenums[1]),
                        (npy_intp)dtype_itemsize(op->out_typenum),
                    };
                    replay_run_loop(fn, args, 2, dims[0], steps, data);
                }
                break;
            } else if (op->fast_kind == FAST_BIN_F64_CONTIG) {
                char *args[3] = {
                    (char *)ptrs[op->in_bufs[0]],
                    (char *)ptrs[op->in_bufs[1]],
                    (char *)ptrs[op->out_buf],
                };
                npy_intp dims[1] = {op->n};
                npy_intp steps[3] = {sizeof(double), sizeof(double), sizeof(double)};
                replay_run_loop(fn, args, 2, dims[0], steps, data);
                break;
            } else if (op->fast_kind == FAST_BIN_F64_SCALAR_R) {
                sval = scalar_as_double(op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v);
                char *args[3] = {
                    (char *)ptrs[op->in_bufs[0]],
                    (char *)&sval,
                    (char *)ptrs[op->out_buf],
                };
                npy_intp dims[1] = {op->n};
                npy_intp steps[3] = {sizeof(double), 0, sizeof(double)};
                replay_run_loop(fn, args, 2, dims[0], steps, data);
                break;
            } else if (op->fast_kind == FAST_BIN_F64_SCALAR_L) {
                sval = scalar_as_double(op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v);
                char *args[3] = {
                    (char *)&sval,
                    (char *)ptrs[op->in_bufs[1]],
                    (char *)ptrs[op->out_buf],
                };
                npy_intp dims[1] = {op->n};
                npy_intp steps[3] = {0, sizeof(double), sizeof(double)};
                replay_run_loop(fn, args, 2, dims[0], steps, data);
                break;
            } else if (op->fast_kind == FAST_BIN_F64_ROW_R) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                if ((PyObject *)op->ufunc == replay_np_add_ufunc && b != out) {
                    replay_bcast_row_r_add(a, b, out, M, N);
                } else {
                    npy_intp dims[1] = {N};
                    npy_intp steps[3] = {sizeof(double), sizeof(double), sizeof(double)};
                    for (npy_intp r = 0; r < M; r++) {
                        char *args[3] = {(char *)(a + r * N), (char *)b, (char *)(out + r * N)};
                        replay_run_loop(fn, args, 2, dims[0], steps, data);
                    }
                }
                break;
            } else if (op->fast_kind == FAST_BIN_F64_ROW_L) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                npy_intp dims[1] = {N};
                npy_intp steps[3] = {sizeof(double), sizeof(double), sizeof(double)};
                for (npy_intp r = 0; r < M; r++) {
                    char *args[3] = {(char *)a, (char *)(b + r * N), (char *)(out + r * N)};
                    replay_run_loop(fn, args, 2, dims[0], steps, data);
                }
                break;
            } else if (op->fast_kind == FAST_BIN_F64_COL_R) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                if ((PyObject *)op->ufunc == replay_np_sub_ufunc && b != out) {
                    replay_bcast_col_r_sub(a, b, out, M, N);
                } else if ((PyObject *)op->ufunc == replay_np_div_ufunc && b != out) {
                    replay_bcast_col_r_div(a, b, out, M, N);
                } else {
                    npy_intp dims[1] = {N};
                    npy_intp steps[3] = {sizeof(double), 0, sizeof(double)};
                    for (npy_intp r = 0; r < M; r++) {
                        char *args[3] = {(char *)(a + r * N), (char *)(b + r), (char *)(out + r * N)};
                        replay_run_loop(fn, args, 2, dims[0], steps, data);
                    }
                }
                break;
            } else if (op->fast_kind == FAST_BIN_F64_COL_L) {
                npy_intp M = op->n, N = op->k;
                double *a = (double *)ptrs[op->in_bufs[0]];
                double *b = (double *)ptrs[op->in_bufs[1]];
                double *out = (double *)ptrs[op->out_buf];
                npy_intp dims[1] = {N};
                npy_intp steps[3] = {0, sizeof(double), sizeof(double)};
                for (npy_intp r = 0; r < M; r++) {
                    char *args[3] = {(char *)(a + r), (char *)(b + r * N), (char *)(out + r * N)};
                    replay_run_loop(fn, args, 2, dims[0], steps, data);
                }
                break;
            }
            int scalar0 = op->in_bufs[0] < 0;
            int scalar1 = op->in_bufs[1] < 0;
            unsigned char s0buf[16], s1buf[16];
            const BufSpec *in0 = scalar0 ? NULL : &t->bufs[op->in_bufs[0]];
            const BufSpec *in1 = scalar1 ? NULL : &t->bufs[op->in_bufs[1]];
            if (scalar0) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!load_scalar(sv, op->in_typenums[0], s0buf, &acc_fp_flags)) goto runtime_fallback;
            }
            if (scalar1) {
                const ScalarVal *sv = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                if (!load_scalar(sv, op->in_typenums[1], s1buf, &acc_fp_flags)) goto runtime_fallback;
            }
            if (op->runs_matter && t->bufs[op->out_buf].ndim > 1 &&
                !((scalar0 || replay_same_memory_order(in0, &t->bufs[op->out_buf])) &&
                  (scalar1 || replay_same_memory_order(in1, &t->bufs[op->out_buf])))) {
                const BufSpec *in[2] = {in0, in1};
                const void *scalar[2] = {s0buf, s1buf};
                if (!replay_exec_with_iterator(in, scalar, op->in_typenums, 2, &t->bufs[op->out_buf], fn, data)) {
                    goto runtime_fallback;
                }
                break;
            }
            replay_exec_binary_gen(in0, in1, &t->bufs[op->out_buf],
                                   s0buf, s1buf, scalar0, scalar1, fn, data,
                                   op->in_typenums[0], op->in_typenums[1], op->out_typenum);
            break;
        }
        case OP_FUSED_ELEM: {
            double s0 = op->in_scalar0 >= 0 ? scalar_as_double(&scalars[op->in_scalar0]) : op->c0;
            double s1 = op->in_scalar1 >= 0 ? scalar_as_double(&scalars[op->in_scalar1]) : op->c1;
            if (t->bufs[op->out_buf].typenum == NPY_FLOAT) {
                const float *v0 = op->n_vecs > 0 ? (const float *)ptrs[op->in_bufs[0]] : NULL;
                const float *v1 = op->n_vecs > 1 ? (const float *)ptrs[op->in_bufs[1]] : NULL;
                const float *v2 = op->n_vecs > 2 ? (const float *)ptrs[op->in_bufs[2]] : NULL;
                const float *v3 = op->n_vecs > 3 ? (const float *)ptrs[op->in_bufs[3]] : NULL;
                replay_dispatch_fused_elem_f32(op->fused_fn, op->n_vecs, op->n_scalars,
                                               v0, v1, v2, v3, (float *)ptrs[op->out_buf], (size_t)op->n,
                                               (float)s0, (float)s1);
            } else {
                const double *v0 = op->n_vecs > 0 ? (const double *)ptrs[op->in_bufs[0]] : NULL;
                const double *v1 = op->n_vecs > 1 ? (const double *)ptrs[op->in_bufs[1]] : NULL;
                const double *v2 = op->n_vecs > 2 ? (const double *)ptrs[op->in_bufs[2]] : NULL;
                const double *v3 = op->n_vecs > 3 ? (const double *)ptrs[op->in_bufs[3]] : NULL;
                replay_dispatch_fused_elem(op->fused_fn, op->n_vecs, op->n_scalars,
                                           v0, v1, v2, v3, (double *)ptrs[op->out_buf], (size_t)op->n, s0, s1);
            }
            break;
        }
        case OP_FUSED_REDUCE: {
            const double *v0 = (const double *)ptrs[op->in_bufs[0]];
            const double *v1 = op->n_vecs > 1 ? (const double *)ptrs[op->in_bufs[1]] : NULL;
            double s0 = op->in_scalar0 >= 0 ? scalar_as_double(&scalars[op->in_scalar0]) : op->c0;
            scalar_set_double(&scalars[op->out_buf],
                              replay_dispatch_fused_reduce(op->fused_fn, op->n_vecs, op->n_scalars,
                                                           v0, v1, (size_t)op->n, s0));
            break;
        }
        case OP_REDUCE: {
            if (op->fast_kind == FAST_RED_DYN_ALL) {
                if (!replay_exec_reduce_dyn_all(t, op, &t->bufs[op->in_bufs[0]], &scalars[op->out_buf])) {
                    goto runtime_fallback;
                }
                break;
            }
            if (op->fast_kind == FAST_RED_SUM_ALL_F64) {
                scalar_set_double(&scalars[op->out_buf],
                                  replay_numpy_pairwise_sum((const double *)ptrs[op->in_bufs[0]], op->n));
                break;
            }
            if (op->fast_kind == FAST_RED_MEAN_ALL_F64) {
                scalar_set_double(&scalars[op->out_buf],
                                  replay_numpy_pairwise_sum((const double *)ptrs[op->in_bufs[0]], op->n) / (double)op->n);
                break;
            }
            if (op->fast_kind == FAST_RED_SUM_AXIS0_F64) {
                replay_sum_axis0_vec((const double *)ptrs[op->in_bufs[0]],
                                     (double *)ptrs[op->out_buf], op->n, op->k);
                break;
            }
            if (op->fast_kind == FAST_RED_SUM_AXIS1_F64) {
                npy_intp M = op->n, N = op->k;
                const double *a = (const double *)ptrs[op->in_bufs[0]];
                double *out = (double *)ptrs[op->out_buf];
                for (npy_intp r = 0; r < M; r++) {
                    out[r] = replay_numpy_pairwise_sum(a + r * N, N);
                }
                break;
            }
            if (op->fast_kind == FAST_RED_LAST) {
                if (!replay_exec_reduce_last(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf],
                                             op->subop, op->in_typenums[0], op->m)) {
                    goto runtime_fallback;
                }
                break;
            }
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            const BufSpec *where_buf = op->in_bufs[1] >= 0 ? &t->bufs[op->in_bufs[1]] : NULL;
            unsigned char init_bytes[16];
            memset(init_bytes, 0, sizeof(init_bytes));
            int flags = (int)op->k;
            if (flags & RED_FLAG_HAS_INITIAL) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!scalar_to_bytes(sv, op->out_typenum, init_bytes)) goto runtime_fallback;
            }
            if (!replay_exec_reduce_gen(&t->bufs[op->in_bufs[0]], where_buf, &t->bufs[op->out_buf],
                                        op->subop, flags, (int)op->n,
                                        op->in_typenums[0], op->out_typenum,
                                        (flags & RED_FLAG_HAS_INITIAL) ? init_bytes : NULL,
                                        fn, data)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_ARGMIN: {
            if ((int)op->k & ARGMIN_FLAG_DYN_OUT) {
                npy_intp best = 0;
                if (!replay_argmin_all_c_order(&t->bufs[op->in_bufs[0]], op->subop, op->in_typenums[0], &best)) {
                    goto runtime_fallback;
                }
                set_dyn_int(t, op->dyn_idx, best);
                break;
            }
            if (!replay_exec_argmin_gen(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf],
                                        op->subop, op->in_typenums[0],
                                        (int)op->n, ((int)op->k & ARGMIN_FLAG_KEEPDIMS) != 0)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_COPY: {
            if (op->fast_kind == FAST_COPY_MEMCPY) {
                memmove(ptrs[op->out_buf], ptrs[op->in_bufs[0]], (size_t)op->n);
            } else if (op->fast_kind == FAST_COPY_STRIDED) {
                replay_exec_copy_strided(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf]);
            } else {
                replay_exec_copy_view(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf]);
            }
            break;
        }
        case OP_FILL: {
            if (op->fast_kind == FAST_FILL_ZERO_CONTIG) {
                memset(ptrs[op->out_buf], 0, (size_t)op->n);
                break;
            }
            BufSpec *db = &t->bufs[op->out_buf];
            unsigned char sbuf[16];
            const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
            if (!scalar_to_bytes(sv, db->typenum, sbuf)) goto runtime_fallback;
            replay_exec_fill_view(db, sbuf, dtype_itemsize(db->typenum));
            break;
        }
        case OP_GATHER_2D: {
            if (op->fast_kind == FAST_GATHER_2D_ARANGE_F64) {
                npy_intp M = op->n, N = op->k;
                const double *src = (const double *)ptrs[op->in_bufs[0]];
                const int64_t *idx = (const int64_t *)ptrs[op->in_bufs[2]];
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
            const BufSpec *row_idx = op->in_bufs[1] >= 0 ? &t->bufs[op->in_bufs[1]] : NULL;
            const BufSpec *col_idx = op->in_bufs[2] >= 0 ? &t->bufs[op->in_bufs[2]] : NULL;
            if (!replay_exec_gather_2d(&t->bufs[op->in_bufs[0]], row_idx, col_idx, &t->bufs[op->out_buf])) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_SCATTER: {
            if (op->subop == SCATTER_ADD_2D_ARANGE) {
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
            int is_scalar = op->in_bufs[1] < 0;
            unsigned char sbuf[16];
            BufSpec *db = &t->bufs[op->out_buf];
            const BufSpec *val = is_scalar ? NULL : &t->bufs[op->in_bufs[1]];
            if (is_scalar) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!scalar_to_bytes(sv, db->typenum, sbuf)) goto runtime_fallback;
            }
            if (!replay_exec_scatter_axis(&t->bufs[op->in_bufs[0]], val, db, sbuf, is_scalar)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_MASK_ASSIGN: {
            if (op->subop == MASK_ZERO_LE) {
                npy_intp n = op->n;
                double *dst = (double *)ptrs[op->out_buf];
                const double *cond = (const double *)ptrs[op->in_bufs[0]];
                double thr = op->c0;
                double rep = op->c1;
                if (dst != cond) {
                    replay_mask_zero_le_restrict(dst, cond, n, thr, rep);
                } else {
                    for (npy_intp j = 0; j < n; j++) {
                        double v = dst[j];
                        dst[j] = islessequal(cond[j], thr) ? rep : v;
                    }
                }
                break;
            }
            BufSpec *db = &t->bufs[op->out_buf];
            unsigned char sbuf[16];
            const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
            if (op->subop == MASK_UFUNC) {
                PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
                void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
                if (!scalar_to_bytes(sv, op->in_typenums[1], sbuf)) goto runtime_fallback;
                if (!replay_exec_mask_ufunc_scalar(&t->bufs[op->in_bufs[0]], db, sbuf, fn, data, db->typenum)) {
                    goto runtime_fallback;
                }
            } else {
                if (!scalar_to_bytes(sv, db->typenum, sbuf)) goto runtime_fallback;
                replay_exec_mask_set_scalar(&t->bufs[op->in_bufs[0]], db, sbuf, dtype_itemsize(db->typenum));
            }
            break;
        }
        case OP_BUF_TO_SCALAR: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            copy_scalar_bytes(&scalars[op->out_buf], ptrs[op->in_bufs[0]], sb->typenum);
            break;
        }
        case OP_OUTER_ADD_K1: {
            fp_flags_clear();
            replay_outer_add_k1((const double *)ptrs[op->in_bufs[0]],
                                (const double *)ptrs[op->in_bufs[1]],
                                (double *)ptrs[op->out_buf], op->n, op->m,
                                op->subop == MATMUL_KEEP_ZERO_SIGN ? -0.0 : 0.0);
            if (fp_flags_read() & FP_UNDERFLOW) goto runtime_fallback;
            break;
        }
        case OP_CONST_BYTES: {
            /* The payload holds the elements in C order. */
            BufSpec *db = &t->bufs[op->out_buf];
            if (buf_is_c_contiguous(db)) {
                memcpy(ptrs[op->out_buf], PyBytes_AS_STRING(op->const_bytes),
                       (size_t)PyBytes_GET_SIZE(op->const_bytes));
            } else {
                BufSpec src = *db;
                src.base_ptr = PyBytes_AS_STRING(op->const_bytes);
                npy_intp stride = (npy_intp)dtype_itemsize(db->typenum);
                for (int d = db->ndim - 1; d >= 0; d--) {
                    src.strides[d] = stride;
                    stride *= db->dims[d];
                }
                replay_exec_copy_view(&src, db);
            }
            break;
        }
        case OP_UFUNC_SCALAR: {
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            int nin = op->subop;
            unsigned char inbuf[2][16];
            unsigned char outbuf[16];
            memset(outbuf, 0, sizeof(outbuf));
            char *args[3] = {NULL, NULL, NULL};
            if (nin == 1) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!load_scalar(sv, op->in_typenums[0], inbuf[0], &acc_fp_flags)) goto runtime_fallback;
                args[0] = (char *)inbuf[0];
                args[1] = (char *)outbuf;
            } else {
                const ScalarVal *sv0 = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                const ScalarVal *sv1 = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                if (!load_scalar(sv0, op->in_typenums[0], inbuf[0], &acc_fp_flags)) goto runtime_fallback;
                if (!load_scalar(sv1, op->in_typenums[1], inbuf[1], &acc_fp_flags)) goto runtime_fallback;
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
        case OP_CAST: {
            if (!replay_exec_cast_gen(&t->bufs[op->in_bufs[0]], &t->bufs[op->out_buf],
                                      op->in_typenums[0], op->out_typenum)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_FUSED_SCALAR_LOOP: {
            const FlapProgram *fp = &t->flaps[op->flap_index];
            if (!replay_exec_fused_scalar_loop(t, fp, ptrs)) goto runtime_fallback;
            /* Python leaves the induction variable at the last value of the range. */
            set_dyn_int(t, fp->target_dyn, fp->count > 0 ? fp->start + fp->count - 1 : fp->start);
            break;
        }
        case OP_FUSED_PROGRAM: {
            const FusedProgSpec *fp = &t->fused_progs[op->fused_prog_idx];
            int total_descs = fp->n_arrays + 1 + fp->n_scalars;
            FusedRawOpDesc descs_stack[257];
            if (total_descs > 257) goto runtime_fallback;
            memset(descs_stack, 0, (size_t)total_descs * sizeof(FusedRawOpDesc));
            for (int j = 0; j < fp->n_arrays; j++) {
                const BufSpec *ab = &t->bufs[fp->array_bufs[j]];
                descs_stack[j].is_array = 1;
                descs_stack[j].data = (char *)ptrs[fp->array_bufs[j]];
                descs_stack[j].ndim = ab->ndim;
                descs_stack[j].dims = ab->dims;
                descs_stack[j].strides = ab->strides;
            }
            for (int j = 0; j < fp->n_scalars; j++) {
                int idx = fp->n_arrays + 1 + j;
                if (fp->scalar_kinds[j] == FUSED_SCALAR_CONST) {
                    descs_stack[idx].is_array = 0;
                    descs_stack[idx].number = fp->scalar_consts[j];
                } else if (fp->scalar_kinds[j] == FUSED_SCALAR_SLOT) {
                    descs_stack[idx].is_array = 0;
                    descs_stack[idx].number = scalar_as_double(&scalars[fp->scalar_slots[j]]);
                } else {
                    const BufSpec *sb = &t->bufs[fp->scalar_slots[j]];
                    descs_stack[idx].is_array = 1;
                    descs_stack[idx].data = (char *)ptrs[fp->scalar_slots[j]];
                    descs_stack[idx].ndim = sb->ndim;
                    descs_stack[idx].dims = sb->dims;
                    descs_stack[idx].strides = sb->strides;
                }
            }
            const BufSpec *ob = &t->bufs[fp->out_buf];
            FusedRawOpDesc out_desc;
            out_desc.is_array = 1;
            out_desc.data = (char *)ptrs[fp->out_buf];
            out_desc.ndim = ob->ndim;
            out_desc.dims = ob->dims;
            out_desc.strides = ob->strides;
            out_desc.number = 0.0;
            /* Preserve any FP flags raised by earlier ops before `exec_program_raw` clears them.
             * Full-tape rollback already runs on shadow/scratch/output buffers, so pass watched=0
             * to avoid per-block guarding overhead; `prog_flags` still reports `fault.raised`. */
            acc_fp_flags |= fp_flags_read();
            unsigned int prog_flags = 0;
            int frc = fp->exec_fn(fp->cp_ptr, descs_stack, total_descs, &out_desc,
                                  fp->block, 0, &prog_flags);
            if (frc < 0 && PyErr_Occurred()) {
                tape_abandon(t);
                return -1;
            }
            if (frc <= 0) {
                fp_flags_clear();
                goto runtime_fallback;
            }
            unsigned int norm_flags = fp_mask_from_fe(prog_flags);
            acc_fp_flags |= norm_flags;
            fp_flags_clear();
            if ((norm_flags & err_mask) != 0) {
                replay_g_stats.fp_fallbacks++;
                goto discard_and_fallback;
            }
            break;
        }
        case OP_WHERE: {
            const BufSpec *cond = &t->bufs[op->in_bufs[0]];
            int scalar_x = op->in_bufs[1] < 0;
            int scalar_y = op->in_bufs[2] < 0;
            unsigned char sx[16], sy[16];
            const BufSpec *x = scalar_x ? NULL : &t->bufs[op->in_bufs[1]];
            const BufSpec *y = scalar_y ? NULL : &t->bufs[op->in_bufs[2]];
            if (scalar_x) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!scalar_to_bytes(sv, op->out_typenum, sx)) goto runtime_fallback;
            }
            if (scalar_y) {
                const ScalarVal *sv = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                if (!scalar_to_bytes(sv, op->out_typenum, sy)) goto runtime_fallback;
            }
            replay_exec_where(cond, x, y, &t->bufs[op->out_buf], sx, sy, scalar_x, scalar_y, op->out_typenum);
            break;
        }
        case OP_UFUNC_TERNARY: {
            if (op->fast_kind == FAST_CLIP_INPLACE_F64) {
                replay_clip_inplace_vec((double *)ptrs[op->out_buf], op->n, op->c0, op->c1);
                break;
            }
            PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
            void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
            int scalar0 = op->in_bufs[0] < 0;
            int scalar1 = op->in_bufs[1] < 0;
            int scalar2 = op->in_bufs[2] < 0;
            unsigned char s0buf[16], s1buf[16], s2buf[16];
            const BufSpec *in0 = scalar0 ? NULL : &t->bufs[op->in_bufs[0]];
            const BufSpec *in1 = scalar1 ? NULL : &t->bufs[op->in_bufs[1]];
            const BufSpec *in2 = scalar2 ? NULL : &t->bufs[op->in_bufs[2]];
            if (scalar0) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!load_scalar(sv, op->in_typenums[0], s0buf, &acc_fp_flags)) goto runtime_fallback;
            }
            if (scalar1) {
                const ScalarVal *sv = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                if (!load_scalar(sv, op->in_typenums[1], s1buf, &acc_fp_flags)) goto runtime_fallback;
            }
            if (scalar2) {
                const ScalarVal *sv = op->in_scalar2 >= 0 ? &scalars[op->in_scalar2] : &op->c2v;
                if (!load_scalar(sv, op->in_typenums[2], s2buf, &acc_fp_flags)) goto runtime_fallback;
            }
            if (op->runs_matter && t->bufs[op->out_buf].ndim > 1 &&
                !((scalar0 || replay_same_memory_order(in0, &t->bufs[op->out_buf])) &&
                  (scalar1 || replay_same_memory_order(in1, &t->bufs[op->out_buf])) &&
                  (scalar2 || replay_same_memory_order(in2, &t->bufs[op->out_buf])))) {
                const BufSpec *in[3] = {in0, in1, in2};
                const void *scalar[3] = {s0buf, s1buf, s2buf};
                if (!replay_exec_with_iterator(in, scalar, op->in_typenums, 3, &t->bufs[op->out_buf], fn, data)) {
                    goto runtime_fallback;
                }
                break;
            }
            replay_exec_ternary_gen(in0, in1, in2, &t->bufs[op->out_buf],
                                    s0buf, s1buf, s2buf, scalar0, scalar1, scalar2,
                                    fn, data, op->in_typenums[0], op->in_typenums[1],
                                    op->in_typenums[2], op->out_typenum);
            break;
        }
        case OP_TAKE_AXIS: {
            if (!replay_exec_take_axis(&t->bufs[op->in_bufs[0]], &t->bufs[op->in_bufs[1]],
                                       &t->bufs[op->out_buf], (int)op->m)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_CHECK_COUNT: {
            const BufSpec *cb = &t->bufs[op->in_bufs[0]];
            const int64_t *cnt = (const int64_t *)ptrs[op->in_bufs[0]];
            double thr = op->c0;
            for (npy_intp j = 0; j < cb->nelems; j++) {
                if ((double)cnt[j] <= thr) goto runtime_fallback;
            }
            break;
        }
        case OP_DYN_TO_SCALAR: {
            npy_intp value;
            if (!affine_index(op, 0, dyn, &value)) goto runtime_fallback;
            int64_t v = (int64_t)value;
            memset(&scalars[op->out_buf], 0, sizeof(ScalarVal));
            if (!replay_cast_bytes(&v, NPY_INT64, &scalars[op->out_buf].u, op->out_typenum)) {
                goto runtime_fallback;
            }
            scalars[op->out_buf].typenum = op->out_typenum;
            break;
        }
        case OP_COPY_DYN: {
            set_dyn_int(t, op->out_buf, dyn[op->dyn_idx]);
            break;
        }
        case OP_LOOP_BREAK_IF_ZERO: {
            if (dyn[op->dyn_idx] == 0) {
                pc = (int)op->k + 1;
                continue;
            }
            break;
        }
        case OP_MGRID_2D: {
            const BufSpec *db = &t->bufs[op->out_buf];
            replay_exec_mgrid_2d((int64_t *)ptrs[op->out_buf], db->dims[0], db->dims[1],
                                 op->subop, (int64_t)op->n, (int64_t)op->m);
            break;
        }
        case OP_SCATTER_2D: {
            const BufSpec *rb = &t->bufs[op->in_bufs[0]];
            const BufSpec *cb = &t->bufs[op->in_bufs[1]];
            npy_intp lr = buf_active_nelems(t, rb);
            npy_intp lc = buf_active_nelems(t, cb);
            if (lr < 0 || lc < 0 || lr != lc) goto runtime_fallback;
            int is_scalar = op->in_bufs[2] < 0;
            const BufSpec *vb = is_scalar ? NULL : &t->bufs[op->in_bufs[2]];
            if (!is_scalar) {
                npy_intp lv = buf_active_nelems(t, vb);
                if (lv < 0 || (lv != lr && lv != 1)) goto runtime_fallback;
            }
            BufSpec *db = &t->bufs[op->out_buf];
            unsigned char sbuf[16];
            if (is_scalar) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!load_scalar(sv, db->typenum, sbuf, &acc_fp_flags)) goto runtime_fallback;
            }
            if (!replay_exec_scatter_2d(rb, cb, vb, db, sbuf, is_scalar, lr)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_BM_PACK: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            npy_intp n = buf_active_nelems(t, sb);
            if (n < 0 || n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            bm_pack((const uint8_t *)ptrs[op->in_bufs[0]], (uint64_t *)ptrs[op->out_buf], (size_t)n);
            break;
        }
        case OP_BM_UNPACK: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            npy_intp n = buf_active_nelems(t, sb);
            if (n < 0 || n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            bm_unpack((const uint64_t *)ptrs[op->in_bufs[0]], (uint8_t *)ptrs[op->out_buf], (size_t)n);
            break;
        }
        case OP_BM_CMP_SCALAR: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            npy_intp n = buf_active_nelems(t, sb);
            if (n < 0 || n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
            uint64_t *dst = (uint64_t *)ptrs[op->out_buf];
            const void *src = ptrs[op->in_bufs[0]];
            switch (sb->typenum) {
            case NPY_DOUBLE: {
                double c;
                if (!load_scalar(sv, NPY_DOUBLE, &c, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_scalar_f64((const double *)src, dst, (size_t)n, op->subop, c);
                break;
            }
            case NPY_FLOAT: {
                float c;
                if (!load_scalar(sv, NPY_FLOAT, &c, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_scalar_f32((const float *)src, dst, (size_t)n, op->subop, c);
                break;
            }
            case NPY_INT64: {
                int64_t c;
                if (!load_scalar(sv, NPY_INT64, &c, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_scalar_i64((const int64_t *)src, dst, (size_t)n, op->subop, c);
                break;
            }
            case NPY_INT32: {
                int32_t c;
                if (!load_scalar(sv, NPY_INT32, &c, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_scalar_i32((const int32_t *)src, dst, (size_t)n, op->subop, c);
                break;
            }
            default:
                goto runtime_fallback;
            }
            break;
        }
        case OP_BM_CMP_ARRAY: {
            const BufSpec *a = &t->bufs[op->in_bufs[0]];
            const BufSpec *b = &t->bufs[op->in_bufs[1]];
            npy_intp na = buf_active_nelems(t, a);
            npy_intp nb = buf_active_nelems(t, b);
            if (na < 0 || nb < 0 || na != nb || na > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            uint64_t *dst = (uint64_t *)ptrs[op->out_buf];
            const void *pa = ptrs[op->in_bufs[0]];
            const void *pb = ptrs[op->in_bufs[1]];
            switch (a->typenum) {
            case NPY_DOUBLE: bm_cmp_array_f64((const double *)pa, (const double *)pb, dst, (size_t)na, op->subop); break;
            case NPY_FLOAT:  bm_cmp_array_f32((const float *)pa, (const float *)pb, dst, (size_t)na, op->subop); break;
            case NPY_INT64:  bm_cmp_array_i64((const int64_t *)pa, (const int64_t *)pb, dst, (size_t)na, op->subop); break;
            case NPY_INT32:  bm_cmp_array_i32((const int32_t *)pa, (const int32_t *)pb, dst, (size_t)na, op->subop); break;
            default: goto runtime_fallback;
            }
            break;
        }
        case OP_BM_CMP_RANGE: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            npy_intp n = buf_active_nelems(t, sb);
            if (n < 0 || n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            const ScalarVal *sv0 = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
            const ScalarVal *sv1 = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
            uint64_t *dst = (uint64_t *)ptrs[op->out_buf];
            const void *src = ptrs[op->in_bufs[0]];
            switch (sb->typenum) {
            case NPY_DOUBLE: {
                double c1, c2;
                if (!load_scalar(sv0, NPY_DOUBLE, &c1, &acc_fp_flags) || !load_scalar(sv1, NPY_DOUBLE, &c2, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_range_f64((const double *)src, dst, (size_t)n, op->subop, c1, op->bm_op2, c2, op->bm_combine);
                break;
            }
            case NPY_FLOAT: {
                float c1, c2;
                if (!load_scalar(sv0, NPY_FLOAT, &c1, &acc_fp_flags) || !load_scalar(sv1, NPY_FLOAT, &c2, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_range_f32((const float *)src, dst, (size_t)n, op->subop, c1, op->bm_op2, c2, op->bm_combine);
                break;
            }
            case NPY_INT64: {
                int64_t c1, c2;
                if (!load_scalar(sv0, NPY_INT64, &c1, &acc_fp_flags) || !load_scalar(sv1, NPY_INT64, &c2, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_range_i64((const int64_t *)src, dst, (size_t)n, op->subop, c1, op->bm_op2, c2, op->bm_combine);
                break;
            }
            case NPY_INT32: {
                int32_t c1, c2;
                if (!load_scalar(sv0, NPY_INT32, &c1, &acc_fp_flags) || !load_scalar(sv1, NPY_INT32, &c2, &acc_fp_flags)) goto runtime_fallback;
                bm_cmp_range_i32((const int32_t *)src, dst, (size_t)n, op->subop, c1, op->bm_op2, c2, op->bm_combine);
                break;
            }
            default:
                goto runtime_fallback;
            }
            break;
        }
        case OP_BM_UNARY_PRED: {
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            npy_intp n = buf_active_nelems(t, sb);
            if (n < 0 || n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            uint64_t *dst = (uint64_t *)ptrs[op->out_buf];
            const void *src = ptrs[op->in_bufs[0]];
            if (sb->typenum == NPY_DOUBLE) {
                bm_unary_pred_f64((const double *)src, dst, (size_t)n, op->subop);
            } else if (sb->typenum == NPY_FLOAT) {
                bm_unary_pred_f32((const float *)src, dst, (size_t)n, op->subop);
            } else {
                goto runtime_fallback;
            }
            break;
        }
        case OP_BM_BINOP: {
            const BufSpec *a = &t->bufs[op->in_bufs[0]];
            const BufSpec *b = &t->bufs[op->in_bufs[1]];
            npy_intp na = buf_active_nelems(t, a);
            npy_intp nb = buf_active_nelems(t, b);
            if (na < 0 || nb < 0 || na != nb || na > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            bm_binop((const uint64_t *)ptrs[op->in_bufs[0]], (const uint64_t *)ptrs[op->in_bufs[1]],
                     (uint64_t *)ptrs[op->out_buf], (size_t)na, op->subop);
            break;
        }
        case OP_BM_NOT: {
            const BufSpec *a = &t->bufs[op->in_bufs[0]];
            npy_intp na = buf_active_nelems(t, a);
            if (na < 0 || na > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            bm_not((const uint64_t *)ptrs[op->in_bufs[0]], (uint64_t *)ptrs[op->out_buf], (size_t)na);
            break;
        }
        case OP_BM_REDUCE: {
            const BufSpec *a = &t->bufs[op->in_bufs[0]];
            npy_intp na = buf_active_nelems(t, a);
            if (na < 0) goto runtime_fallback;
            const uint64_t *src = (const uint64_t *)ptrs[op->in_bufs[0]];
            memset(&scalars[op->out_buf], 0, sizeof(ScalarVal));
            if (op->subop == BM_RED_COUNT) {
                scalars[op->out_buf].typenum = NPY_INT64;
                scalars[op->out_buf].u.i64 = (int64_t)bm_count(src, (size_t)na);
            } else if (op->subop == BM_RED_ANY) {
                scalars[op->out_buf].typenum = NPY_BOOL;
                scalars[op->out_buf].u.b = (npy_bool)bm_any(src, (size_t)na);
            } else {
                scalars[op->out_buf].typenum = NPY_BOOL;
                scalars[op->out_buf].u.b = (npy_bool)bm_all(src, (size_t)na);
            }
            break;
        }
        case OP_BM_NONZERO: {
            const BufSpec *msk = &t->bufs[op->in_bufs[0]];
            npy_intp n = buf_active_nelems(t, msk);
            if (n < 0 || n > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            const uint64_t *mp = (const uint64_t *)ptrs[op->in_bufs[0]];
            size_t cnt = bm_count(mp, (size_t)n);
            if (cnt > 0) {
                bm_nonzero(mp, (int64_t *)ptrs[op->out_buf], (size_t)n, cnt);
            }
            set_dyn_int(t, op->dyn_idx, (npy_intp)cnt);
            break;
        }
        case OP_BM_COMPRESS: {
            const BufSpec *src = &t->bufs[op->in_bufs[0]];
            const BufSpec *msk = &t->bufs[op->in_bufs[1]];
            npy_intp ns = buf_active_nelems(t, src);
            npy_intp nm = buf_active_nelems(t, msk);
            if (ns < 0 || nm < 0 || ns != nm || ns > t->bufs[op->out_buf].nelems) goto runtime_fallback;
            size_t cnt = bm_compress(ptrs[op->in_bufs[0]], (const uint64_t *)ptrs[op->in_bufs[1]],
                                     ptrs[op->out_buf], (size_t)ns, (size_t)dtype_itemsize(src->typenum));
            set_dyn_int(t, op->dyn_idx, (npy_intp)cnt);
            break;
        }
        case OP_BM_WHERE: {
            const BufSpec *msk = &t->bufs[op->in_bufs[0]];
            const BufSpec *dst = &t->bufs[op->out_buf];
            npy_intp n = buf_active_nelems(t, msk);
            if (n < 0 || n > dst->nelems) goto runtime_fallback;
            int a_sc = op->in_bufs[1] < 0;
            int b_sc = op->in_bufs[2] < 0;
            unsigned char sa[16] = {0}, sb[16] = {0};
            const void *ap = a_sc ? (const void *)sa : ptrs[op->in_bufs[1]];
            const void *bp = b_sc ? (const void *)sb : ptrs[op->in_bufs[2]];
            if (a_sc) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!scalar_to_bytes(sv, dst->typenum, sa)) goto runtime_fallback;
            }
            if (b_sc) {
                const ScalarVal *sv = op->in_scalar1 >= 0 ? &scalars[op->in_scalar1] : &op->c1v;
                if (!scalar_to_bytes(sv, dst->typenum, sb)) goto runtime_fallback;
            }
            bm_where((const uint64_t *)ptrs[op->in_bufs[0]], ap, a_sc, bp, b_sc,
                     ptrs[op->out_buf], (size_t)n, (size_t)dtype_itemsize(dst->typenum));
            break;
        }
        case OP_BM_MASKFILL: {
            const BufSpec *msk = &t->bufs[op->in_bufs[0]];
            BufSpec *dst = &t->bufs[op->out_buf];
            npy_intp n = buf_active_nelems(t, msk);
            if (n < 0 || n > dst->nelems) goto runtime_fallback;
            unsigned char sbuf[16] = {0};
            const void *vp = sbuf;
            if (op->subop == BM_VAL_SCALAR) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!scalar_to_bytes(sv, dst->typenum, sbuf)) goto runtime_fallback;
            } else {
                const BufSpec *vb = &t->bufs[op->in_bufs[1]];
                if (op->subop == BM_VAL_COMPRESSED) {
                    npy_intp lv = buf_active_nelems(t, vb);
                    size_t cnt = bm_count((const uint64_t *)ptrs[op->in_bufs[0]], (size_t)n);
                    if (lv < 0 || (size_t)lv != cnt) goto runtime_fallback;
                }
                vp = ptrs[op->in_bufs[1]];
            }
            bm_maskfill(ptrs[op->out_buf], (const uint64_t *)ptrs[op->in_bufs[0]],
                        vp, op->subop, (size_t)n, (size_t)dtype_itemsize(dst->typenum));
            break;
        }
        case OP_BM_SCATTER_2D: {
            const BufSpec *msk = &t->bufs[op->in_bufs[0]];
            const BufSpec *rb = &t->bufs[op->in_bufs[1]];
            const BufSpec *cb = &t->bufs[op->in_bufs[2]];
            npy_intp nm = buf_active_nelems(t, msk);
            npy_intp nr = buf_active_nelems(t, rb);
            npy_intp nc = buf_active_nelems(t, cb);
            if (nm < 0 || nr < 0 || nc < 0 || nm != nr || nm != nc) goto runtime_fallback;
            int is_scalar = op->in_bufs[3] < 0;
            const BufSpec *vb = is_scalar ? NULL : &t->bufs[op->in_bufs[3]];
            if (!is_scalar) {
                npy_intp nv = buf_active_nelems(t, vb);
                if (nv < 0 || nv != nm) goto runtime_fallback;
            }
            BufSpec *db = &t->bufs[op->out_buf];
            unsigned char sbuf[16];
            if (is_scalar) {
                const ScalarVal *sv = op->in_scalar0 >= 0 ? &scalars[op->in_scalar0] : &op->c0v;
                if (!scalar_to_bytes(sv, db->typenum, sbuf)) goto runtime_fallback;
            }
            if (!replay_exec_bm_scatter_2d((const uint64_t *)ptrs[op->in_bufs[0]],
                                           rb, cb, vb, db, sbuf, is_scalar, nm)) {
                goto runtime_fallback;
            }
            break;
        }
        case OP_TEMPORAL_STENCIL: {
            int trc = exec_temporal_stencil(t, op, tstate, &acc_fp_flags, err_mask);
            if (trc == -1) {
                tape_abandon(t);
                return -1;
            }
            if (trc == -2) {
                fp_flags_clear();
                replay_g_stats.fp_fallbacks++;
                goto discard_and_fallback;
            }
            if (trc == 0) {
                goto runtime_fallback;
            }
            break;
        }
        }
        pc++;
    }

    /* Check hardware FP flags (including any accumulated across OP_FUSED_PROGRAM) against active np.errstate mask. */
    keep_flags(&acc_fp_flags, last_raises_no_flag);
    if (PyErr_Occurred()) goto runtime_fallback;
    if ((acc_fp_flags & err_mask) != 0) {
        fp_flags_clear();
        replay_g_stats.fp_fallbacks++;
        goto discard_and_fallback;
    }

    PyObject *ret = build_return_node(t, t->ret_root);
    if (ret == NULL) {
        if (!PyErr_Occurred()) goto runtime_fallback;
        tape_abandon(t);
        return -1;
    }
    /* Clean replay: commit mutated input roots and release all transient storage. */
    for (int i = 0; i < t->n_bufs; i++) {
        BufSpec *b = &t->bufs[i];
        if (b->kind == BUF_INPUT && b->mutated && b->shadow_ptr != NULL) {
            if (b->nelems > 0) {
                if (b->before_ptr != NULL) {
                    npy_intp base = b->shadow_strided ? b->shadow_min_off : 0;
                    replay_copy_changed(b, (char *)b->before_ptr - base, (char *)b->shadow_ptr - base, b->orig_ptr);
                } else if (b->shadow_strided) {
                    void *shadow_base = (char *)b->shadow_ptr - b->shadow_min_off;
                    replay_copy_strided_same_layout(shadow_base, b->orig_ptr, b);
                } else {
                    memcpy(b->orig_ptr, b->shadow_ptr, b->nbytes);
                }
            }
            free(b->shadow_ptr);
            b->shadow_ptr = NULL;
            b->orig_ptr = NULL;
        }
    }
    for (int i = 0; i < t->n_bufs; i++) {
        Py_CLEAR(t->out_arrs[i]);
    }
    tape_release_inputs(t);
    t->in_use = 0;
    *out_result = ret;
    return 1;

runtime_fallback:
    /* The plain call that follows raises the error itself, with the caller's arrays as they were. */
    PyErr_Clear();
    replay_g_stats.runtime_fallbacks++;
discard_and_fallback:
    tape_abandon(t);
    return 0;
}
