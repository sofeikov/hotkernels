/* Zero-friction PEP 523 tape replay for CPython 3.12-3.14 GIL builds and NumPy 2.x.
 *
 * Frame evaluation hook, module initialization, and shared global state.
 * See `_replay_parse.c`, `_replay_kernels.c`, and `_replay_exec.c`.
 */
#define REPLAY_MAIN_TU
#include "_replay_internal.h"

/* ------------------------------------------------------------------------- */
/* Shared global state & statistics                                          */
/* ------------------------------------------------------------------------- */

int replay_replay_enabled = 0;
PyThreadState *replay_tracing_tstate = NULL;
uint64_t replay_generation = 1;
Py_ssize_t replay_code_extra_index = -1;
PyObject *replay_trace_callback = NULL;
PyObject *replay_numpy_module = NULL;
PyUFuncObject *replay_np_matmul_ufunc = NULL;
int replay_np_matmul_dd_idx = -1;
PyObject *replay_np_add_ufunc = NULL;
PyObject *replay_np_sub_ufunc = NULL;
PyObject *replay_np_mul_ufunc = NULL;
PyObject *replay_np_div_ufunc = NULL;
PyObject *replay_trace_aborted_sentinel = NULL;
int replay_warmup_calls = WARMUP_CALLS;
PyObject *replay_np_extobj_cvar = NULL;
PyObject *replay_np_get_extobj_dict = NULL;
int replay_dict_watcher_id = -1;
ReplayStats replay_g_stats = {0};
PyObject *replay_str__held = NULL;
PyObject *replay_str_node = NULL;
PyObject *replay_str_operation = NULL;
PyObject *replay_str_failure = NULL;
PyObject *replay_str_value = NULL;
PyObject *replay_str__steps = NULL;
PyObject *replay_str__seen = NULL;
PyObject *replay_str_strict = NULL;
PyObject *replay_str_doubted = NULL;
PyObject *replay_str_doubtful = NULL;
PyObject *replay_str_exposed = NULL;
PyObject *replay_str_observer = NULL;
size_t replay_total_scratch_bytes = 0;
CodeEntry *replay_live_entries = NULL;
const hk_pool_api *replay_pool_api = NULL;

#if REPLAY_SUPPORTED
static _PyFrameEvalFunction prev_eval_frame = NULL;
#endif

/* ------------------------------------------------------------------------- */
/* CPython 3.12–3.14 PEP 523 frame evaluation hook                           */
/* ------------------------------------------------------------------------- */

#if REPLAY_SUPPORTED

static inline int
code_flags_ineligible(PyCodeObject *code)
{
    if ((code->co_flags & CO_OPTIMIZED) == 0 ||
        (code->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR |
                           CO_ITERABLE_COROUTINE | CO_VARARGS | CO_VARKEYWORDS))) {
        return 1;
    }
    if (code->co_kwonlyargcount != 0 || code->co_argcount > MAX_ARGS) {
        return 1;
    }
    return 0;
}

static int
code_is_permanently_ineligible(PyCodeObject *code)
{
    if (code_flags_ineligible(code)) {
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
is_pending_lazy_array_c(PyObject *v)
{
    if (!is_lazy_array_object(v)) {
        return 0;
    }
    PyObject *held = PyObject_GetAttr(v, replay_str__held);
    if (held == NULL) {
        PyErr_Clear();
        return 0;
    }
    if (PyArray_CheckExact(held)) {
        Py_DECREF(held);
        return 0;
    }
    PyObject *node = PyObject_GetAttr(held, replay_str_node);
    Py_DECREF(held);
    if (node == NULL) {
        PyErr_Clear();
        return 0;
    }
    PyObject *op = PyObject_GetAttr(node, replay_str_operation);
    Py_DECREF(node);
    if (op == NULL) {
        PyErr_Clear();
        return 0;
    }
    int pending = (op != Py_None);
    Py_DECREF(op);
    return pending;
}

static int
frame_has_pending_lazy_arg(PyCodeObject *code, struct _PyInterpreterFrame *frame)
{
    for (int i = 0; i < code->co_argcount; i++) {
        PyObject *v = frame_local_get(frame, i);
        if (v == NULL) {
            continue;
        }
        if (is_pending_lazy_array_c(v)) {
            return 1;
        }
        if (PyDict_CheckExact(v) && PyDict_GET_SIZE(v) <= 64) {
            Py_ssize_t pos = 0;
            PyObject *dk, *dv;
            while (PyDict_Next(v, &pos, &dk, &dv)) {
                if (is_pending_lazy_array_c(dv)) {
                    return 1;
                }
            }
        }
    }
    return 0;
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
    if (code->co_nfreevars > 0) {
        return 1;
    }
    if (f_globals != NULL && PyDict_Check(f_globals) && code->co_names != NULL && PyTuple_Check(code->co_names)) {
        Py_ssize_t n_names = PyTuple_GET_SIZE(code->co_names);
        for (Py_ssize_t i = 0; i < n_names; i++) {
            PyObject *name = PyTuple_GET_ITEM(code->co_names, i);
            PyObject *v = PyDict_GetItem(f_globals, name);
            if (v != NULL && (v == replay_numpy_module || PyArray_CheckExact(v) || is_lazy_array_object(v)
                              || PyFunction_Check(v) || PyObject_TypeCheck(v, &PyUFunc_Type)
                              || strcmp(Py_TYPE(v)->tp_name, "LazyNumPy") == 0)) {
                return 1;
            }
        }
    }
    return 0;
}

/* Trace the call that `frame` starts, and return its result. The caller has counted the call in
 * `entry->calls`. The tracer works on state of the whole process (it adds a filter to the
 * warnings, for instance), so only one thread traces at a time: while another one does, the
 * call runs in plain Python and is taken out of the count, so that a later call traces instead. */
static PyObject *
invoke_trace_callback(PyThreadState *tstate, struct _PyInterpreterFrame *frame, CodeEntry *entry)
{
    if (replay_tracing_tstate != NULL) {
        if (entry->calls > 0) {
            entry->calls--;
        }
        return _PyEval_EvalFrameDefault(tstate, frame, 0);
    }
    PyCodeObject *code = frame_get_code(frame);
    int nargs = code->co_argcount;
    PyObject *func = frame_get_func_new_ref(frame);
    if (func == NULL || !PyFunction_Check(func) || replay_trace_callback == NULL) {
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

    /* Clear & pop the frame BEFORE calling replay_trace_callback so Python's stack is clean. */
    frame_clear_and_pop_fast(tstate, frame);

    /* Clearing the frame can run destructors, and those can disable replay or let another thread
     * start a trace. The frame is gone by now, so call the function itself then. */
    PyObject *callback = Py_XNewRef(replay_trace_callback);
    PyObject *res;
    if (callback == NULL || replay_tracing_tstate != NULL) {
        res = Py_NewRef(replay_trace_aborted_sentinel);
    } else {
        replay_g_stats.traces++;
        replay_tracing_tstate = tstate;
        PyObject *cb_args[4] = {func, args_tup, f_globals ? f_globals : Py_None, f_builtins ? f_builtins : Py_None};
        res = PyObject_Vectorcall(callback, cb_args, 4, NULL);
        replay_tracing_tstate = NULL;
    }
    Py_XDECREF(callback);

    if (res == replay_trace_aborted_sentinel) {
        Py_DECREF(res);
        /* The trace is over, so hot functions that this call reaches can replay. */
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
    if (throwflag || replay_tracing_tstate == tstate || !replay_replay_enabled) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    PyCodeObject *code = frame_get_code(frame);
    if (code == NULL || code_flags_ineligible(code)) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    void *extra = NULL;
    if (PyUnstable_Code_GetExtra((PyObject *)code, replay_code_extra_index, &extra) < 0) {
        PyErr_Clear();
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    if (extra == REJECTED_SENTINEL) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    CodeEntry *entry = (CodeEntry *)extra;
    if (entry != NULL && entry->gen == replay_generation && entry->rejected) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    if (frame_is_instrumented(tstate, code) || !frame_can_pop_fast(tstate, frame)) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    if (entry == NULL) {
        if (code_is_permanently_ineligible(code)) {
            PyUnstable_Code_SetExtra((PyObject *)code, replay_code_extra_index, REJECTED_SENTINEL);
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        entry = replay_code_entry_alloc();
        if (entry == NULL) {
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        if (PyUnstable_Code_SetExtra((PyObject *)code, replay_code_extra_index, entry) < 0) {
            PyErr_Clear();
            replay_code_entry_free(entry);
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        if (!args_or_globals_suggest_numpy(code, frame, frame->f_globals)) {
            entry->rejected = 1;
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        if (frame_has_pending_lazy_arg(code, frame)) {
            entry->pending_skips++;
            if (entry->pending_skips >= MAX_PENDING_SKIPS) {
                entry->rejected = 1;
            }
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        if (replay_cache_size() > 0) {
            PyObject *func = frame_get_func_new_ref(frame);
            if (func != NULL && PyFunction_Check(func) && PyFunction_GetClosure(func) == NULL) {
                int attached = replay_cache_attach(code, entry);
                Py_DECREF(func);
                if (attached > 0) {
                    replay_g_stats.code_cache_hits++;
                    goto try_tapes;
                }
            } else {
                Py_XDECREF(func);
            }
        }
        entry->calls = 1;
        if (replay_warmup_calls > 1) {
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        return invoke_trace_callback(tstate, frame, entry);
    }

    if (entry->gen != replay_generation) {
        replay_code_entry_clear_tapes(entry);
        entry->gen = replay_generation;
        entry->calls = 0;
        entry->pending_skips = 0;
        entry->rejected = 0;
        entry->trace_fails = 0;
        if (!args_or_globals_suggest_numpy(code, frame, frame->f_globals)) {
            entry->rejected = 1;
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        if (frame_has_pending_lazy_arg(code, frame)) {
            entry->pending_skips++;
            if (entry->pending_skips >= MAX_PENDING_SKIPS) {
                entry->rejected = 1;
            }
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        if (replay_cache_size() > 0) {
            PyObject *func = frame_get_func_new_ref(frame);
            if (func != NULL && PyFunction_Check(func) && PyFunction_GetClosure(func) == NULL) {
                int attached = replay_cache_attach(code, entry);
                Py_DECREF(func);
                if (attached > 0) {
                    replay_g_stats.code_cache_hits++;
                    goto try_tapes;
                }
            } else {
                Py_XDECREF(func);
            }
        }
    }

    if (entry->rejected) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

try_tapes:
    /* Fast path: try compiled tapes first. */
    if (entry->n_tapes > 0) {
        int busy = 0;
        for (int i = 0; i < entry->n_tapes; i++) {
            Tape *tape = entry->tapes[i];
            /* Hold the tape for the whole call. A guard can run Python code and a kernel can run
             * without the interpreter lock, and meanwhile clear() or an eviction can drop the
             * tape from this entry. The frame holds the code object, and so the entry itself. */
            replay_tape_incref(tape);
            int guards = replay_tape_check_guards(tape, frame, frame->f_globals, frame->f_builtins);
            if (guards == GUARDS_PASSED) {
                PyObject *res = NULL;
                int rc = replay_tape_execute(tape, &res);
                replay_tape_decref(tape);
                if (rc == 1) {
                    replay_g_stats.hits++;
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
            replay_tape_decref(tape);
            busy |= (guards == GUARDS_BUSY);
        }
        replay_g_stats.misses++;
        if (busy) {
            /* The tape that fits may be the one another thread runs: a new trace would copy it. */
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        int has_dead = 0;
        for (int i = 0; i < entry->n_tapes; i++) {
            if (replay_tape_is_dead(entry->tapes[i])) {
                has_dead = 1;
                break;
            }
        }
        if ((entry->n_tapes < MAX_TAPES || has_dead) && entry->trace_fails < MAX_TRACE_FAILS &&
            !frame_has_pending_lazy_arg(code, frame)) {
            return invoke_trace_callback(tstate, frame, entry);
        }
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    /* Warmup counter: trigger trace once calls reaches replay_warmup_calls. */
    if (frame_has_pending_lazy_arg(code, frame)) {
        if (entry->pending_skips < MAX_PENDING_SKIPS) {
            entry->pending_skips++;
        }
        if (entry->pending_skips >= MAX_PENDING_SKIPS) {
            entry->rejected = 1;
        }
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    entry->calls++;
    if (entry->calls == (uint32_t)replay_warmup_calls) {
        return invoke_trace_callback(tstate, frame, entry);
    }
    return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
}

#endif /* REPLAY_SUPPORTED */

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
    replay_warmup_calls = warmup > 0 ? warmup : 1;
    Py_XSETREF(replay_trace_callback, Py_NewRef(cb));
    if (!replay_replay_enabled) {
        PyInterpreterState *interp = PyInterpreterState_Get();
        prev_eval_frame = _PyInterpreterState_GetEvalFrameFunc(interp);
        _PyInterpreterState_SetEvalFrameFunc(interp, replay_eval_frame);
        replay_replay_enabled = 1;
    }
    Py_RETURN_TRUE;
#endif
}

static PyObject *
py_disable(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
#if REPLAY_SUPPORTED
    if (replay_replay_enabled) {
        PyInterpreterState *interp = PyInterpreterState_Get();
        _PyInterpreterState_SetEvalFrameFunc(interp, prev_eval_frame);
        prev_eval_frame = NULL;
        replay_replay_enabled = 0;
    }
    Py_CLEAR(replay_trace_callback);
    replay_clear_err_cache();
#endif
    Py_RETURN_NONE;
}

static PyObject *
py_clear(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
    replay_generation++;
    /* Freeing a tape can run destructors, which can change the list walked here. */
    replay_tape_frees_hold();
    for (CodeEntry *e = replay_live_entries; e != NULL; e = e->next) {
        replay_code_entry_clear_tapes(e);
        /* Leave `e->gen` stale so the next call re-runs eligibility checks. */
        e->calls = 0;
        e->pending_skips = 0;
        e->rejected = 0;
        e->trace_fails = 0;
    }
    memset(&replay_g_stats, 0, sizeof(replay_g_stats));
    replay_clear_err_cache();
    replay_cache_clear();
    replay_tape_frees_release();
    Py_RETURN_NONE;
}

static PyObject *
py_is_enabled(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    (void)self;
    return PyBool_FromLong(replay_replay_enabled);
}

/* Say whether a tool of `sys.monitoring` watches a code object by itself, as `set_local_events` asks. */
static PyObject *
py_code_is_monitored(PyObject *self, PyObject *code)
{
    (void)self;
    if (!PyCode_Check(code)) {
        PyErr_SetString(PyExc_TypeError, "a code object is needed");
        return NULL;
    }
#if REPLAY_SUPPORTED
    return PyBool_FromLong(code_is_monitored((PyCodeObject *)code));
#else
    Py_RETURN_FALSE;
#endif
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
        "{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "hits", (unsigned long long)replay_g_stats.hits,
        "misses", (unsigned long long)replay_g_stats.misses,
        "traces", (unsigned long long)replay_g_stats.traces,
        "trace_rejects", (unsigned long long)replay_g_stats.trace_rejects,
        "fp_fallbacks", (unsigned long long)replay_g_stats.fp_fallbacks,
        "runtime_fallbacks", (unsigned long long)replay_g_stats.runtime_fallbacks,
        "tapes_compiled", (unsigned long long)replay_g_stats.tapes_compiled,
        "tape_ops", (unsigned long long)replay_g_stats.tape_ops,
        "scratch_bytes", (unsigned long long)replay_total_scratch_bytes,
        "code_cache_hits", (unsigned long long)replay_g_stats.code_cache_hits,
        "code_cache_entries", (unsigned long long)replay_cache_size(),
        "globals_rebinds", (unsigned long long)replay_g_stats.globals_rebinds);
}

/* judge_warning(judge, text): what the recorder's entry in `warnings.filters` calls as its `match`.
 * Every thread that warns while a trace runs meets that entry. For any thread but the tracing one
 * this answers False without running Python code, so the other thread keeps the interpreter lock and
 * its walk over the list of filters is not disturbed. */
static PyObject *
py_judge_warning(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    (void)self;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "judge_warning takes a function and a text");
        return NULL;
    }
    if (replay_tracing_tstate == NULL || replay_tracing_tstate != PyThreadState_Get()) {
        Py_RETURN_FALSE;
    }
    return PyObject_CallOneArg(args[0], args[1]);
}

static PyMethodDef replay_methods[] = {
    {"judge_warning", (PyCFunction)(void (*)(void))py_judge_warning, METH_FASTCALL,
     "judge_warning(judge, text) -> bool"},
    {"enable", py_enable, METH_VARARGS, "enable(replay_trace_callback, warmup=2) -> bool"},
    {"disable", py_disable, METH_NOARGS, "disable() -> None"},
    {"clear", py_clear, METH_NOARGS, "clear() -> None"},
    {"is_enabled", py_is_enabled, METH_NOARGS, "is_enabled() -> bool"},
    {"supported", py_supported, METH_NOARGS, "supported() -> bool"},
    {"register_tape", replay_py_register_tape, METH_VARARGS, "register_tape(code, spec) -> bool"},
    {"reject_code", replay_py_reject_code, METH_VARARGS, "reject_code(code, permanent=False) -> None"},
    {"code_is_monitored", py_code_is_monitored, METH_O, "code_is_monitored(code) -> bool"},
    {"make_view", replay_py_make_view, METH_VARARGS, "make_view(base, shape, strides, offset, typenum) -> ndarray"},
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
    replay_numpy_module = PyImport_ImportModule("numpy");
    if (replay_numpy_module != NULL) {
        PyObject *mm = PyObject_GetAttrString(replay_numpy_module, "matmul");
        if (mm != NULL && PyObject_TypeCheck(mm, &PyUFunc_Type)) {
            replay_np_matmul_ufunc = (PyUFuncObject *)mm;
            replay_np_matmul_dd_idx = replay_find_ufunc_dd_loop(replay_np_matmul_ufunc, 2);
        } else {
            Py_XDECREF(mm);
            PyErr_Clear();
        }
        replay_np_add_ufunc = PyObject_GetAttrString(replay_numpy_module, "add");
        replay_np_sub_ufunc = PyObject_GetAttrString(replay_numpy_module, "subtract");
        replay_np_mul_ufunc = PyObject_GetAttrString(replay_numpy_module, "multiply");
        replay_np_div_ufunc = PyObject_GetAttrString(replay_numpy_module, "true_divide");
        if (PyErr_Occurred()) PyErr_Clear();
    } else {
        PyErr_Clear();
    }
    replay_trace_aborted_sentinel = PyObject_CallNoArgs((PyObject *)&PyBaseObject_Type);
    replay_str__held = PyUnicode_InternFromString("_held");
    replay_str_node = PyUnicode_InternFromString("node");
    replay_str_operation = PyUnicode_InternFromString("operation");
    replay_str_failure = PyUnicode_InternFromString("failure");
    replay_str_value = PyUnicode_InternFromString("value");
    replay_str__steps = PyUnicode_InternFromString("_steps");
    replay_str__seen = PyUnicode_InternFromString("_seen");
    replay_str_strict = PyUnicode_InternFromString("strict");
    replay_str_doubted = PyUnicode_InternFromString("doubted");
    replay_str_doubtful = PyUnicode_InternFromString("doubtful");
    replay_str_exposed = PyUnicode_InternFromString("exposed");
    replay_str_observer = PyUnicode_InternFromString("observer");
    if (replay_str__held == NULL || replay_str_node == NULL || replay_str_operation == NULL ||
        replay_str_failure == NULL || replay_str_value == NULL ||
        replay_str__steps == NULL || replay_str__seen == NULL ||
        replay_str_strict == NULL || replay_str_doubted == NULL ||
        replay_str_doubtful == NULL || replay_str_exposed == NULL ||
        replay_str_observer == NULL) {
        return NULL;
    }

    PyObject *uc = PyImport_ImportModule("numpy._core._ufunc_config");
    if (uc != NULL) {
        replay_np_extobj_cvar = PyObject_GetAttrString(uc, "_extobj_contextvar");
        Py_DECREF(uc);
        if (replay_np_extobj_cvar == NULL) PyErr_Clear();
    } else {
        PyErr_Clear();
    }

    PyObject *mu = PyImport_ImportModule("numpy._core._multiarray_umath");
    if (mu != NULL) {
        replay_np_get_extobj_dict = PyObject_GetAttrString(mu, "_get_extobj_dict");
        Py_DECREF(mu);
        if (replay_np_get_extobj_dict == NULL) PyErr_Clear();
    } else {
        PyErr_Clear();
    }

#if REPLAY_SUPPORTED
    replay_code_extra_index = PyUnstable_Eval_RequestCodeExtraIndex(replay_code_entry_free);
    if (replay_code_extra_index < 0) {
        return NULL;
    }
    replay_dict_watcher_id = PyDict_AddWatcher(replay_dict_watch_callback);
    if (replay_dict_watcher_id < 0) {
        return NULL;
    }
#endif

    PyObject *m = PyModule_Create(&replay_module);
    if (m == NULL) {
        return NULL;
    }

#if !defined(_WIN32)
    PyObject *pool_mod = PyImport_ImportModule("hotkernels._pool");
    if (pool_mod != NULL) {
        PyObject *cap = PyObject_GetAttrString(pool_mod, "_C_API");
        if (cap != NULL && PyCapsule_IsValid(cap, HK_POOL_CAPSULE_NAME)) {
            const hk_pool_api *pool_api = (const hk_pool_api *)PyCapsule_GetPointer(cap, HK_POOL_CAPSULE_NAME);
            if (pool_api != NULL && pool_api->version == HK_POOL_API_VERSION) {
                replay_pool_api = pool_api;
            }
        }
        Py_XDECREF(cap);
        Py_DECREF(pool_mod);
    }
    if (PyErr_Occurred()) PyErr_Clear();
#endif

    /* Export enum constants for replay.py */
    if (PyModule_AddIntConstant(m, "BUF_INPUT", BUF_INPUT) < 0 ||
        PyModule_AddIntConstant(m, "BUF_SCRATCH", BUF_SCRATCH) < 0 ||
        PyModule_AddIntConstant(m, "BUF_OUTPUT", BUF_OUTPUT) < 0 ||
        PyModule_AddIntConstant(m, "BUF_VIEW", BUF_VIEW) < 0 ||
        PyModule_AddIntConstant(m, "BUF_UNUSED", BUF_UNUSED) < 0 ||
        PyModule_AddIntConstant(m, "BUF_LARGE_SCRATCH", BUF_LARGE_SCRATCH) < 0 ||
        PyModule_AddIntConstant(m, "BUF_BITMASK", BUF_BITMASK) < 0 ||
        PyModule_AddIntConstant(m, "IN_ARG_ARRAY", IN_ARG_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_DICT_ARRAY", IN_DICT_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_GLOBAL_ARRAY", IN_GLOBAL_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_INT_LIST", IN_INT_LIST) < 0 ||
        PyModule_AddIntConstant(m, "IN_SCALAR_INT", IN_SCALAR_INT) < 0 ||
        PyModule_AddIntConstant(m, "IN_SCALAR_FLOAT", IN_SCALAR_FLOAT) < 0 ||
        PyModule_AddIntConstant(m, "IN_DICT_FAST", IN_DICT_FAST) < 0 ||
        PyModule_AddIntConstant(m, "IN_MODULE", IN_MODULE) < 0 ||
        PyModule_AddIntConstant(m, "MAX_DIMS", MAX_DIMS) < 0 ||
        PyModule_AddIntConstant(m, "FP_INVALID", FP_INVALID) < 0 ||
        PyModule_AddIntConstant(m, "FP_DIVBYZERO", FP_DIVBYZERO) < 0 ||
        PyModule_AddIntConstant(m, "FP_OVERFLOW", FP_OVERFLOW) < 0 ||
        PyModule_AddIntConstant(m, "FP_UNDERFLOW", FP_UNDERFLOW) < 0 ||
        PyModule_AddIntConstant(m, "IN_NP_FLOAT64", IN_NP_FLOAT64) < 0 ||
        PyModule_AddIntConstant(m, "IN_LAZY_ARRAY", IN_LAZY_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_SCALAR_BOOL", IN_SCALAR_BOOL) < 0 ||
        PyModule_AddIntConstant(m, "IN_SCALAR_COMPLEX", IN_SCALAR_COMPLEX) < 0 ||
        PyModule_AddIntConstant(m, "IN_NP_SCALAR", IN_NP_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "IN_DICT_LAZY_ARRAY", IN_DICT_LAZY_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_GLOBAL_LAZY_ARRAY", IN_GLOBAL_LAZY_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "IN_DYN_INT", IN_DYN_INT) < 0 ||
        PyModule_AddIntConstant(m, "MAX_TAPE_SCRATCH_BYTES", (long)MAX_TAPE_SCRATCH_BYTES) < 0 ||
        PyModule_AddIntConstant(m, "MAX_TOTAL_SCRATCH_BYTES", (long)MAX_TOTAL_SCRATCH_BYTES) < 0 ||
        PyModule_AddIntConstant(m, "OP_MATMUL", OP_MATMUL) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_UNARY", OP_UFUNC_UNARY) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_BINARY", OP_UFUNC_BINARY) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_TERNARY", OP_UFUNC_TERNARY) < 0 ||
        PyModule_AddIntConstant(m, "OP_UFUNC_SCALAR", OP_UFUNC_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_REDUCE", OP_REDUCE) < 0 ||
        PyModule_AddIntConstant(m, "OP_ARGMIN", OP_ARGMIN) < 0 ||
        PyModule_AddIntConstant(m, "OP_COPY", OP_COPY) < 0 ||
        PyModule_AddIntConstant(m, "OP_FILL", OP_FILL) < 0 ||
        PyModule_AddIntConstant(m, "OP_CAST", OP_CAST) < 0 ||
        PyModule_AddIntConstant(m, "OP_CONST_BYTES", OP_CONST_BYTES) < 0 ||
        PyModule_AddIntConstant(m, "OP_WHERE", OP_WHERE) < 0 ||
        PyModule_AddIntConstant(m, "OP_BUF_TO_SCALAR", OP_BUF_TO_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_GET_ELEM", OP_GET_ELEM) < 0 ||
        PyModule_AddIntConstant(m, "OP_SET_ELEM", OP_SET_ELEM) < 0 ||
        PyModule_AddIntConstant(m, "OP_TAKE_AXIS", OP_TAKE_AXIS) < 0 ||
        PyModule_AddIntConstant(m, "OP_GATHER_2D", OP_GATHER_2D) < 0 ||
        PyModule_AddIntConstant(m, "OP_SCATTER", OP_SCATTER) < 0 ||
        PyModule_AddIntConstant(m, "OP_MASK_ASSIGN", OP_MASK_ASSIGN) < 0 ||
        PyModule_AddIntConstant(m, "OP_CHECK_COUNT", OP_CHECK_COUNT) < 0 ||
        PyModule_AddIntConstant(m, "OP_SET_DYN_CONST", OP_SET_DYN_CONST) < 0 ||
        PyModule_AddIntConstant(m, "OP_LOOP_BEGIN", OP_LOOP_BEGIN) < 0 ||
        PyModule_AddIntConstant(m, "OP_LOOP_END", OP_LOOP_END) < 0 ||
        PyModule_AddIntConstant(m, "OP_FUSED_ELEM", OP_FUSED_ELEM) < 0 ||
        PyModule_AddIntConstant(m, "OP_FUSED_REDUCE", OP_FUSED_REDUCE) < 0 ||
        PyModule_AddIntConstant(m, "OP_OUTER_ADD_K1", OP_OUTER_ADD_K1) < 0 ||
        PyModule_AddIntConstant(m, "OP_FUSED_SCALAR_LOOP", OP_FUSED_SCALAR_LOOP) < 0 ||
        PyModule_AddIntConstant(m, "OP_FUSED_PROGRAM", OP_FUSED_PROGRAM) < 0 ||
        PyModule_AddIntConstant(m, "OP_ROTATE", OP_ROTATE) < 0 ||
        PyModule_AddIntConstant(m, "OP_DYN_TO_SCALAR", OP_DYN_TO_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_COPY_DYN", OP_COPY_DYN) < 0 ||
        PyModule_AddIntConstant(m, "OP_LOOP_BREAK_IF_ZERO", OP_LOOP_BREAK_IF_ZERO) < 0 ||
        PyModule_AddIntConstant(m, "OP_MGRID_2D", OP_MGRID_2D) < 0 ||
        PyModule_AddIntConstant(m, "OP_SCATTER_2D", OP_SCATTER_2D) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_PACK", OP_BM_PACK) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_UNPACK", OP_BM_UNPACK) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_CMP_SCALAR", OP_BM_CMP_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_CMP_ARRAY", OP_BM_CMP_ARRAY) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_CMP_RANGE", OP_BM_CMP_RANGE) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_UNARY_PRED", OP_BM_UNARY_PRED) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_BINOP", OP_BM_BINOP) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_NOT", OP_BM_NOT) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_REDUCE", OP_BM_REDUCE) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_NONZERO", OP_BM_NONZERO) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_COMPRESS", OP_BM_COMPRESS) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_WHERE", OP_BM_WHERE) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_MASKFILL", OP_BM_MASKFILL) < 0 ||
        PyModule_AddIntConstant(m, "OP_BM_SCATTER_2D", OP_BM_SCATTER_2D) < 0 ||
        PyModule_AddIntConstant(m, "OP_TEMPORAL_STENCIL", OP_TEMPORAL_STENCIL) < 0 ||
        PyModule_AddIntConstant(m, "TSTEP_FUSED", TSTEP_FUSED) < 0 ||
        PyModule_AddIntConstant(m, "TSTEP_COPY_2D", TSTEP_COPY_2D) < 0 ||
        PyModule_AddIntConstant(m, "TBOUND_FILL", TBOUND_FILL) < 0 ||
        PyModule_AddIntConstant(m, "TBOUND_COPY", TBOUND_COPY) < 0 ||
        PyModule_AddIntConstant(m, "TOPERAND_STATE_CUR", TOPERAND_STATE_CUR) < 0 ||
        PyModule_AddIntConstant(m, "TOPERAND_SCRATCH_2D", TOPERAND_SCRATCH_2D) < 0 ||
        PyModule_AddIntConstant(m, "TOPERAND_CONST_2D", TOPERAND_CONST_2D) < 0 ||
        PyModule_AddIntConstant(m, "TOUT_STATE", TOUT_STATE) < 0 ||
        PyModule_AddIntConstant(m, "TOUT_SCRATCH_2D", TOUT_SCRATCH_2D) < 0 ||
        PyModule_AddIntConstant(m, "BM_CMP_GT", BM_CMP_GT) < 0 ||
        PyModule_AddIntConstant(m, "BM_CMP_GE", BM_CMP_GE) < 0 ||
        PyModule_AddIntConstant(m, "BM_CMP_LT", BM_CMP_LT) < 0 ||
        PyModule_AddIntConstant(m, "BM_CMP_LE", BM_CMP_LE) < 0 ||
        PyModule_AddIntConstant(m, "BM_CMP_EQ", BM_CMP_EQ) < 0 ||
        PyModule_AddIntConstant(m, "BM_CMP_NE", BM_CMP_NE) < 0 ||
        PyModule_AddIntConstant(m, "BM_OP_AND", BM_OP_AND) < 0 ||
        PyModule_AddIntConstant(m, "BM_OP_OR", BM_OP_OR) < 0 ||
        PyModule_AddIntConstant(m, "BM_OP_XOR", BM_OP_XOR) < 0 ||
        PyModule_AddIntConstant(m, "BM_PRED_ISFINITE", BM_PRED_ISFINITE) < 0 ||
        PyModule_AddIntConstant(m, "BM_PRED_ISNAN", BM_PRED_ISNAN) < 0 ||
        PyModule_AddIntConstant(m, "BM_PRED_ISINF", BM_PRED_ISINF) < 0 ||
        PyModule_AddIntConstant(m, "BM_RED_COUNT", BM_RED_COUNT) < 0 ||
        PyModule_AddIntConstant(m, "BM_RED_ANY", BM_RED_ANY) < 0 ||
        PyModule_AddIntConstant(m, "BM_RED_ALL", BM_RED_ALL) < 0 ||
        PyModule_AddIntConstant(m, "BM_VAL_SCALAR", BM_VAL_SCALAR) < 0 ||
        PyModule_AddIntConstant(m, "BM_VAL_FULL", BM_VAL_FULL) < 0 ||
        PyModule_AddIntConstant(m, "BM_VAL_COMPRESSED", BM_VAL_COMPRESSED) < 0 ||
        PyModule_AddIntConstant(m, "RED_FLAG_HAS_INITIAL", RED_FLAG_HAS_INITIAL) < 0 ||
        PyModule_AddIntConstant(m, "RED_FLAG_KEEPDIMS", RED_FLAG_KEEPDIMS) < 0 ||
        PyModule_AddIntConstant(m, "MATMUL_PLUS_ZERO", MATMUL_PLUS_ZERO) < 0 ||
        PyModule_AddIntConstant(m, "MATMUL_KEEP_ZERO_SIGN", MATMUL_KEEP_ZERO_SIGN) < 0 ||
        PyModule_AddIntConstant(m, "RED_FLAG_WHERE_FALSE", RED_FLAG_WHERE_FALSE) < 0 ||
        PyModule_AddIntConstant(m, "RED_FLAG_SCALAR_OUT", RED_FLAG_SCALAR_OUT) < 0 ||
        PyModule_AddIntConstant(m, "ARGMIN_FLAG_KEEPDIMS", ARGMIN_FLAG_KEEPDIMS) < 0 ||
        PyModule_AddIntConstant(m, "ARGMIN_FLAG_DYN_OUT", ARGMIN_FLAG_DYN_OUT) < 0 ||
        PyModule_AddIntConstant(m, "SET_STORE", SET_STORE) < 0 ||
        PyModule_AddIntConstant(m, "SET_ADD", SET_ADD) < 0 ||
        PyModule_AddIntConstant(m, "SCATTER_SET", SCATTER_SET) < 0 ||
        PyModule_AddIntConstant(m, "SCATTER_ADD_2D_ARANGE", SCATTER_ADD_2D_ARANGE) < 0 ||
        PyModule_AddIntConstant(m, "MASK_SET", MASK_SET) < 0 ||
        PyModule_AddIntConstant(m, "MASK_UFUNC", MASK_UFUNC) < 0 ||
        PyModule_AddIntConstant(m, "MASK_ZERO_LE", MASK_ZERO_LE) < 0 ||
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
        PyModule_AddIntConstant(m, "RET_VIEW", RET_VIEW) < 0 ||
        PyModule_AddIntConstant(m, "NPY_BOOL", NPY_BOOL) < 0 ||
        PyModule_AddIntConstant(m, "NPY_INT8", NPY_INT8) < 0 ||
        PyModule_AddIntConstant(m, "NPY_UINT8", NPY_UINT8) < 0 ||
        PyModule_AddIntConstant(m, "NPY_INT16", NPY_INT16) < 0 ||
        PyModule_AddIntConstant(m, "NPY_UINT16", NPY_UINT16) < 0 ||
        PyModule_AddIntConstant(m, "NPY_INT32", NPY_INT32) < 0 ||
        PyModule_AddIntConstant(m, "NPY_UINT32", NPY_UINT32) < 0 ||
        PyModule_AddIntConstant(m, "NPY_INT64", NPY_INT64) < 0 ||
        PyModule_AddIntConstant(m, "NPY_UINT64", NPY_UINT64) < 0 ||
        PyModule_AddIntConstant(m, "NPY_HALF", NPY_HALF) < 0 ||
        PyModule_AddIntConstant(m, "NPY_FLOAT", NPY_FLOAT) < 0 ||
        PyModule_AddIntConstant(m, "NPY_DOUBLE", NPY_DOUBLE) < 0 ||
        PyModule_AddIntConstant(m, "NPY_CFLOAT", NPY_CFLOAT) < 0 ||
        PyModule_AddIntConstant(m, "NPY_CDOUBLE", NPY_CDOUBLE) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    if (PyModule_AddObjectRef(m, "TRACE_ABORTED", replay_trace_aborted_sentinel) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    return m;
}
