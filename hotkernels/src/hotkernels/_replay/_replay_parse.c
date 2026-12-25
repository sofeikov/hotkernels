/* Errstate tracking, PyDict_Watch registry, tape teardown, and spec parsing. */
#include "_replay_internal.h"
#include "_fused_internal.h"
#include <limits.h>

static PyObject *cached_extobj = NULL;     /* last seen capsule from _extobj_contextvar */
static unsigned int cached_err_mask = FP_INVALID | FP_DIVBYZERO | FP_OVERFLOW;

static unsigned int
refresh_err_mask(PyObject *cur_capsule)
{
    unsigned int mask = FP_ALL; /* conservative fallback */
    if (replay_np_get_extobj_dict != NULL) {
        PyObject *d = PyObject_CallNoArgs(replay_np_get_extobj_dict);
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

unsigned int
replay_current_err_mask(void)
{
    if (replay_np_extobj_cvar == NULL) {
        return FP_ALL;
    }
    PyObject *cur = NULL;
    if (PyContextVar_Get(replay_np_extobj_cvar, NULL, &cur) < 0) {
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

void
replay_clear_err_cache(void)
{
    Py_CLEAR(cached_extobj);
    cached_err_mask = FP_INVALID | FP_DIVBYZERO | FP_OVERFLOW;
}

static WatchSlot *watch_table = NULL;
static size_t watch_cap = 0;
static size_t watch_used = 0;

static inline size_t
ptr_hash(const void *p)
{
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)x;
}

void
replay_watched_dict_decref(WatchedDict *wd)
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

WatchedDict *
replay_watch_dict_acquire(PyObject *dict)
{
    if (dict == NULL || !PyDict_Check(dict) || replay_dict_watcher_id < 0) {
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
    if (PyDict_Watch(replay_dict_watcher_id, dict) < 0) {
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
int
replay_dict_watch_callback(PyDict_WatchEvent event, PyObject *dict, PyObject *key, PyObject *new_value)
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
                replay_watched_dict_decref(wd);
            }
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}
#endif
/* ------------------------------------------------------------------------- */
/* Tape teardown                                                             */
/* ------------------------------------------------------------------------- */

void
replay_tape_free(Tape *t)
{
    if (t == NULL) {
        return;
    }
    replay_watched_dict_decref(t->globals_wd);
    replay_watched_dict_decref(t->builtins_wd);
    if (t->global_guards != NULL) {
        for (int i = 0; i < t->n_global_guards; i++) {
            Py_XDECREF(t->global_guards[i].key);
            Py_XDECREF(t->global_guards[i].obj);
            replay_code_key_free(t->global_guards[i].helper_key);
            Py_XDECREF(t->global_guards[i].helper_defaults);
            Py_XDECREF(t->global_guards[i].helper_kwdefaults);
        }
        free(t->global_guards);
    }
    for (int i = 0; i < t->n_inputs; i++) {
        Py_XDECREF(t->inputs[i].key);
        Py_XDECREF(t->inputs[i].expected_module);
        Py_XDECREF(t->inputs[i].expected_scalar_type);
        Py_XDECREF(t->inputs[i].lazy_array_type);
        Py_XDECREF(t->inputs[i].lazy_cell_type);
        Py_XDECREF(t->inputs[i].lazy_graph_mod);
        Py_XDECREF(t->inputs[i].cached_owned);
        replay_watched_dict_decref(t->inputs[i].dict_wd);
        free(t->inputs[i].dyn_bounds);
    }
    free(t->inputs);
    for (int i = 0; i < t->n_bufs; i++) {
        if (t->bufs[i].owns_scratch) {
            free(t->bufs[i].scratch_ptr);
        }
    }
    if (t->scratch_arena != NULL) {
        free(t->scratch_arena);
        t->scratch_arena = NULL;
    }
    if (t->scratch_arena_bytes > 0) {
        if (replay_total_scratch_bytes >= t->scratch_arena_bytes) {
            replay_total_scratch_bytes -= t->scratch_arena_bytes;
        } else {
            replay_total_scratch_bytes = 0;
        }
        t->scratch_arena_bytes = 0;
    }
    free(t->bufs);
    free(t->live_ptrs);
    free(t->out_arrs);
    free(t->scalars);
    free(t->dyn_ints);
    free(t->flaps);
    for (int i = 0; i < t->n_fused_progs; i++) {
        FusedProgSpec *fp = &t->fused_progs[i];
        Py_XDECREF(fp->prog_cap);
        free(fp->array_bufs);
        free(fp->scalar_kinds);
        free(fp->scalar_slots);
        free(fp->scalar_consts);
    }
    free(t->fused_progs);
    free(t->rotates);
    for (int i = 0; i < t->n_temporal_stencils; i++) {
        TemporalStencilSpec *ts = &t->temporal_stencils[i];
        Py_XDECREF(ts->exec_tile_cap);
        Py_XDECREF(ts->get_threads_cap);
        for (int s = 0; s < ts->n_steps; s++) {
            TemporalStepSpec *st = &ts->steps[s];
            Py_XDECREF(st->prog_cap);
            free(st->operands);
            free(st->scalar_kinds);
            free(st->scalar_slots);
            free(st->scalar_consts);
            free(st->resolved_numbers);
        }
        free(ts->tile_workspace);
        ts->tile_workspace = NULL;
        ts->tile_workspace_bytes = 0;
    }
    free(t->temporal_stencils);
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

CodeEntry *
replay_code_entry_alloc(void)
{
    CodeEntry *e = (CodeEntry *)calloc(1, sizeof(CodeEntry));
    if (e == NULL) {
        return NULL;
    }
    e->gen = replay_generation;
    e->prev = NULL;
    e->next = replay_live_entries;
    if (replay_live_entries != NULL) {
        replay_live_entries->prev = e;
    }
    replay_live_entries = e;
    return e;
}

void
replay_tape_incref(Tape *t)
{
    if (t != NULL) {
        t->refs++;
    }
}

void
replay_tape_decref(Tape *t)
{
    if (t != NULL && --t->refs == 0) {
        replay_tape_free(t);
    }
}

int
replay_tape_is_dead(const Tape *t)
{
    if (t == NULL) {
        return 1;
    }
    if (t->builtins_wd == NULL || !t->builtins_wd->alive ||
        t->builtins_wd->ver != t->builtins_ver) {
        return 1;
    }
    for (int i = 0; i < t->n_global_guards; i++) {
        if (t->global_guards[i].kind == GG_WEAKREF &&
            weakref_is_dead(t->global_guards[i].obj)) {
            return 1;
        }
    }
    for (int i = 0; i < t->n_inputs; i++) {
        if (t->inputs[i].kind == IN_MODULE &&
            t->inputs[i].expected_module_is_weakref &&
            weakref_is_dead(t->inputs[i].expected_module)) {
            return 1;
        }
    }
    return 0;
}

void
replay_code_entry_clear_tapes(CodeEntry *e)
{
    for (int i = 0; i < e->n_tapes; i++) {
        replay_tape_decref(e->tapes[i]);
        e->tapes[i] = NULL;
    }
    e->n_tapes = 0;
}

void
replay_code_entry_free(void *ptr)
{
    if (ptr == NULL || ptr == REJECTED_SENTINEL) {
        return;
    }
    CodeEntry *e = (CodeEntry *)ptr;
    if (e->prev != NULL) {
        e->prev->next = e->next;
    } else if (replay_live_entries == e) {
        replay_live_entries = e->next;
    }
    if (e->next != NULL) {
        e->next->prev = e->prev;
    }
    e->prev = NULL;
    e->next = NULL;
    replay_code_entry_clear_tapes(e);
    free(e);
}

static int
parse_scalar_value(PyObject *obj, int typenum, ScalarVal *out)
{
    memset(out, 0, sizeof(*out));
    out->typenum = typenum;
    if (obj == NULL) return -1;
    if (PyBytes_Check(obj) && PyBytes_GET_SIZE(obj) == (Py_ssize_t)dtype_itemsize(typenum)) {
        memcpy(&out->u, PyBytes_AS_STRING(obj), (size_t)dtype_itemsize(typenum));
        return 0;
    }
    switch (typenum) {
    case NPY_BOOL: {
        int b = PyObject_IsTrue(obj);
        if (b < 0) return -1;
        out->u.b = (npy_bool)b;
        return 0;
    }
    case NPY_INT8: {
        long long v = PyLong_AsLongLong(obj);
        if (v == -1 && PyErr_Occurred()) return -1;
        out->u.i8 = (int8_t)v;
        return 0;
    }
    case NPY_UINT8: {
        unsigned long long v = PyLong_AsUnsignedLongLongMask(obj);
        if (v == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        out->u.u8 = (uint8_t)v;
        return 0;
    }
    case NPY_INT16: {
        long long v = PyLong_AsLongLong(obj);
        if (v == -1 && PyErr_Occurred()) return -1;
        out->u.i16 = (int16_t)v;
        return 0;
    }
    case NPY_UINT16: {
        unsigned long long v = PyLong_AsUnsignedLongLongMask(obj);
        if (v == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        out->u.u16 = (uint16_t)v;
        return 0;
    }
    case NPY_INT32: {
        long long v = PyLong_AsLongLong(obj);
        if (v == -1 && PyErr_Occurred()) return -1;
        out->u.i32 = (int32_t)v;
        return 0;
    }
    case NPY_UINT32: {
        unsigned long long v = PyLong_AsUnsignedLongLongMask(obj);
        if (v == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        out->u.u32 = (uint32_t)v;
        return 0;
    }
    case NPY_INT64: {
        long long v = PyLong_AsLongLong(obj);
        if (v == -1 && PyErr_Occurred()) return -1;
        out->u.i64 = (int64_t)v;
        return 0;
    }
    case NPY_UINT64: {
        unsigned long long v = PyLong_AsUnsignedLongLongMask(obj);
        if (v == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        out->u.u64 = (uint64_t)v;
        return 0;
    }
    case NPY_HALF: {
        double v = PyFloat_AsDouble(obj);
        if (v == -1.0 && PyErr_Occurred()) return -1;
        out->u.f16 = replay_double_to_half(v);
        return 0;
    }
    case NPY_FLOAT: {
        double v = PyFloat_AsDouble(obj);
        if (v == -1.0 && PyErr_Occurred()) return -1;
        out->u.f = (float)v;
        return 0;
    }
    case NPY_DOUBLE:
        out->u.d = PyFloat_AsDouble(obj);
        if (out->u.d == -1.0 && PyErr_Occurred()) return -1;
        return 0;
    case NPY_CFLOAT: {
        Py_complex z;
        if (PyComplex_Check(obj)) {
            z = PyComplex_AsCComplex(obj);
        } else {
            double re = PyFloat_AsDouble(obj);
            if (re == -1.0 && PyErr_Occurred()) return -1;
            z.real = re; z.imag = 0.0;
        }
        if (PyErr_Occurred()) return -1;
        out->u.cf.re = (float)z.real;
        out->u.cf.im = (float)z.imag;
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
    default:
        return -1;
    }
}

static int
parse_dict_int(PyObject *d, const char *key, int *out)
{
    PyObject *v = PyDict_GetItemString(d, key);
    if (v == NULL) return -1;
    long lv = PyLong_AsLong(v);
    if ((lv == -1 && PyErr_Occurred()) || lv < INT_MIN || lv > INT_MAX) return -1;
    *out = (int)lv;
    return 0;
}

static int
parse_temporal_operand(const TemporalStencilSpec *ts, PyObject *d,
                       const char *k_kind, const char *k_idx,
                       const char *k_dr, const char *k_dc,
                       TemporalOperandSpec *out)
{
    if (parse_dict_int(d, k_kind, &out->kind) < 0 ||
        parse_dict_int(d, k_idx, &out->idx) < 0 ||
        parse_dict_int(d, k_dr, &out->dr) < 0 ||
        parse_dict_int(d, k_dc, &out->dc) < 0) {
        return -1;
    }
    if (out->kind == TOPERAND_STATE_CUR) {
        int max_idx = (ts->rotate_len > 0) ? (ts->rotate_len - 1) : ts->n_states;
        if (out->idx < 0 || out->idx >= max_idx) return -1;
        if (out->dr < -ts->dy_minus || out->dr > ts->dy_plus) return -1;
        if (out->dc < -ts->dx_minus || out->dc > ts->dx_plus) return -1;
        if ((npy_intp)ts->int_r0 + (npy_intp)out->dr < 0 ||
            (npy_intp)ts->int_r1 + (npy_intp)out->dr > (npy_intp)ts->height) return -1;
        if ((npy_intp)ts->int_c0 + (npy_intp)out->dc < 0 ||
            (npy_intp)ts->int_c1 + (npy_intp)out->dc > (npy_intp)ts->width) return -1;
        return 0;
    }
    if (out->kind == TOPERAND_SCRATCH_2D) {
        if (out->idx < 0 || out->idx >= ts->n_scratch_2d) return -1;
        if (out->dr != 0 || out->dc != 0) return -1;
        return 0;
    }
    if (out->kind == TOPERAND_CONST_2D) {
        if (out->idx < 0 || out->idx >= ts->n_consts) return -1;
        if (out->dr < -ts->height || out->dr > ts->height) return -1;
        if (out->dc < -ts->width || out->dc > ts->width) return -1;
        return 0;
    }
    return -1;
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

PyObject *
replay_py_register_tape(PyObject *self, PyObject *args)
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
    if (PyUnstable_Code_GetExtra(code_obj, replay_code_extra_index, &extra) < 0) {
        return NULL;
    }
    CodeEntry *entry = (extra == NULL || extra == REJECTED_SENTINEL) ? NULL : (CodeEntry *)extra;
    if (entry == NULL) {
        entry = replay_code_entry_alloc();
        if (entry == NULL) return PyErr_NoMemory();
        if (PyUnstable_Code_SetExtra(code_obj, replay_code_extra_index, entry) < 0) {
            replay_code_entry_free(entry);
            return NULL;
        }
    }
    if (entry->n_tapes >= MAX_TAPES) {
        /* Evict any dead tape first, or oldest tape (FIFO). */
        int evict = 0;
        for (int i = 0; i < entry->n_tapes; i++) {
            if (replay_tape_is_dead(entry->tapes[i])) {
                evict = i;
                break;
            }
        }
        replay_tape_decref(entry->tapes[evict]);
        for (int i = evict; i < entry->n_tapes - 1; i++) {
            entry->tapes[i] = entry->tapes[i + 1];
        }
        entry->n_tapes--;
    }

    Tape *t = (Tape *)calloc(1, sizeof(Tape));
    if (t == NULL) return PyErr_NoMemory();
    t->refs = 1;
    t->cacheable = 1;
    t->in_use = 0;

    PyObject *f_globals = PyDict_GetItemString(spec, "globals");
    PyObject *f_builtins = PyDict_GetItemString(spec, "builtins");
    t->globals_wd = replay_watch_dict_acquire(f_globals);
    t->builtins_wd = replay_watch_dict_acquire(f_builtins);
    if (t->globals_wd == NULL || t->builtins_wd == NULL) {
        replay_tape_decref(t);
        Py_RETURN_FALSE;
    }
    t->globals_ver = t->globals_wd->ver;
    t->expected_globals = f_globals;
    PyObject *gg = PyDict_GetItemString(spec, "global_guards");
    if (gg != NULL && PyList_Check(gg)) {
        t->n_global_guards = (int)PyList_GET_SIZE(gg);
        if (t->n_global_guards > 0) {
            t->global_guards = (GlobalGuard *)calloc((size_t)t->n_global_guards, sizeof(GlobalGuard));
            if (!t->global_guards) goto oom;
            for (int i = 0; i < t->n_global_guards; i++) {
                PyObject *pair = PyList_GET_ITEM(gg, i);
                PyObject *k = PyTuple_GET_ITEM(pair, 0);
                PyObject *v = PyTuple_GET_ITEM(pair, 1);
                GlobalGuard *g = &t->global_guards[i];
                g->key = Py_NewRef(k);
                /* Sentinel Py_NotImplemented means key must be absent from f_globals. */
                if (v == Py_NotImplemented) {
                    g->kind = GG_ABSENT;
                    continue;
                }
                if (replay_is_immutable_primitive(v, 0)) {
                    g->kind = GG_EXACT_REF;
                    g->obj = Py_NewRef(v);
                    continue;
                }
                if (PyFunction_Check(v) && PyFunction_GetGlobals(v) == f_globals &&
                    PyFunction_GetClosure(v) == NULL) {
                    PyObject *fd = ((PyFunctionObject *)v)->func_dict;
                    int fd_empty = (fd == NULL || (PyDict_Check(fd) && PyDict_GET_SIZE(fd) == 0));
                    PyObject *defs = PyFunction_GetDefaults(v);
                    int defs_ok = (defs == NULL || replay_is_immutable_primitive(defs, 0));
                    PyObject *kwdefs = PyFunction_GetKwDefaults(v);
                    int kwdefs_ok = 1;
                    if (kwdefs != NULL) {
                        if (!PyDict_CheckExact(kwdefs)) {
                            kwdefs_ok = 0;
                        } else {
                            Py_ssize_t pos = 0;
                            PyObject *dk = NULL, *dv = NULL;
                            while (PyDict_Next(kwdefs, &pos, &dk, &dv)) {
                                if (!replay_is_immutable_primitive(dk, 0) ||
                                    !replay_is_immutable_primitive(dv, 0)) {
                                    kwdefs_ok = 0;
                                    break;
                                }
                            }
                        }
                    }
                    CodeKey *hk = (fd_empty && defs_ok && kwdefs_ok)
                        ? replay_code_key_build((PyCodeObject *)PyFunction_GetCode(v))
                        : NULL;
                    if (hk != NULL) {
                        g->kind = GG_HELPER;
                        g->helper_key = hk;
                        g->helper_defaults = Py_XNewRef(defs);
                        if (kwdefs != NULL) {
                            g->helper_kwdefaults = PyDict_Copy(kwdefs);
                            if (g->helper_kwdefaults == NULL) goto oom;
                        }
                        continue;
                    }
                }
                PyObject *wr = PyWeakref_NewRef(v, NULL);
                if (wr != NULL) {
                    g->kind = GG_WEAKREF;
                    g->obj = wr;
                } else {
                    PyErr_Clear();
                    g->kind = GG_EXACT_REF;
                    g->obj = Py_NewRef(v);
                    t->cacheable = 0;
                }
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
        bs->len_dyn_idx = -1;
        PyObject *shape = PyDict_GetItemString(b, "shape");
        bs->ndim = parse_int_tuple(shape, bs->dims, MAX_DIMS);
        if (bs->ndim < 0) goto fail;
        npy_intp ne = 1;
        for (int d = 0; d < bs->ndim; d++) ne *= bs->dims[d];
        bs->nelems = ne;
        size_t esz = (size_t)dtype_itemsize(bs->typenum);
        if (bs->kind == BUF_BITMASK) {
            size_t nwords = bm_word_count((size_t)(ne > 0 ? ne : 0));
            bs->nbytes = (nwords > 0 ? nwords : 1) * sizeof(uint64_t);
        } else {
            bs->nbytes = (size_t)(ne > 0 ? ne : 1) * esz;
        }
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
        if ((tmp_kind = PyDict_GetItemString(b, "len_dyn_idx")) != NULL && tmp_kind != Py_None) {
            int ldi = (int)PyLong_AsLong(tmp_kind);
            if (PyErr_Occurred() || ldi < -1 || ldi >= t->n_dyn_ints) goto fail;
            if (ldi >= 0 && (bs->ndim != 1 || (bs->kind != BUF_BITMASK && !buf_is_c_contiguous(bs)))) goto fail;
            bs->len_dyn_idx = ldi;
        }
        if (bs->kind == BUF_INPUT && bs->mutated && bs->nelems > 0 && !buf_is_c_contiguous(bs)) {
            npy_intp min_off = 0, max_off = 0;
            for (int d = 0; d < bs->ndim; d++) {
                if (bs->dims[d] <= 1) continue;
                npy_intp ext = (bs->dims[d] - 1) * bs->strides[d];
                if (ext < 0) min_off += ext;
                else max_off += ext;
            }
            size_t span = (size_t)(max_off - min_off) + esz;
            if (span > (64ULL * 1024ULL * 1024ULL)) goto fail;
            bs->shadow_strided = 1;
            bs->shadow_min_off = min_off;
            bs->shadow_span = span;
        }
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
        if (bs->kind == BUF_SCRATCH || bs->kind == BUF_BITMASK) {
            PyObject *off_obj = PyDict_GetItemString(b, "scratch_offset");
            if (off_obj != NULL && off_obj != Py_None) {
                Py_ssize_t off = PyLong_AsSsize_t(off_obj);
                if (off < 0 || (size_t)off % SCRATCH_ALIGN != 0) goto fail;
                bs->scratch_offset = (size_t)off;
            }
        }
    }

    /* Single shared 64-byte-aligned scratch arena bounded per-tape and globally. */
    size_t arena_req = 0;
    PyObject *arena_obj = PyDict_GetItemString(spec, "scratch_arena_bytes");
    if (arena_obj != NULL && arena_obj != Py_None) {
        Py_ssize_t val = PyLong_AsSsize_t(arena_obj);
        if (val < 0) goto fail;
        arena_req = (size_t)val;
    } else {
        for (int i = 0; i < t->n_bufs; i++) {
            if (t->bufs[i].kind == BUF_SCRATCH || t->bufs[i].kind == BUF_BITMASK) {
                size_t aligned = ((t->bufs[i].nbytes + SCRATCH_ALIGN - 1) / SCRATCH_ALIGN) * SCRATCH_ALIGN;
                t->bufs[i].scratch_offset = arena_req;
                arena_req += aligned;
            }
        }
    }
    for (int i = 0; i < t->n_bufs; i++) {
        if (t->bufs[i].kind == BUF_SCRATCH || t->bufs[i].kind == BUF_BITMASK) {
            if (t->bufs[i].scratch_offset > arena_req ||
                t->bufs[i].nbytes > arena_req - t->bufs[i].scratch_offset) {
                goto fail;
            }
        }
    }
    if (arena_req > 0) {
        size_t alloc_sz = ((arena_req + SCRATCH_ALIGN - 1) / SCRATCH_ALIGN) * SCRATCH_ALIGN;
        if (alloc_sz > MAX_TAPE_SCRATCH_BYTES) goto fail;
        if (alloc_sz > MAX_TOTAL_SCRATCH_BYTES ||
            replay_total_scratch_bytes > MAX_TOTAL_SCRATCH_BYTES - alloc_sz) {
            goto fail;
        }
        if (posix_memalign(&t->scratch_arena, SCRATCH_ALIGN, alloc_sz) != 0) {
            t->scratch_arena = NULL;
            goto oom;
        }
        memset(t->scratch_arena, 0, alloc_sz);
        t->scratch_arena_bytes = alloc_sz;
        replay_total_scratch_bytes += alloc_sz;
        for (int i = 0; i < t->n_bufs; i++) {
            if (t->bufs[i].kind == BUF_SCRATCH || t->bufs[i].kind == BUF_BITMASK) {
                t->bufs[i].scratch_ptr = (char *)t->scratch_arena + t->bufs[i].scratch_offset;
                t->bufs[i].owns_scratch = 0;
            }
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
                || in->kind == IN_LAZY_ARRAY || in->kind == IN_DICT_LAZY_ARRAY
                || in->kind == IN_GLOBAL_LAZY_ARRAY) {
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
            PyObject *clazy = PyDict_GetItemString(d, "cached_lazy_obj");
            if (clazy != NULL && clazy != Py_None) {
                in->cached_lazy_obj = clazy; /* borrowed; valid while watched dict matches */
            }
            if (in->kind == IN_LAZY_ARRAY || in->kind == IN_DICT_LAZY_ARRAY
                    || in->kind == IN_GLOBAL_LAZY_ARRAY) {
                PyObject *lat = PyDict_GetItemString(d, "lazy_array_type");
                PyObject *lct = PyDict_GetItemString(d, "lazy_cell_type");
                if (lat == NULL || !PyType_Check(lat) || lct == NULL || !PyType_Check(lct)) goto fail;
                in->lazy_array_type = Py_NewRef(lat);
                in->lazy_cell_type = Py_NewRef(lct);
                PyObject *lgm = PyDict_GetItemString(d, "lazy_graph_mod");
                if (lgm != NULL && lgm != Py_None) {
                    in->lazy_graph_mod = Py_NewRef(lgm);
                } else if (in->buf_id >= 0 && in->buf_id < t->n_bufs && t->bufs[in->buf_id].mutated) {
                    goto fail;
                }
            }
        } else if (in->kind == IN_DICT_FAST) {
            PyObject *dobj = PyDict_GetItemString(d, "dict_obj");
            in->dict_wd = replay_watch_dict_acquire(dobj);
            if (in->dict_wd != NULL) {
                in->dict_ver = in->dict_wd->ver;
                in->cached_dict = dobj;
            }
        } else if (in->kind == IN_MODULE) {
            PyObject *mobj = PyDict_GetItemString(d, "module_obj");
            if (mobj == NULL) goto fail;
            PyObject *wr = PyWeakref_NewRef(mobj, NULL);
            if (wr != NULL) {
                in->expected_module = wr;
                in->expected_module_is_weakref = 1;
            } else {
                PyErr_Clear();
                in->expected_module = Py_NewRef(mobj);
                in->expected_module_is_weakref = 0;
                t->cacheable = 0;
            }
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
        } else if (in->kind == IN_DYN_INT) {
            PyObject *off_obj = PyDict_GetItemString(d, "dyn_offset");
            if (off_obj == NULL) goto fail;
            in->dyn_offset = (int)PyLong_AsLong(off_obj);
            if (in->dyn_offset < 0 || in->dyn_offset >= t->n_dyn_ints) goto fail;
            PyObject *min_obj = PyDict_GetItemString(d, "min_val");
            in->expected_int = (min_obj != NULL && min_obj != Py_None)
                ? (int64_t)PyLong_AsLongLong(min_obj) : 0;
            if (PyErr_Occurred()) goto fail;
        } else if (in->kind == IN_SCALAR_FLOAT || in->kind == IN_NP_FLOAT64) {
            double dv = PyFloat_AsDouble(PyDict_GetItemString(d, "value"));
            memcpy(&in->expected_float_bits, &dv, sizeof(dv));
        } else if (in->kind == IN_SCALAR_BOOL) {
            in->expected_bool = PyObject_IsTrue(PyDict_GetItemString(d, "value"));
            if (in->expected_bool < 0) goto fail;
        } else if (in->kind == IN_SCALAR_COMPLEX) {
            Py_complex z = PyComplex_AsCComplex(PyDict_GetItemString(d, "value"));
            if (PyErr_Occurred()) goto fail;
            memcpy(&in->expected_float_bits, &z.real, sizeof(z.real));
            memcpy(&in->expected_imag_bits, &z.imag, sizeof(z.imag));
        } else if (in->kind == IN_NP_SCALAR) {
            PyObject *st = PyDict_GetItemString(d, "scalar_type");
            PyObject *sb = PyDict_GetItemString(d, "scalar_bytes");
            if (st == NULL || !PyType_Check(st) || sb == NULL || !PyBytes_Check(sb)) goto fail;
            Py_ssize_t sz = PyBytes_GET_SIZE(sb);
            if (sz <= 0 || sz > 16) goto fail;
            in->expected_scalar_type = Py_NewRef(st);
            in->expected_scalar_size = (int)sz;
            memcpy(in->expected_scalar_bytes, PyBytes_AS_STRING(sb), (size_t)sz);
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
        op->fused_prog_idx = -1;
        op->count_dyn_idx = -1;
        op->rotate_idx = -1;
        op->temporal_idx = -1;
        op->in_typenums[0] = -1;
        op->in_typenums[1] = -1;
        op->in_typenums[2] = -1;
        op->out_typenum = -1;
        op->dyn_idx = -1;
        for (int j = 0; j < MAX_FUSED_VECS; j++) {
            op->in_bufs[j] = -1;
        }
        PyObject *tmp;
        if ((tmp = PyDict_GetItemString(o, "subop")) != NULL) op->subop = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "out")) != NULL) op->out_buf = (int)PyLong_AsLong(tmp);
        op->in_scalar0 = -1;
        op->in_scalar1 = -1;
        op->in_scalar2 = -1;
        if ((tmp = PyDict_GetItemString(o, "in_scalar0")) != NULL && tmp != Py_None) op->in_scalar0 = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "in_scalar1")) != NULL && tmp != Py_None) op->in_scalar1 = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "in_scalar2")) != NULL && tmp != Py_None) op->in_scalar2 = (int)PyLong_AsLong(tmp);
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
        if ((tmp = PyDict_GetItemString(o, "c2_typenum")) != NULL && tmp != Py_None) {
            int tn = (int)PyLong_AsLong(tmp);
            if (parse_scalar_value(PyDict_GetItemString(o, "c2v"), tn, &op->c2v) < 0) goto fail;
        }
        if ((tmp = PyDict_GetItemString(o, "in_typenums")) != NULL) {
            Py_ssize_t nb = PySequence_Fast_GET_SIZE(tmp);
            if (nb > 3) goto fail;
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
        if ((tmp = PyDict_GetItemString(o, "count_dyn_idx")) != NULL && tmp != Py_None) {
            op->count_dyn_idx = (int)PyLong_AsLong(tmp);
            if (op->count_dyn_idx < -1 || op->count_dyn_idx >= t->n_dyn_ints) goto fail;
        }
        if ((tmp = PyDict_GetItemString(o, "n_vecs")) != NULL) op->n_vecs = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "n_scalars")) != NULL) op->n_scalars = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "bm_op2")) != NULL) op->bm_op2 = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "bm_combine")) != NULL) op->bm_combine = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(o, "in_bufs")) != NULL) {
            Py_ssize_t nb = PySequence_Fast_GET_SIZE(tmp);
            if (op->opcode != OP_FUSED_PROGRAM && nb > MAX_FUSED_VECS) goto fail;
            Py_ssize_t copy_nb = nb > MAX_FUSED_VECS ? MAX_FUSED_VECS : nb;
            for (Py_ssize_t j = 0; j < copy_nb; j++) {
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
            PyObject *uobj = PyDict_GetItemString(o, "ufunc");
            if (uobj != NULL && uobj != Py_None) {
                if (!PyObject_TypeCheck(uobj, &PyUFunc_Type)) goto fail;
                PyUFuncObject *u = (PyUFuncObject *)uobj;
                int idx = replay_find_ufunc_typed_loop(u, op->in_typenums, op->out_typenum, 2);
                if (idx < 0) goto fail;
                op->ufunc = (PyUFuncObject *)Py_NewRef(uobj);
                op->ufunc_type_idx = idx;
            } else {
                if (replay_np_matmul_ufunc == NULL || replay_np_matmul_dd_idx < 0) goto fail;
                op->ufunc = (PyUFuncObject *)Py_NewRef((PyObject *)replay_np_matmul_ufunc);
                op->ufunc_type_idx = replay_np_matmul_dd_idx;
            }
            if (op->in_bufs[0] >= 0 && op->in_bufs[0] < t->n_bufs &&
                op->in_bufs[1] >= 0 && op->in_bufs[1] < t->n_bufs &&
                op->out_buf >= 0 && op->out_buf < t->n_bufs) {
                const BufSpec *a = &t->bufs[op->in_bufs[0]];
                const BufSpec *b = &t->bufs[op->in_bufs[1]];
                const BufSpec *c = &t->bufs[op->out_buf];
                if ((PyObject *)op->ufunc == (PyObject *)replay_np_matmul_ufunc &&
                    op->ufunc_type_idx == replay_np_matmul_dd_idx &&
                    a->typenum == NPY_DOUBLE && b->typenum == NPY_DOUBLE && c->typenum == NPY_DOUBLE &&
                    a->ndim == 2 && b->ndim == 2 && c->ndim == 2 &&
                    a->dims[0] == c->dims[0] && a->dims[1] == b->dims[0] && b->dims[1] == c->dims[1]) {
                    op->n = a->dims[0];
                    op->k = a->dims[1];
                    op->m = b->dims[1];
                    op->strides[0] = a->strides[0];
                    op->strides[1] = a->strides[1];
                    op->strides[2] = b->strides[0];
                    op->strides[3] = b->strides[1];
                    op->strides[4] = c->strides[0];
                    op->strides[5] = c->strides[1];
                    if (op->k == 1 &&
                        op->strides[0] == (npy_intp)sizeof(double) &&
                        op->strides[3] == (npy_intp)sizeof(double) &&
                        op->strides[4] == op->m * (npy_intp)sizeof(double) &&
                        op->strides[5] == (npy_intp)sizeof(double)) {
                        op->fast_kind = FAST_MATMUL_K1_F64;
                    } else {
                        op->fast_kind = FAST_MATMUL_2D_F64;
                    }
                }
            }
        } else if (op->opcode == OP_UFUNC_UNARY || op->opcode == OP_UFUNC_BINARY ||
                   op->opcode == OP_UFUNC_SCALAR || op->opcode == OP_UFUNC_TERNARY ||
                   (op->opcode == OP_MASK_ASSIGN && op->subop == MASK_UFUNC)) {
            if (op->opcode == OP_UFUNC_TERNARY && op->subop == 1) {
                /* In-place finite-bound contiguous float64 clip fast path. */
                if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
                const BufSpec *db = &t->bufs[op->out_buf];
                if (db->typenum != NPY_DOUBLE || !buf_is_c_contiguous(db) ||
                    !isfinite(op->c0) || !isfinite(op->c1) || op->c0 > op->c1) {
                    goto fail;
                }
                op->n = db->nelems;
                op->fast_kind = FAST_CLIP_INPLACE_F64;
            } else {
                PyObject *uobj = PyDict_GetItemString(o, "ufunc");
                if (uobj == NULL || !PyObject_TypeCheck(uobj, &PyUFunc_Type)) goto fail;
                PyUFuncObject *u = (PyUFuncObject *)uobj;
                int nin = 2;
                if (op->opcode == OP_UFUNC_UNARY) nin = 1;
                else if (op->opcode == OP_UFUNC_TERNARY) nin = 3;
                else if (op->opcode == OP_UFUNC_SCALAR) nin = op->subop;
                if (op->in_typenums[0] < 0 && op->out_typenum < 0 &&
                    (op->opcode == OP_UFUNC_UNARY || op->opcode == OP_UFUNC_BINARY)) {
                    int idx = replay_find_ufunc_dd_loop(u, nin);
                    if (idx < 0) goto fail;
                    op->in_typenums[0] = NPY_DOUBLE;
                    if (nin == 2) op->in_typenums[1] = NPY_DOUBLE;
                    op->out_typenum = NPY_DOUBLE;
                    op->ufunc = (PyUFuncObject *)Py_NewRef(uobj);
                    op->ufunc_type_idx = idx;
                } else {
                    int idx = replay_find_ufunc_typed_loop(u, op->in_typenums, op->out_typenum, nin);
                    if (idx < 0) goto fail;
                    op->ufunc = (PyUFuncObject *)Py_NewRef(uobj);
                    op->ufunc_type_idx = idx;
                }
                if (op->opcode == OP_UFUNC_UNARY &&
                    op->in_bufs[0] >= 0 && op->in_bufs[0] < t->n_bufs &&
                    op->out_buf >= 0 && op->out_buf < t->n_bufs) {
                    const BufSpec *ib = &t->bufs[op->in_bufs[0]];
                    const BufSpec *ob = &t->bufs[op->out_buf];
                    if (ib->len_dyn_idx >= 0 || ob->len_dyn_idx >= 0) {
                        if (ib->ndim == 1 && ob->ndim == 1 && ib->nelems == ob->nelems &&
                            buf_is_c_contiguous(ib) && buf_is_c_contiguous(ob) &&
                            ib->typenum == op->in_typenums[0] && ob->typenum == op->out_typenum) {
                            op->fast_kind = FAST_UNARY_DYN_CONTIG;
                        } else {
                            goto fail;
                        }
                    } else if (op->in_typenums[0] == NPY_DOUBLE && op->out_typenum == NPY_DOUBLE &&
                               ib->typenum == NPY_DOUBLE && ob->typenum == NPY_DOUBLE &&
                               ib->nelems == ob->nelems &&
                               buf_is_c_contiguous(ib) && buf_is_c_contiguous(ob)) {
                        op->n = ob->nelems;
                        op->fast_kind = FAST_UNARY_F64_CONTIG;
                    }
                } else if (op->opcode == OP_UFUNC_BINARY &&
                           op->out_buf >= 0 && op->out_buf < t->n_bufs) {
                    const BufSpec *ob = &t->bufs[op->out_buf];
                    const BufSpec *b0 = (op->in_bufs[0] >= 0 && op->in_bufs[0] < t->n_bufs)
                        ? &t->bufs[op->in_bufs[0]] : NULL;
                    const BufSpec *b1 = (op->in_bufs[1] >= 0 && op->in_bufs[1] < t->n_bufs)
                        ? &t->bufs[op->in_bufs[1]] : NULL;
                    int any_dyn = (ob->len_dyn_idx >= 0) ||
                                  (b0 != NULL && b0->len_dyn_idx >= 0) ||
                                  (b1 != NULL && b1->len_dyn_idx >= 0);
                    if (any_dyn) {
                        if (!buf_is_c_contiguous(ob) || ob->ndim != 1 || ob->typenum != op->out_typenum) {
                            goto fail;
                        }
                        if (b0 != NULL && b1 != NULL &&
                            b0->ndim == 1 && b1->ndim == 1 &&
                            b0->typenum == op->in_typenums[0] && b1->typenum == op->in_typenums[1] &&
                            buf_is_c_contiguous(b0) && buf_is_c_contiguous(b1)) {
                            op->fast_kind = FAST_BIN_DYN_CONTIG;
                        } else if (b0 == NULL && b1 != NULL && b1->ndim == 1 &&
                                   b1->typenum == op->in_typenums[1] && buf_is_c_contiguous(b1)) {
                            op->subop = BCAST_SCALAR_L;
                            op->fast_kind = FAST_BIN_DYN_SCALAR_L;
                        } else if (b0 != NULL && b1 == NULL && b0->ndim == 1 &&
                                   b0->typenum == op->in_typenums[0] && buf_is_c_contiguous(b0)) {
                            op->subop = BCAST_SCALAR_R;
                            op->fast_kind = FAST_BIN_DYN_SCALAR_R;
                        } else {
                            goto fail;
                        }
                    } else if (op->in_typenums[0] == NPY_DOUBLE &&
                               op->in_typenums[1] == NPY_DOUBLE &&
                               op->out_typenum == NPY_DOUBLE &&
                               buf_is_c_contiguous(ob)) {
                        if (b0 != NULL && b1 != NULL &&
                            b0->typenum == NPY_DOUBLE && b1->typenum == NPY_DOUBLE &&
                            buf_is_c_contiguous(b0) && buf_is_c_contiguous(b1)) {
                            if (op->subop == BCAST_CONTIG &&
                                ob->nelems > 0 &&
                                b0->nelems == ob->nelems && b1->nelems == ob->nelems) {
                                op->n = ob->nelems;
                                op->fast_kind = FAST_BIN_F64_CONTIG;
                            } else if (ob->ndim == 2 && b0->ndim == 2 && b1->ndim == 1 &&
                                       b0->dims[0] == ob->dims[0] && b0->dims[1] == ob->dims[1] &&
                                       b1->dims[0] == ob->dims[1]) {
                                op->n = ob->dims[0];
                                op->k = ob->dims[1];
                                op->fast_kind = FAST_BIN_F64_ROW_R;
                            } else if (ob->ndim == 2 && b0->ndim == 1 && b1->ndim == 2 &&
                                       b1->dims[0] == ob->dims[0] && b1->dims[1] == ob->dims[1] &&
                                       b0->dims[0] == ob->dims[1]) {
                                op->n = ob->dims[0];
                                op->k = ob->dims[1];
                                op->fast_kind = FAST_BIN_F64_ROW_L;
                            } else if (ob->ndim == 2 && b0->ndim == 2 && b1->ndim == 2 &&
                                       b0->dims[0] == ob->dims[0] && b0->dims[1] == ob->dims[1] &&
                                       b1->dims[0] == ob->dims[0] && b1->dims[1] == 1) {
                                op->n = ob->dims[0];
                                op->k = ob->dims[1];
                                op->fast_kind = FAST_BIN_F64_COL_R;
                            } else if (ob->ndim == 2 && b0->ndim == 2 && b1->ndim == 2 &&
                                       b1->dims[0] == ob->dims[0] && b1->dims[1] == ob->dims[1] &&
                                       b0->dims[0] == ob->dims[0] && b0->dims[1] == 1) {
                                op->n = ob->dims[0];
                                op->k = ob->dims[1];
                                op->fast_kind = FAST_BIN_F64_COL_L;
                            }
                        } else if (b0 == NULL && b1 != NULL && b1->typenum == NPY_DOUBLE &&
                                   b1->nelems == ob->nelems && buf_is_c_contiguous(b1)) {
                            op->n = ob->nelems;
                            op->subop = BCAST_SCALAR_L;
                            op->fast_kind = FAST_BIN_F64_SCALAR_L;
                        } else if (b0 != NULL && b1 == NULL && b0->typenum == NPY_DOUBLE &&
                                   b0->nelems == ob->nelems && buf_is_c_contiguous(b0)) {
                            op->n = ob->nelems;
                            op->subop = BCAST_SCALAR_R;
                            op->fast_kind = FAST_BIN_F64_SCALAR_R;
                        }
                    }
                }
            }
        } else if (op->opcode == OP_REDUCE) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < -1 || op->in_bufs[1] >= t->n_bufs) goto fail;
            const BufSpec *in0 = &t->bufs[op->in_bufs[0]];
            int flags = (int)op->k;
            int no_extra = (op->in_bufs[1] < 0) &&
                           !(flags & (RED_FLAG_HAS_INITIAL | RED_FLAG_WHERE_FALSE));
            if (flags & RED_FLAG_SCALAR_OUT) {
                if (op->out_buf < 0 || op->out_buf >= t->n_scalars) goto fail;
                if (in0->len_dyn_idx >= 0) {
                    if (!no_extra || !buf_is_c_contiguous(in0)) goto fail;
                    op->fast_kind = FAST_RED_DYN_ALL;
                } else if (!no_extra || op->in_typenums[0] != NPY_DOUBLE ||
                    op->out_typenum != NPY_DOUBLE || !buf_is_c_contiguous(in0)) {
                    goto fail;
                } else if (op->subop == RED_SUM) {
                    op->n = in0->nelems;
                    op->fast_kind = FAST_RED_SUM_ALL_F64;
                } else if (op->subop == RED_MEAN && in0->nelems > 0) {
                    op->n = in0->nelems;
                    op->fast_kind = FAST_RED_MEAN_ALL_F64;
                } else {
                    goto fail;
                }
            } else {
                if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
                const BufSpec *outb = &t->bufs[op->out_buf];
                PyObject *uobj = PyDict_GetItemString(o, "ufunc");
                if (uobj != NULL && uobj != Py_None) {
                    if (!PyObject_TypeCheck(uobj, &PyUFunc_Type)) goto fail;
                    PyUFuncObject *u = (PyUFuncObject *)uobj;
                    int r_in[2] = {op->out_typenum, op->out_typenum};
                    int idx = replay_find_ufunc_typed_loop(u, r_in, op->out_typenum, 2);
                    if (idx < 0) goto fail;
                    op->ufunc = (PyUFuncObject *)Py_NewRef(uobj);
                    op->ufunc_type_idx = idx;
                }
                int all_mask = (in0->ndim >= 0 && in0->ndim < 31) ? ((1 << in0->ndim) - 1) : 0;
                int last_mask = (in0->ndim > 0 && in0->ndim < 31) ? (1 << (in0->ndim - 1)) : 0;
                if (no_extra && !(flags & RED_FLAG_KEEPDIMS) &&
                    op->subop == RED_SUM && op->in_typenums[0] == NPY_DOUBLE &&
                    op->out_typenum == NPY_DOUBLE && in0->ndim == 2 &&
                    buf_is_c_contiguous(in0) && buf_is_c_contiguous(outb) &&
                    (op->n == 1 || op->n == 2)) {
                    op->fast_kind = (op->n == 1) ? FAST_RED_SUM_AXIS0_F64 : FAST_RED_SUM_AXIS1_F64;
                    op->n = in0->dims[0];
                    op->k = in0->dims[1];
                } else if (no_extra && !(flags & RED_FLAG_KEEPDIMS) &&
                           op->subop == RED_MAX && op->in_typenums[0] == NPY_DOUBLE &&
                           op->out_typenum == NPY_DOUBLE && in0->ndim == 2 &&
                           in0->dims[1] > 0 && buf_is_c_contiguous(in0) &&
                           buf_is_c_contiguous(outb) && op->n == 2) {
                    op->fast_kind = FAST_RED_MAX_AXIS1_F64;
                    op->n = in0->dims[0];
                    op->k = in0->dims[1];
                } else if (no_extra &&
                           (op->in_typenums[0] == NPY_FLOAT || op->in_typenums[0] == NPY_DOUBLE) &&
                           op->out_typenum == op->in_typenums[0] &&
                           buf_is_c_contiguous(outb) && in0->nelems > 0 &&
                           ((op->n == all_mask && buf_is_c_contiguous(in0)) ||
                            (in0->ndim > 0 && op->n == last_mask &&
                             in0->strides[in0->ndim - 1] == (npy_intp)dtype_itemsize(op->in_typenums[0]) &&
                             in0->dims[in0->ndim - 1] > 0))) {
                    op->fast_kind = FAST_RED_LAST;
                    op->m = (op->n == all_mask) ? in0->nelems : in0->dims[in0->ndim - 1];
                } else if (op->ufunc == NULL) {
                    goto fail;
                }
            }
        } else if (op->opcode == OP_ARGMIN) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if ((int)op->k & ARGMIN_FLAG_DYN_OUT) {
                if (op->dyn_idx < 0 || op->dyn_idx >= t->n_dyn_ints) goto fail;
            } else {
                if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            }
        } else if (op->opcode == OP_COPY) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (sb->typenum == db->typenum && sb->nelems == db->nelems && buf_is_c_contiguous(db)) {
                if (buf_is_c_contiguous(sb)) {
                    op->fast_kind = FAST_COPY_MEMCPY;
                    op->n = (npy_intp)((size_t)sb->nelems * (size_t)dtype_itemsize(sb->typenum));
                } else {
                    op->fast_kind = FAST_COPY_STRIDED;
                }
            }
        } else if (op->opcode == OP_FILL) {
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *db = &t->bufs[op->out_buf];
            if (op->in_scalar0 < 0 && buf_is_c_contiguous(db)) {
                unsigned char zbuf[16];
                memset(zbuf, 0, sizeof(zbuf));
                if (scalar_to_bytes(&op->c0v, db->typenum, zbuf)) {
                    int all_zero = 1;
                    int esz = dtype_itemsize(db->typenum);
                    for (int zi = 0; zi < esz; zi++) {
                        if (zbuf[zi] != 0) {
                            all_zero = 0;
                            break;
                        }
                    }
                    if (all_zero) {
                        op->fast_kind = FAST_FILL_ZERO_CONTIG;
                        op->n = (npy_intp)((size_t)db->nelems * (size_t)esz);
                    }
                }
            }
        } else if (op->opcode == OP_GET_ELEM) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->idx_ndim == 0) {
                op->fast_kind = FAST_GET_ELEM_1D_AFFINE;
            }
        } else if (op->opcode == OP_SET_ELEM) {
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            if (op->subop == SET_ADD) {
                op->fast_kind = FAST_SET_ELEM_ADD_1D_AFFINE;
            } else if (op->idx_ndim == 0) {
                op->fast_kind = (op->dyn_idx >= 0) ? FAST_SET_ELEM_1D_AFFINE : FAST_SET_ELEM_STATIC;
            }
        } else if (op->opcode == OP_GATHER_2D) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < 0 && op->in_bufs[2] >= 0 && op->in_bufs[2] < t->n_bufs) {
                const BufSpec *src = &t->bufs[op->in_bufs[0]];
                const BufSpec *idx = &t->bufs[op->in_bufs[2]];
                const BufSpec *dst = &t->bufs[op->out_buf];
                if (src->typenum == NPY_DOUBLE && dst->typenum == NPY_DOUBLE &&
                    idx->typenum == NPY_INT64 &&
                    src->ndim == 2 && idx->ndim == 1 && dst->ndim == 1 &&
                    src->dims[0] == idx->dims[0] && src->dims[0] == dst->dims[0] &&
                    buf_is_c_contiguous(src) && buf_is_c_contiguous(idx) && buf_is_c_contiguous(dst)) {
                    op->fast_kind = FAST_GATHER_2D_ARANGE_F64;
                    op->n = src->dims[0];
                    op->k = src->dims[1];
                }
            }
        } else if (op->opcode == OP_CHECK_COUNT) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
        } else if (op->opcode == OP_FUSED_ELEM || op->opcode == OP_FUSED_REDUCE) {
            PyObject *cap = PyDict_GetItemString(o, "fused_cap");
            if (cap == NULL || !PyCapsule_IsValid(cap, "hotkernels_fused_fn")) goto fail;
            op->fused_fn = PyCapsule_GetPointer(cap, "hotkernels_fused_fn");
            if (op->fused_fn == NULL) goto fail;
        } else if (op->opcode == OP_FUSED_PROGRAM) {
            PyObject *pd = PyDict_GetItemString(o, "fused_prog");
            if (pd == NULL || !PyDict_Check(pd)) goto fail;
            PyObject *prog_cap = PyDict_GetItemString(pd, "prog_cap");
            PyObject *exec_cap = PyDict_GetItemString(pd, "exec_cap");
            if (prog_cap == NULL || !PyCapsule_IsValid(prog_cap, "hotkernels_fused_program")) goto fail;
            if (exec_cap == NULL || !PyCapsule_IsValid(exec_cap, "hotkernels_fused_exec_compiled")) goto fail;
            void *cp_ptr = PyCapsule_GetPointer(prog_cap, "hotkernels_fused_program");
            fused_exec_compiled_fn exec_fn = (fused_exec_compiled_fn)(uintptr_t)PyCapsule_GetPointer(
                exec_cap, "hotkernels_fused_exec_compiled");
            if (cp_ptr == NULL || exec_fn == NULL) goto fail;
            PyObject *arr_seq = PySequence_Fast(PyDict_GetItemString(pd, "array_bufs"), "array_bufs");
            if (arr_seq == NULL) goto fail;
            PyObject *sk_seq = PySequence_Fast(PyDict_GetItemString(pd, "scalar_kinds"), "scalar_kinds");
            if (sk_seq == NULL) { Py_DECREF(arr_seq); goto fail; }
            PyObject *ss_seq = PySequence_Fast(PyDict_GetItemString(pd, "scalar_slots"), "scalar_slots");
            if (ss_seq == NULL) { Py_DECREF(sk_seq); Py_DECREF(arr_seq); goto fail; }
            PyObject *sc_seq = PySequence_Fast(PyDict_GetItemString(pd, "scalar_consts"), "scalar_consts");
            if (sc_seq == NULL) { Py_DECREF(ss_seq); Py_DECREF(sk_seq); Py_DECREF(arr_seq); goto fail; }
            Py_ssize_t na = PySequence_Fast_GET_SIZE(arr_seq);
            Py_ssize_t ns = PySequence_Fast_GET_SIZE(sk_seq);
            if (na < 0 || ns < 0 || na > 128 || ns > 128 ||
                PySequence_Fast_GET_SIZE(ss_seq) != ns ||
                PySequence_Fast_GET_SIZE(sc_seq) != ns ||
                op->out_buf < 0 || op->out_buf >= t->n_bufs) {
                Py_DECREF(sc_seq); Py_DECREF(ss_seq); Py_DECREF(sk_seq); Py_DECREF(arr_seq);
                goto fail;
            }
            FusedProgSpec *grown = (FusedProgSpec *)realloc(
                t->fused_progs, (size_t)(t->n_fused_progs + 1) * sizeof(FusedProgSpec));
            if (grown == NULL) {
                Py_DECREF(sc_seq); Py_DECREF(ss_seq); Py_DECREF(sk_seq); Py_DECREF(arr_seq);
                goto oom;
            }
            t->fused_progs = grown;
            FusedProgSpec *fp = &t->fused_progs[t->n_fused_progs];
            memset(fp, 0, sizeof(*fp));
            fp->prog_cap = Py_NewRef(prog_cap);
            fp->cp_ptr = cp_ptr;
            fp->exec_fn = exec_fn;
            fp->n_arrays = (int)na;
            fp->n_scalars = (int)ns;
            fp->out_buf = op->out_buf;
            PyObject *blk = PyDict_GetItemString(pd, "block");
            fp->block = blk != NULL ? PyLong_AsSsize_t(blk) : 4096;
            fp->array_bufs = (int *)calloc((size_t)(na ? na : 1), sizeof(int));
            fp->scalar_kinds = (int *)calloc((size_t)(ns ? ns : 1), sizeof(int));
            fp->scalar_slots = (int *)calloc((size_t)(ns ? ns : 1), sizeof(int));
            fp->scalar_consts = (double *)calloc((size_t)(ns ? ns : 1), sizeof(double));
            if (!fp->array_bufs || !fp->scalar_kinds || !fp->scalar_slots || !fp->scalar_consts) {
                op->fused_prog_idx = t->n_fused_progs;
                t->n_fused_progs++;
                Py_DECREF(sc_seq); Py_DECREF(ss_seq); Py_DECREF(sk_seq); Py_DECREF(arr_seq);
                goto oom;
            }
            for (Py_ssize_t j = 0; j < na; j++) {
                int bid = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(arr_seq, j));
                if (bid < 0 || bid >= t->n_bufs) {
                    op->fused_prog_idx = t->n_fused_progs;
                    t->n_fused_progs++;
                    Py_DECREF(sc_seq); Py_DECREF(ss_seq); Py_DECREF(sk_seq); Py_DECREF(arr_seq);
                    goto fail;
                }
                fp->array_bufs[j] = bid;
            }
            for (Py_ssize_t j = 0; j < ns; j++) {
                fp->scalar_kinds[j] = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(sk_seq, j));
                fp->scalar_slots[j] = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(ss_seq, j));
                fp->scalar_consts[j] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(sc_seq, j));
            }
            Py_DECREF(sc_seq); Py_DECREF(ss_seq); Py_DECREF(sk_seq); Py_DECREF(arr_seq);
            op->fused_prog_idx = t->n_fused_progs;
            t->n_fused_progs++;
            if (PyErr_Occurred()) goto fail;
        } else if (op->opcode == OP_ROTATE) {
            PyObject *from_obj = PyDict_GetItemString(o, "from_bufs");
            PyObject *to_obj = PyDict_GetItemString(o, "to_bufs");
            if (from_obj == NULL || to_obj == NULL) goto fail;
            PyObject *from_seq = PySequence_Fast(from_obj, "from_bufs must be a sequence");
            if (from_seq == NULL) goto fail;
            PyObject *to_seq = PySequence_Fast(to_obj, "to_bufs must be a sequence");
            if (to_seq == NULL) { Py_DECREF(from_seq); goto fail; }
            Py_ssize_t k = PySequence_Fast_GET_SIZE(from_seq);
            if (k < 1 || k > MAX_ROTATE_BUFS || PySequence_Fast_GET_SIZE(to_seq) != k) {
                Py_DECREF(to_seq); Py_DECREF(from_seq);
                goto fail;
            }
            RotateSpec *grown = (RotateSpec *)realloc(
                t->rotates, (size_t)(t->n_rotates + 1) * sizeof(RotateSpec));
            if (grown == NULL) {
                Py_DECREF(to_seq); Py_DECREF(from_seq);
                goto oom;
            }
            t->rotates = grown;
            RotateSpec *rs = &t->rotates[t->n_rotates];
            memset(rs, 0, sizeof(*rs));
            rs->count = (int)k;
            int ref_bid = -1;
            for (Py_ssize_t j = 0; j < k; j++) {
                int fb = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(from_seq, j));
                int tb = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(to_seq, j));
                if (PyErr_Occurred() || fb < 0 || fb >= t->n_bufs || tb < 0 || tb >= t->n_bufs) {
                    Py_DECREF(to_seq); Py_DECREF(from_seq);
                    goto fail;
                }
                const BufSpec *fbs = &t->bufs[fb];
                const BufSpec *tbs = &t->bufs[tb];
                if (fbs->kind == BUF_INPUT || fbs->kind == BUF_VIEW || fbs->kind == BUF_UNUSED ||
                    tbs->kind == BUF_INPUT || tbs->kind == BUF_VIEW || tbs->kind == BUF_UNUSED) {
                    Py_DECREF(to_seq); Py_DECREF(from_seq);
                    goto fail;
                }
                for (Py_ssize_t p = 0; p < j; p++) {
                    if (rs->to_bufs[p] == tb || rs->from_bufs[p] == fb) {
                        Py_DECREF(to_seq); Py_DECREF(from_seq);
                        goto fail;
                    }
                }
                if (ref_bid < 0) {
                    ref_bid = fb;
                } else {
                    const BufSpec *rb = &t->bufs[ref_bid];
                    if (fbs->typenum != rb->typenum || fbs->ndim != rb->ndim ||
                        tbs->typenum != rb->typenum || tbs->ndim != rb->ndim ||
                        memcmp(fbs->dims, rb->dims, (size_t)rb->ndim * sizeof(npy_intp)) != 0 ||
                        memcmp(tbs->dims, rb->dims, (size_t)rb->ndim * sizeof(npy_intp)) != 0 ||
                        memcmp(fbs->strides, rb->strides, (size_t)rb->ndim * sizeof(npy_intp)) != 0 ||
                        memcmp(tbs->strides, rb->strides, (size_t)rb->ndim * sizeof(npy_intp)) != 0) {
                        Py_DECREF(to_seq); Py_DECREF(from_seq);
                        goto fail;
                    }
                }
                rs->from_bufs[j] = fb;
                rs->to_bufs[j] = tb;
            }
            for (Py_ssize_t j = 0; j < k; j++) {
                int found = 0;
                for (Py_ssize_t p = 0; p < k; p++) {
                    if (rs->to_bufs[p] == rs->from_bufs[j]) {
                        found = 1;
                        break;
                    }
                }
                if (!found) {
                    Py_DECREF(to_seq); Py_DECREF(from_seq);
                    goto fail;
                }
            }
            Py_DECREF(to_seq);
            Py_DECREF(from_seq);
            op->rotate_idx = t->n_rotates;
            t->n_rotates++;
        } else if (op->opcode == OP_DYN_TO_SCALAR) {
            if (op->out_buf < 0 || op->out_buf >= t->n_scalars || op->out_typenum < 0) goto fail;
            if (op->idx_ndim != 1) goto fail;
            for (int k = 0; k < op->idx_nterms[0]; k++) {
                if (op->idx_slots[0][k] < 0 || op->idx_slots[0][k] >= t->n_dyn_ints) goto fail;
            }
        } else if (op->opcode == OP_COPY_DYN) {
            if (op->out_buf < 0 || op->out_buf >= t->n_dyn_ints) goto fail;
            if (op->dyn_idx < 0 || op->dyn_idx >= t->n_dyn_ints) goto fail;
        } else if (op->opcode == OP_LOOP_BREAK_IF_ZERO) {
            if (op->dyn_idx < 0 || op->dyn_idx >= t->n_dyn_ints) goto fail;
            if (op->k < 0 || op->k >= t->n_ops) goto fail;
        } else if (op->opcode == OP_MGRID_2D) {
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *db = &t->bufs[op->out_buf];
            if (db->typenum != NPY_INT64 || db->ndim != 2 || !buf_is_c_contiguous(db)) goto fail;
            if (op->subop != 0 && op->subop != 1) goto fail;
        } else if (op->opcode == OP_SCATTER_2D) {
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < 0 || op->in_bufs[1] >= t->n_bufs) goto fail;
            if (op->in_bufs[2] < -1 || op->in_bufs[2] >= t->n_bufs) goto fail;
            if (t->bufs[op->out_buf].ndim != 2) goto fail;
            if (t->bufs[op->in_bufs[0]].ndim != 1 || t->bufs[op->in_bufs[1]].ndim != 1) goto fail;
            if (op->in_bufs[2] >= 0 && t->bufs[op->in_bufs[2]].ndim != 1) goto fail;
            if (op->in_bufs[2] < 0 && op->in_scalar0 >= t->n_scalars) goto fail;
        } else if (op->opcode == OP_BM_PACK) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (sb->typenum != NPY_BOOL || !buf_is_c_contiguous(sb) || db->kind != BUF_BITMASK) goto fail;
            if (sb->nelems != db->nelems) goto fail;
        } else if (op->opcode == OP_BM_UNPACK) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (sb->kind != BUF_BITMASK || db->typenum != NPY_BOOL || !buf_is_c_contiguous(db)) goto fail;
            if (sb->nelems != db->nelems) goto fail;
        } else if (op->opcode == OP_BM_CMP_SCALAR) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (!buf_is_c_contiguous(sb) || db->kind != BUF_BITMASK || sb->nelems != db->nelems) goto fail;
            if (sb->typenum != NPY_DOUBLE && sb->typenum != NPY_FLOAT &&
                sb->typenum != NPY_INT64 && sb->typenum != NPY_INT32) goto fail;
            if (op->in_scalar0 >= t->n_scalars) goto fail;
            if (op->subop < BM_CMP_GT || op->subop > BM_CMP_NE) goto fail;
        } else if (op->opcode == OP_BM_CMP_ARRAY) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < 0 || op->in_bufs[1] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *a = &t->bufs[op->in_bufs[0]];
            const BufSpec *b = &t->bufs[op->in_bufs[1]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (!buf_is_c_contiguous(a) || !buf_is_c_contiguous(b) || db->kind != BUF_BITMASK) goto fail;
            if (a->typenum != b->typenum || a->nelems != b->nelems || a->nelems != db->nelems) goto fail;
            if (a->typenum != NPY_DOUBLE && a->typenum != NPY_FLOAT &&
                a->typenum != NPY_INT64 && a->typenum != NPY_INT32) goto fail;
            if (op->subop < BM_CMP_GT || op->subop > BM_CMP_NE) goto fail;
        } else if (op->opcode == OP_BM_CMP_RANGE) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (!buf_is_c_contiguous(sb) || db->kind != BUF_BITMASK || sb->nelems != db->nelems) goto fail;
            if (sb->typenum != NPY_DOUBLE && sb->typenum != NPY_FLOAT &&
                sb->typenum != NPY_INT64 && sb->typenum != NPY_INT32) goto fail;
            if (op->in_scalar0 >= t->n_scalars || op->in_scalar1 >= t->n_scalars) goto fail;
            if (op->subop < BM_CMP_GT || op->subop > BM_CMP_NE) goto fail;
            if (op->bm_op2 < BM_CMP_GT || op->bm_op2 > BM_CMP_NE) goto fail;
            if (op->bm_combine < BM_OP_AND || op->bm_combine > BM_OP_XOR) goto fail;
        } else if (op->opcode == OP_BM_UNARY_PRED) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *sb = &t->bufs[op->in_bufs[0]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (!buf_is_c_contiguous(sb) || db->kind != BUF_BITMASK || sb->nelems != db->nelems) goto fail;
            if (sb->typenum != NPY_DOUBLE && sb->typenum != NPY_FLOAT) goto fail;
            if (op->subop < BM_PRED_ISFINITE || op->subop > BM_PRED_ISINF) goto fail;
        } else if (op->opcode == OP_BM_BINOP) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < 0 || op->in_bufs[1] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *a = &t->bufs[op->in_bufs[0]];
            const BufSpec *b = &t->bufs[op->in_bufs[1]];
            const BufSpec *db = &t->bufs[op->out_buf];
            if (a->kind != BUF_BITMASK || b->kind != BUF_BITMASK || db->kind != BUF_BITMASK) goto fail;
            if (a->nelems != b->nelems || a->nelems != db->nelems) goto fail;
            if (op->subop < BM_OP_AND || op->subop > BM_OP_XOR) goto fail;
        } else if (op->opcode == OP_BM_NOT) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            if (t->bufs[op->in_bufs[0]].kind != BUF_BITMASK || t->bufs[op->out_buf].kind != BUF_BITMASK) goto fail;
            if (t->bufs[op->in_bufs[0]].nelems != t->bufs[op->out_buf].nelems) goto fail;
        } else if (op->opcode == OP_BM_REDUCE) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (t->bufs[op->in_bufs[0]].kind != BUF_BITMASK) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_scalars) goto fail;
            if (op->subop < BM_RED_COUNT || op->subop > BM_RED_ALL) goto fail;
        } else if (op->opcode == OP_BM_NONZERO) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            if (t->bufs[op->in_bufs[0]].kind != BUF_BITMASK) goto fail;
            const BufSpec *db = &t->bufs[op->out_buf];
            if (db->typenum != NPY_INT64 || !buf_is_c_contiguous(db) || db->nelems < t->bufs[op->in_bufs[0]].nelems) goto fail;
            if (op->dyn_idx < 0 || op->dyn_idx >= t->n_dyn_ints) goto fail;
        } else if (op->opcode == OP_BM_COMPRESS) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < 0 || op->in_bufs[1] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *src = &t->bufs[op->in_bufs[0]];
            const BufSpec *msk = &t->bufs[op->in_bufs[1]];
            const BufSpec *dst = &t->bufs[op->out_buf];
            if (!buf_is_c_contiguous(src) || !buf_is_c_contiguous(dst) || msk->kind != BUF_BITMASK) goto fail;
            if (src->typenum != dst->typenum || src->nelems != msk->nelems || dst->nelems < src->nelems) goto fail;
            if (op->dyn_idx < 0 || op->dyn_idx >= t->n_dyn_ints) goto fail;
        } else if (op->opcode == OP_BM_WHERE) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < -1 || op->in_bufs[1] >= t->n_bufs) goto fail;
            if (op->in_bufs[2] < -1 || op->in_bufs[2] >= t->n_bufs) goto fail;
            const BufSpec *msk = &t->bufs[op->in_bufs[0]];
            const BufSpec *dst = &t->bufs[op->out_buf];
            int es = dtype_itemsize(dst->typenum);
            if (msk->kind != BUF_BITMASK || !buf_is_c_contiguous(dst) || msk->nelems != dst->nelems) goto fail;
            if (es != 1 && es != 4 && es != 8 && es != 16) goto fail;
            if (op->in_bufs[1] >= 0 && !buf_is_c_contiguous(&t->bufs[op->in_bufs[1]])) goto fail;
            if (op->in_bufs[2] >= 0 && !buf_is_c_contiguous(&t->bufs[op->in_bufs[2]])) goto fail;
            if (op->in_bufs[1] < 0 && op->in_scalar0 >= t->n_scalars) goto fail;
            if (op->in_bufs[2] < 0 && op->in_scalar1 >= t->n_scalars) goto fail;
        } else if (op->opcode == OP_BM_MASKFILL) {
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            const BufSpec *msk = &t->bufs[op->in_bufs[0]];
            const BufSpec *dst = &t->bufs[op->out_buf];
            int es = dtype_itemsize(dst->typenum);
            if (msk->kind != BUF_BITMASK || !buf_is_c_contiguous(dst) || msk->nelems != dst->nelems) goto fail;
            if (es != 1 && es != 4 && es != 8 && es != 16) goto fail;
            if (op->subop == BM_VAL_SCALAR) {
                if (op->in_scalar0 >= t->n_scalars) goto fail;
            } else if (op->subop == BM_VAL_FULL || op->subop == BM_VAL_COMPRESSED) {
                if (op->in_bufs[1] < 0 || op->in_bufs[1] >= t->n_bufs) goto fail;
                if (!buf_is_c_contiguous(&t->bufs[op->in_bufs[1]])) goto fail;
            } else {
                goto fail;
            }
        } else if (op->opcode == OP_BM_SCATTER_2D) {
            if (op->out_buf < 0 || op->out_buf >= t->n_bufs) goto fail;
            if (op->in_bufs[0] < 0 || op->in_bufs[0] >= t->n_bufs) goto fail;
            if (op->in_bufs[1] < 0 || op->in_bufs[1] >= t->n_bufs) goto fail;
            if (op->in_bufs[2] < 0 || op->in_bufs[2] >= t->n_bufs) goto fail;
            if (op->in_bufs[3] < -1 || op->in_bufs[3] >= t->n_bufs) goto fail;
            if (t->bufs[op->in_bufs[0]].kind != BUF_BITMASK) goto fail;
            if (t->bufs[op->out_buf].ndim != 2) goto fail;
            if (t->bufs[op->in_bufs[1]].ndim != 1 || t->bufs[op->in_bufs[2]].ndim != 1) goto fail;
            if (op->in_bufs[3] >= 0 && t->bufs[op->in_bufs[3]].ndim != 1) goto fail;
            if (op->in_bufs[3] < 0 && op->in_scalar0 >= t->n_scalars) goto fail;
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
        } else if (op->opcode == OP_TEMPORAL_STENCIL) {
            PyObject *tsd = PyDict_GetItemString(o, "temporal_stencil");
            if (tsd == NULL || !PyDict_Check(tsd)) goto fail;
            TemporalStencilSpec *grown = (TemporalStencilSpec *)realloc(
                t->temporal_stencils,
                (size_t)(t->n_temporal_stencils + 1) * sizeof(TemporalStencilSpec));
            if (grown == NULL) goto oom;
            t->temporal_stencils = grown;
            TemporalStencilSpec *ts = &t->temporal_stencils[t->n_temporal_stencils];
            memset(ts, 0, sizeof(*ts));
            ts->count_dyn_idx = -1;
            ts->rotate_ping_buf = -1;
            op->temporal_idx = t->n_temporal_stencils;
            t->n_temporal_stencils++;

            PyObject *et_cap = PyDict_GetItemString(tsd, "exec_tile_cap");
            PyObject *gt_cap = PyDict_GetItemString(tsd, "get_threads_cap");
            if (et_cap == NULL || !PyCapsule_IsValid(et_cap, "hotkernels_fused_exec_tile")) goto fail;
            if (gt_cap == NULL || !PyCapsule_IsValid(gt_cap, "hotkernels_fused_get_threads")) goto fail;
            ts->exec_tile_fn = (fused_exec_tile_fn)(uintptr_t)PyCapsule_GetPointer(
                et_cap, "hotkernels_fused_exec_tile");
            ts->get_threads_fn = (fused_get_threads_fn)(uintptr_t)PyCapsule_GetPointer(
                gt_cap, "hotkernels_fused_get_threads");
            if (ts->exec_tile_fn == NULL || ts->get_threads_fn == NULL) goto fail;
            ts->exec_tile_cap = Py_NewRef(et_cap);
            ts->get_threads_cap = Py_NewRef(gt_cap);

            PyObject *cdi = PyDict_GetItemString(tsd, "count_dyn_idx");
            if (cdi != NULL && cdi != Py_None) {
                ts->count_dyn_idx = (int)PyLong_AsLong(cdi);
            } else {
                ts->count_dyn_idx = op->count_dyn_idx;
            }
            if (PyErr_Occurred() || ts->count_dyn_idx < -1 || ts->count_dyn_idx >= t->n_dyn_ints) goto fail;
            PyObject *n_obj = PyDict_GetItemString(tsd, "n");
            ts->n = (n_obj != NULL && n_obj != Py_None) ? PyLong_AsSsize_t(n_obj) : op->n;
            if (PyErr_Occurred() || ts->n < 0) goto fail;

            if (parse_dict_int(tsd, "height", &ts->height) < 0 ||
                parse_dict_int(tsd, "width", &ts->width) < 0 ||
                parse_dict_int(tsd, "typenum", &ts->typenum) < 0 ||
                parse_dict_int(tsd, "int_r0", &ts->int_r0) < 0 ||
                parse_dict_int(tsd, "int_r1", &ts->int_r1) < 0 ||
                parse_dict_int(tsd, "int_c0", &ts->int_c0) < 0 ||
                parse_dict_int(tsd, "int_c1", &ts->int_c1) < 0 ||
                parse_dict_int(tsd, "dy_minus", &ts->dy_minus) < 0 ||
                parse_dict_int(tsd, "dy_plus", &ts->dy_plus) < 0 ||
                parse_dict_int(tsd, "dx_minus", &ts->dx_minus) < 0 ||
                parse_dict_int(tsd, "dx_plus", &ts->dx_plus) < 0 ||
                parse_dict_int(tsd, "rotate_len", &ts->rotate_len) < 0 ||
                parse_dict_int(tsd, "rotate_ping_buf", &ts->rotate_ping_buf) < 0 ||
                parse_dict_int(tsd, "n_scratch_2d", &ts->n_scratch_2d) < 0) {
                goto fail;
            }
            if (ts->height < 4 || ts->width < 4) goto fail;
            if (ts->typenum != NPY_DOUBLE && ts->typenum != NPY_FLOAT) goto fail;
            ts->elem_bytes = (ts->typenum == NPY_FLOAT) ? 4 : 8;
            if (ts->int_r0 < 0 || ts->int_r0 >= ts->int_r1 || ts->int_r1 > ts->height) goto fail;
            if (ts->int_c0 < 0 || ts->int_c0 >= ts->int_c1 || ts->int_c1 > ts->width) goto fail;
            if (ts->dy_minus < 0 || ts->dy_minus > TS_MAX_HALO ||
                ts->dy_plus < 0 || ts->dy_plus > TS_MAX_HALO ||
                ts->dx_minus < 0 || ts->dx_minus > TS_MAX_HALO ||
                ts->dx_plus < 0 || ts->dx_plus > TS_MAX_HALO) {
                goto fail;
            }
            if (ts->dy_minus == 0 && ts->dy_plus == 0 && ts->dx_minus == 0 && ts->dx_plus == 0) goto fail;
            if (ts->rotate_len != 0 && ts->rotate_len != 2 && ts->rotate_len != 3) goto fail;
            if (ts->n_scratch_2d < 0 || ts->n_scratch_2d > TS_MAX_SCRATCH_2D) goto fail;

            if (ts->rotate_len == 3) {
                int rpb = ts->rotate_ping_buf;
                if (rpb < 0 || rpb >= t->n_bufs) goto fail;
                const BufSpec *pb = &t->bufs[rpb];
                if ((pb->kind != BUF_OUTPUT && pb->kind != BUF_LARGE_SCRATCH) ||
                    pb->typenum != ts->typenum || pb->ndim != 2 ||
                    pb->dims[0] != ts->height || pb->dims[1] != ts->width ||
                    !buf_is_c_contiguous(pb)) {
                    goto fail;
                }
            } else if (ts->rotate_ping_buf != -1) {
                goto fail;
            }

            PyObject *states_obj = PyDict_GetItemString(tsd, "states");
            if (states_obj == NULL) goto fail;
            PyObject *states_seq = PySequence_Fast(states_obj, "states must be a sequence");
            if (states_seq == NULL) goto fail;
            Py_ssize_t n_st = PySequence_Fast_GET_SIZE(states_seq);
            if (n_st < 1 || n_st > TS_MAX_STATES ||
                (ts->rotate_len > 0 && n_st != ts->rotate_len)) {
                Py_DECREF(states_seq);
                goto fail;
            }
            ts->n_states = (int)n_st;
            int seen_bufs[2 * TS_MAX_STATES + 1];
            int n_seen_bufs = 0;
            if (ts->rotate_len == 3) {
                seen_bufs[n_seen_bufs++] = ts->rotate_ping_buf;
            }
            for (Py_ssize_t si = 0; si < n_st; si++) {
                PyObject *sd = PySequence_Fast_GET_ITEM(states_seq, si);
                if (!PyDict_Check(sd)) {
                    Py_DECREF(states_seq);
                    goto fail;
                }
                TemporalStateSpec *ss = &ts->states[si];
                if (parse_dict_int(sd, "buf_id", &ss->buf_id) < 0 ||
                    parse_dict_int(sd, "ping_buf_id", &ss->ping_buf_id) < 0 ||
                    parse_dict_int(sd, "seed_borders", &ss->seed_borders) < 0) {
                    Py_DECREF(states_seq);
                    goto fail;
                }
                ss->seed_borders = ss->seed_borders ? 1 : 0;
                if (ss->buf_id < 0 || ss->buf_id >= t->n_bufs) {
                    Py_DECREF(states_seq);
                    goto fail;
                }
                const BufSpec *sb = &t->bufs[ss->buf_id];
                if (sb->typenum != ts->typenum || sb->ndim != 2 ||
                    sb->dims[0] != ts->height || sb->dims[1] != ts->width ||
                    !buf_is_c_contiguous(sb)) {
                    Py_DECREF(states_seq);
                    goto fail;
                }
                if (ts->rotate_len > 0) {
                    if ((sb->kind != BUF_OUTPUT && sb->kind != BUF_LARGE_SCRATCH) ||
                        ss->ping_buf_id != -1) {
                        Py_DECREF(states_seq);
                        goto fail;
                    }
                } else {
                    if (sb->kind == BUF_VIEW || sb->kind == BUF_UNUSED || sb->kind == BUF_BITMASK) {
                        Py_DECREF(states_seq);
                        goto fail;
                    }
                    if (sb->kind == BUF_INPUT && !sb->mutated) {
                        Py_DECREF(states_seq);
                        goto fail;
                    }
                    if (ss->ping_buf_id < 0 || ss->ping_buf_id >= t->n_bufs) {
                        Py_DECREF(states_seq);
                        goto fail;
                    }
                    const BufSpec *pbs = &t->bufs[ss->ping_buf_id];
                    if ((pbs->kind != BUF_LARGE_SCRATCH && pbs->kind != BUF_OUTPUT &&
                         pbs->kind != BUF_SCRATCH) ||
                        pbs->typenum != ts->typenum || pbs->ndim != 2 ||
                        pbs->dims[0] != ts->height || pbs->dims[1] != ts->width ||
                        !buf_is_c_contiguous(pbs)) {
                        Py_DECREF(states_seq);
                        goto fail;
                    }
                    for (int bi = 0; bi < n_seen_bufs; bi++) {
                        if (seen_bufs[bi] == ss->ping_buf_id) {
                            Py_DECREF(states_seq);
                            goto fail;
                        }
                    }
                    seen_bufs[n_seen_bufs++] = ss->ping_buf_id;
                }
                for (int bi = 0; bi < n_seen_bufs; bi++) {
                    if (seen_bufs[bi] == ss->buf_id) {
                        Py_DECREF(states_seq);
                        goto fail;
                    }
                }
                seen_bufs[n_seen_bufs++] = ss->buf_id;
            }
            Py_DECREF(states_seq);

            PyObject *consts_obj = PyDict_GetItemString(tsd, "consts");
            if (consts_obj == NULL) goto fail;
            PyObject *consts_seq = PySequence_Fast(consts_obj, "consts must be a sequence");
            if (consts_seq == NULL) goto fail;
            Py_ssize_t n_co = PySequence_Fast_GET_SIZE(consts_seq);
            if (n_co < 0 || n_co > TS_MAX_CONSTS) {
                Py_DECREF(consts_seq);
                goto fail;
            }
            ts->n_consts = (int)n_co;
            for (Py_ssize_t ci = 0; ci < n_co; ci++) {
                PyObject *cd = PySequence_Fast_GET_ITEM(consts_seq, ci);
                if (!PyDict_Check(cd)) {
                    Py_DECREF(consts_seq);
                    goto fail;
                }
                TemporalConstSpec *cs = &ts->consts[ci];
                if (parse_dict_int(cd, "buf_id", &cs->buf_id) < 0 ||
                    parse_dict_int(cd, "r_off", &cs->r_off) < 0 ||
                    parse_dict_int(cd, "c_off", &cs->c_off) < 0) {
                    Py_DECREF(consts_seq);
                    goto fail;
                }
                if (cs->buf_id < 0 || cs->buf_id >= t->n_bufs) {
                    Py_DECREF(consts_seq);
                    goto fail;
                }
                const BufSpec *cb = &t->bufs[cs->buf_id];
                if (cb->kind == BUF_UNUSED || cb->kind == BUF_BITMASK ||
                    cb->typenum != ts->typenum || cb->ndim != 2 ||
                    cb->strides[1] != (npy_intp)ts->elem_bytes ||
                    cb->strides[0] < cb->dims[1] * (npy_intp)ts->elem_bytes) {
                    Py_DECREF(consts_seq);
                    goto fail;
                }
                if (cs->r_off < 0 || cs->c_off < 0 || cb->dims[0] <= 0 || cb->dims[1] <= 0 ||
                    cs->r_off + cb->dims[0] > ts->height ||
                    cs->c_off + cb->dims[1] > ts->width) {
                    Py_DECREF(consts_seq);
                    goto fail;
                }
            }
            Py_DECREF(consts_seq);

            PyObject *steps_obj = PyDict_GetItemString(tsd, "steps");
            if (steps_obj == NULL) goto fail;
            PyObject *steps_seq = PySequence_Fast(steps_obj, "steps must be a sequence");
            if (steps_seq == NULL) goto fail;
            Py_ssize_t n_sp = PySequence_Fast_GET_SIZE(steps_seq);
            if (n_sp < 1 || n_sp > TS_MAX_STEPS) {
                Py_DECREF(steps_seq);
                goto fail;
            }
            uint8_t state_written[TS_MAX_STATES] = {0};
            for (Py_ssize_t si = 0; si < n_sp; si++) {
                PyObject *sd = PySequence_Fast_GET_ITEM(steps_seq, si);
                if (!PyDict_Check(sd)) {
                    Py_DECREF(steps_seq);
                    goto fail;
                }
                TemporalStepSpec *st = &ts->steps[ts->n_steps];
                memset(st, 0, sizeof(*st));
                ts->n_steps++;
                if (parse_dict_int(sd, "kind", &st->kind) < 0 ||
                    parse_dict_int(sd, "out_target_kind", &st->out_target_kind) < 0 ||
                    parse_dict_int(sd, "out_target_idx", &st->out_target_idx) < 0) {
                    Py_DECREF(steps_seq);
                    goto fail;
                }
                if (st->out_target_kind == TOUT_STATE) {
                    if (st->out_target_idx < 0 || st->out_target_idx >= ts->n_states) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    if (ts->rotate_len > 0 && st->out_target_idx != ts->rotate_len - 1) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    state_written[st->out_target_idx] = 1;
                } else if (st->out_target_kind == TOUT_SCRATCH_2D) {
                    if (st->out_target_idx < 0 || st->out_target_idx >= ts->n_scratch_2d) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                } else {
                    Py_DECREF(steps_seq);
                    goto fail;
                }

                if (st->kind == TSTEP_FUSED) {
                    PyObject *pcap = PyDict_GetItemString(sd, "prog_cap");
                    if (pcap == NULL || !PyCapsule_IsValid(pcap, "hotkernels_fused_program")) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    void *cp_ptr = PyCapsule_GetPointer(pcap, "hotkernels_fused_program");
                    if (cp_ptr == NULL) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    const compiled_program *cp = (const compiled_program *)cp_ptr;
                    if (cp->is_f32 != (ts->typenum == NPY_FLOAT) ||
                        cp->arrays < 0 || cp->arrays > TS_MAX_OPERANDS ||
                        cp->numbers_given < 0 || cp->numbers_given > TS_MAX_OPERANDS ||
                        cp->buffers < 0 || cp->buffers > MOST_BUFFERS) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    st->prog_cap = Py_NewRef(pcap);
                    st->cp_ptr = cp_ptr;
                    st->cp_buffers = cp->buffers;
                    if (cp->buffers > ts->max_cp_buffers) {
                        ts->max_cp_buffers = cp->buffers;
                    }

                    PyObject *ops_obj = PyDict_GetItemString(sd, "operands");
                    PyObject *sk_obj = PyDict_GetItemString(sd, "scalar_kinds");
                    PyObject *ss_obj = PyDict_GetItemString(sd, "scalar_slots");
                    PyObject *sc_obj = PyDict_GetItemString(sd, "scalar_consts");
                    if (ops_obj == NULL || sk_obj == NULL || ss_obj == NULL || sc_obj == NULL) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    PyObject *opd_seq = PySequence_Fast(ops_obj, "operands must be a sequence");
                    PyObject *sk_seq = PySequence_Fast(sk_obj, "scalar_kinds must be a sequence");
                    PyObject *ss_seq = PySequence_Fast(ss_obj, "scalar_slots must be a sequence");
                    PyObject *sc_seq = PySequence_Fast(sc_obj, "scalar_consts must be a sequence");
                    if (opd_seq == NULL || sk_seq == NULL || ss_seq == NULL || sc_seq == NULL) {
                        Py_XDECREF(opd_seq); Py_XDECREF(sk_seq);
                        Py_XDECREF(ss_seq); Py_XDECREF(sc_seq);
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    Py_ssize_t na = PySequence_Fast_GET_SIZE(opd_seq);
                    Py_ssize_t ns = PySequence_Fast_GET_SIZE(sk_seq);
                    if (na != cp->arrays || ns != cp->numbers_given ||
                        PySequence_Fast_GET_SIZE(ss_seq) != ns ||
                        PySequence_Fast_GET_SIZE(sc_seq) != ns) {
                        Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                        Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    st->n_operands = (int)na;
                    st->n_scalars = (int)ns;
                    st->operands = (TemporalOperandSpec *)calloc(
                        (size_t)(na ? na : 1), sizeof(TemporalOperandSpec));
                    st->scalar_kinds = (int *)calloc((size_t)(ns ? ns : 1), sizeof(int));
                    st->scalar_slots = (int *)calloc((size_t)(ns ? ns : 1), sizeof(int));
                    st->scalar_consts = (double *)calloc((size_t)(ns ? ns : 1), sizeof(double));
                    st->resolved_numbers = (double *)calloc((size_t)(ns ? ns : 1), sizeof(double));
                    if (!st->operands || !st->scalar_kinds || !st->scalar_slots ||
                        !st->scalar_consts || !st->resolved_numbers) {
                        Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                        Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                        Py_DECREF(steps_seq);
                        goto oom;
                    }
                    for (Py_ssize_t oi = 0; oi < na; oi++) {
                        PyObject *od = PySequence_Fast_GET_ITEM(opd_seq, oi);
                        if (!PyDict_Check(od) ||
                            parse_temporal_operand(ts, od, "kind", "idx", "dr", "dc",
                                                   &st->operands[oi]) < 0) {
                            Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                            Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                            Py_DECREF(steps_seq);
                            goto fail;
                        }
                        if (st->operands[oi].kind == TOPERAND_CONST_2D) {
                            const TemporalConstSpec *cs = &ts->consts[st->operands[oi].idx];
                            const BufSpec *cb = &t->bufs[cs->buf_id];
                            npy_intp r0 = (npy_intp)ts->int_r0 + (npy_intp)st->operands[oi].dr - (npy_intp)cs->r_off;
                            npy_intp r1 = (npy_intp)ts->int_r1 + (npy_intp)st->operands[oi].dr - (npy_intp)cs->r_off;
                            npy_intp c0 = (npy_intp)ts->int_c0 + (npy_intp)st->operands[oi].dc - (npy_intp)cs->c_off;
                            npy_intp c1 = (npy_intp)ts->int_c1 + (npy_intp)st->operands[oi].dc - (npy_intp)cs->c_off;
                            if (r0 < 0 || r1 > cb->dims[0] || c0 < 0 || c1 > cb->dims[1]) {
                                Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                                Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                                Py_DECREF(steps_seq);
                                goto fail;
                            }
                        }
                    }
                    for (Py_ssize_t sci = 0; sci < ns; sci++) {
                        int sk = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(sk_seq, sci));
                        int ss_slot = (int)PyLong_AsLong(PySequence_Fast_GET_ITEM(ss_seq, sci));
                        double sc_val = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(sc_seq, sci));
                        if (PyErr_Occurred()) {
                            Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                            Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                            Py_DECREF(steps_seq);
                            goto fail;
                        }
                        if (sk == 0) {
                            /* constant */
                        } else if (sk == 1) {
                            if (ss_slot < 0 || ss_slot >= t->n_scalars) {
                                Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                                Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                                Py_DECREF(steps_seq);
                                goto fail;
                            }
                        } else if (sk == 2) {
                            if (ss_slot < 0 || ss_slot >= t->n_bufs ||
                                t->bufs[ss_slot].kind == BUF_UNUSED ||
                                t->bufs[ss_slot].kind == BUF_BITMASK ||
                                t->bufs[ss_slot].nelems != 1) {
                                Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                                Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                                Py_DECREF(steps_seq);
                                goto fail;
                            }
                        } else {
                            Py_DECREF(opd_seq); Py_DECREF(sk_seq);
                            Py_DECREF(ss_seq); Py_DECREF(sc_seq);
                            Py_DECREF(steps_seq);
                            goto fail;
                        }
                        st->scalar_kinds[sci] = sk;
                        st->scalar_slots[sci] = ss_slot;
                        st->scalar_consts[sci] = sc_val;
                    }
                    Py_DECREF(opd_seq);
                    Py_DECREF(sk_seq);
                    Py_DECREF(ss_seq);
                    Py_DECREF(sc_seq);
                } else if (st->kind == TSTEP_COPY_2D) {
                    if (parse_temporal_operand(ts, sd, "src_kind", "src_idx", "src_dr", "src_dc",
                                               &st->copy_src) < 0) {
                        Py_DECREF(steps_seq);
                        goto fail;
                    }
                    if (st->copy_src.kind == TOPERAND_CONST_2D) {
                        const TemporalConstSpec *cs = &ts->consts[st->copy_src.idx];
                        const BufSpec *cb = &t->bufs[cs->buf_id];
                        npy_intp r0 = (npy_intp)ts->int_r0 + (npy_intp)st->copy_src.dr - (npy_intp)cs->r_off;
                        npy_intp r1 = (npy_intp)ts->int_r1 + (npy_intp)st->copy_src.dr - (npy_intp)cs->r_off;
                        npy_intp c0 = (npy_intp)ts->int_c0 + (npy_intp)st->copy_src.dc - (npy_intp)cs->c_off;
                        npy_intp c1 = (npy_intp)ts->int_c1 + (npy_intp)st->copy_src.dc - (npy_intp)cs->c_off;
                        if (r0 < 0 || r1 > cb->dims[0] || c0 < 0 || c1 > cb->dims[1]) {
                            Py_DECREF(steps_seq);
                            goto fail;
                        }
                    }
                } else {
                    Py_DECREF(steps_seq);
                    goto fail;
                }
            }
            Py_DECREF(steps_seq);
            if (ts->rotate_len == 0) {
                for (int s = 0; s < ts->n_states; s++) {
                    if (!state_written[s]) goto fail;
                }
            } else {
                if (!state_written[ts->rotate_len - 1]) goto fail;
            }

            PyObject *bounds_obj = PyDict_GetItemString(tsd, "boundaries");
            if (bounds_obj == NULL) goto fail;
            PyObject *bounds_seq = PySequence_Fast(bounds_obj, "boundaries must be a sequence");
            if (bounds_seq == NULL) goto fail;
            Py_ssize_t n_bd = PySequence_Fast_GET_SIZE(bounds_seq);
            if (n_bd < 0 || n_bd > TS_MAX_BOUNDARIES) {
                Py_DECREF(bounds_seq);
                goto fail;
            }
            ts->n_boundaries = (int)n_bd;
            for (Py_ssize_t bi = 0; bi < n_bd; bi++) {
                PyObject *bd = PySequence_Fast_GET_ITEM(bounds_seq, bi);
                if (!PyDict_Check(bd)) {
                    Py_DECREF(bounds_seq);
                    goto fail;
                }
                TemporalBoundarySpec *bs = &ts->boundaries[bi];
                memset(bs, 0, sizeof(*bs));
                bs->in_scalar0 = -1;
                if (parse_dict_int(bd, "kind", &bs->kind) < 0 ||
                    parse_dict_int(bd, "state_idx", &bs->state_idx) < 0 ||
                    parse_dict_int(bd, "axis", &bs->axis) < 0 ||
                    parse_dict_int(bd, "lo", &bs->lo) < 0 ||
                    parse_dict_int(bd, "hi", &bs->hi) < 0) {
                    Py_DECREF(bounds_seq);
                    goto fail;
                }
                if (bs->state_idx < 0 || bs->state_idx >= ts->n_states) {
                    Py_DECREF(bounds_seq);
                    goto fail;
                }
                if (ts->rotate_len > 0 && bs->state_idx != ts->rotate_len - 1) {
                    Py_DECREF(bounds_seq);
                    goto fail;
                }
                int axis_len = (bs->axis == 0) ? ts->height : (bs->axis == 1 ? ts->width : -1);
                if (axis_len < 0 || bs->lo < 0 || bs->lo >= bs->hi || bs->hi > axis_len) {
                    Py_DECREF(bounds_seq);
                    goto fail;
                }
                if (bs->kind == TBOUND_FILL) {
                    PyObject *is0 = PyDict_GetItemString(bd, "in_scalar0");
                    if (is0 == NULL) {
                        Py_DECREF(bounds_seq);
                        goto fail;
                    }
                    bs->in_scalar0 = (int)PyLong_AsLong(is0);
                    if (PyErr_Occurred() || bs->in_scalar0 < -1 || bs->in_scalar0 >= t->n_scalars) {
                        Py_DECREF(bounds_seq);
                        goto fail;
                    }
                    if (bs->in_scalar0 < 0) {
                        PyObject *tn_obj = PyDict_GetItemString(bd, "c0_typenum");
                        if (tn_obj != NULL && tn_obj != Py_None) {
                            int tn = (int)PyLong_AsLong(tn_obj);
                            if (PyErr_Occurred() ||
                                parse_scalar_value(PyDict_GetItemString(bd, "c0v"), tn, &bs->c0v) < 0) {
                                Py_DECREF(bounds_seq);
                                goto fail;
                            }
                        } else {
                            PyObject *c0_obj = PyDict_GetItemString(bd, "c0");
                            if (c0_obj == NULL) {
                                Py_DECREF(bounds_seq);
                                goto fail;
                            }
                            double dv = PyFloat_AsDouble(c0_obj);
                            if (PyErr_Occurred()) {
                                Py_DECREF(bounds_seq);
                                goto fail;
                            }
                            scalar_set_double(&bs->c0v, dv);
                        }
                    }
                } else if (bs->kind == TBOUND_COPY) {
                    if (parse_dict_int(bd, "src_offset", &bs->src_offset) < 0) {
                        Py_DECREF(bounds_seq);
                        goto fail;
                    }
                    if (bs->src_offset < 0 || bs->src_offset >= axis_len ||
                        (bs->src_offset >= bs->lo && bs->src_offset < bs->hi)) {
                        Py_DECREF(bounds_seq);
                        goto fail;
                    }
                    int dist = (bs->src_offset < bs->lo)
                        ? (bs->lo - bs->src_offset)
                        : (bs->src_offset - (bs->hi - 1));
                    if (dist > 3) {
                        Py_DECREF(bounds_seq);
                        goto fail;
                    }
                } else {
                    Py_DECREF(bounds_seq);
                    goto fail;
                }
            }
            Py_DECREF(bounds_seq);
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
        rn->base_slot = -1;
        PyObject *tmp;
        if ((tmp = PyDict_GetItemString(r, "slot")) != NULL) rn->slot = (int)PyLong_AsLong(tmp);
        if ((tmp = PyDict_GetItemString(r, "base_slot")) != NULL && tmp != Py_None) rn->base_slot = (int)PyLong_AsLong(tmp);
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
    if (t->cacheable) {
        replay_cache_insert((PyCodeObject *)code_obj, t);
    }
    replay_g_stats.tapes_compiled++;
    replay_g_stats.tape_ops += (uint64_t)t->n_ops;
    Py_RETURN_TRUE;

oom:
    replay_tape_decref(t);
    return PyErr_NoMemory();
fail:
    replay_tape_decref(t);
    if (PyErr_Occurred()) PyErr_Clear();
    Py_RETURN_FALSE;
#endif
}

PyObject *
replay_py_reject_code(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *code_obj;
    int permanent = 0;
    if (!PyArg_ParseTuple(args, "O!|p", &PyCode_Type, &code_obj, &permanent)) {
        return NULL;
    }
#if REPLAY_SUPPORTED
    void *extra = NULL;
    if (PyUnstable_Code_GetExtra(code_obj, replay_code_extra_index, &extra) == 0) {
        if (extra != NULL && extra != REJECTED_SENTINEL) {
            CodeEntry *e = (CodeEntry *)extra;
            e->trace_fails++;
            if (permanent || (e->n_tapes == 0 && e->trace_fails >= MAX_TRACE_FAILS)) {
                e->rejected = 1;
            }
        } else if (extra == NULL && permanent) {
            PyUnstable_Code_SetExtra(code_obj, replay_code_extra_index, REJECTED_SENTINEL);
        }
        replay_g_stats.trace_rejects++;
    } else {
        PyErr_Clear();
    }
#endif
    Py_RETURN_NONE;
}

PyObject *
replay_py_make_view(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *base_obj, *shape_obj, *strides_obj;
    Py_ssize_t offset;
    int typenum;
    if (!PyArg_ParseTuple(args, "O!OOni", &PyArray_Type, &base_obj, &shape_obj, &strides_obj, &offset, &typenum)) {
        return NULL;
    }
    npy_intp dims[MAX_DIMS], strides[MAX_DIMS];
    PyObject *shape_fast = PySequence_Fast(shape_obj, "shape must be a sequence");
    PyObject *strides_fast = PySequence_Fast(strides_obj, "strides must be a sequence");
    if (shape_fast == NULL || strides_fast == NULL) {
        Py_XDECREF(shape_fast);
        Py_XDECREF(strides_fast);
        return NULL;
    }
    int ndim = parse_int_tuple(shape_fast, dims, MAX_DIMS);
    int ndim_s = parse_int_tuple(strides_fast, strides, MAX_DIMS);
    Py_DECREF(shape_fast);
    Py_DECREF(strides_fast);
    if (ndim < 0 || ndim_s != ndim) {
        PyErr_SetString(PyExc_ValueError, "invalid view shape or strides");
        return NULL;
    }
    PyArray_Descr *descr = PyArray_DescrFromType(typenum);
    if (descr == NULL) {
        return NULL;
    }
    int writeable = (PyArray_FLAGS((PyArrayObject *)base_obj) & NPY_ARRAY_WRITEABLE)
                        ? NPY_ARRAY_WRITEABLE : 0;
    char *data_ptr = (char *)PyArray_DATA((PyArrayObject *)base_obj) + offset;
    PyObject *view = PyArray_NewFromDescr(
        &PyArray_Type,
        descr,
        ndim,
        ndim > 0 ? dims : NULL,
        ndim > 0 ? strides : NULL,
        data_ptr,
        writeable,
        NULL);
    if (view == NULL) {
        return NULL;
    }
    if (PyArray_SetBaseObject((PyArrayObject *)view, Py_NewRef(base_obj)) < 0) {
        Py_DECREF(view);
        return NULL;
    }
    return view;
}
