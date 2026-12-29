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
            PyObject *size = PyDict_GetItemString(d, "bufsize");
            if (size == NULL || !PyLong_Check(size) || PyLong_AsLong(size) != NPY_BUFSIZE) {
                mask |= FP_OTHER_BUFFER;
            }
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

static void
name_guards_free(NameGuard *guards, int n)
{
    for (int i = 0; i < n; i++) {
        Py_XDECREF(guards[i].key);
        Py_XDECREF(guards[i].obj);
    }
    free(guards);
}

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
            Py_XDECREF(t->global_guards[i].helper_code);
            Py_XDECREF(t->global_guards[i].helper_defaults);
            Py_XDECREF(t->global_guards[i].helper_kwdefaults);
            Py_XDECREF(t->global_guards[i].seen_code);
            Py_XDECREF(t->global_guards[i].seen_defaults);
            replay_watched_dict_decref(t->global_guards[i].seen_kwdefaults);
        }
        free(t->global_guards);
    }
    name_guards_free(t->builtin_guards, t->n_builtin_guards);
    name_guards_free(t->numpy_guards, t->n_numpy_guards);
    replay_watched_dict_decref(t->numpy_wd);
    for (int i = 0; i < t->n_inputs; i++) {
        Py_XDECREF(t->inputs[i].key);
        Py_XDECREF(t->inputs[i].expected_module);
        Py_XDECREF(t->inputs[i].expected_scalar_type);
        Py_XDECREF(t->inputs[i].same_object);
        Py_XDECREF(t->inputs[i].lazy_array_type);
        Py_XDECREF(t->inputs[i].lazy_cell_type);
        Py_XDECREF(t->inputs[i].lazy_graph_mod);
        Py_XDECREF(t->inputs[i].cached_owned);
        Py_XDECREF(t->inputs[i].cur_obj);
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
    free(t->dyn_moves_views);
    free(t->dyn_views);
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

/* Freeing a tape drops references to user objects, whose destructors can run any Python code: it can
 * clear the tapes, register new ones, or let another thread in. Code that walks or changes a list of
 * tapes therefore holds the frees until the list is consistent again. */
static int held_frees = 0;           /* number of replay_tape_frees_hold calls not yet released */
static Tape *unfreed_tapes = NULL;   /* tapes without references, linked by next_unfreed */

void
replay_tape_frees_hold(void)
{
    held_frees++;
}

void
replay_tape_frees_release(void)
{
    if (--held_frees > 0) {
        return;
    }
    while (unfreed_tapes != NULL) {
        Tape *t = unfreed_tapes;
        unfreed_tapes = t->next_unfreed;
        replay_tape_free(t);
    }
}

void
replay_tape_decref(Tape *t)
{
    if (t == NULL || --t->refs > 0) {
        return;
    }
    if (held_frees > 0) {
        t->next_unfreed = unfreed_tapes;
        unfreed_tapes = t;
    } else {
        replay_tape_free(t);
    }
}

/* 1 if each guarded name of the dictionary refers to the object it referred to at the trace. */
int
replay_name_guards_match(const NameGuard *guards, int n, PyObject *dict)
{
    for (int i = 0; i < n; i++) {
        PyObject *cur = PyDict_GetItemWithError(dict, guards[i].key);
        if (cur == NULL && PyErr_Occurred()) {
            PyErr_Clear();
            return 0;
        }
        if (cur != guards[i].obj) {
            return 0;
        }
    }
    return 1;
}

/* 1 if every builtin that the function uses is the object it was at the trace. A tape without the
 * list of its builtins matches nothing: it does not know which of the changes matters. */
int
replay_builtin_guards_match(const Tape *t, PyObject *builtins)
{
    return t->has_builtin_guards && builtins != NULL && PyDict_Check(builtins) &&
           replay_name_guards_match(t->builtin_guards, t->n_builtin_guards, builtins);
}

int
replay_tape_is_dead(const Tape *t)
{
    if (t == NULL) {
        return 1;
    }
    if (t->builtins_wd == NULL || !t->builtins_wd->alive) {
        return 1;
    }
    if (t->builtins_wd->ver != t->builtins_ver && !replay_builtin_guards_match(t, t->builtins_wd->dict)) {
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
    replay_tape_frees_hold();
    for (int i = 0; i < e->n_tapes; i++) {
        replay_tape_decref(e->tapes[i]);
        e->tapes[i] = NULL;
    }
    e->n_tapes = 0;
    replay_tape_frees_release();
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

/* 1 if element i of `a` in memory belongs to element i of `b` in memory, with no gaps, so that an
 * elementwise loop can run over the two as single rows. The itemsizes must be equal. */
static int
bufs_are_one_row(const BufSpec *a, const BufSpec *b)
{
    if (a->nelems != b->nelems) {
        return 0;
    }
    if (buf_is_c_contiguous(a) && buf_is_c_contiguous(b)) {
        return 1;
    }
    if (a->ndim != b->ndim || !buf_is_dense(a) || !buf_is_dense(b)) {
        return 0;
    }
    for (int d = 0; d < a->ndim; d++) {
        if (a->dims[d] != b->dims[d] || (a->dims[d] > 1 && a->strides[d] != b->strides[d])) {
            return 0;
        }
    }
    return 1;
}

/* 1 if the strides of `b` are those that NumPy gives a new array in C order. A program can read the
 * stride of an axis of length 1 too, although no element depends on it. */
static int
strides_are_c_order(const BufSpec *b)
{
    npy_intp stride = (npy_intp)dtype_itemsize(b->typenum);
    for (int d = b->ndim - 1; d >= 0; d--) {
        if (b->strides[d] != stride) {
            return 0;
        }
        if (b->dims[d] > 0) {
            stride *= b->dims[d];
        }
    }
    return 1;
}

/* 1 for the element types that dtype_itemsize and the kernels know. */
static int
typenum_is_supported(int typenum)
{
    switch (typenum) {
    case NPY_BOOL: case NPY_BYTE: case NPY_UBYTE: case NPY_SHORT: case NPY_USHORT:
    case NPY_INT: case NPY_UINT: case NPY_LONG: case NPY_ULONG: case NPY_LONGLONG: case NPY_ULONGLONG:
    case NPY_HALF: case NPY_FLOAT: case NPY_DOUBLE: case NPY_CFLOAT: case NPY_CDOUBLE:
        return 1;
    default:
        return 0;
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

/* ------------------------------------------------------------------------- */
/* Registration checks                                                       */
/*                                                                           */
/* The kernels trust the tape: they take shapes, types and slot numbers from */
/* it without looking again. These checks run once, when the tape is         */
/* registered, and refuse a tape that could read or write outside its        */
/* buffers or in the wrong type. The function then stays with plain NumPy.   */
/* ------------------------------------------------------------------------- */

/* Which operands of a bit mask operation are bit masks: bit j for in_bufs[j], and OUT_IS_BITMASK
 * for the output. All other operands hold whole elements. */
#define OUT_IS_BITMASK (1U << MAX_FUSED_VECS)

static unsigned int
bitmask_operands(int opcode)
{
    switch (opcode) {
    case OP_BM_PACK:
    case OP_BM_CMP_SCALAR:
    case OP_BM_CMP_ARRAY:
    case OP_BM_CMP_RANGE:
    case OP_BM_UNARY_PRED:
        return OUT_IS_BITMASK;
    case OP_BM_BINOP:
        return OUT_IS_BITMASK | 1U | 2U;
    case OP_BM_NOT:
        return OUT_IS_BITMASK | 1U;
    case OP_BM_COMPRESS:
        return 2U;
    case OP_BM_UNPACK:
    case OP_BM_REDUCE:
    case OP_BM_NONZERO:
    case OP_BM_WHERE:
    case OP_BM_MASKFILL:
    case OP_BM_SCATTER_2D:
        return 1U;
    default:
        return 0U;
    }
}

enum {
    OUT_NONE = 0,              /* `out` is unused */
    OUT_BUFFER = 1,
    OUT_SCALAR = 2,
    OUT_DYN = 3,               /* `out` or `dyn_idx` names a dyn_ints slot */
};

static int
op_output_kind(const TapeOp *op)
{
    switch (op->opcode) {
    case OP_UFUNC_SCALAR:
    case OP_BUF_TO_SCALAR:
    case OP_GET_ELEM:
    case OP_FUSED_REDUCE:
    case OP_DYN_TO_SCALAR:
    case OP_BM_REDUCE:
        return OUT_SCALAR;
    case OP_CHECK_COUNT:
    case OP_SET_DYN_CONST:
    case OP_LOOP_BEGIN:
    case OP_LOOP_END:
    case OP_LOOP_BREAK_IF_ZERO:
    case OP_ROTATE:
    case OP_FUSED_SCALAR_LOOP:
    case OP_TEMPORAL_STENCIL:
        return OUT_NONE;
    case OP_COPY_DYN:
        return OUT_DYN;
    case OP_REDUCE:
        /* The flags in `k` make way for a dimension in some fast paths, so go by the path. */
        return (op->fast_kind == FAST_RED_SUM_ALL_F64 || op->fast_kind == FAST_RED_MEAN_ALL_F64 ||
                op->fast_kind == FAST_RED_DYN_ALL) ? OUT_SCALAR : OUT_BUFFER;
    case OP_ARGMIN:
        return ((int)op->k & ARGMIN_FLAG_DYN_OUT) ? OUT_DYN : OUT_BUFFER;
    default:
        return OUT_BUFFER;
    }
}

static int
same_shape(const BufSpec *a, const BufSpec *b)
{
    return a->ndim == b->ndim && memcmp(a->dims, b->dims, (size_t)a->ndim * sizeof(npy_intp)) == 0;
}

/* 1 if `in` broadcasts to the shape of `out` without changing that shape. */
static int
broadcasts_to(const BufSpec *in, const BufSpec *out)
{
    int shift = out->ndim - in->ndim;
    for (int d = 0; d < in->ndim; d++) {
        if (in->dims[d] == 1) {
            continue;
        }
        if (d + shift < 0 || in->dims[d] != out->dims[d + shift]) {
            return 0;
        }
    }
    return 1;
}

static int
is_index_buf(const BufSpec *b)
{
    return b->typenum == NPY_INT32 || b->typenum == NPY_INT64;
}

/* 1 if `b` holds at least `n` contiguous elements of `typenum`, all of them always valid. */
static int
holds_row(const BufSpec *b, int typenum, npy_intp n)
{
    return b->typenum == typenum && b->len_dyn_idx < 0 && n >= 0 && b->nelems >= n && buf_is_c_contiguous(b);
}

/* 1 if element `row * k + m` is inside a buffer of `nelems` elements for each row below `n`. */
static int
affine_rows_inside(npy_intp n, npy_intp k, npy_intp m, npy_intp nelems)
{
    npy_intp last;
    return n >= 0 && k >= 0 && m >= 0 && !__builtin_mul_overflow(n > 0 ? n - 1 : 0, k, &last) &&
           !__builtin_add_overflow(last, m, &last) && last < nelems;
}

/* Check input `j` of an elementwise operation that writes `out`: a scalar (buffer id -1), or a
 * buffer of the type the loop reads that broadcasts to the output. */
static int
elementwise_input_is_sound(const Tape *t, const TapeOp *op, int j, int typenum, const BufSpec *out)
{
    if (op->in_bufs[j] < 0) {
        return 1;
    }
    const BufSpec *in = &t->bufs[op->in_bufs[j]];
    return in->typenum == typenum && in->len_dyn_idx == out->len_dyn_idx && broadcasts_to(in, out);
}

static int
reduce_is_sound(const Tape *t, const TapeOp *op, const BufSpec *in, const BufSpec *out)
{
    if (in->typenum != op->in_typenums[0]) {
        return 0;
    }
    if (out == NULL) {
        return in->len_dyn_idx < 0 || op->fast_kind == FAST_RED_DYN_ALL;
    }
    if (in->len_dyn_idx >= 0 || out->len_dyn_idx >= 0 || out->typenum != op->out_typenum) {
        return 0;
    }
    if (op->in_bufs[1] >= 0) {
        const BufSpec *where = &t->bufs[op->in_bufs[1]];
        if (where->typenum != NPY_BOOL || where->len_dyn_idx >= 0 || !broadcasts_to(where, in)) {
            return 0;
        }
    }
    switch (op->fast_kind) {
    case FAST_RED_SUM_AXIS0_F64:
        return out->nelems == op->k;
    case FAST_RED_SUM_AXIS1_F64:
        return out->nelems == op->n;
    case FAST_RED_LAST:
        return op->m > 0 && out->nelems == in->nelems / op->m;
    default:
        break;
    }
    /* The output keeps the axes that the mask `n` does not name (all of them with keepdims). */
    int od = 0;
    for (int d = 0; d < in->ndim; d++) {
        int reduced = (int)((op->n >> d) & 1);
        if (reduced && !((int)op->k & RED_FLAG_KEEPDIMS)) {
            continue;
        }
        if (od >= out->ndim || out->dims[od] != (reduced ? 1 : in->dims[d])) {
            return 0;
        }
        od++;
    }
    return od == out->ndim;
}

static int
argmin_is_sound(const TapeOp *op, const BufSpec *in, const BufSpec *out)
{
    if (in->len_dyn_idx >= 0 || in->typenum != op->in_typenums[0]) {
        return 0;
    }
    if (out == NULL) {
        return 1;
    }
    if (out->typenum != NPY_INT64 || out->len_dyn_idx >= 0) {
        return 0;
    }
    if (op->n < 0) {
        return out->nelems == 1;
    }
    if (op->n >= in->ndim) {
        return 0;
    }
    int od = 0;
    for (int d = 0; d < in->ndim; d++) {
        if (d == op->n) {
            od += (out->ndim == in->ndim);
        } else if (od >= out->ndim || out->dims[od++] != in->dims[d]) {
            return 0;
        }
    }
    return od == out->ndim;
}

static int
matmul_is_sound(const TapeOp *op, const BufSpec *a, const BufSpec *b, const BufSpec *c)
{
    if (op->fast_kind != FAST_GENERIC) {
        return a->len_dyn_idx < 0 && b->len_dyn_idx < 0 && c->len_dyn_idx < 0;
    }
    int nd = c->ndim;
    if (nd < 2 || a->ndim != nd || b->ndim != nd ||
        a->typenum != op->in_typenums[0] || b->typenum != op->in_typenums[1] || c->typenum != op->out_typenum) {
        return 0;
    }
    for (int d = 0; d < nd - 2; d++) {
        if (a->dims[d] != c->dims[d] || b->dims[d] != c->dims[d]) {
            return 0;
        }
    }
    return a->dims[nd - 2] == c->dims[nd - 2] && a->dims[nd - 1] == b->dims[nd - 2] &&
           b->dims[nd - 1] == c->dims[nd - 1];
}

static int
take_is_sound(const TapeOp *op, const BufSpec *src, const BufSpec *idx, const BufSpec *out)
{
    if (op->m < 0 || op->m >= src->ndim || src->typenum != out->typenum || !is_index_buf(idx) ||
        src->len_dyn_idx >= 0 || idx->len_dyn_idx >= 0 || out->len_dyn_idx >= 0 || !buf_is_c_contiguous(out)) {
        return 0;
    }
    npy_intp n = idx->nelems;
    for (int d = 0; d < src->ndim; d++) {
        if (d != op->m && __builtin_mul_overflow(n, src->dims[d], &n)) {
            return 0;
        }
    }
    return out->nelems == n;
}

static int
gather_is_sound(const Tape *t, const TapeOp *op, const BufSpec *src, const BufSpec *out)
{
    if (src->ndim != 2 || out->ndim != 1 || src->typenum != out->typenum || !buf_is_c_contiguous(out) ||
        src->len_dyn_idx >= 0 || out->len_dyn_idx >= 0) {
        return 0;
    }
    for (int j = 1; j <= 2; j++) {
        if (op->in_bufs[j] < 0) {
            continue;
        }
        const BufSpec *idx = &t->bufs[op->in_bufs[j]];
        if (idx->ndim != 1 || !is_index_buf(idx) || idx->len_dyn_idx >= 0 || idx->dims[0] != out->nelems) {
            return 0;
        }
    }
    return 1;
}

static int
scatter_is_sound(const Tape *t, const TapeOp *op, const BufSpec *idx, const BufSpec *dst)
{
    if (dst->len_dyn_idx >= 0 || idx->len_dyn_idx >= 0) {
        return 0;
    }
    if (op->subop == SCATTER_ADD_2D_ARANGE) {
        npy_intp total;
        return op->in_scalar0 < 0 && op->n >= 0 && op->k >= 0 && !__builtin_mul_overflow(op->n, op->k, &total) &&
               holds_row(dst, NPY_DOUBLE, total) && holds_row(idx, NPY_INT64, op->n);
    }
    if (dst->ndim < 1 || idx->ndim != 1 || !is_index_buf(idx)) {
        return 0;
    }
    if (op->in_bufs[1] < 0) {
        return 1;
    }
    const BufSpec *val = &t->bufs[op->in_bufs[1]];
    BufSpec target = *dst;
    target.dims[0] = idx->dims[0];
    return val->typenum == dst->typenum && val->len_dyn_idx < 0 && broadcasts_to(val, &target);
}

/* Paired row and column indices, and an optional value for each pair, of OP_SCATTER_2D and
 * OP_BM_SCATTER_2D. The kernels compare the active lengths on every call. */
static int
scatter_2d_is_sound(const Tape *t, int rows, int cols, int vals, const BufSpec *dst)
{
    if (rows < 0 || cols < 0 || !is_index_buf(&t->bufs[rows]) || !is_index_buf(&t->bufs[cols]) ||
        dst->len_dyn_idx >= 0) {
        return 0;
    }
    return vals < 0 || t->bufs[vals].typenum == dst->typenum;
}

static int
mask_assign_is_sound(const TapeOp *op, const BufSpec *mask, const BufSpec *dst)
{
    if (op->subop == MASK_ZERO_LE) {
        return op->in_scalar0 < 0 && op->in_scalar1 < 0 && holds_row(dst, NPY_DOUBLE, op->n) &&
               holds_row(mask, NPY_DOUBLE, op->n);
    }
    if (mask->typenum != NPY_BOOL || mask->len_dyn_idx != dst->len_dyn_idx || mask->ndim > dst->ndim) {
        return 0;
    }
    if (op->subop == MASK_UFUNC && (op->in_typenums[0] != dst->typenum || op->out_typenum != dst->typenum)) {
        return 0;
    }
    /* A mask covers the leading axes of the array. */
    for (int d = 0; d < mask->ndim; d++) {
        if (mask->dims[d] != dst->dims[d]) {
            return 0;
        }
    }
    return 1;
}

static int
elem_index_is_sound(const Tape *t, const TapeOp *op, const BufSpec *b)
{
    if (b->len_dyn_idx >= 0 || op->idx_ndim != b->ndim) {
        return 0;
    }
    for (int d = 0; d < op->idx_ndim; d++) {
        for (int k = 0; k < op->idx_nterms[d]; k++) {
            if (op->idx_slots[d][k] < 0 || op->idx_slots[d][k] >= t->n_dyn_ints) {
                return 0;
            }
        }
    }
    return 1;
}

static int
elem_op_is_sound(const Tape *t, const TapeOp *op, const BufSpec *b)
{
    switch (op->fast_kind) {
    case FAST_SET_ELEM_STATIC:
        return b->len_dyn_idx < 0 && op->m >= 0 && op->m < b->nelems && (op->m == 0 || buf_is_c_contiguous(b));
    case FAST_SET_ELEM_1D_AFFINE:
    case FAST_SET_ELEM_ADD_1D_AFFINE:
        /* These two write the constant c0 to a float64 row. */
        if (op->in_scalar0 >= 0 || b->typenum != NPY_DOUBLE) {
            return 0;
        }
        break;
    case FAST_GET_ELEM_1D_AFFINE:
        break;
    default:
        return elem_index_is_sound(t, op, b);
    }
    return op->dyn_idx >= 0 && op->dyn_idx < t->n_dyn_ints && b->len_dyn_idx < 0 && buf_is_c_contiguous(b) &&
           affine_rows_inside(op->n, op->k, op->m, b->nelems);
}

static int
fused_row_is_sound(const Tape *t, const TapeOp *op, int typenum, int max_vecs, int max_scalars)
{
    if (op->n < 0 || op->n_vecs < 1 || op->n_vecs > max_vecs || op->n_scalars < 0 || op->n_scalars > max_scalars) {
        return 0;
    }
    for (int j = 0; j < op->n_vecs; j++) {
        if (op->in_bufs[j] < 0 || !holds_row(&t->bufs[op->in_bufs[j]], typenum, op->n)) {
            return 0;
        }
    }
    return 1;
}

/* 1 if a fused program that works in `typenum` may take buffer `id` as an operand. The program
 * compares shapes and strides on every call, but it is not told the element types. */
static int
fused_operand_is_sound(const Tape *t, int id, int typenum)
{
    if (id < 0 || id >= t->n_bufs) {
        return 0;
    }
    const BufSpec *b = &t->bufs[id];
    return b->kind != BUF_UNUSED && b->kind != BUF_BITMASK && b->len_dyn_idx < 0 && b->typenum == typenum;
}

static int
fused_program_is_sound(const Tape *t, const TapeOp *op, const BufSpec *out)
{
    const FusedProgSpec *fp = &t->fused_progs[op->fused_prog_idx];
    if (out->len_dyn_idx >= 0 || (out->typenum != NPY_DOUBLE && out->typenum != NPY_FLOAT)) {
        return 0;
    }
    for (int j = 0; j < fp->n_arrays; j++) {
        if (!fused_operand_is_sound(t, fp->array_bufs[j], out->typenum)) {
            return 0;
        }
    }
    for (int j = 0; j < fp->n_scalars; j++) {
        int slot = fp->scalar_slots[j];
        switch (fp->scalar_kinds[j]) {
        case FUSED_SCALAR_CONST:
            break;
        case FUSED_SCALAR_SLOT:
            if (slot < 0 || slot >= t->n_scalars) return 0;
            break;
        case FUSED_SCALAR_ARRAY:
            if (!fused_operand_is_sound(t, slot, out->typenum)) return 0;
            break;
        default:
            return 0;
        }
    }
    return 1;
}

/* 1 if the tape may write to `b`: an input array is written through the copy that makes a call
 * transactional, and only an input marked as mutated has one. */
static int
buf_is_writable(const Tape *t, const BufSpec *b)
{
    const BufSpec *root = &t->bufs[b->root];
    return root->kind != BUF_INPUT || root->mutated;
}

static int
scalar_loop_is_sound(const Tape *t, const TapeOp *op)
{
    const FlapProgram *p = &t->flaps[op->flap_index];
    for (int r = 0; r < p->n_regs; r++) {
        if (p->reg_slots[r] >= t->n_scalars) {
            return 0;
        }
    }
    for (int s = 0; s < p->n_steps; s++) {
        const FlapStep *st = &p->steps[s];
        if (st->src0_reg >= p->n_regs || st->src1_reg >= p->n_regs) {
            return 0;
        }
        if (st->kind != FLAP_STORE && (st->dst_reg < 0 || st->dst_reg >= p->n_regs)) {
            return 0;
        }
        if (st->kind != FLAP_LOAD && st->kind != FLAP_STORE) {
            continue;
        }
        const BufSpec *b = &t->bufs[st->buf_id];
        if (b->kind == BUF_UNUSED || b->kind == BUF_BITMASK || b->typenum != NPY_DOUBLE || b->len_dyn_idx >= 0 ||
            (st->kind == FLAP_STORE && !buf_is_writable(t, b))) {
            return 0;
        }
        for (int k = 0; k < st->nterms; k++) {
            if (st->term_slots[k] < 0 || st->term_slots[k] >= t->n_dyn_ints) {
                return 0;
            }
        }
    }
    return 1;
}

/* Check the parts of `op` that its opcode does not decide, and note what kind of slot it writes. */
static int
op_slots_are_sound(const Tape *t, TapeOp *op)
{
    unsigned int bitmasks = bitmask_operands(op->opcode);
    for (int j = 0; j < MAX_FUSED_VECS; j++) {
        int id = op->in_bufs[j];
        if (id < -1 || id >= t->n_bufs) {
            return 0;
        }
        if (id >= 0 && (t->bufs[id].kind == BUF_UNUSED ||
                        (t->bufs[id].kind == BUF_BITMASK) != ((bitmasks >> j) & 1U))) {
            return 0;
        }
    }
    if (op->in_scalar0 >= t->n_scalars || op->in_scalar1 >= t->n_scalars || op->in_scalar2 >= t->n_scalars) {
        return 0;
    }
    int out = op_output_kind(op);
    op->writes_buf = (out == OUT_BUFFER);
    if (out == OUT_SCALAR) {
        return op->out_buf >= 0 && op->out_buf < t->n_scalars;
    }
    if (out != OUT_BUFFER) {
        return 1;
    }
    if (op->out_buf < 0 || op->out_buf >= t->n_bufs) {
        return 0;
    }
    const BufSpec *b = &t->bufs[op->out_buf];
    return b->kind != BUF_UNUSED && (b->kind == BUF_BITMASK) == ((bitmasks & OUT_IS_BITMASK) != 0) &&
           buf_is_writable(t, b);
}

static int
temporal_stencil_is_sound(const Tape *t, const TapeOp *op)
{
    if (op->temporal_idx < 0 || op->temporal_idx >= t->n_temporal_stencils) {
        return 0;
    }
    const TemporalStencilSpec *ts = &t->temporal_stencils[op->temporal_idx];
    if (ts->count_dyn_idx < -1 || ts->count_dyn_idx >= t->n_dyn_ints) {
        return 0;
    }
    for (int s = 0; s < ts->n_states; s++) {
        int bid = ts->states[s].buf_id;
        if (bid < 0 || bid >= t->n_bufs || t->bufs[bid].kind == BUF_BITMASK ||
            !buf_is_writable(t, &t->bufs[bid])) {
            return 0;
        }
        int pbid = ts->states[s].ping_buf_id;
        if (pbid >= 0 && (pbid >= t->n_bufs || t->bufs[pbid].kind == BUF_BITMASK ||
                          !buf_is_writable(t, &t->bufs[pbid]))) {
            return 0;
        }
    }
    if (ts->rotate_ping_buf >= 0 &&
        (ts->rotate_ping_buf >= t->n_bufs || t->bufs[ts->rotate_ping_buf].kind == BUF_BITMASK ||
         !buf_is_writable(t, &t->bufs[ts->rotate_ping_buf]))) {
        return 0;
    }
    for (int c = 0; c < ts->n_consts; c++) {
        int bid = ts->consts[c].buf_id;
        if (bid < 0 || bid >= t->n_bufs || t->bufs[bid].kind == BUF_BITMASK) {
            return 0;
        }
    }
    for (int si = 0; si < ts->n_steps; si++) {
        const TemporalStepSpec *st = &ts->steps[si];
        if (st->kind != TSTEP_FUSED) {
            continue;
        }
        for (int j = 0; j < st->n_scalars; j++) {
            int sk = st->scalar_kinds[j];
            int slot = st->scalar_slots[j];
            if (sk == 1) {
                if (slot < 0 || slot >= t->n_scalars) {
                    return 0;
                }
            } else if (sk == 2) {
                if (slot < 0 || slot >= t->n_bufs || t->bufs[slot].kind == BUF_BITMASK) {
                    return 0;
                }
            }
        }
    }
    for (int bi = 0; bi < ts->n_boundaries; bi++) {
        int s0 = ts->boundaries[bi].in_scalar0;
        if (s0 >= 0 && s0 >= t->n_scalars) {
            return 0;
        }
    }
    return 1;
}

/* 1 if `op`, at position `pc`, stays inside its buffers and reads them in their own type. */
static int
op_is_sound(const Tape *t, TapeOp *op, int pc)
{
    if (!op_slots_are_sound(t, op)) {
        return 0;
    }
    const BufSpec *in[MAX_FUSED_VECS];
    for (int j = 0; j < MAX_FUSED_VECS; j++) {
        in[j] = op->in_bufs[j] >= 0 ? &t->bufs[op->in_bufs[j]] : NULL;
    }
    const BufSpec *out = op->writes_buf ? &t->bufs[op->out_buf] : NULL;
    npy_intp total;

    switch (op->opcode) {
    case OP_MATMUL:
        return in[0] != NULL && in[1] != NULL && matmul_is_sound(op, in[0], in[1], out);
    case OP_UFUNC_UNARY:
    case OP_UFUNC_BINARY:
    case OP_UFUNC_TERNARY: {
        if (op->fast_kind == FAST_CLIP_INPLACE_F64) {
            return holds_row(out, NPY_DOUBLE, op->n) && op->in_scalar0 < 0 && op->in_scalar1 < 0;
        }
        int nin = op->opcode == OP_UFUNC_UNARY ? 1 : (op->opcode == OP_UFUNC_BINARY ? 2 : 3);
        if (nin == 1 && in[0] == NULL) {
            return 0;
        }
        for (int j = 0; j < nin; j++) {
            if (!elementwise_input_is_sound(t, op, j, op->in_typenums[j], out)) {
                return 0;
            }
        }
        return out->typenum == op->out_typenum;
    }
    case OP_WHERE:
        return in[0] != NULL && out->typenum == op->out_typenum &&
               elementwise_input_is_sound(t, op, 0, NPY_BOOL, out) &&
               elementwise_input_is_sound(t, op, 1, op->out_typenum, out) &&
               elementwise_input_is_sound(t, op, 2, op->out_typenum, out);
    case OP_UFUNC_SCALAR:
        return op->subop == 1 || op->subop == 2;
    case OP_REDUCE:
        return reduce_is_sound(t, op, in[0], out);
    case OP_ARGMIN:
        return argmin_is_sound(op, in[0], out);
    case OP_COPY:
        return in[0]->typenum == out->typenum && in[0]->len_dyn_idx == out->len_dyn_idx &&
               (op->fast_kind != FAST_GENERIC || broadcasts_to(in[0], out));
    case OP_CAST:
        return in[0] != NULL && in[0]->typenum == op->in_typenums[0] && out->typenum == op->out_typenum &&
               in[0]->len_dyn_idx == out->len_dyn_idx && in[0]->nelems == out->nelems &&
               (buf_is_c_contiguous(out) || same_shape(in[0], out));
    case OP_CONST_BYTES:
        return op->const_bytes != NULL && out->len_dyn_idx < 0 &&
               PyBytes_GET_SIZE(op->const_bytes) == (Py_ssize_t)(out->nelems * dtype_itemsize(out->typenum));
    case OP_BUF_TO_SCALAR:
        return in[0] != NULL && in[0]->nelems >= 1 && in[0]->len_dyn_idx < 0;
    case OP_GET_ELEM:
        return elem_op_is_sound(t, op, in[0]);
    case OP_SET_ELEM:
        return elem_op_is_sound(t, op, out);
    case OP_TAKE_AXIS:
        return in[0] != NULL && in[1] != NULL && take_is_sound(op, in[0], in[1], out);
    case OP_GATHER_2D:
        return gather_is_sound(t, op, in[0], out);
    case OP_SCATTER:
        return in[0] != NULL && scatter_is_sound(t, op, in[0], out);
    case OP_SCATTER_2D:
        return scatter_2d_is_sound(t, op->in_bufs[0], op->in_bufs[1], op->in_bufs[2], out);
    case OP_BM_SCATTER_2D:
        return scatter_2d_is_sound(t, op->in_bufs[1], op->in_bufs[2], op->in_bufs[3], out);
    case OP_MASK_ASSIGN:
        return in[0] != NULL && mask_assign_is_sound(op, in[0], out);
    case OP_CHECK_COUNT:
        return holds_row(in[0], NPY_INT64, in[0]->nelems);
    case OP_SET_DYN_CONST:
        return op->dyn_idx >= 0 && op->dyn_idx < t->n_dyn_ints;
    case OP_LOOP_BEGIN:
        return op->dyn_idx >= 0 && op->dyn_idx < t->n_dyn_ints && op->k > pc && op->k < t->n_ops &&
               t->ops[op->k].opcode == OP_LOOP_END && t->ops[op->k].k == pc &&
               t->ops[op->k].dyn_idx == op->dyn_idx;
    case OP_LOOP_END:
        return op->k >= 0 && op->k < pc && t->ops[op->k].opcode == OP_LOOP_BEGIN && t->ops[op->k].k == pc;
    case OP_LOOP_BREAK_IF_ZERO:
        return op->k > pc;
    case OP_FUSED_ELEM:
        return (out->typenum == NPY_DOUBLE || out->typenum == NPY_FLOAT) && holds_row(out, out->typenum, op->n) &&
               fused_row_is_sound(t, op, out->typenum, MAX_FUSED_VECS, MAX_FUSED_SCALARS);
    case OP_FUSED_REDUCE:
        return fused_row_is_sound(t, op, NPY_DOUBLE, 2, 1);
    case OP_FUSED_PROGRAM:
        return fused_program_is_sound(t, op, out);
    case OP_FUSED_SCALAR_LOOP:
        return scalar_loop_is_sound(t, op);
    case OP_TEMPORAL_STENCIL:
        return temporal_stencil_is_sound(t, op);
    case OP_OUTER_ADD_K1:
        return in[0] != NULL && in[1] != NULL && op->n >= 0 && op->m >= 0 &&
               !__builtin_mul_overflow(op->n, op->m, &total) && holds_row(out, NPY_DOUBLE, total) &&
               holds_row(in[0], NPY_DOUBLE, op->n) && holds_row(in[1], NPY_DOUBLE, op->m);
    case OP_FILL:
    case OP_ROTATE:
    case OP_DYN_TO_SCALAR:
    case OP_COPY_DYN:
        return 1;
    case OP_MGRID_2D:
        return out->len_dyn_idx < 0;
    case OP_BM_WHERE:
        /* bm_where reads one value per element of the mask, so nothing broadcasts here. */
        for (int j = 1; j <= 2; j++) {
            if (in[j] != NULL && (in[j]->typenum != out->typenum || in[j]->len_dyn_idx != in[0]->len_dyn_idx ||
                                  !same_shape(in[j], out))) {
                return 0;
            }
        }
        return out->len_dyn_idx == in[0]->len_dyn_idx && in[0]->ndim == out->ndim && same_shape(in[0], out);
    case OP_BM_MASKFILL:
        if (op->subop == BM_VAL_FULL) {
            return in[1]->typenum == out->typenum && in[1]->len_dyn_idx == in[0]->len_dyn_idx &&
                   same_shape(in[1], out);
        }
        /* The compressed values are counted against the mask on every call. */
        return op->subop != BM_VAL_COMPRESSED || in[1]->typenum == out->typenum;
    case OP_BM_PACK:
    case OP_BM_UNPACK:
    case OP_BM_CMP_SCALAR:
    case OP_BM_CMP_ARRAY:
    case OP_BM_CMP_RANGE:
    case OP_BM_UNARY_PRED:
    case OP_BM_BINOP:
    case OP_BM_NOT:
    case OP_BM_REDUCE:
    case OP_BM_NONZERO:
    case OP_BM_COMPRESS:
        /* The parser checked the capacities, and the kernels compare the active lengths. */
        return 1;
    default:
        return 0;
    }
}

/* Find the root of view `i`, decide whether it moves, and check that a view that does not move
 * lies inside its root. A view that moves is checked against the same limits on every move. */
static int
view_is_sound(Tape *t, int i)
{
    BufSpec *b = &t->bufs[i];
    if (b->parent < 0 || b->parent >= i) {
        return 0;
    }
    const BufSpec *parent = &t->bufs[b->parent];
    /* The active length of a dynamic buffer can be less than what a view of it covers. */
    if (parent->kind == BUF_UNUSED || parent->kind == BUF_BITMASK || parent->len_dyn_idx >= 0) {
        return 0;
    }
    b->root = parent->root;
    b->is_dynamic = parent->is_dynamic || b->dyn_nterms > 0;
    npy_intp lo, hi, root_lo, root_hi;
    buf_byte_extent(b, &lo, &hi);
    buf_byte_extent(&t->bufs[b->root], &root_lo, &root_hi);
    b->root_offset_lo = root_lo - lo;
    b->root_offset_hi = root_hi - hi;
    for (int k = 0; k < b->dyn_nterms; k++) {
        if (b->dyn_slots[k] < 0 || b->dyn_slots[k] >= t->n_dyn_ints) {
            return 0;
        }
    }
    if (b->is_dynamic || b->nelems <= 0) {
        return 1;
    }
    npy_intp off = 0;
    for (int cur = i; t->bufs[cur].kind == BUF_VIEW; cur = t->bufs[cur].parent) {
        off += t->bufs[cur].offset;
    }
    return off >= b->root_offset_lo && off <= b->root_offset_hi;
}

static int
bufs_are_sound(Tape *t)
{
    t->dyn_views = (int *)calloc((size_t)(t->n_bufs ? t->n_bufs : 1), sizeof(int));
    if (t->dyn_views == NULL) {
        return 0;
    }
    for (int i = 0; i < t->n_bufs; i++) {
        BufSpec *b = &t->bufs[i];
        b->root = i;
        if (b->kind == BUF_VIEW) {
            if (!view_is_sound(t, i)) {
                return 0;
            }
            if (b->is_dynamic) {
                t->dyn_views[t->n_dyn_views++] = i;
                for (int cur = i; t->bufs[cur].kind == BUF_VIEW; cur = t->bufs[cur].parent) {
                    for (int k = 0; k < t->bufs[cur].dyn_nterms; k++) {
                        t->dyn_moves_views[t->bufs[cur].dyn_slots[k]] = 1;
                    }
                }
            }
        } else if (b->kind == BUF_SCRATCH) {
            npy_intp lo, hi;
            buf_byte_extent(b, &lo, &hi);
            if (lo < 0 || (size_t)hi > b->nbytes) {
                return 0;
            }
        } else if (b->kind == BUF_OUTPUT || b->kind == BUF_LARGE_SCRATCH) {
            /* These are NumPy arrays of nelems elements: any axis order fits, a gap does not. */
            if (!buf_is_dense(b)) {
                return 0;
            }
            b->custom_strides = !strides_are_c_order(b);
        } else if (b->kind != BUF_INPUT && b->kind != BUF_BITMASK && b->kind != BUF_UNUSED) {
            return 0;
        }
    }
    return 1;
}

/* The fast path of a dictionary input reads a borrowed pointer while the dictionary has the version
 * seen at registration. The pointer comes from the trace, and the dictionary can have changed
 * between the two: give up the fast path then. */
static int
drop_stale_dict_cache(Tape *t, InputSpec *in)
{
    if (in->dict_fast_idx >= t->n_inputs) {
        return 0;
    }
    const InputSpec *head = &t->inputs[in->dict_fast_idx];
    if (head->kind != IN_DICT_FAST || head->arg_idx != in->arg_idx) {
        return 0;
    }
    if (head->cached_dict == NULL || !PyDict_Check(head->cached_dict)) {
        in->dict_fast_idx = -1;
        return 1;
    }
    PyObject *cached = in->kind == IN_DICT_ARRAY ? (PyObject *)in->cached_arr : in->cached_lazy_obj;
    PyObject *cur = PyDict_GetItemWithError(head->cached_dict, in->key);
    if (cur == NULL && PyErr_Occurred()) {
        PyErr_Clear();
    }
    if (cur == NULL || cur != cached) {
        in->dict_fast_idx = -1;
    }
    return 1;
}

/* Check the inputs against the buffers they fill, and derive the flags that each array must have. */
static int
inputs_are_sound(Tape *t, const PyCodeObject *code)
{
    for (int i = 0; i < t->n_inputs; i++) {
        InputSpec *in = &t->inputs[i];
        int from_globals = in->kind == IN_GLOBAL_ARRAY || in->kind == IN_GLOBAL_LAZY_ARRAY;
        if (!from_globals && (in->arg_idx < 0 || in->arg_idx >= code->co_argcount)) {
            return 0;
        }
        if (in->kind == IN_INT_LIST) {
            if (in->list_len < 0 || in->dyn_offset < 0 || in->list_len > t->n_dyn_ints - in->dyn_offset) {
                return 0;
            }
            continue;
        }
        int in_dict = in->kind == IN_DICT_ARRAY || in->kind == IN_DICT_LAZY_ARRAY;
        if (in->kind != IN_ARG_ARRAY && in->kind != IN_LAZY_ARRAY && !in_dict && !from_globals) {
            continue;
        }
        if ((in_dict || from_globals) && in->key == NULL) {
            return 0;
        }
        if (in->buf_id < 0 || in->buf_id >= t->n_bufs) {
            return 0;
        }
        BufSpec *b = &t->bufs[in->buf_id];
        if (b->kind != BUF_INPUT || b->typenum != in->typenum || b->ndim != in->ndim ||
            memcmp(b->dims, in->dims, (size_t)in->ndim * sizeof(npy_intp)) != 0 ||
            memcmp(b->strides, in->strides, (size_t)in->ndim * sizeof(npy_intp)) != 0) {
            return 0;
        }
        b->is_bound = 1;
        if (in_dict && in->dict_fast_idx >= 0 && !drop_stale_dict_cache(t, in)) {
            return 0;
        }
        in->required_flags = NPY_ARRAY_ALIGNED | (b->mutated ? NPY_ARRAY_WRITEABLE : 0);
        /* NumPy warns when such an array is written, so leave the write to NumPy. */
        in->forbidden_flags = b->mutated ? REPLAY_ARRAY_WARN_ON_WRITE : 0;
    }
    for (int i = 0; i < t->n_bufs; i++) {
        /* Without an input the engine would use a null pointer. */
        if (t->bufs[i].kind == BUF_INPUT && !t->bufs[i].is_bound) {
            return 0;
        }
    }
    return 1;
}

static int
rets_are_sound(const Tape *t)
{
    if (t->ret_root < 0 || t->ret_root >= t->n_rets) {
        return 0;
    }
    for (int i = 0; i < t->n_rets; i++) {
        const RetNode *r = &t->rets[i];
        switch (r->kind) {
        case RET_ARRAY: {
            if (r->slot < 0 || r->slot >= t->n_bufs) {
                return 0;
            }
            int kind = t->bufs[r->slot].kind;
            if (kind != BUF_OUTPUT && kind != BUF_LARGE_SCRATCH && kind != BUF_SCRATCH) {
                return 0;
            }
            break;
        }
        case RET_INPUT_ARRAY:
        case RET_VIEW:
            if (r->slot < 0 || r->slot >= t->n_bufs || t->bufs[r->slot].kind == BUF_UNUSED) {
                return 0;
            }
            break;
        case RET_FLOAT:
        case RET_NP_FLOAT64:
        case RET_NP_SCALAR:
            if (r->slot < 0 || r->slot >= t->n_scalars) {
                return 0;
            }
            break;
        case RET_DYN_INT:
            if (r->slot < 0 || r->slot >= t->n_dyn_ints) {
                return 0;
            }
            break;
        case RET_CONST:
            break;
        case RET_TUPLE:
        case RET_LIST:
        case RET_DICT:
            for (int j = 0; j < r->n_children; j++) {
                if (r->children[j] < 0 || r->children[j] >= t->n_rets || r->children[j] == i) {
                    return 0;
                }
            }
            break;
        default:
            return 0;
        }
    }
    return 1;
}

/* 1 if no call can make the tape read or write outside its buffers, or in the wrong type. Also
 * fills the fields that the engine derives from the specification. */
static int
tape_is_sound(Tape *t, const PyCodeObject *code)
{
    if (!bufs_are_sound(t) || !inputs_are_sound(t, code)) {
        return 0;
    }
    for (int i = 0; i < t->n_ops; i++) {
        if (!op_is_sound(t, &t->ops[i], i)) {
            return 0;
        }
    }
    return rets_are_sound(t);
}

/* Fill the guards of a dictionary that are compared by identity.
 *
 * `list` holds `(name, object)` pairs, where Py_NotImplemented means that the name must be absent.
 * Returns 0 when it has another form or memory runs out; the tape then frees what was filled. */
static int
parse_name_guards(PyObject *list, NameGuard **out, int *out_n)
{
    if (!PyList_Check(list)) {
        return 0;
    }
    Py_ssize_t n = PyList_GET_SIZE(list);
    *out = (NameGuard *)calloc((size_t)(n ? n : 1), sizeof(NameGuard));
    if (*out == NULL) {
        return 0;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *pair = PyList_GET_ITEM(list, i);
        if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair) != 2 ||
            !PyUnicode_CheckExact(PyTuple_GET_ITEM(pair, 0))) {
            return 0;
        }
        PyObject *obj = PyTuple_GET_ITEM(pair, 1);
        (*out)[i].key = Py_NewRef(PyTuple_GET_ITEM(pair, 0));
        (*out)[i].obj = (obj == Py_NotImplemented) ? NULL : Py_NewRef(obj);
        *out_n = (int)i + 1;
    }
    return 1;
}

/* Fill the guard of a function that the traced call ran a copy of, from the tuple
 * `(name, code, defaults or None, keyword defaults or None)`. */
static int
parse_helper_guard(GlobalGuard *g, PyObject *row)
{
    PyObject *key, *code, *defaults, *kwdefaults;
    if (!PyTuple_Check(row) || !PyArg_ParseTuple(row, "O!O!OO", &PyUnicode_Type, &key, &PyCode_Type, &code,
                                                &defaults, &kwdefaults)) {
        return 0;
    }
    g->kind = GG_HELPER;
    g->key = Py_NewRef(key);
    g->helper_code = PyWeakref_NewRef(code, NULL);
    if (defaults != Py_None) {
        g->helper_defaults = Py_NewRef(defaults);
    }
    if (kwdefaults != Py_None) {
        if (!PyDict_CheckExact(kwdefaults)) {
            return 0;
        }
        g->helper_kwdefaults = Py_NewRef(kwdefaults);
    }
    /* Without a key, the same code object is the only one that matches. */
    g->helper_key = replay_code_key_build((PyCodeObject *)code);
    return g->helper_code != NULL;
}

/* Fill the guard of a global that must refer to the same value, or be absent. */
static int
parse_value_guard(Tape *t, GlobalGuard *g, PyObject *pair)
{
    if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair) != 2) {
        return 0;
    }
    PyObject *v = PyTuple_GET_ITEM(pair, 1);
    g->key = Py_NewRef(PyTuple_GET_ITEM(pair, 0));
    if (v == Py_NotImplemented) {
        g->kind = GG_ABSENT;
        return 1;
    }
    if (!replay_is_immutable_primitive(v, 0)) {
        g->obj = PyWeakref_NewRef(v, NULL);
        if (g->obj != NULL) {
            g->kind = GG_WEAKREF;
            return 1;
        }
        PyErr_Clear();
        t->cacheable = 0;
    }
    g->kind = GG_EXACT_REF;
    g->obj = Py_NewRef(v);
    return 1;
}

/* Fill the guards of the globals. The specification has three lists: the functions that the traced
 * call ran a copy of, the values it read, and the names whose object it did not look at. A missing
 * list is an empty one. Returns 0 when one has another form or memory runs out. */
static int
parse_global_guards(Tape *t, PyObject *spec)
{
    PyObject *helpers = PyDict_GetItemString(spec, "helper_guards");
    PyObject *values = PyDict_GetItemString(spec, "global_guards");
    PyObject *bound = PyDict_GetItemString(spec, "bound_guards");
    if ((helpers != NULL && !PyList_Check(helpers)) || (values != NULL && !PyList_Check(values)) ||
        (bound != NULL && !PyList_Check(bound))) {
        return 0;
    }
    Py_ssize_t n_helpers = helpers != NULL ? PyList_GET_SIZE(helpers) : 0;
    Py_ssize_t n_values = values != NULL ? PyList_GET_SIZE(values) : 0;
    Py_ssize_t total = n_helpers + n_values + (bound != NULL ? PyList_GET_SIZE(bound) : 0);
    t->global_guards = (GlobalGuard *)calloc((size_t)(total ? total : 1), sizeof(GlobalGuard));
    if (t->global_guards == NULL) {
        return 0;
    }
    for (Py_ssize_t i = 0; i < total; i++) {
        GlobalGuard *g = &t->global_guards[i];
        t->n_global_guards = (int)i + 1;
        if (i < n_helpers) {
            t->n_helper_guards = (int)i + 1;
            if (!parse_helper_guard(g, PyList_GET_ITEM(helpers, i))) {
                return 0;
            }
        } else if (i < n_helpers + n_values) {
            if (!parse_value_guard(t, g, PyList_GET_ITEM(values, i - n_helpers))) {
                return 0;
            }
        } else {
            g->kind = GG_BOUND;
            g->key = Py_NewRef(PyList_GET_ITEM(bound, i - n_helpers - n_values));
        }
    }
    return 1;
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
    /* The guards come from the time of the trace and the dictionaries can have changed since, so
     * store versions that do not match: the first call then compares every guard. */
    t->globals_ver = t->globals_wd->ver - 1;
    t->expected_globals = f_globals;
    if (!parse_global_guards(t, spec)) goto fail;
    t->builtins_ver = t->builtins_wd->ver;
    t->expected_builtins = f_builtins;
    PyObject *bg = PyDict_GetItemString(spec, "builtin_guards");
    if (bg != NULL && bg != Py_None) {
        t->has_builtin_guards = 1;
        t->builtins_ver = t->builtins_wd->ver - 1;
        if (!parse_name_guards(bg, &t->builtin_guards, &t->n_builtin_guards)) goto fail;
    }
    PyObject *ng = PyDict_GetItemString(spec, "numpy_guards");
    if (ng != NULL && ng != Py_None && PyObject_IsTrue(ng) == 1) {
        if (!parse_name_guards(ng, &t->numpy_guards, &t->n_numpy_guards)) goto fail;
        t->numpy_wd = replay_watch_dict_acquire(PyDict_GetItemString(spec, "numpy"));
        if (t->numpy_wd == NULL) goto fail;
        t->numpy_ver = t->numpy_wd->ver - 1;
    }
    PyObject *silent = PyDict_GetItemString(spec, "silent_flags");
    if (silent != NULL) t->silent_flags = (unsigned int)PyLong_AsLong(silent);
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
        t->dyn_moves_views = (unsigned char *)calloc((size_t)t->n_dyn_ints, 1);
        if (t->dyn_ints == NULL || t->dyn_moves_views == NULL) goto oom;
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
        if (!typenum_is_supported(bs->typenum)) goto fail;
        npy_intp ne = 1;
        for (int d = 0; d < bs->ndim; d++) {
            if (bs->dims[d] < 0 || __builtin_mul_overflow(ne, bs->dims[d], &ne)) goto fail;
        }
        bs->nelems = ne;
        size_t esz = (size_t)dtype_itemsize(bs->typenum);
        if ((size_t)ne > (size_t)NPY_MAX_INTP / esz) goto fail;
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
        if ((tmp_kind = PyDict_GetItemString(b, "written_whole")) != NULL) bs->written_whole = PyObject_IsTrue(tmp_kind);
        if ((tmp_kind = PyDict_GetItemString(b, "len_dyn_idx")) != NULL && tmp_kind != Py_None) {
            int ldi = (int)PyLong_AsLong(tmp_kind);
            if (PyErr_Occurred() || ldi < -1 || ldi >= t->n_dyn_ints) goto fail;
            if (ldi >= 0 && (bs->ndim != 1 || (bs->kind != BUF_BITMASK && !buf_is_c_contiguous(bs)))) goto fail;
            bs->len_dyn_idx = ldi;
        }
        if (bs->kind == BUF_INPUT && bs->mutated && bs->nelems > 0 && !buf_is_c_contiguous(bs)) {
            npy_intp min_off = 0, max_off = 0;
            buf_byte_extent(bs, &min_off, &max_off);
            size_t span = (size_t)(max_off - min_off);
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
        in->same_object = Py_XNewRef(PyDict_GetItemString(d, "same_object"));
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
            PyObject *keys = PyDict_GetItemString(d, "dict_keys");
            if (keys == NULL || !PyTuple_CheckExact(keys)) goto fail;
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(keys); j++) {
                if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(keys, j))) goto fail;
            }
            in->key = Py_NewRef(keys);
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
            PyObject *max_obj = PyDict_GetItemString(d, "max_val");
            in->max_int = (max_obj != NULL && max_obj != Py_None)
                ? (int64_t)PyLong_AsLongLong(max_obj) : INT64_MAX;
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
        if ((tmp = PyDict_GetItemString(o, "raises_no_flag")) != NULL) op->raises_no_flag = PyObject_IsTrue(tmp);
        if ((tmp = PyDict_GetItemString(o, "runs_matter")) != NULL) op->runs_matter = PyObject_IsTrue(tmp);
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
            /* Only the loop for one column and one row can keep the sign of a zero. */
            if (op->subop != MATMUL_PLUS_ZERO && op->fast_kind != FAST_MATMUL_K1_F64) goto fail;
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
                               bufs_are_one_row(ib, ob)) {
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
                               op->out_typenum == NPY_DOUBLE && ob->typenum == NPY_DOUBLE &&
                               !buf_is_c_contiguous(ob)) {
                        /* An output in another axis order: only whole arrays of that same order. */
                        int row0 = b0 == NULL || (b0->typenum == NPY_DOUBLE && bufs_are_one_row(b0, ob));
                        int row1 = b1 == NULL || (b1->typenum == NPY_DOUBLE && bufs_are_one_row(b1, ob));
                        if (ob->nelems > 0 && row0 && row1 && (b0 != NULL || b1 != NULL)) {
                            op->n = ob->nelems;
                            op->fast_kind = b0 == NULL ? FAST_BIN_F64_SCALAR_L
                                : (b1 == NULL ? FAST_BIN_F64_SCALAR_R : FAST_BIN_F64_CONTIG);
                            op->subop = b0 == NULL ? BCAST_SCALAR_L : (b1 == NULL ? BCAST_SCALAR_R : BCAST_CONTIG);
                        }
                    } else if (op->in_typenums[0] == NPY_DOUBLE &&
                               op->in_typenums[1] == NPY_DOUBLE &&
                               op->out_typenum == NPY_DOUBLE) {
                        if (b0 != NULL && b1 != NULL &&
                            b0->typenum == NPY_DOUBLE && b1->typenum == NPY_DOUBLE &&
                            buf_is_c_contiguous(b0) && buf_is_c_contiguous(b1)) {
                            if (op->subop == BCAST_CONTIG &&
                                ob->nelems > 0 &&
                                b0->nelems == ob->nelems && b1->nelems == ob->nelems) {
                                op->n = ob->nelems;
                                op->fast_kind = FAST_BIN_F64_CONTIG;
                            } else if (op->runs_matter) {
                                /* Left to NumPy's iterator. */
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
                int all_mask = (in0->ndim >= 0 && in0->ndim < 31) ? ((1 << in0->ndim) - 1) : 0;
                int last_mask = (in0->ndim > 0 && in0->ndim < 31) ? (1 << (in0->ndim - 1)) : 0;
                if (no_extra && !(flags & RED_FLAG_KEEPDIMS) &&
                    op->subop == RED_SUM && op->in_typenums[0] == NPY_DOUBLE &&
                    op->out_typenum == NPY_DOUBLE && in0->ndim == 2 &&
                    buf_is_c_contiguous(in0) && buf_is_c_contiguous(outb) &&
                    /* NumPy drops an axis of length 1 and then adds a single column pairwise. */
                    ((op->n == 1 && in0->dims[1] > 1) || op->n == 2)) {
                    op->fast_kind = (op->n == 1) ? FAST_RED_SUM_AXIS0_F64 : FAST_RED_SUM_AXIS1_F64;
                    op->n = in0->dims[0];
                    op->k = in0->dims[1];
                } else if (no_extra && op->subop != RED_MAX && op->subop != RED_MIN &&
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
            if (fp->target_dyn < 0 || fp->target_dyn >= t->n_dyn_ints) goto fail;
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
    if (!tape_is_sound(t, (PyCodeObject *)code_obj)) goto fail;
    replay_g_stats.tapes_compiled++;
    replay_g_stats.tape_ops += (uint64_t)t->n_ops;
    /* Freeing an evicted tape can run destructors, so the lists come first. */
    replay_tape_frees_hold();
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
    entry->tapes[entry->n_tapes++] = t;
    if (t->cacheable) {
        replay_cache_insert((PyCodeObject *)code_obj, t);
    }
    replay_tape_frees_release();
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
