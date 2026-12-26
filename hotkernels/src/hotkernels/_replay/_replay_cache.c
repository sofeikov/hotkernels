/* Canonical PyCodeObject key serialization, guard matching, and bounded LRU
 * code-content cache for cross-code-object and repeated-exec PEP 523 replay.
 */
#include "_replay_internal.h"

/* ------------------------------------------------------------------------- */
/* Canonical byte-buffer builder                                             */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    int err;
} KeyBuf;

static void
kb_init(KeyBuf *kb)
{
    kb->data = NULL;
    kb->len = 0;
    kb->cap = 0;
    kb->err = 0;
}

static void
kb_free(KeyBuf *kb)
{
    free(kb->data);
    kb->data = NULL;
    kb->len = 0;
    kb->cap = 0;
}

static void
kb_write(KeyBuf *kb, const void *src, size_t n)
{
    if (kb->err || n == 0) {
        return;
    }
    if (n > (size_t)MAX_CODE_KEY_BYTES || kb->len > (size_t)MAX_CODE_KEY_BYTES - n) {
        kb->err = 1;
        return;
    }
    if (kb->len + n > kb->cap) {
        size_t new_cap = kb->cap ? kb->cap : 512;
        while (new_cap < kb->len + n) {
            if (new_cap >= (size_t)MAX_CODE_KEY_BYTES) {
                new_cap = (size_t)MAX_CODE_KEY_BYTES;
                break;
            }
            new_cap *= 2;
        }
        uint8_t *p = (uint8_t *)realloc(kb->data, new_cap);
        if (p == NULL) {
            kb->err = 1;
            return;
        }
        kb->data = p;
        kb->cap = new_cap;
    }
    memcpy(kb->data + kb->len, src, n);
    kb->len += n;
}

static void
kb_u8(KeyBuf *kb, uint8_t v)
{
    kb_write(kb, &v, sizeof(v));
}

static void
kb_u32(KeyBuf *kb, uint32_t v)
{
    kb_write(kb, &v, sizeof(v));
}

static void
kb_i32(KeyBuf *kb, int32_t v)
{
    kb_write(kb, &v, sizeof(v));
}

static void
kb_i64(KeyBuf *kb, int64_t v)
{
    kb_write(kb, &v, sizeof(v));
}

static void
kb_bytes(KeyBuf *kb, const void *src, size_t n)
{
    if (n > UINT32_MAX) {
        kb->err = 1;
        return;
    }
    kb_u32(kb, (uint32_t)n);
    kb_write(kb, src, n);
}

static void
kb_str(KeyBuf *kb, PyObject *s)
{
    if (kb->err) {
        return;
    }
    if (s == NULL || !PyUnicode_Check(s)) {
        kb->err = 1;
        return;
    }
    Py_ssize_t sz = 0;
    const char *utf8 = PyUnicode_AsUTF8AndSize(s, &sz);
    if (utf8 == NULL || sz < 0) {
        PyErr_Clear();
        kb->err = 1;
        return;
    }
    kb_bytes(kb, utf8, (size_t)sz);
}

static void
kb_str_tuple(KeyBuf *kb, PyObject *tup)
{
    if (kb->err) {
        return;
    }
    if (tup == NULL || !PyTuple_Check(tup)) {
        kb->err = 1;
        return;
    }
    Py_ssize_t n = PyTuple_GET_SIZE(tup);
    if (n < 0 || n > UINT32_MAX) {
        kb->err = 1;
        return;
    }
    kb_u32(kb, (uint32_t)n);
    for (Py_ssize_t i = 0; i < n && !kb->err; i++) {
        kb_str(kb, PyTuple_GET_ITEM(tup, i));
    }
}

typedef struct {
    uint8_t *data;
    size_t len;
} FrozenSlice;

static int
cmp_frozen_slice(const void *pa, const void *pb)
{
    const FrozenSlice *a = (const FrozenSlice *)pa;
    const FrozenSlice *b = (const FrozenSlice *)pb;
    size_t m = a->len < b->len ? a->len : b->len;
    int c = m > 0 ? memcmp(a->data, b->data, m) : 0;
    if (c != 0) {
        return c;
    }
    if (a->len < b->len) return -1;
    if (a->len > b->len) return 1;
    return 0;
}

static void kb_code(KeyBuf *kb, PyCodeObject *code, int depth);

static void
kb_const(KeyBuf *kb, PyObject *obj, int depth)
{
    if (kb->err || obj == NULL || depth > MAX_CODE_KEY_DEPTH) {
        kb->err = 1;
        return;
    }
    if (obj == Py_None) {
        kb_u8(kb, 'N');
        return;
    }
    if (obj == Py_Ellipsis) {
        kb_u8(kb, 'E');
        return;
    }
    if (PyBool_Check(obj)) {
        kb_u8(kb, 'B');
        kb_u8(kb, (uint8_t)(obj == Py_True ? 1 : 0));
        return;
    }
    if (PyLong_CheckExact(obj)) {
        int overflow = 0;
        long long iv = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (!overflow) {
            kb_u8(kb, 'I');
            kb_i64(kb, (int64_t)iv);
            return;
        }
        PyObject *s = PyObject_Str(obj);
        if (s == NULL) {
            PyErr_Clear();
            kb->err = 1;
            return;
        }
        kb_u8(kb, 'L');
        kb_str(kb, s);
        Py_DECREF(s);
        return;
    }
    if (PyFloat_CheckExact(obj)) {
        double dv = PyFloat_AS_DOUBLE(obj);
        uint64_t bits = 0;
        if (dv != dv) {
            kb->err = 1; /* `x in (nan,)` depends on which NaN object it is */
            return;
        }
        memcpy(&bits, &dv, sizeof(bits));
        kb_u8(kb, 'F');
        kb_write(kb, &bits, sizeof(bits));
        return;
    }
    if (PyComplex_CheckExact(obj)) {
        Py_complex zv = ((PyComplexObject *)obj)->cval;
        uint64_t bits[2] = {0, 0};
        if (zv.real != zv.real || zv.imag != zv.imag) {
            kb->err = 1;
            return;
        }
        memcpy(&bits[0], &zv.real, sizeof(bits[0]));
        memcpy(&bits[1], &zv.imag, sizeof(bits[1]));
        kb_u8(kb, 'C');
        kb_write(kb, bits, sizeof(bits));
        return;
    }
    if (PyUnicode_CheckExact(obj)) {
        kb_u8(kb, 'S');
        kb_str(kb, obj);
        return;
    }
    if (PyBytes_CheckExact(obj)) {
        kb_u8(kb, 'Y');
        kb_bytes(kb, PyBytes_AS_STRING(obj), (size_t)PyBytes_GET_SIZE(obj));
        return;
    }
    if (PyTuple_CheckExact(obj)) {
        Py_ssize_t n = PyTuple_GET_SIZE(obj);
        if (n < 0 || n > UINT32_MAX) {
            kb->err = 1;
            return;
        }
        kb_u8(kb, 'T');
        kb_u32(kb, (uint32_t)n);
        for (Py_ssize_t i = 0; i < n && !kb->err; i++) {
            kb_const(kb, PyTuple_GET_ITEM(obj, i), depth + 1);
        }
        return;
    }
    if (PyFrozenSet_CheckExact(obj)) {
        Py_ssize_t n = PySet_GET_SIZE(obj);
        if (n < 0 || n > UINT32_MAX) {
            kb->err = 1;
            return;
        }
        kb_u8(kb, 'Z');
        kb_u32(kb, (uint32_t)n);
        if (n == 0) {
            return;
        }
        FrozenSlice *slices = (FrozenSlice *)calloc((size_t)n, sizeof(FrozenSlice));
        if (slices == NULL) {
            kb->err = 1;
            return;
        }
        PyObject *iter = PyObject_GetIter(obj);
        if (iter == NULL) {
            PyErr_Clear();
            free(slices);
            kb->err = 1;
            return;
        }
        Py_ssize_t count = 0;
        PyObject *item;
        while ((item = PyIter_Next(iter)) != NULL) {
            if (count >= n) {
                Py_DECREF(item);
                kb->err = 1;
                break;
            }
            KeyBuf sub;
            kb_init(&sub);
            kb_const(&sub, item, depth + 1);
            Py_DECREF(item);
            if (sub.err) {
                kb_free(&sub);
                kb->err = 1;
                break;
            }
            slices[count].data = sub.data;
            slices[count].len = sub.len;
            count++;
        }
        if (PyErr_Occurred()) {
            PyErr_Clear();
            kb->err = 1;
        }
        Py_DECREF(iter);
        if (!kb->err && count == n) {
            qsort(slices, (size_t)count, sizeof(FrozenSlice), cmp_frozen_slice);
            for (Py_ssize_t i = 0; i < count && !kb->err; i++) {
                kb_bytes(kb, slices[i].data, slices[i].len);
            }
        } else {
            kb->err = 1;
        }
        for (Py_ssize_t i = 0; i < count; i++) {
            free(slices[i].data);
        }
        free(slices);
        return;
    }
    if (PyCode_Check(obj)) {
        kb_u8(kb, 'K');
        kb_code(kb, (PyCodeObject *)obj, depth + 1);
        return;
    }
    kb->err = 1;
}

static void
kb_code(KeyBuf *kb, PyCodeObject *code, int depth)
{
    if (kb->err || code == NULL || depth > MAX_CODE_KEY_DEPTH) {
        kb->err = 1;
        return;
    }
    kb_i32(kb, (int32_t)code->co_argcount);
    kb_i32(kb, (int32_t)code->co_posonlyargcount);
    kb_i32(kb, (int32_t)code->co_kwonlyargcount);
    kb_i32(kb, (int32_t)code->co_flags);
    kb_str(kb, code->co_name);
    kb_str(kb, code->co_qualname);

    /* Unspecialized canonical bytecode (never co_code_adaptive). */
    PyObject *bytecode = PyCode_GetCode(code);
    if (bytecode == NULL || !PyBytes_Check(bytecode)) {
        Py_XDECREF(bytecode);
        if (PyErr_Occurred()) PyErr_Clear();
        kb->err = 1;
        return;
    }
    kb_bytes(kb, PyBytes_AS_STRING(bytecode), (size_t)PyBytes_GET_SIZE(bytecode));
    Py_DECREF(bytecode);

    kb_str_tuple(kb, code->co_names);

    PyObject *varnames = PyCode_GetVarnames(code);
    kb_str_tuple(kb, varnames);
    Py_XDECREF(varnames);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        kb->err = 1;
    }

    PyObject *cellvars = PyCode_GetCellvars(code);
    kb_str_tuple(kb, cellvars);
    Py_XDECREF(cellvars);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        kb->err = 1;
    }

    PyObject *freevars = PyCode_GetFreevars(code);
    kb_str_tuple(kb, freevars);
    Py_XDECREF(freevars);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        kb->err = 1;
    }

    if (code->co_exceptiontable != NULL && PyBytes_Check(code->co_exceptiontable)) {
        kb_bytes(kb, PyBytes_AS_STRING(code->co_exceptiontable),
                 (size_t)PyBytes_GET_SIZE(code->co_exceptiontable));
    } else {
        kb_u32(kb, 0);
    }

    PyObject *consts = code->co_consts;
    if (consts == NULL || !PyTuple_Check(consts)) {
        kb->err = 1;
        return;
    }
    Py_ssize_t nconsts = PyTuple_GET_SIZE(consts);
    if (nconsts < 0 || nconsts > UINT32_MAX) {
        kb->err = 1;
        return;
    }
    kb_u32(kb, (uint32_t)nconsts);
    for (Py_ssize_t i = 0; i < nconsts && !kb->err; i++) {
        kb_const(kb, PyTuple_GET_ITEM(consts, i), depth + 1);
    }
}

CodeKey *
replay_code_key_build(PyCodeObject *code)
{
    if (code == NULL) {
        return NULL;
    }
    KeyBuf kb;
    kb_init(&kb);
    kb_code(&kb, code, 0);
    if (kb.err || kb.data == NULL || kb.len == 0) {
        kb_free(&kb);
        return NULL;
    }
    CodeKey *ck = (CodeKey *)malloc(sizeof(CodeKey));
    if (ck == NULL) {
        kb_free(&kb);
        return NULL;
    }
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < kb.len; i++) {
        h ^= (uint64_t)kb.data[i];
        h *= 1099511628211ULL;
    }
    ck->data = kb.data;
    ck->len = kb.len;
    ck->hash = h;
    return ck;
}

void
replay_code_key_free(CodeKey *k)
{
    if (k == NULL) {
        return;
    }
    free(k->data);
    free(k);
}

int
replay_code_key_equal(const CodeKey *a, const CodeKey *b)
{
    if (a == NULL || b == NULL) {
        return 0;
    }
    if (a == b) {
        return 1;
    }
    if (a->hash != b->hash || a->len != b->len) {
        return 0;
    }
    return memcmp(a->data, b->data, a->len) == 0;
}

/* ------------------------------------------------------------------------- */
/* Primitive value comparison and helper snapshot validation                 */
/* ------------------------------------------------------------------------- */

int
replay_is_immutable_primitive(PyObject *obj, int depth)
{
    if (obj == NULL || depth > 4) {
        return 0;
    }
    if (obj == Py_None || PyBool_Check(obj)) {
        return 1;
    }
    if (PyLong_CheckExact(obj) || PyFloat_CheckExact(obj) ||
        PyComplex_CheckExact(obj) || PyUnicode_CheckExact(obj) ||
        PyBytes_CheckExact(obj)) {
        return 1;
    }
    if (PyTuple_CheckExact(obj)) {
        Py_ssize_t n = PyTuple_GET_SIZE(obj);
        for (Py_ssize_t i = 0; i < n; i++) {
            if (!replay_is_immutable_primitive(PyTuple_GET_ITEM(obj, i), depth + 1)) {
                return 0;
            }
        }
        return 1;
    }
    return 0;
}

/* 1 if no program can tell the two values apart. A NaN equals only itself, the same object, since
 * `in` and the comparison of containers test identity before equality. */
int
replay_primitive_equal(PyObject *a, PyObject *b, int depth)
{
    if (a == b) {
        return 1;
    }
    if (a == NULL || b == NULL || depth > 4 || Py_TYPE(a) != Py_TYPE(b)) {
        return 0;
    }
    if (a == Py_None || PyBool_Check(a)) {
        return a == b;
    }
    if (PyLong_CheckExact(a)) {
        int rc = PyObject_RichCompareBool(a, b, Py_EQ);
        if (rc < 0) {
            PyErr_Clear();
            return 0;
        }
        return rc;
    }
    if (PyFloat_CheckExact(a)) {
        double da = PyFloat_AS_DOUBLE(a);
        double db = PyFloat_AS_DOUBLE(b);
        uint64_t ba = 0, bb = 0;
        memcpy(&ba, &da, sizeof(ba));
        memcpy(&bb, &db, sizeof(bb));
        return ba == bb && da == da;
    }
    if (PyComplex_CheckExact(a)) {
        Py_complex za = ((PyComplexObject *)a)->cval;
        Py_complex zb = ((PyComplexObject *)b)->cval;
        uint64_t ba[2] = {0, 0}, bb[2] = {0, 0};
        memcpy(&ba[0], &za.real, sizeof(ba[0]));
        memcpy(&ba[1], &za.imag, sizeof(ba[1]));
        memcpy(&bb[0], &zb.real, sizeof(bb[0]));
        memcpy(&bb[1], &zb.imag, sizeof(bb[1]));
        return ba[0] == bb[0] && ba[1] == bb[1] && za.real == za.real && za.imag == za.imag;
    }
    if (PyUnicode_CheckExact(a)) {
        if (PyUnicode_GET_LENGTH(a) != PyUnicode_GET_LENGTH(b)) {
            return 0;
        }
        int rc = PyUnicode_Compare(a, b);
        if (rc == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return 0;
        }
        return rc == 0;
    }
    if (PyBytes_CheckExact(a)) {
        Py_ssize_t na = PyBytes_GET_SIZE(a);
        if (na != PyBytes_GET_SIZE(b)) {
            return 0;
        }
        return na == 0 || memcmp(PyBytes_AS_STRING(a), PyBytes_AS_STRING(b), (size_t)na) == 0;
    }
    if (PyTuple_CheckExact(a)) {
        Py_ssize_t n = PyTuple_GET_SIZE(a);
        if (n != PyTuple_GET_SIZE(b)) {
            return 0;
        }
        for (Py_ssize_t i = 0; i < n; i++) {
            if (!replay_primitive_equal(PyTuple_GET_ITEM(a, i), PyTuple_GET_ITEM(b, i), depth + 1)) {
                return 0;
            }
        }
        return 1;
    }
    return 0;
}

/* 1 if the function `cur` does what the traced one did. The traced call could only call it, so its
 * identity and its attributes do not matter. */
int
replay_helper_snapshot_matches(const GlobalGuard *g, PyObject *cur, PyObject *f_globals)
{
    if (g == NULL || cur == NULL || !PyFunction_Check(cur)) {
        return 0;
    }
    if (PyFunction_GetClosure(cur) != NULL || PyFunction_GetGlobals(cur) != f_globals) {
        return 0;
    }
    PyObject *defs = PyFunction_GetDefaults(cur);
    if ((defs == NULL) != (g->helper_defaults == NULL)) {
        return 0;
    }
    if (defs != NULL && !replay_primitive_equal(defs, g->helper_defaults, 0)) {
        return 0;
    }
    PyObject *kwdefs = PyFunction_GetKwDefaults(cur);
    if ((kwdefs == NULL) != (g->helper_kwdefaults == NULL)) {
        return 0;
    }
    if (kwdefs != NULL) {
        if (!PyDict_CheckExact(kwdefs) ||
            PyDict_GET_SIZE(kwdefs) != PyDict_GET_SIZE(g->helper_kwdefaults)) {
            return 0;
        }
        Py_ssize_t pos = 0;
        PyObject *k = NULL, *expected_v = NULL;
        while (PyDict_Next(g->helper_kwdefaults, &pos, &k, &expected_v)) {
            PyObject *actual_v = PyDict_GetItemWithError(kwdefs, k);
            if (actual_v == NULL) {
                if (PyErr_Occurred()) PyErr_Clear();
                return 0;
            }
            if (!replay_primitive_equal(actual_v, expected_v, 0)) {
                return 0;
            }
        }
    }
    PyCodeObject *cur_code = (PyCodeObject *)PyFunction_GetCode(cur);
    if (weakref_target(g->helper_code) == (PyObject *)cur_code) {
        return 1;
    }
    if (g->helper_key == NULL) {
        return 0;
    }
    CodeKey *cur_key = replay_code_key_build(cur_code);
    if (cur_key == NULL) {
        return 0;
    }
    int same = replay_code_key_equal(cur_key, g->helper_key);
    replay_code_key_free(cur_key);
    return same;
}

/* Remember the function that passed `replay_helper_snapshot_matches`. 0 if that is impossible. */
int
replay_helper_note_seen(GlobalGuard *g, PyObject *cur)
{
    PyFunctionObject *fn = (PyFunctionObject *)cur;
    PyObject *code = PyWeakref_NewRef(fn->func_code, NULL);
    if (code == NULL) {
        PyErr_Clear();
        return 0;
    }
    WatchedDict *kwdefaults = NULL;
    if (fn->func_kwdefaults != NULL) {
        kwdefaults = replay_watch_dict_acquire(fn->func_kwdefaults);
        if (kwdefaults == NULL) {
            Py_DECREF(code);
            return 0;
        }
    }
    replay_watched_dict_decref(g->seen_kwdefaults);
    g->seen_func = fn;
    g->seen_kwdefaults = kwdefaults;
    g->seen_kwdefaults_ver = kwdefaults != NULL ? kwdefaults->ver : 0;
    Py_XSETREF(g->seen_code, code);
    Py_XSETREF(g->seen_defaults, Py_XNewRef(fn->func_defaults));
    return 1;
}

/* 1 if the helper still does what it did. Assigning its code or its defaults, or changing its keyword
 * defaults, leaves the globals dictionary as it was, so each call asks this. Four comparisons when
 * nothing changed. The caller has checked the version of the globals. */
int
replay_helper_is_as_seen(GlobalGuard *g, PyObject *f_globals)
{
    PyFunctionObject *fn = g->seen_func;
    WatchedDict *kwd = g->seen_kwdefaults;
    if (fn->func_code == weakref_target(g->seen_code) && fn->func_defaults == g->seen_defaults &&
        (kwd == NULL ? fn->func_kwdefaults == NULL
                     : kwd->alive && kwd->dict == fn->func_kwdefaults && kwd->ver == g->seen_kwdefaults_ver)) {
        return 1;
    }
    return replay_helper_snapshot_matches(g, (PyObject *)fn, f_globals) && replay_helper_note_seen(g, (PyObject *)fn);
}

/* ------------------------------------------------------------------------- */
/* Bounded LRU code-content cache                                            */
/* ------------------------------------------------------------------------- */

typedef struct {
    CodeKey *key;
    int n_tapes;
    Tape *tapes[MAX_TAPES];
    uint64_t last_used;
} CodeCacheEntry;

static CodeCacheEntry code_cache[CODE_CACHE_MAX_ENTRIES];
static size_t code_cache_count = 0;
static uint64_t code_cache_clock = 0;

size_t
replay_cache_size(void)
{
    return code_cache_count;
}

static void
cache_entry_drop_at(size_t idx)
{
    CodeCacheEntry *ce = &code_cache[idx];
    replay_code_key_free(ce->key);
    for (int i = 0; i < ce->n_tapes; i++) {
        replay_tape_decref(ce->tapes[i]);
    }
    code_cache[idx] = code_cache[--code_cache_count];
    memset(&code_cache[code_cache_count], 0, sizeof(CodeCacheEntry));
}

static int
cache_entry_all_dead(const CodeCacheEntry *ce)
{
    for (int i = 0; i < ce->n_tapes; i++) {
        if (!replay_tape_is_dead(ce->tapes[i])) {
            return 0;
        }
    }
    return 1;
}

/* Store `t` under the code key `ck`, which this function takes over. The caller holds tape frees. */
static void
cache_insert_key(CodeKey *ck, Tape *t)
{
    for (size_t i = 0; i < code_cache_count; i++) {
        CodeCacheEntry *ce = &code_cache[i];
        if (replay_code_key_equal(ce->key, ck)) {
            replay_code_key_free(ck);
            for (int j = 0; j < ce->n_tapes; j++) {
                if (ce->tapes[j] == t) {
                    ce->last_used = ++code_cache_clock;
                    return;
                }
            }
            if (ce->n_tapes >= MAX_TAPES) {
                int evict = 0;
                for (int j = 0; j < ce->n_tapes; j++) {
                    if (replay_tape_is_dead(ce->tapes[j])) {
                        evict = j;
                        break;
                    }
                }
                replay_tape_decref(ce->tapes[evict]);
                for (int j = evict; j < ce->n_tapes - 1; j++) {
                    ce->tapes[j] = ce->tapes[j + 1];
                }
                ce->n_tapes--;
            }
            replay_tape_incref(t);
            ce->tapes[ce->n_tapes++] = t;
            ce->last_used = ++code_cache_clock;
            return;
        }
    }

    if (code_cache_count >= CODE_CACHE_MAX_ENTRIES) {
        size_t victim = 0;
        int victim_dead = cache_entry_all_dead(&code_cache[0]);
        for (size_t i = 1; i < code_cache_count; i++) {
            int dead = cache_entry_all_dead(&code_cache[i]);
            if (dead && !victim_dead) {
                victim = i;
                victim_dead = 1;
            } else if (dead == victim_dead && code_cache[i].last_used < code_cache[victim].last_used) {
                victim = i;
            }
        }
        cache_entry_drop_at(victim);
    }

    CodeCacheEntry *slot = &code_cache[code_cache_count++];
    slot->key = ck;
    slot->n_tapes = 1;
    replay_tape_incref(t);
    slot->tapes[0] = t;
    slot->last_used = ++code_cache_clock;
}

void
replay_cache_insert(PyCodeObject *code, Tape *t)
{
    if (t == NULL || !t->cacheable || code == NULL) {
        return;
    }
    PyObject *fv = PyCode_GetFreevars(code);
    if (fv == NULL || !PyTuple_Check(fv) || PyTuple_GET_SIZE(fv) > 0) {
        Py_XDECREF(fv);
        if (PyErr_Occurred()) PyErr_Clear();
        return;
    }
    Py_DECREF(fv);

    CodeKey *ck = replay_code_key_build(code);
    if (ck == NULL) {
        return;
    }
    /* Freeing an evicted tape can run destructors that use this cache. */
    replay_tape_frees_hold();
    cache_insert_key(ck, t);
    replay_tape_frees_release();
}

int
replay_cache_attach(PyCodeObject *code, CodeEntry *entry)
{
    if (code_cache_count == 0 || code == NULL || entry == NULL) {
        return 0;
    }
    PyObject *fv = PyCode_GetFreevars(code);
    if (fv == NULL || !PyTuple_Check(fv) || PyTuple_GET_SIZE(fv) > 0) {
        Py_XDECREF(fv);
        if (PyErr_Occurred()) PyErr_Clear();
        return 0;
    }
    Py_DECREF(fv);

    CodeKey *ck = replay_code_key_build(code);
    if (ck == NULL) {
        return 0;
    }

    size_t found = code_cache_count;
    for (size_t i = 0; i < code_cache_count; i++) {
        if (replay_code_key_equal(code_cache[i].key, ck)) {
            found = i;
            break;
        }
    }
    replay_code_key_free(ck);
    if (found == code_cache_count) {
        return 0;
    }

    /* Freeing a dead tape can run destructors that use this cache, or that free `entry`'s tapes. */
    replay_tape_frees_hold();
    CodeCacheEntry *ce = &code_cache[found];
    int live = 0;
    for (int i = 0; i < ce->n_tapes; i++) {
        if (replay_tape_is_dead(ce->tapes[i])) {
            replay_tape_decref(ce->tapes[i]);
            ce->tapes[i] = NULL;
        } else {
            ce->tapes[live++] = ce->tapes[i];
        }
    }
    ce->n_tapes = live;
    if (live == 0) {
        cache_entry_drop_at(found);
        replay_tape_frees_release();
        return 0;
    }

    int attached = 0;
    for (int i = 0; i < ce->n_tapes && entry->n_tapes < MAX_TAPES; i++) {
        Tape *t = ce->tapes[i];
        int dup = 0;
        for (int j = 0; j < entry->n_tapes; j++) {
            if (entry->tapes[j] == t) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            replay_tape_incref(t);
            entry->tapes[entry->n_tapes++] = t;
            attached++;
        }
    }
    if (attached > 0) {
        ce->last_used = ++code_cache_clock;
    }
    replay_tape_frees_release();
    return attached;
}

void
replay_cache_clear(void)
{
    replay_tape_frees_hold();
    while (code_cache_count > 0) {
        cache_entry_drop_at(code_cache_count - 1);
    }
    code_cache_clock = 0;
    replay_tape_frees_release();
}
