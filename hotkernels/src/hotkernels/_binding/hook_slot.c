// Type-slot hook: the `argmax` and `argmin` functions a NumPy type holds,
// and its `argsort` function for the stable kind, which np.lexsort calls
// (below, after the argmax slots).
//
// NumPy keeps, per element type, a table of C functions (PyArray_ArrFuncs).
// Every route to argmax ends in its `argmax` entry: `np.argmax(x)`,
// `x.argmax()`, `axis=` (one call per row or column) and `np.nanargmax`.
// The function and method hooks take some of these before NumPy does: calls
// without an axis on a contiguous array, and `axis=1` on a C-ordered matrix
// (hk_try_argext_rows).
// NumPy calls it with a contiguous, native-order run of `n` elements, having
// copied the data first if the array was laid out any other way, so the hook
// needs no checks of its own.
#include "binding.h"

// The fewest elements the kernels take (their specs' min_n). NumPy raises on
// an empty array before it calls the slot, so this only guards a caller that
// does not. Every longer run goes to the kernel: without the interpreter lock
// (see below) the kernel was faster than NumPy's own loop at every length
// timed from Python, 4 to 256 elements (1.2x to 2.9x on the Apple M1 Pro,
// `np.argmax(m, axis=0)` on columns of that length). It used to leave runs
// under 128 elements to NumPy, when taking the lock cost about 40 ns a call.
#define HK_SLOT_MIN_N 1

// One hooked slot.
typedef struct {
    // NumPy type number of the element type whose table is changed.
    int type_num;
    // True for the `argmax` entry, false for `argmin`.
    bool is_max;
    // The binding's function for this slot.
    PyArray_ArgFunc *wrapper;
    // NumPy's own function, kept while the hook is applied.
    PyArray_ArgFunc *original;
} hk_slot;

static hk_slot slots[4];

// A row is counted here only when no method hook is waiting for the call it
// belongs to (hk_argext_mark): `axis=` makes NumPy call the slot once per row,
// and the method hook then counts the whole Python call once.
//
// NumPy releases the interpreter lock around argmax, and the kernel runs
// without it, as NumPy's own loop does. Both kernels of each architecture
// bound their second look at the array (issue 56): if another thread writes
// it during the call, the result is still an index inside it and nothing
// outside it is read. The counters are atomic and hk_argext_mark belongs to
// the calling thread (binding.h), so neither needs the lock either.
#define HK_SLOT_FUNCTION(function, index, kernel, kernel_id, c_type, operation)        \
    static int function(void *data, npy_intp n, npy_intp *result, void *array) {       \
        if (n < HK_SLOT_MIN_N) {                                                       \
            if (!hk_argext_mark.active) hk_pass(operation);                            \
            return slots[index].original(data, n, result, array);                      \
        }                                                                              \
        *result = (npy_intp)kernel((const c_type *)data, (size_t)n);                   \
        if (hk_argext_mark.active) {                                                   \
            hk_argext_mark.taken = true;                                               \
            hk_argext_mark.slot_kernel = kernel_id;                                         \
        } else {                                                                       \
            hk_take(kernel_id);                                                        \
        }                                                                              \
        return 0;                                                                      \
    }

HK_SLOT_FUNCTION(slot_argmax_f32, 0, argmax_f32, HK_ARGMAX_F32, float, HK_OP_ARGMAX)
HK_SLOT_FUNCTION(slot_argmax_f64, 1, argmax_f64, HK_ARGMAX_F64, double, HK_OP_ARGMAX)
HK_SLOT_FUNCTION(slot_argmin_f32, 2, argmin_f32, HK_ARGMIN_F32, float, HK_OP_ARGMIN)
HK_SLOT_FUNCTION(slot_argmin_f64, 3, argmin_f64, HK_ARGMIN_F64, double, HK_OP_ARGMIN)

static hk_slot slots[4] = {
    {NPY_FLOAT, true, slot_argmax_f32, NULL},
    {NPY_DOUBLE, true, slot_argmax_f64, NULL},
    {NPY_FLOAT, false, slot_argmin_f32, NULL},
    {NPY_DOUBLE, false, slot_argmin_f64, NULL},
};

// Return the address of the table entry slot `index` replaces. The table
// belongs to the element type and lives as long as NumPy does.
static PyArray_ArgFunc **slot_entry(int index) {
    PyArray_Descr *descr = PyArray_DescrFromType(slots[index].type_num);
    PyArray_ArrFuncs *functions = PyDataType_GetArrFuncs(descr);
    Py_DECREF(descr);
    return slots[index].is_max ? &functions->argmax : &functions->argmin;
}

// Point the slot at the binding. See hk_hook.apply.
static int slot_apply(int index) {
    PyArray_ArgFunc **entry = slot_entry(index);
    if (*entry == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "the NumPy type has no function in this slot");
        return -1;
    }
    slots[index].original = *entry;
    *entry = slots[index].wrapper;
    return 0;
}

// Put NumPy's function back. See hk_hook.remove.
static int slot_remove(int index) {
    PyArray_ArgFunc **entry = slot_entry(index);
    if (*entry != slots[index].wrapper) return 0;
    *entry = slots[index].original;
    return 1;
}

// ------------------------------------------------------------ argsort slots
//
// The same table holds, per element type, an `argsort` function for each sort
// kind. NumPy 2.5 sorts through method objects of its own and reads the
// stable kind's entry in one place only: np.lexsort, once for each key,
// last key last (see docs/sort-design.md). It hands the function the key's
// elements, `n` contiguous, aligned and in native byte order (copied first
// when the key was not), and an array of `n` indices that the function sorts
// stably by the elements they point at. For the first key the indices are
// 0, 1, 2, ...; for every later one they are the order the keys before it
// left. hk_lexsort_key does that with the argsort kernels.
//
// NumPy 2.3 also reads the entry for every stable argsort, so there the hook
// takes the stable argsorts the method hook does not (along an axis of a
// matrix, for example), and counts them here.
//
// np.lexsort releases the interpreter lock around the sorts for these types,
// and the function runs without it. A key that is not taken goes to NumPy's
// own function, counted as left to NumPy once per key, as the kernel is
// counted once per key it sorts by.

// One hooked argsort slot.
typedef struct {
    // NumPy type number of the element type whose table is changed.
    int type_num;
    // The binding's function for this slot.
    PyArray_ArgSortFunc *wrapper;
    // NumPy's own function, kept while the hook is applied.
    PyArray_ArgSortFunc *original;
} hk_argsort_slot;

static hk_argsort_slot argsort_slots[8];

#define HK_ARGSORT_SLOT_FUNCTION(function, index, keys, kernel_id)                       \
    static int function(void *v, npy_intp *tosort, npy_intp n, void *array) {           \
        if (!hk_lexsort_key(keys, v, tosort, n)) {                                       \
            hk_pass(HK_OP_LEXSORT);                                                      \
            return argsort_slots[index].original(v, tosort, n, array);                   \
        }                                                                                \
        hk_take(kernel_id);                                                              \
        return 0;                                                                        \
    }

HK_ARGSORT_SLOT_FUNCTION(slot_argsort_f64, 0, HK_KEYS_F64, HK_LEXSORT_F64)
HK_ARGSORT_SLOT_FUNCTION(slot_argsort_long, 1, HK_KEYS_I64, HK_LEXSORT_I64)
HK_ARGSORT_SLOT_FUNCTION(slot_argsort_ulong, 2, HK_KEYS_U64, HK_LEXSORT_U64)
HK_ARGSORT_SLOT_FUNCTION(slot_argsort_longlong, 3, HK_KEYS_I64, HK_LEXSORT_I64)
HK_ARGSORT_SLOT_FUNCTION(slot_argsort_ulonglong, 4, HK_KEYS_U64, HK_LEXSORT_U64)
HK_ARGSORT_SLOT_FUNCTION(slot_argsort_f32, 5, HK_KEYS_F32, HK_LEXSORT_F32)
HK_ARGSORT_SLOT_FUNCTION(slot_argsort_i32, 6, HK_KEYS_I32, HK_LEXSORT_I32)
HK_ARGSORT_SLOT_FUNCTION(slot_argsort_u32, 7, HK_KEYS_U32, HK_LEXSORT_U32)

// C's `long` and `long long` are two NumPy types, each with its own table;
// both are 64 bits on the platforms the binding is built for.
_Static_assert(NPY_SIZEOF_LONG == 8 && NPY_SIZEOF_LONGLONG == 8, "the argsort kernels sort 64-bit integers");
_Static_assert(NPY_SIZEOF_INT == 4, "the 32-bit argsort kernels sort 32-bit integers");

static hk_argsort_slot argsort_slots[8] = {
    {NPY_DOUBLE, slot_argsort_f64, NULL},
    {NPY_LONG, slot_argsort_long, NULL},
    {NPY_ULONG, slot_argsort_ulong, NULL},
    {NPY_LONGLONG, slot_argsort_longlong, NULL},
    {NPY_ULONGLONG, slot_argsort_ulonglong, NULL},
    {NPY_FLOAT, slot_argsort_f32, NULL},
    {NPY_INT, slot_argsort_i32, NULL},
    {NPY_UINT, slot_argsort_u32, NULL},
};

// Return the address of the stable kind's argsort entry for argsort slot `index`.
static PyArray_ArgSortFunc **argsort_slot_entry(int index) {
    PyArray_Descr *descr = PyArray_DescrFromType(argsort_slots[index].type_num);
    PyArray_ArrFuncs *functions = PyDataType_GetArrFuncs(descr);
    Py_DECREF(descr);
    return &functions->argsort[NPY_STABLESORT];
}

// Point the argsort slot at the binding. See hk_hook.apply.
static int argsort_slot_apply(int index) {
    PyArray_ArgSortFunc **entry = argsort_slot_entry(index);
    if (*entry == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "the NumPy type has no stable argsort function");
        return -1;
    }
    argsort_slots[index].original = *entry;
    *entry = argsort_slots[index].wrapper;
    return 0;
}

// Put NumPy's argsort function back. See hk_hook.remove.
static int argsort_slot_remove(int index) {
    PyArray_ArgSortFunc **entry = argsort_slot_entry(index);
    if (*entry != argsort_slots[index].wrapper) return 0;
    *entry = argsort_slots[index].original;
    return 1;
}

hk_hook hk_slot_hooks[] = {
    {"slot.argmax.f32", slot_apply, slot_remove, 0, false},
    {"slot.argmax.f64", slot_apply, slot_remove, 1, false},
    {"slot.argmin.f32", slot_apply, slot_remove, 2, false},
    {"slot.argmin.f64", slot_apply, slot_remove, 3, false},
    {"slot.argsort.f64", argsort_slot_apply, argsort_slot_remove, 0, false},
    {"slot.argsort.i64", argsort_slot_apply, argsort_slot_remove, 1, false},
    {"slot.argsort.u64", argsort_slot_apply, argsort_slot_remove, 2, false},
    {"slot.argsort.longlong", argsort_slot_apply, argsort_slot_remove, 3, false},
    {"slot.argsort.ulonglong", argsort_slot_apply, argsort_slot_remove, 4, false},
    {"slot.argsort.f32", argsort_slot_apply, argsort_slot_remove, 5, false},
    {"slot.argsort.i32", argsort_slot_apply, argsort_slot_remove, 6, false},
    {"slot.argsort.u32", argsort_slot_apply, argsort_slot_remove, 7, false},
    {NULL, NULL, NULL, 0, false},
};
