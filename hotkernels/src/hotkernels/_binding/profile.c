// What the binding records for hotkernels.profile(): why it left each call to
// NumPy, and what each call the profiler watches came to. See
// docs/profile-design.md.
//
// A hook that declines a call returns through HK_DECLINE (binding.h), which,
// while a profile runs, calls hk_note_decline with the place of the condition
// in the source. The places are kept in a short trail of the calling thread.
// When the hook then counts the call, as taken by a kernel (hk_take) or left
// to NumPy (hk_pass), the trail ends:
//
// - A call left to NumPy is added to a table of the process, one entry per
//   operation and trail with a count, which `profile_passes()` returns. It
//   covers every hooked call, the ones Python cannot see as calls too:
//   `x[mask]`, `a + b`.
// - Either outcome, with its trail, is given to every call the profiler
//   watches on this thread that has had none yet. The profiler opens such a
//   call before it is made (`profile_mark()`) and closes it when it returns
//   (`profile_outcome()`), which gives the first outcome since it opened: the
//   hook the call itself reached, ahead of any that NumPy reached while
//   serving it.
//
// A hook that hands a call on to NumPy's own code (hk_pass_through), where a
// ufunc loop's hook may still take it, sets its trail aside until NumPy
// returns, and counts the call as left only if no hook further in counted it.
//
// None of this runs when no profile does: the hooks test `hk_profiling` and
// go on.
#include "binding.h"

// Places a trail keeps: the last ones before the call was counted, which are
// the conditions that decided it. A hook that tries two kernels in turn
// declines twice or more; four holds the two declines of each of two tries.
#define TRAIL_LENGTH 4

// One place in the binding's source: a file's name and a line.
typedef struct {
    // The file's name without its directory. A string literal of the hook's
    // file, so it lives as long as the module.
    const char *file;
    int line;
} hk_site;

// A call's places, in the order they were met.
typedef struct {
    // Places held, up to TRAIL_LENGTH.
    int length;
    hk_site sites[TRAIL_LENGTH];
} hk_trail;

// Watched calls open at once on one thread: a call inside a call happens
// only where NumPy calls back into Python code that calls NumPy again. Deeper
// ones are not given outcomes.
#define WATCHED_DEPTH 32
// Calls handed on to NumPy's code at once on one thread (hk_pass_through):
// one, unless NumPy calls back into Python code that calls NumPy again.
// Deeper ones are left with no places but the count's.
#define HANDED_ON_DEPTH 8
// Entries of the table of calls left to NumPy: one per operation and trail a
// program reaches, with room to spare. A pass that finds the table full is
// counted in `overflow` instead.
#define PASS_TABLE_SIZE 1024

// What a watched call came to.
typedef struct {
    // Whether a hook has counted a call since it opened.
    bool counted;
    // True when a kernel took it, false when it was left to NumPy.
    bool taken;
    // The kernel (hk_kernel) when taken, else the operation (hk_operation).
    int id;
    // The places it declined at, before it was counted.
    hk_trail trail;
} hk_outcome;

// What one thread has recorded.
typedef struct {
    // The places of the call under way. Once full, a new place pushes out
    // the oldest: `noted` counts every place, and the last TRAIL_LENGTH are
    // at noted % TRAIL_LENGTH onwards.
    hk_site ring[TRAIL_LENGTH];
    unsigned noted;
    // Watched calls open, and the outcomes of the first WATCHED_DEPTH, the
    // innermost last.
    int open;
    hk_outcome watched[WATCHED_DEPTH];
    // Calls counted on the thread, taken or left, while a profile runs: a
    // hook that handed a call on learns from it whether one further in
    // counted the call.
    uint64_t outcomes;
    // Calls handed on to NumPy's code and not yet back (hk_pass_through),
    // and the trails of the first HANDED_ON_DEPTH, set aside until they are.
    int handed_on;
    hk_trail set_aside[HANDED_ON_DEPTH];
} hk_thread_record;

// One entry of the table of calls left to NumPy.
typedef struct {
    // Whether the entry is in use.
    bool used;
    // The operation the calls were of.
    hk_operation op;
    // Where they declined.
    hk_trail trail;
    // How many calls.
    uint64_t calls;
} hk_pass_entry;

_Atomic bool hk_profiling = false;

static _Thread_local hk_thread_record thread_record;

// The table, and the lock that guards it. Hooks reach hk_pass with and
// without the interpreter lock, so the table has a lock of its own: a spin
// lock, held for the few instructions of one update.
static hk_pass_entry pass_table[PASS_TABLE_SIZE];
static uint64_t pass_overflow;
static atomic_flag pass_lock = ATOMIC_FLAG_INIT;

// Return a file name without its directory, for a compiler without __FILE_NAME__.
static const char *base_name(const char *file) {
    const char *slash = strrchr(file, '/');
    return slash == NULL ? file : slash + 1;
}

void hk_note_decline(const char *file, int line) {
    hk_thread_record *record = &thread_record;
    record->ring[record->noted % TRAIL_LENGTH] = (hk_site){base_name(file), line};
    record->noted++;
}

void hk_note_leave(const char *file, int line) {
    if (thread_record.handed_on > 0) hk_note_decline(file, line);
}

// Take the places of the call under way off the thread, oldest first, and start a new trail.
static hk_trail end_trail(hk_thread_record *record) {
    hk_trail trail = {0};
    const unsigned kept = record->noted < TRAIL_LENGTH ? record->noted : TRAIL_LENGTH;
    for (unsigned i = 0; i < kept; i++) {
        trail.sites[i] = record->ring[(record->noted - kept + i) % TRAIL_LENGTH];
    }
    trail.length = (int)kept;
    record->noted = 0;
    return trail;
}

// Give an outcome to every watched call open on the thread that has none yet.
static void give_outcome(hk_thread_record *record, bool taken, int id, const hk_trail *trail) {
    const int depth = record->open < WATCHED_DEPTH ? record->open : WATCHED_DEPTH;
    for (int i = depth - 1; i >= 0 && !record->watched[i].counted; i--) {
        record->watched[i] = (hk_outcome){true, taken, id, *trail};
    }
}

static bool same_trail(const hk_trail *a, const hk_trail *b) {
    if (a->length != b->length) return false;
    for (int i = 0; i < a->length; i++) {
        if (a->sites[i].line != b->sites[i].line || strcmp(a->sites[i].file, b->sites[i].file) != 0) return false;
    }
    return true;
}

// A hash of an operation and a trail, for the table.
static size_t pass_slot(hk_operation op, const hk_trail *trail) {
    size_t hash = (size_t)op * 0x9E3779B1u;
    for (int i = 0; i < trail->length; i++) hash = (hash ^ (size_t)trail->sites[i].line) * 0x01000193u;
    return hash % PASS_TABLE_SIZE;
}

// Add one call left to NumPy to the table. Open addressing: the entry is the
// first at or after its slot that holds this key or is free.
static void count_pass(hk_operation op, const hk_trail *trail) {
    while (atomic_flag_test_and_set_explicit(&pass_lock, memory_order_acquire)) {
    }
    const size_t start = pass_slot(op, trail);
    bool counted = false;
    for (size_t probe = 0; probe < PASS_TABLE_SIZE && !counted; probe++) {
        hk_pass_entry *entry = &pass_table[(start + probe) % PASS_TABLE_SIZE];
        if (!entry->used) {
            *entry = (hk_pass_entry){true, op, *trail, 0};
        } else if (entry->op != op || !same_trail(&entry->trail, trail)) {
            continue;
        }
        entry->calls++;
        counted = true;
    }
    if (!counted) pass_overflow++;
    atomic_flag_clear_explicit(&pass_lock, memory_order_release);
}

void hk_profile_take(hk_kernel k) {
    hk_thread_record *record = &thread_record;
    record->outcomes++;
    const hk_trail trail = end_trail(record);
    give_outcome(record, true, (int)k, &trail);
}

void hk_profile_pass(hk_operation op, const char *file, int line) {
    hk_thread_record *record = &thread_record;
    // A hook whose own test left the call before any HK_DECLINE ran is known
    // by the place it counted the call.
    if (record->noted == 0) hk_note_decline(file, line);
    record->outcomes++;
    const hk_trail trail = end_trail(record);
    give_outcome(record, false, (int)op, &trail);
    count_pass(op, &trail);
}

uint64_t hk_profile_hand_over(void) {
    hk_thread_record *record = &thread_record;
    const hk_trail trail = end_trail(record);
    if (record->handed_on >= 0 && record->handed_on < HANDED_ON_DEPTH) record->set_aside[record->handed_on] = trail;
    record->handed_on++;
    return record->outcomes;
}

void hk_profile_handed_back(uint64_t outcomes, hk_operation op, const char *file, int line) {
    hk_thread_record *record = &thread_record;
    record->handed_on--;
    // A hook further in counted the call: its outcome is the call's, and the
    // places noted before the call was handed on only routed it there.
    if (record->outcomes != outcomes) return;
    // No hook further in counted it: its trail is the places noted before it
    // was handed on, then any a loop's hook noted when it left the call.
    const hk_trail further_in = end_trail(record);
    if (record->handed_on >= 0 && record->handed_on < HANDED_ON_DEPTH) {
        const hk_trail *before = &record->set_aside[record->handed_on];
        for (int i = 0; i < before->length; i++) hk_note_decline(before->sites[i].file, before->sites[i].line);
    }
    for (int i = 0; i < further_in.length; i++) hk_note_decline(further_in.sites[i].file, further_in.sites[i].line);
    hk_profile_pass(op, file, line);
}

// A trail as a tuple of (file, line) pairs.
static PyObject *trail_tuple(const hk_trail *trail) {
    PyObject *result = PyTuple_New(trail->length);
    if (result == NULL) return NULL;
    for (int i = 0; i < trail->length; i++) {
        PyObject *site = Py_BuildValue("(si)", trail->sites[i].file, trail->sites[i].line);
        if (site == NULL) {
            Py_DECREF(result);
            return NULL;
        }
        PyTuple_SET_ITEM(result, i, site);
    }
    return result;
}

// set_profiling(flag): start or stop recording. Starting empties the table.
PyObject *hk_binding_set_profiling(PyObject *module, PyObject *flag) {
    const int truth = PyObject_IsTrue(flag);
    if (truth < 0) return NULL;
    if (truth) {
        while (atomic_flag_test_and_set_explicit(&pass_lock, memory_order_acquire)) {
        }
        memset(pass_table, 0, sizeof pass_table);
        pass_overflow = 0;
        atomic_flag_clear_explicit(&pass_lock, memory_order_release);
    }
    atomic_store_explicit(&hk_profiling, truth != 0, memory_order_relaxed);
    Py_RETURN_NONE;
}

// profile_mark(): open a watched call on the calling thread, before it is
// made. Also drops the places noted since the last outcome, which belong to
// no call the profiler will ask about.
PyObject *hk_binding_profile_mark(PyObject *module, PyObject *unused) {
    hk_thread_record *record = &thread_record;
    record->noted = 0;
    if (record->open < WATCHED_DEPTH) record->watched[record->open].counted = false;
    record->open++;
    Py_RETURN_NONE;
}

// profile_outcome() -> (taken, name, trail) or None: close the innermost
// watched call of the calling thread and say what the first call a hook
// counted after it opened came to. `name` is the kernel's when taken, else
// the operation's. None when no hook counted a call, or when the call was
// too deep to be given an outcome.
PyObject *hk_binding_profile_outcome(PyObject *module, PyObject *unused) {
    hk_thread_record *record = &thread_record;
    if (record->open == 0) Py_RETURN_NONE;
    record->open--;
    if (record->open >= WATCHED_DEPTH || !record->watched[record->open].counted) Py_RETURN_NONE;
    const hk_outcome *outcome = &record->watched[record->open];
    PyObject *trail = trail_tuple(&outcome->trail);
    if (trail == NULL) return NULL;
    const char *name = outcome->taken ? hk_kernel_names[outcome->id] : hk_operation_names[outcome->id];
    return Py_BuildValue("(OsN)", outcome->taken ? Py_True : Py_False, name, trail);
}

// profile_passes() -> ([(operation, trail, calls), ...], overflow): every call
// left to NumPy since set_profiling(True), by operation and trail, and how
// many found the table full.
PyObject *hk_binding_profile_passes(PyObject *module, PyObject *unused) {
    // Copied out under the lock, then turned into objects without it, which
    // may allocate and so must not hold a spin lock.
    hk_pass_entry *copy = PyMem_Malloc(sizeof pass_table);
    if (copy == NULL) return PyErr_NoMemory();
    while (atomic_flag_test_and_set_explicit(&pass_lock, memory_order_acquire)) {
    }
    memcpy(copy, pass_table, sizeof pass_table);
    const uint64_t overflow = pass_overflow;
    atomic_flag_clear_explicit(&pass_lock, memory_order_release);

    PyObject *entries = PyList_New(0);
    for (size_t i = 0; entries != NULL && i < PASS_TABLE_SIZE; i++) {
        if (!copy[i].used) continue;
        PyObject *trail = trail_tuple(&copy[i].trail);
        PyObject *entry = trail == NULL ? NULL
                          : Py_BuildValue("(sNK)", hk_operation_names[copy[i].op], trail,
                                          (unsigned long long)copy[i].calls);
        if (entry == NULL || PyList_Append(entries, entry) != 0) Py_CLEAR(entries);
        Py_XDECREF(entry);
    }
    PyMem_Free(copy);
    if (entries == NULL) return NULL;
    return Py_BuildValue("(NK)", entries, (unsigned long long)overflow);
}
