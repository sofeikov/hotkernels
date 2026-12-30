// Ufunc hook: the call pointer inside each of NumPy's ufunc objects, and the
// lane behind it. See docs/ufunc-lane-design.md.
//
// `np.add`, `np.exp` and the rest are objects of type np.ufunc, each holding
// the function CPython calls them through (the vectorcall protocol), at the
// offset `PyUFunc_Type` publishes as `tp_vectorcall_offset`. `a + b`, `a > 0`,
// `-a` and `a += b` call the same objects through the same pointer, from
// ndarray's number slots. The hook points every such object at `call_lane`.
//
// A call whose operands are plain contiguous arrays of one shape, a matrix and
// a row of it, or an array and a number, takes the lane: the binding
// allocates the output, or takes the one it was given, and calls the inner
// loop NumPy itself would have called. Which loop that is, the binding asks
// NumPy once per ufunc and operand kinds, through the interface NumPy offers
// other compilers for this (`ufunc._resolve_dtypes_and_context` and
// `ufunc._get_strided_loop`), and keeps the answer in a table. The loop and
// its arguments are NumPy's, so the result is NumPy's. Floating-point
// exceptions the loop raises go to NumPy's own handler, which warns, raises
// or does nothing as np.errstate says. Every other call goes to NumPy's
// pointer with its arguments untouched.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "binding.h"
#if (defined(__APPLE__) && defined(__aarch64__)) || (defined(__linux__) && defined(__x86_64__))
#define HK_LANE_ELIDE_PLATFORM 1
#include <dlfcn.h>
#include <execinfo.h>
#else
#define HK_LANE_ELIDE_PLATFORM 0
#endif

// The arguments of a vectorcall: the callable, the positional arguments
// followed by the keyword values, the positional count with a flag bit, and
// the keyword names.
#define HK_VECTORCALL_PARAMETERS \
    PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames

// Most elements a call's result may have to take the lane. Above it the call
// path the lane skips, about 150 ns, is under 5% of every call measured
// (docs/ufunc-lane-design.md).
#define LANE_MAX_ELEMENTS 16384
// NumPy releases the interpreter lock for a loop over more elements than this
// (NPY_BEGIN_THREADS_THRESHOLDED in numpy/ndarraytypes.h); the lane does the
// same at the same count.
#define LANE_THREADS_ELEMENTS 500
// NumPy's default buffer size, in elements (NPY_BUFSIZE; np.getbufsize()).
// For an array and a row of it, NumPy's iterator copies the row, repeated,
// into a buffer and calls the loop once per chunk of whole rows that fits in
// it. The lane does the same, and takes such a call only when NumPy makes it
// in one chunk.
#define LANE_BUFFER_ELEMENTS 8192
// Entries of the table of loops: every ufunc and operand-kind combination a
// program uses, with room to spare. A combination that finds neither its
// entry nor a free one within LANE_PROBES of its slot takes the place of the
// entry in its slot, which is asked for again when next needed.
#define LANE_TABLE_SIZE 2048
#define LANE_PROBES 8
// Name of the capsule `ufunc._resolve_dtypes_and_context` returns. The name
// carries the layout of what it points to (lane_call_info), which NumPy may
// change in a later release; a capsule of another name leaves the hook off.
#define LANE_CAPSULE "numpy_1.24_ufunc_call_info"
// Bytes of the buffer a number is converted into: one element of the widest
// type the lane takes.
#define LANE_SCALAR_BYTES 8
// NumPy's internal NPY_ARRAY_WARN_ON_WRITE flag (bit 31): set on writeable
// views returned by np.broadcast_arrays so the first write emits a
// DeprecationWarning. Declining such outputs lets NumPy warn and clear it.
#define LANE_WARN_ON_WRITE 0x80000000U

// Operand kinds beyond an array's type number. A NumPy number of type t is
// KIND_NUMPY_SCALAR + t; a Python float and int have a kind each. An array's
// kind is its type number, below KIND_NUMPY_SCALAR.
#define KIND_NUMPY_SCALAR 32
#define KIND_PYTHON_FLOAT 64
#define KIND_PYTHON_INT 65
// The kind of the second operand of a one-operand ufunc.
#define KIND_NONE 66
// Not an operand the lane takes.
#define KIND_DECLINED (-1)

// What `ufunc._resolve_dtypes_and_context` returns in its capsule, and
// `ufunc._get_strided_loop` fills in, as NumPy documents it for the capsule
// named LANE_CAPSULE (the docstring of `np.ufunc._get_strided_loop`).
typedef struct {
    // The inner loop.
    PyArrayMethod_StridedLoop *strided_loop;
    // Passed to the loop as its first argument.
    PyArrayMethod_Context *context;
    // Passed to the loop as its last argument.
    NpyAuxData *auxdata;
    // Whether the loop needs the interpreter lock and the Python API.
    npy_bool requires_pyapi;
    // Whether the loop never raises floating-point exceptions, so the flags
    // need not be tested after it.
    npy_bool no_floatingpoint_errors;
} lane_call_info;

// What a table entry says about its combination.
typedef enum {
    // A free entry.
    LANE_FREE = 0,
    // NumPy is being asked; a call that meets it, from inside NumPy's
    // answer, goes to NumPy.
    LANE_RESOLVING,
    // The lane serves the combination with the loop below.
    LANE_READY,
    // The lane does not serve it: NumPy's loop needs a cast of an array, the
    // Python API, or an output type the lane does not take.
    LANE_DECLINED,
} lane_state;

// One ufunc and operand-kind combination and what NumPy answered for it.
typedef struct {
    // The ufunc object. Kept alive by `hooked`.
    PyObject *ufunc;
    // Kinds of the first and second operand.
    int kind0, kind1;
    lane_state state;
    // Type number a number among the operands is converted to before the loop.
    int scalar_type;
    // The output's type. A reference is held.
    PyArray_Descr *out_descr;
    // The capsule NumPy returned, which owns the loop's data. A reference is held.
    PyObject *capsule;
    // Inside the capsule: the loop and its data.
    lane_call_info *info;
    // The ufunc's legacy loop for the resolved types, as an index into its
    // `functions` and the function it held when NumPy was asked, or -1 for a
    // loop that is not a legacy one. NumPy's loop for these types wraps that
    // function, and PyUFunc_ReplaceLoopBySignature can replace it at any
    // time, after which NumPy calls the new one: an entry whose function has
    // changed is asked for again.
    int legacy_index;
    PyUFuncGenericFunction legacy_function;
} lane_entry;

static lane_entry lane_table[LANE_TABLE_SIZE];

// The ufunc objects whose call pointer is the binding's, while the hook is
// applied: a list that holds a reference to each.
static PyObject *hooked;
// NumPy's own call function, the same for every ufunc NumPy creates
// (`ufunc_generic_vectorcall`), kept while the hook is applied.
static vectorcallfunc lane_original;
// The ufuncs for which NumPy 2.5 deprecates an output passed positionally,
// and warns: `np.maximum(a, b, out)`. A call of one of them with a positional
// output goes to NumPy, so that it warns. Borrowed from `hooked`.
#define LANE_POSITIONAL_DEPRECATED 2
static const char *const POSITIONAL_DEPRECATED_NAMES[LANE_POSITIONAL_DEPRECATED] = {"maximum", "minimum"};
static PyObject *positional_deprecated[LANE_POSITIONAL_DEPRECATED];

// ------------------------------------------------------ temporary elision
//
// In compound small-array expressions such as `(a + b) * a - b` or
// `abs(e - s) ** 2`, each intermediate result is held solely by CPython's
// evaluation stack (`Py_REFCNT == 1`) and is dropped as soon as the next
// operator returns. Reusing that intermediate array as the output saves
// `PyArray_NewFromDescr` and `array_dealloc` (~50-75 ns per operator).
//
// A reference count of 1 alone is not proof: a C extension calling
// `PyNumber_Add(arr, one)` or NumPy's `OBJECT` ufunc loop reading an element
// of an object array (`obj + 1`) also passes an operand with refcount 1 that
// must not be mutated. NumPy's own elision (`temp_elide.c`) calls `backtrace()`
// and therefore skips arrays under 256 KiB.
//
// Here, `ufunc_apply` calibrates the exact return-address chains from
// `call_lane` up to `_PyEval_EvalFrameDefault` once at install time (cross-
// checked against `backtrace()` across two stack depths plus negative checks
// for object arrays and direct C `PyNumber_Add` callers). At runtime, when an
// eligible refcount-1 input is present, `elide_caller_ok` verifies each exact
// return address *before* following its frame pointer (~5 ns, zero `backtrace`
// or `dladdr` calls, and safe even if an unrelated C extension omits frame
// pointers). On Linux x86-64, where NumPy's `array_*` slots omit `%rbp`, the
// single NumPy frame is bridged using its compile-time `(jump_ret_off,
// jump_rbp_off)` verified at install time across two stack depths.
//
// A weak reference adds nothing to the reference count, so an array that only
// a `weakref.WeakValueDictionary` still holds looks like a temporary too, and
// the dictionary would hand out the overwritten array: `elide_has_weakrefs`
// refuses it.
//
// Other threads can run ufuncs while `elide_calibrate` runs its Python code,
// since the interpreter lock changes hands between bytecodes. A call site is
// therefore learned only from a call the calibrating thread makes on the
// probe's own arrays (`elide_is_probe_call`), and until the sites are verified
// only that thread reuses an array (`elide_may_reuse`). A call from anywhere
// else, `np.multiply(*pair)` for one, reaches the lane by a path that proves
// nothing about its operands, and must not teach it.

#if HK_LANE_ELIDE_PLATFORM

#define ELIDE_MAX_DIRECT 8
#define ELIDE_MAX_GROUPS 6
#define ELIDE_MAX_PREFIX 5
#define ELIDE_MAX_OPS 96
#define ELIDE_MAX_SUFFIX 6
#define ELIDE_MAX_FRAME_STEP 65536U
#define ELIDE_SCAN_BYTES 256
#define ELIDE_BT_MAX 20

typedef struct {
    int depth;
    void *rets[ELIDE_MAX_PREFIX];
} elide_prefix_group;

typedef struct {
    int group;
    void *op_pc;
    int inner_ret_off;
    void *inner_ret_pc;
    int jump_ret_off;
    int jump_rbp_off;
    int n_suffix;
    void *suffix[ELIDE_MAX_SUFFIX];
    int verified_count;
} elide_op_entry;

// How far calibration has come. The stages belong to the whole process; what a
// thread other than the calibrating one may do in each is in the comment above.
typedef enum {
    ELIDE_OFF,       // no reuse: not calibrated, or this build failed calibration
    ELIDE_PROBING,   // the probe is running and its call sites are recorded
    ELIDE_VERIFYING, // the recorded sites are being tested
    ELIDE_ON,        // verified: every thread may reuse a temporary
} elide_stage_t;

static elide_stage_t elide_stage = ELIDE_OFF;
// The thread that runs `elide_calibrate`, while it runs.
static unsigned long elide_calibrator = 0;
// The arrays the probe computes with, borrowed from its namespace while the
// stage is ELIDE_PROBING. Compared, never read.
#define ELIDE_PROBE_ARRAYS 3
static PyObject *elide_probe_arrays[ELIDE_PROBE_ARRAYS];
// Arrays the calibrating thread reused while the stage was ELIDE_VERIFYING.
static uint64_t elide_hits = 0;

static void *elide_eval_saddr = NULL;
static void *elide_eval_code_saddr = NULL;
static void *elide_pynum_add_saddr = NULL;
static void *elide_eval_caller_pc = NULL;
static void *elide_numpy_fbase = NULL;

static void *elide_direct[ELIDE_MAX_DIRECT];
static int elide_n_direct = 0;

static elide_prefix_group elide_groups[ELIDE_MAX_GROUPS];
static int elide_n_groups = 0;

static elide_op_entry elide_ops[ELIDE_MAX_OPS];
static int elide_n_ops = 0;

static inline bool elide_valid_next_fp(void **fp, void **next) {
    const uintptr_t cur = (uintptr_t)fp;
    const uintptr_t nxt = (uintptr_t)next;
    return nxt > cur && (nxt - cur) < ELIDE_MAX_FRAME_STEP && (nxt & (sizeof(void *) - 1)) == 0;
}

// On CPython 3.14+, `LOAD_FAST_BORROW` passes live local variables with
// `Py_REFCNT == 1`. `PyUnstable_Object_IsUniqueReferencedTemporary` verifies
// the operand is an owned temporary on the topmost interpreter frame rather
// than a borrowed local.
static inline bool elide_is_unique_temp(PyObject *obj) {
#if PY_VERSION_HEX >= 0x030E0000
    return Py_REFCNT(obj) == 1 && PyUnstable_Object_IsUniqueReferencedTemporary(obj) != 0;
#else
    return Py_REFCNT(obj) == 1;
#endif
}

// True when a weak reference to `obj`, an exact ndarray, exists. Its holder can
// still reach the array, whatever the reference count says.
static inline bool elide_has_weakrefs(PyObject *obj) {
    return *(PyObject **)((char *)obj + hk_ndarray_type->tp_weaklistoffset) != NULL;
}

static bool elide_is_calibrator(void) {
    return PyThread_get_thread_ident() == elide_calibrator;
}

// True for a call made by the probe itself: by the calibrating thread, on one
// of the probe's arrays. A signal handler or a finalizer that runs on that
// thread in the middle of the probe has arrays of its own.
static bool elide_is_probe_call(PyObject *const *args, int nin) {
    if (elide_stage != ELIDE_PROBING || !elide_is_calibrator()) return false;
    for (int i = 0; i < nin; i++) {
        for (int a = 0; a < ELIDE_PROBE_ARRAYS; a++) {
            if (args[i] == elide_probe_arrays[a]) return true;
        }
    }
    return false;
}

// True when this thread may reuse a temporary now.
static inline bool elide_may_reuse(void) {
    return elide_stage == ELIDE_ON || (elide_stage == ELIDE_VERIFYING && elide_is_calibrator());
}

static bool elide_is_eval_pc(void *pc) {
    Dl_info info;
    if (!dladdr(pc, &info)) return false;
    if (info.dli_sname != NULL && strcmp(info.dli_sname, "_PyEval_EvalFrameDefault") == 0) {
        if (elide_eval_saddr == NULL) elide_eval_saddr = info.dli_saddr;
        return true;
    }
    return elide_eval_saddr != NULL && info.dli_saddr == elide_eval_saddr;
}

static bool elide_is_eval_code_pc(void *pc) {
    Dl_info info;
    if (!dladdr(pc, &info)) return false;
    if (info.dli_sname != NULL && strcmp(info.dli_sname, "PyEval_EvalCode") == 0) {
        if (elide_eval_code_saddr == NULL) elide_eval_code_saddr = info.dli_saddr;
        return true;
    }
    return elide_eval_code_saddr != NULL && info.dli_saddr == elide_eval_code_saddr;
}

static bool elide_is_pynum_add_pc(void *pc) {
    Dl_info info;
    if (!dladdr(pc, &info)) return false;
    if (info.dli_sname != NULL && strcmp(info.dli_sname, "PyNumber_Add") == 0) {
        if (elide_pynum_add_saddr == NULL) elide_pynum_add_saddr = info.dli_saddr;
        return true;
    }
    return elide_pynum_add_saddr != NULL && info.dli_saddr == elide_pynum_add_saddr;
}

static int elide_find_or_add_group(void *const *rets, int depth) {
    if (depth < 0 || depth > ELIDE_MAX_PREFIX) return -1;
    for (int g = 0; g < elide_n_groups; g++) {
        if (elide_groups[g].depth != depth) continue;
        bool same = true;
        for (int i = 0; i < depth; i++) {
            if (elide_groups[g].rets[i] != rets[i]) {
                same = false;
                break;
            }
        }
        if (same) return g;
    }
    if (elide_n_groups >= ELIDE_MAX_GROUPS) return -1;
    const int g = elide_n_groups++;
    elide_groups[g].depth = depth;
    for (int i = 0; i < depth; i++) elide_groups[g].rets[i] = rets[i];
    return g;
}

static void elide_add_op(int group, void *op_pc, int inner_ret_off, void *inner_ret_pc,
                         int jump_ret_off, int jump_rbp_off, void *const *suffix, int n_suffix) {
    if (group < 0 || n_suffix < 1 || n_suffix > ELIDE_MAX_SUFFIX) return;
    for (int e = 0; e < elide_n_ops; e++) {
        elide_op_entry *ent = &elide_ops[e];
        if (ent->group != group || ent->op_pc != op_pc || ent->inner_ret_pc != inner_ret_pc || ent->n_suffix != n_suffix)
            continue;
        bool same = true;
        for (int i = 0; i < n_suffix; i++) {
            if (ent->suffix[i] != suffix[i]) {
                same = false;
                break;
            }
        }
        if (!same) continue;
        if (ent->inner_ret_off == inner_ret_off && ent->jump_ret_off == jump_ret_off &&
            ent->jump_rbp_off == jump_rbp_off) {
            if (ent->verified_count >= 0 && ent->verified_count < 1000) ent->verified_count++;
        } else {
            ent->verified_count = -1;
        }
        return;
    }
    if (elide_n_ops >= ELIDE_MAX_OPS) return;
    elide_op_entry *ent = &elide_ops[elide_n_ops++];
    ent->group = group;
    ent->op_pc = op_pc;
    ent->inner_ret_off = inner_ret_off;
    ent->inner_ret_pc = inner_ret_pc;
    ent->jump_ret_off = jump_ret_off;
    ent->jump_rbp_off = jump_rbp_off;
    ent->n_suffix = n_suffix;
    for (int i = 0; i < n_suffix; i++) ent->suffix[i] = suffix[i];
    ent->verified_count = 1;
}

// Called only during `ufunc_apply` calibration to record one interpreter call
// chain observed from `call_lane`.
static void elide_record_probe(void **fp0) {
    void *bt[ELIDE_BT_MAX];
    const int nbt = backtrace(bt, ELIDE_BT_MAX);
    void *ret0 = fp0[1];
    int bt_start = -1;
    for (int i = 0; i < nbt; i++) {
        if (bt[i] == ret0) {
            bt_start = i;
            break;
        }
    }
    if (bt_start < 0) return;
    int bt_eval = -1;
    const int max_eval = bt_start + 10 < nbt ? bt_start + 10 : nbt - 1;
    // Identify the bytecode evaluator's caller PC once from the first
    // `PyNumber_Add` call inside `PyRun_String`: `PyNumber_Add` is invoked
    // directly by the bytecode evaluator (`_PyEval_EvalFrameDefault`, a BOLT-
    // split hot block, or a CPython 3.14 `_TAIL_CALL_*` handler), so the frame
    // two slots above `PyNumber_Add` is always the evaluator's own caller
    // (verified by `PyEval_EvalCode` appearing at or just above it).
    if (elide_eval_caller_pc == NULL) {
        for (int i = bt_start; i <= max_eval; i++) {
            if (elide_is_pynum_add_pc(bt[i]) && i + 2 < nbt) {
                const int max_ec = i + 4 < nbt ? i + 4 : nbt - 1;
                for (int j = i + 2; j <= max_ec; j++) {
                    if (elide_is_eval_code_pc(bt[j])) {
                        elide_eval_caller_pc = bt[i + 2];
                        break;
                    }
                }
                if (elide_eval_caller_pc != NULL) break;
            }
        }
    }
    if (elide_eval_caller_pc != NULL) {
        for (int i = bt_start; i <= max_eval && i + 1 < nbt; i++) {
            if (bt[i + 1] == elide_eval_caller_pc) {
                bt_eval = i;
                break;
            }
        }
    } else {
        for (int i = bt_start; i <= max_eval; i++) {
            if (elide_is_eval_pc(bt[i])) {
                bt_eval = i;
                break;
            }
        }
    }
    if (bt_eval < 0) return;

    // Direct ufunc CALL from `_PyEval_EvalFrameDefault`.
    if (bt_eval == bt_start) {
        for (int i = 0; i < elide_n_direct; i++) {
            if (elide_direct[i] == ret0) return;
        }
        if (elide_n_direct < ELIDE_MAX_DIRECT) elide_direct[elide_n_direct++] = ret0;
        return;
    }

    // Walk frame pointers from `fp0`, matching `backtrace()` frame by frame.
    void **fp = fp0;
    void **fps[ELIDE_BT_MAX];
    int matched = 0;
    while (bt_start + matched <= bt_eval) {
        if (fp[1] != bt[bt_start + matched]) break;
        fps[matched] = fp;
        matched++;
        if (bt_start + matched > bt_eval) break;
        void **next = (void **)fp[0];
        if (!elide_valid_next_fp(fp, next)) break;
        fp = next;
    }
    const int total = bt_eval - bt_start + 1;

    // Case A: pure FP chain all the way to `_PyEval_EvalFrameDefault` (ARM64,
    // or Linux x86-64 when NumPy tail-calls `PyObject_CallFunctionObjArgs` from
    // `array_negative`, `array_absolute`, `array_remainder`, or `array_power`).
    if (matched == total) {
        int op_idx = -1;
        for (int i = 0; i < total - 1; i++) {
            Dl_info info;
            if (dladdr(bt[bt_start + i], &info) && info.dli_fbase == elide_numpy_fbase) {
                op_idx = i;
                break;
            }
        }
        if (op_idx < 0) {
            op_idx = total >= 2 ? total - 2 : 0;
        }
        if (op_idx > ELIDE_MAX_PREFIX) return;
        const int n_suffix = total - op_idx - 1;
        if (n_suffix < 1 || n_suffix > ELIDE_MAX_SUFFIX) return;
        const int grp = elide_find_or_add_group(&bt[bt_start], op_idx);
        elide_add_op(grp, bt[bt_start + op_idx], 0, NULL, 0, 0, &bt[bt_start + op_idx + 1], n_suffix);
        return;
    }

    // Case B: one or two non-FP NumPy frames (Linux x86-64: e.g. `array_add`,
    // `fast_scalar_power` -> `array_power`, or NumPy 2.6+ unary slots when
    // `PyNumber_*` tail-calls into NumPy directly from `_PyEval_EvalFrameDefault`,
    // giving `n_suffix == 1`). `fps[matched - 1]` is the last libpython frame
    // whose return PC lies inside NumPy.
    if (matched < 1 || matched >= total) return;
    const int op_idx = matched - 1;
    if (op_idx > ELIDE_MAX_PREFIX) return;
    Dl_info op_info;
    if (!dladdr(bt[bt_start + op_idx], &op_info) || op_info.dli_fbase != elide_numpy_fbase) return;

    int first_py = op_idx + 1;
    if (first_py < total - 1) {
        Dl_info next_info;
        if (dladdr(bt[bt_start + first_py], &next_info) && next_info.dli_fbase == elide_numpy_fbase) {
            first_py++;
        }
    }
    const int n_suffix = total - first_py;
    if (n_suffix < 1 || n_suffix > ELIDE_MAX_SUFFIX) return;

    void **fp_op = fps[op_idx];
    int inner_ret_off = 0;
    void *inner_ret_pc = NULL;
    int scan_start = (int)(2 * sizeof(void *));
    if (first_py == op_idx + 2) {
        inner_ret_pc = bt[bt_start + op_idx + 1];
        int inner_hits = 0;
        for (int off = scan_start; off <= ELIDE_SCAN_BYTES; off += (int)sizeof(void *)) {
            if (*(void **)((char *)fp_op + off) == inner_ret_pc) {
                inner_ret_off = off;
                inner_hits++;
            }
        }
        if (inner_hits != 1 || inner_ret_off < scan_start) return;
        scan_start = inner_ret_off + (int)sizeof(void *);
    }

    void *target_ret = bt[bt_start + first_py];
    int ret_off = -1;
    int ret_hits = 0;
    const int max_scan = first_py == op_idx + 2 ? ELIDE_SCAN_BYTES * 2 : ELIDE_SCAN_BYTES;
    for (int off = scan_start; off <= max_scan; off += (int)sizeof(void *)) {
        if (*(void **)((char *)fp_op + off) == target_ret) {
            ret_off = off;
            ret_hits++;
        }
    }
    if (ret_hits != 1 || ret_off < scan_start) return;

    // Find the saved frame pointer of `PyNumber_*` (either preserved in `fp_op[0]`
    // or pushed inside the NumPy frame(s) below `ret_off`). Stale stack slots
    // may hold the same `%rbp` from an earlier iteration, so prefer `fp_op[0]`
    // when valid, otherwise take the highest slot below `ret_off` (closest to
    // the return address, where the prologue saves `%rbp`), and reject if two
    // slots point to different frame pointers.
    int rbp_off = -1;
    if (n_suffix >= 2) {
        void **rbp_cand = NULL;
        bool rbp_conflict = false;
        for (int roff = 0; roff < ret_off; roff += (int)sizeof(void *)) {
            if (roff == (int)sizeof(void *) || (inner_ret_off > 0 && roff == inner_ret_off)) continue;
            void **cand = *(void ***)((char *)fp_op + roff);
            if (!elide_valid_next_fp(fp_op, cand)) continue;
            // Verify walking FP from `cand` matches every remaining frame up to the bytecode evaluator.
            void **cur = cand;
            bool chain_ok = true;
            for (int s = 1; s < n_suffix; s++) {
                if (cur[1] != bt[bt_start + first_py + s]) {
                    chain_ok = false;
                    break;
                }
                if (s + 1 < n_suffix) {
                    void **next = (void **)cur[0];
                    if (!elide_valid_next_fp(cur, next)) {
                        chain_ok = false;
                        break;
                    }
                    cur = next;
                }
            }
            if (chain_ok) {
                if (rbp_cand == NULL) {
                    rbp_cand = cand;
                    rbp_off = roff;
                } else if (cand != rbp_cand) {
                    rbp_conflict = true;
                    break;
                } else if (rbp_off != 0) {
                    rbp_off = roff;
                }
            }
        }
        if (rbp_conflict || rbp_off < 0) return;
    } else {
        // When `n_suffix == 1`, `bt[bt_start + first_py]` is already the bytecode
        // evaluator's return PC, so there are no further suffix frames to walk.
        rbp_off = 0;
    }

    const int grp = elide_find_or_add_group(&bt[bt_start], op_idx);
    elide_add_op(grp, bt[bt_start + op_idx], inner_ret_off, inner_ret_pc, ret_off, rbp_off,
                 &bt[bt_start + first_py], n_suffix);
}

// Fast runtime caller proof: true iff `call_lane` was reached directly from
// `_PyEval_EvalFrameDefault` via a verified `CALL` or NumPy operator path.
static bool elide_caller_ok(void **fp0) {
    void *ret0 = fp0[1];
    for (int i = 0; i < elide_n_direct; i++) {
        if (ret0 == elide_direct[i]) return true;
    }
    for (int g = 0; g < elide_n_groups; g++) {
        const elide_prefix_group *grp = &elide_groups[g];
        void **fp_op = fp0;
        if (grp->depth > 0) {
            if (ret0 != grp->rets[0]) continue;
            void **fp = fp0;
            bool ok = true;
            for (int s = 1; s < grp->depth; s++) {
                void **next = (void **)fp[0];
                if (!elide_valid_next_fp(fp, next) || next[1] != grp->rets[s]) {
                    ok = false;
                    break;
                }
                fp = next;
            }
            if (!ok) continue;
            fp_op = (void **)fp[0];
            if (!elide_valid_next_fp(fp, fp_op)) continue;
        }
        void *op_pc = fp_op[1];
        for (int e = 0; e < elide_n_ops; e++) {
            const elide_op_entry *ent = &elide_ops[e];
            const int min_verified = ent->jump_ret_off > 0 ? 2 : 1;
            if (ent->group != g || ent->op_pc != op_pc || ent->verified_count < min_verified) continue;
            void **cur = fp_op;
            int s = 0;
            if (ent->jump_ret_off > 0) {
                if (ent->inner_ret_off > 0 && *(void **)((char *)cur + ent->inner_ret_off) != ent->inner_ret_pc)
                    continue;
                if (*(void **)((char *)cur + ent->jump_ret_off) != ent->suffix[0]) continue;
                if (ent->n_suffix == 1) return true;
                void **jumped = *(void ***)((char *)cur + ent->jump_rbp_off);
                if (!elide_valid_next_fp(cur, jumped)) continue;
                cur = jumped;
                s = 1;
            } else {
                void **next = (void **)cur[0];
                if (!elide_valid_next_fp(cur, next)) continue;
                cur = next;
            }
            bool suffix_ok = true;
            for (; s < ent->n_suffix; s++) {
                if (cur[1] != ent->suffix[s]) {
                    suffix_ok = false;
                    break;
                }
                if (s + 1 < ent->n_suffix) {
                    void **next = (void **)cur[0];
                    if (!elide_valid_next_fp(cur, next)) {
                        suffix_ok = false;
                        break;
                    }
                    cur = next;
                }
            }
            if (suffix_ok) return true;
        }
    }
    return false;
}

static bool elide_calibrated = false;
static bool elide_verified = false;
static vectorcallfunc elide_calibrated_original = NULL;

// Stop runtime temporary reuse without discarding verified calibration tables,
// so repeated `uninstall()` / `install()` cycles do not recalibrate.
static void elide_disable(void) {
    elide_stage = ELIDE_OFF;
    elide_calibrator = 0;
    for (int a = 0; a < ELIDE_PROBE_ARRAYS; a++) elide_probe_arrays[a] = NULL;
    elide_hits = 0;
}

static void elide_reset(void) {
    elide_disable();
    elide_eval_caller_pc = NULL;
    elide_n_direct = 0;
    elide_n_groups = 0;
    elide_n_ops = 0;
    elide_calibrated = false;
    elide_verified = false;
    elide_calibrated_original = NULL;
}

// Calibrate and self-verify temporary elision once when `ufunc.call` is
// installed. On any unexpected build (omitted libpython FPs, unrecognized
// frame layout, failed negative test), leaves the stage at ELIDE_OFF and
// caches that outcome. Returns 0 when calibration completed, or -1 with the
// Python exception still set (for example KeyboardInterrupt or a time limit)
// so signals are never swallowed and calibration is not cached as failed.
static int elide_calibrate(PyObject *numpy) {
    if (elide_calibrated && elide_calibrated_original == lane_original) {
        elide_stage = elide_verified ? ELIDE_ON : ELIDE_OFF;
        return 0;
    }
    elide_reset();
    Dl_info np_info;
    if (dladdr((const void *)lane_original, &np_info)) {
        elide_numpy_fbase = np_info.dli_fbase;
    } else {
        elide_calibrated = true;
        elide_verified = false;
        elide_calibrated_original = lane_original;
        return 0;
    }
    elide_eval_saddr = dlsym(RTLD_DEFAULT, "_PyEval_EvalFrameDefault");
    elide_eval_code_saddr = dlsym(RTLD_DEFAULT, "PyEval_EvalCode");
    elide_pynum_add_saddr = dlsym(RTLD_DEFAULT, "PyNumber_Add");

    PyObject *ns = PyDict_New();
    if (ns == NULL) return -1;
    if (PyDict_SetItemString(ns, "__builtins__", PyEval_GetBuiltins()) < 0 ||
        PyDict_SetItemString(ns, "np", numpy) < 0) {
        Py_DECREF(ns);
        return -1;
    }

    // The probe's arrays, made before the probe so that its calls can be told
    // from any other by their operands.
    static const char arrays_code[] =
        "_a = np.full(8, 2.0)\n"
        "_b = np.full(8, 3.0)\n"
        "_m = np.ones(8, dtype=np.int64)\n";
    static const char *const array_names[ELIDE_PROBE_ARRAYS] = {"_a", "_b", "_m"};
    PyObject *made = PyRun_String(arrays_code, Py_file_input, ns, ns);
    if (made == NULL) {
        Py_DECREF(ns);
        elide_reset();
        return -1;
    }
    Py_DECREF(made);
    for (int a = 0; a < ELIDE_PROBE_ARRAYS; a++) elide_probe_arrays[a] = PyDict_GetItemString(ns, array_names[a]);
    elide_calibrator = PyThread_get_thread_ident();

    // Positive calibration: run every operator (left, reflected, unary, power
    // fast paths, direct ufunc calls) through two distinct code objects at two
    // different call depths (both cold and warmed past PEP 659 specialization)
    // so both cold and hot PCs are captured and every jump offset is verified
    // independently across stack depths. The two additions of a number stand
    // outside the sweep: in some builds (Ubuntu's CPython 3.14) an array plus a
    // number is called from another place than an array plus an array, and a
    // site that jumps over a NumPy frame counts once it was seen twice.
    static const char probe_code[] =
        "def _make_sweep():\n"
        "    def _sweep(a, b, m):\n"
        "        for _ in range(64):\n"
        "            _ = a + b; _ = a - b; _ = a * b; _ = a / b; _ = a // b; _ = a % b\n"
        "            _ = a ** 2; _ = a ** 0.5; _ = a ** -1.0; _ = a ** 3.0; _ = a ** b\n"
        "            _ = 2.0 + b; _ = 2.0 - b; _ = 2.0 * b; _ = 2.0 / b; _ = 2.0 ** b\n"
        "            _ = -a; _ = +a; _ = abs(a); _ = ~m\n"
        "            _ = m & m; _ = m | m; _ = m ^ m; _ = m << m; _ = m >> m\n"
        "            _ = np.sqrt(a); _ = np.add(a, b)\n"
        "    return _sweep\n"
        "def _deep(fn, a, b, m, d):\n"
        "    if d > 0:\n"
        "        return _deep(fn, a, b, m, d - 1)\n"
        "    fn(a, b, m)\n"
        "_a + 1.0\n"
        "_a + 2.0\n"
        "_make_sweep()(_a, _b, _m)\n"
        "_deep(_make_sweep(), _a, _b, _m, 5)\n";

    elide_stage = ELIDE_PROBING;
    PyObject *res = PyRun_String(probe_code, Py_file_input, ns, ns);
    elide_stage = ELIDE_OFF;
    if (res == NULL) {
        Py_DECREF(ns);
        elide_reset();
        return -1;
    }
    Py_DECREF(res);

    if (elide_n_direct == 0 && elide_n_ops == 0) {
        Py_DECREF(ns);
        elide_reset();
        elide_calibrated = true;
        elide_verified = false;
        elide_calibrated_original = lane_original;
        return 0;
    }

    // Enable and verify both positive elision and negative safety (object
    // array `obj + 1` and direct C `PyNumber_Add(t, one)` with refcount 1).
    elide_stage = ELIDE_VERIFYING;
    elide_hits = 0;

    static const char verify_code[] =
        "_x = np.ones(16, dtype=np.float64)\n"
        "_y = np.ones(16, dtype=np.float64) * 2.0\n"
        "_r = (_x + _y) * _x - _y\n"
        "_s = np.sqrt(_x + _y)\n"
        "def _local_check():\n"
        "    _lv = np.ones(16, dtype=np.float64)\n"
        "    _lv2 = _lv + 1.0\n"
        "    return bool(np.array_equal(_lv, np.ones(16)) and (_lv2 is not _lv))\n"
        "_obj = np.empty(1, dtype=object)\n"
        "_tmp = _x + _y\n"
        "_obj[0] = _tmp\n"
        "del _tmp\n"
        "_orig = _obj[0].copy()\n"
        "_res = _obj + 1.0\n"
        "_ok = bool(_local_check() and np.array_equal(_obj[0], _orig) and (_res[0] is not _obj[0]) and np.array_equal(_r, np.ones(16)))\n";

    PyObject *vres = PyRun_String(verify_code, Py_file_input, ns, ns);
    if (vres == NULL) {
        Py_DECREF(ns);
        elide_reset();
        return -1;
    }
    Py_DECREF(vres);
    bool verified = false;
    PyObject *ok = PyDict_GetItemString(ns, "_ok");
    PyObject *x = PyDict_GetItemString(ns, "_x");
    PyObject *y = PyDict_GetItemString(ns, "_y");
    if (ok == Py_True && elide_hits >= 3 && x != NULL && y != NULL) {
        // Negative C-caller test: `PyNumber_Add(t, one)` from C with
        // `Py_REFCNT(t) == 1` must NOT reuse `t`.
        PyObject *t = PyNumber_Add(x, y);
        if (t == NULL) {
            Py_DECREF(ns);
            elide_reset();
            return -1;
        }
        PyObject *one = PyFloat_FromDouble(1.0);
        if (one == NULL) {
            Py_DECREF(t);
            Py_DECREF(ns);
            elide_reset();
            return -1;
        }
        if (Py_REFCNT(t) == 1) {
            PyObject *u = PyNumber_Add(t, one);
            if (u == NULL) {
                Py_DECREF(one);
                Py_DECREF(t);
                Py_DECREF(ns);
                elide_reset();
                return -1;
            }
            verified = (u != t);
            Py_DECREF(u);
        }
        Py_DECREF(t);
        Py_DECREF(one);
    }
    Py_DECREF(ns);
    if (!verified) {
        elide_reset();
        elide_calibrated = true;
        elide_verified = false;
        elide_calibrated_original = lane_original;
        return 0;
    }
    for (int a = 0; a < ELIDE_PROBE_ARRAYS; a++) elide_probe_arrays[a] = NULL;
    elide_calibrator = 0;
    elide_calibrated = true;
    elide_verified = true;
    elide_calibrated_original = lane_original;
    elide_stage = ELIDE_ON;
    return 0;
}

#else
static void elide_disable(void) {}
static void elide_reset(void) {}
static int elide_calibrate(PyObject *numpy) {
    (void)numpy;
    return 0;
}
#endif

// ---------------------------------------------------------------- operands

// Element type numbers the lane takes: bool, every integer type and the two
// float types. float16, complex, long double, strings, dates and objects go
// to NumPy.
static inline bool lane_type(int type_num) {
    return type_num == NPY_BOOL || (type_num >= NPY_BYTE && type_num <= NPY_ULONGLONG) || type_num == NPY_FLOAT ||
           type_num == NPY_DOUBLE;
}

// The type number of a NumPy number of exactly one of the types the lane
// takes, or -1 for anything else.
static inline int numpy_scalar_type(PyObject *obj) {
    PyTypeObject *type = Py_TYPE(obj);
    if (type == &PyDoubleArrType_Type) return NPY_DOUBLE;
    if (type == &PyFloatArrType_Type) return NPY_FLOAT;
    if (type == &PyLongArrType_Type) return NPY_LONG;
    if (type == &PyBoolArrType_Type) return NPY_BOOL;
    if (type == &PyIntArrType_Type) return NPY_INT;
    if (type == &PyLongLongArrType_Type) return NPY_LONGLONG;
    if (type == &PyULongArrType_Type) return NPY_ULONG;
    if (type == &PyULongLongArrType_Type) return NPY_ULONGLONG;
    if (type == &PyUIntArrType_Type) return NPY_UINT;
    if (type == &PyShortArrType_Type) return NPY_SHORT;
    if (type == &PyUShortArrType_Type) return NPY_USHORT;
    if (type == &PyByteArrType_Type) return NPY_BYTE;
    if (type == &PyUByteArrType_Type) return NPY_UBYTE;
    return -1;
}

// True for an exact ndarray the lane can read or write directly: with at
// least one dimension, C-contiguous, aligned, in native byte order, of a
// type the lane takes and with at most LANE_MAX_ELEMENTS elements.
static inline bool lane_array_fits(PyArrayObject *array) {
    const int needed = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
    if ((PyArray_FLAGS(array) & needed) != needed || PyArray_NDIM(array) < 1) HK_DECLINE(false);
    const npy_intp n = PyArray_SIZE(array);
    if (n < 1 || n > LANE_MAX_ELEMENTS) HK_DECLINE(false);
    PyArray_Descr *descr = PyArray_DESCR(array);
    return lane_type(descr->type_num) && PyArray_ISNBO(descr->byteorder) &&
           PyDataType_METADATA(descr) == NULL;
}

// The same for any object: false for anything but an exact ndarray.
static inline bool lane_array(PyObject *obj) {
    return Py_TYPE(obj) == hk_ndarray_type && lane_array_fits((PyArrayObject *)obj);
}

// The kind of one input, or KIND_DECLINED. The checks go from the commonest
// operand to the rarest, and an array is settled by its own checks alone, so
// that a call the lane declines costs as little as it can.
static inline int operand_kind(PyObject *obj) {
    PyTypeObject *type = Py_TYPE(obj);
    if (type == hk_ndarray_type) {
        return lane_array_fits((PyArrayObject *)obj) ? PyArray_TYPE((PyArrayObject *)obj) : KIND_DECLINED;
    }
    // Exact types only: bool is an int subclass and np.float64 a float subclass.
    if (type == &PyFloat_Type) return KIND_PYTHON_FLOAT;
    if (type == &PyLong_Type) return KIND_PYTHON_INT;
    // An ndarray subclass, a masked array among them, is no NumPy number.
    if (PyType_IsSubtype(type, hk_ndarray_type)) return KIND_DECLINED;
    const int type_num = numpy_scalar_type(obj);
    return type_num < 0 ? KIND_DECLINED : KIND_NUMPY_SCALAR + type_num;
}

static inline bool is_array_kind(int kind) {
    return kind >= 0 && kind < KIND_NUMPY_SCALAR;
}

// Store a Python int in `buffer` as the type `type_num`, if it is exactly
// representable there. Integers must be in range, where NumPy would raise
// OverflowError otherwise. A float type takes magnitudes up to 2^53 (float64)
// or 2^24 (float32), every one of which converts exactly, so no question of
// how NumPy rounds a larger one arises. Returns false, with no exception set,
// for anything else.
static bool python_int_as(PyObject *obj, int type_num, char *buffer) {
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        HK_DECLINE(false);
    }
    switch (type_num) {
    case NPY_DOUBLE:
        if (v > (1LL << DBL_MANT_DIG) || v < -(1LL << DBL_MANT_DIG)) HK_DECLINE(false);
        *(double *)buffer = (double)v;
        return true;
    case NPY_FLOAT:
        if (v > (1LL << FLT_MANT_DIG) || v < -(1LL << FLT_MANT_DIG)) HK_DECLINE(false);
        *(float *)buffer = (float)v;
        return true;
    case NPY_BYTE:
        if (v < INT8_MIN || v > INT8_MAX) HK_DECLINE(false);
        *(int8_t *)buffer = (int8_t)v;
        return true;
    case NPY_UBYTE:
        if (v < 0 || v > UINT8_MAX) HK_DECLINE(false);
        *(uint8_t *)buffer = (uint8_t)v;
        return true;
    case NPY_SHORT:
        if (v < INT16_MIN || v > INT16_MAX) HK_DECLINE(false);
        *(int16_t *)buffer = (int16_t)v;
        return true;
    case NPY_USHORT:
        if (v < 0 || v > UINT16_MAX) HK_DECLINE(false);
        *(uint16_t *)buffer = (uint16_t)v;
        return true;
    case NPY_INT:
        if (v < INT32_MIN || v > INT32_MAX) HK_DECLINE(false);
        *(int32_t *)buffer = (int32_t)v;
        return true;
    case NPY_UINT:
        if (v < 0 || v > (long long)UINT32_MAX) HK_DECLINE(false);
        *(uint32_t *)buffer = (uint32_t)v;
        return true;
    case NPY_LONG:
    case NPY_LONGLONG:
        // Both are 64 bits on every platform the package builds for.
        *(int64_t *)buffer = (int64_t)v;
        return true;
    case NPY_ULONG:
    case NPY_ULONGLONG:
        if (v < 0) HK_DECLINE(false);
        *(uint64_t *)buffer = (uint64_t)v;
        return true;
    default:
        HK_DECLINE(false);
    }
}

// Store a number operand in `buffer` as the loop's type `type_num`. A Python
// float goes to float64 as it is, and to float32 rounded as C rounds it,
// which is what NumPy's conversion does, unless a finite value would become
// an infinity, where NumPy warns. A NumPy number is taken only by a loop of
// its own type, so its bits are copied. Returns false for anything the lane
// leaves to NumPy.
static bool number_as(PyObject *obj, int kind, int type_num, char *buffer) {
    if (kind == KIND_PYTHON_FLOAT) {
        const double v = PyFloat_AS_DOUBLE(obj);
        if (type_num == NPY_DOUBLE) {
            *(double *)buffer = v;
            return true;
        }
        if (type_num == NPY_FLOAT) {
            const float f = (float)v;
            if (isinf(f) && !isinf(v)) HK_DECLINE(false);
            *(float *)buffer = f;
            return true;
        }
        HK_DECLINE(false);
    }
    if (kind == KIND_PYTHON_INT) return python_int_as(obj, type_num, buffer);
    // A NumPy number, whose loop is of its own type: its value is copied as
    // it is.
    PyArray_ScalarAsCtype(obj, buffer);
    return true;
}

// --------------------------------------------------------------- the table

// The first slot to look in for a combination.
static inline size_t lane_slot(PyObject *ufunc, int kind0, int kind1) {
    // Objects are at least 16-byte aligned, so the low bits carry nothing.
    uintptr_t h = ((uintptr_t)ufunc >> 4) * 0x9E3779B97F4A7C15ull;
    h ^= (uintptr_t)(kind0 * 131 + kind1) * 0xBF58476D1CE4E5B9ull;
    return (size_t)(h >> 20) & (LANE_TABLE_SIZE - 1);
}

// Release what one entry holds and mark it free.
static void lane_release(lane_entry *entry) {
    Py_CLEAR(entry->out_descr);
    Py_CLEAR(entry->capsule);
    memset(entry, 0, sizeof *entry);
}

// Find the entry of a combination, or a free entry for it. When its slots are
// all taken by other combinations, the entry in its first slot is released
// and given to it, unless NumPy is being asked about that one, when there is
// none (NULL). A call that has copied an entry's loop holds the capsule, so
// releasing the entry does not free a loop that is running.
static lane_entry *lane_find(PyObject *ufunc, int kind0, int kind1) {
    const size_t first = lane_slot(ufunc, kind0, kind1);
    size_t slot = first;
    for (int probe = 0; probe < LANE_PROBES; probe++, slot = (slot + 1) & (LANE_TABLE_SIZE - 1)) {
        lane_entry *entry = &lane_table[slot];
        if (entry->state == LANE_FREE) return entry;
        if (entry->ufunc == ufunc && entry->kind0 == kind0 && entry->kind1 == kind1) return entry;
    }
    lane_entry *evicted = &lane_table[first];
    if (evicted->state == LANE_RESOLVING) HK_DECLINE(NULL);
    lane_release(evicted);
    return evicted;
}

// Empty the table, releasing what it holds.
static void lane_clear(void) {
    for (size_t i = 0; i < LANE_TABLE_SIZE; i++) lane_release(&lane_table[i]);
}

// The first argument of `_resolve_dtypes_and_context` for one operand: the
// array's or the NumPy number's dtype, or the Python type of a Python number,
// which NumPy takes as a number of no fixed type (NEP 50). A new reference.
static PyObject *resolution_type(int kind) {
    if (kind == KIND_PYTHON_FLOAT) return Py_NewRef((PyObject *)&PyFloat_Type);
    if (kind == KIND_PYTHON_INT) return Py_NewRef((PyObject *)&PyLong_Type);
    const int type_num = is_array_kind(kind) ? kind : kind - KIND_NUMPY_SCALAR;
    return (PyObject *)PyArray_DescrFromType(type_num);
}

// The element size of one input as NumPy passes it to the loop: an array's
// element size, and zero for a number, which NumPy broadcasts.
static npy_intp resolution_stride(int kind) {
    if (!is_array_kind(kind)) return 0;
    PyArray_Descr *descr = PyArray_DescrFromType(kind);
    const npy_intp size = descr->elsize;
    Py_DECREF(descr);
    return size;
}

// Whether NumPy's resolved types let the lane serve the combination. An array
// must not need a cast, nor a NumPy number; a Python number must go to a type
// the lane converts to; the output must be of a type the lane takes. On
// success `entry->scalar_type` is the type a number is converted to.
static bool resolved_fits(PyObject *types, int nin, const int *kinds, lane_entry *entry) {
    entry->scalar_type = -1;
    for (int i = 0; i < nin; i++) {
        PyArray_Descr *descr = (PyArray_Descr *)PyTuple_GET_ITEM(types, i);
        if (!PyArray_DescrCheck((PyObject *)descr) || !lane_type(descr->type_num) ||
            !PyArray_ISNBO(descr->byteorder)) HK_DECLINE(false);
        if (kinds[i] == KIND_PYTHON_FLOAT || kinds[i] == KIND_PYTHON_INT) {
            if (descr->type_num == NPY_BOOL) HK_DECLINE(false);
            entry->scalar_type = descr->type_num;
        } else {
            const int own = is_array_kind(kinds[i]) ? kinds[i] : kinds[i] - KIND_NUMPY_SCALAR;
            if (descr->type_num != own) HK_DECLINE(false);
            if (!is_array_kind(kinds[i])) entry->scalar_type = own;
        }
    }
    PyArray_Descr *out = (PyArray_Descr *)PyTuple_GET_ITEM(types, nin);
    return PyArray_DescrCheck((PyObject *)out) && lane_type(out->type_num) && PyArray_ISNBO(out->byteorder);
}

// Find the legacy loop NumPy wraps for the resolved types: the first entry of
// the ufunc's type table whose types are those, which is the one NumPy's
// legacy wrapper and PyUFunc_ReplaceLoopBySignature both take. Sets
// `legacy_index` to -1 when there is none.
static void note_legacy_loop(PyUFuncObject *ufunc, PyObject *dtypes, lane_entry *entry) {
    entry->legacy_index = -1;
    entry->legacy_function = NULL;
    const int nargs = ufunc->nin + ufunc->nout;
    if (ufunc->functions == NULL || ufunc->types == NULL || PyTuple_GET_SIZE(dtypes) != nargs) return;
    for (int i = 0; i < ufunc->ntypes; i++) {
        bool same = true;
        for (int k = 0; k < nargs && same; k++) {
            same = ufunc->types[i * nargs + k] == ((PyArray_Descr *)PyTuple_GET_ITEM(dtypes, k))->type_num;
        }
        if (same) {
            entry->legacy_index = i;
            entry->legacy_function = ufunc->functions[i];
            return;
        }
    }
}

// Ask NumPy for its loop for one combination and fill the entry. Leaves the
// entry LANE_READY or LANE_DECLINED and returns 0, or leaves an unexpected
// exception set, resets the entry to LANE_FREE, and returns -1.
static int lane_resolve(PyObject *ufunc, int nin, const int *kinds, lane_entry *entry) {
    entry->ufunc = ufunc;
    entry->kind0 = kinds[0];
    entry->kind1 = nin == 2 ? kinds[1] : KIND_NONE;
    entry->state = LANE_RESOLVING;
    int status = 0;
    PyObject *types = PyTuple_New(nin + 1);
    PyObject *strides = PyTuple_New(nin + 1);
    PyObject *resolved = NULL, *filled = NULL, *keywords = NULL;
    if (types == NULL || strides == NULL) goto declined;
    for (int i = 0; i < nin; i++) {
        PyObject *type = resolution_type(kinds[i]);
        PyObject *stride = PyLong_FromSsize_t(resolution_stride(kinds[i]));
        if (type == NULL || stride == NULL) {
            Py_XDECREF(type);
            Py_XDECREF(stride);
            goto declined;
        }
        PyTuple_SET_ITEM(types, i, type);
        PyTuple_SET_ITEM(strides, i, stride);
    }
    PyTuple_SET_ITEM(types, nin, Py_NewRef(Py_None));
    resolved = PyObject_CallMethod(ufunc, "_resolve_dtypes_and_context", "(O)", types);
    if (resolved == NULL || !PyTuple_Check(resolved) || PyTuple_GET_SIZE(resolved) != 2) goto declined;
    PyObject *dtypes = PyTuple_GET_ITEM(resolved, 0);
    PyObject *capsule = PyTuple_GET_ITEM(resolved, 1);
    if (!PyTuple_Check(dtypes) || PyTuple_GET_SIZE(dtypes) != nin + 1 || !PyCapsule_IsValid(capsule, LANE_CAPSULE) ||
        !resolved_fits(dtypes, nin, kinds, entry)) goto declined;
    PyArray_Descr *out = (PyArray_Descr *)PyTuple_GET_ITEM(dtypes, nin);
    // The output's stride is its element size, as for an array input.
    PyObject *out_stride = PyLong_FromSsize_t(out->elsize);
    if (out_stride == NULL) goto declined;
    PyTuple_SET_ITEM(strides, nin, out_stride);
    keywords = Py_BuildValue("{s:O}", "fixed_strides", strides);
    PyObject *method = keywords ? PyObject_GetAttrString(ufunc, "_get_strided_loop") : NULL;
    if (method != NULL) {
        PyObject *call_args = PyTuple_Pack(1, capsule);
        filled = call_args ? PyObject_Call(method, call_args, keywords) : NULL;
        Py_XDECREF(call_args);
        Py_DECREF(method);
    }
    if (filled == NULL) goto declined;
    lane_call_info *info = PyCapsule_GetPointer(capsule, LANE_CAPSULE);
    if (info == NULL || info->strided_loop == NULL || info->requires_pyapi) goto declined;
    note_legacy_loop((PyUFuncObject *)ufunc, dtypes, entry);
    entry->info = info;
    entry->capsule = Py_NewRef(capsule);
    entry->out_descr = (PyArray_Descr *)Py_NewRef((PyObject *)out);
    entry->state = LANE_READY;
    goto done;
declined:
    if (PyErr_Occurred() && !hk_is_decline_error()) {
        entry->state = LANE_FREE;
        status = -1;
    } else {
        PyErr_Clear();
        entry->state = LANE_DECLINED;
    }
done:
    Py_XDECREF(types);
    Py_XDECREF(strides);
    Py_XDECREF(resolved);
    Py_XDECREF(filled);
    Py_XDECREF(keywords);
    return status;
}

// ---------------------------------------------------------------- the lane

// On x86-64, the x87 status word's flags for invalid (0x01), divide by zero
// (0x04), overflow (0x08) and underflow (0x10): the same bits as MXCSR's.
#define LANE_X87_REPORTED 0x1d

// The x87 status word. NumPy's loops compute in SSE and AVX, but where a
// loop finds an error itself (an integer that overflows or divides by zero,
// a float32 exp whose vector code detects overflow) it raises the flag with
// the C library's feraiseexcept, and glibc on x86-64 raises overflow and
// underflow by setting them in the x87 status word, not in MXCSR (invalid
// and divide by zero it raises with an SSE division). NumPy's fetestexcept
// reads both registers; so must the lane.
#if defined(__x86_64__)
static inline unsigned int lane_x87_status(void) {
    unsigned short status;
    __asm__ volatile("fnstsw %0" : "=m"(status) : : "memory");
    return status;
}
#endif

// Clear the floating-point flags NumPy reports, in every register NumPy's
// loops may raise them in: as NumPy does before calling a loop, so a flag an
// earlier call left in the x87 status word is not reported for this one.
// Each register is written only when one of the flags is set.
static inline void lane_clear_float_errors(void) {
    hk_clear_reported_float_flags();
#if defined(__x86_64__)
    // fnclex clears every x87 exception flag, the precision flag among them,
    // which NumPy does not report.
    if (lane_x87_status() & LANE_X87_REPORTED) __asm__ volatile("fnclex" : : : "memory");
#endif
}

// The floating-point exceptions NumPy reports that are raised now, as NumPy's
// NPY_FPE_* bits, read from the status registers directly (see
// hk_clear_float_flags for why not the C library; on x86-64 that is MXCSR and
// the x87 status word, see lane_x87_status). The flags are left as they are.
static inline int lane_float_errors(void) {
#if defined(__aarch64__)
    uint64_t fpsr;
    __asm__ volatile("mrs %0, fpsr" : "=r"(fpsr) : : "memory");
    // FPSR: IOC (invalid) bit 0, DZC (divide by zero) bit 1, OFC (overflow)
    // bit 2, UFC (underflow) bit 3.
    return ((fpsr & 0x1) ? NPY_FPE_INVALID : 0) | ((fpsr & 0x2) ? NPY_FPE_DIVIDEBYZERO : 0) |
           ((fpsr & 0x4) ? NPY_FPE_OVERFLOW : 0) | ((fpsr & 0x8) ? NPY_FPE_UNDERFLOW : 0);
#elif defined(__x86_64__)
    const unsigned int csr = _mm_getcsr() | (lane_x87_status() & LANE_X87_REPORTED);
    // MXCSR and the x87 status word alike: IE (invalid) bit 0, ZE (divide by
    // zero) bit 2, OE (overflow) bit 3, UE (underflow) bit 4.
    return ((csr & 0x01) ? NPY_FPE_INVALID : 0) | ((csr & 0x04) ? NPY_FPE_DIVIDEBYZERO : 0) |
           ((csr & 0x08) ? NPY_FPE_OVERFLOW : 0) | ((csr & 0x10) ? NPY_FPE_UNDERFLOW : 0);
#else
    const int raised = fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
    return ((raised & FE_INVALID) ? NPY_FPE_INVALID : 0) | ((raised & FE_DIVBYZERO) ? NPY_FPE_DIVIDEBYZERO : 0) |
           ((raised & FE_OVERFLOW) ? NPY_FPE_OVERFLOW : 0) | ((raised & FE_UNDERFLOW) ? NPY_FPE_UNDERFLOW : 0);
#endif
}

// The output a call names, positionally or as `out=`: NULL when it names none
// (or None), the output when it is one the lane can write, and `declined`
// otherwise. `nargs` and `kwnames` are the call's.
static PyObject *given_output(PyObject *callable, PyObject *const *args, Py_ssize_t nargs, int nin,
                              PyObject *kwnames, bool *declined) {
    *declined = false;
    PyObject *out = NULL;
    if (nargs == nin + 1) {
        for (int i = 0; i < LANE_POSITIONAL_DEPRECATED; i++) {
            if (callable == positional_deprecated[i]) {
                *declined = true;
                HK_DECLINE(NULL);
            }
        }
        out = args[nin];
    }
    if (kwnames != NULL) {
        // Only `out=` is taken, and not together with a positional output.
        if (PyTuple_GET_SIZE(kwnames) != 1 || nargs != nin ||
            !hk_text_is(PyTuple_GET_ITEM(kwnames, 0), "out")) {
            *declined = true;
            HK_DECLINE(NULL);
        }
        out = args[nargs];
        if (PyTuple_CheckExact(out)) {
            if (PyTuple_GET_SIZE(out) != 1) {
                *declined = true;
                HK_DECLINE(NULL);
            }
            out = PyTuple_GET_ITEM(out, 0);
        }
    }
    if (out == NULL || out == Py_None) HK_DECLINE(NULL);
    if (!lane_array(out) ||
        ((unsigned int)PyArray_FLAGS((PyArrayObject *)out) & (NPY_ARRAY_WRITEABLE | LANE_WARN_ON_WRITE)) !=
            NPY_ARRAY_WRITEABLE) {
        *declined = true;
    }
    return out;
}

// True when an input array may be read while the output is written: the two
// are the same memory, element for element, or they do not overlap.
static inline bool may_share(PyArrayObject *input, PyArrayObject *out) {
    const char *in_start = PyArray_BYTES(input), *out_start = PyArray_BYTES(out);
    const npy_intp in_bytes = PyArray_NBYTES(input), out_bytes = PyArray_NBYTES(out);
    if (in_start == out_start && in_bytes == out_bytes) return true;
    return in_start + in_bytes <= out_start || out_start + out_bytes <= in_start;
}

// The call function of every hooked ufunc.
static PyObject *call_lane(HK_VECTORCALL_PARAMETERS) {
    // Every ufunc call in the process comes through here, most of them to
    // be declined: see operand_kind.
    PyUFuncObject *ufunc = (PyUFuncObject *)callable;
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    const int nin = ufunc->nin;
    if (nargs != nin && nargs != nin + 1) goto pass;
    PyObject *given = NULL;
    if (nargs != nin || kwnames != NULL) {
        bool declined;
        given = given_output(callable, args, nargs, nin, kwnames, &declined);
        if (declined) goto pass;
    }

    // The inputs, and the array that gives the result its shape.
    int kinds[2] = {KIND_NONE, KIND_NONE};
    PyArrayObject *shape = NULL;
    for (int i = 0; i < nin; i++) {
        kinds[i] = operand_kind(args[i]);
        if (kinds[i] == KIND_DECLINED) goto pass;
        if (is_array_kind(kinds[i]) &&
            (shape == NULL || PyArray_NDIM((PyArrayObject *)args[i]) > PyArray_NDIM(shape))) {
            shape = (PyArrayObject *)args[i];
        }
    }
    if (shape == NULL) goto pass;
    const int ndim = PyArray_NDIM(shape);
    const npy_intp *dims = PyArray_DIMS(shape);
    const npy_intp total = PyArray_SIZE(shape);

    // Each array is of the result's shape, or a row: the trailing part of it.
    // NumPy copies a row, repeated, into a buffer of whole rows: one loop call
    // when the result fits in it, which is the only case the lane takes. Its
    // iterator drops dimensions of one, so a row of one element is a stride
    // of zero over the column instead, and is left to NumPy too.
    int row_input = -1;
    for (int i = 0; i < nin; i++) {
        if (!is_array_kind(kinds[i])) continue;
        PyArrayObject *array = (PyArrayObject *)args[i];
        const int own = PyArray_NDIM(array);
        if (memcmp(PyArray_DIMS(array), dims + (ndim - own), own * sizeof(npy_intp)) != 0) goto pass;
        if (own == ndim) continue;
        const npy_intp length = PyArray_SIZE(array);
        if (length < 2 || total > (LANE_BUFFER_ELEMENTS / length) * length) goto pass;
        row_input = i;
    }

    lane_entry *entry = lane_find(callable, kinds[0], kinds[1]);
    if (entry == NULL || entry->state == LANE_RESOLVING) goto pass;
    // A legacy loop replaced since NumPy was asked: ask again.
    if (entry->state == LANE_READY && entry->legacy_index >= 0 &&
        ufunc->functions[entry->legacy_index] != entry->legacy_function) {
        lane_release(entry);
    }
    if (entry->state == LANE_FREE) {
        if (lane_resolve(callable, nin, kinds, entry) != 0) return NULL;
    }
    if (entry->state != LANE_READY) goto pass;

    PyArrayObject *out = NULL;
    if (given != NULL) {
        out = (PyArrayObject *)given;
        if (PyArray_NDIM(out) != ndim || memcmp(PyArray_DIMS(out), dims, ndim * sizeof(npy_intp)) != 0 ||
            PyArray_TYPE(out) != entry->out_descr->type_num) goto pass;
        for (int i = 0; i < nin; i++) {
            if (is_array_kind(kinds[i]) && !may_share((PyArrayObject *)args[i], out)) goto pass;
        }
    }

    // The loop's arguments: each array's data and element size, a number
    // converted into a buffer with a stride of zero, as NumPy passes them.
    char scalar[2][LANE_SCALAR_BYTES];
    char *data[3];
    npy_intp strides[3];
    for (int i = 0; i < nin; i++) {
        if (is_array_kind(kinds[i])) {
            data[i] = PyArray_BYTES((PyArrayObject *)args[i]);
            strides[i] = PyArray_ITEMSIZE((PyArrayObject *)args[i]);
        } else {
            if (!number_as(args[i], kinds[i], entry->scalar_type, scalar[i])) goto pass;
            data[i] = scalar[i];
            strides[i] = 0;
        }
    }

    // A row, repeated to the result's length, as NumPy's buffer holds it:
    // on the stack when it fits there.
    char stack_rows[HK_STACK_SCRATCH_BYTES];
    char *rows = NULL;
    if (row_input >= 0) {
        PyArrayObject *row = (PyArrayObject *)args[row_input];
        const npy_intp row_bytes = PyArray_NBYTES(row);
        const npy_intp bytes = total * PyArray_ITEMSIZE(row);
        rows = bytes <= (npy_intp)sizeof stack_rows ? stack_rows : PyMem_Malloc(bytes);
        if (rows == NULL) return PyErr_NoMemory();
        for (npy_intp offset = 0; offset < bytes; offset += row_bytes) memcpy(rows + offset, data[row_input], row_bytes);
        data[row_input] = rows;
    }

#if HK_LANE_ELIDE_PLATFORM
    const bool probe_call = out == NULL && elide_is_probe_call(args, nin);
#endif
    if (out == NULL) {
#if HK_LANE_ELIDE_PLATFORM
        if (probe_call) {
            elide_record_probe((void **)__builtin_frame_address(0));
        } else if (elide_may_reuse() && row_input < 0) {
            PyArrayObject *cand = NULL;
            for (int i = 0; i < nin; i++) {
                if (!is_array_kind(kinds[i])) continue;
                PyArrayObject *arr = (PyArrayObject *)args[i];
                if (elide_is_unique_temp((PyObject *)arr) && PyArray_TYPE(arr) == entry->out_descr->type_num &&
                    ((unsigned int)PyArray_FLAGS(arr) &
                     (NPY_ARRAY_OWNDATA | NPY_ARRAY_WRITEABLE | LANE_WARN_ON_WRITE | NPY_ARRAY_WRITEBACKIFCOPY)) ==
                        (NPY_ARRAY_OWNDATA | NPY_ARRAY_WRITEABLE) &&
                    PyArray_BASE(arr) == NULL && (nin == 1 || args[0] != args[1]) &&
                    !elide_has_weakrefs((PyObject *)arr)) {
                    cand = arr;
                    break;
                }
            }
            if (cand != NULL && elide_caller_ok((void **)__builtin_frame_address(0))) {
                out = cand;
                Py_INCREF(out);
                if (elide_stage == ELIDE_VERIFYING) elide_hits++;
            }
        }
#endif
        if (out == NULL) {
            Py_INCREF(entry->out_descr);
            out = (PyArrayObject *)PyArray_NewFromDescr(hk_ndarray_type, entry->out_descr, ndim, (npy_intp *)dims, NULL,
                                                        NULL, 0, NULL);
            if (out == NULL) {
                if (rows != stack_rows) PyMem_Free(rows);
                HK_DECLINE(NULL);
            }
        }
    } else {
        Py_INCREF(out);
    }
    data[nin] = PyArray_BYTES(out);
    strides[nin] = entry->out_descr->elsize;

    // Copied out of the entry, which another thread may clear while the
    // interpreter lock is released; the capsule keeps the loop alive.
    lane_call_info *info = entry->info;
    PyObject *capsule = Py_NewRef(entry->capsule);
    const bool test_flags = !info->no_floatingpoint_errors;
    if (test_flags) lane_clear_float_errors();
    npy_intp count = total;
    PyThreadState *released = total > LANE_THREADS_ELEMENTS ? PyEval_SaveThread() : NULL;
    const int status = info->strided_loop(info->context, data, &count, strides, info->auxdata);
    if (released != NULL) PyEval_RestoreThread(released);
    Py_DECREF(capsule);
    if (rows != stack_rows) PyMem_Free(rows);

    if (status < 0 || PyErr_Occurred()) {
        // NumPy raises the loop's error and returns nothing; the output
        // keeps what the loop wrote, as NumPy's would.
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "a ufunc loop failed without an error");
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    if (test_flags) {
        const int raised = lane_float_errors();
        if (raised != 0) {
            lane_clear_float_errors();
            // NumPy's own handler: warns, raises, calls or ignores as
            // np.errstate says, with the ufunc's name in the message.
            if (PyUFunc_GiveFloatingpointErrors(ufunc->name ? ufunc->name : "<unnamed>", raised) < 0) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
        }
    }
#if HK_LANE_ELIDE_PLATFORM
    if (!probe_call) hk_take(HK_UFUNC_LANE);
#else
    hk_take(HK_UFUNC_LANE);
#endif
    return (PyObject *)out;
pass:
    // NumPy's call may reach a loop's hook (hook_loop.c), which can still
    // take it: a profile gives the call that hook's outcome.
    return hk_pass_through(HK_OP_UFUNC, lane_original(callable, args, nargsf, kwnames));
}

// ---------------------------------------------------------------- the hook

// Whether a ufunc is one the lane serves: one or two inputs, one output, no
// core dimensions, and NumPy's own call function. Another call function
// means someone else has changed the ufunc, and it is left alone.
static bool lane_ufunc(PyObject *obj, vectorcallfunc original) {
    if (Py_TYPE(obj) != &PyUFunc_Type) HK_DECLINE(false);
    PyUFuncObject *ufunc = (PyUFuncObject *)obj;
    return (ufunc->nin == 1 || ufunc->nin == 2) && ufunc->nout == 1 && !ufunc->core_enabled &&
           ufunc->vectorcall == original;
}

// Whether this NumPy's `_resolve_dtypes_and_context` answers with a capsule
// of the name the lane reads. Returns 0, or -1 with an exception set.
static int check_interface(PyObject *add) {
    PyObject *f8 = (PyObject *)PyArray_DescrFromType(NPY_DOUBLE);
    PyObject *types = f8 ? PyTuple_Pack(3, f8, f8, Py_None) : NULL;
    PyObject *answer = types ? PyObject_CallMethod(add, "_resolve_dtypes_and_context", "(O)", types) : NULL;
    Py_XDECREF(f8);
    Py_XDECREF(types);
    if (answer == NULL) return -1;
    const bool named = PyTuple_Check(answer) && PyTuple_GET_SIZE(answer) == 2 &&
                       PyCapsule_IsValid(PyTuple_GET_ITEM(answer, 1), LANE_CAPSULE);
    Py_DECREF(answer);
    if (!named) {
        PyErr_SetString(PyExc_RuntimeError, "this NumPy's ufunc call information is not a " LANE_CAPSULE " capsule");
        return -1;
    }
    return 0;
}

static int ufunc_remove(int index);

// Point every ufunc of the `numpy` module at the lane. See hk_hook.apply.
static int ufunc_apply(int index) {
    (void)index;
    PyObject *numpy = PyImport_ImportModule("numpy");
    if (numpy == NULL) return -1;
    // The module's own dictionary, not dir() and getattr(): NumPy imports a
    // submodule on first access to its name, and nothing here should.
    PyObject *namespace = PyModule_GetDict(numpy);
    PyObject *add = namespace ? PyDict_GetItemString(namespace, "add") : NULL;
    if (add == NULL || Py_TYPE(add) != &PyUFunc_Type || ((PyUFuncObject *)add)->vectorcall == NULL) {
        PyErr_SetString(PyExc_TypeError, "numpy.add is not a ufunc with a call function");
        Py_DECREF(numpy);
        return -1;
    }
    // `np.add`'s call function is the one every ufunc NumPy makes starts with.
    const vectorcallfunc original = ((PyUFuncObject *)add)->vectorcall;
    PyObject *list = NULL;
    if (check_interface(add) != 0) goto failed;
    list = PyList_New(0);
    if (list == NULL) goto failed;
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (PyDict_Next(namespace, &position, &key, &value)) {
        if (!lane_ufunc(value, original)) continue;
        const int present = PySequence_Contains(list, value);
        if (present < 0 || (present == 0 && PyList_Append(list, value) != 0)) goto failed;
    }
    lane_clear();
    lane_original = original;
    for (int i = 0; i < LANE_POSITIONAL_DEPRECATED; i++) {
        positional_deprecated[i] = PyDict_GetItemString(namespace, POSITIONAL_DEPRECATED_NAMES[i]);
    }
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(list); i++) {
        ((PyUFuncObject *)PyList_GET_ITEM(list, i))->vectorcall = call_lane;
    }
    hooked = list;
    if (elide_calibrate(numpy) != 0) {
        ufunc_remove(index);
        Py_DECREF(numpy);
        return -1;
    }
    Py_DECREF(numpy);
    return 0;
failed:
    Py_XDECREF(list);
    Py_DECREF(numpy);
    return -1;
}

// Put NumPy's call function back in every hooked ufunc. See hk_hook.remove.
// Returns 0 if any of them no longer held the lane, which is then left as it is.
static int ufunc_remove(int index) {
    (void)index;
    if (hooked == NULL) return 0;
    int restored = 1;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(hooked); i++) {
        PyUFuncObject *ufunc = (PyUFuncObject *)PyList_GET_ITEM(hooked, i);
        if (ufunc->vectorcall == call_lane) {
            ufunc->vectorcall = lane_original;
        } else {
            restored = 0;
        }
    }
    Py_CLEAR(hooked);
    memset(positional_deprecated, 0, sizeof positional_deprecated);
    elide_disable();
    lane_clear();
    return restored;
}

hk_hook hk_ufunc_hooks[] = {
    {"ufunc.call", ufunc_apply, ufunc_remove, 0, false},
    {NULL, NULL, NULL, 0, false},
};
