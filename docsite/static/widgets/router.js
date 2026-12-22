// Which hook catches a NumPy call, and what serves it.
//
// The reader picks a statement and describes the array; the figure draws the
// path the call takes: the statement, each hook it meets with the checks that
// hook makes, the NumPy code that runs between two hooks, and where the call
// ends: in a kernel, in a loop built into hotkernels, in NumPy's own inner
// loop called directly, or in NumPy's own code exactly as before.
//
// The rules are those of the binding, hotkernels/src/hotkernels/_binding/,
// and of the table "Which hook serves which kernel" in docs/delivery-design.md.
// Each entry of STATEMENTS names the code its conditions come from. When the
// binding changes what a call needs or where it goes, this file changes with
// it (AGENTS.md, "Documentation moves with the change"). `uv run delivery
// copies` checks the kernels it names, the element types it offers for each
// operation, C_KERNELS and every numeric constant against hooks.py and the
// binding's C; a new constant names its #define in LIMITS of
// delivery/copies.py.

import { h, seg } from "./util.js";

// Most elements the ufunc lane takes (LANE_MAX_ELEMENTS in hook_ufunc.c).
const LANE_MAX_N = 16384;
// Most elements the binding's int64 clip and float64 round loops take
// (CLIP_I64_MAX_N in hook_function.c, ROUND_F64_MAX_N in hook_method.c).
const SHORT_LOOP_MAX_N = 4096;
// Most elements the binding's int64 sum loop and its float64-to-float32 and
// int16-to-int64 cast loops take (SUM_I64_MAX_N in hook_function.c,
// CAST_F64_F32_MAX_N and CAST_I16_I64_MAX_N in hook_method.c). The sum's and
// the float64 cast's differ by architecture; the figure's two sizes, 16 and
// 1,048,576 elements, fall on the same side of both.
const SUM_I64_MAX_N = { arm: 4096, x86: 65536 };
const CAST_F64_F32_MAX_N = { arm: 1024, x86: 131072 };
const CAST_I16_I64_MAX_N = 1024;
// The text of a limit that differs by architecture, and whether n is within it on both.
const archLimit = (prefix, max, rest) => ({
  text: `${prefix}at most ${max.arm.toLocaleString("en-US")} elements on Apple Silicon and ${max.x86.toLocaleString("en-US")} on x86-64; ${rest}`,
  ok: (n) => n <= Math.min(max.arm, max.x86),
});
// Fewest elements the stable argsort kernels take (ARGSORT_MIN_N in
// hook_method.c), by architecture; the figure's two sizes fall on the same
// side of both.
const ARGSORT_MIN_N = { arm: 128, x86: 256 };
// Fewest elements an argsort of the default kind is taken at
// (ARGSORT_DEFAULT_MIN_N in hook_method.c; on x86-64 none is taken, and its
// value there is unused), and how many elements the test
// for ties looks at before the sort (HK_TIE_SAMPLE in binding.h).
const ARGSORT_DEFAULT_MIN_N = { arm: 128, x86: 256 };
const TIE_SAMPLE = 1024;
// Fewest elements from which the default kind on Apple Silicon takes an array
// nearly in order whose stray elements belong far from where they are
// (ARGSORT_DEFAULT_SPREAD_MIN_N in hook_method.c); x86-64 never does.
const ARGSORT_DEFAULT_SPREAD_MIN_N = 4096;
// Fewest elements a stable sort of values and a key of np.lexsort take
// (HK_SORT_STABLE_MIN_N in binding.h, LEXSORT_MIN_N in sort_stable.c).
const SORT_STABLE_MIN_N = { arm: 128, x86: 256 };
const LEXSORT_MIN_N = { arm: 128, x86: 256 };
// The text of a lower limit that differs by architecture, and whether n is within it on both.
const archMin = (min, rest = "") => ({
  text: `at least ${min.arm.toLocaleString("en-US")} elements on Apple Silicon and ${min.x86.toLocaleString("en-US")} on x86-64${rest}`,
  ok: (n) => n >= Math.max(min.arm, min.x86),
});
// Most columns the short-row sorts take (SORT_ROWS_MAX_COLS in sort_rows.c).
const SORT_ROWS_MAX_COLS = 16;
// Fewest elements and sampling parameters for wide-range unique radix deduplication
// (UNIQUE_RADIX_* in hook_function.c).
const UNIQUE_RADIX_MIN_N = 256;
const UNIQUE_RADIX_SAMPLE = 64;
const UNIQUE_RADIX_MIN_DISTINCT = 16;
// Transform size bounds for the inexact FFT hooks (fft.c).
const FFT_MAX_N = 1048576;
const FFT_COLS_MAX_ROWS = 262144;
const FFT_RFFT_MIN_N = 4;
// Largest |k| routed to pow_int_inexact_f64 (POW_INT_MAX_ABS_K in hook_loop.c).
const POW_INT_MAX_ABS_K = 16;
// Fewest elements routed to standard_normal_f64 / standard_normal_f32,
// normal_f64, uniform_f64, standard_exponential_f64 / standard_exponential_f32,
// exponential_f64, random_f64 / random_f32, and the integers_* loops
// (hook_random.c).
const STANDARD_NORMAL_MIN_N = 256;
const NORMAL_MIN_N = 256;
const UNIFORM_MIN_N = 256;
const STANDARD_EXPONENTIAL_MIN_N = 256;
const EXPONENTIAL_MIN_N = 256;
const RANDOM_MIN_N = 256;
const INTEGERS_MIN_N = 1;
// Fewest elements routed to legacy_random_sample_f64 and
// legacy_standard_normal_f64 (hook_random.c).
const LEGACY_RANDOM_SAMPLE_MIN_N = 256;
const LEGACY_STANDARD_NORMAL_MIN_N = 256;
// Fewest elements the in-place loops take, and their size,
// by element type (INPLACE_MIN_N_F64 and INPLACE_MIN_N_F32 in hook_loop.c).
const INPLACE_MIN_N = { float64: 131072, float32: 65536 };
const INPLACE_MIN_TEXT = { float64: "1 MB", float32: "256 KB" };
// Bytes per element of the types the in-place loops take.
const INPLACE_BYTES = { float64: 8, float32: 4 };
// The two array sizes the reader can choose between.
const SIZES = [16, 1048576];
// On x86-64 the reduceat hook leaves long runs of a large array to NumPy,
// where check_ahead_nan on maximum/minimum reads the array twice: above
// REDUCEAT_ANY_RUN_MAX_N elements, runs averaging more than
// REDUCEAT_MAX_MEAN_RUN (hook_method.c, reduceat_runs_too_long). Apple
// Silicon takes every run length.
const REDUCEAT_ANY_RUN_MAX_N = 16384;
const REDUCEAT_MAX_MEAN_RUN = 512;
// The reduceat statements' extra question: how long the runs are, and on which machine.
const REDUCEAT_RUNS = { label: "Runs", options: [
  { label: "16 elements", ok: true },
  { label: "4,096 elements, Apple Silicon", ok: true },
  { label: "4,096 elements, x86-64", ok: true, long: true, x86: true },
] };

// The reduceat hook's check of the run length, which the array's size decides with the runs.
function reduceatRunCheck(c) {
  const declined = Boolean(c.extra.long && c.extra.x86) && c.n > REDUCEAT_ANY_RUN_MAX_N;
  return check(`on x86-64, x has at most ${REDUCEAT_ANY_RUN_MAX_N.toLocaleString("en-US")} elements or runs averaging at most ${REDUCEAT_MAX_MEAN_RUN} (len(x) // len(starts)); Apple Silicon takes every run length`, !declined);
}

// The kinds of hook, as report() and hooks.py name them, and what each one changed.
const HOOKS = {
  function: { name: "Function hook", pointer: "The call pointer inside the NumPy function object, the one CPython calls it through, was changed. The function is still the same object, so names imported before install() reach the hook too." },
  method: { name: "Method hook", pointer: "The C function pointer in the method's entry of its type's method table was changed. Every way of calling the method, a bound method saved earlier included, reads it at the time of the call." },
  index: { name: "Indexing hook", pointer: "One of the two pointers behind a[i] and a[i] = v in ndarray's type was changed. Every index operation passes it; one whose index is not an array leaves after one comparison, and an array index goes on only if it holds booleans or np.intp positions." },
  slot: { name: "Type-slot hook", pointer: "An entry in the element type's own table of functions was changed: argmax, argmin, or the stable kind's argsort, which np.lexsort calls." },
  loop: { name: "Inner-loop hook", pointer: "The ufunc's loop for this element type was replaced, through the interface NumPy provides for it." },
  ufunc: { name: "Ufunc call hook", pointer: "The call pointer inside each of NumPy's ufunc objects was changed. ndarray's operators, a + b and a > 0 among them, call through it too." },
  bottleneck: { name: "bottleneck hook", pointer: "The call pointer inside bottleneck's function object was set. bottleneck leaves it empty, and CPython then calls the function another way, which is where a call the hook does not take goes." },
};

// Kernels written in C rather than assembly, and on which architecture.
const C_KERNELS = {
  cast_u8_f32: "ARM64",
  maskfill_f32: "x86-64", bincount_u8: "x86-64", count_nonzero_f64: "x86-64", clip_f64: "x86-64",
  argsort_f64: "both", argsort_i64: "both", argsort_u64: "both",
  argsort_f32: "both", argsort_i32: "both", argsort_u32: "both",
  unique_i32: "both", unique_counts_i32: "both", unique_inverse_i32: "both",
  nanmean_cols_f64: "both", nanstd_cols_f64: "both",
  nanmean_all_f64: "ARM64", nanstd_all_f64: "ARM64",
};

// What can serve a call.
const kernel = (name, how = "") => ({ kind: "kernel", name, how });
const inexactKernel = (name) => ({ kind: "kernel", name, how: "", inexact: true });
const builtin = (name, how = "") => ({ kind: "builtin", name, how });
const LANE = { kind: "lane", name: "ufunc_lane" };
// NumPy's own loop of a ufunc whose loop the binding replaced, called by the
// reduceat hook once per run (hook_method.c, try_reduceat_loop).
const OWN_LOOP = { kind: "ownloop", name: "NumPy's loop" };

// An element type the reader can pick: its label, what serves it, and what more it needs.
const T = (label, serve, more = {}) => ({ label, serve, ...more });
const OTHER = T("another type", null);

// Wording shared by several statements.
const MASK_DECLINE = "a mask byte above 1 may decline inside the kernel on ARM64 and go to NumPy";
// How the int64 argsort kernel serves times (sort_stable.c, "times"): NaT is
// the int64 minimum and sorts last, which the keys the kernel is given do.
const TIME_HOW = "on keys that keep the times' order and put NaT after the latest of them";
// One-dimensional nonzero: nonzero_from_bool on both architectures, given the
// index of each piece's first byte (docs/nonzero-from-design.md).
const NONZERO_1D_HOW = "in pieces as long as the room left in the result, each given the index of its first byte";
const NONZERO_LAYOUT = "mask is contiguous and one-dimensional, or a C-ordered matrix (served by nonzero_2d_bool)";
const SKIPPED = "Skipped: the hook answered before it ran. On a small array the wrapper is most of the cost of the call.";
const SLOT_NOTE = "NumPy calls this entry with one contiguous run of elements, having copied the data first if the array was strided. The array's class no longer matters here.";
const LOOP_NOTE = "The loop runs after NumPy's own checking, so the array's class does not matter here.";
const MASK_TYPES = [
  T("float64 or int64", kernel("compress_f64")), T("float32 or int32", kernel("compress_f32")),
  T("int16 or uint16", kernel("compress_i16")), T("uint8, int8 or bool", kernel("compress_u8")), OTHER,
];
const MASK_TYPE_TEXT = "elements are float64, int64, float32, int32, int16, uint16, uint8, int8 or bool: the compress kernels move them as 8-, 4-, 2- and 1-byte patterns";
const FILL_TYPES = [
  T("float64 or int64 (scalar v)", kernel("maskfill_f64")),
  T("float32 or int32 (scalar v)", kernel("maskfill_f32")),
  T("float64, int64 or uint64 (1D array v)", builtin("maskscatter_64", "two-pass scatter over non-zero mask chunks")),
  T("float32, int32 or uint32 (1D array v)", builtin("maskscatter_32", "two-pass scatter over non-zero mask chunks")),
  OTHER,
];
const FILL_TYPE_TEXT = "elements are float64, int64, float32 or int32 for scalar v (maskfill kernels), or float64, int64, uint64, float32, int32 or uint32 for a 1D array v of x's exact type (maskscatter loops)";
const FILL_VALUE = "v is a value it takes for x's type: a Python float or int for float64; for int64 and int32 a Python int in range or the array's own scalar type (see Get started)";
const SCATTER_TYPES = [T("float64, int64 or uint64", builtin("scatter_f64", "in the index's order")), T("float32, int32 or uint32", builtin("scatter_f32", "in the index's order")), OTHER];
const SCATTER_TYPE_TEXT = "elements are float64, int64, uint64, float32, int32 or uint32: the binding's scatter loops move them as 8- and 4-byte patterns";
const SCATTER_INDEX = { label: "Positions", options: [{ label: "all in range", ok: true }, { label: "one negative", ok: false }, { label: "one past the end", ok: false }],
  check: "every position is from 0 to the length of x less one (the whole index is read before anything is written; NumPy wraps a negative one and refuses one past the end)" };
const SCATTER_DETOUR = "about 1 ns, and with a position out of range the read of the index up to it";
const SCATTER_GIVEN = "the index is a plain, aligned np.intp (int64) array in C order, and v an array of x's exact type with one value per position, or a number x[mask] = v takes for x's type (not for the unsigned types); none of the three shares memory with another";
const NAN_LAYOUT = "x is C- or F-contiguous, of any shape, aligned or not";
const NAN_RESULT = "the result is finite and the kernel raised no flag NumPy reports (an underflow, a signalling NaN): otherwise it is dropped and NumPy computes the call and warns";
const LANE_GIVEN = ["no keyword but out, which is the first input itself or an array clear of the inputs"];
const SORT_ROWS_GIVEN = [
  "axis left out, or the number 1 or -1; no order; kind left out or one of NumPy's four names in full, or stable=True or False",
  "a float64 row holding a NaN or zeros of both signs is sorted by NumPy inside the call: the order of those is its own",
];
const STABLE_KIND = { label: "Sort kind", options: [{ label: "kind=\"stable\"", ok: true }, { label: "the default kind", ok: false }], check: "the sort is stable: kind is \"stable\" or \"mergesort\", or stable=True. The default kind's order of equal elements is NumPy's quicksort's" };
const STABLE_SORT_HOW = "the elements moved through its answer, each as its own bits";
const STABLE_SORT_GIVEN = [
  "no order or descending; axis left out, 0 or -1; for x.sort in place, x is writable",
  "the memory it borrows, 32 bytes an element, can be had; an array already sorted, or in strictly descending order, is answered without sorting, and one nearly in order is NumPy's",
];
const TAKE_TYPES = [
  T("float64, int64 or uint64", builtin("take_64", "rows copied in pieces of a fixed size")),
  T("float32, int32 or uint32", builtin("take_32", "rows copied in pieces of a fixed size")), OTHER,
];
const TAKE_TYPE_TEXT = "elements are integers or floats of 4 or 8 bytes: the loop moves rows as bytes";
const TAKE_INDEX = "idx is a plain ndarray of np.intp (int64), contiguous and aligned, with at least one dimension and one element";
const TAKE_DETOUR = "about 1 ns when a check before the loop fails; when an index fails, the loop's work up to that index as well";
const TAKE_EXTRA = {
  label: "Indices",
  options: [{ label: "all in range", ok: true }, { label: "one negative", ok: false }, { label: "one past the end", ok: false }],
  check: "every index is from 0 to the number of rows less one (read as the loop goes: at the first that is not, the loop's own result is dropped and NumPy wraps the negative index or raises IndexError)",
};

function check(label, ok) {
  return { label, ok };
}

// The checks most hooks make, in the order they make them. `c` is the call
// described by the controls (see route); `layout` says how the layout check reads.
function common(c, { layout, given = [], size = null }) {
  const s = c.statement;
  const list = [
    check(s.plainText || `${s.array} is exactly an ndarray, not a subclass`, c.plain),
    check(s.typeText, c.typeOk),
    check(c.type.layout || layout, c.layoutOk),
  ];
  if (size) list.push(check(size.text, size.ok(c.n)));
  if (c.type.limit) list.push(check(c.type.limit.text, c.type.limit.ok(c.n)));
  list.push(...given.map((label) => check(label, true)));
  list.push(...(c.type.given || []).map((label) => check(label, true)));
  if (c.extra && s.extra.check) list.push(check(s.extra.check, c.extra.ok));
  if (c.type.serve && c.type.serve.inexact && c.typeOk) {
    list.push(check("the kernel raised no floating-point flag (if it does, its output is dropped and NumPy computes the result)", true));
  }
  return list;
}

// The type slot under argmax and argmin, which NumPy reaches whatever spelling passed the call on.
function slotStage(via, rows = false) {
  return {
    hook: "slot", via, note: SLOT_NOTE, applies: (c) => c.type.k !== undefined,
    checks: () => [check(`a run of any length: the kernel runs without the interpreter lock, as NumPy's own loop does, and is faster than it on short runs too`, true)],
    serve: (c) => kernel(c.type.k, rows ? "once per row" : ""),
  };
}

// A float64 comparison: hook_ufunc.c call_lane; below it hook_loop.c, the
// loops of the six comparisons, ARM64 only (HK_COMPARE_LOOP). The lane calls
// the loop NumPy would run, which on Apple Silicon is the binding's, so a
// small call ends there too.
//   code         the statement
//   laneLayout   how the lane's layout check reads
//   laneGiven    the lane's other conditions, shown as met
//   via          what NumPy does between the lane and the loop
//   loopLayout   the loop's checks of the operands' steps, which the layout decides
function compareStatement(code, laneLayout, laneGiven, via, loopLayout) {
  const loopServe = (c) => builtin(c.type.compare, "16 elements at a time");
  return {
    family: ELEM, code, array: "x", plainText: code.includes("y") ? "x and y are exactly ndarrays, not subclasses" : undefined,
    detour: "3 to 4 ns",
    types: [T("float64", LANE, { compare: "less_f64" }), T("float32", LANE), OTHER],
    typeText: code.includes("y") ? "x and y share an element type the lane takes: here float64 or float32" : "NumPy's loop needs no conversion of x: float64 and float32 compare with a Python float as they are",
    extra: { label: "Machine", options: [{ label: "Apple Silicon", ok: true, arm: true }, { label: "x86-64", ok: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: laneLayout,
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: laneGiven }),
        serve: (c) => (c.type.compare && c.extra.arm ? builtin(c.type.compare, "called by the lane as the loop NumPy would run") : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.compare),
        via: `The lane passes the call on. ${via}`,
        checks: (c) => [
          ...loopLayout.map((label) => check(label, c.layoutOk)),
          check("the output steps by one byte and shares no byte with an input", true),
          check("an Apple Silicon machine: on x86-64 the loop is not built, and NumPy's runs at the speed of memory", Boolean(c.extra.arm)),
        ],
        serve: loopServe },
    ],
  };
}

// The families, as groups of the statement list.
const FIND = "Finding", CLIP = "Clipping, rounding, median, quantiles", MASKS = "Masks", GATHER = "Gathering", PLACE = "Writing by position", COUNT = "Sums and counts",
  SEARCH = "Searching and sorting", ACC = "Accumulating", ELEM = "Elementwise", BN = "bottleneck";

// One entry per statement.
//   family     the group it is listed under
//   code       the statement as the reader writes it
//   array      the array the controls describe
//   types      element types offered, with what serves each (null: nothing)
//   typeText   how the element-type check reads
//   path       the hooks the call meets, in order; each is
//                hook     a key of HOOKS
//                via      what NumPy does between the previous hook and this one
//                viaTitle the title of that box, when not the default
//                applies  whether this hook is there for the chosen type (default: always)
//                checks   the checks it makes, from the call
//                serve    what serves the call when every check holds (default: the type's)
//                note     what the hook can take for granted
//   extra      one more choice that decides a check: {label, options: [{label, ok}], check}
//   layouts    the layouts offered, when not "contiguous" and "strided"
//   sizes      false when the array's size decides nothing here
//   fallback   what runs when no hook takes the call
const STATEMENTS = [
  { // hook_function.c call_argext and hk_try_argext; below them hook_slot.c.
    family: FIND, code: "np.argmax(x)", array: "x",
    types: [T("float32", kernel("argmax_f32"), { k: "argmax_f32" }), T("float64", kernel("argmax_f64"), { k: "argmax_f64" }), OTHER],
    typeText: "elements are float32 or float64",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["only the array is passed: no axis, out or keepdims"] }) },
      slotStage("The hook passes the call on. NumPy's own np.argmax runs, and ends in the element type's argmax function."),
    ],
  },
  { // hook_method.c method_argext; below it hook_slot.c.
    family: FIND, code: "x.argmax()", array: "x",
    types: [T("float32", kernel("argmax_f32"), { k: "argmax_f32" }), T("float64", kernel("argmax_f64"), { k: "argmax_f64" }), OTHER],
    typeText: "elements are float32 or float64",
    path: [
      { hook: "method", checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["no axis, out or keepdims, or each given as None"] }) },
      slotStage("The hook passes the call on. NumPy's own method runs, and ends in the element type's argmax function."),
    ],
  },
  { // hook_function.c hk_try_argext_rows (ARGEXT_ROWS_KERNEL_COLS_F64 and _F32); below it hook_slot.c, once per row.
    family: FIND, code: "np.argmax(m, axis=1)", array: "m", sizes: false,
    types: [T("float32", null, { k: "argmax_f32", rows: "argmax_rows_f32" }), T("float64", null, { k: "argmax_f64", rows: "argmax_rows_f64" }), OTHER],
    typeText: "elements are float32 or float64",
    extra: { label: "Rows", options: [{ label: "narrow: 4 elements", ok: true, narrow: true }, { label: "wide: 1,000 elements", ok: true }] },
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: "m is two-dimensional and in C order, with at least one column", given: ["axis is the number 1 or -1, by position or by name; no out or keepdims"] }),
        serve: (c) => (c.extra.narrow ? builtin(c.type.rows, "a row per vector lane") : kernel(c.type.k, "once per row")) },
      slotStage("The hook passes the call on. NumPy's own np.argmax calls the element type's argmax function once per row.", true),
    ],
  },
  { // hook_function.c call_nanargmax and nanargmax_of: the argmax kernels, whose answer is a NaN exactly when x holds one.
    family: FIND, code: "np.nanargmax(x)", array: "x", detour: "about 1 ns when a check before the kernel fails; with a NaN, the kernel's read of x up to its first NaN as well",
    types: [T("float32", kernel("argmax_f32", "counted as nanargmax_f32")), T("float64", kernel("argmax_f64", "counted as nanargmax_f64")), OTHER],
    typeText: "elements are float32 or float64",
    extra: { label: "Values", options: [{ label: "no NaN", ok: true }, { label: "a NaN", ok: false }],
      check: "the element at the kernel's answer is not a NaN: argmax answers the first NaN when there is one, so no separate pass looks for one" },
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["axis left out or None, or 0 or -1 for one dimension; out left out or None; keepdims left out or False"] }) },
    ],
  },
  { // hook_function.c try_clip and hk_try_clip; hook_method.c method_clip; below them hook_loop.c HK_CLIP_LOOP.
    family: CLIP, code: "np.clip(x, lo, hi)", array: "x",
    types: [
      T("float32", kernel("clip_f32"), { loop: true }), T("float64", kernel("clip_f64"), { loop: true }),
      T("int64", builtin("clip_i64"), { limit: { text: `int64: at most ${SHORT_LOOP_MAX_N.toLocaleString("en-US")} elements; above that NumPy's own loop is as fast`, ok: (n) => n <= SHORT_LOOP_MAX_N } }),
      OTHER,
    ],
    typeText: "elements are float32 or float64, or int64 for the binding's own loop",
    extra: { label: "Bounds", options: [{ label: "lo <= hi", ok: true }, { label: "lo > hi, or NaN", ok: false }], check: "lo <= hi, which a NaN bound also fails" },
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["lo and hi are Python numbers, or NumPy scalars of x's own type, so the result keeps x's element type", "no dtype, casting or where; no out, or out is x itself (float32 and float64)"] }) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => c.type.loop === true,
        via: "The hook passes the call on. np.clip calls x.clip, whose method hook makes the same checks and passes it on too. NumPy then runs the clip ufunc: it settles the element type and describes the memory layout before it calls the loop.",
        checks: (c) => [
          check("x and the output are contiguous: the step between elements is the element size", c.layoutOk),
          check("both bounds are scalars, not arrays", true),
          check(c.statement.extra.check, c.extra.ok),
          check("the output is clear of x, or is x itself (clipped directly on x86-64, or through a buffer on ARM64)", true),
        ] },
    ],
  },
  { // hook_function.c hk_try_clip and hk_clip_in_place; hook_method.c method_clip; below them hook_loop.c HK_CLIP_LOOP.
    family: CLIP, code: "np.clip(x, lo, hi, out=x)", array: "x",
    types: [T("float32", kernel("clip_f32"), { loop: true }), T("float64", kernel("clip_f64"), { loop: true }), OTHER],
    typeText: "elements are float32 or float64: an in-place int64 clip is NumPy's",
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["lo and hi are Python numbers, or NumPy scalars of x's own type, with lo <= hi", "out is x itself, and x is writable; no dtype, casting or where"] }) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => c.type.loop === true,
        via: "The hook passes the call on. np.clip calls x.clip, whose method hook makes the same checks and passes it on too. NumPy then runs the clip ufunc: it settles the element type and describes the memory layout before it calls the loop.",
        checks: (c) => [
          check("x and the output are contiguous: the step between elements is the element size", c.layoutOk),
          check("both bounds are scalars, not arrays, with lo <= hi", true),
          check("the output is x itself", true),
        ] },
    ],
  },
  { // hook_function.c call_round and call_around, hook_method.c hk_try_round.
    family: CLIP, code: "np.round(x, 2)", array: "x",
    types: [T("float64", builtin("round_f64"), { limit: { text: `at most ${SHORT_LOOP_MAX_N.toLocaleString("en-US")} elements; above that NumPy's own loops are as fast`, ok: (n) => n <= SHORT_LOOP_MAX_N } }), OTHER],
    typeText: "elements are float64",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["decimals is left out or a Python int from 0 to 15; no out", "no multiplication overflows and x holds no signalling NaN: otherwise NumPy computes the call and warns"] }) },
    ],
  },
  { // hook_function.c call_median.
    family: CLIP, code: "np.median(x)", array: "x",
    types: [T("float64", builtin("median_f64")), T("float32", builtin("median_f32")), OTHER],
    typeText: "elements are float64 or float32",
    extra: { label: "Values", options: [{ label: "no NaN", ok: true }, { label: "a NaN", ok: false }], check: "x holds no NaN (it is read once to check)" },
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["the array alone, or with axis=None", "no zero median beside a negative zero, and no overflow in the mean of the two middle elements"] }) },
    ],
  },
  { // hook_function.c call_quantile and try_quantile.
    family: CLIP, code: "np.quantile(x, q)", array: "x",
    types: [T("float64", builtin("quantile_f64")), T("float32", builtin("quantile_f32")), OTHER],
    typeText: "elements are float64 or float32",
    extra: { label: "Values", options: [{ label: "no NaN", ok: true }, { label: "a NaN", ok: false }], check: "x holds no NaN (it is read once to check)" },
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: [
        "q is a number, a float64 (or for float32 input, float32) array of at most one dimension, or a list or tuple of numbers, each from 0 to 1",
        "axis is None, or names an axis when every other axis has length 1 (pandas' (1, n) blocks); method, if given, is 'linear'; no other argument",
        "no infinity, overflow or tiny product in the interpolation, and no zero neighbour beside zeros of both signs: otherwise NumPy computes the call and warns"] }) },
    ],
  },
  { // hook_function.c call_percentile and try_quantile.
    family: CLIP, code: "np.percentile(x, q)", array: "x",
    types: [T("float64", builtin("percentile_f64")), T("float32", builtin("percentile_f32")), OTHER],
    typeText: "elements are float64 or float32",
    extra: { label: "Values", options: [{ label: "no NaN", ok: true }, { label: "a NaN", ok: false }], check: "x holds no NaN (it is read once to check)" },
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: [
        "q is a number, a float64 (or for float32 input, float32) array of at most one dimension, or a list or tuple of numbers, each from 0 to 100",
        "axis is None, or names an axis when every other axis has length 1; method, if given, is 'linear'; no other argument",
        "no infinity, overflow or tiny product in the interpolation, and no zero neighbour beside zeros of both signs: otherwise NumPy computes the call and warns"] }) },
    ],
  },
  { // hook_index.c get_by_mask and hk_try_compress.
    family: MASKS, code: "x[mask]", array: "x", types: MASK_TYPES, typeText: MASK_TYPE_TEXT,
    path: [
      { hook: "index", checks: (c) => common(c, { layout: "x and mask are contiguous and of the same shape, of any number of dimensions", given: ["the index is a plain boolean ndarray", MASK_DECLINE] }) },
    ],
  },
  { // hook_index.c set_by_mask and hk_try_maskfill.
    family: MASKS, code: "x[mask] = v", array: "x", types: FILL_TYPES, typeText: FILL_TYPE_TEXT,
    path: [
      { hook: "index", checks: (c) => common(c, { layout: "x and mask are contiguous and of the same shape, of any number of dimensions", given: ["the index is a plain boolean ndarray", FILL_VALUE, "x is writable and does not share memory with mask"] }) },
    ],
  },
  { // hook_index.c get_by_indices and hk_try_take.
    family: GATHER, code: "a[idx]", array: "a", types: TAKE_TYPES, typeText: TAKE_TYPE_TEXT, extra: TAKE_EXTRA, detour: TAKE_DETOUR,
    path: [
      { hook: "index", checks: (c) => common(c, { layout: "a is in C order, of any number of dimensions: idx picks its rows along the first axis", given: [TAKE_INDEX, "idx is the whole subscript: a[idx, j] is a tuple and NumPy's"] }) },
    ],
  },
  { // hook_method.c method_take and try_take, sharing hook_index.c hk_try_take.
    family: GATHER, code: "np.take(a, idx)", array: "a", types: TAKE_TYPES, typeText: TAKE_TYPE_TEXT, extra: TAKE_EXTRA, detour: TAKE_DETOUR,
    path: [
      { hook: "method", via: "np.take(a, idx) is a Python function that calls a.take(idx, axis=None, out=None, mode='raise').",
        checks: (c) => common(c, { layout: "a is in C order, of any number of dimensions: read flattened, or by rows with axis=0", given: [TAKE_INDEX, "axis left out or None, or the number 0 or -a.ndim; out left out or None; mode left out or 'raise'"] }) },
    ],
  },
  { // hook_function.c call_take_along_axis and try_take_along_axis.
    family: GATHER, code: "np.take_along_axis(arr, indices, axis=-1)", array: "arr",
    types: [
      T("float64, int64 or uint64", builtin("take_along_axis_64", "gathered along axis with unsigned bounds check")),
      T("float32, int32 or uint32", builtin("take_along_axis_32", "gathered along axis with unsigned bounds check")),
      OTHER,
    ],
    typeText: "elements of arr are integers or floats of 4 or 8 bytes; indices are any integer type (int8..uint64, not bool)",
    extra: TAKE_EXTRA, detour: TAKE_DETOUR,
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "arr and indices are C-contiguous; non-axis dimensions match without broadcasting (or axis=None with 1D indices)", given: ["indices is a plain integer ndarray of at least one element; axis is None, an exact Python int, or omitted where NumPy defaults to -1"] }) },
    ],
  },
  { // hook_function.c call_ix, try_ix and ix_flat.
    family: GATHER, code: "np.ix_(rows, cols)", array: "rows", detour: "about 1 ns when an argument is not a list, tuple or array; for a list, the read of it up to the first item that is not an int that fits int64",
    plainText: "each argument is exactly a list, a tuple or an ndarray, not a subclass",
    types: [T("Python ints", builtin("ix_i64", "then NumPy's own reshape")), T("an integer array", builtin("ix_i64", "then NumPy's own reshape")),
      T("bools: a mask", null), T("floats", null)],
    typeText: "each list or tuple holds Python ints that fit int64, each array is of an integer type: a mask is NumPy's to turn into positions",
    layouts: [{ label: "one-dimensional", ok: true }, { label: "nested, or a matrix", ok: false }],
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "each argument is one-dimensional", given: ["at least one argument and no more than NumPy's 64 dimensions; no keyword"] }) },
    ],
  },
  { // hook_function.c try_compress, sharing hook_index.c hk_try_compress; without an axis NumPy flattens x.
    family: MASKS, code: "np.compress(mask, x)", array: "x", types: MASK_TYPES, typeText: MASK_TYPE_TEXT,
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["mask is a plain one-dimensional boolean ndarray, contiguous, with as many elements as x", "no axis and no out: the kernel's scratch output never goes into the caller's buffer", MASK_DECLINE] }) },
    ],
  },
  { // hook_function.c try_putmask, sharing hook_index.c hk_try_maskfill; NumPy needs only the sizes to match.
    family: MASKS, code: "np.putmask(x, mask, v)", array: "x", types: FILL_TYPES, typeText: FILL_TYPE_TEXT,
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["mask is a plain contiguous boolean ndarray with as many elements as x", FILL_VALUE, "x is writable and does not share memory with mask"] }) },
    ],
  },
  { // hook_index.c set_by_position and hk_try_scatter.
    family: PLACE, code: "x[idx] = v", array: "x", detour: SCATTER_DETOUR, types: SCATTER_TYPES, typeText: SCATTER_TYPE_TEXT, extra: SCATTER_INDEX,
    path: [
      { hook: "index", checks: (c) => common(c, { layout: "x, idx and v are one-dimensional, in C order and aligned to their element size", given: [SCATTER_GIVEN, "x is writable"] }) },
    ],
  },
  { // hook_method.c method_put and try_put, sharing hook_index.c hk_try_scatter; np.put calls the method.
    family: PLACE, code: "np.put(x, idx, v)", array: "x", detour: SCATTER_DETOUR, types: SCATTER_TYPES, typeText: SCATTER_TYPE_TEXT, extra: SCATTER_INDEX,
    path: [
      { hook: "method", via: "np.put(x, idx, v) is a Python function that calls x.put(idx, v, mode=mode).",
        checks: (c) => common(c, { layout: "x, idx and v are in C order and aligned to their element size, of any shape (put reads them flat)", given: [SCATTER_GIVEN, "mode left out, or 'raise', 'wrap' or 'clip', which differ only for a position out of range", "x is writable"] }) },
    ],
  },
  { // hook_function.c call_where; np.where calls NumPy's C nonzero directly, not the method.
    family: MASKS, code: "np.where(mask)", array: "mask",
    types: [T("bool", kernel("nonzero_from_bool", NONZERO_1D_HOW)), OTHER], typeText: "elements are bool",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: NONZERO_LAYOUT, given: ["mask is the only argument", MASK_DECLINE] }) },
    ],
  },
  { // hook_method.c method_nonzero; np.nonzero calls the method.
    family: MASKS, code: "np.nonzero(mask)", array: "mask",
    types: [T("bool", kernel("nonzero_from_bool", NONZERO_1D_HOW)), OTHER], typeText: "elements are bool",
    path: [
      { hook: "method", via: "np.nonzero(mask) is a Python function that calls mask.nonzero(); np.argwhere calls np.nonzero.",
        checks: (c) => common(c, { layout: NONZERO_LAYOUT, given: ["no arguments reach the method", MASK_DECLINE] }) },
    ],
  },
  { // hook_function.c call_flatnonzero and hook_method.c hk_try_flatnonzero.
    family: MASKS, code: "np.flatnonzero(mask)", array: "mask",
    types: [T("bool", kernel("nonzero_from_bool", `${NONZERO_1D_HOW}; counted as flatnonzero_bool`)), OTHER], typeText: "elements are bool",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "mask is in C order, of any shape: its ravel is the same bytes", given: ["mask is the only argument", MASK_DECLINE] }) },
    ],
  },
  { // hook_function.c call_where, try_where, where_scalar_for; int64 moves through the float64 kernel as bit patterns.
    family: MASKS, code: "np.where(mask, a, b)", array: "a",
    types: [T("float64", kernel("where_f64")), T("int64", kernel("where_f64", "as bit patterns")), T("float32", kernel("where_f32")), OTHER],
    typeText: "a and b are both float64, both int64 or both float32",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "mask, a and b are contiguous and of one shape, of any number of dimensions", given: ["mask is a plain boolean ndarray; one of a and b may be a single number instead that keeps the result's type: a Python float or int (for int64 one that fits it, for float32 one that does not overflow it), or a NumPy scalar of the array's own type"] }) },
    ],
  },
  { // hook_method.c method_any and hk_try_any_rows; np.any(m, axis=1) has a function hook of its own.
    family: MASKS, code: "m.any(axis=1)", array: "m",
    types: [T("bool", kernel("any_rows_bool")), OTHER], typeText: "elements are bool",
    path: [
      { hook: "method", checks: (c) => common(c, { layout: "m is two-dimensional and in C order, with at least one column", given: ["axis is the number 1 or -1, by position or by name, and no other argument"] }) },
    ],
  },
  { // hook_method.c method_any and hk_try_any_cols; the kernel takes any non-zero byte as True, as NumPy does.
    family: MASKS, code: "m.any(axis=0)", array: "m",
    types: [T("bool", kernel("any_cols_bool")), OTHER], typeText: "elements are bool",
    path: [
      { hook: "method", checks: (c) => common(c, { layout: "m is two-dimensional and in C order, with at least one row and one column", given: ["axis is the number 0 or -2, by position or by name, and no other argument"] }) },
    ],
  },
  { // hook_function.c call_sum and hk_try_sum.
    family: COUNT, code: "np.sum(x)", array: "x",
    types: [
      T("uint8", kernel("sum_u8")),
      T("bool", kernel("sum_u8")),
      T("float32", kernel("sum_f32"), { layout: "x is one-dimensional, contiguous, and aligned to 4 bytes", given: ["the sum is finite: otherwise the kernel's result is dropped and NumPy computes it and warns"] }),
      T("float64", kernel("sum_f64"), { layout: "x is one-dimensional, contiguous, and aligned to 8 bytes", given: ["the sum is finite: otherwise the kernel's result is dropped and NumPy computes it and warns"] }),
      T("int64", builtin("sum_i64", "wraps around on overflow, as NumPy's does"), { limit: archLimit("int64: ", SUM_I64_MAX_N, "above that the loop gains less than 1.5x and NumPy sums it") }),
      OTHER,
    ],
    typeText: "elements are uint8, bool, float32 or float64, or int64 for the binding's own loop",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["only the array is passed: no axis, dtype, out, keepdims, initial or where"] }) },
    ],
  },
  { // hook_function.c try_sum_axis_function and reduce_axis.c hk_try_sum_axis; x.sum(...) has the same checks at method.sum.
    family: COUNT, code: "np.sum(x, axis=...)", array: "x", sizes: false,
    types: [T("float32", builtin("sum_rows_f32", "left-to-right (1–7), sum_f32 (>=8), or column-tiled (axis=0)")), T("float64", builtin("sum_rows_f64", "left-to-right (1–7), sum_f64 (>=8), or column-tiled (axis=0)")), OTHER],
    typeText: "elements are float32 or float64",
    extra: { label: "Axis", options: [{ label: "axis=-1 (any width)", ok: true }, { label: "axis=0 / middle", ok: true }, { label: "contiguous tuple", ok: true }, { label: "non-contiguous tuple", ok: false }],
      check: "axis is None, a single Python int, or a contiguous tuple of Python ints" },
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: "x is in C order and aligned to its element size", given: ["axis is None, a Python int, or a contiguous tuple of Python ints", "keepdims left out or a bool; dtype and out left out or None; no initial or where", "the result is finite and no reported floating-point flag is raised: otherwise NumPy computes it and warns"] }) },
    ],
  },
  { // hook_function.c try_mean / hook_method.c method_mean and reduce_axis.c hk_try_mean_axis.
    family: COUNT, code: "np.mean(x, ...)", array: "x",
    types: [T("float64", builtin("mean_f64", "reuses sum_f64 on inner==1")), T("float32", builtin("mean_f32", "reuses sum_f32 on inner==1")), OTHER],
    typeText: "elements are float64 or float32",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous in C order (any shape) and aligned to its element size", given: [
        "axis left out, None, a Python int, or a contiguous tuple; keepdims left out or a bool; dtype and out left out or None; no where",
        "reduced axis is non-empty, the sum is finite, and the mean is not subnormal: otherwise NumPy computes it and warns"] }) },
    ],
  },
  { // hook_function.c try_var_std / hook_method.c method_var / method_std and reduce_axis.c.
    family: COUNT, code: "np.var(x, ...) / np.std(x, ...)", array: "x",
    types: [T("float64", builtin("var_f64 / std_f64", "two-pass, no full temporary")), T("float32", builtin("var_f32 / std_f32", "two-pass, no full temporary")), OTHER],
    typeText: "elements are float64 or float32",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous in C order (any shape) and aligned to its element size", given: [
        "axis left out, None, a Python int, or a contiguous tuple; ddof a Python int with 0 <= ddof < reduced_len; keepdims left out or a bool",
        "no dtype, out, where, mean or correction; all intermediates finite, no subnormal quotient, no reported flag"] }) },
    ],
  },
  { // hook_function.c try_nanmean and nan_reduce.
    family: COUNT, code: "np.nanmean(x)", array: "x",
    types: [T("float64", kernel("nanmean_f64")), OTHER],
    typeText: "elements are float64",
    extra: { label: "Values", options: [{ label: "some NaN", ok: true }, { label: "every element NaN", ok: false }],
      check: "x holds a number: the mean of none is NaN, which NumPy computes, with its warning" },
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: NAN_LAYOUT, given: ["axis left out or None, or 0 or -1 for one dimension; dtype and out left out or None; keepdims left out or False; no where", NAN_RESULT] }) },
    ],
  },
  { // hook_function.c try_nanvar and nan_reduce; np.nanvar(x) the same, without the square root.
    family: COUNT, code: "np.nanstd(x, ddof=1)", array: "x",
    types: [T("float64", kernel("nanvar_f64", "and a square root")), OTHER],
    typeText: "elements are float64",
    extra: { label: "Numbers in x", options: [{ label: "two or more", ok: true }, { label: "one", ok: false }],
      check: "more numbers than ddof: otherwise NumPy answers NaN, with its warning" },
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: NAN_LAYOUT, given: ["ddof is a Python int; axis left out or None, or 0 or -1 for one dimension; dtype and out left out or None; keepdims left out or False; no where, mean or correction", NAN_RESULT] }) },
    ],
  },
  { // hook_function.c call_count_nonzero.
    family: COUNT, code: "np.count_nonzero(x)", array: "x",
    types: [T("int64", kernel("count_nonzero_i64")), T("float64", kernel("count_nonzero_f64")), OTHER],
    typeText: "elements are int64 or float64",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["only the array is passed: no axis"] }) },
    ],
  },
  { // hook_method.c method_cumsum; the float kernels only under install(inexact=True).
    family: COUNT, code: "np.cumsum(x)", array: "x",
    types: [T("int64", kernel("cumsum_i64")), T("bool", kernel("cumsum_bool")),
      T("float32", inexactKernel("cumsum_f32")), T("float64", inexactKernel("cumsum_f64")), OTHER],
    typeText: "a kernel is installed for the element type: int64 and bool, or float32 and float64 after install(inexact=True)",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "method", via: "np.cumsum(x) is a Python function that calls x.cumsum(axis=None, dtype=None, out=None).",
        checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["axis, dtype and out are all None"] }) },
    ],
  },
  { // hook_method.c method_cumsum and cumsum_output_fits; the float kernels only under install(inexact=True).
    family: COUNT, code: "np.cumsum(x, out=o)", array: "x",
    types: [T("int64", kernel("cumsum_i64")), T("bool", kernel("cumsum_bool"), { given: ["o is int64, NumPy's result type for a mask"] }),
      T("float32", inexactKernel("cumsum_f32")), T("float64", inexactKernel("cumsum_f64")), OTHER],
    typeText: "a kernel is installed for the element type: int64 and bool, or float32 and float64 after install(inexact=True)",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "method", via: "np.cumsum(x, out=o) is a Python function that calls x.cumsum(axis=None, dtype=None, out=o).",
        checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["axis and dtype are None", "o is exactly an ndarray, one-dimensional, contiguous and writable, of x's element count and of the result's element type", "o shares no byte with x (x itself as o is the statement np.cumsum(x, out=x)); the call returns o"] }) },
    ],
  },
  { // hook_method.c cumsum_output_fits: in place for int64 only.
    family: COUNT, code: "np.cumsum(x, out=x)", array: "x",
    types: [T("int64", kernel("cumsum_i64", "in place")), OTHER],
    typeText: "elements are int64: both int64 kernels load each element before the store that overwrites it. A float kernel may sum a stretch again from x after storing it, and a bool x is not of its int64 result's type",
    path: [
      { hook: "method", via: "np.cumsum(x, out=x) is a Python function that calls x.cumsum(axis=None, dtype=None, out=x).",
        checks: (c) => common(c, { layout: "x is contiguous and one-dimensional, as NumPy requires of out", given: ["axis and dtype are None", "x is writable; the call returns x"] }) },
    ],
  },
  { // hook_function.c try_bincount and bincount_codes.
    family: COUNT, code: "np.bincount(x)", array: "x",
    types: [T("uint8", kernel("bincount_u8")),
      T("int16", kernel("bincount_i16"), { given: ["no element is negative, and the result is no longer than 65,536 counts or than x (x is read once for its largest element)"] }),
      T("int64", kernel("bincount_i64"), { given: ["no element is negative, and the result is no longer than 65,536 counts or than x (x is read once for its largest element)"] }),
      OTHER],
    typeText: "elements are uint8, int16 or int64",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is one-dimensional and contiguous", given: ["no weights; minlength, if given, is a Python int"] }) },
    ],
  },
  { // hook_function.c try_bincount and bincount_weighted.
    family: COUNT, code: "np.bincount(x, weights=w)", array: "x",
    types: [
      T("uint8", builtin("bincount_weights_u8")),
      T("int16", builtin("bincount_weights_i16"), { given: ["no element is negative, and the result is no longer than 65,536 bins or than x"] }),
      T("int32", builtin("bincount_weights_i32"), { given: ["no element is negative, and the result is no longer than 65,536 bins or than x"] }),
      T("int64", builtin("bincount_weights_i64"), { given: ["no element is negative, and the result is no longer than 65,536 bins or than x"] }),
      OTHER],
    typeText: "elements are uint8, int16, int32 or int64, with float64 weights",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x and w are one-dimensional, contiguous, non-empty and the same length", given: ["w is float64; minlength, if given, is a non-negative Python int"] }) },
    ],
  },
  { // hook_function.c try_histogram, histogram_range, histogram_edges.
    family: COUNT, code: "np.histogram(x, 50, (lo, hi))", array: "x",
    types: [T("float64", kernel("histogram_f64")), OTHER], typeText: "elements are float64",
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["bins is a Python int of at least 1; no density or weights",
        "the range is a pair of finite numbers with lo < hi, and the bin edges, built as NumPy builds them, are strictly increasing"] }) },
    ],
  },
  { // hook_function.c call_unique; narrow range uses unique_i64/i32, wide range uses unique_radix_i64/i32.
    family: COUNT, code: "np.unique(x)", array: "x", anyLayout: true,
    types: [T("int64", kernel("unique_i64")), T("int32", kernel("unique_i32")), OTHER], typeText: "elements are int64 or int32",
    extra: { label: "Values", options: [{ label: "labels, close together", ok: true }, { label: "far apart, high cardinality", ok: true }, { label: "far apart, few values", ok: false }],
      check: `narrow span (under 256 or element count) takes unique_i64/unique_i32; wider span takes unique_radix_i64/unique_radix_i32 when n >= ${UNIQUE_RADIX_MIN_N} and at least ${UNIQUE_RADIX_MIN_DISTINCT} of ${UNIQUE_RADIX_SAMPLE} sampled values are distinct` },
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x has at least one element, of any shape or layout: one that is not contiguous is copied first", given: ["no return_index, return_inverse or return_counts; no axis; sorted left at True"] }) },
    ],
  },
  { // hook_function.c unique_with_parts and unique_radix.
    family: COUNT, code: "np.unique(x, return_inverse=True)", array: "x", anyLayout: true,
    types: [
      T("int64", kernel("unique_inverse_i64", "after unique_counts_i64 (or unique_radix_i64 on a wide range)")),
      T("int32", kernel("unique_inverse_i32", "after unique_counts_i32 (or unique_radix_i32 on a wide range)")),
      OTHER],
    typeText: "elements are int64 or int32",
    extra: { label: "Values", options: [{ label: "labels, close together", ok: true }, { label: "far apart", ok: true }],
      check: `narrow span takes unique_counts + unique_inverse; wider span takes unique_radix_i64/unique_radix_i32 from ${UNIQUE_RADIX_MIN_N} elements` },
    path: [
      { hook: "function", skips: true, note: "scikit-learn's LabelEncoder().fit_transform(y), and np.unique_inverse(x) and np.unique_all(x), make this call.", checks: (c) => common(c, { layout: "x has at least one element, of any shape or layout: one that is not contiguous is copied first; the inverse has x's shape", given: ["return_index, return_inverse and return_counts each True or False; no axis; sorted left at True"] }) },
    ],
  },
  { // hook_function.c unique_with_parts and unique_radix.
    family: COUNT, code: "np.unique(x, return_counts=True)", array: "x", anyLayout: true,
    types: [T("int64", kernel("unique_counts_i64")), T("int32", kernel("unique_counts_i32")), OTHER], typeText: "elements are int64 or int32",
    extra: { label: "Values", options: [{ label: "labels, close together", ok: true }, { label: "far apart, high cardinality (Apple Silicon)", ok: true }, { label: "far apart, few values (or x86-64)", ok: false }],
      check: `narrow span takes unique_counts_i64/unique_counts_i32; wider span takes unique_radix_i64/unique_radix_i32 on Apple Silicon only when n >= ${UNIQUE_RADIX_MIN_N} and at least ${UNIQUE_RADIX_MIN_DISTINCT} of ${UNIQUE_RADIX_SAMPLE} sampled values are distinct (on x86-64 NumPy's x86-simd-sort is faster for return_counts=True alone)` },
    path: [
      { hook: "function", skips: true, note: "np.unique_counts(x) makes this call.", checks: (c) => common(c, { layout: "x has at least one element, of any shape or layout: one that is not contiguous is copied first", given: ["return_index, return_inverse and return_counts each True or False; no axis; sorted left at True"] }) },
    ],
  },
  { // hook_method.c method_astype and try_astype.
    family: COUNT, code: "x.astype(np.float32)", array: "x",
    types: [
      T("uint8", kernel("cast_u8_f32")),
      T("float64", builtin("cast_f64_f32"), { limit: archLimit("float64: ", CAST_F64_F32_MAX_N, "above that the loop gains less than 1.5x and NumPy casts it"),
        given: ["the cast raises no flag NumPy reports (a value beyond float32's range, one too small for it, a signalling NaN): otherwise the result is dropped and NumPy casts and warns"] }),
      OTHER,
    ],
    typeText: "elements are uint8, or float64 for the binding's own loop",
    path: [
      { hook: "method", checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["float32 is the only argument, as np.float32, its dtype, \"float32\" or \"f4\""] }) },
    ],
  },
  { // hook_method.c method_astype and try_astype.
    family: COUNT, code: "x.astype(np.int64)", array: "x",
    types: [
      T("int16", builtin("cast_i16_i64"), { limit: { text: `at most ${CAST_I16_I64_MAX_N.toLocaleString("en-US")} elements; above that the loop gains less than 1.5x and NumPy casts it`, ok: (n) => n <= CAST_I16_I64_MAX_N } }),
      OTHER,
    ],
    typeText: "elements are int16",
    path: [
      { hook: "method", checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["int64 is the only argument, as np.int64 (which is np.intp), its dtype, \"int64\" or \"i8\"; Python's int is not taken"] }) },
    ],
  },
  { // hook_function.c try_isin, isin_test_values.
    family: SEARCH, code: "np.isin(x, values)", array: "x",
    types: [T("int64", kernel("isin_i64")), T("int32", kernel("isin_i32")), OTHER], typeText: "elements are int64 or int32",
    extra: { label: "Test values", options: [{ label: "up to 8", ok: true }, { label: "more than 8", ok: false }], check: "values holds 1 to 8 entries" },
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x is contiguous (any shape)", given: ["only the two arguments are passed", "values is an array of x's element type, or a list or tuple of Python ints that fit it"] }) },
    ],
  },
  { // hook_method.c method_searchsorted; each side has a kernel of its own.
    family: SEARCH, code: "np.searchsorted(a, v)", array: "a",
    types: [T("float64", null, { k: "searchsorted_f64", right: "searchsorted_right_f64" }), T("float32", null, { k: "searchsorted_f32", right: "searchsorted_right_f32" }), T("int64", null, { k: "searchsorted_i64", right: "searchsorted_right_i64" }), OTHER],
    typeText: "elements are float64, float32 or int64",
    extra: { label: "Side", options: [{ label: "left", ok: true }, { label: "right", ok: true, right: true }] },
    path: [
      { hook: "method", via: "np.searchsorted(a, v) is a Python function that calls a.searchsorted(v). np.digitize(x, bins) calls np.searchsorted when its bins increase.",
        checks: (c) => common(c, { layout: "a is one-dimensional and contiguous", given: ["v is an array of a's element type (a float64 a also takes float32), or a single number (for a float32 a, an np.float32: NumPy compares a Python float in float64); no sorter"] }),
        serve: (c) => kernel(c.extra.right ? c.type.right : c.type.k) },
    ],
  },
  { // hook_method.c search_taker and run_search: a short sorted array is counted, not searched
    // (SEARCH_EDGES_MAX_F64, _F32 and _I64, which differ by architecture; docs/search-edges-design.md).
    family: SEARCH, code: "np.digitize(x, bins)", array: "bins", sizes: false,
    types: [
      T("float64", null, { k: "searchsorted_right_f64", edges: "searchsorted_edges_f64" }),
      T("float32", null, { k: "searchsorted_right_f32", edges: "searchsorted_edges_f32" }),
      T("int64", null, { k: "searchsorted_right_i64", edges: "searchsorted_edges_i64" }), OTHER,
    ],
    typeText: "bins and x are float64, float32 or int64, of one type (float64 bins also take float32 x)",
    extra: { label: "Bins", options: [
      { label: "6 edges", ok: true, short: true },
      { label: "1,000 edges", ok: true },
    ] },
    path: [
      { hook: "method", via: "np.digitize(x, bins) checks that the bins increase, then calls np.searchsorted(bins, x, side='right'), which calls bins.searchsorted(x, side='right'). right=True searches the left side.",
        checks: (c) => common(c, { layout: "bins is one-dimensional and contiguous", given: ["x is an array of the bins' element type, of any shape; no sorter"] }),
        // Up to 15 float64, 10 float32 or 12 int64 edges on Apple Silicon, and 20, 24 or 10 on x86-64:
        // a count of the edges below each value.
        serve: (c) => (c.extra.short
          ? builtin(c.type.edges, "the edges below each value counted, several values at a time, with no branch")
          : kernel(c.type.k)) },
    ],
  },
  { // hook_method.c try_searchsorted and index_needles: a pandas Index of float64 as the needles is
    // searched as the ndarray it holds (docs/searchsorted-index-design.md). pd.qcut takes the same path.
    family: SEARCH, code: "pd.cut(x, 6)", array: "x", sizes: false,
    detour: "about 30 to 90 ns, measured on an Apple M1 Pro: the lookups of pandas, its Index and the Index's values",
    plainText: "x is an ndarray, not a subclass of one, or a Series or a list: pandas keeps a subclass as the Index's values, which the binding does not take",
    types: [T("float64", null, { k: "searchsorted_right_f64", edges: "searchsorted_edges_f64" }), OTHER],
    typeText: "x is float64: the edges pandas computes are float64, and an Index of any other type is NumPy's to convert",
    path: [
      { hook: "method", viaTitle: "pandas' own code",
        via: "pd.cut computes six float64 edges, makes a pandas Index of x without copying it, and calls edges.searchsorted(x_idx, side='left'), or side='right' for right=False. pd.qcut does the same with quantiles as the edges.",
        checks: (c) => common(c, { layout: "x is contiguous: pandas wraps a strided view in the Index without a copy",
          given: ["the edges are one-dimensional and contiguous; no sorter",
            "x_idx is exactly a pandas Index, not a subclass, and its own __array__ returns the float64 ndarray it holds, over the same memory: no copy is made"] }),
        serve: (c) => builtin(c.type.edges, "the edges below each value counted, several values at a time, with no branch") },
    ],
  },
  { // hook_function.c try_interp; interp_operand and interp_as_f64 for the conversion.
    family: SEARCH, code: "np.interp(x, xp, fp)", array: "x",
    types: [T("float64", kernel("interp_f64")),
      T("an integer, float32 or float16", kernel("interp_f64", "after converting to float64 with NumPy's own function, as np.interp itself does")),
      T("bool, complex or long double", null)],
    typeText: "x, xp and fp are each float64, or an integer, float32 or float16 array that NumPy's np.interp converts to float64 before interpolating: the binding converts it the same way, and the three need not share a type",
    extra: { label: "Sample points", options: [{ label: "up to 64 per query", ok: true }, { label: "more than 64 per query", ok: false }], check: "at most 64 sample points per query, and none of them NaN (xp is read once to check)" },
    path: [
      { hook: "function", skips: true, checks: (c) => common(c, { layout: "x, xp and fp are contiguous; xp and fp are one-dimensional and the same length", given: ["no left, right or period"] }) },
    ],
  },
  { // hook_method.c method_argsort; a strided view is copied element by element.
    family: SEARCH, code: "np.argsort(x, kind=\"stable\")", array: "x", anyLayout: true,
    types: [T("float64", kernel("argsort_f64")), T("int64", kernel("argsort_i64")), T("uint64", kernel("argsort_u64")),
      T("float32", kernel("argsort_f32")), T("int32", kernel("argsort_i32")), T("uint32", kernel("argsort_u32")),
      T("datetime64", kernel("argsort_i64", TIME_HOW)), T("timedelta64", kernel("argsort_i64", TIME_HOW)), OTHER],
    typeText: "elements are float64, int64, uint64, float32, int32, uint32, or datetime64 or timedelta64 of any unit",
    extra: { label: "Sort kind", options: [{ label: "kind=\"stable\"", ok: true }, { label: "kind=\"heapsort\"", ok: false }], check: "the sort is stable: kind is \"stable\" or \"mergesort\", or stable=True. The default kind is the statement np.argsort(x)" },
    path: [
      { hook: "method", via: "np.argsort(x, kind=...) is a Python function that calls x.argsort(kind=...).",
        checks: (c) => common(c, { layout: "x is one-dimensional; it need not be contiguous: a view with a step is copied first",
          size: archMin(ARGSORT_MIN_N),
          given: ["no order or descending; axis left out, 0 or -1", "the memory it borrows (32 bytes per 64-bit element, 20 bytes per 32-bit element) can be had; an array already sorted is answered without sorting"] }) },
    ],
  },
  { // hook_method.c method_argsort, the default kind; the tests for ties in sort_stable.c.
    family: SEARCH, code: "np.argsort(x)", array: "x", anyLayout: true,
    types: [T("float64", kernel("argsort_f64", "the stable sort, whose order is the only one when no two elements are equal")),
      T("int64", kernel("argsort_i64", "the stable sort, whose order is the only one when no two elements are equal")),
      T("uint64", kernel("argsort_u64", "the stable sort, whose order is the only one when no two elements are equal")),
      T("float32", kernel("argsort_f32", "the stable sort, whose order is the only one when no two elements are equal")),
      T("int32", kernel("argsort_i32", "the stable sort, whose order is the only one when no two elements are equal")),
      T("uint32", kernel("argsort_u32", "the stable sort, whose order is the only one when no two elements are equal")),
      T("datetime64", kernel("argsort_i64", `the stable sort, ${TIME_HOW}`)),
      T("timedelta64", kernel("argsort_i64", `the stable sort, ${TIME_HOW}`)), OTHER],
    typeText: "elements are float64, int64, uint64, float32, int32, uint32, or datetime64 or timedelta64 of any unit",
    // On x86-64 every call of the default kind is NumPy's (argsort_default_taken).
    extra: { label: "Equal elements", options: [{ label: "none, Apple Silicon", ok: true }, { label: "none, x86-64", ok: false },
      { label: "two or more", ok: false }],
      check: `the machine is Apple Silicon: on x86-64 NumPy's own vectorised sort is faster, and every call of the default kind is NumPy's. And no two elements are equal, -0.0 and 0.0, any two NaNs and any two NaTs counting as equal: ${TIE_SAMPLE.toLocaleString("en-US")} elements spread over x are looked at before the sort and the sorted order after it, and a tie found either way sends the call to NumPy, whose quicksort orders equal elements its own way` },
    path: [
      { hook: "method", via: "np.argsort(x) is a Python function that calls x.argsort(); pandas calls x.argsort(kind=\"quicksort\").",
        checks: (c) => common(c, { layout: "x is one-dimensional; it need not be contiguous: a view with a step is copied first",
          // Taken on Apple Silicon only, so only its bound there is stated.
          size: { text: `at least ${ARGSORT_DEFAULT_MIN_N.arm.toLocaleString("en-US")} elements`,
            ok: (n) => n >= ARGSORT_DEFAULT_MIN_N.arm },
          given: ["kind left out, None or \"quicksort\", or stable=False; no order or descending; axis left out, 0 or -1",
            `the memory it borrows can be had; an array already sorted is answered without sorting, and one nearly in order is NumPy's, except from ${ARGSORT_DEFAULT_SPREAD_MIN_N.toLocaleString("en-US")} elements when some of its stray elements belong far from where they are: NumPy's quicksort is slow on those`] }) },
    ],
  },
  { // hook_function.c call_sort, hook_method.c method_sort; the sort itself in sort_stable.c.
    family: SEARCH, code: "np.sort(x, kind=\"stable\")", array: "x", anyLayout: true,
    types: [T("float64", kernel("argsort_f64", STABLE_SORT_HOW)), T("int64", kernel("argsort_i64", STABLE_SORT_HOW)),
      T("uint64", kernel("argsort_u64", STABLE_SORT_HOW)), T("float32", kernel("argsort_f32", STABLE_SORT_HOW)),
      T("int32", kernel("argsort_i32", STABLE_SORT_HOW)), T("uint32", kernel("argsort_u32", STABLE_SORT_HOW)), OTHER],
    typeText: "elements are float64, int64, uint64, float32, int32 or uint32",
    extra: STABLE_KIND,
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: "x is one-dimensional; it need not be contiguous: a view with a step is copied first",
          size: archMin(SORT_STABLE_MIN_N, " (tested first)"),
          given: STABLE_SORT_GIVEN }) },
      { hook: "method", via: "The hook passes the call on. NumPy's np.sort copies x and calls the copy's sort method, which x.sort(kind=\"stable\") calls in place.",
        checks: (c) => common(c, { layout: "the copy is one-dimensional",
          size: archMin(SORT_STABLE_MIN_N, " (tested first)"),
          given: STABLE_SORT_GIVEN }) },
    ],
  },
  { // hook_slot.c, the stable kind's argsort entry of each 64-bit and 32-bit type; the sort of a key in sort_stable.c.
    family: SEARCH, code: "np.lexsort((x, y))", array: "x", anyLayout: true,
    types: [T("float64", kernel("argsort_f64", "once per key")), T("int64", kernel("argsort_i64", "once per key")),
      T("uint64", kernel("argsort_u64", "once per key")), T("float32", kernel("argsort_f32", "once per key")),
      T("int32", kernel("argsort_i32", "once per key")), T("uint32", kernel("argsort_u32", "once per key")), OTHER],
    typeText: "the key's elements are float64, int64, uint64, float32, int32 or uint32; each key is looked at on its own, so y may be of another type",
    path: [
      { hook: "slot", note: "NumPy calls this entry with the key as one contiguous run in native order, having copied it first if it was laid out any other way, and with the indices to sort by it: 0, 1, 2, ... for the first key, the order the keys before it left for each later one. The key's class no longer matters here.",
        viaTitle: "NumPy's own code", via: "np.lexsort is NumPy's C code. It converts each key to an array and calls the stable argsort entry of the key's element type once per key, x first, y last, with the interpreter lock released.",
        checks: (c) => [
          check(c.statement.typeText, c.typeOk),
          check(`${archMin(LEXSORT_MIN_N).text}, along the axis`, archMin(LEXSORT_MIN_N).ok(c.n)),
          check("the key, read in the order the keys before it left, is not nearly in order already: NumPy's timsort is quicker there", true),
          check("the memory it borrows can be had", true),
        ] },
    ],
  },
  { // hook_function.c call_sort, hook_method.c method_sort; the loops and their rules in sort_rows.c.
    family: SEARCH, code: "np.sort(m, axis=1)", array: "m", sizes: false,
    types: [T("float64", builtin("sort_rows_f64", "a sorting network per row")), T("int64", builtin("sort_rows_i64", "a sorting network per row")), OTHER],
    typeText: "elements are float64 or int64",
    extra: { label: "Columns", options: [{ label: "1 to 16", ok: true }, { label: "17 or more", ok: false }], check: `m has 1 to ${SORT_ROWS_MAX_COLS} columns` },
    path: [
      { hook: "function", skips: true,
        checks: (c) => common(c, { layout: "m is two-dimensional, in C order and aligned, with at least one row", given: SORT_ROWS_GIVEN }) },
      { hook: "method", via: "The hook passes the call on. NumPy's np.sort copies m, in C order when m is in no other order, and calls the copy's sort method.",
        checks: (c) => [
          check(`the copy is exactly an ndarray, not a subclass`, c.plain),
          check(c.statement.typeText, c.typeOk),
          check("the copy is two-dimensional, in C order and aligned: a strided m gives such a copy, a Fortran-ordered one does not", true),
          ...SORT_ROWS_GIVEN.map((label) => check(label, true)),
          check(c.statement.extra.check, c.extra.ok),
        ] },
    ],
  },
  { // hook_method.c method_argsort and try_argsort_rows; the loops and their rules in sort_rows.c.
    family: SEARCH, code: "np.argsort(m, axis=1)", array: "m", sizes: false,
    types: [T("float64", builtin("argsort_rows_f64", "four rows at a time, by counting")), T("int64", builtin("argsort_rows_i64", "four rows at a time, by counting")), OTHER],
    typeText: "elements are float64 or int64",
    extra: { label: "Columns", options: [{ label: "1 to 16", ok: true }, { label: "17 or more", ok: false }], check: `m has 1 to ${SORT_ROWS_MAX_COLS} columns` },
    path: [
      { hook: "method", via: "np.argsort(m, axis=1) is a Python function that calls m.argsort(axis=1).",
        checks: (c) => common(c, { layout: "m is two-dimensional, in C order and aligned, with at least one row",
          given: [...SORT_ROWS_GIVEN.slice(0, 1), "equal elements keep their order, NumPy's for the stable kinds, and for the default kind on ARM64; elsewhere a row with equal elements is argsorted by NumPy inside the call"] }) },
    ],
  },
  { // hook_method.c method_accumulate, the ufunc type's method.
    family: ACC, code: "np.fmax.accumulate(x)", array: "x",
    types: [T("int64", kernel("cummax_i64")),
      T("float64", kernel("cumfmax_f64"), { given: ["x holds no signalling NaN, no negative zero, and NaNs of one bit pattern only (it is read once to check)"] }), OTHER],
    typeText: "elements are int64 or float64",
    path: [
      { hook: "method", note: "accumulate is a method of the ufunc type, which every ufunc shares: the hook tells np.fmax from the others by the object it is called on.",
        checks: (c) => common(c, { layout: "x is one-dimensional and contiguous, with at least one element", given: ["no dtype or out; axis left out, 0 or -1"] }) },
    ],
  },
  { // hook_method.c method_accumulate; float64 maximum carries a NaN forward, as cummax_f64 does.
    family: ACC, code: "np.maximum.accumulate(x)", array: "x",
    types: [T("int64", kernel("cummax_i64")),
      T("float64", kernel("cummax_f64"), { given: ["x holds no signalling NaN, no negative zero, and NaNs of one bit pattern only (it is read once to check)"] }), OTHER],
    typeText: "elements are int64 or float64",
    path: [
      { hook: "method", note: "accumulate is a method of the ufunc type, which every ufunc shares: the hook tells np.maximum from the others by the object it is called on.",
        checks: (c) => common(c, { layout: "x is one-dimensional and contiguous, with at least one element", given: ["no dtype or out; axis left out, 0 or -1"] }) },
    ],
  },
  { // hook_method.c method_cumsum, and the rows loops of docs/accumulate-rows-design.md.
    family: ACC, code: "a.cumsum(axis=0)", array: "a",
    types: [T("float64", builtin("cumsum_rows_f64", "a row at a time")), OTHER], typeText: "elements are float64",
    path: [
      { hook: "method", checks: (c) => common(c, { layout: "a has two or more dimensions, is in C order, and has at least one row and one column",
        given: ["axis is 0 or -a.ndim; no dtype; out left out, or a C-ordered float64 array of a's shape that is a itself or does not overlap it",
          "a sum that meets a NaN or a floating-point flag is finished by NumPy from that row, so the warnings are NumPy's"] }) },
    ],
  },
  { // hook_method.c method_reduceat, the ufunc type's method.
    family: ACC, code: "np.fmax.reduceat(x, starts)", array: "x", extra: REDUCEAT_RUNS,
    types: [T("float64", kernel("fmax_reduce_f64", "once per run")), T("float32", kernel("fmax_reduce_f32", "once per run")), OTHER], typeText: "elements are float64 or float32",
    path: [
      { hook: "method", note: "reduceat is a method of the ufunc type, which every ufunc shares: the hook tells np.fmax from the others by the object it is called on.",
        checks: (c) => [...common(c, { layout: "x is one-dimensional and contiguous, with at least one element",
          given: ["starts is a one-dimensional int64 array, not a list, with every start inside x; no dtype or out", "no run of two or more elements holds a signalling NaN (the kernel declines on one)", "no run's result is a zero while x holds a negative zero, and no run is all NaN while x holds NaNs of two bit patterns (read after the runs)"] }), reduceatRunCheck(c)] },
    ],
  },
  { // hook_method.c method_reduceat, the ufunc type's method.
    family: ACC, code: "np.fmin.reduceat(x, starts)", array: "x", extra: REDUCEAT_RUNS,
    types: [T("float64", kernel("fmin_reduce_f64", "once per run")), T("float32", kernel("fmin_reduce_f32", "once per run")), OTHER], typeText: "elements are float64 or float32",
    path: [
      { hook: "method", note: "reduceat is a method of the ufunc type, which every ufunc shares: the hook tells np.fmin from the others by the object it is called on.",
        checks: (c) => [...common(c, { layout: "x is one-dimensional and contiguous, with at least one element",
          given: ["starts is a one-dimensional int64 array, not a list, with every start inside x; no dtype or out", "no run of two or more elements holds a signalling NaN (the kernel declines on one)", "no run's result is a zero while x holds a negative zero, and no run is all NaN while x holds NaNs of two bit patterns (read after the runs)"] }), reduceatRunCheck(c)] },
    ],
  },
  { // hook_method.c method_reduceat, the ufunc type's method.
    family: ACC, code: "np.maximum.reduceat(x, starts)", array: "x", extra: REDUCEAT_RUNS,
    types: [T("float64", kernel("maximum_reduce_f64", "once per run")), OTHER], typeText: "elements are float64",
    path: [
      { hook: "method", note: "reduceat is a method of the ufunc type, which every ufunc shares: the hook tells np.maximum from the others by the object it is called on.",
        checks: (c) => [...common(c, { layout: "x is one-dimensional and contiguous, with at least one element",
          given: ["starts is a one-dimensional int64 array, not a list, with every start inside x; no dtype or out", "no run of two or more elements holds a signalling NaN (the kernel declines on one); on x86-64, x holds no NaN at all", "no run's result is a zero while x holds a negative zero, and no run holds a NaN while x holds NaNs of two bit patterns (read after the runs)"] }), reduceatRunCheck(c)] },
    ],
  },
  { // hook_method.c method_reduceat, the ufunc type's method.
    family: ACC, code: "np.minimum.reduceat(x, starts)", array: "x", extra: REDUCEAT_RUNS,
    types: [T("float64", kernel("minimum_reduce_f64", "once per run")), OTHER], typeText: "elements are float64",
    path: [
      { hook: "method", note: "reduceat is a method of the ufunc type, which every ufunc shares: the hook tells np.minimum from the others by the object it is called on.",
        checks: (c) => [...common(c, { layout: "x is one-dimensional and contiguous, with at least one element",
          given: ["starts is a one-dimensional int64 array, not a list, with every start inside x; no dtype or out", "no run of two or more elements holds a signalling NaN (the kernel declines on one); on x86-64, x holds no NaN at all", "no run's result is a zero while x holds a negative zero, and no run holds a NaN while x holds NaNs of two bit patterns (read after the runs)"] }), reduceatRunCheck(c)] },
    ],
  },
  { // hook_method.c method_reduceat, try_reduceat_loop.
    family: ACC, code: "np.add.reduceat(x, starts)", array: "x",
    types: [T("float64", OWN_LOOP), T("float32", OWN_LOOP), OTHER], typeText: "elements are float64 or float32, whose add loop the binding replaces (also np.subtract; np.multiply, np.divide and np.remainder on float64)",
    path: [
      { hook: "method", note: "reduceat is a method of the ufunc type, which every ufunc shares: the hook finds that the binding replaced this ufunc's loop for x's type.",
        checks: (c) => common(c, { layout: "x is one-dimensional, contiguous and aligned, with at least one element",
          given: ["starts is a one-dimensional int64 array, not a list, with every start inside x; no dtype or out", "the loop raised no floating-point exception NumPy reports (otherwise NumPy makes the call again and warns or raises)"] }) },
    ],
  },
  { // hook_ufunc.c call_lane.
    family: ELEM, code: "a + b", array: "a", plainText: "a and b are exactly ndarrays, not subclasses", detour: "3 to 4 ns",
    types: [T("float64", LANE), T("float32", LANE), T("int64", LANE), T("float16", null), T("int64 + float64", null)],
    typeText: "a and b share an element type among bool, the integer types, float32 and float64: NumPy's loop needs no conversion",
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "a and b are contiguous and of one shape, or b is a row of a",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }) },
    ],
  },
  { // hook_ufunc.c call_lane, with a number as the second operand.
    family: ELEM, code: "a * 2.0", array: "a", detour: "3 to 4 ns",
    types: [T("float64", LANE), T("float32", LANE), T("int64", null)],
    typeText: "NumPy's loop needs no conversion of a: float64 and float32 multiply by a Python float as they are, int64 would be converted to float64",
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "a is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: ["the number is a Python float or int, or a NumPy number of a's type, and converts to a's type exactly", ...LANE_GIVEN] }) },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c, the in-place subtract loops, ARM64 and x86-64.
    family: ELEM, code: "w -= b", array: "w", plainText: "w and b are exactly ndarrays, not subclasses", detour: "3 to 4 ns",
    types: [T("float64", LANE, { inplace: "subtract_inplace_f64" }), T("float32", LANE, { inplace: "subtract_inplace_f32" }), OTHER],
    typeText: "w and b share an element type the lane takes: here float64 or float32",
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "w and b are contiguous and of one shape",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: ["the output is w itself, the first input"] }) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inplace),
        via: "The lane passes the call on. NumPy runs its subtract ufunc, which calls its loop for the element type.",
        checks: (c) => [
          check(`w, b and the output step by ${INPLACE_BYTES[c.type.label]} bytes: contiguous`, c.layoutOk),
          check("the output is w itself, the first input", true),
          check(`at least ${INPLACE_MIN_N[c.type.label].toLocaleString("en-US")} elements (${INPLACE_MIN_TEXT[c.type.label]})`, c.n >= INPLACE_MIN_N[c.type.label]),
        ],
        serve: (c) => builtin(c.type.inplace, "prefetching the output for a store") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c, the in-place multiply loop with a number, ARM64 and x86-64.
    family: ELEM, code: "w *= 0.9", array: "w", detour: "3 to 4 ns",
    types: [T("float64", LANE, { inplace: "multiply_inplace_f64" }), T("float32", LANE), OTHER],
    typeText: "NumPy's loop needs no conversion of w: float64 and float32 multiply by a Python float as they are",
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "w is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: ["the number is a Python float or int, or a NumPy number of w's type, and converts to w's type exactly", "the output is w itself, the first input"] }) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inplace),
        via: "The lane passes the call on. NumPy runs its multiply ufunc, which calls its loop for float64 with the number as an operand that steps by zero bytes.",
        checks: (c) => [
          check("w and the output step by 8 bytes: contiguous", c.layoutOk),
          check("the output is w itself, the first input", true),
          check("the number steps by zero bytes and is not inside w", true),
          check(`at least ${INPLACE_MIN_N.float64.toLocaleString("en-US")} elements (1 MB)`, c.n >= INPLACE_MIN_N.float64),
        ],
        serve: (c) => builtin(c.type.inplace, "prefetching the output for a store") },
    ],
  },
  compareStatement("x < 0.5", "x is contiguous (any shape)",
    ["the number is a Python float or int, or a NumPy number of x's type, and converts to x's type exactly", ...LANE_GIVEN],
    "NumPy runs its less ufunc, which calls its loop for two float64 inputs and a bool output, the number an operand that steps by zero bytes.",
    ["x steps by 8 bytes: contiguous along the loop", "the number steps by zero bytes"]),
  compareStatement("x < y", "x and y are contiguous and of one shape, or y is a row of x",
    LANE_GIVEN,
    "NumPy runs its less ufunc, which calls its loop for two float64 inputs and a bool output.",
    ["x and y step by 8 bytes along the loop, or one of them by zero (a row or column broadcast along it)"]),
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_remainder_f64, ARM64 and x86-64 (docs/remainder-design.md).
    family: ELEM, code: "x % 180.0", array: "x", detour: "3 to 4 ns",
    types: [T("float64", LANE, { remainder: "remainder_f64" }), T("float32", LANE), OTHER],
    typeText: "NumPy's loop needs no conversion of x: float64 and float32 take a Python float as they are",
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: ["the number is a Python float or int, or a NumPy number of x's type, and converts to x's type exactly", ...LANE_GIVEN] }),
        // The loop the lane calls for float64 is the binding's own.
        serve: (c) => (c.type.remainder
          ? builtin(c.type.remainder, "called by the lane as NumPy's float64 remainder loop")
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.remainder),
        via: "The lane passes the call on. NumPy runs its remainder ufunc, which calls its loop for float64 with the number as an operand that steps by zero bytes.",
        checks: (c) => [
          check("x and the output step by 8 bytes: contiguous", c.layoutOk),
          check("the number steps by zero bytes, is finite and not zero, and is not inside the output", true),
          check("the output is x itself, or shares no memory with it", true),
        ],
        serve: (c) => builtin(c.type.remainder, "a division and a fused multiply-add for two elements at a time on Apple Silicon, four on x86-64") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_arctan2_f64, ARM64 exact + both architectures inexact (docs/atan2-design.md).
    family: ELEM, code: "np.arctan2(y, x)", array: "y", plainText: "x and y are exactly ndarrays, not subclasses",
    detour: "3 to 4 ns",
    // The lane takes contiguous operands only; the loop below it takes any steps.
    layouts: [{ label: "contiguous", ok: true }, { label: "columns, m[:, 1]", ok: false }],
    types: [T("float64", LANE, { atan2: "atan2_f64", atan2Inexact: "atan2_inexact_f64" }), T("float32", LANE, { atan2Inexact: "arctan2_inexact_f32" }), OTHER],
    typeText: "y and x share an element type the lane takes: here float64 or float32 (float32 takes arctan2_inexact_f32 under install(inexact=True))",
    extra: { label: "Machine / mode", options: [
      { label: "Apple Silicon, exact", ok: true, arm: true, inexact: false },
      { label: "x86-64, exact", ok: true, arm: false, inexact: false },
      { label: "inexact=True (ARM64 or x86-64)", ok: true, arm: true, inexact: true },
    ] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "y and x are contiguous and of one shape, or one is a row of the other",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => {
          if (c.type.atan2Inexact && c.extra.inexact) return kernel(c.type.atan2Inexact, `called by the lane as NumPy's ${c.type.label} arctan2 loop (inexact=True)`);
          if (c.type.atan2 && c.extra.arm) return kernel(c.type.atan2, "called by the lane as NumPy's float64 arctan2 loop");
          return LANE;
        } },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.atan2 || (c.type.atan2Inexact && c.extra.inexact)),
        via: "The lane passes the call on. NumPy runs its arctan2 ufunc, which calls its float loop.",
        checks: (c) => [
          check("the output does not step by zero (the accumulator of np.arctan2.reduce does)", true),
          check("the output is y or x itself, or shares no memory with them", true),
          c.extra.inexact
            ? check("install(inexact=True): clean-room minimax polynomial within 1 ULP of exact on ARM64 and x86-64", true)
            : check("an Apple Silicon machine: exact atan2_f64 matches macOS's libm bit for bit; on x86-64 use install(inexact=True)", Boolean(c.extra.arm)),
          check("install() verified the kernel on its probe", true),
        ],
        serve: (c) => c.extra.inexact
          ? kernel(c.type.atan2Inexact, c.layoutOk
            ? "clean-room minimax polynomial within 1 ULP of exact"
            : "clean-room minimax polynomial within 1 ULP of exact, on blocks of 256 gathered from the columns")
          : kernel(c.type.atan2, c.layoutOk
            ? "macOS's atan2, two elements at a time"
            : "macOS's atan2, two elements at a time, on blocks of 256 gathered from the columns") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_cos_f64/loop_cos_f32 under install(inexact=True).
    family: ELEM, code: "np.cos(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("cos_inexact_f64") }), T("float32", LANE, { inexact: inexactKernel("cos_inexact_f32") }), OTHER],
    typeText: "float64 and float32 take cos_inexact_f64/cos_inexact_f32 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel(c.type.label === "float32" ? "cos_inexact_f32" : "cos_inexact_f64", `called by the lane as NumPy's ${c.type.label} cos loop (inexact=True)`)
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its cos ufunc, which calls its float loop.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.cos.*", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "cos_inexact_f32" : "cos_inexact_f64", c.layoutOk
          ? "clean-room Cody-Waite + unified Taylor + Payne-Hanek within 1 ULP of exact"
          : "clean-room cos within 1 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_sin_f64/loop_sin_f32 under install(inexact=True).
    family: ELEM, code: "np.sin(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("sin_inexact_f64") }), T("float32", LANE, { inexact: inexactKernel("sin_inexact_f32") }), OTHER],
    typeText: "float64 and float32 take sin_inexact_f64/sin_inexact_f32 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel(c.type.label === "float32" ? "sin_inexact_f32" : "sin_inexact_f64", `called by the lane as NumPy's ${c.type.label} sin loop (inexact=True)`)
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its sin ufunc, which calls its float loop.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.sin.*", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "sin_inexact_f32" : "sin_inexact_f64", c.layoutOk
          ? "clean-room Cody-Waite + unified Taylor + Payne-Hanek within 1 ULP of exact"
          : "clean-room sin within 1 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_exp_f64/loop_exp_f32 under install(inexact=True).
    family: ELEM, code: "np.exp(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("exp_inexact_f64") }), T("float32", LANE, { inexact: inexactKernel("exp_inexact_f32") }), OTHER],
    typeText: "float64 and float32 take exp_inexact_f64/exp_inexact_f32 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel(c.type.label === "float32" ? "exp_inexact_f32" : "exp_inexact_f64", `called by the lane as NumPy's ${c.type.label} exp loop (inexact=True)`)
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its exp ufunc, which calls its float loop.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.exp.*", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "exp_inexact_f32" : "exp_inexact_f64", c.layoutOk
          ? "clean-room Cody-Waite + minimax polynomial within 1 ULP of exact"
          : "clean-room exp within 1 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_log_f64 / loop_log_f32 under install(inexact=True) (docs/float32-math-design.md, docs/float64-math-design.md).
    family: ELEM, code: "np.log(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("log_inexact_f64") }), T("float32", LANE, { inexact: inexactKernel("log_inexact_f32") }), OTHER],
    typeText: "float64 takes log_inexact_f64 and float32 takes log_inexact_f32 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel(c.type.label === "float32" ? "log_inexact_f32" : "log_inexact_f64", `called by the lane as NumPy's ${c.type.label} log loop (inexact=True)`)
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its log ufunc, which calls its float loop.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.log.*", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "log_inexact_f32" : "log_inexact_f64", c.layoutOk
          ? (c.type.label === "float32"
            ? "clean-room centered reduction + degree-10 minimax poly within 1 ULP of exact"
            : "clean-room FastTwoSum(2.0, f) + degree-21 odd poly within 1 ULP of exact")
          : "clean-room log within 1 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_log1p_f64 under install(inexact=True) (docs/float64-math-design.md).
    family: ELEM, code: "np.log1p(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("log1p_inexact_f64") }), T("float32", LANE), OTHER],
    typeText: "float64 takes log1p_inexact_f64 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel("log1p_inexact_f64", "called by the lane as NumPy's float64 log1p loop (inexact=True)")
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its log1p ufunc, which calls its loop for float64.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.log1p.f64", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel("log1p_inexact_f64", c.layoutOk
          ? "clean-room small fast path + Knuth TwoSum(1.0, x) general path within 1 ULP of exact"
          : "clean-room log1p within 1 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_tanh_f64 / loop_tanh_f32 under install(inexact=True) (docs/float32-math-design.md, docs/float64-math-design.md).
    family: ELEM, code: "np.tanh(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("tanh_inexact_f64") }), T("float32", LANE, { inexact: inexactKernel("tanh_inexact_f32") }), OTHER],
    typeText: "float64 takes tanh_inexact_f64 and float32 takes tanh_inexact_f32 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel(c.type.label === "float32" ? "tanh_inexact_f32" : "tanh_inexact_f64", `called by the lane as NumPy's ${c.type.label} tanh loop (inexact=True)`)
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its tanh ufunc, which calls its float loop.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.tanh.*", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "tanh_inexact_f32" : "tanh_inexact_f64", c.layoutOk
          ? (c.type.label === "float32"
            ? "clean-room branchless poly/exp blend within 1 ULP of exact"
            : "clean-room Pade [5/5] + degree-13 exp(2|x|) within 1 ULP of exact")
          : "clean-room tanh within 1 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_tan_f64 under install(inexact=True) (docs/float64-math-design.md).
    family: ELEM, code: "np.tan(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("tan_inexact_f64") }), T("float32", LANE), OTHER],
    typeText: "float64 takes tan_inexact_f64 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel("tan_inexact_f64", "called by the lane as NumPy's float64 tan loop (inexact=True)")
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its tan ufunc, which calls its loop for float64.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.tan.f64", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel("tan_inexact_f64", c.layoutOk
          ? "clean-room Cody-Waite + parallel sin/cos + refined division within 1 ULP of exact"
          : "clean-room tan within 1 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_hypot_f64 under install(inexact=True) (docs/float64-math-design.md).
    family: ELEM, code: "np.hypot(x, y)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("hypot_inexact_f64") }), T("float32", LANE), OTHER],
    typeText: "float64 takes hypot_inexact_f64 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x and y are contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel("hypot_inexact_f64", "called by the lane as NumPy's float64 hypot loop (inexact=True)")
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its hypot ufunc, which calls its loop for float64.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.hypot.f64", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and each input is the output itself or shares no memory with it", true),
        ],
        serve: (c) => kernel("hypot_inexact_f64", c.layoutOk
          ? "clean-room zero-division TwoProd + FastTwoSum + sqrt within 1 ULP of exact"
          : "clean-room hypot within 1 ULP of exact, on blocks of 256 gathered from strided x and y") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_cbrt_f64 under install(inexact=True) (docs/lazy-inexact-design.md).
    family: ELEM, code: "np.cbrt(x)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("cbrt_inexact_f64") }), T("float32", LANE), OTHER],
    typeText: "float64 takes cbrt_inexact_f64 under install(inexact=True); small arrays also go through the ufunc lane",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x is contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel("cbrt_inexact_f64", "called by the lane as NumPy's float64 cbrt loop (inexact=True)")
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its cbrt ufunc, which calls its loop for float64.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.cbrt.f64", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel("cbrt_inexact_f64", c.layoutOk
          ? "clean-room div-3 + degree-5 poly + TwoProd Halley step within 0.51 ULP of exact, four elements at a time"
          : "clean-room cbrt within 0.51 ULP of exact, on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_ufunc.c call_lane; below it hook_loop.c loop_power_f64 under install(inexact=True) (docs/power-design.md).
    family: ELEM, code: "np.power(x, y)", array: "x", detour: "3 to 4 ns",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", LANE, { inexact: inexactKernel("pow_inexact_f64") }), T("float32", LANE), OTHER],
    typeText: "float64 takes pow_int_inexact_f64 (integer |k| in 2.." + POW_INT_MAX_ABS_K + ") or pow_inexact_f64 under install(inexact=True)",
    extra: { label: "Installed with", options: [{ label: "install()", ok: true, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "ufunc", checks: (c) => common(c, { layout: "x and y are contiguous (any shape)",
        size: { text: `at most ${LANE_MAX_N.toLocaleString("en-US")} elements: above that NumPy's call path is under 5% of the call`, ok: (n) => n <= LANE_MAX_N },
        given: LANE_GIVEN }),
        serve: (c) => (c.type.inexact && c.extra.inexact
          ? kernel("pow_inexact_f64", "called by the lane as NumPy's float64 power loop (inexact=True)")
          : LANE) },
      { hook: "loop", note: LOOP_NOTE, applies: (c) => Boolean(c.type.inexact),
        via: "The lane passes the call on. NumPy runs its power ufunc, which calls its loop for float64.",
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook loop.power.f64", Boolean(c.extra.inexact)),
          check("the output does not step by zero, and each input is the output itself or shares no memory with it", true),
        ],
        serve: (c) => kernel("pow_inexact_f64", `exact scalar integer |k| in 2..${POW_INT_MAX_ABS_K} takes pow_int_inexact_f64; other exponents take pow_inexact_f64 (both <= 1 ULP; -1, 0, 0.5, 1 stay with NumPy)`) },
    ],
  },
  { // hook_function.c call_fft_fft / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.fft(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("complex128", inexactKernel("fft_inexact_c128")),
      T("float64", inexactKernel("fft_inexact_c128")),
      T("complex64", inexactKernel("fft_inexact_c64")),
      T("float32", inexactKernel("fft_inexact_c64")),
      OTHER,
    ],
    typeText: "complex128 and float64 take fft_inexact_c128 (or fft_smooth_inexact_c128 on 2-3-5 lengths, or fft_cols_inexact_c128 on non-last axes); complex64 and float32 take fft_inexact_c64",
    layouts: [{ label: "1D contiguous", ok: true }, { label: "2D axis=0 (c128/f64)", ok: true, cols: true }, { label: "strided, x[::2]", ok: false }],
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.fft", Boolean(c.extra.inexact)),
        check("when on a non-last axis (inner >= 2), element type is complex128/float64 and power-of-two rows <= FFT_COLS_MAX_ROWS",
              !c.layout.cols || ((c.type.name === "complex128" || c.type.name === "float64") && c.n <= FFT_COLS_MAX_ROWS)),
        ...common(c, { layout: "x is plain and C-contiguous (1D / single slice for fft_inexact_c128 or smooth; non-last axis for fft_cols_inexact_c128; 1D or last-axis batched for fft_inexact_c64)",
          size: { text: `power-of-two (or 2-3-5 smooth for 1D c128/f64) length 1 to ${FFT_MAX_N.toLocaleString("en-US")}; non-last-axis pow2 up to ${FFT_COLS_MAX_ROWS.toLocaleString("en-US")} rows`,
                  ok: (n) => n >= 1 && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["n, if given, is a positive int within the supported length range (truncates zero-copy or zero-pads); norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x; all components finite and below 2^769 (2^97 for float32/complex64)"] }),
      ],
        serve: (c) => {
          if (c.layout.cols) return kernel("fft_cols_inexact_c128", "zero-transpose cross-column Stockham radix-4/2 FFT within 16 * eps * max(1, log2(n))");
          if (c.type.name === "complex64" || c.type.name === "float32") return kernel("fft_inexact_c64", "single-precision AVX2/NEON Stockham radix-4/2 FFT");
          return kernel("fft_inexact_c128", "Stockham radix-4/2 FFT (`fft_smooth_inexact_c128` for 2-3-5 smooth lengths)");
        },
        note: "Non-power-of-two 2-3-5 smooth single transforms in complex128/float64 route to " + inexactKernel("fft_smooth_inexact_c128") + "." },
    ],
  },
  { // hook_function.c call_fft_ifft / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.ifft(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("complex128", inexactKernel("ifft_inexact_c128")),
      T("float64", inexactKernel("ifft_inexact_c128")),
      T("complex64", inexactKernel("ifft_inexact_c64")),
      T("float32", inexactKernel("ifft_inexact_c64")),
      OTHER,
    ],
    typeText: "complex128 and float64 take fft_inexact_c128 (or fft_smooth_inexact_c128 / fft_cols_inexact_c128); complex64 and float32 take fft_inexact_c64",
    layouts: [{ label: "1D contiguous", ok: true }, { label: "2D axis=0 (c128/f64)", ok: true, cols: true }, { label: "strided, x[::2]", ok: false }],
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.ifft", Boolean(c.extra.inexact)),
        check("when on a non-last axis (inner >= 2), element type is complex128/float64 and power-of-two rows <= FFT_COLS_MAX_ROWS",
              !c.layout.cols || ((c.type.name === "complex128" || c.type.name === "float64") && c.n <= FFT_COLS_MAX_ROWS)),
        ...common(c, { layout: "x is plain and C-contiguous (single slice for c128/f64, non-last axis for ifft_cols_inexact_c128, or last-axis batched for ifft_inexact_c64)",
          size: { text: `power-of-two (or 2-3-5 smooth for 1D c128/f64) length 1 to ${FFT_MAX_N.toLocaleString("en-US")}; non-last-axis pow2 up to ${FFT_COLS_MAX_ROWS.toLocaleString("en-US")} rows`,
                  ok: (n) => n >= 1 && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["n, if given, is positive within the range (truncates or zero-pads); norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x; all components finite and below 2^769 (2^97 for float32/complex64)"] }),
      ],
        serve: (c) => {
          if (c.layout.cols) return kernel("ifft_cols_inexact_c128", "zero-transpose cross-column Stockham IFFT (via fft_cols_inexact_c128)");
          if (c.type.name === "complex64" || c.type.name === "float32") return kernel("ifft_inexact_c64", "single-precision Stockham IFFT (via fft_inexact_c64)");
          return kernel("ifft_inexact_c128", "Stockham radix-4/2 IFFT (via fft_inexact_c128; ifft_smooth_inexact_c128 on 2-3-5 smooth lengths)");
        },
        note: "Non-power-of-two 2-3-5 smooth single inverse transforms in complex128/float64 route to " + inexactKernel("ifft_smooth_inexact_c128") + "." },
    ],
  },
  { // hook_function.c call_fft_rfft / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.rfft(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("float64", inexactKernel("rfft_inexact_f64")),
      T("float32", inexactKernel("rfft_inexact_f32")),
      OTHER,
    ],
    typeText: "float64 takes fft_inexact_c128 (or fft_smooth_inexact_c128 / fft_cols_inexact_c128); float32 takes fft_inexact_c64",
    layouts: [{ label: "1D contiguous", ok: true }, { label: "2D axis=0 (f64)", ok: true, cols: true }, { label: "strided, x[::2]", ok: false }],
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.rfft", Boolean(c.extra.inexact)),
        check("when on a non-last axis (inner >= 2), element type is float64 and even power-of-two rows <= FFT_COLS_MAX_ROWS",
              !c.layout.cols || (c.type.name === "float64" && c.n <= FFT_COLS_MAX_ROWS)),
        ...common(c, { layout: "x is plain and C-contiguous (single slice for float64, non-last axis for rfft_cols_inexact_f64, or single/last-axis batched for float32)",
          size: { text: `even power-of-two (or even 2-3-5 smooth for 1D float64) length ${FFT_RFFT_MIN_N} to ${FFT_MAX_N.toLocaleString("en-US")}; non-last-axis pow2 up to ${FFT_COLS_MAX_ROWS.toLocaleString("en-US")} rows`,
                  ok: (n) => n >= FFT_RFFT_MIN_N && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["n, if given, is even within the range (truncates or zero-pads); norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x; all components finite and below 2^769 (2^97 for float32)"] }),
      ],
        serve: (c) => {
          if (c.layout.cols) return kernel("rfft_cols_inexact_f64", "zero-transpose pair-of-columns (even cols) or even/odd row packing (odd cols) via fft_cols_inexact_c128");
          if (c.type.name === "float32") return kernel("rfft_inexact_f32", "half-length fft_inexact_c64 + single-precision real-to-complex unpack pass");
          return kernel("rfft_inexact_f64", "half-length fft_inexact_c128 (or rfft_smooth_inexact_f64 on even 2-3-5 smooth lengths) + unpack");
        },
        note: "Even 2-3-5 smooth 1D float64 transforms route to " + inexactKernel("rfft_smooth_inexact_f64") + "." },
    ],
  },
  { // hook_function.c call_fft_irfft / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.irfft(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("complex128", inexactKernel("irfft_inexact_c128")),
      T("complex64", inexactKernel("irfft_inexact_c64")),
      OTHER,
    ],
    typeText: "complex128 takes fft_inexact_c128 (or fft_smooth_inexact_c128 / fft_cols_inexact_c128); complex64 takes fft_inexact_c64",
    layouts: [{ label: "1D contiguous", ok: true }, { label: "2D axis=0 (c128)", ok: true, cols: true }, { label: "strided, x[::2]", ok: false }],
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.irfft", Boolean(c.extra.inexact)),
        check("when on a non-last axis (inner >= 2), element type is complex128 and output even power-of-two rows <= FFT_COLS_MAX_ROWS",
              !c.layout.cols || (c.type.name === "complex128" && c.n <= FFT_COLS_MAX_ROWS)),
        ...common(c, { layout: "x is plain and C-contiguous (single slice for complex128, non-last axis for irfft_cols_inexact_c128, or single/last-axis batched for complex64)",
          size: { text: `output even power-of-two (or even 2-3-5 smooth for 1D complex128) length ${FFT_RFFT_MIN_N} to ${FFT_MAX_N.toLocaleString("en-US")}; non-last-axis pow2 up to ${FFT_COLS_MAX_ROWS.toLocaleString("en-US")} rows`,
                  ok: (n) => n >= FFT_RFFT_MIN_N && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["n, if given, is even within the range (else 2*(len(x)-1); truncates or zero-pads bins); norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x; all components finite and below 2^769 (2^767 for non-last-axis packing; 2^97 for complex64)"] }),
      ],
        serve: (c) => {
          if (c.layout.cols) return kernel("irfft_cols_inexact_c128", "zero-transpose pair-of-columns (even cols) or Hermitian row packing (odd cols) via fft_cols_inexact_c128");
          if (c.type.name === "complex64") return kernel("irfft_inexact_c64", "Hermitian pack pass + half-length fft_inexact_c64 into float32 output");
          return kernel("irfft_inexact_c128", "Hermitian pack pass + half-length fft_inexact_c128 (or irfft_smooth_inexact_c128) into float64 output");
        },
        note: "Even 2-3-5 smooth 1D output lengths on complex128 route to " + inexactKernel("irfft_smooth_inexact_c128") + "." },
    ],
  },
  { // hook_function.c call_fft_fft2 / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.fft2(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("complex128", inexactKernel("fft2_inexact_c128")),
      T("float64", inexactKernel("fft2_inexact_c128")),
      T("complex64", inexactKernel("fft2_inexact_c64")),
      T("float32", inexactKernel("fft2_inexact_c64")),
      OTHER,
    ],
    typeText: "complex128 and float64 take fft2_inexact_c128; complex64 and float32 take fft2_inexact_c64",
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.fft2", Boolean(c.extra.inexact)),
        ...common(c, { layout: "x is plain and C-contiguous with ndim >= 2; axes absent, (-2, -1), or None (for 2D without s)",
          size: { text: `power-of-two (or 2-3-5 smooth on x86-64 for c128/f64) lengths 1 to ${FFT_MAX_N.toLocaleString("en-US")}`,
                  ok: (n) => n >= 1 && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["s, if given, is a 2-tuple/list of positive ints; norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x and s[0] matches a.shape[-2]; all components finite and below 2^769 (2^97 for float32/complex64)"] }),
      ],
        serve: (c) => (c.type.name === "complex64" || c.type.name === "float32"
          ? kernel("fft2_inexact_c64", "padded-stride cache-blocked transpose + 1D fft_inexact_c64")
          : kernel("fft2_inexact_c128", "zero-transpose row FFT + fft_cols_inexact_c128 (or cache-blocked transpose for large/smooth on x86-64)")),
        note: "On ARM64, power-of-two 2D transforms stay on fft_cols_inexact_c128 and non-power-of-two smooth 2D shapes go to NumPy." },
    ],
  },
  { // hook_function.c call_fft_ifft2 / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.ifft2(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("complex128", inexactKernel("ifft2_inexact_c128")),
      T("float64", inexactKernel("ifft2_inexact_c128")),
      T("complex64", inexactKernel("ifft2_inexact_c64")),
      T("float32", inexactKernel("ifft2_inexact_c64")),
      OTHER,
    ],
    typeText: "complex128 and float64 take ifft2_inexact_c128; complex64 and float32 take ifft2_inexact_c64",
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.ifft2", Boolean(c.extra.inexact)),
        ...common(c, { layout: "x is plain and C-contiguous with ndim >= 2; axes absent, (-2, -1), or None (for 2D without s)",
          size: { text: `power-of-two (or 2-3-5 smooth on x86-64 for c128/f64) lengths 1 to ${FFT_MAX_N.toLocaleString("en-US")}`,
                  ok: (n) => n >= 1 && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["s, if given, is a 2-tuple/list of positive ints; norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x and s[0] matches a.shape[-2]; all components finite and below 2^769 (2^97 for float32/complex64)"] }),
      ],
        serve: (c) => (c.type.name === "complex64" || c.type.name === "float32"
          ? kernel("ifft2_inexact_c64", "padded-stride cache-blocked transpose + 1D fft_inexact_c64")
          : kernel("ifft2_inexact_c128", "zero-transpose row IFFT + fft_cols_inexact_c128 (or cache-blocked transpose for large/smooth on x86-64)")),
        note: "On ARM64, power-of-two 2D transforms stay on fft_cols_inexact_c128 and non-power-of-two smooth 2D shapes go to NumPy." },
    ],
  },
  { // hook_function.c call_fft_rfft2 / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.rfft2(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("float64", inexactKernel("rfft2_inexact_f64")),
      T("float32", inexactKernel("rfft2_inexact_f32")),
      OTHER,
    ],
    typeText: "float64 takes rfft2_inexact_f64; float32 takes rfft2_inexact_f32",
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.rfft2", Boolean(c.extra.inexact)),
        ...common(c, { layout: "x is plain and C-contiguous with ndim >= 2; axes absent, (-2, -1), or None (for 2D without s)",
          size: { text: `power-of-two rows 1 to ${FFT_MAX_N.toLocaleString("en-US")} and even cols ${FFT_RFFT_MIN_N} to ${FFT_MAX_N.toLocaleString("en-US")} (smooth on x86-64 for float64)`,
                  ok: (n) => n >= FFT_RFFT_MIN_N && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["s, if given, is a 2-tuple/list of positive ints with even s[1]; norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x and s[0] matches a.shape[-2]; all components finite and below 2^769 (2^97 for float32)"] }),
      ],
        serve: (c) => (c.type.name === "float32"
          ? kernel("rfft2_inexact_f32", "row rfft (fft_inexact_c64) + cache-blocked transpose + column fft_inexact_c64")
          : kernel("rfft2_inexact_f64", "row rfft + fft_cols_inexact_c128 (or cache-blocked transpose for large/smooth on x86-64)")),
        note: "On ARM64, non-power-of-two smooth 2D shapes go to NumPy." },
    ],
  },
  { // hook_function.c call_fft_irfft2 / fft.c under install(inexact=True) (docs/fft-design.md).
    family: ELEM, code: "np.fft.irfft2(x)", array: "x", detour: "2 to 3 ns",
    types: [
      T("complex128", inexactKernel("irfft2_inexact_c128")),
      T("complex64", inexactKernel("irfft2_inexact_c64")),
      OTHER,
    ],
    typeText: "complex128 takes irfft2_inexact_c128; complex64 takes irfft2_inexact_c64",
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "function", checks: (c) => [
        check("install(inexact=True) was asked for: default install() does not hook function.fft.irfft2", Boolean(c.extra.inexact)),
        ...common(c, { layout: "x is plain and C-contiguous with ndim >= 2; axes absent, (-2, -1), or None (for 2D without s)",
          size: { text: `power-of-two rows 1 to ${FFT_MAX_N.toLocaleString("en-US")} and even output cols ${FFT_RFFT_MIN_N} to ${FFT_MAX_N.toLocaleString("en-US")} (smooth on x86-64 for complex128)`,
                  ok: (n) => n >= FFT_RFFT_MIN_N && n <= FFT_MAX_N && (n & (n - 1)) === 0 },
          given: ["s, if given, is a 2-tuple/list of positive ints with even s[1]; norm is backward, ortho, forward, or None",
                  "out, if given, shares no memory with x; all components finite and below 2^769 (2^97 for complex64)"] }),
      ],
        serve: (c) => (c.type.name === "complex64"
          ? kernel("irfft2_inexact_c64", "cache-blocked column IFFT (fft_inexact_c64) + row irfft into float32 output")
          : kernel("irfft2_inexact_c128", "column fft_cols_inexact_c128 + row irfft (or cache-blocked transpose for large/smooth on x86-64) into float64 output")),
        note: "On ARM64, non-power-of-two smooth 2D shapes go to NumPy." },
    ],
  },
  { // hook_loop.c loop_scipy_erf_f64 / loop_scipy_erf_f32 under install(inexact=True) (docs/scipy-special-design.md).
    family: ELEM, code: "scipy.special.erf(x)", array: "x", sizes: false, fallback: "scipy",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", inexactKernel("erf_inexact_f64")), T("float32", inexactKernel("erf_inexact_f32")), OTHER],
    typeText: "float64 takes erf_inexact_f64 and float32 takes erf_inexact_f32 under install(inexact=True)",
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "loop", note: LOOP_NOTE,
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook scipy.special", Boolean(c.extra.inexact)),
          check("scipy.special was imported, before install(inexact=True) or after it", true),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "erf_inexact_f32" : "erf_inexact_f64", c.layoutOk
          ? "clean-room SIMD minimax erf, zero FP flags, quieted NaN"
          : "clean-room SIMD erf on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_loop.c loop_scipy_erfc_f64 / loop_scipy_erfc_f32 under install(inexact=True) (docs/scipy-special-design.md).
    family: ELEM, code: "scipy.special.erfc(x)", array: "x", sizes: false, fallback: "scipy",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", inexactKernel("erfc_inexact_f64")), T("float32", inexactKernel("erfc_inexact_f32")), OTHER],
    typeText: "float64 takes erfc_inexact_f64 and float32 takes erfc_inexact_f32 under install(inexact=True)",
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "loop", note: LOOP_NOTE,
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook scipy.special", Boolean(c.extra.inexact)),
          check("scipy.special was imported, before install(inexact=True) or after it", true),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "erfc_inexact_f32" : "erfc_inexact_f64", c.layoutOk
          ? "clean-room TwoProd compensated erfc with subnormal slow path, zero FP flags"
          : "clean-room SIMD erfc on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_loop.c loop_scipy_expit_f64 / loop_scipy_expit_f32 under install(inexact=True) (docs/scipy-special-design.md).
    family: ELEM, code: "scipy.special.expit(x)", array: "x", sizes: false, fallback: "scipy",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    types: [T("float64", inexactKernel("expit_inexact_f64")), T("float32", inexactKernel("expit_inexact_f32")), OTHER],
    typeText: "float64 takes expit_inexact_f64 and float32 takes expit_inexact_f32 under install(inexact=True)",
    extra: { label: "Installed with", options: [{ label: "install()", ok: false, inexact: false }, { label: "install(inexact=True)", ok: true, inexact: true }] },
    path: [
      { hook: "loop", note: LOOP_NOTE,
        checks: (c) => [
          check("install(inexact=True) was asked for: default install() does not hook scipy.special", Boolean(c.extra.inexact)),
          check("scipy.special was imported, before install(inexact=True) or after it", true),
          check("the output does not step by zero, and is x itself or shares no memory with it", true),
        ],
        serve: (c) => kernel(c.type.label === "float32" ? "expit_inexact_f32" : "expit_inexact_f64", c.layoutOk
          ? "clean-room SIMD exp(-x) + 1/(1+e) with subnormal slow path, zero FP flags"
          : "clean-room SIMD expit on blocks of 256 gathered from strided x") },
    ],
  },
  { // hook_bottleneck.c call_nanmean and the column kernels.
    family: BN, code: "bn.nanmean(a, axis=0)", array: "a", sizes: false, fallback: "bottleneck",
    types: [T("float64", kernel("nanmean_cols_f64")), OTHER], typeText: "elements are float64",
    layouts: [{ label: "C order", ok: true }, { label: "rows skipped, a[::2]", ok: true }, { label: "columns skipped, a[:, ::2]", ok: false }],
    path: [
      { hook: "bottleneck", checks: (c) => common(c, { layout: "a is two-dimensional, and the axis that is kept has its elements next to each other: axis=0 of a C-ordered array or of a rolling-window view",
        given: ["axis is a Python int, by position or by name, and there is no other argument", "bottleneck was imported, before install() or after it"] }) },
    ],
  },
  { // hook_bottleneck.c call_nanstd and the row kernels: what pandas sends for DataFrame.std().
    family: BN, code: "bn.nanstd(a, axis=1, ddof=1)", array: "a", sizes: false, fallback: "bottleneck",
    types: [T("float64", kernel("nanstd_rows_f64")), OTHER], typeText: "elements are float64",
    layouts: [{ label: "C order", ok: true }, { label: "rows skipped, a[::2]", ok: true }, { label: "columns skipped, a[:, ::2]", ok: false }],
    path: [
      { hook: "bottleneck", checks: (c) => common(c, { layout: "a is two-dimensional, and the reduced axis has its elements next to each other: axis=1 of a C-ordered array, axis=0 of a Fortran-ordered one",
        given: ["axis and ddof are Python ints, by position or by name, and there is no other argument", "bottleneck was imported, before install() or after it"] }) },
    ],
  },
  { // hook_bottleneck.c call_nanstd and the kernels over every element: pandas' Series.std(), Astropy's sigma_clip.
    family: BN, code: "bn.nanstd(x)", array: "x", sizes: false, fallback: "bottleneck",
    types: [T("float64", kernel("nanstd_all_f64")), OTHER], typeText: "elements are float64",
    layouts: [{ label: "contiguous", ok: true }, { label: "strided, x[::2]", ok: false }],
    path: [
      { hook: "bottleneck", checks: (c) => common(c, { layout: "x is contiguous, in C or Fortran order, with at least one element, of any number of dimensions",
        given: ["axis is left out or None, or names the one axis of a one-dimensional x; ddof is a Python int", "bottleneck was imported, before install() or after it"] }) },
    ],
  },
  { // hook_bottleneck.c call_nanmedian and hook_function.c hk_nanmedian_f64.
    family: BN, code: "bn.nanmedian(a)", array: "a", fallback: "bottleneck",
    types: [T("float64", builtin("nanmedian_f64")), OTHER], typeText: "elements are float64",
    path: [
      { hook: "bottleneck", checks: (c) => common(c, { layout: "a is contiguous (any shape)",
        given: ["axis is left out or None, by position or by name, and there is no other argument", "NaNs are left out, as bottleneck leaves them out; no zero in the middle beside zeros of both signs", "bottleneck was imported, before install() or after it"] }) },
    ],
  },
  { // hook_random.c call_standard_normal and standard_normal_pcg64_{f64,f32}.
    family: ELEM, code: "rng.standard_normal(size)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("standard_normal_f64")), T("float32", builtin("standard_normal_f32")), OTHER],
    typeText: "dtype is float64 (or omitted) or float32",
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${STANDARD_NORMAL_MIN_N} elements`, ok: (n) => n >= STANDARD_NORMAL_MIN_N },
        layout: "new array, or writable aligned C- or F-contiguous out= of matching shape",
        given: ["exact numpy.random.Generator backed by exact PCG64", "matches NumPy's bit stream and post-call PCG64 state bit for bit (including has_uint32/uinteger on float32)"] }) },
    ],
  },
  { // hook_random.c call_normal and normal_pcg64_f64.
    family: ELEM, code: "rng.normal(loc, scale, size)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("normal_f64")), OTHER], typeText: "finite scalar loc and scale >= 0 (+0.0)",
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${NORMAL_MIN_N} elements`, ok: (n) => n >= NORMAL_MIN_N },
        layout: "new float64 array (size must be an int or non-empty tuple of ints)",
        given: ["exact numpy.random.Generator backed by exact PCG64", "finite scalar loc and scale with non-negative sign bit (scale=-0.0 goes to NumPy)", "matches NumPy's bit stream and post-call PCG64 state bit for bit"] }) },
    ],
  },
  { // hook_random.c call_uniform and uniform_words_f64.
    family: ELEM, code: "rng.uniform(low, high, size)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("uniform_f64")), OTHER], typeText: "scalar low and high",
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${UNIFORM_MIN_N} elements`, ok: (n) => n >= UNIFORM_MIN_N },
        layout: "new float64 array (size must be an int or non-empty tuple of ints)",
        given: ["exact numpy.random.Generator backed by exact PCG64", "high - low is finite and not negative (-0.0 counts as negative): NumPy raises its error otherwise", "matches NumPy's bit stream and post-call PCG64 state bit for bit"] }) },
    ],
  },
  { // hook_random.c call_standard_exponential and standard_exponential_pcg64_{f64,f32}.
    family: ELEM, code: "rng.standard_exponential(size)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("standard_exponential_f64")), T("float32", builtin("standard_exponential_f32")), OTHER],
    typeText: "dtype is float64 (or omitted) or float32",
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${STANDARD_EXPONENTIAL_MIN_N} elements`, ok: (n) => n >= STANDARD_EXPONENTIAL_MIN_N },
        layout: "new array, or writable aligned C- or F-contiguous out= of matching shape",
        given: ["exact numpy.random.Generator backed by exact PCG64", "method left out or \"zig\" (\"inv\" goes to NumPy)", "matches NumPy's bit stream and post-call PCG64 state bit for bit (including has_uint32/uinteger on float32)"] }) },
    ],
  },
  { // hook_random.c call_exponential and exponential_pcg64_f64.
    family: ELEM, code: "rng.exponential(scale, size)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("exponential_f64")), OTHER], typeText: "finite scalar scale >= 0 (+0.0)",
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${EXPONENTIAL_MIN_N} elements`, ok: (n) => n >= EXPONENTIAL_MIN_N },
        layout: "new float64 array (size must be an int or non-empty tuple of ints)",
        given: ["exact numpy.random.Generator backed by exact PCG64", "finite scalar scale with a non-negative sign bit (scale=-0.0 goes to NumPy, which raises)", "matches NumPy's bit stream and post-call PCG64 state bit for bit"] }) },
    ],
  },
  { // hook_random.c try_integers and the loops of random_integers.h.
    family: ELEM, code: "rng.integers(low, high, size)", array: "out", fallback: "NumPy",
    types: [T("int64", builtin("integers_i64")), T("int32", builtin("integers_i32")), T("int16", builtin("integers_i16")),
      T("int8", builtin("integers_i8")), T("uint64", builtin("integers_u64")), T("uint32", builtin("integers_u32")),
      T("uint16", builtin("integers_u16")), T("uint8", builtin("integers_u8")), T("bool", builtin("integers_bool")), OTHER],
    typeText: "dtype is int64 (or omitted), another integer type or bool",
    layouts: [{ label: "new array or scalar", ok: true }],
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${INTEGERS_MIN_N} element, or no size`, ok: (n) => n >= INTEGERS_MIN_N },
        layout: "new array (size must be an int or a tuple of ints), or a scalar",
        given: ["exact numpy.random.Generator backed by exact PCG64", "low and high are Python ints or NumPy integer scalars, with at least two values between them that dtype holds", "matches NumPy's values and post-call PCG64 state (including has_uint32/uinteger)", "rng.choice(a, size) with replacement reaches this hook from inside NumPy"] }) },
    ],
  },
  { // hook_random.c call_random and random_words_{f64,f32}.
    family: ELEM, code: "rng.random(size)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("random_f64")), T("float32", builtin("random_f32")), OTHER],
    typeText: "dtype is float64 (or omitted) or float32",
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${RANDOM_MIN_N} elements`, ok: (n) => n >= RANDOM_MIN_N },
        layout: "new array, or writable aligned C- or F-contiguous out= of matching shape",
        given: ["exact numpy.random.Generator backed by exact PCG64", "matches NumPy's bit stream and post-call PCG64 state bit for bit (including has_uint32/uinteger on float32)"] }) },
    ],
  },
  { // hook_random.c call_legacy_random_sample and hk_mt_fill_doubles (mt19937.h).
    family: ELEM, code: "np.random.rand(n)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("legacy_random_sample_f64"))], typeText: "always float64",
    layouts: [{ label: "new array", ok: true }],
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${LEGACY_RANDOM_SAMPLE_MIN_N} elements`, ok: (n) => n >= LEGACY_RANDOM_SAMPLE_MIN_N },
        layout: "new float64 array (the sizes must be ints)",
        given: ["the hook is on RandomState.random_sample, which rand calls inside NumPy, and so do np.random.random, ranf and sample", "an exact numpy.random.RandomState, as the global generator is, that draws from an exact MT19937", "matches NumPy's values and get_state()"] }) },
    ],
  },
  { // hook_random.c call_legacy_standard_normal and hk_mt_fill_normals (mt19937.h).
    family: ELEM, code: "np.random.randn(n)", array: "out", fallback: "NumPy",
    types: [T("float64", builtin("legacy_standard_normal_f64"))], typeText: "always float64",
    layouts: [{ label: "new array", ok: true }],
    path: [
      { hook: "function", checks: (c) => common(c, {
        size: { text: `at least ${LEGACY_STANDARD_NORMAL_MIN_N} elements`, ok: (n) => n >= LEGACY_STANDARD_NORMAL_MIN_N },
        layout: "new float64 array (the sizes must be ints)",
        given: ["the hook is on RandomState.standard_normal, which randn calls inside NumPy (np.random.normal does not)", "an exact numpy.random.RandomState, as the global generator is, that draws from an exact MT19937", "matches NumPy's values and get_state(), with the kept second value of a pair"] }) },
    ],
  },
];

export const css = `
.rt-controls { display: grid; gap: .55rem; margin-bottom: 1.2rem; }
.rt-controls .w-controls { margin: 0; gap: .4rem .7rem; }
.rt-controls .w-label { min-width: 6.3rem; }
.rt-path { display: flex; flex-direction: column; max-width: 36rem; margin: 0 auto; }
.rt-box { border: 1px solid var(--rule-strong); border-radius: 10px; padding: .65rem .85rem; background: var(--bg-raised); }
.w .rt-box p { margin: .2rem 0 0; font-size: .84rem; color: var(--muted); line-height: 1.45; }
.rt-box .tag { font-size: .7rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: var(--muted); }
.rt-box .title { font-weight: 650; }
.rt-stmt { background: var(--panel); font-family: var(--mono); font-size: .92rem; font-weight: 600; }
.rt-wrap.skipped { border-style: dashed; background: transparent; }
.rt-wrap.skipped .title { color: var(--muted); text-decoration: line-through; text-decoration-color: var(--rule-strong); }
.rt-hook { border-left: 3px solid var(--ink); }
.w .rt-checks { list-style: none; margin: .55rem 0 0; padding: 0; font-size: .84rem; line-height: 1.45; }
.w .rt-checks li { display: grid; grid-template-columns: 1.3rem 1fr; padding: .12rem 0; margin: 0; }
.rt-checks .mark { font-weight: 700; color: var(--good); }
.rt-checks li.fail { color: var(--bad); font-weight: 600; }
.rt-checks li.fail .mark { color: var(--bad); }
.rt-out.kernel { background: var(--hot-soft); border-color: var(--hot); }
.rt-out.kernel .title { color: var(--hot); }
.rt-out.numpy { background: var(--np-soft); border-color: var(--np); }
.rt-out.numpy .title { color: var(--np); }
.rt-out .title code { font-size: .95em; }
.rt-arrow { align-self: center; color: var(--muted); font-size: 1rem; line-height: 1; padding: .3rem 0; }
.rt-select { max-width: 100%; }
.rt-controls .w-seg { flex-wrap: wrap; max-width: 100%; }
`;

// The layouts a statement offers.
function layoutsOf(statement) {
  return statement.layouts || [{ label: "contiguous", ok: true }, { label: `strided, ${statement.array}[::2]`, ok: Boolean(statement.anyLayout) }];
}

// What a kernel is written in, on each architecture.
function written(name) {
  const where = C_KERNELS[name];
  if (!where) return "assembly";
  if (where === "both") return "C";
  return where === "ARM64" ? "C on ARM64, assembly on x86-64" : "C on x86-64, assembly on ARM64";
}

// Works out the path a call takes. Returns the boxes of the figure in order.
function route(statement, state) {
  const type = statement.types[state.type];
  const extra = statement.extra ? statement.extra.options[state.extra] : null;
  const c = {
    statement, type, extra,
    plain: state.kind === "plain",
    layoutOk: layoutsOf(statement)[state.layout].ok,
    n: SIZES[state.size],
    typeOk: (type.serve !== null || type.k !== undefined) && (!type.serve || !type.serve.inexact || Boolean(extra && extra.inexact)),
  };
  const steps = [{ box: "statement", code: statement.code }];
  for (const [i, stage] of statement.path.entries()) {
    if (stage.applies && !stage.applies(c)) continue;
    if (stage.via) steps.push({ box: "wrapper", title: stage.viaTitle || (i === 0 ? "NumPy's Python wrapper" : "NumPy's own code"), text: stage.via });
    const checks = stage.checks(c);
    steps.push({ box: "hook", hook: stage.hook, checks, note: stage.note });
    if (checks.every((x) => x.ok)) {
      if (stage.skips) steps.push({ box: "wrapper", skipped: true, title: "NumPy's Python wrapper", text: SKIPPED });
      steps.push({ box: "serve", ...(stage.serve ? stage.serve(c) : type.serve), bottleneck: statement.fallback === "bottleneck" });
      return steps;
    }
  }
  steps.push({ box: "fallback", bottleneck: statement.fallback === "bottleneck", detour: statement.detour || "about 1 ns" });
  return steps;
}

function drawServe(step) {
  const how = step.how ? `, ${step.how}` : "";
  if (step.kind === "lane") {
    return h("div", { class: "rt-box rt-out kernel" },
      h("div", { class: "title" }, "NumPy's own inner loop, called directly"),
      h("p", {}, "The loop NumPy would have run, asked for once for this ufunc and these operand types and kept. The binding allocates the output and calls the loop with NumPy's counts and strides, so the result is NumPy's by construction. Floating-point errors go to NumPy's own handler, so warnings and np.errstate are unchanged."));
  }
  if (step.kind === "ownloop") {
    return h("div", { class: "rt-box rt-out kernel" },
      h("div", { class: "title" }, "NumPy's own inner loop, called directly"),
      h("p", {}, "The binding replaced this ufunc's loop for in-place arithmetic and kept NumPy's. It calls NumPy's loop once per run, with the arguments NumPy's reduceat would give it, so the result is NumPy's by construction, and skips the replacement's cost on every run. No kernel serves the call, so it is not counted."));
  }
  if (step.kind === "builtin") {
    return h("div", { class: "rt-box rt-out kernel" },
      h("div", { class: "title" }, "Loop built into hotkernels: ", h("code", {}, step.name), ` (C${how})`),
      h("p", {}, step.bottleneck
        ? "Plain C inside the binding, not one of the judged kernels. delivery check compares it with bottleneck: the result is bottleneck's own, bit for bit."
        : "Plain C inside the binding, not one of the judged kernels. delivery check compares it with NumPy like the rest of the binding: the result is NumPy's, bit for bit."));
  }
  const exact = step.bottleneck
    ? "The result is bottleneck's own, bit for bit."
    : step.inexact
      ? "The result has NumPy's type and shape and is within the kernel's declared tolerance of NumPy's values, not bit-identical."
      : "The result is the one NumPy returns: the same type, shape and bits.";
  return h("div", { class: "rt-box rt-out kernel" },
    h("div", { class: "title" }, "Kernel: ", h("code", {}, step.name), ` (${written(step.name)}${how})`),
    h("p", {}, exact));
}

function drawStep(step) {
  if (step.box === "statement") return h("div", { class: "rt-box rt-stmt" }, step.code);
  if (step.box === "wrapper") {
    return h("div", { class: `rt-box rt-wrap${step.skipped ? " skipped" : ""}` },
      h("div", { class: "title" }, step.title), h("p", {}, step.text));
  }
  if (step.box === "hook") {
    const hook = HOOKS[step.hook];
    return h("div", { class: "rt-box rt-hook" },
      h("div", { class: "tag" }, "Hook"),
      h("div", { class: "title" }, hook.name),
      h("p", {}, hook.pointer),
      step.note && h("p", {}, step.note),
      h("ul", { class: "rt-checks" }, step.checks.map((c) =>
        h("li", { class: c.ok ? "" : "fail" }, h("span", { class: "mark", "aria-label": c.ok ? "met" : "not met" }, c.ok ? "✓" : "✗"), h("span", {}, c.label)))));
  }
  if (step.box === "serve") return drawServe(step);
  return h("div", { class: "rt-box rt-out numpy" },
    h("div", { class: "title" }, step.bottleneck ? "bottleneck's own code, as before" : "NumPy's own code, as before"),
    h("p", {}, `The call goes on with the caller's own arguments. Cost of the detour: ${step.detour}.`));
}

export default function mount(el) {
  const state = { statement: 0, type: 0, layout: 0, kind: "plain", size: 1, extra: 0 };

  // The statements, grouped by family, each option's value its index in STATEMENTS.
  const families = [...new Set(STATEMENTS.map((s) => s.family))];
  const select = h("select", { class: "w-select rt-select", "aria-label": "Statement",
    onchange: () => { state.statement = Number(select.value); state.type = 0; state.layout = 0; state.extra = 0; controls(); draw(); } },
  families.map((family) => h("optgroup", { label: family },
    STATEMENTS.map((s, i) => (s.family === family ? h("option", { value: i }, s.code) : null)))));
  const choices = h("div", { class: "rt-controls" });
  const path = h("div", { class: "rt-path", "aria-live": "polite" });

  function row(label, options, value, set) {
    return h("div", { class: "w-controls" }, h("span", { class: "w-label" }, label),
      seg(options, value, (v) => { set(v); draw(); }));
  }

  // The choices depend on the statement: its element types, its layouts, and its extra question if it has one.
  function controls() {
    const statement = STATEMENTS[state.statement];
    choices.replaceChildren(
      row("Element type", statement.types.map((t, i) => ({ value: i, label: t.label })), state.type, (v) => { state.type = Number(v); }),
      row("Layout", layoutsOf(statement).map((l, i) => ({ value: i, label: l.label })), state.layout, (v) => { state.layout = Number(v); }),
      row("Kind", [{ value: "plain", label: "plain ndarray" }, { value: "subclass", label: "a subclass" }], state.kind, (v) => { state.kind = v; }),
    );
    if (statement.sizes !== false) {
      choices.append(row("Size", SIZES.map((n, i) => ({ value: i, label: n.toLocaleString("en-US") })), state.size, (v) => { state.size = Number(v); }));
    }
    if (statement.extra) {
      choices.append(row(statement.extra.label, statement.extra.options.map((o, i) => ({ value: i, label: o.label })), state.extra, (v) => { state.extra = Number(v); }));
    }
  }

  function draw() {
    const steps = route(STATEMENTS[state.statement], state);
    path.replaceChildren();
    steps.forEach((step, i) => {
      if (i > 0) path.append(h("div", { class: "rt-arrow", "aria-hidden": "true" }, "↓"));
      path.append(drawStep(step));
    });
  }

  el.append(
    h("div", { class: "w-controls" }, h("span", { class: "w-label" }, "Statement"), select),
    choices,
    h("div", { class: "w-stage" }, path),
    h("p", { class: "w-note" }, "A call no hook takes is passed on with the caller's own arguments; nothing is converted or copied on the way. Checks that only read data, such as a mask's bytes, are shown as met: the figure does not describe the values."),
  );
  controls();
  draw();
}
