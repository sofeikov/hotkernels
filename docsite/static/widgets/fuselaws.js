// The laws of fusion, on expressions the reader picks.
//
// The lazy layer computes an expression with a kernel by relying on named
// equations, the laws of prototypes/lazy/laws.py: a reading law says that a
// call the program wrote is one operation of a pattern, a matching law that
// two trees are one pattern, and a fusion law that a result need not be
// written to memory. An equation that would not give NumPy's bits is a record
// there too, with operands on which its two sides differ. The reader picks a
// short expression and sees three things: the passes over memory NumPy makes
// for it, with their temporaries, beside the layer's one pass; the laws that
// take the line the program wrote to what is computed, each by its name and
// its statement; and, for an equation the layer must not apply, the operands
// on which the two sides differ, with the bits of each side.
//
// What the figure encodes, and where each part comes from:
//
// - Every law's name, kind, statement, condition, the architectures it holds
//   on, its limits and its counterexample are data/laws.json, which the build
//   writes from the registry itself (docsite/data.py, `laws`). Nothing of a
//   law is typed here but its name. A limit's value is the constant of
//   prototypes/lazy/fuse.py it names. The two sides of a counterexample are
//   run by the build, with NumPy, on the machine that builds the site, which
//   the figure names; a multiply-add's side is made in exact arithmetic and
//   rounded once, as the registry's record makes it.
// - The expressions of APPLIED and what the layer does with each, and with the
//   left side of each rejected equation (LEFT_TO), were recorded by running the
//   line on lazy arrays of 100,000 float64 elements with the prototype, fusion
//   on, its C core and the eighty-one kernels built, on an Apple M1 Pro
//   (ARM64) with NumPy 2.5.5. The shape is fuse.whole_shape's name for the
//   expression fuse.find read; the kernel calls, and the order each takes its
//   operands in, are the steps fuse._Program wrote; the reading laws are those
//   fuse.laws_of names on the line's nodes. Every result had NumPy's bits.
// - Which matching and fusion laws a line relies on follows from that record:
//   a `commute` law where a kernel takes two operands in another order than
//   the program wrote them, `twice-read` where one array is given twice,
//   `map-map` where one kernel makes the expression, `blocks` where several
//   do, `fold-map` for the sum, `store-map` for the write into part of an
//   array, `in-place` for the operator that writes over its operand.
// - NumPy's passes are counting, not timing: one pass for each call, and a
//   temporary for each call whose result only the next call reads. The figure
//   states no speed.
//
// Attributes:
//   data-example  the expression shown first: a key of APPLIED (default
//                 scaled), or the name of a rejected record, such as add-negated

import { h, seg, stat, loadData, fmtN } from "./util.js";

// The kinds of record, as the registry's `Kind` names them.
const READING = "reading", MATCHING = "matching", FUSION = "fusion", REJECTED = "rejected";
// The kinds of record the layer applies. A record of another kind, a rejected equation or a law that is true
// and not applied (a candidate), is never a step of an example.
const APPLIED_KINDS = new Set([READING, MATCHING, FUSION]);
// The two groups of the picker.
const GROUP_APPLIED = "applied", GROUP_REJECTED = "rejected";
// How the figure writes an architecture's name.
const ARCHITECTURES = { arm64: "ARM64", x86_64: "x86-64" };
// The elements of a block and the size of its buffer in kilobytes, eight bytes an element: the law `blocks`.
const BLOCK_LIMIT = "BLOCK_ELEMENTS", BYTES = 8;

// What an expression's intermediate is in the layer's pass.
const REGISTER = "The product is never an array: it is a register inside the kernel.";
const BUFFER = (block) => `What the first kernel gives the second is a buffer of one block, ${fmtN(block)} elements and ${(block * BYTES) / 1024} KB, reused for every block: written and read within the cache.`;

// A pass of NumPy is [the call, the arrays it reads, what it writes]; a step of
// the layer is [the kernel, what it computes, the arrays it reads, what it
// writes]. A name t1, t2 is a temporary array, `buffer` a buffer of one block.
// `steps` are the laws in the order they are applied, each group with the form
// the line has after it; the last group is the fusion laws, after which the
// form is the kernel calls.
const APPLIED = {
  scaled: {
    code: "a + s * b",
    numpy: [["s * b", ["b"], "t1"], ["a + t1", ["a", "t1"], "result"]],
    layer: [["fuse_add_scaled_f64", "a + s * b", ["a", "b"], "result"]],
    shape: "add(V0,mul(S0,V1))",
    steps: [{ laws: ["map-map"] }],
    keeps: () => REGISTER,
  },
  commuted: {
    code: "s * b + a",
    numpy: [["s * b", ["b"], "t1"], ["t1 + a", ["t1", "a"], "result"]],
    layer: [["fuse_add_scaled_f64", "a + s * b", ["a", "b"], "result"]],
    shape: "add(V0,mul(S0,V1))",
    steps: [{ laws: ["commute-add"], form: "a + s * b" }, { laws: ["map-map"] }],
    keeps: () => `${REGISTER} The kernel is the one that serves <code>a + s * b</code>: it adds the product to <code>a</code>, where the program added <code>a</code> to the product.`,
  },
  square: {
    code: "x ** 2 + y",
    numpy: [["x ** 2", ["x"], "t1"], ["t1 + y", ["t1", "y"], "result"]],
    layer: [["fuse_sq_v_f64", "np.square(x)", ["x"], "buffer"], ["fuse_add_v_v_f64", "buffer + y", ["buffer", "y"], "result"]],
    shape: "add(V0,sq(V1))",
    steps: [{ laws: ["square"], form: "np.square(x) + y" }, { laws: ["blocks"] }],
    keeps: BUFFER,
  },
  sumsq: {
    code: "np.sum(x * x)",
    numpy: [["x * x", ["x"], "t1"], ["np.sum(t1)", ["t1"], "a number"]],
    layer: [["fuse_sum_squares_f64", "np.sum(np.square(x))", ["x"], "a number"]],
    shape: "sum(sq(V0))",
    steps: [{ laws: ["square-product"], form: "np.sum(np.square(x))" }, { laws: ["fold-map"] }],
    keeps: () => "No array of squares is written: the kernel squares each element as it adds it, in NumPy's pairwise order.",
  },
  radians: {
    code: "np.radians(x) + y",
    numpy: [["np.radians(x)", ["x"], "t1"], ["t1 + y", ["t1", "y"], "result"]],
    layer: [["fuse_add_scaled_f64", "y + (pi / 180) * x", ["y", "x"], "result"]],
    shape: "add(V0,mul(S0,V1))",
    steps: [{ laws: ["scale-radians"], form: "x * (pi / 180) + y" },
      { laws: ["commute-add", "commute-mul"], form: "y + (pi / 180) * x" }, { laws: ["map-map"] }],
    keeps: () => `${REGISTER} The constant is a number the kernel is handed, the float64 NumPy's own loop multiplies by.`,
  },
  twice: {
    code: "a + s * a",
    numpy: [["s * a", ["a"], "t1"], ["a + t1", ["a", "t1"], "result"]],
    layer: [["fuse_add_scaled_f64", "a + s * a", ["a"], "result"]],
    shape: "add(V0,mul(S0,V1))",
    steps: [{ laws: ["twice-read"], form: "a + s * b      # with a given for b: one pointer, twice" }, { laws: ["map-map"] }],
    keeps: () => `${REGISTER} The kernel for <code>a + s * b</code> is given the one array for both of its inputs.`,
  },
  inplace: {
    code: "x -= s * y",
    numpy: [["s * y", ["y"], "t1"], ["x -= t1", ["x", "t1"], "x"]],
    layer: [["fuse_sub_scaled_f64", "x - s * y", ["x", "y"], "x"]],
    shape: "sub(V0,mul(S0,V1))",
    steps: [{ laws: ["operator-write-sub"], form: "x - s * y      # laid out as x" }, { laws: ["map-map", "in-place"] }],
    keeps: () => `${REGISTER} The result goes into <code>x</code> itself when nothing reads what <code>x</code> held and no exception is reported, and into new memory otherwise.`,
  },
  store: {
    code: "u[1:-1] = a[1:-1] + s * b[1:-1]",
    numpy: [["s * b[1:-1]", ["b[1:-1]"], "t1"], ["a[1:-1] + t1", ["a[1:-1]", "t1"], "t2"], ["u[1:-1] = t2", ["t2"], "u[1:-1]"]],
    layer: [["fuse_add_scaled_f64", "a[1:-1] + s * b[1:-1]", ["a[1:-1]", "b[1:-1]"], "u[1:-1]"]],
    shape: "add(V0,mul(S0,V1))",
    steps: [{ laws: ["map-map", "store-map"] }],
    keeps: () => `${REGISTER} The sum is not an array either: the kernel writes straight into that part of <code>u</code>.`,
  },
  maximum: {
    code: "np.maximum(a, s) + b",
    numpy: [["np.maximum(a, s)", ["a"], "t1"], ["t1 + b", ["t1", "b"], "result"]],
    layer: [["fuse_max_s_v_f64", "np.maximum(s, a)", ["a"], "buffer"], ["fuse_add_v_v_f64", "buffer + b", ["buffer", "b"], "result"]],
    shape: "add(V0,max(S0,V1))",
    steps: [{ laws: ["commute-max"], form: "np.maximum(s, a) + b" }, { laws: ["blocks"] }],
    keeps: (block) => `${BUFFER(block)} This is the layer on ARM64, where the figure's programs were recorded. On x86-64 it matches a maximum's operands only in the order the program wrote them.`,
  },
};

// What NumPy and the layer do with the left side of each rejected equation, by
// the record's name. `layer` is null where the left side is one operation,
// which is NumPy's own call. `sides` names the two sides where the record's
// statement is not written `left = right`; `how` says what the kernel does
// where its name does not.
const LEFT_TO = {
  contract: {
    sides: ["a * b + c", "one multiply-add"],
    numpy: [["a * b", ["a", "b"], "t1"], ["t1 + c", ["t1", "c"], "result"]],
    layer: [["fuse_add_product_f64", "c + a * b", ["c", "a", "b"], "result"]],
    how: "It multiplies and then adds, two instructions, each rounded by itself.",
  },
  "reciprocal-number": { numpy: [["x / s", ["x"], "result"]], layer: null },
  "reciprocal-array": { numpy: [["x / y", ["x", "y"], "result"]], layer: null },
  "regroup-product": {
    numpy: [["s1 * x", ["x"], "t1"], ["s0 * t1", ["t1"], "result"]],
    layer: [["fuse_mul_s_v_f64", "s1 * x", ["x"], "buffer"], ["fuse_mul_s_v_f64", "s0 * buffer", ["buffer"], "result"]],
  },
  "regroup-quotient": {
    numpy: [["x / s0", ["x"], "t1"], ["t1 / s1", ["t1"], "result"]],
    layer: [["fuse_div_v_s_f64", "x / s0", ["x"], "buffer"], ["fuse_div_v_s_f64", "buffer / s1", ["buffer"], "result"]],
  },
  "add-zero": { numpy: [["x + 0.0", ["x"], "result"]], layer: null },
  "negate-difference": {
    numpy: [["a - b", ["a", "b"], "t1"], ["-t1", ["t1"], "result"]],
    layer: [["fuse_sub_v_v_f64", "a - b", ["a", "b"], "buffer"], ["fuse_neg_v_f64", "-buffer", ["buffer"], "result"]],
  },
  "root-of-square": {
    numpy: [["x * x", ["x"], "t1"], ["np.sqrt(t1)", ["t1"], "result"]],
    layer: [["fuse_sq_v_f64", "np.square(x)", ["x"], "buffer"], ["fuse_sqrt_v_f64", "np.sqrt(buffer)", ["buffer"], "result"]],
  },
  "add-negated": {
    numpy: [["-b", ["b"], "t1"], ["a + t1", ["a", "t1"], "result"]],
    layer: [["fuse_neg_v_f64", "-b", ["b"], "buffer"], ["fuse_add_v_v_f64", "a + buffer", ["a", "buffer"], "result"]],
  },
  "subtract-negated": {
    numpy: [["-b", ["b"], "t1"], ["a - t1", ["a", "t1"], "result"]],
    layer: [["fuse_neg_v_f64", "-b", ["b"], "buffer"], ["fuse_sub_v_v_f64", "a - buffer", ["a", "buffer"], "result"]],
  },
  "negate-product": {
    numpy: [["-a", ["a"], "t1"], ["t1 * b", ["t1", "b"], "result"]],
    layer: [["fuse_neg_v_f64", "-a", ["a"], "buffer"], ["fuse_mul_v_v_f64", "buffer * b", ["buffer", "b"], "result"]],
  },
  "square-negated": {
    numpy: [["-x", ["x"], "t1"], ["t1 ** 2", ["t1"], "result"]],
    layer: [["fuse_neg_v_f64", "-x", ["x"], "buffer"], ["fuse_sq_v_f64", "np.square(buffer)", ["buffer"], "result"]],
  },
};

export const css = `
.fl-picks { display: flex; flex-wrap: wrap; gap: .35rem; margin-bottom: 1rem; }
.fl-pick { font-family: var(--mono); font-size: .76rem; padding: .3rem .6rem; border-radius: 999px; cursor: pointer; border: 1px solid var(--rule-strong); background: var(--bg-raised); color: var(--ink-soft); }
.fl-pick:hover { border-color: var(--hot); }
.fl-pick.on { background: var(--ink); color: var(--bg); border-color: var(--ink); }
.w p.fl-title { font-size: .72rem; font-weight: 650; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); margin: 1.1rem 0 .5rem; }
.w p.fl-title.first { margin-top: 0; }
.fl-cols { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .8rem; }
@media (max-width: 640px) { .fl-cols { grid-template-columns: minmax(0, 1fr); } }
.fl-col { border: 1px solid var(--rule); border-top: 3px solid var(--c); border-radius: 10px; padding: .6rem .7rem .7rem; background: var(--bg); min-width: 0; }
.fl-col.np { --c: var(--np); }
.fl-col.hot { --c: var(--hot); }
.fl-col > b { display: block; font-size: .8rem; color: var(--c); margin-bottom: .5rem; }
.fl-pass { display: grid; grid-template-columns: 3.1rem minmax(0, 1fr); gap: .3rem .5rem; align-items: start; padding: .45rem 0; border-top: 1px dashed var(--rule); }
.fl-pass:first-of-type { border-top: 0; padding-top: 0; }
.fl-n { font-size: .66rem; font-weight: 650; letter-spacing: .05em; text-transform: uppercase; color: var(--muted); white-space: nowrap; padding-top: .12rem; }
.fl-what { display: grid; gap: .3rem; min-width: 0; }
.fl-flow { display: flex; flex-wrap: wrap; gap: .3rem .4rem; align-items: center; min-width: 0; }
.fl-op { font-family: var(--mono); font-size: .74rem; color: var(--ink); overflow-wrap: anywhere; }
.fl-op b { font-weight: 650; }
.fl-op i { font-style: normal; color: var(--muted); }
.fl-arrow { color: var(--muted); font-size: .8rem; }
.fl-into { display: inline-flex; align-items: center; gap: .4rem; white-space: nowrap; }
.fl-strip { --c: var(--np); --soft: var(--np-soft); display: inline-flex; align-items: center; gap: .35rem; height: 1.5rem; padding: 0 .5rem; min-width: 3rem; border-radius: 5px; border: 1.5px solid var(--c); color: var(--c); font-family: var(--mono); font-size: .7rem; white-space: nowrap;
  background-color: var(--soft); background-image: repeating-linear-gradient(90deg, transparent 0 .6rem, color-mix(in srgb, var(--c) 20%, transparent) .6rem calc(.6rem + 1px)); }
.fl-strip small { font-family: var(--sans); font-size: .62rem; letter-spacing: .03em; }
.fl-strip.tmp { --c: var(--k-reduction); --soft: var(--k-reduction-soft); border-style: dashed; }
.fl-strip.res { --c: var(--good); --soft: var(--good-soft); }
.fl-strip.buf { --c: var(--muted); --soft: var(--panel); border-style: dotted; min-width: 0; }
.fl-strip.num { --c: var(--good); --soft: var(--good-soft); border-radius: 999px; min-width: 0; background-image: none; }
.w p.fl-keeps { font-size: .78rem; color: var(--muted); margin-top: .55rem; line-height: 1.45; }
.fl-calc { display: grid; gap: .4rem; }
.fl-form { font-family: var(--mono); font-size: .82rem; background: var(--code-bg); padding: .42rem .7rem; border-radius: 8px; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.5; }
@media (max-width: 560px) { .fl-form small { display: block; margin-right: 0; } }
.fl-form small { font-family: var(--sans); font-size: .68rem; letter-spacing: .05em; text-transform: uppercase; color: var(--muted); margin-right: .6rem; }
.fl-form.kernel { background: var(--hot-soft); color: var(--hot); white-space: normal; display: flex; flex-wrap: wrap; gap: .15rem 1.1rem; }
.fl-form.kernel span { overflow-wrap: anywhere; }
.fl-form.kernel small { color: inherit; opacity: .8; white-space: nowrap; }
.fl-form.refused { background: var(--bad-soft); color: var(--bad); }
.fl-form.refused span { text-decoration: line-through; }
.fl-form.refused small { color: inherit; opacity: .8; }
.fl-law { --k: var(--muted); --soft: var(--panel); margin-left: .9rem; border-left: 2px solid var(--k); padding: .1rem 0 .1rem .7rem; }
.fl-law.reading { --k: var(--k-view); --soft: var(--k-view-soft); }
.fl-law.matching { --k: var(--k-matmul); --soft: var(--k-matmul-soft); }
.fl-law.fusion { --k: var(--hot); --soft: var(--hot-soft); }
.fl-law.rejected { --k: var(--bad); --soft: var(--bad-soft); }
.fl-law summary { cursor: pointer; display: flex; flex-wrap: wrap; gap: .2rem .55rem; align-items: baseline; list-style: none; font-size: .84rem; line-height: 1.45; }
.fl-law summary::-webkit-details-marker { display: none; }
.fl-law summary::after { content: "+ its record"; font-size: .7rem; color: var(--muted); margin-left: auto; white-space: nowrap; }
.fl-law summary:hover::after { color: var(--k); }
.fl-law[open] summary::after { content: "− close"; }
.fl-eq { font-family: var(--mono); font-weight: 700; color: var(--k); }
.fl-name { font-family: var(--mono); font-size: .74rem; font-weight: 650; padding: .06rem .5rem; border-radius: 999px; border: 1.5px solid var(--k); background: var(--soft); color: var(--k); white-space: nowrap; }
.fl-kind { font-size: .64rem; font-weight: 650; letter-spacing: .06em; text-transform: uppercase; color: var(--k); }
.fl-more { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: .2rem .8rem; margin: .45rem 0 .3rem; font-size: .8rem; line-height: 1.45; }
.fl-more dt { font-size: .66rem; font-weight: 650; letter-spacing: .05em; text-transform: uppercase; color: var(--muted); padding-top: .15rem; }
.fl-more dd { margin: 0; color: var(--ink-soft); overflow-wrap: anywhere; }
.fl-more .m { font-family: var(--mono); font-size: .76rem; }
.fl-operands { display: flex; flex-wrap: wrap; gap: .35rem; margin-bottom: .6rem; }
.fl-operand { font-family: var(--mono); font-size: .76rem; padding: .15rem .55rem; border-radius: 6px; border: 1px solid var(--rule-strong); background: var(--bg-raised); overflow-wrap: anywhere; }
.fl-sides { display: grid; gap: .6rem; }
.fl-side { border: 1px solid var(--c); border-radius: 10px; padding: .5rem .7rem; background: var(--bg); min-width: 0; }
.fl-side.np { --c: var(--np); }
.fl-side.bad { --c: var(--bad); }
.fl-side > b { font-size: .78rem; color: var(--c); }
.fl-side .m { font-family: var(--mono); font-size: .74rem; color: var(--muted); margin-left: .5rem; overflow-wrap: anywhere; }
.fl-val { font-family: var(--mono); font-size: .9rem; font-weight: 650; word-break: break-all; margin-top: .2rem; }
.fl-bits { display: flex; flex-wrap: wrap; gap: 2px 8px; margin-top: .35rem; font-family: var(--mono); font-size: .7rem; line-height: 1.5; }
.fl-bits .g { word-break: break-all; }
.fl-bits i { font-style: normal; color: var(--muted); }
.fl-bits i.diff { color: var(--bad); background: var(--bad-soft); font-weight: 700; border-radius: 2px; }
.fl-bits .lab { color: var(--muted); font-family: var(--sans); font-size: .64rem; letter-spacing: .05em; text-transform: uppercase; align-self: center; }
`;

// Which kind of memory a name of a pass is: a temporary, a block's buffer, a number, the result, or an array read.
function kindOf(name, written) {
  if (/^t\d+$/.test(name)) return "tmp";
  if (name === "buffer") return "buf";
  if (name === "a number") return "num";
  return written ? "res" : "arr";
}

// One array of a pass, drawn as a strip of memory.
function strip(name, written = false) {
  const kind = kindOf(name, written);
  return h("span", { class: `fl-strip ${kind}` }, name, kind === "tmp" && written ? h("small", {}, "temporary") : null);
}

// One row: what is computed, and under it the arrays read and the one written.
function passRow(label, what, reads, writes) {
  return h("div", { class: "fl-pass" },
    h("span", { class: "fl-n" }, label),
    h("div", { class: "fl-what" }, what,
      h("div", { class: "fl-flow" }, ...reads.map((name) => strip(name)),
        h("span", { class: "fl-into" }, h("span", { class: "fl-arrow" }, "→"), strip(writes, true)))));
}

// The 64 bits of a float64, from sixteen hexadecimal digits.
const binary = (hex) => BigInt(`0x${hex}`).toString(2).padStart(64, "0");

// How many bits of two float64 values differ.
const bitsApart = (one, other) => [...binary(one)].filter((bit, i) => bit !== binary(other)[i]).length;

// The bits of one value as sign, exponent and fraction, with those that differ from `other` marked.
function bitsView(hex, other) {
  const mine = binary(hex), theirs = binary(other);
  const group = (from, to) => h("span", { class: "g" }, ...[...mine.slice(from, to)].map((bit, i) =>
    h("i", { class: bit !== theirs[from + i] ? "diff" : "" }, bit)));
  return h("div", { class: "fl-bits" },
    h("span", { class: "lab" }, "sign"), group(0, 1),
    h("span", { class: "lab" }, "exponent"), group(1, 12),
    h("span", { class: "lab" }, "fraction"), group(12, 64));
}

// "a, b and c".
function listed(items) {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

// "2 passes", "1 pass".
const counted = (n, one, many) => `${n} ${n === 1 ? one : many}`;

// The registry writes a condition without a capital; a sentence of the figure starts with one.
const sentence = (text) => `${text[0].toUpperCase()}${text.slice(1)}${text.endsWith(".") ? "" : "."}`;

export default async function mount(el) {
  const data = await loadData("laws");
  const byName = new Map(data.records.map((law) => [law.name, law]));
  const rejected = data.records.filter((law) => law.kind === REJECTED);
  const here = ARCHITECTURES[data.architecture] || data.architecture;
  const block = byName.get("blocks").limits.find((limit) => limit.name === BLOCK_LIMIT).value;

  // A law the figure names and the registry no longer has is a figure that is out of date: say so, loudly.
  for (const [key, example] of Object.entries(APPLIED)) {
    for (const name of example.steps.flatMap((step) => step.laws)) {
      if (!byName.has(name) || !APPLIED_KINDS.has(byName.get(name).kind)) throw new Error(`fuselaws: ${key} names ${name}, which is no law the layer applies`);
    }
  }

  // The left and the right side of a rejected equation, as the figure writes them.
  const sidesOf = (law) => (LEFT_TO[law.name] && LEFT_TO[law.name].sides) || law.statement.split(" = ");

  let group = byName.has(el.dataset.example) && byName.get(el.dataset.example).kind === REJECTED ? GROUP_REJECTED : GROUP_APPLIED;
  const chosen = {
    [GROUP_APPLIED]: APPLIED[el.dataset.example] ? el.dataset.example : "scaled",
    [GROUP_REJECTED]: group === GROUP_REJECTED ? el.dataset.example : "add-negated",
  };

  const picks = h("div", { class: "fl-picks", role: "group", "aria-label": "Expression" });
  const passes = h("div", { class: "fl-cols" });
  // The picture of the passes with its title and its key: hidden for a record the figure has no passes for.
  const passSection = h("div", {});
  const calc = h("div", { class: "fl-calc" });
  const calcTitle = h("p", { class: "fl-title" });
  const counterTitle = h("p", { class: "fl-title" }, "Operands on which the two sides differ");
  const counter = h("div", {});
  const verdict = h("p", { class: "w-verdict", "aria-live": "polite" });
  const numpyPasses = stat("NumPy's passes over memory", "np");
  const temporaries = stat("temporary arrays NumPy writes");
  const layerPasses = stat("the layer's passes over memory", "hot");
  const last = stat("");
  const lastLabel = last.querySelector(".w-stat-l");

  // What a law's record says beyond its statement: the body of its row.
  function more(law) {
    const rows = [[law.kind === REJECTED ? "Why not" : "Condition", sentence(law.condition)]];
    if (law.kind !== REJECTED) {
      rows.push(["Holds on", law.holds_on.length > 1 ? listed(law.holds_on.map((a) => ARCHITECTURES[a] || a)) : `${ARCHITECTURES[law.holds_on[0]] || law.holds_on[0]} alone`]);
      if (law.holds_on.length === 1 && law.counterexample) {
        const elsewhere = Object.keys(ARCHITECTURES).filter((a) => !law.holds_on.includes(a)).map((a) => ARCHITECTURES[a]);
        rows.push([`On ${listed(elsewhere)}`, h("span", {}, "Its two sides differ on ",
          h("span", { class: "m" }, law.counterexample.operands.map((o) => `${o.name} = ${o.value.text}`).join(", ")), ".")]);
      }
      rows.push(["Limits", law.limits.length
        ? h("span", { class: "m" }, law.limits.map((limit) => `${limit.name} = ${fmtN(limit.value)}`).join(", "))
        : `None: ${law.unlimited}.`]);
    }
    return h("dl", { class: "fl-more" }, ...rows.flatMap(([term, text]) => [h("dt", {}, term), h("dd", {}, text)]));
  }

  // One law of the calculation: the sign, its name, its kind and its statement, and its record on request.
  function lawRow(name, open = false) {
    const law = byName.get(name);
    return h("details", { class: `fl-law ${law.kind}`, open },
      h("summary", {}, h("span", { class: "fl-eq" }, law.kind === REJECTED ? "≠" : "="),
        h("span", { class: "fl-name" }, law.name), h("span", { class: "fl-kind" }, law.kind), h("span", {}, law.statement)),
      more(law));
  }

  // The two columns: NumPy's calls, each a pass, and the layer's one pass.
  function drawPasses(numpy, layer, note) {
    const temps = numpy.filter(([, , writes]) => kindOf(writes, true) === "tmp").length;
    const steps = layer
      ? layer.map(([kernel, computes, reads, writes], i) => passRow(layer.length > 1 ? `step ${i + 1}` : "kernel",
        h("span", { class: "fl-op" }, h("b", {}, kernel), " ", h("i", {}, computes)), reads, writes))
      : numpy.map(([call, reads, writes]) => passRow("call", h("span", { class: "fl-op" }, h("b", {}, "NumPy's own call"), " ", h("i", {}, call)), reads, writes));
    passes.replaceChildren(
      h("div", { class: "fl-col np" },
        h("b", {}, `NumPy: ${counted(numpy.length, "call, one pass over memory", "calls, each a pass over memory")}`),
        ...numpy.map(([call, reads, writes], i) => passRow(`pass ${i + 1}`, h("span", { class: "fl-op" }, call), reads, writes)),
        h("p", { class: "fl-keeps" }, temps
          ? `${counted(temps, "temporary array is", "temporary arrays are")} written to memory, read back once by the next call, and thrown away.`
          : "One call and no temporary: there is nothing between two operations to save.")),
      h("div", { class: "fl-col hot" },
        h("b", {}, layer && layer.length > 1 ? `The layer: one pass, ${layer.length} kernels on a block of ${fmtN(block)} elements at a time` : "The layer: one pass"),
        ...steps,
        h("p", { class: "fl-keeps", html: note })));
    numpyPasses.set(String(numpy.length));
    temporaries.set(String(temps));
    layerPasses.set("1");
    return temps;
  }

  function renderApplied(key) {
    const example = APPLIED[key];
    const temps = drawPasses(example.numpy, example.layer, example.keeps(block));
    const names = example.steps.flatMap((step) => step.laws);
    const kernels = example.layer.map(([kernel]) => kernel);
    calcTitle.textContent = "By which laws";
    calc.replaceChildren(
      h("div", { class: "fl-form" }, h("small", {}, "the program writes"), example.code),
      ...example.steps.flatMap((step) => [
        ...step.laws.map((name) => lawRow(name)),
        step.form
          ? h("div", { class: "fl-form" }, step.form)
          : h("div", { class: "fl-form kernel" },
            h("span", {}, h("small", {}, kernels.length > 1 ? `${kernels.length} kernels, one pass` : "one kernel, one pass"), kernels.join(", then ")),
            h("span", {}, h("small", {}, "shape"), example.shape)),
      ]));
    counterTitle.hidden = true;
    counter.replaceChildren();
    verdict.className = "w-verdict good";
    verdict.innerHTML = `NumPy makes ${counted(example.numpy.length, "pass", "passes")} over memory and writes ${counted(temps, "temporary array", "temporary arrays")}. The layer makes one pass and writes none, by ${listed(names.map((name) => `<code>${name}</code>`))}, and the bits are NumPy's.`;
    last.className = "w-stat good";
    last.set(String(names.length));
    lastLabel.textContent = names.length === 1 ? "law it relies on" : "laws it relies on";
  }

  function renderRejected(name) {
    const law = byName.get(name);
    const [left, right] = sidesOf(law);
    const known = LEFT_TO[name];
    const example = law.counterexample;
    if (known) {
      const kernels = known.layer ? known.layer.map(([kernel]) => kernel) : [];
      const note = !known.layer
        ? "One operation by itself is NumPy's own call, so what is computed is what the program wrote."
        : `The layer computes what the program wrote, operation for operation: ${kernels.map((kernel) => `<code>${kernel}</code>`).join(", then ")}. ${known.how || (kernels.length > 1 ? "What the first gives the second is a buffer of one block, in the cache." : "")}`;
      drawPasses(known.numpy, known.layer, note);
    } else {
      // A record added to the registry since the figure was written: its statement and counterexample still show.
      passSection.hidden = true;
      for (const one of [numpyPasses, temporaries, layerPasses]) one.set("–");
    }
    calcTitle.textContent = "The equation it must not apply";
    calc.replaceChildren(
      h("div", { class: "fl-form" }, h("small", {}, "the program writes"), left),
      lawRow(name, true),
      h("div", { class: "fl-form refused" }, h("small", {}, "never computed as"), h("span", {}, right || law.statement)));
    counterTitle.hidden = false;
    counter.replaceChildren(
      h("div", { class: "fl-operands" }, ...example.operands.map((o) => h("span", { class: "fl-operand" }, `${o.name} = ${o.value.text}`))),
      h("div", { class: "fl-sides" },
        h("div", { class: "fl-side np" }, h("b", {}, "As the program wrote it"), h("span", { class: "m" }, left),
          h("div", { class: "fl-val" }, example.written.text), bitsView(example.written.bits, example.computed.bits)),
        h("div", { class: "fl-side bad" }, h("b", {}, "As the equation would have it"), h("span", { class: "m" }, right || law.statement),
          h("div", { class: "fl-val" }, example.computed.text), bitsView(example.computed.bits, example.written.bits))),
      h("p", { class: "w-note" }, `Both sides were computed when this page was built, by NumPy ${data.numpy} on ${here}, on the operands the registry records for this equation.${name === "contract" ? " The multiply-add is made in exact arithmetic and rounded once, which is what the instruction does." : ""}${/nan/.test(example.written.text + example.computed.text) ? " A NaN is written -nan where its sign bit is set." : ""}`));
    verdict.className = "w-verdict bad";
    verdict.replaceChildren("Not applied: ", h("code", {}, law.statement), ". ", sentence(law.condition));
    last.className = "w-stat bad";
    last.set(String(bitsApart(example.written.bits, example.computed.bits)));
    lastLabel.textContent = "of 64 bits differ on these operands";
  }

  function render() {
    const options = group === GROUP_APPLIED
      ? Object.entries(APPLIED).map(([key, example]) => [key, example.code])
      : rejected.map((law) => [law.name, sidesOf(law)[0]]);
    picks.replaceChildren(...options.map(([key, label]) => h("button", {
      type: "button", class: `fl-pick${key === chosen[group] ? " on" : ""}`, "aria-pressed": String(key === chosen[group]),
      onclick: () => { chosen[group] = key; render(); },
    }, label)));
    passSection.hidden = false;
    if (group === GROUP_APPLIED) renderApplied(chosen[group]);
    else renderRejected(chosen[group]);
  }

  passSection.append(
    h("p", { class: "fl-title first" }, "Passes over memory"),
    passes,
    h("div", { class: "w-legend" },
      h("span", {}, strip("a"), " an array in memory"),
      h("span", {}, strip("t1"), " written, read once, thrown away"),
      h("span", {}, strip("buffer"), " one block, in the cache"),
      h("span", {}, strip("result", true), " what the program asked for")));
  el.append(
    h("div", { class: "w-controls" }, h("span", { class: "w-label" }, "Show"),
      seg([{ value: GROUP_APPLIED, label: "Laws the layer applies" }, { value: GROUP_REJECTED, label: "Equations it must not" }], group,
        (value) => { group = value; render(); })),
    picks,
    passSection,
    calcTitle, calc,
    counterTitle, counter,
    verdict,
    h("div", { class: "w-readout" }, numpyPasses, temporaries, layerPasses, last),
  );
  render();
}
