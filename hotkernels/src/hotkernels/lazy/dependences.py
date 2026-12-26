"""Conservative affine dependence classification for loop-aware replay tapes.

The classifier reads the finalized tape ops and buffer metadata of each counted
loop node.  For every buffer operation in the loop body it builds a symbolic
access summary relative to the root buffer:

    byte_offset = const + sum(coeff[k] * induction_value[k])

Views fold their constant offset and dynamic byte-offset terms into that form,
strided range reads/writes become conservative byte intervals, and any
non-affine or indirect index marks the loop ``unknown``.

Dependence tests compare each write against later reads and writes on the same
root.  When both accesses have the same affine slope for every induction slot
the comparison reduces to one bounded integer linear equation (or inequality
for byte intervals), solved exactly within the iteration bounds.  A bounded
budget guards the solver; exhausting it also yields ``unknown``.  Nothing the
analysis cannot prove is ever promoted to a weaker class, so there are no
false-independent classifications.

Five classes form the lattice, from most to least optimisable:

* ``independent``: no cross-iteration buffer or scalar-state dependence and no
  affine neighbour access pattern.
* ``reduction``: only loop-carried scalar reductions (one fixed-order combine
  per carried slot) and no buffer dependence.
* ``recurrence``: a non-stencil buffer or scalar dependence (for example an
  array scan at distance 1).
* ``stencil``: an affine neighbour access pattern, either with a multi-axis or
  multi-sided dependence distance or an out-of-place neighbour read.
* ``unknown``: an indirect, non-affine, unsupported or unproven access.

Loop-local scratch buffers are buffers of kind ``BUF_SCRATCH`` whose first
access in the body is a write covering the whole root buffer.  Their contents
cannot flow between iterations; they are reported separately in
``LoopClassification.private_buffers`` so a transform that parallelises
iterations can privatise them.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Iterator

from .replay_surroundings import pass_on_foreign

log = logging.getLogger(__name__)

# Dependence classes, matching prototypes/lazy/programs/loop_bench.py.
INDEPENDENT = "independent"
REDUCTION = "reduction"
RECURRENCE = "recurrence"
STENCIL = "stencil"
UNKNOWN = "unknown"
CLASSES = (INDEPENDENT, REDUCTION, RECURRENCE, STENCIL, UNKNOWN)

# Largest constant neighbour offset (in induction steps) still called a stencil offset.
MAX_NEIGHBOR_OFFSET = 8
# Upper bound on solver branch steps before giving up conservatively as unknown.
MAX_SOLVER_STEPS = 200_000
# Reduction combine ufuncs recognised for a loop-carried scalar reduction.
REDUCTION_UFUNCS = frozenset(("add", "multiply", "maximum", "minimum"))

_OPCODE_CACHE: dict[str, int] | None = None


@dataclass
class Access:
    """One symbolic buffer access within a loop body, relative to its root buffer."""

    # Root buffer id (the input/output/scratch buffer owning the storage).
    root: int
    # Accessed buffer slot id (the root itself or a view nested inside it).
    source: int
    # "read" or "write".
    mode: str
    # Constant byte offset from the root buffer's first element.
    const: int
    # Byte-offset coefficients by induction/dynamic slot id.
    terms: dict[int, int] = field(default_factory=dict)
    # Width in bytes of the accessed span (itemsize for an exact element).
    width: int = 8
    # True for an exact affine element access rather than a whole-view/range access.
    exact: bool = True
    # Neighbour offsets detected per induction slot in iteration units.
    neighbors: dict[int, set[int]] = field(default_factory=dict)
    # True when the index expression is non-affine, indirect or uses a non-loop slot.
    unknown: bool = False
    # Order of the access in the loop body (for loop-local scratch analysis).
    op_index: int = -1


@dataclass(frozen=True)
class Dependence:
    """A conservative cross-iteration dependence between two buffer accesses."""

    # Root buffer whose iterations conflict.
    root: int
    # Source access mode ("write") and sink access mode ("read" or "write").
    source: str
    sink: str
    # Witness distance vector mapping induction slot to sink_iteration - source_iteration.
    # None means the accesses have different affine slopes and a dependence is conservatively assumed.
    distance: tuple[tuple[int, int], ...] | None = None


@dataclass
class LoopClassification:
    """Classification result and access summary for one loop node in a tape."""

    # Dynamic slot id of the loop induction variable.
    dyn_idx: int
    # Starting value and trip count from the loop marker.
    start: int
    count: int
    # BEGIN/END op indices in the tape ops list.
    begin: int
    end: int
    # One of the CLASSES constants.
    kind: str
    # Human-readable, deduplicated reasons that contributed to the class.
    reasons: tuple[str, ...] = ()
    # Symbolic accesses summarized from the body (including private scratch).
    accesses: tuple[Access, ...] = ()
    # Carried scalar slots detected by read-before-write analysis.
    carried_scalars: tuple[int, ...] = ()
    # Whether a cross-iteration buffer dependence was proven or conservatively assumed.
    dependence: bool = False
    # Witness dependences found on non-private roots.
    dependences: tuple[Dependence, ...] = ()
    # Induction slots in scope for this loop (the loop and its nested loops).
    scope_slots: tuple[int, ...] = ()
    # Neighbour offsets per induction slot observed on non-private accesses.
    neighbor_offsets: dict[int, tuple[int, ...]] = field(default_factory=dict)
    # Loop-local scratch root buffers whose values never cross iterations.
    private_buffers: tuple[int, ...] = ()


def _replay():
    """Import the replay module lazily to avoid a circular module import."""
    from .. import replay
    return replay


def _opcodes() -> dict[str, int]:
    """Return the integer tape opcode constants from the replay extension."""
    global _OPCODE_CACHE
    if _OPCODE_CACHE is None:
        from . import replay_ir

        replay = _replay()
        names = replay_ir.KNOWN_OP_NAMES + ("BUF_SCRATCH", "SET_ADD")
        _OPCODE_CACHE = {name: int(getattr(replay._replay, name)) for name in names}
    return _OPCODE_CACHE


def _itemsize(buf: Any) -> int:
    """Return the byte size of one element of a buffer metadata record.

    Args:
        buf: `_BufInfo` record.

    Returns:
        Item size in bytes.
    """
    replay = _replay()
    return int(replay._typenum_to_dtype(buf.typenum).itemsize)


def _buf_span(buf: Any) -> tuple[int, int]:
    """Return the (minimum, maximum) byte offsets spanned by a buffer's shape/strides.

    Args:
        buf: `_BufInfo` record.

    Returns:
        `(min_offset, max_offset)` in bytes relative to the buffer's first element.
    """
    es = _itemsize(buf)
    min_off = 0
    max_off = 0
    for dim, stride in zip(buf.shape, buf.strides):
        if int(dim) <= 1:
            continue
        extent = (int(dim) - 1) * int(stride)
        if extent < 0:
            min_off += extent
        else:
            max_off += extent
    return min_off, max_off + es


def _root_offset(bufs: list[Any], bid: int) -> tuple[int, int, dict[int, int]]:
    """Resolve a buffer to its root id and affine byte offset relative to the root base.

    Args:
        bufs: Buffer metadata list from the tracer.
        bid: Buffer slot id.

    Returns:
        `(root_id, const_offset, terms)` where `terms` maps dyn slot -> byte coefficient.
    """
    const = 0
    terms: dict[int, int] = {}
    seen: set[int] = set()
    cur = int(bid)
    while 0 <= cur < len(bufs) and cur not in seen:
        seen.add(cur)
        info = bufs[cur]
        if int(info.parent) < 0:
            return cur, const, terms
        const += int(info.offset)
        for slot, coeff in info.dyn_terms:
            if coeff:
                terms[int(slot)] = terms.get(int(slot), 0) + int(coeff)
        cur = int(info.parent)
    return int(bid), const, terms


def _add_terms(dst: dict[int, int], src: dict[int, int], scale: int = 1) -> None:
    """Accumulate `scale * src` into `dst`, dropping zero coefficients.

    Args:
        dst: Destination coefficient map, modified in place.
        src: Source coefficient map.
        scale: Multiplier applied to every source coefficient.
    """
    for slot, coeff in src.items():
        value = dst.get(slot, 0) + scale * coeff
        if value:
            dst[slot] = value
        elif slot in dst:
            del dst[slot]


def _terms_unknown(terms: dict[int, int], loop_slots: set[int]) -> bool:
    """Say whether an access summary uses a dynamic slot that is not a loop induction variable.

    Args:
        terms: Coefficient map by dynamic slot.
        loop_slots: All loop induction dynamic slots in the tape.

    Returns:
        True when any nonzero term refers to a non-loop (indirect/computed) slot.
    """
    return any(int(slot) not in loop_slots for slot, coeff in terms.items() if coeff)


def _index_expr_terms(exprs: Any, info: Any) -> tuple[int, dict[int, int], bool]:
    """Convert per-axis `(const, terms)` index expressions to byte offsets in the buffer.

    Args:
        exprs: Sequence of `(axis_const, axis_terms)` pairs from a dynamic element op.
        info: `_BufInfo` of the buffer being indexed.

    Returns:
        `(const_bytes, terms_bytes, ok)` where `ok` is False for malformed expressions.
    """
    const_bytes = 0
    terms: dict[int, int] = {}
    if not isinstance(exprs, (tuple, list)) or len(exprs) != len(info.shape):
        return 0, {}, False
    for axis, item in enumerate(exprs):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return 0, {}, False
        axis_const, axis_terms = item
        stride = int(info.strides[axis])
        const_bytes += int(axis_const) * stride
        for slot, coeff in axis_terms:
            value = terms.get(int(slot), 0) + int(coeff) * stride
            if value:
                terms[int(slot)] = value
            elif int(slot) in terms:
                del terms[int(slot)]
    return const_bytes, terms, True


def _neighbors_from_exprs(exprs: Any, scope_slots: set[int]) -> dict[int, set[int]]:
    """Extract constant unit-step neighbour offsets per induction slot from index expressions.

    Args:
        exprs: Per-axis `(const, terms)` expressions.
        scope_slots: Induction slots that belong to the loop being classified.

    Returns:
        Mapping slot -> set of nonzero integer iteration offsets.
    """
    result: dict[int, set[int]] = {}
    if not isinstance(exprs, (tuple, list)):
        return result
    for item in exprs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        const, terms = item
        pairs = [(int(slot), int(coeff)) for slot, coeff in terms if int(coeff) != 0]
        if len(pairs) != 1:
            continue
        slot, coeff = pairs[0]
        if slot not in scope_slots or abs(coeff) != 1:
            continue
        c = int(const)
        if c != 0 and c % coeff == 0:
            off = c // coeff
            if 0 < abs(off) <= MAX_NEIGHBOR_OFFSET:
                result.setdefault(slot, set()).add(off)
    return result


def _make_range_access(
    bufs: list[Any],
    bid: int,
    mode: str,
    loop_slots: set[int],
    op_index: int,
) -> Access:
    """Summarize a whole-buffer/view access as a conservative byte interval relative to its root.

    Args:
        bufs: Buffer metadata list.
        bid: Accessed buffer id.
        mode: "read" or "write".
        loop_slots: All loop induction slots in the tape.
        op_index: Body position of the operation.

    Returns:
        The summarized `Access`.
    """
    root, base_const, base_terms = _root_offset(bufs, bid)
    info = bufs[bid]
    min_off, max_off = _buf_span(info)
    es = _itemsize(info)
    width = max(es, max_off - min_off)
    return Access(
        root=root,
        source=int(bid),
        mode=mode,
        const=base_const + min_off,
        terms=dict(base_terms),
        width=int(width),
        exact=False,
        unknown=_terms_unknown(base_terms, loop_slots),
        op_index=op_index,
    )


def _make_exact_access(
    bufs: list[Any],
    bid: int,
    mode: str,
    const_extra: int,
    terms_extra: dict[int, int],
    neighbors: dict[int, set[int]],
    loop_slots: set[int],
    op_index: int,
    unknown: bool = False,
) -> Access:
    """Summarize one exact affine element access relative to its root buffer.

    Args:
        bufs: Buffer metadata list.
        bid: Accessed buffer id.
        mode: "read" or "write".
        const_extra: Extra byte offset inside the buffer.
        terms_extra: Extra affine byte-offset terms inside the buffer.
        neighbors: Neighbour offsets detected from index expressions.
        loop_slots: All loop induction slots in the tape.
        op_index: Body position of the operation.
        unknown: True when the opcode or index is already unanalysable.

    Returns:
        The summarized `Access`.
    """
    root, base_const, base_terms = _root_offset(bufs, bid)
    info = bufs[bid]
    terms = dict(base_terms)
    if terms_extra:
        _add_terms(terms, terms_extra)
    return Access(
        root=root,
        source=int(bid),
        mode=mode,
        const=base_const + int(const_extra),
        terms=terms,
        width=_itemsize(info),
        exact=True,
        neighbors={slot: set(offs) for slot, offs in neighbors.items()},
        unknown=bool(unknown) or _terms_unknown(terms, loop_slots),
        op_index=op_index,
    )


def _scalar_reads_writes(op: dict[str, Any]) -> tuple[list[int], int | None]:
    """Return scalar slots read and the scalar slot written by one tape op.

    Args:
        op: Tape op dict.

    Returns:
        `(read_slots, written_slot_or_None)`.
    """
    from . import replay_ir

    reads: list[int] = []
    for key in ("in_scalar0", "in_scalar1", "in_scalar2"):
        val = op.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            reads.append(int(val))
    written: int | None = None
    if replay_ir._op_writes_scalar(op):
        out = op.get("out")
        if isinstance(out, int) and not isinstance(out, bool) and out >= 0:
            written = int(out)
    return reads, written


def _collect_accesses(
    body_ops: list[dict[str, Any]],
    bufs: list[Any],
    scope_slots: set[int],
    all_loop_slots: set[int],
) -> tuple[list[Access], list[tuple[int, tuple[int, ...], int | None, dict[str, Any]]], bool]:
    """Summarize buffer accesses, scalar ops and the unknown-op flag for one loop body.

    Args:
        body_ops: Ops between this loop's BEGIN and END markers.
        bufs: Buffer metadata list.
        scope_slots: Induction slots of this loop and nested loops in its body.
        all_loop_slots: Every loop induction slot in the tape (ancestors included).

    Returns:
        `(accesses, scalar_ops, unknown)` where `scalar_ops` entries are
        `(op_index, read_slots, written_slot_or_None, op)` in body order.
    """
    from . import replay_ir

    replay = _replay()
    codes = _opcodes()
    known_codes = {codes[name] for name in replay_ir.KNOWN_OP_NAMES}
    accesses: list[Access] = []
    scalar_ops: list[tuple[int, tuple[int, ...], int | None, dict[str, Any]]] = []
    unknown = False
    non_affine_dyn: set[int] = set()
    loop_begin = codes["OP_LOOP_BEGIN"]
    loop_end = codes["OP_LOOP_END"]
    rotate_op = codes.get("OP_ROTATE", -1)
    set_dyn_const = codes["OP_SET_DYN_CONST"]
    get_elem = codes["OP_GET_ELEM"]
    set_elem = codes["OP_SET_ELEM"]
    set_add_subop = codes["SET_ADD"]
    argmin = codes["OP_ARGMIN"]
    indirect_ops = (codes["OP_TAKE_AXIS"], codes["OP_GATHER_2D"], codes["OP_SCATTER"])
    buf_to_scalar = codes["OP_BUF_TO_SCALAR"]

    for op_index, op in enumerate(body_ops):
        if not isinstance(op, dict):
            unknown = True
            continue
        oc = int(op.get("opcode", -1))
        if oc in (loop_begin, loop_end, rotate_op):
            continue
        if oc == set_dyn_const:
            slot = op.get("dyn_idx")
            if not isinstance(slot, int) or int(slot) not in all_loop_slots:
                unknown = True
            continue
        if oc not in known_codes:
            unknown = True
            continue
        reads_s, written_s = _scalar_reads_writes(op)
        if reads_s or written_s is not None:
            scalar_ops.append((op_index, tuple(reads_s), written_s, op))

        if oc == get_elem:
            bids = op.get("in_bufs", ())
            if not bids or int(bids[0]) >= len(bufs):
                unknown = True
                continue
            bid = int(bids[0])
            info = bufs[bid]
            if op.get("idx_exprs") is not None:
                const, terms, ok = _index_expr_terms(op.get("idx_exprs"), info)
                nbrs = _neighbors_from_exprs(op.get("idx_exprs"), scope_slots)
                accesses.append(_make_exact_access(
                    bufs, bid, "read", const, terms, nbrs, all_loop_slots, op_index,
                    unknown=not ok,
                ))
                if not ok:
                    unknown = True
                continue
            slot = op.get("dyn_idx")
            if not isinstance(slot, int) or slot < 0:
                unknown = True
                continue
            slot = int(slot)
            es = _itemsize(info)
            k = int(op.get("k", 1))
            m = int(op.get("m", 0))
            slot_unknown = slot not in all_loop_slots or slot in non_affine_dyn
            accesses.append(_make_exact_access(
                bufs, bid, "read", m * es, {slot: k * es}, {},
                all_loop_slots, op_index, unknown=slot_unknown,
            ))
            if slot_unknown:
                unknown = True
            continue

        if oc == set_elem:
            out = op.get("out")
            if not isinstance(out, int) or out < 0 or out >= len(bufs):
                unknown = True
                continue
            bid = int(out)
            info = bufs[bid]
            if op.get("idx_exprs") is not None:
                const, terms, ok = _index_expr_terms(op.get("idx_exprs"), info)
                nbrs = _neighbors_from_exprs(op.get("idx_exprs"), scope_slots)
                accesses.append(_make_exact_access(
                    bufs, bid, "write", const, terms, nbrs, all_loop_slots, op_index,
                    unknown=not ok,
                ))
                if not ok:
                    unknown = True
                continue
            slot = op.get("dyn_idx")
            if slot is None or (isinstance(slot, int) and slot < 0):
                # Static scalar store at constant offset `m` elements.
                es = _itemsize(info)
                m = int(op.get("m", 0))
                accesses.append(_make_exact_access(
                    bufs, bid, "write", m * es, {}, {}, all_loop_slots, op_index,
                ))
                continue
            if not isinstance(slot, int):
                unknown = True
                continue
            slot = int(slot)
            es = _itemsize(info)
            k = int(op.get("k", 1))
            m = int(op.get("m", 0))
            modes = ("read", "write") if int(op.get("subop", 0)) == set_add_subop else ("write",)
            slot_unknown = slot not in all_loop_slots or slot in non_affine_dyn
            for mode in modes:
                accesses.append(_make_exact_access(
                    bufs, bid, mode, m * es, {slot: k * es}, {},
                    all_loop_slots, op_index, unknown=slot_unknown,
                ))
            if slot_unknown:
                unknown = True
            continue

        if oc == argmin:
            slot = op.get("dyn_idx")
            if isinstance(slot, int) and slot >= 0:
                non_affine_dyn.add(int(slot))
            unknown = True
            bids = op.get("in_bufs", ())
            if bids and 0 <= int(bids[0]) < len(bufs):
                accesses.append(_make_range_access(bufs, int(bids[0]), "read", all_loop_slots, op_index))
            continue

        if oc in indirect_ops:
            unknown = True

        if oc == buf_to_scalar:
            bids = op.get("in_bufs", ())
            if bids and 0 <= int(bids[0]) < len(bufs):
                bid = int(bids[0])
                accesses.append(_make_exact_access(
                    bufs, bid, "read", 0, {}, {}, all_loop_slots, op_index,
                ))
            else:
                unknown = True
            continue

        try:
            read_bids, written = replay._op_reads_writes(op)
        except Exception as error:  # noqa: BLE001 - unknown opcode shape is conservative
            pass_on_foreign(error)
            unknown = True
            continue
        for bid in read_bids:
            if isinstance(bid, int) and 0 <= bid < len(bufs):
                accesses.append(_make_range_access(bufs, bid, "read", all_loop_slots, op_index))
            else:
                unknown = True
        if written is not None:
            if isinstance(written, int) and 0 <= written < len(bufs):
                accesses.append(_make_range_access(bufs, written, "write", all_loop_slots, op_index))
            else:
                unknown = True
    return accesses, scalar_ops, unknown


def _private_scratch_roots(
    accesses: list[Access],
    bufs: list[Any],
    live_out_roots: set[int] | None = None,
) -> tuple[int, ...]:
    """Find scratch roots whose every iteration fully overwrites them before any read.

    Args:
        accesses: Accesses in body execution order.
        bufs: Buffer metadata list.
        live_out_roots: Optional set of root buffer ids read after the loop ends.

    Returns:
        Sorted tuple of loop-local scratch root buffer ids.
    """
    scratch_kind = _opcodes()["BUF_SCRATCH"]
    by_root: dict[int, list[Access]] = {}
    for access in accesses:
        by_root.setdefault(access.root, []).append(access)
    private: list[int] = []
    for root, items in by_root.items():
        if live_out_roots and root in live_out_roots:
            continue
        if not (0 <= root < len(bufs)) or int(bufs[root].kind) != scratch_kind:
            continue
        first = items[0]
        if first.mode != "write" or first.unknown or first.terms:
            continue
        if first.source != root:
            continue
        min_off, max_off = _buf_span(bufs[root])
        if first.const > min_off or first.const + first.width < max_off:
            continue
        private.append(root)
    return tuple(sorted(private))


def _derive_range_neighbors(
    accesses: list[Access],
    scope_slots: set[int],
    private_roots: set[int],
) -> None:
    """Add neighbour offsets derived from view/range access offsets to `Access.neighbors`.

    Args:
        accesses: Access summaries, modified in place.
        scope_slots: Induction slots of the loop being classified.
        private_roots: Loop-local scratch roots excluded from dependence analysis.
    """
    groups: dict[tuple[int, int, int], list[Access]] = {}
    for access in accesses:
        if access.exact or access.root in private_roots:
            continue
        if len(access.terms) != 1:
            continue
        slot, coeff = next(iter(access.terms.items()))
        if slot not in scope_slots or coeff == 0:
            continue
        if access.const % coeff == 0:
            off = access.const // coeff
            if 0 < abs(off) <= MAX_NEIGHBOR_OFFSET:
                access.neighbors.setdefault(slot, set()).add(off)
        groups.setdefault((access.root, slot, coeff), []).append(access)
    for (root, slot, coeff), items in groups.items():
        del root
        base = min(item.const for item in items)
        for item in items:
            diff = item.const - base
            if diff % coeff != 0:
                continue
            off = diff // coeff
            if 0 < abs(off) <= MAX_NEIGHBOR_OFFSET:
                item.neighbors.setdefault(slot, set()).add(off)


def _scalar_state(
    scalar_ops: list[tuple[int, tuple[int, ...], int | None, dict[str, Any]]],
) -> tuple[tuple[int, ...], bool]:
    """Find carried scalar slots and whether all of them are simple reductions.

    Args:
        scalar_ops: Scalar ops in body order.

    Returns:
        `(carried_slots, all_reductions)` where `all_reductions` is True when
        every carried slot is updated by one fixed-order reduction combine.
    """
    written_seen: set[int] = set()
    read_before_write: set[int] = set()
    first_write: dict[int, int] = {}
    writes: dict[int, list[int]] = {}
    reads: dict[int, list[int]] = {}
    for index, (op_index, read_slots, written_slot, op) in enumerate(scalar_ops):
        del op
        for slot in read_slots:
            reads.setdefault(slot, []).append(index)
            if slot not in written_seen:
                read_before_write.add(slot)
        if written_slot is not None:
            written_seen.add(written_slot)
            writes.setdefault(written_slot, []).append(index)
            first_write.setdefault(written_slot, index)
    carried = tuple(sorted(slot for slot in read_before_write if slot in first_write))
    if not carried:
        return (), True
    codes = _opcodes()
    scalar_ufunc = codes["OP_UFUNC_SCALAR"]
    all_reductions = True
    for slot in carried:
        slot_writes = writes.get(slot, [])
        slot_reads = reads.get(slot, [])
        if len(slot_writes) != 1 or [slot_writes[0]] != slot_reads:
            all_reductions = False
            break
        op = scalar_ops[slot_writes[0]][3]
        oc = int(op.get("opcode", -1))
        if oc != scalar_ufunc:
            all_reductions = False
            break
        ufunc = op.get("ufunc")
        name = getattr(ufunc, "__name__", "")
        if name not in REDUCTION_UFUNCS:
            all_reductions = False
            break
        inputs = {op.get("in_scalar0"), op.get("in_scalar1")}
        if slot not in inputs or int(op.get("out", -1)) != slot:
            all_reductions = False
            break
    return carried, all_reductions


def _floor_div(a: int, b: int) -> int:
    """Return `floor(a / b)` for integers with `b != 0`."""
    return a // b


def _ceil_div(a: int, b: int) -> int:
    """Return `ceil(a / b)` for integers with `b != 0`."""
    return -((-a) // b)


def _ordered_candidates(lo: int, hi: int) -> Iterator[int]:
    """Yield integers in `[lo, hi]` starting near zero: 0, 1, -1, 2, -2, ...

    Args:
        lo: Inclusive lower bound.
        hi: Inclusive upper bound.

    Yields:
        Every integer in the interval once.
    """
    if lo > hi:
        return
    if lo > 0:
        yield from range(lo, hi + 1)
        return
    if hi < 0:
        yield from range(hi, lo - 1, -1)
        return
    yield 0
    for step in range(1, max(hi, -lo) + 1):
        if step <= hi:
            yield step
        if -step >= lo:
            yield -step


def _solve_interval(
    const: int,
    terms: dict[int, int],
    bounds: dict[int, tuple[int, int]],
    target_slot: int,
    low: int,
    high: int,
) -> tuple[bool | None, dict[int, int] | None]:
    """Solve `low <= const + sum coeff_k * d_k <= high` over bounded integer deltas.

    The target slot delta must be nonzero so the solution witnesses a
    cross-iteration dependence.  Iteration bounds are symmetric `(-r, r)`.

    Args:
        const: Constant term.
        terms: Coefficient by delta slot.
        bounds: Allowed delta range per slot: `(min, max)` with symmetric magnitude.
        target_slot: Slot whose delta must be nonzero.
        low: Inclusive minimum of the allowed expression value.
        high: Inclusive maximum of the allowed expression value.

    Returns:
        `(True, witness)` when a bounded integer solution exists, `(False, None)`
        when none exists within the bounds, and `(None, None)` when the solver
        step budget is exhausted.  The witness maps each assigned nonzero delta
        slot (including `target_slot`) to its integer delta.
    """
    if target_slot not in bounds or bounds[target_slot][1] < 1:
        return False, None
    nonzero = {int(slot): int(coeff) for slot, coeff in terms.items() if int(coeff) != 0}
    if not nonzero:
        if low <= const <= high:
            return True, {int(target_slot): 1}
        return False, None
    for slot in nonzero:
        if slot not in bounds:
            return None, None
    target_coeff = nonzero.get(int(target_slot))
    others = {slot: coeff for slot, coeff in nonzero.items() if slot != int(target_slot)}
    if target_coeff is None:
        if low <= const <= high:
            return True, {int(target_slot): 1}
    if low == high:
        g = 0
        for coeff in nonzero.values():
            g = math.gcd(g, abs(coeff))
        if g and (low - const) % g != 0:
            return False, None
    target_bound = int(bounds[int(target_slot)][1])
    target_cap = abs(target_coeff) * target_bound if target_coeff is not None else 0
    items = sorted(others.items(), key=lambda kv: int(bounds[kv[0]][1]))
    suffix: list[int] = [0] * (len(items) + 1)
    for pos in range(len(items) - 1, -1, -1):
        slot, coeff = items[pos]
        suffix[pos] = suffix[pos + 1] + abs(coeff) * int(bounds[slot][1])
    def solve(pos: int, value: int, assign: dict[int, int],
              steps: int) -> tuple[bool | None, dict[int, int] | None, int]:
        """Recursively choose a bounded delta for `items[pos]` and finally the target."""
        if pos >= len(items):
            if target_coeff is None:
                if low <= value <= high:
                    out = dict(assign)
                    out[int(target_slot)] = 1
                    return True, out, steps
                return False, None, steps
            a = low - value
            b = high - value
            if target_coeff > 0:
                d_lo = _ceil_div(a, target_coeff)
                d_hi = _floor_div(b, target_coeff)
            else:
                d_lo = _ceil_div(b, target_coeff)
                d_hi = _floor_div(a, target_coeff)
            d_lo = max(d_lo, -target_bound)
            d_hi = min(d_hi, target_bound)
            if d_lo > d_hi:
                return False, None, steps
            if d_lo == 0 and d_hi == 0:
                return False, None, steps
            d = 1 if d_lo <= 1 <= d_hi else (-1 if d_lo <= -1 <= d_hi else (d_lo if d_lo > 0 else d_hi))
            out = dict(assign)
            out[int(target_slot)] = d
            return True, out, steps
        slot, coeff = items[pos]
        bound = int(bounds[slot][1])
        remaining_max = suffix[pos + 1] + target_cap
        need_lo = low - remaining_max
        need_hi = high + remaining_max
        if coeff > 0:
            d_lo = _ceil_div(need_lo - value, coeff)
            d_hi = _floor_div(need_hi - value, coeff)
        else:
            d_lo = _ceil_div(need_hi - value, coeff)
            d_hi = _floor_div(need_lo - value, coeff)
        d_lo = max(d_lo, -bound)
        d_hi = min(d_hi, bound)
        if d_lo > d_hi:
            return False, None, steps
        for d in _ordered_candidates(d_lo, d_hi):
            steps += 1
            if steps > MAX_SOLVER_STEPS:
                return None, None, steps
            next_assign = assign if d == 0 else {**assign, slot: d}
            status, witness, steps = solve(pos + 1, value + coeff * d, next_assign, steps)
            if status is not False:
                return status, witness, steps
        return False, None, steps

    status, witness, _steps = solve(0, const, {}, 0)
    if witness is not None:
        witness = {slot: value for slot, value in witness.items() if value != 0}
    return status, witness


def _access_dependence(
    w: Access,
    r: Access,
    target_slot: int,
    slot_bounds: dict[int, tuple[int, int]],
) -> tuple[bool | None, dict[int, int] | None]:
    """Test whether write access `w` and access `r` conflict across target iterations.

    The distance convention is `sink_iteration - source_iteration`; `w` is the
    source iteration and `r` the sink iteration.  A dependence exists when the
    written bytes of iteration source overlap bytes read/written by iteration sink
    with at least one differing iteration of `target_slot`.

    Args:
        w: Write access (source iteration).
        r: Read or write access (sink iteration).
        target_slot: Induction slot of the loop being classified.
        slot_bounds: `(start, count)` bounds of induction slots in scope.

    Returns:
        `(status, witness)` where status is True/False/None (None means
        conservative unknown) and witness is the sink-minus-source distance map
        when a bounded integer solution was found.
    """
    if int(w.root) != int(r.root):
        return False, None
    if w.unknown or r.unknown:
        return None, None
    all_slots = set(w.terms) | set(r.terms)
    equal_terms: dict[int, int] = {}
    for slot in all_slots:
        cw = int(w.terms.get(slot, 0))
        cr = int(r.terms.get(slot, 0))
        if cw != cr:
            return True, None
        if cw and slot in slot_bounds:
            equal_terms[slot] = cw
        elif cw and slot not in slot_bounds:
            # Equal coefficients on a loop-invariant ancestor slot cancel exactly.
            # A non-loop slot would already have marked the access unknown.
            continue
    if target_slot not in slot_bounds:
        return None, None
    bounds: dict[int, tuple[int, int]] = {}
    for slot, (_start, count) in slot_bounds.items():
        bound = max(0, int(count) - 1)
        bounds[slot] = (-bound, bound)
    if w.exact and r.exact:
        if int(w.width) != int(r.width):
            return None, None
        low = high = 0
    else:
        low = -(int(r.width) - 1)
        high = int(w.width) - 1
    # D = offset_w - offset_r = (w.const - r.const) - sum(c * (r_iter - w_iter)).
    const = int(w.const) - int(r.const)
    terms = {slot: -coeff for slot, coeff in equal_terms.items()}
    return _solve_interval(const, terms, bounds, int(target_slot), low, high)


def _live_out_roots(post_ops: list[dict[str, Any]], bufs: list[Any]) -> set[int]:
    """Return root buffer ids read by any instruction after a loop ends.

    Args:
        post_ops: Tape ops after the loop's END marker.
        bufs: Buffer metadata list.

    Returns:
        Set of root buffer ids referenced as reads after the loop.
    """
    replay = _replay()
    roots: set[int] = set()
    for op in post_ops:
        if not isinstance(op, dict):
            continue
        try:
            read_bids, _written = replay._op_reads_writes(op)
        except Exception as error:  # noqa: BLE001
            pass_on_foreign(error)
            continue
        for bid in read_bids:
            if isinstance(bid, int) and 0 <= bid < len(bufs):
                roots.add(_root_offset(bufs, bid)[0])
    return roots


def _classify_one(
    body_ops: list[dict[str, Any]],
    bufs: list[Any],
    target_slot: int,
    bop: dict[str, Any],
    slot_bounds: dict[int, tuple[int, int]],
    all_loop_slots: set[int],
    live_out_roots: set[int] | None = None,
) -> LoopClassification:
    """Classify one loop body marker and build its access summary.

    Args:
        body_ops: Ops inside the loop marker.
        bufs: Buffer metadata list.
        target_slot: Induction slot of the loop being classified.
        bop: The OP_LOOP_BEGIN op dict.
        slot_bounds: `(start, count)` for the target and nested induction slots.
        all_loop_slots: Every loop induction slot in the tape.
        live_out_roots: Optional root buffer ids read after this loop ends.

    Returns:
        The classification result (with begin/end filled by the caller).
    """
    start = int(bop.get("m", 0))
    count = int(bop.get("n", 0))
    scope_slots = set(slot_bounds)
    accesses, scalar_ops, unknown = _collect_accesses(body_ops, bufs, scope_slots, all_loop_slots)
    rotated_roots: set[int] = set()
    rot_code = _opcodes().get("OP_ROTATE", -1)
    for op in body_ops:
        if isinstance(op, dict) and int(op.get("opcode", -1)) == rot_code:
            for key in ("from_bufs", "to_bufs"):
                for bid in op.get(key, ()):
                    if isinstance(bid, int) and 0 <= bid < len(bufs):
                        rotated_roots.add(_root_offset(bufs, bid)[0])
    private_roots = tuple(
        r for r in _private_scratch_roots(accesses, bufs, live_out_roots)
        if r not in rotated_roots
    )
    private_set = set(private_roots)
    _derive_range_neighbors(accesses, scope_slots, private_set)
    carried, all_reductions = _scalar_state(scalar_ops)
    reasons: list[str] = []

    def add_reason(text: str) -> None:
        """Append `text` to the reason list if not already present."""
        if text not in reasons:
            reasons.append(text)

    if unknown:
        add_reason("non-affine or indirect access")
    for access in accesses:
        if access.unknown:
            unknown = True
            add_reason("non-affine or indirect access")
            break

    public_accesses = [a for a in accesses if a.root not in private_set]
    dependence = False
    dependences: list[Dependence] = []
    seen_dep: set[tuple[Any, ...]] = set()
    by_root: dict[int, list[Access]] = {}
    for access in public_accesses:
        by_root.setdefault(access.root, []).append(access)
    for root, items in by_root.items():
        writes = [a for a in items if a.mode == "write"]
        reads = [a for a in items if a.mode == "read"]
        if not writes:
            continue
        for w in writes:
            for r in reads + writes:
                status, witness = _access_dependence(w, r, target_slot, slot_bounds)
                if status is True:
                    dependence = True
                    distance = None if witness is None else tuple(sorted(witness.items()))
                    key = (root, w.mode, r.mode, distance)
                    if key not in seen_dep:
                        seen_dep.add(key)
                        dependences.append(Dependence(
                            root=root, source=w.mode, sink=r.mode, distance=distance,
                        ))
                    add_reason(f"buffer dependence on root {root}")
                elif status is None:
                    unknown = True
                    add_reason(f"unproven buffer dependence on root {root}")

    neighbor_offsets: dict[int, set[int]] = {}
    for access in public_accesses:
        for slot, offs in access.neighbors.items():
            if slot in scope_slots:
                neighbor_offsets.setdefault(slot, set()).update(offs)
    has_neighbor = any(neighbor_offsets.values())
    multi_side = any(len(offs) > 1 for offs in neighbor_offsets.values())
    term_slots = {
        slot
        for access in public_accesses
        for slot, coeff in access.terms.items()
        if coeff and slot in scope_slots
    }
    multi_slot = len(term_slots) > 1

    for root in sorted(rotated_roots):
        dependence = True
        key = (root, "write", "read", None)
        if key not in seen_dep:
            seen_dep.add(key)
            dependences.append(Dependence(root=root, source="write", sink="read", distance=None))
        add_reason(f"cyclic buffer rotation on root {root}")

    has_view_stencil = False
    if rotated_roots:
        rot_read_layouts = {
            (a.const, bufs[a.source].shape, bufs[a.source].strides)
            for a in public_accesses if a.root in rotated_roots and a.mode == "read"
        }
        rot_write_layouts = {
            (a.const, bufs[a.source].shape, bufs[a.source].strides)
            for a in public_accesses if a.root in rotated_roots and a.mode == "write"
        }
        if len(rot_read_layouts) > 1 or (rot_read_layouts and rot_write_layouts and rot_read_layouts != rot_write_layouts):
            has_view_stencil = True
    if not has_view_stencil:
        for root, items in by_root.items():
            writes = [a for a in items if a.mode == "write"]
            reads = [a for a in items if a.mode == "read"]
            if not writes or not reads:
                continue
            write_layouts = {(a.const, bufs[a.source].shape, bufs[a.source].strides) for a in writes}
            read_layouts = {(a.const, bufs[a.source].shape, bufs[a.source].strides) for a in reads}
            if read_layouts != write_layouts:
                has_view_stencil = True
                break

    if unknown:
        kind = UNKNOWN
    elif dependence:
        if (has_neighbor and (multi_slot or multi_side)) or (has_view_stencil and target_slot not in term_slots):
            kind = STENCIL
            add_reason("multi-axis or multi-sided affine neighbour dependence")
        else:
            kind = RECURRENCE
            add_reason("non-stencil cross-iteration dependence")
    elif carried:
        if all_reductions:
            kind = REDUCTION
            add_reason("fixed-order loop-carried scalar reduction")
        else:
            kind = RECURRENCE
            add_reason("loop-carried scalar recurrence")
    elif has_neighbor:
        kind = STENCIL
        add_reason("affine neighbour access pattern")
    else:
        kind = INDEPENDENT
        add_reason("no same-root buffer or loop-carried scalar dependence")

    return LoopClassification(
        dyn_idx=int(target_slot),
        start=start,
        count=count,
        begin=-1,
        end=-1,
        kind=kind,
        reasons=tuple(reasons),
        accesses=tuple(accesses),
        carried_scalars=tuple(carried),
        dependence=bool(dependence),
        dependences=tuple(dependences),
        scope_slots=tuple(sorted(scope_slots)),
        neighbor_offsets={slot: tuple(sorted(offs)) for slot, offs in sorted(neighbor_offsets.items())},
        private_buffers=private_roots,
    )


def classify_tape_loops(ops: list[dict[str, Any]], bufs: list[Any]) -> list[LoopClassification]:
    """Classify every loop node in a finalized tape.

    Args:
        ops: Finalized tape ops (with resolved OP_LOOP_BEGIN/END markers).
        bufs: Buffer metadata list from the tracer.

    Returns:
        Classifications in tape order (outer loops before nested loops), one per loop node.
    """
    codes = _opcodes()
    begin_code = codes["OP_LOOP_BEGIN"]
    end_code = codes["OP_LOOP_END"]
    loops: list[tuple[int, int, dict[str, Any]]] = []
    stack: list[tuple[int, dict[str, Any]]] = []
    all_loop_slots: set[int] = set()
    for pos, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        oc = int(op.get("opcode", -1))
        if oc == begin_code:
            dyn = op.get("dyn_idx")
            if isinstance(dyn, int) and dyn >= 0:
                all_loop_slots.add(int(dyn))
            stack.append((pos, op))
        elif oc == end_code and stack:
            bpos, bop = stack.pop()
            loops.append((bpos, pos, bop))
    loops.sort(key=lambda item: item[0])
    results: list[LoopClassification] = []
    for bpos, epos, bop in loops:
        nested: dict[int, tuple[int, int]] = {}
        for pos in range(bpos + 1, epos):
            op = ops[pos]
            if isinstance(op, dict) and int(op.get("opcode", -1)) == begin_code:
                nslot = op.get("dyn_idx")
                if isinstance(nslot, int) and nslot >= 0:
                    nested[int(nslot)] = (int(op.get("m", 0)), int(op.get("n", 0)))
        target = bop.get("dyn_idx")
        target_slot = int(target) if isinstance(target, int) else -1
        slot_bounds = {target_slot: (int(bop.get("m", 0)), int(bop.get("n", 0)))}
        slot_bounds.update(nested)
        live_out = _live_out_roots(ops[epos + 1:], bufs)
        cls = _classify_one(ops[bpos + 1:epos], bufs, target_slot, bop, slot_bounds,
                            all_loop_slots, live_out_roots=live_out)
        cls.begin = bpos
        cls.end = epos
        results.append(cls)
    return results
