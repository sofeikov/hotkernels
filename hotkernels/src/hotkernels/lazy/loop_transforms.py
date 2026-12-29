"""Dependence-driven lowering of independent replay loops (#545).

The first transformation lowers a counted loop whose body is a scalar
expression over one-dimensional affine element accesses into bulk typed-ufunc
operations over the whole iteration range.  Each iteration computes the same
operation sequence per element, so every output element keeps NumPy's exact
bits; the loop marker is replaced by a small straight-line tape segment that
works on synthesized contiguous views of the input and output buffers.
"""
from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from typing import Any

from . import dependences, replay_ir, replay_opt
from .replay_surroundings import pass_on_foreign

log = logging.getLogger(__name__)

# Names of the tape transformations, recorded for diagnostics and tests.
SCALAR_ELEMENTWISE_BATCH = "scalar-elementwise-batch"
ROW_REDUCTION_BATCH = "row-reduction-batch"
VECTOR_INNER_BATCH = "vector-inner-batch"
FUSED_SCALAR_LOOP = "fused-scalar-loop"


@dataclass
class _VectorBatchState:
    """Explicit mutable state tracked while lowering an inner vector loop."""

    # Common inner row length across operands, once discovered.
    row_len: int | None = None
    # Common element typenum across operands, once discovered.
    row_type: int | None = None
    # Number of scratch buffers appended during lowering.
    scratch_count: int = 0


def _replay():
    """Import the replay module lazily to avoid a circular module import."""
    from .. import replay
    return replay


def _make_buf(kind: int, typenum: int, shape: tuple[int, ...], strides: tuple[int, ...],
              parent: int = -1, offset: int = 0, contiguous: bool = False,
              dyn_terms: tuple[tuple[int, int], ...] = ()) -> Any:
    """Create one `_BufInfo` metadata record for a synthesized buffer or view.

    Args:
        kind: Replay buffer role constant.
        typenum: NumPy type number.
        shape: Buffer shape tuple.
        strides: Byte stride tuple.
        parent: Parent buffer id for a view, otherwise -1.
        offset: Byte offset from the parent pointer for a view.
        contiguous: Whether the buffer is C-contiguous.
        dyn_terms: Dynamic byte-offset terms `(slot, byte_coefficient)` for a view.

    Returns:
        A new `_BufInfo` instance.
    """
    return _replay()._BufInfo(
        kind=int(kind), typenum=int(typenum), shape=tuple(shape), strides=tuple(strides),
        parent=int(parent), offset=int(offset), contiguous=bool(contiguous),
        dyn_terms=tuple((int(slot), int(coeff)) for slot, coeff in dyn_terms if int(coeff) != 0),
    )


def _append_view(bufs: list[Any], parent: int, shape: tuple[int, ...],
                 strides: tuple[int, ...], offset: int,
                 dyn_terms: tuple[tuple[int, int], ...] = ()) -> int:
    """Append a view over an existing parent buffer and return its buffer id.

    Args:
        bufs: Tape buffer metadata list, modified in place.
        parent: Existing parent buffer id.
        shape: View shape.
        strides: View byte strides.
        offset: Byte offset from the parent pointer.
        dyn_terms: Residual dynamic byte-offset terms for the view.

    Returns:
        The new view buffer id.
    """
    replay = _replay()
    kind = int(replay._replay.BUF_VIEW)
    typenum = int(bufs[parent].typenum)
    bufs.append(_make_buf(kind, typenum, shape, strides, parent=parent, offset=offset,
                          dyn_terms=dyn_terms))
    return len(bufs) - 1


def _append_scratch(bufs: list[Any], typenum: int, count: int) -> int:
    """Append a contiguous one-dimensional scratch buffer and return its buffer id.

    Args:
        bufs: Tape buffer metadata list, modified in place.
        typenum: NumPy type number.
        count: Number of elements.

    Returns:
        The new scratch buffer id.

    Raises:
        ValueError: When the scratch buffer would exceed the tape limit.
    """
    replay = _replay()
    if count > replay.MAX_TAPE_ELEMS:
        raise ValueError("batch scratch exceeds MAX_TAPE_ELEMS")
    itemsize = int(replay._typenum_to_dtype(typenum).itemsize)
    kind = int(replay._replay.BUF_SCRATCH)
    bufs.append(_make_buf(kind, typenum, (count,), (itemsize,), contiguous=True))
    return len(bufs) - 1


def _root_1d_contiguous(bufs: list[Any], bid: int) -> tuple[int, int] | None:
    """Return `(dim0, itemsize)` when `bid` is a 1-D contiguous root buffer.

    Args:
        bufs: Tape buffer metadata list.
        bid: Buffer id to check.

    Returns:
        `(length, itemsize)` or None when the buffer is not an eligible root.
    """
    if bid < 0 or bid >= len(bufs):
        return None
    info = bufs[bid]
    if int(info.parent) >= 0 or len(info.shape) != 1 or int(info.shape[0]) < 1:
        return None
    if int(info.len_dyn_idx) >= 0:
        # The shape is the capacity; how many elements are in use is known only at run time.
        return None
    replay = _replay()
    itemsize = int(replay._typenum_to_dtype(info.typenum).itemsize)
    if len(info.strides) != 1 or int(info.strides[0]) != itemsize:
        return None
    return int(info.shape[0]), itemsize


def _parse_store_index(op: dict[str, Any], target_slot: int) -> tuple[int, int] | None:
    """Parse an output store's affine index as `(const, coeff)` in the induction slot.

    Args:
        op: `OP_SET_ELEM` op dict.
        target_slot: Loop induction slot id.

    Returns:
        `(const, coefficient)` when the index is one-dimensional and affine in
        `target_slot` with a positive coefficient, otherwise None.
    """
    exprs = op.get("idx_exprs")
    if not isinstance(exprs, (tuple, list)) or len(exprs) != 1:
        return None
    item = exprs[0]
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        return None
    const, terms = item
    pairs = [(int(slot), int(coeff)) for slot, coeff in terms]
    if len(pairs) != 1:
        return None
    slot, coeff = pairs[0]
    if slot != target_slot or coeff <= 0:
        return None
    return int(const), coeff


def _scalar_elementwise_body(ops: list[dict[str, Any]], bufs: list[Any], target_slot: int,
                             start: int, count: int) -> tuple[list[dict[str, Any]], int] | None:
    """Build bulk ops for a scalar elementwise loop body, or return None if unsupported.

    Args:
        ops: Body ops between the loop's BEGIN and END markers.
        bufs: Tape buffer metadata list, extended in place with new views/scratches.
        target_slot: Induction slot id of the loop.
        start: First induction value.
        count: Trip count.

    Returns:
        `(new_ops, scratch_count)` when lowering succeeded, otherwise None.  The
        buffer list is only modified after all checks pass.
    """
    replay = _replay()
    codes = replay._replay
    get_scalar = int(codes.OP_GET_ELEM)
    scalar_ufunc = int(codes.OP_UFUNC_SCALAR)
    set_elem = int(codes.OP_SET_ELEM)
    if not ops or any(int(op.get("opcode", -1)) not in (get_scalar, scalar_ufunc, set_elem)
                      for op in ops):
        return None
    if int(ops[-1].get("opcode", -1)) != set_elem or ops[-1].get("idx_exprs") is None:
        return None
    if any(int(op.get("opcode", -1)) == set_elem for op in ops[:-1]):
        return None
    if count > replay.MAX_TAPE_ELEMS:
        return None

    # Plan against a temporary buffer list so a failed pattern leaves `bufs` unchanged.
    planned = list(bufs)
    vector_of: dict[int, int] = {}
    loaded_views: dict[int, int] = {}
    new_ops: list[dict[str, Any]] = []

    def add_scratch(typenum: int) -> int:
        """Append one batch scratch buffer in the planned buffer list."""
        return _append_scratch(planned, typenum, count)

    for op in ops:
        oc = int(op.get("opcode", -1))
        if oc == get_scalar:
            if op.get("idx_exprs") is not None:
                return None
            if int(op.get("dyn_idx", -1)) != target_slot:
                return None
            if int(op.get("k", 1)) != 1 or int(op.get("m", 0)) != 0:
                return None
            bids = op.get("in_bufs", ())
            if len(bids) != 1 or int(bids[0]) < 0:
                return None
            bid = int(bids[0])
            root_info = _root_1d_contiguous(bufs, bid)
            if root_info is None:
                return None
            dim0, itemsize = root_info
            first = start
            last = start + count - 1
            if first < 0 or last >= dim0:
                return None
            view = loaded_views.get(bid)
            if view is None:
                view = _append_view(planned, bid, (count,), (itemsize,), first * itemsize)
                loaded_views[bid] = view
            vector_of[int(op.get("out", -1))] = view
            continue
        if oc == scalar_ufunc:
            nin = int(op.get("subop", 0))
            if nin not in (1, 2):
                return None
            in_types = tuple(int(t) for t in op.get("in_typenums", ()))
            out_type = op.get("out_typenum")
            if len(in_types) != nin or out_type is None:
                return None
            out_type = int(out_type)
            in_bufs: list[int] = []
            new_op: dict[str, Any] = {
                "opcode": int(codes.OP_UFUNC_UNARY if nin == 1 else codes.OP_UFUNC_BINARY),
                "ufunc": op.get("ufunc"),
                "in_typenums": in_types,
                "out_typenum": out_type,
            }
            if new_op["ufunc"] is None:
                return None
            for pos in range(nin):
                scalar_key = f"in_scalar{pos}"
                const_key = f"c{pos}v"
                if scalar_key in op and int(op[scalar_key]) >= 0:
                    sid = int(op[scalar_key])
                    if sid in vector_of:
                        vec_bid = vector_of[sid]
                        if int(planned[vec_bid].typenum) != int(in_types[pos]):
                            return None
                        in_bufs.append(vec_bid)
                    else:
                        # A scalar loaded before the loop is loop-invariant.
                        in_bufs.append(-1)
                        new_op[scalar_key] = sid
                else:
                    if const_key not in op:
                        return None
                    in_bufs.append(-1)
                    new_op[const_key] = op[const_key]
                    type_key = f"c{pos}_typenum"
                    if type_key in op:
                        new_op[type_key] = op[type_key]
            new_op["in_bufs"] = tuple(in_bufs)
            out_sid = int(op.get("out", -1))
            out_vec = add_scratch(out_type)
            new_op["out"] = out_vec
            vector_of[out_sid] = out_vec
            new_ops.append(new_op)
            continue
        if oc == set_elem:
            out_sid = int(op.get("in_scalar0", -1))
            if out_sid not in vector_of:
                return None
            if int(op.get("idx_exprs", None) is None):
                return None
            out_bid = int(op.get("out", -1))
            root_info = _root_1d_contiguous(bufs, out_bid)
            if root_info is None:
                return None
            dim0, itemsize = root_info
            parsed = _parse_store_index(op, target_slot)
            if parsed is None:
                return None
            const, coeff = parsed
            first = const + coeff * start
            last = const + coeff * (start + count - 1)
            if first < 0 or last >= dim0:
                return None
            out_view = _append_view(planned, out_bid, (count,), (coeff * itemsize,),
                                    first * itemsize)
            if int(planned[vector_of[out_sid]].typenum) != int(planned[out_view].typenum):
                return None
            new_ops.append({
                "opcode": int(codes.OP_COPY),
                "in_bufs": (vector_of[out_sid],),
                "out": out_view,
            })
            continue
        return None

    scratch_count = sum(1 for b in planned[len(bufs):] if int(b.kind) == int(codes.BUF_SCRATCH))
    bufs[:] = planned
    return new_ops, scratch_count


def _row_view_batch(bufs: list[Any], bid: int, target_slot: int, start: int,
                    count: int) -> tuple[int, int] | None:
    """Return `(view_len, itemsize)` for a dynamic row view batched over `target_slot`.

    Args:
        bufs: Tape buffer metadata list.
        bid: Candidate dynamic row view buffer id.
        target_slot: Loop induction slot id.
        start: First induction value.
        count: Trip count.

    Returns:
        `(elements_in_row, itemsize)` or None when the buffer is not a
        one-dimensional dynamic view over exactly `target_slot`.
    """
    if bid < 0 or bid >= len(bufs):
        return None
    info = bufs[bid]
    if int(info.parent) < 0 or len(info.shape) != 1 or len(info.strides) != 1:
        return None
    terms = tuple((int(slot), int(coeff)) for slot, coeff in info.dyn_terms if int(coeff) != 0)
    if len(terms) != 1 or terms[0][0] != target_slot or terms[0][1] <= 0:
        return None
    coefficient = terms[0][1]
    replay = _replay()
    itemsize = int(replay._typenum_to_dtype(info.typenum).itemsize)
    parent_info = bufs[int(info.parent)]
    parent_itemsize = int(replay._typenum_to_dtype(parent_info.typenum).itemsize)
    if parent_itemsize != itemsize:
        return None
    if int(info.strides[0]) <= 0:
        return None
    # The parent must have a row/outer stride matching the dynamic byte term.
    big = [int(s) for s in parent_info.strides if int(s) > 0 and int(s) == coefficient]
    if not big:
        return None
    return int(info.shape[0]), itemsize


def _row_reduction_body(ops: list[dict[str, Any]], bufs: list[Any], target_slot: int,
                        start: int, count: int) -> tuple[list[dict[str, Any]], int] | None:
    """Build bulk ops for an independent row-elementwise reduction loop, or None.

    The recognized shape is:

        values = elementwise_op(row_view)      # one or more typed ufuncs
        out[i] = np.sum(values, axis=-1)       # one all-row reduction and store

    Args:
        ops: Body ops between the loop markers.
        bufs: Tape buffer metadata list, extended in place after successful matching.
        target_slot: Induction slot id.
        start: First induction value.
        count: Trip count.

    Returns:
        `(new_ops, scratch_count)` or None.
    """
    replay = _replay()
    codes = replay._replay
    unary_gen = int(codes.OP_UFUNC_UNARY)
    binary_gen = int(codes.OP_UFUNC_BINARY)
    reduce_code = int(codes.OP_REDUCE)
    red_sum = int(codes.RED_SUM)
    set_elem = int(codes.OP_SET_ELEM)

    def is_sum_all(op: dict[str, Any]) -> bool:
        """Return True for a scalar-returning float64 sum without `where` or `initial`."""
        return (int(op.get("opcode", -1)) == reduce_code and int(op.get("subop", -1)) == red_sum
                and replay_opt._is_plain_f64_sum(op))

    if not ops or int(ops[-1].get("opcode", -1)) != set_elem or ops[-1].get("idx_exprs") is None:
        return None
    if any(int(op.get("opcode", -1)) not in (unary_gen, binary_gen, reduce_code)
           for op in ops[:-1]):
        return None
    if sum(1 for op in ops[:-1] if is_sum_all(op)) != 1:
        return None
    if any(int(op.get("opcode", -1)) == reduce_code and not is_sum_all(op) for op in ops[:-1]):
        return None
    sum_pos = next(pos for pos, op in enumerate(ops[:-1]) if is_sum_all(op))
    if sum_pos != len(ops) - 2:
        return None
    if any(int(op.get("opcode", -1)) == set_elem for op in ops[:-1]):
        return None
    if count > replay.MAX_TAPE_ELEMS:
        return None

    planned = list(bufs)
    # Find the row length and view metadata from the first row-view input.
    row_len: int | None = None
    row_itemsize: int | None = None
    for op in ops[:-1]:
        if int(op.get("opcode", -1)) not in (unary_gen, binary_gen):
            continue
        for in_bid in op.get("in_bufs", ()):
            if not isinstance(in_bid, int) or in_bid < 0:
                continue
            info = bufs[in_bid]
            if int(info.parent) >= 0 and info.dyn_terms:
                parsed = _row_view_batch(bufs, in_bid, target_slot, start, count)
                if parsed is None:
                    return None
                if row_len is None:
                    row_len, row_itemsize = parsed
                elif row_len != parsed[0] or row_itemsize != parsed[1]:
                    return None
    if row_len is None or row_itemsize is None:
        return None
    total = count * row_len
    if total > replay.MAX_TAPE_ELEMS:
        return None

    mapped: dict[int, int] = {}
    vector_of: dict[int, int] = {}
    new_ops: list[dict[str, Any]] = []

    def add_scratch(shape: tuple[int, ...], typenum: int) -> int:
        """Append one scratch buffer with the given shape and type."""
        itemsize = int(replay._typenum_to_dtype(typenum).itemsize)
        strides = []
        step = itemsize
        for dim in reversed(shape):
            strides.append(step)
            step *= int(dim)
        kind = int(codes.BUF_SCRATCH)
        planned.append(_make_buf(kind, typenum, shape, tuple(reversed(strides)),
                                 contiguous=True))
        return len(planned) - 1

    def map_input(bid: int) -> int | None:
        """Map one elementwise input buffer into the batched address space."""
        if bid in mapped:
            return mapped[bid]
        info = bufs[bid]
        if int(info.parent) >= 0 and info.dyn_terms:
            parsed = _row_view_batch(bufs, bid, target_slot, start, count)
            if parsed is None or parsed[0] != row_len:
                return None
            parent = int(info.parent)
            terms = [(int(slot), int(coeff)) for slot, coeff in info.dyn_terms if int(coeff) != 0]
            coefficient = terms[0][1]
            offset = int(info.offset) + coefficient * start
            view = _append_view(planned, parent, (count, row_len),
                                (coefficient, int(info.strides[0])), offset)
            mapped[bid] = view
            return view
        if len(info.shape) == 1 and int(info.shape[0]) == row_len:
            return bid
        return None

    for op in ops[:-1]:
        oc = int(op.get("opcode", -1))
        if oc in (unary_gen, binary_gen):
            in_bufs_out: list[int] = []
            for bid in op.get("in_bufs", ()):
                bid = int(bid)
                if bid < 0:
                    in_bufs_out.append(-1)
                    continue
                mapped_bid = map_input(bid)
                if mapped_bid is None:
                    return None
                in_bufs_out.append(mapped_bid)
            out_bid = int(op.get("out", -1))
            out_info = bufs[out_bid] if 0 <= out_bid < len(bufs) else None
            if (out_info is None or int(out_info.parent) >= 0
                    or int(out_info.kind) != int(codes.BUF_SCRATCH)):
                return None
            out_type = int(op.get("out_typenum", out_info.typenum))
            if out_type != int(out_info.typenum) or out_type != int(codes.NPY_DOUBLE):
                return None
            if len(out_info.shape) != 1 or int(out_info.shape[0]) != row_len:
                return None
            new_out = add_scratch((count, row_len), out_type)
            mapped[out_bid] = new_out
            new_op = {
                "opcode": oc,
                "ufunc": op.get("ufunc"),
                "in_bufs": tuple(in_bufs_out),
                "out": new_out,
                "in_typenums": tuple(int(t) for t in op.get("in_typenums", ())),
                "out_typenum": out_type,
            }
            if new_op["ufunc"] is None or len(new_op["in_typenums"]) != len(in_bufs_out):
                return None
            for pos, in_bid in enumerate(in_bufs_out):
                if in_bid >= 0 and int(planned[in_bid].typenum) != new_op["in_typenums"][pos]:
                    return None
            for key in ("in_scalar0", "in_scalar1", "c0v", "c1v", "c0_typenum", "c1_typenum",
                        "c0", "c1"):
                if key in op:
                    new_op[key] = op[key]
            new_ops.append(new_op)
            continue
        if is_sum_all(op):
            in_bids = op.get("in_bufs", ())
            if len(in_bids) < 1:
                return None
            in_bid = int(in_bids[0])
            if in_bid not in mapped:
                mapped_bid = map_input(in_bid)
                if mapped_bid is None:
                    return None
            else:
                mapped_bid = mapped[in_bid]
            batch_info = planned[mapped_bid]
            if list(batch_info.shape) != [count, row_len] or int(batch_info.typenum) != int(codes.NPY_DOUBLE):
                return None
            if tuple(int(s) for s in batch_info.strides) != (row_len * 8, 8):
                return None
            sum_buf = add_scratch((count,), int(codes.NPY_DOUBLE))
            new_ops.append({
                "opcode": reduce_code,
                "subop": red_sum,
                "in_bufs": (mapped_bid, -1),
                "out": sum_buf,
                "n": 2,
                "k": 0,
                "in_typenums": (int(codes.NPY_DOUBLE),),
                "out_typenum": int(codes.NPY_DOUBLE),
            })
            vector_of[int(op.get("out", -1))] = sum_buf
            continue
        return None

    store = ops[-1]
    out_sid = int(store.get("in_scalar0", -1))
    if out_sid not in vector_of:
        return None
    out_bid = int(store.get("out", -1))
    root_info = _root_1d_contiguous(bufs, out_bid)
    if root_info is None:
        return None
    parsed_store = _parse_store_index(store, target_slot)
    if parsed_store is None:
        return None
    const, coeff = parsed_store
    dim0, store_itemsize = root_info
    first = const + coeff * start
    last = const + coeff * (start + count - 1)
    double_itemsize = int(replay._typenum_to_dtype(int(codes.NPY_DOUBLE)).itemsize)
    if first < 0 or last >= dim0 or store_itemsize != double_itemsize:
        return None
    out_view = _append_view(planned, out_bid, (count,), (coeff * store_itemsize,),
                            first * store_itemsize)
    if int(planned[vector_of[out_sid]].typenum) != int(planned[out_view].typenum):
        return None
    new_ops.append({
        "opcode": int(codes.OP_COPY),
        "in_bufs": (vector_of[out_sid],),
        "out": out_view,
    })
    scratch_count = sum(1 for b in planned[len(bufs):] if int(b.kind) == int(codes.BUF_SCRATCH))
    bufs[:] = planned
    return new_ops, scratch_count


def _vector_body(ops: list[dict[str, Any]], bufs: list[Any], target_slot: int,
                 start: int, count: int) -> tuple[list[dict[str, Any]], int] | None:
    """Batch an independent inner loop over one row-shaped dynamic view.

    Recognizes an innermost body of elementwise array ufuncs over a dynamic
    1-D view (for example a column `B[:, j]`), an all-elements scalar
    reduction, scalar ufuncs on that reduction and a final element store.
    The inner loop is widened into a leading batch dimension of `count`
    iterations and lowered to typed bulk ufuncs/axis reduction.

    Args:
        ops: Body ops between the inner loop markers.
        bufs: Tape buffer metadata list, extended in place after successful matching.
        target_slot: Inner loop induction slot id.
        start: First induction value.
        count: Trip count.

    Returns:
        `(new_ops, scratch_count)` or None when the body does not match.
    """
    replay = _replay()
    codes = replay._replay
    unary_gen = int(codes.OP_UFUNC_UNARY)
    binary_gen = int(codes.OP_UFUNC_BINARY)
    unary_old = unary_gen
    scalar_ufunc = int(codes.OP_UFUNC_SCALAR)
    reduce_code = int(codes.OP_REDUCE)
    red_sum = int(codes.RED_SUM)
    set_elem = int(codes.OP_SET_ELEM)

    def is_sum_all(op: dict[str, Any]) -> bool:
        """Return True for a scalar-returning float64 sum without `where` or `initial`."""
        return (int(op.get("opcode", -1)) == reduce_code and int(op.get("subop", -1)) == red_sum
                and replay_opt._is_plain_f64_sum(op))

    allowed = {unary_gen, binary_gen, scalar_ufunc, reduce_code, set_elem}
    if not ops or any(int(op.get("opcode", -1)) not in allowed for op in ops):
        return None
    if any(int(op.get("opcode", -1)) == reduce_code and not is_sum_all(op) for op in ops):
        return None
    if int(ops[-1].get("opcode", -1)) != set_elem or ops[-1].get("idx_exprs") is None:
        return None
    if any(int(op.get("opcode", -1)) == set_elem for op in ops[:-1]):
        return None
    if count > replay.MAX_TAPE_ELEMS:
        return None

    planned = list(bufs)
    state = _VectorBatchState()
    mapped: dict[int, int] = {}
    vector_of: dict[int, int] = {}
    new_ops: list[dict[str, Any]] = []

    def add_scratch(shape: tuple[int, ...], typenum: int) -> int:
        """Append one contiguous scratch buffer with the given shape and typenum."""
        itemsize = int(replay._typenum_to_dtype(typenum).itemsize)
        strides: list[int] = []
        step = itemsize
        for dim in reversed(shape):
            strides.append(step)
            step *= int(dim)
        if step // itemsize > replay.MAX_TAPE_ELEMS:
            raise ValueError("batch scratch exceeds MAX_TAPE_ELEMS")
        planned.append(_make_buf(int(codes.BUF_SCRATCH), typenum, shape,
                                 tuple(reversed(strides)), contiguous=True))
        state.scratch_count += 1
        return len(planned) - 1

    def batch_view(bid: int) -> int | None:
        """Return the widened view over a target-dependent dynamic view."""
        if bid in mapped:
            return mapped[bid]
        info = bufs[bid]
        if int(info.parent) < 0:
            return None
        terms = {int(slot): int(coeff) for slot, coeff in info.dyn_terms if int(coeff) != 0}
        if int(target_slot) not in terms:
            return None
        coeff = terms.pop(int(target_slot))
        if coeff <= 0 or len(info.shape) != 1 or len(info.strides) != 1:
            return None
        if state.row_len is not None and (int(info.shape[0]) != state.row_len
                                          or int(info.typenum) != state.row_type):
            return None
        parent = int(info.parent)
        if parent < 0 or parent >= len(planned):
            return None
        view = _append_view(
            planned, parent, (count, int(info.shape[0])),
            (coeff, int(info.strides[0])),
            int(info.offset) + coeff * start,
            dyn_terms=tuple(terms.items()),
        )
        mapped[bid] = view
        return view

    def map_input(bid: int) -> int | None:
        """Map an elementwise input buffer into the batched address space."""
        if bid in mapped:
            return mapped[bid]
        info = bufs[bid]
        if int(info.parent) >= 0:
            terms = {int(slot): int(coeff) for slot, coeff in info.dyn_terms if int(coeff) != 0}
            if int(target_slot) in terms:
                view = batch_view(bid)
                if view is None:
                    return None
                if state.row_len is None:
                    state.row_len = int(info.shape[0])
                    state.row_type = int(info.typenum)
                return view
            # A loop-invariant view (for example the outer column) broadcasts.
            if len(info.shape) != 1:
                return None
            if state.row_len is None:
                state.row_len = int(info.shape[0])
                state.row_type = int(info.typenum)
            elif int(info.shape[0]) != state.row_len or int(info.typenum) != state.row_type:
                return None
            return bid
        if len(info.shape) == 1:
            if state.row_len is None:
                state.row_len = int(info.shape[0])
                state.row_type = int(info.typenum)
            elif int(info.shape[0]) != state.row_len or int(info.typenum) != state.row_type:
                return None
            return bid
        return None

    def output_scratch(op_bid: int, typenum: int) -> int | None:
        """Allocate the batch scratch for an elementwise op output buffer."""
        if op_bid < 0 or op_bid >= len(bufs):
            return None
        out_info = bufs[op_bid]
        if (int(out_info.parent) >= 0 or int(out_info.kind) != int(codes.BUF_SCRATCH)
                or len(out_info.shape) != 1):
            return None
        if state.row_len is not None and int(out_info.shape[0]) != state.row_len:
            return None
        if state.row_len is None:
            state.row_len = int(out_info.shape[0])
            state.row_type = int(out_info.typenum)
        if state.row_type is None or int(out_info.typenum) != state.row_type:
            return None
        new_out = add_scratch((count, state.row_len), typenum)
        mapped[op_bid] = new_out
        return new_out

    for op in ops[:-1]:
        oc = int(op.get("opcode", -1))
        if oc == binary_gen:
            in_bufs_out: list[int] = []
            for bid in op.get("in_bufs", ()):
                bid = int(bid)
                if bid < 0:
                    in_bufs_out.append(-1)
                    continue
                mapped_bid = map_input(bid)
                if mapped_bid is None:
                    return None
                in_bufs_out.append(mapped_bid)
            out_type = op.get("out_typenum")
            if out_type is None:
                return None
            out_type = int(out_type)
            new_out = output_scratch(int(op.get("out", -1)), out_type)
            if new_out is None:
                return None
            new_op = {
                "opcode": binary_gen,
                "ufunc": op.get("ufunc"),
                "in_bufs": tuple(in_bufs_out),
                "out": new_out,
                "in_typenums": tuple(int(t) for t in op.get("in_typenums", ())),
                "out_typenum": out_type,
            }
            if new_op["ufunc"] is None or len(new_op["in_typenums"]) != len(in_bufs_out):
                return None
            for pos, in_bid in enumerate(in_bufs_out):
                if in_bid >= 0 and int(planned[in_bid].typenum) != new_op["in_typenums"][pos]:
                    return None
            for key in ("in_scalar0", "in_scalar1", "c0v", "c1v", "c0_typenum", "c1_typenum",
                        "c0", "c1"):
                if key in op:
                    new_op[key] = op[key]
            new_ops.append(new_op)
            continue
        if oc in (unary_gen, unary_old):
            in_bids = op.get("in_bufs", ())
            if len(in_bids) != 1:
                return None
            mapped_in = map_input(int(in_bids[0]))
            if mapped_in is None:
                return None
            if oc == unary_old:
                in_type = int(bufs[int(in_bids[0])].typenum)
                out_bid = int(op.get("out", -1))
                if out_bid < 0 or out_bid >= len(bufs):
                    return None
                out_type = int(bufs[out_bid].typenum)
                in_typenums = (in_type,)
            else:
                in_type_obj = op.get("in_typenums", ())
                out_type_obj = op.get("out_typenum")
                if len(in_type_obj) != 1 or out_type_obj is None:
                    return None
                in_typenums = (int(in_type_obj[0]),)
                out_type = int(out_type_obj)
            new_out = output_scratch(int(op.get("out", -1)), out_type)
            if new_out is None:
                return None
            new_op = {
                "opcode": unary_gen,
                "ufunc": op.get("ufunc"),
                "in_bufs": (mapped_in,),
                "out": new_out,
                "in_typenums": in_typenums,
                "out_typenum": out_type,
            }
            if new_op["ufunc"] is None:
                return None
            if int(planned[mapped_in].typenum) != in_typenums[0]:
                return None
            new_ops.append(new_op)
            continue
        if is_sum_all(op):
            if state.row_len is None:
                return None
            in_bids = op.get("in_bufs", ())
            if len(in_bids) < 1:
                return None
            in_bid = int(in_bids[0])
            if in_bid not in mapped:
                mapped_in = map_input(in_bid)
                if mapped_in is None:
                    return None
            else:
                mapped_in = mapped[in_bid]
            batch_info = planned[mapped_in]
            if list(batch_info.shape) != [count, state.row_len]:
                return None
            if int(batch_info.typenum) != int(codes.NPY_DOUBLE):
                return None
            if tuple(int(s) for s in batch_info.strides) != (state.row_len * 8, 8):
                return None
            sum_buf = add_scratch((count,), int(codes.NPY_DOUBLE))
            new_ops.append({
                "opcode": reduce_code,
                "subop": red_sum,
                "in_bufs": (mapped_in, -1),
                "out": sum_buf,
                "n": 2,
                "k": 0,
                "in_typenums": (int(codes.NPY_DOUBLE),),
                "out_typenum": int(codes.NPY_DOUBLE),
            })
            vector_of[int(op.get("out", -1))] = sum_buf
            continue
        if oc == scalar_ufunc:
            nin = int(op.get("subop", 0))
            if nin not in (1, 2):
                return None
            in_types = tuple(int(t) for t in op.get("in_typenums", ()))
            out_type_obj = op.get("out_typenum")
            if len(in_types) != nin or out_type_obj is None:
                return None
            out_type = int(out_type_obj)
            in_bufs_out: list[int] = []
            new_op = {
                "opcode": int(codes.OP_UFUNC_UNARY if nin == 1 else codes.OP_UFUNC_BINARY),
                "ufunc": op.get("ufunc"),
                "in_typenums": in_types,
                "out_typenum": out_type,
            }
            if new_op["ufunc"] is None:
                return None
            for pos in range(nin):
                skey = f"in_scalar{pos}"
                if skey in op and int(op[skey]) >= 0:
                    sid = int(op[skey])
                    if sid in vector_of:
                        vec_bid = vector_of[sid]
                        if int(planned[vec_bid].typenum) != int(in_types[pos]):
                            return None
                        in_bufs_out.append(vec_bid)
                    else:
                        in_bufs_out.append(-1)
                        new_op[skey] = sid
                else:
                    ckey = f"c{pos}v"
                    if ckey not in op:
                        return None
                    in_bufs_out.append(-1)
                    new_op[ckey] = op[ckey]
                    tkey = f"c{pos}_typenum"
                    if tkey in op:
                        new_op[tkey] = op[tkey]
            new_op["in_bufs"] = tuple(in_bufs_out)
            out_sid = int(op.get("out", -1))
            out_vec = add_scratch((count,), out_type)
            new_op["out"] = out_vec
            vector_of[out_sid] = out_vec
            new_ops.append(new_op)
            continue
        return None

    if state.row_len is None or state.row_type is None:
        return None
    store = ops[-1]
    out_sid = int(store.get("in_scalar0", -1))
    if out_sid not in vector_of:
        return None
    out_bid = int(store.get("out", -1))
    if out_bid < 0 or out_bid >= len(bufs):
        return None
    out_info = bufs[out_bid]
    if int(out_info.parent) >= 0:
        return None
    exprs = store.get("idx_exprs")
    if not isinstance(exprs, (tuple, list)) or len(exprs) != len(out_info.shape):
        return None
    const_bytes = 0
    byte_terms: dict[int, int] = {}
    for axis, item in enumerate(exprs):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return None
        axis_const, axis_terms = item
        stride = int(out_info.strides[axis])
        const_bytes += int(axis_const) * stride
        for slot, coeff in axis_terms:
            value = byte_terms.get(int(slot), 0) + int(coeff) * stride
            if value:
                byte_terms[int(slot)] = value
            elif int(slot) in byte_terms:
                del byte_terms[int(slot)]
    if int(target_slot) not in byte_terms:
        return None
    target_coeff = byte_terms.pop(int(target_slot))
    if target_coeff == 0:
        return None
    first_offset = const_bytes + target_coeff * start
    out_view = _append_view(
        planned, out_bid, (count,), (target_coeff,), first_offset,
        dyn_terms=tuple(byte_terms.items()),
    )
    if int(planned[vector_of[out_sid]].typenum) != int(planned[out_view].typenum):
        return None
    new_ops.append({
        "opcode": int(codes.OP_COPY),
        "in_bufs": (vector_of[out_sid],),
        "out": out_view,
    })
    bufs[:] = planned
    return new_ops, state.scratch_count


def _scalar_access(bufs: list[Any], bid: int, opcode: int, op: dict[str, Any],
                   target_slot: int, start: int, count: int) -> tuple[int, int, list[tuple[int, int]]] | None:
    """Build the byte-offset descriptor for one scalar loop load/store.

    Args:
        bufs: Tape buffer metadata list.
        bid: Accessed buffer id.
        opcode: Buffer op constant (`GET/SET_DYN_ELEM` or `GET/SET_DYN_IDX_SCALAR`).
        op: The original tape op dict.
        target_slot: Loop induction slot id.
        start: First induction value.
        count: Trip count.

    Returns:
        `(base_offset, step_bytes, residual_terms)` or None when unsupported.
    """
    replay = _replay()
    codes = replay._replay
    if bid < 0 or bid >= len(bufs):
        return None
    info = bufs[bid]
    if int(info.typenum) != int(codes.NPY_DOUBLE):
        return None
    if any(int(slot) == int(target_slot) for slot, _coeff in info.dyn_terms):
        return None
    if op.get("idx_exprs") is not None:
        ex = op.get("idx_exprs")
        if not isinstance(ex, (tuple, list)) or len(ex) != len(info.shape):
            return None
        # Validate the per-axis expression shape before folding to bytes.
        const_bytes = 0
        terms: dict[int, int] = {}
        for axis, item in enumerate(ex):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                return None
            axis_const, axis_terms = item
            stride = int(info.strides[axis])
            const_bytes += int(axis_const) * stride
            for slot, coeff in axis_terms:
                value = terms.get(int(slot), 0) + int(coeff) * stride
                if value:
                    terms[int(slot)] = value
                elif int(slot) in terms:
                    del terms[int(slot)]
    else:
        # Dynamic 1-D scalar indexing: prove bounds from the loop trip count.
        if (int(info.parent) >= 0 or len(info.shape) != 1 or not info.contiguous):
            return None
        es = int(replay._typenum_to_dtype(info.typenum).itemsize)
        if list(info.strides) != [es]:
            return None
        if int(op.get("dyn_idx", -1)) != int(target_slot):
            return None
        k = int(op.get("k", 1))
        m = int(op.get("m", 0))
        if k <= 0:
            return None
        first = int(start) * k + m
        last = (int(start) + int(count) - 1) * k + m
        if first < 0 or last >= int(info.shape[0]):
            return None
        const_bytes = m * es
        terms = {int(target_slot): k * es}
    target_coeff = terms.pop(int(target_slot), 0)
    base_offset = const_bytes + target_coeff * int(start)
    residual = [(slot, coeff) for slot, coeff in sorted(terms.items()) if coeff]
    return base_offset, target_coeff, residual


def _constant_double(op: dict[str, Any], pos: int) -> float | None:
    """Return a typed float64 constant operand from a scalar ufunc op.

    Args:
        op: Scalar ufunc tape op dict.
        pos: Operand position (0 or 1).

    Returns:
        The constant as a Python float, or None when the operand is not a
        typed `NPY_DOUBLE` constant.
    """
    replay = _replay()
    codes = replay._replay
    value_key = f"c{pos}v"
    type_key = f"c{pos}_typenum"
    if value_key not in op:
        return None
    if type_key in op and int(op[type_key]) != int(codes.NPY_DOUBLE):
        return None
    val = op[value_key]
    if isinstance(val, (bytes, bytearray)) and len(val) == 8:
        return struct.unpack("d", val)[0]
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _fused_scalar_loop_body(ops: list[dict[str, Any]], bufs: list[Any], target_slot: int,
                            start: int, count: int) -> list[dict[str, Any]] | None:
    """Compile a closed scalar element loop body into one `OP_FUSED_SCALAR_LOOP`.

    Args:
        ops: Body ops between the loop markers.
        bufs: Tape buffer metadata list.
        target_slot: Loop induction slot id.
        start: First induction value.
        count: Trip count.

    Returns:
        A single-op list containing the fused scalar loop, or None when the
        body does not match the supported scalar program.
    """
    replay = _replay()
    codes = replay._replay
    get_elem = int(codes.OP_GET_ELEM)
    set_elem = int(codes.OP_SET_ELEM)
    scalar_ufunc = int(codes.OP_UFUNC_SCALAR)
    load_codes = (get_elem,)
    store_codes = (set_elem,)
    allowed = {get_elem, set_elem, scalar_ufunc}
    if not ops or any(int(op.get("opcode", -1)) not in allowed for op in ops):
        return None
    if count < 1 or count > 2**31 - 1 or start < -2**31 or start > 2**31 - 1:
        return None
    if len(ops) > 48:
        return None

    reg_slots: list[int] = []
    reg_of: dict[int, int] = {}

    def reg_for(sid: int) -> int:
        """Return or allocate the register index for a scalar slot."""
        if sid not in reg_of:
            reg_of[sid] = len(reg_slots)
            reg_slots.append(int(sid))
        return reg_of[sid]

    steps: list[dict[str, Any]] = []
    binary_ops = {
        "add": int(codes.FLAP_ADD),
        "subtract": int(codes.FLAP_SUB),
        "multiply": int(codes.FLAP_MUL),
        "divide": int(codes.FLAP_DIV),
        "true_divide": int(codes.FLAP_DIV),
    }

    for op in ops:
        oc = int(op.get("opcode", -1))
        if oc in load_codes:
            out_sid = int(op.get("out", -1))
            if out_sid < 0:
                return None
            bids = op.get("in_bufs", ())
            if len(bids) != 1 or int(bids[0]) < 0:
                return None
            access = _scalar_access(bufs, int(bids[0]), oc, op, target_slot, start, count)
            if access is None:
                return None
            base_offset, step_bytes, terms = access
            if len(terms) > 8:
                return None
            steps.append({
                "kind": int(codes.FLAP_LOAD),
                "dst": reg_for(out_sid),
                "buf": int(bids[0]),
                "base": int(base_offset),
                "step": int(step_bytes),
                "terms": terms,
            })
            continue
        if oc in store_codes:
            out_bid = int(op.get("out", -1))
            access = _scalar_access(bufs, out_bid, oc, op, target_slot, start, count)
            if access is None:
                return None
            base_offset, step_bytes, terms = access
            if len(terms) > 8:
                return None
            in_sid = op.get("in_scalar0")
            if in_sid is not None and int(in_sid) >= 0:
                src0 = reg_for(int(in_sid))
                const = 0.0
            else:
                const = _constant_double(op, 0)
                if const is None:
                    return None
                src0 = -1
            steps.append({
                "kind": int(codes.FLAP_STORE),
                "src0": src0,
                "c0": float(const),
                "buf": out_bid,
                "base": int(base_offset),
                "step": int(step_bytes),
                "terms": terms,
            })
            continue
        if oc == scalar_ufunc:
            nin = int(op.get("subop", 0))
            in_types = op.get("in_typenums", ())
            out_type = op.get("out_typenum")
            if nin not in (1, 2) or out_type is None:
                return None
            if int(out_type) != int(codes.NPY_DOUBLE) or len(in_types) != nin:
                return None
            if any(int(t) != int(codes.NPY_DOUBLE) for t in in_types):
                return None
            ufunc = op.get("ufunc")
            name = getattr(ufunc, "__name__", "")
            if nin == 1:
                if name != "negative":
                    return None
                dst = reg_for(int(op.get("out", -1)))
                src0: int
                if (sid_obj := op.get("in_scalar0")) is not None and int(sid_obj) >= 0:
                    src0 = reg_for(int(sid_obj))
                    c0 = 0.0
                else:
                    c0_val = _constant_double(op, 0)
                    if c0_val is None:
                        return None
                    src0 = -1
                    c0 = c0_val
                steps.append({
                    "kind": int(codes.FLAP_UNARY),
                    "op": int(codes.FLAP_NEG),
                    "dst": dst,
                    "src0": src0,
                    "c0": float(c0),
                })
                continue
            if name not in binary_ops:
                return None
            dst = reg_for(int(op.get("out", -1)))
            operands: list[tuple[int, float]] = []
            for pos in range(2):
                sid_obj = op.get(f"in_scalar{pos}")
                if sid_obj is not None and int(sid_obj) >= 0:
                    operands.append((reg_for(int(sid_obj)), 0.0))
                else:
                    const = _constant_double(op, pos)
                    if const is None:
                        return None
                    operands.append((-1, const))
            steps.append({
                "kind": int(codes.FLAP_BINARY),
                "op": binary_ops[name],
                "dst": dst,
                "src0": operands[0][0],
                "c0": float(operands[0][1]),
                "src1": operands[1][0],
                "c1": float(operands[1][1]),
            })
            continue
        return None

    if len(steps) > 48 or len(reg_slots) > 32:
        return None
    return [{
        "opcode": int(codes.OP_FUSED_SCALAR_LOOP),
        "flap": {
            "target_dyn": int(target_slot),
            "start": int(start),
            "count": int(count),
            "reg_slots": list(reg_slots),
            "steps": steps,
        },
    }]


def _pair_loops(ops: list[dict[str, Any]]) -> list[tuple[int, int, dict[str, Any], dict[str, Any]]]:
    """Pair loop BEGIN/END markers in tape order.

    Args:
        ops: Tape ops list.

    Returns:
        `(begin_pos, end_pos, begin_op, end_op)` tuples sorted by begin position.
    """
    replay = _replay()
    begin_code = int(replay._replay.OP_LOOP_BEGIN)
    end_code = int(replay._replay.OP_LOOP_END)
    stack: list[tuple[int, dict[str, Any]]] = []
    pairs: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    for pos, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        oc = int(op.get("opcode", -1))
        if oc == begin_code:
            stack.append((pos, op))
        elif oc == end_code and stack:
            bpos, bop = stack.pop()
            pairs.append((bpos, pos, bop, op))
    pairs.sort(key=lambda item: item[0])
    return pairs


def _reads_and_writes(op: dict[str, Any]) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """Return the scalar slots and buffers that an op reads and writes.

    Args:
        op: Tape op dict.

    Returns:
        `(reads, writes)`, each a set of `("scalar", slot)` and `("buffer", id)`.
    """
    scalar_reads, _written = dependences._scalar_reads_writes(op)
    # `OP_FUSED_SCALAR_LOOP` loads all its registers from their slots and stores them back.
    registers = [int(slot) for slot in op.get("flap", {}).get("reg_slots", ())]
    buffer_reads, _written_buf = replay_ir._op_reads_writes(op)
    reads = {("scalar", int(slot)) for slot in (*scalar_reads, *registers)}
    reads |= {("buffer", int(bid)) for bid in buffer_reads}
    writes = {("scalar", int(slot)) for slot in replay_opt._scalar_writes(op)}
    writes |= {("buffer", int(bid)) for bid in replay_ir._op_writes(op)}
    return reads, writes


def _read_first(path: list[dict[str, Any]], names: set[tuple[str, int]]) -> bool:
    """Say whether a path of ops reads one of `names` before it writes it again.

    Args:
        path: Tape ops in the order they run.
        names: Scalar slots and buffers, as `_reads_and_writes` names them.

    Returns:
        True when some value is read that was written before the path began.
    """
    codes = _replay()._replay
    waiting = set(names)
    depth = 0
    for op in path:
        oc = int(op.get("opcode", -1))
        if oc == int(codes.OP_LOOP_BEGIN):
            depth += 1
        elif oc == int(codes.OP_LOOP_END):
            depth = max(depth - 1, 0)
        elif oc == int(codes.OP_LOOP_BREAK_IF_ZERO):
            # What follows may not run, so no later write counts.
            depth = len(path)
        reads, writes = _reads_and_writes(op)
        if reads & waiting:
            return True
        if depth == 0:
            # A loop may run zero times, so only a write outside later loops replaces the value for certain.
            waiting -= writes
    return False


def _values_leave_loop(ops: list[dict[str, Any]], bpos: int, epos: int, live_scalars: set[int],
                       live_bufs: set[int]) -> bool:
    """Say whether something outside a loop uses a scalar or a scratch array that its body computes.

    The batch lowerings compute these values into buffers of their own, one row for each iteration, and leave the
    slot or the buffer of the body as it was. For example `for i in range(n): t = x[i] * 2; y[i] = t` can be
    batched, but not when the function goes on to return `t`.

    Args:
        ops: Tape ops list.
        bpos: Position of the loop's BEGIN marker.
        epos: Position of its END marker.
        live_scalars: Scalar slots that the function returns.
        live_bufs: Buffers that the function returns.

    Returns:
        True when the loop must leave the values of its last iteration behind.
    """
    codes = _replay()._replay
    names: set[tuple[str, int]] = set()
    for op in ops[bpos + 1:epos]:
        if int(op.get("opcode", -1)) != int(codes.OP_SET_ELEM):
            names |= _reads_and_writes(op)[1]
    if names & ({("scalar", slot) for slot in live_scalars} | {("buffer", bid) for bid in live_bufs}):
        return True
    if _read_first(ops[epos + 1:], names):
        return True
    return any(
        _read_first(ops[epos + 1:end] + ops[begin + 1:bpos], names)
        for begin, end in replay_opt._loop_spans(ops) if begin < bpos and epos < end
    )


def lower_loops(ops: list[dict[str, Any]], bufs: list[Any], classes: list[Any],
                live_scalars: set[int] | frozenset[int] = frozenset(),
                live_bufs: set[int] | frozenset[int] = frozenset()) -> list[str]:
    """Apply dependence-proven loop transformations in place.

    Args:
        ops: Tape ops list before loop marker jump indices are finalized; modified in place.
        bufs: Tape buffer metadata list, modified in place with synthesized buffers.
        classes: Classifications for the original loop nodes, aligned with
            the paired markers in tape order.
        live_scalars: Scalar slots that the function returns.
        live_bufs: Buffer IDs that the function returns, or returns views of.

    Returns:
        Names of the transformations applied, in application order.
    """
    replay = _replay()
    pairs = _pair_loops(ops)
    class_by_begin_obj: dict[int, Any] = {}
    for cls in classes:
        class_by_begin_obj[int(cls.begin)] = cls
    applied: list[str] = []
    transformed_spans: list[tuple[int, int]] = []
    for bpos, epos, bop, eop in sorted(pairs, key=lambda item: item[0], reverse=True):
        del eop
        if any(bpos <= ts and te <= epos for ts, te in transformed_spans):
            continue
        cls = class_by_begin_obj.get(bpos)
        if cls is None:
            continue
        if int(bop.get("opcode", -1)) != int(replay._replay.OP_LOOP_BEGIN):
            continue
        target_slot = int(bop.get("dyn_idx", -1))
        start = int(bop.get("m", 0))
        count = int(bop.get("n", 0))
        if count < 2 or [int(s) for s in cls.scope_slots] != [target_slot]:
            continue
        body = ops[bpos + 1:epos]
        rotate_code = int(getattr(replay._replay, "OP_ROTATE", -1))
        if any(int(op.get("opcode", -1)) in (int(replay._replay.OP_LOOP_BEGIN),
                                             int(replay._replay.OP_LOOP_END),
                                             rotate_code)
               for op in body):
            continue
        result: tuple[list[dict[str, Any]], int] | list[dict[str, Any]] | None = None
        kind = ""
        try:
            if cls.kind == dependences.INDEPENDENT and _values_leave_loop(
                    ops, bpos, epos, set(live_scalars), set(live_bufs)):
                # The fused scalar loop leaves every scalar in its slot, as the loop itself does.
                result = _fused_scalar_loop_body(body, bufs, target_slot, start, count)
                kind = FUSED_SCALAR_LOOP
            elif cls.kind == dependences.INDEPENDENT:
                result = _scalar_elementwise_body(body, bufs, target_slot, start, count)
                kind = SCALAR_ELEMENTWISE_BATCH
                if result is None:
                    result = _row_reduction_body(body, bufs, target_slot, start, count)
                    kind = ROW_REDUCTION_BATCH
                if result is None:
                    result = _vector_body(body, bufs, target_slot, start, count)
                    kind = VECTOR_INNER_BATCH
            elif cls.kind in (dependences.RECURRENCE, dependences.STENCIL, dependences.REDUCTION):
                result = _fused_scalar_loop_body(body, bufs, target_slot, start, count)
                kind = FUSED_SCALAR_LOOP
        except ValueError as error:
            pass_on_foreign(error)
            result = None
            kind = ""
        if result is None:
            continue
        if isinstance(result, tuple):
            new_ops, _scratch_count = result
        else:
            new_ops = result
        ops[bpos:epos + 1] = new_ops
        transformed_spans.append((bpos, epos))
        applied.append(kind)
    return applied


def lower_independent_loops(ops: list[dict[str, Any]], bufs: list[Any],
                            classes: list[Any]) -> list[str]:
    """Backward-compatible wrapper for callers asking only for loop lowering.

    Args:
        ops: Tape ops list, modified in place.
        bufs: Tape buffer metadata list, modified in place.
        classes: Loop classifications aligned with the tape markers.

    Returns:
        Names of the transformations applied.
    """
    return lower_loops(ops, bufs, classes)
