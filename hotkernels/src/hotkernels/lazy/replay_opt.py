"""Bit-exact tape optimizer: local CSE, AOT fused-kernel matching, DCE, and scratch reuse."""
from __future__ import annotations

from typing import Any

import numpy as np

from .replay_ir import (
    PARTIAL_WRITE_OPCODES,
    SCRATCH_ALIGN,
    _BufInfo,
    _fused,
    _fused_exec_compiled_cap,
    _fused_table,
    _op_reads_writes,
    _op_writes,
    _replay,
    _root_of,
    _typenum_to_dtype,
)


# Minimum element count for emitting `OP_FUSED_PROGRAM` (matches `_fused.c`'s `SHORTEST_RUN = 32`).
MIN_FUSED_PROGRAM_ELEMS = 32
# Constants mirrored from `_fused.c` so `replay_opt` rejects layouts `exec_program_raw` declines.
FUSED_MOST_DIMENSIONS = 8
FUSED_LONGEST_PERIOD = 8192
FUSED_SHORTEST_ROW = 16
FUSED_SHORTEST_CALL = 2
FUSED_FEWEST_READ = 3
# Stack descriptor limit in `_replay_exec.c`'s `OP_FUSED_PROGRAM` handler (`descs_stack[257]`).
FUSED_MAX_DESCS = 257
# Element byte widths for float64 (`double`) and float32 (`float`).
FUSED_ELEMENT_BYTES = 8
FUSED_ELEMENT_BYTES_F32 = 4


def _is_fusible_float_typenum(typenum: int) -> bool:
    """Return True when `typenum` is `NPY_DOUBLE` or `NPY_FLOAT`."""
    return typenum == _replay.NPY_DOUBLE or typenum == _replay.NPY_FLOAT


def _elem_bytes_for(typenum: int) -> int:
    """Return element size in bytes for `NPY_FLOAT` (4) or `NPY_DOUBLE` (8)."""
    return FUSED_ELEMENT_BYTES_F32 if typenum == _replay.NPY_FLOAT else FUSED_ELEMENT_BYTES


def _active_inexact() -> bool:
    """Return whether inexact clean-room math steps are currently enabled."""
    import sys

    pkg = sys.modules.get("hotkernels")
    if pkg is not None:
        state = getattr(pkg, "_state", None)
        if state is not None and getattr(state, "installed", False) and getattr(state, "inexact", False):
            return True
    from . import fuse

    return bool(getattr(fuse, "_inexact_enabled", False))


def _is_c_contiguous_typed(b: _BufInfo, typenum: int) -> bool:
    """Return True when `b` holds static C-contiguous elements of `typenum`."""
    if b.kind == _replay.BUF_BITMASK or b.len_dyn_idx >= 0 or b.typenum != typenum:
        return False
    if b.contiguous:
        return True
    if not b.shape:
        return True
    expected = _elem_bytes_for(typenum)
    for dim, stride in zip(reversed(b.shape), reversed(b.strides)):
        if dim > 1 and stride != expected:
            return False
        expected *= dim
    return True


def _is_c_contiguous_f64(b: _BufInfo) -> bool:
    """Return True when `b` is a static float64 buffer laid out in C order by flag or strides.

    Args:
        b: Buffer metadata record from the replay tracer.

    Returns:
        True if `b` holds contiguous static float64 elements in C order.
    """
    return _is_c_contiguous_typed(b, _replay.NPY_DOUBLE)


def _is_f64_contig(bufs: list[_BufInfo], bid: int) -> bool:
    """Return True when `bufs[bid]` is a contiguous float64 buffer."""
    if bid < 0 or bid >= len(bufs):
        return False
    return _is_c_contiguous_f64(bufs[bid])


def _is_same_contig_typed(bufs: list[_BufInfo], out_bid: int, in_bids: list[int], typenum: int) -> bool:
    """Return True when `out_bid` and every buffer in `in_bids` are contiguous `typenum` of one shape."""
    if out_bid < 0 or out_bid >= len(bufs) or not _is_c_contiguous_typed(bufs[out_bid], typenum):
        return False
    shape = bufs[out_bid].shape
    return all(
        0 <= bid < len(bufs) and _is_c_contiguous_typed(bufs[bid], typenum) and bufs[bid].shape == shape
        for bid in in_bids
    )


def _fused_program_layout_ok(
    bufs: list[_BufInfo],
    out_b: int,
    array_bufs: list[int],
    scalar_kinds: list[int],
    scalar_slots: list[int],
    step_count: int,
    first_step_arity: int,
) -> bool:
    """Return True when `_fused.c:exec_program_raw` accepts the operand and output layouts.

    Mirrors `walk_order_raw`, `read_array_raw`, trailing axis collapsing, and the
    short-run/stepped decline checks so ineligible programs stay as individual
    `_replay` ops instead of hitting `runtime_fallback` on every call.

    Args:
        bufs: Tape buffer metadata list.
        out_b: Index of the output buffer in `bufs`.
        array_bufs: Buffer indices for array operands passed to the fused program.
        scalar_kinds: Per-scalar kind tags (`0` const, `1` scalar slot, `2` array scalar).
        scalar_slots: Per-scalar slot or buffer indices matching `scalar_kinds`.
        step_count: Number of fused kernel steps in the program.
        first_step_arity: Total `vectors + scalars` arity of step 0.

    Returns:
        True when `_fused.c` can execute the program without a layout decline.
    """
    total_descs = len(array_bufs) + 1 + len(scalar_kinds)
    if total_descs > FUSED_MAX_DESCS:
        return False
    out_info = bufs[out_b]
    elem_bytes = _elem_bytes_for(out_info.typenum)
    dimensions = len(out_info.shape)
    if not (1 <= dimensions <= FUSED_MOST_DIMENSIONS):
        return False
    out_dims = out_info.shape
    out_strides = out_info.strides
    if any(d <= 0 for d in out_dims):
        return False

    # Mirror `walk_order_raw`.
    order = list(range(dimensions))
    walk_shape = list(out_dims)
    rises = False
    previous = (1 << 63) - 1
    for axis in range(dimensions):
        if walk_shape[axis] != 1:
            stride = out_strides[axis]
            if stride > previous:
                rises = True
            previous = stride
    is_sorted = rises
    if is_sorted:
        for axis in range(dimensions):
            if walk_shape[axis] == 1 or out_strides[axis] <= 0:
                return False
        for place in range(1, dimensions):
            axis = order[place]
            at = place
            stride = out_strides[axis]
            while at > 0 and out_strides[order[at - 1]] < stride:
                order[at] = order[at - 1]
                at -= 1
            order[at] = axis
        walk_shape = [out_dims[order[axis]] for axis in range(dimensions)]

    def _read_array_strides(info: _BufInfo, vector: bool) -> tuple[list[int], bool] | None:
        """Mirror `read_array_raw` and return `(r_strides, stepped)` or None if declined."""
        own = len(info.shape)
        if own > dimensions:
            return None
        r_strides = [0] * dimensions
        prev = (1 << 63) - 1
        same = 0
        for axis in range(dimensions):
            theirs = order[axis] - (dimensions - own)
            length = 1 if theirs < 0 else info.shape[theirs]
            if length == 1:
                r_strides[axis] = 0
                same += 1
                continue
            if length != walk_shape[axis]:
                return None
            st = info.strides[theirs]
            if st <= 0 or st > prev:
                return None
            if is_sorted and axis > 0 and st == prev and order[axis - 1] > order[axis]:
                return None
            prev = st
            r_strides[axis] = st
        if is_sorted and 0 < same < dimensions:
            return None
        inner = r_strides[dimensions - 1]
        if vector:
            is_stepped = inner != elem_bytes and inner != 0 and walk_shape[dimensions - 1] != 1
            return r_strides, is_stepped
        if inner != 0:
            return None
        return r_strides, False

    out_read = _read_array_strides(out_info, True)
    if out_read is None:
        return False
    target_strides, target_stepped = out_read

    arr_strides_list: list[list[int]] = []
    any_stepped = target_stepped
    for ab in array_bufs:
        ar = _read_array_strides(bufs[ab], True)
        if ar is None:
            return False
        arr_strides_list.append(ar[0])
        if ar[1]:
            any_stepped = True

    scalar_arr_strides: list[list[int]] = []
    for kind, slot in zip(scalar_kinds, scalar_slots):
        if kind == 2:
            sr = _read_array_strides(bufs[slot], False)
            if sr is None:
                return False
            scalar_arr_strides.append(sr[0])

    # Mirror trailing joined-axis collapsing (`outer`, `run`, `period`, `valued`).
    n_arrays = len(array_bufs)
    outer = dimensions - 1
    run = walk_shape[outer]
    period = [0] * n_arrays
    valued = False
    for place in range(n_arrays):
        if arr_strides_list[place][outer] == 0 and walk_shape[outer] != 1:
            period[place] = 1
            valued = True

    while outer > 0:
        axis = outer - 1
        joined = True
        repeats = [0] * n_arrays
        if walk_shape[axis] != 1:
            joined = target_strides[axis] == run * elem_bytes
            for place in range(n_arrays):
                if not joined:
                    break
                if period[place]:
                    joined = arr_strides_list[place][axis] == 0
                elif arr_strides_list[place][axis] != run * elem_bytes:
                    if arr_strides_list[place][axis] == 0 and run <= FUSED_LONGEST_PERIOD:
                        repeats[place] = run
                    else:
                        joined = False
            for s_strides in scalar_arr_strides:
                if not joined:
                    break
                joined = s_strides[axis] == 0
        if not joined:
            break
        for place in range(n_arrays):
            if repeats[place]:
                period[place] = repeats[place]
        run *= walk_shape[axis]
        outer = axis

    all_scalars_const = all(all(st == 0 for st in s_strides) for s_strides in scalar_arr_strides)
    if any_stepped:
        if not all_scalars_const:
            return False
        if walk_shape[-1] < MIN_FUSED_PROGRAM_ELEMS:
            return False
    else:
        slight = step_count == 1 and outer > 0 and first_step_arity < FUSED_FEWEST_READ
        short_row = run < FUSED_SHORTEST_ROW and (step_count > 1 or slight)
        short_call = run < FUSED_SHORTEST_CALL and outer > 0
        if short_row or short_call:
            if not (valued and step_count > 1 and all_scalars_const):
                return False
        if run < MIN_FUSED_PROGRAM_ELEMS and walk_shape[-1] < MIN_FUSED_PROGRAM_ELEMS:
            return False
    return True


def _is_float_buf(bufs: list[_BufInfo], bid: int, typenum: int | None = None) -> bool:
    """Return True when `bufs[bid]` is a static float64/float32 buffer with rank 1..8 and non-zero size."""
    if bid < 0 or bid >= len(bufs):
        return False
    b = bufs[bid]
    if b.kind == _replay.BUF_BITMASK or b.len_dyn_idx >= 0:
        return False
    if typenum is None:
        if not _is_fusible_float_typenum(b.typenum):
            return False
    elif b.typenum != typenum:
        return False
    if not (1 <= len(b.shape) <= 8):
        return False
    return all(d > 0 for d in b.shape)


def _is_f64_buf(bufs: list[_BufInfo], bid: int) -> bool:
    """Return True when `bufs[bid]` is a float64 buffer with rank 1..8 and non-zero size."""
    return _is_float_buf(bufs, bid, _replay.NPY_DOUBLE)


def _is_f64_same_contig(bufs: list[_BufInfo], out_bid: int, in_bids: list[int]) -> bool:
    """Return True when `out_bid` and every buffer in `in_bids` are contiguous float64 of one shape."""
    return _is_same_contig_typed(bufs, out_bid, in_bids, _replay.NPY_DOUBLE)


def _is_elementwise_fusable(op: dict[str, Any], bufs: list[_BufInfo], fuse: Any, inexact: bool = False) -> bool:
    """Return True when `op` can participate in a float64 or float32 `fuse.py` elementwise DAG."""
    oc = op["opcode"]
    if oc == _replay.OP_UFUNC_UNARY:
        out_b = op["out"]
        in_b = op["in_bufs"][0]
        if not _is_float_buf(bufs, out_b):
            return False
        tn = bufs[out_b].typenum
        if not _is_float_buf(bufs, in_b, tn):
            return False
        uf = op.get("ufunc")
        if uf in fuse.UNARY:
            return True
        if tn == _replay.NPY_DOUBLE and uf in fuse.SCALED:
            return True
        if inexact:
            if tn == _replay.NPY_DOUBLE and uf in fuse.INEXACT_UNARY_F64:
                return True
            if tn == _replay.NPY_FLOAT and uf in fuse.INEXACT_UNARY_F32:
                return True
        return False
    if oc == _replay.OP_UFUNC_BINARY:
        uf = op.get("ufunc")
        out_b = op["out"]
        sub = op.get("subop")
        in_bufs = op.get("in_bufs", ())
        if uf in fuse.COMPARISONS:
            if not (0 <= out_b < len(bufs) and bufs[out_b].typenum == _replay.NPY_BOOL
                    and bufs[out_b].kind != _replay.BUF_BITMASK and bufs[out_b].len_dyn_idx < 0):
                return False
            tn = _replay.NPY_DOUBLE
        else:
            if not _is_float_buf(bufs, out_b):
                return False
            tn = bufs[out_b].typenum
            is_pow = uf is np.power
            is_rem = uf is np.remainder
            if uf not in fuse.ARITHMETIC:
                if is_pow:
                    if sub == _replay.BCAST_SCALAR_R or (len(in_bufs) >= 2 and in_bufs[1] < 0):
                        k, _s, cv = _scalar_desc_of(op, 1)
                        c_tn = op.get("c1_typenum", tn)
                        is_bool_c = c_tn == _replay.NPY_BOOL
                        if k == 0 and not is_bool_c and cv in fuse.SQUARE_EXPONENTS:
                            pass
                        elif inexact and tn == _replay.NPY_DOUBLE:
                            if k == 0 and (is_bool_c or cv in fuse.POW_EXACT_EXPONENTS):
                                return False
                        else:
                            return False
                    elif not (inexact and tn == _replay.NPY_DOUBLE):
                        return False
                elif is_rem:
                    if sub == _replay.BCAST_SCALAR_R or (len(in_bufs) >= 2 and in_bufs[1] < 0):
                        k, _s, cv = _scalar_desc_of(op, 1)
                        c_tn = op.get("c1_typenum", tn)
                        if k != 0 or c_tn == _replay.NPY_BOOL or cv not in fuse.MOD_ONE_DIVISORS:
                            return False
                    else:
                        return False
                elif inexact:
                    if tn == _replay.NPY_DOUBLE and uf in fuse.INEXACT_BINARY_F64:
                        pass
                    elif tn == _replay.NPY_FLOAT and uf in fuse.INEXACT_BINARY_F32:
                        pass
                    else:
                        return False
                else:
                    return False
        if sub == _replay.BCAST_SCALAR_L:
            return len(in_bufs) >= 2 and _is_float_buf(bufs, in_bufs[1], tn)
        if sub == _replay.BCAST_SCALAR_R:
            return len(in_bufs) >= 1 and _is_float_buf(bufs, in_bufs[0], tn)
        if len(in_bufs) < 2:
            return False
        b0, b1 = in_bufs[0], in_bufs[1]
        if b0 < 0 and b1 >= 0:
            return _is_float_buf(bufs, b1, tn)
        if b1 < 0 and b0 >= 0:
            return _is_float_buf(bufs, b0, tn)
        return _is_float_buf(bufs, b0, tn) and _is_float_buf(bufs, b1, tn)
    if oc == _replay.OP_WHERE:
        in_bufs = op.get("in_bufs", ())
        if len(in_bufs) < 3 or not _is_f64_buf(bufs, op["out"]):
            return False
        cond_b, x_b, y_b = in_bufs[0], in_bufs[1], in_bufs[2]
        if not (0 <= cond_b < len(bufs) and bufs[cond_b].typenum == _replay.NPY_BOOL
                and bufs[cond_b].kind != _replay.BUF_BITMASK and bufs[cond_b].len_dyn_idx < 0):
            return False
        if x_b >= 0 and not _is_f64_buf(bufs, x_b):
            return False
        if y_b >= 0 and not _is_f64_buf(bufs, y_b):
            return False
        return True
    return False


def _scalar_desc_of(op: dict[str, Any], side: int) -> tuple[int, int, float]:
    """Return `(kind, slot, const)` for a scalar operand (`kind`: 0=const, 1=scalar_slot)."""
    sid = op.get(f"in_scalar{side}")
    if isinstance(sid, int) and sid >= 0:
        return (1, sid, 0.0)
    val = op.get(f"c{side}v")
    if val is not None:
        if isinstance(val, (bytes, bytearray)):
            tn = op.get(f"c{side}_typenum", _replay.NPY_DOUBLE)
            return (0, -1, float(np.frombuffer(val, dtype=_typenum_to_dtype(int(tn)), count=1)[0]))
        return (0, -1, float(val))
    return (0, -1, float(op.get(f"c{side}", 0.0)))


def _fuse_elementwise_dags(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
    side_effect_roots: set[int],
    view_parents: set[int],
    read_counts: dict[int, int],
    write_counts: dict[int, int],
    allow_short_runs: bool = False,
) -> list[dict[str, Any]]:
    """Fuse float64 elementwise DAGs inside straight-line segments via `fuse.plan_for_outer`.

    Single-kernel small contiguous groups emit `OP_FUSED_ELEM` directly; multi-kernel
    or strided/large groups compile via `_fused.compile_program` and emit `OP_FUSED_PROGRAM`.

    Args:
        ops: Straight-line or segmented tape ops list.
        bufs: Tape buffer metadata list (extended in place if copy-out scratch is needed).
        output_buf_ids: Returned buffer IDs.
        side_effect_roots: Mutated `BUF_INPUT` roots.
        view_parents: Buffer IDs referenced as parent of a `BUF_VIEW`.
        read_counts: Total read counts per buffer ID across the enclosing tape.
        write_counts: Total write counts per buffer ID across the enclosing tape.
        allow_short_runs: When True (used only inside validated temporal-stencil
            lowering), compile short-row (`< 32`) programs into `OP_FUSED_PROGRAM`
            without emitting `OP_FUSED_ELEM` or enforcing `MIN_FUSED_PROGRAM_ELEMS`.

    Returns:
        Updated list of tape ops with eligible DAGs fused.
    """
    fused = _fused_table()
    exec_cap = _fused_exec_compiled_cap()
    if _fused is None or exec_cap is None or not fused or not hasattr(_fused, "compile_program"):
        return ops

    from . import fuse, rules

    inexact = _active_inexact()
    if hasattr(_fused, "set_inexact"):
        _fused.set_inexact(inexact)

    # Fast check: skip importing/running planner if no eligible op exists.
    if not any(_is_elementwise_fusable(op, bufs, fuse, inexact=inexact) for op in ops):
        return ops

    out_ops: list[dict[str, Any]] = []
    n_ops = len(ops)
    seg_start = 0
    barriers = (
        _replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_SET_DYN_CONST,
        _replay.OP_ROTATE, _replay.OP_LOOP_BREAK_IF_ZERO,
    )

    def _c_strides(shape: tuple[int, ...], itemsize: int = 8) -> tuple[int, ...]:
        """Compute C-contiguous byte strides for a shape."""
        strides = [0] * len(shape)
        acc = itemsize
        for axis in range(len(shape) - 1, -1, -1):
            strides[axis] = acc
            acc *= shape[axis]
        return tuple(strides)

    def _leaf_layout_key(bid: int) -> tuple[Any, ...]:
        """Compute a canonical view-identity key for deduplicating identical leaf views."""
        total_off = 0
        dyn_terms: dict[int, int] = {}
        cur = bid
        seen: set[int] = set()
        while 0 <= cur < len(bufs) and bufs[cur].parent >= 0 and cur not in seen:
            seen.add(cur)
            info = bufs[cur]
            total_off += info.offset
            for slot, coeff in info.dyn_terms:
                if coeff:
                    dyn_terms[slot] = dyn_terms.get(slot, 0) + coeff
            cur = info.parent
        b = bufs[bid]
        dyn_key = tuple(sorted((s, c) for s, c in dyn_terms.items() if c))
        return (cur, total_off, dyn_key, b.typenum, b.shape, b.strides)

    def _safe_inplace_overlap(out_bid: int, leaf_bids: list[int]) -> bool:
        """Return True if `out_bid` either avoids aliasing `leaf_bids` or matches identically."""
        out_root = _root_of(bufs, out_bid)
        ob = bufs[out_bid]
        for lb in leaf_bids:
            if _root_of(bufs, lb) != out_root:
                continue
            ab = bufs[lb]
            if (lb != out_bid or ab.shape != ob.shape or ab.strides != ob.strides
                    or ab.offset != ob.offset):
                return False
        return True

    def _process_segment(seg: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run `fuse.plan_for_outer` greedily over candidate roots in one straight-line segment."""
        if not seg:
            return seg
        # Map buffer id -> (index in seg, op) for single-write scratch intermediates in this segment.
        def_pos: dict[int, int] = {}
        const_floats: set[float] = set()
        for idx, op in enumerate(seg):
            if _is_elementwise_fusable(op, bufs, fuse, inexact=inexact):
                for side in (0, 1, 2):
                    if f"in_scalar{side}" in op or f"c{side}" in op or f"c{side}v" in op:
                        k, _s, cv = _scalar_desc_of(op, side)
                        if k == 0:
                            const_floats.add(cv)
            _, w = _op_reads_writes(op)
            if w is not None and _is_elementwise_fusable(op, bufs, fuse, inexact=inexact):
                def_pos[w] = idx
            elif w is not None:
                def_pos.pop(w, None)

        # Build reverse map for unique placeholder floats representing dynamic TracedScalar slots.
        dyn_placeholder: dict[int, float] = {}
        placeholder_to_desc: dict[float, tuple[int, int, float]] = {}

        def _alloc_placeholder(slot: int) -> float:
            """Return a finite positive non-special float uniquely identifying scalar `slot`."""
            if slot in dyn_placeholder:
                return dyn_placeholder[slot]
            cand = 137029.0 + slot * 17.3125
            while cand in const_floats or cand in placeholder_to_desc:
                cand += 31.125
            dyn_placeholder[slot] = cand
            placeholder_to_desc[cand] = (1, slot, 0.0)
            return cand

        def _can_inline(bid: int, consumer_idx: int) -> bool:
            """Return True when `bid` is a single-write, single-read same-shape scratch op safe to inline."""
            if bid not in def_pos:
                return False
            p = def_pos[bid]
            if p >= consumer_idx:
                return False
            consumer_op = seg[consumer_idx]
            consumer_out = consumer_op["out"]
            if bufs[bid].shape != bufs[consumer_out].shape:
                return False
            if consumer_op["opcode"] == _replay.OP_WHERE and consumer_op.get("in_bufs", (None,))[0] == bid:
                if bufs[bid].typenum != _replay.NPY_BOOL:
                    return False
            elif bufs[bid].typenum != bufs[consumer_out].typenum and bufs[consumer_out].typenum != _replay.NPY_BOOL:
                return False
            if (bid in output_buf_ids or bid in view_parents
                    or bufs[bid].mutated or bufs[bid].kind != _replay.BUF_SCRATCH
                    or write_counts.get(bid, 0) != 1 or read_counts.get(bid, 0) != 1):
                return False
            return True

        consumed: set[int] = set()
        replacements: dict[int, list[dict[str, Any]]] = {}

        # Walk backwards from potential root ops to build maximal fusable DAGs.
        for root_idx in range(len(seg) - 1, -1, -1):
            if root_idx in consumed:
                continue
            root_op = seg[root_idx]
            trailing_copy = False
            copy_src_b = -1
            copy_dst_b = -1
            dag_root_idx = root_idx
            if root_op["opcode"] == _replay.OP_COPY:
                in_b = root_op.get("in_bufs", ())
                if len(in_b) != 1:
                    continue
                copy_src_b = in_b[0]
                copy_dst_b = root_op["out"]
                if (not _can_inline(copy_src_b, root_idx)
                        or def_pos[copy_src_b] in consumed
                        or not _is_float_buf(bufs, copy_src_b)
                        or not _is_float_buf(bufs, copy_dst_b, bufs[copy_src_b].typenum)
                        or bufs[copy_src_b].shape != bufs[copy_dst_b].shape):
                    continue
                trailing_copy = True
                dag_root_idx = def_pos[copy_src_b]
                out_b = copy_dst_b
            elif _is_elementwise_fusable(root_op, bufs, fuse, inexact=inexact):
                out_b = root_op["out"]
                if not _is_fusible_float_typenum(bufs[out_b].typenum):
                    continue
            else:
                continue

            todo: list[Any] = []
            node_to_op_idx: dict[int, int] = {}
            leaf_bufs: dict[int, int] = {}
            leaf_by_key: dict[tuple[Any, ...], Any] = {}
            leaf_first_use: dict[int, int] = {}
            op_idx_to_node: dict[int, Any] = {}
            counter = [0]

            def _make_leaf(bid: int, use_idx: int) -> Any:
                """Create (or reuse) a `fuse.Node` leaf placeholder for tape buffer `bid`."""
                root = _root_of(bufs, bid)
                prev_use = leaf_first_use.get(root)
                if prev_use is None or use_idx < prev_use:
                    leaf_first_use[root] = use_idx
                key = _leaf_layout_key(bid)
                existing = leaf_by_key.get(key)
                if existing is not None:
                    return existing
                counter[0] += 1
                dtype = _typenum_to_dtype(bufs[bid].typenum)
                node = fuse.Node(counter[0], "array", None, (), {}, bufs[bid].shape, dtype, value=None)
                leaf_bufs[id(node)] = bid
                leaf_by_key[key] = node
                return node

            def _build_node(idx: int) -> Any:
                """Recursively build a `fuse.Node` for `seg[idx]` and inline eligible producers."""
                if idx in op_idx_to_node:
                    return op_idx_to_node[idx]
                op = seg[idx]
                oc = op["opcode"]
                shape = bufs[op["out"]].shape
                dtype = _typenum_to_dtype(bufs[op["out"]].typenum)
                args: list[Any] = []
                if oc == _replay.OP_UFUNC_UNARY:
                    in_b = op["in_bufs"][0]
                    if _can_inline(in_b, idx) and def_pos[in_b] not in consumed:
                        args.append(_build_node(def_pos[in_b]))
                    else:
                        args.append(_make_leaf(in_b, idx))
                    call_op = op["ufunc"]
                elif oc == _replay.OP_UFUNC_BINARY:
                    sub = op.get("subop")
                    in_bufs = op["in_bufs"]
                    if sub == _replay.BCAST_SCALAR_L or in_bufs[0] < 0:
                        k, s, cv = _scalar_desc_of(op, 0)
                        args.append(_alloc_placeholder(s) if k == 1 else cv)
                        in_b = in_bufs[1]
                        if _can_inline(in_b, idx) and def_pos[in_b] not in consumed:
                            args.append(_build_node(def_pos[in_b]))
                        else:
                            args.append(_make_leaf(in_b, idx))
                    elif sub == _replay.BCAST_SCALAR_R or in_bufs[1] < 0:
                        in_b = in_bufs[0]
                        if _can_inline(in_b, idx) and def_pos[in_b] not in consumed:
                            args.append(_build_node(def_pos[in_b]))
                        else:
                            args.append(_make_leaf(in_b, idx))
                        k, s, cv = _scalar_desc_of(op, 1)
                        args.append(_alloc_placeholder(s) if k == 1 else cv)
                    else:
                        for b in in_bufs[:2]:
                            if _can_inline(b, idx) and def_pos[b] not in consumed:
                                args.append(_build_node(def_pos[b]))
                            else:
                                args.append(_make_leaf(b, idx))
                    call_op = op["ufunc"]
                else:
                    # OP_WHERE
                    cond_b, x_b, y_b = op["in_bufs"][:3]
                    if _can_inline(cond_b, idx) and def_pos[cond_b] not in consumed:
                        args.append(_build_node(def_pos[cond_b]))
                    else:
                        args.append(_make_leaf(cond_b, idx))
                    for side, b in ((0, x_b), (1, y_b)):
                        if b < 0:
                            k, s, cv = _scalar_desc_of(op, side)
                            args.append(_alloc_placeholder(s) if k == 1 else cv)
                        elif _can_inline(b, idx) and def_pos[b] not in consumed:
                            args.append(_build_node(def_pos[b]))
                        else:
                            args.append(_make_leaf(b, idx))
                    call_op = np.where
                counter[0] += 1
                node = fuse.Node(
                    counter[0], call_op.__name__, call_op, tuple(args), {}, shape, dtype,
                    kind=rules.ELEMENTWISE,
                )
                op_idx_to_node[idx] = node
                node_to_op_idx[node.number] = idx
                todo.append(node)
                return node

            _build_node(dag_root_idx)
            # Only fuse multi-op DAGs, trailing copies of elementwise ops, `maximum(s, v)`,
            # or large/non-contiguous single ops.
            dag_root_op = seg[dag_root_idx]
            nelems_est = int(np.prod(bufs[out_b].shape)) if bufs[out_b].shape else 1
            is_large_or_strided = (
                nelems_est > fuse.BLOCK_ELEMENTS
                or not bufs[out_b].contiguous
                or any(not bufs[b].contiguous for b in leaf_bufs.values())
            )
            if (
                not allow_short_runs
                and len(todo) < 2
                and not trailing_copy
                and not is_large_or_strided
                and not (
                    dag_root_op["opcode"] == _replay.OP_UFUNC_BINARY
                    and dag_root_op.get("ufunc") is np.maximum
                    and dag_root_op.get("subop") in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
                )
            ):
                continue

            # Ensure no intervening op between min(dag) and root_idx writes to any leaf root or out_b.
            dag_indices = set(op_idx_to_node.keys())
            if trailing_copy:
                dag_indices.add(root_idx)
            op_idx_to_node.clear()
            todo.reverse()
            min_idx = min(dag_indices)
            leaf_id_list = list(leaf_bufs.values())
            need_copy_out = False
            if not _safe_inplace_overlap(out_b, leaf_id_list):
                if trailing_copy:
                    # Keep the original scratch buffer + OP_COPY instead of overwriting aliased dst.
                    out_b = copy_src_b
                    need_copy_out = True
                else:
                    need_copy_out = True
            blocked = False
            for mid in range(min_idx, root_idx):
                if mid in dag_indices:
                    continue
                for w in _op_writes(seg[mid]):
                    wr = _root_of(bufs, w)
                    if wr in leaf_first_use and mid > leaf_first_use[wr]:
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue

            planned = fuse.plan_for_outer(todo, inexact=inexact)
            if planned is None or len(planned.groups) != 1:
                continue
            root_node = todo[0]
            group = planned.groups.get(root_node.number)
            if group is None or group.kernel is not None or group.result in fuse.REDUCTIONS or not group.steps:
                continue
            covered = set(planned.inner) | {root_node.number}
            if any(node.number not in covered for node in todo):
                continue

            array_bufs: list[int] = []
            scalar_kinds: list[int] = []
            scalar_slots: list[int] = []
            scalar_consts: list[float] = []
            ok = True
            for place, src in enumerate(group.sources):
                if place < group.arrays:
                    if type(src) is not fuse.Node or id(src) not in leaf_bufs:
                        ok = False
                        break
                    array_bufs.append(leaf_bufs[id(src)])
                else:
                    if type(src) is fuse.Node and id(src) in leaf_bufs:
                        scalar_kinds.append(2)
                        scalar_slots.append(leaf_bufs[id(src)])
                        scalar_consts.append(0.0)
                    elif isinstance(src, (int, float)):
                        fv = float(src)
                        if fv in placeholder_to_desc:
                            k, s, cv = placeholder_to_desc[fv]
                            scalar_kinds.append(k)
                            scalar_slots.append(s)
                            scalar_consts.append(cv)
                        else:
                            scalar_kinds.append(0)
                            scalar_slots.append(-1)
                            scalar_consts.append(fv)
                    else:
                        ok = False
                        break
            if not ok:
                continue

            out_tn = bufs[out_b].typenum
            out_is_f32 = out_tn == _replay.NPY_FLOAT
            nelems = int(np.prod(bufs[out_b].shape)) if bufs[out_b].shape else 1
            # Small single-kernel contiguous fast path: invoke exact kernel directly via OP_FUSED_ELEM.
            if (not allow_short_runs
                    and not need_copy_out
                    and len(group.steps) == 1
                    and nelems <= fuse.BLOCK_ELEMENTS
                    and len(array_bufs) <= 4
                    and len(scalar_kinds) <= 2
                    and not any(k == 2 for k in scalar_kinds)
                    and _is_same_contig_typed(bufs, out_b, array_bufs, out_tn)):
                step = group.steps[0]
                k_ref = step[0]
                fused_meta = _fused.kernels()
                kname = fused_meta[k_ref][0] if isinstance(k_ref, int) and 0 <= k_ref < len(fused_meta) else k_ref
                if isinstance(kname, str) and kname in fused:
                    cap, n_vecs, n_scals, _reduces, k_is_f32, k_is_inexact = fused[kname]
                    read_idxs = step[2 : 2 + n_vecs]
                    scal_idxs = step[2 + n_vecs : 2 + n_vecs + n_scals]
                    if (not k_is_inexact
                            and bool(k_is_f32) == out_is_f32
                            and n_vecs == len(array_bufs)
                            and n_scals == len(scalar_kinds)
                            and all(0 <= ri < len(array_bufs) for ri in read_idxs)
                            and all(0 <= si < len(scalar_kinds) for si in scal_idxs)):
                        new_op: dict[str, Any] = {
                            "opcode": _replay.OP_FUSED_ELEM,
                            "fused_cap": cap,
                            "n_vecs": n_vecs,
                            "n_scalars": n_scals,
                            "in_bufs": tuple(array_bufs[ri] for ri in read_idxs),
                            "out": out_b,
                            "n": nelems,
                        }
                        for pos, si in enumerate(scal_idxs):
                            if scalar_kinds[si] == 1:
                                new_op[f"in_scalar{pos}"] = scalar_slots[si]
                            else:
                                new_op[f"c{pos}"] = scalar_consts[si]
                        replacements[root_idx] = [new_op]
                        consumed.update(dag_indices - {root_idx})
                        continue

            # Mirror `_fused.c:exec_program_raw` layout and short-run gates before compiling.
            target_check_b = out_b
            step0 = group.steps[0]
            first_step_arity = max(0, len(step0) - 2)
            if allow_short_runs:
                total_descs = len(array_bufs) + 1 + len(scalar_kinds)
                out_shape = bufs[target_check_b].shape
                if (
                    total_descs > FUSED_MAX_DESCS
                    or not (1 <= len(out_shape) <= FUSED_MOST_DIMENSIONS)
                    or any(d <= 0 for d in out_shape)
                ):
                    continue
            elif not _fused_program_layout_ok(
                bufs,
                target_check_b,
                array_bufs,
                scalar_kinds,
                scalar_slots,
                len(group.steps),
                first_step_arity,
            ):
                continue
            try:
                prog_cap = _fused.compile_program(group.steps, group.arrays, len(scalar_kinds))
            except Exception:  # noqa: BLE001 - fall back to unfused ops if compile_program declines
                continue
            target_b = out_b
            emitted: list[dict[str, Any]] = []
            copy_dst_final = copy_dst_b if trailing_copy else out_b
            if need_copy_out and not trailing_copy:
                # Shifted-alias in-place root op: write to fresh contiguous scratch, then OP_COPY back.
                shape = bufs[out_b].shape
                tmp_b = len(bufs)
                bufs.append(_BufInfo(
                    kind=_replay.BUF_SCRATCH,
                    typenum=out_tn,
                    shape=shape,
                    strides=_c_strides(shape, _elem_bytes_for(out_tn)),
                    contiguous=True,
                ))
                target_b = tmp_b
            scalar_arr_bufs = tuple(slot for k, slot in zip(scalar_kinds, scalar_slots) if k == 2)
            prog_op = {
                "opcode": _replay.OP_FUSED_PROGRAM,
                "in_bufs": tuple(array_bufs) + scalar_arr_bufs,
                "out": target_b,
                "fused_prog": {
                    "prog_cap": prog_cap,
                    "exec_cap": exec_cap,
                    "array_bufs": tuple(array_bufs),
                    "scalar_kinds": tuple(scalar_kinds),
                    "scalar_slots": tuple(scalar_slots),
                    "scalar_consts": tuple(scalar_consts),
                    "block": fuse.BLOCK_ELEMENTS,
                },
            }
            emitted.append(prog_op)
            if need_copy_out:
                emitted.append({
                    "opcode": _replay.OP_COPY,
                    "in_bufs": (target_b,),
                    "out": copy_dst_final,
                })
            replacements[root_idx] = emitted
            consumed.update(dag_indices - {root_idx})

        out_seg: list[dict[str, Any]] = []
        for idx, op in enumerate(seg):
            if idx in consumed:
                continue
            if idx in replacements:
                out_seg.extend(replacements[idx])
            else:
                out_seg.append(op)
        return out_seg

    for idx in range(n_ops):
        if ops[idx]["opcode"] in barriers:
            out_ops.extend(_process_segment(ops[seg_start:idx]))
            out_ops.append(ops[idx])
            seg_start = idx + 1
    out_ops.extend(_process_segment(ops[seg_start:]))
    return out_ops


def _loop_spans(ops: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return `(begin_idx, end_idx)` pairs for all loops, sorted innermost-first.

    Args:
        ops: Tape instruction list.

    Returns:
        List of `(begin_pos, end_pos)` spans ordered by ascending span length.
    """
    stack: list[int] = []
    spans: list[tuple[int, int]] = []
    for idx, op in enumerate(ops):
        oc = op["opcode"]
        if oc == _replay.OP_LOOP_BEGIN:
            stack.append(idx)
        elif oc == _replay.OP_LOOP_END and stack:
            begin_pos = stack.pop()
            spans.append((begin_pos, idx))
    spans.sort(key=lambda pair: pair[1] - pair[0])
    return spans


def _resolve_remap(remap: dict[int, int], bid: int) -> int:
    """Follow a buffer remap mapping transitively to its canonical buffer ID.

    Args:
        remap: Mapping from replaced buffer ID to canonical buffer ID.
        bid: Buffer ID to resolve.

    Returns:
        Canonical buffer ID.
    """
    seen: set[int] = set()
    while bid in remap and bid not in seen:
        seen.add(bid)
        bid = remap[bid]
    return bid


def _remap_op_bufs(op: dict[str, Any], remap: dict[int, int], remap_writes: bool = False) -> None:
    """Rewrite buffer IDs in an instruction dictionary according to `remap`.

    Args:
        op: Tape instruction dictionary (modified in place).
        remap: Buffer ID replacement mapping.
        remap_writes: Whether destination buffer IDs (`out` / `FLAP_STORE`) should also be remapped.
    """
    if "in_bufs" in op:
        op["in_bufs"] = tuple(_resolve_remap(remap, b) if b >= 0 else b for b in op["in_bufs"])
    if remap_writes:
        _, written = _op_reads_writes(op)
        if written is not None and written in remap:
            op["out"] = _resolve_remap(remap, written)
    if op["opcode"] == _replay.OP_FUSED_PROGRAM:
        fp = op.get("fused_prog")
        if fp is not None:
            if "array_bufs" in fp:
                fp["array_bufs"] = tuple(_resolve_remap(remap, b) if b >= 0 else b for b in fp["array_bufs"])
            if "scalar_kinds" in fp and "scalar_slots" in fp:
                fp["scalar_slots"] = tuple(
                    _resolve_remap(remap, s) if (k == 2 and s >= 0) else s
                    for k, s in zip(fp["scalar_kinds"], fp["scalar_slots"])
                )
    if op["opcode"] == _replay.OP_ROTATE:
        if "from_bufs" in op:
            op["from_bufs"] = tuple(_resolve_remap(remap, b) if b >= 0 else b for b in op["from_bufs"])
        if "to_bufs" in op:
            op["to_bufs"] = tuple(_resolve_remap(remap, b) if b >= 0 else b for b in op["to_bufs"])
    if op["opcode"] == _replay.OP_FUSED_SCALAR_LOOP:
        flap = op.get("flap", {})
        for step in flap.get("steps", ()):
            kind = int(step.get("kind", -1))
            if kind == _replay.FLAP_LOAD or (remap_writes and kind == _replay.FLAP_STORE):
                bid = step.get("buf")
                if isinstance(bid, int) and bid >= 0 and bid in remap:
                    step["buf"] = _resolve_remap(remap, bid)
    if op["opcode"] == _replay.OP_TEMPORAL_STENCIL:
        ts = op.get("temporal_stencil", {})
        for cs in ts.get("consts", ()):
            bid = cs.get("buf_id", -1)
            if isinstance(bid, int) and bid >= 0 and bid in remap:
                cs["buf_id"] = _resolve_remap(remap, bid)
        for step in ts.get("steps", ()):
            kinds = step.get("scalar_kinds", ())
            slots = step.get("scalar_slots", ())
            if kinds and slots:
                step["scalar_slots"] = tuple(
                    _resolve_remap(remap, s) if (k == 2 and s >= 0) else s
                    for k, s in zip(kinds, slots)
                )
        if remap_writes:
            for st in ts.get("states", ()):
                for key in ("buf_id", "ping_buf_id"):
                    bid = st.get(key, -1)
                    if isinstance(bid, int) and bid >= 0 and bid in remap:
                        st[key] = _resolve_remap(remap, bid)
            rpb = ts.get("rotate_ping_buf", -1)
            if isinstance(rpb, int) and rpb >= 0 and rpb in remap:
                ts["rotate_ping_buf"] = _resolve_remap(remap, rpb)


_BM_CMP_MAP: dict[Any, int] = (
    {
        np.greater: _replay.BM_CMP_GT,
        np.greater_equal: _replay.BM_CMP_GE,
        np.less: _replay.BM_CMP_LT,
        np.less_equal: _replay.BM_CMP_LE,
        np.equal: _replay.BM_CMP_EQ,
        np.not_equal: _replay.BM_CMP_NE,
    }
    if _replay is not None
    else {}
)

_BM_CMP_FLIP: dict[int, int] = (
    {
        _replay.BM_CMP_GT: _replay.BM_CMP_LT,
        _replay.BM_CMP_GE: _replay.BM_CMP_LE,
        _replay.BM_CMP_LT: _replay.BM_CMP_GT,
        _replay.BM_CMP_LE: _replay.BM_CMP_GE,
        _replay.BM_CMP_EQ: _replay.BM_CMP_EQ,
        _replay.BM_CMP_NE: _replay.BM_CMP_NE,
    }
    if _replay is not None
    else {}
)

_BM_BINOP_MAP: dict[Any, int] = (
    {
        np.bitwise_and: _replay.BM_OP_AND,
        np.logical_and: _replay.BM_OP_AND,
        np.bitwise_or: _replay.BM_OP_OR,
        np.logical_or: _replay.BM_OP_OR,
        np.bitwise_xor: _replay.BM_OP_XOR,
        np.logical_xor: _replay.BM_OP_XOR,
    }
    if _replay is not None
    else {}
)

_BM_PRED_MAP: dict[Any, int] = (
    {
        np.isfinite: _replay.BM_PRED_ISFINITE,
        np.isnan: _replay.BM_PRED_ISNAN,
        np.isinf: _replay.BM_PRED_ISINF,
    }
    if _replay is not None
    else {}
)

_BM_SUPPORTED_CMP_TYPES: frozenset[int] = (
    frozenset({_replay.NPY_DOUBLE, _replay.NPY_FLOAT, _replay.NPY_INT64, _replay.NPY_INT32})
    if _replay is not None
    else frozenset()
)

_BM_SUPPORTED_PRED_TYPES: frozenset[int] = (
    frozenset({_replay.NPY_DOUBLE, _replay.NPY_FLOAT})
    if _replay is not None
    else frozenset()
)


def _is_contig_buf(bufs: list[_BufInfo], bid: int) -> bool:
    """Return True when `bufs[bid]` is a valid C-contiguous buffer."""
    if bid < 0 or bid >= len(bufs):
        return False
    b = bufs[bid]
    if b.kind == _replay.BUF_BITMASK:
        return True
    if b.contiguous:
        return True
    if not b.shape:
        return True
    expected = _typenum_to_dtype(b.typenum).itemsize
    for dim, stride in zip(reversed(b.shape), reversed(b.strides)):
        if dim > 1 and stride != expected:
            return False
        expected *= dim
    return True


def _buf_nelems(b: _BufInfo) -> int:
    """Return the static capacity element count for a buffer."""
    n = 1
    for d in b.shape:
        n *= int(d)
    return n


def _is_bm_producer_op(op: dict[str, Any], bufs: list[_BufInfo]) -> bool:
    """Return True when `op` can write its boolean output directly into a `BUF_BITMASK`."""
    oc = op["opcode"]
    out_b = op.get("out", -1)
    if out_b < 0 or out_b >= len(bufs):
        return False
    ob = bufs[out_b]
    if ob.typenum != _replay.NPY_BOOL or not _is_contig_buf(bufs, out_b):
        return False
    if oc == _replay.OP_UFUNC_BINARY:
        uf = op.get("ufunc")
        in_bufs = op.get("in_bufs", ())
        if len(in_bufs) < 2:
            return False
        b0, b1 = in_bufs[0], in_bufs[1]
        if uf in _BM_CMP_MAP:
            in_t = op.get("in_typenums", ())
            if len(in_t) < 2 or in_t[0] != in_t[1] or in_t[0] not in _BM_SUPPORTED_CMP_TYPES:
                return False
            if b0 >= 0 and b1 >= 0:
                return (bufs[b0].typenum == in_t[0] and bufs[b1].typenum == in_t[0]
                        and _is_contig_buf(bufs, b0) and _is_contig_buf(bufs, b1)
                        and bufs[b0].shape == ob.shape and bufs[b1].shape == ob.shape
                        and bufs[b0].len_dyn_idx == ob.len_dyn_idx
                        and bufs[b1].len_dyn_idx == ob.len_dyn_idx)
            arr_b = b0 if b0 >= 0 else b1
            if arr_b < 0:
                return False
            return (bufs[arr_b].typenum == in_t[0] and _is_contig_buf(bufs, arr_b)
                    and bufs[arr_b].shape == ob.shape and bufs[arr_b].len_dyn_idx == ob.len_dyn_idx)
        if uf in _BM_BINOP_MAP:
            if b0 < 0 or b1 < 0:
                return False
            return (bufs[b0].typenum == _replay.NPY_BOOL and bufs[b1].typenum == _replay.NPY_BOOL
                    and _is_contig_buf(bufs, b0) and _is_contig_buf(bufs, b1)
                    and bufs[b0].shape == ob.shape and bufs[b1].shape == ob.shape
                    and bufs[b0].len_dyn_idx == ob.len_dyn_idx
                    and bufs[b1].len_dyn_idx == ob.len_dyn_idx)
        return False
    if oc == _replay.OP_UFUNC_UNARY:
        uf = op.get("ufunc")
        in_bufs = op.get("in_bufs", ())
        if not in_bufs or in_bufs[0] < 0:
            return False
        b0 = in_bufs[0]
        if uf in _BM_PRED_MAP:
            in_t = op.get("in_typenums", ())
            if not in_t or in_t[0] not in _BM_SUPPORTED_PRED_TYPES:
                return False
            return (bufs[b0].typenum == in_t[0] and _is_contig_buf(bufs, b0)
                    and bufs[b0].shape == ob.shape and bufs[b0].len_dyn_idx == ob.len_dyn_idx)
        if uf in (np.logical_not, np.invert):
            return (bufs[b0].typenum == _replay.NPY_BOOL and _is_contig_buf(bufs, b0)
                    and bufs[b0].shape == ob.shape and bufs[b0].len_dyn_idx == ob.len_dyn_idx)
    return False


def _lower_bitmasks(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
    side_effect_roots: set[int],
    view_parents: set[int],
) -> list[dict[str, Any]]:
    """Lower eligible boolean intermediates to 1-bit `BUF_BITMASK` and fuse mask patterns.

    Runs *after* `_fuse_elementwise_dags` so register fusion keeps priority on
    single-use `np.where(cmp, a, b)`. Applies:
      1. Bool-to-`BUF_BITMASK` conversion with `OP_BM_PACK`/`OP_BM_UNPACK` at boundaries.
      2. Range comparison fusion (`(x op1 c1) & (x op2 c2)` -> `OP_BM_CMP_RANGE`).
      3. Masked 2D scatter fusion (`dst[xi[m], yi[m]] = val` -> `OP_BM_SCATTER_2D`).
      4. In-place loop compaction folding (`Z2 = compress(Z1, m); rotate` -> in-place).
    """
    bitmask_trigger_ops = (
        _replay.OP_BM_COMPRESS,
        _replay.OP_BM_NONZERO,
        _replay.OP_BM_REDUCE,
        _replay.OP_BM_MASKFILL,
    )
    has_bool = any(
        b.typenum == _replay.NPY_BOOL for b in bufs
    ) or any(op["opcode"] in bitmask_trigger_ops for op in ops)
    if not has_bool:
        return ops

    # Step 1: Decide which contiguous bool scratch buffers become BUF_BITMASK.
    # Require every write to be a bitmask-capable producer (or none if only packed).
    writers_of: dict[int, list[dict[str, Any]]] = {}
    for op in ops:
        for w in _op_writes(op):
            writers_of.setdefault(w, []).append(op)

    eligible: set[int] = set()
    for bid, b in enumerate(bufs):
        if (b.kind != _replay.BUF_SCRATCH or b.typenum != _replay.NPY_BOOL
                or bid in output_buf_ids or bid in view_parents
                or not _is_contig_buf(bufs, bid) or _buf_nelems(b) == 0):
            continue
        ws = writers_of.get(bid, [])
        if ws and all(_is_bm_producer_op(w, bufs) for w in ws):
            eligible.add(bid)

    # Propagate: if a binary bool / logical_not op writes to an eligible bitmask,
    # its inputs can also be packed on demand if they are not already eligible.
    for bid in eligible:
        bufs[bid].kind = _replay.BUF_BITMASK

    # Helpers to pack dense bool -> bitmask and unpack bitmask -> dense bool lazily per segment.
    barriers = (
        _replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_SET_DYN_CONST,
        _replay.OP_ROTATE, _replay.OP_LOOP_BREAK_IF_ZERO,
    )
    pack_cache: dict[int, int] = {}
    unpack_cache: dict[int, int] = {}
    lowered: list[dict[str, Any]] = []

    def _ensure_bitmask(bid: int) -> int:
        if bufs[bid].kind == _replay.BUF_BITMASK:
            return bid
        if bid in pack_cache:
            return pack_cache[bid]
        b = bufs[bid]
        p_bid = len(bufs)
        bufs.append(_BufInfo(
            kind=_replay.BUF_BITMASK,
            typenum=_replay.NPY_BOOL,
            shape=b.shape,
            strides=(1,),
            contiguous=True,
            len_dyn_idx=b.len_dyn_idx,
        ))
        lowered.append({
            "opcode": _replay.OP_BM_PACK,
            "in_bufs": (bid,),
            "out": p_bid,
        })
        pack_cache[bid] = p_bid
        return p_bid

    def _ensure_dense(bid: int) -> int:
        if bufs[bid].kind != _replay.BUF_BITMASK:
            return bid
        if bid in unpack_cache:
            return unpack_cache[bid]
        b = bufs[bid]
        u_bid = len(bufs)
        strides = [1] * len(b.shape)
        acc = 1
        for d in range(len(b.shape) - 1, -1, -1):
            strides[d] = acc
            acc *= int(b.shape[d])
        bufs.append(_BufInfo(
            kind=_replay.BUF_SCRATCH,
            typenum=_replay.NPY_BOOL,
            shape=b.shape,
            strides=tuple(strides),
            contiguous=True,
            len_dyn_idx=b.len_dyn_idx,
        ))
        lowered.append({
            "opcode": _replay.OP_BM_UNPACK,
            "in_bufs": (bid,),
            "out": u_bid,
        })
        unpack_cache[bid] = u_bid
        return u_bid

    def _invalidate(written_bid: int) -> None:
        wroot = _root_of(bufs, written_bid)
        for cache in (pack_cache, unpack_cache):
            stale = [
                k for k, v in cache.items()
                if _root_of(bufs, k) == wroot or _root_of(bufs, v) == wroot
            ]
            for k in stale:
                del cache[k]

    def _copy_scalar_args(src_op: dict[str, Any], src_side: int, dst_op: dict[str, Any], dst_side: int) -> None:
        sid = src_op.get(f"in_scalar{src_side}")
        if isinstance(sid, int) and sid >= 0:
            dst_op[f"in_scalar{dst_side}"] = sid
        else:
            dst_op[f"in_scalar{dst_side}"] = -1
            if f"c{src_side}v" in src_op:
                dst_op[f"c{dst_side}v"] = src_op[f"c{src_side}v"]
                dst_op[f"c{dst_side}_typenum"] = src_op[f"c{src_side}_typenum"]
            elif f"c{src_side}" in src_op:
                dst_op[f"c{dst_side}"] = src_op[f"c{src_side}"]

    for op in ops:
        oc = op["opcode"]
        if oc in barriers:
            pack_cache.clear()
            unpack_cache.clear()
            lowered.append(op)
            continue

        # Rewrite producers targeting BUF_BITMASK.
        out_b = op.get("out", -1)
        if oc == _replay.OP_UFUNC_BINARY and 0 <= out_b < len(bufs) and bufs[out_b].kind == _replay.BUF_BITMASK:
            uf = op.get("ufunc")
            b0, b1 = op["in_bufs"][0], op["in_bufs"][1]
            if uf in _BM_CMP_MAP:
                cmp_code = _BM_CMP_MAP[uf]
                if b0 >= 0 and b1 >= 0:
                    lowered.append({
                        "opcode": _replay.OP_BM_CMP_ARRAY,
                        "subop": cmp_code,
                        "in_bufs": (b0, b1),
                        "out": out_b,
                    })
                elif b0 >= 0:
                    new_op: dict[str, Any] = {
                        "opcode": _replay.OP_BM_CMP_SCALAR,
                        "subop": cmp_code,
                        "in_bufs": (b0,),
                        "out": out_b,
                    }
                    _copy_scalar_args(op, 1, new_op, 0)
                    lowered.append(new_op)
                else:
                    new_op = {
                        "opcode": _replay.OP_BM_CMP_SCALAR,
                        "subop": _BM_CMP_FLIP[cmp_code],
                        "in_bufs": (b1,),
                        "out": out_b,
                    }
                    _copy_scalar_args(op, 0, new_op, 0)
                    lowered.append(new_op)
                _invalidate(out_b)
                continue
            if uf in _BM_BINOP_MAP:
                p0 = _ensure_bitmask(b0)
                p1 = _ensure_bitmask(b1)
                lowered.append({
                    "opcode": _replay.OP_BM_BINOP,
                    "subop": _BM_BINOP_MAP[uf],
                    "in_bufs": (p0, p1),
                    "out": out_b,
                })
                _invalidate(out_b)
                continue

        if oc == _replay.OP_UFUNC_UNARY and 0 <= out_b < len(bufs) and bufs[out_b].kind == _replay.BUF_BITMASK:
            uf = op.get("ufunc")
            b0 = op["in_bufs"][0]
            if uf in _BM_PRED_MAP:
                lowered.append({
                    "opcode": _replay.OP_BM_UNARY_PRED,
                    "subop": _BM_PRED_MAP[uf],
                    "in_bufs": (b0,),
                    "out": out_b,
                })
                _invalidate(out_b)
                continue
            if uf in (np.logical_not, np.invert):
                p0 = _ensure_bitmask(b0)
                lowered.append({
                    "opcode": _replay.OP_BM_NOT,
                    "in_bufs": (p0,),
                    "out": out_b,
                })
                _invalidate(out_b)
                continue

        # Rewrite bitmask-native consumers.
        if oc == _replay.OP_BM_COMPRESS:
            src_b, msk_b = op["in_bufs"][0], op["in_bufs"][1]
            pm = _ensure_bitmask(msk_b)
            new_op = dict(op)
            new_op["in_bufs"] = (src_b, pm)
            lowered.append(new_op)
            _invalidate(out_b)
            continue

        if oc == _replay.OP_BM_NONZERO:
            msk_b = op["in_bufs"][0]
            pm = _ensure_bitmask(msk_b)
            new_op = dict(op)
            new_op["in_bufs"] = (pm,)
            lowered.append(new_op)
            _invalidate(out_b)
            continue

        if oc == _replay.OP_BM_REDUCE:
            msk_b = op["in_bufs"][0]
            pm = _ensure_bitmask(msk_b)
            new_op = dict(op)
            new_op["in_bufs"] = (pm,)
            lowered.append(new_op)
            continue

        if (oc == _replay.OP_REDUCE and op.get("subop") == _replay.RED_SUM
                and bool(int(op.get("k", 0)) & _replay.RED_FLAG_SCALAR_OUT)
                and op.get("in_bufs", (-1, -1))[1] < 0
                and not (int(op.get("k", 0)) & (_replay.RED_FLAG_HAS_INITIAL | _replay.RED_FLAG_WHERE_FALSE))
                and op.get("in_typenums", (-1,))[0] == _replay.NPY_BOOL
                and op.get("out_typenum") == _replay.NPY_INT64):
            b0 = op["in_bufs"][0]
            if bufs[b0].kind == _replay.BUF_BITMASK:
                lowered.append({
                    "opcode": _replay.OP_BM_REDUCE,
                    "subop": _replay.BM_RED_COUNT,
                    "in_bufs": (b0,),
                    "out": op["out"],
                    "out_typenum": _replay.NPY_INT64,
                })
                continue

        if oc == _replay.OP_BM_MASKFILL:
            msk_b, val_b = op["in_bufs"][0], op["in_bufs"][1]
            pm = _ensure_bitmask(msk_b)
            new_op = dict(op)
            new_op["in_bufs"] = (pm, val_b)
            lowered.append(new_op)
            _invalidate(out_b)
            continue

        if oc == _replay.OP_MASK_ASSIGN and op.get("subop") == _replay.MASK_SET:
            msk_b = op["in_bufs"][0]
            if (bufs[msk_b].kind == _replay.BUF_BITMASK
                    and _is_contig_buf(bufs, out_b)
                    and bufs[msk_b].shape == bufs[out_b].shape
                    and _typenum_to_dtype(bufs[out_b].typenum).itemsize in (1, 4, 8, 16)):
                new_op = {
                    "opcode": _replay.OP_BM_MASKFILL,
                    "subop": _replay.BM_VAL_SCALAR,
                    "in_bufs": (msk_b,),
                    "out": out_b,
                }
                _copy_scalar_args(op, 0, new_op, 0)
                lowered.append(new_op)
                _invalidate(out_b)
                continue

        if oc == _replay.OP_WHERE:
            msk_b, x_b, y_b = op["in_bufs"][0], op["in_bufs"][1], op["in_bufs"][2]
            if (bufs[msk_b].kind == _replay.BUF_BITMASK
                    and _is_contig_buf(bufs, out_b)
                    and bufs[msk_b].shape == bufs[out_b].shape
                    and (x_b < 0 or _is_contig_buf(bufs, x_b))
                    and (y_b < 0 or _is_contig_buf(bufs, y_b))
                    and _typenum_to_dtype(bufs[out_b].typenum).itemsize in (1, 4, 8, 16)):
                if y_b == out_b and x_b >= 0 and x_b != out_b:
                    lowered.append({
                        "opcode": _replay.OP_BM_MASKFILL,
                        "subop": _replay.BM_VAL_FULL,
                        "in_bufs": (msk_b, x_b),
                        "out": out_b,
                    })
                else:
                    new_op = {
                        "opcode": _replay.OP_BM_WHERE,
                        "in_bufs": (msk_b, x_b, y_b),
                        "out": out_b,
                    }
                    _copy_scalar_args(op, 0, new_op, 0)
                    _copy_scalar_args(op, 1, new_op, 1)
                    lowered.append(new_op)
                _invalidate(out_b)
                continue

        # Any other op reading a BUF_BITMASK must receive an unpacked dense bool buffer.
        reads, written = _op_reads_writes(op)
        if any(0 <= b < len(bufs) and bufs[b].kind == _replay.BUF_BITMASK for b in reads):
            if "in_bufs" in op:
                new_in = tuple(
                    _ensure_dense(b) if (0 <= b < len(bufs) and bufs[b].kind == _replay.BUF_BITMASK) else b
                    for b in op["in_bufs"]
                )
                op = dict(op)
                op["in_bufs"] = new_in
        lowered.append(op)
        if written is not None:
            _invalidate(written)

    # Step 2: Range comparison fusion within straight-line segments.
    read_counts: dict[int, int] = {}
    write_counts: dict[int, int] = {}
    for op in lowered:
        reads, _ = _op_reads_writes(op)
        for b in reads:
            read_counts[b] = read_counts.get(b, 0) + 1
        for w in _op_writes(op):
            write_counts[w] = write_counts.get(w, 0) + 1

    cmp_defs: dict[int, tuple[int, dict[str, Any], int, int]] = {}
    buf_ver: dict[int, int] = {}
    scalar_ver: dict[int, int] = {}
    dead_indices: set[int] = set()
    fused_range: list[dict[str, Any]] = []
    for op in lowered:
        oc = op["opcode"]
        if oc in barriers:
            cmp_defs.clear()
            fused_range.append(op)
            continue
        if oc == _replay.OP_BM_CMP_SCALAR:
            out_b = op["out"]
            src_b = op["in_bufs"][0]
            s_id = int(op.get("in_scalar0", -1))
            s_v = scalar_ver.get(s_id, 0) if s_id >= 0 else 0
            idx = len(fused_range)
            fused_range.append(op)
            buf_ver[out_b] = buf_ver.get(out_b, 0) + 1
            cmp_defs[out_b] = (idx, op, buf_ver.get(src_b, 0), s_v)
            continue
        if oc == _replay.OP_BM_BINOP:
            m1, m2 = op["in_bufs"][0], op["in_bufs"][1]
            out_b = op["out"]
            d1 = cmp_defs.get(m1)
            d2 = cmp_defs.get(m2)
            if (d1 is not None and d2 is not None and m1 != m2
                    and m1 != out_b and m2 != out_b
                    and read_counts.get(m1, 0) == 1 and read_counts.get(m2, 0) == 1
                    and write_counts.get(m1, 0) == 1 and write_counts.get(m2, 0) == 1
                    and m1 not in output_buf_ids and m2 not in output_buf_ids):
                i1, op1, src_v1, s_v1 = d1
                i2, op2, src_v2, s_v2 = d2
                src1 = op1["in_bufs"][0]
                src2 = op2["in_bufs"][0]
                sid1 = int(op1.get("in_scalar0", -1))
                sid2 = int(op2.get("in_scalar0", -1))
                if (src1 == src2
                        and buf_ver.get(src1, 0) == src_v1
                        and buf_ver.get(src2, 0) == src_v2
                        and (sid1 < 0 or scalar_ver.get(sid1, 0) == s_v1)
                        and (sid2 < 0 or scalar_ver.get(sid2, 0) == s_v2)):
                    range_op: dict[str, Any] = {
                        "opcode": _replay.OP_BM_CMP_RANGE,
                        "subop": op1["subop"],
                        "bm_op2": op2["subop"],
                        "bm_combine": op["subop"],
                        "in_bufs": (src1,),
                        "out": out_b,
                    }
                    _copy_scalar_args(op1, 0, range_op, 0)
                    _copy_scalar_args(op2, 0, range_op, 1)
                    dead_indices.add(i1)
                    dead_indices.add(i2)
                    cmp_defs.pop(m1, None)
                    cmp_defs.pop(m2, None)
                    fused_range.append(range_op)
                    buf_ver[out_b] = buf_ver.get(out_b, 0) + 1
                    continue
        if op.get("opcode") in (
            _replay.OP_UFUNC_SCALAR, _replay.OP_DYN_TO_SCALAR, _replay.OP_BUF_TO_SCALAR,
            _replay.OP_GET_ELEM, _replay.OP_FUSED_REDUCE, _replay.OP_BM_REDUCE,
        ) or (oc == _replay.OP_REDUCE and bool(int(op.get("k", 0)) & _replay.RED_FLAG_SCALAR_OUT)):
            so = op.get("out")
            if isinstance(so, int) and so >= 0:
                scalar_ver[so] = scalar_ver.get(so, 0) + 1
        for w in _op_writes(op):
            buf_ver[w] = buf_ver.get(w, 0) + 1
            cmp_defs.pop(w, None)
        fused_range.append(op)

    ops = [op for idx, op in enumerate(fused_range) if idx not in dead_indices]

    # Step 3: Masked 2D scatter fusion (`dst[xi[m], yi[m]] = val` -> `OP_BM_SCATTER_2D`).
    comp_defs: dict[int, tuple[int, int, int, int]] = {}
    buf_ver.clear()
    fused_scatter: list[dict[str, Any]] = []
    for op in ops:
        oc = op["opcode"]
        if oc in barriers:
            comp_defs.clear()
            fused_scatter.append(op)
            continue
        if oc == _replay.OP_BM_COMPRESS:
            src_b, msk_b = op["in_bufs"][0], op["in_bufs"][1]
            dst_b = op["out"]
            if src_b != dst_b and msk_b != dst_b:
                comp_defs[dst_b] = (src_b, msk_b, buf_ver.get(src_b, 0), buf_ver.get(msk_b, 0))
            buf_ver[dst_b] = buf_ver.get(dst_b, 0) + 1
            fused_scatter.append(op)
            continue
        if oc == _replay.OP_SCATTER_2D:
            rc, cc, vc = op["in_bufs"][0], op["in_bufs"][1], op["in_bufs"][2]
            dst_b = op["out"]
            dst_root = _root_of(bufs, dst_b)
            dr = comp_defs.get(rc)
            dc = comp_defs.get(cc)
            dv = comp_defs.get(vc) if vc >= 0 else None
            if (dr is not None and dc is not None and dr[1] == dc[1]
                    and buf_ver.get(dr[0], 0) == dr[2] and buf_ver.get(dr[1], 0) == dr[3]
                    and buf_ver.get(dc[0], 0) == dc[2] and buf_ver.get(dc[1], 0) == dc[3]
                    and _root_of(bufs, dr[0]) != dst_root
                    and _root_of(bufs, dc[0]) != dst_root
                    and _root_of(bufs, dr[1]) != dst_root
                    and (vc < 0 or (dv is not None and dv[1] == dr[1]
                                    and buf_ver.get(dv[0], 0) == dv[2]
                                    and _root_of(bufs, dv[0]) != dst_root))):
                sc_op: dict[str, Any] = {
                    "opcode": _replay.OP_BM_SCATTER_2D,
                    "in_bufs": (dr[1], dr[0], dc[0], dv[0] if dv is not None else -1),
                    "out": dst_b,
                }
                if vc < 0:
                    _copy_scalar_args(op, 0, sc_op, 0)
                buf_ver[dst_b] = buf_ver.get(dst_b, 0) + 1
                comp_defs.pop(dst_b, None)
                fused_scatter.append(sc_op)
                continue
        for w in _op_writes(op):
            buf_ver[w] = buf_ver.get(w, 0) + 1
            comp_defs.pop(w, None)
        fused_scatter.append(op)
    ops = fused_scatter

    # Step 4: In-place loop compaction folding for 2-cycle ping-pong OP_ROTATE swaps.
    for begin_idx, end_idx in _loop_spans(ops):
        rot_pos = -1
        for k in range(end_idx - 1, begin_idx, -1):
            if ops[k]["opcode"] == _replay.OP_ROTATE:
                rot_pos = k
                break
        if rot_pos < 0:
            continue
        rot_op = ops[rot_pos]
        from_b = list(rot_op.get("from_bufs", ()))
        to_b = list(rot_op.get("to_bufs", ()))
        pair_map = dict(zip(from_b, to_b))
        # Find 2-cycles (a -> b, b -> a) where a is written only by one OP_BM_COMPRESS(b, m -> a).
        handled: set[int] = set()
        drop_pairs: set[tuple[int, int]] = set()
        global_reads: dict[int, int] = {}
        global_writes: dict[int, int] = {}
        for idx, op in enumerate(ops):
            if idx == rot_pos:
                continue
            r_list, _ = _op_reads_writes(op)
            for rb in r_list:
                global_reads[rb] = global_reads.get(rb, 0) + 1
            for wb in _op_writes(op):
                global_writes[wb] = global_writes.get(wb, 0) + 1

        for next_id, canon_id in pair_map.items():
            if next_id in handled or canon_id in handled:
                continue
            if next_id == canon_id or pair_map.get(canon_id) != next_id:
                continue
            if next_id in view_parents or canon_id in view_parents:
                continue
            if next_id in output_buf_ids or next_id in side_effect_roots:
                continue
            if global_reads.get(next_id, 0) != 0 or global_writes.get(next_id, 0) != 1:
                continue
            comp_pos = -1
            for k in range(begin_idx + 1, rot_pos):
                op = ops[k]
                if op["opcode"] == _replay.OP_BM_COMPRESS and op["out"] == next_id:
                    comp_pos = k
                    break
            if comp_pos < 0:
                continue
            comp_op = ops[comp_pos]
            src_id, msk_id = comp_op["in_bufs"][0], comp_op["in_bufs"][1]
            if src_id != canon_id or _root_of(bufs, msk_id) == _root_of(bufs, canon_id):
                continue
            canon_root = _root_of(bufs, canon_id)
            safe_after = True
            for k in range(comp_pos + 1, rot_pos):
                r_list, _ = _op_reads_writes(ops[k])
                w_list = _op_writes(ops[k])
                if any(_root_of(bufs, b) == canon_root for b in r_list + w_list):
                    safe_after = False
                    break
            if not safe_after:
                continue
            # Rewrite to in-place compaction and drop the ping-pong swap!
            comp_op["out"] = canon_id
            drop_pairs.add((next_id, canon_id))
            drop_pairs.add((canon_id, next_id))
            handled.add(next_id)
            handled.add(canon_id)

        if drop_pairs:
            new_from = []
            new_to = []
            for fb, tb in zip(from_b, to_b):
                if (fb, tb) not in drop_pairs:
                    new_from.append(fb)
                    new_to.append(tb)
            if new_from:
                rot_op["from_bufs"] = tuple(new_from)
                rot_op["to_bufs"] = tuple(new_to)
            else:
                ops[rot_pos] = {"_dead": True, "opcode": -1}

    return [op for op in ops if not op.get("_dead")]


def _optimize_tape(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
) -> list[dict[str, Any]]:
    """Apply bit-exact tape optimisations: CSE, AOT kernel fusion, DCE, and scratch reuse.

    Args:
        ops: Recorded tape instructions.
        bufs: Buffer metadata list (updated in place for scratch reuse).
        output_buf_ids: Buffer IDs returned by the function.

    Returns:
        Optimised list of tape instructions.
    """
    fused = _fused_table()
    side_effect_roots = {
        bid for bid, info in enumerate(bufs)
        if info.kind == _replay.BUF_INPUT and info.mutated
    }
    view_parents = {b.parent for b in bufs if b.parent >= 0}

    write_counts: dict[int, int] = {}
    for op in ops:
        for w in _op_writes(op):
            write_counts[w] = write_counts.get(w, 0) + 1

    # Pass 1: Local CSE for pure unary ufuncs inside straight-line segments (cleared at loop barriers).
    unary_cache: dict[tuple[Any, int], int] = {}
    remap: dict[int, int] = {}

    for op in ops:
        _remap_op_bufs(op, remap, remap_writes=False)
        oc = op["opcode"]
        if oc in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_SET_DYN_CONST, _replay.OP_ROTATE):
            unary_cache.clear()
            continue
        if oc == _replay.OP_UFUNC_UNARY:
            in_b = op["in_bufs"][0]
            out_b = op["out"]
            key = (op["ufunc"], in_b, tuple(op.get("in_typenums", ())), op.get("out_typenum"))
            if (
                key in unary_cache
                and _is_f64_contig(bufs, in_b)
                and _is_f64_contig(bufs, out_b)
                and out_b not in output_buf_ids
                and not bufs[out_b].mutated
                and bufs[out_b].kind == _replay.BUF_SCRATCH
                and write_counts.get(out_b, 0) == 1
                and out_b not in view_parents
            ):
                remap[out_b] = unary_cache[key]
                op["_dead"] = True
                continue
            if _is_f64_contig(bufs, in_b) and _is_f64_contig(bufs, out_b):
                unary_cache[key] = out_b
        for written in _op_writes(op):
            # Invalidate any cached unary results depending on `written` or its aliasing views.
            written_root = _root_of(bufs, written)
            stale = [
                k for k, v in unary_cache.items()
                if _root_of(bufs, k[1]) == written_root or _root_of(bufs, v) == written_root
            ]
            for k in stale:
                del unary_cache[k]

    ops = [op for op in ops if not op.get("_dead")]

    # Count buffer reads and writes to identify single-use scratch intermediates for fusion.
    read_counts: dict[int, int] = {}
    write_counts = {}
    for op in ops:
        reads, _ = _op_reads_writes(op)
        for b in reads:
            read_counts[b] = read_counts.get(b, 0) + 1
        for w in _op_writes(op):
            write_counts[w] = write_counts.get(w, 0) + 1

    # Pass 2: Match non-elementwise fusions (`square -> sum_all`, `matmul(K=1) + add`).
    i = 0
    fused_ops: list[dict[str, Any]] = []
    while i < len(ops):
        op = ops[i]
        # Pattern A: square(v) -> sum_all(tmp) => fuse_sum_squares_f64(v)
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_UFUNC_UNARY
            and op["ufunc"] is np.square
            and _is_f64_contig(bufs, op["in_bufs"][0])
            and _is_f64_contig(bufs, op["out"])
            and ops[i + 1]["opcode"] == _replay.OP_REDUCE
            and ops[i + 1].get("subop") == _replay.RED_SUM
            and bool(int(ops[i + 1].get("k", 0)) & _replay.RED_FLAG_SCALAR_OUT)
            and ops[i + 1]["in_bufs"][0] == op["out"]
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and bufs[op["out"]].kind == _replay.BUF_SCRATCH
            and write_counts.get(op["out"], 0) == 1
            and op["out"] not in view_parents
            and read_counts.get(op["out"], 0) == 1
            and "fuse_sum_squares_f64" in fused
        ):
            cap, n_vecs, n_scals, *_ = fused["fuse_sum_squares_f64"]
            nelems = int(np.prod(bufs[op["in_bufs"][0]].shape)) if bufs[op["in_bufs"][0]].shape else 1
            fused_ops.append({
                "opcode": _replay.OP_FUSED_REDUCE,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (op["in_bufs"][0],),
                "out": ops[i + 1]["out"],
                "n": nelems,
            })
            i += 2
            continue

        # Pattern E: matmul(K=1 outer product, a, b -> tmp) + add(acc, tmp -> acc) => OP_OUTER_ADD_K1
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_MATMUL
            and len(op.get("in_bufs", ())) >= 2
            and _is_f64_contig(bufs, op["out"])
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1].get("subop") == _replay.BCAST_CONTIG
            and _is_f64_contig(bufs, ops[i + 1]["out"])
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and bufs[op["out"]].kind == _replay.BUF_SCRATCH
            and write_counts.get(op["out"], 0) == 1
            and op["out"] not in view_parents
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
        ):
            ba = bufs[op["in_bufs"][0]]
            bb = bufs[op["in_bufs"][1]]
            bc = bufs[op["out"]]
            is_k1_outer = (
                ba.typenum == _replay.NPY_DOUBLE
                and bb.typenum == _replay.NPY_DOUBLE
                and len(ba.shape) == 2
                and len(bb.shape) == 2
                and len(bc.shape) == 2
                and ba.shape[1] == 1
                and bb.shape[0] == 1
                and bc.shape == (ba.shape[0], bb.shape[1])
                and ba.strides[0] == 8
                and bb.strides[1] == 8
                and bc.strides == (bb.shape[1] * 8, 8)
            )
            nxt = ops[i + 1]
            acc = nxt["out"]
            a_in, b_in = nxt["in_bufs"][0], nxt["in_bufs"][1]
            if is_k1_outer and ((a_in == acc and b_in == op["out"]) or (b_in == acc and a_in == op["out"])):
                acc_root = _root_of(bufs, acc)
                if (acc_root != _root_of(bufs, op["in_bufs"][0])
                        and acc_root != _root_of(bufs, op["in_bufs"][1])):
                    fused_ops.append({
                        "opcode": _replay.OP_OUTER_ADD_K1,
                        "in_bufs": (op["in_bufs"][0], op["in_bufs"][1]),
                        "out": acc,
                        "n": ba.shape[0],
                        "m": bb.shape[1],
                    })
                    i += 2
                    continue

        fused_ops.append(op)
        i += 1
    ops = fused_ops

    # Pass 2b: Fuse float64 elementwise DAGs via `fuse.plan_for_outer` (replaces hardcoded Patterns B/C/D).
    read_counts = {}
    write_counts = {}
    for op in ops:
        reads, _ = _op_reads_writes(op)
        for b in reads:
            read_counts[b] = read_counts.get(b, 0) + 1
        for w in _op_writes(op):
            write_counts[w] = write_counts.get(w, 0) + 1
    ops = _fuse_elementwise_dags(
        ops, bufs, output_buf_ids, side_effect_roots, view_parents, read_counts, write_counts,
    )

    # Pass 2c: Lower eligible boolean intermediates to 1-bit BUF_BITMASK and fuse mask ops.
    ops = _lower_bitmasks(ops, bufs, output_buf_ids, side_effect_roots, view_parents)

    def _expand_reads(ids: list[int]) -> list[int]:
        """Expand buffer ids through BUF_VIEW parents for liveness and reuse."""
        out: list[int] = []
        seen: set[int] = set()
        stack = list(ids)
        while stack:
            bid = stack.pop()
            if bid in seen:
                continue
            seen.add(bid)
            out.append(bid)
            parent = bufs[bid].parent
            if parent >= 0:
                stack.append(parent)
        return out

    # Pass 3: Dead buffer-op elimination (e.g., dead gather+sub replaced by OP_SCATTER).
    changed = True
    while changed:
        changed = False
        live_bufs: set[int] = set(_expand_reads(list(output_buf_ids)))
        for op in ops:
            reads, written = _op_reads_writes(op)
            for b in _expand_reads(reads):
                if b != written:
                    live_bufs.add(b)
        kept: list[dict[str, Any]] = []
        for op in ops:
            _, written = _op_reads_writes(op)
            if written is not None:
                written_root = _root_of(bufs, written)
                if (written not in live_bufs and written_root not in live_bufs
                        and written_root not in side_effect_roots):
                    changed = True
                    continue
            kept.append(op)
        ops = kept

    # Pass 3b: Conservative temporal blocking for 2D affine stencil loops.
    from .temporal_blocking import is_temporal_blocking_enabled, lower_temporal_stencils

    if is_temporal_blocking_enabled():
        ops, updated_bufs, _ = lower_temporal_stencils(ops, bufs, output_buf_ids)
        if len(updated_bufs) > len(bufs):
            bufs.extend(updated_bufs[len(bufs):])

    # Pass 4: Loop-aware linear-scan scratch buffer reuse (keeps working set hot in L1 cache).
    first_use: dict[int, int] = {}
    last_use: dict[int, int] = {}
    first_access_is_full_write: dict[int, bool] = {}
    has_partial_or_view_write: set[int] = set()
    for idx, op in enumerate(ops):
        reads, written = _op_reads_writes(op)
        writes = _op_writes(op)
        for b in _expand_reads(reads):
            if b not in first_use:
                first_use[b] = idx
                first_access_is_full_write[b] = False
            last_use[b] = idx
        for w in writes:
            is_full = (
                written == w
                and w not in reads
                and op["opcode"] not in PARTIAL_WRITE_OPCODES
                and bufs[w].kind == _replay.BUF_SCRATCH
            )
            if not is_full:
                has_partial_or_view_write.update(_expand_reads([w]))
            for anc in _expand_reads([w]):
                if anc not in first_use:
                    first_use[anc] = idx
                    first_access_is_full_write[anc] = (anc == w and is_full)
                last_use[anc] = idx

    # Extend live ranges across any enclosing loop for buffers that are not strictly loop-local.
    for loop_begin, loop_end in _loop_spans(ops):
        for bid, b in enumerate(bufs):
            if b.kind != _replay.BUF_SCRATCH or bid not in first_use:
                continue
            fu = first_use[bid]
            lu = last_use[bid]
            if not (fu < loop_end and lu > loop_begin):
                continue
            if (
                fu < loop_begin
                or lu > loop_end
                or not first_access_is_full_write.get(bid, False)
                or bid in has_partial_or_view_write
            ):
                first_use[bid] = min(fu, loop_begin)
                last_use[bid] = max(lu, loop_end)

    # Map each dead scratch buffer to a reusable canonical scratch slot of identical (typenum, shape).
    rotated_bufs: set[int] = set()
    for op in ops:
        if op["opcode"] == _replay.OP_ROTATE:
            rotated_bufs.update(op.get("from_bufs", ()))
            rotated_bufs.update(op.get("to_bufs", ()))
        elif op["opcode"] == _replay.OP_TEMPORAL_STENCIL:
            ts = op.get("temporal_stencil", {})
            for st in ts.get("states", ()):
                for key in ("buf_id", "ping_buf_id"):
                    bid = st.get(key, -1)
                    if isinstance(bid, int) and bid >= 0:
                        rotated_bufs.add(bid)
            rpb = ts.get("rotate_ping_buf", -1)
            if isinstance(rpb, int) and rpb >= 0:
                rotated_bufs.add(rpb)
    scratch_pool: dict[tuple[int, tuple[int, ...]], list[tuple[int, int]]] = {}
    buf_remap: dict[int, int] = {}
    scratch_ids = sorted(
        (
            bid for bid, b in enumerate(bufs)
            if (b.kind in (_replay.BUF_SCRATCH, _replay.BUF_BITMASK) and bid in first_use
                and bid not in output_buf_ids and bid not in rotated_bufs)
        ),
        key=lambda bid: first_use[bid],
    )
    for bid in scratch_ids:
        b = bufs[bid]
        key = (b.kind, b.typenum, b.shape, b.len_dyn_idx)
        start = first_use[bid]
        end = last_use[bid]
        reused = None
        candidates = scratch_pool.setdefault(key, [])
        for slot_idx, (canon_id, prev_end) in enumerate(candidates):
            # Strict `<` ensures an op reading `canon_id` and writing `bid` won't alias unless safe.
            if prev_end < start:
                reused = canon_id
                candidates[slot_idx] = (canon_id, end)
                break
        if reused is not None:
            buf_remap[bid] = reused
        else:
            candidates.append((bid, end))

    if buf_remap:
        for op in ops:
            _remap_op_bufs(op, buf_remap, remap_writes=True)
        for b in bufs:
            if b.parent >= 0 and b.parent in buf_remap:
                b.parent = _resolve_remap(buf_remap, b.parent)

    return ops


def _plan_scratch_arena(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
    used_bufs: set[int],
) -> tuple[dict[int, int], int]:
    """Pack non-overlapping scratch buffers into one 64-byte-aligned arena.

    Args:
        ops: Final optimised tape instruction list.
        bufs: Tape buffer metadata list.
        output_buf_ids: Buffer IDs returned directly to callers.
        used_bufs: Set of buffer IDs kept live after DCE and view expansion.

    Returns:
        `(offsets, arena_bytes)` where `offsets` maps each live `BUF_SCRATCH` ID
        to its byte offset inside the shared arena and `arena_bytes` is the
        aligned total arena size in bytes.
    """
    def _expand_ancestors(ids: list[int]) -> list[int]:
        """Return `ids` plus all `BUF_VIEW` ancestor buffer IDs."""
        out: list[int] = []
        seen: set[int] = set()
        stack = list(ids)
        while stack:
            bid = stack.pop()
            if bid in seen:
                continue
            seen.add(bid)
            out.append(bid)
            parent = bufs[bid].parent
            if parent >= 0:
                stack.append(parent)
        return out

    first_use: dict[int, int] = {}
    last_use: dict[int, int] = {}
    first_full_write: dict[int, bool] = {}
    has_partial_write: set[int] = set()

    for idx, op in enumerate(ops):
        reads, written = _op_reads_writes(op)
        writes = _op_writes(op)
        for b in _expand_ancestors(reads):
            if b not in first_use:
                first_use[b] = idx
                first_full_write[b] = False
            last_use[b] = idx
        for w in writes:
            is_full = (
                written == w
                and w not in reads
                and op["opcode"] not in PARTIAL_WRITE_OPCODES
                and bufs[w].kind in (_replay.BUF_SCRATCH, _replay.BUF_BITMASK)
            )
            if not is_full:
                has_partial_write.update(_expand_ancestors([w]))
            for anc in _expand_ancestors([w]):
                if anc not in first_use:
                    first_use[anc] = idx
                    first_full_write[anc] = (anc == w and is_full)
                last_use[anc] = idx

    # Returned view bases must remain intact until return materialisation.
    for bid in used_bufs:
        if bid not in first_use and bufs[bid].kind in (_replay.BUF_SCRATCH, _replay.BUF_BITMASK):
            first_use[bid] = 0
            last_use[bid] = len(ops)
            first_full_write[bid] = False

    # Extend live ranges across enclosing loops and conservatively pin partially
    # initialised buffers so dirty bytes are never overwritten by another slot.
    for loop_begin, loop_end in _loop_spans(ops):
        for bid, b in enumerate(bufs):
            if b.kind not in (_replay.BUF_SCRATCH, _replay.BUF_BITMASK) or bid not in first_use:
                continue
            fu = first_use[bid]
            lu = last_use[bid]
            if not (fu < loop_end and lu > loop_begin):
                continue
            if (
                fu < loop_begin
                or lu > loop_end
                or not first_full_write.get(bid, False)
                or bid in has_partial_write
            ):
                first_use[bid] = min(fu, loop_begin)
                last_use[bid] = max(lu, loop_end)

    for bid in list(first_use):
        if bufs[bid].kind in (_replay.BUF_SCRATCH, _replay.BUF_BITMASK) and (
            not first_full_write.get(bid, False) or bid in has_partial_write
        ):
            first_use[bid] = 0
            last_use[bid] = max(last_use[bid], len(ops))

    scratch_ids = [
        bid for bid, b in enumerate(bufs)
        if bid in used_bufs and b.kind in (_replay.BUF_SCRATCH, _replay.BUF_BITMASK) and bid not in output_buf_ids
    ]
    scratch_ids.sort(key=lambda bid: (first_use.get(bid, 0), bid))

    # Placed intervals: list of (start_op, end_op, offset, aligned_size).
    placed: list[tuple[int, int, int, int]] = []
    offsets: dict[int, int] = {}
    arena_bytes = 0

    for bid in scratch_ids:
        b = bufs[bid]
        nelems = 1
        for d in b.shape:
            nelems *= d
        if b.kind == _replay.BUF_BITMASK:
            nbytes = max((nelems + 63) // 64, 1) * 8
        else:
            nbytes = max(nelems, 1) * _typenum_to_dtype(b.typenum).itemsize
        aligned = ((nbytes + SCRATCH_ALIGN - 1) // SCRATCH_ALIGN) * SCRATCH_ALIGN
        start = first_use.get(bid, 0)
        end = last_use.get(bid, len(ops))
        conflicts = sorted(
            ((poff, poff + psize) for (ps, pe, poff, psize) in placed if not (pe < start or end < ps)),
            key=lambda iv: iv[0],
        )
        candidate = 0
        for c_start, c_end in conflicts:
            if candidate + aligned <= c_start:
                break
            if candidate < c_end:
                candidate = ((c_end + SCRATCH_ALIGN - 1) // SCRATCH_ALIGN) * SCRATCH_ALIGN
        offsets[bid] = candidate
        placed.append((start, end, candidate, aligned))
        arena_bytes = max(arena_bytes, candidate + aligned)

    return offsets, arena_bytes

