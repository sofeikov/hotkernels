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


def _is_f64_contig(bufs: list[_BufInfo], bid: int) -> bool:
    """Return True when `bufs[bid]` is a contiguous float64 buffer."""
    if bid < 0 or bid >= len(bufs):
        return False
    b = bufs[bid]
    return b.typenum == _replay.NPY_DOUBLE and b.contiguous


def _is_f64_buf(bufs: list[_BufInfo], bid: int) -> bool:
    """Return True when `bufs[bid]` is a float64 buffer with rank 1..8 and non-zero size."""
    if bid < 0 or bid >= len(bufs):
        return False
    b = bufs[bid]
    if b.typenum != _replay.NPY_DOUBLE or not (1 <= len(b.shape) <= 8):
        return False
    return all(d > 0 for d in b.shape)


def _is_f64_same_contig(bufs: list[_BufInfo], out_bid: int, in_bids: list[int]) -> bool:
    """Return True when `out_bid` and every buffer in `in_bids` are contiguous float64 of one shape."""
    if not _is_f64_contig(bufs, out_bid):
        return False
    shape = bufs[out_bid].shape
    return all(_is_f64_contig(bufs, bid) and bufs[bid].shape == shape for bid in in_bids)


def _is_elementwise_fusable(op: dict[str, Any], bufs: list[_BufInfo], fuse: Any) -> bool:
    """Return True when `op` can participate in a float64 `fuse.py` elementwise DAG."""
    oc = op["opcode"]
    if oc == _replay.OP_UFUNC_UNARY:
        return (
            op.get("ufunc") in fuse.UNARY
            and _is_f64_buf(bufs, op["in_bufs"][0])
            and _is_f64_buf(bufs, op["out"])
        )
    if oc == _replay.OP_UFUNC_BINARY:
        uf = op.get("ufunc")
        if uf not in fuse.ARITHMETIC and uf not in fuse.COMPARISONS:
            return False
        out_b = op["out"]
        if uf in fuse.COMPARISONS:
            if not (0 <= out_b < len(bufs) and bufs[out_b].typenum == _replay.NPY_BOOL):
                return False
        elif not _is_f64_buf(bufs, out_b):
            return False
        sub = op.get("subop")
        in_bufs = op.get("in_bufs", ())
        if sub == _replay.BCAST_SCALAR_L:
            return len(in_bufs) >= 2 and _is_f64_buf(bufs, in_bufs[1])
        if sub == _replay.BCAST_SCALAR_R:
            return len(in_bufs) >= 1 and _is_f64_buf(bufs, in_bufs[0])
        if len(in_bufs) < 2:
            return False
        b0, b1 = in_bufs[0], in_bufs[1]
        if b0 < 0 and b1 >= 0:
            return _is_f64_buf(bufs, b1)
        if b1 < 0 and b0 >= 0:
            return _is_f64_buf(bufs, b0)
        return _is_f64_buf(bufs, b0) and _is_f64_buf(bufs, b1)
    if oc == _replay.OP_WHERE:
        in_bufs = op.get("in_bufs", ())
        if len(in_bufs) < 3 or not _is_f64_buf(bufs, op["out"]):
            return False
        cond_b, x_b, y_b = in_bufs[0], in_bufs[1], in_bufs[2]
        if not (0 <= cond_b < len(bufs) and bufs[cond_b].typenum == _replay.NPY_BOOL):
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
) -> list[dict[str, Any]]:
    """Fuse float64 elementwise DAGs inside straight-line segments via `fuse.plan_for_outer`.

    Single-kernel small contiguous groups emit `OP_FUSED_ELEM` directly; multi-kernel
    or strided/large groups compile via `_fused.compile_program` and emit `OP_FUSED_PROGRAM`.
    """
    fused = _fused_table()
    exec_cap = _fused_exec_compiled_cap()
    if _fused is None or exec_cap is None or not fused or not hasattr(_fused, "compile_program"):
        return ops

    from . import fuse, rules

    # Fast check: skip importing/running planner if no eligible op exists.
    if not any(_is_elementwise_fusable(op, bufs, fuse) for op in ops):
        return ops

    out_ops: list[dict[str, Any]] = []
    n_ops = len(ops)
    seg_start = 0
    barriers = (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_SET_DYN_CONST)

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
            if _is_elementwise_fusable(op, bufs, fuse):
                for side in (0, 1, 2):
                    if f"in_scalar{side}" in op or f"c{side}" in op or f"c{side}v" in op:
                        k, _s, cv = _scalar_desc_of(op, side)
                        if k == 0:
                            const_floats.add(cv)
            _, w = _op_reads_writes(op)
            if w is not None and _is_elementwise_fusable(op, bufs, fuse):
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
            """Return True when `bid` is a single-write, single-read scratch op safe to inline."""
            if bid not in def_pos:
                return False
            p = def_pos[bid]
            if p >= consumer_idx:
                return False
            if (bid in output_buf_ids or bid in view_parents
                    or bufs[bid].mutated or bufs[bid].kind != _replay.BUF_SCRATCH
                    or write_counts.get(bid, 0) != 1 or read_counts.get(bid, 0) != 1):
                return False
            return True

        consumed: set[int] = set()
        replacements: dict[int, dict[str, Any]] = {}

        # Walk backwards from potential root ops to build maximal fusable DAGs.
        for root_idx in range(len(seg) - 1, -1, -1):
            if root_idx in consumed:
                continue
            root_op = seg[root_idx]
            if not _is_elementwise_fusable(root_op, bufs, fuse):
                continue
            out_b = root_op["out"]
            if _root_of(bufs, out_b) in side_effect_roots:
                continue
            # Do not fuse a pure `np.where` whose condition is already a standalone array
            # unless something else fuses with it; handle `maximum(s, v)` for parity too.
            if bufs[out_b].typenum != _replay.NPY_DOUBLE:
                continue

            todo: list[Any] = []
            node_to_op_idx: dict[int, int] = {}
            leaf_bufs: dict[int, int] = {}
            op_idx_to_node: dict[int, Any] = {}
            counter = [0]

            def _make_leaf(bid: int) -> Any:
                """Create a `fuse.Node` leaf placeholder for tape buffer `bid`."""
                counter[0] += 1
                dtype = _typenum_to_dtype(bufs[bid].typenum)
                node = fuse.Node(counter[0], "array", None, (), {}, bufs[bid].shape, dtype, value=None)
                leaf_bufs[id(node)] = bid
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
                        args.append(_make_leaf(in_b))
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
                            args.append(_make_leaf(in_b))
                    elif sub == _replay.BCAST_SCALAR_R or in_bufs[1] < 0:
                        in_b = in_bufs[0]
                        if _can_inline(in_b, idx) and def_pos[in_b] not in consumed:
                            args.append(_build_node(def_pos[in_b]))
                        else:
                            args.append(_make_leaf(in_b))
                        k, s, cv = _scalar_desc_of(op, 1)
                        args.append(_alloc_placeholder(s) if k == 1 else cv)
                    else:
                        for b in in_bufs[:2]:
                            if _can_inline(b, idx) and def_pos[b] not in consumed:
                                args.append(_build_node(def_pos[b]))
                            else:
                                args.append(_make_leaf(b))
                    call_op = op["ufunc"]
                else:
                    # OP_WHERE
                    cond_b, x_b, y_b = op["in_bufs"][:3]
                    if _can_inline(cond_b, idx) and def_pos[cond_b] not in consumed:
                        args.append(_build_node(def_pos[cond_b]))
                    else:
                        args.append(_make_leaf(cond_b))
                    for side, b in ((0, x_b), (1, y_b)):
                        if b < 0:
                            k, s, cv = _scalar_desc_of(op, side)
                            args.append(_alloc_placeholder(s) if k == 1 else cv)
                        elif _can_inline(b, idx) and def_pos[b] not in consumed:
                            args.append(_build_node(def_pos[b]))
                        else:
                            args.append(_make_leaf(b))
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

            _build_node(root_idx)
            # Only fuse multi-op DAGs, or `maximum(s, v)` (matches existing `fuse_max_s_v_f64` fast path).
            if len(todo) < 2 and not (
                root_op["opcode"] == _replay.OP_UFUNC_BINARY
                and root_op.get("ufunc") is np.maximum
                and root_op.get("subop") in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
            ):
                continue

            # Ensure no intervening op between min(dag) and root_idx writes to any leaf root or out_b.
            dag_indices = set(op_idx_to_node.keys())
            op_idx_to_node.clear()
            todo.reverse()
            min_idx = min(dag_indices)
            leaf_id_list = list(leaf_bufs.values())
            watched_roots = {_root_of(bufs, b) for b in leaf_id_list}
            if not _safe_inplace_overlap(out_b, leaf_id_list):
                continue
            blocked = False
            for mid in range(min_idx, root_idx):
                if mid in dag_indices:
                    continue
                for w in _op_writes(seg[mid]):
                    if _root_of(bufs, w) in watched_roots or _root_of(bufs, w) == _root_of(bufs, out_b):
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue

            planned = fuse.plan_for_outer(todo)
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
                    if isinstance(src, (int, float)):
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

            nelems = int(np.prod(bufs[out_b].shape)) if bufs[out_b].shape else 1
            # Small single-kernel contiguous fast path: invoke kernel directly via OP_FUSED_ELEM.
            if (len(group.steps) == 1
                    and nelems <= fuse.BLOCK_ELEMENTS
                    and len(array_bufs) <= 4
                    and len(scalar_kinds) <= 2
                    and _is_f64_same_contig(bufs, out_b, array_bufs)):
                step = group.steps[0]
                k_ref = step[0]
                fused_meta = _fused.kernels()
                kname = fused_meta[k_ref][0] if isinstance(k_ref, int) and 0 <= k_ref < len(fused_meta) else k_ref
                if isinstance(kname, str) and kname in fused:
                    cap, n_vecs, n_scals, _ = fused[kname]
                    read_idxs = step[2 : 2 + n_vecs]
                    scal_idxs = step[2 + n_vecs : 2 + n_vecs + n_scals]
                    if (n_vecs == len(array_bufs) and n_scals == len(scalar_kinds)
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
                        replacements[root_idx] = new_op
                        consumed.update(dag_indices - {root_idx})
                        continue

            # `_fused.c`'s `exec_program_raw` declines runs shorter than `SHORTEST_RUN = 32`.
            min_run = nelems if _is_f64_same_contig(bufs, out_b, array_bufs) else bufs[out_b].shape[-1]
            if min_run < MIN_FUSED_PROGRAM_ELEMS:
                continue
            try:
                prog_cap = _fused.compile_program(group.steps, group.arrays, len(scalar_kinds))
            except Exception:  # noqa: BLE001 - fall back to unfused ops if compile_program declines
                continue
            replacements[root_idx] = {
                "opcode": _replay.OP_FUSED_PROGRAM,
                "in_bufs": tuple(array_bufs),
                "out": out_b,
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
            consumed.update(dag_indices - {root_idx})

        return [
            replacements[idx] if idx in replacements else op
            for idx, op in enumerate(seg)
            if idx not in consumed
        ]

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
        if fp is not None and "array_bufs" in fp:
            fp["array_bufs"] = tuple(_resolve_remap(remap, b) if b >= 0 else b for b in fp["array_bufs"])
    if op["opcode"] == _replay.OP_FUSED_SCALAR_LOOP:
        flap = op.get("flap", {})
        for step in flap.get("steps", ()):
            kind = int(step.get("kind", -1))
            if kind == _replay.FLAP_LOAD or (remap_writes and kind == _replay.FLAP_STORE):
                bid = step.get("buf")
                if isinstance(bid, int) and bid >= 0 and bid in remap:
                    step["buf"] = _resolve_remap(remap, bid)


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
        if oc in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_SET_DYN_CONST):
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
            cap, n_vecs, n_scals, _ = fused["fuse_sum_squares_f64"]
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
    scratch_pool: dict[tuple[int, tuple[int, ...]], list[tuple[int, int]]] = {}
    buf_remap: dict[int, int] = {}
    scratch_ids = sorted(
        (
            bid for bid, b in enumerate(bufs)
            if b.kind == _replay.BUF_SCRATCH and bid in first_use and bid not in output_buf_ids
        ),
        key=lambda bid: first_use[bid],
    )
    for bid in scratch_ids:
        b = bufs[bid]
        key = (b.typenum, b.shape)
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
                and bufs[w].kind == _replay.BUF_SCRATCH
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
        if bid not in first_use and bufs[bid].kind == _replay.BUF_SCRATCH:
            first_use[bid] = 0
            last_use[bid] = len(ops)
            first_full_write[bid] = False

    # Extend live ranges across enclosing loops and conservatively pin partially
    # initialised buffers so dirty bytes are never overwritten by another slot.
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
                or not first_full_write.get(bid, False)
                or bid in has_partial_write
            ):
                first_use[bid] = min(fu, loop_begin)
                last_use[bid] = max(lu, loop_end)

    for bid in list(first_use):
        if bufs[bid].kind == _replay.BUF_SCRATCH and (
            not first_full_write.get(bid, False) or bid in has_partial_write
        ):
            first_use[bid] = 0
            last_use[bid] = max(last_use[bid], len(ops))

    scratch_ids = [
        bid for bid, b in enumerate(bufs)
        if bid in used_bufs and b.kind == _replay.BUF_SCRATCH and bid not in output_buf_ids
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

