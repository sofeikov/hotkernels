"""Bit-exact tape optimizer: local CSE, AOT fused-kernel matching, DCE, and scratch reuse."""
from __future__ import annotations

from typing import Any

import numpy as np

from .replay_ir import (
    PARTIAL_WRITE_OPCODES,
    SCRATCH_ALIGN,
    _BufInfo,
    _fused_table,
    _op_reads_writes,
    _op_writes,
    _replay,
    _root_of,
    _typenum_to_dtype,
)


def _is_f64_contig(bufs: list[_BufInfo], bid: int) -> bool:
    """Return True when `bufs[bid]` is a contiguous float64 buffer."""
    if bid < 0 or bid >= len(bufs):
        return False
    b = bufs[bid]
    return b.typenum == _replay.NPY_DOUBLE and b.contiguous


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

    # Pass 2: Match AOT fused kernels from `_fused.c` (100% bit-exact IEEE operations).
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

        # Pattern B: mul(s, v1) -> add(v0, tmp) or add(tmp, v0) => fuse_add_scaled_f64(v0, v1, s)
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.multiply
            and op.get("subop") in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
            and _is_f64_contig(bufs, op["out"])
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1].get("subop") == _replay.BCAST_CONTIG
            and _is_f64_contig(bufs, ops[i + 1]["out"])
            and _is_f64_contig(bufs, ops[i + 1]["in_bufs"][0])
            and _is_f64_contig(bufs, ops[i + 1]["in_bufs"][1])
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and bufs[op["out"]].kind == _replay.BUF_SCRATCH
            and write_counts.get(op["out"], 0) == 1
            and op["out"] not in view_parents
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
            and "fuse_add_scaled_f64" in fused
        ):
            nxt = ops[i + 1]
            a_in, b_in = nxt["in_bufs"][0], nxt["in_bufs"][1]
            vec_in = op["in_bufs"][1] if op.get("subop") == _replay.BCAST_SCALAR_L else op["in_bufs"][0]
            if (a_in == op["out"] or b_in == op["out"]) and _is_f64_contig(bufs, vec_in):
                v0 = b_in if a_in == op["out"] else a_in
                if op.get("subop") == _replay.BCAST_SCALAR_L:
                    v1 = op["in_bufs"][1]
                    s_id = op.get("in_scalar0")
                    s_val = op.get("c0", 0.0)
                else:
                    v1 = op["in_bufs"][0]
                    s_id = op.get("in_scalar1")
                    s_val = op.get("c1", 0.0)
                cap, n_vecs, n_scals, _ = fused["fuse_add_scaled_f64"]
                nelems = int(np.prod(bufs[nxt["out"]].shape)) if bufs[nxt["out"]].shape else 1
                fused_ops.append({
                    "opcode": _replay.OP_FUSED_ELEM,
                    "fused_cap": cap,
                    "n_vecs": n_vecs,
                    "n_scalars": n_scals,
                    "in_bufs": (v0, v1),
                    "out": nxt["out"],
                    "n": nelems,
                    "in_scalar0": s_id,
                    "c0": s_val,
                })
                i += 2
                continue

        # Pattern C: add(a, b) -> add(tmp, c) => fuse_sum3_f64(a, b, c)
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.add
            and op.get("subop") == _replay.BCAST_CONTIG
            and _is_f64_contig(bufs, op["in_bufs"][0])
            and _is_f64_contig(bufs, op["in_bufs"][1])
            and _is_f64_contig(bufs, op["out"])
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1].get("subop") == _replay.BCAST_CONTIG
            and _is_f64_contig(bufs, ops[i + 1]["in_bufs"][1])
            and _is_f64_contig(bufs, ops[i + 1]["out"])
            and ops[i + 1]["in_bufs"][0] == op["out"]
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and bufs[op["out"]].kind == _replay.BUF_SCRATCH
            and write_counts.get(op["out"], 0) == 1
            and op["out"] not in view_parents
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
            and "fuse_sum3_f64" in fused
        ):
            nxt = ops[i + 1]
            cap, n_vecs, n_scals, _ = fused["fuse_sum3_f64"]
            nelems = int(np.prod(bufs[nxt["out"]].shape)) if bufs[nxt["out"]].shape else 1
            # `fuse_sum3_f64(a, b, c)` computes `a + (b + c)`, so pass `(c, a, b)` for `(a + b) + c`.
            fused_ops.append({
                "opcode": _replay.OP_FUSED_ELEM,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (nxt["in_bufs"][1], op["in_bufs"][0], op["in_bufs"][1]),
                "out": nxt["out"],
                "n": nelems,
            })
            i += 2
            continue

        # Pattern D: maximum(s, v) => fuse_max_s_v_f64(v, s)
        if (
            op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.maximum
            and op.get("subop") in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
            and _is_f64_contig(bufs, op["out"])
            and _root_of(bufs, op["out"]) not in side_effect_roots
            and "fuse_max_s_v_f64" in fused
        ):
            v0 = op["in_bufs"][1] if op.get("subop") == _replay.BCAST_SCALAR_L else op["in_bufs"][0]
            if _is_f64_contig(bufs, v0):
                if op.get("subop") == _replay.BCAST_SCALAR_L:
                    s_id = op.get("in_scalar0")
                    s_val = op.get("c0", 0.0)
                else:
                    s_id = op.get("in_scalar1")
                    s_val = op.get("c1", 0.0)
                cap, n_vecs, n_scals, _ = fused["fuse_max_s_v_f64"]
                nelems = int(np.prod(bufs[op["out"]].shape)) if bufs[op["out"]].shape else 1
                fused_ops.append({
                    "opcode": _replay.OP_FUSED_ELEM,
                    "fused_cap": cap,
                    "n_vecs": n_vecs,
                    "n_scalars": n_scals,
                    "in_bufs": (v0,),
                    "out": op["out"],
                    "n": nelems,
                    "in_scalar0": s_id,
                    "c0": s_val,
                })
                i += 1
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

