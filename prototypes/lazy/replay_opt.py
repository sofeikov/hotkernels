"""Bit-exact tape optimizer: local CSE, AOT fused-kernel matching, DCE, and scratch reuse."""
from __future__ import annotations

from typing import Any

import numpy as np

from .replay_ir import _BufInfo, _fused_table, _op_reads_writes, _replay, _root_of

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

    # Pass 1: Local CSE for pure unary ufuncs on unmodified buffers (e.g., double `np.exp(ys[t])`).
    unary_cache: dict[tuple[Any, int], int] = {}
    remap: dict[int, int] = {}

    def _remap_buf(bid: int) -> int:
        """Follow CSE remap chain to the canonical buffer ID."""
        while bid in remap:
            bid = remap[bid]
        return bid

    def _apply_remap(op: dict[str, Any]) -> None:
        """Rewrite an op's `in_bufs` through the CSE remap table."""
        if "in_bufs" in op:
            op["in_bufs"] = tuple(_remap_buf(b) for b in op["in_bufs"])

    for op in ops:
        _apply_remap(op)
        reads, written = _op_reads_writes(op)
        if op["opcode"] == _replay.OP_UFUNC_UNARY:
            key = (op["ufunc"], op["in_bufs"][0])
            out_b = op["out"]
            if key in unary_cache and out_b not in output_buf_ids and not bufs[out_b].mutated:
                remap[out_b] = unary_cache[key]
                op["_dead"] = True
                continue
            unary_cache[key] = out_b
        if written is not None:
            # Invalidate any cached unary results depending on `written` or its aliasing views.
            written_root = _root_of(bufs, written)
            stale = [
                k for k, v in unary_cache.items()
                if _root_of(bufs, k[1]) == written_root or _root_of(bufs, v) == written_root
            ]
            for k in stale:
                del unary_cache[k]

    ops = [op for op in ops if not op.get("_dead")]

    # Count buffer reads to identify single-use scratch intermediates for fusion.
    read_counts: dict[int, int] = {}
    for op in ops:
        reads, _ = _op_reads_writes(op)
        for b in reads:
            read_counts[b] = read_counts.get(b, 0) + 1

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
            and ops[i + 1]["opcode"] == _replay.OP_SUM_ALL
            and ops[i + 1]["in_bufs"][0] == op["out"]
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and read_counts.get(op["out"], 0) == 1
            and "fuse_sum_squares_f64" in fused
        ):
            cap, n_vecs, n_scals, _ = fused["fuse_sum_squares_f64"]
            fused_ops.append({
                "opcode": _replay.OP_FUSED_REDUCE,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (op["in_bufs"][0],),
                "out": ops[i + 1]["out"],
                "n": op["n"],
            })
            i += 2
            continue

        # Pattern B: mul(s, v1) -> add(v0, tmp) or add(tmp, v0) => fuse_add_scaled_f64(v0, v1, s)
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.multiply
            and op["subop"] in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1]["subop"] == _replay.BCAST_CONTIG
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
            and "fuse_add_scaled_f64" in fused
        ):
            nxt = ops[i + 1]
            a_in, b_in = nxt["in_bufs"][0], nxt["in_bufs"][1]
            if a_in == op["out"] or b_in == op["out"]:
                v0 = b_in if a_in == op["out"] else a_in
                if op["subop"] == _replay.BCAST_SCALAR_L:
                    v1 = op["in_bufs"][1]
                    s_id = op.get("in_scalar0")
                    s_val = op.get("c0", 0.0)
                else:
                    v1 = op["in_bufs"][0]
                    s_id = op.get("in_scalar1")
                    s_val = op.get("c1", 0.0)
                cap, n_vecs, n_scals, _ = fused["fuse_add_scaled_f64"]
                fused_ops.append({
                    "opcode": _replay.OP_FUSED_ELEM,
                    "fused_cap": cap,
                    "n_vecs": n_vecs,
                    "n_scalars": n_scals,
                    "in_bufs": (v0, v1),
                    "out": nxt["out"],
                    "n": nxt["n"],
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
            and op["subop"] == _replay.BCAST_CONTIG
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1]["subop"] == _replay.BCAST_CONTIG
            and ops[i + 1]["in_bufs"][0] == op["out"]
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
            and "fuse_sum3_f64" in fused
        ):
            nxt = ops[i + 1]
            cap, n_vecs, n_scals, _ = fused["fuse_sum3_f64"]
            # `fuse_sum3_f64(a, b, c)` computes `a + (b + c)`, so pass `(c, a, b)` for `(a + b) + c`.
            fused_ops.append({
                "opcode": _replay.OP_FUSED_ELEM,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (nxt["in_bufs"][1], op["in_bufs"][0], op["in_bufs"][1]),
                "out": nxt["out"],
                "n": nxt["n"],
            })
            i += 2
            continue

        # Pattern D: maximum(s, v) => fuse_max_s_v_f64(v, s) (only when s is finite non-zero or +0.0)
        if (
            op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.maximum
            and op["subop"] in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
            and _root_of(bufs, op["out"]) not in side_effect_roots
            and "fuse_max_s_v_f64" in fused
        ):
            if op["subop"] == _replay.BCAST_SCALAR_L:
                v0 = op["in_bufs"][1]
                s_id = op.get("in_scalar0")
                s_val = op.get("c0", 0.0)
            else:
                v0 = op["in_bufs"][0]
                s_id = op.get("in_scalar1")
                s_val = op.get("c1", 0.0)
            cap, n_vecs, n_scals, _ = fused["fuse_max_s_v_f64"]
            fused_ops.append({
                "opcode": _replay.OP_FUSED_ELEM,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (v0,),
                "out": op["out"],
                "n": op["n"],
                "in_scalar0": s_id,
                "c0": s_val,
            })
            i += 1
            continue

        # Pattern E: matmul(K=1 outer product, a, b -> tmp) + add(acc, tmp -> acc) => OP_OUTER_ADD_K1
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_MATMUL
            and op["k"] == 1
            and op["strides"][0] == 8
            and op["strides"][3] == 8
            and op["strides"][4] == op["m"] * 8
            and op["strides"][5] == 8
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1]["subop"] == _replay.BCAST_CONTIG
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
        ):
            nxt = ops[i + 1]
            acc = nxt["out"]
            a_in, b_in = nxt["in_bufs"][0], nxt["in_bufs"][1]
            if (a_in == acc and b_in == op["out"]) or (b_in == acc and a_in == op["out"]):
                if acc != op["in_bufs"][0] and acc != op["in_bufs"][1]:
                    fused_ops.append({
                        "opcode": _replay.OP_OUTER_ADD_K1,
                        "in_bufs": (op["in_bufs"][0], op["in_bufs"][1]),
                        "out": acc,
                        "n": op["n"],
                        "m": op["m"],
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

    # Pass 3: Dead buffer-op elimination (e.g., dead gather+sub replaced by OP_SCATTER_ADD_2D_ARANGE).
    changed = True
    while changed:
        changed = False
        live_bufs: set[int] = set(output_buf_ids)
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

    # Pass 4: Linear-scan scratch buffer reuse (keeps working set hot in L1 cache).
    first_use: dict[int, int] = {}
    last_use: dict[int, int] = {}
    for idx, op in enumerate(ops):
        reads, written = _op_reads_writes(op)
        for b in _expand_reads(reads):
            if b not in first_use:
                first_use[b] = idx
            last_use[b] = idx
        if written is not None:
            if written not in first_use:
                first_use[written] = idx
            last_use[written] = idx

    # Map each dead scratch buffer to a reusable canonical scratch slot of identical (typenum, shape).
    scratch_pool: dict[tuple[int, tuple[int, ...]], list[tuple[int, int]]] = {}
    buf_remap: dict[int, int] = {}
    scratch_ids = sorted(
        (bid for bid, b in enumerate(bufs) if b.kind == _replay.BUF_SCRATCH and bid in first_use),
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
            if "in_bufs" in op:
                op["in_bufs"] = tuple(buf_remap.get(b, b) for b in op["in_bufs"])
            _, written = _op_reads_writes(op)
            if written is not None and written in buf_remap:
                op["out"] = buf_remap[written]
        for b in bufs:
            seen: set[int] = set()
            while b.parent in buf_remap and b.parent not in seen:
                seen.add(b.parent)
                b.parent = buf_remap[b.parent]

    return ops

