"""Conservative legality checker and IR lowering for temporal blocking of 2D affine stencil loops."""
from __future__ import annotations

import logging
import os
import struct
from typing import Any

from . import dependences
from .replay_ir import (
    _BufInfo,
    _fused_tile_caps,
    _op_reads_writes,
    _op_writes,
    _replay,
    _root_of,
)

log = logging.getLogger(__name__)

# Transform name recorded in `_LOOP_TRANSFORMS` when a loop lowers to `OP_TEMPORAL_STENCIL`.
TEMPORAL_STENCIL_TRANSFORM = "temporal-stencil"
# Environment variable disabling temporal blocking when set to `"0"`.
TEMPORAL_BLOCKING_ENV_VAR = "HOTKERNELS_TEMPORAL_BLOCKING"

# Minimum canonical 2D grid dimensions and interior write box dimensions.
MIN_GRID_DIM = 4
MIN_INTERIOR_DIM = 2

# Maximum halo radius, boundary copy offset distance, and C descriptor array bounds (matching `_replay_internal.h`).
MAX_HALO_RADIUS = 4
MAX_BOUNDARY_COPY_DIST = 3
MAX_TEMPORAL_STATES = 8
MAX_TEMPORAL_CONSTS = 8
MAX_TEMPORAL_SCRATCH_2D = 8
MAX_TEMPORAL_STEPS = 32
MAX_TEMPORAL_BOUNDARIES = 16
MAX_TEMPORAL_OPERANDS = 128

# Supported cyclic rotation lengths for `OP_ROTATE` chains.
SUPPORTED_ROTATE_LENGTHS = (2, 3)

# Element sizes in bytes for float32 and float64.
BYTES_F32 = 4
BYTES_F64 = 8

# Explicit Python API override for temporal blocking; None falls back to env var.
_TEMPORAL_BLOCKING_OVERRIDE: bool | None = None


def set_temporal_blocking(enabled: bool) -> bool:
    """Enable or disable the temporal stencil blocking optimization pass.

    Args:
        enabled: True to enable temporal blocking, False to disable it.

    Returns:
        The active temporal blocking state after applying the change.
    """
    global _TEMPORAL_BLOCKING_OVERRIDE
    _TEMPORAL_BLOCKING_OVERRIDE = bool(enabled)
    return _TEMPORAL_BLOCKING_OVERRIDE


def is_temporal_blocking_enabled() -> bool:
    """Return whether temporal stencil blocking is currently enabled.

    Checks the explicit `set_temporal_blocking` override first, then
    `HOTKERNELS_TEMPORAL_BLOCKING` (`"0"` disables; unset or any other value enables).

    Returns:
        True when temporal blocking is enabled.
    """
    if _TEMPORAL_BLOCKING_OVERRIDE is not None:
        return _TEMPORAL_BLOCKING_OVERRIDE
    return os.environ.get(TEMPORAL_BLOCKING_ENV_VAR, "1") != "0"


def _elem_bytes(typenum: int) -> int:
    """Return byte width for `NPY_FLOAT` or `NPY_DOUBLE`.

    Args:
        typenum: NumPy typenum constant.

    Returns:
        Element size in bytes (4 or 8).
    """
    return BYTES_F32 if typenum == _replay.NPY_FLOAT else BYTES_F64


def _is_c_contig_2d_root(info: _BufInfo, typenum: int, height: int, width: int) -> bool:
    """Check whether `info` is a C-contiguous 2D root buffer matching `(height, width)` and `typenum`.

    Args:
        info: Buffer metadata record.
        typenum: Expected NumPy typenum.
        height: Expected row count.
        width: Expected column count.

    Returns:
        True when `info` is a C-contiguous `(height, width)` root of `typenum`.
    """
    es = _elem_bytes(typenum)
    return (
        info.parent < 0
        and info.kind not in (_replay.BUF_BITMASK, _replay.BUF_UNUSED, _replay.BUF_VIEW)
        and info.typenum == typenum
        and not info.dyn_terms
        and info.len_dyn_idx < 0
        and len(info.shape) == 2
        and info.shape == (height, width)
        and len(info.strides) == 2
        and info.strides == (width * es, es)
    )


def _resolve_root_and_offset(bufs: list[_BufInfo], bid: int) -> tuple[int, int] | None:
    """Resolve `bid` to `(root_id, total_byte_offset)` while rejecting dynamic terms/lengths.

    Args:
        bufs: Tape buffer metadata list.
        bid: Buffer slot ID.

    Returns:
        `(root_id, total_offset)` or None if any ancestor has dynamic terms, dynamic length,
        or an unsupported buffer kind.
    """
    if bid < 0 or bid >= len(bufs):
        return None
    total_off = 0
    cur = bid
    seen: set[int] = set()
    while 0 <= cur < len(bufs):
        if cur in seen:
            return None
        seen.add(cur)
        info = bufs[cur]
        if info.dyn_terms or info.len_dyn_idx >= 0:
            return None
        if info.kind in (_replay.BUF_BITMASK, _replay.BUF_UNUSED):
            return None
        if info.parent < 0:
            return cur, total_off
        total_off += int(info.offset)
        cur = int(info.parent)
    return None


def _resolve_2d_box(
    bufs: list[_BufInfo],
    bid: int,
    height: int,
    width: int,
    elem_bytes: int,
) -> tuple[int, int, int, int, int, bool] | None:
    """Map a 2D root or 1D/2D view on a C-contiguous `(height, width)` root to `(root, r0, r1, c0, c1, is_1d)`.

    Args:
        bufs: Tape buffer metadata list.
        bid: Buffer slot ID.
        height: Canonical grid height.
        width: Canonical grid width.
        elem_bytes: Element size in bytes.

    Returns:
        `(root, r0, r1, c0, c1, is_1d)` or None when `bid` is not a valid unit-step slice.
    """
    resolved = _resolve_root_and_offset(bufs, bid)
    if resolved is None:
        return None
    root, total_off = resolved
    rinfo = bufs[root]
    if (
        len(rinfo.shape) != 2
        or rinfo.shape != (height, width)
        or len(rinfo.strides) != 2
        or rinfo.strides != (width * elem_bytes, elem_bytes)
    ):
        return None
    if total_off < 0 or total_off % elem_bytes != 0:
        return None
    elem_off = total_off // elem_bytes
    start_r = elem_off // width
    start_c = elem_off % width
    b = bufs[bid]
    if len(b.shape) == 2:
        h, w = int(b.shape[0]), int(b.shape[1])
        if h < 1 or w < 1 or b.strides != (width * elem_bytes, elem_bytes):
            return None
        if start_r + h > height or start_c + w > width:
            return None
        return root, start_r, start_r + h, start_c, start_c + w, False
    if len(b.shape) == 1:
        n = int(b.shape[0])
        if n < 1 or len(b.strides) != 1:
            return None
        if b.strides[0] == elem_bytes:
            if start_r >= height or start_c + n > width:
                return None
            return root, start_r, start_r + 1, start_c, start_c + n, True
        if b.strides[0] == width * elem_bytes:
            if start_c >= width or start_r + n > height:
                return None
            return root, start_r, start_r + n, start_c, start_c + 1, True
    return None


def _all_loop_pairs(ops: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return `(begin_idx, end_idx)` pairs for all `OP_LOOP_BEGIN`/`OP_LOOP_END` loops.

    Args:
        ops: Tape instruction list.

    Returns:
        List of `(begin_idx, end_idx)` pairs sorted by `begin_idx`.
    """
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    for idx, op in enumerate(ops):
        oc = op["opcode"]
        if oc == _replay.OP_LOOP_BEGIN:
            stack.append(idx)
        elif oc == _replay.OP_LOOP_END and stack:
            pairs.append((stack.pop(), idx))
    pairs.sort(key=lambda pair: pair[0])
    return pairs


def _compute_post_loop_live_roots(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
    bpos: int,
    epos: int,
    pairs: list[tuple[int, int]],
) -> set[int]:
    """Compute root buffer IDs live after loop `(bpos, epos)` exits.

    Args:
        ops: Full tape ops list.
        bufs: Tape buffer metadata list.
        output_buf_ids: Returned output buffer IDs.
        bpos: Index of candidate loop's `OP_LOOP_BEGIN`.
        epos: Index of candidate loop's `OP_LOOP_END`.
        pairs: All `(begin_idx, end_idx)` loop spans in `ops`.

    Returns:
        Set of root buffer IDs read/returned after `(bpos, epos)` or across enclosing
        outer-loop iterations.
    """
    live: set[int] = {_root_of(bufs, b) for b in output_buf_ids if 0 <= b < len(bufs)}
    ranges: list[tuple[int, int]] = [(epos + 1, len(ops))]
    enclosing = [(ob, oe) for ob, oe in pairs if ob < bpos and epos < oe]
    if enclosing:
        outer_b, _outer_e = min(enclosing, key=lambda pair: pair[0])
        ranges.append((outer_b + 1, bpos))
    for lo, hi in ranges:
        for op in ops[lo:hi]:
            reads, _ = _op_reads_writes(op)
            for bid in reads:
                if 0 <= bid < len(bufs):
                    live.add(_root_of(bufs, bid))
            for bid in _op_writes(op):
                if 0 <= bid < len(bufs):
                    live.add(_root_of(bufs, bid))
    return live


def _extract_rotate_cycle(
    rot_op: dict[str, Any],
    bufs: list[_BufInfo],
) -> tuple[int, ...] | None:
    """Validate `OP_ROTATE` as a single `k`-cycle (`k in (2, 3)`) of non-input root buffers.

    Args:
        rot_op: `OP_ROTATE` instruction dictionary.
        bufs: Tape buffer metadata list.

    Returns:
        Tuple of rotated root IDs in arbitrary cycle order, or None if invalid.
    """
    from_bufs = tuple(int(b) for b in rot_op.get("from_bufs", ()))
    to_bufs = tuple(int(b) for b in rot_op.get("to_bufs", ()))
    k = len(from_bufs)
    if k not in SUPPORTED_ROTATE_LENGTHS or len(to_bufs) != k:
        return None
    if len(set(from_bufs)) != k or len(set(to_bufs)) != k or set(from_bufs) != set(to_bufs):
        return None
    forbidden = (_replay.BUF_INPUT, _replay.BUF_VIEW, _replay.BUF_UNUSED, _replay.BUF_BITMASK)
    for bid in from_bufs:
        if bid < 0 or bid >= len(bufs):
            return None
        b = bufs[bid]
        if b.parent >= 0 or b.kind in forbidden or b.dyn_terms or b.len_dyn_idx >= 0:
            return None
    src_of = dict(zip(to_bufs, from_bufs))
    cycle: list[int] = [from_bufs[0]]
    cur = src_of[from_bufs[0]]
    while cur != from_bufs[0]:
        if cur in cycle:
            return None
        cycle.append(cur)
        cur = src_of[cur]
    if len(cycle) != k:
        return None
    return tuple(cycle)


def _has_identical_preloop_borders(
    ops_before: list[dict[str, Any]],
    bufs: list[_BufInfo],
    rot_cycle: tuple[int, ...],
    enclosing_exists: bool,
    typenum: int,
) -> bool:
    """Verify that all `rot_cycle` buffers hold identical initial contents at loop entry.

    Args:
        ops_before: Tape ops preceding `OP_LOOP_BEGIN`.
        bufs: Tape buffer metadata list.
        rot_cycle: Ordered rotated root buffer IDs.
        enclosing_exists: True when the loop is nested inside an outer loop.
        typenum: Canonical element typenum.

    Returns:
        True when all buffers in `rot_cycle` are provably initialized identically before entry.
    """
    if enclosing_exists:
        return False
    prov: dict[int, tuple[Any, ...]] = {bid: ("init", bid) for bid in range(len(bufs))}
    mut_seq = 0
    for op in ops_before:
        oc = op["opcode"]
        if oc in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_ROTATE):
            mut_seq += 1
            for bid in rot_cycle:
                prov[bid] = ("mut", mut_seq, bid)
            continue
        if oc == _replay.OP_COPY:
            in_b = op.get("in_bufs", ())
            dst = op.get("out", -1)
            if (
                len(in_b) == 1
                and 0 <= in_b[0] < len(bufs)
                and 0 <= dst < len(bufs)
                and bufs[in_b[0]].parent < 0
                and bufs[dst].parent < 0
                and bufs[in_b[0]].shape == bufs[dst].shape
                and bufs[in_b[0]].typenum == bufs[dst].typenum
                and bufs[in_b[0]].strides == bufs[dst].strides
            ):
                prov[dst] = prov[in_b[0]]
                continue
        if oc == _replay.OP_FILL:
            dst = op.get("out", -1)
            if (
                0 <= dst < len(bufs)
                and bufs[dst].parent < 0
                and int(op.get("in_scalar0", -1)) < 0
            ):
                if "c0v" in op and "c0_typenum" in op:
                    val_key: Any = ("bytes", int(op["c0_typenum"]), bytes(op["c0v"]))
                else:
                    val_key = ("f64", struct.pack("=d", float(op.get("c0", 0.0))))
                prov[dst] = ("fill", val_key, typenum)
                continue
        for w in _op_writes(op):
            if 0 <= w < len(bufs):
                mut_seq += 1
                r = _root_of(bufs, w)
                prov[r] = ("mut", mut_seq, r)
    first = prov[rot_cycle[0]]
    return all(prov[bid] == first for bid in rot_cycle[1:])


def _borders_fully_filled(
    height: int,
    width: int,
    int_r0: int,
    int_r1: int,
    int_c0: int,
    int_c1: int,
    boundaries: list[dict[str, Any]],
    state_idx: int,
) -> bool:
    """Return True when constant/scalar `TBOUND_FILL` ops overwrite all border cells of `state_idx`.

    Args:
        height: Canonical grid height.
        width: Canonical grid width.
        int_r0: Inclusive interior start row.
        int_r1: Exclusive interior end row.
        int_c0: Inclusive interior start column.
        int_c1: Exclusive interior end column.
        boundaries: Parsed boundary op dictionaries.
        state_idx: Target state index.

    Returns:
        True when every border cell outside `[int_r0:int_r1, int_c0:int_c1]` is filled.
    """
    state_bds = [bd for bd in boundaries if bd["state_idx"] == state_idx]
    if any(bd["kind"] != _replay.TBOUND_FILL for bd in state_bds):
        return False
    row_cov = [False] * height
    col_cov = [False] * width
    for r in range(int_r0, int_r1):
        row_cov[r] = True
    for c in range(int_c0, int_c1):
        col_cov[c] = True
    for bd in state_bds:
        if bd["axis"] == 0:
            for r in range(bd["lo"], bd["hi"]):
                row_cov[r] = True
        else:
            for c in range(bd["lo"], bd["hi"]):
                col_cov[c] = True
    return all(row_cov) and all(col_cov)


def _op_reads_root(op: dict[str, Any], bufs: list[_BufInfo], target_root: int) -> bool:
    """Return True if `op` reads any buffer whose root is `target_root`.

    Args:
        op: Tape op dict.
        bufs: Tape buffer metadata list.
        target_root: Root buffer ID.

    Returns:
        True if `target_root` is read by `op`.
    """
    reads, _ = _op_reads_writes(op)
    return any(0 <= b < len(bufs) and _root_of(bufs, b) == target_root for b in reads)


def _op_full_writes_root(op: dict[str, Any], target_root: int) -> bool:
    """Return True if `op` completely overwrites `target_root` without reading it.

    Args:
        op: Tape op dict.
        target_root: Root buffer ID.

    Returns:
        True for full non-RMW writes directly to `target_root`.
    """
    if op["opcode"] not in (_replay.OP_FUSED_PROGRAM, _replay.OP_COPY):
        return False
    if op.get("out") != target_root:
        return False
    reads, _ = _op_reads_writes(op)
    return target_root not in reads


def _is_dead_until_overwrite(
    work_ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    start_idx: int,
    scratch_root: int,
) -> bool:
    """Return True if `scratch_root` is not read in `work_ops[start_idx:]` before full overwrite.

    Args:
        work_ops: Non-rotate body ops.
        bufs: Tape buffer metadata list.
        start_idx: Index after the consuming op.
        scratch_root: Temporary root buffer ID.

    Returns:
        True when `scratch_root` has no upward-exposed read from `start_idx`.
    """
    for op in work_ops[start_idx:]:
        if _op_reads_root(op, bufs, scratch_root):
            return False
        if _op_full_writes_root(op, scratch_root):
            return True
    return True


def _parse_boundary_fill(
    op: dict[str, Any],
    bufs: list[_BufInfo],
    state_idx: dict[int, int],
    height: int,
    width: int,
    elem_bytes: int,
    int_box: tuple[int, int, int, int],
    rotate_len: int,
    states: list[int],
) -> dict[str, Any] | None:
    """Parse an `OP_FILL` as a `TBOUND_FILL` boundary condition, or return None.

    Args:
        op: `OP_FILL` tape instruction.
        bufs: Tape buffer metadata list.
        state_idx: Mapping from `STATE` root ID to state slot index.
        height: Canonical grid height.
        width: Canonical grid width.
        elem_bytes: Element byte width.
        int_box: Interior write box `(int_r0, int_r1, int_c0, int_c1)`.
        rotate_len: Cyclic rotation length (0, 2, or 3).
        states: Ordered state root IDs.

    Returns:
        Boundary dictionary ready for C parsing, or None when invalid.
    """
    dst_bid = int(op.get("out", -1))
    box = _resolve_2d_box(bufs, dst_bid, height, width, elem_bytes)
    if box is None:
        return None
    dst_root, r0, r1, c0, c1, _ = box
    if dst_root not in state_idx:
        return None
    if rotate_len > 0 and dst_root != states[-1]:
        return None
    int_r0, int_r1, int_c0, int_c1 = int_box
    if c0 == 0 and c1 == width and (r1 <= int_r0 or r0 >= int_r1):
        axis, lo, hi = 0, r0, r1
    elif r0 == 0 and r1 == height and (c1 <= int_c0 or c0 >= int_c1):
        axis, lo, hi = 1, c0, c1
    else:
        return None
    in_scalar0 = int(op.get("in_scalar0", -1))
    bdict: dict[str, Any] = {
        "kind": int(_replay.TBOUND_FILL),
        "state_idx": int(state_idx[dst_root]),
        "axis": int(axis),
        "lo": int(lo),
        "hi": int(hi),
        "in_scalar0": int(in_scalar0),
    }
    if in_scalar0 < 0:
        if op.get("c0_typenum") is not None and "c0v" in op:
            bdict["c0_typenum"] = int(op["c0_typenum"])
            bdict["c0v"] = op["c0v"]
        else:
            bdict["c0"] = float(op.get("c0", 0.0))
    return bdict


def _parse_boundary_copy(
    src_bid: int,
    dst_bid: int,
    bufs: list[_BufInfo],
    state_idx: dict[int, int],
    height: int,
    width: int,
    elem_bytes: int,
    int_box: tuple[int, int, int, int],
    rotate_len: int,
    states: list[int],
) -> dict[str, Any] | None:
    """Parse an edge copy `src_bid -> dst_bid` as a `TBOUND_COPY`, or return None.

    Args:
        src_bid: Source view buffer ID.
        dst_bid: Destination view buffer ID.
        bufs: Tape buffer metadata list.
        state_idx: Mapping from `STATE` root ID to state slot index.
        height: Canonical grid height.
        width: Canonical grid width.
        elem_bytes: Element byte width.
        int_box: Interior write box `(int_r0, int_r1, int_c0, int_c1)`.
        rotate_len: Cyclic rotation length (0, 2, or 3).
        states: Ordered state root IDs.

    Returns:
        Boundary dictionary ready for C parsing, or None when invalid.
    """
    sbox = _resolve_2d_box(bufs, src_bid, height, width, elem_bytes)
    dbox = _resolve_2d_box(bufs, dst_bid, height, width, elem_bytes)
    if sbox is None or dbox is None:
        return None
    src_root, sr0, sr1, sc0, sc1, _ = sbox
    dst_root, dr0, dr1, dc0, dc1, _ = dbox
    if src_root != dst_root or dst_root not in state_idx:
        return None
    if rotate_len > 0 and dst_root != states[-1]:
        return None
    int_r0, int_r1, int_c0, int_c1 = int_box
    if (
        dc0 == 0 and dc1 == width
        and sc0 == 0 and sc1 == width
        and sr1 - sr0 == 1
        and (dr1 <= int_r0 or dr0 >= int_r1)
    ):
        axis, lo, hi, src_offset = 0, dr0, dr1, sr0
    elif (
        dr0 == 0 and dr1 == height
        and sr0 == 0 and sr1 == height
        and sc1 - sc0 == 1
        and (dc1 <= int_c0 or dc0 >= int_c1)
    ):
        axis, lo, hi, src_offset = 1, dc0, dc1, sc0
    else:
        return None
    if lo <= src_offset < hi:
        return None
    dist = (lo - src_offset) if src_offset < lo else (src_offset - (hi - 1))
    if dist > MAX_BOUNDARY_COPY_DIST:
        return None
    return {
        "kind": int(_replay.TBOUND_COPY),
        "state_idx": int(state_idx[dst_root]),
        "axis": int(axis),
        "lo": int(lo),
        "hi": int(hi),
        "src_offset": int(src_offset),
    }


def _register_const_2d(
    bufs: list[_BufInfo],
    consts_list: list[dict[str, int]],
    const_key_to_idx: dict[tuple[int, int, int], int],
    buf_id: int,
    r_off: int,
    c_off: int,
    height: int,
    width: int,
    domain_typenum: int,
    elem_bytes: int,
) -> int | None:
    """Register or look up a `CONST_2D` entry and return its index.

    Args:
        bufs: Tape buffer metadata list.
        consts_list: Registered `CONST_2D` specification dicts, appended in place.
        const_key_to_idx: Cache mapping `(buf_id, r_off, c_off)` to index in `consts_list`.
        buf_id: Buffer slot ID of the constant 2D array or view.
        r_off: Row offset of `buf_id`'s origin inside the canonical `(height, width)` grid.
        c_off: Column offset of `buf_id`'s origin inside the canonical `(height, width)` grid.
        height: Canonical grid height.
        width: Canonical grid width.
        domain_typenum: Expected NumPy typenum.
        elem_bytes: Element size in bytes.

    Returns:
        Index into `consts_list`, or None if invalid or `MAX_TEMPORAL_CONSTS` would be exceeded.
    """
    key = (buf_id, r_off, c_off)
    if key in const_key_to_idx:
        return const_key_to_idx[key]
    if len(consts_list) >= MAX_TEMPORAL_CONSTS:
        return None
    cb = bufs[buf_id]
    if (
        len(cb.shape) != 2
        or cb.typenum != domain_typenum
        or len(cb.strides) != 2
        or cb.strides[1] != elem_bytes
        or cb.strides[0] < cb.shape[1] * elem_bytes
        or r_off < 0
        or c_off < 0
        or cb.shape[0] <= 0
        or cb.shape[1] <= 0
        or r_off + cb.shape[0] > height
        or c_off + cb.shape[1] > width
    ):
        return None
    cidx = len(consts_list)
    consts_list.append({"buf_id": int(buf_id), "r_off": int(r_off), "c_off": int(c_off)})
    const_key_to_idx[key] = cidx
    return cidx


def _resolve_interior_operand(
    ab: int,
    bufs: list[_BufInfo],
    height: int,
    width: int,
    domain_typenum: int,
    elem_bytes: int,
    int_box: tuple[int, int, int, int],
    snapshot_of: dict[int, int],
    state_set: set[int],
    state_idx: dict[int, int],
    state_roots: list[int],
    has_rotate: bool,
    written_state_this_step: set[int],
    scratch_2d_candidates: set[int],
    defined_scratch_2d: set[int],
    scratch_2d_idx: dict[int, int],
    written_roots_in_work: set[int],
    scratch_1d_candidates: set[int],
    consts_list: list[dict[str, int]],
    const_key_to_idx: dict[tuple[int, int, int], int],
) -> tuple[dict[str, int], tuple[int, int, int, int]] | None:
    """Classify and validate one 2D interior array operand and compute its halo contribution.

    Args:
        ab: Operand buffer slot ID.
        bufs: Tape buffer metadata list.
        height: Canonical grid height.
        width: Canonical grid width.
        domain_typenum: Canonical element typenum.
        elem_bytes: Element size in bytes.
        int_box: Canonical interior box `(int_r0, int_r1, int_c0, int_c1)`.
        snapshot_of: Mapping from elided `SNAPSHOT` root ID to its source `STATE` root ID.
        state_set: Set of `STATE` root IDs.
        state_idx: Mapping from `STATE` root ID to state slot index.
        state_roots: Ordered list of `STATE` root IDs.
        has_rotate: True when the loop terminates with `OP_ROTATE`.
        written_state_this_step: `STATE` roots already written by earlier interior ops in this step.
        scratch_2d_candidates: Candidate `SCRATCH_2D` root IDs.
        defined_scratch_2d: `SCRATCH_2D` roots written earlier in this step.
        scratch_2d_idx: Mapping from `SCRATCH_2D` root ID to tile scratch slot index.
        written_roots_in_work: All root IDs written anywhere in the loop body.
        scratch_1d_candidates: Candidate `SCRATCH_1D` root IDs.
        consts_list: Registered `CONST_2D` specs, updated in place.
        const_key_to_idx: Cache of registered `CONST_2D` keys, updated in place.

    Returns:
        `(operand_dict, (dy_minus, dy_plus, dx_minus, dx_plus))`, or None if invalid.
    """
    int_r0, int_r1, int_c0, int_c1 = int_box
    int_h = int_r1 - int_r0
    int_w = int_c1 - int_c0

    resolved = _resolve_root_and_offset(bufs, ab)
    if resolved is None:
        return None
    root, _off = resolved
    ab_info = bufs[ab]
    if (
        len(ab_info.shape) != 2
        or ab_info.shape != (int_h, int_w)
        or len(ab_info.strides) != 2
        or ab_info.strides[1] != elem_bytes
        or ab_info.strides[0] < int_w * elem_bytes
    ):
        return None

    if root in snapshot_of or root in state_set:
        box = _resolve_2d_box(bufs, ab, height, width, elem_bytes)
        if box is None or box[5]:
            return None
        _r, r0, r1, c0, c1, _ = box
        if r1 - r0 != int_h or c1 - c0 != int_w:
            return None
        if root in snapshot_of:
            st_root = snapshot_of[root]
        else:
            if root in written_state_this_step:
                return None
            st_root = root
        if has_rotate and st_root == state_roots[-1]:
            return None
        dr = r0 - int_r0
        dc = c0 - int_c0
        halo = (max(0, -dr), max(0, dr), max(0, -dc), max(0, dc))
        return (
            {
                "kind": int(_replay.TOPERAND_STATE_CUR),
                "idx": int(state_idx[st_root]),
                "dr": int(dr),
                "dc": int(dc),
            },
            halo,
        )

    if root in scratch_2d_candidates:
        if ab != root or root not in defined_scratch_2d or root not in scratch_2d_idx:
            return None
        return (
            {
                "kind": int(_replay.TOPERAND_SCRATCH_2D),
                "idx": int(scratch_2d_idx[root]),
                "dr": 0,
                "dc": 0,
            },
            (0, 0, 0, 0),
        )

    if root in written_roots_in_work or root in scratch_1d_candidates:
        return None

    r_info = bufs[root]
    if (
        len(r_info.shape) == 2
        and r_info.shape == (height, width)
        and r_info.strides == (width * elem_bytes, elem_bytes)
        and r_info.typenum == domain_typenum
    ):
        box = _resolve_2d_box(bufs, ab, height, width, elem_bytes)
        if box is None or box[5]:
            return None
        _r, r0, r1, c0, c1, _ = box
        dr = r0 - int_r0
        dc = c0 - int_c0
        cidx = _register_const_2d(
            bufs, consts_list, const_key_to_idx, root, 0, 0,
            height, width, domain_typenum, elem_bytes,
        )
        if cidx is None:
            return None
        return (
            {
                "kind": int(_replay.TOPERAND_CONST_2D),
                "idx": int(cidx),
                "dr": int(dr),
                "dc": int(dc),
            },
            (0, 0, 0, 0),
        )

    cidx = _register_const_2d(
        bufs, consts_list, const_key_to_idx, ab, int_r0, int_c0,
        height, width, domain_typenum, elem_bytes,
    )
    if cidx is None:
        return None
    return (
        {
            "kind": int(_replay.TOPERAND_CONST_2D),
            "idx": int(cidx),
            "dr": 0,
            "dc": 0,
        },
        (0, 0, 0, 0),
    )


def _alloc_grid_scratch(
    bufs: list[_BufInfo],
    domain_typenum: int,
    height: int,
    width: int,
    elem_bytes: int,
) -> int:
    """Append a fresh C-contiguous `(height, width)` scratch buffer to `bufs`.

    Args:
        bufs: Tape buffer metadata list, modified in place.
        domain_typenum: Element NumPy typenum.
        height: Grid row count.
        width: Grid column count.
        elem_bytes: Element byte size.

    Returns:
        Buffer slot ID of the newly appended scratch buffer.
    """
    bid = len(bufs)
    bufs.append(_BufInfo(
        kind=_replay.BUF_SCRATCH,
        typenum=domain_typenum,
        shape=(height, width),
        strides=(width * elem_bytes, elem_bytes),
        contiguous=True,
    ))
    return bid


def _try_lower_loop(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
    bpos: int,
    epos: int,
    pairs: list[tuple[int, int]],
) -> tuple[dict[str, Any], list[_BufInfo]] | None:
    """Validate and lower one `STENCIL` loop `[bpos .. epos]` to `OP_TEMPORAL_STENCIL`.

    Leaves `ops` and `bufs` untouched if any legality check fails.

    Args:
        ops: Full tape instruction list after Pass 3 DCE.
        bufs: Tape buffer metadata list.
        output_buf_ids: Buffer IDs returned to callers.
        bpos: Index of `OP_LOOP_BEGIN`.
        epos: Index of matching `OP_LOOP_END`.
        pairs: All `(begin_idx, end_idx)` loop spans in `ops`.

    Returns:
        `(temporal_op, updated_bufs)` on success, or None if the loop is conservatively excluded.
    """
    caps = _fused_tile_caps()
    if caps is None:
        return None
    exec_tile_cap, get_threads_cap = caps

    bop = ops[bpos]
    if bop.get("loop_class") != dependences.STENCIL:
        return None
    count_dyn_idx = int(bop.get("count_dyn_idx", -1))
    n_static = int(bop.get("n", 0))
    if n_static < 0 or (count_dyn_idx < 0 and n_static < 2):
        return None

    body = ops[bpos + 1 : epos]
    if not body:
        return None
    if any(
        op["opcode"] in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_TEMPORAL_STENCIL)
        for op in body
    ):
        return None

    has_rotate = body[-1]["opcode"] == _replay.OP_ROTATE
    if any(op["opcode"] == _replay.OP_ROTATE for op in body[:-1]):
        return None
    work_ops = list(body[:-1] if has_rotate else body)
    if not work_ops:
        return None

    # Fuse any unfused elementwise DAGs inside short-width (`< 32`) stencil loops on a copy.
    work_bufs = list(bufs)
    unfused_ew = (_replay.OP_UFUNC_UNARY, _replay.OP_UFUNC_BINARY, _replay.OP_WHERE)
    if any(op["opcode"] in unfused_ew for op in work_ops):
        from .replay_opt import _fuse_elementwise_dags

        side_effect_roots = {
            bid for bid, info in enumerate(work_bufs)
            if info.kind == _replay.BUF_INPUT and info.mutated
        }
        view_parents = {b.parent for b in work_bufs if b.parent >= 0}
        read_counts: dict[int, int] = {}
        write_counts: dict[int, int] = {}
        for op in ops:
            reads, _ = _op_reads_writes(op)
            for b in reads:
                read_counts[b] = read_counts.get(b, 0) + 1
            for w in _op_writes(op):
                write_counts[w] = write_counts.get(w, 0) + 1
        work_ops = _fuse_elementwise_dags(
            work_ops,
            work_bufs,
            output_buf_ids,
            side_effect_roots,
            view_parents,
            read_counts,
            write_counts,
            allow_short_runs=True,
        )

    allowed_work_opcodes = {_replay.OP_FUSED_PROGRAM, _replay.OP_COPY, _replay.OP_FILL}
    if any(op["opcode"] not in allowed_work_opcodes for op in work_ops):
        return None
    fused_ops = [op for op in work_ops if op["opcode"] == _replay.OP_FUSED_PROGRAM]
    if not fused_ops:
        return None

    # Check dynamic terms/lengths on every referenced buffer and determine uniform typenum.
    domain_typenum: int | None = None
    for op in work_ops:
        reads, written = _op_reads_writes(op)
        all_bids = list(reads) + ([written] if written is not None else [])
        for bid in all_bids:
            if _resolve_root_and_offset(work_bufs, bid) is None:
                return None
        if op["opcode"] == _replay.OP_FUSED_PROGRAM:
            out_b = int(op["out"])
            tn = int(work_bufs[out_b].typenum)
            if tn not in (_replay.NPY_DOUBLE, _replay.NPY_FLOAT):
                return None
            if domain_typenum is None:
                domain_typenum = tn
            elif tn != domain_typenum:
                return None
            fp = op.get("fused_prog")
            if fp is None:
                return None
            if (
                len(fp.get("array_bufs", ())) > MAX_TEMPORAL_OPERANDS
                or len(fp.get("scalar_kinds", ())) > MAX_TEMPORAL_OPERANDS
            ):
                return None
            for ab in fp.get("array_bufs", ()):
                if _resolve_root_and_offset(work_bufs, int(ab)) is None:
                    return None
                if int(work_bufs[int(ab)].typenum) != domain_typenum:
                    return None
            for sk, ss in zip(fp.get("scalar_kinds", ()), fp.get("scalar_slots", ())):
                if sk not in (0, 1, 2):
                    return None
                if sk == 2:
                    if _resolve_root_and_offset(work_bufs, int(ss)) is None:
                        return None
                    sb = work_bufs[int(ss)]
                    nelems = 1
                    for d in sb.shape:
                        nelems *= int(d)
                    if nelems != 1:
                        return None

    if domain_typenum is None:
        return None
    elem_bytes = _elem_bytes(domain_typenum)
    post_loop_live_roots = _compute_post_loop_live_roots(
        ops, work_bufs, output_buf_ids, bpos, epos, pairs,
    )

    # Validate OP_ROTATE if present.
    rot_cycle: tuple[int, ...] = ()
    rotate_len = 0
    written_roots_in_work: set[int] = set()
    for op in work_ops:
        for w in _op_writes(op):
            written_roots_in_work.add(_root_of(work_bufs, w))

    if has_rotate:
        raw_cycle = _extract_rotate_cycle(body[-1], work_bufs)
        if raw_cycle is None:
            return None
        rotate_len = len(raw_cycle)
        rot_set = set(raw_cycle)
        written_rot = [r for r in raw_cycle if r in written_roots_in_work]
        if len(written_rot) != 1:
            return None
        written_state = written_rot[0]
        if written_state in post_loop_live_roots:
            return None
        src_of = dict(zip(
            (int(b) for b in body[-1]["to_bufs"]),
            (int(b) for b in body[-1]["from_bufs"]),
        ))
        ordered: list[int] = []
        cur = src_of[written_state]
        while cur != written_state:
            ordered.append(cur)
            cur = src_of[cur]
        ordered.append(written_state)
        rot_cycle = tuple(ordered)
        state_roots = list(rot_cycle)
    else:
        state_roots = []

    # Check scalar_kinds == 2 buffers are read-only inside the loop.
    for op in fused_ops:
        fp = op["fused_prog"]
        for sk, ss in zip(fp["scalar_kinds"], fp["scalar_slots"]):
            if sk == 2 and _root_of(work_bufs, int(ss)) in written_roots_in_work:
                return None

    # Classify non-rotated written roots into STATE, SNAPSHOT, SCRATCH_2D, SCRATCH_1D.
    snapshot_candidates: set[int] = set()
    scratch_2d_candidates: set[int] = set()
    scratch_1d_candidates: set[int] = set()
    non_rot_states: list[int] = []

    for r in sorted(written_roots_in_work):
        if has_rotate and r in rot_cycle:
            continue
        rb = work_bufs[r]
        if rb.parent >= 0:
            return None
        has_view_write = any(
            _root_of(work_bufs, w) == r and w != r
            for op in work_ops
            for w in _op_writes(op)
        )
        # Identify whether first access to `r` is a read (meaning loop-carried state).
        first_is_read = False
        for op in work_ops:
            reads_r = _op_reads_root(op, work_bufs, r)
            writes_r = any(_root_of(work_bufs, w) == r for w in _op_writes(op))
            if reads_r:
                first_is_read = True
                break
            if writes_r:
                break

        is_temp_candidate = (
            rb.kind == _replay.BUF_SCRATCH
            and r not in post_loop_live_roots
            and not has_view_write
            and not first_is_read
        )
        if not is_temp_candidate:
            if has_rotate:
                return None
            non_rot_states.append(r)
            continue

        if len(rb.shape) == 1:
            scratch_1d_candidates.add(r)
            continue
        if len(rb.shape) != 2 or rb.typenum != domain_typenum:
            return None
        write_ops_for_r = [
            op for op in work_ops
            if any(_root_of(work_bufs, w) == r for w in _op_writes(op))
        ]
        if (
            len(write_ops_for_r) == 1
            and write_ops_for_r[0]["opcode"] == _replay.OP_COPY
            and write_ops_for_r[0]["out"] == r
            and len(write_ops_for_r[0].get("in_bufs", ())) == 1
            and len(rb.shape) == 2
        ):
            src_b = int(write_ops_for_r[0]["in_bufs"][0])
            src_r = _root_of(work_bufs, src_b)
            if (
                src_b == src_r
                and src_r != r
                and work_bufs[src_r].shape == rb.shape
                and work_bufs[src_r].typenum == domain_typenum
            ):
                snapshot_candidates.add(r)
                continue
        scratch_2d_candidates.add(r)

    if not has_rotate:
        state_roots = non_rot_states
    if not state_roots or len(state_roots) > MAX_TEMPORAL_STATES:
        return None

    # Validate uniform (H, W) domain across all STATE roots.
    first_state = work_bufs[state_roots[0]]
    if len(first_state.shape) != 2:
        return None
    height, width = int(first_state.shape[0]), int(first_state.shape[1])
    if height < MIN_GRID_DIM or width < MIN_GRID_DIM:
        return None
    for sr in state_roots:
        sb = work_bufs[sr]
        if not _is_c_contig_2d_root(sb, domain_typenum, height, width):
            return None
        if sb.kind == _replay.BUF_INPUT and not sb.mutated:
            return None

    # Filter snapshot candidates: must match (H, W) and copy from a STATE root (otherwise reject or SCRATCH_2D).
    state_set = set(state_roots)
    for snap_r in list(snapshot_candidates):
        sb = work_bufs[snap_r]
        if not _is_c_contig_2d_root(sb, domain_typenum, height, width):
            snapshot_candidates.remove(snap_r)
            scratch_2d_candidates.add(snap_r)

    state_idx: dict[int, int] = {sr: idx for idx, sr in enumerate(state_roots)}

    # Pre-scan interior STATE writes to determine the single canonical interior box.
    int_box: tuple[int, int, int, int] | None = None
    for op in work_ops:
        if op["opcode"] not in (_replay.OP_FUSED_PROGRAM, _replay.OP_COPY):
            continue
        dst_bid = int(op["out"])
        dst_root = _root_of(work_bufs, dst_bid)
        if dst_root not in state_set:
            continue
        box = _resolve_2d_box(work_bufs, dst_bid, height, width, elem_bytes)
        if box is None:
            return None
        _r, r0, r1, c0, c1, is_1d = box
        if is_1d:
            continue
        if (r1 - r0) < MIN_INTERIOR_DIM or (c1 - c0) < MIN_INTERIOR_DIM:
            continue
        if int_box is None:
            int_box = (r0, r1, c0, c1)
        elif int_box != (r0, r1, c0, c1):
            return None

    if int_box is None:
        return None
    int_r0, int_r1, int_c0, int_c1 = int_box
    int_h = int_r1 - int_r0
    int_w = int_c1 - int_c0

    # Verify SCRATCH_2D and SCRATCH_1D dimensions.
    for sc2 in scratch_2d_candidates:
        b = work_bufs[sc2]
        if (
            b.shape != (int_h, int_w)
            or b.strides != (int_w * elem_bytes, elem_bytes)
        ):
            return None
    for sc1 in scratch_1d_candidates:
        b = work_bufs[sc1]
        if b.typenum != domain_typenum or b.shape not in ((height,), (width,)):
            return None
        if b.strides != (elem_bytes,):
            return None

    # Sequential dataflow verification and IR construction.
    snapshot_of: dict[int, int] = {}
    written_state_this_step: set[int] = set()
    defined_scratch_2d: set[int] = set()
    scratch_2d_list: list[int] = []
    scratch_2d_idx: dict[int, int] = {}
    consts_list: list[dict[str, int]] = []
    const_key_to_idx: dict[tuple[int, int, int], int] = {}
    steps: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []
    in_boundaries = False
    dy_minus = 0
    dy_plus = 0
    dx_minus = 0
    dx_plus = 0

    idx = 0
    while idx < len(work_ops):
        op = work_ops[idx]
        oc = op["opcode"]

        if oc == _replay.OP_FILL:
            bdict = _parse_boundary_fill(
                op, work_bufs, state_idx, height, width, elem_bytes,
                int_box, rotate_len, state_roots,
            )
            if bdict is None or len(boundaries) >= MAX_TEMPORAL_BOUNDARIES:
                return None
            in_boundaries = True
            boundaries.append(bdict)
            idx += 1
            continue

        if oc == _replay.OP_COPY:
            in_b = op.get("in_bufs", ())
            if len(in_b) != 1:
                return None
            src_bid = int(in_b[0])
            dst_bid = int(op["out"])

            # Case 1: SNAPSHOT creation `snap = state.copy()` before `state` is modified.
            if (
                not in_boundaries
                and dst_bid in snapshot_candidates
                and dst_bid not in snapshot_of
                and src_bid in state_set
                and src_bid not in written_state_this_step
                and (not has_rotate or src_bid != state_roots[-1])
            ):
                snapshot_of[dst_bid] = src_bid
                idx += 1
                continue

            # Case 2: Indirect 2-step boundary copy via SCRATCH_1D.
            if dst_bid in scratch_1d_candidates:
                if idx + 1 >= len(work_ops) or work_ops[idx + 1]["opcode"] != _replay.OP_COPY:
                    return None
                next_op = work_ops[idx + 1]
                if tuple(int(b) for b in next_op.get("in_bufs", ())) != (dst_bid,):
                    return None
                if not _is_dead_until_overwrite(work_ops, work_bufs, idx + 2, dst_bid):
                    return None
                final_dst = int(next_op["out"])
                bdict = _parse_boundary_copy(
                    src_bid, final_dst, work_bufs, state_idx, height, width,
                    elem_bytes, int_box, rotate_len, state_roots,
                )
                if bdict is None or len(boundaries) >= MAX_TEMPORAL_BOUNDARIES:
                    return None
                expected_len = width if bdict["axis"] == 0 else height
                if work_bufs[dst_bid].shape != (expected_len,):
                    return None
                in_boundaries = True
                boundaries.append(bdict)
                idx += 2
                continue

            # Case 3: Direct boundary copy on a STATE root edge.
            dst_box = _resolve_2d_box(work_bufs, dst_bid, height, width, elem_bytes)
            if dst_box is not None:
                dst_root, dr0, dr1, dc0, dc1, _ = dst_box
                if dst_root in state_set and (dr0, dr1, dc0, dc1) != int_box:
                    bdict = _parse_boundary_copy(
                        src_bid, dst_bid, work_bufs, state_idx, height, width,
                        elem_bytes, int_box, rotate_len, state_roots,
                    )
                    if bdict is None or len(boundaries) >= MAX_TEMPORAL_BOUNDARIES:
                        return None
                    in_boundaries = True
                    boundaries.append(bdict)
                    idx += 1
                    continue

            # Case 4: Interior 2D copy (`SCRATCH_2D` -> `STATE` or `STATE`/`CONST` -> `STATE`/`SCRATCH_2D`).
            if in_boundaries or len(steps) >= MAX_TEMPORAL_STEPS:
                return None
            resolved_src = _resolve_interior_operand(
                src_bid, work_bufs, height, width, domain_typenum, elem_bytes,
                int_box, snapshot_of, state_set, state_idx, state_roots,
                has_rotate, written_state_this_step, scratch_2d_candidates,
                defined_scratch_2d, scratch_2d_idx, written_roots_in_work,
                scratch_1d_candidates, consts_list, const_key_to_idx,
            )
            if resolved_src is None:
                return None
            src_opd, (dym, dyp, dxm, dxp) = resolved_src
            dy_minus = max(dy_minus, dym)
            dy_plus = max(dy_plus, dyp)
            dx_minus = max(dx_minus, dxm)
            dx_plus = max(dx_plus, dxp)
            dst_root = _root_of(work_bufs, dst_bid)
            if dst_root in state_set:
                if dst_box is None or dst_box[5] or dst_box[1:5] != int_box:
                    return None
                if has_rotate and dst_root != state_roots[-1]:
                    return None
                out_kind = int(_replay.TOUT_STATE)
                out_idx = int(state_idx[dst_root])
                written_state_this_step.add(dst_root)
            elif dst_root in scratch_2d_candidates and dst_bid == dst_root:
                if dst_root not in scratch_2d_idx:
                    if len(scratch_2d_list) >= MAX_TEMPORAL_SCRATCH_2D:
                        return None
                    scratch_2d_idx[dst_root] = len(scratch_2d_list)
                    scratch_2d_list.append(dst_root)
                out_kind = int(_replay.TOUT_SCRATCH_2D)
                out_idx = int(scratch_2d_idx[dst_root])
                defined_scratch_2d.add(dst_root)
            else:
                return None
            steps.append({
                "kind": int(_replay.TSTEP_COPY_2D),
                "out_target_kind": out_kind,
                "out_target_idx": out_idx,
                "src_kind": int(src_opd["kind"]),
                "src_idx": int(src_opd["idx"]),
                "src_dr": int(src_opd["dr"]),
                "src_dc": int(src_opd["dc"]),
            })
            idx += 1
            continue

        # OP_FUSED_PROGRAM interior step.
        if in_boundaries or len(steps) >= MAX_TEMPORAL_STEPS:
            return None
        fp = op["fused_prog"]
        operands: list[dict[str, int]] = []
        for ab in fp["array_bufs"]:
            resolved_opd = _resolve_interior_operand(
                int(ab), work_bufs, height, width, domain_typenum, elem_bytes,
                int_box, snapshot_of, state_set, state_idx, state_roots,
                has_rotate, written_state_this_step, scratch_2d_candidates,
                defined_scratch_2d, scratch_2d_idx, written_roots_in_work,
                scratch_1d_candidates, consts_list, const_key_to_idx,
            )
            if resolved_opd is None:
                return None
            opd, (dym, dyp, dxm, dxp) = resolved_opd
            dy_minus = max(dy_minus, dym)
            dy_plus = max(dy_plus, dyp)
            dx_minus = max(dx_minus, dxm)
            dx_plus = max(dx_plus, dxp)
            operands.append(opd)

        out_bid = int(op["out"])
        out_root = _root_of(work_bufs, out_bid)

        # Check COPY_BACK elision: `T = FUSED(...)` immediately followed by `OP_COPY(T -> state[int_box])`.
        copy_back_state: int | None = None
        if (
            out_root in scratch_2d_candidates
            and out_bid == out_root
            and idx + 1 < len(work_ops)
            and work_ops[idx + 1]["opcode"] == _replay.OP_COPY
            and tuple(int(b) for b in work_ops[idx + 1].get("in_bufs", ())) == (out_root,)
        ):
            next_dst = int(work_ops[idx + 1]["out"])
            next_box = _resolve_2d_box(work_bufs, next_dst, height, width, elem_bytes)
            if (
                next_box is not None
                and not next_box[5]
                and next_box[0] in state_set
                and next_box[1:5] == int_box
                and (not has_rotate or next_box[0] == state_roots[-1])
                and _is_dead_until_overwrite(work_ops, work_bufs, idx + 2, out_root)
            ):
                copy_back_state = next_box[0]

        if copy_back_state is not None:
            out_kind = int(_replay.TOUT_STATE)
            out_idx = int(state_idx[copy_back_state])
            written_state_this_step.add(copy_back_state)
            step_advance = 2
        elif out_root in state_set:
            out_box = _resolve_2d_box(work_bufs, out_bid, height, width, elem_bytes)
            if out_box is None or out_box[5] or out_box[1:5] != int_box:
                return None
            if has_rotate and out_root != state_roots[-1]:
                return None
            out_kind = int(_replay.TOUT_STATE)
            out_idx = int(state_idx[out_root])
            written_state_this_step.add(out_root)
            step_advance = 1
        elif out_root in scratch_2d_candidates and out_bid == out_root:
            if out_root not in scratch_2d_idx:
                if len(scratch_2d_list) >= MAX_TEMPORAL_SCRATCH_2D:
                    return None
                scratch_2d_idx[out_root] = len(scratch_2d_list)
                scratch_2d_list.append(out_root)
            out_kind = int(_replay.TOUT_SCRATCH_2D)
            out_idx = int(scratch_2d_idx[out_root])
            defined_scratch_2d.add(out_root)
            step_advance = 1
        else:
            return None

        steps.append({
            "kind": int(_replay.TSTEP_FUSED),
            "out_target_kind": out_kind,
            "out_target_idx": out_idx,
            "prog_cap": fp["prog_cap"],
            "operands": operands,
            "scalar_kinds": tuple(int(k) for k in fp["scalar_kinds"]),
            "scalar_slots": tuple(int(s) for s in fp["scalar_slots"]),
            "scalar_consts": tuple(float(c) for c in fp["scalar_consts"]),
        })
        idx += step_advance

    if not steps:
        return None
    if has_rotate:
        if state_roots[-1] not in written_state_this_step:
            return None
    elif not all(sr in written_state_this_step for sr in state_roots):
        return None
    max_halo = max(dy_minus, dy_plus, dx_minus, dx_plus)
    if max_halo < 1 or max_halo > MAX_HALO_RADIUS:
        return None

    # Validate border preservation and rotated pre-loop border equality.
    seed_flags: list[int] = []
    if has_rotate:
        dest_idx = rotate_len - 1
        fully_filled = _borders_fully_filled(
            height, width, int_r0, int_r1, int_c0, int_c1, boundaries, dest_idx,
        )
        enclosing_exists = any(ob < bpos and epos < oe for ob, oe in pairs)
        if not fully_filled and not _has_identical_preloop_borders(
            ops[:bpos], work_bufs, rot_cycle, enclosing_exists, domain_typenum,
        ):
            return None
        seed = 0 if fully_filled else 1
        seed_flags = [seed] * rotate_len
    else:
        for s_i in range(len(state_roots)):
            fully_filled = _borders_fully_filled(
                height, width, int_r0, int_r1, int_c0, int_c1, boundaries, s_i,
            )
            seed_flags.append(0 if fully_filled else 1)

    # All legality checks passed — allocate global wave ping-pong buffers in `work_bufs`.
    # Reuse elided SNAPSHOT buffers as ping_buf_id where available.
    snap_by_state: dict[int, int] = {}
    for snap_r, st_r in snapshot_of.items():
        if st_r not in snap_by_state and snap_r not in scratch_2d_idx:
            snap_by_state[st_r] = snap_r

    states_spec: list[dict[str, int]] = []
    rotate_ping_buf = -1
    if has_rotate:
        for s_i, sr in enumerate(state_roots):
            states_spec.append({
                "buf_id": int(sr),
                "ping_buf_id": -1,
                "seed_borders": int(seed_flags[s_i]),
            })
        if rotate_len == 3:
            rotate_ping_buf = _alloc_grid_scratch(
                work_bufs, domain_typenum, height, width, elem_bytes,
            )
    else:
        for s_i, sr in enumerate(state_roots):
            ping_bid = snap_by_state.get(sr)
            if ping_bid is None:
                ping_bid = _alloc_grid_scratch(
                    work_bufs, domain_typenum, height, width, elem_bytes,
                )
            states_spec.append({
                "buf_id": int(sr),
                "ping_buf_id": int(ping_bid),
                "seed_borders": int(seed_flags[s_i]),
            })

    temporal_spec = {
        "exec_tile_cap": exec_tile_cap,
        "get_threads_cap": get_threads_cap,
        "count_dyn_idx": int(count_dyn_idx),
        "n": int(n_static),
        "height": int(height),
        "width": int(width),
        "typenum": int(domain_typenum),
        "int_r0": int(int_r0),
        "int_r1": int(int_r1),
        "int_c0": int(int_c0),
        "int_c1": int(int_c1),
        "dy_minus": int(dy_minus),
        "dy_plus": int(dy_plus),
        "dx_minus": int(dx_minus),
        "dx_plus": int(dx_plus),
        "rotate_len": int(rotate_len),
        "rotate_ping_buf": int(rotate_ping_buf),
        "n_scratch_2d": int(len(scratch_2d_list)),
        "states": states_spec,
        "consts": consts_list,
        "steps": steps,
        "boundaries": boundaries,
    }
    temporal_op = {
        "opcode": int(_replay.OP_TEMPORAL_STENCIL),
        "n": int(n_static),
        "count_dyn_idx": int(count_dyn_idx),
        "temporal_stencil": temporal_spec,
    }
    return temporal_op, work_bufs


def lower_temporal_stencils(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
) -> tuple[list[dict[str, Any]], list[_BufInfo], int]:
    """Lower eligible 2D affine stencil loops into `OP_TEMPORAL_STENCIL` operations.

    Runs after Pass 3 (DCE) and before Pass 4 (scratch reuse) inside `_optimize_tape`.
    Unsupported loops are left completely unchanged.

    Args:
        ops: Optimised tape ops list after Pass 3 DCE.
        bufs: Tape buffer metadata list.
        output_buf_ids: Buffer IDs returned by the traced function.

    Returns:
        `(new_ops, new_bufs, applied_count)` where `applied_count` is the number
        of loops lowered to `OP_TEMPORAL_STENCIL`.
    """
    if _replay is None or _fused_tile_caps() is None:
        return ops, bufs, 0
    if not any(op.get("loop_class") == dependences.STENCIL for op in ops):
        return ops, bufs, 0

    new_ops = list(ops)
    new_bufs = list(bufs)
    applied = 0

    # Process innermost/latest loops first so replacing [bpos..epos] preserves earlier indices.
    pairs = _all_loop_pairs(new_ops)
    for bpos, epos in sorted(pairs, key=lambda pair: pair[0], reverse=True):
        cur_pairs = _all_loop_pairs(new_ops)
        result = _try_lower_loop(new_ops, new_bufs, output_buf_ids, bpos, epos, cur_pairs)
        if result is None:
            continue
        temporal_op, updated_bufs = result
        new_ops[bpos : epos + 1] = [temporal_op]
        new_bufs = updated_bufs
        applied += 1

    return new_ops, new_bufs, applied
