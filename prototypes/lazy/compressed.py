"""Compressed physical representations for lazy array nodes.

This module defines the `RepKind` integer tag carried on `graph.Node.rep`,
compressed payload classes (`Bitmask`, `Constant`, `Arange`, `Broadcast`,
`Repeat`), and the materialization helpers used at `.gather()`, escaping
reads, and internal NumPy fallbacks. Dense nodes remain unwrapped
`np.ndarray` or `np.generic` objects with `rep == RepKind.DENSE` (`0`).

The design is docs/lazy-compressed-design.md.
"""
from __future__ import annotations

import enum
from typing import Any, Callable

import numpy as np

# Number of boolean elements packed into one `uint64` word.
BITS_PER_WORD = 64
# Number of bytes per `uint64` word.
BYTES_PER_WORD = 8
# NumPy dtype of dense boolean arrays.
BOOL_DTYPE = np.dtype(np.bool_)
# NumPy dtype of packed bitmask words.
WORD_DTYPE = np.dtype(np.uint64)
# NumPy dtype used when viewing packed words as bytes for NumPy pack/unpack fallbacks.
BYTE_DTYPE = np.dtype(np.uint8)
# Bit order used across Arrow, Polars, and `_bitmask.c` CTZ loops.
BIT_ORDER = "little"


class RepKind(enum.IntEnum):
    """Physical representation tag stored on `graph.Node.rep`.

    Dense nodes store plain `np.ndarray` or `np.generic` values in `Node.value`
    with `rep == RepKind.DENSE`. Non-dense nodes store immutable compressed
    objects while computed, or use `rep` as a hint while pending.
    """

    # Plain dense `np.ndarray` or `np.generic`.
    DENSE = 0
    # 1-bit LSB-first packed boolean mask (`Bitmask`).
    BITMASK = 1
    # Zero-byte or small-descriptor symbolic array (reserved for issue 595).
    SYMBOLIC = 2
    # Dictionary-encoded categorical array (reserved for issue 596).
    DICTIONARY = 3
    # Run-end encoded array (reserved for issue 596).
    RLE = 4
    # Fixed-block SIMD bitpacked integer array (reserved for issue 597).
    BITPACKED_INT = 5
    # ALP lossless decimal float64 array (reserved for issue 597 spike).
    ALP_FLOAT = 6


# Lower-case representation names used by `record_graphs()` plain-data snapshots.
REP_NAMES: dict[int, str] = {int(kind): kind.name.lower() for kind in RepKind}

# Process-wide count of compressed-to-dense materializations performed by `materialize_node`.
MATERIALIZATIONS: dict[str, int] = {"count": 0}

# Optional C/SIMD pack and unpack hooks registered by `fuse.enable()`.
_pack_fn: Callable[[np.ndarray], np.ndarray] | None = None
_unpack_fn: Callable[[np.ndarray, int], np.ndarray] | None = None


def set_kernels(pack: Callable[[np.ndarray], np.ndarray] | None,
                unpack: Callable[[np.ndarray, int], np.ndarray] | None) -> None:
    """Register or clear accelerated C/SIMD bitmask pack and unpack functions.

    Args:
        pack: Callable mapping a dense `bool` `ndarray` to a 1D `uint64` word array, or None.
        unpack: Callable mapping `(words, n)` to a 1D `bool` `ndarray` of length `n`, or None.
    """
    global _pack_fn, _unpack_fn
    _pack_fn = pack
    _unpack_fn = unpack


def word_count(size: int) -> int:
    """Return the number of `uint64` words needed to hold `size` packed bits.

    Args:
        size: Logical number of boolean elements (`>= 0`).

    Returns:
        `ceil(size / 64)`.
    """
    return (size + BITS_PER_WORD - 1) // BITS_PER_WORD


def tail_mask(size: int) -> int:
    """Return the bitmask keeping only valid bits in the final `uint64` word.

    Args:
        size: Logical number of boolean elements (`>= 0`).

    Returns:
        Mask with the low `size % 64` bits set, or all 64 bits set when
        `size` is a multiple of 64.
    """
    rem = size & (BITS_PER_WORD - 1)
    return ((1 << rem) - 1) if rem else ((1 << BITS_PER_WORD) - 1)


def _shape_size(shape: tuple[int, ...]) -> int:
    """Return the total number of elements for a concrete logical shape.

    Args:
        shape: Concrete non-negative shape tuple.

    Returns:
        Product of the shape lengths (`1` for a 0-d shape).
    """
    total = 1
    for length in shape:
        total *= int(length)
    return total


def _zero_tail(words: np.ndarray, size: int) -> None:
    """Clear unused padding bits past `size` in the last word of `words`.

    Args:
        words: Writable 1D `uint64` word buffer of length `word_count(size)`.
        size: Logical element count (`>= 0`).
    """
    rem = size & (BITS_PER_WORD - 1)
    if rem and words.size:
        words[-1] &= np.uint64((1 << rem) - 1)


class Bitmask:
    """Immutable 1-bit LSB-first packed boolean array.

    Stores `ceil(size / 64)` `uint64` words in a contiguous buffer. Any trailing
    padding bits past `size` in the last word are strictly zero so word-level
    reductions (`any`, `all`, `count_nonzero`, `nonzero`, `compress`) can scan
    full words without extra bounds masking.
    """

    __slots__ = ("words", "shape", "size")

    # Physical representation tag matching `RepKind.BITMASK`.
    rep: int = int(RepKind.BITMASK)
    # Logical NumPy dtype of a materialized mask.
    dtype: np.dtype = BOOL_DTYPE

    def __init__(self, words: np.ndarray, shape: tuple[int, ...], size: int | None = None,
                 clean: bool = False) -> None:
        """Create a bitmask from a packed `uint64` word buffer and logical shape.

        Args:
            words: 1D C-contiguous `uint64` array of length `word_count(size)`.
                Padding bits beyond `size` must already be zero.
            shape: Logical array shape.
            size: Optional cached element count matching `prod(shape)`.
            clean: When True, caller guarantees `words` is already a valid
                1D C-contiguous `uint64` buffer with zeroed padding bits,
                skipping validation on the hot path.
        """
        if clean:
            self.words = words
            self.shape = shape
            self.size = int(size) if size is not None else _shape_size(shape)
            return
        logical_size = _shape_size(shape) if size is None else int(size)
        expected = word_count(logical_size)
        if words.dtype != WORD_DTYPE or words.ndim != 1 or not words.flags.c_contiguous or words.size != expected:
            raise ValueError(
                f"Bitmask requires contiguous 1D uint64 words of length {expected} for size {logical_size}"
            )
        self.words = words
        self.shape = tuple(int(dim) for dim in shape)
        self.size = logical_size

    @property
    def physical_nbytes(self) -> int:
        """Return backing buffer size in bytes."""
        return int(self.words.nbytes)

    def materialize(self) -> np.ndarray:
        """Unpack into a fresh, owned, C-contiguous dense `bool` `ndarray`.

        Returns:
            Boolean array of shape `self.shape` containing exact `0` / `1` bytes.
        """
        size = self.size
        if size == 0:
            return np.empty(self.shape, dtype=BOOL_DTYPE)
        if _unpack_fn is not None:
            flat = _unpack_fn(self.words, size)
        else:
            raw = np.unpackbits(self.words.view(BYTE_DTYPE), bitorder=BIT_ORDER)[:size]
            flat = raw.view(BOOL_DTYPE).copy()
        return flat.reshape(self.shape) if len(self.shape) != 1 else flat

    @classmethod
    def from_dense(cls, array: np.ndarray) -> "Bitmask":
        """Pack a dense boolean array into a `Bitmask`.

        Args:
            array: Dense `bool` array (dirty byte values 2..255 are treated as True).

        Returns:
            A `Bitmask` with trailing padding bits cleared.
        """
        dense = np.ascontiguousarray(array, dtype=BOOL_DTYPE)
        size = dense.size
        if size == 0:
            return cls(np.empty(0, dtype=WORD_DTYPE), dense.shape, 0)
        if _pack_fn is not None:
            words = _pack_fn(dense)
            return cls(words, dense.shape, size)
        packed = np.packbits(dense.ravel(), bitorder=BIT_ORDER)
        padded_bytes = word_count(size) * BYTES_PER_WORD
        if packed.size < padded_bytes:
            buf = np.zeros(padded_bytes, dtype=BYTE_DTYPE)
            buf[:packed.size] = packed
            words = buf.view(WORD_DTYPE)
        else:
            words = packed.copy().view(WORD_DTYPE)
        _zero_tail(words, size)
        return cls(words, dense.shape, size)

    def __repr__(self) -> str:
        """Return a short diagnostic summary without unpacking."""
        return f"Bitmask(shape={self.shape}, physical_nbytes={self.physical_nbytes})"


class Constant:
    """Immutable zero-byte descriptor for an array filled with one scalar value.

    Stores only `fill_value`, logical `shape`, and `dtype` (`physical_nbytes == 0`).
    Preserves exact IEEE-754 bits including `-0.0` and NaN payloads when
    materialized with `np.full`.
    """

    __slots__ = ("fill_value", "shape", "dtype", "size")

    # Physical representation tag matching `RepKind.SYMBOLIC`.
    rep: int = int(RepKind.SYMBOLIC)

    def __init__(self, fill_value: Any, shape: tuple[int, ...], dtype: np.dtype,
                 size: int | None = None) -> None:
        """Create a constant symbolic array descriptor.

        Args:
            fill_value: Scalar fill value coerced to `dtype`.
            shape: Concrete non-negative logical shape tuple.
            dtype: Logical NumPy element type.
            size: Optional cached product of `shape`.
        """
        resolved_dtype = np.dtype(dtype)
        resolved_shape = tuple(int(dim) for dim in shape)
        self.fill_value = resolved_dtype.type(fill_value) if not isinstance(fill_value, np.generic) or fill_value.dtype != resolved_dtype else fill_value
        self.shape = resolved_shape
        self.dtype = resolved_dtype
        self.size = int(size) if size is not None else _shape_size(resolved_shape)

    @property
    def physical_nbytes(self) -> int:
        """Return backing buffer size in bytes (always 0 for a constant descriptor)."""
        return 0

    def materialize(self) -> np.ndarray:
        """Allocate and fill an owned, writable, C-contiguous dense `ndarray`.

        Returns:
            Dense array of shape `self.shape` and dtype `self.dtype`.
        """
        return np.full(self.shape, self.fill_value, dtype=self.dtype)

    def with_shape(self, shape: tuple[int, ...]) -> "Constant":
        """Return a new `Constant` descriptor with the same fill value and a new shape.

        Args:
            shape: New concrete shape with the same element count.

        Returns:
            A new `Constant` descriptor (`physical_nbytes == 0`).
        """
        return Constant(self.fill_value, shape, self.dtype, self.size)

    def __repr__(self) -> str:
        """Return a short diagnostic summary without allocating."""
        return f"Constant(fill={self.fill_value!r}, shape={self.shape}, dtype={self.dtype})"


class Arange:
    """Immutable zero-byte descriptor for a 1D arithmetic progression (`np.arange`).

    Stores `(start, stop, step, shape, dtype)` (`physical_nbytes == 0`), plus
    NumPy's effective `f64_delta = (start + step) - start` for float64 progressions.
    Materialization delegates directly to `np.arange` to match NumPy's exact bits.
    """

    __slots__ = ("start", "stop", "step", "shape", "dtype", "size", "start_val", "step_val", "f64_delta")

    # Physical representation tag matching `RepKind.SYMBOLIC`.
    rep: int = int(RepKind.SYMBOLIC)

    def __init__(self, start: Any, stop: Any, step: Any, shape: tuple[int, ...],
                 dtype: np.dtype) -> None:
        """Create an `Arange` symbolic descriptor.

        Args:
            start: Start argument as passed to `np.arange`.
            stop: Stop argument as passed to `np.arange`.
            step: Step argument as passed to `np.arange`.
            shape: Pre-validated 1D logical shape `(n,)`.
            dtype: Resolved NumPy element type.
        """
        resolved_dtype = np.dtype(dtype)
        resolved_shape = (int(shape[0]),)
        self.start = start
        self.stop = stop
        self.step = step
        self.shape = resolved_shape
        self.dtype = resolved_dtype
        self.size = resolved_shape[0]
        self.start_val = resolved_dtype.type(start)
        self.step_val = resolved_dtype.type(step)
        if resolved_dtype == np.dtype(np.float64):
            f_start = float(self.start_val)
            f_step = float(self.step_val)
            self.f64_delta = (f_start + f_step) - f_start
        else:
            self.f64_delta = 0.0

    @property
    def physical_nbytes(self) -> int:
        """Return backing buffer size in bytes (always 0 for an `Arange` descriptor)."""
        return 0

    def materialize(self) -> np.ndarray:
        """Generate an owned, writable, C-contiguous dense `ndarray` via `np.arange`.

        Returns:
            Dense 1D array matching `np.arange(start, stop, step, dtype=dtype)`.
        """
        return np.arange(self.start, self.stop, self.step, dtype=self.dtype)

    def __repr__(self) -> str:
        """Return a short diagnostic summary without allocating."""
        return f"Arange(start={self.start!r}, stop={self.stop!r}, step={self.step!r}, size={self.size}, dtype={self.dtype})"


class Broadcast:
    """Immutable symbolic descriptor for a broadcast view (`np.broadcast_to`).

    Holds only the smaller `source` array and target `shape`. Materialization
    returns NumPy's zero-copy read-only broadcast view.
    """

    __slots__ = ("source", "shape", "dtype", "size")

    # Physical representation tag matching `RepKind.SYMBOLIC`.
    rep: int = int(RepKind.SYMBOLIC)

    def __init__(self, source: np.ndarray, shape: tuple[int, ...]) -> None:
        """Create a broadcast symbolic descriptor.

        Args:
            source: Backing dense `ndarray` to broadcast.
            shape: Target broadcast shape.
        """
        self.source = source
        self.shape = tuple(int(dim) for dim in shape)
        self.dtype = source.dtype
        self.size = _shape_size(self.shape)

    @property
    def physical_nbytes(self) -> int:
        """Return backing bytes owned/referenced by `source`."""
        return int(self.source.nbytes)

    def materialize(self) -> np.ndarray:
        """Return a read-only zero-copy `np.broadcast_to` view.

        Returns:
            Read-only `ndarray` view with shape `self.shape`.
        """
        return np.broadcast_to(self.source, self.shape)

    def __repr__(self) -> str:
        """Return a short diagnostic summary."""
        return f"Broadcast(source_shape={self.source.shape}, shape={self.shape}, dtype={self.dtype})"


class Repeat:
    """Immutable symbolic descriptor for a uniform scalar repeat (`np.repeat`).

    Holds only the smaller `source` array, scalar `repeats`, and `axis`.
    """

    __slots__ = ("source", "repeats", "axis", "shape", "dtype", "size")

    # Physical representation tag matching `RepKind.SYMBOLIC`.
    rep: int = int(RepKind.SYMBOLIC)

    def __init__(self, source: np.ndarray, repeats: int, axis: int | None,
                 shape: tuple[int, ...]) -> None:
        """Create a uniform-repeat symbolic descriptor.

        Args:
            source: Backing dense `ndarray`.
            repeats: Non-negative integer repeat count applied uniformly.
            axis: Normalized axis integer, or None for flattened repeat.
            shape: Resulting logical shape.
        """
        self.source = source
        self.repeats = int(repeats)
        self.axis = axis
        self.shape = tuple(int(dim) for dim in shape)
        self.dtype = source.dtype
        self.size = _shape_size(self.shape)

    @property
    def physical_nbytes(self) -> int:
        """Return backing bytes owned/referenced by `source`."""
        return int(self.source.nbytes)

    def materialize(self) -> np.ndarray:
        """Materialize the repeated array using `np.repeat`.

        Returns:
            Dense `ndarray` matching `np.repeat(source, repeats, axis=axis)`.
        """
        return np.repeat(self.source, self.repeats, axis=self.axis)

    def __repr__(self) -> str:
        """Return a short diagnostic summary."""
        return f"Repeat(source_shape={self.source.shape}, repeats={self.repeats}, axis={self.axis}, shape={self.shape})"


# Tuple of all immutable compressed payload classes for fast exact type checks.
_COMPRESSED_TYPES: tuple[type, ...] = (Bitmask, Constant, Arange, Broadcast, Repeat)


def is_compressed(value: Any) -> bool:
    """Return whether `value` is a compressed payload object rather than a dense array.

    Args:
        value: A `Node.value` object.

    Returns:
        True for any compressed payload instance in `_COMPRESSED_TYPES`.
    """
    return type(value) in _COMPRESSED_TYPES


def materialize_value(value: Any) -> Any:
    """Return a dense `ndarray` for a compressed value without mutating any node.

    Args:
        value: A `Node.value` (dense or compressed).

    Returns:
        The dense `ndarray` (freshly materialized for compressed values, or `value` unchanged).
    """
    return value.materialize() if type(value) in _COMPRESSED_TYPES else value


def materialize_node(node: Any, expose: bool = False) -> Any:
    """Materialize a computed compressed node in place and optionally mark it exposed.

    Args:
        node: A `graph.Node` object.
        expose: When True, set `node.exposed = True` so later writes happen in place.

    Returns:
        The node's dense value (`np.ndarray` or `np.generic`), or None if unavailable.
    """
    if node.rep != RepKind.DENSE and node.operation is None and node.failure is None:
        value = node.value
        if type(value) in _COMPRESSED_TYPES:
            dense = value.materialize()
            node.value = dense
            node.rep = int(RepKind.DENSE)
            MATERIALIZATIONS["count"] += 1
    if expose:
        node.exposed = True
    return node.value


def physical_nbytes_of(value: Any) -> int:
    """Return the physical backing byte size of a dense or compressed node value.

    Args:
        value: A `Node.value` (dense `ndarray`, scalar, compressed payload, or None).

    Returns:
        Backing bytes for compressed payloads or `ndarray`, or `0` for scalars and None.
    """
    if type(value) in _COMPRESSED_TYPES:
        return value.physical_nbytes
    if isinstance(value, np.ndarray):
        base = value.base
        return int(base.nbytes if isinstance(base, np.ndarray) else value.nbytes)
    return 0
