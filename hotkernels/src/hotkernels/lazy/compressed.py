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

# Process-wide counts of compressed-to-dense materializations: `count` for in-place
# `materialize_node` calls and `transient` for temporary `materialize_value` calls.
MATERIALIZATIONS: dict[str, int] = {"count": 0, "transient": 0}

# Optional C/SIMD pack and unpack hooks registered by `fuse.enable()`.
_pack_fn: Callable[[np.ndarray], np.ndarray] | None = None
_unpack_fn: Callable[[np.ndarray, int], np.ndarray] | None = None
# Optional C/SIMD Dictionary and RLE hooks registered by `fuse.enable()`.
_dict_mat_fn: Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None = None
_dict_bincount_fn: Callable[[np.ndarray, int], np.ndarray | None] | None = None
_rle_mat_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray | None] | None = None
_rle_cumsum_mat_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray | None] | None = None


def set_dict_rle_kernels(
    dict_mat: Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None,
    dict_bincount: Callable[[np.ndarray, int], np.ndarray | None] | None,
    rle_mat: Callable[[np.ndarray, np.ndarray, int], np.ndarray | None] | None,
    rle_cumsum_mat: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray | None] | None,
) -> None:
    """Register or clear accelerated C/SIMD Dictionary and RLE materialization hooks."""
    global _dict_mat_fn, _dict_bincount_fn, _rle_mat_fn, _rle_cumsum_mat_fn
    _dict_mat_fn = dict_mat
    _dict_bincount_fn = dict_bincount
    _rle_mat_fn = rle_mat
    _rle_cumsum_mat_fn = rle_cumsum_mat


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

    __slots__ = ("fill_value", "shape", "dtype", "size", "read_only")

    # Physical representation tag matching `RepKind.SYMBOLIC`.
    rep: int = int(RepKind.SYMBOLIC)

    def __init__(self, fill_value: Any, shape: tuple[int, ...], dtype: np.dtype,
                 size: int | None = None, read_only: bool = False) -> None:
        """Create a constant symbolic array descriptor.

        Args:
            fill_value: Scalar fill value coerced to `dtype`.
            shape: Concrete non-negative logical shape tuple.
            dtype: Logical NumPy element type.
            size: Optional cached product of `shape`.
            read_only: True for views such as `np.broadcast_to` whose materialized
                array must be non-writeable.
        """
        resolved_dtype = np.dtype(dtype)
        resolved_shape = tuple(int(dim) for dim in shape)
        resolved_size = int(size) if size is not None else _shape_size(resolved_shape)
        if isinstance(fill_value, np.generic) and fill_value.dtype == resolved_dtype:
            coerced = fill_value
        elif resolved_size == 0:
            # Match NumPy's empty `np.full((0,), fill_value, dtype)`: raises on
            # out-of-range integer literals without casting or warning for nan/inf.
            np.full((0,), fill_value, dtype=resolved_dtype)
            coerced = resolved_dtype.type(0)
        else:
            # Match NumPy's exact `np.full` casting, warnings (emitted once here),
            # exceptions, `-0.0` sign bit, and NaN payloads.
            coerced = np.full((1,), fill_value, dtype=resolved_dtype)[0]
        self.fill_value = coerced
        self.shape = resolved_shape
        self.dtype = resolved_dtype
        self.size = resolved_size
        self.read_only = bool(read_only)

    @property
    def physical_nbytes(self) -> int:
        """Return backing buffer size in bytes (always 0 for a constant descriptor)."""
        return 0

    def materialize(self) -> np.ndarray:
        """Allocate and fill an owned, C-contiguous dense `ndarray`.

        Returns:
            Dense array of shape `self.shape` and dtype `self.dtype`, marked
            read-only when `self.read_only` is True.
        """
        arr = np.full(self.shape, self.fill_value, dtype=self.dtype)
        if self.read_only:
            arr.flags.writeable = False
        return arr

    def with_shape(self, shape: tuple[int, ...]) -> "Constant":
        """Return a new `Constant` descriptor with the same fill value and a new shape.

        Args:
            shape: New concrete shape with the same element count.

        Returns:
            A new `Constant` descriptor (`physical_nbytes == 0`).
        """
        return Constant(self.fill_value, shape, self.dtype, self.size, read_only=self.read_only)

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
        if resolved_dtype.kind == "u" and not isinstance(step, (float, np.floating)) and int(step) < 0:
            # Unsigned dtypes cannot represent a negative step scalar; store Python int.
            self.step_val = int(step)
        else:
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


# Number of distinct code values representable by `uint8` dictionary codes.
_DICT_U8_DOMAIN = 256
# Number of distinct code values representable by `uint16` dictionary codes.
_DICT_U16_DOMAIN = 65_536


class Dictionary:
    """Immutable dictionary-encoded array (`codes` into a compact 1D `palette`).

    `codes` is C-contiguous `uint8` (`|D| <= 256`) or `uint16` (`|D| <= 65_536`).
    `palette_exact` is True only when every palette slot appears at least once
    in `codes`. `_counts_cache` caches `bincount(codes)` across reused queries.
    """

    __slots__ = ("codes", "palette", "shape", "dtype", "size", "palette_exact",
                 "sorted_palette", "_counts_cache")

    # Physical representation tag matching `RepKind.DICTIONARY`.
    rep: int = int(RepKind.DICTIONARY)

    def __init__(self, codes: np.ndarray, palette: np.ndarray, shape: tuple[int, ...] | None = None,
                 size: int | None = None, palette_exact: bool = False,
                 sorted_palette: bool = False, clean: bool = False) -> None:
        """Create a dictionary-encoded payload.

        Args:
            codes: C-contiguous `uint8` or `uint16` code array.
            palette: 1D C-contiguous palette array of length `|D|`.
            shape: Optional logical shape; defaults to `codes.shape`.
            size: Optional cached total element count.
            palette_exact: True if every slot in `palette` is referenced by at least one code.
            sorted_palette: True if `palette` is strictly sorted (e.g. from `unique`).
            clean: Skip validation when caller already guarantees invariants.

        Raises:
            ValueError: If `codes` or `palette` violates layout, dtype, or shape requirements.
            IndexError: If any code in `codes` is greater than or equal to `palette.size`.
        """
        resolved_shape = codes.shape if shape is None else tuple(int(d) for d in shape)
        resolved_size = _shape_size(resolved_shape) if size is None else int(size)
        if not clean:
            if codes.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)) or not codes.flags.c_contiguous:
                raise ValueError("Dictionary codes must be C-contiguous uint8 or uint16")
            if palette.ndim != 1 or not palette.flags.c_contiguous:
                raise ValueError("Dictionary palette must be a 1D C-contiguous array")
            if codes.size != resolved_size:
                raise ValueError(f"Dictionary codes size {codes.size} does not match shape {resolved_shape}")
            domain = _DICT_U8_DOMAIN if codes.dtype == np.dtype(np.uint8) else _DICT_U16_DOMAIN
            if codes.size > 0 and palette.size < domain:
                if palette.size == 0:
                    raise IndexError("Dictionary palette is empty for non-empty codes")
                max_code = int(codes.max())
                if max_code >= palette.size:
                    raise IndexError(
                        f"Dictionary code {max_code} is out of bounds for palette of size {palette.size}"
                    )
        self.codes = codes
        self.palette = palette
        self.shape = resolved_shape
        self.dtype = palette.dtype
        self.size = resolved_size
        self.palette_exact = bool(palette_exact)
        self.sorted_palette = bool(sorted_palette)
        self._counts_cache: np.ndarray | None = None

    @property
    def physical_nbytes(self) -> int:
        """Return backing bytes for `codes` plus `palette`."""
        return int(self.codes.nbytes + self.palette.nbytes)

    @property
    def has_counts(self) -> bool:
        """Return whether the counts of the codes are already known, so that `counts()` is free."""
        return self._counts_cache is not None

    def counts(self) -> np.ndarray:
        """Return cached per-palette-slot occurrence counts (`int64[|D|]`)."""
        if self._counts_cache is None:
            if _dict_bincount_fn is not None:
                res = _dict_bincount_fn(self.codes, self.palette.size)
                if res is not None:
                    self._counts_cache = res
                    return res
            self._counts_cache = np.bincount(self.codes.ravel(), minlength=self.palette.size).astype(np.int64, copy=False)
        return self._counts_cache

    def used_mask(self) -> np.ndarray:
        """Return a boolean mask over `palette` indicating slots present in `codes`."""
        if self.palette_exact:
            return np.ones(self.palette.size, dtype=BOOL_DTYPE)
        return self.counts() > 0

    def with_palette(self, new_palette: np.ndarray, *, sorted_palette: bool = False) -> "Dictionary":
        """Return a new `Dictionary` sharing `self.codes` and cached counts with `new_palette`."""
        out = Dictionary(self.codes, new_palette, self.shape, self.size,
                         palette_exact=self.palette_exact, sorted_palette=sorted_palette, clean=True)
        out._counts_cache = self._counts_cache
        return out

    def materialize(self) -> np.ndarray:
        """Decode into a contiguous dense `ndarray` matching `palette[codes]`."""
        if self.size == 0:
            return np.empty(self.shape, dtype=self.dtype)
        if _dict_mat_fn is not None:
            out = _dict_mat_fn(self.codes, self.palette)
            if out is not None:
                return out.reshape(self.shape) if out.shape != self.shape else out
        return self.palette[self.codes].reshape(self.shape)

    def __repr__(self) -> str:
        """Return a short diagnostic summary without decoding."""
        return (f"Dictionary(shape={self.shape}, dtype={self.dtype}, "
                f"card={self.palette.size}, physical_nbytes={self.physical_nbytes})")


class RLE:
    """Immutable Apache Arrow Run-End Encoded array (`values`, `run_ends`).

    `run_ends` holds strictly increasing cumulative end offsets (`int64` or
    `int32`) with `run_ends[-1] == size` for non-empty arrays.
    """

    __slots__ = ("values", "run_ends", "shape", "dtype", "size")

    # Physical representation tag matching `RepKind.RLE`.
    rep: int = int(RepKind.RLE)

    def __init__(self, values: np.ndarray, run_ends: np.ndarray, shape: tuple[int, ...] | None = None,
                 size: int | None = None, clean: bool = False) -> None:
        """Create an Arrow-compatible RLE payload."""
        if not clean:
            if values.ndim != 1 or not values.flags.c_contiguous:
                raise ValueError("RLE values must be a 1D C-contiguous array")
            if run_ends.ndim != 1 or not run_ends.flags.c_contiguous or run_ends.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
                raise ValueError("RLE run_ends must be a 1D C-contiguous int32 or int64 array")
            if values.size != run_ends.size:
                raise ValueError("RLE values and run_ends must have the same length")
            if run_ends.size > 0 and np.any(np.diff(run_ends) <= 0):
                raise ValueError("RLE run_ends must be strictly increasing")
        resolved_size = (int(run_ends[-1]) if run_ends.size else 0) if size is None else int(size)
        resolved_shape = (resolved_size,) if shape is None else tuple(int(d) for d in shape)
        if not clean and run_ends.size > 0 and int(run_ends[-1]) != resolved_size:
            raise ValueError(f"RLE run_ends[-1] ({int(run_ends[-1])}) != size ({resolved_size})")
        self.values = values
        self.run_ends = run_ends
        self.shape = resolved_shape
        self.dtype = values.dtype
        self.size = resolved_size

    @property
    def num_runs(self) -> int:
        """Return number of encoded runs."""
        return int(self.values.size)

    @property
    def physical_nbytes(self) -> int:
        """Return backing bytes for `values` plus `run_ends`."""
        return int(self.values.nbytes + self.run_ends.nbytes)

    def run_lengths(self) -> np.ndarray:
        """Return per-run element counts as `int64[R]`."""
        if self.values.size == 0:
            return np.empty(0, dtype=np.int64)
        ends = self.run_ends.astype(np.int64, copy=False)
        return np.diff(ends, prepend=0)

    def with_values(self, new_values: np.ndarray) -> "RLE":
        """Return a new `RLE` sharing `self.run_ends` with `new_values`."""
        return RLE(new_values, self.run_ends, self.shape, self.size, clean=True)

    def materialize(self) -> np.ndarray:
        """Expand into a contiguous dense `ndarray`."""
        if self.size == 0:
            return np.empty(self.shape, dtype=self.dtype)
        ends_i64 = self.run_ends if self.run_ends.dtype == np.dtype(np.int64) else self.run_ends.astype(np.int64)
        if _rle_mat_fn is not None:
            out = _rle_mat_fn(self.values, ends_i64, self.size)
            if out is not None:
                return out.reshape(self.shape) if out.shape != self.shape else out
        return np.repeat(self.values, self.run_lengths()).reshape(self.shape)

    def __repr__(self) -> str:
        """Return a short diagnostic summary without expanding."""
        return f"RLE(shape={self.shape}, dtype={self.dtype}, runs={self.num_runs}, physical_nbytes={self.physical_nbytes})"


class RLELinear:
    """Exact O(R) representation for integer `cumsum(RLE)`.

    Element `j` in run `i` (with start `s = 0 if i == 0 else run_ends[i - 1]`)
    equals `bases[i] + (j - s) * steps[i]` modulo 64-bit integer width.
    """

    __slots__ = ("bases", "steps", "run_ends", "shape", "dtype", "size")

    # Physical representation tag matching `RepKind.RLE`.
    rep: int = int(RepKind.RLE)

    def __init__(self, bases: np.ndarray, steps: np.ndarray, run_ends: np.ndarray,
                 shape: tuple[int, ...], dtype: np.dtype, size: int | None = None) -> None:
        """Create an `RLELinear` payload representing exact integer `cumsum` of an `RLE`."""
        self.bases = bases
        self.steps = steps
        self.run_ends = run_ends
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self.size = _shape_size(self.shape) if size is None else int(size)

    @property
    def physical_nbytes(self) -> int:
        """Return backing bytes for `bases`, `steps`, and `run_ends`."""
        return int(self.bases.nbytes + self.steps.nbytes + self.run_ends.nbytes)

    def last(self) -> np.generic:
        """Return the final cumulative sum element in O(1)."""
        if self.size == 0:
            return self.dtype.type(0)
        start = 0 if self.run_ends.size == 1 else int(self.run_ends[-2])
        end = int(self.run_ends[-1])
        val = int(self.bases[-1]) + (end - 1 - start) * int(self.steps[-1])
        return self.dtype.type(val & ((1 << 64) - 1) if self.dtype.kind == "u" else _wrap_i64(val))

    def materialize(self) -> np.ndarray:
        """Expand into a contiguous dense `ndarray`."""
        if self.size == 0:
            return np.empty(self.shape, dtype=self.dtype)
        if self.dtype == np.dtype(np.int64) and _rle_cumsum_mat_fn is not None:
            out = _rle_cumsum_mat_fn(self.bases, self.steps, self.run_ends, self.size)
            if out is not None:
                return out.reshape(self.shape) if out.shape != self.shape else out
        flat = np.empty(self.size, dtype=self.dtype)
        start = 0
        for r in range(self.run_ends.size):
            end = int(self.run_ends[r])
            idx = np.arange(end - start, dtype=np.int64)
            flat[start:end] = (self.bases[r] + idx * self.steps[r]).astype(self.dtype, copy=False)
            start = end
        return flat.reshape(self.shape)

    def __repr__(self) -> str:
        """Return a short diagnostic summary without expanding."""
        return f"RLELinear(shape={self.shape}, dtype={self.dtype}, runs={self.run_ends.size})"


def _wrap_i64(val: int) -> int:
    """Wrap arbitrary-precision integer to signed 64-bit two's complement."""
    wrapped = val & ((1 << 64) - 1)
    return wrapped - (1 << 64) if wrapped >= (1 << 63) else wrapped


# Optional C/SIMD prefix probe hooks registered by `fuse.enable()`.
_probe_dict_fn: Callable[[np.ndarray, int, int], int | None] | None = None
_probe_rle_fn: Callable[[np.ndarray, int], int | None] | None = None
# Optional C/SIMD bitpacked integer hooks registered by `fuse.enable()`.
_bp_encode_fn: Callable[[np.ndarray, int], tuple[tuple[np.ndarray, ...], bool]] | None = None
_bp_decode_fn: Callable[..., np.ndarray] | None = None
_bp_probe_fn: Callable[[np.ndarray, int, int], float | None] | None = None


def set_probe_kernels(
    probe_dict: Callable[[np.ndarray, int, int], int | None] | None,
    probe_rle: Callable[[np.ndarray, int], int | None] | None,
) -> None:
    """Register or clear C prefix probe hooks for opt-in encoding."""
    global _probe_dict_fn, _probe_rle_fn
    _probe_dict_fn = probe_dict
    _probe_rle_fn = probe_rle


def set_bitpacked_kernels(
    encode: Callable[[np.ndarray, int], tuple[tuple[np.ndarray, ...], bool]] | None,
    decode: Callable[..., np.ndarray] | None,
    probe: Callable[[np.ndarray, int, int], float | None] | None,
) -> None:
    """Register or clear C/SIMD bitpacked integer encode, decode, and probe hooks.

    Args:
        encode: Callable mapping `(int_arr, forced_mode)` to
            `(buffers, sorted_blocks)`, with the buffers in the order of
            `BitpackedInt.buffers`, or None.
        decode: Callable mapping those buffers, the element count and the tag of
            the element type to a 1D `ndarray`, or None.
        probe: Callable mapping `(int_arr, forced_mode, blocks)` to the bits for each value
            over that many blocks spread over the array, or None.
    """
    global _bp_encode_fn, _bp_decode_fn, _bp_probe_fn
    _bp_encode_fn = encode
    _bp_decode_fn = decode
    _bp_probe_fn = probe


# Block size and encoding mode tags matching `_bitpacked.h`.
BP_BLOCK_SIZE = 1024
BP_MODE_FOR = 0
BP_MODE_DELTA = 1
_I64_DTYPE = np.dtype(np.int64)
# Element types that are packed, and their tags in `_bitpacked.h`.
BP_ELEMENT_TYPES = {_I64_DTYPE: 0, np.dtype(np.int32): 1, np.dtype(np.uint32): 2}
# Most bits for each value, by the bytes of an element, for which packing pays by default.
BP_MAX_BITS = {8: 24, 4: 16}


class BitpackedInt:
    """Immutable `int64`, `int32` or `uint32` array packed in blocks of 1,024 values.

    The 32-bit types are packed as the `int64` values they stand for, so only
    `dtype` tells them apart.

    A block stores residuals of `bit_widths[b]` bits, in one of two forms, with
    all arithmetic modulo 2**64:

    - `BP_MODE_FOR`: `x[k] = base + r[k]`, where `base` is the block's minimum.
    - `BP_MODE_DELTA`: `x[k] = base + step * k + r[0] + ... + r[k]`, where
      `base` is the block's first value and `step` its smallest difference.

    `payload[offsets[b]:offsets[b + 1]]` holds the residuals in the layout of
    `_fused/_bp256.h`. `mins` and `maxs` are the block's true extremes.

    A residual that does not fit is packed as 0 and is a patch: entries
    `patch_ends[b]:patch_ends[b + 1]` of `patch_at` and `patch_values` give the
    positions in block `b` and the residuals modulo 2**64. In a block with
    patches, `base` (`step`) is the smallest value (difference) not patched.
    """

    BLOCK_SIZE = BP_BLOCK_SIZE
    MODE_FOR = BP_MODE_FOR
    MODE_DELTA = BP_MODE_DELTA

    __slots__ = ("payload", "bases", "steps", "mins", "maxs", "bit_widths", "modes", "offsets",
                 "patch_ends", "patch_at", "patch_values", "shape", "size", "sorted_blocks", "dtype")

    # Physical representation tag matching `RepKind.BITPACKED_INT`.
    rep: int = int(RepKind.BITPACKED_INT)

    def __init__(self, payload: np.ndarray, bases: np.ndarray, steps: np.ndarray, mins: np.ndarray,
                 maxs: np.ndarray, bit_widths: np.ndarray, modes: np.ndarray, offsets: np.ndarray,
                 patch_ends: np.ndarray, patch_at: np.ndarray, patch_values: np.ndarray, shape: tuple[int, ...], size: int | None = None, sorted_blocks: bool = False,
                 dtype: np.dtype = _I64_DTYPE) -> None:
        """Create a bit-packed payload from encoded block buffers.

        Args:
            payload: 1D C-contiguous `uint8` packed bytes buffer.
            bases: `int64` base of each block.
            steps: `int64` smallest difference of each `BP_MODE_DELTA` block, 0 for the others.
            mins: `int64` smallest value of each block.
            maxs: `int64` largest value of each block.
            bit_widths: `uint8` bits of a residual in each block (`0..64`).
            modes: `uint8` form of each block.
            offsets: `uint64` byte offset of each block, and the payload's length after the last.
            patch_ends: `uint64` number of patches before each block, and their total after the last.
            patch_at: `uint16` position of each patch in its block, rising within a block.
            patch_values: `uint64` residual of each patch, modulo 2**64.
            shape: Logical array shape.
            size: Optional cached total element count matching `prod(shape)`.
            sorted_blocks: True when the full array is globally non-decreasing.
            dtype: Element type of the array, one of `BP_ELEMENT_TYPES`.
        """
        self.payload = payload
        self.bases = bases
        self.steps = steps
        self.mins = mins
        self.maxs = maxs
        self.bit_widths = bit_widths
        self.modes = modes
        self.offsets = offsets
        self.patch_ends = patch_ends
        self.patch_at = patch_at
        self.patch_values = patch_values
        self.shape = tuple(int(dim) for dim in shape)
        self.size = _shape_size(self.shape) if size is None else int(size)
        self.sorted_blocks = bool(sorted_blocks)
        self.dtype = np.dtype(dtype)

    @property
    def buffers(self) -> tuple[np.ndarray, ...]:
        """Return the arrays in the order the C kernels take them, which is that of `bp_col`."""
        return (self.payload, self.bases, self.steps, self.mins, self.maxs, self.bit_widths, self.modes, self.offsets,
                self.patch_ends, self.patch_at, self.patch_values)

    @property
    def num_blocks(self) -> int:
        """Return number of encoded 1,024-element blocks."""
        return int(self.bases.size)

    @property
    def physical_nbytes(self) -> int:
        """Return total backing bytes for payload and block metadata."""
        return int(sum(buffer.nbytes for buffer in self.buffers))

    def _unpack_python(self) -> np.ndarray:
        """Decode all blocks into a 1D array without the C kernels."""
        out = np.empty(self.size, dtype=_I64_DTYPE)
        for blk in range(self.bases.size):
            start = blk * self.BLOCK_SIZE
            count = min(self.BLOCK_SIZE, self.size - start)
            raw = self.payload[int(self.offsets[blk]):int(self.offsets[blk + 1])]
            residuals = _bp_unpack_for_python(raw, count, int(self.bit_widths[blk]))
            patches = slice(int(self.patch_ends[blk]), int(self.patch_ends[blk + 1]))
            residuals[self.patch_at[patches]] = self.patch_values[patches]
            values = np.full(count, self.bases[blk], dtype=_I64_DTYPE).view(np.uint64)
            if int(self.modes[blk]) == self.MODE_DELTA:
                values += np.arange(count, dtype=np.uint64) * self.steps[blk:blk + 1].view(np.uint64)
                residuals = np.cumsum(residuals, dtype=np.uint64)
            out[start:start + count] = (values + residuals).view(_I64_DTYPE)
        return out.astype(self.dtype, copy=False)

    def materialize(self) -> np.ndarray:
        """Decode into a fresh, owned, C-contiguous dense `ndarray`.

        Returns:
            Dense array of shape `self.shape`.
        """
        if self.size == 0:
            return np.empty(self.shape, dtype=self.dtype)
        if _bp_decode_fn is None:
            flat = self._unpack_python()
        else:
            flat = _bp_decode_fn(*self.buffers, self.size, BP_ELEMENT_TYPES[self.dtype])
        return flat.reshape(self.shape) if flat.shape != self.shape else flat

    def __repr__(self) -> str:
        """Return a short diagnostic summary without decoding."""
        return (f"BitpackedInt(shape={self.shape}, dtype={self.dtype}, blocks={self.num_blocks}, "
                f"patches={self.patch_at.size}, sorted={self.sorted_blocks}, physical_nbytes={self.physical_nbytes})")


# Values in a group: the part of a block that can be decoded alone. Bits of a row, as in `_bp256.h`.
BP_GROUP_SIZE = 256
BP_ROW_BITS = 256


def _bp_unpack_for_python(raw: np.ndarray, count: int, width: int) -> np.ndarray:
    """Unpack the residuals of one block by the definition of the layout in `_bp256.h`.

    Args:
        raw: The block's `uint8` payload.
        count: Values in the block.
        width: Bits of each residual (`0..64`).

    Returns:
        `count` residuals as `uint64`.
    """
    if width == 0:
        return np.zeros(count, dtype=np.uint64)
    lane_bits = next(bits for bits in (8, 16, 32, 64) if width <= bits)
    lanes = BP_ROW_BITS // lane_bits
    words = raw.view(f"u{lane_bits // 8}").reshape(-1, lanes)
    mask = (1 << width) - 1
    out = np.empty(count, dtype=np.uint64)
    for idx in range(count):
        group, at = divmod(idx, BP_GROUP_SIZE)
        row, lane = divmod(at, lanes)
        word, shift = divmod(row * width, lane_bits)
        field = int(words[group * width + word, lane]) >> shift
        if shift + width > lane_bits:
            field |= int(words[group * width + word + 1, lane]) << (lane_bits - shift)
        out[idx] = field & mask
    return out


# Optional C/SIMD decimal float64 encode, decode, and probe hooks registered by `fuse.enable()`.
_dec_encode_fn: Callable[[np.ndarray, int], tuple[np.ndarray, ...]] | None = None
_dec_decode_fn: Callable[..., np.ndarray] | None = None
_dec_probe_fn: Callable[[np.ndarray, int], float | None] | None = None


def set_decimal_kernels(
    encode: Callable[[np.ndarray, int], tuple[np.ndarray, ...]] | None,
    decode: Callable[..., np.ndarray] | None,
    probe: Callable[[np.ndarray, int], float | None] | None,
) -> None:
    """Register or clear C/SIMD decimal float64 encode, decode, and probe hooks.

    Args:
        encode: Callable mapping `(f64_arr, samples)` to the 10 buffers in
            `DecimalFloat.buffers` order, or None.
        decode: Callable mapping those 10 buffers and the element count to a 1D
            `float64` `ndarray`, or None.
        probe: Callable mapping `(f64_arr, samples)` to estimated bits per value,
            or None.
    """
    global _dec_encode_fn, _dec_decode_fn, _dec_probe_fn
    _dec_encode_fn = encode
    _dec_decode_fn = decode
    _dec_probe_fn = probe


# Block size, decoder mode tags, and default probe cutoff matching `_decimal.h`.
DEC_BLOCK_SIZE = 1024
DEC_MODE_DIV = 0
DEC_MODE_MUL = 1
DEC_MODE_INT = 2
DEC_MODE_RAW = 3
# Default cutoff in bits per value (exceptions included) for packing decimal float64 arrays.
# At 16 bits, comparisons beat dense lazy by 2.4x-3.2x on both CPUs; at 20.9 bits (19b + 2% exc),
# M1 Pro falls behind dense lazy.
DEC_MAX_BITS = 20.0
_F64_DTYPE = np.dtype(np.float64)
_U64_DTYPE = np.dtype(np.uint64)
_DEC_F10: tuple[float, ...] = tuple(10.0**k for k in range(19))
_DEC_IF10: tuple[float, ...] = (
    1.0, 0.1, 0.01, 0.001, 0.0001, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9,
    1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18,
)


class DecimalFloat:
    """Immutable decimal `float64` array packed in blocks of 1,024 values.

    Each block stores either raw IEEE-754 doubles (`DEC_MODE_RAW`) or scaled
    integers `q` packed with `_bp256.h` above `bases[b]`, with non-decimal,
    special (`-0.0`, NaN, inf, subnormal), and outlier elements kept as exact
    64-bit IEEE-754 patterns in `(exc_pos, exc_bits)`.

    Scalar and range comparisons execute directly on the packed integer
    residuals without decoding packed values.
    """

    BLOCK_SIZE = DEC_BLOCK_SIZE
    MODE_DIV = DEC_MODE_DIV
    MODE_MUL = DEC_MODE_MUL
    MODE_INT = DEC_MODE_INT
    MODE_RAW = DEC_MODE_RAW

    __slots__ = ("payload", "bases", "q_maxs", "bit_widths", "modes", "scales",
                 "offsets", "exc_ends", "exc_pos", "exc_bits", "shape", "size", "dtype")

    # Physical representation tag matching `RepKind.ALP_FLOAT`.
    rep: int = int(RepKind.ALP_FLOAT)

    def __init__(self, payload: np.ndarray, bases: np.ndarray, q_maxs: np.ndarray,
                 bit_widths: np.ndarray, modes: np.ndarray, scales: np.ndarray,
                 offsets: np.ndarray, exc_ends: np.ndarray, exc_pos: np.ndarray,
                 exc_bits: np.ndarray, shape: tuple[int, ...], size: int | None = None) -> None:
        """Create a packed decimal `float64` payload from encoded block buffers.

        Args:
            payload: 1D C-contiguous `uint8` packed bytes buffer.
            bases: `int64` minimum packed integer `q` of each block.
            q_maxs: `int64` maximum packed integer `q` of each block.
            bit_widths: `uint8` bits per residual in each block (`0..64`).
            modes: `uint8` decoder mode (`DEC_MODE_*`) of each block.
            scales: `uint8` decimal power of ten (`0..18`) of each block.
            offsets: `uint64` byte offset of each block, and total length after the last.
            exc_ends: `uint64` exceptions before each block, and total after the last.
            exc_pos: `uint16` position of each exception inside its block, rising.
            exc_bits: `uint64` exact IEEE-754 bit pattern of each exception.
            shape: Logical array shape.
            size: Optional cached total element count matching `prod(shape)`.
        """
        self.payload = payload
        self.bases = bases
        self.q_maxs = q_maxs
        self.bit_widths = bit_widths
        self.modes = modes
        self.scales = scales
        self.offsets = offsets
        self.exc_ends = exc_ends
        self.exc_pos = exc_pos
        self.exc_bits = exc_bits
        self.shape = tuple(int(dim) for dim in shape)
        self.size = _shape_size(self.shape) if size is None else int(size)
        self.dtype = _F64_DTYPE

    @property
    def buffers(self) -> tuple[np.ndarray, ...]:
        """Return the arrays in the order the C kernels take them (`dec_col`)."""
        return (self.payload, self.bases, self.q_maxs, self.bit_widths, self.modes, self.scales,
                self.offsets, self.exc_ends, self.exc_pos, self.exc_bits)

    @property
    def num_blocks(self) -> int:
        """Return number of encoded 1,024-element blocks."""
        return int(self.bases.size)

    @property
    def physical_nbytes(self) -> int:
        """Return total backing bytes for payload, exceptions, and block metadata."""
        return int(sum(buffer.nbytes for buffer in self.buffers))

    def _unpack_python(self) -> np.ndarray:
        """Decode all blocks into a 1D `float64` array without the C kernels."""
        out = np.empty(self.size, dtype=_F64_DTYPE)
        out_bits = out.view(_U64_DTYPE)
        for blk in range(self.bases.size):
            start = blk * self.BLOCK_SIZE
            count = min(self.BLOCK_SIZE, self.size - start)
            raw = self.payload[int(self.offsets[blk]):int(self.offsets[blk + 1])]
            mode = int(self.modes[blk])
            if mode == self.MODE_RAW:
                out_bits[start:start + count] = raw[:count * 8].view(_U64_DTYPE)
                continue
            scale = int(self.scales[blk])
            residuals = _bp_unpack_for_python(raw, count, int(self.bit_widths[blk]))
            q = (int(self.bases[blk]) + residuals.astype(np.int64)).astype(_F64_DTYPE)
            if mode == self.MODE_DIV:
                vals = q / _DEC_F10[scale]
            elif mode == self.MODE_MUL:
                vals = q * _DEC_IF10[scale]
            else:
                vals = q if scale == 0 else q * _DEC_F10[scale]
            out[start:start + count] = vals
            excs = slice(int(self.exc_ends[blk]), int(self.exc_ends[blk + 1]))
            pos = self.exc_pos[excs]
            out_bits[start + pos] = self.exc_bits[excs]
        return out

    def materialize(self) -> np.ndarray:
        """Decode into a fresh, owned, C-contiguous dense `float64` `ndarray`.

        Returns:
            Dense `float64` array of shape `self.shape` with exact IEEE-754 bits.
        """
        if self.size == 0:
            return np.empty(self.shape, dtype=_F64_DTYPE)
        if _dec_decode_fn is None:
            flat = self._unpack_python()
        else:
            flat = _dec_decode_fn(*self.buffers, self.size)
        return flat.reshape(self.shape) if flat.shape != self.shape else flat

    def __repr__(self) -> str:
        """Return a short diagnostic summary without decoding."""
        return (f"DecimalFloat(shape={self.shape}, blocks={self.num_blocks}, "
                f"exceptions={self.exc_pos.size}, physical_nbytes={self.physical_nbytes})")


# Tuple of all immutable compressed payload classes for fast exact type checks.
_COMPRESSED_TYPES: tuple[type, ...] = (
    Bitmask, Constant, Arange, Broadcast, Repeat, Dictionary, RLE, RLELinear, BitpackedInt, DecimalFloat,
)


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
    if type(value) in _COMPRESSED_TYPES:
        MATERIALIZATIONS["transient"] += 1
        return value.materialize()
    return value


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
