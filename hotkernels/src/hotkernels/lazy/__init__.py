"""Lazy NumPy expression graph and fused-kernel execution layer shipped with hotkernels."""
from __future__ import annotations

from . import explain, fuse
from .array import (
    LazyArray, encode_bitpacked_int, encode_decimal, encode_dictionary, encode_rle,
    from_arrow, from_dictionary, from_rle, gather,
)
from .graph import NotGathered
from .namespace import get_lazy
from .record import Graph, Recording, record_graphs
from .report import lazy_report

__all__ = [
    "get_lazy", "fuse", "gather", "LazyArray", "NotGathered",
    "record_graphs", "lazy_report", "explain", "Graph", "Recording",
    "from_dictionary", "from_rle", "from_arrow",
    "encode_dictionary", "encode_rle", "encode_bitpacked_int", "encode_decimal",
]
