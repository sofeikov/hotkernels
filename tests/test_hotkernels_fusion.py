"""Tests for the graduated first-class expression fusion API in `hotkernels`."""
from __future__ import annotations

import numpy as np
import pytest

import hotkernels


def _array_bits_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Return True when two arrays match in shape, dtype, and raw bit pattern."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    return bool(np.array_equal(left.view(np.uint8), right.view(np.uint8)))


def test_top_level_exports_and_core_active() -> None:
    """Top-level `hotkernels` exposes the lazy expression and fusion API with `_core` active."""
    for name in ("get_lazy", "fuse", "gather", "LazyArray", "NotGathered",
                 "record_graphs", "lazy_report", "explain", "replay"):
        assert hasattr(hotkernels, name), f"missing hotkernels.{name}"
    assert hotkernels.LazyArray.__module__ == "hotkernels"
    assert hotkernels.lazy.array._core is not None


def test_fuse_f64_f32_floor_frac_and_strided_channels() -> None:
    """`hotkernels.get_lazy()` + `hotkernels.fuse.enable()` fuse f64, f32, floor/frac, and strided channels."""
    assert hotkernels.fuse.enable()
    try:
        lnp = hotkernels.get_lazy()
        rng = np.random.default_rng(42)

        # Float64 expression fusion.
        a = rng.standard_normal(65_536)
        b = rng.standard_normal(65_536)
        la, lb = lnp.asarray(a), lnp.asarray(b)
        out64 = (la * 2.5 + lb - 0.5).gather()
        assert _array_bits_equal(out64, a * 2.5 + b - 0.5)

        # Float32 expression fusion.
        a32 = rng.standard_normal(65_536).astype(np.float32)
        b32 = rng.standard_normal(65_536).astype(np.float32)
        la32, lb32 = lnp.asarray(a32), lnp.asarray(b32)
        out32 = (la32 * np.float32(2.5) + lb32).gather()
        assert _array_bits_equal(out32, a32 * np.float32(2.5) + b32)

        # Floor and fractional part (`x % 1.0`).
        x = rng.uniform(-10.0, 10.0, 65_536)
        lx = lnp.asarray(x)
        assert _array_bits_equal(lnp.floor(lx).gather(), np.floor(x))
        assert _array_bits_equal((lx % 1.0).gather(), x % 1.0)

        # Strided channel view (interleaved RGB-like layout).
        img = rng.standard_normal((256, 256, 3))
        limg = lnp.asarray(img)
        ch = (limg[:, :, 0] * 0.299 + limg[:, :, 1] * 0.587 + limg[:, :, 2] * 0.114).gather()
        ref = img[:, :, 0] * 0.299 + img[:, :, 1] * 0.587 + img[:, :, 2] * 0.114
        assert _array_bits_equal(ch, ref)
    finally:
        hotkernels.fuse.disable()


def test_compressed_bitmask_and_strict_gather() -> None:
    """Strict lazy mode raises `NotGathered`, and compressed boolean masks match NumPy bit-for-bit."""
    assert hotkernels.fuse.enable()
    try:
        strict_np = hotkernels.get_lazy(strict=True)
        raw = np.linspace(-2.0, 2.0, 100_000)
        x = strict_np.asarray(raw)
        mask = (x > 0.0) & (x < 1.5)
        with pytest.raises(hotkernels.NotGathered):
            bool(mask.any())
        (got_mask,) = hotkernels.gather(mask)
        assert _array_bits_equal(got_mask, (raw > 0.0) & (raw < 1.5))
        selected = x[mask]
        (got_selected,) = hotkernels.gather(selected)
        assert _array_bits_equal(got_selected, raw[(raw > 0.0) & (raw < 1.5)])
    finally:
        hotkernels.fuse.disable()


def test_fusion_coexists_with_replay() -> None:
    """Explicit lazy fusion and `hotkernels.install(replay=True)` coexist cleanly."""
    if not hotkernels.replay.supported():
        pytest.skip("PEP 523 replay not supported on this Python build")
    assert hotkernels.fuse.enable()
    try:
        with hotkernels.enabled(replay=True):
            lnp = hotkernels.get_lazy()
            raw = np.linspace(0.0, 1.0, 65_536)
            lx = lnp.asarray(raw)
            assert _array_bits_equal((lx * 3.0 + 1.0).gather(), raw * 3.0 + 1.0)

            def step(arr: np.ndarray) -> np.ndarray:
                return arr * 2.0 - 0.5

            small = np.arange(64, dtype=np.float64)
            for _ in range(5):
                assert _array_bits_equal(step(small), small * 2.0 - 0.5)
    finally:
        hotkernels.fuse.disable()
