"""Regression tests for GitHub issue #685 bug 11: unguarded maskfill/where reads."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import hotkernels
from hotkernels.lazy import fuse

# Size above `fuse.MIN_ELEMENTS` so lazy bitmask planning is active.
LAZY_SIZE = fuse.MIN_ELEMENTS + 123

# Lengths exercising empty, single-element, partial tail, full word, and multi-word paths.
BITMASK_LENGTHS = (0, 1, 63, 64, 65, 130)

# Dtypes accepted by the Python `bitmask_maskfill` wrapper.
PY_MASKFILL_DTYPES = (np.int32, np.float32, np.int64, np.float64)

# Path to `_bitmask.c` and its header directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
FUSED_C_DIR = REPO_ROOT / "hotkernels" / "src" / "hotkernels" / "_fused"
BITMASK_C = FUSED_C_DIR / "_bitmask.c"

# C test driver exercising `bm_maskfill` and `bm_where` for 1, 4, 8, and 16-byte itemsizes
# with NULL / zero-sized source buffers when masks select nothing or operands are non-scalar.
C_DRIVER_SOURCE = r"""
#include "_bitmask.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_pattern(uint8_t *buf, size_t nbytes, uint8_t seed) {
    for (size_t i = 0; i < nbytes; i++) {
        buf[i] = (uint8_t)(seed + i * 37U);
    }
}

static void check_maskfill_width(size_t itemsize, size_t n, int mask_kind) {
    size_t nwords = bm_word_count(n);
    uint64_t *mask = nwords ? calloc(nwords, sizeof(uint64_t)) : NULL;
    assert(nwords == 0 || mask != NULL);

    if (mask_kind == 1) {
        /* Partial mask: bit 0 and a couple of bits across word boundaries. */
        for (size_t i = 0; i < n; i++) {
            if ((i % 7U) == 0U) {
                mask[i >> 6] |= (1ULL << (i & 63U));
            }
        }
    } else if (mask_kind == 2) {
        /* Full mask with trailing padding bits zeroed. */
        for (size_t i = 0; i < nwords; i++) {
            mask[i] = ~0ULL;
        }
        if (nwords > 0) {
            mask[nwords - 1] &= bm_tail_mask(n);
        }
    }

    size_t nbytes = n * itemsize;
    uint8_t *orig = nbytes ? malloc(nbytes) : NULL;
    uint8_t *dst = nbytes ? malloc(nbytes) : NULL;
    uint8_t *full = nbytes ? malloc(nbytes) : NULL;
    uint8_t *expected = nbytes ? malloc(nbytes) : NULL;
    assert(nbytes == 0 || (orig && dst && full && expected));

    fill_pattern(orig, nbytes, 11U);
    fill_pattern(full, nbytes, 97U);

    uint8_t scalar[16];
    fill_pattern(scalar, sizeof(scalar), 211U);

    /* Scalar mode. */
    if (nbytes) memcpy(dst, orig, nbytes);
    if (nbytes) memcpy(expected, orig, nbytes);
    for (size_t i = 0; i < n; i++) {
        if ((mask[i >> 6] >> (i & 63U)) & 1ULL) {
            memcpy(expected + i * itemsize, scalar, itemsize);
        }
    }
    bm_maskfill(dst, mask, scalar, BM_VAL_SCALAR, n, itemsize);
    assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);

    /* Full mode. Pass NULL when mask selects nothing to prove val is never dereferenced. */
    if (nbytes) memcpy(dst, orig, nbytes);
    if (nbytes) memcpy(expected, orig, nbytes);
    for (size_t i = 0; i < n; i++) {
        if ((mask[i >> 6] >> (i & 63U)) & 1ULL) {
            memcpy(expected + i * itemsize, full + i * itemsize, itemsize);
        }
    }
    bm_maskfill(dst, mask, mask_kind == 0 ? NULL : full, BM_VAL_FULL, n, itemsize);
    assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);

    /* Compressed mode. Pass NULL when mask selects nothing to catch any unguarded *val read. */
    size_t count = nwords ? bm_count(mask, n) : 0;
    uint8_t *comp = count ? malloc(count * itemsize) : NULL;
    assert(count == 0 || comp != NULL);
    size_t pos = 0;
    if (nbytes) memcpy(dst, orig, nbytes);
    if (nbytes) memcpy(expected, orig, nbytes);
    for (size_t i = 0; i < n; i++) {
        if ((mask[i >> 6] >> (i & 63U)) & 1ULL) {
            memcpy(comp + pos * itemsize, full + i * itemsize, itemsize);
            memcpy(expected + i * itemsize, full + i * itemsize, itemsize);
            pos++;
        }
    }
    assert(pos == count);
    bm_maskfill(dst, mask, count == 0 ? NULL : comp, BM_VAL_COMPRESSED, n, itemsize);
    assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);

    /* Also test zero-sized heap allocation under ASan for compressed empty mask. */
    if (count == 0) {
        void *empty_heap = malloc(0);
        if (nbytes) memcpy(dst, orig, nbytes);
        bm_maskfill(dst, mask, empty_heap, BM_VAL_COMPRESSED, n, itemsize);
        assert(nbytes == 0 || memcmp(dst, orig, nbytes) == 0);
        free(empty_heap);
    }

    free(comp);
    /* Verify bm_where never dereferences non-scalar pointers when n == 0. */
    if (n == 0) {
        bm_where(mask, NULL, 0, NULL, 0, dst, 0, itemsize);
    }

    free(expected);
    free(full);
    free(dst);
    free(orig);
    free(mask);
}

static void check_where_width(size_t itemsize, size_t n, int mask_kind) {
    size_t nwords = bm_word_count(n);
    uint64_t *mask = nwords ? calloc(nwords, sizeof(uint64_t)) : NULL;
    assert(nwords == 0 || mask != NULL);

    if (mask_kind == 1) {
        for (size_t i = 0; i < n; i++) {
            if ((i % 5U) == 0U) {
                mask[i >> 6] |= (1ULL << (i & 63U));
            }
        }
    } else if (mask_kind == 2) {
        for (size_t i = 0; i < nwords; i++) {
            mask[i] = ~0ULL;
        }
        if (nwords > 0) {
            mask[nwords - 1] &= bm_tail_mask(n);
        }
    }

    size_t nbytes = n * itemsize;
    uint8_t *a = nbytes ? malloc(nbytes) : NULL;
    uint8_t *b = nbytes ? malloc(nbytes) : NULL;
    uint8_t *dst = nbytes ? malloc(nbytes) : NULL;
    uint8_t *expected = nbytes ? malloc(nbytes) : NULL;
    assert(nbytes == 0 || (a && b && dst && expected));

    fill_pattern(a, nbytes, 23U);
    fill_pattern(b, nbytes, 149U);

    uint8_t sa[16];
    uint8_t sb[16];
    fill_pattern(sa, sizeof(sa), 5U);
    fill_pattern(sb, sizeof(sb), 199U);

    for (int a_sc = 0; a_sc <= 1; a_sc++) {
        for (int b_sc = 0; b_sc <= 1; b_sc++) {
            const void *ap = a_sc ? (const void *)sa : (const void *)a;
            const void *bp = b_sc ? (const void *)sb : (const void *)b;
            for (size_t i = 0; i < n; i++) {
                int take_a = (int)((mask[i >> 6] >> (i & 63U)) & 1ULL);
                const uint8_t *src = take_a ? (a_sc ? sa : a + i * itemsize)
                                            : (b_sc ? sb : b + i * itemsize);
                memcpy(expected + i * itemsize, src, itemsize);
            }
            bm_where(mask, ap, a_sc, bp, b_sc, dst, n, itemsize);
            assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);
        }
    }

    /* Verify bm_where never dereferences non-scalar pointers when n == 0. */
    if (n == 0) {
        bm_where(mask, NULL, 0, NULL, 0, dst, 0, itemsize);
    }

    free(expected);
    free(dst);
    free(b);
    free(a);
    free(mask);
}

int main(void) {
    const size_t sizes[] = {0, 1, 63, 64, 65, 130};
    const size_t widths[] = {1, 4, 8, 16};
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            for (int mk = 0; mk < 3; mk++) {
                check_maskfill_width(widths[wi], sizes[si], mk);
                check_where_width(widths[wi], sizes[si], mk);
            }
        }
    }
    return 0;
}
"""


def _make_array(dtype: np.dtype, size: int, seed: int) -> np.ndarray:
    """Create a deterministic test array of the requested dtype and length.

    Args:
        dtype: Element NumPy dtype to produce.
        size: Number of elements in the returned 1-D array.
        seed: Seed for the deterministic random number generator.

    Returns:
        Contiguous 1-D NumPy array with the requested dtype and length.
    """
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.complexfloating):
        return (rng.standard_normal(size) + 1j * rng.standard_normal(size)).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return rng.standard_normal(size).astype(dtype)
    if np.issubdtype(dtype, np.unsignedinteger):
        return rng.integers(0, 100, size=size, dtype=dtype)
    return rng.integers(-100, 100, size=size, dtype=dtype)


def _make_mask(size: int, kind: str, seed: int) -> np.ndarray:
    """Create an empty, partial, or full boolean mask of the requested length.

    Args:
        size: Number of elements in the boolean mask.
        kind: One of ``"empty"``, ``"partial"``, or ``"full"``.
        seed: Seed used when ``kind == "partial"``.

    Returns:
        Contiguous 1-D boolean NumPy array.
    """
    if kind == "empty":
        return np.zeros(size, dtype=bool)
    if kind == "full":
        return np.ones(size, dtype=bool)
    rng = np.random.default_rng(seed)
    return rng.random(size) < 0.37


@pytest.mark.parametrize("dtype", PY_MASKFILL_DTYPES)
@pytest.mark.parametrize("mask_kind", ("empty", "partial", "full"))
@pytest.mark.parametrize("n", BITMASK_LENGTHS)
def test_py_bitmask_maskfill_modes(dtype: type, mask_kind: str, n: int) -> None:
    """Verify ``bitmask_maskfill`` matches NumPy in scalar, full, and compressed modes."""
    fuse.disable()
    try:
        assert fuse.enable(bitmasks=True)
        fused = fuse._fused
        assert fused is not None
        np_dtype = np.dtype(dtype)
        base = _make_array(np_dtype, n, seed=68500 + n)
        vals = _make_array(np_dtype, n, seed=68600 + n)
        mask = _make_mask(n, mask_kind, seed=68700 + n)
        words = fused.bitmask_pack(mask)
        scalar = np_dtype.type(7.5 if np.issubdtype(np_dtype, np.floating) else -7)

        target_sc = base.copy()
        exp_sc = base.copy()
        exp_sc[mask] = scalar
        assert fused.bitmask_maskfill(target_sc, words, scalar, n)
        np.testing.assert_array_equal(target_sc, exp_sc)

        target_full = base.copy()
        exp_full = base.copy()
        exp_full[mask] = vals[mask]
        assert fused.bitmask_maskfill(target_full, words, vals, n)
        np.testing.assert_array_equal(target_full, exp_full)

        comp_vals = vals[mask].copy()
        target_comp = base.copy()
        exp_comp = base.copy()
        exp_comp[mask] = comp_vals
        assert fused.bitmask_maskfill(target_comp, words, comp_vals, n)
        np.testing.assert_array_equal(target_comp, exp_comp)
    finally:
        fuse.disable()


@pytest.mark.parametrize("dtype", PY_MASKFILL_DTYPES)
@pytest.mark.parametrize("mask_kind", ("empty", "partial", "full"))
def test_lazy_masked_update_matches_numpy(dtype: type, mask_kind: str) -> None:
    """Verify lazy ``x[m] = x[m] * 2`` matches NumPy for empty, partial, and full masks."""
    np_dtype = np.dtype(dtype)
    raw_x = _make_array(np_dtype, LAZY_SIZE, seed=68800)
    factor = np_dtype.type(2)

    if mask_kind == "empty":
        raw_m = raw_x > np_dtype.type(1_000_000)
    elif mask_kind == "full":
        raw_m = raw_x < np_dtype.type(1_000_000)
    else:
        raw_m = raw_x > np_dtype.type(0)

    expected = raw_x.copy()
    expected[raw_m] = expected[raw_m] * factor

    fuse.disable()
    try:
        assert fuse.enable(bitmasks=True)
        lz = hotkernels.get_lazy()
        x = lz.asarray(raw_x.copy())
        if mask_kind == "empty":
            m = x > np_dtype.type(1_000_000)
        elif mask_kind == "full":
            m = x < np_dtype.type(1_000_000)
        else:
            m = x > np_dtype.type(0)
        x[m] = x[m] * factor
        np.testing.assert_array_equal(x.gather(), expected)
    finally:
        fuse.disable()


@pytest.mark.parametrize("dtype", (np.uint8, np.int32, np.float32, np.int64, np.float64, np.complex128))
@pytest.mark.parametrize("mask_kind", ("empty", "partial", "full"))
def test_numpy_masked_update_all_widths_under_lazy(dtype: type, mask_kind: str) -> None:
    """Verify ``x[m] = x[m] * 2`` across 1-, 4-, 8-, and 16-byte dtypes matches NumPy."""
    np_dtype = np.dtype(dtype)
    raw_x = _make_array(np_dtype, LAZY_SIZE, seed=69000)
    raw_m = _make_mask(LAZY_SIZE, mask_kind, seed=69100)
    factor = np_dtype.type(2)

    expected = raw_x.copy()
    expected[raw_m] = expected[raw_m] * factor

    fuse.disable()
    try:
        assert fuse.enable(bitmasks=True)
        lz = hotkernels.get_lazy()
        x = lz.asarray(raw_x.copy())
        m = lz.asarray(raw_m.copy())
        x[m] = x[m] * factor
        np.testing.assert_array_equal(x.gather(), expected)
    finally:
        fuse.disable()


def test_c_bitmask_maskfill_and_where_all_widths_asan(tmp_path: Path) -> None:
    """Compile and run ``_bitmask.c`` directly across 1, 4, 8, and 16-byte widths."""
    compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler available")

    driver = tmp_path / "driver.c"
    binary = tmp_path / "driver"
    driver.write_text(C_DRIVER_SOURCE, encoding="utf-8")

    base_flags = [
        compiler,
        "-std=c11",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(FUSED_C_DIR),
        str(BITMASK_C),
        str(driver),
        "-o",
        str(binary),
        "-lm",
    ]
    asan_flags = [*base_flags, "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]

    compiled = subprocess.run(asan_flags, capture_output=True, text=True, check=False)
    if compiled.returncode != 0:
        # Fall back to a plain strict build only when ASan/UBSan runtime is unavailable.
        if "sanitize" not in compiled.stderr.lower():
            raise AssertionError(f"C compile failed:\n{compiled.stderr}")
        compiled = subprocess.run(base_flags, capture_output=True, text=True, check=True)

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C driver failed:\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
