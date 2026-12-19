"""Tests of `delivery copies`: the hand-kept copies of which call takes which kernel.

The repository's own copies must agree. Then each test copies the files the
check reads into a temporary tree, breaks one value in one copy, as a pull
request that forgot a document would, and expects the check to name that
copy and say what the source of truth holds. They need no build of the
binding. Run with `uv run --group dev pytest tests/test_copies.py`.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from delivery import copies

# The files the check reads, copied into each test's tree. `kernels/` is
# only looked at for which directories and kernel.s files exist, so it is
# linked rather than copied.
READ_FILES = (copies.HOOKS_PY, copies.ROUTER_JS, copies.DESIGN_MD, copies.START_MD, copies.PACKAGE_README,
              copies.CASES_PY, copies.TIMING_PY)

# One broken copy per case: the file, the text replaced, what replaces it, and
# words the drift's message must hold.
BROKEN = {
    # The drift issue 275 found: a statement offering fewer types than the binding takes.
    "router.js drops a type": (
        copies.ROUTER_JS, 'T("int32", builtin("bincount_weights_i32"),', 'T("int32", null,', "no int32 kernel for it"),
    "router.js limit": (copies.ROUTER_JS, "const LANE_MAX_N = 16384;", "const LANE_MAX_N = 8192;",
                        "LANE_MAX_N is 8192 and LANE_MAX_ELEMENTS in the binding is 16384"),
    "router.js unknown kernel": (copies.ROUTER_JS, 'kernel("histogram_f64")', 'kernel("histogram_f32")',
                                 '"histogram_f32" is no row of KERNELS'),
    "router.js new constant": (copies.ROUTER_JS, "const LANE_MAX_N = 16384;",
                               "const LANE_MAX_N = 16384;\nconst NEW_MAX_N = 7;", "NEW_MAX_N is no limit"),
    "start.md element types": (
        copies.START_MD, "| `np.bincount(x)`, `np.bincount(x, minlength=m)`, `np.bincount(x, weights=w, minlength=m)` | uint8, int16, int64 (and int32 with float64 weights) |",
        "| `np.bincount(x)`, `np.bincount(x, minlength=m)`, `np.bincount(x, weights=w, minlength=m)` | uint8, int64 (and int32 with float64 weights) |", "bincount_i16 takes np.bincount on int16"),
    "start.md limit": (copies.START_MD, "| float32, float64; int64 on arrays of up to 4,096 elements |",
                       "| float32, float64; int64 on arrays of up to 2,048 elements |",
                       "CLIP_I64_MAX_N is 4,096 in the binding, and the row for 'np.clip(' does not say 4,096"),
    "design count": (copies.DESIGN_MD, "| `bincount` | 3, plus four loops of the binding's own,", "| `bincount` | 2, plus four loops of the binding's own,",
                     "counts 2 kernels, and KERNELS has 3"),
    "design unknown kernel": (copies.DESIGN_MD, "counted as `take_32` and", "counted as `take_16` and",
                              "`take_16` is no kernel"),
    "README call": (copies.PACKAGE_README, "`np.isin` (on", "`np.in1d` (on", "names no call isin_i64 serves"),
    "cases.py limit": (copies.CASES_PY, "BINCOUNT_FREE_BINS = 65536", "BINCOUNT_FREE_BINS = 32768",
                       "BINCOUNT_FREE_BINS is 32768 and BINCOUNT_FREE_BINS in the binding is 65536"),
    "hooks.py limit": (copies.HOOKS_PY, "SUM_I64_MAX_N = 4096", "SUM_I64_MAX_N = 2048",
                       "SUM_I64_MAX_N is 2048 as arm64 sees it"),
    "C name order": (copies.MODULE_C, '"argmax_f32", "argmax_f64",', '"argmax_f64", "argmax_f32",',
                     "the two lists must be in the same order"),
    "spec alias define": (copies.BINDING_H, "#define HK_CLIP_F64_ALIAS 1", "#define HK_CLIP_F64_ALIAS 0",
                          "HK_CLIP_F64_ALIAS is 0 for x86_64"),
    "hooks.py alias": (copies.HOOKS_PY,
                       'KernelInfo("clip_f64", "np.clip", "float64", "clip", ("loop.clip.f64", "function.clip", "method.clip"),\n               alias=ON_X86_64),',
                       'KernelInfo("clip_f64", "np.clip", "float64", "clip", ("loop.clip.f64", "function.clip", "method.clip"),\n               alias=False),',
                       "clip_f64 has alias=False as x86_64 sees it"),
}


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A copy of the files the check reads, in a tree of the repository's shape.

    Args:
        tmp_path: pytest's temporary directory.

    Returns:
        The tree's root.
    """
    for path in READ_FILES:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(copies.ROOT / path, tmp_path / path)
    shutil.copytree(copies.ROOT / copies.BINDING, tmp_path / copies.BINDING)
    (tmp_path / copies.KERNELS_DIR).symlink_to(copies.ROOT / copies.KERNELS_DIR)
    return tmp_path


def test_the_repository_agrees() -> None:
    """The copies in the repository agree with hooks.py and the binding."""
    assert [f"{drift.copy}:{drift.line}: {drift.message}" for drift in copies.find_drifts()] == []


def test_the_tree_agrees(tree: Path) -> None:
    """The copied tree agrees before anything is broken, so each break below is what the check sees.

    Args:
        tree: The copied tree.
    """
    assert copies.find_drifts(tree) == []


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_a_broken_copy_is_named(tree: Path, case: str) -> None:
    """Break one value of one copy: the check names that copy and says what is right.

    Args:
        tree: The copied tree.
        case: A key of BROKEN.
    """
    path, old, new, expected = BROKEN[case]
    text = (tree / path).read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the text to break is not in {path} exactly once: update BROKEN"
    (tree / path).write_text(text.replace(old, new), encoding="utf-8")
    drifts = copies.find_drifts(tree)
    assert any(drift.copy == path and expected in drift.message for drift in drifts), drifts


def test_c_value() -> None:
    """The numeric #defines the binding writes are read, and others are not guessed at."""
    assert copies.c_value("4096") == 4096
    assert copies.c_value("((size_t)2 << 20)") == 2 << 20
    assert copies.c_value("SIZE_MAX") is None


def test_c_defines_follow_the_architecture(tree: Path) -> None:
    """A #define under `#if defined(__aarch64__)` and its `#else` holds on one architecture each.

    Args:
        tree: The copied tree.
    """
    holds = {text: machines for text, machines, _, _ in copies.c_defines(tree)["SEARCH_EDGES_MAX_F64"]}
    assert holds == {"15": frozenset({copies.ARM64}), "20": frozenset({copies.X86_64})}
