"""Unit tests for `.github/scripts/ci-scope.sh` path scoping."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

# Repository root derived from this test file's location.
REPO_ROOT = Path(__file__).resolve().parent.parent
# Scope classifier script executed directly to verify its shebang and executable bit.
SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "ci-scope.sh"
# Output keys emitted by ci-scope.sh in GITHUB_OUTPUT format.
EXPECTED_KEYS = ("tests", "package_tests", "lazy_tests", "numpy_range", "judge_kernels", "avx512_tests")
# Valid boolean strings emitted in GITHUB_OUTPUT lines.
VALID_VALUES = frozenset({"true", "false"})
# Scope output when every job should run.
ALL_TRUE = {
    "tests": "true",
    "package_tests": "true",
    "lazy_tests": "true",
    "numpy_range": "true",
    "judge_kernels": "true",
    "avx512_tests": "true",
}
# Scope output when only documentation changed.
ALL_FALSE = {
    "tests": "false",
    "package_tests": "false",
    "lazy_tests": "false",
    "numpy_range": "false",
    "judge_kernels": "false",
    "avx512_tests": "false",
}
# Scope output for ARM64-relevant package/delivery/kernel changes outside the 4 per-arch kernels.
PACKAGE_AND_NUMPY_RANGE = {
    "tests": "true",
    "package_tests": "true",
    "lazy_tests": "false",
    "numpy_range": "true",
    "judge_kernels": "false",
    "avx512_tests": "false",
}
# Scope output for package/delivery/kernel changes that do not affect numpy-range or per-arch kernels.
PACKAGE_ONLY = {
    "tests": "true",
    "package_tests": "true",
    "lazy_tests": "false",
    "numpy_range": "false",
    "judge_kernels": "false",
    "avx512_tests": "false",
}
# Scope output for lazy prototype changes only.
LAZY_ONLY = {
    "tests": "true",
    "package_tests": "false",
    "lazy_tests": "true",
    "numpy_range": "false",
    "judge_kernels": "false",
    "avx512_tests": "false",
}
# Scope output for non-doc files that belong to neither package nor lazy scopes.
TESTS_ONLY = {
    "tests": "true",
    "package_tests": "false",
    "lazy_tests": "false",
    "numpy_range": "false",
    "judge_kernels": "false",
    "avx512_tests": "false",
}


def _run_scope(paths: list[str] | str) -> dict[str, str]:
    """Execute `ci-scope.sh` with the given changed paths and parse its output.

    Args:
        paths: Either raw stdin text or a list of repository-relative file paths.

    Returns:
        Mapping from each emitted output key to its `"true"` or `"false"` string value.
    """
    payload = paths if isinstance(paths, str) else "\n".join(paths) + "\n"
    proc = subprocess.run(
        [str(SCRIPT_PATH)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    parsed: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        key, sep, value = line.partition("=")
        assert sep == "=", f"unexpected output line: {line!r}"
        parsed[key] = value
    return parsed


@pytest.mark.parametrize("raw_input", ["", "\n", "\n\n\n"])
def test_empty_path_list_runs_everything(raw_input: str) -> None:
    """An empty or blank-only path list (unknown diff or dispatch) enables every scope.

    Args:
        raw_input: Stdin payload containing no file paths.
    """
    assert _run_scope(raw_input) == ALL_TRUE


@pytest.mark.parametrize(
    "paths",
    [
        ["README.md"],
        ["docs/lazy-design.md"],
        ["docsite/pages/start.md"],
        ["LICENSE"],
        ["hotkernels/README.md"],
        ["kernels/argmax_f64/arm64/attempts.md"],
        ["prototypes/lazy/README.md"],
        ["release-notes/upcoming/570.change.md"],
        [
            "README.md",
            "docs/delivery-design.md",
            "docsite/static/widgets/router.js",
            "hotkernels/README.md",
            "prototypes/lazy/README.md",
        ],
    ],
)
def test_docs_only_skips_all_scopes(paths: list[str]) -> None:
    """Documentation-only changes skip every scope, including Markdown inside code directories.

    Args:
        paths: List of documentation-only repository-relative paths.
    """
    assert _run_scope(paths) == ALL_FALSE


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["hotkernels/src/hotkernels/hooks.py"], PACKAGE_AND_NUMPY_RANGE),
        (
            ["hotkernels/src/hotkernels/_binding/hooks.c"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "false",
                "numpy_range": "true",
                "judge_kernels": "false",
                "avx512_tests": "true",
            },
        ),
        (["hotkernels/pyproject.toml"], PACKAGE_AND_NUMPY_RANGE),
        (["kernels/argmax_f64/arm64/kernel.s"], PACKAGE_AND_NUMPY_RANGE),
        (["kernels/argmax_f64/naive.c"], PACKAGE_AND_NUMPY_RANGE),
        (["kernels/argmax_f64/spec.py"], PACKAGE_AND_NUMPY_RANGE),
        (["kernels/argmax_f64/x86_64/kernel.s"], PACKAGE_ONLY),
        (
            ["kernels/interp_f64/x86_64/kernel.s"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "false",
                "numpy_range": "false",
                "judge_kernels": "true",
                "avx512_tests": "false",
            },
        ),
        (
            ["kernels/nanstd_rows_f64/arm64/kernel.s"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "false",
                "numpy_range": "true",
                "judge_kernels": "true",
                "avx512_tests": "false",
            },
        ),
        (["delivery/check.py"], PACKAGE_AND_NUMPY_RANGE),
        (["delivery/sanitize.py"], PACKAGE_ONLY),
        (
            ["kernels/argmax_f64/x86_64/kernel.s", "kernels/argmax_f64/x86_64/attempts.md"],
            PACKAGE_ONLY,
        ),
    ],
)
def test_package_kernel_and_delivery_only_skip_lazy(
    paths: list[str],
    expected: dict[str, str],
) -> None:
    """Package, kernel, and delivery changes enable package tests and skip lazy tests.

    Args:
        paths: List of changed repository-relative paths.
        expected: Expected output mapping from `ci-scope.sh`.
    """
    assert _run_scope(paths) == expected


@pytest.mark.parametrize(
    "paths",
    [
        ["prototypes/lazy/array.py"],
        ["prototypes/lazy/_replay.c"],
        ["prototypes/lazy/kernels/fuse_add_scaled_f64/arm64/kernel.s"],
        ["tests/test_lazy_replay_pep523.py"],
        ["tests/test_lazy_laws.py"],
        ["tests/conftest.py"],
        ["prototypes/lazy/array.py", "docs/lazy-design.md", "prototypes/lazy/README.md"],
    ],
)
def test_lazy_only_skips_package_scopes(paths: list[str]) -> None:
    """Lazy prototype changes enable lazy tests and skip package, numpy-range, and judge kernels.

    Args:
        paths: List of changed lazy-related repository-relative paths.
    """
    assert _run_scope(paths) == LAZY_ONLY


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (
            ["judge/cli.py"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "true",
                "numpy_range": "false",
                "judge_kernels": "true",
                "avx512_tests": "true",
            },
        ),
        (["pyproject.toml"], ALL_TRUE),
        (["uv.lock"], ALL_TRUE),
        ([".github/workflows/ci.yml"], ALL_TRUE),
        ([".github/workflows/pick-runner.yml"], ALL_TRUE),
        ([".github/scripts/ci-scope.sh"], ALL_TRUE),
    ],
)
def test_shared_paths_enable_both_scopes(
    paths: list[str],
    expected: dict[str, str],
) -> None:
    """Shared judge, lock, root build, and CI workflow changes enable both package and lazy scopes.

    Args:
        paths: List of changed shared repository-relative paths.
        expected: Expected output mapping from `ci-scope.sh`.
    """
    assert _run_scope(paths) == expected


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (
            ["hotkernels/src/hotkernels/hooks.py", "prototypes/lazy/_replay.c"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "true",
                "numpy_range": "true",
                "judge_kernels": "false",
                "avx512_tests": "false",
            },
        ),
        (
            ["hotkernels/src/hotkernels/_fused/_dict_rle.c"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "true",
                "numpy_range": "true",
                "judge_kernels": "false",
                "avx512_tests": "false",
            },
        ),
        (
            ["hotkernels/src/hotkernels/lazy/fuse.py"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "true",
                "numpy_range": "true",
                "judge_kernels": "false",
                "avx512_tests": "false",
            },
        ),
        (
            ["kernels/argmax_f64/x86_64/kernel.s", "tests/test_lazy_laws.py"],
            {
                "tests": "true",
                "package_tests": "true",
                "lazy_tests": "true",
                "numpy_range": "false",
                "judge_kernels": "false",
                "avx512_tests": "false",
            },
        ),
    ],
)
def test_mixed_paths_enable_both_scopes(
    paths: list[str],
    expected: dict[str, str],
) -> None:
    """Changes to package and lazy files, or to the lazy files in the package, enable both scopes.

    Args:
        paths: List of changed paths spanning package/kernel and lazy directories.
        expected: Expected output mapping from `ci-scope.sh`.
    """
    assert _run_scope(paths) == expected


@pytest.mark.parametrize("paths", [["tests/test_ci_scope.py"], ["release/cli.py"]])
def test_other_non_doc_paths_only_enable_tests(paths: list[str]) -> None:
    """Unrelated non-doc paths keep `judge` and `judge-linux` active without triggering package or lazy jobs.

    Args:
        paths: List of changed paths outside documentation, package, and lazy scopes.
    """
    assert _run_scope(paths) == TESTS_ONLY


@pytest.mark.parametrize(
    ("paths", "expected_avx512"),
    [
        (["kernels/compress_f32/x86_64_avx512/kernel.s"], "true"),
        (["hotkernels/src/hotkernels/_binding/module.c"], "true"),
        (["hotkernels/src/hotkernels/_x86_caps.h"], "true"),
        (["hotkernels/src/hotkernels/environment.py"], "true"),
        (["hotkernels/src/hotkernels/_fused/_bitmask.c"], "true"),
        (["hotkernels/src/hotkernels/_fused/_bitpacked.c"], "true"),
        (["hotkernels/src/hotkernels/_fused/_bp256.c"], "true"),
        (["hotkernels/src/hotkernels/_fused/_bp256_simd.h"], "true"),
        (["hotkernels/tools/generate.py"], "true"),
        (["tests/test_avx512_dispatch.py"], "true"),
        (["tests/test_avx512_bitpacked.py"], "true"),
        (["hotkernels/src/hotkernels/_x86_caps.h.bak"], "false"),
        (["hotkernels/src/hotkernels/_fused/_dict_rle.c"], "false"),
        (["kernels/compress_f32/x86_64/kernel.s"], "false"),
        (["kernels/compress_f32/x86_64_avx512/attempts.md"], "false"),
    ],
)
def test_avx512_scope_classification(paths: list[str], expected_avx512: str) -> None:
    """AVX-512 scope matches AVX-512 kernels, dispatch, bitpacked/bitmask C, and AVX-512 tests only.

    Args:
        paths: List of changed repository-relative paths.
        expected_avx512: Expected `"true"` or `"false"` value for `avx512_tests`.
    """
    assert _run_scope(paths)["avx512_tests"] == expected_avx512


def test_output_keys_and_values_format() -> None:
    """`ci-scope.sh` emits exactly the expected keys with `"true"` or `"false"` values."""
    result = _run_scope(["prototypes/lazy/array.py"])
    assert tuple(result.keys()) == EXPECTED_KEYS
    assert set(result.values()).issubset(VALID_VALUES)
