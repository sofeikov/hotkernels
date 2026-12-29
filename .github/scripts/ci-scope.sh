#!/usr/bin/env bash
# Decides which jobs of ci.yml a change needs, from the paths it changes.
#
# Reads the changed paths on stdin, one per line, and prints six lines in the
# form of $GITHUB_OUTPUT:
#
#   tests=true|false          false when every path is documentation, which no
#                             job waiting on `scope` reads
#   package_tests=true|false  true when a path can affect the shipped package,
#                             its kernels, delivery checks, judge, or shared
#                             environment
#   lazy_tests=true|false     true when a path can affect prototypes/lazy/, the
#                             package's lazy layer and fused C, their tests,
#                             judge, or shared environment
#   numpy_range=true|false    true when a path is one the NumPy range check is
#                             for: the package, the lock, or this workflow
#   judge_kernels=true|false  true when a path can affect the per-architecture
#                             `judge check` kernels (interp_f64, nanstd_*_f64)
#   avx512_tests=true|false   true when a path can affect x86-64 AVX-512
#                             kernels, runtime dispatch, bitpacked/bitmask C,
#                             judge, or shared environment
#
# No paths at all (a list that could not be read) counts as a change to
# everything.
set -euo pipefail

# Documentation: Markdown anywhere (READMEs, attempts logs, release notes,
# recorded results), the design documents and their images, the site and its
# builder, and the licence. No job that waits for this script reads any of
# them; the `copies` job, which reads several, runs on every change.
DOCS='(\.md$|^docs/|^docsite/|^LICENSE$)'
# Shared lock, build, workflow, and scope files that can affect every job.
SHARED_ENV='(uv\.lock$|pyproject\.toml$|\.github/workflows/(ci|pick-runner)\.yml$|\.github/scripts/ci-scope\.sh$)'
# What package jobs (delivery, numpy-tests, delivery-linux, numpy-tests-linux, guard pages, sanitize) test.
PACKAGE_TESTS="^(hotkernels/|kernels/|delivery/|judge/|${SHARED_ENV})"
# What lazy prototype jobs (replay, replay-linux, lazy fusion laws) test.
LAZY_TESTS="^(prototypes/lazy/|hotkernels/src/hotkernels/(_fused|lazy)/|tests/(test_lazy_[^/]+\.py|conftest\.py)$|judge/|${SHARED_ENV})"
# What the numpy-range job checks against other NumPy versions. It runs on
# ARM64 macOS, where the package builds every kernel under kernels/ that has
# an arm64/ directory, or its naive.c where it has none: so the package and its
# binding, those kernels and their shared spec and reference, the delivery
# check's own cases, the lock that pins NumPy, the project's dependencies, and
# the workflow and this script themselves. Documentation under any of them is
# filtered out first.
NUMPY_RANGE="^(hotkernels/|kernels/[^/]+/(arm64/|naive\.c$|spec\.py$)|delivery/(cases|check)\.py$|${SHARED_ENV})"
# What the per-architecture `judge check` jobs test: the judge itself, the four
# kernels whose references differ by architecture, the pinned dependencies
# (NumPy and bottleneck), and this workflow.
JUDGE_KERNELS="^(judge/|kernels/(interp_f64|nanstd_cols_f64|nanstd_rows_f64|nanstd_all_f64)/|${SHARED_ENV})"
# What the AVX-512 static and QEMU user-mode job checks: any AVX-512 kernel,
# runtime dispatch plumbing, bitpacked/bitmask SIMD C files, AVX-512 tests,
# judge, or shared environment.
AVX512_TESTS="^(kernels/[^/]+/x86_64_avx512/|hotkernels/src/hotkernels/(_binding/|_x86_caps\.h$|environment\.py$|_fused/(_bitpacked|_bp256|_bp256_simd|_bitmask)\.(c|h)$)|hotkernels/tools/|tests/test_avx512_[^/]+\.py$|judge/|${SHARED_ENV})"

emit_match() {
  local key="$1" pattern="$2" content="$3"
  if [ -n "$content" ] && grep -qE "$pattern" <<< "$content"; then
    echo "${key}=true"
  else
    echo "${key}=false"
  fi
}

paths=$(grep -v '^$' || true)
if [ -z "$paths" ]; then
  echo "tests=true"
  echo "package_tests=true"
  echo "lazy_tests=true"
  echo "numpy_range=true"
  echo "judge_kernels=true"
  echo "avx512_tests=true"
  exit 0
fi
# Filtered into a variable, not piped: with pipefail, `grep -q` leaving early
# could fail the pipe and read as no match.
code=$(grep -vE "$DOCS" <<< "$paths" || true)
if [ -n "$code" ]; then echo "tests=true"; else echo "tests=false"; fi
emit_match package_tests "$PACKAGE_TESTS" "$code"
emit_match lazy_tests "$LAZY_TESTS" "$code"
emit_match numpy_range "$NUMPY_RANGE" "$code"
emit_match judge_kernels "$JUDGE_KERNELS" "$code"
emit_match avx512_tests "$AVX512_TESTS" "$code"
