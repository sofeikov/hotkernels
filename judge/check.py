"""Lint and correctness: the automatic pass or fail.

`check` lints the assembly, builds everything, and runs every correctness case
against both the kernel and the naive C reference. The naive reference is
checked too, because the speed comparison is meaningless if it is wrong.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .build import ARCH, BUILD, BuildError, build_asm, build_harness, build_naive, c_stack_issues
from .lint import lint_source
from .render import render
from .spec import Kernel, base_arch, load_spec
from .worker import MEMORY_SAFETY

# Failure categories decided here. The worker defines the rest.
LINT = "lint"
BUILD_FAILED = "build"
CRASH = "crash"
REFERENCE = "reference"      # the naive C reference itself is wrong
JUDGE_ERROR = "judge error"  # the judge or the spec failed, not the kernel

KERNEL = "kernel"
NAIVE = "naive"

# A check normally takes seconds to a few minutes (e.g. nanstd_cols_f64 on a
# busy CI runner sharing cores with other jobs). A kernel that has not finished
# by now is hung.
_TIMEOUT_SECONDS = 1200
# Signals that mean the kernel touched memory it must not.
_MEMORY_SIGNALS = {signal.SIGSEGV, signal.SIGBUS}
# How many lines of tool output or traceback to keep in a failure.
_MAX_BUILD_DETAIL_LINES = 12
_MAX_TRACEBACK_LINES = 8
# Size of the random seed for fresh cases, in bytes.
_SEED_BYTES = 4


@dataclass
class Failure:
    """Why a kernel was rejected."""

    # One of the failure categories, such as "wrong result" or "memory safety".
    category: str
    # One-line explanation.
    message: str
    # Extra lines to show under the message, such as expected and actual values.
    details: list[str] = field(default_factory=list)
    # Description of the case that failed, in the form `--case` accepts. None
    # when the failure happened before any case ran.
    case: str | None = None
    # Which code failed: KERNEL for the assembly, NAIVE for the C reference.
    who: str = KERNEL


@dataclass
class Built:
    """The compiled artefacts for one kernel."""

    # The kernel's spec.
    k: Kernel
    # Directory holding spec.py and naive.c.
    kernel_dir: Path
    # Assembly source the kernel was built from. None for a kernel that has no
    # assembly for this architecture and consists of its naive C alone.
    asm: Path | None
    # Shared library containing the assembly kernel. None when there is no assembly.
    kernel: Path | None
    # Shared library containing the naive C reference.
    naive: Path
    # Shared library with the timing loop and the calling-convention wrapper.
    harness: Path
    # Kernel variant directory name (`arm64`, `x86_64`, or `x86_64_avx512`).
    arch: str = ARCH


@dataclass
class CheckResult:
    """The outcome of a check."""

    # Kernel name.
    name: str
    # True when lint, build and every correctness case passed.
    ok: bool
    # The first failure, or None when ok.
    failure: Failure | None = None
    # How many cases ran against the kernel.
    cases: int = 0
    # Seed of the fresh random cases, so a run can be reproduced.
    fresh_seed: int = 0
    # The compiled artefacts, when the build got that far.
    built: Built | None = None
    # True when the kernel has no assembly, so only its naive C was checked.
    c_only: bool = False
    # Kernel variant directory name (`arm64`, `x86_64`, or `x86_64_avx512`).
    arch: str = ARCH
    # True when only static checks ran (no binary executed).
    static_only: bool = False


def build_all(kernel_dir: Path, asm: Path | None = None, tag: str = KERNEL,
              lint: bool = True, shared: Built | None = None,
              arch: str = ARCH) -> tuple[Built | None, Failure | None, Kernel]:
    """Lint the assembly and build the kernel, the naive reference and the harness.

    `asm` overrides the default source path, and `tag` names the build outputs;
    the selftest uses both to build broken variants. When `shared` is given for
    an assembly build, its spec, naive reference and harness are reused instead
    of being recompiled. Returns (artefacts, failure, spec), where exactly one
    of artefacts and failure is None.

    A kernel directory without assembly for a base architecture is a C kernel:
    its naive reference is the implementation. It builds without an assembly
    library, and the stack rule reads the compiler's listing of its C. For an
    optional variant such as `x86_64_avx512`, or an explicitly named `asm` that
    does not exist, a missing file is an error.

    Args:
        kernel_dir: Directory holding spec.py and naive.c.
        asm: Assembly source to build instead of the kernel's own.
        tag: Output stem for the assembled object and shared library.
        lint: Whether to run static lint checks on the assembly source.
        shared: Previously built artefacts of the same kernel whose naive
            reference and harness can be reused.
        arch: Kernel variant directory (`arm64`, `x86_64`, or `x86_64_avx512`).

    Returns:
        (artefacts, failure, spec), with one of artefacts and failure None.
    """
    k = shared.k if shared is not None else load_spec(kernel_dir)
    if asm is None and not (kernel_dir / arch / "kernel.s").exists():
        if arch != base_arch(arch):
            missing = kernel_dir / arch / "kernel.s"
            return None, Failure(BUILD_FAILED, f"no {arch} kernel at {missing}"), k
        try:
            naive = build_naive(k, kernel_dir / "naive.c")
            issues = c_stack_issues(k, kernel_dir / "naive.c")
            if issues:
                return None, Failure(LINT, issues[0], issues[1:]), k
            return Built(k, kernel_dir, None, None, naive, build_harness(k), arch=arch), None, k
        except BuildError as e:
            lines = str(e).splitlines() or ["build failed"]
            return None, Failure(BUILD_FAILED, lines[0], lines[1:_MAX_BUILD_DETAIL_LINES]), k
    asm = asm or kernel_dir / arch / "kernel.s"
    if not asm.exists():
        return None, Failure(BUILD_FAILED, f"no {arch} kernel at {asm}"), k
    if lint:
        issues = lint_source(asm.read_text(), arch)
        if issues:
            return None, Failure(LINT, issues[0], issues[1:]), k
    try:
        kernel, issues = build_asm(k, asm, tag, arch=arch)
        if issues:
            return None, Failure(LINT, issues[0], issues[1:]), k
        naive = shared.naive if shared is not None else build_naive(k, kernel_dir / "naive.c")
        harness = shared.harness if shared is not None else build_harness(k)
    except BuildError as e:
        lines = str(e).splitlines() or ["build failed"]
        return None, Failure(BUILD_FAILED, lines[0], lines[1:_MAX_BUILD_DETAIL_LINES]), k
    return Built(k, kernel_dir, asm, kernel, naive, harness, arch=arch), None, k


def _check_static(kernel_dir: Path, asm: Path | None, tag: str, arch: str,
                  shared: Built | None = None) -> CheckResult:
    """Run static lint, ISA-level, symbol, ELF, and stack-probe checks without executing code.

    Args:
        kernel_dir: Directory holding spec.py and naive.c.
        asm: Assembly source to check instead of `<kernel_dir>/<arch>/kernel.s`.
        tag: Output stem for the assembled object file.
        arch: Kernel variant directory (`arm64`, `x86_64`, or `x86_64_avx512`).
        shared: Previously loaded artefacts whose spec can be reused.

    Returns:
        CheckResult with `static_only=True`.
    """
    k = shared.k if shared is not None else load_spec(kernel_dir)
    asm = asm or kernel_dir / arch / "kernel.s"
    if not asm.exists():
        return CheckResult(k.name, False, Failure(BUILD_FAILED, f"no {arch} kernel at {asm}"),
                           arch=arch, static_only=True)
    issues = lint_source(asm.read_text(), arch)
    if issues:
        return CheckResult(k.name, False, Failure(LINT, issues[0], issues[1:]),
                           arch=arch, static_only=True)
    try:
        _, issues = build_asm(k, asm, tag, arch=arch, link=False)
    except BuildError as e:
        lines = str(e).splitlines() or ["build failed"]
        return CheckResult(k.name, False, Failure(BUILD_FAILED, lines[0], lines[1:_MAX_BUILD_DETAIL_LINES]),
                           arch=arch, static_only=True)
    if issues:
        return CheckResult(k.name, False, Failure(LINT, issues[0], issues[1:]),
                           arch=arch, static_only=True)
    return CheckResult(k.name, True, None, arch=arch, static_only=True)


@dataclass
class _Worker:
    """A running correctness subprocess and the files it reports through."""

    # The subprocess.
    proc: subprocess.Popen
    # File the worker updates with the case about to run.
    progress: Path
    # File the worker writes its outcome to.
    result: Path
    # Which code it is testing: KERNEL or NAIVE.
    who: str


def _start_worker(built: Built, dylib: Path, who: str, fresh_seed: int, case: str | None,
                  tag: str = KERNEL) -> _Worker:
    """Start a subprocess that runs the correctness cases against one library.

    Args:
        built: Compiled artefacts of the kernel.
        dylib: Shared library to check (kernel or naive).
        who: KERNEL or NAIVE.
        fresh_seed: Seed for fresh random cases.
        case: Optional single-case description to run alone.
        tag: Variant tag so concurrent checks of one kernel use distinct state files.

    Returns:
        The running worker handle.
    """
    stem = BUILD / built.k.name / f"{tag}-{who}-{os.getpid()}"
    progress, result = stem.with_suffix(".progress"), stem.with_suffix(".result")
    progress.write_text("")
    result.unlink(missing_ok=True)
    command = [sys.executable, "-m", "judge.worker", str(built.kernel_dir), str(dylib),
               str(built.harness), str(progress), str(result), str(fresh_seed)]
    if case:
        command += ["--case", case]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return _Worker(proc, progress, result, who)


def _collect(worker: _Worker) -> tuple[Failure | None, int]:
    """Wait for a worker and turn its outcome into (failure, cases run).

    Handles the three ways a worker can end: it hangs, it is killed by a
    signal, or it exits and leaves a result file.
    """
    try:
        _, stderr = worker.proc.communicate(timeout=_TIMEOUT_SECONDS)
        timed_out = False
    except subprocess.TimeoutExpired:
        worker.proc.kill()
        _, stderr = worker.proc.communicate()
        timed_out = True
    last_case = worker.progress.read_text().strip() or None
    outcome = json.loads(worker.result.read_text()) if worker.result.exists() else None
    worker.progress.unlink(missing_ok=True)
    worker.result.unlink(missing_ok=True)

    if timed_out:
        return Failure(CRASH, f"did not finish within {_TIMEOUT_SECONDS} seconds",
                       case=last_case, who=worker.who), 0
    returncode = worker.proc.returncode
    if returncode < 0:  # killed by a signal
        name = signal.Signals(-returncode).name
        if -returncode in _MEMORY_SIGNALS:
            message = f"crashed with {name}: accessed memory outside a buffer, or wrote to an input"
            return Failure(MEMORY_SAFETY, message, case=last_case, who=worker.who), 0
        return Failure(CRASH, f"crashed with {name}", case=last_case, who=worker.who), 0
    if returncode != 0 or outcome is None:
        # The worker itself raised: a bug in the judge or in the kernel's spec.
        lines = stderr.strip().splitlines()
        message = lines[-1] if lines else "worker failed"
        return Failure(JUDGE_ERROR, message, lines[-_MAX_TRACEBACK_LINES:-1],
                       case=last_case, who=worker.who), 0

    if outcome["ok"]:
        return None, outcome["cases"]
    details = []
    if "expected" in outcome:
        details = [f"expected: {outcome['expected']}", f"got:      {outcome['got']}"]
    failure = Failure(outcome["category"], outcome["message"], details, outcome["case"], worker.who)
    return failure, outcome["cases"]


def check(kernel_dir: Path, asm: Path | None = None, case: str | None = None,
          fresh_seed: int | None = None, tag: str = KERNEL,
          shared: Built | None = None, check_naive: bool = True,
          arch: str = ARCH, static_only: bool = False) -> CheckResult:
    """Lint, build and run every correctness case.

    The kernel and the naive reference run in parallel subprocesses. A wrong
    naive reference is reported first, since nothing else can be trusted then.
    Pass `case` to run a single case, as printed by an earlier failure.

    Args:
        kernel_dir: Directory holding spec.py and naive.c.
        asm: Assembly source to check instead of the kernel's own.
        case: Optional single-case description to run alone.
        fresh_seed: Optional seed for fresh random cases.
        tag: Output stem for the assembled variant.
        shared: Previously built artefacts of the same kernel whose naive
            reference and harness can be reused.
        check_naive: Whether to also run the correctness cases against naive.c.
            The selftest disables this for broken and passing variants once the
            fixture's naive reference has already been checked.
        arch: Kernel variant directory (`arm64`, `x86_64`, or `x86_64_avx512`).
        static_only: When True, run lint, ISA-level, symbol, ELF, and
            stack-probe checks without executing the kernel.

    Returns:
        The outcome of the check.
    """
    if static_only:
        return _check_static(kernel_dir, asm, tag, arch, shared=shared)
    built, failure, k = build_all(kernel_dir, asm, tag, shared=shared, arch=arch)
    if failure:
        return CheckResult(k.name, False, failure, arch=arch)
    if fresh_seed is None:
        fresh_seed = int.from_bytes(os.urandom(_SEED_BYTES), "little")

    workers = []
    if check_naive or not built.kernel:
        workers.append(_start_worker(built, built.naive, NAIVE, fresh_seed, case, tag))
    if built.kernel:
        workers.append(_start_worker(built, built.kernel, KERNEL, fresh_seed, case, tag))
    outcomes = {worker.who: _collect(worker) for worker in workers}

    if NAIVE in outcomes:
        naive_failure, naive_cases = outcomes[NAIVE]
        if naive_failure:
            if naive_failure.category != JUDGE_ERROR:
                naive_failure = Failure(REFERENCE, f"naive.c is wrong: {naive_failure.message}",
                                        naive_failure.details, naive_failure.case, NAIVE)
            return CheckResult(k.name, False, naive_failure, fresh_seed=fresh_seed, built=built, arch=arch)
        if not built.kernel:
            return CheckResult(k.name, True, None, naive_cases, fresh_seed, built, c_only=True, arch=arch)
    kernel_failure, cases = outcomes[KERNEL]
    return CheckResult(k.name, kernel_failure is None, kernel_failure, cases, fresh_seed, built, arch=arch)


def format_result(result: CheckResult, command_name: str | None = None) -> str:
    """Render a check outcome as the PASS or FAIL text shown to the user.

    `command_name` is the kernel name to use in the suggested rerun command.
    """
    return render("check.txt.j2", result=result, arch=result.arch, host_arch=ARCH,
                  command_name=command_name).rstrip()
