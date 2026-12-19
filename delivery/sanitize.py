"""Runs `delivery check` on a build of hotkernels with AddressSanitizer and
UndefinedBehaviorSanitizer (issue 274).

The binding's C and the kernels that ship as C are compiled with
`-fsanitize=address,undefined` (meson's `b_sanitize`), into an environment of
their own under build/, so the project's environment keeps its plain build.
`delivery check` then runs in that environment. A read or write outside a
buffer the C code owns or was given, a misaligned load, an overflow of a
signed integer and the rest stop the process that made it with the
sanitizer's report. The assembly kernels are not instrumented; the guard
pages of `delivery check --guard-pages` are their test.

CPython is not built with the sanitizer, so its runtime must be loaded before
the interpreter starts: preloaded on Linux, inserted on macOS. macOS ignores
DYLD_INSERT_LIBRARIES for its own programs, /bin/sh among them, so the check
is started as the environment's Python itself, never through the shell
wrapper of its `delivery` script. The settings below pass to the worker
processes the check starts.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer

log = logging.getLogger(__name__)

# The repository.
ROOT = Path(__file__).resolve().parent.parent
# The environment the sanitized build goes into. build/ is not tracked.
ENVIRONMENT = ROOT / "build" / "sanitize"
# What meson builds the extension with: its built-in option for the sanitizers.
SETUP_ARGS = "hotkernels:setup-args=-Db_sanitize=address,undefined"
# The compiler meson builds with, which is the one whose runtime is loaded.
COMPILER = os.environ.get("CC", "cc")
# Per platform: the sanitizer runtime's file name, as the compiler finds it,
# and the variable that loads it ahead of the interpreter. Apple's clang
# links ASan and UBSan into one library; GCC's libasan is loaded first and
# its libubsan as a dependency of the extension.
RUNTIMES = {
    "darwin": ("libclang_rt.asan_osx_dynamic.dylib", "DYLD_INSERT_LIBRARIES"),
    "linux": ("libasan.so", "LD_PRELOAD"),
}
# AddressSanitizer's settings.
#   strip_env=0: on macOS the runtime removes itself from
#     DYLD_INSERT_LIBRARIES once loaded, and the worker processes, started
#     without it, would fail to load the extension; this keeps it.
#   detect_leaks=0: CPython frees little of what it holds at exit, by design.
#   allocator_may_return_null=1: an allocation too large for memory fails as
#     malloc's does, with NULL, which NumPy turns into a MemoryError, instead
#     of stopping the process.
ASAN_OPTIONS = "strip_env=0:detect_leaks=0:allocator_may_return_null=1"
# UndefinedBehaviorSanitizer's settings: stop at the first finding, as
# AddressSanitizer does, with the stack that led to it. Nothing is suppressed:
# every finding, in the binding or in a kernel that ships as C, stops the run.
UBSAN_OPTIONS = "halt_on_error=1:print_stacktrace=1"
# What starts `delivery check` in the environment's Python: the command line's
# arguments follow it, as they follow the `delivery` script.
CHECK_PROGRAM = "from delivery.cli import app; app(prog_name='delivery')"
# Separator between index and total in `--shard`.
_SHARD_SEPARATOR = "/"
# Exit codes returned by the standalone CLI.
_EXIT_OK = 0
_EXIT_FAILED = 1

app = typer.Typer(add_completion=False, help=__doc__)


def _uv() -> str:
    """Return the uv program: the one that started this process, else the one on PATH."""
    return os.environ.get("UV", "uv")


def build() -> Path:
    """Build hotkernels with the sanitizers into ENVIRONMENT, with the project's other packages.

    The package is rebuilt every time: the build cache would otherwise keep a
    build of the same sources made without the option.

    Returns:
        The environment's Python.

    Raises:
        subprocess.CalledProcessError: uv failed.
    """
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env["UV_PROJECT_ENVIRONMENT"] = str(ENVIRONMENT)
    log.info("building hotkernels with -fsanitize=address,undefined into %s", ENVIRONMENT)
    subprocess.run([_uv(), "sync", "--config-settings-package", SETUP_ARGS, "--reinstall-package", "hotkernels"],
                   cwd=ROOT, env=env, check=True)
    return ENVIRONMENT / "bin" / "python"


def runtime() -> tuple[str, str]:
    """Find the sanitizer runtime of the compiler that built the extension.

    Returns:
        The environment variable that loads it, and its path.

    Raises:
        RuntimeError: The platform is neither macOS nor Linux, or the compiler
            does not have the runtime.
    """
    if sys.platform not in RUNTIMES:
        raise RuntimeError(f"the sanitizer run is set up for macOS and Linux, not {sys.platform}")
    name, variable = RUNTIMES[sys.platform]
    # The compiler prints the name back unchanged when it has no such file.
    found = subprocess.run([COMPILER, f"-print-file-name={name}"], capture_output=True, text=True,
                           check=True).stdout.strip()
    if not Path(found).is_absolute() or not Path(found).exists():
        raise RuntimeError(f"{COMPILER} has no {name}")
    return variable, found


def run_check(python: Path, arguments: list[str]) -> int:
    """Run `delivery check` with `arguments` in the sanitized environment.

    Args:
        python: The environment's Python, from `build`.
        arguments: The command line after `delivery`, starting with `check`.

    Returns:
        The check's exit status: 0 when it passed, other when a case failed or
        a sanitizer stopped a process.
    """
    variable, path = runtime()
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env[variable] = path
    env["ASAN_OPTIONS"] = ASAN_OPTIONS
    env["UBSAN_OPTIONS"] = UBSAN_OPTIONS
    log.info("%s=%s", variable, path)
    return subprocess.run([str(python), "-c", CHECK_PROGRAM, *arguments], cwd=ROOT, env=env, check=False).returncode


def _validate_shard(spec: str) -> None:
    """Validate a 1-based `INDEX/TOTAL` shard string without importing `delivery.check`.

    Args:
        spec: Shard string such as `"1/3"`.

    Raises:
        ValueError: When `spec` is malformed or out of bounds.
    """
    parts = spec.split(_SHARD_SEPARATOR)
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"expected INDEX/TOTAL, got {spec!r}")
    index, total = int(parts[0]), int(parts[1])
    if total < 1 or index < 1 or index > total:
        raise ValueError(f"shard index must be between 1 and total (>= 1), got {spec!r}")


@app.command()
def main(
    only: Optional[str] = typer.Option(None, help="Run one operation, for example `clip`."),
    case: Optional[str] = typer.Option(None, help="Run only cases whose label contains this text."),
    jobs: int = typer.Option(os.cpu_count() or 1, min=1,
                             help="Worker processes. Default: one per core. 1 runs everything in one process."),
    memory_only: bool = typer.Option(False, help="Skip plain-NumPy comparison and result hashing; exercise "
                                                 "hotkernels under the sanitizers only."),
    shard: Optional[str] = typer.Option(None, help="Run one 1-based slice of the cases, e.g. `1/3`."),
) -> None:
    """Build hotkernels with ASan/UBSan and run `delivery check` without building plain `hotkernels`.

    Args:
        only: Operation to restrict the run to.
        case: Text a case's label must contain.
        jobs: Number of worker processes of the check.
        memory_only: Whether to skip the plain-NumPy pass and result hashing.
        shard: Optional 1-based `INDEX/TOTAL` slice for splitting across runners.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if shard is not None:
        try:
            _validate_shard(shard)
        except ValueError as error:
            raise typer.BadParameter(str(error), param_hint="--shard") from error
    python = build()
    arguments = ["check", "--jobs", str(jobs)]
    if only is not None:
        arguments += ["--only", only]
    if case is not None:
        arguments += ["--case", case]
    if memory_only:
        arguments.append("--memory-only")
    if shard is not None:
        arguments += ["--shard", shard]
    raise typer.Exit(_EXIT_OK if run_check(python, arguments) == 0 else _EXIT_FAILED)


if __name__ == "__main__":
    app()
