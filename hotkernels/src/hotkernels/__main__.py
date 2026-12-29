"""`python -m hotkernels`: run a script or a module with hotkernels installed.

    python -m hotkernels [--inexact] [--report] [--profile FILE] script.py [args ...]
    python -m hotkernels [--inexact] [--report] [--profile FILE] -m module [args ...]

`--profile FILE` runs it inside `hotkernels.profile()` and saves the profile
to FILE when it ends, as JSON to attach to an issue.

The script runs as `python script.py` would run it, as `__main__`, with its
own arguments in `sys.argv` and its directory first on `sys.path`, so it needs
no change at all. Its exit status is the command's.

The options are read from `sys.argv` by hand rather than with `typer`, the
repository's rule for command lines: this code ships in the package, and a
command-line library would become a dependency of every installation. After
the options, everything is passed to the script untouched.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import logging
import os
import pkgutil
import sys
import types
from dataclasses import dataclass, field

import hotkernels

# The command's options.
INEXACT = "--inexact"
REPLAY = "--replay"
REPORT = "--report"
PROFILE = "--profile"
THREADS = "--threads"
MODULE = "-m"
HELP = ("-h", "--help")
# Ends the options, for a script whose name starts with a dash.
END_OF_OPTIONS = "--"

# Exit status for a command line that cannot be understood, as Python's own.
USAGE_ERROR = 2

USAGE = """\
usage: python -m hotkernels [--inexact] [--replay] [--threads N] [--report] [--profile FILE] script.py [args ...]
       python -m hotkernels [--inexact] [--replay] [--threads N] [--report] [--profile FILE] -m module [args ...]

Runs the script or module as python would, with hotkernels.install() in
effect, and exits with its status.

  --inexact        also install the kernels that are not bit-identical to NumPy
  --replay         enable PEP 523 trace replay and loop IR lowering (CPython 3.12-3.14)
  --threads N      worker threads for multi-core execution (positive int, 0, or auto)
  --report         print hotkernels.report() to standard error when it ends
  --profile FILE   record the NumPy calls it makes with hotkernels.profile(),
                   save them to FILE as JSON and print them to standard error"""

# The command's logger. Not `__name__`: run with -m, that is "__main__", the
# same logger as a user's script that calls logging.getLogger(__name__).
CLI_LOGGER = "hotkernels.cli"

log = logging.getLogger(CLI_LOGGER)


class UsageError(Exception):
    """The command line cannot be understood; the message says why."""


@dataclass(frozen=True)
class Invocation:
    """What to run, and how, as read from the command line."""

    # Whether to install the kernels that are not bit-identical to NumPy.
    inexact: bool
    # Whether to enable PEP 523 replay and loop IR lowering.
    replay: bool
    # Whether to print the report when the script ends.
    report: bool
    # Where to save a profile of the script's NumPy calls, or None for no profile.
    profile: str | None
    # Worker thread count, or None to use HOTKERNELS_THREADS / default.
    threads: int | None
    # The script's path, or the module's name when `is_module` is set.
    target: str
    # Whether `target` is a module to run as `python -m` would.
    is_module: bool
    # The arguments that follow the target, passed to it untouched.
    args: list[str] = field(default_factory=list)


def _parse_threads(value: str) -> int:
    """Parse a `--threads` option value (`auto`, `0`, or a positive integer).

    Args:
        value: Raw string value from the command line.

    Returns:
        Non-negative thread count (`0` means auto).

    Raises:
        UsageError: If the value is neither `auto` nor a non-negative integer.
    """
    text = value.strip().lower()
    if text == "auto":
        return 0
    try:
        count = int(text)
    except ValueError as error:
        raise UsageError(f"--threads expects a non-negative int or 'auto', got {value!r}") from error
    if count < 0:
        raise UsageError(f"--threads must be >= 0, got {count}")
    return count


def parse(argv: list[str]) -> Invocation | None:
    """Read the command line.

    Args:
        argv: The arguments after `python -m hotkernels`.

    Returns:
        What to run, or None when help was asked for.
    """
    inexact = replay = report = False
    profile = None
    threads: int | None = None
    position = 0
    while position < len(argv):
        arg = argv[position]
        if arg in HELP:
            return None
        if arg == INEXACT:
            inexact = True
        elif arg == REPLAY:
            replay = True
        elif arg == REPORT:
            report = True
        elif arg == THREADS:
            if position + 1 == len(argv):
                raise UsageError("--threads needs a thread count or 'auto'")
            position += 1
            threads = _parse_threads(argv[position])
        elif arg.startswith(f"{THREADS}="):
            threads = _parse_threads(arg[len(THREADS) + 1:])
        elif arg == PROFILE:
            if position + 1 == len(argv):
                raise UsageError("--profile needs a file to save the profile to")
            position += 1
            profile = argv[position]
        elif arg == MODULE:
            if position + 1 == len(argv):
                raise UsageError("-m needs a module name")
            return Invocation(inexact, replay, report, profile, threads, argv[position + 1], True, argv[position + 2:])
        elif arg.startswith(MODULE) and not arg.startswith("--"):
            # Python's own -mmodule spelling, with no space.
            return Invocation(inexact, replay, report, profile, threads, arg[len(MODULE):], True, argv[position + 1:])
        elif arg == END_OF_OPTIONS:
            position += 1
            break
        elif arg.startswith("-"):
            raise UsageError(f"unknown option {arg}")
        else:
            break
        position += 1
    if position == len(argv):
        raise UsageError("no script or module to run")
    return Invocation(inexact, replay, report, profile, threads, argv[position], False, argv[position + 1:])


def run(invocation: Invocation) -> None:
    """Install hotkernels and run the script or module, inside a profile when one is asked for.

    A `SystemExit` from the script passes through, so its exit status is the
    command's. The profile is saved and the report printed however the
    script ends.

    Args:
        invocation: What to run.
    """
    hotkernels.install(inexact=invocation.inexact, replay=invocation.replay, threads=invocation.threads)
    sys.argv = [invocation.target, *invocation.args]
    # Resolve before the script runs, in case it calls os.chdir().
    profile_path = os.path.abspath(invocation.profile) if invocation.profile is not None else None
    # Keep hotkernels' own __main__ module alive through finally after
    # _run_target permanently replaces sys.modules["__main__"].
    previous_main = sys.modules.get("__main__")
    profile = hotkernels.profile() if profile_path is not None else contextlib.nullcontext()
    try:
        with profile:
            _run_target(invocation)
    finally:
        if profile_path is not None:
            profile.save(profile_path)
            log.info("%s\n\nSaved to %s", profile, invocation.profile)
        if invocation.report:
            log.info("%s", hotkernels.report())
        del previous_main


def _exec_in_main(code: types.CodeType, *, file: str | None, spec=None,
                  package: str | None = None, loader=None, cached: str | None = None) -> None:
    """Execute `code` in a fresh `__main__` module kept in `sys.modules`.

    Leaving the executed module installed in `sys.modules["__main__"]` matches
    plain `python` so `atexit` handlers and surviving threads can pickle
    classes and functions defined at top level.

    Args:
        code: Compiled code object to execute.
        file: Value for `__file__`.
        spec: Value for `__spec__`.
        package: Value for `__package__`.
        loader: Value for `__loader__`.
        cached: Value for `__cached__`.
    """
    module = types.ModuleType("__main__")
    module.__dict__.update(
        __name__="__main__",
        __file__=file,
        __cached__=cached,
        __doc__=None,
        __loader__=loader,
        __package__=package,
        __spec__=spec,
    )
    sys.modules["__main__"] = module
    exec(code, module.__dict__)


def _find_module(mod_name: str):
    """Locate a module or package's `__main__` and return its spec and code object.

    Args:
        mod_name: Dotted module name passed after `-m`.

    Returns:
        Tuple `(spec, code)` ready to execute as `__main__`.

    Raises:
        ImportError: If the module name is relative, cannot be found, is a
            package without `__main__`, or has no code object.
    """
    if mod_name.startswith("."):
        raise ImportError(f"Relative module names not supported: {mod_name!r}", name=mod_name)
    pkg_name, _, _ = mod_name.rpartition(".")
    if pkg_name:
        try:
            __import__(pkg_name)
        except ImportError as error:
            if error.name is None or (error.name != pkg_name and not pkg_name.startswith(error.name + ".")):
                raise
    spec = importlib.util.find_spec(mod_name)
    if spec is None:
        raise ImportError(f"No module named {mod_name}", name=mod_name)
    if spec.submodule_search_locations is not None:
        if mod_name == "__main__" or mod_name.endswith(".__main__"):
            raise ImportError(f"Cannot use package as __main__ module: {mod_name!r}", name=mod_name)
        pkg_main = f"{mod_name}.__main__"
        try:
            return _find_module(pkg_main)
        except ImportError as error:
            if mod_name not in sys.modules:
                raise
            raise ImportError(
                f"{error}; {mod_name!r} is a package and cannot be directly executed",
                name=mod_name,
            ) from error
    if spec.loader is None:
        raise ImportError(f"{mod_name!r} is a namespace package and cannot be executed", name=mod_name)
    code = spec.loader.get_code(spec.name)
    if code is None:
        raise ImportError(f"No code object available for {mod_name!r}", name=mod_name)
    return spec, code


def _set_path_head(entry: str, *, always_insert: bool = False) -> None:
    """Place `entry` at the front of `sys.path` as plain `python` would.

    Under `PYTHONSAFEPATH=1` or `-P`, plain `python` keeps `PYTHONPATH` intact
    for regular scripts (`always_insert=False`), while directories and zip
    archives still prepend themselves (`always_insert=True`).

    Args:
        entry: Absolute directory or archive path.
        always_insert: True for directory or zip-archive execution.
    """
    if sys.flags.safe_path:
        if always_insert:
            sys.path.insert(0, entry)
        return
    if sys.path:
        sys.path[0] = entry
    else:
        sys.path.insert(0, entry)


def _run_module(mod_name: str) -> None:
    """Run a module as `python -m mod_name` does, keeping it as `__main__`.

    Args:
        mod_name: Dotted module name.
    """
    spec, code = _find_module(mod_name)
    if spec.origin is not None:
        sys.argv[0] = spec.origin
    _exec_in_main(
        code,
        file=spec.origin,
        spec=spec,
        package=spec.parent,
        loader=spec.loader,
        cached=spec.cached,
    )


def _run_path(target: str) -> None:
    """Run a script, directory, or zip archive as `python target` does.

    Args:
        target: Path passed on the command line.

    Raises:
        ImportError: If a directory or zip archive has no runnable `__main__`.
    """
    script_path = os.path.abspath(target)
    real_path = os.path.realpath(target)
    importer = pkgutil.get_importer(script_path)
    if importer is not None:
        _set_path_head(real_path, always_insert=True)
        spec = importer.find_spec("__main__")
        if spec is None or spec.loader is None:
            raise ImportError(f"can't find '__main__' module in {target!r}")
        code = spec.loader.get_code("__main__")
        if code is None:
            raise ImportError(f"no code object available for '__main__' in {target!r}")
        _exec_in_main(
            code,
            file=spec.origin,
            spec=spec,
            package=spec.parent,
            loader=spec.loader,
            cached=spec.cached,
        )
        return
    _set_path_head(os.path.dirname(real_path))
    with io.open_code(script_path) as handle:
        code = pkgutil.read_code(handle)
    if code is None:
        with io.open_code(script_path) as handle:
            code = compile(handle.read(), script_path, "exec")
    _exec_in_main(code, file=script_path)


def _run_target(invocation: Invocation) -> None:
    """Run the script or module as `python` would.

    Args:
        invocation: What to run; `sys.argv` is already set for it.
    """
    if invocation.is_module:
        _run_module(invocation.target)
    else:
        _run_path(invocation.target)


def _configure_logging() -> None:
    """Send the command's messages to standard error, leaving the root logger alone.

    The root logger belongs to the user's program, which runs in this process.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def main(argv: list[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: The arguments after `python -m hotkernels`; `sys.argv[1:]` when None.
    """
    _configure_logging()
    try:
        invocation = parse(sys.argv[1:] if argv is None else argv)
    except UsageError as error:
        log.error("python -m hotkernels: %s\n\n%s", error, USAGE)
        raise SystemExit(USAGE_ERROR)
    if invocation is None:
        log.info("%s", USAGE)
        return
    run(invocation)


if __name__ == "__main__":
    main()
