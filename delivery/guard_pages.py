"""Builds and installs the guard-page allocator of `delivery check --guard-pages`.

guard_pages.c is a NumPy data allocator (NEP 49) that ends every array at an
inaccessible page, so a kernel or a loop of the binding that touches one byte
past an array crashes the worker that ran it. It is built once per run, as a
Python extension module, into a temporary directory removed when the process
ends, and every process that runs cases imports it from there and installs it
before it makes its first array.
"""
from __future__ import annotations

import atexit
import contextlib
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np

# The allocator's source, beside this file.
SOURCE = Path(__file__).resolve().parent / "guard_pages.c"
# Name of the module, as its init function names it.
MODULE = "guard_pages"
# The compiler: the one the environment names, else the system's.
COMPILER = os.environ.get("CC", "cc")
# Flags for an extension module whose references to the interpreter are
# resolved when the interpreter loads it: a bundle on macOS, a shared object
# of position-independent code on Linux.
EXTENSION_FLAGS = {
    "darwin": ("-O2", "-bundle", "-undefined", "dynamic_lookup"),
    "linux": ("-O2", "-shared", "-fPIC"),
}
# The name NumPy reports for the allocator once it is installed, as
# guard_pages.c names its handler.
HANDLER_NAME = "hotkernels_guard_pages"

# Loaded guard_pages extension module in this process, set by `load`.
_loaded = None


def is_loaded() -> bool:
    """Return whether the guard-page extension has been loaded in this process."""
    return _loaded is not None


def build() -> Path:
    """Compile guard_pages.c into a temporary directory removed at exit.

    Returns:
        The path of the built extension module, to pass to `load` or `install`.

    Raises:
        RuntimeError: The platform is neither macOS nor Linux, or the compiler
            failed.
    """
    flags = EXTENSION_FLAGS.get(sys.platform)
    if flags is None:
        raise RuntimeError(f"guard pages are built for macOS and Linux, not {sys.platform}")
    directory = Path(tempfile.mkdtemp(prefix="guard-pages-"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    target = directory / f"{MODULE}{sysconfig.get_config_var('EXT_SUFFIX')}"
    includes = [f"-I{sysconfig.get_paths()['include']}", f"-I{np.get_include()}"]
    done = subprocess.run([COMPILER, *flags, *includes, "-o", str(target), str(SOURCE)],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{COMPILER} failed to build {SOURCE.name}:\n{done.stderr}")
    return target


def load(module_path: Path) -> None:
    """Load the guard-page extension and verify NumPy accepts it, leaving the default allocator active.

    Used as the initializer of worker processes so `active()` can switch the
    guard-page allocator on only around hotkernels calls instead of paying
    three syscalls per array during plain-NumPy reference runs and result
    hashing.

    Args:
        module_path: The extension module `build` returned.

    Raises:
        RuntimeError: NumPy does not report the allocator as installed during
            the verification probe.
    """
    global _loaded
    spec = importlib.util.spec_from_file_location(MODULE, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    previous = module.install()
    try:
        name = np._core.multiarray.get_handler_name()
        if name != HANDLER_NAME:
            raise RuntimeError(f"NumPy reports the data allocator {name!r}, not {HANDLER_NAME!r}")
    finally:
        module.restore(previous)
    _loaded = module


@contextlib.contextmanager
def active() -> Iterator[None]:
    """Enable the guard-page allocator for the duration of the block when loaded.

    When `load` has not been called in this process this is a no-op. Arrays
    allocated inside the block keep the guard-page handler until freed, even
    after the block restores NumPy's previous allocator.

    Yields:
        None.
    """
    if _loaded is None:
        yield
        return
    previous = _loaded.install()
    try:
        yield
    finally:
        _loaded.restore(previous)


def install(module_path: Path) -> None:
    """Make the allocator at `module_path` NumPy's data allocator in this thread.

    Arrays made from then on, in this thread, end at a guard page; arrays made
    before keep the allocator that made them.

    Args:
        module_path: The extension module `build` returned.

    Raises:
        RuntimeError: NumPy does not report the allocator as installed.
    """
    load(module_path)
    _loaded.install()
