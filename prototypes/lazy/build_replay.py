"""Builds the PEP 523 tape replay C extension, `_replay.c`, beside this file.

    uv run python -m prototypes.lazy.build_replay

The module targets CPython 3.12, 3.13 and 3.14 GIL builds and NumPy 2.x. It
compiles with `-ffp-contract=off` so floating-point operations inside C loops
keep NumPy's exact rounding.
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import sysconfig
from pathlib import Path

import numpy
import typer

log = logging.getLogger(__name__)

# The compiler, matching `build_core.py` and `judge/build.py`.
CC = "clang"
# Directory containing the lazy prototype built extensions.
LAYER = Path(__file__).resolve().parent
# Canonical C sources inside the hotkernels package.
C_DIR = LAYER.parent.parent / "hotkernels" / "src" / "hotkernels" / "_replay"
FUSED_DIR = LAYER.parent.parent / "hotkernels" / "src" / "hotkernels" / "_fused"
POOL_DIR = LAYER.parent.parent / "hotkernels" / "src" / "hotkernels" / "_pool"
# C source and header files and Python extension module name.
SOURCES = (
    C_DIR / "_replay.c",
    C_DIR / "_replay_parse.c",
    C_DIR / "_replay_cache.c",
    C_DIR / "_replay_kernels.c",
    C_DIR / "_replay_exec.c",
    FUSED_DIR / "_bitmask.c",
)
HEADERS = (
    C_DIR / "_replay_internal.h",
    FUSED_DIR / "_bitmask.h",
    FUSED_DIR / "_fused_internal.h",
    POOL_DIR / "hk_pool.h",
)
MODULE = "_replay"
# Compiler flags: optimised, PIC, shared library, strict FP rounding (no FMA contraction), warnings on.
FLAGS = ("-O2", "-fPIC", "-shared", "-ffp-contract=off", "-Wall")
# POSIX pthread flag for worker pool headers.
POSIX_FLAGS = ("-pthread",)
# On macOS, extension symbols resolve against the hosting Python process at load time.
MACOS_FLAGS = ("-undefined", "dynamic_lookup")

app = typer.Typer(add_completion=False)


class NoCompiler(RuntimeError):
    """Raised when the C compiler is not available on PATH."""


def target() -> Path:
    """Return the path of the compiled extension module for the active Python."""
    return LAYER / f"{MODULE}{sysconfig.get_config_var('EXT_SUFFIX')}"


def build(force: bool = False) -> Path:
    """Compile `_replay.c` if the extension is missing or older than its source.

    Args:
        force: Whether to recompile even when the built module is up to date.

    Returns:
        Path to the compiled extension module.

    Raises:
        NoCompiler: When clang is not installed.
        subprocess.CalledProcessError: When compilation fails.
    """
    built = target()
    newest_source = max(p.stat().st_mtime for p in (*SOURCES, *HEADERS))
    if not force and built.exists() and built.stat().st_mtime >= newest_source:
        return built
    if shutil.which(CC) is None:
        raise NoCompiler(f"{CC} is not installed")
    flags = [
        *FLAGS,
        *(POSIX_FLAGS if platform.system() != "Windows" else ()),
        *(MACOS_FLAGS if platform.system() == "Darwin" else ()),
    ]
    inc = sysconfig.get_paths()["include"]
    includes = [
        f"-I{inc}",
        f"-I{os.path.join(inc, 'internal')}",
        f"-I{numpy.get_include()}",
        f"-I{FUSED_DIR}",
        f"-I{POOL_DIR}",
    ]
    staged = built.with_name(f".{built.name}.{os.getpid()}.tmp")
    command = [CC, *flags, *includes, *(str(s) for s in SOURCES), "-o", str(staged)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        os.replace(staged, built)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return built


@app.command()
def main(force: bool = typer.Option(False, help="Compile even when the module is newer than its source.")) -> None:
    """Build the PEP 523 replay extension and log its path.

    Args:
        force: Whether to recompile even when the built module is up to date.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        log.info("built %s", build(force))
    except subprocess.CalledProcessError as error:
        log.error("%s", error.stderr)
        raise typer.Exit(1) from error


if __name__ == "__main__":
    app()
