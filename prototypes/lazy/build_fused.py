"""Builds the lazy layer's fused kernels, and the module that calls them, into an extension beside this file.

    uv run python -m prototypes.lazy.build_fused

Every directory of `prototypes/lazy/kernels/` is one fused kernel, laid out
as the kernels of `kernels/` are: `spec.py`, `naive.c`, and `kernel.s` under
the architecture's name where one was written. This command assembles the
`kernel.s` of the machine's architecture, or compiles `naive.c` where there
is none, generates the table `_fused.c` reads them from, and links the lot
into `_fused`. The layer runs without the module, computing every node with
NumPy's own call, and `fuse.enable()` takes it when it is there.

It needs clang and NumPy's headers.
"""
from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import platform
import shutil
import subprocess
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy
import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from judge.build import ARCH, C_FLAGS
from judge.spec import In, Kernel, Out, Scalar, Size, load_spec

log = logging.getLogger(__name__)

# The compiler. The same one `judge/build.py` calls.
CC = "clang"
# The directory of the layer, where the kernels and built module live.
LAYER = Path(__file__).resolve().parent
# Canonical C sources inside the hotkernels package.
C_DIR = LAYER.parent.parent / "hotkernels" / "src" / "hotkernels" / "_fused"
# Shared pool header directory included by `_fused.c`.
POOL_INCLUDE = LAYER.parent.parent / "hotkernels" / "src" / "hotkernels" / "_pool"
# The fused kernels, one directory each.
KERNELS = LAYER / "kernels"
# Package kernels directory holding the clean-room SIMD math kernels.
MATH_KERNELS = LAYER.parent.parent / "kernels"
# The source of the module that calls them, and the name it is imported by.
SOURCE, MODULE = C_DIR / "_fused.c", "_fused"
# Pure C11 tile execution kernel for temporal blocking (compiled with `-ffp-contract=off`).
TEMPORAL_SOURCE, INTERNAL_HEADER = C_DIR / "_temporal.c", C_DIR / "_fused_internal.h"
# Thin C tile wrappers for binary math kernels with one scalar operand.
MATH_STEPS_HEADER = C_DIR / "_math_steps.h"
# Pure C11/SIMD bitpacked boolean mask kernels linked into `_fused`.
BITMASK_SOURCE, BITMASK_HEADER = C_DIR / "_bitmask.c", C_DIR / "_bitmask.h"
# Pure C11/SIMD symbolic array kernels linked into `_fused` (compiled with `-ffp-contract=off`).
SYMBOLIC_SOURCE, SYMBOLIC_HEADER = C_DIR / "_symbolic.c", C_DIR / "_symbolic.h"
# Pure C11/SIMD Dictionary and RLE kernels linked into `_fused`.
DICT_RLE_SOURCE, DICT_RLE_HEADER = C_DIR / "_dict_rle.c", C_DIR / "_dict_rle.h"
# Pure C11/SIMD bit-packed integer columns linked into `_fused`, and the block layout under them.
BITPACKED_SOURCE, BITPACKED_HEADER = C_DIR / "_bitpacked.c", C_DIR / "_bitpacked.h"
BP256_SOURCE, BP256_HEADERS = C_DIR / "_bp256.c", (C_DIR / "_bp256.h", C_DIR / "_bp256_simd.h")
# Pure C11/SIMD decimal float64 comparison columns linked into `_fused` (compiled with `-ffp-contract=off`).
DECIMAL_SOURCE, DECIMAL_HEADER = C_DIR / "_decimal.c", C_DIR / "_decimal.h"
# Time-boxed ALP lossless float64 spike kernels linked into `_fused` (compiled with `-ffp-contract=off`).
ALP_SOURCE, ALP_HEADER = C_DIR / "_alp_spike.c", C_DIR / "_alp_spike.h"
# Where the generated table and the kernels' objects go. Not committed: the name is in `.gitignore`.
BUILD = LAYER / "build"
# The table `_fused.c` includes, and the template it is written from.
TABLE, TABLE_TEMPLATE = "_fused_kernels.h", "fused_kernels.h.j2"
# Advisory lock file held while rendering the table, compiling objects, and linking `_fused`.
LOCK_FILE = ".build.lock"
# Where the layer keeps its templates.
TEMPLATES = LAYER / "templates"
# Flags for the module: optimised, position-independent, a shared library, with the warnings on.
FLAGS = ("-O2", "-fPIC", "-shared", "-Wall")
# On POSIX platforms link pthread for the optional multi-core worker pool in `_fused.c`.
POSIX_FLAGS = ("-pthread",)
# On macOS an extension leaves Python's own symbols to be found when it is loaded.
MACOS_FLAGS = ("-undefined", "dynamic_lookup")
# The headers a `naive.c` counts on, which the judge supplies with the prototype it generates.
NAIVE_HEADERS = ("stddef.h", "stdint.h", "stdbool.h")
# The element types a fused kernel may have.
ELEMENT_TYPES = ("f64", "f32")
# What a reduction returns and what any other fused kernel returns, as a spec names them.
RETURNS_NUMBER, RETURNS_NOTHING = "f64", "void"

app = typer.Typer(add_completion=False)


class NoCompiler(RuntimeError):
    """Raised when the compiler is not installed."""


class BadSpec(ValueError):
    """Raised for a kernel whose arguments are not in the order a fused kernel's must be."""


@dataclass(frozen=True)
class Fused:
    """One fused kernel as the build and the layer need it."""

    # The kernel's name: its directory's, and its C function's.
    name: str
    # Its directory.
    directory: Path
    # Its spec.
    spec: Kernel
    # How many arrays it reads and how many numbers it takes.
    vectors: int
    scalars: int
    # True for a kernel that returns one number, False for one that fills an output array.
    reduces: bool
    # Element type name: "f64" or "f32".
    dtype: str = "f64"
    # True for an inexact clean-room math step kernel.
    inexact: bool = False
    # Optional override source path for backing math kernels outside `prototypes/lazy/kernels/`.
    source_override: Path | None = None

    @property
    def source(self) -> Path:
        """The file that is built: the assembly for this machine's architecture, or the C where there is none."""
        if self.source_override is not None:
            return self.source_override
        assembly = self.directory / ARCH / "kernel.s"
        return assembly if assembly.exists() else self.directory / "naive.c"


def read(directory: Path) -> Fused:
    """Read one kernel's spec and check its arguments are in a fused kernel's order.

    `_fused.c` calls every kernel one way: its input arrays first, then the
    output array unless it returns a number, then the length, then its
    numbers. All arguments share one element type, float64 or float32.

    Args:
        directory: The kernel's directory.

    Returns:
        The kernel.

    Raises:
        BadSpec: When the arguments are in another order or of another type.
    """
    spec = load_spec(directory)
    kinds = [type(arg) for arg in spec.args]
    vectors, scalars = kinds.count(In), kinds.count(Scalar)
    reduces = spec.returns == RETURNS_NUMBER
    expected = [In] * vectors + ([] if reduces else [Out]) + [Size] + [Scalar] * scalars
    non_size = [arg for arg in spec.args if not isinstance(arg, Size)]
    dtype = non_size[0].dtype if non_size else "f64"
    typed = dtype in ELEMENT_TYPES and all(arg.dtype == dtype for arg in non_size)
    if reduces and dtype != "f64":
        typed = False
    if kinds != expected or not typed or spec.returns not in (RETURNS_NUMBER, RETURNS_NOTHING) or vectors < 1:
        raise BadSpec(f"{spec.name}: a fused kernel takes float64 or float32 arrays, then its output, its length and its numbers")
    return Fused(spec.name, directory, spec, vectors, scalars, reduces, dtype)


def kernels() -> list[Fused]:
    """Return the fused kernels, in the order of their names: the order of the table."""
    return [read(spec.parent) for spec in sorted(KERNELS.glob("*/spec.py"))]


def target() -> Path:
    """Return where the built module goes: beside the source, with this Python's suffix for extensions."""
    return LAYER / f"{MODULE}{sysconfig.get_config_var('EXT_SUFFIX')}"


def _is_fresh(built: Path, sources: list[Path]) -> bool:
    """Say whether a built file is newer than everything it is built from.

    Args:
        built: The built file.
        sources: What it is built from.

    Returns:
        False when it does not exist or a source is newer.
    """
    return built.exists() and all(built.stat().st_mtime >= source.stat().st_mtime for source in sources)


@contextlib.contextmanager
def _build_lock() -> Iterator[None]:
    """Serialize builds across processes using an exclusive advisory file lock.

    Yields:
        Control to the caller while holding the lock on `BUILD / LOCK_FILE`.
    """
    BUILD.mkdir(exist_ok=True)
    with (BUILD / LOCK_FILE).open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# Path to `hotkernels/tools/generate.py`, the single source of truth for inexact math step lists.
GENERATE_SCRIPT = LAYER.parent.parent / "hotkernels" / "tools" / "generate.py"


def _load_generate_module():
    """Load `hotkernels/tools/generate.py` as a module without polluting `sys.path`."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_hk_tools_generate", GENERATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def math_sources() -> list[tuple[str, Path]]:
    """Return `(name, source_path)` pairs for clean-room math kernels linked into `_fused`."""
    gen = _load_generate_module()
    found: list[tuple[str, Path]] = []
    for name in gen.FUSED_INEXACT_MATH_KERNELS:
        kdir = MATH_KERNELS / name
        asm = kdir / ARCH / "kernel.s"
        found.append((name, asm if asm.exists() else kdir / "naive.c"))
    return found


def math_entries() -> list[Fused]:
    """Return `Fused` table descriptors for all inexact math step entries."""
    gen = _load_generate_module()
    entries: list[Fused] = []
    for name, vectors, scalars, dtype, _pattern, _vo, _so, _is_wrapper in gen.FUSED_INEXACT_MATH_ENTRIES:
        kdir = MATH_KERNELS / name
        entries.append(Fused(name, kdir, None, vectors, scalars, False, dtype, inexact=True))  # type: ignore[arg-type]
    return entries


def build(force: bool = False) -> Path:
    """Build the module if it is not built, or is older than a source.

    Args:
        force: Whether to build even when the module is newer than its sources.

    Returns:
        The path of the built module.

    Raises:
        NoCompiler: When clang is not on the path.
        BadSpec: For a kernel `_fused.c` could not call.
        subprocess.CalledProcessError: When the compiler refuses a source; its output is in the error.
    """
    gen = _load_generate_module()
    fused = kernels()
    m_sources = math_sources()
    m_entries = math_entries()
    all_entries = [*fused, *m_entries]
    extern_symbols = [k.name for k in fused] + [
        name for name, *_rest, is_wrapper in gen.FUSED_INEXACT_MATH_ENTRIES
        if not is_wrapper and name not in gen.FUSED_MATH_HEADER_SYMBOLS
    ]
    built = target()
    # The architecture's directory of each kernel as well: removing its `kernel.s` changes what is built from it
    # (the C reference then), and leaves no newer file behind, but the directory's own time.
    sources = [SOURCE, TEMPORAL_SOURCE, INTERNAL_HEADER, POOL_INCLUDE / "hk_pool.h", MATH_STEPS_HEADER,
               BITMASK_SOURCE, BITMASK_HEADER, SYMBOLIC_SOURCE, SYMBOLIC_HEADER,
               DICT_RLE_SOURCE, DICT_RLE_HEADER, BITPACKED_SOURCE, BITPACKED_HEADER,
               BP256_SOURCE, *BP256_HEADERS,
               DECIMAL_SOURCE, DECIMAL_HEADER,
               ALP_SOURCE, ALP_HEADER,
               Path(__file__), TEMPLATES / TABLE_TEMPLATE,
               *(kernel.source for kernel in fused),
               *(kernel.directory / "spec.py" for kernel in fused),
               *(kernel.directory / ARCH for kernel in fused if (kernel.directory / ARCH).is_dir()),
               *(path for _name, path in m_sources)]
    if not force and _is_fresh(built, sources):
        return built
    if shutil.which(CC) is None:
        raise NoCompiler(f"{CC} is not installed")
    with _build_lock():
        # Another process may have finished building while we waited for the lock.
        if not force and _is_fresh(built, sources):
            return built
        environment = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, trim_blocks=True,
                                  lstrip_blocks=True)
        (BUILD / TABLE).write_text(
            environment.get_template(TABLE_TEMPLATE).render(
                kernels=all_entries,
                extern_symbols=extern_symbols,
                has_math_steps=True,
            )
        )
        objects = []
        for kernel in fused:
            compiled = BUILD / f"{kernel.name}.o"
            flags = [] if kernel.source.suffix == ".s" else [*C_FLAGS, *(part for header in NAIVE_HEADERS for part in ("-include", header))]
            subprocess.run([CC, "-c", *flags, str(kernel.source), "-o", str(compiled)], check=True, capture_output=True, text=True)
            objects.append(str(compiled))
        for math_name, math_src in m_sources:
            compiled = BUILD / f"{math_name}.o"
            flags = [] if math_src.suffix == ".s" else [*C_FLAGS, *(part for header in NAIVE_HEADERS for part in ("-include", header))]
            subprocess.run([CC, "-c", *flags, str(math_src), "-o", str(compiled)], check=True, capture_output=True, text=True)
            objects.append(str(compiled))
        bitmask_obj = BUILD / "_bitmask.o"
        bm_flags = ["-O3", "-std=c11", "-Wall", "-fPIC"]
        subprocess.run([CC, "-c", *bm_flags, str(BITMASK_SOURCE), "-o", str(bitmask_obj)], check=True, capture_output=True, text=True)
        objects.append(str(bitmask_obj))
        symbolic_obj = BUILD / "_symbolic.o"
        sym_flags = ["-O3", "-std=c11", "-Wall", "-fPIC", "-ffp-contract=off"]
        subprocess.run([CC, "-c", *sym_flags, str(SYMBOLIC_SOURCE), "-o", str(symbolic_obj)], check=True, capture_output=True, text=True)
        objects.append(str(symbolic_obj))
        dict_rle_obj = BUILD / "_dict_rle.o"
        subprocess.run([CC, "-c", *bm_flags, str(DICT_RLE_SOURCE), "-o", str(dict_rle_obj)], check=True, capture_output=True, text=True)
        objects.append(str(dict_rle_obj))
        for bp_source in (BITPACKED_SOURCE, BP256_SOURCE):
            bp_obj = BUILD / f"{bp_source.stem}.o"
            subprocess.run([CC, "-c", *bm_flags, str(bp_source), "-o", str(bp_obj)], check=True, capture_output=True, text=True)
            objects.append(str(bp_obj))
        decimal_obj = BUILD / "_decimal.o"
        subprocess.run([CC, "-c", *sym_flags, str(DECIMAL_SOURCE), "-o", str(decimal_obj)], check=True, capture_output=True, text=True)
        objects.append(str(decimal_obj))
        alp_obj = BUILD / "_alp_spike.o"
        subprocess.run([CC, "-c", *sym_flags, str(ALP_SOURCE), "-o", str(alp_obj)], check=True, capture_output=True, text=True)
        objects.append(str(alp_obj))
        temporal_obj = BUILD / "_temporal.o"
        temporal_includes = [f"-I{sysconfig.get_paths()['include']}", f"-I{numpy.get_include()}",
                             f"-I{C_DIR}", f"-I{POOL_INCLUDE}"]
        subprocess.run([CC, "-c", *sym_flags, *temporal_includes, str(TEMPORAL_SOURCE), "-o", str(temporal_obj)],
                       check=True, capture_output=True, text=True)
        objects.append(str(temporal_obj))
        flags = [*FLAGS, *(POSIX_FLAGS if platform.system() != "Windows" else ()),
                 *(MACOS_FLAGS if platform.system() == "Darwin" else ())]
        includes = [f"-I{sysconfig.get_paths()['include']}", f"-I{numpy.get_include()}", f"-I{BUILD}",
                    f"-I{C_DIR}", f"-I{POOL_INCLUDE}"]
        # Link to a per-process path and rename atomically so parallel readers
        # cannot observe a half-written shared library.
        staged = built.with_name(f".{built.name}.{os.getpid()}.tmp")
        command = [CC, *flags, *includes, str(SOURCE), *objects, "-o", str(staged)]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            os.replace(staged, built)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    return built


@app.command()
def main(force: bool = typer.Option(False, help="Build even when the module is newer than its sources.")) -> None:
    """Build the fused kernels and the module that calls them, and say where it is.

    Args:
        force: Whether to build even when the module is newer than its sources.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        log.info("built %s", build(force))
    except subprocess.CalledProcessError as error:
        log.error("%s", error.stderr)
        raise typer.Exit(1) from error


if __name__ == "__main__":
    app()
