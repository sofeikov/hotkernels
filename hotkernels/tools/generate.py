"""Build-time generator: turns the kernels in `kernels/` into a kernel set.

A kernel set is everything `meson.build` needs to compile the extension, in
one directory:

- `kernels.h`: the C prototype of every kernel, from its spec.
- `kernels.json`: per kernel, whether it ships as assembly or C and whether it
  is bit-identical to NumPy. Installed with the package for `report()`.
- `sources/<name>.s` or `sources/<name>.c`: each kernel's shipped source, its
  assembly for the set's architecture where it has one and its naive C
  reference otherwise.
- `assembly-sources.txt`, `c-sources.txt`: the file names in `sources/`, one
  per line.
- `c-flags.txt`: the flags the judge compiles a naive reference with on that
  architecture, one per line, so a C kernel is built exactly as it was
  judged. `meson.build` swaps their `-mcpu=native` or `-march=native` for a
  named CPU or level when the `kernel_cpu` option asks.

A kernel set is for one architecture: `arm64` or `x86_64`, the names of the
directories under `kernels/<name>/`. Two commands write one:

- `write OUT_DIR ARCH`, run by `meson.build` when it builds from a checkout.
- `dist`, run by `meson dist` as a dist script when a source distribution is
  made. It writes one set per architecture into the distribution's
  `kernel-set/<arch>/`, so a build from the source distribution needs neither
  `kernels/` nor the judge, whichever of the two platforms it is built on.

The specs and the prototype code belong to the judge, so the repository root
is put on the import path. Both commands therefore run only in a checkout.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

# hotkernels/tools/generate.py -> the repository root, two levels up.
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hotkernels" / "src"))

from judge.build import ARM64, X86_64, c_flags, c_prototype  # noqa: E402
from judge.spec import EXACT, load_spec  # noqa: E402

KERNELS_DIR = ROOT / "kernels"
FUSED_KERNELS_DIR = ROOT / "prototypes" / "lazy" / "kernels"
TEMPLATES = Path(__file__).resolve().parent / "templates"

# The architectures a kernel set can be written for, and for each whether the
# package is built for it on macOS (True) or on Linux (False): meson.build
# builds the extension for ARM64 on macOS and for x86-64 on Linux, nowhere else.
# A set's C flags are that system's, whichever system writes the set: a source
# distribution is made on one and carries the sets of both.
ARCH_MACH_O = {ARM64: True, X86_64: False}

# Names used in kernels.json for how a kernel is implemented.
ASSEMBLY = "assembly"
C = "C"

# The files of a kernel set; meson.build uses the same names.
HEADER = "kernels.h"
TABLE = "kernels.json"
SOURCES_DIR = "sources"
LIST_FILES = {ASSEMBLY: "assembly-sources.txt", C: "c-sources.txt"}
FLAGS_FILE = "c-flags.txt"

# Where the kernel set goes inside a source distribution, relative to the
# package's directory in it. meson.build looks for it there.
DIST_KERNEL_SET = "kernel-set"
DIST_FUSED_KERNEL_SET = "fused-kernel-set"
# Files of a fused kernel set; meson.build uses the same names.
FUSED_HEADER = "_fused_kernels.h"
FUSED_TABLE = "fused_kernels.json"
# Standard headers prepended when copying a fused kernel's naive.c reference.
NAIVE_HEADERS = ("stddef.h", "stdint.h", "stdbool.h")
# Element types accepted by `_fused.c`.
FUSED_ELEMENT_TYPES = ("f64", "f32")
FUSED_RETURNS_NUMBER = "f64"
FUSED_RETURNS_NOTHING = "void"
# Set by `meson dist` for its dist scripts: the root of the unpacked
# distribution, which is the package's directory.
MESON_DIST_ROOT = "MESON_DIST_ROOT"

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, no_args_is_help=True)


def _kernel_dirs() -> list[Path]:
    """Return every kernel directory, sorted by name."""
    return sorted(p.parent for p in KERNELS_DIR.glob("*/spec.py"))


def _source(kernel_dir: Path, arch: str) -> tuple[str, Path]:
    """Return how a kernel is implemented on an architecture and its source file.

    Args:
        kernel_dir: `kernels/<name>`.
        arch: The architecture, a key of ARCH_MACH_O.

    Returns:
        (ASSEMBLY, its kernel.s for that architecture) when one exists,
        otherwise (C, its naive reference), which is then the shipped kernel.
    """
    asm = kernel_dir / arch / "kernel.s"
    if asm.exists():
        return ASSEMBLY, asm
    return C, kernel_dir / "naive.c"


def _c_flags(arch: str) -> list[str]:
    """Return the flags the judge compiles a naive reference with on an architecture.

    Args:
        arch: The architecture, a key of ARCH_MACH_O.

    Returns:
        The judge's flags on the system the package is built on for `arch`,
        tuning for the processor that compiles: what the judge uses when it
        runs there, not those of the machine that runs this script. Linux's
        include -fstack-clash-protection, which macOS's lack.
    """
    return c_flags(arch, ARCH_MACH_O[arch])


def _write_kernel_set(out_dir: Path, arch: str) -> None:
    """Write a complete kernel set into `out_dir`, replacing any that is there.

    Args:
        out_dir: The directory to write into. Created if missing.
        arch: The architecture the set is for, a key of ARCH_MACH_O.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    sources_dir = out_dir / SOURCES_DIR
    sources_dir.mkdir(parents=True)
    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    prototypes, table = [], {}
    names: dict[str, list[str]] = {ASSEMBLY: [], C: []}
    for kernel_dir in _kernel_dirs():
        kernel = load_spec(kernel_dir)
        kind, source = _source(kernel_dir, arch)
        # Named after the kernel: every source in the set is one flat directory.
        copied = f"{kernel.name}{source.suffix}"
        shutil.copyfile(source, sources_dir / copied)
        names[kind].append(copied)
        prototypes.append(c_prototype(kernel))
        table[kernel.name] = {"implementation": kind, "exact": kernel.mode == EXACT}
    (out_dir / HEADER).write_text(env.get_template("kernels.h.j2").render(prototypes=prototypes))
    (out_dir / TABLE).write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    lines = env.get_template("lines.txt.j2")
    for kind, list_file in LIST_FILES.items():
        (out_dir / list_file).write_text(lines.render(items=names[kind]))
    (out_dir / FLAGS_FILE).write_text(lines.render(items=_c_flags(arch)))
    log.info("kernel set for %s: %d assembly, %d C, in %s", arch, len(names[ASSEMBLY]), len(names[C]), out_dir)


def _checked_arch(arch: str) -> str:
    """Refuse an architecture no kernel set can be written for.

    Args:
        arch: The name given on the command line.

    Returns:
        The same name, when it is a key of ARCH_MACH_O.
    """
    if arch not in ARCH_MACH_O:
        log.error("unknown architecture %r: expected one of %s", arch, ", ".join(sorted(ARCH_MACH_O)))
        raise typer.Exit(code=1)
    return arch


def _write_fused_kernel_set(out_dir: Path, arch: str) -> None:
    """Write a complete fused kernel set into `out_dir`, replacing any that is there.

    Reads `prototypes/lazy/kernels/*/spec.py`, copies each kernel's assembly or
    C reference (with required standard headers prepended for C), emits
    `_fused_kernels.h`, and precomputes `fused_kernels.json` so the shipped
    package needs neither `judge` nor runtime oracle probing.

    Args:
        out_dir: The directory to write into. Created if missing.
        arch: The architecture the set is for, a key of ARCH_MACH_O.
    """
    from dataclasses import dataclass

    from judge.spec import In, Out, Scalar, Size
    from hotkernels.lazy import fuse as lazy_fuse

    @dataclass(frozen=True)
    class _FusedEntry:
        """One entry passed to `fused_kernels.h.j2`."""

        # Kernel function and directory name.
        name: str
        # Number of vector input arguments.
        vectors: int
        # Number of scalar input arguments.
        scalars: int
        # True when the kernel returns a scalar float64 reduction.
        reduces: bool
        # Element type tag: "f64" or "f32".
        dtype: str

    if out_dir.exists():
        shutil.rmtree(out_dir)
    sources_dir = out_dir / SOURCES_DIR
    sources_dir.mkdir(parents=True)
    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    preamble = "".join(f"#include <{header}>\n" for header in NAIVE_HEADERS)
    entries: list[_FusedEntry] = []
    metadata: list[dict] = []
    names: dict[str, list[str]] = {ASSEMBLY: [], C: []}
    for index, spec_path in enumerate(sorted(FUSED_KERNELS_DIR.glob("*/spec.py"))):
        kernel_dir = spec_path.parent
        spec = load_spec(kernel_dir)
        kinds = [type(arg) for arg in spec.args]
        vectors, scalars = kinds.count(In), kinds.count(Scalar)
        reduces = spec.returns == FUSED_RETURNS_NUMBER
        expected = [In] * vectors + ([] if reduces else [Out]) + [Size] + [Scalar] * scalars
        non_size = [arg for arg in spec.args if not isinstance(arg, Size)]
        dtype = non_size[0].dtype if non_size else "f64"
        typed = dtype in FUSED_ELEMENT_TYPES and all(arg.dtype == dtype for arg in non_size)
        if reduces and dtype != "f64":
            typed = False
        if kinds != expected or not typed or spec.returns not in (FUSED_RETURNS_NUMBER, FUSED_RETURNS_NOTHING) or vectors < 1:
            raise ValueError(f"{spec.name}: invalid fused kernel signature")
        kind, source = _source(kernel_dir, arch)
        copied = f"{spec.name}{source.suffix}"
        if kind == ASSEMBLY:
            source_text = source.read_text()
            non_temporal = "ldnp" in source_text
            shutil.copyfile(source, sources_dir / copied)
        else:
            non_temporal = False
            (sources_dir / copied).write_text(preamble + source.read_text())
        names[kind].append(copied)
        entries.append(_FusedEntry(spec.name, vectors, scalars, reduces, dtype))
        np_dtype = lazy_fuse.FLOAT32 if dtype == "f32" else lazy_fuse.FLOAT64
        pattern, vector_order, scalar_order = lazy_fuse.pattern_of(spec.oracle, vectors, scalars, dtype=np_dtype)
        metadata.append({
            "name": spec.name,
            "index": index,
            "vectors": vectors,
            "scalars": scalars,
            "reduces": reduces,
            "dtype": dtype,
            "non_temporal": non_temporal,
            "pattern": pattern,
            "vector_order": list(vector_order),
            "scalar_order": list(scalar_order),
        })
    (out_dir / FUSED_HEADER).write_text(env.get_template("fused_kernels.h.j2").render(kernels=entries))
    (out_dir / FUSED_TABLE).write_text(json.dumps(metadata, indent=2) + "\n")
    lines = env.get_template("lines.txt.j2")
    for kind, list_file in LIST_FILES.items():
        (out_dir / list_file).write_text(lines.render(items=names[kind]))
    (out_dir / FLAGS_FILE).write_text(lines.render(items=_c_flags(arch)))
    log.info("fused kernel set for %s: %d assembly, %d C, in %s", arch, len(names[ASSEMBLY]), len(names[C]), out_dir)


@app.command()
def write(out_dir: Path, arch: str) -> None:
    """Write the kernel set for ARCH into OUT_DIR, for a build from a checkout.

    Args:
        out_dir: The directory to write into. Created if missing.
        arch: The architecture the extension is built for: arm64 or x86_64.
    """
    _write_kernel_set(out_dir, _checked_arch(arch))


@app.command(name="write-fused")
def write_fused(out_dir: Path, arch: str) -> None:
    """Write the fused kernel set for ARCH into OUT_DIR, for a build from a checkout.

    Args:
        out_dir: The directory to write into. Created if missing.
        arch: The architecture the extension is built for: arm64 or x86_64.
    """
    _write_fused_kernel_set(out_dir, _checked_arch(arch))


@app.command()
def dist() -> None:
    """Write kernel sets and fused kernel sets per architecture into the source distribution `meson dist` is making."""
    root = os.environ.get(MESON_DIST_ROOT)
    if not root:
        log.error("%s is not set: run this as a meson dist script", MESON_DIST_ROOT)
        raise typer.Exit(code=1)
    for arch in sorted(ARCH_MACH_O):
        _write_kernel_set(Path(root) / DIST_KERNEL_SET / arch, arch)
        _write_fused_kernel_set(Path(root) / DIST_FUSED_KERNEL_SET / arch, arch)


if __name__ == "__main__":
    # Messages go to standard error: meson shows them, and nothing reads stdout.
    logging.basicConfig(level=logging.INFO, format="generate.py: %(message)s")
    app()
