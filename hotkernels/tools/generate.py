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
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

# hotkernels/tools/generate.py -> the repository root, two levels up.
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hotkernels" / "src"))

from judge.build import ARM64, X86_64, c_flags, c_prototype  # noqa: E402
from judge.spec import EXACT, RETURNS, load_spec  # noqa: E402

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

# Optional subdirectory under `kernels/<name>/` holding the x86-64-v4 variant.
X86_64_AVX512 = "x86_64_avx512"
# Suffix appended when packaging an AVX-512 variant beside its AVX2 counterpart.
AVX512_SUFFIX = "_avx512"
# Supported entries in a kernel spec's optional `avx512_requires` field.
AVX512_REQUIRES_CHECKS = {"avx512vbmi2": "has_vbmi2"}
# Backings of the scalar-broadcast wrappers emitted by `_fused/_math_steps.h`.
FUSED_WRAPPER_BACKINGS: dict[str, tuple[str, ...]] = {
    "fused_atan2_vs_inexact_f64": ("atan2_inexact_f64",),
    "fused_atan2_sv_inexact_f64": ("atan2_inexact_f64",),
    "fused_pow_vs_inexact_f64": ("pow_inexact_f64", "pow_int_inexact_f64"),
    "fused_pow_sv_inexact_f64": ("pow_inexact_f64",),
    "fused_hypot_vs_inexact_f64": ("hypot_inexact_f64",),
    "fused_hypot_sv_inexact_f64": ("hypot_inexact_f64",),
    "fused_arctan2_vs_inexact_f32": ("arctan2_inexact_f32",),
    "fused_arctan2_sv_inexact_f32": ("arctan2_inexact_f32",),
}
# Typed C prototypes for the backing math kernels that have AVX-512 wrapper paths.
FUSED_MATH_BACKING_DECLS: dict[str, str] = {
    "pow_int_inexact_f64": "extern void pow_int_inexact_f64_avx512(const double *x, double *out, size_t n, int64_t k)",
    "pow_inexact_f64": "extern void pow_inexact_f64_avx512(const double *x, const double *y, double *out, size_t n)",
    "atan2_inexact_f64": "extern void atan2_inexact_f64_avx512(const double *y, const double *x, double *out, size_t n)",
    "hypot_inexact_f64": "extern void hypot_inexact_f64_avx512(const double *x, const double *y, double *out, size_t n)",
    "arctan2_inexact_f32": "extern void arctan2_inexact_f32_avx512(const float *y, const float *x, float *out, size_t n)",
}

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
# Clean-room SIMD math kernel directories under `kernels/` assembled into `_fused`
# for L1-tiled inexact math steps (gated by `_fused.set_inexact(True)`).
FUSED_INEXACT_MATH_KERNELS = (
    "cos_inexact_f64",
    "sin_inexact_f64",
    "exp_inexact_f64",
    "log_inexact_f64",
    "tanh_inexact_f64",
    "cbrt_inexact_f64",
    "tan_inexact_f64",
    "log1p_inexact_f64",
    "atan2_inexact_f64",
    "pow_inexact_f64",
    "pow_int_inexact_f64",
    "hypot_inexact_f64",
    "cos_inexact_f32",
    "sin_inexact_f32",
    "exp_inexact_f32",
    "log_inexact_f32",
    "tanh_inexact_f32",
    "arctan2_inexact_f32",
)
# Symbols declared with typed C prototypes inside `_fused/_math_steps.h`.
FUSED_MATH_HEADER_SYMBOLS = frozenset({
    "pow_int_inexact_f64",
    "pow_inexact_f64",
    "atan2_inexact_f64",
    "hypot_inexact_f64",
    "arctan2_inexact_f32",
})
# `(name, vectors, scalars, dtype, pattern, vector_order, scalar_order, is_wrapper)`
# for every inexact math step entry appended to `KERNELS[]` after the 125 exact kernels.
FUSED_INEXACT_MATH_ENTRIES = (
    ("cos_inexact_f64", 1, 0, "f64", "cos(V0)", (0,), (), False),
    ("sin_inexact_f64", 1, 0, "f64", "sin(V0)", (0,), (), False),
    ("exp_inexact_f64", 1, 0, "f64", "exp(V0)", (0,), (), False),
    ("log_inexact_f64", 1, 0, "f64", "log(V0)", (0,), (), False),
    ("tanh_inexact_f64", 1, 0, "f64", "tanh(V0)", (0,), (), False),
    ("cbrt_inexact_f64", 1, 0, "f64", "cbrt(V0)", (0,), (), False),
    ("tan_inexact_f64", 1, 0, "f64", "tan(V0)", (0,), (), False),
    ("log1p_inexact_f64", 1, 0, "f64", "log1p(V0)", (0,), (), False),
    ("atan2_inexact_f64", 2, 0, "f64", "arctan2(V0,V1)", (0, 1), (), False),
    ("fused_atan2_vs_inexact_f64", 1, 1, "f64", "arctan2(V0,S0)", (0,), (0,), True),
    ("fused_atan2_sv_inexact_f64", 1, 1, "f64", "arctan2(S0,V0)", (0,), (0,), True),
    ("pow_inexact_f64", 2, 0, "f64", "pow(V0,V1)", (0, 1), (), False),
    ("fused_pow_vs_inexact_f64", 1, 1, "f64", "pow(V0,S0)", (0,), (0,), True),
    ("fused_pow_sv_inexact_f64", 1, 1, "f64", "pow(S0,V0)", (0,), (0,), True),
    ("hypot_inexact_f64", 2, 0, "f64", "hypot(V0,V1)", (0, 1), (), False),
    ("fused_hypot_vs_inexact_f64", 1, 1, "f64", "hypot(V0,S0)", (0,), (0,), True),
    ("fused_hypot_sv_inexact_f64", 1, 1, "f64", "hypot(S0,V0)", (0,), (0,), True),
    ("cos_inexact_f32", 1, 0, "f32", "cos(V0)", (0,), (), False),
    ("sin_inexact_f32", 1, 0, "f32", "sin(V0)", (0,), (), False),
    ("exp_inexact_f32", 1, 0, "f32", "exp(V0)", (0,), (), False),
    ("log_inexact_f32", 1, 0, "f32", "log(V0)", (0,), (), False),
    ("tanh_inexact_f32", 1, 0, "f32", "tanh(V0)", (0,), (), False),
    ("arctan2_inexact_f32", 2, 0, "f32", "arctan2(V0,V1)", (0, 1), (), False),
    ("fused_arctan2_vs_inexact_f32", 1, 1, "f32", "arctan2(V0,S0)", (0,), (0,), True),
    ("fused_arctan2_sv_inexact_f32", 1, 1, "f32", "arctan2(S0,V0)", (0,), (0,), True),
)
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


def _avx512_requires(kernel) -> tuple[str, ...]:
    """Return the validated optional `avx512_requires` tuple of a kernel spec.

    Args:
        kernel: A loaded `judge.spec.Kernel`.

    Returns:
        Tuple of extension names required by the AVX-512 variant.
    """
    raw = getattr(kernel, "avx512_requires", ()) or ()
    requires = tuple(str(item) for item in raw)
    for item in requires:
        if item not in AVX512_REQUIRES_CHECKS:
            raise ValueError(f"{kernel.name}: unsupported avx512_requires entry {item!r}")
    return requires


def _avx512_guard(requires: tuple[str, ...]) -> str:
    """Return the C boolean expression enabling a kernel's AVX-512 variant.

    Args:
        requires: Extension names from `_avx512_requires`.

    Returns:
        C condition referencing `has_v4` / `has_vbmi2` in the generated dispatcher.
    """
    if not requires:
        return "has_v4"
    checks = [AVX512_REQUIRES_CHECKS[item] for item in requires]
    return " && ".join(["has_v4", *checks])


def _strip_asm_comment(line: str) -> str:
    """Return an assembly line without a trailing `#` or `//` comment."""
    code = line.split("//", 1)[0]
    return code.split("#", 1)[0]


def rename_exported_symbol(source_text: str, name: str, new_name: str) -> str:
    """Rename a kernel's single exported symbol inside an ELF assembly source.

    Updates `.globl`/`.global`, `.hidden`/`.protected`/`.internal`, `.type`,
    `.size` (both target and `.-<name>`), and the single label definition
    `<name>:`. Raises `ValueError` if the source exports unexpected symbols or
    does not contain exactly one `.globl`/`.global` and one label definition
    for `name`.

    Args:
        source_text: Contents of `x86_64_avx512/kernel.s`.
        name: Original exported symbol name.
        new_name: Renamed symbol name (for example `<name>_avx512`).

    Returns:
        The rewritten assembly source text.
    """
    esc = re.escape(name)
    globl_any = re.compile(r"^(\s*\.(?:globl|global)\s+)([A-Za-z0-9_.$]+)(\b.*)$")
    vis_re = re.compile(rf"^(\s*\.(?:hidden|protected|internal)\s+){esc}(\b.*)$")
    type_re = re.compile(rf"^(\s*\.type\s+){esc}(\s*,.*)$")
    size_re = re.compile(rf"^(\s*\.size\s+){esc}(\s*,\s*)(.*)$")
    size_end_re = re.compile(rf"(\.\s*-\s*){esc}(\b)")
    label_re = re.compile(rf"^(\s*){esc}(\s*:.*)$")

    globl_count = 0
    label_count = 0
    type_count = 0
    size_count = 0
    out_lines: list[str] = []

    for line in source_text.splitlines(keepends=True):
        newline = ""
        body = line
        if body.endswith("\r\n"):
            body, newline = body[:-2], "\r\n"
        elif body.endswith("\n"):
            body, newline = body[:-1], "\n"

        code = _strip_asm_comment(body)
        comment = body[len(code):]

        m_globl = globl_any.match(code)
        if m_globl:
            sym = m_globl.group(2)
            if sym != name:
                raise ValueError(f"unexpected exported symbol {sym!r} (expected only {name!r})")
            globl_count += 1
            if globl_count > 1:
                raise ValueError(f"multiple .globl/.global declarations for {name!r}")
            out_lines.append(f"{m_globl.group(1)}{new_name}{m_globl.group(3)}{comment}{newline}")
            continue

        m_vis = vis_re.match(code)
        if m_vis:
            out_lines.append(f"{m_vis.group(1)}{new_name}{m_vis.group(2)}{comment}{newline}")
            continue

        m_type = type_re.match(code)
        if m_type:
            type_count += 1
            if type_count > 1:
                raise ValueError(f"multiple .type declarations for {name!r}")
            out_lines.append(f"{m_type.group(1)}{new_name}{m_type.group(2)}{comment}{newline}")
            continue

        m_size = size_re.match(code)
        if m_size:
            size_count += 1
            if size_count > 1:
                raise ValueError(f"multiple .size declarations for {name!r}")
            rhs = size_end_re.sub(rf"\g<1>{new_name}\g<2>", m_size.group(3))
            out_lines.append(f"{m_size.group(1)}{new_name}{m_size.group(2)}{rhs}{comment}{newline}")
            continue

        m_label = label_re.match(code)
        if m_label:
            label_count += 1
            if label_count > 1:
                raise ValueError(f"multiple label definitions for {name!r}")
            out_lines.append(f"{m_label.group(1)}{new_name}{m_label.group(2)}{comment}{newline}")
            continue

        out_lines.append(line)

    if globl_count != 1:
        raise ValueError(f"expected exactly one .globl/.global for {name!r}, found {globl_count}")
    if label_count != 1:
        raise ValueError(f"expected exactly one label definition for {name!r}, found {label_count}")
    return "".join(out_lines)


def _avx512_source(kernel_dir: Path, arch: str) -> Path | None:
    """Return `x86_64_avx512/kernel.s` for `kernel_dir` when building `x86_64`."""
    if arch != X86_64:
        return None
    candidate = kernel_dir / X86_64_AVX512 / "kernel.s"
    return candidate if candidate.exists() else None


def _write_kernel_set(out_dir: Path, arch: str) -> None:
    """Write a complete kernel set into `out_dir`, replacing any that is there.

    Args:
        out_dir: The directory to write into. Created if missing.
        arch: The architecture the set is for, a key of ARCH_MACH_O.
    """
    @dataclass(frozen=True)
    class _HeaderEntry:
        """One kernel entry passed to `kernels.h.j2`."""

        # Kernel function name.
        name: str
        # Base C prototype without trailing semicolon.
        prototype: str
        # True when an `x86_64_avx512/kernel.s` variant is packaged beside the base.
        has_avx512: bool
        # Renamed `<name>_avx512` C prototype without trailing semicolon.
        avx512_prototype: str
        # Typedef body for `hk_fn_type_<name>`.
        fn_ptr_typedef: str
        # C boolean expression enabling the AVX-512 pointer.
        guard: str

    if out_dir.exists():
        shutil.rmtree(out_dir)
    sources_dir = out_dir / SOURCES_DIR
    sources_dir.mkdir(parents=True)
    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    entries: list[_HeaderEntry] = []
    avx512_entries: list[_HeaderEntry] = []
    table = {}
    names: dict[str, list[str]] = {ASSEMBLY: [], C: []}
    for kernel_dir in _kernel_dirs():
        kernel = load_spec(kernel_dir)
        kind, source = _source(kernel_dir, arch)
        # Named after the kernel: every source in the set is one flat directory.
        copied = f"{kernel.name}{source.suffix}"
        shutil.copyfile(source, sources_dir / copied)
        names[kind].append(copied)

        proto = c_prototype(kernel)
        avx512_src = _avx512_source(kernel_dir, arch)
        meta: dict = {"implementation": kind, "exact": kernel.mode == EXACT}
        if avx512_src is not None:
            requires = _avx512_requires(kernel)
            avx512_name = f"{kernel.name}{AVX512_SUFFIX}"
            avx512_copied = f"{avx512_name}.s"
            renamed = rename_exported_symbol(avx512_src.read_text(), kernel.name, avx512_name)
            (sources_dir / avx512_copied).write_text(renamed)
            names[ASSEMBLY].append(avx512_copied)
            meta["avx512"] = True
            if requires:
                meta["avx512_requires"] = list(requires)
            params = proto.split("(", 1)[1][:-1]
            ret = RETURNS[kernel.returns]
            entry = _HeaderEntry(
                name=kernel.name,
                prototype=proto,
                has_avx512=True,
                avx512_prototype=f"{ret} {avx512_name}({params})",
                fn_ptr_typedef=f"{ret} (*hk_fn_type_{kernel.name})({params})",
                guard=_avx512_guard(requires),
            )
            avx512_entries.append(entry)
        else:
            entry = _HeaderEntry(
                name=kernel.name,
                prototype=proto,
                has_avx512=False,
                avx512_prototype="",
                fn_ptr_typedef="",
                guard="",
            )
        entries.append(entry)
        table[kernel.name] = meta
    (out_dir / HEADER).write_text(
        env.get_template("kernels.h.j2").render(entries=entries, avx512_entries=avx512_entries)
    )
    (out_dir / TABLE).write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    lines = env.get_template("lines.txt.j2")
    for kind, list_file in LIST_FILES.items():
        (out_dir / list_file).write_text(lines.render(items=names[kind]))
    (out_dir / FLAGS_FILE).write_text(lines.render(items=_c_flags(arch)))
    log.info("kernel set for %s: %d assembly (%d avx512), %d C, in %s",
             arch, len(names[ASSEMBLY]), len(avx512_entries), len(names[C]), out_dir)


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
        # True when the kernel is an inexact clean-room math step.
        inexact: bool = False

    if out_dir.exists():
        shutil.rmtree(out_dir)
    sources_dir = out_dir / SOURCES_DIR
    sources_dir.mkdir(parents=True)
    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    preamble = "".join(f"#include <{header}>\n" for header in NAIVE_HEADERS)
    entries: list[_FusedEntry] = []
    extern_symbols: list[str] = []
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
        entries.append(_FusedEntry(spec.name, vectors, scalars, reduces, dtype, inexact=False))
        extern_symbols.append(spec.name)
        np_dtype = lazy_fuse.FLOAT32 if dtype == "f32" else lazy_fuse.FLOAT64
        pattern, vector_order, scalar_order = lazy_fuse.pattern_of(spec.oracle, vectors, scalars, dtype=np_dtype)
        metadata.append({
            "name": spec.name,
            "index": index,
            "vectors": vectors,
            "scalars": scalars,
            "reduces": reduces,
            "dtype": dtype,
            "inexact": False,
            "non_temporal": non_temporal,
            "pattern": pattern,
            "vector_order": list(vector_order),
            "scalar_order": list(scalar_order),
        })
    @dataclass(frozen=True)
    class _FusedWrapper:
        """Generated AVX-512 scalar-broadcast wrapper for a binary fused math step."""

        # Base wrapper name (emitted with `_avx512` suffix).
        name: str
        # C parameter list.
        params: str
        # C function body.
        body: str

    @dataclass(frozen=True)
    class _FusedDispatchUpdate:
        """One `KERNELS[index].function` override applied in `hk_fused_init_dispatch`."""

        # Index into `KERNELS[]`.
        index: int
        # Renamed AVX-512 symbol name.
        symbol: str
        # C boolean expression enabling the AVX-512 variant.
        guard: str

    avx512_math_map: dict[str, tuple[str, ...]] = {}
    for math_name in FUSED_INEXACT_MATH_KERNELS:
        math_dir = KERNELS_DIR / math_name
        kind, source = _source(math_dir, arch)
        copied = f"{math_name}{source.suffix}"
        if kind == ASSEMBLY:
            shutil.copyfile(source, sources_dir / copied)
        else:
            (sources_dir / copied).write_text(preamble + source.read_text())
        names[kind].append(copied)
        avx512_src = _avx512_source(math_dir, arch)
        if avx512_src is not None:
            math_spec = load_spec(math_dir)
            requires = _avx512_requires(math_spec)
            avx512_name = f"{math_name}{AVX512_SUFFIX}"
            avx512_copied = f"{avx512_name}.s"
            renamed = rename_exported_symbol(avx512_src.read_text(), math_name, avx512_name)
            (sources_dir / avx512_copied).write_text(renamed)
            names[ASSEMBLY].append(avx512_copied)
            avx512_math_map[math_name] = requires

    avx512_direct_symbols: list[str] = []
    avx512_wrapper_decls: list[str] = []
    avx512_wrappers: list[_FusedWrapper] = []
    avx512_updates: list[_FusedDispatchUpdate] = []
    emitted_backing_decls: set[str] = set()

    def _wrapper_def(wrapper_name: str, avx_map: dict[str, tuple[str, ...]]) -> tuple[_FusedWrapper, str] | None:
        """Build an AVX-512 wrapper definition when its backing kernel has one."""
        backings = FUSED_WRAPPER_BACKINGS.get(wrapper_name, ())
        if not backings or not any(b in avx_map for b in backings):
            return None
        for b in backings:
            if b in avx_map and b not in emitted_backing_decls:
                avx512_wrapper_decls.append(FUSED_MATH_BACKING_DECLS[b])
                emitted_backing_decls.add(b)
        reqs: tuple[str, ...] = tuple(dict.fromkeys(r for b in backings if b in avx_map for r in avx_map[b]))
        guard = _avx512_guard(reqs)
        if wrapper_name == "fused_pow_vs_inexact_f64":
            int_fn = "pow_int_inexact_f64_avx512" if "pow_int_inexact_f64" in avx_map else "pow_int_inexact_f64"
            pow_fn = "pow_inexact_f64_avx512" if "pow_inexact_f64" in avx_map else "pow_inexact_f64"
            body = (
                "uint64_t y_bits; memcpy(&y_bits, &y_val, sizeof(y_bits));\n"
                "    int y_finite = (y_bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);\n"
                "    if (y_finite && y_val >= -(double)HK_FUSED_POW_INT_MAX_ABS_K && y_val <= (double)HK_FUSED_POW_INT_MAX_ABS_K && trunc(y_val) == y_val) {\n"
                "        int64_t k = (int64_t)y_val;\n"
                f"        if (k >= 2 || k <= -2) {{ {int_fn}(x, out, n, k); return; }}\n"
                "    }\n"
                "    double y_buf[HK_FUSED_MATH_SCALAR_BLOCK];\n"
                "    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;\n"
                "    for (size_t i = 0; i < fill; i++) y_buf[i] = y_val;\n"
                "    for (size_t done = 0; done < n;) {\n"
                "        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;\n"
                f"        {pow_fn}(x + done, y_buf, out + done, m); done += m;\n"
                "    }"
            )
            return _FusedWrapper(wrapper_name, "const double *x, double *out, size_t n, double y_val", body), guard
        specs = {
            "fused_pow_sv_inexact_f64": ("double", "const double *y, double *out, size_t n, double x_val", "pow_inexact_f64_avx512", "buf, y + done, out + done, m", "x_val"),
            "fused_atan2_vs_inexact_f64": ("double", "const double *y, double *out, size_t n, double x_val", "atan2_inexact_f64_avx512", "y + done, buf, out + done, m", "x_val"),
            "fused_atan2_sv_inexact_f64": ("double", "const double *x, double *out, size_t n, double y_val", "atan2_inexact_f64_avx512", "buf, x + done, out + done, m", "y_val"),
            "fused_hypot_vs_inexact_f64": ("double", "const double *x, double *out, size_t n, double y_val", "hypot_inexact_f64_avx512", "x + done, buf, out + done, m", "y_val"),
            "fused_hypot_sv_inexact_f64": ("double", "const double *y, double *out, size_t n, double x_val", "hypot_inexact_f64_avx512", "buf, y + done, out + done, m", "x_val"),
            "fused_arctan2_vs_inexact_f32": ("float", "const float *y, float *out, size_t n, float x_val", "arctan2_inexact_f32_avx512", "y + done, buf, out + done, m", "x_val"),
            "fused_arctan2_sv_inexact_f32": ("float", "const float *x, float *out, size_t n, float y_val", "arctan2_inexact_f32_avx512", "buf, x + done, out + done, m", "y_val"),
        }
        ctype, params, fn_name, call_args, scalar_arg = specs[wrapper_name]
        body = (
            f"{ctype} buf[HK_FUSED_MATH_SCALAR_BLOCK];\n"
            "    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;\n"
            f"    for (size_t i = 0; i < fill; i++) buf[i] = {scalar_arg};\n"
            "    for (size_t done = 0; done < n;) {\n"
            "        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;\n"
            f"        {fn_name}({call_args}); done += m;\n"
            "    }"
        )
        return _FusedWrapper(wrapper_name, params, body), guard

    for name, vectors, scalars, dtype, pattern, vector_order, scalar_order, is_wrapper in FUSED_INEXACT_MATH_ENTRIES:
        index = len(entries)
        entries.append(_FusedEntry(name, vectors, scalars, False, dtype, inexact=True))
        if not is_wrapper and name not in FUSED_MATH_HEADER_SYMBOLS:
            extern_symbols.append(name)
        if not is_wrapper and name in avx512_math_map:
            avx512_direct_symbols.append(name)
            avx512_updates.append(_FusedDispatchUpdate(index, f"{name}{AVX512_SUFFIX}", _avx512_guard(avx512_math_map[name])))
        elif is_wrapper:
            built = _wrapper_def(name, avx512_math_map)
            if built is not None:
                wrapper, guard = built
                avx512_wrappers.append(wrapper)
                avx512_updates.append(_FusedDispatchUpdate(index, f"{name}{AVX512_SUFFIX}", guard))
        metadata.append({
            "name": name,
            "index": index,
            "vectors": vectors,
            "scalars": scalars,
            "reduces": False,
            "dtype": dtype,
            "inexact": True,
            "non_temporal": False,
            "pattern": pattern,
            "vector_order": list(vector_order),
            "scalar_order": list(scalar_order),
        })
    # Skip untyped `(void)` prototypes for symbols that already receive a typed
    # backing declaration for scalar-broadcast wrappers (e.g. `atan2_inexact_f64`).
    avx512_direct_symbols = [s for s in avx512_direct_symbols if s not in emitted_backing_decls]
    (out_dir / FUSED_HEADER).write_text(
        env.get_template("fused_kernels.h.j2").render(
            kernels=entries,
            extern_symbols=extern_symbols,
            has_math_steps=True,
            avx512_direct_symbols=avx512_direct_symbols,
            avx512_wrapper_decls=avx512_wrapper_decls,
            avx512_wrappers=avx512_wrappers,
            avx512_updates=avx512_updates,
        )
    )
    (out_dir / FUSED_TABLE).write_text(json.dumps(metadata, indent=2) + "\n")
    lines = env.get_template("lines.txt.j2")
    for kind, list_file in LIST_FILES.items():
        (out_dir / list_file).write_text(lines.render(items=names[kind]))
    (out_dir / FLAGS_FILE).write_text(lines.render(items=_c_flags(arch)))
    log.info("fused kernel set for %s: %d assembly (%d avx512), %d C, in %s",
             arch, len(names[ASSEMBLY]), len(avx512_math_map), len(names[C]), out_dir)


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
