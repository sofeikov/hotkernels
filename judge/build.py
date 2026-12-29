"""Compiles kernels, naive references and the timing harness.

The judge owns every compiler flag. A kernel directory cannot change how its
naive reference is built, so the baseline cannot be weakened.

Two platforms are supported: ARM64 on macOS and x86-64 on Linux. What differs
between them is collected in the constants below: the object format, how a
kernel is assembled, and how an object file is inspected.
"""
from __future__ import annotations

import platform
import re
import subprocess
from pathlib import Path

from .render import render
from .spec import (ARM64, AVX512_VBMI2, DECLINE_C_EXPR, DTYPES, RETURNS, SCALARS, X86_64, X86_64_AVX512,
                   In, InOut, Kernel, Out, Scalar, Scratch, Size, base_arch)
from .stack import parse_disassembly, parse_listing, stack_issues

ROOT = Path(__file__).resolve().parent.parent
C_DIR = Path(__file__).resolve().parent / "c"
# Compiled libraries and generated sources. Not committed.
BUILD = ROOT / ".judge" / "build"

# Normalise the names different systems use for the same architecture.
_ARCH_ALIASES = {"arm64": ARM64, "aarch64": ARM64, "x86_64": X86_64, "AMD64": X86_64}
ARCH = _ARCH_ALIASES.get(platform.machine(), platform.machine())

# The C compiler, on every platform. It also links, and it assembles everything
# except x86-64 kernels (see _X86_64_ASSEMBLER).
CC = "clang"

# macOS writes Mach-O objects and Linux writes ELF. The two name symbols and
# shared libraries differently and are inspected with different tools.
_MACH_O = platform.system() == "Darwin"
# Suffix of a shared library.
SHARED_SUFFIX = ".dylib" if _MACH_O else ".so"
# What the object format puts in front of a C function's name.
SYMBOL_PREFIX = "_" if _MACH_O else ""

# The flag that tunes C for the processor the judge is running on, by
# architecture; any other architecture gets the x86-64 spelling.
NATIVE_FLAGS = {ARM64: "-mcpu=native", X86_64: "-march=native"}
_OTHER_NATIVE_FLAG = "-march=native"
# What C needs on each object format besides. ELF code that goes into a shared
# library has to be position-independent; Mach-O code always is. A frame larger
# than a page must be lowered a page at a time, touching each page, so that it
# cannot step over the guard page at the end of a thread's stack (the stack
# rule, docs/stack-probe-design.md). Clang for Linux lowers a large frame in
# one step unless given -fstack-clash-protection. Apple's clang probes such a
# frame by default, by calling ___chkstk_darwin, and ignores that flag.
_MACH_O_C_FLAGS: list[str] = []
_STACK_CLASH_PROTECTION = "-fstack-clash-protection"
_ELF_C_FLAGS = ["-fPIC", _STACK_CLASH_PROTECTION]
# What turns the probe off, for the selftest's C kernel that must break the
# stack rule without it: Apple's clang stops calling ___chkstk_darwin.
_MACH_O_NO_PROBE = "-fno-stack-check"


def c_flags(arch: str, mach_o: bool) -> list[str]:
    """Return the flags the judge compiles C with on a system.

    The package compiles its C kernels with the same flags (see
    hotkernels/tools/generate.py), so this also answers for a system other
    than the one running.

    Args:
        arch: The processor's architecture, as the judge names it ("arm64",
            "x86_64").
        mach_o: True for macOS, which writes Mach-O objects; False for Linux,
            which writes ELF.

    Returns:
        The flags, tuning for the processor of the machine that compiles.
    """
    native = NATIVE_FLAGS.get(arch, _OTHER_NATIVE_FLAG)
    system = _MACH_O_C_FLAGS if mach_o else _ELF_C_FLAGS
    return ["-O3", native, "-std=c11", "-Wall", *system]


# The naive reference is always built with exactly these flags.
C_FLAGS = c_flags(ARCH, _MACH_O)
# The same flags without a stack probe, on this machine: a frame larger than
# a page is lowered in one step. Only the selftest compiles with them.
UNPROBED_C_FLAGS = ([*C_FLAGS, _MACH_O_NO_PROBE] if _MACH_O
                    else [f for f in C_FLAGS if f != _STACK_CLASH_PROTECTION])
# How the stack rule has the compiler print a kernel that ships as C: its
# assembly listing, on x86-64 in Intel syntax as objdump prints the kernels
# there. -masm changes how the listing is printed, not the code.
_LISTING_FLAGS = ["-S", *(["-masm=intel"] if ARCH == X86_64 else [])]
# An ELF library is marked as needing an executable stack unless every object
# in it says otherwise, and current Linux refuses to load one that is. Kernels
# must say so themselves (checked in _elf_issues); this covers the harness.
_LINK_FLAGS = [] if _MACH_O else ["-Wl,-z,noexecstack"]

# x86-64 kernels are assembled by GNU as, not by the C compiler, because it is
# the assembler that can be told which instructions exist and refuse the rest.
_X86_64_ASSEMBLER = ["as", "--64"]
# The instruction-set level an x86-64 kernel may use, by its usual name.
X86_64_LEVEL = "x86-64-v3"
X86_64_AVX512_LEVEL = "x86-64-v4"
# The same level as GNU as spells it: the 64-bit baseline (which includes SSE2
# and CMOV) plus each extension x86-64-v2 and x86-64-v3 add. MMX and the x87
# stack are switched off: neither is of use to a kernel, and both leave state
# behind that the caller would have to clean up.
_X86_64_DISABLED_EXTS = "+nommx+no87"
_X86_64_LEVEL_FLAG = ("-march=generic64+sse3+ssse3+sse4.1+sse4.2+popcnt+cx16+lahf_sahf"
                      "+avx+avx2+bmi+bmi2+f16c+fma+lzcnt+movbe" + _X86_64_DISABLED_EXTS)
# x86-64-v4 adds the five baseline AVX-512 extensions. Optional extensions from
# `Kernel.avx512_requires` are mapped through `_GAS_AVX512_EXT_FLAGS` (GNU `as`
# spells `avx512vbmi2` with an underscore: `avx512_vbmi2`) and appended before
# `_X86_64_DISABLED_EXTS`.
_X86_64_AVX512_BASE_FLAG = ("-march=generic64+sse3+ssse3+sse4.1+sse4.2+popcnt+cx16+lahf_sahf"
                            "+avx+avx2+bmi+bmi2+f16c+fma+lzcnt+movbe"
                            "+avx512f+avx512cd+avx512bw+avx512dq+avx512vl")
_X86_64_AVX512_LEVEL_FLAG = _X86_64_AVX512_BASE_FLAG + _X86_64_DISABLED_EXTS
_GAS_AVX512_EXT_FLAGS: dict[str, str] = {
    AVX512_VBMI2: "avx512_vbmi2",
}


def x86_64_level_flag(arch: str, requires: tuple[str, ...] = ()) -> tuple[str, str]:
    """Return the `(level_name, gas_march_flag)` for an x86-64 kernel variant.

    Args:
        arch: Kernel variant (`X86_64` or `X86_64_AVX512`).
        requires: Optional AVX-512 extensions from `Kernel.avx512_requires`.

    Returns:
        `(level_name, march_flag)` where `march_flag` is passed to GNU `as`.
    """
    if arch == X86_64_AVX512:
        gas_extra = "".join(f"+{_GAS_AVX512_EXT_FLAGS[ext]}" for ext in requires)
        label_extra = "".join(f"+{ext}" for ext in requires)
        level = f"{X86_64_AVX512_LEVEL}{label_extra}" if label_extra else X86_64_AVX512_LEVEL
        return level, _X86_64_AVX512_BASE_FLAG + gas_extra + _X86_64_DISABLED_EXTS
    return X86_64_LEVEL, _X86_64_LEVEL_FLAG
# How GNU as reports an instruction the stated level does not have:
# "<file>:<line>: Error: `<mnemonic>' is not supported on `<level>'".
_OUTSIDE_LEVEL = re.compile(r":(\d+): Error: `([^']+)' is not supported on")
# Any other error line from GNU as: "<file>:<line>: Error: <message>".
_ASSEMBLER_ERROR = re.compile(r":(\d+): Error: (.+)$")

# `nm -g` prints "U name" for a symbol the object needs from elsewhere, and
# "<address> <type> name" for one it defines.
_NM_UNDEFINED_FIELDS = 2
_NM_DEFINED_FIELDS = 3
# In `otool -l` output, a section that lives in the writable data segment.
_WRITABLE_SEGMENT_MARKER = "segname __DATA"
# One section in `readelf -S -W` output:
# "[Nr] Name Type Address Off Size ES Flg Lk Inf Al". The flags may be empty.
_ELF_SECTION = re.compile(
    r"^\s*\[\s*\d+\]\s+(?P<name>\S+)\s+\S+\s+[0-9a-f]+\s+[0-9a-f]+\s+(?P<size>[0-9a-f]+)"
    r"\s+[0-9a-f]+\s+(?P<flags>[A-Za-z]*)\s+\d+\s+\d+\s+\d+\s*$")
# The flag letter readelf prints for a writable section.
_ELF_WRITABLE = "W"
# readelf prints section sizes in this base.
_HEXADECIMAL = 16
# The empty section by which an ELF object says it does not need an executable stack.
_ELF_STACK_NOTE = ".note.GNU-stack"
# How the stack rule disassembles a kernel: every instruction without its bytes.
# llvm-objdump on macOS prints ARM64 in the syntax the kernels are written in;
# GNU objdump on Linux is told to print x86-64 in Intel syntax, as they are.
_DISASSEMBLE = ["objdump", "-d", "--no-show-raw-insn", *([] if _MACH_O else ["-M", "intel"])]


class BuildError(Exception):
    """A compiler, assembler or linker step failed. The message is the tool's output."""


def _try(cmd: list) -> subprocess.CompletedProcess:
    """Run a build tool and return the completed process, whether or not it succeeded.

    Args:
        cmd: The program and its arguments; paths are converted to strings.

    Returns:
        The completed process, with its output captured as text.
    """
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True)


def _run(cmd: list) -> str:
    """Run a build tool and return its standard output, raising BuildError on failure.

    Args:
        cmd: The program and its arguments; paths are converted to strings.

    Returns:
        What the tool printed on standard output.
    """
    proc = _try(cmd)
    if proc.returncode != 0:
        raise BuildError((proc.stderr or proc.stdout).strip())
    return proc.stdout


def _c_type(arg: In | Out | InOut | Scratch | Size | Scalar) -> str:
    """Return the C type of one kernel argument."""
    if isinstance(arg, In):
        return f"const {DTYPES[arg.dtype][1]} *"
    if isinstance(arg, (Out, InOut, Scratch)):
        return f"{DTYPES[arg.dtype][1]} *"
    if isinstance(arg, Scalar):
        return SCALARS[arg.dtype]
    return "size_t"


def _call_arg(arg: In | Out | InOut | Scratch | Size | Scalar) -> str:
    """Return the C expression the timing loop passes for one kernel argument.

    A buffer is taken from the pool of inputs. A scalar is a parameter of the
    timing loop itself, named `s_<argument>`, so one compiled loop can time
    the kernel with any scalar values.
    """
    if isinstance(arg, Size):
        return "(size_t)n"
    if isinstance(arg, Scalar):
        return f"s_{arg.name}"
    return f"({_c_type(arg)})p_{arg.name}[p]"


def c_prototype(k: Kernel) -> str:
    """Return the C prototype the spec implies, without a trailing semicolon."""
    params = [f"{_c_type(a)}{'' if _c_type(a).endswith('*') else ' '}{a.name}" for a in k.args]
    return f"{RETURNS[k.returns]} {k.name}({', '.join(params)})"


def _build_dir(k: Kernel) -> Path:
    """Return the kernel's build directory, creating it if needed."""
    d = BUILD / k.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _symbol_issues(k: Kernel, obj: Path) -> list[str]:
    """Check which symbols an assembled kernel exports and needs.

    Args:
        k: The kernel's spec.
        obj: The assembled object file.

    Returns:
        One sentence per broken rule: a kernel must export exactly one symbol,
        itself, and need nothing from outside.
    """
    issues: list[str] = []
    wanted = f"{SYMBOL_PREFIX}{k.name}"
    defined: set[str] = set()
    for line in _run(["nm", "-g", obj]).splitlines():
        fields = line.split()
        if len(fields) == _NM_UNDEFINED_FIELDS and fields[0] == "U":
            issues.append(f"references external symbol {fields[1]}")
        elif len(fields) == _NM_DEFINED_FIELDS:
            defined.add(fields[2])
    if wanted not in defined:
        issues.append(f"does not export {wanted}")
    for extra in sorted(defined - {wanted}):
        issues.append(f"exports extra symbol {extra}")
    return issues


def _elf_issues(obj: Path) -> list[str]:
    """Check the sections of an ELF object against the rules a kernel must obey.

    Args:
        obj: The assembled object file.

    Returns:
        One sentence per broken rule: no writable data, and a declaration that
        the object does not need an executable stack.
    """
    issues: list[str] = []
    names: set[str] = set()
    for line in _run(["readelf", "-S", "-W", obj]).splitlines():
        section = _ELF_SECTION.match(line)
        if not section:
            continue
        names.add(section["name"])
        # The assembler always emits empty .data and .bss sections; only one
        # with something in it is writable data.
        if _ELF_WRITABLE in section["flags"] and int(section["size"], _HEXADECIMAL):
            issues.append(f"declares writable data (section {section['name']})")
    if _ELF_STACK_NOTE not in names:
        issues.append(f'does not end with `.section {_ELF_STACK_NOTE},"",@progbits`; '
                      "without it the library would need an executable stack")
    return issues


def _stack_issues(k: Kernel, obj: Path, arch: str = ARCH) -> list[str]:
    """Check that a kernel lowers its stack pointer a page at a time, touching each page.

    Args:
        k: The kernel's spec.
        obj: The assembled object file.
        arch: Kernel variant being checked.

    Returns:
        One sentence per instruction that breaks the stack rule (see stack.py).
    """
    target = base_arch(arch)
    return stack_issues(parse_disassembly(_run([*_DISASSEMBLE, obj]), f"{SYMBOL_PREFIX}{k.name}", target), target)


def _object_issues(k: Kernel, obj: Path, arch: str = ARCH) -> list[str]:
    """Check an assembled object file against the rules a kernel must obey.

    A kernel must export exactly one symbol (itself), need nothing from outside,
    contain no writable data, and keep to the stack rule.

    Args:
        k: The kernel's spec.
        obj: The assembled object file.
        arch: Kernel variant being checked.

    Returns:
        One sentence per broken rule; empty when the object is acceptable.
    """
    issues = _symbol_issues(k, obj)
    if not _MACH_O:
        issues += _elf_issues(obj)
    elif _WRITABLE_SEGMENT_MARKER in _run(["otool", "-l", obj]):
        issues.append("declares writable data")
    return issues + _stack_issues(k, obj, arch)


def _level_issues(src: Path, arch: str = ARCH, requires: tuple[str, ...] = ()) -> list[str]:
    """Check that an x86-64 kernel uses no instruction outside its level.

    The processor the judge runs on may have newer instructions than the level
    allows, so a kernel that used one would pass every test here and crash on
    an older machine. Assembling it again with the level stated makes the
    assembler refuse them.

    Args:
        src: The kernel's assembly source, which is known to assemble without
            a stated level.
        arch: Kernel variant (`X86_64` or `X86_64_AVX512`).
        requires: Optional AVX-512 extensions declared by the kernel's spec.

    Returns:
        One sentence per instruction the level does not have; empty when the
        kernel stays inside it.
    """
    level, flag = x86_64_level_flag(arch, requires)
    proc = _try([*_X86_64_ASSEMBLER, flag, src, "-o", "/dev/null"])
    if proc.returncode == 0:
        return []
    issues = []
    for line in proc.stderr.splitlines():
        outside, other = _OUTSIDE_LEVEL.search(line), _ASSEMBLER_ERROR.search(line)
        if outside:
            issues.append(f"line {outside[1]}: {outside[2]} is not in {level}")
        elif other:
            issues.append(f"line {other[1]}: not accepted at {level}: {other[2]}")
    return issues or [f"not accepted at {level}: {proc.stderr.strip()}"]


def _assemble(src: Path, obj: Path, arch: str = ARCH, requires: tuple[str, ...] = ()) -> list[str]:
    """Assemble a kernel into an object file.

    Args:
        src: The kernel's assembly source.
        obj: Where to write the object file.
        arch: Kernel variant being assembled.
        requires: Optional AVX-512 extensions declared by the kernel's spec.

    Returns:
        Rule violations the assembler can see; empty when there are none. Only
        x86-64 has any: instructions outside the level.

    Raises:
        BuildError: The source does not assemble at all.
    """
    if base_arch(arch) != X86_64:
        _run([CC, "-c", src, "-o", obj])
        return []
    _run([*_X86_64_ASSEMBLER, src, "-o", obj])
    return _level_issues(src, arch, requires)


def build_asm(k: Kernel, src: Path, tag: str = "kernel",
              enforce: bool = True, arch: str = ARCH, link: bool = True) -> tuple[Path | None, list[str]]:
    """Assemble a kernel into a shared library.

    Args:
        k: The kernel's spec.
        src: The kernel's assembly source.
        tag: Names the output files, so several versions of one kernel can be
            built side by side.
        enforce: When True, a kernel that breaks a rule is not linked. When
            False it is linked all the same, as `compare` does for the version
            it times against, which may predate a rule.
        arch: Kernel variant (`arm64`, `x86_64`, or `x86_64_avx512`).
        link: When False, stop after assembling and inspecting the object file
            (used by `--static-only`).

    Returns:
        (library, issues): the shared library, or None when `link` is False or
        the object breaks a rule and `enforce` is set; and one sentence per
        broken rule.
    """
    d = _build_dir(k)
    obj, library = d / f"{tag}.o", d / f"{tag}{SHARED_SUFFIX}"
    issues = _assemble(src, obj, arch, k.avx512_requires) + _object_issues(k, obj, arch)
    if not link or (issues and enforce):
        return None, issues
    _run([CC, "-shared", obj, "-o", library, *_LINK_FLAGS])
    return library, issues


def _header(k: Kernel) -> Path:
    """Write the header force-included when compiling a kernel's C, and return its path.

    It declares the prototype the spec implies, so a `naive.c` whose
    signature disagrees with the spec fails to compile. When the spec declares
    `declines`, it also defines `HK_KERNEL_DECLINED` to the decline sentinel
    for the kernel's return type.
    """
    header = _build_dir(k) / "kernel.h"
    declined_value = DECLINE_C_EXPR[k.returns] if k.declines is not None else None
    header.write_text(render("kernel.h.j2", prototype=c_prototype(k), declined_value=declined_value))
    return header


def build_naive(k: Kernel, src: Path) -> Path:
    """Compile the naive C reference into a shared library with the fixed flags.

    A generated header with the prototype from the spec is force-included, so a
    `naive.c` whose signature disagrees with the spec fails to compile.
    """
    library = _build_dir(k) / f"naive{SHARED_SUFFIX}"
    _run([CC, *C_FLAGS, "-shared", "-include", _header(k), src, "-o", library, *_LINK_FLAGS])
    return library


def c_stack_issues(k: Kernel, src: Path, flags: list[str] = C_FLAGS, tag: str = "listing") -> list[str]:
    """Check a kernel that ships as C against the stack rule.

    The rule reads the compiler's assembly listing of the C rather than its
    object: in the listing a jump table names the labels it reaches, and a
    call to ___chkstk_darwin names its callee (docs/stack-probe-design.md,
    "The rule on compiled C"). The compiler and flags are those the kernel's
    library is built with, so the listing holds the same instructions.

    Args:
        k: The kernel's spec.
        src: Its C source, `naive.c`.
        flags: The flags to compile with; the selftest passes
            UNPROBED_C_FLAGS to see the rule fail.
        tag: Names the listing file in the kernel's build directory, where it
            is kept for a reader of a failure: `.judge/build/<kernel>/listing.s`.

    Returns:
        One sentence per instruction that breaks the stack rule, each naming
        its line in the listing; empty when the kernel keeps to it.

    Raises:
        BuildError: The C does not compile.
    """
    listing = _build_dir(k) / f"{tag}.s"
    _run([CC, *flags, *_LISTING_FLAGS, "-include", _header(k), src, "-o", listing])
    symbol = f"{SYMBOL_PREFIX}{k.name}"
    code = parse_listing(listing.read_text(), symbol, ARCH)
    if code.entry is None:
        return [f"the compiler's listing of {src.name} does not define {symbol}"]
    return stack_issues(code, ARCH)


def _bench_source(k: Kernel) -> str:
    """Generate the C timing loop for this kernel's signature."""
    return render(
        "bench.c.j2",
        ret=RETURNS[k.returns],
        arg_types=[_c_type(a) for a in k.args],
        pointer_names=[a.name for a in k.buffers],
        scalar_params=[f"{SCALARS[a.dtype]} s_{a.name}" for a in k.scalars],
        call_args=[_call_arg(a) for a in k.args],
    )


def build_harness(k: Kernel) -> Path:
    """Build the per-kernel harness library.

    It contains the generated timing loop, the shared timing helpers, and the
    architecture-specific wrapper that checks the calling convention.
    """
    abi = C_DIR / f"abi_{ARCH}.s"
    if not abi.exists():
        raise BuildError(f"the judge does not support the {ARCH} architecture yet")
    d = _build_dir(k)
    bench_c = d / "bench.c"
    bench_c.write_text(_bench_source(k))
    library = d / f"harness{SHARED_SUFFIX}"
    _run([CC, *C_FLAGS, "-shared", bench_c, C_DIR / "harness.c", abi, "-o", library, *_LINK_FLAGS])
    return library
