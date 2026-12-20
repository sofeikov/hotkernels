"""Writes a fused kernel from the name of its shape: the spec, the C reference, and the NEON and AVX2 assembly.

    uv run python -m prototypes.lazy.make_kernel "sub(V0,mul(S0,V1))"
    uv run python -m prototypes.lazy.make_kernel "sub(V0,mul(S0,V1))" --dtype f32
    uv run python -m prototypes.lazy.make_kernel --all
    uv run python -m prototypes.lazy.make_kernel --dtype f32 --all
    uv run python -m prototypes.lazy.make_kernel --arch x86_64 --all

A shape's name says everything a kernel for it has to do: which operations,
on which operands, in which order. `sub(V0,mul(S0,V1))` is `a - s0 * b`
for two arrays and a number. The loop for it is always the same loop: load
one 64-byte block of each array (8 float64 or 16 float32 elements), make the
operations in the order the tree gives, each one instruction that rounds once,
and store. So it is written by a program, here, and not by hand; what a person
would add afterwards is tuning, which goes in the kernel's `attempts.md` like
any other attempt.

A kernel written here is a kernel like the others. It gets a directory
under `kernels/` with a `spec.py` whose oracle is the shape as a NumPy
expression, a `naive.c`, `arm64/kernel.s` and `x86_64/kernel.s`; `uv run judge check <name>`
holds it to NumPy's bits; and `fuse.py` reads the pattern it serves off its
oracle, as it does for every kernel. Nothing here is trusted: the judge is.

`--all` writes every shape of `SHAPES` (for `f64`) and/or `SHAPES_F32` (for
`f32`) that has no directory yet. The first of them are the single operations,
`add(V0,V1)` and the like. They fuse nothing by themselves; they are what lets
a whole expression be computed block by block (`_fused.program`), with a kernel
for every step.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from . import fuse

log = logging.getLogger(__name__)

# The layer's directory, where its templates and its kernels are.
LAYER = Path(__file__).resolve().parent
KERNELS = LAYER / "kernels"
TEMPLATES = LAYER / "templates"
# The templates of the four files of a kernel.
SPEC_TEMPLATE, NAIVE_TEMPLATE = "kernel_spec.py.j2", "kernel_naive.c.j2"
ASSEMBLY_TEMPLATE, LOG_TEMPLATE = "kernel_arm64.s.j2", "kernel_attempts.md.j2"
# The architecture the assembly above is written for.
ARCH = "arm64"
# The name of an architecture's log beside its assembly.
LOG_NAME = "attempts.md"
# The same for x86-64: its architecture's directory and its two templates.
X86_ARCH = "x86_64"
X86_ASSEMBLY_TEMPLATE, X86_LOG_TEMPLATE = "kernel_x86_64.s.j2", "kernel_attempts_x86_64.md.j2"
# How a kernel's name starts.
PREFIX = "fuse_"
# Default suffix for backwards compatibility with callers importing SUFFIX.
SUFFIX = "_f64"


@dataclass(frozen=True)
class DtypeSpec:
    """Element-type-specific formatting and ABI parameters for kernel generation."""

    # Spec type name ("f64" or "f32").
    name: str
    # Kernel name suffix ("_f64" or "_f32").
    suffix: str
    # C scalar/pointer element type.
    c_type: str
    # NumPy scalar constructor expression.
    np_type: str
    # Human-readable dtype name.
    dtype_word: str
    # Elements processed per 64-byte SIMD block (8 for f64, 16 for f32).
    block: int
    # Bytes per element (8 for f64, 4 for f32).
    elem_bytes: int
    # log2(elem_bytes) for ARM64 address shift.
    elem_shift: int
    # ARM64 vector lane suffix and scalar register prefix.
    neon_vec: str
    neon_scalar: str
    neon_lane0: str
    # x86-64 memory operand qualifiers and load/broadcast instructions.
    x86_mem_wide: str
    x86_mem_narrow: str
    x86_load_wide: str
    x86_load_narrow: str
    x86_broadcast: str
    # x86-64 constant directive, alignment exponent (2**align bytes), and bit masks.
    x86_const_dir: str
    x86_const_align: int
    x86_sign_bits: str
    x86_mag_bits: str
    # x86-64 AVX instruction suffixes for vector and scalar forms.
    x86_vec_suf: str
    x86_scl_suf: str
    # Trial constants for overflow and subnormal tests.
    huge: str
    tiny: str
    zero: str
    # C intrinsics for floor, fabs, and sqrt.
    floor_c: str
    fabs_c: str
    sqrt_c: str
    # Python expression giving the platform's default invalid-op NaN in this dtype.
    default_nan_expr: str


DTYPE_SPECS: dict[str, DtypeSpec] = {
    "f64": DtypeSpec(
        name="f64", suffix="_f64", c_type="double", np_type="np.float64", dtype_word="float64",
        block=8, elem_bytes=8, elem_shift=3,
        neon_vec=".2d", neon_scalar="d", neon_lane0="d[0]",
        x86_mem_wide="ymmword", x86_mem_narrow="qword",
        x86_load_wide="vmovupd", x86_load_narrow="vmovsd", x86_broadcast="vbroadcastsd",
        x86_const_dir=".quad", x86_const_align=3,
        x86_sign_bits="0x8000000000000000", x86_mag_bits="0x7fffffffffffffff",
        x86_vec_suf="pd", x86_scl_suf="sd",
        huge="1e300", tiny="1e-310", zero="0.0",
        floor_c="__builtin_floor", fabs_c="__builtin_fabs", sqrt_c="__builtin_sqrt",
        default_nan_expr="np.float64(np.inf) - np.float64(np.inf)",
    ),
    "f32": DtypeSpec(
        name="f32", suffix="_f32", c_type="float", np_type="np.float32", dtype_word="float32",
        block=16, elem_bytes=4, elem_shift=2,
        neon_vec=".4s", neon_scalar="s", neon_lane0="s[0]",
        x86_mem_wide="ymmword", x86_mem_narrow="dword",
        x86_load_wide="vmovups", x86_load_narrow="vmovss", x86_broadcast="vbroadcastss",
        x86_const_dir=".long", x86_const_align=2,
        x86_sign_bits="0x80000000", x86_mag_bits="0x7fffffff",
        x86_vec_suf="ps", x86_scl_suf="ss",
        huge="1e35", tiny="1e-40", zero="0.0f",
        floor_c="__builtin_floorf", fabs_c="__builtin_fabsf", sqrt_c="__builtin_sqrtf",
        default_nan_expr="np.float32(np.inf) - np.float32(np.inf)",
    ),
}


@dataclass(frozen=True)
class Operation:
    """One operation a kernel can make."""

    # The ARM64 instruction, for NEON vectors and for scalars.
    instruction: str
    # How many operands it reads.
    operands: int
    # The operation in a NumPy expression and in C, with `{0}` and `{1}` for its operands.
    python: str
    c: str
    # What it is called in a sentence.
    word: str


# The operations a kernel can be written for, by their names in a shape. A square is a product with itself.
OPERATIONS = {
    "add": Operation("fadd", 2, "({0} + {1})", "({0} + {1})", "sum"),
    "sub": Operation("fsub", 2, "({0} - {1})", "({0} - {1})", "difference"),
    "mul": Operation("fmul", 2, "({0} * {1})", "({0} * {1})", "product"),
    "div": Operation("fdiv", 2, "({0} / {1})", "({0} / {1})", "quotient"),
    "neg": Operation("fneg", 1, "(-{0})", "(-{0})", "negation"),
    "abs": Operation("fabs", 1, "np.abs({0})", "{fabs}({0})", "absolute value"),
    "sqrt": Operation("fsqrt", 1, "np.sqrt({0})", "{sqrt}({0})", "square root"),
    "sq": Operation("fmul", 1, "np.square({0})", "({0} * {0})", "square"),
    "floor": Operation("frintm", 1, "np.floor({0})", "{floor}({0})", "floor"),
    # `x % 1.0` equals `x - np.floor(x)` bit for bit on float64 and float32 (docs/lazy-inexact-design.md).
    "frac": Operation("frac", 1, "({0} % 1.0)", "({0} - {floor}({0}))", "fractional part"),
    # `np.maximum` and `np.minimum` are the processor's `fmax` and `fmin` on ARM64, at every length and position:
    # a NaN wins over a number, and of two zeros the maximum is the positive one and the minimum the negative.
    "max": Operation("fmax", 2, "np.maximum({0}, {1})", "larger({0}, {1})", "maximum"),
    "min": Operation("fmin", 2, "np.minimum({0}, {1})", "smaller({0}, {1})", "minimum"),
}
# The names of a kernel's arrays, in the order of the shape's V0, V1, ...; and how its numbers are named.
ARRAY_NAMES = "abcdef"
NUMBER_NAME = "s{}"
# The default value of each number, none a power of two, so that a product or a quotient with one is rounded.
NUMBER_DEFAULTS = (0.37, -1.9, 2.3, 0.61, 1.7, -0.43, 3.1, 0.29)
# The values every number is also tried at, by the name of the set: the ones where an operation's result changes
# in kind (a zero of either sign, an overflow, a denormal, an infinity, a NaN).
NUMBER_TRIALS = (("zero", "0.0"), ("negative_zero", "-0.0"), ("huge", "HUGE"), ("tiny", "TINY"),
                 ("infinite", 'float("inf")'), ("nan", "DEFAULT_NAN"))
# Number of 16-byte NEON vectors per 64-byte loop block (4 on ARM64, 2 ymm on x86-64).
BLOCK, LANES = 8, 4
# The first vector register that holds a number in every lane; the next number takes the one below.
TOP_REGISTER = 31
# The vector registers a kernel may use without saving: v0 to v7 and v16 to v31. v8 to v15 are the caller's.
FREE_LOW, FREE_HIGH = range(0, 8), range(16, 32)
# The most arrays a kernel reads: `_fused.c` passes eight addresses and lengths, two of them the result and the length.
MOST_ARRAYS = 6
# imm8 rounding mode for x86-64 `vround*`: round toward -inf (1) with precision exception suppressed (8).
X86_ROUND_FLOOR_NO_EXC = "9"

# The shapes `--all` writes for float64. First the single operations, which every expression is made of; then the
# shapes of two to six operations that cover the corpus's expressions best, as `programs/mine.py` chose them.
SHAPES = (
    "add(V0,V1)", "add(S0,V0)", "sub(V0,V1)", "sub(S0,V0)", "sub(V0,S0)", "mul(V0,V1)", "mul(S0,V0)",
    "div(V0,V1)", "div(S0,V0)", "div(V0,S0)", "neg(V0)", "abs(V0)", "sqrt(V0)", "sq(V0)", "floor(V0)", "frac(V0)",
    "add(V0,mul(V1,mul(mul(V2,mul(S0,V3)),sq(V4))))", "sub(V0,mul(div(mul(S0,V1),S1),sub(V2,V3)))",
    "mul(V0,mul(S0,V1))", "add(sq(V0),sq(V1))", "add(V0,add(S0,V1))",
    "div(sub(V0,V1),S0)", "sub(sub(V0,mul(V1,V2)),mul(V3,V4))", "add(mul(S0,add(V0,V1)),sub(V2,mul(S1,sub(V3,V4))))",
    "mul(V0,add(V1,sub(V2,V3)))", "add(add(S0,V0),mul(V1,add(V2,mul(V3,add(S1,V4)))))", "add(mul(V0,V1),mul(V2,V3))",
    "sub(V0,sq(div(sub(V1,V2),S0)))", "mul(S0,add(V0,sub(V1,mul(S1,V2))))", "sub(add(V0,mul(V1,V2)),mul(V3,mul(V4,V5)))",
    "sub(mul(V0,V1),mul(V2,V3))", "mul(V0,add(S0,mul(S1,V1)))", "div(mul(V0,sub(V1,V2)),S0)", "sub(add(S0,V0),V1)",
    "div(sub(V0,S0),S1)", "mul(S0,add(S1,V0))", "mul(V0,add(V1,V2))", "div(sub(V0,V1),V2)", "div(mul(V0,sub(V1,V2)),V3)",
    "add(V0,add(V1,add(V2,add(V3,add(V4,V5)))))", "div(mul(S0,V0),V1)", "div(S0,sqrt(V0))", "mul(V0,div(mul(S0,V1),S1))",
    "sqrt(add(sq(V0),sq(V1)))", "div(neg(V0),V1)", "add(add(S0,V0),mul(S1,V1))", "add(V0,sub(V1,V2))",
    "add(V0,mul(S0,add(sq(V1),sq(V2))))", "sub(mul(S0,V0),mul(S1,V1))", "add(V0,mul(V1,mul(S0,V2)))",
    "add(add(S0,V0),mul(V1,add(V2,add(S1,V3))))", "add(div(V0,S0),div(V1,S1))", "sub(V0,mul(V1,mul(S0,V2)))",
    "mul(V0,mul(V1,add(V2,mul(V3,V4))))", "mul(add(V0,V1),mul(S0,V2))", "add(add(S0,V0),mul(V1,add(S1,mul(S2,V2))))",
    "sub(mul(S0,add(V0,div(sub(V1,V2),S1))),sq(V3))", "div(mul(S0,V0),S1)", "add(V0,add(V1,add(V2,V3)))",
    "max(V0,V1)", "max(S0,V0)", "min(V0,V1)", "min(S0,V0)", "div(neg(add(V0,mul(V1,V2))),sub(min(S0,V3),S1))",
    "add(V0,mul(max(S0,mul(V1,V2)),mul(V3,V4)))", "max(S0,max(V0,min(S1,V1)))",
    # The two halves of an advection flux, four operations and eight.
    "mul(S0,mul(add(V0,V1),mul(S1,V2)))", "mul(S0,mul(V0,mul(abs(mul(S1,V1)),add(mul(V2,V3),sub(S2,V4)))))",
)

# The shapes `--dtype f32 --all` writes for float32: all 20 single-op shapes plus high-priority compound shapes for
# attention/LayerNorm, Adam, affine updates, and common ML/stencil expressions.
SHAPES_F32 = (
    # Single operations (20)
    "add(V0,V1)", "add(S0,V0)", "sub(V0,V1)", "sub(S0,V0)", "sub(V0,S0)", "mul(V0,V1)", "mul(S0,V0)",
    "div(V0,V1)", "div(S0,V0)", "div(V0,S0)", "neg(V0)", "abs(V0)", "sqrt(V0)", "sq(V0)", "floor(V0)", "frac(V0)",
    "max(V0,V1)", "max(S0,V0)", "min(V0,V1)", "min(S0,V0)",
    # LayerNorm, normalization, affine/FMA-like, Adam, and common compound shapes
    "add(V0,div(mul(V1,sub(V2,S0)),S1))",
    "div(mul(V0,sub(V1,S0)),S1)",
    "div(sub(V0,S0),S1)",
    "div(sub(V0,V1),S0)",
    "div(sub(V0,V1),V2)",
    "add(V0,mul(S0,V1))",
    "sub(V0,mul(S0,V1))",
    "add(V0,mul(V1,V2))",
    "sub(V0,mul(V1,V2))",
    "add(V0,add(V1,V2))",
    "add(mul(S0,V0),mul(S1,V1))",
    "add(mul(S0,V0),mul(S1,sq(V1)))",
    "sub(V0,div(mul(S0,V1),add(S1,sqrt(V2))))",
    "mul(S0,add(V0,V1))",
    "mul(V0,add(S0,V1))",
    "mul(S0,add(S1,V0))",
    "mul(V0,mul(S0,V1))",
    "mul(V0,sub(V1,V2))",
    "add(S0,mul(S1,V0))",
    "add(sq(V0),sq(V1))",
    "sqrt(add(sq(V0),sq(V1)))",
    "max(S0,min(S1,V0))",
)

app = typer.Typer(add_completion=False)


class CannotWrite(ValueError):
    """A shape this tool writes no kernel for: an operation without a rule here, or too many arrays or registers."""


@dataclass
class _Registers:
    """The vector registers of one loop, handed out in groups: four for a wide step, one for one element."""

    # Registers not in use, in the order they are handed out.
    free: list[int]
    # How many registers hold one value: LANES in the loop, 1 one element at a time.
    width: int

    def take(self) -> tuple[int, ...]:
        """Hand out the registers for one value.

        Raises:
            CannotWrite: When the shape needs more values at once than there are registers for.
        """
        if len(self.free) < self.width:
            raise CannotWrite("the shape needs more registers at once than a kernel may use")
        taken, self.free = tuple(self.free[:self.width]), self.free[self.width:]
        return taken

    def give_back(self, registers: tuple[int, ...]) -> None:
        """Take back the registers of a value that has been read for the last time."""
        self.free = list(registers) + self.free


@dataclass
class _Loop:
    """The instructions of one ARM64 loop's body, as they are written: `(mnemonic, operands)`."""

    # True for the wide SIMD loop (64 bytes per step), False for the scalar loop (1 element per step).
    wide: bool
    # The addresses of the arrays, by the array's number, and of the result: register numbers.
    arrays: list[int]
    out: int
    registers: _Registers
    # Element type spec controlling register suffixes and byte offsets.
    spec: DtypeSpec = field(default_factory=lambda: DTYPE_SPECS["f64"])
    # Optional scratch register reserved for two-instruction ops like `frac`.
    scratch: int | None = None
    lines: list[tuple[str, str]] = field(default_factory=list)

    def name(self, register: int) -> str:
        """Write a register as an operand of an arithmetic instruction."""
        return f"v{register}{self.spec.neon_vec}" if self.wide else f"{self.spec.neon_scalar}{register}"

    def load(self, array: int) -> tuple[int, ...]:
        """Load the next elements of an array into new registers.

        Args:
            array: The array's number in the shape.

        Returns:
            The registers that hold them.
        """
        held = self.registers.take()
        address = self.arrays[array]
        if self.wide:
            self.lines.append(("ldp", f"q{held[0]}, q{held[1]}, [x{address}]"))
            self.lines.append(("ldp", f"q{held[2]}, q{held[3]}, [x{address}, #32]"))
        else:
            self.lines.append(("ldr", f"{self.spec.neon_scalar}{held[0]}, [x{address}], #{self.spec.elem_bytes}"))
        return held

    def store(self, held: tuple[int, ...]) -> None:
        """Store a value as the result."""
        if self.wide:
            self.lines.append(("stp", f"q{held[0]}, q{held[1]}, [x{self.out}]"))
            self.lines.append(("stp", f"q{held[2]}, q{held[3]}, [x{self.out}, #32]"))
        else:
            self.lines.append(("str", f"{self.spec.neon_scalar}{held[0]}, [x{self.out}], #{self.spec.elem_bytes}"))

    def number(self, place: int) -> tuple[int, ...]:
        """Return the registers a number is read from: one register in every position."""
        register = TOP_REGISTER - place if self.wide else place
        return (register,) * self.registers.width

    def arity(self, op: str) -> int | None:
        """Return how many operands an operation reads, or None for one this loop has no rule for."""
        operation = OPERATIONS.get(op)
        return None if operation is None else operation.operands

    def operate(self, op: str, target: tuple[int, ...], operands: list[tuple[int, ...]]) -> None:
        """Write one operation: its instruction(s) for each register of the value.

        Args:
            op: The operation's name in the shape, a key of OPERATIONS.
            target: The registers the result goes to.
            operands: The registers of each operand, in the order the operation reads them.
        """
        if op == "frac":
            assert self.scratch is not None
            tmp = self.name(self.scratch)
            for lane, register in enumerate(target):
                src = self.name(operands[0][lane])
                dst = self.name(register)
                self.lines.append(("frintm", f"{tmp}, {src}"))
                self.lines.append(("fsub", f"{dst}, {src}, {tmp}"))
            return
        instruction = OPERATIONS[op].instruction
        for lane, register in enumerate(target):
            read = ", ".join(self.name(operand[lane]) for operand in operands)
            self.lines.append((instruction, f"{self.name(register)}, {read}"))


@dataclass(frozen=True)
class X86Operation:
    """How the x86-64 loops make one operation: its base mnemonic and operand layout."""

    # Instruction prefix without `pd`/`ps` (wide) or `sd`/`ss` (narrow).
    wide: str
    narrow: str
    # How many operands it reads.
    operands: int
    # Layout form: "plain", "masked", "extreme", "compare", "select", "round", or "frac".
    form: str = "plain"
    # For "masked", which constant: a key of X86_CONSTANTS.
    constant: str = ""
    # When True, append `pd`/`ps` (wide) or `sd`/`ss` (narrow); when False, use mnemonic verbatim.
    typed: bool = True


# The operations an x86-64 kernel can be written for. Each is the AVX instruction NumPy's own loop executes for
# it on this architecture, and rounds once.
X86_OPERATIONS = {
    "add": X86Operation("vadd", "vadd", 2),
    "sub": X86Operation("vsub", "vsub", 2),
    "mul": X86Operation("vmul", "vmul", 2),
    "div": X86Operation("vdiv", "vdiv", 2),
    "sq": X86Operation("vmul", "vmul", 1),
    "sqrt": X86Operation("vsqrt", "vsqrt", 1),
    "neg": X86Operation("vxor", "vxor", 1, "masked", "sign"),
    "abs": X86Operation("vand", "vand", 1, "masked", "magnitude"),
    "floor": X86Operation("vround", "vround", 1, "round"),
    "frac": X86Operation("vround", "vround", 1, "frac"),
    # `np.maximum` on x86-64 is `maxpd`/`maxps` with a NaN of the first operand carried through.
    "max": X86Operation("vmax", "vmax", 2, "extreme"),
    "min": X86Operation("vmin", "vmin", 2, "extreme"),
    # Ordered, quiet comparisons.
    "gt": X86Operation("vcmp", "vcmp", 2, "compare"),
    "le": X86Operation("vcmp", "vcmp", 2, "compare"),
    "where": X86Operation("vblendv", "vblendv", 3, "select"),
}
# The operations only the x86-64 loops have a rule for, as they are written in a kernel's header comment.
X86_ONLY_FORMS = {"gt": "({0} > {1})", "le": "({0} <= {1})", "where": "({0} ? {1} : {2})"}
# The predicates of the comparisons, as `vcmppd`/`vcmpps` take them, each ordered and quiet.
X86_PREDICATES = {"gt": "0x1e", "le": "0x12"}
# The registers the integer and pointer arguments arrive in, in order; the ones after them are on the stack.
X86_ARGUMENTS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
X86_STACK_FIRST, X86_STACK_STEP = 8, 8
# Where an argument that came on the stack is held: the result's address and the length.
X86_SPARE = ("r10", "r11")
# Total AVX vector registers: ymm0 to ymm15.
X86_REGISTERS = 16
# ymm registers holding one 64-byte block on x86-64 (two ymm of 4 f64 or 8 f32).
X86_LANES = 2


def _x86_constants(spec: DtypeSpec) -> dict[str, tuple[str, str]]:
    """Return the read-only constant labels and hex bit patterns for `spec`."""
    return {
        "sign": (".Lsign", spec.x86_sign_bits),
        "magnitude": (".Lmagnitude", spec.x86_mag_bits),
    }


@dataclass
class _X86Loop:
    """The instructions of one x86-64 loop's body, as they are written: `(mnemonic, operands)`."""

    # True for the wide loop (two ymm registers per value), False for the scalar loop (one xmm).
    wide: bool
    # The base register of each array, by the array's number in the shape, and of the result.
    arrays: list[str]
    out: str
    # The xmm register each number arrived in, by its number in the shape.
    numbers: list[int]
    # The register of each constant the shape reads, by name, and the scratch register if any.
    constants: dict[str, int]
    scratch: int | None
    registers: _Registers
    # Element type spec controlling instruction suffixes and memory scaling.
    spec: DtypeSpec = field(default_factory=lambda: DTYPE_SPECS["f64"])
    lines: list[tuple[str, str]] = field(default_factory=list)

    def name(self, register: int) -> str:
        """Write a register as an operand of an arithmetic instruction."""
        return f"ymm{register}" if self.wide else f"xmm{register}"

    def _address(self, base: str, block: int) -> str:
        """Write the address of the elements one register of a value holds.

        Args:
            base: The array's base register.
            block: Which register of the value: 32 bytes further per block.

        Returns:
            The memory operand.
        """
        if self.wide:
            size, offset = self.spec.x86_mem_wide, f" + {block * 32}" if block else ""
        else:
            size, offset = self.spec.x86_mem_narrow, ""
        return f"{size} ptr [{base} + rax*{self.spec.elem_bytes}{offset}]"

    def load(self, array: int) -> tuple[int, ...]:
        """Load the elements of an array this step computes into new registers.

        Args:
            array: The array's number in the shape.

        Returns:
            The registers that hold them.
        """
        held = self.registers.take()
        mnemonic = self.spec.x86_load_wide if self.wide else self.spec.x86_load_narrow
        for block, register in enumerate(held):
            self.lines.append((mnemonic, f"{self.name(register)}, {self._address(self.arrays[array], block)}"))
        return held

    def store(self, held: tuple[int, ...]) -> None:
        """Store a value as the result."""
        mnemonic = self.spec.x86_load_wide if self.wide else self.spec.x86_load_narrow
        for block, register in enumerate(held):
            self.lines.append((mnemonic, f"{self._address(self.out, block)}, {self.name(register)}"))

    def number(self, place: int) -> tuple[int, ...]:
        """Return the registers a number is read from: one register in every position."""
        register = X86_REGISTERS - 1 - place if self.wide else self.numbers[place]
        return (register,) * self.registers.width

    def arity(self, op: str) -> int | None:
        """Return how many operands an operation reads, or None for one this loop has no rule for."""
        operation = X86_OPERATIONS.get(op)
        return None if operation is None else operation.operands

    def operate(self, op: str, target: tuple[int, ...], operands: list[tuple[int, ...]]) -> None:
        """Write one operation: its instructions for each register of the value.

        Args:
            op: The operation's name in the shape, a key of X86_OPERATIONS.
            target: The registers the result goes to.
            operands: The registers of each operand, in the order the operation reads them.
        """
        operation = X86_OPERATIONS[op]
        suf = self.spec.x86_vec_suf if self.wide else self.spec.x86_scl_suf
        base_mn = operation.wide if self.wide else operation.narrow
        mnemonic = f"{base_mn}{suf}" if operation.typed else base_mn
        # `vxor`/`vand`/`vblendv` always take packed `pd`/`ps` even on scalar xmm operands.
        packed_mn = f"{base_mn}{self.spec.x86_vec_suf}"
        for lane, register in enumerate(target):
            t = self.name(register)
            read = [self.name(operand[lane]) for operand in operands]
            if operation.form == "masked":
                self.lines.append((packed_mn, f"{t}, {read[0]}, {self.name(self.constants[operation.constant])}"))
            elif operation.form == "extreme":
                x = self.name(self.scratch)
                compare = f"vcmpunord{suf}"
                blend = f"vblendv{self.spec.x86_vec_suf}"
                self.lines.append((compare, f"{x}, {read[0]}, {read[0]}"))
                self.lines.append((blend, f"{x}, {read[1]}, {read[0]}, {x}"))
                self.lines.append((mnemonic, f"{t}, {read[0]}, {x}"))
            elif operation.form == "compare":
                self.lines.append((mnemonic, f"{t}, {read[0]}, {read[1]}, {X86_PREDICATES[op]}"))
            elif operation.form == "select":
                self.lines.append((packed_mn, f"{t}, {read[2]}, {read[1]}, {read[0]}"))
            elif operation.form == "round":
                if self.wide:
                    self.lines.append((mnemonic, f"{t}, {read[0]}, {X86_ROUND_FLOOR_NO_EXC}"))
                else:
                    self.lines.append((mnemonic, f"{t}, {read[0]}, {read[0]}, {X86_ROUND_FLOOR_NO_EXC}"))
            elif operation.form == "frac":
                assert self.scratch is not None
                x = self.name(self.scratch)
                if self.wide:
                    self.lines.append((f"vround{self.spec.x86_vec_suf}", f"{x}, {read[0]}, {X86_ROUND_FLOOR_NO_EXC}"))
                else:
                    self.lines.append((f"vround{self.spec.x86_scl_suf}", f"{x}, {read[0]}, {read[0]}, {X86_ROUND_FLOOR_NO_EXC}"))
                self.lines.append((f"vsub{suf}", f"{t}, {read[0]}, {x}"))
            elif operation.operands == 1 and not self.wide:
                self.lines.append((mnemonic, f"{t}, {read[0]}, {read[0]}"))
            else:
                self.lines.append((mnemonic, f"{t}, {', '.join(read)}"))


def _needs(pattern: fuse.Pattern) -> int:
    """Count the values that have to be held at once to compute a tree.

    Args:
        pattern: A shape, or part of one.

    Returns:
        0 for a number, 1 for an array, and for an operation the peak registers
        when the heavier operand is evaluated first.
    """
    if not pattern.op:
        return 1 if pattern.kind == fuse.LeafKind.VECTOR else 0
    needs = sorted((_needs(part) for part in pattern.parts), reverse=True)
    return max(max(needs), 1) if len(needs) == 1 or needs[0] != needs[1] else needs[0] + 1


def _compute(pattern: fuse.Pattern, loop: _Loop | _X86Loop) -> tuple[tuple[int, ...], bool]:
    """Write the instructions that compute a tree.

    Args:
        pattern: A shape, or part of one.
        loop: The loop the instructions are written into.

    Returns:
        (the registers holding the value, whether they may be overwritten).

    Raises:
        CannotWrite: For an operation without a rule here.
    """
    if not pattern.op:
        if pattern.kind == fuse.LeafKind.VECTOR:
            return loop.load(pattern.place), True
        return loop.number(pattern.place), False
    if loop.arity(pattern.op) != len(pattern.parts):
        raise CannotWrite(f"no rule for the operation '{pattern.op}'")
    order = sorted(range(len(pattern.parts)), key=lambda place: _needs(pattern.parts[place]), reverse=True)
    values: dict[int, tuple[tuple[int, ...], bool]] = {}
    for place in order:
        values[place] = _compute(pattern.parts[place], loop)
    held = [values[place] for place in range(len(pattern.parts))]
    own = [registers for registers, writable in held if writable]
    target = own[0] if own else loop.registers.take()
    read = [registers for registers, _ in held]
    loop.operate(pattern.op, target, read * 2 if pattern.op == fuse.Op.SQ else read)
    for registers in own[1:]:
        loop.registers.give_back(registers)
    return target, True


def _written(pattern: fuse.Pattern, form: str, names: list[str], numbers: list[str], spec: DtypeSpec) -> str:
    """Write a tree as an expression.

    Args:
        pattern: A shape, or part of one.
        form: "python" or "c": which of an operation's two forms to use.
        names: What each array is written as, by its number.
        numbers: The same for the numbers.
        spec: Element type spec providing C intrinsic names.

    Returns:
        The expression, in brackets unless it is one operand.
    """
    if not pattern.op:
        return names[pattern.place] if pattern.kind == fuse.LeafKind.VECTOR else numbers[pattern.place]
    parts = [_written(part, form, names, numbers, spec) for part in pattern.parts]
    if pattern.op not in OPERATIONS:
        return X86_ONLY_FORMS[pattern.op].format(*parts)
    template = getattr(OPERATIONS[pattern.op], form)
    if form == "c":
        return template.format(*parts, floor=spec.floor_c, fabs=spec.fabs_c, sqrt=spec.sqrt_c)
    return template.format(*parts)


def _bare(expression: str) -> str:
    """Take the brackets off an expression that is one operation in brackets."""
    return expression[1:-1] if expression.startswith("(") and expression.endswith(")") else expression


def name_of(shape: str, dtype: str = "f64") -> str:
    """Give the kernel of a shape its name.

    Args:
        shape: A shape's name, such as "sub(V0,mul(S0,V1))".
        dtype: Element type name ("f64" or "f32").

    Returns:
        "fuse_", the shape read from left to right with `v` for an array and `s`
        for a number, and the dtype suffix (`_f64` or `_f32`).
    """
    spec = DTYPE_SPECS[dtype]
    words = []
    for word in shape.replace("(", ",").replace(")", "").split(","):
        words.append(word[0].lower() if word[0] in (fuse.LeafKind.VECTOR, fuse.LeafKind.SCALAR) and word[1:].isdigit() else word)
    return PREFIX + "_".join(words) + spec.suffix


def _count(pattern: fuse.Pattern, kind: fuse.LeafKind | None) -> int:
    """Count the leaves of one kind in a tree, or its operations for no kind."""
    if not pattern.op:
        return int(pattern.kind == kind)
    return int(not kind) + sum(_count(part, kind) for part in pattern.parts)


def write(shape: str, force: bool = False, dtype: str = "f64") -> Path | None:
    """Write the four files of the kernel for one shape and dtype.

    Args:
        shape: The shape's name, as `fuse.whole_shape` writes one.
        force: Whether to write over a directory that is there.
        dtype: Element type name ("f64" or "f32").

    Returns:
        The kernel's directory, or None when it was there and `force` is not set.

    Raises:
        CannotWrite: For a shape this tool writes no kernel for.
    """
    spec = DTYPE_SPECS[dtype]
    pattern = fuse.parse(shape)
    arrays, numbers, operations = _count(pattern, fuse.LeafKind.VECTOR), _count(pattern, fuse.LeafKind.SCALAR), _count(pattern, None)
    if not operations or not arrays:
        raise CannotWrite("a shape has an operation and reads an array")
    if arrays > MOST_ARRAYS or numbers > len(NUMBER_DEFAULTS):
        raise CannotWrite(f"a kernel reads at most {MOST_ARRAYS} arrays and {len(NUMBER_DEFAULTS)} numbers")
    name = name_of(shape, dtype)
    directory = KERNELS / name
    if directory.exists() and not force:
        return None
    array_names = list(ARRAY_NAMES[:arrays])
    number_names = [NUMBER_NAME.format(place) for place in range(numbers)]
    out, length = arrays, arrays + 1
    arm_scratch = TOP_REGISTER - numbers if "frac(" in shape else None
    held_by_numbers = set(range(numbers)) | {TOP_REGISTER - place for place in range(numbers)}
    if arm_scratch is not None:
        held_by_numbers.add(arm_scratch)
    free = [register for register in (*FREE_HIGH, *FREE_LOW) if register not in held_by_numbers]
    loops = {}
    for wide in (True, False):
        loop = _Loop(wide, list(range(arrays)), out, _Registers(list(free), LANES if wide else 1), spec, arm_scratch)
        value, _ = _compute(pattern, loop)
        loop.store(value)
        loops[wide] = loop.lines
    python = _bare(_written(pattern, "python", array_names, number_names, spec))
    context = {
        "name": name, "shape": shape, "operations": operations, "arrays": array_names, "numbers": number_names,
        "python": python, "c": _bare(_written(pattern, "c", [f"{each}[i]" for each in array_names], number_names, spec)),
        "defaults": NUMBER_DEFAULTS[:numbers], "trials": NUMBER_TRIALS,
        "dtype": spec.name, "c_type": spec.c_type, "np_type": spec.np_type, "dtype_word": spec.dtype_word,
        "huge": spec.huge, "tiny": spec.tiny, "zero": spec.zero, "default_nan_expr": spec.default_nan_expr,
        "elem_shift": spec.elem_shift, "neon_vec": spec.neon_vec, "neon_scalar": spec.neon_scalar,
        "neon_lane0": spec.neon_lane0,
        "out": out, "length": length, "block": spec.block, "top": TOP_REGISTER,
        "wide": loops[True], "narrow": loops[False],
        "words": sorted({OPERATIONS[word].word for word in OPERATIONS if f"{word}(" in shape}),
        "larger": "max(" in shape, "smaller": "min(" in shape,
    }
    environment = _environment()
    (directory / ARCH).mkdir(parents=True, exist_ok=True)
    for template, path in ((SPEC_TEMPLATE, directory / "spec.py"), (NAIVE_TEMPLATE, directory / "naive.c"),
                           (ASSEMBLY_TEMPLATE, directory / ARCH / "kernel.s"),
                           (LOG_TEMPLATE, directory / ARCH / "attempts.md")):
        path.write_text(environment.get_template(template).render(**context))
    identity = tuple(range(arrays)), tuple(range(numbers))
    _write_x86(directory, name, shape, pattern, array_names, number_names, *identity, environment, spec)
    return directory


def _environment() -> Environment:
    """Return the Jinja environment the kernels' files are written with."""
    return Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, trim_blocks=True,
                       lstrip_blocks=True, keep_trailing_newline=True)


def _x86_argument(position: int) -> tuple[str, tuple[str, int] | None]:
    """Find where an integer or pointer argument of an x86-64 kernel is, and where it is held.

    Args:
        position: The argument's place among the integer and pointer arguments, from 0.

    Returns:
        (register name, and optional `(register, rsp_offset)` for stack arguments).
    """
    if position < len(X86_ARGUMENTS):
        return X86_ARGUMENTS[position], None
    spare = X86_SPARE[position - len(X86_ARGUMENTS)]
    return spare, (spare, X86_STACK_FIRST + X86_STACK_STEP * (position - len(X86_ARGUMENTS)))


def _write_x86(directory: Path, name: str, shape: str, pattern: fuse.Pattern, array_names: list[str],
               number_names: list[str], vector_order: tuple[int, ...], scalar_order: tuple[int, ...],
               environment: Environment, spec: DtypeSpec | None = None) -> None:
    """Write the x86-64 assembly of one kernel, and the first entry of its log.

    Args:
        directory: The kernel's directory.
        name: The kernel's name: its C function's.
        shape: The shape's name.
        pattern: The same as a tree.
        array_names: The array arguments' names, in the order the kernel takes them.
        number_names: The same for the number arguments.
        vector_order: For each array argument, the number of the shape's vector leaf it is.
        scalar_order: For each number argument, the number of the scalar leaf it is.
        environment: The templates.
        spec: Element type spec (defaults to f64).

    Raises:
        CannotWrite: For a shape the x86-64 loops have no rule for, or that needs more registers than there are.
    """
    if spec is None:
        spec = DTYPE_SPECS["f64"]
    x86_consts = _x86_constants(spec)
    arrays, numbers = len(array_names), len(number_names)
    places = [_x86_argument(position) for position in range(arrays + 2)]
    registers = [register for register, _ in places]
    by_leaf = [registers[vector_order.index(leaf)] for leaf in range(arrays)]
    number_registers = [scalar_order.index(leaf) for leaf in range(numbers)]
    below = X86_REGISTERS - 1 - numbers
    wanted = [key for key, operation in ((each, X86_OPERATIONS[each]) for each in X86_OPERATIONS)
              if operation.form == "masked" and f"{key}(" in shape]
    constants = {X86_OPERATIONS[key].constant: below - place for place, key in enumerate(wanted)}
    need_scratch = any(tok in shape for tok in ("max(", "min(", "frac("))
    scratch = below - len(constants) if need_scratch else None
    reserved = set(constants.values()) | ({scratch} if scratch is not None else set())
    if reserved and min(reserved) < numbers:
        raise CannotWrite("the shape has too many numbers for its constants to have registers of their own")
    loops = {}
    for wide in (True, False):
        held = {X86_REGISTERS - 1 - place for place in range(numbers)} if wide else set(range(numbers))
        free = [register for register in range(X86_REGISTERS) if register not in held | reserved]
        loop = _X86Loop(wide, by_leaf, registers[arrays], number_registers, constants, scratch,
                        _Registers(free, X86_LANES if wide else 1), spec)
        value, _ = _compute(pattern, loop)
        loop.store(value)
        loops[wide] = loop.lines
    leaf_names = [array_names[vector_order.index(leaf)] for leaf in range(arrays)]
    leaf_numbers = [number_names[scalar_order.index(leaf)] for leaf in range(numbers)]
    labels = {key: x86_consts[key] for key in constants}
    context = {
        "name": name, "shape": shape, "operations": _count(pattern, ""), "arguments": array_names,
        "numbers": number_names, "registers": registers, "out_argument": registers[arrays],
        "length_argument": registers[arrays + 1], "length": registers[arrays + 1],
        "c": _bare(_written(pattern, "c", [f"{each}[i]" for each in leaf_names], leaf_numbers, spec)),
        "c_type": spec.c_type, "x86_mem_narrow": spec.x86_mem_narrow, "x86_load_narrow": spec.x86_load_narrow,
        "x86_broadcast": spec.x86_broadcast, "x86_const_dir": spec.x86_const_dir,
        "x86_const_align": spec.x86_const_align, "x86_vec_suf": spec.x86_vec_suf,
        "stack": [place for _, place in places if place is not None], "block": spec.block, "top": X86_REGISTERS - 1,
        "constants": [(labels[key][0], register) for key, register in constants.items()],
        "data": list(labels.values()), "extremes": "max(" in shape or "min(" in shape,
        "wide": loops[True], "narrow": loops[False],
    }
    (directory / X86_ARCH).mkdir(parents=True, exist_ok=True)
    for template, path in ((X86_ASSEMBLY_TEMPLATE, directory / X86_ARCH / "kernel.s"),
                           (X86_LOG_TEMPLATE, directory / X86_ARCH / "attempts.md")):
        path.write_text(environment.get_template(template).render(**context))


def write_x86(directory: Path, force: bool = False) -> bool:
    """Write the x86-64 assembly of a kernel that has a directory, from the pattern its oracle computes.

    Args:
        directory: The kernel's directory, with its `spec.py`.
        force: Whether to write over an x86-64 kernel that is there.

    Returns:
        True when it was written; False when the kernel has an x86-64 log and `force` is not set.

    Raises:
        CannotWrite: For a kernel that sums, or a shape the x86-64 loops have no rule for.
    """
    from . import build_fused
    if (directory / X86_ARCH / LOG_NAME).exists() and not force:
        return False
    fused = build_fused.read(directory)
    if fused.reduces:
        raise CannotWrite("a kernel that sums is written by hand")
    np_dt = fuse.FLOAT32 if fused.dtype == "f32" else fuse.FLOAT64
    shape, vector_order, scalar_order = fuse.pattern_of(fused.spec.oracle, fused.vectors, fused.scalars, dtype=np_dt)
    names = [arg.name for arg in fused.spec.args]
    array_names, number_names = names[:fused.vectors], names[fused.vectors + 2:]
    _write_x86(directory, fused.name, shape, fuse.parse(shape), array_names, number_names, vector_order,
               scalar_order, _environment(), DTYPE_SPECS[fused.dtype])
    return True


@app.command()
def main(shape: list[str] = typer.Argument(None, help="A shape to write the kernel of, such as 'sub(V0,mul(S0,V1))'; "
                                                       "with --arch x86_64, a kernel's name."),
         every: bool = typer.Option(False, "--all", help="Write every shape of the list for --dtype that has no kernel; "
                                                         "with --arch x86_64, every kernel that has no x86-64 loop."),
         arch: str = typer.Option("", help="x86_64: write only the x86-64 assembly of kernels that are there."),
         dtype: str = typer.Option("f64", help="Element type: f64, f32, or all."),
         force: bool = typer.Option(False, help="Write over a kernel's directory that is there.")) -> None:
    """Write the kernels of some shapes, each into its directory under `kernels/`.

    Args:
        shape: The shapes named on the command line, or with `arch` the kernels.
        every: Whether to write the tool's own list as well, or with `arch` every kernel.
        arch: Empty to write whole kernels, or X86_ARCH to write the x86-64 assembly of kernels that are there.
        dtype: Element type ("f64", "f32", or "all").
        force: Whether to write over directories that are there.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if arch:
        _main_x86(list(shape or ()), every, arch, force)
        return
    if dtype == "all":
        targets = ("f64", "f32")
    elif dtype in DTYPE_SPECS:
        targets = (dtype,)
    else:
        log.error("unknown --dtype %r (expected f64, f32, or all)", dtype)
        raise typer.Exit(1)
    pairs: list[tuple[str, str]] = []
    for dt in targets:
        for each in (shape or ()):
            pairs.append((each, dt))
        if every:
            for each in (SHAPES if dt == "f64" else SHAPES_F32):
                pairs.append((each, dt))
    if not pairs:
        log.error("name a shape, or give --all")
        raise typer.Exit(1)
    for each, dt in pairs:
        try:
            directory = write(each, force, dt)
        except CannotWrite as error:
            log.error("%s (%s): %s", each, dt, error)
            raise typer.Exit(1) from error
        if directory is None:
            log.info("%s (%s) is there: %s", each, dt, name_of(each, dt))
        else:
            log.info("wrote %s for %s (%s); check it with: uv run judge check %s --unlocked",
                     directory.name, each, dt, directory.name)


def _main_x86(names: list[str], every: bool, arch: str, force: bool) -> None:
    """Write the x86-64 assembly of the kernels named, or of every kernel.

    Args:
        names: Kernels' names.
        every: Whether to take every kernel's directory; one this tool cannot write is then passed over.
        arch: The architecture asked for, which must be X86_ARCH.
        force: Whether to write over an x86-64 kernel that is there.
    """
    if arch != X86_ARCH:
        log.error("--arch takes %s: the ARM64 assembly is written with the whole kernel", X86_ARCH)
        raise typer.Exit(1)
    directories = [KERNELS / name for name in names] + (sorted(path.parent for path in KERNELS.glob("*/spec.py")) if every else [])
    if not directories:
        log.error("name a kernel, or give --all")
        raise typer.Exit(1)
    for directory in directories:
        try:
            written = write_x86(directory, force)
        except CannotWrite as error:
            log.log(logging.INFO if every else logging.ERROR, "%s: %s", directory.name, error)
            if not every:
                raise typer.Exit(1) from error
            continue
        log.info("%s %s/kernel.s", "wrote" if written else "there is", f"{directory.name}/{X86_ARCH}")


if __name__ == "__main__":
    app()
