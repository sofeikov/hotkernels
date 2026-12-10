"""The stack rule: a kernel lowers its stack pointer a page at a time, touching each page.

A thread's stack ends in a guard page that is never mapped, so that a stack
that grows into it faults instead of running into whatever memory lies below.
A kernel that lowers its stack pointer by more than a page at once and then
first touches the bottom of its frame can step over that guard page and write
into memory below it without a fault: a stack clash. Compilers prevent it by
touching each page of a large frame in order from the top (GCC's
`-fstack-clash-protection`). The judge cannot see the danger by running the
kernel, since it calls kernels on a thread with plenty of stack, so this module
looks for it statically. See docs/stack-probe-design.md.

The rule is checked on the assembled object, not the source, so that macros
and assembler constants are already expanded: the object is disassembled and
the stack pointer is followed along every path from the kernel's entry. A
kernel that ships as C is checked on the compiler's assembly listing instead
(parse_listing), where a jump table names the labels it reaches and a call
names its callee, which the object shows only as bytes and relocations.

What is followed, for each instruction, is the gap: how many bytes the stack
pointer lies below the lowest stack address the kernel has touched so far, the
caller's stack pointer counting as touched. Lowering the stack pointer widens
the gap; a load or store addressed from the stack pointer at a constant offset
narrows it to that offset. Where paths join, the widest gap is kept. A kernel
breaks the rule when the gap can exceed STACK_PAGE, or when it touches the
stack more than STACK_PAGE below the lowest address touched so far, or when it
changes the stack pointer in a way that cannot be followed: by an amount held
in a register, or by setting it from another register.

Compiled C calls functions. A call to ___chkstk_darwin, the probe Apple's
clang calls before lowering the stack pointer by a large frame, is counted as
touching every page of the frame; it is given the frame's size in x9. Other
calls are followed into a function of the listing and not into one outside
it, such as memset: what is checked is the kernel's own stack.

What the rule does not see: memory addressed through a register that holds a
copy of the stack pointer. That never widens the gap, so a kernel can only fail
the rule by accesses it makes through the stack pointer itself; but a kernel
that addresses memory below its stack pointer through another register is not
held to the rule. The kernels address their frames at or above the stack
pointer, as the platforms require.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# The page size the rule assumes, in bytes: the largest step the stack pointer
# may take below the lowest address touched so far. It is the smallest guard a
# thread's stack can have on either platform: a pthread on Linux x86-64 gets one
# page of guard by default, 4 KB; a thread on macOS on Apple Silicon gets one
# 16 KB page. A kernel probed every 4 KB is safe on both.
STACK_PAGE = 4096
# The lowest gap the analysis keeps after the stack pointer moves, so that a
# loop that keeps raising the stack pointer reaches a fixed point. A call to
# ___chkstk_darwin may leave the gap lower, by the frame it probed, which the
# moves after it bring back up. The highest is STACK_PAGE itself: a gap that
# would pass it is reported and counted as a page, so one oversized step is
# reported once rather than at every instruction after it.
_GAP_FLOOR = -STACK_PAGE

# The architectures, named as the judge names their kernel directories.
_ARM64, _X86_64 = "arm64", "x86_64"

# One instruction of `objdump -d --no-show-raw-insn`: "<hex address>: <text>".
# llvm-objdump (macOS) and GNU objdump (Linux) both print it this way.
_INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+(\S.*)$")
# The header of a symbol in the same output: "<hex address> <name>:".
_SYMBOL = re.compile(r"^([0-9a-f]+) <([^>]+)>:\s*$")
# The target of a direct branch: the address before "<symbol+offset>". GNU
# objdump prints it bare, llvm-objdump with 0x in front.
_BRANCH_TARGET = re.compile(r"(?:0x)?([0-9a-f]+)\s+<[^>]*>")
# objdump prints the hexadecimal numbers it writes in this base.
_HEXADECIMAL = 16
# Above this an unsigned 64-bit immediate is a negative number printed as its
# two's complement, as GNU objdump prints `and rsp, -32`.
_SIGN_BIT = 1 << 63
# What is subtracted from such a number to give its negative value.
_WORD = 1 << 64

# ARM64. An immediate, as llvm-objdump prints it: "#0x10" or "#16", maybe negative.
_A64_IMM = r"#(-?(?:0x[0-9a-f]+|\d+))"
# `add`/`sub` of the stack pointer and an immediate, maybe shifted: "sp, sp, #0x8, lsl #12".
_A64_SP_IMM = re.compile(rf"^sp, sp, {_A64_IMM}(?:, lsl {_A64_IMM})?$")
# `add`/`sub` of the stack pointer and a register: "sp, sp, x17, lsl #2".
_A64_SP_REG = re.compile(r"^sp, sp, [xw]\d+")
# A memory operand based on the stack pointer, with its offset, pre-index
# writeback mark and post-index increment: "[sp]", "[sp, #0x20]",
# "[sp, #-0x40]!", "[sp], #0x40".
_A64_SP_MEMORY = re.compile(rf"\[sp(?:, {_A64_IMM})?\](!?)(?:, {_A64_IMM})?")
# Mnemonics that load or store; everything else does not touch memory. A
# prefetch is not a touch: it does not fault on an unmapped page.
_A64_MEMORY_PREFIXES = ("ld", "st", "cas", "swp")
_A64_PREFETCH = ("prfm", "prfum")
# Branches with a target and no fall-through.
_A64_JUMPS = {"b"}
# Branches with a target that may also fall through: "b.ne", "bc.eq", and
# these. Named in full: `tbl` and `tbx` are table lookups, not branches.
_A64_CONDITIONAL_PREFIXES = ("b.", "bc.")
_A64_CONDITIONAL = {"cbz", "cbnz", "tbz", "tbnz"}
# Ends of the kernel.
_A64_RETURNS = {"ret", "retaa", "retab", "udf", "brk"}
# Mnemonics whose first operand is read, not written: "cmp sp, x9" leaves sp alone.
_A64_READ_FIRST = {"cmp", "cmn", "tst", "ccmp", "ccmn"}
# Branches to an address held in a register.
_A64_INDIRECT = {"br", "braa", "brab", "braaz", "brabz"}
# Calls: the first to an address in the instruction, the others to one held in
# a register. They come back to the next instruction.
_A64_DIRECT_CALL = "bl"
_A64_CALLS = {_A64_DIRECT_CALL, "blr", "blraa", "blrab", "blraaz", "blrabz"}
# A general register by number, in either width: "x9", "w9" -> "9".
_A64_REGISTER = re.compile(r"^[xw](\d+)$")
# Any general register named in an operand, as above.
_A64_REGISTER_IN = re.compile(r"(?<![\w.$])[xw](\d+)(?![\w.$])")
# The register Apple's ___chkstk_darwin takes the frame's size in, in bytes.
_CHKSTK_SIZE_REGISTER = "9"
# The probe Apple's clang calls before it lowers the stack pointer by more
# than a page, as the listing names it: the C name __chkstk_darwin with
# Mach-O's underscore in front.
_CHKSTK = "___chkstk_darwin"
# Moves of a 16-bit immediate into a register: the whole register, or one
# 16-bit field of it, which `lsl #16` etc. place.
_A64_MOVES = {"mov", "movz"}
_A64_MOVE_KEEP = "movk"
# A move of an immediate: "w9, #49552", maybe shifted: "w9, #1, lsl #16".
_A64_MOVE_OPERANDS = re.compile(rf"^([xw]\d+), {_A64_IMM}(?:, lsl {_A64_IMM})?$")
# The bits one movk replaces.
_A64_MOVE_FIELD = 0xFFFF

# x86-64. Prefixes objdump prints in front of a mnemonic.
_X86_PREFIXES = {"rep", "repe", "repz", "repne", "repnz", "lock", "notrack", "bnd",
                 "data16", "addr32", "rex", "rex.w", "cs", "ds", "es", "ss", "fs", "gs"}
# A number as objdump prints it in an operand.
_NUMBER = re.compile(r"^(?:0x[0-9a-f]+|\d+)$")
# Where a comment starts in objdump's output, by architecture. On ARM64 "#"
# starts an immediate, so only "//" and ";" start a comment there.
_COMMENT = {_ARM64: re.compile(r"\s*(?://|;)"), _X86_64: re.compile(r"\s*(?:#|//)")}
# A memory operand, its inside without spaces: "qword ptr [rsp+0x8]" -> "rsp+0x8".
_X86_MEMORY = re.compile(r"\[([^\]]*)\]")
# One term of the inside of a memory operand, with its sign.
_X86_TERM = re.compile(r"([+-]?)([^+-]+)")
# The stack pointer, in every width.
_X86_SP_NAMES = {"rsp", "esp", "sp", "spl"}
# Mnemonics whose first operand is read, not written: "cmp r10, rsp".
_X86_READ_FIRST = {"cmp", "test", "bt"}
# Mnemonics with a memory operand that do not touch memory.
_X86_NO_ACCESS_PREFIXES = ("lea", "nop", "prefetch")
# Ends of the kernel.
_X86_RETURNS = {"ret", "retq", "retn", "ud2", "hlt", "int3"}
# Branches with a target that may also fall through, besides j<cc>.
_X86_CONDITIONAL = {"loop", "loope", "loopne", "loopz", "loopnz", "jrcxz", "jecxz"}
# The bytes `push` and `pop` move the stack pointer by, and `call` stores its
# return address in.
_X86_SLOT = 8
# Calls, which come back to the next instruction.
_X86_CALLS = {"call", "callq"}
# The general registers of x86-64, a branch through which is indirect.
_X86_REGISTER = re.compile(r"^(?:r(?:[abcd]x|[sd]i|[sb]p|\d+[dwb]?)|e(?:[abcd]x|[sd]i|[sb]p)|[abcd][lhx]|[sd]il|[sb]pl)$")
# How many bytes the kernel's stack loses to a call before the callee runs:
# x86-64 stores the return address below the stack pointer, ARM64 keeps it
# in a register.
_CALL_SLOT = {_ARM64: 0, _X86_64: _X86_SLOT}

# Compiler listings (parse_listing). A label: "LBB0_3:", ".LBB0_1:",
# "_argsort_i64:", with only a comment after it.
_LABEL = re.compile(r"^([A-Za-z_.$][\w.$]*):\s*$")
# A name in an operand or a directive, not part of a number such as 0x8000.
_NAME = re.compile(r"(?<![\w.$])[A-Za-z_.$][\w.$]*")
# Directives that emit data. A label followed by one names data, not code,
# and a code label named in one is a target an indirect branch can reach: a
# jump table is a run of them (".long .LBB0_83-.LJTI0_0" on x86-64,
# ".byte (LBB0_5-LBB0_2)>>2" on ARM64).
_DATA_DIRECTIVES = {".byte", ".short", ".hword", ".2byte", ".value", ".word", ".long", ".int",
                    ".4byte", ".quad", ".8byte", ".xword", ".dword", ".octa"}
# Directives that emit data or padding but name no address: they too end a
# label's claim to the next instruction.
_FILL_DIRECTIVES = {".zero", ".space", ".skip", ".fill", ".ascii", ".asciz", ".string",
                    ".float", ".single", ".double"}
# Directives that switch section. A label before one names nothing in code.
_SECTION_DIRECTIVES = {".text", ".data", ".bss", ".section", ".const", ".const_data", ".cstring",
                       ".literal4", ".literal8", ".literal16", ".previous", ".pushsection",
                       ".popsection", ".rodata"}
# Suffixes the listing puts on a symbol in an operand: "memset@PLT",
# "___chkstk_darwin@GOTPAGE".
_SYMBOL_SUFFIX = "@"
# What opens a memory operand: a branch through one is indirect.
_MEMORY_OPEN = "["
# Where a message says a listing's instruction is.
_LISTING_PLACE = "line {line} of the compiler's listing"


@dataclass
class Instruction:
    """One instruction of the kernel, disassembled or from a compiler's listing."""

    # Its address within the object, in bytes; in a listing, its position
    # among the listing's instructions.
    address: int
    # Its mnemonic, lower case, without prefixes.
    mnemonic: str
    # Its operands, lower case, as objdump or the compiler printed them.
    operands: str
    # The whole instruction as printed, for messages.
    text: str
    # Where messages say it is: its offset from the kernel's symbol, "+0x1f0",
    # or its line in a listing.
    place: str = ""
    # The address a direct branch or call goes to, or None.
    target: int | None = None
    # True for a branch to a symbol outside the code read, such as a tail
    # call to memset: control leaves the kernel's code there.
    leaves: bool = False
    # True for a call to ___chkstk_darwin.
    chkstk: bool = False
    # The bytes that call is asked to probe, from x9, or None when the rule
    # cannot tell.
    probe: int | None = None


@dataclass
class Code:
    """The instructions the rule follows, and where control can go between them."""

    # The instructions, in address order.
    instructions: list[Instruction]
    # The address the kernel is called at, or None when its symbol is missing.
    entry: int | None
    # The addresses an indirect branch can reach. None means every
    # instruction, which is what the rule assumes of hand-written assembly; a
    # listing names them (parse_listing).
    indirect_targets: set[int] | None = field(default=None)


@dataclass
class _Effect:
    """What one instruction does to the stack pointer and the stack.

    The instruction first moves the stack pointer down by `lower_before`, then
    touches the stack at `touch` bytes above the stack pointer, then moves it
    down by `lower_after`. A negative move raises it. A call to
    ___chkstk_darwin instead touches every page of the `probe` bytes below
    the stack pointer, from the top.
    """

    # Bytes the stack pointer moves down before the instruction's memory access.
    lower_before: int = 0
    # Offset of the access from the stack pointer, in bytes, or None for none.
    touch: int | None = None
    # Bytes the stack pointer moves down after the access.
    lower_after: int = 0
    # Why the stack pointer cannot be followed past this instruction, or None.
    unfollowable: str | None = None
    # Bytes below the stack pointer touched a page at a time from the top,
    # or None.
    probe: int | None = None


def _number(text: str) -> int:
    """Read a number as objdump prints it: decimal, or hexadecimal with 0x, maybe negative.

    Args:
        text: The number, such as "16", "0x10" or "-0x40".

    Returns:
        Its value; an unsigned 64-bit value above 2^63 is read as negative.
    """
    value = int(text, 0)
    return value - _WORD if value >= _SIGN_BIT else value


def _split(code: str) -> tuple[str, str] | None:
    """Split an instruction into its mnemonic and operands, dropping prefixes.

    Args:
        code: The instruction without its comment, lower case: "rep stosb",
            "sub\tsp, sp, #0x10".

    Returns:
        (mnemonic, operands), or None when nothing is left.
    """
    words = code.replace("\t", " ").split(" ", 1)
    while words and words[0] in _X86_PREFIXES and len(words) > 1:
        words = words[1].split(" ", 1)
    if not words or not words[0]:
        return None
    return words[0], words[1].strip() if len(words) > 1 else ""


def parse_disassembly(text: str, symbol: str, arch: str) -> Code:
    """Read the instructions of `objdump -d --no-show-raw-insn` output.

    Args:
        text: The disassembly of the kernel's object, in the syntax the judge
            asks objdump for on the architecture (Intel syntax on x86-64).
        symbol: The kernel's symbol as the object names it, such as
            "_bincount_u8" on macOS.
        arch: "arm64" or "x86_64".

    Returns:
        The instructions in address order, with the kernel's entry address: the
        symbol's, or the first instruction's when the symbol is not found. An
        indirect branch is taken to reach every instruction.
    """
    instructions: list[Instruction] = []
    entry = None
    for line in text.splitlines():
        header = _SYMBOL.match(line)
        if header:
            if header[2] == symbol:
                entry = int(header[1], _HEXADECIMAL)
            continue
        found = _INSTRUCTION.match(line)
        if not found:
            continue
        shown = " ".join(found[2].split())
        # Both objdumps add comments after the operands.
        split = _split(_COMMENT[arch].split(shown, maxsplit=1)[0].lower())
        if split is None:
            continue
        mnemonic, operands = split
        target = _BRANCH_TARGET.search(operands)
        instructions.append(Instruction(int(found[1], _HEXADECIMAL), mnemonic, operands, shown,
                                        target=int(target[1], _HEXADECIMAL) if target else None))
    instructions.sort(key=lambda i: i.address)
    if entry is None:
        entry = instructions[0].address if instructions else 0
    for i in instructions:
        i.place = f"+0x{i.address - entry:x}"
    return Code(instructions, entry)


def _is_branch(mnemonic: str, arch: str) -> bool:
    """Say whether an instruction branches or calls, so that its last operand is where to.

    Args:
        mnemonic: The instruction's mnemonic, lower case.
        arch: "arm64" or "x86_64".

    Returns:
        True for a branch, conditional or not, direct or not, and for a call.
    """
    if arch == _ARM64:
        return (mnemonic in _A64_JUMPS or mnemonic in _A64_INDIRECT or mnemonic in _A64_CALLS
                or mnemonic in _A64_CONDITIONAL or mnemonic.startswith(_A64_CONDITIONAL_PREFIXES))
    return mnemonic.startswith("j") or mnemonic in _X86_CONDITIONAL or mnemonic in _X86_CALLS


def _is_register(operand: str, arch: str) -> bool:
    """Say whether an operand is a general register alone, as in `br x23` or `jmp rcx`."""
    return bool((_A64_REGISTER if arch == _ARM64 else _X86_REGISTER).match(operand))


def _names(text: str) -> list[str]:
    """Return the symbols an operand or a directive names, without their suffixes.

    Args:
        text: The operands of an instruction or a directive, such as
            "x16, [x16, ___chkstk_darwin@gotpageoff]" or ".lbb0_83-.ljti0_0".

    Returns:
        The names, in order; registers are among them, and are told apart by
        whether a label has their name.
    """
    return [n.split(_SYMBOL_SUFFIX, 1)[0] for n in _NAME.findall(text)]


def _a64_register(operand: str) -> str | None:
    """Return the number of an ARM64 general register named alone ("x9" -> "9"), or None."""
    found = _A64_REGISTER.match(operand.strip())
    return found[1] if found else None


def _mark_chkstk(instructions: list[Instruction], block_starts: set[int]) -> None:
    """Find the calls to ___chkstk_darwin in an ARM64 listing, and the size each is given.

    Apple's clang calls the probe with the frame's size in x9, set by a `mov`
    and a `movk` just before, through x16, which an `adrp` and an `ldr` load
    from the probe's GOT entry:

        mov  w9, #49552
        movk w9, #1, lsl #16
        adrp x16, ___chkstk_darwin@GOTPAGE
        ldr  x16, [x16, ___chkstk_darwin@GOTPAGEOFF]
        blr  x16

    The values of registers are followed only along a run of instructions that
    nothing branches into and that no branch or call interrupts. Any other
    instruction that names a register forgets its value, which can only leave
    a size unknown, never make one up.

    Args:
        instructions: The listing's instructions, in order. Each call found
            is marked in place: `chkstk`, and `probe` when its size is known.
        block_starts: The positions of instructions something branches to,
            where the values known so far no longer hold.
    """
    constants: dict[str, int] = {}
    holds_chkstk: set[str] = set()
    for n, i in enumerate(instructions):
        if n in block_starts:
            constants.clear()
            holds_chkstk.clear()
        operands = i.operands.split(", ")
        first = _a64_register(operands[0]) if operands else None
        if i.mnemonic in _A64_CALLS:
            callee = _a64_register(i.operands)
            if (callee is not None and callee in holds_chkstk) or _names(i.operands)[:1] == [_CHKSTK.lower()]:
                i.chkstk, i.probe = True, constants.get(_CHKSTK_SIZE_REGISTER)
            constants.clear()
            holds_chkstk.clear()
            continue
        if _is_branch(i.mnemonic, _ARM64):
            constants.clear()
            holds_chkstk.clear()
            continue
        move = _A64_MOVE_OPERANDS.match(i.operands)
        if move and i.mnemonic in _A64_MOVES and not move[3]:
            constants[first] = _number(move[2])
            holds_chkstk.discard(first)
            continue
        if move and i.mnemonic == _A64_MOVE_KEEP and first in constants:
            shift = _number(move[3]) if move[3] else 0
            constants[first] = (constants[first] & ~(_A64_MOVE_FIELD << shift)) | (_number(move[2]) << shift)
            continue
        for named in _A64_REGISTER_IN.findall(i.operands):
            constants.pop(named, None)
        if first is not None:
            if _CHKSTK.lower() in _names(i.operands):
                holds_chkstk.add(first)
            else:
                holds_chkstk.discard(first)


def parse_listing(text: str, symbol: str, arch: str) -> Code:
    """Read the instructions of a compiler's assembly listing (`clang -S`).

    A listing has what a disassembly of the object lacks: labels by name, the
    data that names them, and the names of the functions called. An indirect
    branch is taken to reach the code labels whose address the code takes,
    named in data (a jump table) or in an instruction that is not a branch
    (`adr x23, LBB0_2`). Compiled C can branch through a register to nowhere
    else in the code; a call or tail call through a pointer leaves it. A
    branch to a symbol the listing does not define, such as a tail call to
    memset, leaves the code read. On ARM64, calls to ___chkstk_darwin are
    marked with the size they probe (_mark_chkstk).

    Args:
        text: The listing, as clang prints it with -S: on x86-64 in Intel
            syntax (-masm=intel), as objdump prints a kernel there.
        symbol: The kernel's symbol as the listing names it, such as
            "_argsort_i64" on macOS.
        arch: "arm64" or "x86_64".

    Returns:
        The code: each instruction's address is its position in the listing,
        and its place the line it is on. The entry is None when the listing
        does not define the symbol.
    """
    instructions: list[Instruction] = []
    # Every code label, by name, lower case: the position of the instruction it names.
    labels: dict[str, int] = {}
    # Labels seen since the last instruction, which name the next one unless
    # data or a change of section comes first.
    pending: list[str] = []
    # Names that data, or an instruction that is not a branch, take the address of.
    taken: set[str] = set()
    # The last operand of each branch and call, by position, lower case.
    destinations: dict[int, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        shown = " ".join(_COMMENT[arch].split(line, maxsplit=1)[0].split())
        if not shown:
            continue
        label = _LABEL.match(shown)
        if label:
            pending.append(label[1].lower())
            continue
        if shown.startswith("."):
            directive, _, rest = shown.partition(" ")
            if directive in _DATA_DIRECTIVES:
                taken.update(_names(rest.lower()))
            if directive in _DATA_DIRECTIVES or directive in _FILL_DIRECTIVES or directive in _SECTION_DIRECTIVES:
                pending.clear()
            continue
        split = _split(shown.lower())
        if split is None:
            continue
        mnemonic, operands = split
        n = len(instructions)
        labels.update((name, n) for name in pending)
        pending.clear()
        if _is_branch(mnemonic, arch):
            destinations[n] = operands.split(", ")[-1]
        else:
            taken.update(_names(operands))
        instructions.append(Instruction(n, mnemonic, operands, shown, place=_LISTING_PLACE.format(line=number)))
    for n, destination in destinations.items():
        i = instructions[n]
        names = _names(destination)
        if not names or _MEMORY_OPEN in destination or _is_register(destination, arch):
            # Through a register or memory: an indirect branch or call.
            continue
        if names[0] in labels:
            i.target = labels[names[0]]
        else:
            # A symbol outside the listing: a call returns from it; any other
            # branch to it leaves the kernel's code.
            i.leaves = i.mnemonic not in (_A64_CALLS if arch == _ARM64 else _X86_CALLS)
    indirect = {labels[name] for name in taken if name in labels}
    if arch == _ARM64:
        _mark_chkstk(instructions, indirect | {i.target for i in instructions if i.target is not None})
    return Code(instructions, labels.get(symbol.lower()), indirect)


def _a64_effect(i: Instruction) -> _Effect:
    """Say what one ARM64 instruction does to the stack pointer and the stack.

    Args:
        i: The instruction, with llvm-objdump's spelling of its operands.

    Returns:
        Its effect.
    """
    m, ops = i.mnemonic, i.operands
    if m in ("sub", "add") and ops.startswith("sp, "):
        sign = 1 if m == "sub" else -1
        imm = _A64_SP_IMM.match(ops)
        if imm:
            amount = _number(imm[1]) << (_number(imm[2]) if imm[2] else 0)
            return _Effect(lower_before=sign * amount)
        if _A64_SP_REG.match(ops):
            if m == "add":
                # Raised by an unknown amount: keeping the gap as it was can
                # only make the rule stricter.
                return _Effect()
            return _Effect(unfollowable="lowers the stack pointer by an amount held in a register, "
                                        "which the rule cannot bound")
    if m not in _A64_READ_FIRST and (ops == "sp" or ops.startswith(("sp,", "wsp,"))):
        return _Effect(unfollowable="sets the stack pointer in a way the rule cannot follow")
    if not m.startswith(_A64_MEMORY_PREFIXES) or m.startswith(_A64_PREFETCH):
        return _Effect()
    access = _A64_SP_MEMORY.search(ops)
    if not access:
        # An access at [sp, <register>] is somewhere at or above the stack
        # pointer: it is not counted as a touch, which can only make the rule
        # stricter.
        return _Effect()
    offset = _number(access[1]) if access[1] else 0
    if access[2]:
        # Pre-index: "[sp, #-0x40]!" moves the stack pointer, then accesses at it.
        return _Effect(lower_before=-offset, touch=0)
    if access[3]:
        # Post-index: "[sp], #0x40" accesses at the stack pointer, then moves it.
        return _Effect(touch=0, lower_after=-_number(access[3]))
    return _Effect(touch=offset)


def _x86_sp_offset(inside: str) -> int | None:
    """Return the constant offset of a memory operand based on the stack pointer.

    Args:
        inside: What is between the brackets, without spaces, such as "rsp+0x8".

    Returns:
        The offset in bytes, or None when the operand is not based on the stack
        pointer alone (it has another register in it, or no stack pointer).
    """
    if ":" in inside:
        inside = inside.split(":", 1)[1]
    base, offset = False, 0
    for sign, term in _X86_TERM.findall(inside):
        if term in _X86_SP_NAMES:
            base = True
        elif _NUMBER.match(term):
            offset += -_number(term) if sign == "-" else _number(term)
        else:
            return None
    return offset if base else None


def _x86_effect(i: Instruction) -> _Effect:
    """Say what one x86-64 instruction does to the stack pointer and the stack.

    Args:
        i: The instruction, in Intel syntax as GNU objdump or llvm-objdump prints it.

    Returns:
        Its effect.
    """
    m, ops = i.mnemonic, i.operands.replace(" ", "")
    if m in _X86_CALLS:
        # Stores the return address below the stack pointer; the callee
        # takes it back when it returns.
        return _Effect(lower_before=_X86_SLOT, touch=0, lower_after=-_X86_SLOT)
    if m.startswith("push"):
        return _Effect(lower_before=_X86_SLOT, touch=0)
    if m.startswith("pop"):
        return _Effect(touch=0, lower_after=-_X86_SLOT)
    first = ops.split(",", 1)[0]
    if first in _X86_SP_NAMES and m not in _X86_READ_FIRST:
        source = ops.split(",", 1)[1] if "," in ops else ""
        immediate = bool(source) and (source[0].isdigit() or source[0] == "-")
        if m in ("sub", "add") and immediate:
            amount = _number(source)
            return _Effect(lower_before=amount if m == "sub" else -amount)
        if m == "add":
            # Raised by an unknown amount: keeping the gap as it was can only
            # make the rule stricter.
            return _Effect()
        if m == "sub":
            return _Effect(unfollowable="lowers the stack pointer by an amount held in a register, "
                                        "which the rule cannot bound")
        if m == "and" and immediate and _number(source) < 0:
            # Aligning down to a power of two moves it by up to that power less one.
            return _Effect(lower_before=-_number(source) - 1)
        if m == "lea":
            inside = _X86_MEMORY.search(source)
            offset = _x86_sp_offset(inside[1]) if inside else None
            if offset is not None:
                return _Effect(lower_before=-offset)
        return _Effect(unfollowable="sets the stack pointer in a way the rule cannot follow")
    if m in ("enter", "leave"):
        return _Effect(unfollowable="sets the stack pointer in a way the rule cannot follow")
    if m.startswith(_X86_NO_ACCESS_PREFIXES):
        return _Effect()
    for inside in _X86_MEMORY.findall(ops):
        offset = _x86_sp_offset(inside)
        if offset is not None:
            return _Effect(touch=offset)
    return _Effect()


def _effect(i: Instruction, arch: str) -> _Effect:
    """Say what one instruction does to the stack pointer and the stack.

    Args:
        i: The instruction.
        arch: "arm64" or "x86_64".

    Returns:
        Its effect. A call to ___chkstk_darwin probes the size it was given.
    """
    if i.chkstk:
        if i.probe is None:
            return _Effect(unfollowable=f"calls {_CHKSTK} with a size the rule cannot read")
        return _Effect(probe=i.probe)
    return _a64_effect(i) if arch == _ARM64 else _x86_effect(i)


@dataclass
class _Flow:
    """Where control can go after an instruction."""

    # The addresses control reaches directly, the next instruction among them
    # when it falls through or a call returns.
    following: list[int]
    # True for a branch or call through a register or memory, which reaches
    # the code's indirect targets.
    indirect: bool = False
    # The address of the function a direct call enters, or None.
    callee: int | None = None


def _successors(i: Instruction, arch: str, following: int | None) -> _Flow:
    """Return where control can go after an instruction.

    Args:
        i: The instruction.
        arch: "arm64" or "x86_64".
        following: The address of the next instruction, or None after the last.

    Returns:
        Its flow. A call returns to the next instruction; a call to
        ___chkstk_darwin enters nothing the rule follows.
    """
    m = i.mnemonic
    fall = [following] if following is not None else []
    direct = [i.target] if i.target is not None else []
    if i.leaves:
        return _Flow([])
    if arch == _ARM64:
        if m in _A64_RETURNS:
            return _Flow([])
        if m in _A64_CALLS:
            if i.chkstk:
                return _Flow(fall)
            return _Flow(fall, indirect=m != _A64_DIRECT_CALL, callee=i.target)
        if m in _A64_INDIRECT:
            return _Flow([], indirect=True)
        if m in _A64_JUMPS:
            return _Flow(direct)
        if m in _A64_CONDITIONAL or m.startswith(_A64_CONDITIONAL_PREFIXES):
            return _Flow(direct + fall)
        return _Flow(fall)
    if m in _X86_RETURNS:
        return _Flow([])
    if m in _X86_CALLS:
        return _Flow(fall, indirect=i.target is None and _is_indirect_x86(i.operands), callee=i.target)
    if m == "jmp":
        return _Flow(direct) if direct else _Flow([], indirect=True)
    if m.startswith("j") or m in _X86_CONDITIONAL:
        return _Flow(direct + fall)
    return _Flow(fall)


def _is_indirect_x86(operands: str) -> bool:
    """Say whether an x86-64 call goes through a register or memory, not to a named function."""
    return _MEMORY_OPEN in operands or _is_register(operands.strip(), _X86_64)


def _lower(gap: int, amount: int, where: str, issues: list[str]) -> int:
    """Move the stack pointer down by `amount`, recording a step past a page.

    Args:
        gap: Bytes the stack pointer lies below the lowest stack address
            touched so far.
        amount: Bytes it moves down; negative when it moves up.
        where: The instruction, as messages name it.
        issues: The messages found so far about this instruction; one is
            added when the step leaves the stack pointer more than a page down.

    Returns:
        The gap after the move, at most STACK_PAGE and at least _GAP_FLOOR.
    """
    gap += amount
    if gap > STACK_PAGE:
        issues.append(f"{where}: can leave the stack pointer {gap:,} bytes below the lowest "
                      f"stack address touched so far, more than a page ({STACK_PAGE:,})")
        return STACK_PAGE
    return max(_GAP_FLOOR, gap)


def _touch(gap: int, offset: int, where: str, issues: list[str]) -> int:
    """Touch the stack `offset` bytes above the stack pointer, recording a touch past a page.

    Args:
        gap: Bytes the stack pointer lies below the lowest stack address
            touched so far.
        offset: Where the touch is, in bytes above the stack pointer;
            negative below it.
        where: The instruction, as messages name it.
        issues: The messages found so far about this instruction; one is
            added when the touch lands more than a page below the lowest
            address touched before it.

    Returns:
        The gap after the touch.
    """
    below = gap - offset
    if below > STACK_PAGE:
        issues.append(f"{where}: touches the stack {below:,} bytes below the lowest "
                      f"address touched so far, more than a page ({STACK_PAGE:,})")
    return min(gap, offset)


def _apply(gap: int, effect: _Effect, where: str, issues: list[str]) -> int:
    """Carry the gap across one instruction, recording any break of the rule.

    Args:
        gap: Bytes the stack pointer lies below the lowest stack address
            touched so far, before the instruction.
        effect: What the instruction does to the stack pointer and the stack.
        where: The instruction, as messages name it.
        issues: The messages found so far about this instruction; one is
            added when the instruction breaks the rule.

    Returns:
        The gap after the instruction.
    """
    if effect.unfollowable:
        issues.append(f"{where}: {effect.unfollowable}")
        # Counted as the widest gap allowed, so that what follows is judged
        # on its own.
        return STACK_PAGE
    if effect.probe is not None:
        # The first page is touched at most a page below the stack pointer,
        # each of the others at most a page below the one before, and the
        # last at the bottom of the probed bytes.
        # Not held to _GAP_FLOOR: the probed bytes are the frame the next
        # instructions lower the stack pointer into.
        gap = _touch(gap, -min(effect.probe, STACK_PAGE), where, issues)
        return min(gap, -effect.probe)
    gap = _lower(gap, effect.lower_before, where, issues)
    if effect.touch is not None:
        gap = _touch(gap, effect.touch, where, issues)
    return _lower(gap, effect.lower_after, where, issues)


def stack_issues(code: Code, arch: str) -> list[str]:
    """Check a kernel's instructions against the stack rule.

    Args:
        code: The kernel's instructions, from parse_disassembly or parse_listing.
        arch: "arm64" or "x86_64".

    Returns:
        One message per instruction that breaks the rule, in address order;
        empty when the kernel keeps to it, or when its entry is not among
        its instructions.
    """
    instructions = code.instructions
    index = {i.address: n for n, i in enumerate(instructions)}
    effects = [_effect(i, arch) for i in instructions]
    # Where an indirect branch can go, by position.
    reachable = (set(range(len(instructions))) if code.indirect_targets is None
                 else {index[a] for a in code.indirect_targets if a in index})
    # The widest gap seen on entry to each instruction; None where none reaches.
    gap_in: list[int | None] = [None] * len(instructions)
    # The widest gap at any indirect branch, which can reach every position
    # in `reachable`.
    anywhere: int | None = None
    # The first message about each instruction, by position.
    issues: dict[int, str] = {}
    if code.entry not in index:
        return []
    gap_in[index[code.entry]] = 0
    work = [index[code.entry]]
    while work:
        n = work.pop()
        i = instructions[n]
        found: list[str] = []
        out = _apply(gap_in[n], effects[n], f"{i.place} `{i.text}`", found)
        if found:
            issues.setdefault(n, found[0])
        following = instructions[n + 1].address if n + 1 < len(instructions) else None
        flow = _successors(i, arch, following)
        edges = [(index[t], out) for t in flow.following if t in index]
        if flow.callee in index:
            # The callee starts with the caller's gap, less what the call
            # itself stored below the stack pointer.
            edges.append((index[flow.callee], out + _CALL_SLOT[arch]))
        if flow.indirect and (anywhere is None or out > anywhere):
            anywhere = out
            edges += [(s, out) for s in reachable]
        for s, gap in edges:
            joined = max(gap, anywhere) if anywhere is not None and s in reachable else gap
            if gap_in[s] is None or joined > gap_in[s]:
                gap_in[s] = joined
                work.append(s)
    # Report in the order the instructions come in the kernel.
    return [issues[n] for n in sorted(issues)]
