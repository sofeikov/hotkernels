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
the stack pointer is followed along every path from the kernel's entry.

What is followed, for each instruction, is the gap: how many bytes the stack
pointer lies below the lowest stack address the kernel has touched so far, the
caller's stack pointer counting as touched. Lowering the stack pointer widens
the gap; a load or store addressed from the stack pointer at a constant offset
narrows it to that offset. Where paths join, the widest gap is kept. A kernel
breaks the rule when the gap can exceed STACK_PAGE, or when it touches the
stack more than STACK_PAGE below the lowest address touched so far, or when it
changes the stack pointer in a way that cannot be followed: by an amount held
in a register, or by setting it from another register.

What the rule does not see: memory addressed through a register that holds a
copy of the stack pointer. That never widens the gap, so a kernel can only fail
the rule by accesses it makes through the stack pointer itself; but a kernel
that addresses memory below its stack pointer through another register is not
held to the rule. The kernels address their frames at or above the stack
pointer, as the platforms require.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# The page size the rule assumes, in bytes: the largest step the stack pointer
# may take below the lowest address touched so far. It is the smallest guard a
# thread's stack can have on either platform: a pthread on Linux x86-64 gets one
# page of guard by default, 4 KB; a thread on macOS on Apple Silicon gets one
# 16 KB page. A kernel probed every 4 KB is safe on both.
STACK_PAGE = 4096
# The lowest gap the analysis keeps, so that a loop that keeps raising the
# stack pointer reaches a fixed point. The highest is STACK_PAGE itself: a gap
# that would pass it is reported and counted as a page, so one oversized step
# is reported once rather than at every instruction after it.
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
# Branches with a target that may also fall through.
_A64_CONDITIONAL_PREFIXES = ("b.", "bc.", "cb", "tb")
# Ends of the kernel.
_A64_RETURNS = {"ret", "retaa", "retab", "udf", "brk"}
# Mnemonics whose first operand is read, not written: "cmp sp, x9" leaves sp alone.
_A64_READ_FIRST = {"cmp", "cmn", "tst", "ccmp", "ccmn"}
# Branches to an address held in a register.
_A64_INDIRECT = {"br", "braa", "brab", "braaz", "brabz"}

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
# The bytes `push` and `pop` move the stack pointer by.
_X86_SLOT = 8


@dataclass
class Instruction:
    """One disassembled instruction of the kernel."""

    # Its address within the object, in bytes.
    address: int
    # Its mnemonic, lower case, without prefixes.
    mnemonic: str
    # Its operands, lower case, as objdump printed them.
    operands: str
    # The whole instruction as objdump printed it, for messages.
    text: str


@dataclass
class _Effect:
    """What one instruction does to the stack pointer and the stack.

    The instruction first moves the stack pointer down by `lower_before`, then
    touches the stack at `touch` bytes above the stack pointer, then moves it
    down by `lower_after`. A negative move raises it.
    """

    # Bytes the stack pointer moves down before the instruction's memory access.
    lower_before: int = 0
    # Offset of the access from the stack pointer, in bytes, or None for none.
    touch: int | None = None
    # Bytes the stack pointer moves down after the access.
    lower_after: int = 0
    # Why the stack pointer cannot be followed past this instruction, or None.
    unfollowable: str | None = None


def _number(text: str) -> int:
    """Read a number as objdump prints it: decimal, or hexadecimal with 0x, maybe negative.

    Args:
        text: The number, such as "16", "0x10" or "-0x40".

    Returns:
        Its value; an unsigned 64-bit value above 2^63 is read as negative.
    """
    value = int(text, 0)
    return value - _WORD if value >= _SIGN_BIT else value


def parse_disassembly(text: str, symbol: str, arch: str) -> tuple[list[Instruction], int]:
    """Read the instructions of `objdump -d --no-show-raw-insn` output.

    Args:
        text: The disassembly of the kernel's object, in the syntax the judge
            asks objdump for on the architecture (Intel syntax on x86-64).
        symbol: The kernel's symbol as the object names it, such as
            "_bincount_u8" on macOS.
        arch: "arm64" or "x86_64".

    Returns:
        The instructions in address order, and the kernel's entry address: the
        symbol's, or the first instruction's when the symbol is not found.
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
        code = _COMMENT[arch].split(shown, maxsplit=1)[0].lower()
        words = code.replace("\t", " ").split(" ", 1)
        while words and words[0] in _X86_PREFIXES and len(words) > 1:
            words = words[1].split(" ", 1)
        if not words or not words[0]:
            continue
        mnemonic = words[0]
        operands = words[1].strip() if len(words) > 1 else ""
        instructions.append(Instruction(int(found[1], _HEXADECIMAL), mnemonic, operands, shown))
    instructions.sort(key=lambda i: i.address)
    if entry is None:
        entry = instructions[0].address if instructions else 0
    return instructions, entry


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


def _successors(i: Instruction, arch: str, following: int | None) -> tuple[list[int], bool]:
    """Return where control can go after an instruction.

    Args:
        i: The instruction.
        arch: "arm64" or "x86_64".
        following: The address of the next instruction, or None after the last.

    Returns:
        The addresses control can reach directly, and True when the instruction
        is an indirect branch, which can reach any instruction.
    """
    m = i.mnemonic
    fall = [following] if following is not None else []
    target = _BRANCH_TARGET.search(i.operands)
    direct = [int(target[1], _HEXADECIMAL)] if target else []
    if arch == _ARM64:
        if m in _A64_RETURNS:
            return [], False
        if m in _A64_INDIRECT:
            return [], True
        if m in _A64_JUMPS:
            return direct, False
        if m.startswith(_A64_CONDITIONAL_PREFIXES):
            return direct + fall, False
        return fall, False
    if m in _X86_RETURNS:
        return [], False
    if m == "jmp":
        return (direct, False) if target else ([], True)
    if m.startswith("j") or m in _X86_CONDITIONAL:
        return direct + fall, False
    return fall, False


def _lower(gap: int, amount: int, where: str, issues: dict[str, str]) -> int:
    """Move the stack pointer down by `amount`, recording a step past a page.

    Args:
        gap: Bytes the stack pointer lies below the lowest stack address
            touched so far.
        amount: Bytes it moves down; negative when it moves up.
        where: The instruction, as messages name it.
        issues: Messages found so far, by instruction; one is added here when
            the step leaves the stack pointer more than a page down.

    Returns:
        The gap after the move, at most STACK_PAGE and at least _GAP_FLOOR.
    """
    gap += amount
    if gap > STACK_PAGE:
        issues.setdefault(where, f"{where}: can leave the stack pointer {gap:,} bytes below the lowest "
                                 f"stack address touched so far, more than a page ({STACK_PAGE:,})")
        return STACK_PAGE
    return max(_GAP_FLOOR, gap)


def _apply(gap: int, effect: _Effect, where: str, issues: dict[str, str]) -> int:
    """Carry the gap across one instruction, recording any break of the rule.

    Args:
        gap: Bytes the stack pointer lies below the lowest stack address
            touched so far, before the instruction.
        effect: What the instruction does to the stack pointer and the stack.
        where: The instruction, as messages name it.
        issues: Messages found so far, by instruction; one is added here when
            the instruction breaks the rule.

    Returns:
        The gap after the instruction.
    """
    if effect.unfollowable:
        issues.setdefault(where, f"{where}: {effect.unfollowable}")
        # Counted as the widest gap allowed, so that what follows is judged
        # on its own.
        return STACK_PAGE
    gap = _lower(gap, effect.lower_before, where, issues)
    if effect.touch is not None:
        below = gap - effect.touch
        if below > STACK_PAGE:
            issues.setdefault(where, f"{where}: touches the stack {below:,} bytes below the lowest "
                                     f"address touched so far, more than a page ({STACK_PAGE:,})")
        gap = min(gap, effect.touch)
    return _lower(gap, effect.lower_after, where, issues)


def stack_issues(instructions: list[Instruction], entry: int, arch: str) -> list[str]:
    """Check a kernel's instructions against the stack rule.

    Args:
        instructions: The kernel's instructions in address order, from
            parse_disassembly.
        entry: The address the kernel is called at.
        arch: "arm64" or "x86_64".

    Returns:
        One message per instruction that breaks the rule, in address order;
        empty when the kernel keeps to it.
    """
    effect_of = _a64_effect if arch == _ARM64 else _x86_effect
    index = {i.address: n for n, i in enumerate(instructions)}
    effects = [effect_of(i) for i in instructions]
    # The widest gap seen on entry to each instruction; None where none reaches.
    gap_in: list[int | None] = [None] * len(instructions)
    # The widest gap at any indirect branch, which can reach every instruction.
    anywhere: int | None = None
    # Messages found so far, by the instruction they are about.
    issues: dict[str, str] = {}
    if entry not in index:
        return []
    gap_in[index[entry]] = 0
    work = [index[entry]]
    while work:
        n = work.pop()
        i = instructions[n]
        out = _apply(gap_in[n], effects[n], f"+0x{i.address - entry:x} `{i.text}`", issues)
        following = instructions[n + 1].address if n + 1 < len(instructions) else None
        targets, indirect = _successors(i, arch, following)
        reached = [index[t] for t in targets if t in index]
        if indirect and (anywhere is None or out > anywhere):
            anywhere = out
            reached = list(range(len(instructions)))
        for s in reached:
            joined = out if anywhere is None else max(out, anywhere)
            if gap_in[s] is None or joined > gap_in[s]:
                gap_in[s] = joined
                work.append(s)
    # Report in the order the instructions come in the kernel.
    return [issues[w] for w in sorted(issues, key=lambda w: int(w.split(" ", 1)[0], 0))]
