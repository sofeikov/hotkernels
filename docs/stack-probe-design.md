# The stack rule: large frames are probed a page at a time

A kernel that keeps tables on the stack moves its stack pointer down by the whole frame and then writes into it. When the frame is larger than the guard page at the end of a thread's stack, the first write can land below the guard page, in whatever memory is mapped there, without a fault. This document adds a rule to the judge's lint that refuses such a kernel, and says how the kernels that broke it were changed. It resolves [issue 169](https://github.com/sofeikov/hotkernels/issues/169).

## Summary

- **The rule.** A kernel never leaves its stack pointer more than 4,096 bytes below the lowest stack address it has touched, and never touches the stack more than 4,096 bytes below it. The caller's stack pointer counts as touched. A frame larger than a page is therefore lowered a page at a time, with a load or store into each page before the next.
- **It is checked on the assembled object.** The judge disassembles the kernel and follows the stack pointer along every path from the entry, so macros and assembler constants are already expanded. A break fails `check` as `lint`, like a call or a reserved register.
- **It flagged four kernels on each architecture:** `bincount_u8`, `bincount_i16`, `bincount_i64` and `unique_counts_i64`. The ARM64 ones were fixed with the rule, with a store per page; the x86-64 ones afterwards, on the x86-64 machine, the same way ([#453](https://github.com/sofeikov/hotkernels/issues/453)).
- **A change a lint rule requires is kept without being faster.** It must pass `check`, and `compare --against HEAD` must not find it significantly slower. `compare` times against a `HEAD` that fails the new rule, with a warning.

## The problem

A thread's stack grows down towards a guard: a range of addresses that is never mapped, so that a stack that grows too far faults instead of running into the memory below. For a thread made with `pthread_create`, the guard is one page by default [[1]](#ref-1). Measured on the Apple M1 Pro with `pthread_attr_getguardsize`, the page and the default guard are both 16,384 bytes and the default stack 512 KB; on Linux on x86-64 a page is 4,096 bytes.

The guard works only if the stack is touched in order. A program that lowers its stack pointer by more than the guard and writes at the bottom of the new frame first never touches the guard: the stack pointer "jumps" over it [[2]](#ref-2), and the write lands in the mapping below, which may be another thread's stack or the heap. Qualys showed this to be exploitable in 2017, and recommended compiling with stack probes: one write into every 4 KB page as the stack is allocated, which is enough even when the guard is one page [[2]](#ref-2). GCC's `-fstack-clash-protection` does that for C: it allocates stack a page at a time and touches each page as it does, which "prevents allocations from jumping over any stack guard page" [[3]](#ref-3).

The kernels are hand-written assembly, so no compiler probes for them. Before this change, on ARM64:

| Kernel | Frame | Where the first store lands, below the caller's stack pointer |
|---|---|---|
| `bincount_i16`, `bincount_i64`, `unique_counts_i64` | 32,768 + 256 bytes for the pair tables, up to 32 KB for eight tables, up to 16 KB for four | Up to 33,024 bytes |
| `bincount_u8` | 4,096 + 16 bytes | 4,112 bytes |

The tables were cleared from the bottom up, so the first store was the deepest. A caller on a thread with less stack left than the frame could have that store pass over the guard. The judge could not see it: it calls kernels on a thread with plenty of stack. `docs/kernel-findings.md` listed it as something a caller must know.

## The rule

What the judge follows, at every instruction, is the gap: how many bytes the stack pointer lies below the lowest stack address the kernel has touched so far. It starts at zero: the caller's stack pointer counts as touched, as it is on x86-64, where `call` has just stored the return address there, and as a caller's frame is on ARM64.

| Instruction | Effect on the gap |
|---|---|
| Lowers the stack pointer by a constant (`sub sp, sp, #4096`; `sub rsp, 4096`; `push`; `stp ..., [sp, #-16]!`; `and rsp, -32`, taken as 31 bytes down) | Widens it by that much |
| Raises it by a constant | Narrows it by that much; it may go below zero |
| Raises it by an amount in a register (`add sp, sp, x9`) | Unchanged, which can only make the rule stricter |
| Loads or stores at the stack pointer plus a constant (`str xzr, [sp]`; `mov [rsp + 8], rax`; `pop`) | Narrowed to that offset, if the offset is below it |
| Loads or stores at the stack pointer plus a register | Unchanged: the address is somewhere in the frame |
| Anything else | Unchanged |

Where paths join, the widest gap is kept, and a loop is followed until the gaps stop changing. An indirect branch (`br x9`, `jmp r11`, both used for computed jumps into unrolled code) is taken to reach every instruction with its gap.

A kernel breaks the rule where:

- the gap can exceed **4,096 bytes** (`STACK_PAGE` in `judge/stack.py`);
- it touches the stack more than 4,096 bytes below the lowest address touched so far (an x86-64 store into the red zone below a stack pointer that is already a page down);
- it lowers the stack pointer by an amount held in a register, which the rule cannot bound; or
- it sets the stack pointer in any other way it cannot follow: `mov sp, x9`, `mov rsp, rbp`, `leave`, `enter`.

The first is the rule itself. The stack pointer, not only the stores, is held to it, because a signal delivered to the thread writes its frame just below the stack pointer.

**Why 4,096 bytes on both architectures.** The rule assumes the smallest guard either platform gives a thread: one page of 4 KB on Linux x86-64 [[1]](#ref-1). macOS on Apple Silicon has a guard of one 16 KB page, so the rule is four times stricter there than it need be. One figure keeps the rule and its fixes the same on both architectures, and a kernel probed every 4 KB is safe on any system whose guard is at least one 4 KB page. The cost of the extra probes is a store per page on a path that clears the page anyway.

**Why on the object, not the source.** The kernels use macros, `.set` constants and expressions such as `#(PAIR_TABLES >> 12), lsl #12`. Reading the source would mean writing an assembler. The judge assembles the kernel already and checks the object for symbols and writable data; the stack rule is one more check there, on `objdump -d` of the object: llvm-objdump on macOS, GNU objdump in Intel syntax on Linux. A break is reported with its offset from the kernel's symbol and the instruction as objdump prints it:

```
FAIL bincount_u8 (arm64): lint
  +0x1f0 `sub sp, sp, #0x10`: can leave the stack pointer 4,112 bytes below the lowest stack address touched so far, more than a page (4,096)
```

### What the rule does not see

- **Memory addressed through a copy of the stack pointer.** `mov x6, sp` and then `str q0, [x6]` is not counted as a touch, which can only make the rule stricter. But a kernel that copied the stack pointer, subtracted from the copy and stored below its stack pointer through it would not be caught. No kernel addresses the stack below its stack pointer except through the stack pointer itself (the x86-64 red zone), and the rule follows those.
- **C kernels.** The rule reads assembly kernels. A kernel that ships as C, such as the `argsort` kernels with their 112 KB of counts, gets whatever its compiler does: clang does not probe unless asked to. That is left to [Follow-ups](#follow-ups).
- **Code before the entry.** Only instructions reachable from the kernel's symbol are followed.

## How a kernel keeps it

A frame of at most a page needs nothing. A larger frame is lowered a page at a time, with a store into each page before the next is taken. On ARM64 the kernels use a macro:

```asm
.set STACK_PAGE_SHIFT, 12
.set STACK_PAGE, 1 << STACK_PAGE_SHIFT

// Lower the stack pointer by \pages pages, one at a time, storing into each
// page before the next is taken. \pages is at least 1, and is used up.
.macro PROBE pages
Lprobe\@:
    sub     sp, sp, #STACK_PAGE
    str     xzr, [sp]
    subs    \pages, \pages, #1
    b.ne    Lprobe\@
.endm
```

A frame whose size is known only at run time, such as tables of `bins` counters, is rounded up to whole pages first, since a final step by the remainder would be an amount in a register. The kernel restores the stack pointer by the rounded amount. Only the tables themselves are cleared, so the rounding costs stack, not time.

On x86-64 the same shape is `sub rsp, 4096`, `mov qword ptr [rsp], 0`, and a count down. `push` already touches what it allocates.

The judge's selftest has both shapes: a fixture that lowers its stack pointer by two pages and then stores (`unprobed_frame`, caught as `lint`), and one that lowers it by the same two pages in a probing loop (`probed_frame`, which must pass). It also runs the rule on short disassemblies of both architectures in both objdumps' spellings, so that the x86-64 reading is tried on a Mac and the ARM64 reading on Linux.

## Keeping a change a rule requires

The one rule in `AGENTS.md` keeps a kernel change only if `compare` finds it significantly faster. A probe never is: it adds work. So a change that a lint rule requires is kept when `check` passes and `compare --against HEAD` does not find it significantly slower. Approved for [issue 169](https://github.com/sofeikov/hotkernels/issues/169).

`compare` builds the version at `HEAD` to time against, and used to refuse when that version failed lint. A version committed before a rule existed fails it, and it is exactly the version such a change must be compared with. `compare` now times it all the same and says that it fails lint. Only the version being proposed is held to the rules.

## The kernels

| Kernel | ARM64, before | ARM64, after | x86-64, before | x86-64, after |
|---|---|---|---|---|
| `bincount_u8` | 4,096 + 16 bytes in two steps, no store between | A store into the page before the 16 bytes | 8,200 bytes in one step: flagged | Two probed pages, then 8 bytes |
| `bincount_i16`, `bincount_i64` | Pair tables 32,768 + 256 bytes, four and eight tables by an amount in a register | Pair tables in eight probed pages, then the 256 bytes of row totals; table frames rounded up to whole pages and probed | Second table 12,296 bytes and pair table 16,648 bytes in one step: flagged | Second table in three probed pages, then 8 bytes; pair table in four, then 264 bytes |
| `unique_counts_i64` | As `bincount_i64` | As `bincount_i64` | Second table 12,296 bytes in one step: flagged. The window's totals in the red zone, 64 bytes below a stack pointer that has not moved, pass | Second table as `bincount_i64`'s |

No other kernel, fixture or fused prototype kernel breaks the rule on either architecture. The x86-64 sources were first checked on the Mac by assembling them with clang for `x86_64-linux-gnu` and disassembling them with llvm-objdump in Intel syntax. On the x86-64 machine, with GNU `as` and GNU objdump, `judge check` flagged the same four kernels and passed the other 68.

On x86-64 each frame is lowered by a constant, so the kernels use a macro written out with `.rept` rather than a loop:

```asm
.set STACK_PAGE, 4096

.macro LOWER_STACK bytes
.rept (\bytes) / STACK_PAGE
    sub     rsp, STACK_PAGE
    mov     qword ptr [rsp], 0
.endr
.if (\bytes) % STACK_PAGE
    sub     rsp, (\bytes) % STACK_PAGE
.endif
.endm
```

GNU `as`, which the judge uses, and clang, which builds the Linux wheels, assemble it to the same instructions. On the Intel Core i5-14600KF, `compare --against HEAD` found no significant difference for `bincount_u8` (1.000x [1.000 – 1.001]), `bincount_i16` (1.000x [0.999 – 1.000]) and `unique_counts_i64` (1.000x [0.999 – 1.001]), and 1.001x [1.001 – 1.002] for `bincount_i64`, which is noise: two to four stores on paths that clear kilobytes of tables.

## Follow-ups

- **C kernels with large frames** ([#454](https://github.com/sofeikov/hotkernels/issues/454)). Build the C kernels with `-fstack-clash-protection` on Linux, in the judge and in the package, or find that the compiler already probes.

## References

Numbered in the order they are first cited. None has a DOI; each link is the publisher's own page, and what is cited was checked against it.

1. <a id="ref-1"></a>The Linux man-pages project. *pthread_attr_setguardsize(3)*, man-pages 6.19, 2025. <https://man7.org/linux/man-pages/man3/pthread_attr_setguardsize.3.html>. That a thread's stack ends in a guard area, that overflowing into it gives `SIGSEGV`, and that the default guard is one system page.
2. <a id="ref-2"></a>Qualys. 2017. *The Stack Clash*. Qualys Security Advisory. <https://www.qualys.com/2017/06/19/stack-clash/stack-clash.txt>. The attack: a stack pointer that jumps over the guard page, and the remedy of writing into every 4 KB page as the stack is allocated. Read it for how the clash is exploited and why one page of guard is enough once every page is touched.
3. <a id="ref-3"></a>Free Software Foundation. *Using the GNU Compiler Collection*, "Instrumentation Options": `-fstack-clash-protection`. <https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html>. What a compiler does for C, which this rule asks of hand-written assembly; it also notes that most targets do not support it fully.
