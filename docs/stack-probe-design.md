# The stack rule: large frames are probed a page at a time

A kernel that keeps tables on the stack moves its stack pointer down by the whole frame and then writes into it. When the frame is larger than the guard page at the end of a thread's stack, the first write can land below the guard page, in whatever memory is mapped there, without a fault. This document adds a rule to the judge's lint that refuses such a kernel, and says how the kernels that broke it were changed. It resolves [issue 169](https://github.com/sofeikov/hotkernels/issues/169), [issue 454](https://github.com/sofeikov/hotkernels/issues/454) for the kernels that ship as C ([Kernels that ship as C](#kernels-that-ship-as-c)), and [issue 476](https://github.com/sofeikov/hotkernels/issues/476), which holds those kernels to the rule as well ([The rule on compiled C](#the-rule-on-compiled-c)).

## Summary

- **The rule.** A kernel never leaves its stack pointer more than 4,096 bytes below the lowest stack address it has touched, and never touches the stack more than 4,096 bytes below it. The caller's stack pointer counts as touched. A frame larger than a page is therefore lowered a page at a time, with a load or store into each page before the next.
- **It is checked on the assembled object.** The judge disassembles the kernel and follows the stack pointer along every path from the entry, so macros and assembler constants are already expanded. A break fails `check` as `lint`, like a call or a reserved register.
- **It flagged four kernels on each architecture:** `bincount_u8`, `bincount_i16`, `bincount_i64` and `unique_counts_i64`. The ARM64 ones were fixed with the rule, with a store per page; the x86-64 ones afterwards, on the x86-64 machine, the same way ([#453](https://github.com/sofeikov/hotkernels/issues/453)).
- **Kernels that ship as C are probed by their compiler.** Apple's clang calls `___chkstk_darwin` for a frame larger than a page without being asked; clang for Linux probes only with `-fstack-clash-protection`, which the judge and the package now pass on Linux. Of the C kernels only the `argsort` ones have such a frame, 112 KB of counts.
- **The rule reads compiled C too.** For a kernel that ships as C, the judge has the compiler print its assembly listing with the judge's flags and follows the stack pointer through that, as through a disassembled kernel. In the listing a jump table names the labels it can reach, and a call to `___chkstk_darwin` names its callee, so the rule follows both ([#476](https://github.com/sofeikov/hotkernels/issues/476)).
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
- **Functions the kernel calls.** Assembly kernels call nothing. Compiled C calls `memset`, `bzero`, `atan2` and the like; the rule follows what the call does to the kernel's own stack, but not the callee's frame: see [The rule on compiled C](#the-rule-on-compiled-c).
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

## Kernels that ship as C

A kernel with no assembly for an architecture ships its `naive.c`, compiled with the judge's flags, and the rule above never reads it. Of those kernels only the three `argsort` ones keep a frame larger than a page: their counts, `sizeof(radix_counts)`, 114,688 bytes, all in one frame of 115,088 bytes (115,200 for `argsort_f64`). The other C kernels have frames of at most 904 bytes (`nanstd_cols_f64` on x86-64). Whether that frame is probed depends on the compiler, so it was read from the compiled code on each system rather than assumed ([#454](https://github.com/sofeikov/hotkernels/issues/454)).

### macOS on Apple Silicon: already probed

Apple's clang (21.0.0, clang-2100.4.1.1) calls `___chkstk_darwin` before it lowers the stack pointer for a frame larger than a page. It does so in every build of the kernel: the judge's (`-O3 -mcpu=native -std=c11 -Wall`, disassembled from `naive.dylib`), the package's from a checkout (disassembled from the installed `_binding` extension, all three `argsort` kernels) and the wheel's (`-mcpu=apple-m1`). The prologue of `argsort_i64` in each:

```asm
stp     x29, x30, [sp, #0x50]           // after the callee-saved registers
add     x29, sp, #0x50
mov     w9, #0xc190                     // x9 = 0x1c190, the frame's size
movk    w9, #0x1, lsl #16
adrp    x16, <GOT>                      // the GOT entry of ___chkstk_darwin
ldr     x16, [x16]
blr     x16
sub     sp, sp, #0x1c, lsl #12          // 114,688 bytes
sub     sp, sp, #0x190
```

The library's bind table names the GOT entry `___chkstk_darwin`. Nothing asks for it: it is the compiler's default on Darwin. `-fno-stack-check` removes the call, and `-fstack-clash-protection` is ignored with a warning that the argument is unused.

What the call does was read from the running system with `lldb` (macOS 27.2, `libsystem_pthread.dylib`). It compares the stack pointer less `x9` with the bounds of the thread's stack, which it reads from thread-local storage, and returns at once when the whole frame lies inside them. Otherwise it loads from every 4 KB page down to the new bottom, so that the first page outside the stack, the guard, faults. Either way the frame cannot step over the guard: a frame inside the stack does not reach it, and one that would leave the stack is touched page by page. On a thread with room, which is every call the judge times, the call costs a few instructions and touches nothing.

macOS needs no change.

### Linux: probed only when asked

Clang for Linux lowers the frame in one step. Built for `x86_64-linux-gnu` with the judge's flags (`-O3 -march=native -std=c11 -Wall -fPIC`, here with `-march=x86-64-v3` on the Mac), `argsort_i64` begins `subq $115192, %rsp` after its six `push`es, and nothing touches the 28 pages in between before the counts are cleared from the bottom up.

With `-fstack-clash-protection` the same function begins:

```asm
pushq   %rbx                            # after the other five pushes
movq    %rsp, %r11
subq    $114688, %r11                   # where the probing stops: 28 pages down
.LBB0_1:
subq    $4096, %rsp                     # one page
movq    $0, (%rsp)                      # touch it
cmpq    %r11, %rsp
jne     .LBB0_1
subq    $504, %rsp                      # the rest of the frame, less than a page
```

Nothing else in the function changes: with the labels renumbered, the two compilations differ only in these lines. The other C kernels on x86-64 (`atan2_f64`, `nanmean_cols_f64`, `nanstd_cols_f64`, `nonzero_from_bool`) compile to the same instructions with and without the flag, since none has a frame larger than a page. GCC, which builds C where clang is not named, has the same flag with the same meaning [[3]](#ref-3).

### The fix: the flag, not a buffer of the caller's

There were two ways to have the Linux build probe:

- **(a) Compile C on Linux with `-fstack-clash-protection`,** in the judge and in the package together, so that the judge times the code the package ships.
- **(b) Move the counts off the stack** into memory the caller gives the kernel.

(b) is the larger change, for no gain in safety. The counts are a fixed 114,688 bytes whatever `n` is, and the kernel's only buffer, `out`, has room for `3n` words, declared in the spec as `capacity=Times(3)`. At the binding's smallest call, 256 elements on x86-64, that is 6 KB. Moving the counts there would need a capacity of `3n` words plus a constant, which the spec cannot express (`Times` is a whole multiple of `n` and nothing else), a change to the three locked `naive.c` and `spec.py` files, and a larger allocation in the binding (`sort_stable.c` allocates `STABLE_WORDS_PER_ELEMENT` words per element with `malloc`). The counts would move from the top of the thread's stack, which is in the cache from the call before, to fresh memory on every call.

(a) is one flag. It is in `judge/build.py`, where a new function `c_flags(arch, mach_o)` gives the flags C is compiled with on either system: ELF adds `-fPIC` and `-fstack-clash-protection`, Mach-O nothing. `C_FLAGS`, which the judge compiles every naive reference and its harness with, is `c_flags` for the machine running. The survey and the fused kernels of the lazy prototype read `C_FLAGS` too, and get the flag on Linux.

**The package's half.** The package compiles its C kernels with the flags of its kernel set's `c-flags.txt`, which `hotkernels/tools/generate.py` writes. It used to write the judge's `C_FLAGS` of the machine running it, with only the processor flag swapped for the set's architecture. A release's source distribution is made on the Mac and carries the sets of both architectures, so its x86-64 set would have had the Mac's flags, without the new one: the wheels for Linux would have shipped unprobed code that the judge had never built. `generate.py` now asks `c_flags` for the system the package is built on for each architecture (ARM64 on macOS, x86-64 on Linux, as `meson.build` has it), whichever system writes the set. The x86-64 set's flags are now `-O3 -march=native -std=c11 -Wall -fPIC -fstack-clash-protection`; `-fPIC` was missing from it before, and meson adds it to a static library on Linux anyway.

### What it costs

On Linux the probe adds 28 rounds of a subtraction, a store, a compare and a branch to every call of an `argsort` kernel: about 30 cycles if the stores go at one a cycle, and a few more if the 28 pages are not in the TLB. The pages are the top of the calling thread's stack, which the call before touched. The binding gives the kernels calls of 256 elements and more on x86-64.

As a stand-in, the same 28 stores were added to `argsort_i64` on the Apple M1 Pro, one byte at the top of each 4 KB of its counts before the sort, and the two versions were timed against each other on one array called over and over, the best of 15 rounds of 20 million elements' worth of calls each (load average about 6):

| Elements | Keys | Without the stores | With them | Ratio |
|---|---|---|---|---|
| 256 | values below 1,000 | 605 ns | 625 ns | 1.033 |
| 256 | the whole range | 2,468 ns | 2,531 ns | 1.025 |
| 4,096 | values below 1,000 | 5,180 ns | 5,176 ns | 0.999 |
| 4,096 | the whole range | 24,145 ns | 24,152 ns | 1.000 |
| 65,536 | values below 1,000 | 80,253 ns | 80,207 ns | 0.999 |
| 65,536 | the whole range | 397,571 ns | 401,282 ns | 1.009 |

The stores cost 20 to 60 ns a call, 2.5% to 3.3% at the binding's smallest calls, and nothing measurable from 4,096 elements (the 0.9% at 65,536 is within a single run's noise on a loaded machine). At 256 elements most of the 28 cache lines touched lie in tables the sort does not use, which is why it is more than 28 cycles. On x86-64 the pages are 4 KB, so the stores fall on 28 pages where on the M1 Pro's 16 KB pages they fall on 7, and the share of a call at 256 elements may be somewhat larger there. A few percent of the smallest calls is the price of a kernel that cannot write past a thread's stack; the kernel is 13x to 78x faster than NumPy's stable sort over the judge's sizes on the M1 Pro (README.md).

x86-64 was not timed: this was done on the Apple M1 Pro, and the flag changes nothing on macOS. CI's Linux jobs build the judge's and the package's C with it and run `judge check` and the package's tests.

## The rule on compiled C

A kernel that ships as C is held to the rule as an assembly kernel is: `judge check` follows its stack pointer from its entry and fails a break as `lint` ([#476](https://github.com/sofeikov/hotkernels/issues/476)). Before, the probes of the section above were read once, by hand, from the compiled code, and nothing would have noticed a change to the C flags that dropped them. The rule as it stood could not be run on compiled C: on the disassembly of `argsort_i64` built for Linux with the probe, it reported the correctly probed frame (`+0x14 sub rsp, 0x1000: can leave the stack pointer 4,100 bytes below the lowest stack address touched so far`), and on macOS it could not tell a call to `___chkstk_darwin` from any other. Its reading of compiled code was changed for both.

### What is read: the compiler's listing

The judge compiles `naive.c` once more, with its own flags and `-S`, and reads the assembly listing the compiler prints: the instructions it would assemble, with their labels, its data, and the names of what it calls. On x86-64 it adds `-masm=intel`, which changes how the listing is printed and nothing else, so that the listing reads as objdump prints a kernel there. The kernel's library is built from the C as before, and holds the same instructions: for `argsort_i64`, `argsort_f64` and `nanstd_cols_f64` on the Apple M1 Pro, the mnemonics of the listing and of the object's disassembly are the same, in the same order (1,001, 2,415 and 352 instructions).

The listing, not the object, because what the rule needs is in the listing by name and in the object only as bytes:

- **Jump tables.** A `switch` lowered to a jump table branches through a register. The rule took such a branch to reach every instruction with the gap it has there, and that includes the head of the probe loop, which a gap from inside the frame pushes past a page: the false failure above. In the listing a jump table is a run of data directives naming its targets, `.long .LBB0_83-.LJTI0_0` on x86-64 and `.byte (LBB0_5-LBB0_2)>>2` on ARM64. In a Mach-O object the second is a byte the assembler has already worked out, with no relocation to say that it stands for a code address. Finding the table and its length in an object means reading the code that indexes it, as a decompiler does [[4]](#ref-4), with a pattern for each compiler and architecture.
- **`___chkstk_darwin`.** In the object the call is `blr x16` after a load from a GOT entry, which only the object's relocations, or the library's bind table, name. In the listing it is `adrp x16, ___chkstk_darwin@GOTPAGE`, `ldr x16, [x16, ___chkstk_darwin@GOTPAGEOFF]`, `blr x16`.

### Indirect branches

In a listing an indirect branch reaches the code labels whose address the code takes: those named in data, which are the jump tables' targets, and those named as an operand of an instruction that is not a branch, such as `adr x23, LBB0_2` or `lea rax, [rip + .LBB0_5]`. It reaches them with the gap it has, as before. Compiled C without a computed `goto`, which no kernel uses, cannot branch through a register to any other place in its function; the other indirect branches of compiled code, a call or a tail call through a pointer, leave the function. A jump table is reached after the frame is set up, its targets lie in the body, and the probe loop is not among them.

Assembly kernels keep the stricter reading, an indirect branch reaching every instruction: they compute jumps into unrolled code from an offset, and no table names the targets.

### Calls

| Call | Effect |
|---|---|
| `___chkstk_darwin`, with a constant size in `x9` | Touches the stack a page at a time from the stack pointer down to the stack pointer less the size: its first touch is at most a page below the stack pointer, and after it the gap is at most the size below zero |
| `___chkstk_darwin`, with a size the rule cannot read | Breaks the rule |
| A function in the listing | Followed from its entry with the gap at the call |
| A function outside the listing (`memset`, `bzero`, `atan2`, `sqrt`, `__stack_chk_fail`) | Not followed |

The size in `x9` is read from the `mov` and `movk` that set it, in the same run of instructions before the call: `mov w9, #49552` and `movk w9, #1, lsl #16` give 115,088 bytes, the frame of `argsort_i64`, and the two `sub`s that follow lower the stack pointer by exactly that. On x86-64 a call stores its return address below the stack pointer, a touch, as `push` is; on ARM64 it stores nothing. The code after a call keeps the gap it had before the call: a callee can only touch the stack, which lowers the lowest address touched and so narrows the gap, so keeping it can only make the rule stricter.

**What `___chkstk_darwin` is taken to do.** Not what its code does on a thread with room. As [above](#macos-on-apple-silicon-already-probed), it returns at once when the frame lies inside the thread's stack, and otherwise loads from every 4 KB page down to the new bottom. Either way the frame cannot step over the guard: one inside the stack does not reach it, and one that would leave the stack is touched page by page. Counting the call as a touch of every page states that guarantee in the rule's terms.

**Why a callee outside is not followed.** Its code is not in the listing, and its frame is not the kernel's: `memset` and `atan2` are the system's, compiled with that system's protection. The kernel is held to its own part, the gap it has at the call. A function of the kernel's own that the compiler did not inline is in the listing and is followed; none of the current kernels has one.

### Where it runs

`judge check` of a kernel with no `kernel.s` for the machine's architecture builds the naive C as the kernel, as before, then compiles the listing and runs the rule on it from the kernel's symbol. A break fails `check` as `lint`, named by its line in the listing and the instruction as the compiler printed it, here the selftest's fixture compiled without its probe:

```
FAIL frame_u8 (arm64): lint
  line 15 of the compiler's listing `sub sp, sp, #8, lsl #12`: can leave the stack pointer 32,768 bytes below the lowest stack address touched so far, more than a page (4,096)
```

The listing is kept beside the kernel's other build files, at `.judge/build/<kernel>/listing.s`, for the line numbers. The flags are the judge's, `c_flags` in `judge/build.py`, and the package compiles its C kernels with the same ones ([The package's half](#the-fix-the-flag-not-a-buffer-of-the-callers)). A change that dropped the probe from them would fail `check` of every `argsort` kernel on the system it was dropped for.

### Checking it

The selftest has a fixture that ships as C, `frame_u8`: sixteen tables of 256 counters on the stack, 32 KB, and a `switch` on the low four bits of each element with a case for each value, which clang lowers to a jump table on both architectures. With the judge's flags it must pass `check`. Compiled again without the probe, with `-fno-stack-check` on macOS and without `-fstack-clash-protection` on Linux, it must be flagged. Every kernel that ships as C on the machine's architecture must pass the rule, the `argsort` ones among them; on Linux that runs in CI's `judge-linux` job. Synthetic listings of both architectures, in `judge/fixtures/listings/`, try the reading on either machine: a frame probed by `___chkstk_darwin` with a jump table inside it, a frame probed in a loop with a jump table after it, the same frames lowered in one step, a `___chkstk_darwin` whose size the rule cannot read, a call into a function of the listing that lowers two pages at once, and calls and a tail call to functions outside it. The loop with its jump table is also read as an assembly kernel's, with an indirect branch reaching every instruction, and must then be flagged: that is the false failure this reading removes.

### What it found

**ARM64, on the Apple M1 Pro** (Apple clang 21.0.0). The twelve kernels that ship as C there pass `judge check`, and the stack rule in the selftest. The three `argsort` kernels call `___chkstk_darwin` for 115,088 bytes (115,200 for `argsort_f64`) and then lower the stack pointer by exactly that; the others have frames of a page or less. Compiled with `-fno-stack-check`, each `argsort` kernel is flagged at `sub sp, sp, #28, lsl #12`, 114,688 bytes in one step. None of the twelve has a jump table on ARM64; the fixture's sixteen-way `switch` has one.

**x86-64.** Not run on Linux here: this was done on the Mac. The seven kernels that ship as C on x86-64 (the three `argsort` ones, `atan2_f64`, `nanmean_cols_f64`, `nanstd_cols_f64`, `nonzero_from_bool`) were compiled on the Mac by Apple's clang for `x86_64-linux-gnu`, with the judge's Linux flags and `-march=x86-64-v3` in place of `-march=native`, and their listings pass the rule. Each `argsort` kernel probes 28 pages in a loop and then dispatches through a jump table of five targets, which the rule now follows to those five and not to the loop. Without `-fstack-clash-protection` each is flagged at `sub rsp, 115192`. On Linux itself, with the runner's clang and `-march=native`, the rule runs in CI's `judge-linux` job: in the selftest on all seven, and in its `judge check` of `nanstd_cols_f64`.

### What it does not see

- **The package's build.** The judge reads the code it compiles itself. The package compiles the same C with the same flags, but on the machine that builds the wheel, and nothing reads that build's code.
- **Functions outside the listing,** as above.
- **A compiler other than clang.** The reading of listings knows clang's spellings: its jump tables, its call to `___chkstk_darwin`, its comments. The judge compiles C with clang on both systems.

## References

Numbered in the order they are first cited. Each link is the DOI where the work has one, and otherwise the publisher's own page; what is cited was checked against it.

1. <a id="ref-1"></a>The Linux man-pages project. *pthread_attr_setguardsize(3)*, man-pages 6.19, 2025. <https://man7.org/linux/man-pages/man3/pthread_attr_setguardsize.3.html>. That a thread's stack ends in a guard area, that overflowing into it gives `SIGSEGV`, and that the default guard is one system page.
2. <a id="ref-2"></a>Qualys. 2017. *The Stack Clash*. Qualys Security Advisory. <https://www.qualys.com/2017/06/19/stack-clash/stack-clash.txt>. The attack: a stack pointer that jumps over the guard page, and the remedy of writing into every 4 KB page as the stack is allocated. Read it for how the clash is exploited and why one page of guard is enough once every page is touched.
3. <a id="ref-3"></a>Free Software Foundation. *Using the GNU Compiler Collection*, "Instrumentation Options": `-fstack-clash-protection`. <https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html>. What a compiler does for C, which this rule asks of hand-written assembly; it also notes that most targets do not support it fully.
4. <a id="ref-4"></a>Cristina Cifuentes and Mike Van Emmerik. 2001. Recovery of jump table case statements from binary code. *Science of Computer Programming* 40(2–3), 171–188. <https://doi.org/10.1016/S0167-6423(01)00014-4>. How a decompiler finds a jump table and its bounds from the code that indexes it, for each pattern compilers emit: the work that reading the compiler's listing avoids. Read it to follow indirect branches in code with no listing.
