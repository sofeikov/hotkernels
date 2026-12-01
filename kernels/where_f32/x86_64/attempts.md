# where_f32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C, untimed.** The kernel was written on an Apple M1 Pro and no x86-64 machine was at hand. Nothing here is a measurement on x86-64.

## 1. The naive C

- **Idea:** ship the reference, which clang compiles with the judge's flags for the x86-64-v3 level, until assembly is written and timed on this architecture. The `where_f64` kernel here ([its log](../../where_f64/x86_64/attempts.md)) is the place to start: the same select at the 4-byte width, one condition byte spread over each 32-bit lane (`vpmovzxbd` or a byte shuffle) and a blend, with that kernel's stores past the caches for large outputs.
- **check:** not run on x86-64. On ARM64 `uv run judge check where_f32 --unlocked` passes with the naive C alone
- **compare:** n/a: nothing to compare with, and no x86-64 machine to time it on
- **Kept:** yes
- **Notes:** the binding's conditions are the same on both architectures, so on x86-64 `np.where` on float32 is served by this C. Whether it is faster than NumPy there has not been measured.
