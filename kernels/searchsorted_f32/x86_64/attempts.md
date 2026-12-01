# searchsorted_f32 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro, where its assembly is ([its log](../arm64/attempts.md)). The one attempt is the C itself.

## 1. The naive C: one search at a time

- **Idea:** `naive.c`, a binary search per needle with NumPy's ordering of floats, as the float64 kernel's reference.
- **check:** not run on x86-64 here; the C passes `judge check` on ARM64 (226,574 cases), and the Linux CI job runs `delivery check`, which calls it through the binding
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure. The x86-64 assembly of `searchsorted_f64` (positions kept in `out`, `vgatherqpd` four searches at a time) is the obvious starting point, with eight searches to a `vgatherdps` and 32-bit positions.
