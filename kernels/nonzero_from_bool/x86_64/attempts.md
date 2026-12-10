# nonzero_from_bool attempts (x86_64)

Siblings (see [Families](../../README.md#families)): `nonzero_bool` (the same counting from 0). After a kept change, check whether it carries to each.

All runs on an Intel Core i5-14600KF (Raptor Lake, performance core), Linux, locked, pinned to one performance core by the judge, at a load average of about 2.7 with the desktop running.

## 1. nonzero_bool's kernel, with its index started at the fourth argument

- **Idea:** the x86-64 `nonzero_bool` kernel after its two attempts ([../../nonzero_bool/x86_64/attempts.md](../../nonzero_bool/x86_64/attempts.md)) keeps the index of a block's first element in `r11`, which also addresses the block's mask bytes, and the index of a group's first element in every lane of `ymm4`. `start` arrives in `rcx`. Start `r11` at `start` and move the mask pointer back by `start` on entry, so `[rdi + r11]` is still the block's first byte (the address wraps modulo 2^64, so a `start` larger than the pointer is fine); end the blocks at `start` plus the rounded-down `n`; broadcast `start` into `ymm4`; and add `start`, kept in the red zone, to the index of the one-element path. The loops are unchanged: no instruction is added to them.
- **check:** pass, 17,533 cases.
- **compare:** not run (first version, nothing to compare against).
- **Kept:** yes
- **Notes:** `judge run`: 2.81x [2.81 – 2.82] over the naive C overall (half selected 1.82x, few 4.33x), 20.7x over NumPy. At 1,048,576: 142.1 µs half selected and 37.0 µs few, against `nonzero_bool`'s 142.1 µs and 36.0 µs taken in the same minutes. With its output 16 bytes behind its input it is level overall (0.98x), as `nonzero_bool` is (1.03x); the one row below that, 0.69x at 4,096 half selected, is 390 ns against 270 ns, where `nonzero_bool`'s run showed 258 ns against 273 ns. The naive C adds `start` to every index it stores and is as fast as `nonzero_bool`'s (218 µs against 222 µs at a million, half selected). The kernel was made for the binding, which runs it on pieces of a mask with no second pass over the indices: [docs/nonzero-from-design.md](../../../docs/nonzero-from-design.md). From Python, `np.nonzero` on a million bytes went from 186 µs to 155 µs with half True and from 57.4 µs to 48.9 µs with 5%.
