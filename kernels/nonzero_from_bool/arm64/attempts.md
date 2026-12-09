# nonzero_from_bool attempts (arm64)

Siblings (see [Families](../../README.md#families)): `nonzero_bool` (the same with a start index). After a kept change, check whether it carries to each.

All judge commands in this run were passed `--unlocked`, because the spec is not on `main` yet. Other sessions were running on the same machine throughout (load average about 57 during `run`).

## 1. nonzero_bool's kernel, with the first index taken from x3

- **Idea:** `nonzero_bool`'s ARM64 kernel after its nine attempts ([../../nonzero_bool/arm64/attempts.md](../../nonzero_bool/arm64/attempts.md)) keeps the index of the next mask byte in `x3`, sets it to 0 on entry and adds it to every index it writes. The fourth argument, `start`, arrives in `x3`. Drop the `mov x3, #0`, and start the index vector of the path for fewer than 64 bytes from `x3` (`dup v17.2d, x3` in place of `movi v17.2d, #0`). Nothing else changes.
- **check:** pass, 16,708 cases.
- **compare:** not run (first version, nothing to compare against).
- **Kept:** yes
- **Notes:** `judge run` at 1,048,576: 143.6 µs half selected and 46.7 µs few, against `nonzero_bool`'s 144.9 µs and 47.8 µs taken in the same few minutes; over the naive C 2.97x and 7.48x overall, over NumPy 15.3x and 32.3x. With its output 16 bytes behind its input it is level (1.00x overall). The naive C is about 15% slower than `nonzero_bool`'s (419 µs against 367 µs at a million): it adds `start` to every index it stores. The kernel was made for the binding, which runs it on pieces of a mask with no second pass over the indices: [docs/nonzero-from-design.md](../../../docs/nonzero-from-design.md).
