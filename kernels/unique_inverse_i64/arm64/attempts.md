# unique_inverse_i64 attempts (arm64)

All runs on an Apple M1 Pro (macOS, native), with `--unlocked`: the spec and naive C are new on this branch and not yet on `main`. Other agents were building and timing on the same machine throughout, at load averages of 9 to 18, so every figure is rough and the ratios are what to read.

What the naive C costs here (Apple clang, `-O3`): a load, a subtraction, a test, a load of the entry and a store per element, with no vector code: about 0.29 ns per element at 4,096 elements and 0.40 at a million.

## 1. The identity table in NEON, four lookups per step otherwise

- **Idea:** when every value of the range is present, the binding's table is 0, 1, 2 and on, and the inverse is `x - lo` itself. The kernel tests the table first (when `span <= n`, so the test costs at most a pass of `n`) and then needs no lookup: eight elements per step, `sub`, `cmhi` against `span` and `orn`, which turns an element outside the range into -1; the last step overlaps the one before. Otherwise four elements per step: the four differences tested together with `ccmp` and four entries loaded, and a step with one outside the range taken element by element with `csel` and `csinv`, as are the elements past the last step and arrays of fewer than eight.
- **check:** pass
- **compare:** n/a (first version). `run`: 1.54x over the naive C overall, 137x over NumPy. Load average 12.
- **Kept:** yes
- **Notes:** binary labels and ten classes, the identity path: 1.7x to 2.0x at 4,096 elements (575 ns), 1.6x to 1.9x at a million (212 to 263 µs, about 0.25 ns per element, the speed of a copy here); 70x to 131x over NumPy at a million. Seven of ten classes, the table with holes: 1.14x at 4,096 elements, 1.35x to 1.47x at a million. With the output 16 bytes behind the input the identity path is no slower (1.13x overall in that table, within noise).
