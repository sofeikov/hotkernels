# nanmin_rows_f64 attempts (arm64)

Attempt 1 is the naive C. The attempts after it are assembly, on the Apple M1 Pro (macOS), native, with other jobs on the machine (other agents, CI runners): the load average is given with each figure. `judge check` runs with `--unlocked` throughout, because the spec and the naive C are new and not yet on `main`.

## 1. The naive C: eight lanes per row, then the sign of a zero

- **Idea:** every result but a zero has one bit pattern among the elements equal to it, so a row can be taken eight elements at a time, each lane keeping bottleneck's test, and the lanes combined by value; a zero result then takes the sign of the row's last zero, and a result of the starting infinity is kept only if the row holds a number.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** the reference the assembly is judged against.
