# fuse_add_v_div_mul_v_sub_v_s_s_f32 attempts (x86_64)

The kernel's spec is not on `main` yet, so the judge is run with `--unlocked`.

## 1. The loop `make_kernel.py` writes for the shape

- **Idea:** `add(V0,div(mul(V1,sub(V2,S0)),S1))` as 4 operations on two ymm registers (16 elements) per iteration, each rounding once, in the order of NumPy's passes; every load of an iteration before its store, every address the array's base plus one index. A remainder of 1 to 15 elements is one more block that ends exactly at the end of the arrays, and fewer than 16 elements are done one at a time. Written by `prototypes/lazy/make_kernel.py`, not by hand.
- **check:** pass
- **compare:** n/a (first version)
- **Kept:** yes
