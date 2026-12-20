# fuse_sub_v_div_mul_s_v_add_s_sqrt_v_f32 attempts (x86_64)

The kernel's spec is not on `main` yet, so the judge is run with `--unlocked`.

## 1. The loop `make_kernel.py` writes for the shape

- **Idea:** `sub(V0,div(mul(S0,V1),add(S1,sqrt(V2))))` as 5 operations on two ymm registers (16 elements) per iteration, each rounding once, in the order of NumPy's passes; every load of an iteration before its store, every address the array's base plus one index. A remainder of 1 to 15 elements is one more block that ends exactly at the end of the arrays, and fewer than 16 elements are done one at a time. Written by `prototypes/lazy/make_kernel.py`, not by hand.
- **check:** pass
- **compare:** n/a (first version)
- **Kept:** yes
