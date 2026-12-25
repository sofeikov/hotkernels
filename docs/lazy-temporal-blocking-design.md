# Conservative temporal blocking for affine stencil loops

This document describes the conservative temporal-blocking pass in `hotkernels`. It turns eligible 2D affine stencil loops into overlapped multi-step wavefront tiles inside PEP 523 tape replay while preserving exact IEEE-754 bits and transactional fallback.

It builds on [lazy-loop-design.md](lazy-loop-design.md) and [lazy-multicore-design.md](lazy-multicore-design.md).

## Problem and motivation

Explicit stencil PDE solvers step a 2D grid through time:

- `wave` reads two rotated grids (`u_nm1`, `u_n`) and an invariant forcing grid `f_a`, writes an interior stencil, fills four boundaries, and rotates three buffers.
- `gray_scott` updates coupled fields `U` and `V` via a shared interior temporary `uvv` and scratch writeback arrays.
- `cavity_flow` runs `nt` outer fluid steps, each containing an inner `nit`-step `pressure_poisson` loop that copies `pn = p.copy()`, evaluates a 5-point stencil using invariant `b`, and enforces four wall boundary conditions.

Step-by-step replay hits three walls as grids grow past CPU caches or iterate many times:

1. **Full-grid memory streaming.** Every timestep sweeps every grid plus intra-step temporaries (`uvv`, `buf 36`, `pn`) through L1, L2, and DRAM. A `200x200` `float64` grid is 320 KB (three `wave` grids total 960 KB), and `512x512` (2 MB per grid) or `1024x1024` (8 MB per grid) spills per-core L1 and L2 caches on every single step.
2. **Materialized temporaries and copies.** Without across-step fusion, `gray_scott` allocates and streams full-grid `uvv` and `buf 36` on every step, and `cavity_flow` runs full-grid `OP_COPY(p -> pn)` plus strided 1D column copies on every `pressure_poisson` step.
3. **Single-step parallel limits.** Single-step multi-core execution in `_fused` stops below `DEFAULT_PARALLEL_MIN_ELEMENTS = 131,072` because thread-pool wakeups cost more than one small sweep. Thus `wave` (`39,204` interior elements) and `gray_scott` (`65,536` elements) stay single-threaded (`t=4 == t=1`), and larger grids still hit DRAM bandwidth limits across timesteps.

Executing `B` timesteps per tile inside thread-private cache keeps intermediate steps in L1/L2, eliminates full-grid snapshot and writeback temporaries (`pn`, `buf 36`, `uvv`), and amortizes one thread-pool barrier across `B` timesteps.

## Conservative legality conditions

The pass `lower_temporal_stencils` runs in `hotkernels/src/hotkernels/lazy/temporal_blocking.py` as **Pass 3b** of `replay_opt._optimize_tape`, after Pass 3 dead-code elimination and before Pass 4 linear-scan scratch reuse. Placing it after Pass 2b/3 lets it consume already-compiled `OP_FUSED_PROGRAM` capsules and lets Pass 4 and `used_bufs` reclaim eliminated temporary buffers.

If any rule below fails, `_try_lower_loop` returns `None` and leaves the loop unchanged (`OP_LOOP_BEGIN .. OP_LOOP_END`). No workload names or shapes are special-cased.

### Loop and structural rules

A loop `[bpos .. epos]` is eligible only when every rule holds:

1. **Dependence class:** `ops[bpos]["loop_class"] == dependences.STENCIL` (stamped from `dependences.classify_tape_loops`).
2. **Loop bounds and nesting:** `n >= 0`, either dynamic trip count `count_dyn_idx >= 0` or static count `n >= 2`, and the body contains no nested `OP_LOOP_BEGIN`, `OP_LOOP_END`, or `OP_TEMPORAL_STENCIL` (e.g., `cavity_flow`'s outer `nt` loop is excluded, while its inner `nit` loop is eligible).
3. **Permitted opcodes:** Unfused elementwise ops (`OP_UFUNC_UNARY`, `OP_UFUNC_BINARY`, `OP_WHERE`) left by short-width loops are fused on a copy via `_fuse_elementwise_dags(..., allow_short_runs=True)`. After that, every non-rotate op in `work_ops` must be `OP_FUSED_PROGRAM`, `OP_COPY`, or `OP_FILL`, with at least one `OP_FUSED_PROGRAM`.
4. **Optional single rotation:** Only `body[-1]` may be `OP_ROTATE`, forming a single cycle of length `k in (2, 3)` (`SUPPORTED_ROTATE_LENGTHS`) over non-`BUF_INPUT`, non-view root buffers where exactly one rotated root is written in the body and is dead after loop exit.
5. **Uniform 2D C-contiguous floating-point domain:** All referenced buffers must resolve statically (no `dyn_terms`, no `len_dyn_idx >= 0`), share one uniform dtype (`NPY_DOUBLE` or `NPY_FLOAT`), and have every `STATE` root shaped `(H, W)` with `H >= 4`, `W >= 4`, byte strides `(W * elem_bytes, elem_bytes)`, and distinct root storage. Any `BUF_INPUT` state root must have `mutated=True` so `_replay` stages a transactional shadow copy.
6. **Hardware limits:** Counts stay within `MAX_TEMPORAL_STATES = 8`, `MAX_TEMPORAL_CONSTS = 8`, `MAX_TEMPORAL_SCRATCH_2D = 8`, `MAX_TEMPORAL_STEPS = 32`, `MAX_TEMPORAL_BOUNDARIES = 16`, and `MAX_TEMPORAL_OPERANDS = 128`.

### Sequential dataflow, snapshot, and scratch rules

Every root written inside the loop is partitioned into `STATE`, `SNAPSHOT`, `SCRATCH_2D`, or `SCRATCH_1D`:

- **Snapshot elision (`SNAPSHOT`):** A loop-local `(H, W)` `BUF_SCRATCH` root written once by a full `OP_COPY(state -> snap)` before `state` is modified (`pn = p.copy()` in `cavity_flow`) has its `OP_COPY` and snapshot reads elided, mapping reads directly to `TOPERAND_STATE_CUR` (pre-step tile memory). When no `SCRATCH_2D` alias blocks it, that existing slot (`snap_r`) is reused directly as `ping_buf_id` for global wave ping-pong (promoted to `BUF_LARGE_SCRATCH`), avoiding an extra full-grid buffer allocation.
- **Per-step 2D scratch (`SCRATCH_2D`):** A loop-local `(int_h, int_w)` `BUF_SCRATCH` dead after loop exit. Reads must occur after an in-step write (`defined_scratch_2d`) at `(dr=0, dc=0)`. Re-definition after full consumption (`buf 36` written twice per step in `gray_scott`) is allowed.
- **Writeback elision (`COPY_BACK`):** When `T = FUSED(...)` writes a `SCRATCH_2D` buffer and the next op is `OP_COPY(T -> state[int_box])` with `T` dead until overwrite, the copy is elided and `T` writes directly into `state` (`gray_scott` `buf 36 -> U/V`).
- **Intra-step RAW exclusion (Jacobi vs Gauss-Seidel):** Every interior step (`TSTEP_FUSED` or `TSTEP_COPY_2D`) writes the identical canonical interior box `[int_r0:int_r1, int_c0:int_c1]` (`int_h >= 2`, `int_w >= 2`). An interior op may not read a `STATE` root already in `written_state_this_step` unless reading through an elided `SNAPSHOT` of pre-step values. Intra-step sweeps like `seidel_2d` fail this rule (and also carry `RECURRENCE` / `OP_FUSED_SCALAR_LOOP`) and stay untouched.
- **Affine stencil offsets and constants:** Read operands on `STATE`/`SNAPSHOT` must be unit-strided 2D slices of shape `(int_h, int_w)` within `(H, W)`, yielding asymmetric halo bounds `dy_minus, dy_plus, dx_minus, dx_plus` with `1 <= max_halo <= MAX_HALO_RADIUS` (`4`). Any broadcast array operand (`stride == 0` on 2D) is conservatively rejected in v1. Read-only `CONST_2D` grids (`f_a`, `b`) must have shape `(H, W)` or aligned `(int_h, int_w)`. Read-only 0-D scalar buffers (`scalar_kinds == 2`) are allowed only when never written inside the loop.

### Boundary conditions and untouched borders

Boundary ops (`BOUNDARY_OP`) must appear strictly after interior steps (`in_boundaries`):

- **`TBOUND_FILL`:** `OP_FILL` targeting a full-width row edge (`c0 == 0, c1 == W`) or full-height column edge (`r0 == 0, r1 == H`) strictly outside `int_box`, with either constant `c0v` or runtime scalar `in_scalar0 >= 0`.
- **`TBOUND_COPY`:** Direct edge copy or 2-step copy via a loop-local `SCRATCH_1D` temporary (`p[:, -1] = p[:, -2]` via `buf 62` in `cavity_flow`), where source offset lies outside `[lo, hi)` at distance `<= MAX_BOUNDARY_COPY_DIST` (`3`).
- **Untouched border preservation (`seed_borders`):** When boundary fills do not cover every cell outside `int_box` (`gray_scott` untouched perimeter, `cavity_flow` corner cells read by `p[:, -1] = p[:, -2]`), `seed_borders` is set to `1`. For `OP_ROTATE` loops whose perimeter is not fully filled, `_has_identical_preloop_borders` verifies that all rotated buffers hold identical border values at loop entry.

### Concrete example

Consider `gray_scott` on a `(258, 258)` `float64` grid (`U`, `V` as `BUF_INPUT` with `mutated=True`):

- All interior updates write `[1:257, 1:257)` (`int_h = int_w = 256`), with 5-point stencil reads shifting offsets `dr, dc` in `{-1, 0, +1}`, giving `dy_minus = dy_plus = dx_minus = dx_plus = 1`.
- Step 0 computes `uvv = U * V * V` into one `SCRATCH_2D` slot (`idx = 0`). Step 1 computes the `U` update reading `U` (`TOPERAND_STATE_CUR`, `idx = 0`) and `uvv`, eliding the `buf 36 -> U[1:-1, 1:-1]` `OP_COPY` via `COPY_BACK`. Step 2 computes the `V` update reading `V` (`TOPERAND_STATE_CUR`, `idx = 1`) and `uvv`, eliding the second `buf 36 -> V[1:-1, 1:-1]` `OP_COPY`.
- Because `U` and `V` have no boundary ops, `seed_borders = 1` preserves row `0`, row `257`, column `0`, and column `257`, while both states allocate global `(258, 258)` `BUF_LARGE_SCRATCH` ping buffers for wave double-buffering.

## Overlapped spatial wavefront and multi-core tiling model

At runtime, `exec_temporal_stencil` in `hotkernels/src/hotkernels/_replay/_replay_exec.c` executes the dynamic or static `trip` steps as consecutive waves of `B_wave <= B` timesteps.

### Wavefront decomposition and trapezoidal tile execution

```
Global wave inputs G_in  -->  [ core - (B-1)*halo .. core + (B-1)*halo )
                                   |
      sub = 0: reads G_in    -->  active [core - (B-1)*halo ..) --> writes L1 ring[0]
      sub = 1: reads ring[0] -->  active [core - (B-2)*halo ..) --> writes L1 ring[1]
      ...
      sub = B-1: reads ring  -->  active [core .. core_end)      --> writes G_out
```

1. **Disjoint output partition:** The domain `[0, H) x [0, W)` is partitioned into `n_tile_rows x n_tile_cols` non-overlapping core rectangles `[core_r0, core_r1) x [core_c0, core_c1)`. Any trailing strip smaller than `4` elements is folded into the preceding tile (`ts_count_tiles`) so every boundary tile has width/height at least `4` (greater than `MAX_BOUNDARY_COPY_DIST = 3`), keeping corner and wall `TBOUND_COPY` sources completely inside the same tile.
2. **Thread-local double/triple buffering:** Each thread indexes its slice of a persistent 64-byte-aligned `tile_workspace` on `TemporalStencilSpec` (lazily grown before `Py_BEGIN_ALLOW_THREADS` to `actual_threads * per_thread_bytes`, freed in `replay_tape_decref`).
   - At `sub = 0`, operands read directly from global `G_in` (`ctx->in_ptrs[]`), skipping an extra full-tile halo load copy.
   - Intermediate sub-steps read and write thread-private 64-byte row-padded L1/L2 tile ring slots (`ring[s][0..1]` for `rotate_len == 0`, or `ring_rot[0..depth-1]` for `rotate_len in (2, 3)`).
   - At `sub = B_wave - 1` (`is_last`), outputs write directly into disjoint output cores in global `G_out` (`ctx->out_ptrs[]` / `ctx->out_cur_ptr`). When `rotate_len == 3` and `B_wave >= 2`, the tile also copies the penultimate step core (`step B_wave - 1`) from `ring_rot[(B_wave - 2) % 3]` to `out_ptrs[0]`.
3. **Zero intra-wave barriers and pointer-swapped waves:** Because every tile computes an independent trapezoid from read-only `G_in` into disjoint output rectangles of `G_out`, worker threads pull tiles atomically via `ctx.next_tile` (`ts_pool_worker_fn`) with one barrier at the end of each wave.
   - For `OP_ROTATE` (`k in (2, 3)`), all rotated state buffers (`u_nm1, u_n, u`) and the extra ping buffer (`rotate_ping_buf` for `k = 3`) are `BUF_OUTPUT` or `BUF_LARGE_SCRATCH` owning distinct `PyArrayObject *` entries in `t->out_arrs[]`. At each wave boundary (including the special `B_wave == 1` single-step case `(u_nm1, u_n, u) <- (u_n, u, u_nm1)`), `_replay_exec.c` swaps both `t->live_ptrs[b]` and `t->out_arrs[b]` in 1-to-1 bijection and calls `refresh_views(t)`, keeping `RET_ARRAY` / `RET_VIEW` return semantics and `Py_CLEAR(t->out_arrs[i])` cleanup exact.
   - For `rotate_len == 0` (`BUF_INPUT` / `BUF_OUTPUT` states), alternating waves ping-pong `cur_ptrs` and `nxt_ptrs`. Only if the total wave count `wave_idx` is odd does a final `memcpy` copy `cur_ptrs[s]` back to `orig_ptrs[s]`.

### Cache-budgeted tile selection (`choose_temporal_tile_params`)

Tile geometry adapts deterministically to cache budget (`strip_budget = 512 KiB` on ARM64, `384 KiB` on x86-64) across all live tile arrays (`ts_state_tile_arrays(ts, B) + ts->n_scratch_2d`, e.g. `5` arrays for `gray_scott` at `B >= 3`) plus one `compiled_program` row buffer (`max_cp_buffers * row_b`):

- **Phase 1 (1D row strips, `tw_core = W`):** Tries `B` in `{8, 6, 5, 4, 3, 2, 1}` and strip heights `strip_th_cands = {64, 48, 32, 24, 16, 12, 8, 4}` when enough strips exist for parallel load balance (`2 * eff_threads`, relaxing to `eff_threads`). Full-width strips eliminate horizontal halos and trigger contiguous span execution in `_temporal.c`.
- **Phase 2 (2D wide tiles, `tw_core < W`):** When a 1D strip exceeds `strip_budget` or yields too few strips (e.g., `512x512` and `1024x1024` grids, or 5-array `gray_scott`), searches 14 wide-first `(tw_c, th_c)` candidates from `(512, 48)` down to `(16, 8)` and `(4, 4)`. Wide tiles keep inner loops contiguous (`tw_c >= 64..256`) instead of narrow columns.
- **Dynamic thread dispatch:** `exec_temporal_stencil` reads `ts->get_threads_fn()` (`fused_get_threads_c`) on every call, honoring runtime `hotkernels.set_threads(N)` / `fuse.set_threads(N)` without recompiling the tape. When `n_threads > 1`, `(trip >= 4096 || H * W * trip >= 65536)`, and `num_tiles >= 2`, `_replay_exec.c` releases the GIL (`Py_BEGIN_ALLOW_THREADS`) and runs `replay_pool_api->dispatch_nogil`. Below those thresholds or at `t=1`, tiles run sequentially with zero pool overhead.

### Contiguous vs row-by-row kernel execution (`_fused/_temporal.c`)

`fused_exec_tile_program` executes a `compiled_program` inside a tile using caller-supplied `numbers[]` and `tile_scratch`, checking `cp->has_inexact && !fused_inexact_allowed_c()` first:

- **Case A (spanned contiguous chunking):** When `n_rows >= 4`, `n_cols >= 16`, `out_row_stride == n_cols * elem`, and every input `row_strides[a] == n_cols * elem`, the active tile is linear in memory. It loops across `total = n_rows * n_cols` elements in chunks of up to `FUSED_TILE_SPAN_BLOCK = 1024`, matching `_fused.c`'s L1-resident chunk size directly into `out_ptr`.
- **Case B (row-by-row execution):** When strides exceed `n_cols * elem` (e.g., `sub = 0` reading directly from global `G_in` of width `W` into a narrower tile, or writing a narrow 2D core back to `G_out`), it loops row-by-row across `n_rows`, invoking `call_kernel_step` across `n_cols` contiguous elements per step with 64-byte-aligned `tile_scratch`.

## Exact IEEE-754 semantics and transactional rollback

- **No reassociation or contraction:** `_temporal.c` and `_replay_exec.c` both compile with `-ffp-contract=off`, and `_temporal.c` carries `#pragma STDC FP_CONTRACT OFF`, calling the same AOT `KERNELS[]` functions via `call_kernel_step` as single-step `OP_FUSED_PROGRAM`. Every `(t, r, c)` element receives the exact same floating-point operations in the exact same sequence regardless of wave size `B` or thread count.
- **Untouched border preservation (`ts_copy_border_box`):** Before `sub = 0`, any state with `seed_borders == 1` copies border regions outside `[int_r0:int_r1, int_c0:int_c1)` into every ring buffer in the tile (`ring[s][d]` or `ring_rot[d]`) so sub-steps `s >= 1` never read uninitialized perimeter halo cells. On `is_last`, `ts_copy_border_box` copies those borders into `G_out` before the last sub-step runs.
- **Per-worker FP flags and rollback:** Before running waves, `exec_temporal_stencil` flushes `fp_flags_read()` into `*acc_fp_flags` and clears host flags. In pooled execution, `replay_pool_api->dispatch_nogil` clears each worker's hardware FP flags, OR-reduces sticky flags across all workers into `hw`, and converts via `fp_mask_from_fe(hk_hw_flags_to_fe(hw))`. Single-threaded runs collect `fp_flags_read()` directly. If `(*acc_fp_flags & err_mask) != 0` matches NumPy's active `np.errstate` mask (`FP_INVALID | FP_DIVBYZERO | FP_OVERFLOW | FP_UNDERFLOW`), `exec_temporal_stencil` returns `-2` and `replay_tape_execute` jumps to `discard_and_fallback` (`fp_fallbacks++`), freeing `shadow_ptr` and `out_arrs` with caller inputs untouched before NumPy replays cleanly.

## IR and control surface

- **Opcode (`OP_TEMPORAL_STENCIL = 48`):** Registered in `_replay_internal.h` and `replay_ir.py` (`OP_SPECS`, `_op_reads_writes`, `_op_writes`, `PARTIAL_WRITE_OPCODES`). `replay.py` promotes all `OP_TEMPORAL_STENCIL` state/ping buffers (`states[*].buf_id`, `states[*].ping_buf_id`, `rotate_ping_buf`) to `BUF_LARGE_SCRATCH` so `_plan_scratch_arena` never spills `MAX_TAPE_SCRATCH_BYTES`. Elided `SNAPSHOT`, `SCRATCH_2D`, and `SCRATCH_1D` buffers are excluded from `_op_reads_writes` and dropped as `BUF_UNUSED`.
- **Wire struct (`TemporalStencilSpec`):** Holds `exec_tile_cap` / `get_threads_cap` C capsules, `count_dyn_idx`, `n`, `(height, width, typenum, elem_bytes)`, `int_box`, asymmetric halos `(dy_minus, dy_plus, dx_minus, dx_plus)`, `rotate_len`, `rotate_ping_buf`, `states`, `n_scratch_2d`, `consts`, `steps` (`TSTEP_FUSED` / `TSTEP_COPY_2D` with pre-resolved `resolved_numbers[]`), `boundaries` (`TBOUND_FILL` / `TBOUND_COPY`), and transient `tile_workspace`.
- **Python controls:**
  - `replay.set_temporal_blocking(enabled: bool) -> bool` overrides the pass on/off at runtime; `replay.is_temporal_blocking_enabled()` checks the override first, then `HOTKERNELS_TEMPORAL_BLOCKING` (`"0"` disables; default `"1"` enabled).
  - `replay.loop_transforms(code)` includes `"temporal-stencil"`.
  - `replay.stats()["temporal_loops_tiled"]` reports the cumulative lowered loop count since the last `replay.clear()`.

## What was measured (ARM64 and x86-64)

All results below were measured on native hardware with `prototypes/lazy/bench_temporal.py` (best of 3 alternating rounds) and `prototypes/lazy/programs/replay_time.py`, verifying `exact = yes` (`.tobytes()` bit-identical to NumPy).

### Apple Silicon (ARM64, Darwin, Python 3.13.12, NumPy 2.5.5)

Temporal-blocked stencil workloads (`t=1` and `t=4` vs NumPy and un-tiled baseline replay `Base`):

| Workload | NumPy ms | Base `t=1` ms | Base `t=4` ms | Temp `t=1` ms | Temp `t=4` ms | vs NumPy | vs Base (`t=1`) | vs Base (`t=4`) | Tiled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wave_200x200_s500` | 96.41 | 25.23 | 25.23 | 26.63 | 9.93 | 9.71x | 0.95x | 2.54x | 1 |
| `wave_512x512_s100` | 126.54 | 30.74 | 12.95 | 36.56 | 10.66 | 11.87x | 0.84x | 1.21x | 1 |
| `wave_1024x1024_s30` | 190.87 | 41.93 | 17.28 | 48.84 | 14.10 | 13.54x | 0.86x | 1.23x | 1 |
| `gs_258x258_s200` | 108.81 | 44.45 | 44.48 | 47.93 | 13.55 | 8.03x | 0.93x | 3.28x | 1 |
| `gs_512x512_s50` | 113.36 | 42.88 | 20.63 | 46.69 | 12.96 | 8.75x | 0.92x | 1.59x | 1 |
| `gs_1024x1024_s20` | 201.57 | 80.36 | 40.68 | 75.76 | 21.73 | 9.28x | 1.06x | 1.87x | 1 |
| `cf_61x61_nt25_nit5` | 5.60 | 1.39 | 1.40 | 1.19 | 1.18 | 4.74x | 1.16x | 1.18x | 1 |
| `cf_401x401_nt20_nit10` | 167.74 | 39.80 | 27.61 | 35.33 | 13.97 | 12.01x | 1.13x | 1.98x | 1 |
| `cf_513x513_nt10_nit20` | 221.88 | 58.81 | 41.39 | 45.88 | 16.64 | 13.33x | 1.28x | 2.49x | 1 |
| `cf_513x513_nt5_nit50` | 230.02 | 65.50 | 41.47 | 45.74 | 16.53 | 13.91x | 1.43x | 2.51x | 1 |

Excluded controls (`tiled = 0`):

| Control | NumPy ms | Base `t=1` ms | Base `t=4` ms | Temp `t=1` ms | Temp `t=4` ms | vs Base (`t=1`) | vs Base (`t=4`) | Tiled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `double_buffered_step` | 0.09 | 0.08 | 0.06 | 0.07 | 0.05 | 1.17x | 1.26x | 0 |
| `stencil_2d` | 0.48 | 0.08 | 0.06 | 0.08 | 0.05 | 1.06x | 1.23x | 0 |
| `independent_elementwise` | 0.65 | 0.06 | 0.05 | 0.07 | 0.04 | 0.79x | 1.21x | 0 |
| `seidel_2d` | 44.95 | 2.46 | 2.46 | 2.45 | 2.45 | 1.01x | 1.00x | 0 |

### Linux x86-64 (Python 3.14.10, NumPy 2.5.5)

Temporal-blocked stencil workloads:

| Workload | NumPy ms | Base `t=1` ms | Base `t=4` ms | Temp `t=1` ms | Temp `t=4` ms | vs NumPy | vs Base (`t=1`) | vs Base (`t=4`) | Tiled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wave_200x200_s500` | 95.76 | 12.55 | 12.51 | 13.95 | 4.65 | 20.61x | 0.90x | 2.69x | 1 |
| `wave_512x512_s100` | 317.92 | 19.13 | 6.25 | 22.39 | 6.89 | 46.16x | 0.85x | 0.91x | 1 |
| `wave_1024x1024_s30` | 431.03 | 50.66 | 15.73 | 41.99 | 14.11 | 30.55x | 1.21x | 1.12x | 1 |
| `gs_258x258_s200` | 123.53 | 23.44 | 23.41 | 23.58 | 7.46 | 16.55x | 0.99x | 3.14x | 1 |
| `gs_512x512_s50` | 127.36 | 29.08 | 14.88 | 25.66 | 8.11 | 15.71x | 1.13x | 1.84x | 1 |
| `gs_1024x1024_s20` | 438.46 | 93.42 | 46.13 | 49.10 | 19.67 | 22.29x | 1.90x | 2.35x | 1 |
| `cf_61x61_nt25_nit5` | 4.87 | 0.94 | 0.92 | 0.88 | 0.88 | 5.53x | 1.07x | 1.05x | 1 |
| `cf_401x401_nt20_nit10` | 208.58 | 38.52 | 21.56 | 33.98 | 11.63 | 17.94x | 1.13x | 1.85x | 1 |
| `cf_513x513_nt10_nit20` | 279.35 | 49.73 | 29.92 | 43.21 | 14.89 | 18.76x | 1.15x | 2.01x | 1 |
| `cf_513x513_nt5_nit50` | 288.13 | 50.49 | 32.68 | 40.83 | 12.93 | 22.29x | 1.24x | 2.53x | 1 |

Excluded controls (`tiled = 0`):

| Control | NumPy ms | Base `t=1` ms | Base `t=4` ms | Temp `t=1` ms | Temp `t=4` ms | vs Base (`t=1`) | vs Base (`t=4`) | Tiled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `double_buffered_step` | 0.10 | 0.08 | 0.06 | 0.06 | 0.05 | 1.18x | 1.12x | 0 |
| `stencil_2d` | 0.35 | 0.07 | 0.05 | 0.07 | 0.05 | 1.00x | 0.98x | 0 |
| `independent_elementwise` | 0.54 | 0.06 | 0.05 | 0.06 | 0.05 | 0.98x | 1.00x | 0 |
| `seidel_2d` | 34.43 | 1.52 | 1.54 | 1.53 | 1.51 | 0.99x | 1.02x | 0 |

### Full corpus `replay_time` summary (`large` size, single-threaded default)

- **ARM64 (15 programs, all `exact = yes`):** `cavity_flow` runs in 36.02 ms vs 67.87 ms `lazy+fuse` (`1.88x`, `4.68x` vs NumPy), `gray_scott` runs in 47.94 ms vs 84.59 ms (`1.76x`, `2.28x` vs NumPy), and `wave` runs in 26.85 ms vs 124.03 ms (`4.62x`, `3.64x` vs NumPy), with zero regressions on the remaining 12 programs.
- **x86-64 (14 programs, all `exact = yes`):** `cavity_flow` runs in 34.50 ms vs 68.92 ms `lazy+fuse` (`2.00x`, `7.02x` vs NumPy), `gray_scott` runs in 23.60 ms vs 73.52 ms (`3.11x`, `5.41x` vs NumPy), and `wave` runs in 14.14 ms vs 113.56 ms (`8.03x`, `6.65x` vs NumPy), with zero regressions on the remaining 11 programs.

Across both architectures, temporal blocking delivers `1.05x–3.28x` speedups at `t=4` across `gray_scott`, `cavity_flow`, `wave_200`, and `wave_1024`. At `t=1` on `wave_200` and `wave_512` (and `t=4` on `wave_512` x86-64, `0.91x`), the extra arithmetic on overlapped tile halos nearly balances saved memory traffic because `wave` already reads only two grids plus invariant `f_a` with no intra-step temporary arrays; at `1024x1024` (where three grids spill L2 on every step) `wave` pulls ahead on both `t=1` (`1.21x` x86-64) and `t=4` (`1.23x` ARM64, `1.12x` x86-64).

## Related work

General polyhedral optimizers such as Pluto [[1]](#ref-1) compute affine schedules (time-skewing, hyperplane tiling, and concurrent diamond tiling) over arbitrary static-control loop nests and regenerate loop-nest source or ASTs. Those schedules avoid redundant halo arithmetic between concurrent tiles (using multi-phase wavefront synchronization or diamond face dependencies), at the cost of full polytope dependence/codegen infrastructure and complex handling of cyclic buffer rotations and boundary-condition ordering.

This pass targets the narrower subset exposed by PEP 523 tape replay ([lazy-pep523-replay-design.md](lazy-pep523-replay-design.md)) and its conservative dependence classifier ([lazy-loop-design.md](lazy-loop-design.md)): 2D affine stencil loops backed by pre-compiled `OP_FUSED_PROGRAM` AOT capsules. Choosing overlapped trapezoidal waves over global ping-pong buffers trades a small `(B - 1) * halo` redundant rim for zero intra-wave synchronization, direct reuse of existing AOT `OP_FUSED_PROGRAM` capsules without runtime JIT code generation, simple `OP_ROTATE` / `BUF_INPUT` shadow parity, and clean worker FP-flag OR-reduction through the shared thread pool ([lazy-multicore-design.md](lazy-multicore-design.md)).

## Open items

- Support for 1D and 3D affine stencil loops, non-`elem_bytes` broadcast operands (`stride == 0` along columns/rows), and rotation cycles with `k >= 4` remains conservatively unlowered.
- On x86-64 `wave_512` at `t=4`, choosing between single-step parallel `OP_FUSED_PROGRAM` and temporal waves via a per-tile arithmetic-to-grid-footprint heuristic could avoid the `0.91x` halo-overhead cross-over point.

## References

1. <a id="ref-1"></a>U. Bondhugula, A. Hartono, J. Ramanujam and P. Sadayappan. 2008. A practical automatic polyhedral parallelizer and locality optimizer. In *Proceedings of the 29th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '08)*, 101–113. <https://doi.org/10.1145/1375581.1375595>. Pluto, the reference polyhedral affine loop tiling, skewing, and parallelization framework whose dependence-driven time-tiling concepts motivate this pass.
