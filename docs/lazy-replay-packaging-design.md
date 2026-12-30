# Shipping PEP 523 replay and loop IR in hotkernels

This design defines how to ship the PEP 523 frame replay engine, loop IR, and fused-kernel runner from `prototypes/lazy/` inside the `hotkernels` package ([issue 580](https://github.com/sofeikov/hotkernels/issues/580)). It enables users to run unmodified `import numpy as np` code with dispatch elimination, loop lowering, and expression fusion behind an explicit opt-in flag (`replay=True`).

The existing prototype already runs on CPython 3.12, 3.13, and 3.14 GIL builds across all 14 standard NumPy dtypes, with typed reductions, cross-code-object tape caching, and loop-aware IR (`OP_FUSED_ELEM`, `OP_FUSED_PROGRAM`, `OP_ROTATE`, and dependence-checked transforms). This document settles four decisions: the public API, build and wheel packaging, module boundaries with `prototypes/lazy/`, and the verification bar.

## Public API

Default behavior does not change. `hotkernels.install()` keeps `replay=False` and adds zero frame-evaluation overhead. Users opt in with one flag:

```python
import numpy as np
import hotkernels

hotkernels.install(replay=True)
# Unmodified NumPy code runs here; hot loops trace and replay in C.
print(hotkernels.report())
hotkernels.uninstall()
```

### `install`, `uninstall`, and `enabled`

- `hotkernels.install(inexact: bool = False, bottleneck: bool = True, replay: bool = False)` installs the standard NumPy and bottleneck hooks as before. When `replay=True`, it also calls `hotkernels.replay.enable()`. If this platform or Python build does not support replay, `install()` does not raise: it installs the standard hooks and records the reason in `report()`.
- `hotkernels.install(..., replay=False)` disables replay if `install()` had enabled it.
- `hotkernels.uninstall()` removes every hook and disables replay if `install()` had enabled it, restoring CPython's previous frame-evaluation function (`_PyInterpreterState_SetEvalFrameFunc` [[1]](#ref-1)).
- `hotkernels.enabled(inexact: bool = False, bottleneck: bool = True, replay: bool = False)` captures `(inexact, bottleneck, replay)` on entry and restores that exact state on exit.

### `hotkernels.replay` sub-API

Power users and diagnostics can call `hotkernels.replay` directly without touching internal modules:

| Function | Purpose |
|---|---|
| `supported() -> bool` | Return `True` when `_replay` is built and active for this Python build and processor (`environment.unsupported_reason()` is `None`). |
| `unsupported_reason() -> str \| None` | Return why replay is unavailable (processor, platform, Python, NumPy, or extension), or `None` when supported. |
| `enable(warmup: int = 2) -> bool` | Install the PEP 523 frame hook. Return `False` on unsupported builds or processors. |
| `disable() -> None` | Restore the previous frame-evaluation function. |
| `is_enabled() -> bool` | Return whether replay is active in this interpreter. |
| `clear() -> None` | Drop all cached tapes and code-object metadata. |
| `stats() -> dict[str, int]` | Return counters for traces, replays, fallbacks, and loop lowerings. |
| `loop_classes(code) -> list[str]` | Return loop classification details for a compiled code object. |
| `loop_transforms(code) -> list[str]` | Return applied loop-IR transforms for a compiled code object. |

For example, raising the warm-up threshold before timing a cold script looks like:

```python
import hotkernels

if hotkernels.replay.supported():
    hotkernels.replay.enable(warmup=4)
```

### `report()` integration

`Report` in `hotkernels/src/hotkernels/report.py` gains three defaulted fields so existing callers keep working:

- `replay: bool = False`: whether replay is currently active.
- `replay_unsupported: str | None = None`: reason replay could not be enabled when requested, or `None`.
- `replay_stats: dict[str, int] | None = None`: snapshot of `hotkernels.replay.stats()` when replay was requested and active, or `None`.

When `report.replay` or `report.replay_unsupported` is set, `report.txt.j2` prints a short `Replay:` block after the installation summary showing active status (or the reason it is inactive) and the key counters.

### Command line

`python -m hotkernels` adds `--replay`, parsed by hand in `hotkernels/src/hotkernels/__main__.py` to keep the package free of command-line dependencies:

```bash
python -m hotkernels --replay --report script.py
```

## Build, sdist, and wheel packaging

### Two extensions in `hotkernels`

Shipping replay adds two C extension modules alongside `_binding`:

1. **`hotkernels._fused`**: the fused-kernel runner (`_fused.c`, `_bitmask.c`, `_symbolic.c`, `_bitpacked.c`, `_bp256.c`, `_dict_rle.c`, `_decimal.c`, `_alp_spike.c`, and all 125 fused kernels for the target architecture). It exports the `exec_program_raw` capsule that `_replay` calls for `OP_FUSED_ELEM` and `OP_FUSED_PROGRAM`.
2. **`hotkernels._replay`**: the PEP 523 frame hook, tape cache, parser, kernel dispatcher, and tape VM (`_replay.c`, `_replay_parse.c`, `_replay_cache.c`, `_replay_kernels.c`, `_replay_exec.c`, `_replay_internal.h`).

### Precomputed `fused-kernel-set/<arch>/`

Today `prototypes/lazy/fuse.py` calls `build_fused.kernels()`, which imports `judge.spec` and scans `prototypes/lazy/kernels/*/spec.py`. Neither `judge` nor `prototypes/lazy/kernels/` exists in a built wheel.

To remove both runtime dependencies, `hotkernels/tools/generate.py` emits `fused-kernel-set/<arch>/` alongside `kernel-set/<arch>/` during checkout builds and during `meson dist` (for both `arm64` and `x86_64`):

- `_fused_kernels.h`: the `KERNELS[]` table and `KERNEL_COUNT` included by `_fused.c`.
- `fused_kernels.json`: precomputed metadata for every fused kernel (`name`, `index`, `vectors`, `scalars`, `reduces`, `dtype`, `non_temporal`, and its serialized expression pattern tree).
- `sources/<name>.s` or `sources/<name>.c`: each kernel's shipped source for that architecture, with the required `stddef.h` / `stdint.h` / `stdbool.h` headers prepended for C references.
- `assembly-sources.txt`, `c-sources.txt`, `c-flags.txt`: the flat source lists and compiler flags used by `hotkernels/meson.build`.

`hotkernels/meson.build` installs `fused_kernels.json` into the package directory, and the runtime reads it with `importlib.resources`. For example, a built wheel on Linux x86-64 finds all 125 fused kernel entries in `hotkernels/fused_kernels.json` without importing `judge` or probing NumPy at startup.

### Platform and Python version gates

All C compilation stays inside `if kernel_arch != ''` in `hotkernels/meson.build` (`arm64` on macOS and `x86_64` on Linux). No C language is declared on other platforms, so `other-platforms` builds continue to succeed without a compiler.

Inside `if kernel_arch != ''`:

- `_fused` compiles for every supported CPython version (`3.11`, `3.12`, `3.13`, `3.14`).
- `_replay` compiles only when `py.language_version()` is in `['3.12', '3.13', '3.14']` and `Py_GIL_DISABLED` is falsy. It compiles with `-I<py_include>/internal` and `-ffp-contract=off` so C floating-point loops keep NumPy's rounding.
- On CPython 3.11, free-threaded builds, and unsupported platforms, `_replay` is absent. `hotkernels.replay.supported()` returns `False`, and `hotkernels.install(replay=True)` installs the standard hooks cleanly and records why replay is inactive.

### Wheel builds and cache keys

- `[tool.uv] cache-keys` in `hotkernels/pyproject.toml` watches `../prototypes/lazy/kernels/*/spec.py`, `naive.c`, and `*/*/kernel.s`.
- `.github/workflows/release.yml` adds `prototypes/lazy/kernels/**` to its `paths:` filter so fused-kernel changes rebuild wheels.
- `[tool.cibuildwheel] test-command` runs `hotkernels.install(replay=True)` on every wheel: on CPython 3.12–3.14 it asserts `r.replay` is `True` and checks a small replayed NumPy loop against plain NumPy; on CPython 3.11 it asserts `r.replay` is `False` with `r.replay_unsupported` set and zero errors.

## Module boundaries

### Single source of truth

The canonical C sources move once from `prototypes/lazy/` into `hotkernels/src/hotkernels/`:

- `hotkernels/src/hotkernels/_fused/`: `_fused.c`, `_bitmask.{c,h}`, `_symbolic.{c,h}`, `_bitpacked.{c,h}`, `_bp256.{c,h}`, `_bp256_simd.h`, `_dict_rle.{c,h}`, `_decimal.{c,h}`, `_alp_spike.{c,h}`.
- `hotkernels/src/hotkernels/_replay/`: `_replay.c`, `_replay_parse.c`, `_replay_cache.c`, `_replay_kernels.c`, `_replay_exec.c`, `_replay_internal.h`.

The Python replay runtime (`replay.py`, loop IR, tracer, optimizer, dependence analysis, loop transforms, and an internal fusion planner that reads `fused_kernels.json`) ships inside `hotkernels/src/hotkernels/`. The planner replaces the single `shaperules.normalize_axes` call with a small standard-library helper, so `hotkernels/pyproject.toml` adds zero new runtime dependencies (staying on `jinja2>=3.1.6` and `numpy>=2.3`).

`prototypes/lazy/` keeps its development and benchmark tools (`programs/`, `make_kernel.py`, `view.py`, `kernels/`, `build_core.py`). Its `replay*.py`, `dependences.py`, and `loop_transforms.py` files re-export or delegate to `hotkernels` so existing tests and benchmark scripts keep working without duplicating code.

### Optional lazy-array interop

`hotkernels.replay` must never import `prototypes`. When a user passes a lazy array into a replayed function, `replay` uses duck-typed attributes or an optional hook registered by the lazy layer.

### Follow-up graduation

Shipping `hotkernels._core`, adding `shaperules` for symbolic unknown-length shapes, exposing `hotkernels.get_lazy()` and `hotkernels.fuse` as top-level APIs, and moving the documentation out of prototype framing belong to the follow-up graduation pull request. That keeps this change focused on unmodified `import numpy as np` replay and loop IR.

## Verification bar

Before shipping, the implementation pull request must pass all of these checks:

1. **Copies and docs:** `uv run delivery copies` and `uv run docsite build`.
2. **Delivery check:** `uv run delivery check` (exact hook parity and guard pages).
3. **NumPy test suite under replay:** `uv run delivery numpy-tests --replay`, setting `DELIVERY_REPLAY_HOTKERNELS=1` in `delivery/pytest_plugin.py` to call `hotkernels.install(replay=True)` and verifying zero outcome differences across NumPy's suite.
4. **Sanitizers:** `uv run delivery sanitize`, confirming `_fused` and `_replay` compile and run cleanly with `-Db_sanitize=address,undefined`.
5. **Coexistence tests:** `tests/test_hotkernels_replay.py` covers `install(replay=True)`, `uninstall()`, `enabled(replay=True)`, `report()`, `python -m hotkernels --replay`, debugger (`sys.settrace`), profiler (`sys.setprofile`), `sys.monitoring` (`hotkernels.profile()`), and simulated unsupported Python 3.11 fallback.
6. **Wheels and platforms:** `.github/workflows/release.yml` builds and smoke-tests the sdist, macOS ARM64 wheels (CPython 3.11–3.14), Linux x86-64 manylinux wheels (CPython 3.11–3.14), and the no-compiler `other-platforms` job.
7. **Native timings:** Corpus replay measurements recorded natively on ARM64 and x86-64 (never under emulation).

## Related work

PyTorch 2's TorchDynamo [[2]](#ref-2) uses PEP 523 frame evaluation and guard-based specialization to intercept Python bytecode. `hotkernels.replay` uses the same frame-evaluation API for zero-friction entry, but records flat NumPy call tapes and loop IR backed by AOT fused kernels rather than compiling Python bytecode graphs with a JIT.

## References

1. <a id="ref-1"></a>B. Cannon and D. Viehland. 2016. PEP 523 – Adding a frame evaluation API to CPython. Python Enhancement Proposals. <https://peps.python.org/pep-0523/>. Defines `_PyInterpreterState_SetEvalFrameFunc` and code-object extra storage used to intercept frame evaluation without modifying user code.
2. <a id="ref-2"></a>J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, et al. 2024. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '24)*, 929–947. <https://doi.org/10.1145/3620665.3640366>. TorchDynamo's PEP 523 interception and guard-based specialization; `hotkernels.replay` adopts the interception and guard model while executing flat tapes and AOT fused kernels.
