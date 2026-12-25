# Runtime AVX-512 dispatch: design

This document describes runtime dispatch to `x86-64-v4` (AVX-512) kernels inside the existing Linux `x86-64-v3` wheel for issue [#637](https://github.com/sofeikov/hotkernels/issues/637). It covers CPU capability detection, frequency-throttling guardrails, wheel packaging, `judge` support, target kernel families, and a testing model that runs zero cloud VMs and stores zero cloud credentials in CI.

## Summary

- **Keep the `x86-64-v3` wheel unchanged.** Prebuilt Linux x86-64 wheels stay compatible with Haswell-class CPUs and newer. `x86-64-v3` (AVX2) remains the universal fallback.
- **Add runtime dispatch to `x86-64-v4` (AVX-512).** One shared C helper checks both CPUID bits and OS register-state saving at load time, then picks the highest safe tier.
- **Guard against legacy Intel throttling.** Older Intel CPUs that downclock under 512-bit code stay on `HK_ISA_AVX2` by default unless overridden with `HOTKERNELS_ISA=avx512`.
- **Target four high-payoff families.** Mask selection and indexing, bitpacked integer and `Bitmask` loops, clean-room inexact math ufuncs, and Stockham FFTs.
- **Keep CI free of cloud infrastructure.** GitHub Actions runs static checks and scope-gated QEMU user-mode correctness tests at no extra cost. Native tuning and release benchmarks run on Terraform-managed ephemeral GCP VMs created with a locked-down Compute-only service account (`hotkernels-tf@hotkernels-bench.iam.gserviceaccount.com`) and destroyed right after use. Design, infrastructure, and implementation land together in PR #671.

## Target ISA tiers and runtime detection

The Linux x86-64 runtime selects one of three instruction-set tiers:

| Tier | Baseline instructions | Optional extension | Purpose |
|---|---|---|---|
| `HK_ISA_AVX2` | `avx`, `avx2`, `fma`, `bmi1`, `bmi2`, `abm`/`lzcnt`, `movbe`, `popcnt` (`x86-64-v3`) | None | Universal fallback, unchanged from [x86-64-design.md](x86-64-design.md) |
| `HK_ISA_AVX512` | `HK_ISA_AVX2` plus `avx512f`, `avx512cd`, `avx512bw`, `avx512dq`, `avx512vl` (`x86-64-v4`) | None | 512-bit masks, math ufuncs, FFTs, bitpacked/bitmask loops |
| `HK_ISA_AVX512_VBMI2` | `HK_ISA_AVX512` | `avx512vbmi2` | Byte and 16-bit compress (`vpcompressb`, `vpcompressw`) for `compress_u8` and `compress_i16` |

### Shared capability helper

One C helper, `hk_x86_caps()`, runs once when `_binding` or `_fused` loads. It replaces separate `__builtin_cpu_supports` checks in `_bitmask.c` and `_bp256.c` so every module obeys the same tier and override rules.

`hk_x86_caps()` enables `HK_ISA_AVX512` only when all three checks pass:

1. `CPUID(eax=1)`: `ECX` bit 27 (`OSXSAVE`) is set. This confirms the OS allows `XGETBV`.
2. `XGETBV(ecx=0)`: `(eax & 0xE6) == 0xE6`. Bits 1 (`XMM`), 2 (`YMM`), 5 (`opmask k0..k7`), 6 (`ZMM_Hi256`), and 7 (`Hi16_ZMM`) must all be set so the OS saves and restores all AVX-512 state across context switches.
3. `CPUID(eax=7, ecx=0)`: `EBX` bits 16 (`AVX512F`), 17 (`AVX512DQ`), 28 (`AVX512CD`), 30 (`AVX512BW`), and 31 (`AVX512VL`) are all set. If `ECX` bit 6 (`AVX512VBMI2`) is also set, the helper upgrades the tier to `HK_ISA_AVX512_VBMI2`.

Concrete example: an Intel Core i5-14600KF fails `CPUID(7, 0).EBX` bit 16 and stays on `HK_ISA_AVX2`. An AMD EPYC Turin (Zen 5) or Intel Xeon Emerald Rapids passes all `v4` bits, `AVX512VBMI2`, and `XGETBV(0) & 0xE6 == 0xE6`, so it selects `HK_ISA_AVX512_VBMI2`.

### Frequency-throttling guardrails on older Intel cores

Older Intel microarchitectures lower core clock frequencies during heavy 512-bit execution. A short burst of AVX-512 code can slow nearby scalar or AVX2 code on the same core, which can negate the SIMD speedup in real Python programs.

AMD Zen 4/5 and Intel Sapphire Rapids and newer have minimal or zero 512-bit frequency drop. The default `auto` policy therefore applies a microarchitecture check inside `hk_x86_caps()`:

| Vendor | Default-enabled for AVX-512 | Kept on `HK_ISA_AVX2` by default |
|---|---|---|
| AMD (`AuthenticAMD`) | Family `>= 0x19` (Zen 4, Zen 5, and newer) | Older families (no AVX-512 hardware anyway) |
| Intel (`GenuineIntel`) | Family `0x06` server/client models from Sapphire Rapids onward (`0x8F`, `0xCF`, `0xAD`, `0xAE`, and newer verified models) | Skylake-X / Cascade Lake / Cooper Lake (`0x55`), Cannon Lake (`0x66`), Ice Lake (`0x6A`, `0x6C`, `0x7D`, `0x7E`), Tiger Lake (`0x8C`, `0x8D`), Rocket Lake (`0xA7`) |

When the guardrail keeps a capable CPU on `HK_ISA_AVX2`, `hotkernels.report()` prints the reason in its header.

### Manual override (`HOTKERNELS_ISA`)

The environment variable `HOTKERNELS_ISA` overrides the automatic choice when the process loads the extension:

- `auto` (default): select the highest tier that passes hardware, OS, and throttling checks.
- `avx2`: force `HK_ISA_AVX2` even on an AVX-512 CPU.
- `avx512`: force `HK_ISA_AVX512` (or `HK_ISA_AVX512_VBMI2` if present) on any CPU that passes hardware and OS checks, bypassing the Intel throttling list.

Concrete example: on a single Zen 5 or Emerald Rapids VM, running `HOTKERNELS_ISA=avx2 uv run delivery check` followed by `HOTKERNELS_ISA=avx512 uv run delivery check` verifies both code paths on the same machine.

## Packaging, symbol naming, and dispatch inside the `x86-64-v3` wheel

### Compiler flags stay at `x86-64-v3`

The wheel build in `hotkernels/pyproject.toml` and `hotkernels/meson.options` keeps `-Dkernel_cpu=x86-64-v3`. Never pass `-mavx512f` globally to `clang`. A global flag would let the auto-vectorizer emit AVX-512 instructions inside shared startup code, hook wrappers, or fallback paths, which would crash with `SIGILL` on AVX2-only hosts.

Only two kinds of code may contain AVX-512 instructions:

1. Hand-written assembly files under `kernels/<name>/x86_64_avx512/kernel.s`.
2. Explicitly marked C functions using `__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,bmi2,popcnt")))`.

### Directory layout and symbol renaming

Each AVX-512 kernel sits beside its AVX2 counterpart:

- `kernels/<name>/x86_64_avx512/kernel.s`
- `kernels/<name>/x86_64_avx512/attempts.md`

Inside `kernels/<name>/x86_64_avx512/kernel.s`, the exported symbol stays `<name>`. This lets `judge` compile, lint, check, and benchmark the variant with the existing `spec.py` and harness unchanged.

When `hotkernels/tools/generate.py` builds the `x86_64` kernel set (both for checkout builds and `meson dist` source distributions):

1. It scans every kernel directory for `x86_64_avx512/kernel.s`.
2. It copies the source to `sources/<name>_avx512.s` and renames its single exported symbol from `<name>` to `<name>_avx512` (see [Open issues](#open-issues) item 5 for rename mechanics).
3. It emits the prototype for `<name>_avx512` in `kernels.h`.
4. It records `"avx512": true` (and optional `"avx512_requires": ["avx512vbmi2"]` when the spec declares that extension) in `kernels.json`.

Concrete example: `kernels/compress_f32/x86_64_avx512/kernel.s` exports `compress_f32` for `judge`, and `generate.py` packages it into `_binding` as `compress_f32_avx512` alongside `compress_f32` from `x86_64/kernel.s`.

`generate.py`'s `write-fused` command applies the same step to `FUSED_INEXACT_MATH_KERNELS`. L1-tiled fused math expressions in `hotkernels._fused` then pick up AVX-512 math kernels automatically.

### Runtime dispatch in `_binding`

`_binding` holds a generated dispatch table of function pointers (`hk_fn_<name>`), one per kernel that has an `x86_64_avx512` variant. `PyInit__binding` populates every pointer once from `hk_x86_caps()` and `HOTKERNELS_ISA`:

- Each pointer resolves to `<name>_avx512` when the active tier satisfies that kernel's requirements.
- Otherwise it resolves to `<name>` (the `x86-64-v3` implementation).

Hooks call through the resolved pointer. Where a hook already binds a function pointer at `apply()` time, it stores the resolved target directly and avoids even an indirect call.

`hotkernels/src/hotkernels/report.py` and `hotkernels/src/hotkernels/templates/report.txt.j2` add the active x86-64 ISA tier to the report header, for example `x86-64-v4 (AVX-512)` or `x86-64-v3 (AVX2)`, along with any throttling-guardrail note or `HOTKERNELS_ISA` override.

### Function multiversioning in `_fused`

The C kernels in `hotkernels/src/hotkernels/_fused/_bitmask.c`, `_bp256_simd.h`, `_bp256.c`, and `_bitpacked.c` already separate `plain` and `avx2` code paths using target attributes. Each file gains a third implementation marked with:

```c
__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,bmi2,popcnt")))
```

`bm_has_avx2_popcnt()` and `bp256_have_simd()` switch to the shared `hk_x86_caps()` helper. One capability check and one `HOTKERNELS_ISA` setting then govern `_binding` and `_fused` together.

Concrete example: setting `HOTKERNELS_ISA=avx2` forces both `np.compress` in `_binding` and bitpacked comparisons in `_bitpacked.c` onto their AVX2 paths.

## Changes to the `judge`

The `judge` needs four small extensions to check and compare `x86_64_avx512` kernels without changing existing `x86_64` workflows:

1. **Variant selection (`judge/spec.py`, `judge/build.py`, `judge/check.py`, `judge/cli.py`).** Add `X86_64_AVX512 = "x86_64_avx512"` and an `--arch x86_64_avx512` option on `judge check`, `judge compare`, and `judge run`. Default stays `x86_64`.
2. **Static-only checking (`judge check --arch x86_64_avx512 --static-only`).** Run lint, GNU `as` ISA-level validation, symbol checks, ELF checks, and stack-probe checks without executing the binary. Any Linux x86-64 machine—including `ubuntu-latest` CI and the i5-14600KF—can run this check in seconds.
3. **Cross-tier comparison (`judge compare --arch x86_64_avx512 --against x86_64`).** Allow comparing the AVX-512 variant directly against the shipped `x86_64` (AVX2) kernel in addition to `--against HEAD`. A new AVX-512 kernel ships only when it reports `significantly faster` (95% CI above 1.0 and at least `1.02x` overall) over AVX2 on native hardware.
4. **Assembler ISA-level flag (`judge/build.py`).** Add `_X86_64_AVX512_LEVEL_FLAG`:

```text
-march=generic64+sse3+ssse3+sse4.1+sse4.2+popcnt+cx16+lahf_sahf+avx+avx2+bmi+bmi2+f16c+fma+lzcnt+movbe+avx512f+avx512cd+avx512bw+avx512dq+avx512vl+nommx+no87
```

Specs that require `avx512vbmi2` append `+avx512vbmi2` to the assembler check. As on `x86_64`, GNU `as` refuses any instruction outside the declared level.

### Calling-convention wrapper (`judge/c/abi_x86_64.s`)

Under the System V x86-64 ABI, `zmm0..zmm31` and `k0..k7` are caller-saved. The existing wrapper checks `XGETBV(ecx=1)` bit 2 (`0x4`, `AVX` YMM upper bits) to verify that the kernel ran `vzeroupper` before returning.

For AVX-512, update that test from `test r10d, 0x4` to `test r10d, 0x44` (`AVX` bit 2 and `ZMM_Hi256` bit 6). Any kernel that uses `zmm0..zmm15` must clear upper halves with `vzeroupper`. Bits 5 (`opmask`) and 7 (`Hi16_ZMM`) stay unchecked because `vzeroupper` does not clear them and legacy SSE callers incur no transition penalty from them.

### Selftest fixtures (`judge/fixtures/`)

Add three fixture variants for `x86_64_avx512`:

- A valid AVX-512 kernel that passes lint, level check, and `abi_x86_64.s`.
- A kernel that modifies a `zmm` register and omits `vzeroupper` (must fail the calling-convention check).
- A kernel that uses an instruction outside `x86-64-v4`, such as `avx512fp16` (must fail the assembler level check).

## Candidate kernel families and ship criteria

Work proceeds in payoff order matching [#637](https://github.com/sofeikov/hotkernels/issues/637):

| Order | Family | Target kernels / modules | Key AVX-512 instructions and advantage over AVX2 |
|---|---|---|---|
| 1 | Mask selection and indexing | `compress_f32`, `compress_f64`, `compress_u8`, `compress_i16`, `nonzero_bool`, `nonzero_2d_bool`, `maskfill_f64`, `maskfill_f32`, `where_f64`, `where_f32` | `vptestmb` directly into `k` registers; `vpcompressd` / `vpcompressq` (and `vpcompressb` / `vpcompressw` with `vbmi2`) replace shuffle lookup tables; masked stores `vmovupd [dst]{k1}, zmm` for `maskfill`; `vblendmpd` / `vblendmps` for `where` |
| 2 | Bitpacked integer and `Bitmask` | `_bitmask.c`, `_bp256_simd.h`, `_bp256.c`, `_bitpacked.c` | 64-byte pack/unpack in one `zmm` (`vptestmb` -> `kmovq`, `vmovdqu8 zmm{k1}{z}`); direct `k`-register comparisons (`vcmppd`, `vpcmpgtq`) eliminate `vpmovmskb` packing; 512-bit shifts and masks |
| 3 | Clean-room inexact math ufuncs | `exp`, `log`, `sin`, `cos`, `tanh`, `atan2` / `arctan2`, `pow`, `erf`, `erfc`, `expit` (`f64`, `f32`) | 8 `float64` or 16 `float32` lanes per `zmm`; 32 vector registers remove spills in polynomial loops; `vrndscale`, `vscalef`, `vgetexp`, and `vgetmant` simplify range reduction while preserving `<= 1 ULP` accuracy |
| 4 | Stockham FFTs | `fft_inexact_c128`, `fft_inexact_c64`, `fft_cols_inexact_c128`, `fft_smooth_inexact_c128` | 4 `complex128` or 8 `complex64` lanes per `zmm`; 32 registers keep radix-4 and radix-8 butterfly state in registers without spills (see [fft-design.md](fft-design.md)) |

### Ship criterion

Every kernel in `kernels/<name>/x86_64_avx512/` must meet both rules before it ships in the wheel:

1. `uv run judge check <name> --arch x86_64_avx512` passes natively on AVX-512 hardware.
2. `uv run judge compare <name> --arch x86_64_avx512 --against x86_64` reports `RESULT: significantly faster` (`>= 1.02x`, 95% confidence interval above `1.0`) natively on AVX-512 hardware.

A kernel that ties or loses to AVX2 does not ship an `x86_64_avx512` directory.

## Testing strategy, CI organization, and ephemeral GCP infrastructure

CI never provisions cloud VMs and never holds GCP credentials. Verification runs across four tiers instead:

| Tier | Where it runs | Extra cost | What it verifies | Timing allowed? |
|---|---|---|---|---|
| 1 | GitHub Actions `ubuntu-latest` | \$0 | Static assembly, lint, level, and stack checks on all AVX-512 `.s` files; full AVX2-only wheel checks (`delivery-linux`, `numpy-tests-linux`, guard pages, sanitizers, replay, `judge-linux`); scope-gated QEMU user-mode correctness on changed AVX-512 kernels and bitpacked/bitmask tests | No |
| 2 | Local AVX2-only host (`100.68.165.35`, Intel Core i5-14600KF) | \$0 | Native AVX2-only regression checks (`judge compare`, `delivery check`, `delivery time`) and zero-`SIGILL` proof on a modern CPU that has AVX-VNNI/GFNI and no AVX-512 | Yes (AVX2 only) |
| 3 | Ephemeral GCP VM (`infra/gcp-avx512/`, Terraform) | ~\$0.08–\$0.38/hr while running, \$0 idle | Native AVX-512 `judge check`, `judge compare --against x86_64`, `judge run`, `delivery check` under both `HOTKERNELS_ISA=avx512` and `avx2`, throttling-guardrail test on `intel_legacy` | Yes (native AVX-512) |
| 4 | Release verification (manual before tag) | ~\$0.20 per release | Wheels build on `ubuntu-latest` with `clang`; one ephemeral `terraform apply` runs native `delivery check`, `delivery time`, and `judge run`, records results, then runs `terraform destroy` | Yes (native AVX-512) |

### Tier 1: GitHub Actions (`ubuntu-latest`)

Three checks run on GitHub Actions with no cloud secrets:

1. **Static AVX-512 verification (every relevant PR):** `uv run judge check <kernel> --arch x86_64_avx512 --static-only` checks syntax, lint rules, GNU `as` ISA level, single-symbol export, ELF flags, `.note.GNU-stack`, and stack probing.
2. **Existing AVX2-only suite:** `delivery-linux`, `numpy-tests-linux`, `binding-guard-pages`, `binding-sanitize`, `replay-linux`, and `judge-linux` confirm that the wheel still builds with `-Dkernel_cpu=x86-64-v3` and runs cleanly without AVX-512.
3. **Scope-gated QEMU user-mode emulation:** `.github/scripts/ci-scope.sh` emits `avx512_tests=true` only when a PR touches `kernels/*/x86_64_avx512/`, dispatch plumbing (`_binding/`, `environment.py`, `generate.py`), or `_bitpacked.c`, `_bp256.c`, `_bp256_simd.h`, or `_bitmask.c`. That job installs `qemu-user` and runs under `qemu-x86_64 -cpu max`:
   - `judge check` on changed `x86_64_avx512` kernels (correctness only).
   - `pytest` on bitpacked and bitmask test files.
   - Targeted `delivery check` on operations hooked to AVX-512 kernels.

QEMU user-mode runs roughly 10x–30x slower than native hardware. Keep the emulated job scoped to changed AVX-512 surfaces, and never record timings taken under QEMU.

### Tier 3: Terraform-managed ephemeral GCP VM (`infra/gcp-avx512/`)

All cloud infrastructure lives in one self-contained directory so any benchmark box can be created and destroyed repeatably:

```text
infra/gcp-avx512/
  main.tf          # compute instance (GVNIC, Ubuntu 24.04), firewall rule, no VM service account
  variables.tf     # project_id, region, zone, profile, use_spot, max_run_duration_seconds, allowed_cidr
  outputs.tf       # instance name, zone, profile, machine type, external IP, ssh command
  startup.sh       # installs clang, binutils, gcc, git, curl, qemu-user, rsync, python3-dev, pkg-config, uv
  README.md        # apply, ssh, rsync thin-client workflow, destroy commands
```

State stays local and `.gitignore`d. A single-user ephemeral benchmark VM does not need a remote GCS state bucket.

Three machine profiles select the target CPU with `-var="profile=..."`:

| Profile | Machine type | CPU | Boot disk | Physical cores (`threads_per_core = 1`) | Typical Spot / On-demand | Use |
|---|---|---|---|---|---|---|
| `zen5` (default) | `c4d-standard-8` | AMD EPYC Turin (Zen 5) | `hyperdisk-balanced`, 50 GB | 4 | ~\$0.16 / ~\$0.37 per hr | Native 512-bit tuning, no throttling |
| `intel` | `c4-standard-8` | Intel Xeon Emerald / Granite Rapids | `hyperdisk-balanced`, 50 GB | 4 | ~\$0.16 / ~\$0.39 per hr | Native Intel 512-bit verification |
| `intel_legacy` | `n2-standard-4` (`min_cpu_platform = "Intel Cascade Lake"`) | Intel Cascade Lake | `pd-balanced`, 50 GB | 2 | ~\$0.08 / ~\$0.19 per hr | Throttling guardrail and `HOTKERNELS_ISA=avx512` override test |

`c4` and `c4d` require `hyperdisk-balanced` boot disks and use `nic_type = "GVNIC"` with `ubuntu-os-cloud/ubuntu-2404-lts-amd64`; legacy `pd-standard` and `pd-balanced` disks fail validation on those series. Setting `advanced_machine_features { threads_per_core = 1 }` disables SMT so `judge` pins to a dedicated physical core with no sibling-thread noise.

### GCP account setup and credentials

No personal Owner login or VM service account is used for Terraform runs.

1. **Dedicated project (`hotkernels-bench`).** Billing is linked, a **\$10/month budget alert** notifies on spend, and `compute.googleapis.com` is enabled.
2. **Hard project quotas.** `GPUS_ALL_REGIONS` is locked at `0`. `CPUS_ALL_REGIONS` is `32` (default; can be lowered to `8` with Quota Adjuster disabled to cap worst-case burn below ~\$0.40/hr).
3. **Locked-down deployer service account (`hotkernels-tf@hotkernels-bench.iam.gserviceaccount.com`).** Key stored outside the repo at `~/.config/hotkernels/bench-sa.json` (`chmod 600`) and passed via `GOOGLE_APPLICATION_CREDENTIALS`. It holds only three Compute roles:
   - `roles/compute.instanceAdmin.v1` (create, stop, and delete VMs and boot disks)
   - `roles/compute.networkUser` (attach VMs to the VPC subnet)
   - `roles/compute.securityAdmin` (manage the `/32` SSH firewall rule)
   Calls to unrelated APIs (verified with `gcloud services enable bigquery.googleapis.com`) return `403 PERMISSION_DENIED`.
4. **VM identity:** the `service_account` block is omitted on `google_compute_instance`, so the benchmark VM has **no attached service account** and zero GCP API permissions.
5. **CI credentials:** GitHub Actions receives zero GCP credentials and zero cloud secrets.

### Observed Zen 5 baseline (`c4d-standard-8`, `us-central1-a`)

A live Spot `c4d-standard-8` VM provisioned in 39 seconds and destroyed cleanly (`0` resources left in state):

- **CPU:** `AMD EPYC 9B45`, `4` physical cores (`threads_per_core = 1`), `48 KiB` L1d per core, `1 MiB` L2 per core, `32 MiB` shared L3.
- **SIMD flags:** full `x86-64-v4` (`avx512f`, `avx512dq`, `avx512cd`, `avx512bw`, `avx512vl`) plus `avx512_vbmi2`, `avx512vbmi`, `avx512ifma`, `avx512_bf16`, `avx512_vnni`, `avx512_bitalg`, `avx512_vpopcntdq`, `avx512_vp2intersect`, `avx_vnni`, `gfni`, `vaes`, `vpclmulqdq`.
- **Toolchain note:** Ubuntu 24.04 ships `clang 18.1.3` and GNU `as 2.42`. All assembly fixtures and all 16 C-shipped kernels passed `uv run judge selftest`; only `frame_u8 (correct)` failed because `clang 18.1.3`'s `-fstack-clash-protection` omits the final probe before `call memset@PLT` (leaving `rsp` 4,104 bytes below the last touched page). CI uses `ubuntu-26.04` / `clang 21`.
- **10-run repeatability (`uv run judge selftest --stability`, `argmax_f32`):**

| `n` | Fastest | Slowest | Spread |
|---:|---:|---:|---:|
| `16` | `7.1 ns` | `8.0 ns` | `12.4%` |
| `64` | `26.1 ns` | `33.1 ns` | `26.6%` |
| `256` | `128.1 ns` | `162.4 ns` | `26.8%` |
| `1,024` | `443.1 ns` | `445.2 ns` | `0.5%` |
| `4,096` | `1.6 us` | `1.6 us` | `3.9%` |
| `16,384` | `6.1 us` | `6.1 us` | `0.2%` |
| `65,536` | `24.0 us` | `24.0 us` | `0.1%` |
| `262,144` | `95.8 us` | `96.0 us` | `0.2%` |
| `1,048,576` | `383.7 us` | `386.6 us` | `0.8%` |
| `4,194,304` | `1.53 ms` | `1.54 ms` | `0.2%` |
| `16,777,216` | `6.13 ms` | `6.68 ms` | `8.9%` |

Medium and L2/L3-resident sizes (`1,024` to `4,194,304`, except `3.9%` at `4,096`) stayed between `0.1%` and `0.8%`. Tiny sizes (`16`–`256`) and DRAM-bound `16,777,216` (`64 MiB` > `32 MiB` L3) exceeded the `3.0%` target, confirming that `judge compare` multi-round confidence intervals should be used when judging AVX-512 edits at those ends.

### PR workflow for an AVX-512 kernel

1. Write the kernel in `kernels/<name>/x86_64_avx512/kernel.s`.
2. Iterate fast locally or on `100.68.165.35` with `--static-only` and optional `qemu-x86_64 -cpu max` correctness checks.
3. Run `terraform apply` in `infra/gcp-avx512/` to launch a `zen5` VM (about 60 seconds).
4. SSH in, clone the branch, and run:
   - `uv run judge check <name> --arch x86_64_avx512`
   - `uv run judge compare <name> --arch x86_64_avx512 --against x86_64`
   - `uv run judge run <name> --arch x86_64_avx512`
   - `HOTKERNELS_ISA=avx512 uv run delivery check` and `HOTKERNELS_ISA=avx2 uv run delivery check`
5. Record the native numbers in `attempts.md` and `docs/kernel-findings.md` (and `release-notes/upcoming/<PR>.<type>.md`).
6. Push the branch and run `terraform destroy` immediately so idle cloud cost returns to \$0.
7. PR CI runs Tier 1 checks (`--static-only`, AVX2 fallback suite, and scoped QEMU correctness) and goes green.

## Order of work

| Step | Work | Done when |
|---|---|---|
| 1 | This design document (`docs/avx512-design.md`) | Reviewed in PR #671 |
| 2 | `infra/gcp-avx512/` Terraform module and `startup.sh` | Done in PR #671: `c4d-standard-8` (AMD EPYC 9B45) provisioned, `judge selftest` + `--stability` measured, and VM destroyed (`0` resources left) |
| 3 | `judge` `x86_64_avx512` support, `--static-only`, `--against x86_64`, `abi_x86_64.s` `0x44` check, fixtures, and scoped QEMU CI job | `uv run judge selftest` passes on AVX2-only and AVX-512 hosts; CI runs static + QEMU checks |
| 4 | Shared `hk_x86_caps()`, `HOTKERNELS_ISA`, `generate.py` symbol renaming, `_binding` dispatch table, `_fused` dispatch switch, and `report()` header | Wheel builds at `x86-64-v3`, falls back on i5-14600KF, and dispatches on native AVX-512 hosts |
| 5 | AVX-512 kernels in payoff order: masks -> bitpacked/bitmask -> inexact math -> Stockham FFTs | Each shipped kernel passes `judge check` and beats `x86_64` by `>= 1.02x` natively |
| 6 | Update `docs/delivery-design.md`, `docs/kernel-findings.md`, `docs/release-design.md`, `docsite/`, and release checklist | `uv run delivery copies` and `uv run docsite build` pass; release workflow includes native AVX-512 check |

## What changed in the building

| Planned | Built | Why |
|---|---|---|
| Append `+avx512vbmi2` directly to GNU `as` `-march` | Map `avx512vbmi2` to `avx512_vbmi2` in `_GAS_AVX512_EXT_FLAGS` (`judge/build.py`) | GNU `as` spells the extension with an underscore (`avx512_vbmi2`); `spec.py` keeps the standard `"avx512vbmi2"` name |
| Symbol renaming decision open between `generate.py` and `objcopy` | Rewrite the single exported symbol in Python (`rename_exported_symbol()` in `hotkernels/tools/generate.py`) | Keeps `meson dist` source distributions inspectable with no `objcopy` step. Wave 0 fixes (`a57b8dac`) also allowed optional spaces around `-` in `.size` expressions (`\.\s*-\s*<name>`) and skipped duplicate untyped `(void)` prototypes for symbols that already receive a typed backing declaration (such as `atan2_inexact_f64_avx512`) |
| `HK_HAS_FUSED_DISPATCH` unguarded | Guard `hk_fused_init_dispatch()` with `HK_HAS_FUSED_DISPATCH` (`c5c0145c`) | Keeps the prototype `build_fused.py` build working without the package dispatch table |
| Run QEMU user-mode AVX-512 correctness tests in `ubuntu-latest` CI | Probe `qemu_supports_v4()` in `ci.yml` (`6affdc19`, `f0ac266e`) | Both Ubuntu 24.04 QEMU `8.2.2` (Zen 5 VM) and Ubuntu 26.04 QEMU `10.2.1` (`ubuntu-latest` CI) emit `TCG doesn't support requested feature: CPUID.07H:EBX.avx512*` and crash with `SIGILL` on `argmax_f32/x86_64_avx512`. CI now requires `--static-only` and runs `pytest` natively with `HOTKERNELS_ISA=avx512` to verify AVX2 fallback when TCG lacks `x86-64-v4` |
| Ubuntu 24.04 `clang 18.1.3` in `infra/gcp-avx512/startup.sh` | Install `clang-21` from `apt.llvm.org` (`cc7d1aad`) | Matches CI (`ubuntu-26.04` / `clang 21`); `frame_u8 (correct)` now passes `judge selftest` on `clang 21.1.8` |
| Ship `where_f64` and `where_f32` AVX-512 variants | Dropped both in `801b9075` | Each measured `1.017x` over AVX2 uncontended on Zen 5 (`[1.010 – 1.024]` and `[1.007 – 1.028]`), below the `1.02x` keep margin. Seventeen AVX-512 assembly kernels ship |
| Parallel test isolation in `test_avx512_dispatch.py` | Pass `exist_ok=True` in `test_write_fused_kernel_set_synthetic_avx512` (`97821dd2`) | Avoids collision when re-running against an existing temp directory |
| `var.profile` used directly in GCP resource names | Replace underscores with hyphens (`name_suffix = replace(var.profile, "_", "-")`) in `infra/gcp-avx512/main.tf` (`6b5684d5`) | GCP rejects underscores in instance and firewall names, blocking `profile=intel_legacy` |

### Cross-hardware verification results

- **macOS ARM64:** `delivery copies` passed, `judge selftest --no-speed` passed (including 4 new AVX-512 checks), and `pytest` passed (`1610 passed` + `13 passed` in `test_avx512_dispatch.py`).
- **Native AVX2-only (`100.68.165.35`, Intel Core i5-14600KF):** `judge selftest --no-speed` passed (static `x86_64_avx512` passed, `beyond_level` caught, runtime skipped cleanly), `delivery check` passed (`781,780` cases, `456,358` kernel took, `0` failed, zero `SIGILL`), `hotkernels.report()` reported `x86-64-v3 (AVX2)`, and `pytest` passed (`1610 passed`).
- **Native Zen 5 (`c4d-standard-8`, AMD EPYC 9B45, `clang 21.1.8`):** `frame_u8 (correct)` and `judge selftest --no-speed` passed (runtime `argmax_f32/x86_64_avx512` passed 29,727 cases; `no_vzeroupper` caught). `delivery check` passed under both `HOTKERNELS_ISA=avx512` (`781,780` cases, `0` failed, `86 of 106 kernels, x86-64-v4 (AVX-512 + VBMI2)`) and `HOTKERNELS_ISA=avx2` (`781,780` cases, `0` failed). All 17 shipped assembly kernels beat AVX2 by `1.153x` to `2.422x`. Bitmask/bitpacked C paths reached `15.41x` (`bitmask_where_f64_1M`) and `6.83x` (`bitmask_compress_f32_1M`).
- **Native Intel Emerald Rapids (`c4-standard-8`, `INTEL(R) XEON(R) PLATINUM 8581C`, family `6` model `207` / `0xCF`, 4 physical cores, `8 MiB` L2/core, `260 MiB` L3, `clang 21.1.8`):** `report()` selected `x86-64-v4 (AVX-512 + VBMI2)` under `auto`/`avx512` and `x86-64-v3 (AVX2)` under `avx2`. `delivery check` passed under both `HOTKERNELS_ISA=avx512` (`781,780` cases, `456,358` kernel took, `0` failed) and `HOTKERNELS_ISA=avx2` (`781,780` cases, `0` failed). All `17/17` shipped assembly kernels passed `judge check --arch x86_64_avx512`. On the 8 compared kernels, 7 beat AVX2 (`1.081x` to `1.904x`) and `fft_inexact_c128` regressed (`0.937x` `[0.913 – 0.962]` vs `1.214x` on Zen 5).
- **Native Legacy Intel Cascade Lake (`n2-standard-4`, `Intel(R) Xeon(R) CPU @ 2.80GHz`, family `6` model `85` / `0x55`, 2 physical cores, `avx512f/dq/cd/bw/vl`, no `avx512vbmi2`, `clang 21.1.8`):** Under `HOTKERNELS_ISA=auto`, `report()` stayed on `x86-64-v3 (AVX2)` with `throttled_intel=True` and the note `Intel model on 512-bit throttling denylist; kept on x86-64-v3 (set HOTKERNELS_ISA=avx512 to override)`. Under `HOTKERNELS_ISA=avx512`, `report()` switched to `x86-64-v4 (AVX-512)` (without `VBMI2`, keeping `vbmi2` kernels on AVX2) with `forced_override=True`. `delivery check` passed under both `HOTKERNELS_ISA=auto` and `HOTKERNELS_ISA=avx512` (`781,780` cases, `456,358` kernel took, `0` failed).

Full per-kernel Zen 5, Emerald Rapids, and Cascade Lake tables are in [kernel-findings.md](kernel-findings.md#runtime-avx-512-dispatch-x86-64-v4).

## Exit criterion

- `docs/avx512-design.md` is merged in `docs/`.
- Runtime AVX-512 dispatch ships cleanly inside the standard Linux `x86-64-v3` wheel (verified safe on AVX2-only hosts such as the i5-14600KF, and active on native AVX-512 hosts).
- `judge` and `delivery check` pass on both AVX2-only and native AVX-512 x86-64 machines, with native speedups recorded.
- Tier 1 CI passes with zero cloud VMs and zero cloud credentials.

## Out of scope

- AVX-512 on Windows or macOS.
- AVX10, APX, or AMX extensions.
- Splitting PyPI distribution into separate `x86-64-v3` and `x86-64-v4` wheels.
- Running cloud VMs from GitHub Actions on every PR.

## Open issues

1. **Cloud VM repeatability at 4–16 MB.** Measured on `c4d-standard-8` (`AMD EPYC 9B45`, `threads_per_core = 1`): `0.1%`–`0.8%` from `1,024` to `4,194,304` elements (`3.9%` at `4,096`), `12.4%`–`26.8%` at `16`–`256`, and `8.9%` at `16,777,216` (`64 MiB` > `32 MiB` L3). Still to verify: `intel` (`c4-standard-8`) and whether upgrading `startup.sh` to `clang 21` (or Ubuntu 26.04) resolves the `frame_u8` stack-probe listing difference.
2. **QEMU user-mode compatibility.** Verify on `ubuntu-latest` that `qemu-x86_64 -cpu max` handles `judge`'s `mmap`/`mprotect` guard pages and `XGETBV(ecx=1)` `XINUSE` check cleanly without false positives. If `XGETBV(1)` is unsupported under QEMU, the wrapper already skips the check when `CPUID(0xD, 1)` clears the `XGETBV1` bit.
3. **256-bit EVEX mid-tier on throttling Intel chips.** Skylake-X through Rocket Lake often sustain higher clocks with 256-bit EVEX (`vl`/`bw`/`dq`) than with 512-bit `zmm`. Decide after measuring `intel_legacy` whether a 256-bit EVEX path is worth the complexity over a binary `v3`/`v4` split.
4. **Masked loads and stores for array tails.** `vmovupd [p]{k1}` can handle leftover elements without a scalar tail or overlapping vector. Revisit open issue 3 of [x86-64-design.md](x86-64-design.md) against `judge`'s strict guard-page memory rule before using masked accesses past buffer ends.
5. **Symbol renaming mechanics in `generate.py`.** Decide between rewriting the single `.globl`/`.type`/`.size` directive of `sources/<name>_avx512.s` in Python (simple, inspectable sdist) versus post-processing the assembled `.o` file with `objcopy --redefine-sym` inside `meson.build` (avoids touching assembly text).
