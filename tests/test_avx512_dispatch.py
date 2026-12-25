"""Tests for runtime AVX-512 dispatch plumbing, symbol renaming, and `report()` ISA tier."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hotkernels.environment import unsupported_reason

hk_report = importlib.import_module("hotkernels.report")

ROOT = Path(__file__).resolve().parent.parent
GENERATE_PY = ROOT / "hotkernels" / "tools" / "generate.py"
X86_CAPS_HEADER = ROOT / "hotkernels" / "src" / "hotkernels" / "_x86_caps.h"


def _load_generate_module():
    """Import `hotkernels/tools/generate.py` as a module."""
    spec = importlib.util.spec_from_file_location("hk_generate_test", GENERATE_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_rename_exported_symbol_basic_and_directives() -> None:
    """`rename_exported_symbol` updates `.globl`, `.hidden`, `.type`, label, and `.size`."""
    gen = _load_generate_module()
    src = textwrap.dedent(
        """\
            .text
            .globl compress_f32  # entry point
            .hidden compress_f32
            .type compress_f32, @function
            .p2align 4
        compress_f32:
            vptestmb k1, zmm0, zmm0
        .L_compress_f32_done:
            # comment mentioning compress_f32: stays untouched
            vzeroupper
            ret
            .size compress_f32, .-compress_f32
            .section .note.GNU-stack,"",@progbits
        """
    )
    out = gen.rename_exported_symbol(src, "compress_f32", "compress_f32_avx512")
    assert ".globl compress_f32_avx512  # entry point" in out
    assert ".hidden compress_f32_avx512" in out
    assert ".type compress_f32_avx512, @function" in out
    assert "\ncompress_f32_avx512:\n" in out
    assert ".size compress_f32_avx512, .-compress_f32_avx512" in out
    assert ".L_compress_f32_done:" in out
    assert "# comment mentioning compress_f32: stays untouched" in out


def test_rename_exported_symbol_without_size_directive() -> None:
    """Sources omitting `.size` (like `cos_inexact_f64`) rename cleanly."""
    gen = _load_generate_module()
    src = textwrap.dedent(
        """\
            .global cos_inexact_f64
            .type cos_inexact_f64, @function
        cos_inexact_f64:
            ret
        """
    )
    out = gen.rename_exported_symbol(src, "cos_inexact_f64", "cos_inexact_f64_avx512")
    assert ".global cos_inexact_f64_avx512" in out
    assert ".type cos_inexact_f64_avx512, @function" in out
    assert "\ncos_inexact_f64_avx512:\n" in out


def test_rename_exported_symbol_spaced_size_expr() -> None:
    """`.size` expressions written as `. - <name>` rename both occurrences."""
    gen = _load_generate_module()
    src = textwrap.dedent(
        """\
            .globl exp_inexact_f64
            .type exp_inexact_f64, @function
        exp_inexact_f64:
            ret
            .size exp_inexact_f64, . - exp_inexact_f64
        """
    )
    out = gen.rename_exported_symbol(src, "exp_inexact_f64", "exp_inexact_f64_avx512")
    assert ".size exp_inexact_f64_avx512, . - exp_inexact_f64_avx512" in out


@pytest.mark.parametrize(
    ("asm", "match"),
    [
        (".globl foo\n.globl bar\nfoo:\n    ret\n", "unexpected exported symbol"),
        (".globl foo\n.globl foo\nfoo:\n    ret\n", "multiple .globl"),
        (".globl foo\nfoo:\n    ret\nfoo:\n    ret\n", "multiple label definitions"),
        (".type foo, @function\nfoo:\n    ret\n", "expected exactly one .globl"),
        (".globl foo\nbar:\n    ret\n", "expected exactly one label definition"),
    ],
)
def test_rename_exported_symbol_rejects_bad_inputs(asm: str, match: str) -> None:
    """Unexpected extra symbols, duplicates, or missing definitions are rejected."""
    gen = _load_generate_module()
    with pytest.raises(ValueError, match=match):
        gen.rename_exported_symbol(asm, "foo", "foo_avx512")


def test_write_kernel_set_synthetic_avx512(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_write_kernel_set` packages `x86_64_avx512/kernel.s` with dispatch pointers and metadata."""
    gen = _load_generate_module()
    fake_kernels = tmp_path / "kernels"

    # Kernel 1: AVX2 only (no x86_64_avx512).
    k_plain = fake_kernels / "plain_f64"
    (k_plain / "x86_64").mkdir(parents=True)
    (k_plain / "spec.py").write_text(
        textwrap.dedent(
            """\
            import numpy as np
            from judge.spec import In, Kernel, Out, Size
            KERNEL = Kernel(
                name="plain_f64",
                args=[In("x", "f64"), Out("out", "f64"), Size("n")],
                returns="void",
                oracle=lambda x: x,
            )
            """
        )
    )
    (k_plain / "naive.c").write_text("void plain_f64(const double *x, double *out, size_t n) {}\n")
    (k_plain / "x86_64" / "kernel.s").write_text(".globl plain_f64\nplain_f64:\n    ret\n")

    # Kernel 2: AVX2 + AVX-512 (baseline v4).
    k_v4 = fake_kernels / "mask_f64"
    (k_v4 / "x86_64").mkdir(parents=True)
    (k_v4 / "x86_64_avx512").mkdir(parents=True)
    (k_v4 / "spec.py").write_text(
        textwrap.dedent(
            """\
            import numpy as np
            from judge.spec import In, Kernel, Out, Size
            KERNEL = Kernel(
                name="mask_f64",
                args=[In("x", "f64"), Out("out", "f64"), Size("n")],
                returns="void",
                oracle=lambda x: x,
            )
            """
        )
    )
    (k_v4 / "naive.c").write_text("void mask_f64(const double *x, double *out, size_t n) {}\n")
    (k_v4 / "x86_64" / "kernel.s").write_text(".globl mask_f64\nmask_f64:\n    ret\n")
    (k_v4 / "x86_64_avx512" / "kernel.s").write_text(
        ".globl mask_f64\n.type mask_f64, @function\nmask_f64:\n    ret\n.size mask_f64, .-mask_f64\n"
    )

    # Kernel 3: AVX2 + AVX-512 requiring avx512vbmi2.
    k_vbmi2 = fake_kernels / "pack_u8"
    (k_vbmi2 / "x86_64").mkdir(parents=True)
    (k_vbmi2 / "x86_64_avx512").mkdir(parents=True)
    (k_vbmi2 / "spec.py").write_text(
        textwrap.dedent(
            """\
            import numpy as np
            from judge.spec import In, Kernel, Out, Size
            KERNEL = Kernel(
                name="pack_u8",
                args=[In("x", "u8"), Out("out", "u8"), Size("n")],
                returns="void",
                oracle=lambda x: x,
            )
            object.__setattr__(KERNEL, "avx512_requires", ("avx512vbmi2",))
            """
        )
    )
    (k_vbmi2 / "naive.c").write_text("void pack_u8(const uint8_t *x, uint8_t *out, size_t n) {}\n")
    (k_vbmi2 / "x86_64" / "kernel.s").write_text(".globl pack_u8\npack_u8:\n    ret\n")
    (k_vbmi2 / "x86_64_avx512" / "kernel.s").write_text(
        ".globl pack_u8\n.type pack_u8, @function\npack_u8:\n    ret\n.size pack_u8, .-pack_u8\n"
    )

    monkeypatch.setattr(gen, "KERNELS_DIR", fake_kernels)
    out_dir = tmp_path / "out_x86_64"
    gen._write_kernel_set(out_dir, "x86_64")

    asm_list = (out_dir / "assembly-sources.txt").read_text().splitlines()
    assert "plain_f64.s" in asm_list
    assert "mask_f64.s" in asm_list and "mask_f64_avx512.s" in asm_list
    assert "pack_u8.s" in asm_list and "pack_u8_avx512.s" in asm_list
    assert ".globl mask_f64_avx512" in (out_dir / "sources" / "mask_f64_avx512.s").read_text()
    assert ".globl pack_u8_avx512" in (out_dir / "sources" / "pack_u8_avx512.s").read_text()

    table = json.loads((out_dir / "kernels.json").read_text())
    assert "avx512" not in table["plain_f64"]
    assert table["mask_f64"]["avx512"] is True
    assert "avx512_requires" not in table["mask_f64"]
    assert table["pack_u8"]["avx512"] is True
    assert table["pack_u8"]["avx512_requires"] == ["avx512vbmi2"]

    header = (out_dir / "kernels.h").read_text()
    assert "#define hk_fn_plain_f64 plain_f64" in header
    assert "extern hk_fn_type_mask_f64 hk_fn_mask_f64;" in header
    assert "hk_fn_mask_f64 = (has_v4) ? mask_f64_avx512 : mask_f64;" in header
    assert "hk_fn_pack_u8 = (has_v4 && has_vbmi2) ? pack_u8_avx512 : pack_u8;" in header

    # ARM64 build ignores x86_64_avx512 completely.
    out_arm = tmp_path / "out_arm64"
    gen._write_kernel_set(out_arm, "arm64")
    arm_asm = (out_arm / "assembly-sources.txt").read_text().splitlines()
    assert not any("avx512" in item for item in arm_asm)


def test_write_fused_kernel_set_synthetic_avx512(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_write_fused_kernel_set` renames AVX-512 math kernels and emits wrapper dispatch."""
    gen = _load_generate_module()
    fake_kernels = tmp_path / "kernels"
    for math_name in gen.FUSED_INEXACT_MATH_KERNELS:
        src_dir = ROOT / "kernels" / math_name
        dst_dir = fake_kernels / math_name
        shutil.copytree(src_dir, dst_dir)
    # Add synthetic AVX-512 variants for one unary math kernel and wrapped binary kernels.
    for target in ("cos_inexact_f64", "pow_inexact_f64", "atan2_inexact_f64"):
        avx_dir = fake_kernels / target / "x86_64_avx512"
        avx_dir.mkdir(parents=True, exist_ok=True)
        avx_dir.joinpath("kernel.s").write_text(
            f".globl {target}\n.type {target}, @function\n{target}:\n    ret\n.size {target}, . - {target}\n"
        )
    monkeypatch.setattr(gen, "KERNELS_DIR", fake_kernels)
    out_dir = tmp_path / "fused_x86_64"
    gen._write_fused_kernel_set(out_dir, "x86_64")

    asm_list = (out_dir / "assembly-sources.txt").read_text().splitlines()
    assert "cos_inexact_f64_avx512.s" in asm_list
    assert "pow_inexact_f64_avx512.s" in asm_list
    assert "atan2_inexact_f64_avx512.s" in asm_list
    header = (out_dir / "_fused_kernels.h").read_text()
    assert "extern void cos_inexact_f64_avx512(void);" in header
    assert "extern void pow_inexact_f64_avx512(" in header
    assert "extern void atan2_inexact_f64_avx512(void);" not in header
    assert "extern void atan2_inexact_f64_avx512(" in header
    assert "fused_pow_vs_inexact_f64_avx512(" in header
    assert "fused_pow_sv_inexact_f64_avx512(" in header
    assert "fused_atan2_vs_inexact_f64_avx512(" in header
    assert "fused_atan2_sv_inexact_f64_avx512(" in header
    assert "static fused_kernel KERNELS[]" in header
    assert "hk_fused_init_dispatch(void)" in header


def test_x86_caps_header_eval_and_contract(tmp_path: Path) -> None:
    """Compile and execute `_x86_caps.h` against the exact shared C contract."""
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler available")

    harness = tmp_path / "caps_test.c"
    binary = tmp_path / "caps_test"
    harness.write_text(
        textwrap.dedent(
            """\
            #include <assert.h>
            #include <stdio.h>
            #include <string.h>
            #include "_x86_caps.h"

            int main(void) {
                assert(HK_ISA_SCALAR == 0);
                assert(HK_ISA_AVX2 == 1);
                assert(HK_ISA_AVX512 == 2);
                assert(HK_ISA_AVX512_VBMI2 == 3);

                const uint32_t osxsave = 1u << 27;
                const uint32_t avx2_ebx = (1u << 3) | (1u << 5) | (1u << 8);
                const uint32_t v4_ebx = avx2_ebx | (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
                const uint32_t vbmi2_ecx = 1u << 6;

                /* Missing OSXSAVE -> scalar even with full CPUID bits. */
                hk_x86_caps_info c = hk_x86_eval_caps(false, true, 0x1A, 0x02, 0, 0xE6, v4_ebx, vbmi2_ecx, "auto");
                assert(c.level == HK_ISA_SCALAR && c.hw_level == HK_ISA_SCALAR);

                /* XGETBV(0) missing AVX-512 bits -> AVX2 only. */
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0x06, v4_ebx, vbmi2_ecx, "auto");
                assert(c.level == HK_ISA_AVX2 && c.hw_level == HK_ISA_AVX2);
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0x66, v4_ebx, vbmi2_ecx, "auto");
                assert(c.level == HK_ISA_AVX2 && c.hw_level == HK_ISA_AVX2);
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0xA6, v4_ebx, vbmi2_ecx, "auto");
                assert(c.level == HK_ISA_AVX2 && c.hw_level == HK_ISA_AVX2);
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0xC6, v4_ebx, vbmi2_ecx, "auto");
                assert(c.level == HK_ISA_AVX2 && c.hw_level == HK_ISA_AVX2);

                /* AVX2-only Intel (i5-14600KF-like); HOTKERNELS_ISA=avx512 ignored safely. */
                c = hk_x86_eval_caps(true, false, 0x06, 0xB7, osxsave, 0x06, avx2_ebx, 0, "avx512");
                assert(c.level == HK_ISA_AVX2 && c.hw_level == HK_ISA_AVX2 && !c.forced_override);
                assert(c.note != NULL && strstr(c.note, "ignored") != NULL);

                /* AMD Zen 5: v4 + VBMI2 enabled by default, overridable to avx2. */
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0xE6, v4_ebx, vbmi2_ecx, NULL);
                assert(c.level == HK_ISA_AVX512_VBMI2 && c.hw_level == HK_ISA_AVX512_VBMI2);
                assert(!c.throttled_intel && !c.forced_override);
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0xE6, v4_ebx, 0, "auto");
                assert(c.level == HK_ISA_AVX512 && c.hw_level == HK_ISA_AVX512);
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0xE6, v4_ebx, vbmi2_ecx, "AVX2");
                assert(c.level == HK_ISA_AVX2 && c.hw_level == HK_ISA_AVX512_VBMI2 && c.forced_override);

                /* Intel Sapphire Rapids (0x8F) / Emerald Rapids (0xCF): enabled by default. */
                c = hk_x86_eval_caps(true, false, 0x06, 0x8F, osxsave, 0xE6, v4_ebx, vbmi2_ecx, "auto");
                assert(c.level == HK_ISA_AVX512_VBMI2 && !c.throttled_intel);
                c = hk_x86_eval_caps(true, false, 0x06, 0xCF, osxsave, 0xE6, v4_ebx, vbmi2_ecx, "auto");
                assert(c.level == HK_ISA_AVX512_VBMI2 && !c.throttled_intel);

                /* Intel legacy throttling denylist: kept on AVX2 unless forced. */
                const uint32_t throttled[] = {0x55u, 0x66u, 0x6Au, 0x6Cu, 0x7Du, 0x7Eu, 0x8Cu, 0x8Du, 0xA7u};
                for (size_t i = 0; i < sizeof(throttled) / sizeof(throttled[0]); i++) {
                    c = hk_x86_eval_caps(true, false, 0x06, throttled[i], osxsave, 0xE6, v4_ebx, vbmi2_ecx, "auto");
                    assert(c.throttled_intel && c.level == HK_ISA_AVX2 && c.hw_level == HK_ISA_AVX512_VBMI2);
                    assert(c.note != NULL && strstr(c.note, "throttling") != NULL);
                    c = hk_x86_eval_caps(true, false, 0x06, throttled[i], osxsave, 0xE6, v4_ebx, vbmi2_ecx, "avx512");
                    assert(c.throttled_intel && c.forced_override && c.level == HK_ISA_AVX512_VBMI2);
                }

                /* Unknown override stays on default with note. */
                c = hk_x86_eval_caps(false, true, 0x1A, 0x02, osxsave, 0xE6, v4_ebx, 0, "bogus");
                assert(c.level == HK_ISA_AVX512 && !c.forced_override && c.note != NULL);

                /* Public cached accessors compile and return consistent results. */
                const hk_x86_caps_info *live = hk_x86_caps();
                assert(live != NULL && live->label != NULL);
                assert(hk_x86_isa_level() == live->level);
                assert(hk_has_avx2() == (live->level >= HK_ISA_AVX2));
                assert(hk_has_avx512() == (live->level >= HK_ISA_AVX512));
                assert(hk_has_avx512_vbmi2() == (live->level >= HK_ISA_AVX512_VBMI2));
            #if !defined(__x86_64__)
                assert(live->level == HK_ISA_SCALAR);
            #endif
                return 0;
            }
            """
        )
    )
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{X86_CAPS_HEADER.parent}", str(harness), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_report_isa_header_formatting() -> None:
    """`report.render()` prints x86-64 ISA tier and note when set, and stays clean when absent."""
    base = hk_report.build(
        version="0.5.0",
        installed=True,
        unsupported=None,
        inexact=False,
        numpy_version="2.3.0",
        applied_hooks=frozenset(),
        taken={},
        passed={},
        problems=(),
    )
    first_arm = str(base).splitlines()[0]
    assert "x86-64" not in first_arm
    assert "ISA note:" not in str(base)

    v4 = hk_report.build(
        version="0.5.0",
        installed=True,
        unsupported=None,
        inexact=False,
        numpy_version="2.3.0",
        applied_hooks=frozenset(),
        taken={},
        passed={},
        problems=(),
        isa="x86-64-v4 (AVX-512 + VBMI2)",
    )
    assert "x86-64-v4 (AVX-512 + VBMI2)" in str(v4).splitlines()[0]
    assert "ISA note:" not in str(v4)

    throttled = hk_report.build(
        version="0.5.0",
        installed=True,
        unsupported=None,
        inexact=False,
        numpy_version="2.3.0",
        applied_hooks=frozenset(),
        taken={},
        passed={},
        problems=(),
        isa="x86-64-v3 (AVX2)",
        isa_note="Intel model on 512-bit throttling denylist; kept on x86-64-v3 (set HOTKERNELS_ISA=avx512 to override)",
    )
    lines = str(throttled).splitlines()
    assert "x86-64-v3 (AVX2)" in lines[0]
    assert lines[1].startswith("ISA note: Intel model on 512-bit throttling denylist")


@pytest.mark.skipif(unsupported_reason() is not None, reason="hotkernels does not install here")
def test_binding_isa_info_api() -> None:
    """`_binding.isa_info()` returns the expected schema on installed platforms."""
    from hotkernels import _binding

    info = _binding.isa_info()
    assert set(info) == {"arch", "level", "hw_level", "throttled_intel", "forced_override", "label", "note"}
    assert isinstance(info["level"], int)
    assert isinstance(info["hw_level"], int)
    assert isinstance(info["throttled_intel"], bool)
    assert isinstance(info["forced_override"], bool)
    assert isinstance(info["label"], str) and info["label"]
    assert isinstance(info["note"], str)
    if platform.machine() == "x86_64":
        env = dict(os.environ, HOTKERNELS_ISA="avx2")
        out = subprocess.check_output(
            [sys.executable, "-c", "import json; from hotkernels import _binding; print(json.dumps(_binding.isa_info()))"],
            env=env,
            text=True,
        )
        forced = json.loads(out)
        assert forced["level"] == 1
        assert forced["label"] == "x86-64-v3 (AVX2)"
        assert forced["forced_override"] is True
    else:
        assert info["arch"] == "arm64"
        assert info["level"] == 0
