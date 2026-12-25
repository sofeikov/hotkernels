/* Runtime x86-64 ISA capability detection shared by `_binding` and `_fused`.
 *
 * Self-contained header (`static inline` only, zero cross-extension link
 * dependency). Compiles cleanly on both ARM64 and x86-64 with base
 * `-Dkernel_cpu=x86-64-v3` flags (never requires global `-mavx512f`).
 *
 * See docs/avx512-design.md.
 */
#ifndef HOTKERNELS_X86_CAPS_H
#define HOTKERNELS_X86_CAPS_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

typedef enum {
    HK_ISA_SCALAR = 0,
    HK_ISA_AVX2 = 1,
    HK_ISA_AVX512 = 2,
    HK_ISA_AVX512_VBMI2 = 3
} hk_isa_level;

typedef struct {
    hk_isa_level level;
    hk_isa_level hw_level;
    bool throttled_intel;
    bool forced_override;
    const char *label;
    const char *note;
} hk_x86_caps_info;

static inline char hk_x86_ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}

static inline bool hk_x86_ieq_ascii(const char *a, const char *b) {
    if (a == NULL || b == NULL) return false;
    while (*a != '\0' && *b != '\0') {
        if (hk_x86_ascii_lower(*a) != hk_x86_ascii_lower(*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static inline const char *hk_x86_isa_label(hk_isa_level level) {
    switch (level) {
    case HK_ISA_AVX512_VBMI2:
        return "x86-64-v4 (AVX-512 + VBMI2)";
    case HK_ISA_AVX512:
        return "x86-64-v4 (AVX-512)";
    case HK_ISA_AVX2:
        return "x86-64-v3 (AVX2)";
    default:
        return "scalar";
    }
}

/* Intel Family 0x06 models known to downclock noticeably under 512-bit execution.
 * Skylake-X / Cascade Lake / Cooper Lake (0x55), Cannon Lake (0x66),
 * Ice Lake (0x6A, 0x6C, 0x7D, 0x7E), Tiger Lake (0x8C, 0x8D), Rocket Lake (0xA7).
 */
static inline bool hk_x86_is_throttled_intel(uint32_t family, uint32_t model) {
    if (family != 0x06u) return false;
    switch (model) {
    case 0x55u:
    case 0x66u:
    case 0x6Au:
    case 0x6Cu:
    case 0x7Du:
    case 0x7Eu:
    case 0x8Cu:
    case 0x8Du:
    case 0xA7u:
        return true;
    default:
        return false;
    }
}

/* Pure decision logic for x86-64 ISA tier selection, exposed for host unit tests. */
static inline hk_x86_caps_info hk_x86_eval_caps(bool is_intel, bool is_amd, uint32_t family, uint32_t model,
                                                uint32_t ecx1, uint64_t xcr0, uint32_t ebx7, uint32_t ecx7,
                                                const char *env_isa) {
    hk_x86_caps_info info;
    info.level = HK_ISA_SCALAR;
    info.hw_level = HK_ISA_SCALAR;
    info.throttled_intel = false;
    info.forced_override = false;
    info.label = hk_x86_isa_label(HK_ISA_SCALAR);
    info.note = NULL;

    /* CPUID(1).ECX bit 27: OSXSAVE (confirms XGETBV is enabled by the OS). */
    const bool osxsave = (ecx1 & (1u << 27)) != 0;
    if (!osxsave) {
        return info;
    }

    /* XGETBV(0): XMM (bit 1) + YMM (bit 2) = 0x06 for AVX2;
     * add opmask k0..k7 (bit 5) + ZMM_Hi256 (bit 6) + Hi16_ZMM (bit 7) = 0xE6 for AVX-512.
     */
    const bool xcr0_avx2 = (xcr0 & 0x06u) == 0x06u;
    const bool xcr0_avx512 = (xcr0 & 0xE6u) == 0xE6u;

    /* CPUID(7, 0).EBX: BMI1 (3), AVX2 (5), BMI2 (8). */
    const uint32_t avx2_bits = (1u << 3) | (1u << 5) | (1u << 8);
    if (xcr0_avx2 && (ebx7 & avx2_bits) == avx2_bits) {
        info.hw_level = HK_ISA_AVX2;
        /* CPUID(7, 0).EBX: AVX512F (16), AVX512DQ (17), AVX512CD (28), AVX512BW (30), AVX512VL (31). */
        const uint32_t avx512_bits = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
        if (xcr0_avx512 && (ebx7 & avx512_bits) == avx512_bits) {
            /* CPUID(7, 0).ECX bit 6: AVX512VBMI2. */
            info.hw_level = (ecx7 & (1u << 6)) != 0 ? HK_ISA_AVX512_VBMI2 : HK_ISA_AVX512;
        }
    }

    info.level = info.hw_level;
    if (info.hw_level >= HK_ISA_AVX512) {
        if (is_intel && hk_x86_is_throttled_intel(family, model)) {
            info.throttled_intel = true;
            info.level = HK_ISA_AVX2;
            info.note = "Intel model on 512-bit throttling denylist; kept on x86-64-v3 (set HOTKERNELS_ISA=avx512 to override)";
        } else if (is_amd && family < 0x19u) {
            /* Older AMD families lack AVX-512 hardware; keep conservative fallback. */
            info.level = HK_ISA_AVX2;
        }
    }

    if (env_isa != NULL && env_isa[0] != '\0' && !hk_x86_ieq_ascii(env_isa, "auto")) {
        if (hk_x86_ieq_ascii(env_isa, "avx2")) {
            if (info.hw_level >= HK_ISA_AVX2) {
                info.level = HK_ISA_AVX2;
                info.forced_override = true;
                info.note = "forced via HOTKERNELS_ISA=avx2";
            }
        } else if (hk_x86_ieq_ascii(env_isa, "avx512")) {
            if (info.hw_level >= HK_ISA_AVX512) {
                info.level = info.hw_level;
                info.forced_override = true;
                info.note = info.throttled_intel
                    ? "forced via HOTKERNELS_ISA=avx512 (overriding Intel throttling guardrail)"
                    : "forced via HOTKERNELS_ISA=avx512";
            } else {
                info.note = "HOTKERNELS_ISA=avx512 ignored: CPU or OS lacks x86-64-v4";
            }
        } else {
            info.note = "ignored unknown HOTKERNELS_ISA value (expected auto, avx2, or avx512)";
        }
    }

    info.label = hk_x86_isa_label(info.level);
    return info;
}

#if defined(__x86_64__)
static inline void hk_x86_cpuid(uint32_t leaf, uint32_t subleaf,
                                uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t hk_x86_xgetbv0(void) {
    uint32_t eax = 0, edx = 0;
    /* Raw encoding of `xgetbv` so it assembles even under baseline `-march=x86-64`. */
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}

static inline hk_x86_caps_info hk_x86_detect_caps(void) {
    uint32_t max_leaf = 0, vebx = 0, vecx = 0, vedx = 0;
    hk_x86_cpuid(0, 0, &max_leaf, &vebx, &vecx, &vedx);

    /* "GenuineIntel" = ebx:edx:ecx = 0x756e6547 : 0x49656e69 : 0x6c65746e
     * "AuthenticAMD" = ebx:edx:ecx = 0x68747541 : 0x69746e65 : 0x444d4163
     */
    const bool is_intel = (vebx == 0x756e6547u && vedx == 0x49656e69u && vecx == 0x6c65746eu);
    const bool is_amd = (vebx == 0x68747541u && vedx == 0x69746e65u && vecx == 0x444d4163u);

    uint32_t eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
    uint32_t family = 0, model = 0;
    uint64_t xcr0 = 0;
    if (max_leaf >= 1) {
        hk_x86_cpuid(1, 0, &eax1, &ebx1, &ecx1, &edx1);
        const uint32_t base_family = (eax1 >> 8) & 0x0Fu;
        const uint32_t base_model = (eax1 >> 4) & 0x0Fu;
        const uint32_t ext_family = (eax1 >> 20) & 0xFFu;
        const uint32_t ext_model = (eax1 >> 16) & 0x0Fu;
        family = (base_family == 0x0Fu) ? (base_family + ext_family) : base_family;
        model = (base_family == 0x06u || base_family == 0x0Fu) ? ((ext_model << 4) | base_model) : base_model;
        if ((ecx1 & (1u << 27)) != 0) {
            xcr0 = hk_x86_xgetbv0();
        }
    }

    uint32_t eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    if (max_leaf >= 7) {
        hk_x86_cpuid(7, 0, &eax7, &ebx7, &ecx7, &edx7);
    }

    return hk_x86_eval_caps(is_intel, is_amd, family, model, ecx1, xcr0, ebx7, ecx7, getenv("HOTKERNELS_ISA"));
}
#endif

static inline const hk_x86_caps_info *hk_x86_caps(void) {
    /* 0 = uninitialized, 1 = initializing, 2 = initialized. */
    static int state = 0;
    static hk_x86_caps_info cached;
    if (__builtin_expect(__atomic_load_n(&state, __ATOMIC_ACQUIRE) == 2, 1)) {
        return &cached;
    }
    int expected = 0;
    if (__atomic_compare_exchange_n(&state, &expected, 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
#if defined(__x86_64__)
        cached = hk_x86_detect_caps();
#else
        cached.level = HK_ISA_SCALAR;
        cached.hw_level = HK_ISA_SCALAR;
        cached.throttled_intel = false;
        cached.forced_override = false;
        cached.label = hk_x86_isa_label(HK_ISA_SCALAR);
        cached.note = NULL;
#endif
        __atomic_store_n(&state, 2, __ATOMIC_RELEASE);
        return &cached;
    }
    while (__atomic_load_n(&state, __ATOMIC_ACQUIRE) != 2) {
        /* Wait briefly for the initializing thread to publish `cached`. */
    }
    return &cached;
}

static inline hk_isa_level hk_x86_isa_level(void) {
    return hk_x86_caps()->level;
}

static inline bool hk_has_avx2(void) {
    return hk_x86_caps()->level >= HK_ISA_AVX2;
}

static inline bool hk_has_avx512(void) {
    return hk_x86_caps()->level >= HK_ISA_AVX512;
}

static inline bool hk_has_avx512_vbmi2(void) {
    return hk_x86_caps()->level >= HK_ISA_AVX512_VBMI2;
}

#endif /* HOTKERNELS_X86_CAPS_H */
