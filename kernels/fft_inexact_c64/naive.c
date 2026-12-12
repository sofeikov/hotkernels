// Naive C reference for `fft_inexact_c64`: out-of-place Stockham radix-4/2
// complex64 FFT/IFFT with stage-packed twiddles and Stage-0 exponent decline.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline int hk_f32_exp_too_large(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7FFFFFFFU) >= 0x70000000U;
}

size_t fft_inexact_c64(const float _Complex *x, const float _Complex *tw,
                       float _Complex *out, float _Complex *scratch,
                       size_t n, int64_t direction, float scale) {
    const float *xd = (const float *)x;
    const float *twd = (const float *)tw;
    float *outd = (float *)out;
    float *scrd = (float *)scratch;
    const int inv = direction > 0;

    if (n == 1) {
        float r0 = xd[0], i0 = xd[1];
        if (hk_f32_exp_too_large(r0) || hk_f32_exp_too_large(i0)) return HK_KERNEL_DECLINED;
        outd[0] = r0 * scale;
        outd[1] = i0 * scale;
        return 0;
    }

    if (n == 2) {
        float a_r = xd[0], a_i = xd[1];
        float b_r = xd[2], b_i = xd[3];
        if (hk_f32_exp_too_large(a_r) || hk_f32_exp_too_large(a_i) ||
            hk_f32_exp_too_large(b_r) || hk_f32_exp_too_large(b_i)) {
            return HK_KERNEL_DECLINED;
        }
        outd[0] = (a_r + b_r) * scale;
        outd[1] = (a_i + b_i) * scale;
        outd[2] = (a_r - b_r) * scale;
        outd[3] = (a_i - b_i) * scale;
        return 0;
    }

    unsigned p = 0;
    for (size_t t = n; t > 1; t >>= 1) p++;
    unsigned stages = (p + 1) >> 1;

    float *dst = (stages & 1U) ? outd : scrd;
    float *src = (stages & 1U) ? scrd : outd;

    const size_t q0 = n >> 2;
    const int single_stage = (n == 4);
    const float in_isign = inv ? -1.0f : 1.0f;
    const float out_rscale = single_stage ? scale : 1.0f;
    const float out_iscale = single_stage ? (inv ? -scale : scale) : 1.0f;

    int bad = 0;
    for (size_t k = 0; k < q0; k++) {
        const size_t i0 = 2 * k;
        const size_t i1 = 2 * (k + q0);
        const size_t i2 = 2 * (k + 2 * q0);
        const size_t i3 = 2 * (k + 3 * q0);

        float ar = xd[i0], ai = xd[i0 + 1];
        float br = xd[i1], bi = xd[i1 + 1];
        float cr = xd[i2], ci = xd[i2 + 1];
        float dr = xd[i3], di = xd[i3 + 1];

        if (hk_f32_exp_too_large(ar) || hk_f32_exp_too_large(ai) ||
            hk_f32_exp_too_large(br) || hk_f32_exp_too_large(bi) ||
            hk_f32_exp_too_large(cr) || hk_f32_exp_too_large(ci) ||
            hk_f32_exp_too_large(dr) || hk_f32_exp_too_large(di)) {
            bad = 1;
            break;
        }

        ai *= in_isign;
        bi *= in_isign;
        ci *= in_isign;
        di *= in_isign;

        float t0r = ar + cr, t0i = ai + ci;
        float t1r = ar - cr, t1i = ai - ci;
        float t2r = br + dr, t2i = bi + di;
        float t3r = br - dr, t3i = bi - di;

        size_t o = 8 * k;
        dst[o + 0] = (t0r + t2r) * out_rscale;
        dst[o + 1] = (t0i + t2i) * out_iscale;
        dst[o + 2] = (t1r + t3i) * out_rscale;
        dst[o + 3] = (t1i - t3r) * out_iscale;
        dst[o + 4] = (t0r - t2r) * out_rscale;
        dst[o + 5] = (t0i - t2i) * out_iscale;
        dst[o + 6] = (t1r - t3i) * out_rscale;
        dst[o + 7] = (t1i + t3r) * out_iscale;
    }
    if (bad) return HK_KERNEL_DECLINED;
    if (single_stage) return 0;

    {
        float *tmp = src;
        src = dst;
        dst = tmp;
    }

    const float *twp = twd;
    size_t m = 4;
    while (4 * m <= n) {
        const size_t q = n / (4 * m);
        const int is_last = (4 * m == n);
        const float sr = is_last ? scale : 1.0f;
        const float si = is_last ? (inv ? -scale : scale) : 1.0f;
        const float *w1 = twp;
        const float *w2 = twp + 2 * m;
        const float *w3 = twp + 4 * m;

        for (size_t k = 0; k < q; k++) {
            const float *sa = src + 2 * (k * m);
            const float *sb = src + 2 * ((k + q) * m);
            const float *sc = src + 2 * ((k + 2 * q) * m);
            const float *sd = src + 2 * ((k + 3 * q) * m);

            float *d0 = dst + 2 * ((4 * k + 0) * m);
            float *d1 = dst + 2 * ((4 * k + 1) * m);
            float *d2 = dst + 2 * ((4 * k + 2) * m);
            float *d3 = dst + 2 * ((4 * k + 3) * m);

            for (size_t j = 0; j < m; j++) {
                float ar = sa[2 * j], ai = sa[2 * j + 1];

                float br0 = sb[2 * j], bi0 = sb[2 * j + 1];
                float w1r = w1[2 * j], w1i = w1[2 * j + 1];
                float br = br0 * w1r - bi0 * w1i;
                float bi = br0 * w1i + bi0 * w1r;

                float cr0 = sc[2 * j], ci0 = sc[2 * j + 1];
                float w2r = w2[2 * j], w2i = w2[2 * j + 1];
                float cr = cr0 * w2r - ci0 * w2i;
                float ci = cr0 * w2i + ci0 * w2r;

                float dr0 = sd[2 * j], di0 = sd[2 * j + 1];
                float w3r = w3[2 * j], w3i = w3[2 * j + 1];
                float dr = dr0 * w3r - di0 * w3i;
                float di = dr0 * w3i + di0 * w3r;

                float t0r = ar + cr, t0i = ai + ci;
                float t1r = ar - cr, t1i = ai - ci;
                float t2r = br + dr, t2i = bi + di;
                float t3r = br - dr, t3i = bi - di;

                d0[2 * j]     = (t0r + t2r) * sr;
                d0[2 * j + 1] = (t0i + t2i) * si;
                d1[2 * j]     = (t1r + t3i) * sr;
                d1[2 * j + 1] = (t1i - t3r) * si;
                d2[2 * j]     = (t0r - t2r) * sr;
                d2[2 * j + 1] = (t0i - t2i) * si;
                d3[2 * j]     = (t1r - t3i) * sr;
                d3[2 * j + 1] = (t1i + t3r) * si;
            }
        }

        twp += 6 * m;
        m *= 4;
        float *tmp = src;
        src = dst;
        dst = tmp;
    }

    if (m < n) {
        const float sr = scale;
        const float si = inv ? -scale : scale;
        const float *sa = src;
        const float *sb = src + 2 * m;
        float *d0 = dst;
        float *d1 = dst + 2 * m;

        for (size_t j = 0; j < m; j++) {
            float ar = sa[2 * j], ai = sa[2 * j + 1];
            float br0 = sb[2 * j], bi0 = sb[2 * j + 1];
            float wr = twp[2 * j], wi = twp[2 * j + 1];
            float br = br0 * wr - bi0 * wi;
            float bi = br0 * wi + bi0 * wr;

            d0[2 * j]     = (ar + br) * sr;
            d0[2 * j + 1] = (ai + bi) * si;
            d1[2 * j]     = (ar - br) * sr;
            d1[2 * j + 1] = (ai - bi) * si;
        }
    }

    return 0;
}
