// Naive C reference for `fft_smooth_inexact_c128`: out-of-place Stockham
// mixed-radix 2-3-4-5 FFT/IFFT with stage-packed twiddles and Stage-0
// non-finite/overflow decline.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HK_C3R (-0.5)
#define HK_S3  0.8660254037844386467637231707529361834714

#define HK_C51 0.3090169943749474241022934171828190588602
#define HK_C52 (-0.8090169943749474241022934171828190588602)
#define HK_S51 0.9510565162951535721164393333793821434057
#define HK_S52 0.5877852522924731291687059546390727685977

static inline int hk_exp_too_large(const double *p, size_t count) {
    const uint64_t mask = 0x7FF0000000000000ULL;
    const uint64_t thr = 0x7000000000000000ULL;
    for (size_t i = 0; i < count; i++) {
        uint64_t u;
        memcpy(&u, &p[i], sizeof(u));
        if ((u & mask) >= thr) return 1;
    }
    return 0;
}

size_t fft_smooth_inexact_c128(const double _Complex *x, const double _Complex *tw,
                               double _Complex *out, double _Complex *scratch,
                               size_t n, int64_t direction, double scale) {
    const double *xd = (const double *)x;
    const double *twd = (const double *)tw;
    double *outd = (double *)out;
    double *scrd = (double *)scratch;
    const int inv = direction > 0;

    if (n == 1) {
        if (hk_exp_too_large(xd, 2)) return HK_KERNEL_DECLINED;
        outd[0] = xd[0] * scale;
        outd[1] = xd[1] * scale;
        return 0;
    }

    // Factor n deterministically: 4s, optional 2, 3s, 5s (max 20 stages for n <= 2^20).
    unsigned radices[24];
    unsigned stages = 0;
    size_t rem = n;
    while (rem % 4 == 0) { radices[stages++] = 4; rem /= 4; }
    if (rem % 2 == 0)    { radices[stages++] = 2; rem /= 2; }
    while (rem % 3 == 0) { radices[stages++] = 3; rem /= 3; }
    while (rem % 5 == 0) { radices[stages++] = 5; rem /= 5; }

    // Ping-pong parity so final stage writes directly to `outd`.
    double *dst = (stages & 1U) ? outd : scrd;
    double *src = (stages & 1U) ? scrd : outd;

    // Stage 0: radix r0, m = 1, q0 = n / r0, trivial twiddles = 1.
    // Check exponent bits on every input element.
    if (hk_exp_too_large(xd, 2 * n)) return HK_KERNEL_DECLINED;

    const unsigned r0 = radices[0];
    const size_t q0 = n / r0;
    const int single_stage = (stages == 1);
    const double in_isign = inv ? -1.0 : 1.0;
    const double sr0 = single_stage ? scale : 1.0;
    const double si0 = single_stage ? (inv ? -scale : scale) : 1.0;

    if (r0 == 4) {
        for (size_t k = 0; k < q0; k++) {
            double ar = xd[2 * k],            ai = xd[2 * k + 1] * in_isign;
            double br = xd[2 * (k + q0)],     bi = xd[2 * (k + q0) + 1] * in_isign;
            double cr = xd[2 * (k + 2 * q0)], ci = xd[2 * (k + 2 * q0) + 1] * in_isign;
            double dr = xd[2 * (k + 3 * q0)], di = xd[2 * (k + 3 * q0) + 1] * in_isign;

            double t0r = ar + cr, t0i = ai + ci;
            double t1r = ar - cr, t1i = ai - ci;
            double t2r = br + dr, t2i = bi + di;
            double t3r = br - dr, t3i = bi - di;

            size_t o = 8 * k;
            dst[o + 0] = (t0r + t2r) * sr0;
            dst[o + 1] = (t0i + t2i) * si0;
            dst[o + 2] = (t1r + t3i) * sr0;
            dst[o + 3] = (t1i - t3r) * si0;
            dst[o + 4] = (t0r - t2r) * sr0;
            dst[o + 5] = (t0i - t2i) * si0;
            dst[o + 6] = (t1r - t3i) * sr0;
            dst[o + 7] = (t1i + t3r) * si0;
        }
    } else if (r0 == 2) {
        for (size_t k = 0; k < q0; k++) {
            double ar = xd[2 * k],        ai = xd[2 * k + 1] * in_isign;
            double br = xd[2 * (k + q0)], bi = xd[2 * (k + q0) + 1] * in_isign;
            size_t o = 4 * k;
            dst[o + 0] = (ar + br) * sr0;
            dst[o + 1] = (ai + bi) * si0;
            dst[o + 2] = (ar - br) * sr0;
            dst[o + 3] = (ai - bi) * si0;
        }
    } else if (r0 == 3) {
        for (size_t k = 0; k < q0; k++) {
            double x0r = xd[2 * k],            x0i = xd[2 * k + 1] * in_isign;
            double x1r = xd[2 * (k + q0)],     x1i = xd[2 * (k + q0) + 1] * in_isign;
            double x2r = xd[2 * (k + 2 * q0)], x2i = xd[2 * (k + 2 * q0) + 1] * in_isign;

            double t1r = x1r + x2r, t1i = x1i + x2i;
            double t2r = x1r - x2r, t2i = x1i - x2i;
            double m1r = x0r + HK_C3R * t1r, m1i = x0i + HK_C3R * t1i;
            double m2r = HK_S3 * t2i,        m2i = -HK_S3 * t2r;

            size_t o = 6 * k;
            dst[o + 0] = (x0r + t1r) * sr0;
            dst[o + 1] = (x0i + t1i) * si0;
            dst[o + 2] = (m1r + m2r) * sr0;
            dst[o + 3] = (m1i + m2i) * si0;
            dst[o + 4] = (m1r - m2r) * sr0;
            dst[o + 5] = (m1i - m2i) * si0;
        }
    } else {
        for (size_t k = 0; k < q0; k++) {
            double x0r = xd[2 * k],            x0i = xd[2 * k + 1] * in_isign;
            double x1r = xd[2 * (k + q0)],     x1i = xd[2 * (k + q0) + 1] * in_isign;
            double x2r = xd[2 * (k + 2 * q0)], x2i = xd[2 * (k + 2 * q0) + 1] * in_isign;
            double x3r = xd[2 * (k + 3 * q0)], x3i = xd[2 * (k + 3 * q0) + 1] * in_isign;
            double x4r = xd[2 * (k + 4 * q0)], x4i = xd[2 * (k + 4 * q0) + 1] * in_isign;

            double t1r = x1r + x4r, t1i = x1i + x4i;
            double t2r = x2r + x3r, t2i = x2i + x3i;
            double t3r = x1r - x4r, t3i = x1i - x4i;
            double t4r = x2r - x3r, t4i = x2i - x3i;

            double r1r = x0r + HK_C51 * t1r + HK_C52 * t2r;
            double r1i = x0i + HK_C51 * t1i + HK_C52 * t2i;
            double r2r = x0r + HK_C52 * t1r + HK_C51 * t2r;
            double r2i = x0i + HK_C52 * t1i + HK_C51 * t2i;

            double i1r = (HK_S51 * t3i + HK_S52 * t4i);
            double i1i = -(HK_S51 * t3r + HK_S52 * t4r);
            double i2r = (HK_S52 * t3i - HK_S51 * t4i);
            double i2i = -(HK_S52 * t3r - HK_S51 * t4r);

            size_t o = 10 * k;
            dst[o + 0] = (x0r + t1r + t2r) * sr0;
            dst[o + 1] = (x0i + t1i + t2i) * si0;
            dst[o + 2] = (r1r + i1r) * sr0;
            dst[o + 3] = (r1i + i1i) * si0;
            dst[o + 4] = (r2r + i2r) * sr0;
            dst[o + 5] = (r2i + i2i) * si0;
            dst[o + 6] = (r2r - i2r) * sr0;
            dst[o + 7] = (r2i - i2i) * si0;
            dst[o + 8] = (r1r - i1r) * sr0;
            dst[o + 9] = (r1i - i1i) * si0;
        }
    }

    if (single_stage) return 0;

    {
        double *tmp = src;
        src = dst;
        dst = tmp;
    }

    const double *twp = twd;
    size_t m = r0;
    for (unsigned s = 1; s < stages; s++) {
        const unsigned r = radices[s];
        const size_t q = n / (r * m);
        const int is_last = (s + 1 == stages);
        const double sr = is_last ? scale : 1.0;
        const double si = is_last ? (inv ? -scale : scale) : 1.0;

        if (r == 4) {
            const double *w1 = twp;
            const double *w2 = twp + 2 * m;
            const double *w3 = twp + 4 * m;
            for (size_t k = 0; k < q; k++) {
                const double *sa = src + 2 * (k * m);
                const double *sb = src + 2 * ((k + q) * m);
                const double *sc = src + 2 * ((k + 2 * q) * m);
                const double *sd = src + 2 * ((k + 3 * q) * m);
                double *d0 = dst + 2 * ((4 * k + 0) * m);
                double *d1 = dst + 2 * ((4 * k + 1) * m);
                double *d2 = dst + 2 * ((4 * k + 2) * m);
                double *d3 = dst + 2 * ((4 * k + 3) * m);
                for (size_t j = 0; j < m; j++) {
                    double ar = sa[2 * j], ai = sa[2 * j + 1];
                    double br0 = sb[2 * j], bi0 = sb[2 * j + 1];
                    double br = br0 * w1[2 * j] - bi0 * w1[2 * j + 1];
                    double bi = br0 * w1[2 * j + 1] + bi0 * w1[2 * j];
                    double cr0 = sc[2 * j], ci0 = sc[2 * j + 1];
                    double cr = cr0 * w2[2 * j] - ci0 * w2[2 * j + 1];
                    double ci = cr0 * w2[2 * j + 1] + ci0 * w2[2 * j];
                    double dr0 = sd[2 * j], di0 = sd[2 * j + 1];
                    double dr = dr0 * w3[2 * j] - di0 * w3[2 * j + 1];
                    double di = dr0 * w3[2 * j + 1] + di0 * w3[2 * j];

                    double t0r = ar + cr, t0i = ai + ci;
                    double t1r = ar - cr, t1i = ai - ci;
                    double t2r = br + dr, t2i = bi + di;
                    double t3r = br - dr, t3i = bi - di;

                    d0[2 * j] = (t0r + t2r) * sr;     d0[2 * j + 1] = (t0i + t2i) * si;
                    d1[2 * j] = (t1r + t3i) * sr;     d1[2 * j + 1] = (t1i - t3r) * si;
                    d2[2 * j] = (t0r - t2r) * sr;     d2[2 * j + 1] = (t0i - t2i) * si;
                    d3[2 * j] = (t1r - t3i) * sr;     d3[2 * j + 1] = (t1i + t3r) * si;
                }
            }
            twp += 6 * m;
        } else if (r == 2) {
            const double *w1 = twp;
            for (size_t k = 0; k < q; k++) {
                const double *sa = src + 2 * (k * m);
                const double *sb = src + 2 * ((k + q) * m);
                double *d0 = dst + 2 * ((2 * k + 0) * m);
                double *d1 = dst + 2 * ((2 * k + 1) * m);
                for (size_t j = 0; j < m; j++) {
                    double ar = sa[2 * j], ai = sa[2 * j + 1];
                    double br0 = sb[2 * j], bi0 = sb[2 * j + 1];
                    double br = br0 * w1[2 * j] - bi0 * w1[2 * j + 1];
                    double bi = br0 * w1[2 * j + 1] + bi0 * w1[2 * j];
                    d0[2 * j] = (ar + br) * sr;     d0[2 * j + 1] = (ai + bi) * si;
                    d1[2 * j] = (ar - br) * sr;     d1[2 * j + 1] = (ai - bi) * si;
                }
            }
            twp += 2 * m;
        } else if (r == 3) {
            const double *w1 = twp;
            const double *w2 = twp + 2 * m;
            for (size_t k = 0; k < q; k++) {
                const double *sa = src + 2 * (k * m);
                const double *sb = src + 2 * ((k + q) * m);
                const double *sc = src + 2 * ((k + 2 * q) * m);
                double *d0 = dst + 2 * ((3 * k + 0) * m);
                double *d1 = dst + 2 * ((3 * k + 1) * m);
                double *d2 = dst + 2 * ((3 * k + 2) * m);
                for (size_t j = 0; j < m; j++) {
                    double x0r = sa[2 * j], x0i = sa[2 * j + 1];
                    double b0r = sb[2 * j], b0i = sb[2 * j + 1];
                    double x1r = b0r * w1[2 * j] - b0i * w1[2 * j + 1];
                    double x1i = b0r * w1[2 * j + 1] + b0i * w1[2 * j];
                    double c0r = sc[2 * j], c0i = sc[2 * j + 1];
                    double x2r = c0r * w2[2 * j] - c0i * w2[2 * j + 1];
                    double x2i = c0r * w2[2 * j + 1] + c0i * w2[2 * j];

                    double t1r = x1r + x2r, t1i = x1i + x2i;
                    double t2r = x1r - x2r, t2i = x1i - x2i;
                    double m1r = x0r + HK_C3R * t1r, m1i = x0i + HK_C3R * t1i;
                    double m2r = HK_S3 * t2i,        m2i = -HK_S3 * t2r;

                    d0[2 * j] = (x0r + t1r) * sr;    d0[2 * j + 1] = (x0i + t1i) * si;
                    d1[2 * j] = (m1r + m2r) * sr;    d1[2 * j + 1] = (m1i + m2i) * si;
                    d2[2 * j] = (m1r - m2r) * sr;    d2[2 * j + 1] = (m1i - m2i) * si;
                }
            }
            twp += 4 * m;
        } else {
            const double *w1 = twp;
            const double *w2 = twp + 2 * m;
            const double *w3 = twp + 4 * m;
            const double *w4 = twp + 6 * m;
            for (size_t k = 0; k < q; k++) {
                const double *sa = src + 2 * (k * m);
                const double *sb = src + 2 * ((k + q) * m);
                const double *sc = src + 2 * ((k + 2 * q) * m);
                const double *sd = src + 2 * ((k + 3 * q) * m);
                const double *se = src + 2 * ((k + 4 * q) * m);
                double *d0 = dst + 2 * ((5 * k + 0) * m);
                double *d1 = dst + 2 * ((5 * k + 1) * m);
                double *d2 = dst + 2 * ((5 * k + 2) * m);
                double *d3 = dst + 2 * ((5 * k + 3) * m);
                double *d4 = dst + 2 * ((5 * k + 4) * m);
                for (size_t j = 0; j < m; j++) {
                    double x0r = sa[2 * j], x0i = sa[2 * j + 1];
                    double b0r = sb[2 * j], b0i = sb[2 * j + 1];
                    double x1r = b0r * w1[2 * j] - b0i * w1[2 * j + 1];
                    double x1i = b0r * w1[2 * j + 1] + b0i * w1[2 * j];
                    double c0r = sc[2 * j], c0i = sc[2 * j + 1];
                    double x2r = c0r * w2[2 * j] - c0i * w2[2 * j + 1];
                    double x2i = c0r * w2[2 * j + 1] + c0i * w2[2 * j];
                    double d0r = sd[2 * j], d0i = sd[2 * j + 1];
                    double x3r = d0r * w3[2 * j] - d0i * w3[2 * j + 1];
                    double x3i = d0r * w3[2 * j + 1] + d0i * w3[2 * j];
                    double e0r = se[2 * j], e0i = se[2 * j + 1];
                    double x4r = e0r * w4[2 * j] - e0i * w4[2 * j + 1];
                    double x4i = e0r * w4[2 * j + 1] + e0i * w4[2 * j];

                    double t1r = x1r + x4r, t1i = x1i + x4i;
                    double t2r = x2r + x3r, t2i = x2i + x3i;
                    double t3r = x1r - x4r, t3i = x1i - x4i;
                    double t4r = x2r - x3r, t4i = x2i - x3i;

                    double r1r = x0r + HK_C51 * t1r + HK_C52 * t2r;
                    double r1i = x0i + HK_C51 * t1i + HK_C52 * t2i;
                    double r2r = x0r + HK_C52 * t1r + HK_C51 * t2r;
                    double r2i = x0i + HK_C52 * t1i + HK_C51 * t2i;

                    double i1r = (HK_S51 * t3i + HK_S52 * t4i);
                    double i1i = -(HK_S51 * t3r + HK_S52 * t4r);
                    double i2r = (HK_S52 * t3i - HK_S51 * t4i);
                    double i2i = -(HK_S52 * t3r - HK_S51 * t4r);

                    d0[2 * j] = (x0r + t1r + t2r) * sr; d0[2 * j + 1] = (x0i + t1i + t2i) * si;
                    d1[2 * j] = (r1r + i1r) * sr;       d1[2 * j + 1] = (r1i + i1i) * si;
                    d2[2 * j] = (r2r + i2r) * sr;       d2[2 * j + 1] = (r2i + i2i) * si;
                    d3[2 * j] = (r2r - i2r) * sr;       d3[2 * j + 1] = (r2i - i2i) * si;
                    d4[2 * j] = (r1r - i1r) * sr;       d4[2 * j + 1] = (r1i - i1i) * si;
                }
            }
            twp += 8 * m;
        }

        m *= r;
        double *tmp = src;
        src = dst;
        dst = tmp;
    }

    return 0;
}
