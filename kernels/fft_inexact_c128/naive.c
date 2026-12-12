// Naive C reference for `fft_inexact_c128`: out-of-place Stockham radix-4/2
// FFT/IFFT with stage-packed twiddles and Stage-0 non-finite/overflow decline.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline int hk_exp_too_large(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) >= 0x700ULL;
}

size_t fft_inexact_c128(const double _Complex *x, const double _Complex *tw,
                        double _Complex *out, double _Complex *scratch,
                        size_t n, int64_t direction, double scale) {
    const double *xd = (const double *)x;
    const double *twd = (const double *)tw;
    double *outd = (double *)out;
    double *scrd = (double *)scratch;
    const int inv = direction > 0;

    if (n == 1) {
        double r0 = xd[0], i0 = xd[1];
        if (hk_exp_too_large(r0) || hk_exp_too_large(i0)) return HK_KERNEL_DECLINED;
        outd[0] = r0 * scale;
        outd[1] = i0 * scale;
        return 0;
    }

    if (n == 2) {
        double a_r = xd[0], a_i = xd[1];
        double b_r = xd[2], b_i = xd[3];
        if (hk_exp_too_large(a_r) || hk_exp_too_large(a_i) ||
            hk_exp_too_large(b_r) || hk_exp_too_large(b_i)) {
            return HK_KERNEL_DECLINED;
        }
        outd[0] = (a_r + b_r) * scale;
        outd[1] = (a_i + b_i) * scale;
        outd[2] = (a_r - b_r) * scale;
        outd[3] = (a_i - b_i) * scale;
        return 0;
    }

    // Count log2(n) and total stages S = (log2(n) + 1) / 2.
    unsigned p = 0;
    for (size_t t = n; t > 1; t >>= 1) p++;
    unsigned stages = (p + 1) >> 1;

    // Ping-pong parity: Stage 0 writes to `out` if stages is odd, `scratch` if even,
    // so the final stage always writes directly into `out`.
    double *dst = (stages & 1U) ? outd : scrd;
    double *src = (stages & 1U) ? scrd : outd;

    // Stage 0: radix-4 with m = 1, q = n / 4, all twiddles = 1.
    // Check exponent bits on every input element and conjugate input if inverse.
    const size_t q0 = n >> 2;
    const int single_stage = (n == 4);
    const double in_isign = inv ? -1.0 : 1.0;
    const double out_rscale = single_stage ? scale : 1.0;
    const double out_iscale = single_stage ? (inv ? -scale : scale) : 1.0;

    uint64_t bad = 0;
    for (size_t k = 0; k < q0; k++) {
        const size_t i0 = 2 * k;
        const size_t i1 = 2 * (k + q0);
        const size_t i2 = 2 * (k + 2 * q0);
        const size_t i3 = 2 * (k + 3 * q0);

        double ar = xd[i0], ai = xd[i0 + 1];
        double br = xd[i1], bi = xd[i1 + 1];
        double cr = xd[i2], ci = xd[i2 + 1];
        double dr = xd[i3], di = xd[i3 + 1];

        uint64_t u0, u1, u2, u3, u4, u5, u6, u7;
        memcpy(&u0, &ar, 8); memcpy(&u1, &ai, 8);
        memcpy(&u2, &br, 8); memcpy(&u3, &bi, 8);
        memcpy(&u4, &cr, 8); memcpy(&u5, &ci, 8);
        memcpy(&u6, &dr, 8); memcpy(&u7, &di, 8);
        const uint64_t mask = 0x7FF0000000000000ULL;
        const uint64_t thr = 0x7000000000000000ULL;
        if (((u0 & mask) >= thr) | ((u1 & mask) >= thr) |
            ((u2 & mask) >= thr) | ((u3 & mask) >= thr) |
            ((u4 & mask) >= thr) | ((u5 & mask) >= thr) |
            ((u6 & mask) >= thr) | ((u7 & mask) >= thr)) {
            bad = 1;
            break;
        }

        ai *= in_isign;
        bi *= in_isign;
        ci *= in_isign;
        di *= in_isign;

        double t0r = ar + cr, t0i = ai + ci;
        double t1r = ar - cr, t1i = ai - ci;
        double t2r = br + dr, t2i = bi + di;
        double t3r = br - dr, t3i = bi - di;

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

    // Swap ping-pong buffers so `src` holds Stage 0's output.
    {
        double *tmp = src;
        src = dst;
        dst = tmp;
    }

    // Remaining radix-4 stages: m = 4, 16, ..., while 4*m <= n.
    const double *twp = twd;
    size_t m = 4;
    while (4 * m <= n) {
        const size_t q = n / (4 * m);
        const int is_last = (4 * m == n);
        const double sr = is_last ? scale : 1.0;
        const double si = is_last ? (inv ? -scale : scale) : 1.0;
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
                double w1r = w1[2 * j], w1i = w1[2 * j + 1];
                double br = br0 * w1r - bi0 * w1i;
                double bi = br0 * w1i + bi0 * w1r;

                double cr0 = sc[2 * j], ci0 = sc[2 * j + 1];
                double w2r = w2[2 * j], w2i = w2[2 * j + 1];
                double cr = cr0 * w2r - ci0 * w2i;
                double ci = cr0 * w2i + ci0 * w2r;

                double dr0 = sd[2 * j], di0 = sd[2 * j + 1];
                double w3r = w3[2 * j], w3i = w3[2 * j + 1];
                double dr = dr0 * w3r - di0 * w3i;
                double di = dr0 * w3i + di0 * w3r;

                double t0r = ar + cr, t0i = ai + ci;
                double t1r = ar - cr, t1i = ai - ci;
                double t2r = br + dr, t2i = bi + di;
                double t3r = br - dr, t3i = bi - di;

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
        double *tmp = src;
        src = dst;
        dst = tmp;
    }

    // Optional trailing radix-2 stage when log2(n) is odd (m == n / 2, q == 1).
    if (m < n) {
        const double sr = scale;
        const double si = inv ? -scale : scale;
        const double *sa = src;
        const double *sb = src + 2 * m;
        double *d0 = dst;
        double *d1 = dst + 2 * m;

        for (size_t j = 0; j < m; j++) {
            double ar = sa[2 * j], ai = sa[2 * j + 1];
            double br0 = sb[2 * j], bi0 = sb[2 * j + 1];
            double wr = twp[2 * j], wi = twp[2 * j + 1];
            double br = br0 * wr - bi0 * wi;
            double bi = br0 * wi + bi0 * wr;

            d0[2 * j]     = (ar + br) * sr;
            d0[2 * j + 1] = (ai + bi) * si;
            d1[2 * j]     = (ar - br) * sr;
            d1[2 * j + 1] = (ai - bi) * si;
        }
    }

    return 0;
}
