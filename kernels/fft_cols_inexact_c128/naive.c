// Naive C reference for `fft_cols_inexact_c128`: zero-transpose cross-column
// Stockham radix-4/2 FFT/IFFT on C-contiguous (rows, cols) complex128 matrices.
//
// When `cols <= 16`, all columns run together with ping-pong between `out` and
// `scratch`. When `cols > 16`, columns are processed in strips of `B = 8`
// using the two `(rows, 8)` halves of `scratch` (`rows * 16` elements total).
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline int hk_exp_too_large_bits(const double *p, size_t count) {
    const uint64_t mask = 0x7FF0000000000000ULL;
    const uint64_t thr = 0x7000000000000000ULL;
    for (size_t i = 0; i < count; i++) {
        uint64_t u;
        memcpy(&u, &p[i], sizeof(u));
        if ((u & mask) >= thr) return 1;
    }
    return 0;
}

static size_t run_strip(const double *x, const double *twd, double *out,
                        double *scratch, size_t rows, size_t cols,
                        size_t c0, size_t b, int inv, double scale) {
    const size_t x_stride = 2 * cols;
    const size_t o_stride = 2 * cols;
    const double *xs = x + 2 * c0;
    double *outs = out + 2 * c0;

    if (rows == 1) {
        if (hk_exp_too_large_bits(xs, 2 * b)) return HK_KERNEL_DECLINED;
        for (size_t c = 0; c < 2 * b; c++) {
            outs[c] = xs[c] * scale;
        }
        return 0;
    }

    if (rows == 2) {
        const double *r0 = xs;
        const double *r1 = xs + x_stride;
        if (hk_exp_too_large_bits(r0, 2 * b) || hk_exp_too_large_bits(r1, 2 * b)) {
            return HK_KERNEL_DECLINED;
        }
        double *d0 = outs;
        double *d1 = outs + o_stride;
        for (size_t c = 0; c < 2 * b; c++) {
            double a = r0[c], bv = r1[c];
            d0[c] = (a + bv) * scale;
            d1[c] = (a - bv) * scale;
        }
        return 0;
    }

    unsigned p = 0;
    for (size_t t = rows; t > 1; t >>= 1) p++;
    unsigned stages = (p + 1) >> 1;

    // Buffer setup: when cols <= 16 (single strip, b == cols), ping-pong between
    // `outs` and `scratch` (stride 2*b). When cols > 16, Stage 0..S-2 ping-pong
    // between scratch[0..rows*8) and scratch[rows*8..rows*16), and the final
    // stage writes directly to `outs` (stride 2*cols).
    const int direct_pingpong = (cols <= 16);
    double *buf_a = NULL;
    double *buf_b = NULL;
    size_t buf_stride = 2 * b;
    if (direct_pingpong) {
        buf_a = (stages & 1U) ? outs : scratch;
        buf_b = (stages & 1U) ? scratch : outs;
    } else {
        buf_a = scratch;
        buf_b = scratch + 2 * 8 * rows;
    }

    double *dst = buf_a;
    double *src = buf_b;
    size_t dst_stride = (direct_pingpong && (stages & 1U)) ? o_stride : buf_stride;

    // Stage 0: radix-4, m = 1, q0 = rows / 4, twiddles = 1.
    const size_t q0 = rows >> 2;
    const int single_stage = (rows == 4);
    const double in_isign = inv ? -1.0 : 1.0;
    const double out_rscale = single_stage ? scale : 1.0;
    const double out_iscale = single_stage ? (inv ? -scale : scale) : 1.0;
    if (single_stage) {
        dst = outs;
        dst_stride = o_stride;
    }

    for (size_t k = 0; k < q0; k++) {
        const double *pa = xs + k * x_stride;
        const double *pb = xs + (k + q0) * x_stride;
        const double *pc = xs + (k + 2 * q0) * x_stride;
        const double *pd = xs + (k + 3 * q0) * x_stride;
        if (hk_exp_too_large_bits(pa, 2 * b) || hk_exp_too_large_bits(pb, 2 * b) ||
            hk_exp_too_large_bits(pc, 2 * b) || hk_exp_too_large_bits(pd, 2 * b)) {
            return HK_KERNEL_DECLINED;
        }
        double *d0 = dst + (4 * k + 0) * dst_stride;
        double *d1 = dst + (4 * k + 1) * dst_stride;
        double *d2 = dst + (4 * k + 2) * dst_stride;
        double *d3 = dst + (4 * k + 3) * dst_stride;

        for (size_t c = 0; c < b; c++) {
            double ar = pa[2 * c], ai = pa[2 * c + 1] * in_isign;
            double br = pb[2 * c], bi = pb[2 * c + 1] * in_isign;
            double cr = pc[2 * c], ci = pc[2 * c + 1] * in_isign;
            double dr = pd[2 * c], di = pd[2 * c + 1] * in_isign;

            double t0r = ar + cr, t0i = ai + ci;
            double t1r = ar - cr, t1i = ai - ci;
            double t2r = br + dr, t2i = bi + di;
            double t3r = br - dr, t3i = bi - di;

            d0[2 * c]     = (t0r + t2r) * out_rscale;
            d0[2 * c + 1] = (t0i + t2i) * out_iscale;
            d1[2 * c]     = (t1r + t3i) * out_rscale;
            d1[2 * c + 1] = (t1i - t3r) * out_iscale;
            d2[2 * c]     = (t0r - t2r) * out_rscale;
            d2[2 * c + 1] = (t0i - t2i) * out_iscale;
            d3[2 * c]     = (t1r - t3i) * out_rscale;
            d3[2 * c + 1] = (t1i + t3r) * out_iscale;
        }
    }
    if (single_stage) return 0;

    // Swap so `src` holds Stage 0 output.
    {
        double *tmp = src;
        src = dst;
        dst = tmp;
    }

    const double *twp = twd;
    size_t m = 4;
    while (4 * m <= rows) {
        const size_t q = rows / (4 * m);
        const int is_last = (4 * m == rows);
        const double sr = is_last ? scale : 1.0;
        const double si = is_last ? (inv ? -scale : scale) : 1.0;
        double *stage_dst = is_last ? outs : dst;
        size_t stage_dst_stride = is_last ? o_stride : buf_stride;
        const double *w1 = twp;
        const double *w2 = twp + 2 * m;
        const double *w3 = twp + 4 * m;

        for (size_t k = 0; k < q; k++) {
            for (size_t j = 0; j < m; j++) {
                const double *sa = src + (k * m + j) * buf_stride;
                const double *sb = src + ((k + q) * m + j) * buf_stride;
                const double *sc = src + ((k + 2 * q) * m + j) * buf_stride;
                const double *sd = src + ((k + 3 * q) * m + j) * buf_stride;

                double *d0 = stage_dst + ((4 * k + 0) * m + j) * stage_dst_stride;
                double *d1 = stage_dst + ((4 * k + 1) * m + j) * stage_dst_stride;
                double *d2 = stage_dst + ((4 * k + 2) * m + j) * stage_dst_stride;
                double *d3 = stage_dst + ((4 * k + 3) * m + j) * stage_dst_stride;

                double w1r = w1[2 * j], w1i = w1[2 * j + 1];
                double w2r = w2[2 * j], w2i = w2[2 * j + 1];
                double w3r = w3[2 * j], w3i = w3[2 * j + 1];

                for (size_t c = 0; c < b; c++) {
                    double ar = sa[2 * c], ai = sa[2 * c + 1];
                    double br0 = sb[2 * c], bi0 = sb[2 * c + 1];
                    double br = br0 * w1r - bi0 * w1i;
                    double bi = br0 * w1i + bi0 * w1r;

                    double cr0 = sc[2 * c], ci0 = sc[2 * c + 1];
                    double cr = cr0 * w2r - ci0 * w2i;
                    double ci = cr0 * w2i + ci0 * w2r;

                    double dr0 = sd[2 * c], di0 = sd[2 * c + 1];
                    double dr = dr0 * w3r - di0 * w3i;
                    double di = dr0 * w3i + di0 * w3r;

                    double t0r = ar + cr, t0i = ai + ci;
                    double t1r = ar - cr, t1i = ai - ci;
                    double t2r = br + dr, t2i = bi + di;
                    double t3r = br - dr, t3i = bi - di;

                    d0[2 * c]     = (t0r + t2r) * sr;
                    d0[2 * c + 1] = (t0i + t2i) * si;
                    d1[2 * c]     = (t1r + t3i) * sr;
                    d1[2 * c + 1] = (t1i - t3r) * si;
                    d2[2 * c]     = (t0r - t2r) * sr;
                    d2[2 * c + 1] = (t0i - t2i) * si;
                    d3[2 * c]     = (t1r - t3i) * sr;
                    d3[2 * c + 1] = (t1i + t3r) * si;
                }
            }
        }

        twp += 6 * m;
        m *= 4;
        double *tmp = src;
        src = dst;
        dst = tmp;
    }

    if (m < rows) {
        const double sr = scale;
        const double si = inv ? -scale : scale;
        for (size_t j = 0; j < m; j++) {
            const double *sa = src + j * buf_stride;
            const double *sb = src + (m + j) * buf_stride;
            double *d0 = outs + j * o_stride;
            double *d1 = outs + (m + j) * o_stride;
            double wr = twp[2 * j], wi = twp[2 * j + 1];

            for (size_t c = 0; c < b; c++) {
                double ar = sa[2 * c], ai = sa[2 * c + 1];
                double br0 = sb[2 * c], bi0 = sb[2 * c + 1];
                double br = br0 * wr - bi0 * wi;
                double bi = br0 * wi + bi0 * wr;

                d0[2 * c]     = (ar + br) * sr;
                d0[2 * c + 1] = (ai + bi) * si;
                d1[2 * c]     = (ar - br) * sr;
                d1[2 * c + 1] = (ai - bi) * si;
            }
        }
    }

    return 0;
}

size_t fft_cols_inexact_c128(const double _Complex *x, const double _Complex *tw,
                             double _Complex *out, double _Complex *scratch,
                             size_t rows, size_t cols, int64_t direction, double scale) {
    const double *xd = (const double *)x;
    const double *twd = (const double *)tw;
    double *outd = (double *)out;
    double *scrd = (double *)scratch;
    const int inv = direction > 0;

    if (cols <= 16) {
        return run_strip(xd, twd, outd, scrd, rows, cols, 0, cols, inv, scale);
    }

    for (size_t c0 = 0; c0 < cols; c0 += 8) {
        size_t b = cols - c0;
        if (b > 8) b = 8;
        if (run_strip(xd, twd, outd, scrd, rows, cols, c0, b, inv, scale) != 0) {
            return HK_KERNEL_DECLINED;
        }
    }
    return 0;
}
