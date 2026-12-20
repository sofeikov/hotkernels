/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) symbolic array kernels.
 *
 * Key invariants:
 * - Compiled with `-ffp-contract=off` and `#pragma STDC FP_CONTRACT OFF` so
 *   `start + (double)i * step` never fuses into FMA, matching NumPy's `np.arange`
 *   bit for bit.
 * - Floating-point loops clear and read sticky FP exception flags so Python
 *   can replay dense NumPy under `_Quiet` if any watched flag fired.
 * - Bitmask outputs always zero unused trailing padding bits in `words[nwords - 1]`.
 */
#include "_symbolic.h"

#include <fenv.h>
#include <math.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>

static inline int
sym_has_avx2(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return cached;
}
#endif

static inline int
sym_fp_flags_clear_read_start(void)
{
    feclearexcept(FE_ALL_EXCEPT);
    return 0;
}

static inline int
sym_fp_flags_end(void)
{
    return fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
}

static inline double
sym_apply_f64(double a, double b, int op)
{
    switch (op) {
    case SYM_OP_ADD: return a + b;
    case SYM_OP_SUB: return a - b;
    case SYM_OP_MUL: return a * b;
    case SYM_OP_DIV: return a / b;
    default: return a + b;
    }
}

static inline int
sym_cmp_f64(double a, double b, int op)
{
    switch (op) {
    case SYM_CMP_GT: return a > b;
    case SYM_CMP_GE: return a >= b;
    case SYM_CMP_LT: return a < b;
    case SYM_CMP_LE: return a <= b;
    case SYM_CMP_EQ: return a == b;
    case SYM_CMP_NE: return a != b;
    default: return 0;
    }
}

static inline int
sym_cmp_i64(int64_t a, int64_t b, int op)
{
    switch (op) {
    case SYM_CMP_GT: return a > b;
    case SYM_CMP_GE: return a >= b;
    case SYM_CMP_LT: return a < b;
    case SYM_CMP_LE: return a <= b;
    case SYM_CMP_EQ: return a == b;
    case SYM_CMP_NE: return a != b;
    default: return 0;
    }
}

static inline double
sym_arange_val_f64(double start, double step, size_t i)
{
    /* NumPy's `_arange_f64` computes `start + step * i` (separate mul and add). */
    double prod = step * (double)i;
    return start + prod;
}

static void
sym_arange_binop_f64_scalar(const double *arr, double start, double step,
                            int op, int reverse, double *out, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        double v = sym_arange_val_f64(start, step, i);
        out[i] = reverse ? sym_apply_f64(v, arr[i], op) : sym_apply_f64(arr[i], v, op);
    }
}

#if defined(__aarch64__)
static void
sym_arange_binop_f64_neon(const double *arr, double start, double step,
                          int op, int reverse, double *out, size_t n)
{
    float64x2_t vstart = vdupq_n_f64(start);
    float64x2_t vstep = vdupq_n_f64(step);
    float64x2_t vtwo = vdupq_n_f64(2.0);
    float64x2_t vidx = {0.0, 1.0};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float64x2_t idx0 = vidx;
        float64x2_t idx1 = vaddq_f64(vidx, vtwo);
        float64x2_t g0 = vaddq_f64(vstart, vmulq_f64(vstep, idx0));
        float64x2_t g1 = vaddq_f64(vstart, vmulq_f64(vstep, idx1));
        float64x2_t a0 = vld1q_f64(arr + i);
        float64x2_t a1 = vld1q_f64(arr + i + 2);
        float64x2_t x0 = reverse ? g0 : a0;
        float64x2_t y0 = reverse ? a0 : g0;
        float64x2_t x1 = reverse ? g1 : a1;
        float64x2_t y1 = reverse ? a1 : g1;
        float64x2_t r0, r1;
        switch (op) {
        case SYM_OP_ADD: r0 = vaddq_f64(x0, y0); r1 = vaddq_f64(x1, y1); break;
        case SYM_OP_SUB: r0 = vsubq_f64(x0, y0); r1 = vsubq_f64(x1, y1); break;
        case SYM_OP_MUL: r0 = vmulq_f64(x0, y0); r1 = vmulq_f64(x1, y1); break;
        default:         r0 = vdivq_f64(x0, y0); r1 = vdivq_f64(x1, y1); break;
        }
        vst1q_f64(out + i, r0);
        vst1q_f64(out + i + 2, r1);
        vidx = vaddq_f64(idx1, vtwo);
    }
    for (; i < n; i++) {
        double v = sym_arange_val_f64(start, step, i);
        out[i] = reverse ? sym_apply_f64(v, arr[i], op) : sym_apply_f64(arr[i], v, op);
    }
}
#endif

#if defined(__x86_64__)
__attribute__((target("avx2")))
static void
sym_arange_binop_f64_avx2(const double *arr, double start, double step,
                          int op, int reverse, double *out, size_t n)
{
    __m256d vstart = _mm256_set1_pd(start);
    __m256d vstep = _mm256_set1_pd(step);
    __m256d vfour = _mm256_set1_pd(4.0);
    __m256d vidx = _mm256_set_pd(3.0, 2.0, 1.0, 0.0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d g = _mm256_add_pd(vstart, _mm256_mul_pd(vstep, vidx));
        __m256d a = _mm256_loadu_pd(arr + i);
        __m256d x = reverse ? g : a;
        __m256d y = reverse ? a : g;
        __m256d r;
        switch (op) {
        case SYM_OP_ADD: r = _mm256_add_pd(x, y); break;
        case SYM_OP_SUB: r = _mm256_sub_pd(x, y); break;
        case SYM_OP_MUL: r = _mm256_mul_pd(x, y); break;
        default:         r = _mm256_div_pd(x, y); break;
        }
        _mm256_storeu_pd(out + i, r);
        vidx = _mm256_add_pd(vidx, vfour);
    }
    for (; i < n; i++) {
        double v = sym_arange_val_f64(start, step, i);
        out[i] = reverse ? sym_apply_f64(v, arr[i], op) : sym_apply_f64(arr[i], v, op);
    }
}
#endif

int
sym_arange_binop_f64(const double *arr, double start, double step,
                     int op, int reverse, double *out, size_t n)
{
    sym_fp_flags_clear_read_start();
#if defined(__aarch64__)
    sym_arange_binop_f64_neon(arr, start, step, op, reverse, out, n);
#elif defined(__x86_64__)
    if (sym_has_avx2()) {
        sym_arange_binop_f64_avx2(arr, start, step, op, reverse, out, n);
    } else {
        sym_arange_binop_f64_scalar(arr, start, step, op, reverse, out, n);
    }
#else
    sym_arange_binop_f64_scalar(arr, start, step, op, reverse, out, n);
#endif
    return sym_fp_flags_end();
}

void
sym_arange_binop_i64(const int64_t *arr, int64_t start, int64_t step,
                     int op, int reverse, int64_t *out, size_t n)
{
    uint64_t cur = (uint64_t)start;
    uint64_t ustep = (uint64_t)step;
    if (op == SYM_OP_ADD) {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int64_t)((uint64_t)arr[i] + cur);
            cur += ustep;
        }
    } else if (op == SYM_OP_SUB && !reverse) {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int64_t)((uint64_t)arr[i] - cur);
            cur += ustep;
        }
    } else if (op == SYM_OP_SUB && reverse) {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int64_t)(cur - (uint64_t)arr[i]);
            cur += ustep;
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int64_t)((uint64_t)arr[i] * cur);
            cur += ustep;
        }
    }
}

void
sym_arange_binop_i32(const int32_t *arr, int32_t start, int32_t step,
                     int op, int reverse, int32_t *out, size_t n)
{
    uint32_t cur = (uint32_t)start;
    uint32_t ustep = (uint32_t)step;
    if (op == SYM_OP_ADD) {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int32_t)((uint32_t)arr[i] + cur);
            cur += ustep;
        }
    } else if (op == SYM_OP_SUB && !reverse) {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int32_t)((uint32_t)arr[i] - cur);
            cur += ustep;
        }
    } else if (op == SYM_OP_SUB && reverse) {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int32_t)(cur - (uint32_t)arr[i]);
            cur += ustep;
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            out[i] = (int32_t)((uint32_t)arr[i] * cur);
            cur += ustep;
        }
    }
}

int
sym_arange_affine_f64(const double *arr, double start, double step,
                      double scale, double offset, int op, double *out, size_t n)
{
    sym_fp_flags_clear_read_start();
#if defined(__aarch64__)
    float64x2_t vstart = vdupq_n_f64(start);
    float64x2_t vstep = vdupq_n_f64(step);
    float64x2_t vscale = vdupq_n_f64(scale);
    float64x2_t voff = vdupq_n_f64(offset);
    float64x2_t vtwo = vdupq_n_f64(2.0);
    float64x2_t vidx = {0.0, 1.0};
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t g = vaddq_f64(vstart, vmulq_f64(vstep, vidx));
        float64x2_t t = vaddq_f64(vmulq_f64(g, vscale), voff);
        float64x2_t a = vld1q_f64(arr + i);
        float64x2_t r;
        switch (op) {
        case SYM_OP_ADD: r = vaddq_f64(a, t); break;
        case SYM_OP_SUB: r = vsubq_f64(a, t); break;
        case SYM_OP_MUL: r = vmulq_f64(a, t); break;
        default:         r = vdivq_f64(a, t); break;
        }
        vst1q_f64(out + i, r);
        vidx = vaddq_f64(vidx, vtwo);
    }
    for (; i < n; i++) {
        double g = sym_arange_val_f64(start, step, i);
        double t = (g * scale) + offset;
        out[i] = sym_apply_f64(arr[i], t, op);
    }
#else
    for (size_t i = 0; i < n; i++) {
        double g = sym_arange_val_f64(start, step, i);
        double t = (g * scale) + offset;
        out[i] = sym_apply_f64(arr[i], t, op);
    }
#endif
    return sym_fp_flags_end();
}

void
sym_arange_cmp_bitmask_f64(const double *arr, double start, double step,
                           int cmp_op, int reverse, uint64_t *words, size_t n)
{
    size_t nwords = (n + 63) / 64;
    for (size_t w = 0; w < nwords; w++) {
        size_t base = w * 64;
        size_t end = (base + 64 < n) ? base + 64 : n;
        uint64_t bits = 0;
        for (size_t i = base; i < end; i++) {
            double v = sym_arange_val_f64(start, step, i);
            int hit = reverse ? sym_cmp_f64(v, arr[i], cmp_op) : sym_cmp_f64(arr[i], v, cmp_op);
            if (hit) {
                bits |= (UINT64_C(1) << (i - base));
            }
        }
        words[w] = bits;
    }
}

void
sym_arange_cmp_bitmask_i64(const int64_t *arr, int64_t start, int64_t step,
                           int cmp_op, int reverse, uint64_t *words, size_t n)
{
    size_t nwords = (n + 63) / 64;
    uint64_t cur = (uint64_t)start;
    uint64_t ustep = (uint64_t)step;
    for (size_t w = 0; w < nwords; w++) {
        size_t base = w * 64;
        size_t end = (base + 64 < n) ? base + 64 : n;
        uint64_t bits = 0;
        for (size_t i = base; i < end; i++) {
            int64_t v = (int64_t)cur;
            cur += ustep;
            int hit = reverse ? sym_cmp_i64(v, arr[i], cmp_op) : sym_cmp_i64(arr[i], v, cmp_op);
            if (hit) {
                bits |= (UINT64_C(1) << (i - base));
            }
        }
        words[w] = bits;
    }
}

int
sym_repeat_binop_f64(const double *arr, const double *src, size_t src_n,
                     size_t repeats, int op, int reverse, double *out)
{
    sym_fp_flags_clear_read_start();
    for (size_t s = 0; s < src_n; s++) {
        double v = src[s];
        const double *ap = arr + s * repeats;
        double *optr = out + s * repeats;
        for (size_t r = 0; r < repeats; r++) {
            optr[r] = reverse ? sym_apply_f64(v, ap[r], op) : sym_apply_f64(ap[r], v, op);
        }
    }
    return sym_fp_flags_end();
}

int
sym_repeat_axis1_binop_f64(const double *arr, const double *src, size_t rows,
                           size_t cols, size_t repeats, int op, int reverse, double *out)
{
    sym_fp_flags_clear_read_start();
    size_t row_stride = cols * repeats;
    for (size_t i = 0; i < rows; i++) {
        const double *srow = src + i * cols;
        const double *arow = arr + i * row_stride;
        double *orow = out + i * row_stride;
        for (size_t j = 0; j < cols; j++) {
            double v = srow[j];
            const double *ap = arow + j * repeats;
            double *optr = orow + j * repeats;
            for (size_t r = 0; r < repeats; r++) {
                optr[r] = reverse ? sym_apply_f64(v, ap[r], op) : sym_apply_f64(ap[r], v, op);
            }
        }
    }
    return sym_fp_flags_end();
}

int
sym_repeat_axis0_binop_f64(const double *arr, const double *src, size_t rows,
                           size_t cols, size_t repeats, int op, int reverse, double *out)
{
    sym_fp_flags_clear_read_start();
    for (size_t i = 0; i < rows; i++) {
        const double *srow = src + i * cols;
        for (size_t r = 0; r < repeats; r++) {
            size_t row_off = (i * repeats + r) * cols;
            const double *arow = arr + row_off;
            double *orow = out + row_off;
            for (size_t j = 0; j < cols; j++) {
                double v = srow[j];
                orow[j] = reverse ? sym_apply_f64(v, arow[j], op) : sym_apply_f64(arow[j], v, op);
            }
        }
    }
    return sym_fp_flags_end();
}
