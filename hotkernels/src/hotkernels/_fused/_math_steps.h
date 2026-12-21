/* Thin C tile wrappers for binary clean-room math kernels with one scalar operand.
 *
 * Included by the generated `_fused_kernels.h` after the `extern` declarations
 * of the assembly math kernels and before `KERNELS[]`. Each wrapper has the
 * `(const T *, T *, size_t, T)` ABI used by `call_kernel_step` for `vectors=1,
 * scalars=1` steps and feeds the scalar in 256-element L1 stack blocks so it
 * stays resident in L1 cache and never allocates heap memory.
 */
#ifndef HK_FUSED_MATH_STEPS_H
#define HK_FUSED_MATH_STEPS_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Matches `POW_INT_MAX_ABS_K` in `_binding/hook_loop.c`. */
#define HK_FUSED_POW_INT_MAX_ABS_K 16
/* Stack tile length for broadcast scalar operands (256 doubles = 2 KiB). */
#define HK_FUSED_MATH_SCALAR_BLOCK 256

/* Backing assembly kernels assembled into `_fused` alongside the exact fused kernels. */
extern void pow_int_inexact_f64(const double *x, double *out, size_t n, int64_t k);
extern void pow_inexact_f64(const double *x, const double *y, double *out, size_t n);
extern void atan2_inexact_f64(const double *y, const double *x, double *out, size_t n);
extern void hypot_inexact_f64(const double *x, const double *y, double *out, size_t n);
extern void arctan2_inexact_f32(const float *y, const float *x, float *out, size_t n);

static void
fused_pow_vs_inexact_f64(const double *x, double *out, size_t n, double y_val)
{
    uint64_t y_bits;
    memcpy(&y_bits, &y_val, sizeof(y_bits));
    int y_finite = (y_bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
    if (y_finite && y_val >= -(double)HK_FUSED_POW_INT_MAX_ABS_K
        && y_val <= (double)HK_FUSED_POW_INT_MAX_ABS_K && trunc(y_val) == y_val) {
        int64_t k = (int64_t)y_val;
        if (k >= 2 || k <= -2) {
            pow_int_inexact_f64(x, out, n, k);
            return;
        }
    }
    double y_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        y_buf[i] = y_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        pow_inexact_f64(x + done, y_buf, out + done, m);
        done += m;
    }
}

static void
fused_pow_sv_inexact_f64(const double *y, double *out, size_t n, double x_val)
{
    double x_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        x_buf[i] = x_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        pow_inexact_f64(x_buf, y + done, out + done, m);
        done += m;
    }
}

static void
fused_atan2_vs_inexact_f64(const double *y, double *out, size_t n, double x_val)
{
    double x_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        x_buf[i] = x_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        atan2_inexact_f64(y + done, x_buf, out + done, m);
        done += m;
    }
}

static void
fused_atan2_sv_inexact_f64(const double *x, double *out, size_t n, double y_val)
{
    double y_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        y_buf[i] = y_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        atan2_inexact_f64(y_buf, x + done, out + done, m);
        done += m;
    }
}

static void
fused_hypot_vs_inexact_f64(const double *x, double *out, size_t n, double y_val)
{
    double y_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        y_buf[i] = y_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        hypot_inexact_f64(x + done, y_buf, out + done, m);
        done += m;
    }
}

static void
fused_hypot_sv_inexact_f64(const double *y, double *out, size_t n, double x_val)
{
    double x_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        x_buf[i] = x_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        hypot_inexact_f64(x_buf, y + done, out + done, m);
        done += m;
    }
}

static void
fused_arctan2_vs_inexact_f32(const float *y, float *out, size_t n, float x_val)
{
    float x_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        x_buf[i] = x_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        arctan2_inexact_f32(y + done, x_buf, out + done, m);
        done += m;
    }
}

static void
fused_arctan2_sv_inexact_f32(const float *x, float *out, size_t n, float y_val)
{
    float y_buf[HK_FUSED_MATH_SCALAR_BLOCK];
    size_t fill = n < HK_FUSED_MATH_SCALAR_BLOCK ? n : HK_FUSED_MATH_SCALAR_BLOCK;
    for (size_t i = 0; i < fill; i++) {
        y_buf[i] = y_val;
    }
    for (size_t done = 0; done < n;) {
        size_t m = n - done < HK_FUSED_MATH_SCALAR_BLOCK ? n - done : HK_FUSED_MATH_SCALAR_BLOCK;
        arctan2_inexact_f32(y_buf, x + done, out + done, m);
        done += m;
    }
}

#endif /* HK_FUSED_MATH_STEPS_H */
