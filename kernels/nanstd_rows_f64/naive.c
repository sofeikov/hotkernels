// bottleneck's nanstd(a, axis=1, ddof=ddof) over the matrix whose element
// (i, j) is a[i * step + j], for j < cols and as many rows as fit in n
// elements. Writes one standard deviation per row to out and returns the
// number of rows, 0 with none.
//
// Two passes over each row in order, as bottleneck makes them: the sum from
// +0.0 and the count of the elements that are not NaN; then, if the count
// exceeds ddof, the sum from +0.0 of the squared differences from the mean,
// and sqrt(sum / (count - ddof)). Here a block of rows is carried at once, a
// column at a time, so the additions of a column are independent and
// overlap. A NaN adds +0.0 instead of being skipped, which is the same: each
// sum starts at +0.0, never becomes -0.0, and x + 0.0 is x.
#define BLOCK 8
// bottleneck's NaN for a row with no result: NPY_NAN, the positive quiet NaN.
// Spelled as the compiler's constant, which is that NaN everywhere.
#define POSITIVE_NAN __builtin_nan("")

// The compiler must not fuse a multiply and an add on its own: where
// bottleneck's build does not, the two roundings are part of the result.
#pragma STDC FP_CONTRACT OFF

// bottleneck's `asum += ai * ai` as its build for this architecture computes
// it. On ARM64 clang contracts it into one fused multiply-add, rounded once
// (the wheel's nanstd_one_float64 has `fmadd d3, d3, d3, d0`). On x86-64 a
// build for the baseline instruction set has no fused multiply-add, so the
// square is rounded and then the sum.
static inline double add_square(double d, double sum) {
#if defined(__aarch64__)
    return __builtin_fma(d, d, sum);
#else
    double square = d * d;
    return sum + square;
#endif
}

size_t nanstd_rows_f64(const double *a, double *out, size_t n, size_t cols, size_t step, int64_t ddof) {
    if (n < cols) return 0;
    size_t rows = (n - cols) / step + 1;
    for (size_t i0 = 0; i0 < rows; i0 += BLOCK) {
        size_t h = rows - i0 < BLOCK ? rows - i0 : BLOCK;
        const double *row[BLOCK];
        double sum[BLOCK], mean[BLOCK];
        int64_t count[BLOCK];
        for (size_t k = 0; k < h; k++) {
            row[k] = a + (i0 + k) * step;
            sum[k] = 0.0;
            count[k] = 0;
        }
        for (size_t j = 0; j < cols; j++) {
            for (size_t k = 0; k < h; k++) {
                double v = row[k][j];
                int present = v == v;
                sum[k] += present ? v : 0.0;
                count[k] += present;
            }
        }
        // The mean only where bottleneck forms it, so that no division raises
        // a floating-point flag bottleneck's does not. A row whose count does
        // not exceed ddof gets NaN below, whatever the next pass leaves.
        for (size_t k = 0; k < h; k++) {
            mean[k] = count[k] > ddof ? sum[k] / (double)count[k] : 0.0;
            sum[k] = 0.0;
        }
        for (size_t j = 0; j < cols; j++) {
            for (size_t k = 0; k < h; k++) {
                double v = row[k][j];
                double d = v == v ? v - mean[k] : 0.0;
                sum[k] = add_square(d, sum[k]);
            }
        }
        for (size_t k = 0; k < h; k++) {
            out[i0 + k] = count[k] > ddof ? __builtin_sqrt(sum[k] / (double)(count[k] - ddof)) : POSITIVE_NAN;
        }
    }
    return rows;
}
