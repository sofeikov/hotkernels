// bottleneck's nanstd(a, ddof=ddof) over the n >= 1 elements of a, in memory
// order.
//
// Two passes in order, as bottleneck makes them: the sum from +0.0 and the
// count of the elements that are not NaN; then, if the count exceeds ddof,
// the sum from +0.0 of the squared differences from the mean, and
// sqrt(sum / (count - ddof)). A NaN adds +0.0 instead of being skipped,
// which is the same: each sum starts at +0.0, never becomes -0.0, and
// x + 0.0 is x. The choice of what to add is off the chain of additions;
// bottleneck's branch is on it.
// bottleneck's NaN when there is no result: NPY_NAN, the positive quiet NaN.
// Spelled as the compiler's constant, which is that NaN everywhere.
#define POSITIVE_NAN __builtin_nan("")

// The compiler must not fuse a multiply and an add on its own: where
// bottleneck's build does not, the two roundings are part of the result.
#pragma STDC FP_CONTRACT OFF

// bottleneck's `asum += ai * ai` as its build for this architecture computes
// it. On ARM64 clang contracts it into one fused multiply-add, rounded once,
// in nanstd_all_float64 as in nanstd_one_float64. On x86-64 a build for the
// baseline instruction set has no fused multiply-add, so the square is
// rounded and then the sum.
static inline double add_square(double d, double sum) {
#if defined(__aarch64__)
    return __builtin_fma(d, d, sum);
#else
    double square = d * d;
    return sum + square;
#endif
}

double nanstd_all_f64(const double *a, size_t n, int64_t ddof) {
    double sum = 0.0;
    int64_t count = 0;
    for (size_t i = 0; i < n; i++) {
        double v = a[i];
        int present = v == v;
        sum += present ? v : 0.0;
        count += present;
    }
    if (count <= ddof) return POSITIVE_NAN;
    double mean = sum / (double)count;
    sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double v = a[i];
        double d = v == v ? v - mean : 0.0;
        sum = add_square(d, sum);
    }
    return __builtin_sqrt(sum / (double)(count - ddof));
}
