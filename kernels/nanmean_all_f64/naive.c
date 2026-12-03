// bottleneck's nanmean(a) over the n >= 1 elements of a, in memory order.
//
// The elements are summed in order from +0.0, NaN skipped, as bottleneck sums
// them, so the result is bottleneck's bit for bit. A NaN adds +0.0 instead of
// being skipped, which is the same: the sum starts at +0.0, never becomes
// -0.0, and x + 0.0 is x. The choice of what to add is off the chain of
// additions; bottleneck's branch is on it.
// bottleneck's NaN when there is no number: NPY_NAN, the positive quiet NaN.
// Spelled as the compiler's constant, which is that NaN everywhere; 0.0 / 0.0
// would give a negative one on x86-64.
#define POSITIVE_NAN __builtin_nan("")

double nanmean_all_f64(const double *a, size_t n) {
    double sum = 0.0;
    int64_t count = 0;
    for (size_t i = 0; i < n; i++) {
        double v = a[i];
        int present = v == v;
        sum += present ? v : 0.0;
        count += present;
    }
    return count > 0 ? sum / (double)count : POSITIVE_NAN;
}
