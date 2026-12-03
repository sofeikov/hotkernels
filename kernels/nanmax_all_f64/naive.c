// bottleneck's nanmax(a) over the n >= 1 elements of a, in memory order.
//
// bottleneck starts at -inf and replaces it with each element `v` in order
// for which `v >= extreme`: a NaN never compares, and among equal elements the
// last wins, which decides the sign of a zero result. When no comparison held
// the result is NaN. Every result other than a zero has one bit pattern among
// the elements equal to it, so only a zero depends on the order. Here the
// elements are taken LANES at a time, each lane keeping bottleneck's test, so
// the compiler makes vector code of it; then a zero result is given the sign
// of the last zero, and a result of -inf is kept only if a number is present.
#define LANES 8
// bottleneck's NaN when there is no number: NPY_NAN, the positive quiet NaN.
// Spelled as the compiler's constant, which is that NaN everywhere.
#define POSITIVE_NAN __builtin_nan("")
#define INF __builtin_inf()

double nanmax_all_f64(const double *a, size_t n) {
    double extreme[LANES];
    for (size_t k = 0; k < LANES; k++) extreme[k] = -INF;
    size_t i = 0;
    for (; i + LANES <= n; i += LANES) {
        for (size_t k = 0; k < LANES; k++) {
            double v = a[i + k];
            extreme[k] = v >= extreme[k] ? v : extreme[k];
        }
    }
    double r = -INF;
    for (; i < n; i++) r = a[i] >= r ? a[i] : r;
    // The lanes hold no NaN, so this is the largest value whatever its sign.
    for (size_t k = 0; k < LANES; k++) r = extreme[k] >= r ? extreme[k] : r;
    if (r == 0.0) {
        // bottleneck's zero is the last one.
        size_t j = n;
        while (a[--j] != 0.0) {}
        return a[j];
    }
    if (r == -INF) {
        // Every element is -inf or NaN: -inf if one is -inf, else NaN.
        for (size_t j = 0; j < n; j++) {
            if (a[j] == a[j]) return -INF;
        }
        return POSITIVE_NAN;
    }
    return r;
}
