// Running maximum that propagates NaN: out[i] is the largest of x[0..i], and a NaN
// from the first NaN on. Within the spec's domain every NaN has one bit pattern, so
// the first NaN is the one that stays.
void cummax_f64(const double *x, double *out, size_t n) {
    if (n == 0) {
        return;
    }
    double m = x[0];
    out[0] = m;
    for (size_t i = 1; i < n; i++) {
        double v = x[i];
        // While the maximum is a number, a NaN element or a larger value replaces it.
        if (m == m && (v != v || v > m)) {
            m = v;
        }
        out[i] = m;
    }
}
