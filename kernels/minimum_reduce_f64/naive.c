// Minimum that propagates NaN, np.minimum.reduce(x): the smallest element, and a NaN
// if any element is one. n is at least 1.
//
// Within the spec's domain every order of the elements gives NumPy's bits, and every
// NaN has one bit pattern, so this returns the first NaN it meets.
double minimum_reduce_f64(const double *x, size_t n) {
    double r = x[0];
    for (size_t i = 1; i < n && r == r; i++) {
        double v = x[i];
        // A NaN element or a smaller value replaces the minimum so far.
        if (v != v || v < r) {
            r = v;
        }
    }
    return r;
}
