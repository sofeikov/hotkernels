// Maximum that propagates NaN, np.maximum.reduce(x): the largest element, and a NaN
// if any element is one. n is at least 1.
//
// Within the spec's domain every order of the elements gives NumPy's bits, and every
// NaN has one bit pattern, so this returns the first NaN it meets.
double maximum_reduce_f64(const double *x, size_t n) {
    double r = x[0];
    for (size_t i = 1; i < n && r == r; i++) {
        double v = x[i];
        // A NaN element or a larger value replaces the maximum so far.
        if (v != v || v > r) {
            r = v;
        }
    }
    return r;
}
