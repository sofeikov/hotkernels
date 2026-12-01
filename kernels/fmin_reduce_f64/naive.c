// Minimum that ignores NaN, np.fmin.reduce(x): the smallest element that is not a
// NaN, and a NaN only if every element is one. n is at least 1.
//
// Within the spec's domain every order of the elements gives NumPy's bits, so this
// takes them from x[0] on. The comparison is written out because the C library's
// fmin() is not declared here.
double fmin_reduce_f64(const double *x, size_t n) {
    double r = x[0];
    for (size_t i = 1; i < n; i++) {
        double v = x[i];
        // An element replaces a NaN and a larger value; a NaN element changes nothing.
        if (r != r || v < r) {
            r = v;
        }
    }
    return r;
}
