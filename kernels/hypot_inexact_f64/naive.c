// The C library's hypot, element by element: what np.hypot on float64 calls.
double hypot(double, double);

void hypot_inexact_f64(const double *x, const double *y, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = hypot(x[i], y[i]);
    }
}
