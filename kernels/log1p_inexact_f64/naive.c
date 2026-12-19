// The C library's log1p, element by element: what np.log1p on float64 calls.
double log1p(double);

void log1p_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = log1p(x[i]);
    }
}
