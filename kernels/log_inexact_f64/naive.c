// The C library's log, element by element: what np.log on float64 calls.
double log(double);

void log_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = log(x[i]);
    }
}
