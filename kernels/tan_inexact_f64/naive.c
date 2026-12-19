// The C library's tan, element by element: what np.tan on float64 calls.
double tan(double);

void tan_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = tan(x[i]);
    }
}
