// The C library's erf, element by element.
double erf(double);

void erf_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = erf(x[i]);
    }
}
