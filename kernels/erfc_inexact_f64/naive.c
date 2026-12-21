// The C library's erfc, element by element.
double erfc(double);

void erfc_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = erfc(x[i]);
    }
}
