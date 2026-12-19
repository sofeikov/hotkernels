// The C library's tanh, element by element: what np.tanh on float64 calls.
double tanh(double);

void tanh_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = tanh(x[i]);
    }
}
