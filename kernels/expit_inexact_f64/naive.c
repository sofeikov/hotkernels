// Reference logistic sigmoid using the C library's exp.
double exp(double);

void expit_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = 1.0 / (1.0 + exp(-x[i]));
    }
}
