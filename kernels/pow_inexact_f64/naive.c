#include <math.h>
#include <stddef.h>

void pow_inexact_f64(const double *x, const double *y, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = pow(x[i], y[i]);
    }
}
