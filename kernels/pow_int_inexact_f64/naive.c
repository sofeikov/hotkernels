#include <math.h>
#include <stddef.h>
#include <stdint.h>

void pow_int_inexact_f64(const double *x, double *out, size_t n, int64_t k) {
    double y = (double)k;
    for (size_t i = 0; i < n; i++) {
        out[i] = pow(x[i], y);
    }
}
