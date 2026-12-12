// The C library's cbrt, element by element: what np.cbrt on float64 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
double cbrt(double);

void cbrt_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = cbrt(x[i]);
    }
}
