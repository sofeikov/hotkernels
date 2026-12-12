// The C library's cos, element by element: what np.cos on float64 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
double cos(double);

void cos_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = cos(x[i]);
    }
}
