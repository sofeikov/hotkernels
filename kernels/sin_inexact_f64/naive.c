// The C library's sin, element by element: what np.sin on float64 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
double sin(double);

void sin_inexact_f64(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = sin(x[i]);
    }
}
