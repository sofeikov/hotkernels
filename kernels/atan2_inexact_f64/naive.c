// The C library's atan2, element by element: what np.arctan2 on float64 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
double atan2(double, double);

void atan2_inexact_f64(const double *y, const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = atan2(y[i], x[i]);
    }
}
