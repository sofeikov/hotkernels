// The C library's atan2, element by element: what np.arctan2 on float64 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here. It is the C library's own, which makes this reference
// NumPy's computation wherever NumPy calls the C library, whatever algorithm
// that library uses.
double atan2(double, double);

void atan2_f64(const double *y, const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = atan2(y[i], x[i]);
    }
}
