// The C library's atan2f, element by element: what np.arctan2 on float32 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
float atan2f(float, float);

void arctan2_inexact_f32(const float *y, const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = atan2f(y[i], x[i]);
    }
}
