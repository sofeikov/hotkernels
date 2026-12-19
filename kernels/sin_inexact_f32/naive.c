// The C library's sinf, element by element: what np.sin on float32 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
float sinf(float);

void sin_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = sinf(x[i]);
    }
}
