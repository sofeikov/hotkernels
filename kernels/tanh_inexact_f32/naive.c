// The C library's tanhf, element by element: what np.tanh on float32 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
float tanhf(float);

void tanh_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = tanhf(x[i]);
    }
}
