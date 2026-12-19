// The C library's expf, element by element: what np.exp on float32 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
float expf(float);

void exp_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = expf(x[i]);
    }
}
