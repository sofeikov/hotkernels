// The C library's cosf, element by element: what np.cos on float32 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
float cosf(float);

void cos_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = cosf(x[i]);
    }
}
