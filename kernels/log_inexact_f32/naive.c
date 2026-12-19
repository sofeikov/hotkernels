// The C library's logf, element by element: what np.log on float32 calls.
//
// The package compiles this file without <math.h>, so the function is
// declared here.
float logf(float);

void log_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = logf(x[i]);
    }
}
