// Reference float32 logistic sigmoid using the C library's expf.
float expf(float);

void expit_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}
