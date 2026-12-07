// The running sum of x, accumulated left to right in float32, as NumPy does.
void running_sum_f32(const float *x, float *out, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        // The first element is stored as it is, so that a -0.0 stays -0.0.
        sum = i ? sum + x[i] : x[i];
        out[i] = sum;
    }
}
