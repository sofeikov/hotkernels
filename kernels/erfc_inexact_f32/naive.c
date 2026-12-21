// The C library's erfcf, element by element.
float erfcf(float);

void erfc_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = erfcf(x[i]);
    }
}
