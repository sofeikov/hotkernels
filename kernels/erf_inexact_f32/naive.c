// The C library's erff, element by element.
float erff(float);

void erf_inexact_f32(const float *x, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = erff(x[i]);
    }
}
