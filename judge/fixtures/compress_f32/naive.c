// Copies x[i] to out wherever mask[i] is true. Returns how many were copied.
// The mask is read as bytes, not as bool, so bytes from 2 to 255 count as True.
size_t compress_f32(const float *x, const bool *mask, float *out, size_t n) {
    const unsigned char *bytes = (const unsigned char *)mask;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (bytes[i]) out[k++] = x[i];
    }
    return k;
}
