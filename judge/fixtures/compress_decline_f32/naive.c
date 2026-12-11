// Copies x[i] to out wherever mask[i] is 1, declining with HK_KERNEL_DECLINED
// if any byte of mask is above 1.
size_t compress_decline_f32(const float *x, const bool *mask, float *out, size_t n) {
    const unsigned char *bytes = (const unsigned char *)mask;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char b = bytes[i];
        if (b > 1) return HK_KERNEL_DECLINED;
        if (b) out[k++] = x[i];
    }
    return k;
}
