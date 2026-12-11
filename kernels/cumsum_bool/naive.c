// Running count of the non-zero elements: out[i] is how many of mask[0..i] are non-zero.
void cumsum_bool(const bool *mask, int64_t *out, size_t n) {
    const unsigned char *bytes = (const unsigned char *)mask;
    int64_t s = 0;
    for (size_t i = 0; i < n; i++) {
        s += bytes[i] != 0;
        out[i] = s;
    }
}
