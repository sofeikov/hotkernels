// Writes table[x[i] - lo] to out[i] for each element of x in [lo, lo + span), and -1 for each other element.
void unique_inverse_i32(const int32_t *x, const int64_t *table, int64_t *out, size_t n, int64_t lo, size_t span) {
    for (size_t i = 0; i < n; i++) {
        const uint64_t offset = (uint64_t)(int64_t)x[i] - (uint64_t)lo;
        out[i] = offset < span ? table[offset] : -1;
    }
}
