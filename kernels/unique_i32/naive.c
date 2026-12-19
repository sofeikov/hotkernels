// Writes the distinct values of x in [lo, lo + span) to out, ascending, and returns how many. Other elements are ignored.
// out is the table: a one marks each value present, then the marked values are moved to its front.
size_t unique_i32(const int32_t *x, int32_t *out, size_t n, int64_t lo, size_t span) {
    for (size_t j = 0; j < span; j++) out[j] = 0;
    for (size_t i = 0; i < n; i++) {
        const uint64_t offset = (uint64_t)(int64_t)x[i] - (uint64_t)lo;
        if (offset < span) out[offset] = 1;
    }
    size_t count = 0;
    for (size_t j = 0; j < span; j++) {
        if (out[j]) out[count++] = (int32_t)(lo + (int64_t)j);
    }
    return count;
}
