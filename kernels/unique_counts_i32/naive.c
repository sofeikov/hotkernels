// Counts how many elements of x equal each value from lo to lo + span - 1, into counts[value - lo]. Other elements are ignored.
void unique_counts_i32(const int32_t *x, int64_t *counts, size_t n, int64_t lo, size_t span) {
    for (size_t j = 0; j < span; j++) counts[j] = 0;
    for (size_t i = 0; i < n; i++) {
        const uint64_t offset = (uint64_t)(int64_t)x[i] - (uint64_t)lo;
        if (offset < span) counts[offset]++;
    }
}
