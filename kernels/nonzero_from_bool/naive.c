// Writes start plus the index of every true element of mask to out, ascending.
// Returns how many.
//
// nonzero_bool with the first index given: branchless, every index is stored,
// and the output position advances only when the element is true. `out` is a
// scratch buffer.
size_t nonzero_from_bool(const bool *mask, int64_t *out, size_t n, size_t start) {
    const unsigned char *bytes = (const unsigned char *)mask;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        out[k] = (int64_t)(start + i);
        k += bytes[i] != 0;
    }
    return k;
}
