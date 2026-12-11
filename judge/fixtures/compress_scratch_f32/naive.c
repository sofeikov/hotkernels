// Copies x[i] to out wherever mask[i] is true. Returns how many were copied.
//
// Branchless: every element is stored at the current output position, and the
// position advances only when the element is selected. An unselected element is
// overwritten by the next store. The last store, if unselected, stays behind
// just past the returned count, which is why `out` is a scratch buffer. The
// store never passes the capacity, because k never runs ahead of i.
size_t compress_scratch_f32(const float *x, const bool *mask, float *out, size_t n) {
    const unsigned char *bytes = (const unsigned char *)mask;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        out[k] = x[i];
        k += bytes[i] != 0;
    }
    return k;
}
