// Writes value to x[i] wherever mask[i] is non-zero. Other elements are left as they are.
// Read mask as unsigned bytes: a NumPy boolean array can hold bytes above 1,
// which C leaves undefined to read through `const bool *`.
void maskfill_f64(double *x, const bool *mask, size_t n, double value) {
    const unsigned char *bytes = (const unsigned char *)mask;
    for (size_t i = 0; i < n; i++) {
        if (bytes[i]) x[i] = value;
    }
}
