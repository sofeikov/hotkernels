// Takes out[i] from a where c[i] is non-zero and from b where it is zero.
void where_f64(const bool *c, const double *a, const double *b, double *out, size_t n) {
    const unsigned char *bytes = (const unsigned char *)c;
    for (size_t i = 0; i < n; i++) {
        out[i] = bytes[i] ? a[i] : b[i];
    }
}
