// bottleneck's nanmax(a, axis=1) over the matrix whose element (i, j) is
// a[i * step + j], for j < cols and as many rows as fit in n elements.
// Writes the largest element of each row to out and returns the number of
// rows, 0 with none.
//
// bottleneck starts each row at -inf and replaces it with each element `v`
// in order for which `v >= extreme`: a NaN never compares, and among equal
// elements the last wins, which decides the sign of a zero result. A row
// where no comparison held gives NaN. Every result other than a zero has one
// bit pattern among the elements equal to it, so only a zero depends on the
// order. Here each row is taken LANES elements at a time, each lane keeping
// bottleneck's test, so the compiler makes vector code of it; then a zero
// result is given the sign of the row's last zero, and a result of -inf is
// kept only if the row holds a number.
#define LANES 8
// bottleneck's NaN for a row with no number: NPY_NAN, the positive quiet NaN.
// Spelled as the compiler's constant, which is that NaN everywhere.
#define POSITIVE_NAN __builtin_nan("")
#define INF __builtin_inf()

// bottleneck's nanmax of the m >= 1 elements at x.
static inline double row_max(const double *x, size_t m) {
    double extreme[LANES];
    for (size_t k = 0; k < LANES; k++) extreme[k] = -INF;
    size_t i = 0;
    for (; i + LANES <= m; i += LANES) {
        for (size_t k = 0; k < LANES; k++) {
            double v = x[i + k];
            extreme[k] = v >= extreme[k] ? v : extreme[k];
        }
    }
    double r = -INF;
    for (; i < m; i++) r = x[i] >= r ? x[i] : r;
    // The lanes hold no NaN, so this is the largest value whatever its sign.
    for (size_t k = 0; k < LANES; k++) r = extreme[k] >= r ? extreme[k] : r;
    if (r == 0.0) {
        // bottleneck's zero is the row's last one.
        size_t j = m;
        while (x[--j] != 0.0) {}
        return x[j];
    }
    if (r == -INF) {
        // Every element is -inf or NaN: -inf if one is -inf, else NaN.
        for (size_t j = 0; j < m; j++) {
            if (x[j] == x[j]) return -INF;
        }
        return POSITIVE_NAN;
    }
    return r;
}

size_t nanmax_rows_f64(const double *a, double *out, size_t n, size_t cols, size_t step) {
    if (n < cols) return 0;
    size_t rows = (n - cols) / step + 1;
    for (size_t i = 0; i < rows; i++) out[i] = row_max(a + i * step, cols);
    return rows;
}
