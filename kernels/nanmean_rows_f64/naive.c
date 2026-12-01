// bottleneck's nanmean(a, axis=1) over the matrix whose element (i, j) is
// a[i * step + j], for j < cols and as many rows as fit in n elements.
// Writes one mean per row to out and returns the number of rows, 0 with none.
//
// Each row is summed in order from +0.0, NaN skipped, as bottleneck sums it,
// so the result is bottleneck's bit for bit. bottleneck finishes one row
// before starting the next and each addition waits for the one before. Here
// a block of rows is carried at once, one accumulator each, a column at a
// time: the additions of a column are independent and overlap. A NaN adds
// +0.0 instead of being skipped, which is the same: the sum starts at +0.0,
// never becomes -0.0, and x + 0.0 is x.
#define BLOCK 8
// bottleneck's NaN for a row with no number: NPY_NAN, the positive quiet NaN.
// Spelled as the compiler's constant, which is that NaN everywhere; 0.0 / 0.0
// would give a negative one on x86-64.
#define POSITIVE_NAN __builtin_nan("")

size_t nanmean_rows_f64(const double *a, double *out, size_t n, size_t cols, size_t step) {
    if (n < cols) return 0;
    size_t rows = (n - cols) / step + 1;
    for (size_t i0 = 0; i0 < rows; i0 += BLOCK) {
        size_t h = rows - i0 < BLOCK ? rows - i0 : BLOCK;
        const double *row[BLOCK];
        double sum[BLOCK];
        int64_t count[BLOCK];
        for (size_t k = 0; k < h; k++) {
            row[k] = a + (i0 + k) * step;
            sum[k] = 0.0;
            count[k] = 0;
        }
        for (size_t j = 0; j < cols; j++) {
            for (size_t k = 0; k < h; k++) {
                double v = row[k][j];
                int present = v == v;
                sum[k] += present ? v : 0.0;
                count[k] += present;
            }
        }
        for (size_t k = 0; k < h; k++) out[i0 + k] = count[k] > 0 ? sum[k] / (double)count[k] : POSITIVE_NAN;
    }
    return rows;
}
