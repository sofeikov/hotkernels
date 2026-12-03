// Variance of a float64 array skipping NaN, np.nanvar(x, ddof=ddof), with
// NumPy's result bit for bit. np.nanstd is its square root.
//
// NumPy copies the array with +0.0 in place of every NaN and makes two sums
// of it in its pairwise order (pairwise_sum in
// numpy/_core/src/umath/loops_utils.h.src): the sum of the elements, which
// divided by their count is the mean; then, after subtracting the mean,
// writing +0.0 over the NaNs' places again and squaring in place, the sum of
// the squares, which divided by count - ddof is the variance. This makes the
// same operations on the same values, reading a NaN as +0.0 in the first sum
// and as a square of +0.0 in the second.
//
// The pairwise order:
// - fewer than 8 elements are added one after another;
// - up to BLOCK elements are added into eight running sums, element i into
//   sum i mod 8, starting from the first eight elements; the sums are combined
//   as ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), and the last n mod 8
//   elements are added to that one after another;
// - more than BLOCK elements are split at n / 2 rounded down to a multiple of
//   8, and the sums of the two halves are added;
// - the reduction starts from +0.0: a sum is 0 + pairwise(z, n).
//
// Every operation is rounded once; the compiler may not reassociate them, so
// this must never be built with -ffast-math.

// Largest number of elements NumPy adds as one block of eight running sums.
#define BLOCK 128
// Number of running sums in a block.
#define LANES 8
// NumPy's result when count - ddof is not above zero: np.nan, the positive
// quiet NaN. Spelled as the compiler's constant, which is that NaN everywhere.
#define POSITIVE_NAN __builtin_nan("")

// The square and the add of the second sum are two roundings in NumPy (a
// multiply loop, then a sum); the compiler must not fuse them.
#pragma STDC FP_CONTRACT OFF

// The term element `v` contributes to a sum: v itself, or +0.0 for a NaN, in
// the first sum (mean is NULL); (v - mean)^2, or +0.0 for a NaN, in the second.
static inline double term(double v, const double *mean) {
    if (v != v) return 0.0;
    if (mean == NULL) return v;
    double d = v - *mean;
    double square = d * d;
    return square;
}

static double pairwise(const double *x, size_t n, const double *mean) {
    if (n < LANES) {
        double s = 0.0;
        for (size_t i = 0; i < n; i++) s += term(x[i], mean);
        return s;
    }
    if (n <= BLOCK) {
        double r[LANES];
        for (size_t k = 0; k < LANES; k++) r[k] = term(x[k], mean);
        size_t i = LANES;
        for (; i < n - n % LANES; i += LANES) {
            for (size_t k = 0; k < LANES; k++) r[k] += term(x[i + k], mean);
        }
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) s += term(x[i], mean);
        return s;
    }
    size_t half = n / 2;
    half -= half % LANES;
    return pairwise(x, half, mean) + pairwise(x + half, n - half, mean);
}

double nanvar_f64(const double *x, size_t n, int64_t ddof) {
    size_t count = 0;
    for (size_t i = 0; i < n; i++) count += x[i] == x[i];
    const double mean = (0.0 + pairwise(x, n, NULL)) / (double)count;
    const double squares = 0.0 + pairwise(x, n, &mean);
    // count - ddof in int64, as NumPy forms it; unsigned, so that the
    // subtraction is defined for every ddof.
    const int64_t dof = (int64_t)((uint64_t)count - (uint64_t)ddof);
    if (dof <= 0) return POSITIVE_NAN;
    return squares / (double)dof;
}
