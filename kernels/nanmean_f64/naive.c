// Mean of a float64 array skipping NaN, np.nanmean(x), with NumPy's result
// bit for bit.
//
// NumPy copies the array with +0.0 in place of every NaN, sums the copy in its
// pairwise order (pairwise_sum in numpy/_core/src/umath/loops_utils.h.src),
// counts the elements that are not NaN and divides. This makes the same
// additions on the same values, reading a NaN as +0.0, and the same division:
//
// - fewer than 8 elements are added one after another;
// - up to BLOCK elements are added into eight running sums, element i into
//   sum i mod 8, starting from the first eight elements; the sums are combined
//   as ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), and the last n mod 8
//   elements are added to that one after another;
// - more than BLOCK elements are split at n / 2 rounded down to a multiple of
//   8, and the sums of the two halves are added;
// - the reduction starts from +0.0: the sum is 0 + pairwise(z, n).
//
// Every addition is a single rounded double addition; the compiler may not
// reassociate them, so this must never be built with -ffast-math.

// Largest number of elements NumPy adds as one block of eight running sums.
#define BLOCK 128
// Number of running sums in a block.
#define LANES 8

// The element as NumPy's copy holds it: +0.0 for a NaN.
static inline double present(double v) {
    return v == v ? v : 0.0;
}

static double pairwise(const double *x, size_t n) {
    if (n < LANES) {
        double s = 0.0;
        for (size_t i = 0; i < n; i++) s += present(x[i]);
        return s;
    }
    if (n <= BLOCK) {
        double r[LANES];
        for (size_t k = 0; k < LANES; k++) r[k] = present(x[k]);
        size_t i = LANES;
        for (; i < n - n % LANES; i += LANES) {
            for (size_t k = 0; k < LANES; k++) r[k] += present(x[i + k]);
        }
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) s += present(x[i]);
        return s;
    }
    size_t half = n / 2;
    half -= half % LANES;
    return pairwise(x, half) + pairwise(x + half, n - half);
}

double nanmean_f64(const double *x, size_t n) {
    size_t count = 0;
    for (size_t i = 0; i < n; i++) count += x[i] == x[i];
    return (0.0 + pairwise(x, n)) / (double)count;
}
