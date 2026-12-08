// bottleneck's nanmean(a) over the n >= 1 elements of a, in memory order.
//
// The elements are summed in order from +0.0, NaN skipped, as bottleneck sums
// them, so the result is bottleneck's bit for bit. A NaN adds +0.0 instead of
// being skipped, which is the same: the sum starts at +0.0, never becomes
// -0.0, and x + 0.0 is x. The choice of what to add is off the chain of
// additions; bottleneck's branch is on it.
// bottleneck's NaN when there is no number: NPY_NAN, the positive quiet NaN.
// Spelled as the compiler's constant, which is that NaN everywhere; 0.0 / 0.0
// would give a negative one on x86-64.
#define POSITIVE_NAN __builtin_nan("")

// a may sit at any byte address: NumPy allows an array whose elements are not
// aligned to their size (a view at an odd byte offset), and the binding passes
// one on. C leaves an access through a misaligned `double *` undefined, and a
// compiler may assume the alignment, so it is read through a type aligned to
// one byte. The machine code is the same on ARM64 and x86-64.
typedef double any_f64 __attribute__((aligned(1)));

double nanmean_all_f64(const double *a, size_t n) {
    const any_f64 *as = (const any_f64 *)a;
    double sum = 0.0;
    int64_t count = 0;
    for (size_t i = 0; i < n; i++) {
        double v = as[i];
        int present = v == v;
        sum += present ? v : 0.0;
        count += present;
    }
    return count > 0 ? sum / (double)count : POSITIVE_NAN;
}
