// Minimum that ignores NaN, np.fmin.reduce(x): the smallest element that is not a
// NaN, and a NaN only if every element is one. n is at least 1.
//
// Within the spec's domain every order of the elements gives NumPy's bits, so this
// takes them from x[0] on. The comparison is written out because the C library's
// fmin() is not declared here.
#include <string.h>

// Quiet bit of an IEEE 754 float64 NaN: clear for a signalling NaN.
#define F64_QUIET_BIT 0x0008000000000000ULL

static int is_signalling_nan(double v) {
    if (v == v) {
        return 0;
    }
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & F64_QUIET_BIT) == 0;
}

size_t fmin_reduce_f64(const double *x, double *result, size_t n) {
    if (is_signalling_nan(x[0])) {
        return HK_KERNEL_DECLINED;
    }
    double r = x[0];
    for (size_t i = 1; i < n; i++) {
        double v = x[i];
        if (is_signalling_nan(v)) {
            return HK_KERNEL_DECLINED;
        }
        // An element replaces a NaN and a larger value; a NaN element changes nothing.
        if (r != r || v < r) {
            r = v;
        }
    }
    *result = r;
    return 0;
}
