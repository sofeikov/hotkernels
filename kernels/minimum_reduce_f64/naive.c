// Minimum that propagates NaN, np.minimum.reduce(x): the smallest element, and a NaN
// if any element is one. n is at least 1.
//
// Within the spec's domain every order of the elements gives NumPy's bits, and every
// NaN has one bit pattern, so this returns the first NaN it meets.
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

size_t minimum_reduce_f64(const double *x, double *result, size_t n) {
    if (is_signalling_nan(x[0])) {
        return HK_KERNEL_DECLINED;
    }
    double r = x[0];
    for (size_t i = 1; i < n && r == r; i++) {
        double v = x[i];
        if (is_signalling_nan(v)) {
            return HK_KERNEL_DECLINED;
        }
        // A NaN element or a smaller value replaces the minimum so far.
        if (v != v || v < r) {
            r = v;
        }
    }
    *result = r;
    return 0;
}
