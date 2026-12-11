// Running maximum that propagates NaN: out[i] is the largest of x[0..i], and a NaN
// from the first NaN on. Within the spec's domain every NaN has one bit pattern, so
// the first NaN is the one that stays.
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

size_t cummax_f64(const double *x, double *out, size_t n) {
    if (n == 0) {
        return 0;
    }
    if (is_signalling_nan(x[0])) {
        return HK_KERNEL_DECLINED;
    }
    double m = x[0];
    out[0] = m;
    for (size_t i = 1; i < n; i++) {
        double v = x[i];
        if (m == m && is_signalling_nan(v)) {
            return HK_KERNEL_DECLINED;
        }
        // While the maximum is a number, a NaN element or a larger value replaces it.
        if (m == m && (v != v || v > m)) {
            m = v;
        }
        out[i] = m;
    }
    return 0;
}
