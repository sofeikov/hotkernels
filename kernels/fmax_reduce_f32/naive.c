// Maximum that ignores NaN, np.fmax.reduce(x) on float32: the largest element that is
// not a NaN, and a NaN only if every element is one. n is at least 1.
//
// Within the spec's domain every order of the elements gives NumPy's bits, so this
// takes them from x[0] on. The comparison is written out because the C library's
// fmaxf() is not declared here.
#include <string.h>

// Quiet bit of an IEEE 754 float32 NaN: clear for a signalling NaN.
#define F32_QUIET_BIT 0x00400000U

static int is_signalling_nan(float v) {
    if (v == v) {
        return 0;
    }
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & F32_QUIET_BIT) == 0;
}

size_t fmax_reduce_f32(const float *x, float *result, size_t n) {
    if (is_signalling_nan(x[0])) {
        return HK_KERNEL_DECLINED;
    }
    float r = x[0];
    for (size_t i = 1; i < n; i++) {
        float v = x[i];
        if (is_signalling_nan(v)) {
            return HK_KERNEL_DECLINED;
        }
        // An element replaces a NaN and a smaller value; a NaN element changes nothing.
        if (r != r || v > r) {
            r = v;
        }
    }
    *result = r;
    return 0;
}
