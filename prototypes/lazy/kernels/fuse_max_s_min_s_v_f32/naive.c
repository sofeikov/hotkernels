// out[i] = larger(s0, smaller(s1, a[i])), every operation rounded by itself, in that order.
//
// The pragma keeps the compiler from fusing a product and a sum into one
// multiply-add, which rounds once and gives other bits than NumPy's passes.
#pragma STDC FP_CONTRACT OFF

#if defined(__x86_64__)
// `np.maximum` on x86-64: the processor's `maxps` with a NaN of the first number carried through. A NaN if
// either is one, the first's if both are; of two zeros, the second, whichever its sign.
static inline float larger(float x, float y) {
    return x != x ? x : (x > y ? x : y);
}
#else
// `np.maximum`: the larger of two numbers; of two zeros the positive one; a NaN if either is one, the first's
// if both are. C's `fmax` gives the number where one operand is a NaN, which is another function.
static inline float larger(float x, float y) {
    if (x > y) return x;
    if (y > x) return y;
    if (x == y) return x != 0.0f ? x : x + y;
    return x != x ? x : y;
}
#endif

#if defined(__x86_64__)
// `np.minimum` on x86-64: the processor's `minps` with a NaN of the first number carried through. A NaN if
// either is one, the first's if both are; of two zeros, the second, whichever its sign.
static inline float smaller(float x, float y) {
    return x != x ? x : (x < y ? x : y);
}
#else
// `np.minimum`: the smaller of two numbers; of two zeros the negative one; a NaN if either is one, the first's
// if both are.
static inline float smaller(float x, float y) {
    if (x < y) return x;
    if (y < x) return y;
    if (x == y) return x != 0.0f ? x : -((-x) + (-y));
    return x != x ? x : y;
}
#endif

void fuse_max_s_min_s_v_f32(
    const float *a,
    float *out,
    size_t n,
    float s0,
    float s1
) {
    for (size_t i = 0; i < n; i++) {
        out[i] = larger(s0, smaller(s1, a[i]));
    }
}
