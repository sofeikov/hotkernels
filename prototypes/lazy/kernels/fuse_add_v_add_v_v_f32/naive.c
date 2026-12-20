// out[i] = a[i] + (b[i] + c[i]), every operation rounded by itself, in that order.
//
// The pragma keeps the compiler from fusing a product and a sum into one
// multiply-add, which rounds once and gives other bits than NumPy's passes.
#pragma STDC FP_CONTRACT OFF

void fuse_add_v_add_v_v_f32(
    const float *a,
    const float *b,
    const float *c,
    float *out,
    size_t n
) {
    for (size_t i = 0; i < n; i++) {
        out[i] = a[i] + (b[i] + c[i]);
    }
}
