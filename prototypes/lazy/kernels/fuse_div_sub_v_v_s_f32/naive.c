// out[i] = (a[i] - b[i]) / s0, every operation rounded by itself, in that order.
//
// The pragma keeps the compiler from fusing a product and a sum into one
// multiply-add, which rounds once and gives other bits than NumPy's passes.
#pragma STDC FP_CONTRACT OFF

void fuse_div_sub_v_v_s_f32(
    const float *a,
    const float *b,
    float *out,
    size_t n,
    float s0
) {
    for (size_t i = 0; i < n; i++) {
        out[i] = (a[i] - b[i]) / s0;
    }
}
