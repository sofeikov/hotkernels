/* Numeric kernels, typed ufunc/matmul dispatchers, and fused scalar loops. */
#include "_replay_internal.h"

/* ------------------------------------------------------------------------- */
/* Bit-exact NumPy pairwise sum and fused kernel dispatch                    */
/* ------------------------------------------------------------------------- */

/* Matches NumPy's `pairwise_sum_DOUBLE` (PW_BLOCKSIZE=128, 8-lane leaf). */
static double
numpy_pairwise_sum_raw(const double *a, npy_intp n)
{
    if (n < 8) {
        double s = 0.0;
        for (npy_intp i = 0; i < n; i++) {
            s += a[i];
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        double r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
        double r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            r0 += a[i + 0];
            r1 += a[i + 1];
            r2 += a[i + 2];
            r3 += a[i + 3];
            r4 += a[i + 4];
            r5 += a[i + 5];
            r6 += a[i + 6];
            r7 += a[i + 7];
        }
        double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; i++) {
            res += a[i];
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_raw(a, m) + numpy_pairwise_sum_raw(a + m, n - m);
}

double
replay_numpy_pairwise_sum(const double *a, npy_intp n)
{
    /* Adding 0.0 matches NumPy's identity init so sum([-0.0, ...]) -> +0.0. */
    return 0.0 + numpy_pairwise_sum_raw(a, n);
}


/* ------------------------------------------------------------------------- */
/* Typed generic operations (float32, complex128, bool, strided views)        */
/* ------------------------------------------------------------------------- */

static float
numpy_pairwise_sum_f32_raw(const float *a, npy_intp n)
{
    if (n < 8) {
        float s = 0.0f;
        for (npy_intp i = 0; i < n; i++) {
            s += a[i];
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        float r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
        float r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            r0 += a[i + 0];
            r1 += a[i + 1];
            r2 += a[i + 2];
            r3 += a[i + 3];
            r4 += a[i + 4];
            r5 += a[i + 5];
            r6 += a[i + 6];
            r7 += a[i + 7];
        }
        float res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; i++) {
            res += a[i];
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_f32_raw(a, m) + numpy_pairwise_sum_f32_raw(a + m, n - m);
}

static inline float
numpy_pairwise_sum_f32(const float *a, npy_intp n)
{
    return 0.0f + numpy_pairwise_sum_f32_raw(a, n);
}

static float
numpy_pairwise_sum_dev2_f32_raw(const float *a, npy_intp n, float mean)
{
    if (n < 8) {
        float s = 0.0f;
        for (npy_intp i = 0; i < n; i++) {
            float d = a[i] - mean;
            s += d * d;
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        float r[8];
        for (int k = 0; k < 8; k++) {
            float d = a[k] - mean;
            r[k] = d * d;
        }
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; k++) {
                float d = a[i + k] - mean;
                r[k] += d * d;
            }
        }
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            float d = a[i] - mean;
            res += d * d;
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_dev2_f32_raw(a, m, mean) +
           numpy_pairwise_sum_dev2_f32_raw(a + m, n - m, mean);
}

static double
numpy_pairwise_sum_dev2_d64_raw(const double *a, npy_intp n, double mean)
{
    if (n < 8) {
        double s = 0.0;
        for (npy_intp i = 0; i < n; i++) {
            double d = a[i] - mean;
            s += d * d;
        }
        return s;
    }
    if (n <= PW_BLOCKSIZE) {
        double r[8];
        for (int k = 0; k < 8; k++) {
            double d = a[k] - mean;
            r[k] = d * d;
        }
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; k++) {
                double d = a[i + k] - mean;
                r[k] += d * d;
            }
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            double d = a[i] - mean;
            res += d * d;
        }
        return res;
    }
    npy_intp m = n / 2;
    return numpy_pairwise_sum_dev2_d64_raw(a, m, mean) +
           numpy_pairwise_sum_dev2_d64_raw(a + m, n - m, mean);
}
PyObject *
replay_make_numpy_scalar_from_slot(const ScalarVal *s, int typenum)
{
    PyArray_Descr *descr = PyArray_DescrFromType(typenum);
    if (descr == NULL) {
        return NULL;
    }
    unsigned char buf[16];
    memset(buf, 0, sizeof(buf));
    scalar_to_bytes(s, typenum, buf);
    PyObject *out = PyArray_Scalar(buf, descr, NULL);
    Py_DECREF(descr);
    return out;
}

static void
aligned_strides(const BufSpec *in, const BufSpec *out, npy_intp *strides)
{
    int shift = out->ndim - in->ndim;
    for (int d = 0; d < out->ndim; d++) {
        int ia = d - shift;
        if (ia < 0 || ia >= in->ndim) {
            strides[d] = 0;
        } else if (in->dims[ia] == 1 && out->dims[d] != 1) {
            strides[d] = 0;
        } else if (in->dims[ia] != 1 && out->dims[d] == 1) {
            strides[d] = 0;
        } else {
            strides[d] = in->strides[ia];
        }
    }
}

void
replay_exec_unary_gen(BufSpec *in, BufSpec *out, PyUFuncGenericFunction fn, void *data,
               int in_type, int out_type)
{
    char *inp = (char *)in->base_ptr;
    char *outp = (char *)out->base_ptr;
    npy_intp in_step = (npy_intp)dtype_itemsize(in_type);
    npy_intp out_step = (npy_intp)dtype_itemsize(out_type);
    BufSpec tmp_in = *in;
    BufSpec tmp_out = *out;
    tmp_in.base_ptr = inp;
    tmp_out.base_ptr = outp;
    if (in->ndim == out->ndim && in->nelems == out->nelems &&
        buf_is_c_contiguous(&tmp_in) && buf_is_c_contiguous(&tmp_out)) {
        char *args[2] = {inp, outp};
        npy_intp dims[1] = {in->nelems};
        npy_intp steps[2] = {in_step, out_step};
        fn(args, dims, steps, data);
        return;
    }
    int nd = out->ndim;
    if (nd == 0) {
        char *args[2] = {inp, outp};
        npy_intp dims[1] = {1};
        npy_intp steps[2] = {0, 0};
        fn(args, dims, steps, data);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp ist[MAX_DIMS] = {0};
    aligned_strides(in, out, ist);
    npy_intp inner = out->dims[nd - 1];
    npy_intp out_inner = out->strides[nd - 1];
    npy_intp in_inner = ist[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= out->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi;
        npy_intp ioff = 0, ooff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % out->dims[d];
            rem /= out->dims[d];
            ioff += coord * ist[d];
            ooff += coord * out->strides[d];
        }
        char *args[2] = {inp + ioff, outp + ooff};
        npy_intp dims[1] = {inner};
        npy_intp steps[2] = {in_inner, out_inner};
        fn(args, dims, steps, data);
    }
}

void
replay_exec_binary_gen(const BufSpec *in0, const BufSpec *in1, BufSpec *out,
                const void *s0, const void *s1, int scalar0, int scalar1,
                PyUFuncGenericFunction fn, void *data,
                int t0, int t1, int tout)
{
    char *base0 = scalar0 ? (char *)s0 : (char *)in0->base_ptr;
    char *base1 = scalar1 ? (char *)s1 : (char *)in1->base_ptr;
    char *outp = (char *)out->base_ptr;
    npy_intp es0 = (npy_intp)dtype_itemsize(t0);
    npy_intp es1 = (npy_intp)dtype_itemsize(t1);
    npy_intp esout = (npy_intp)dtype_itemsize(tout);

    int fast = 1;
    if (!buf_is_c_contiguous(out)) fast = 0;
    if (!scalar0) {
        if (in0->nelems != out->nelems || in0->ndim != out->ndim || !buf_is_c_contiguous(in0)) fast = 0;
    }
    if (!scalar1) {
        if (in1->nelems != out->nelems || in1->ndim != out->ndim || !buf_is_c_contiguous(in1)) fast = 0;
    }
    if (fast) {
        if (scalar0 && scalar1) {
            /* Both scalar: only possible for length-1 output. */
        }
        char *args[3] = {base0, base1, outp};
        npy_intp dims[1] = {out->nelems};
        npy_intp steps[3] = {scalar0 ? 0 : es0, scalar1 ? 0 : es1, esout};
        fn(args, dims, steps, data);
        return;
    }
    int nd = out->ndim;
    if (nd == 0) {
        char *args[3] = {base0, base1, outp};
        npy_intp dims[1] = {1};
        npy_intp steps[3] = {0, 0, 0};
        fn(args, dims, steps, data);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp st0[MAX_DIMS] = {0};
    npy_intp st1[MAX_DIMS] = {0};
    if (scalar0) {
        for (int d = 0; d < nd; d++) st0[d] = 0;
    } else {
        aligned_strides(in0, out, st0);
    }
    if (scalar1) {
        for (int d = 0; d < nd; d++) st1[d] = 0;
    } else {
        aligned_strides(in1, out, st1);
    }
    npy_intp inner = out->dims[nd - 1];
    npy_intp out_inner = out->strides[nd - 1];
    npy_intp a_inner = st0[nd - 1];
    npy_intp b_inner = st1[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= out->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi;
        npy_intp ooff = 0, aoff = 0, boff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % out->dims[d];
            rem /= out->dims[d];
            aoff += coord * st0[d];
            boff += coord * st1[d];
            ooff += coord * out->strides[d];
        }
        char *args[3] = {base0 + aoff, base1 + boff, outp + ooff};
        npy_intp dims[1] = {inner};
        npy_intp steps[3] = {a_inner, b_inner, out_inner};
        fn(args, dims, steps, data);
    }
}

static int
cast_row_fast(const char *sp, int src_type, char *dp, int dst_type, npy_intp n)
{
    if (src_type == NPY_FLOAT && dst_type == NPY_DOUBLE) {
        const float *s = (const float *)sp;
        double *d = (double *)dp;
        for (npy_intp i = 0; i < n; i++) d[i] = (double)s[i];
        return 1;
    }
    if (src_type == NPY_DOUBLE && dst_type == NPY_FLOAT) {
        const double *s = (const double *)sp;
        float *d = (float *)dp;
        for (npy_intp i = 0; i < n; i++) d[i] = (float)s[i];
        return 1;
    }
    if (src_type == NPY_INT64 && dst_type == NPY_DOUBLE) {
        const int64_t *s = (const int64_t *)sp;
        double *d = (double *)dp;
        for (npy_intp i = 0; i < n; i++) d[i] = (double)s[i];
        return 1;
    }
    if (src_type == NPY_INT32 && dst_type == NPY_DOUBLE) {
        const int32_t *s = (const int32_t *)sp;
        double *d = (double *)dp;
        for (npy_intp i = 0; i < n; i++) d[i] = (double)s[i];
        return 1;
    }
    if (src_type == NPY_INT32 && dst_type == NPY_FLOAT) {
        const int32_t *s = (const int32_t *)sp;
        float *d = (float *)dp;
        for (npy_intp i = 0; i < n; i++) d[i] = (float)s[i];
        return 1;
    }
    if (src_type == NPY_BOOL && dst_type == NPY_FLOAT) {
        const npy_bool *s = (const npy_bool *)sp;
        float *d = (float *)dp;
        for (npy_intp i = 0; i < n; i++) d[i] = s[i] ? 1.0f : 0.0f;
        return 1;
    }
    if (src_type == NPY_BOOL && dst_type == NPY_DOUBLE) {
        const npy_bool *s = (const npy_bool *)sp;
        double *d = (double *)dp;
        for (npy_intp i = 0; i < n; i++) d[i] = s[i] ? 1.0 : 0.0;
        return 1;
    }
    if (src_type == NPY_FLOAT && dst_type == NPY_CDOUBLE) {
        const float *s = (const float *)sp;
        double *d = (double *)dp;
        for (npy_intp i = 0; i < n; i++) {
            d[2 * i] = (double)s[i];
            d[2 * i + 1] = 0.0;
        }
        return 1;
    }
    if (src_type == NPY_DOUBLE && dst_type == NPY_CDOUBLE) {
        const double *s = (const double *)sp;
        double *d = (double *)dp;
        for (npy_intp i = 0; i < n; i++) {
            d[2 * i] = s[i];
            d[2 * i + 1] = 0.0;
        }
        return 1;
    }
    if (src_type == NPY_CFLOAT && dst_type == NPY_CDOUBLE) {
        const float *s = (const float *)sp;
        double *d = (double *)dp;
        for (npy_intp i = 0; i < n; i++) {
            d[2 * i] = (double)s[2 * i];
            d[2 * i + 1] = (double)s[2 * i + 1];
        }
        return 1;
    }
    return 0;
}

int
replay_exec_cast_gen(const BufSpec *src, BufSpec *dst, int src_type, int dst_type)
{
    npy_intp se = (npy_intp)dtype_itemsize(src_type);
    npy_intp de = (npy_intp)dtype_itemsize(dst_type);
    const char *sp = (const char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    npy_intp n = src->nelems;
    if (src->ndim == 0 || n <= 0) {
        if (n > 0) return replay_cast_bytes(sp, src_type, dp, dst_type);
        return 1;
    }
    if (buf_is_c_contiguous(src)) {
        if (cast_row_fast(sp, src_type, dp, dst_type, n)) {
            return 1;
        }
        for (npy_intp i = 0; i < n; i++) {
            if (!replay_cast_bytes(sp + i * se, src_type, dp + i * de, dst_type)) return 0;
        }
        return 1;
    }
    if (src->strides[src->ndim - 1] == se && src->dims[src->ndim - 1] > 1) {
        npy_intp inner = src->dims[src->ndim - 1];
        npy_intp outer = n / inner;
        for (npy_intp oi = 0; oi < outer; oi++) {
            npy_intp rem = oi, off = 0;
            for (int d = (int)src->ndim - 2; d >= 0; d--) {
                npy_intp coord = rem % src->dims[d];
                rem /= src->dims[d];
                off += coord * src->strides[d];
            }
            if (cast_row_fast(sp + off, src_type, dp + (oi * inner) * de, dst_type, inner)) {
                continue;
            }
            for (npy_intp j = 0; j < inner; j++) {
                if (!replay_cast_bytes(sp + off + j * se, src_type, dp + (oi * inner + j) * de, dst_type)) {
                    return 0;
                }
            }
        }
        return 1;
    }
    for (npy_intp oi = 0; oi < n; oi++) {
        npy_intp rem = oi, off = 0;
        for (int d = (int)src->ndim - 1; d >= 0; d--) {
            npy_intp coord = rem % src->dims[d];
            rem /= src->dims[d];
            off += coord * src->strides[d];
        }
        if (!replay_cast_bytes(sp + off, src_type, dp + oi * de, dst_type)) return 0;
    }
    return 1;
}

void
replay_copy_strided_same_layout(const void *src_base, void *dst_base, const BufSpec *b)
{
    if (b->nelems <= 0) return;
    size_t es = (size_t)dtype_itemsize(b->typenum);
    const char *sp = (const char *)src_base;
    char *dp = (char *)dst_base;
    int nd = b->ndim;
    if (nd == 0) {
        memcpy(dp, sp, es);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp inner = b->dims[nd - 1];
    npy_intp s_inner = b->strides[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= b->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, off = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % b->dims[d];
            rem /= b->dims[d];
            off += coord * b->strides[d];
        }
        if (s_inner == (npy_intp)es) {
            memcpy(dp + off, sp + off, (size_t)inner * es);
        } else {
            for (npy_intp j = 0; j < inner; j++) {
                npy_intp eoff = off + j * s_inner;
                memcpy(dp + eoff, sp + eoff, es);
            }
        }
    }
}

void
replay_exec_copy_view(const BufSpec *src, BufSpec *dst)
{
    npy_intp es = (npy_intp)dtype_itemsize(dst->typenum);
    int nd = dst->ndim;
    if (dst->nelems == 0) return;
    if (nd == 0) {
        memmove(dst->base_ptr, src->base_ptr, (size_t)es);
        return;
    }
    if (src->ndim > nd || nd > MAX_DIMS) return;
    int shift = nd - src->ndim;
    for (int d = 0; d < src->ndim; d++) {
        npy_intp sd = src->dims[d];
        npy_intp dd = dst->dims[d + shift];
        if (sd != dd && sd != 1) return;
    }
    npy_intp st[MAX_DIMS] = {0};
    aligned_strides(src, dst, st);
    npy_intp inner = dst->dims[nd - 1];
    npy_intp dst_inner = dst->strides[nd - 1];
    npy_intp src_inner = st[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= dst->dims[d];
    const char *sp = (const char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, soff = 0, doff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % dst->dims[d];
            rem /= dst->dims[d];
            soff += coord * st[d];
            doff += coord * dst->strides[d];
        }
        if (dst_inner == es && src_inner == es) {
            memmove(dp + doff, sp + soff, (size_t)inner * (size_t)es);
        } else {
            for (npy_intp j = 0; j < inner; j++) {
                memmove(dp + doff + j * dst_inner, sp + soff + j * src_inner, (size_t)es);
            }
        }
    }
}

void
replay_exec_copy_strided(const BufSpec *src, BufSpec *dst)
{
    npy_intp es = (npy_intp)dtype_itemsize(src->typenum);
    char *sp = (char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    if (src->nelems == 0) return;
    if (src->ndim == 0) {
        memcpy(dp, sp, (size_t)es);
        return;
    }
    /* Copy logical C-order elements of src into contiguous dst storage. */
    npy_intp nd = src->ndim;
    npy_intp inner = src->dims[nd - 1];
    npy_intp s_inner = src->strides[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= src->dims[d];
    npy_intp pos = 0;
    if (s_inner == es && buf_is_c_contiguous(src)) {
        memcpy(dp, sp, (size_t)src->nelems * (size_t)es);
        return;
    }
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi;
        npy_intp off = 0;
        for (int d = (int)nd - 2; d >= 0; d--) {
            npy_intp coord = rem % src->dims[d];
            rem /= src->dims[d];
            off += coord * src->strides[d];
        }
        if (s_inner == es) {
            memcpy(dp + pos, sp + off, (size_t)inner * (size_t)es);
            pos += inner * es;
        } else {
            for (npy_intp j = 0; j < inner; j++) {
                memcpy(dp + pos, sp + off + j * s_inner, (size_t)es);
                pos += es;
            }
        }
    }
}

void
replay_exec_matmul_gen(BufSpec *a, BufSpec *b, BufSpec *c, PyUFuncGenericFunction fn, void *data)
{
    int nd = c->ndim;
    if (nd < 2) return;
    npy_intp M = a->dims[a->ndim - 2];
    npy_intp K = a->dims[a->ndim - 1];
    npy_intp N = b->dims[b->ndim - 1];
    npy_intp batch_total = 1;
    for (int d = 0; d < nd - 2; d++) batch_total *= c->dims[d];
    npy_intp batch_dims[MAX_DIMS];
    for (int d = 0; d < nd - 2; d++) batch_dims[d] = c->dims[d];
    char *ap = (char *)a->base_ptr;
    char *bp = (char *)b->base_ptr;
    char *cp = (char *)c->base_ptr;
    npy_intp a_s0 = a->strides[a->ndim - 2], a_s1 = a->strides[a->ndim - 1];
    npy_intp b_s0 = b->strides[b->ndim - 2], b_s1 = b->strides[b->ndim - 1];
    npy_intp c_s0 = c->strides[nd - 2], c_s1 = c->strides[nd - 1];
    npy_intp steps[9] = {0, 0, 0, a_s0, a_s1, b_s0, b_s1, c_s0, c_s1};
    npy_intp dims[4] = {1, M, K, N};
    for (npy_intp bi = 0; bi < batch_total; bi++) {
        npy_intp rem = bi;
        npy_intp aoff = 0, boff = 0, coff = 0;
        for (int d = nd - 3; d >= 0; d--) {
            npy_intp coord = rem % batch_dims[d];
            rem /= batch_dims[d];
            aoff += coord * a->strides[d];
            boff += coord * b->strides[d];
            coff += coord * c->strides[d];
        }
        char *args[3] = {ap + aoff, bp + boff, cp + coff};
        fn(args, dims, steps, data);
    }
}

int
replay_exec_reduce_last(BufSpec *in, BufSpec *out, int subop, int typenum, npy_intp rowlen)
{
    if (rowlen <= 0) rowlen = in->nelems;
    if (in->nelems <= 0 || rowlen <= 0) return 0;
    npy_intp nrows = in->nelems / rowlen;
    npy_intp es = (npy_intp)dtype_itemsize(typenum);
    const char *base = (const char *)in->base_ptr;
    char *dst = (char *)out->base_ptr;
    int nd = in->ndim;
    int flat_all = (rowlen == in->nelems && buf_is_c_contiguous(in));
    int inner_contig = (nd > 0 && in->strides[nd - 1] == es && in->dims[nd - 1] == rowlen);
    char *tmp = NULL;
    int need_tmp = (!flat_all && !inner_contig && nd > 0);
    if (need_tmp) {
        tmp = (char *)malloc((size_t)rowlen * (size_t)es);
        if (tmp == NULL) return 0;
    }
    for (npy_intp r = 0; r < nrows; r++) {
        const char *row = NULL;
        if (flat_all) {
            row = base + r * rowlen * es;
        } else if (inner_contig) {
            npy_intp rem = r;
            npy_intp off = 0;
            for (int d = nd - 2; d >= 0; d--) {
                npy_intp coord = rem % in->dims[d];
                rem /= in->dims[d];
                off += coord * in->strides[d];
            }
            row = base + off;
        } else {
            npy_intp rem = r;
            npy_intp off = 0;
            for (int d = nd - 2; d >= 0; d--) {
                npy_intp coord = rem % in->dims[d];
                rem /= in->dims[d];
                off += coord * in->strides[d];
            }
            npy_intp inner_stride = in->strides[nd - 1];
            for (npy_intp j = 0; j < rowlen; j++) {
                memcpy(tmp + j * es, base + off + j * inner_stride, (size_t)es);
            }
            row = tmp;
        }
        if (subop == RED_SUM || subop == RED_MEAN || subop == RED_VAR) {
            if (typenum == NPY_FLOAT) {
                const float *rf = (const float *)row;
                float *df = (float *)(dst + r * (npy_intp)sizeof(float));
                if (subop == RED_SUM) {
                    *df = numpy_pairwise_sum_f32(rf, rowlen);
                } else if (subop == RED_MEAN) {
                    float s = numpy_pairwise_sum_f32(rf, rowlen);
                    *df = s / (float)rowlen;
                } else {
                    float mean = numpy_pairwise_sum_f32(rf, rowlen) / (float)rowlen;
                    *df = numpy_pairwise_sum_dev2_f32_raw(rf, rowlen, mean) / (float)rowlen;
                }
            } else if (typenum == NPY_DOUBLE) {
                const double *rd = (const double *)row;
                double *dd = (double *)(dst + r * (npy_intp)sizeof(double));
                if (subop == RED_SUM) {
                    *dd = replay_numpy_pairwise_sum(rd, rowlen);
                } else if (subop == RED_MEAN) {
                    double s = replay_numpy_pairwise_sum(rd, rowlen);
                    *dd = s / (double)rowlen;
                } else {
                    double mean = replay_numpy_pairwise_sum(rd, rowlen) / (double)rowlen;
                    *dd = numpy_pairwise_sum_dev2_d64_raw(rd, rowlen, mean) / (double)rowlen;
                }
            }
        } else if (subop == RED_MAX || subop == RED_MIN) {
            if (typenum == NPY_FLOAT) {
                const float *rf = (const float *)row;
                float *df = (float *)(dst + r * (npy_intp)sizeof(float));
                float m = rf[0];
                int exact_done = 0;
                if (rowlen >= 8) {
                    float m0 = rf[0], m1 = rf[1], m2 = rf[2], m3 = rf[3];
                    int special = (m0 != m0) | (m1 != m1) | (m2 != m2) | (m3 != m3);
                    npy_intp j = 4;
                    if (subop == RED_MAX) {
                        for (; j + 4 <= rowlen; j += 4) {
                            float v0 = rf[j], v1 = rf[j + 1], v2 = rf[j + 2], v3 = rf[j + 3];
                            special |= (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3);
                            m0 = v0 > m0 ? v0 : m0;
                            m1 = v1 > m1 ? v1 : m1;
                            m2 = v2 > m2 ? v2 : m2;
                            m3 = v3 > m3 ? v3 : m3;
                        }
                        m0 = m0 > m1 ? m0 : m1;
                        m2 = m2 > m3 ? m2 : m3;
                        m = m0 > m2 ? m0 : m2;
                        for (; j < rowlen; j++) {
                            float v = rf[j];
                            special |= (v != v);
                            m = v > m ? v : m;
                        }
                    } else {
                        for (; j + 4 <= rowlen; j += 4) {
                            float v0 = rf[j], v1 = rf[j + 1], v2 = rf[j + 2], v3 = rf[j + 3];
                            special |= (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3);
                            m0 = v0 < m0 ? v0 : m0;
                            m1 = v1 < m1 ? v1 : m1;
                            m2 = v2 < m2 ? v2 : m2;
                            m3 = v3 < m3 ? v3 : m3;
                        }
                        m0 = m0 < m1 ? m0 : m1;
                        m2 = m2 < m3 ? m2 : m3;
                        m = m0 < m2 ? m0 : m2;
                        for (; j < rowlen; j++) {
                            float v = rf[j];
                            special |= (v != v);
                            m = v < m ? v : m;
                        }
                    }
                    if (!special && m != 0.0f) {
                        *df = m;
                        exact_done = 1;
                    }
                }
                if (!exact_done) {
                    m = rf[0];
                    if (!isnan(m)) {
                        for (npy_intp j = 1; j < rowlen; j++) {
                            float v = rf[j];
                            if (isnan(v)) { m = v; break; }
                            if (subop == RED_MAX) {
                                if (v > m || (v == 0.0f && m == 0.0f && !signbit(v))) m = v;
                            } else {
                                if (v < m || (v == 0.0f && m == 0.0f && signbit(v))) m = v;
                            }
                        }
                    }
                    *df = m;
                }
            } else if (typenum == NPY_DOUBLE) {
                const double *rd = (const double *)row;
                double *dd = (double *)(dst + r * (npy_intp)sizeof(double));
                double m = rd[0];
                int exact_done = 0;
                if (rowlen >= 8) {
                    double m0 = rd[0], m1 = rd[1], m2 = rd[2], m3 = rd[3];
                    int special = (m0 != m0) | (m1 != m1) | (m2 != m2) | (m3 != m3);
                    npy_intp j = 4;
                    if (subop == RED_MAX) {
                        for (; j + 4 <= rowlen; j += 4) {
                            double v0 = rd[j], v1 = rd[j + 1], v2 = rd[j + 2], v3 = rd[j + 3];
                            special |= (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3);
                            m0 = v0 > m0 ? v0 : m0;
                            m1 = v1 > m1 ? v1 : m1;
                            m2 = v2 > m2 ? v2 : m2;
                            m3 = v3 > m3 ? v3 : m3;
                        }
                        m0 = m0 > m1 ? m0 : m1;
                        m2 = m2 > m3 ? m2 : m3;
                        m = m0 > m2 ? m0 : m2;
                        for (; j < rowlen; j++) {
                            double v = rd[j];
                            special |= (v != v);
                            m = v > m ? v : m;
                        }
                    } else {
                        for (; j + 4 <= rowlen; j += 4) {
                            double v0 = rd[j], v1 = rd[j + 1], v2 = rd[j + 2], v3 = rd[j + 3];
                            special |= (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3);
                            m0 = v0 < m0 ? v0 : m0;
                            m1 = v1 < m1 ? v1 : m1;
                            m2 = v2 < m2 ? v2 : m2;
                            m3 = v3 < m3 ? v3 : m3;
                        }
                        m0 = m0 < m1 ? m0 : m1;
                        m2 = m2 < m3 ? m2 : m3;
                        m = m0 < m2 ? m0 : m2;
                        for (; j < rowlen; j++) {
                            double v = rd[j];
                            special |= (v != v);
                            m = v < m ? v : m;
                        }
                    }
                    if (!special && m != 0.0) {
                        *dd = m;
                        exact_done = 1;
                    }
                }
                if (!exact_done) {
                    m = rd[0];
                    if (!isnan(m)) {
                        for (npy_intp j = 1; j < rowlen; j++) {
                            double v = rd[j];
                            if (isnan(v)) { m = v; break; }
                            if (subop == RED_MAX) {
                                if (v > m || (v == 0.0 && m == 0.0 && !signbit(v))) m = v;
                            } else {
                                if (v < m || (v == 0.0 && m == 0.0 && signbit(v))) m = v;
                            }
                        }
                    }
                    *dd = m;
                }
            }
        }
    }
    free(tmp);
    return 1;
}

int
replay_exec_argmin_last(BufSpec *in, npy_intp *dyn_ints, int dyn_idx, int subop, int typenum)
{
    npy_intp n = in->nelems;
    if (n <= 0) return 0;
    npy_intp best = 0;
    if (typenum == NPY_FLOAT) {
        const float *src = (const float *)in->base_ptr;
        float bestv = src[0];
        if (!isnan(bestv)) {
            for (npy_intp j = 1; j < n; j++) {
                float v = src[j];
                if (isnan(v)) { best = j; goto done; }
                if ((subop == ARGMIN_SUB && v < bestv) || (subop == ARGMAX_SUB && v > bestv)) {
                    bestv = v; best = j;
                }
            }
        }
    } else if (typenum == NPY_DOUBLE) {
        const double *src = (const double *)in->base_ptr;
        double bestv = src[0];
        if (!isnan(bestv)) {
            for (npy_intp j = 1; j < n; j++) {
                double v = src[j];
                if (isnan(v)) { best = j; goto done; }
                if ((subop == ARGMIN_SUB && v < bestv) || (subop == ARGMAX_SUB && v > bestv)) {
                    bestv = v; best = j;
                }
            }
        }
    }
done:
    dyn_ints[dyn_idx] = best;
    return 1;
}

/* Branchless NEON/SIMD-friendly helpers (compiled with -ffp-contract=off).
 * Use C99 quiet comparisons (`islessequal`, `isless`, `isgreater`) so quiet NaNs
 * do not spuriously raise FE_INVALID, matching NumPy's comparison/clip semantics. */
void
replay_mask_zero_le_restrict(double * restrict dst, const double * restrict cond,
                      npy_intp n, double thr, double rep)
{
    for (npy_intp j = 0; j < n; j++) {
        double v = dst[j];
        dst[j] = islessequal(cond[j], thr) ? rep : v;
    }
}

void
replay_clip_inplace_vec(double * restrict dst, npy_intp n, double lo, double hi)
{
    for (npy_intp j = 0; j < n; j++) {
        double v = dst[j];
        v = isless(v, lo) ? lo : v;
        v = isgreater(v, hi) ? hi : v;
        dst[j] = v;
    }
}

void
replay_outer_product_k1(const double * restrict a, const double * restrict b,
                 double * restrict c, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double av = a[r];
        double * restrict cr = c + r * N;
        for (npy_intp j = 0; j < N; j++) {
            cr[j] = av * b[j];
        }
    }
}

void
replay_outer_add_k1(const double * restrict a, const double * restrict b,
             double * restrict acc, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double av = a[r];
        double * restrict cr = acc + r * N;
        for (npy_intp j = 0; j < N; j++) {
            double prod = av * b[j];
            cr[j] = cr[j] + prod;
        }
    }
}

void
replay_sum_axis0_vec(const double * restrict a, double * restrict out, npy_intp M, npy_intp N)
{
    memset(out, 0, (size_t)N * sizeof(double));
    for (npy_intp r = 0; r < M; r++) {
        const double * restrict row = a + r * N;
        for (npy_intp c = 0; c < N; c++) {
            out[c] += row[c];
        }
    }
}

void
replay_bcast_row_r_add(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        const double *ar = a + r * N;
        double *outr = out + r * N;
        for (npy_intp c = 0; c < N; c++) {
            outr[c] = ar[c] + b[c];
        }
    }
}

void
replay_bcast_col_r_sub(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double bv = b[r];
        const double *ar = a + r * N;
        double *outr = out + r * N;
        for (npy_intp c = 0; c < N; c++) {
            outr[c] = ar[c] - bv;
        }
    }
}

void
replay_bcast_col_r_div(const double *a, const double * restrict b, double *out, npy_intp M, npy_intp N)
{
    for (npy_intp r = 0; r < M; r++) {
        double bv = b[r];
        const double *ar = a + r * N;
        double *outr = out + r * N;
        for (npy_intp c = 0; c < N; c++) {
            outr[c] = ar[c] / bv;
        }
    }
}

/* Dispatch to AOT fused elementwise kernel from `_fused.c`. */
void
replay_dispatch_fused_elem(void *fn, int n_vecs, int n_scalars,
                    const double *v0, const double *v1, const double *v2, const double *v3,
                    double *out, size_t n, double s0, double s1)
{
    if (n_vecs == 1) {
        if (n_scalars == 0) {
            ((void (*)(const double *, double *, size_t))fn)(v0, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const double *, double *, size_t, double))fn)(v0, out, n, s0);
        } else {
            ((void (*)(const double *, double *, size_t, double, double))fn)(v0, out, n, s0, s1);
        }
    } else if (n_vecs == 2) {
        if (n_scalars == 0) {
            ((void (*)(const double *, const double *, double *, size_t))fn)(v0, v1, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const double *, const double *, double *, size_t, double))fn)(v0, v1, out, n, s0);
        } else {
            ((void (*)(const double *, const double *, double *, size_t, double, double))fn)(v0, v1, out, n, s0, s1);
        }
    } else if (n_vecs == 3) {
        if (n_scalars == 0) {
            ((void (*)(const double *, const double *, const double *, double *, size_t))fn)(v0, v1, v2, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const double *, const double *, const double *, double *, size_t, double))fn)(v0, v1, v2, out, n, s0);
        } else {
            ((void (*)(const double *, const double *, const double *, double *, size_t, double, double))fn)(v0, v1, v2, out, n, s0, s1);
        }
    } else if (n_vecs == 4) {
        if (n_scalars == 0) {
            ((void (*)(const double *, const double *, const double *, const double *, double *, size_t))fn)(v0, v1, v2, v3, out, n);
        } else {
            ((void (*)(const double *, const double *, const double *, const double *, double *, size_t, double))fn)(v0, v1, v2, v3, out, n, s0);
        }
    }
}

double
replay_dispatch_fused_reduce(void *fn, int n_vecs, int n_scalars,
                      const double *v0, const double *v1, size_t n, double s0)
{
    if (n_vecs == 1 && n_scalars == 0) {
        return ((double (*)(const double *, size_t))fn)(v0, n);
    }
    if (n_vecs == 2 && n_scalars == 0) {
        return ((double (*)(const double *, const double *, size_t))fn)(v0, v1, n);
    }
    if (n_vecs == 1 && n_scalars == 1) {
        return ((double (*)(const double *, size_t, double))fn)(v0, n, s0);
    }
    return 0.0;
}
int
replay_exec_fused_scalar_loop(Tape *t, const TapeOp *op, void **ptrs)
{
    if (op->flap_index < 0 || op->flap_index >= t->n_flaps) {
        return 0;
    }
    const FlapProgram *p = &t->flaps[op->flap_index];
    char *base_ptr[MAX_FLAP_STEPS];
    npy_intp base_off[MAX_FLAP_STEPS];
    npy_intp cur_off[MAX_FLAP_STEPS];
    npy_intp step_bytes[MAX_FLAP_STEPS];
    double regs[MAX_FLAP_REGS];
    unsigned char reg_written[MAX_FLAP_REGS] = {0};
    for (int r = 0; r < p->n_regs; r++) {
        int sid = p->reg_slots[r];
        regs[r] = (sid >= 0 && sid < t->n_scalars) ? scalar_as_double(&t->scalars[sid]) : 0.0;
    }
    for (int s = 0; s < p->n_steps; s++) {
        const FlapStep *st = &p->steps[s];
        if ((st->kind == FLAP_LOAD || st->kind == FLAP_BINARY || st->kind == FLAP_UNARY)
                && st->dst_reg >= 0 && st->dst_reg < p->n_regs) {
            reg_written[st->dst_reg] = 1;
        }
        if (st->kind != FLAP_LOAD && st->kind != FLAP_STORE) continue;
        npy_intp off = st->base_offset;
        for (int ti = 0; ti < st->nterms; ti++) {
            int slot = st->term_slots[ti];
            if (slot < 0 || slot >= t->n_dyn_ints) return 0;
            off += st->term_coeffs[ti] * t->dyn_ints[slot];
        }
        base_ptr[s] = (char *)ptrs[st->buf_id];
        base_off[s] = off;
        cur_off[s] = 0;
        step_bytes[s] = st->step_bytes;
    }
    npy_intp count = p->count;
    for (npy_intp it = 0; it < count; it++) {
        for (int s = 0; s < p->n_steps; s++) {
            const FlapStep *st = &p->steps[s];
            switch (st->kind) {
            case FLAP_LOAD: {
                double v = 0.0;
                memcpy(&v, base_ptr[s] + base_off[s] + cur_off[s], sizeof(double));
                regs[st->dst_reg] = v;
                cur_off[s] += step_bytes[s];
                break;
            }
            case FLAP_STORE: {
                double v = (st->src0_reg >= 0) ? regs[st->src0_reg] : st->c0;
                memcpy(base_ptr[s] + base_off[s] + cur_off[s], &v, sizeof(double));
                cur_off[s] += step_bytes[s];
                break;
            }
            case FLAP_BINARY: {
                double a = (st->src0_reg >= 0) ? regs[st->src0_reg] : st->c0;
                double b = (st->src1_reg >= 0) ? regs[st->src1_reg] : st->c1;
                double r = 0.0;
                switch (st->op) {
                case FLAP_ADD: r = a + b; break;
                case FLAP_SUB: r = a - b; break;
                case FLAP_MUL: r = a * b; break;
                case FLAP_DIV: r = a / b; break;
                }
                regs[st->dst_reg] = r;
                break;
            }
            case FLAP_UNARY: {
                double a = (st->src0_reg >= 0) ? regs[st->src0_reg] : st->c0;
                double r = 0.0;
                if (st->op == FLAP_NEG) r = -a;
                regs[st->dst_reg] = r;
                break;
            }
            }
        }
    }
    for (int r = 0; r < p->n_regs; r++) {
        int sid = p->reg_slots[r];
        if (reg_written[r] && sid >= 0 && sid < t->n_scalars) {
            scalar_set_double(&t->scalars[sid], regs[r]);
        }
    }
    if (p->target_dyn >= 0 && p->target_dyn < t->n_dyn_ints) {
        t->dyn_ints[p->target_dyn] = (count > 0) ? (p->start + p->count - 1) : p->start;
    }
    return 1;
}
int
replay_find_ufunc_dd_loop(PyUFuncObject *u, int nin)
{
    for (int i = 0; i < u->ntypes; i++) {
        const char *t = u->types + i * u->nargs;
        if (nin == 1 && t[0] == NPY_DOUBLE && t[1] == NPY_DOUBLE) {
            return i;
        }
        if (nin == 2 && t[0] == NPY_DOUBLE && t[1] == NPY_DOUBLE && t[2] == NPY_DOUBLE) {
            return i;
        }
    }
    return -1;
}

int
replay_find_ufunc_typed_loop(PyUFuncObject *u, const int *in_types, int out_type, int nin)
{
    if (u->functions == NULL) return -1;
    for (int i = 0; i < u->ntypes; i++) {
        if (u->functions[i] == NULL) continue;
        const char *t = u->types + i * u->nargs;
        int ok = ((int)(unsigned char)t[nin] == out_type);
        for (int j = 0; ok && j < nin; j++) {
            if ((int)(unsigned char)t[j] != in_types[j]) ok = 0;
        }
        if (ok) return i;
    }
    return -1;
}

static inline int64_t
read_index_elem(const char *p, int typenum)
{
    if (typenum == NPY_INT32) {
        int32_t v;
        memcpy(&v, p, sizeof(v));
        return (int64_t)v;
    }
    int64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

void
replay_exec_where(const BufSpec *cond, const BufSpec *x, const BufSpec *y, BufSpec *out,
                  const void *sx, const void *sy, int scalar_x, int scalar_y, int out_type)
{
    if (out->nelems <= 0) return;
    size_t es = (size_t)dtype_itemsize(out_type);
    const char *cp = (const char *)cond->base_ptr;
    const char *xp = scalar_x ? (const char *)sx : (const char *)x->base_ptr;
    const char *yp = scalar_y ? (const char *)sy : (const char *)y->base_ptr;
    char *op = (char *)out->base_ptr;

    int fast = buf_is_c_contiguous(out) &&
               cond->ndim == out->ndim && cond->nelems == out->nelems && buf_is_c_contiguous(cond);
    if (fast && !scalar_x) {
        if (x->ndim != out->ndim || x->nelems != out->nelems || !buf_is_c_contiguous(x)) fast = 0;
    }
    if (fast && !scalar_y) {
        if (y->ndim != out->ndim || y->nelems != out->nelems || !buf_is_c_contiguous(y)) fast = 0;
    }
    if (fast) {
        npy_intp n = out->nelems;
        npy_intp x_step = scalar_x ? 0 : (npy_intp)es;
        npy_intp y_step = scalar_y ? 0 : (npy_intp)es;
        for (npy_intp i = 0; i < n; i++) {
            const char *src = ((const npy_bool *)cp)[i] ? (xp + i * x_step) : (yp + i * y_step);
            char *dst_p = op + i * (npy_intp)es;
            if (dst_p != src) memcpy(dst_p, src, es);
        }
        return;
    }
    int nd = out->ndim;
    if (nd == 0) {
        const char *src = (*(const npy_bool *)cp) ? xp : yp;
        memcpy(op, src, es);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp stc[MAX_DIMS] = {0}, stx[MAX_DIMS] = {0}, sty[MAX_DIMS] = {0};
    aligned_strides(cond, out, stc);
    if (!scalar_x) aligned_strides(x, out, stx);
    if (!scalar_y) aligned_strides(y, out, sty);
    npy_intp inner = out->dims[nd - 1];
    npy_intp c_in = stc[nd - 1], x_in = stx[nd - 1], y_in = sty[nd - 1], o_in = out->strides[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= out->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, coff = 0, xoff = 0, yoff = 0, ooff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % out->dims[d];
            rem /= out->dims[d];
            coff += coord * stc[d];
            xoff += coord * stx[d];
            yoff += coord * sty[d];
            ooff += coord * out->strides[d];
        }
        const char *cr = cp + coff, *xr = xp + xoff, *yr = yp + yoff;
        char *orr = op + ooff;
        for (npy_intp j = 0; j < inner; j++) {
            const char *src = (*(const npy_bool *)(cr + j * c_in)) ? (xr + j * x_in) : (yr + j * y_in);
            char *dst_p = orr + j * o_in;
            if (dst_p != src) memcpy(dst_p, src, es);
        }
    }
}

void
replay_exec_ternary_gen(const BufSpec *in0, const BufSpec *in1, const BufSpec *in2, BufSpec *out,
                        const void *s0, const void *s1, const void *s2,
                        int scalar0, int scalar1, int scalar2,
                        PyUFuncGenericFunction fn, void *data,
                        int t0, int t1, int t2, int tout)
{
    if (out->nelems <= 0) return;
    char *base0 = scalar0 ? (char *)s0 : (char *)in0->base_ptr;
    char *base1 = scalar1 ? (char *)s1 : (char *)in1->base_ptr;
    char *base2 = scalar2 ? (char *)s2 : (char *)in2->base_ptr;
    char *outp = (char *)out->base_ptr;
    npy_intp es0 = (npy_intp)dtype_itemsize(t0);
    npy_intp es1 = (npy_intp)dtype_itemsize(t1);
    npy_intp es2 = (npy_intp)dtype_itemsize(t2);
    npy_intp esout = (npy_intp)dtype_itemsize(tout);

    int fast = buf_is_c_contiguous(out);
    if (!scalar0 && (in0->nelems != out->nelems || in0->ndim != out->ndim || !buf_is_c_contiguous(in0))) fast = 0;
    if (!scalar1 && (in1->nelems != out->nelems || in1->ndim != out->ndim || !buf_is_c_contiguous(in1))) fast = 0;
    if (!scalar2 && (in2->nelems != out->nelems || in2->ndim != out->ndim || !buf_is_c_contiguous(in2))) fast = 0;
    if (fast) {
        char *args[4] = {base0, base1, base2, outp};
        npy_intp dims[1] = {out->nelems};
        npy_intp steps[4] = {scalar0 ? 0 : es0, scalar1 ? 0 : es1, scalar2 ? 0 : es2, esout};
        fn(args, dims, steps, data);
        return;
    }
    int nd = out->ndim;
    if (nd == 0) {
        char *args[4] = {base0, base1, base2, outp};
        npy_intp dims[1] = {1};
        npy_intp steps[4] = {0, 0, 0, 0};
        fn(args, dims, steps, data);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp st0[MAX_DIMS] = {0}, st1[MAX_DIMS] = {0}, st2[MAX_DIMS] = {0};
    if (!scalar0) aligned_strides(in0, out, st0);
    if (!scalar1) aligned_strides(in1, out, st1);
    if (!scalar2) aligned_strides(in2, out, st2);
    npy_intp inner = out->dims[nd - 1];
    npy_intp steps[4] = {st0[nd - 1], st1[nd - 1], st2[nd - 1], out->strides[nd - 1]};
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= out->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, off0 = 0, off1 = 0, off2 = 0, ooff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % out->dims[d];
            rem /= out->dims[d];
            off0 += coord * st0[d];
            off1 += coord * st1[d];
            off2 += coord * st2[d];
            ooff += coord * out->strides[d];
        }
        char *args[4] = {base0 + off0, base1 + off1, base2 + off2, outp + ooff};
        npy_intp dims[1] = {inner};
        fn(args, dims, steps, data);
    }
}

void
replay_exec_fill_view(BufSpec *dst, const void *scalar_bytes, int itemsize)
{
    if (dst->nelems <= 0) return;
    int nd = dst->ndim;
    char *dp = (char *)dst->base_ptr;
    if (nd == 0) {
        memcpy(dp, scalar_bytes, (size_t)itemsize);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp inner = dst->dims[nd - 1];
    npy_intp d_in = dst->strides[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= dst->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, doff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % dst->dims[d];
            rem /= dst->dims[d];
            doff += coord * dst->strides[d];
        }
        char *row = dp + doff;
        for (npy_intp j = 0; j < inner; j++) {
            memcpy(row + j * d_in, scalar_bytes, (size_t)itemsize);
        }
    }
}

static void
mask_leading_strides(const BufSpec *mask, const BufSpec *dst, npy_intp *mst)
{
    for (int d = 0; d < dst->ndim; d++) {
        if (d < mask->ndim) {
            mst[d] = (mask->dims[d] == 1 && dst->dims[d] != 1) ? 0 : mask->strides[d];
        } else {
            mst[d] = 0;
        }
    }
}

void
replay_exec_mask_set_scalar(const BufSpec *mask, BufSpec *dst, const void *scalar_bytes, int itemsize)
{
    if (dst->nelems <= 0) return;
    const char *mp = (const char *)mask->base_ptr;
    char *dp = (char *)dst->base_ptr;
    if (mask->ndim == dst->ndim && mask->nelems == dst->nelems &&
        buf_is_c_contiguous(mask) && buf_is_c_contiguous(dst)) {
        npy_intp n = dst->nelems;
        for (npy_intp i = 0; i < n; i++) {
            if (((const npy_bool *)mp)[i]) {
                memcpy(dp + i * (npy_intp)itemsize, scalar_bytes, (size_t)itemsize);
            }
        }
        return;
    }
    int nd = dst->ndim;
    if (nd == 0) {
        if (*(const npy_bool *)mp) memcpy(dp, scalar_bytes, (size_t)itemsize);
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp mst[MAX_DIMS] = {0};
    mask_leading_strides(mask, dst, mst);
    npy_intp inner = dst->dims[nd - 1];
    npy_intp m_in = mst[nd - 1], d_in = dst->strides[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= dst->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, moff = 0, doff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % dst->dims[d];
            rem /= dst->dims[d];
            moff += coord * mst[d];
            doff += coord * dst->strides[d];
        }
        const char *mr = mp + moff;
        char *dr = dp + doff;
        for (npy_intp j = 0; j < inner; j++) {
            if (*(const npy_bool *)(mr + j * m_in)) {
                memcpy(dr + j * d_in, scalar_bytes, (size_t)itemsize);
            }
        }
    }
}

void
replay_exec_mask_ufunc_scalar(const BufSpec *mask, BufSpec *dst, const void *scalar_bytes,
                              PyUFuncGenericFunction fn, void *data, int dst_type)
{
    if (dst->nelems <= 0) return;
    const char *mp = (const char *)mask->base_ptr;
    char *dp = (char *)dst->base_ptr;
    npy_intp es = (npy_intp)dtype_itemsize(dst_type);
    npy_intp one = 1;
    npy_intp steps[3] = {es, 0, es};
    int nd = dst->ndim;
    if (nd == 0) {
        if (*(const npy_bool *)mp) {
            char *args[3] = {dp, (char *)scalar_bytes, dp};
            fn(args, &one, steps, data);
        }
        return;
    }
    if (nd > MAX_DIMS) return;
    npy_intp mst[MAX_DIMS] = {0};
    mask_leading_strides(mask, dst, mst);
    npy_intp inner = dst->dims[nd - 1];
    npy_intp m_in = mst[nd - 1], d_in = dst->strides[nd - 1];
    npy_intp outer = 1;
    for (int d = 0; d < nd - 1; d++) outer *= dst->dims[d];
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, moff = 0, doff = 0;
        for (int d = nd - 2; d >= 0; d--) {
            npy_intp coord = rem % dst->dims[d];
            rem /= dst->dims[d];
            moff += coord * mst[d];
            doff += coord * dst->strides[d];
        }
        const char *mr = mp + moff;
        char *dr = dp + doff;
        for (npy_intp j = 0; j < inner; j++) {
            if (*(const npy_bool *)(mr + j * m_in)) {
                char *elem = dr + j * d_in;
                char *args[3] = {elem, (char *)scalar_bytes, elem};
                fn(args, &one, steps, data);
            }
        }
    }
}

int
replay_exec_take_axis(const BufSpec *src, const BufSpec *idx, BufSpec *out, int axis)
{
    if (axis < 0 || axis >= src->ndim) return 0;
    npy_intp dim_ax = src->dims[axis];
    if (dim_ax <= 0 && idx->nelems > 0) return 0;
    if (out->nelems == 0) return 1;

    size_t es = (size_t)dtype_itemsize(src->typenum);
    const char *sp = (const char *)src->base_ptr;
    const char *ip = (const char *)idx->base_ptr;
    char *op = (char *)out->base_ptr;
    int idx_t = idx->typenum;

    npy_intp n_pre = 1, n_post = 1;
    for (int d = 0; d < axis; d++) n_pre *= src->dims[d];
    for (int d = axis + 1; d < src->ndim; d++) n_post *= src->dims[d];
    npy_intp n_idx = idx->nelems;

    /* Validate all indices first so runtime_fallback leaves no partial state. */
    for (npy_intp ii = 0; ii < n_idx; ii++) {
        npy_intp rem = ii, ioff = 0;
        for (int d = idx->ndim - 1; d >= 0; d--) {
            npy_intp coord = rem % idx->dims[d];
            rem /= idx->dims[d];
            ioff += coord * idx->strides[d];
        }
        int64_t ix = read_index_elem(ip + ioff, idx_t);
        if (ix < 0) ix += dim_ax;
        if (ix < 0 || ix >= dim_ax) return 0;
    }

    npy_intp out_idx_stride = n_post * (npy_intp)es;
    npy_intp out_pre_stride = n_idx * out_idx_stride;
    npy_intp stride_ax = src->strides[axis];
    int post_contig = (n_post == 1 ||
                       (axis + 1 < src->ndim && src->strides[src->ndim - 1] == (npy_intp)es));

    for (npy_intp p = 0; p < n_pre; p++) {
        npy_intp rem = p, pre_off = 0;
        for (int d = axis - 1; d >= 0; d--) {
            npy_intp coord = rem % src->dims[d];
            rem /= src->dims[d];
            pre_off += coord * src->strides[d];
        }
        char *dst_pre = op + p * out_pre_stride;
        for (npy_intp ii = 0; ii < n_idx; ii++) {
            npy_intp rem_i = ii, ioff = 0;
            for (int d = idx->ndim - 1; d >= 0; d--) {
                npy_intp coord = rem_i % idx->dims[d];
                rem_i /= idx->dims[d];
                ioff += coord * idx->strides[d];
            }
            int64_t ix = read_index_elem(ip + ioff, idx_t);
            if (ix < 0) ix += dim_ax;
            const char *src_slice = sp + pre_off + (npy_intp)ix * stride_ax;
            char *dst_slice = dst_pre + ii * out_idx_stride;
            if (post_contig && axis == src->ndim - 1) {
                memcpy(dst_slice, src_slice, es);
            } else {
                for (npy_intp q = 0; q < n_post; q++) {
                    npy_intp rem_q = q, post_off = 0;
                    for (int d = src->ndim - 1; d > axis; d--) {
                        npy_intp coord = rem_q % src->dims[d];
                        rem_q /= src->dims[d];
                        post_off += coord * src->strides[d];
                    }
                    memcpy(dst_slice + q * (npy_intp)es, src_slice + post_off, es);
                }
            }
        }
    }
    return 1;
}

int
replay_exec_gather_2d(const BufSpec *src, const BufSpec *row_idx, const BufSpec *col_idx, BufSpec *out)
{
    if (src->ndim != 2) return 0;
    npy_intp M = src->dims[0], N = src->dims[1];
    npy_intp s0 = src->strides[0], s1 = src->strides[1];
    npy_intp L = out->nelems;
    if (L == 0) return 1;
    size_t es = (size_t)dtype_itemsize(src->typenum);
    const char *sp = (const char *)src->base_ptr;
    char *op = (char *)out->base_ptr;
    const char *rp = row_idx ? (const char *)row_idx->base_ptr : NULL;
    const char *cp = col_idx ? (const char *)col_idx->base_ptr : NULL;
    npy_intp rs = row_idx ? row_idx->strides[0] : 0;
    npy_intp cs = col_idx ? col_idx->strides[0] : 0;
    int rt = row_idx ? row_idx->typenum : NPY_INT64;
    int ct = col_idx ? col_idx->typenum : NPY_INT64;

    for (npy_intp k = 0; k < L; k++) {
        int64_t r = row_idx ? read_index_elem(rp + k * rs, rt) : (int64_t)k;
        int64_t c = col_idx ? read_index_elem(cp + k * cs, ct) : (int64_t)k;
        if (r < 0) r += M;
        if (c < 0) c += N;
        if (r < 0 || r >= M || c < 0 || c >= N) return 0;
        memcpy(op + k * (npy_intp)es, sp + (npy_intp)r * s0 + (npy_intp)c * s1, es);
    }
    return 1;
}

int
replay_exec_scatter_axis(const BufSpec *idx, const BufSpec *val, BufSpec *dst,
                         const void *scalar_bytes, int is_scalar)
{
    if (dst->ndim < 1 || idx->ndim != 1) return 0;
    npy_intp M = dst->dims[0];
    npy_intp L = idx->dims[0];
    if (L == 0) return 1;
    size_t es = (size_t)dtype_itemsize(dst->typenum);
    const char *ip = (const char *)idx->base_ptr;
    npy_intp istride = idx->strides[0];
    int itype = idx->typenum;

    for (npy_intp k = 0; k < L; k++) {
        int64_t ix = read_index_elem(ip + k * istride, itype);
        if (ix < 0) ix += M;
        if (ix < 0 || ix >= M) return 0;
    }

    char *dp = (char *)dst->base_ptr;
    npy_intp row_nelems = 1;
    for (int d = 1; d < dst->ndim; d++) row_nelems *= dst->dims[d];
    if (row_nelems == 0) return 1;

    if (is_scalar) {
        for (npy_intp k = 0; k < L; k++) {
            int64_t ix = read_index_elem(ip + k * istride, itype);
            if (ix < 0) ix += M;
            char *dst_row = dp + (npy_intp)ix * dst->strides[0];
            if (dst->ndim == 1) {
                memcpy(dst_row, scalar_bytes, es);
            } else {
                for (npy_intp q = 0; q < row_nelems; q++) {
                    npy_intp rem = q, doff = 0;
                    for (int d = dst->ndim - 1; d >= 1; d--) {
                        npy_intp coord = rem % dst->dims[d];
                        rem /= dst->dims[d];
                        doff += coord * dst->strides[d];
                    }
                    memcpy(dst_row + doff, scalar_bytes, es);
                }
            }
        }
        return 1;
    }

    const char *vp = (const char *)val->base_ptr;
    BufSpec target = *dst;
    target.dims[0] = L;
    npy_intp vst[MAX_DIMS] = {0};
    aligned_strides(val, &target, vst);
    npy_intp v_row_stride = vst[0];
    for (npy_intp k = 0; k < L; k++) {
        int64_t ix = read_index_elem(ip + k * istride, itype);
        if (ix < 0) ix += M;
        char *dst_row = dp + (npy_intp)ix * dst->strides[0];
        const char *val_row = vp + k * v_row_stride;
        if (dst->ndim == 1) {
            memcpy(dst_row, val_row, es);
        } else {
            for (npy_intp q = 0; q < row_nelems; q++) {
                npy_intp rem = q, doff = 0, voff = 0;
                for (int d = dst->ndim - 1; d >= 1; d--) {
                    npy_intp coord = rem % dst->dims[d];
                    rem /= dst->dims[d];
                    doff += coord * dst->strides[d];
                    voff += coord * vst[d];
                }
                memcpy(dst_row + doff, val_row + voff, es);
            }
        }
    }
    return 1;
}
