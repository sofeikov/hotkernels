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
    m -= m % 8;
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
    m -= m % 8;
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
    m -= m % 8;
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
    m -= m % 8;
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

/* Cast into a destination that is not C-contiguous. Both buffers have the same shape. */
static int
cast_same_shape(const BufSpec *src, BufSpec *dst, int src_type, int dst_type)
{
    npy_intp se = (npy_intp)dtype_itemsize(src_type);
    npy_intp de = (npy_intp)dtype_itemsize(dst_type);
    const char *sp = (const char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    int same_order = buf_is_dense(src) && buf_is_dense(dst);
    for (int d = 0; same_order && d < src->ndim; d++) {
        same_order = src->dims[d] == 1 || src->strides[d] / se == dst->strides[d] / de;
    }
    if (same_order) {
        /* The elements lie in the same order in memory, so the two buffers are one long row. */
        if (cast_row_fast(sp, src_type, dp, dst_type, src->nelems)) {
            return 1;
        }
        for (npy_intp i = 0; i < src->nelems; i++) {
            if (!replay_cast_bytes(sp + i * se, src_type, dp + i * de, dst_type)) return 0;
        }
        return 1;
    }
    for (npy_intp i = 0; i < src->nelems; i++) {
        npy_intp rem = i, soff = 0, doff = 0;
        for (int d = src->ndim - 1; d >= 0; d--) {
            npy_intp coord = rem % src->dims[d];
            rem /= src->dims[d];
            soff += coord * src->strides[d];
            doff += coord * dst->strides[d];
        }
        if (!replay_cast_bytes(sp + soff, src_type, dp + doff, dst_type)) return 0;
    }
    return 1;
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
    if (!buf_is_c_contiguous(dst)) {
        return cast_same_shape(src, dst, src_type, dst_type);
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

/* Copy the elements of an array that differ from its earlier contents, and touch no other byte.
 *
 *   b      layout of the three arrays
 *   before contents when the tape started
 *   after  contents when the tape ended
 *   dst    the caller's array */
void
replay_copy_changed(const BufSpec *b, const void *before, const void *after, void *dst)
{
    if (b->nelems <= 0) return;
    /* Bytes compared at once where elements lie side by side; most of an array is unchanged. */
    enum { CHANGED_BLOCK_BYTES = 512 };
    size_t es = (size_t)dtype_itemsize(b->typenum);
    int nd = b->ndim;
    if (nd > MAX_DIMS) return;
    npy_intp inner = nd > 0 ? b->dims[nd - 1] : 1;
    npy_intp step = nd > 0 ? b->strides[nd - 1] : (npy_intp)es;
    npy_intp block = step == (npy_intp)es ? (npy_intp)(CHANGED_BLOCK_BYTES / es) : 1;
    npy_intp outer = b->nelems / inner;
    for (npy_intp oi = 0; oi < outer; oi++) {
        npy_intp rem = oi, off = 0;
        for (int d = nd - 2; d >= 0; d--) {
            off += (rem % b->dims[d]) * b->strides[d];
            rem /= b->dims[d];
        }
        const char *old = (const char *)before + off;
        const char *now = (const char *)after + off;
        char *to = (char *)dst + off;
        for (npy_intp j = 0; j < inner; j += block) {
            npy_intp count = inner - j < block ? inner - j : block;
            if (memcmp(old + j * step, now + j * step, (size_t)count * es) == 0) continue;
            for (npy_intp k = j; k < j + count; k++) {
                if (memcmp(old + k * step, now + k * step, es) != 0) {
                    memcpy(to + k * step, now + k * step, es);
                }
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

static int
replay_is_int_or_bool(int norm_t)
{
    switch (norm_t) {
    case NPY_BOOL:
    case NPY_BYTE:
    case NPY_UBYTE:
    case NPY_SHORT:
    case NPY_USHORT:
    case NPY_INT32:
    case NPY_UINT32:
    case NPY_INT64:
    case NPY_UINT64:
        return 1;
    default:
        return 0;
    }
}

static uint64_t
replay_read_int_as_u64(const char *p, int norm_t)
{
    switch (norm_t) {
    case NPY_BOOL:   { uint8_t v; memcpy(&v, p, 1); return v ? 1ULL : 0ULL; }
    case NPY_BYTE:   { int8_t v; memcpy(&v, p, 1); return (uint64_t)(int64_t)v; }
    case NPY_UBYTE:  { uint8_t v; memcpy(&v, p, 1); return (uint64_t)v; }
    case NPY_SHORT:  { int16_t v; memcpy(&v, p, 2); return (uint64_t)(int64_t)v; }
    case NPY_USHORT: { uint16_t v; memcpy(&v, p, 2); return (uint64_t)v; }
    case NPY_INT32:  { int32_t v; memcpy(&v, p, 4); return (uint64_t)(int64_t)v; }
    case NPY_UINT32: { uint32_t v; memcpy(&v, p, 4); return (uint64_t)v; }
    case NPY_INT64:  { int64_t v; memcpy(&v, p, 8); return (uint64_t)v; }
    case NPY_UINT64: { uint64_t v; memcpy(&v, p, 8); return v; }
    default: return 0ULL;
    }
}

static void
replay_write_u64_as_int(char *p, uint64_t v, int norm_t)
{
    switch (norm_t) {
    case NPY_BYTE:
    case NPY_UBYTE:  { uint8_t x = (uint8_t)v; memcpy(p, &x, 1); break; }
    case NPY_SHORT:
    case NPY_USHORT: { uint16_t x = (uint16_t)v; memcpy(p, &x, 2); break; }
    case NPY_INT32:
    case NPY_UINT32: { uint32_t x = (uint32_t)v; memcpy(p, &x, 4); break; }
    case NPY_INT64:
    case NPY_UINT64: { memcpy(p, &v, 8); break; }
    default: break;
    }
}

typedef struct {
    npy_intp dim;
    npy_intp in_st;
    npy_intp out_st;
    npy_intp w_st;
    int is_red;
} ReduceAxis;

static void
replay_fill_buf_bytes(BufSpec *out, const unsigned char *val, npy_intp es)
{
    char *dst = (char *)out->base_ptr;
    if (out->nelems <= 0) return;
    if (buf_is_c_contiguous(out)) {
        for (npy_intp i = 0; i < out->nelems; i++) {
            memcpy(dst + i * es, val, (size_t)es);
        }
        return;
    }
    int nd = out->ndim;
    npy_intp coords[MAX_DIMS] = {0};
    for (npy_intp i = 0; i < out->nelems; i++) {
        npy_intp off = 0;
        for (int d = 0; d < nd; d++) off += coords[d] * out->strides[d];
        memcpy(dst + off, val, (size_t)es);
        for (int d = nd - 1; d >= 0; d--) {
            coords[d]++;
            if (coords[d] < out->dims[d]) break;
            coords[d] = 0;
        }
    }
}

#define REDUCE_CAST_CHUNK 8192
#define REDUCE_STACK_CAST_ELEMS 128

static int
replay_cast_chunk_fast(const char *in_p, npy_intp in_st, int in_norm,
                       unsigned char *cast_buf, int acc_norm,
                       npy_intp cnt, int in_t, int acc_t, npy_intp acc_es)
{
    if (acc_norm == NPY_DOUBLE && in_norm == NPY_BOOL && in_st == 1) {
        double *dst = (double *)cast_buf;
        const uint8_t *src = (const uint8_t *)in_p;
        for (npy_intp k = 0; k < cnt; k++) dst[k] = src[k] ? 1.0 : 0.0;
        return 1;
    }
    if (acc_norm == NPY_DOUBLE && in_norm == NPY_INT64 && in_st == 8) {
        double *dst = (double *)cast_buf;
        const int64_t *src = (const int64_t *)in_p;
        for (npy_intp k = 0; k < cnt; k++) dst[k] = (double)src[k];
        return 1;
    }
    if (acc_norm == NPY_DOUBLE && in_norm == NPY_INT32 && in_st == 4) {
        double *dst = (double *)cast_buf;
        const int32_t *src = (const int32_t *)in_p;
        for (npy_intp k = 0; k < cnt; k++) dst[k] = (double)src[k];
        return 1;
    }
    if (acc_norm == NPY_DOUBLE && in_norm == NPY_FLOAT && in_st == 4) {
        double *dst = (double *)cast_buf;
        const float *src = (const float *)in_p;
        for (npy_intp k = 0; k < cnt; k++) dst[k] = (double)src[k];
        return 1;
    }
    if (acc_norm == NPY_FLOAT && in_norm == NPY_DOUBLE && in_st == 8) {
        float *dst = (float *)cast_buf;
        const double *src = (const double *)in_p;
        for (npy_intp k = 0; k < cnt; k++) dst[k] = (float)src[k];
        return 1;
    }
    for (npy_intp k = 0; k < cnt; k++) {
        if (!replay_cast_bytes(in_p + k * in_st, in_t, cast_buf + k * acc_es, acc_t)) {
            return 0;
        }
    }
    return 1;
}

static int
replay_reduce_inner_seg(const char *in_p, char *out_p, npy_intp len,
                        npy_intp in_st, npy_intp out_st,
                        int inner_is_red, int first_init,
                        int in_t, int acc_t, npy_intp in_es, npy_intp acc_es,
                        unsigned char *cast_buf,
                        PyUFuncGenericFunction fn, void *data)
{
    (void)in_es;
    if (len <= 0) return 1;
    if (in_t == acc_t) {
        if (first_init) {
            if (inner_is_red) {
                memcpy(out_p, in_p, (size_t)acc_es);
                if (len > 1) {
                    char *args[3] = {out_p, (char *)(in_p + in_st), out_p};
                    npy_intp n1 = len - 1;
                    npy_intp steps[3] = {0, in_st, 0};
                    fn(args, &n1, steps, data);
                }
            } else if (in_st == acc_es && out_st == acc_es) {
                memcpy(out_p, in_p, (size_t)(len * acc_es));
            } else {
                for (npy_intp k = 0; k < len; k++) {
                    memcpy(out_p + k * out_st, in_p + k * in_st, (size_t)acc_es);
                }
            }
        } else {
            char *args[3] = {out_p, (char *)in_p, out_p};
            npy_intp steps[3] = {out_st, in_st, out_st};
            fn(args, &len, steps, data);
        }
        return 1;
    }

    int in_norm = replay_normalize_typenum(in_t);
    int acc_norm = replay_normalize_typenum(acc_t);
    /* Casting path: chunk in REDUCE_CAST_CHUNK blocks matching NPY_BUFSIZE. */
    for (npy_intp off = 0; off < len; off += REDUCE_CAST_CHUNK) {
        npy_intp cnt = len - off;
        if (cnt > REDUCE_CAST_CHUNK) cnt = REDUCE_CAST_CHUNK;
        if (!replay_cast_chunk_fast(in_p + off * in_st, in_st, in_norm,
                                    cast_buf, acc_norm, cnt, in_t, acc_t, acc_es)) {
            return 0;
        }
        char *op = inner_is_red ? out_p : (out_p + off * out_st);
        if (first_init && off == 0) {
            if (inner_is_red) {
                memcpy(op, cast_buf, (size_t)acc_es);
                if (cnt > 1) {
                    char *args[3] = {op, (char *)(cast_buf + acc_es), op};
                    npy_intp n1 = cnt - 1;
                    npy_intp steps[3] = {0, acc_es, 0};
                    fn(args, &n1, steps, data);
                }
            } else if (out_st == acc_es) {
                memcpy(op, cast_buf, (size_t)(cnt * acc_es));
            } else {
                for (npy_intp k = 0; k < cnt; k++) {
                    memcpy(op + k * out_st, cast_buf + k * acc_es, (size_t)acc_es);
                }
            }
        } else {
            char *args[3] = {op, (char *)cast_buf, op};
            npy_intp steps[3] = {out_st, acc_es, out_st};
            fn(args, &cnt, steps, data);
        }
    }
    return 1;
}

int
replay_exec_reduce_gen(const BufSpec *in, const BufSpec *where_buf, BufSpec *out,
                       int subop, int flags, int axis_mask, int in_typenum, int acc_typenum,
                       const unsigned char *init_bytes, PyUFuncGenericFunction fn, void *data)
{
    if (out->nelems <= 0) return 1;
    int in_norm = replay_normalize_typenum(in_typenum);
    int acc_norm = replay_normalize_typenum(acc_typenum);
    npy_intp in_es = (npy_intp)dtype_itemsize(in_typenum);
    npy_intp acc_es = (npy_intp)dtype_itemsize(acc_typenum);
    int has_init = (flags & RED_FLAG_HAS_INITIAL) != 0;
    int keepdims = (flags & RED_FLAG_KEEPDIMS) != 0;
    int where_false = (flags & RED_FLAG_WHERE_FALSE) != 0;

    unsigned char zero_init[16];
    memset(zero_init, 0, sizeof(zero_init));
    const unsigned char *fill_val = NULL;
    int need_first_init = 0;

    if (subop == RED_SUM) {
        fill_val = has_init ? init_bytes : zero_init;
    } else if (subop == RED_MAX || subop == RED_MIN) {
        if (has_init) {
            fill_val = init_bytes;
        } else {
            if (in->nelems <= 0 || where_false || where_buf != NULL) return 0;
            need_first_init = 1;
        }
    } else {
        return 0;
    }

    if (!need_first_init) {
        replay_fill_buf_bytes(out, fill_val, acc_es);
        if (where_false || in->nelems <= 0) return 1;
    }

    const char *in_base = (const char *)in->base_ptr;
    char *out_base = (char *)out->base_ptr;
    const char *w_base = where_buf ? (const char *)where_buf->base_ptr : NULL;
    npy_intp w_strides[MAX_DIMS] = {0};
    if (where_buf != NULL) {
        if (where_buf->ndim > in->ndim || in->ndim > MAX_DIMS) return 0;
        int shift = in->ndim - where_buf->ndim;
        for (int d = 0; d < in->ndim; d++) {
            int wd = d - shift;
            if (wd < 0 || (where_buf->dims[wd] == 1 && in->dims[d] != 1)) {
                w_strides[d] = 0;
            } else {
                w_strides[d] = where_buf->strides[wd];
            }
        }
    }

    /* axis=() or 0-D input: combine each element individually into its matching output slot. */
    if (axis_mask == 0 || in->ndim == 0) {
        int nd = in->ndim;
        npy_intp coords[MAX_DIMS] = {0};
        for (npy_intp i = 0; i < in->nelems; i++) {
            npy_intp ioff = 0, ooff = 0, woff = 0;
            for (int d = 0; d < nd; d++) {
                ioff += coords[d] * in->strides[d];
                ooff += coords[d] * out->strides[d];
                if (where_buf != NULL) woff += coords[d] * w_strides[d];
            }
            if (where_buf == NULL || ((uint8_t)w_base[woff]) != 0) {
                unsigned char val_buf[16];
                if (!replay_cast_bytes(in_base + ioff, in_typenum, val_buf, acc_typenum)) return 0;
                if (need_first_init) {
                    memcpy(out_base + ooff, val_buf, (size_t)acc_es);
                } else {
                    char *op = out_base + ooff;
                    char *args[3] = {op, (char *)val_buf, op};
                    npy_intp n1 = 1;
                    npy_intp steps[3] = {0, 0, 0};
                    fn(args, &n1, steps, data);
                }
            }
            for (int d = nd - 1; d >= 0; d--) {
                coords[d]++;
                if (coords[d] < in->dims[d]) break;
                coords[d] = 0;
            }
        }
        return 1;
    }

    /* Build KEEPORDER axis schedule: drop size-1, stable-sort descending by |in_st| (0 first). */
    int nd = in->ndim;
    if (nd > MAX_DIMS) return 0;
    ReduceAxis axes[MAX_DIMS];
    int nax = 0;
    int out_d = 0;
    for (int d = 0; d < nd; d++) {
        int is_red = (axis_mask >> d) & 1;
        npy_intp ost = 0;
        if (is_red) {
            if (keepdims) out_d++;
        } else {
            if (out_d >= out->ndim) return 0;
            ost = out->strides[out_d++];
        }
        if (in->dims[d] == 1) continue;
        axes[nax].dim = in->dims[d];
        axes[nax].in_st = in->strides[d];
        axes[nax].out_st = ost;
        axes[nax].w_st = where_buf ? w_strides[d] : 0;
        axes[nax].is_red = is_red;
        nax++;
    }
    if (nax == 0) {
        axes[0].dim = 1;
        axes[0].in_st = 0;
        axes[0].out_st = 0;
        axes[0].w_st = 0;
        axes[0].is_red = 1;
        nax = 1;
    }

    /* Stable insertion sort descending by |in_st|; treat in_st == 0 as largest (outermost). */
    for (int i = 1; i < nax; i++) {
        ReduceAxis key = axes[i];
        uint64_t key_mag = (key.in_st == 0) ? UINT64_MAX : (uint64_t)(key.in_st < 0 ? -key.in_st : key.in_st);
        int j = i - 1;
        while (j >= 0) {
            npy_intp js = axes[j].in_st;
            uint64_t j_mag = (js == 0) ? UINT64_MAX : (uint64_t)(js < 0 ? -js : js);
            if (j_mag < key_mag) {
                axes[j + 1] = axes[j];
                j--;
            } else {
                break;
            }
        }
        axes[j + 1] = key;
    }

    /* Coalesce adjacent axes sharing is_red with contiguous strides. */
    int c_nax = 1;
    for (int i = 1; i < nax; i++) {
        ReduceAxis *prev = &axes[c_nax - 1];
        ReduceAxis *cur = &axes[i];
        int can_merge = (prev->is_red == cur->is_red)
            && (prev->in_st == cur->dim * cur->in_st)
            && (prev->out_st == cur->dim * cur->out_st)
            && (where_buf == NULL || prev->w_st == cur->dim * cur->w_st);
        if (can_merge) {
            prev->dim *= cur->dim;
            prev->in_st = cur->in_st;
            prev->out_st = cur->out_st;
            prev->w_st = cur->w_st;
        } else {
            axes[c_nax++] = *cur;
        }
    }
    nax = c_nax;

    ReduceAxis *inner = &axes[nax - 1];
    int n_outer = nax - 1;
    npy_intp outer_total = 1;
    for (int d = 0; d < n_outer; d++) outer_total *= axes[d].dim;

    /* Integer/bool RED_SUM fast path: accumulate in uint64_t to avoid signed overflow UB. */
    if (subop == RED_SUM && replay_is_int_or_bool(in_norm)
        && replay_is_int_or_bool(acc_norm) && acc_norm != NPY_BOOL) {
        int fast_i8_acc = (acc_norm == NPY_INT64 || acc_norm == NPY_UINT64);
        int inner_contig_in = (inner->in_st == in_es);
        int inner_contig_out = (inner->out_st == 8);
        npy_intp coords[MAX_DIMS] = {0};
        for (npy_intp oi = 0; oi < outer_total; oi++) {
            npy_intp ioff = 0, ooff = 0, woff = 0;
            for (int d = 0; d < n_outer; d++) {
                ioff += coords[d] * axes[d].in_st;
                ooff += coords[d] * axes[d].out_st;
                if (where_buf != NULL) woff += coords[d] * axes[d].w_st;
            }
            const char *ip = in_base + ioff;
            char *op = out_base + ooff;
            const char *wp = where_buf ? (w_base + woff) : NULL;
            npy_intp len = inner->dim;
            if (inner->is_red) {
                uint64_t acc = replay_read_int_as_u64(op, acc_norm);
                if (where_buf == NULL && inner_contig_in && fast_i8_acc) {
                    if (in_norm == NPY_BOOL) {
                        const uint8_t *bp = (const uint8_t *)ip;
                        for (npy_intp k = 0; k < len; k++) acc += (uint64_t)(bp[k] != 0);
                    } else if (in_norm == NPY_INT64 || in_norm == NPY_UINT64) {
                        const uint64_t *up = (const uint64_t *)ip;
                        for (npy_intp k = 0; k < len; k++) acc += up[k];
                    } else if (in_norm == NPY_INT32) {
                        const int32_t *sp = (const int32_t *)ip;
                        for (npy_intp k = 0; k < len; k++) acc += (uint64_t)(int64_t)sp[k];
                    } else if (in_norm == NPY_UINT32) {
                        const uint32_t *up = (const uint32_t *)ip;
                        for (npy_intp k = 0; k < len; k++) acc += (uint64_t)up[k];
                    } else {
                        for (npy_intp k = 0; k < len; k++) {
                            acc += replay_read_int_as_u64(ip + k * inner->in_st, in_norm);
                        }
                    }
                } else if (where_buf == NULL) {
                    for (npy_intp k = 0; k < len; k++) {
                        acc += replay_read_int_as_u64(ip + k * inner->in_st, in_norm);
                    }
                } else {
                    for (npy_intp k = 0; k < len; k++) {
                        if ((uint8_t)wp[k * inner->w_st]) {
                            acc += replay_read_int_as_u64(ip + k * inner->in_st, in_norm);
                        }
                    }
                }
                replay_write_u64_as_int(op, acc, acc_norm);
            } else if (where_buf == NULL && inner_contig_in && inner_contig_out && fast_i8_acc) {
                uint64_t *dp = (uint64_t *)op;
                if (in_norm == NPY_BOOL) {
                    const uint8_t *bp = (const uint8_t *)ip;
                    for (npy_intp k = 0; k < len; k++) dp[k] += (uint64_t)(bp[k] != 0);
                } else if (in_norm == NPY_INT64 || in_norm == NPY_UINT64) {
                    const uint64_t *up = (const uint64_t *)ip;
                    for (npy_intp k = 0; k < len; k++) dp[k] += up[k];
                } else if (in_norm == NPY_INT32) {
                    const int32_t *sp = (const int32_t *)ip;
                    for (npy_intp k = 0; k < len; k++) dp[k] += (uint64_t)(int64_t)sp[k];
                } else if (in_norm == NPY_UINT32) {
                    const uint32_t *up = (const uint32_t *)ip;
                    for (npy_intp k = 0; k < len; k++) dp[k] += (uint64_t)up[k];
                } else {
                    for (npy_intp k = 0; k < len; k++) {
                        dp[k] += replay_read_int_as_u64(ip + k * inner->in_st, in_norm);
                    }
                }
            } else if (where_buf == NULL) {
                for (npy_intp k = 0; k < len; k++) {
                    char *dst = op + k * inner->out_st;
                    uint64_t acc = replay_read_int_as_u64(dst, acc_norm);
                    acc += replay_read_int_as_u64(ip + k * inner->in_st, in_norm);
                    replay_write_u64_as_int(dst, acc, acc_norm);
                }
            } else {
                for (npy_intp k = 0; k < len; k++) {
                    if ((uint8_t)wp[k * inner->w_st]) {
                        char *dst = op + k * inner->out_st;
                        uint64_t acc = replay_read_int_as_u64(dst, acc_norm);
                        acc += replay_read_int_as_u64(ip + k * inner->in_st, in_norm);
                        replay_write_u64_as_int(dst, acc, acc_norm);
                    }
                }
            }
            for (int d = n_outer - 1; d >= 0; d--) {
                coords[d]++;
                if (coords[d] < axes[d].dim) break;
                coords[d] = 0;
            }
        }
        return 1;
    }

    unsigned char stack_cast[REDUCE_STACK_CAST_ELEMS * 16];
    unsigned char *cast_buf = NULL;
    int cast_heap = 0;
    int ok = 1;
    if (in_norm != acc_norm) {
        npy_intp chunk = inner->dim < REDUCE_CAST_CHUNK ? inner->dim : REDUCE_CAST_CHUNK;
        if (chunk <= REDUCE_STACK_CAST_ELEMS) {
            cast_buf = stack_cast;
        } else {
            cast_buf = (unsigned char *)malloc((size_t)(chunk * acc_es));
            if (cast_buf == NULL) return 0;
            cast_heap = 1;
        }
    }

    npy_intp coords[MAX_DIMS] = {0};
    for (npy_intp oi = 0; oi < outer_total; oi++) {
        npy_intp ioff = 0, ooff = 0, woff = 0;
        int is_first_red_slice = need_first_init;
        for (int d = 0; d < n_outer; d++) {
            ioff += coords[d] * axes[d].in_st;
            ooff += coords[d] * axes[d].out_st;
            if (where_buf != NULL) woff += coords[d] * axes[d].w_st;
            if (axes[d].is_red && coords[d] != 0) is_first_red_slice = 0;
        }
        const char *ip = in_base + ioff;
        char *op = out_base + ooff;
        if (where_buf == NULL) {
            if (!replay_reduce_inner_seg(ip, op, inner->dim, inner->in_st, inner->out_st,
                                         inner->is_red, is_first_red_slice,
                                         in_typenum, acc_typenum, in_es, acc_es,
                                         cast_buf, fn, data)) {
                ok = 0;
                break;
            }
        } else {
            const char *wp = w_base + woff;
            if (inner->w_st == 0) {
                if ((uint8_t)wp[0]) {
                    if (!replay_reduce_inner_seg(ip, op, inner->dim, inner->in_st, inner->out_st,
                                                 inner->is_red, 0,
                                                 in_typenum, acc_typenum, in_es, acc_es,
                                                 cast_buf, fn, data)) {
                        ok = 0;
                        break;
                    }
                }
            } else {
                npy_intp step_blk = (in_norm != acc_norm && inner->dim > REDUCE_CAST_CHUNK)
                    ? REDUCE_CAST_CHUNK : inner->dim;
                for (npy_intp c0 = 0; c0 < inner->dim; c0 += step_blk) {
                    npy_intp c1 = c0 + step_blk;
                    if (c1 > inner->dim) c1 = inner->dim;
                    npy_intp k = c0;
                    while (k < c1) {
                        while (k < c1 && (uint8_t)wp[k * inner->w_st] == 0) k++;
                        if (k >= c1) break;
                        npy_intp r0 = k;
                        while (k < c1 && (uint8_t)wp[k * inner->w_st] != 0) k++;
                        npy_intp rlen = k - r0;
                        char *seg_op = inner->is_red ? op : (op + r0 * inner->out_st);
                        if (!replay_reduce_inner_seg(ip + r0 * inner->in_st, seg_op, rlen,
                                                     inner->in_st, inner->out_st,
                                                     inner->is_red, 0,
                                                     in_typenum, acc_typenum, in_es, acc_es,
                                                     cast_buf, fn, data)) {
                            ok = 0;
                            break;
                        }
                    }
                    if (!ok) break;
                }
                if (!ok) break;
            }
        }
        for (int d = n_outer - 1; d >= 0; d--) {
            coords[d]++;
            if (coords[d] < axes[d].dim) break;
            coords[d] = 0;
        }
    }
    if (cast_heap) free(cast_buf);
    return ok;
}

static npy_intp
replay_argmin_1d_strided(const char *src, npy_intp len, npy_intp stride, int subop, int norm_t)
{
    int is_max = (subop == ARGMAX_SUB);
    npy_intp best = 0;
    switch (norm_t) {
    case NPY_BOOL: {
        uint8_t b0; memcpy(&b0, src, 1);
        int bv = (b0 != 0);
        if ((is_max && bv) || (!is_max && !bv)) return 0;
        for (npy_intp j = 1; j < len; j++) {
            uint8_t bj; memcpy(&bj, src + j * stride, 1);
            int v = (bj != 0);
            if (is_max ? v : !v) return j;
        }
        return 0;
    }
    case NPY_BYTE: {
        int8_t bv; memcpy(&bv, src, 1);
        for (npy_intp j = 1; j < len; j++) {
            int8_t v; memcpy(&v, src + j * stride, 1);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_UBYTE: {
        uint8_t bv; memcpy(&bv, src, 1);
        for (npy_intp j = 1; j < len; j++) {
            uint8_t v; memcpy(&v, src + j * stride, 1);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_SHORT: {
        int16_t bv; memcpy(&bv, src, 2);
        for (npy_intp j = 1; j < len; j++) {
            int16_t v; memcpy(&v, src + j * stride, 2);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_USHORT: {
        uint16_t bv; memcpy(&bv, src, 2);
        for (npy_intp j = 1; j < len; j++) {
            uint16_t v; memcpy(&v, src + j * stride, 2);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_INT32: {
        int32_t bv; memcpy(&bv, src, 4);
        for (npy_intp j = 1; j < len; j++) {
            int32_t v; memcpy(&v, src + j * stride, 4);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_UINT32: {
        uint32_t bv; memcpy(&bv, src, 4);
        for (npy_intp j = 1; j < len; j++) {
            uint32_t v; memcpy(&v, src + j * stride, 4);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_INT64: {
        int64_t bv; memcpy(&bv, src, 8);
        for (npy_intp j = 1; j < len; j++) {
            int64_t v; memcpy(&v, src + j * stride, 8);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_UINT64: {
        uint64_t bv; memcpy(&bv, src, 8);
        for (npy_intp j = 1; j < len; j++) {
            uint64_t v; memcpy(&v, src + j * stride, 8);
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_HALF: {
        uint16_t h0; memcpy(&h0, src, 2);
        float bv = replay_half_to_float(h0);
        if (isnan(bv)) return 0;
        for (npy_intp j = 1; j < len; j++) {
            uint16_t hj; memcpy(&hj, src + j * stride, 2);
            float v = replay_half_to_float(hj);
            if (isnan(v)) return j;
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_FLOAT: {
        float bv; memcpy(&bv, src, 4);
        if (isnan(bv)) return 0;
        for (npy_intp j = 1; j < len; j++) {
            float v; memcpy(&v, src + j * stride, 4);
            if (isnan(v)) return j;
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_DOUBLE: {
        double bv; memcpy(&bv, src, 8);
        if (isnan(bv)) return 0;
        for (npy_intp j = 1; j < len; j++) {
            double v; memcpy(&v, src + j * stride, 8);
            if (isnan(v)) return j;
            if (is_max ? (v > bv) : (v < bv)) { bv = v; best = j; }
        }
        return best;
    }
    case NPY_CFLOAT: {
        float b[2]; memcpy(b, src, 8);
        if (isnan(b[0]) || isnan(b[1])) return 0;
        for (npy_intp j = 1; j < len; j++) {
            float v[2]; memcpy(v, src + j * stride, 8);
            if (isnan(v[0]) || isnan(v[1])) return j;
            int better = is_max
                ? (v[0] > b[0] || (v[0] == b[0] && v[1] > b[1]))
                : (v[0] < b[0] || (v[0] == b[0] && v[1] < b[1]));
            if (better) { b[0] = v[0]; b[1] = v[1]; best = j; }
        }
        return best;
    }
    case NPY_CDOUBLE: {
        double b[2]; memcpy(b, src, 16);
        if (isnan(b[0]) || isnan(b[1])) return 0;
        for (npy_intp j = 1; j < len; j++) {
            double v[2]; memcpy(v, src + j * stride, 16);
            if (isnan(v[0]) || isnan(v[1])) return j;
            int better = is_max
                ? (v[0] > b[0] || (v[0] == b[0] && v[1] > b[1]))
                : (v[0] < b[0] || (v[0] == b[0] && v[1] < b[1]));
            if (better) { b[0] = v[0]; b[1] = v[1]; best = j; }
        }
        return best;
    }
    default:
        return -1;
    }
}

static int
replay_elem_is_better_or_nan(const char *vp, const char *bp, int subop, int norm_t, int *is_nan)
{
    int is_max = (subop == ARGMAX_SUB);
    *is_nan = 0;
    switch (norm_t) {
    case NPY_BOOL: {
        uint8_t v, b; memcpy(&v, vp, 1); memcpy(&b, bp, 1);
        int iv = v != 0, ib = b != 0;
        if (is_max) { if (iv) { *is_nan = 1; return 1; } return 0; }
        if (!iv) { *is_nan = 1; return 1; }
        return iv != ib;
    }
    case NPY_BYTE:   { int8_t v, b; memcpy(&v, vp, 1); memcpy(&b, bp, 1); return is_max ? v > b : v < b; }
    case NPY_UBYTE:  { uint8_t v, b; memcpy(&v, vp, 1); memcpy(&b, bp, 1); return is_max ? v > b : v < b; }
    case NPY_SHORT:  { int16_t v, b; memcpy(&v, vp, 2); memcpy(&b, bp, 2); return is_max ? v > b : v < b; }
    case NPY_USHORT: { uint16_t v, b; memcpy(&v, vp, 2); memcpy(&b, bp, 2); return is_max ? v > b : v < b; }
    case NPY_INT32:  { int32_t v, b; memcpy(&v, vp, 4); memcpy(&b, bp, 4); return is_max ? v > b : v < b; }
    case NPY_UINT32: { uint32_t v, b; memcpy(&v, vp, 4); memcpy(&b, bp, 4); return is_max ? v > b : v < b; }
    case NPY_INT64:  { int64_t v, b; memcpy(&v, vp, 8); memcpy(&b, bp, 8); return is_max ? v > b : v < b; }
    case NPY_UINT64: { uint64_t v, b; memcpy(&v, vp, 8); memcpy(&b, bp, 8); return is_max ? v > b : v < b; }
    case NPY_HALF: {
        uint16_t hv, hb; memcpy(&hv, vp, 2); memcpy(&hb, bp, 2);
        float v = replay_half_to_float(hv), b = replay_half_to_float(hb);
        if (isnan(v)) { *is_nan = 1; return 1; }
        return is_max ? v > b : v < b;
    }
    case NPY_FLOAT: {
        float v, b; memcpy(&v, vp, 4); memcpy(&b, bp, 4);
        if (isnan(v)) { *is_nan = 1; return 1; }
        return is_max ? v > b : v < b;
    }
    case NPY_DOUBLE: {
        double v, b; memcpy(&v, vp, 8); memcpy(&b, bp, 8);
        if (isnan(v)) { *is_nan = 1; return 1; }
        return is_max ? v > b : v < b;
    }
    case NPY_CFLOAT: {
        float v[2], b[2]; memcpy(v, vp, 8); memcpy(b, bp, 8);
        if (isnan(v[0]) || isnan(v[1])) { *is_nan = 1; return 1; }
        return is_max
            ? (v[0] > b[0] || (v[0] == b[0] && v[1] > b[1]))
            : (v[0] < b[0] || (v[0] == b[0] && v[1] < b[1]));
    }
    case NPY_CDOUBLE: {
        double v[2], b[2]; memcpy(v, vp, 16); memcpy(b, bp, 16);
        if (isnan(v[0]) || isnan(v[1])) { *is_nan = 1; return 1; }
        return is_max
            ? (v[0] > b[0] || (v[0] == b[0] && v[1] > b[1]))
            : (v[0] < b[0] || (v[0] == b[0] && v[1] < b[1]));
    }
    default:
        return 0;
    }
}

static int
replay_elem_is_early_stop(const char *vp, int subop, int norm_t)
{
    int is_max = (subop == ARGMAX_SUB);
    switch (norm_t) {
    case NPY_BOOL: {
        uint8_t v; memcpy(&v, vp, 1);
        return is_max ? (v != 0) : (v == 0);
    }
    case NPY_HALF: {
        uint16_t hv; memcpy(&hv, vp, 2);
        return isnan(replay_half_to_float(hv));
    }
    case NPY_FLOAT: {
        float v; memcpy(&v, vp, 4);
        return isnan(v);
    }
    case NPY_DOUBLE: {
        double v; memcpy(&v, vp, 8);
        return isnan(v);
    }
    case NPY_CFLOAT: {
        float v[2]; memcpy(v, vp, 8);
        return isnan(v[0]) || isnan(v[1]);
    }
    case NPY_CDOUBLE: {
        double v[2]; memcpy(v, vp, 16);
        return isnan(v[0]) || isnan(v[1]);
    }
    default:
        return 0;
    }
}

int
replay_argmin_all_c_order(const BufSpec *in, int subop, int typenum, npy_intp *out_idx)
{
    npy_intp n = in->nelems;
    if (n <= 0) return 0;
    int norm_t = replay_normalize_typenum(typenum);
    npy_intp es = (npy_intp)dtype_itemsize(typenum);
    if (buf_is_c_contiguous(in) || in->ndim <= 1) {
        npy_intp st = (in->ndim == 1) ? in->strides[0] : es;
        npy_intp idx = replay_argmin_1d_strided((const char *)in->base_ptr, n, st, subop, norm_t);
        if (idx < 0) return 0;
        *out_idx = idx;
        return 1;
    }
    int nd = in->ndim;
    if (nd > MAX_DIMS) return 0;
    const char *base = (const char *)in->base_ptr;
    npy_intp coords[MAX_DIMS] = {0};
    unsigned char best_val[16];
    memcpy(best_val, base, (size_t)es);
    npy_intp best = 0;
    if (replay_elem_is_early_stop((const char *)best_val, subop, norm_t)) {
        *out_idx = 0;
        return 1;
    }
    for (npy_intp i = 1; i < n; i++) {
        for (int d = nd - 1; d >= 0; d--) {
            coords[d]++;
            if (coords[d] < in->dims[d]) break;
            coords[d] = 0;
        }
        npy_intp off = 0;
        for (int d = 0; d < nd; d++) off += coords[d] * in->strides[d];
        const char *vp = base + off;
        int is_stop = 0;
        if (replay_elem_is_better_or_nan(vp, (const char *)best_val, subop, norm_t, &is_stop)) {
            best = i;
            if (is_stop) break;
            memcpy(best_val, vp, (size_t)es);
        }
    }
    *out_idx = best;
    return 1;
}

int
replay_exec_argmin_gen(const BufSpec *in, BufSpec *out, int subop, int typenum, int axis, int keepdims)
{
    (void)keepdims;
    if (in->nelems <= 0) return 0;
    int norm_t = replay_normalize_typenum(typenum);
    if (axis < 0) {
        npy_intp idx = 0;
        if (!replay_argmin_all_c_order(in, subop, typenum, &idx)) return 0;
        int64_t val = (int64_t)idx;
        memcpy(out->base_ptr, &val, sizeof(val));
        return 1;
    }
    int nd = in->ndim;
    if (axis >= nd || nd > MAX_DIMS) return 0;
    npy_intp ax_len = in->dims[axis];
    npy_intp ax_st = in->strides[axis];
    const char *in_base = (const char *)in->base_ptr;
    char *out_base = (char *)out->base_ptr;
    int out_is_contig = buf_is_c_contiguous(out);
    int out_keep = (out->ndim == nd);

    int outer_axes[MAX_DIMS];
    int out_ax_map[MAX_DIMS];
    int n_outer = 0;
    int od = 0;
    for (int d = 0; d < nd; d++) {
        if (d == axis) {
            if (out_keep) od++;
            continue;
        }
        outer_axes[n_outer] = d;
        out_ax_map[n_outer] = od++;
        n_outer++;
    }
    npy_intp outer_total = out->nelems;
    npy_intp coords[MAX_DIMS] = {0};
    for (npy_intp oi = 0; oi < outer_total; oi++) {
        npy_intp ioff = 0, ooff = 0;
        for (int k = 0; k < n_outer; k++) {
            int d = outer_axes[k];
            ioff += coords[k] * in->strides[d];
            if (!out_is_contig) ooff += coords[k] * out->strides[out_ax_map[k]];
        }
        npy_intp idx = replay_argmin_1d_strided(in_base + ioff, ax_len, ax_st, subop, norm_t);
        if (idx < 0) return 0;
        int64_t val = (int64_t)idx;
        if (out_is_contig) {
            memcpy(out_base + oi * (npy_intp)sizeof(int64_t), &val, sizeof(val));
        } else {
            memcpy(out_base + ooff, &val, sizeof(val));
        }
        for (int k = n_outer - 1; k >= 0; k--) {
            coords[k]++;
            if (coords[k] < in->dims[outer_axes[k]]) break;
            coords[k] = 0;
        }
    }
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
                 double * restrict c, npy_intp M, npy_intp N, double zero)
{
    /* `zero` is what the sum of the products starts from: +0 turns a product of -0 into +0, and -0 keeps it. */
    for (npy_intp r = 0; r < M; r++) {
        double av = a[r];
        double * restrict cr = c + r * N;
        for (npy_intp j = 0; j < N; j++) {
            cr[j] = zero + av * b[j];
        }
    }
}

void
replay_outer_add_k1(const double * restrict a, const double * restrict b,
             double * restrict acc, npy_intp M, npy_intp N, double zero)
{
    for (npy_intp r = 0; r < M; r++) {
        double av = a[r];
        double * restrict cr = acc + r * N;
        for (npy_intp j = 0; j < N; j++) {
            double prod = zero + av * b[j];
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
        } else if (n_scalars == 1) {
            ((void (*)(const double *, const double *, const double *, const double *, double *, size_t, double))fn)(v0, v1, v2, v3, out, n, s0);
        } else {
            ((void (*)(const double *, const double *, const double *, const double *, double *, size_t, double, double))fn)(v0, v1, v2, v3, out, n, s0, s1);
        }
    }
}

void
replay_dispatch_fused_elem_f32(void *fn, int n_vecs, int n_scalars,
                               const float *v0, const float *v1, const float *v2, const float *v3,
                               float *out, size_t n, float s0, float s1)
{
    if (n_vecs == 1) {
        if (n_scalars == 0) {
            ((void (*)(const float *, float *, size_t))fn)(v0, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const float *, float *, size_t, float))fn)(v0, out, n, s0);
        } else {
            ((void (*)(const float *, float *, size_t, float, float))fn)(v0, out, n, s0, s1);
        }
    } else if (n_vecs == 2) {
        if (n_scalars == 0) {
            ((void (*)(const float *, const float *, float *, size_t))fn)(v0, v1, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const float *, const float *, float *, size_t, float))fn)(v0, v1, out, n, s0);
        } else {
            ((void (*)(const float *, const float *, float *, size_t, float, float))fn)(v0, v1, out, n, s0, s1);
        }
    } else if (n_vecs == 3) {
        if (n_scalars == 0) {
            ((void (*)(const float *, const float *, const float *, float *, size_t))fn)(v0, v1, v2, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const float *, const float *, const float *, float *, size_t, float))fn)(v0, v1, v2, out, n, s0);
        } else {
            ((void (*)(const float *, const float *, const float *, float *, size_t, float, float))fn)(v0, v1, v2, out, n, s0, s1);
        }
    } else if (n_vecs == 4) {
        if (n_scalars == 0) {
            ((void (*)(const float *, const float *, const float *, const float *, float *, size_t))fn)(v0, v1, v2, v3, out, n);
        } else if (n_scalars == 1) {
            ((void (*)(const float *, const float *, const float *, const float *, float *, size_t, float))fn)(v0, v1, v2, v3, out, n, s0);
        } else {
            ((void (*)(const float *, const float *, const float *, const float *, float *, size_t, float, float))fn)(v0, v1, v2, v3, out, n, s0, s1);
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

/* 1 if `count` float64 elements at `off`, `off + step`, ... from the data pointer of buffer
 * `buf_id` all lie inside the root buffer that it is part of. */
static int
flap_range_inside(const Tape *t, int buf_id, npy_intp off, npy_intp step, npy_intp count)
{
    int root = t->bufs[buf_id].root;
    npy_intp lo, hi, travel, last;
    if (count <= 0) {
        return 1;
    }
    buf_byte_extent(&t->bufs[root], &lo, &hi);
    npy_intp in_root = (npy_intp)((intptr_t)t->live_ptrs[buf_id] - (intptr_t)t->live_ptrs[root]);
    if (__builtin_add_overflow(off, in_root, &off) ||
        __builtin_mul_overflow(count - 1, step, &travel) || __builtin_add_overflow(off, travel, &last)) {
        return 0;
    }
    npy_intp first_byte = off < last ? off : last;
    npy_intp last_elem = off < last ? last : off;
    return first_byte >= lo && last_elem <= hi - (npy_intp)sizeof(double);
}

int
replay_exec_fused_scalar_loop(Tape *t, const FlapProgram *p, void **ptrs)
{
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
            npy_intp term;
            if (__builtin_mul_overflow(st->term_coeffs[ti], t->dyn_ints[st->term_slots[ti]], &term) ||
                __builtin_add_overflow(off, term, &off)) {
                return 0;
            }
        }
        if (!flap_range_inside(t, st->buf_id, off, st->step_bytes, p->count)) return 0;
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

/* Read one element of an index buffer. The type is INT32 or INT64: registration refuses others. */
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

int
replay_exec_scatter_2d(const BufSpec *row_idx, const BufSpec *col_idx, const BufSpec *val,
                       BufSpec *dst, const void *scalar_bytes, int is_scalar, npy_intp L)
{
    if (dst->ndim != 2 || row_idx->ndim != 1 || col_idx->ndim != 1) return 0;
    if (L == 0) return 1;
    npy_intp M = dst->dims[0], N = dst->dims[1];
    npy_intp s0 = dst->strides[0], s1 = dst->strides[1];
    size_t es = (size_t)dtype_itemsize(dst->typenum);
    const char *rp = (const char *)row_idx->base_ptr;
    const char *cp = (const char *)col_idx->base_ptr;
    npy_intp rs = row_idx->strides[0], cs = col_idx->strides[0];
    int rt = row_idx->typenum, ct = col_idx->typenum;
    char *dp = (char *)dst->base_ptr;

    /* Bounds-check every coordinate before mutating dst. */
    for (npy_intp k = 0; k < L; k++) {
        int64_t r = read_index_elem(rp + k * rs, rt);
        int64_t c = read_index_elem(cp + k * cs, ct);
        if (r < 0) r += M;
        if (c < 0) c += N;
        if (r < 0 || r >= M || c < 0 || c >= N) return 0;
    }

    if (is_scalar) {
        for (npy_intp k = 0; k < L; k++) {
            int64_t r = read_index_elem(rp + k * rs, rt);
            int64_t c = read_index_elem(cp + k * cs, ct);
            if (r < 0) r += M;
            if (c < 0) c += N;
            memcpy(dp + (npy_intp)r * s0 + (npy_intp)c * s1, scalar_bytes, es);
        }
        return 1;
    }

    const char *vp = (const char *)val->base_ptr;
    npy_intp vs = (val->nelems == 1 && L > 1) ? 0 : val->strides[0];
    for (npy_intp k = 0; k < L; k++) {
        int64_t r = read_index_elem(rp + k * rs, rt);
        int64_t c = read_index_elem(cp + k * cs, ct);
        if (r < 0) r += M;
        if (c < 0) c += N;
        memcpy(dp + (npy_intp)r * s0 + (npy_intp)c * s1, vp + k * vs, es);
    }
    return 1;
}

int
replay_exec_bm_scatter_2d(const uint64_t *mask, const BufSpec *row_src, const BufSpec *col_src,
                          const BufSpec *val_src, BufSpec *dst, const void *scalar_bytes,
                          int is_scalar, npy_intp n)
{
    if (dst->ndim != 2 || row_src->ndim != 1 || col_src->ndim != 1) return 0;
    if (n <= 0) return 1;
    npy_intp M = dst->dims[0], N = dst->dims[1];
    npy_intp s0 = dst->strides[0], s1 = dst->strides[1];
    size_t es = (size_t)dtype_itemsize(dst->typenum);
    char *dp = (char *)dst->base_ptr;
    size_t nwords = bm_word_count((size_t)n);

    /* Fast path for contiguous int64 coordinate arrays (e.g. mandelbrot2). */
    if (row_src->typenum == NPY_INT64 && col_src->typenum == NPY_INT64 &&
        buf_is_c_contiguous(row_src) && buf_is_c_contiguous(col_src)) {
        const int64_t *rp = (const int64_t *)row_src->base_ptr;
        const int64_t *cp = (const int64_t *)col_src->base_ptr;
        if (is_scalar && es == 8) {
            uint64_t sval = 0;
            memcpy(&sval, scalar_bytes, 8);
            for (size_t wi = 0; wi < nwords; wi++) {
                uint64_t bits = mask[wi];
                if (bits == 0) continue;
                size_t base = wi << 6;
                while (bits != 0) {
                    int tz = __builtin_ctzll(bits);
                    size_t k = base + (size_t)tz;
                    int64_t r = rp[k];
                    int64_t c = cp[k];
                    if (r < 0) r += M;
                    if (c < 0) c += N;
                    if ((uint64_t)r >= (uint64_t)M || (uint64_t)c >= (uint64_t)N) return 0;
                    memcpy(dp + (npy_intp)r * s0 + (npy_intp)c * s1, &sval, 8);
                    bits &= bits - 1ULL;
                }
            }
            return 1;
        }
        if (!is_scalar && es == 16 && buf_is_c_contiguous(val_src)) {
            const char *vp = (const char *)val_src->base_ptr;
            for (size_t wi = 0; wi < nwords; wi++) {
                uint64_t bits = mask[wi];
                if (bits == 0) continue;
                size_t base = wi << 6;
                while (bits != 0) {
                    int tz = __builtin_ctzll(bits);
                    size_t k = base + (size_t)tz;
                    int64_t r = rp[k];
                    int64_t c = cp[k];
                    if (r < 0) r += M;
                    if (c < 0) c += N;
                    if ((uint64_t)r >= (uint64_t)M || (uint64_t)c >= (uint64_t)N) return 0;
                    memcpy(dp + (npy_intp)r * s0 + (npy_intp)c * s1, vp + k * 16, 16);
                    bits &= bits - 1ULL;
                }
            }
            return 1;
        }
    }

    const char *rp = (const char *)row_src->base_ptr;
    const char *cp = (const char *)col_src->base_ptr;
    npy_intp rs = row_src->strides[0], cs = col_src->strides[0];
    int rt = row_src->typenum, ct = col_src->typenum;
    const char *vp = is_scalar ? NULL : (const char *)val_src->base_ptr;
    npy_intp vs = is_scalar ? 0 : val_src->strides[0];

    for (size_t wi = 0; wi < nwords; wi++) {
        uint64_t bits = mask[wi];
        if (bits == 0) continue;
        size_t base = wi << 6;
        while (bits != 0) {
            int tz = __builtin_ctzll(bits);
            npy_intp k = (npy_intp)(base + (size_t)tz);
            int64_t r = read_index_elem(rp + k * rs, rt);
            int64_t c = read_index_elem(cp + k * cs, ct);
            if (r < 0) r += M;
            if (c < 0) c += N;
            if ((uint64_t)r >= (uint64_t)M || (uint64_t)c >= (uint64_t)N) return 0;
            const void *src_p = is_scalar ? scalar_bytes : (const void *)(vp + k * vs);
            memcpy(dp + (npy_intp)r * s0 + (npy_intp)c * s1, src_p, es);
            bits &= bits - 1ULL;
        }
    }
    return 1;
}

void
replay_exec_mgrid_2d(int64_t *dst, npy_intp rows, npy_intp cols, int axis,
                     int64_t start, int64_t step)
{
    if (rows <= 0 || cols <= 0) return;
    if (axis == 0) {
        for (npy_intp r = 0; r < rows; r++) {
            int64_t v = start + (int64_t)r * step;
            int64_t *row = dst + r * cols;
            for (npy_intp c = 0; c < cols; c++) {
                row[c] = v;
            }
        }
    } else {
        for (npy_intp c = 0; c < cols; c++) {
            dst[c] = start + (int64_t)c * step;
        }
        size_t row_bytes = (size_t)cols * sizeof(int64_t);
        for (npy_intp r = 1; r < rows; r++) {
            memcpy(dst + r * cols, dst, row_bytes);
        }
    }
}

int
replay_exec_reduce_dyn_all(const Tape *t, const TapeOp *op, const BufSpec *in0,
                           ScalarVal *out_scalar)
{
    npy_intp L = buf_active_nelems(t, in0);
    if (L < 0) return 0;
    if (L == 0 && (op->subop == RED_MEAN || op->subop == RED_MAX || op->subop == RED_MIN)) {
        return 0;
    }
    if (in0->typenum == NPY_DOUBLE && op->out_typenum == NPY_DOUBLE) {
        if (op->subop == RED_SUM) {
            double s = (L == 0) ? 0.0 : replay_numpy_pairwise_sum((const double *)in0->base_ptr, L);
            scalar_set_double(out_scalar, s);
            return 1;
        }
        if (op->subop == RED_MEAN) {
            double s = replay_numpy_pairwise_sum((const double *)in0->base_ptr, L);
            scalar_set_double(out_scalar, s / (double)L);
            return 1;
        }
        if (L > 0 && (op->subop == RED_MAX || op->subop == RED_MIN)) {
            BufSpec in_view = *in0;
            in_view.dims[0] = L;
            in_view.nelems = L;
            double out_d = 0.0;
            BufSpec out_view;
            memset(&out_view, 0, sizeof(out_view));
            out_view.typenum = NPY_DOUBLE;
            out_view.ndim = 0;
            out_view.nelems = 1;
            out_view.base_ptr = &out_d;
            if (!replay_exec_reduce_last(&in_view, &out_view, op->subop, NPY_DOUBLE, L)) {
                return 0;
            }
            scalar_set_double(out_scalar, out_d);
            return 1;
        }
    }
    if (in0->typenum == NPY_FLOAT && op->out_typenum == NPY_FLOAT && L > 0 &&
        (op->subop == RED_SUM || op->subop == RED_MEAN || op->subop == RED_MAX || op->subop == RED_MIN)) {
        BufSpec in_view = *in0;
        in_view.dims[0] = L;
        in_view.nelems = L;
        float out_f = 0.0f;
        BufSpec out_view;
        memset(&out_view, 0, sizeof(out_view));
        out_view.typenum = NPY_FLOAT;
        out_view.ndim = 0;
        out_view.nelems = 1;
        out_view.base_ptr = &out_f;
        if (!replay_exec_reduce_last(&in_view, &out_view, op->subop, NPY_FLOAT, L)) {
            return 0;
        }
        copy_scalar_bytes(out_scalar, &out_f, NPY_FLOAT);
        return 1;
    }
    if (op->ufunc == NULL) {
        return 0;
    }
    PyUFuncGenericFunction fn = op->ufunc->functions[op->ufunc_type_idx];
    void *data = op->ufunc->data ? op->ufunc->data[op->ufunc_type_idx] : NULL;
    BufSpec in_view = *in0;
    in_view.dims[0] = L;
    in_view.nelems = L;
    unsigned char out_bytes[16];
    memset(out_bytes, 0, sizeof(out_bytes));
    BufSpec out_view;
    memset(&out_view, 0, sizeof(out_view));
    out_view.typenum = op->out_typenum;
    out_view.ndim = 0;
    out_view.nelems = 1;
    out_view.base_ptr = out_bytes;
    if (!replay_exec_reduce_gen(&in_view, NULL, &out_view, op->subop, 0, 1,
                                op->in_typenums[0], op->out_typenum, NULL, fn, data)) {
        return 0;
    }
    copy_scalar_bytes(out_scalar, out_bytes, op->out_typenum);
    return 1;
}
