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

static int
buf_is_c_contiguous(const BufSpec *b)
{
    npy_intp stride = (npy_intp)dtype_itemsize(b->typenum);
    for (int d = b->ndim - 1; d >= 0; d--) {
        if (b->dims[d] != 1 && b->strides[d] != stride) {
            return 0;
        }
        stride *= b->dims[d];
    }
    return 1;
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

static void
cast_value(const void *src, int st, void *dst, int dt)
{
    if (st == dt) {
        memcpy(dst, src, (size_t)dtype_itemsize(dt));
        return;
    }
    double re = 0.0, im = 0.0;
    int is_complex = 0;
    switch (st) {
    case NPY_BOOL: re = (*(const npy_bool *)src) ? 1.0 : 0.0; break;
    case NPY_FLOAT: re = (double)(*(const float *)src); break;
    case NPY_DOUBLE: re = *(const double *)src; break;
    case NPY_INT64: re = (double)(*(const int64_t *)src); break;
    case NPY_CDOUBLE: {
        const double *p = (const double *)src;
        re = p[0]; im = p[1]; is_complex = 1; break;
    }
    default: break;
    }
    switch (dt) {
    case NPY_BOOL: { npy_bool b = (is_complex ? (re != 0.0 || im != 0.0) : re != 0.0); memcpy(dst, &b, 1); break; }
    case NPY_FLOAT: { float f = (float)re; memcpy(dst, &f, sizeof(f)); break; }
    case NPY_DOUBLE: { double d = re; memcpy(dst, &d, sizeof(d)); break; }
    case NPY_INT64: { int64_t i = (int64_t)re; memcpy(dst, &i, sizeof(i)); break; }
    case NPY_CDOUBLE: {
        double z[2] = {re, is_complex ? im : 0.0};
        memcpy(dst, z, sizeof(z));
        break;
    }
    default: break;
    }
}

void
replay_exec_cast_gen(const BufSpec *src, BufSpec *dst, int src_type, int dst_type)
{
    npy_intp se = (npy_intp)dtype_itemsize(src_type);
    npy_intp de = (npy_intp)dtype_itemsize(dst_type);
    const char *sp = (const char *)src->base_ptr;
    char *dp = (char *)dst->base_ptr;
    npy_intp n = src->nelems;
    if (src->ndim == 0 || n <= 0) {
        if (n > 0) cast_value(sp, src_type, dp, dst_type);
        return;
    }
    if (src->ndim == 1 && src->strides[0] == se) {
        for (npy_intp i = 0; i < n; i++) {
            cast_value(sp + i * se, src_type, dp + i * de, dst_type);
        }
        return;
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
            for (npy_intp j = 0; j < inner; j++) {
                cast_value(sp + off + j * se, src_type, dp + (oi * inner + j) * de, dst_type);
            }
        }
        return;
    }
    for (npy_intp oi = 0; oi < n; oi++) {
        npy_intp rem = oi, off = 0;
        for (int d = (int)src->ndim - 1; d >= 0; d--) {
            npy_intp coord = rem % src->dims[d];
            rem /= src->dims[d];
            off += coord * src->strides[d];
        }
        cast_value(sp + off, src_type, dp + oi * de, dst_type);
    }
}

void
replay_exec_copy_view(const BufSpec *src, BufSpec *dst)
{
    npy_intp es = (npy_intp)dtype_itemsize(dst->typenum);
    int nd = dst->ndim;
    if (nd == 0) {
        memmove(dst->base_ptr, src->base_ptr, (size_t)es);
        return;
    }
    if (src->nelems != dst->nelems || nd > MAX_DIMS) return;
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
            } else if (typenum == NPY_DOUBLE) {
                const double *rd = (const double *)row;
                double *dd = (double *)(dst + r * (npy_intp)sizeof(double));
                double m = rd[0];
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
    for (int i = 0; i < u->ntypes; i++) {
        const char *t = u->types + i * u->nargs;
        int ok = ((int)(unsigned char)t[nin] == out_type);
        for (int j = 0; ok && j < nin; j++) {
            if ((int)(unsigned char)t[j] != in_types[j]) ok = 0;
        }
        if (ok) return i;
    }
    return -1;
}
