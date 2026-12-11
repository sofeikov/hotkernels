// x and out may sit at any byte address: NumPy allows an array whose elements
// are not aligned to their size (a view at an odd byte offset), and the
// binding passes one on. C leaves an access through a misaligned `int16_t *`
// undefined, and a compiler may assume the alignment, so they are read and
// written through a type aligned to one byte. The machine code is the same on
// ARM64 and x86-64.
typedef int16_t any_i16 __attribute__((aligned(1)));

// Copies x[i] to out wherever mask[i] is true. Returns how many were copied.
//
// Branchless: every element is stored at the current output position, and the
// position advances only when the element is selected. An unselected element is
// overwritten by the next store. The last store, if unselected, stays behind
// just past the returned count, which is why `out` is a scratch buffer. The
// store never passes the capacity, because k never runs ahead of i.
size_t compress_i16(const int16_t *x, const bool *mask, int16_t *out, size_t n) {
    const any_i16 *src = (const any_i16 *)x;
    any_i16 *dst = (any_i16 *)out;
    const unsigned char *bytes = (const unsigned char *)mask;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        dst[k] = src[i];
        k += bytes[i] != 0;
    }
    return k;
}
