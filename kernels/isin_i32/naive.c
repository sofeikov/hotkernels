// x and test may sit at any byte address: NumPy allows an array whose elements
// are not aligned to their size (a view at an odd byte offset), and the
// binding passes one on. C leaves an access through a misaligned `int32_t *`
// undefined, and a compiler may assume the alignment, so they are read through
// a type aligned to one byte. The machine code is the same on ARM64 and
// x86-64.
typedef int32_t any_i32 __attribute__((aligned(1)));

// For each of the n elements of x, writes whether it equals any of the 8 test values.
void isin_i32(const int32_t *x, const int32_t *test, bool *out, size_t n) {
    const any_i32 *xs = (const any_i32 *)x;
    const any_i32 *ts = (const any_i32 *)test;
    for (size_t i = 0; i < n; i++) {
        bool hit = false;
        for (size_t j = 0; j < 8; j++) hit |= (xs[i] == ts[j]);
        out[i] = hit;
    }
}
