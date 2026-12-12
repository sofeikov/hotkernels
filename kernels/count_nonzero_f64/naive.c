// x may sit at any byte address: NumPy allows an array whose elements are not
// aligned to their size (a view at an odd byte offset), and the binding passes
// one on. C leaves an access through a misaligned `double *` undefined, and a
// compiler may assume the alignment, so it is written through a type aligned
// to one byte. The machine code is the same on ARM64 and x86-64.
typedef double any_f64 __attribute__((aligned(1)));

// Number of elements that are not zero.
size_t count_nonzero_f64(const double *x, size_t n) {
    const any_f64 *xs = (const any_f64 *)x;
    size_t c = 0;
    for (size_t i = 0; i < n; i++) c += (xs[i] != 0);
    return c;
}
