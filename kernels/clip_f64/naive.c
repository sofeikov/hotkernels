// x and out may sit at any byte address: NumPy allows an array whose elements
// are not aligned to their size (a view at an odd byte offset), and the binding
// passes one on. C leaves an access through a misaligned `double *` undefined,
// and a compiler may assume the alignment, so it is written through a type
// aligned to one byte. The machine code is the same on ARM64 and x86-64.
typedef double any_f64 __attribute__((aligned(1)));

// Clamps every element to [lo, hi]. A NaN element stays NaN, because both
// comparisons are false for it.
//
// Valid for lo <= hi with neither bound NaN. For those bounds the result is
// NumPy's bit for bit, signed zeros included. For lo > hi NumPy returns hi for
// every element that is not NaN, and for a NaN bound it returns NaN; this loop does
// neither, so a caller must not pass such bounds.
void clip_f64(const double *x, double *out, size_t n, double lo, double hi) {
    // Separate the exact in-place case so clang can vectorize `out == x`
    // without tripping its runtime overlap guard (`out - x > 127`).
    if (x == out) {
        any_f64 *ys = (any_f64 *)out;
        for (size_t i = 0; i < n; i++) {
            double v = ys[i];
            ys[i] = v < lo ? lo : (v > hi ? hi : v);
        }
        return;
    }
    const any_f64 *xs = (const any_f64 *)x;
    any_f64 *ys = (any_f64 *)out;
    for (size_t i = 0; i < n; i++) {
        double v = xs[i];
        ys[i] = v < lo ? lo : (v > hi ? hi : v);
    }
}
