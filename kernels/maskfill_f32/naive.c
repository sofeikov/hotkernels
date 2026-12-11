// x may sit at any byte address: NumPy allows an array whose elements are not
// aligned to their size (a view at an odd byte offset), and the binding passes
// one on. C leaves an access through a misaligned `float *` undefined, and a
// compiler may assume the alignment, so it is written through a type aligned
// to one byte. The machine code is the same on ARM64 and x86-64.
typedef float any_f32 __attribute__((aligned(1)));

// Writes value to x[i] wherever mask[i] is non-zero. Other elements are left as they are.
// Read mask as unsigned bytes: a NumPy boolean array can hold bytes above 1,
// which C leaves undefined to read through `const bool *`.
void maskfill_f32(float *x, const bool *mask, size_t n, float value) {
    any_f32 *xs = (any_f32 *)x;
    const unsigned char *bytes = (const unsigned char *)mask;
    for (size_t i = 0; i < n; i++) {
        if (bytes[i]) xs[i] = value;
    }
}
