// NumPy's ordering for floats: NaN is greater than everything, and equal to itself.
static inline bool less(float a, float b) { return a < b || (b != b && a == a); }

// For each of the `needles` values in v, writes the first index i such that
// a[i] is not less than the needle (side='left'). a holds n values sorted
// ascending, NaN last.
void searchsorted_f32(const float *a, const float *v, int64_t *out, size_t n, size_t needles) {
    for (size_t j = 0; j < needles; j++) {
        float key = v[j];
        size_t lo = 0, hi = n;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (less(a[mid], key)) lo = mid + 1;
            else hi = mid;
        }
        out[j] = (int64_t)lo;
    }
}
