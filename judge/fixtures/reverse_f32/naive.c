// Reverses x into out, safe both when out != x and when out == x.
// Copies raw 32-bit words via memcpy so every NaN bit pattern is preserved.
#include <string.h>

void reverse_f32(const float *x, float *out, size_t n) {
    if (n == 0) return;
    size_t i = 0;
    size_t j = n - 1;
    while (i <= j) {
        uint32_t a, b;
        memcpy(&a, &x[i], sizeof(a));
        memcpy(&b, &x[j], sizeof(b));
        memcpy(&out[i], &b, sizeof(b));
        memcpy(&out[j], &a, sizeof(a));
        i++;
        if (j == 0) break;
        j--;
    }
}
