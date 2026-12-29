// FFT hooks for `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, `np.fft.irfft`,
// `np.fft.fft2`, `np.fft.ifft2`, `np.fft.rfft2`, and `np.fft.irfft2`,
// active only under `hotkernels.install(inexact=True)`. See docs/fft-design.md.
//
// Dispatch summary:
// - `fft_inexact_c128`: single-transform C-contiguous power-of-two `complex128`
//   and `float64` `fft` / `ifft` (`1 <= n <= HK_FFT_MAX_N`), plus single even
//   power-of-two `float64` `rfft` and `complex128` `irfft` (`HK_FFT_RFFT_MIN_N
//   <= n <= HK_FFT_MAX_N`).
// - `fft_cols_inexact_c128`: zero-transpose cross-column batch `fft` / `ifft`
//   along non-last axes (`(outer, rows, inner)` with `inner >= 2`, power-of-two
//   `1 <= rows <= HK_FFT_COLS_MAX_ROWS`, `complex128` and `float64`), plus
//   non-last-axis `rfft` / `irfft` (`HK_FFT_RFFT_MIN_N <= rows <=
//   HK_FFT_COLS_MAX_ROWS`, using even/odd row packing for all `inner >= 2` so
//   each column transforms independently with no cross-channel rounding leak).
// - `fft_smooth_inexact_c128`: single-transform 2-3-5 smooth composite
//   `complex128` and `float64` `fft` / `ifft` (`1 <= n <= HK_FFT_MAX_N`) and
//   even smooth `rfft` / `irfft` (`HK_FFT_RFFT_MIN_N <= n <= HK_FFT_MAX_N`).
// - `fft_inexact_c64`: single and last-axis batched power-of-two `complex64`
//   and `float32` `fft` / `ifft` / `rfft` / `irfft` (`<= HK_FFT_MAX_N`).
// - Direct 2D `fft2` / `ifft2` / `rfft2` / `irfft2`: chains row 1D FFTs and
//   `fft_cols_inexact_c128` below the transpose threshold, and uses
//   padded-stride cache-blocked transposes + 1D row FFTs above it (and for
//   smooth `s[0]` and `complex64` / `float32`). When `s=` crops rows or
//   columns, the cut region is scanned for non-finite/huge values and declined
//   to NumPy so warnings match. On NumPy versions whose `ifft2`/`irfft2`
//   ignore `out=`, calls passing `out=` decline to NumPy.
// - Supports `n=` / `s=` truncation and zero-padding for positive lengths.
//
// Power-of-two twiddle tables are computed once lazily and published lock-free.
// Smooth 2-3-5 twiddle tables live in a byte-bounded, refcounted LRU cache
// cleared on `uninstall()` / `set_inexact(False)`. Large scratch buffers live
// in a thread-local buffer freed on thread exit via `pthread_key_t`, offset
// away from 4K page boundaries to prevent L1D cache-set aliasing against
// NumPy's mmap-aligned output arrays on x86-64.
#include "binding.h"

#include <pthread.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Maximum transform length served by `fft_inexact_c128`, `fft_smooth_inexact_c128`,
// and `fft_inexact_c64` (2^20 = 1,048,576).
#define HK_FFT_MAX_LOG2 20
#define HK_FFT_MAX_N 1048576
_Static_assert(HK_FFT_MAX_N == ((size_t)1 << HK_FFT_MAX_LOG2),
               "HK_FFT_MAX_N must equal 2^HK_FFT_MAX_LOG2");
// Maximum column length served by `fft_cols_inexact_c128` (2^18 = 262,144).
#define HK_FFT_COLS_MAX_ROWS 262144
// Column width cap in `fft_cols_inexact_c128`: when cols > 16, it tiles in 8-col
// strips and requires `rows * 16` scratch complex128 elements.
#define HK_FFT_COLS_SCRATCH_CAP 16
// Minimum transform length for `rfft` and `irfft` (half-length >= 2).
#define HK_FFT_RFFT_MIN_N 4
// Stack scratch capacity (in 16-byte complex128 slots): 256 * 16 = 4 KB.
#define HK_FFT_STACK_SCRATCH_N 256
// Minimum complex elements for releasing the Python GIL.
#define HK_FFT_GIL_MIN_ELEMENTS 256
// Thresholds for switching direct 2D `c128`/`f64` transforms from the
// zero-transpose `row_fft + fft_cols` path to padded-stride cache-blocked
// transpose + 1D row FFT. On ARM64, keeping pow2 2D transforms on
// `fft_cols_inexact_c128` avoids the extra transpose pass over M1 Pro's SLC.
#if defined(__aarch64__)
#define HK_FFT2_TRANSPOSE_MIN_ROWS (HK_FFT_COLS_MAX_ROWS + 1)
#else
#define HK_FFT2_TRANSPOSE_MIN_ROWS 1024
#endif
#define HK_FFT2_TRANSPOSE_MIN_COLS 512
// Row/column tile width for cache-blocked 2D transposes.
#define HK_FFT2_TILE_B 16
// Byte and entry caps for the refcounted LRU smooth 2-3-5 twiddle cache.
// 16 MiB holds any single smooth length up to HK_FFT_MAX_N (including both
// c2c(half) and rfft(n) at once, <= 12 MiB) while bounding multi-length sweeps.
#define HK_FFT_SMOOTH_CACHE_MAX_BYTES ((size_t)16u * 1024u * 1024u)
#define HK_FFT_SMOOTH_CACHE_MAX_ENTRIES 64u

typedef struct hk_smooth_entry {
    size_t n;
    bool is_rfft;
    size_t bytes;
    void *data;
    _Atomic size_t refs;
    struct hk_smooth_entry *prev;
    struct hk_smooth_entry *next;
} hk_smooth_entry;

// Power-of-two caches indexed by log2(n) (c128 and c64).
static _Atomic(double _Complex *) c128_c2c_twiddles[HK_FFT_MAX_LOG2 + 1];
static _Atomic(double *) c128_rfft_twiddles[HK_FFT_MAX_LOG2 + 1];
static _Atomic(float _Complex *) c64_c2c_twiddles[HK_FFT_MAX_LOG2 + 1];
static _Atomic(float *) c64_rfft_twiddles[HK_FFT_MAX_LOG2 + 1];

// Refcounted byte-bounded LRU cache for smooth 2-3-5 twiddle tables.
static pthread_mutex_t smooth_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t smooth_atfork_once = PTHREAD_ONCE_INIT;
static hk_smooth_entry *smooth_head = NULL;
static hk_smooth_entry *smooth_tail = NULL;
static size_t smooth_total_bytes = 0;
static size_t smooth_count = 0;

// Recorded at hook apply time so NumPy 2.3/2.4 (whose ifft2/irfft2 ignore
// `out=`) stay on NumPy when `out=` is passed.
static bool ifft2_honors_out = false;
static bool irfft2_honors_out = false;

// Thread-local reusable byte scratch (with 64B alignment + 4K offset skew).
// Kept in TLS as well as in the pthread key so the hot path avoids pthread
// overhead and LeakSanitizer sees the main thread's buffer as a live root,
// while the pthread key destructor frees worker threads' buffers on exit.
static pthread_key_t fft_scratch_key;
static pthread_once_t fft_scratch_once = PTHREAD_ONCE_INIT;
static bool fft_scratch_key_ok = false;
static _Thread_local void *tls_scratch_raw = NULL;
static _Thread_local void *tls_scratch_ptr = NULL;
static _Thread_local size_t tls_scratch_bytes = 0;

static void free_fft_scratch(void *raw) {
    free(raw);
    if (tls_scratch_raw == raw) {
        tls_scratch_raw = NULL;
        tls_scratch_ptr = NULL;
        tls_scratch_bytes = 0;
    }
}

static void init_fft_scratch_key(void) {
    fft_scratch_key_ok = (pthread_key_create(&fft_scratch_key, free_fft_scratch) == 0);
}

static void free_current_thread_scratch(void) {
    if (tls_scratch_raw != NULL) {
        void *raw = tls_scratch_raw;
        tls_scratch_raw = NULL;
        tls_scratch_ptr = NULL;
        tls_scratch_bytes = 0;
        if (fft_scratch_key_ok) {
            (void)pthread_setspecific(fft_scratch_key, NULL);
        }
        free(raw);
    }
}

static inline unsigned hk_log2_pow2(size_t n) {
    unsigned p = 0;
    while (n > 1) {
        n >>= 1;
        p++;
    }
    return p;
}

static inline bool hk_is_pow2_in_range(size_t n, size_t min_n, size_t max_n) {
    return n >= min_n && n <= max_n && (n & (n - 1)) == 0;
}

static bool hk_is_smooth_235(size_t n, size_t max_n) {
    if (n < 1 || n > max_n) return false;
    size_t rem = n;
    while ((rem & 1u) == 0) rem >>= 1;
    while (rem % 3 == 0) rem /= 3;
    while (rem % 5 == 0) rem /= 5;
    return rem == 1;
}

static inline bool hk_fft_exp_too_large_f64(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) >= 0x700ULL;
}

// Stricter threshold for pack loops that add/subtract two values before
// passing the result to a leaf kernel whose threshold is 0x700.
static inline bool hk_fft_pack_exp_too_large_f64(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) >= 0x6FEULL;
}

static inline bool hk_fft_exp_too_large_f32(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7FFFFFFFu) >= 0x70000000u;
}

static inline bool hk_fft_mul_ok(size_t a, size_t b, size_t *out) {
    return !__builtin_mul_overflow(a, b, out);
}

static inline bool hk_fft_add_ok(size_t a, size_t b, size_t *out) {
    return !__builtin_add_overflow(a, b, out);
}

// Return a 64-byte-aligned reusable scratch buffer of at least `min_bytes` bytes,
// skewed away from 4K page boundaries [0..511] / [3584..4095] to avoid L1D cache
// set aliasing with page-aligned mmap outputs on x86-64.
static void *get_tls_scratch_bytes(size_t min_bytes) {
    if (min_bytes <= tls_scratch_bytes && tls_scratch_ptr != NULL) return tls_scratch_ptr;
    if (min_bytes > SIZE_MAX - 1088u) return NULL;
    pthread_once(&fft_scratch_once, init_fft_scratch_key);
    if (!fft_scratch_key_ok) return NULL;
    const size_t alloc_bytes = min_bytes + 1088u;
    void *raw = malloc(alloc_bytes);
    if (raw == NULL) return NULL;
    if (pthread_setspecific(fft_scratch_key, raw) != 0) {
        free(raw);
        return NULL;
    }
    free(tls_scratch_raw);
    tls_scratch_raw = raw;
    uintptr_t p = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    const uintptr_t page_off = p & 4095u;
    if (page_off < 512u || page_off > 3584u) {
        p += 512u;
    }
    tls_scratch_ptr = (void *)p;
    tls_scratch_bytes = min_bytes;
    return tls_scratch_ptr;
}

static inline double _Complex *alloc_work_c128(size_t n_c128, double _Complex *stack_buf) {
    if (n_c128 <= HK_FFT_STACK_SCRATCH_N) return stack_buf;
    return (double _Complex *)get_tls_scratch_bytes(n_c128 * sizeof(double _Complex));
}

static inline float _Complex *alloc_work_c64(size_t n_c64, double _Complex *stack_buf) {
    if (n_c64 <= 2u * HK_FFT_STACK_SCRATCH_N) return (float _Complex *)stack_buf;
    return (float _Complex *)get_tls_scratch_bytes(n_c64 * sizeof(float _Complex));
}

// ---- Twiddle builders and caches ------------------------------------------

static void fill_pow2_c128_twiddles(double *raw, size_t n) {
    for (size_t i = 0; i < n; i++) {
        raw[2 * i] = 1.0;
        raw[2 * i + 1] = 0.0;
    }
    if (n >= 8) {
        size_t offset = 0;
        size_t m = 4;
        while (4 * m <= n) {
            const double base = -2.0 * M_PI / (double)(4 * m);
            for (int factor = 1; factor <= 3; factor++) {
                const double step = (double)factor * base;
                for (size_t j = 0; j < m; j++) {
                    const double angle = step * (double)j;
                    raw[2 * (offset + j)] = cos(angle);
                    raw[2 * (offset + j) + 1] = sin(angle);
                }
                offset += m;
            }
            m *= 4;
        }
        if (m == n / 2) {
            const double step = -2.0 * M_PI / (double)n;
            for (size_t j = 0; j < m; j++) {
                const double angle = step * (double)j;
                raw[2 * (offset + j)] = cos(angle);
                raw[2 * (offset + j) + 1] = sin(angle);
            }
        }
    }
}

static const double _Complex *get_c128_pow2_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    double _Complex *cached = atomic_load_explicit(&c128_c2c_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    double *raw = (double *)malloc(2 * n * sizeof(double));
    if (raw == NULL) return NULL;
    fill_pow2_c128_twiddles(raw, n);

    double _Complex *built = (double _Complex *)raw;
    double _Complex *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c128_c2c_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(raw);
        return expected;
    }
    return built;
}

static const float _Complex *get_c64_pow2_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    float _Complex *cached = atomic_load_explicit(&c64_c2c_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    float *raw = (float *)malloc(2 * n * sizeof(float));
    if (raw == NULL) return NULL;
    for (size_t i = 0; i < n; i++) {
        raw[2 * i] = 1.0f;
        raw[2 * i + 1] = 0.0f;
    }
    if (n >= 8) {
        size_t offset = 0;
        size_t m = 4;
        while (4 * m <= n) {
            const double base = -2.0 * M_PI / (double)(4 * m);
            for (int factor = 1; factor <= 3; factor++) {
                const double step = (double)factor * base;
                for (size_t j = 0; j < m; j++) {
                    const double angle = step * (double)j;
                    raw[2 * (offset + j)] = (float)cos(angle);
                    raw[2 * (offset + j) + 1] = (float)sin(angle);
                }
                offset += m;
            }
            m *= 4;
        }
        if (m == n / 2) {
            const double step = -2.0 * M_PI / (double)n;
            for (size_t j = 0; j < m; j++) {
                const double angle = step * (double)j;
                raw[2 * (offset + j)] = (float)cos(angle);
                raw[2 * (offset + j) + 1] = (float)sin(angle);
            }
        }
    }

    float _Complex *built = (float _Complex *)raw;
    float _Complex *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c64_c2c_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(raw);
        return expected;
    }
    return built;
}

static const double *get_c128_pow2_rfft_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    double *cached = atomic_load_explicit(&c128_rfft_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    const size_t q = n >> 2;
    double *built = (double *)malloc(2 * q * sizeof(double));
    if (built == NULL) return NULL;
    const double step = -2.0 * M_PI / (double)n;
    for (size_t k = 0; k < q; k++) {
        const double angle = step * (double)k;
        built[2 * k] = cos(angle);
        built[2 * k + 1] = sin(angle);
    }

    double *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c128_rfft_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(built);
        return expected;
    }
    return built;
}

static const float *get_c64_pow2_rfft_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    float *cached = atomic_load_explicit(&c64_rfft_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    const size_t q = n >> 2;
    float *built = (float *)malloc(2 * q * sizeof(float));
    if (built == NULL) return NULL;
    const double step = -2.0 * M_PI / (double)n;
    for (size_t k = 0; k < q; k++) {
        const double angle = step * (double)k;
        built[2 * k] = (float)cos(angle);
        built[2 * k + 1] = (float)sin(angle);
    }

    float *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c64_rfft_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(built);
        return expected;
    }
    return built;
}

// ---- Smooth 2-3-5 refcounted LRU twiddle cache ---------------------------

static void smooth_atfork_prepare(void) {
    pthread_mutex_lock(&smooth_lock);
}

static void smooth_atfork_parent(void) {
    pthread_mutex_unlock(&smooth_lock);
}

static void smooth_atfork_child(void) {
    pthread_mutex_init(&smooth_lock, NULL);
}

static void smooth_register_atfork(void) {
    pthread_atfork(smooth_atfork_prepare, smooth_atfork_parent, smooth_atfork_child);
}

static void smooth_unlink(hk_smooth_entry *e) {
    if (e->prev != NULL) {
        e->prev->next = e->next;
    } else {
        smooth_head = e->next;
    }
    if (e->next != NULL) {
        e->next->prev = e->prev;
    } else {
        smooth_tail = e->prev;
    }
    e->prev = NULL;
    e->next = NULL;
}

static void smooth_push_front(hk_smooth_entry *e) {
    e->prev = NULL;
    e->next = smooth_head;
    if (smooth_head != NULL) {
        smooth_head->prev = e;
    } else {
        smooth_tail = e;
    }
    smooth_head = e;
}

static void smooth_release(hk_smooth_entry *e) {
    if (e == NULL) return;
    if (atomic_fetch_sub_explicit(&e->refs, 1, memory_order_acq_rel) == 1) {
        free(e->data);
        free(e);
    }
}

// Factorize 2-3-5 smooth `n` in exact `fft_smooth_inexact_c128` order:
// all 4s, optional 2, all 3s, all 5s. Returns number of stages.
static size_t factor_smooth_235(size_t n, int *radices_out) {
    size_t count = 0;
    size_t rem = n;
    while (rem % 4 == 0) {
        radices_out[count++] = 4;
        rem /= 4;
    }
    if (rem % 2 == 0) {
        radices_out[count++] = 2;
        rem /= 2;
    }
    while (rem % 3 == 0) {
        radices_out[count++] = 3;
        rem /= 3;
    }
    while (rem % 5 == 0) {
        radices_out[count++] = 5;
        rem /= 5;
    }
    return count;
}

static double _Complex *build_smooth_c2c_twiddles(size_t n) {
    double *raw = (double *)malloc(2 * n * sizeof(double));
    if (raw == NULL) return NULL;
    for (size_t i = 0; i < n; i++) {
        raw[2 * i] = 1.0;
        raw[2 * i + 1] = 0.0;
    }
    int radices[64];
    const size_t nstages = factor_smooth_235(n, radices);
    if (nstages > 1) {
        size_t offset = 0;
        size_t m = (size_t)radices[0];
        for (size_t s = 1; s < nstages; s++) {
            const size_t r = (size_t)radices[s];
            const double base = -2.0 * M_PI / (double)(r * m);
            for (size_t p = 1; p < r; p++) {
                const double step = (double)p * base;
                for (size_t j = 0; j < m; j++) {
                    const double angle = step * (double)j;
                    raw[2 * (offset + j)] = cos(angle);
                    raw[2 * (offset + j) + 1] = sin(angle);
                }
                offset += m;
            }
            m *= r;
        }
    }
    return (double _Complex *)raw;
}

static double *build_smooth_rfft_twiddles(size_t n) {
    const size_t pair_end = ((n >> 1) + 1u) >> 1;
    double *built = (double *)malloc(2 * pair_end * sizeof(double));
    if (built == NULL) return NULL;
    const double step = -2.0 * M_PI / (double)n;
    for (size_t k = 0; k < pair_end; k++) {
        const double angle = step * (double)k;
        built[2 * k] = cos(angle);
        built[2 * k + 1] = sin(angle);
    }
    return built;
}

static hk_smooth_entry *acquire_smooth_entry(size_t n, bool is_rfft) {
    pthread_once(&smooth_atfork_once, smooth_register_atfork);

    pthread_mutex_lock(&smooth_lock);
    for (hk_smooth_entry *cur = smooth_head; cur != NULL; cur = cur->next) {
        if (cur->n == n && cur->is_rfft == is_rfft) {
            if (cur != smooth_head) {
                smooth_unlink(cur);
                smooth_push_front(cur);
            }
            atomic_fetch_add_explicit(&cur->refs, 1, memory_order_relaxed);
            pthread_mutex_unlock(&smooth_lock);
            return cur;
        }
    }
    pthread_mutex_unlock(&smooth_lock);

    const size_t pair_end = ((n >> 1) + 1u) >> 1;
    const size_t bytes = is_rfft ? (2 * pair_end * sizeof(double)) : (2 * n * sizeof(double));
    void *data = is_rfft ? (void *)build_smooth_rfft_twiddles(n) : (void *)build_smooth_c2c_twiddles(n);
    if (data == NULL) return NULL;
    hk_smooth_entry *entry = (hk_smooth_entry *)malloc(sizeof(hk_smooth_entry));
    if (entry == NULL) {
        free(data);
        return NULL;
    }
    entry->n = n;
    entry->is_rfft = is_rfft;
    entry->bytes = bytes;
    entry->data = data;
    atomic_init(&entry->refs, 1);
    entry->prev = NULL;
    entry->next = NULL;

    if (bytes > HK_FFT_SMOOTH_CACHE_MAX_BYTES) {
        return entry;
    }

    hk_smooth_entry *evicted = NULL;
    pthread_mutex_lock(&smooth_lock);
    for (hk_smooth_entry *cur = smooth_head; cur != NULL; cur = cur->next) {
        if (cur->n == n && cur->is_rfft == is_rfft) {
            if (cur != smooth_head) {
                smooth_unlink(cur);
                smooth_push_front(cur);
            }
            atomic_fetch_add_explicit(&cur->refs, 1, memory_order_relaxed);
            pthread_mutex_unlock(&smooth_lock);
            free(entry->data);
            free(entry);
            return cur;
        }
    }
    while (smooth_tail != NULL &&
           (smooth_total_bytes + bytes > HK_FFT_SMOOTH_CACHE_MAX_BYTES ||
            smooth_count >= HK_FFT_SMOOTH_CACHE_MAX_ENTRIES)) {
        hk_smooth_entry *victim = smooth_tail;
        smooth_unlink(victim);
        smooth_total_bytes -= victim->bytes;
        smooth_count--;
        victim->next = evicted;
        evicted = victim;
    }
    atomic_init(&entry->refs, 2);
    smooth_push_front(entry);
    smooth_total_bytes += bytes;
    smooth_count++;
    pthread_mutex_unlock(&smooth_lock);

    while (evicted != NULL) {
        hk_smooth_entry *next = evicted->next;
        smooth_release(evicted);
        evicted = next;
    }
    return entry;
}

static const double _Complex *get_smooth_c2c_twiddles(size_t n, hk_smooth_entry **handle_out) {
    hk_smooth_entry *entry = acquire_smooth_entry(n, false);
    *handle_out = entry;
    return entry != NULL ? (const double _Complex *)entry->data : NULL;
}

// Return W_N^k = (cos(2*pi*k/N), -sin(2*pi*k/N)) for k = 0 .. ((N/2 + 1) >> 1) - 1.
static const double *get_smooth_rfft_twiddles(size_t n, hk_smooth_entry **handle_out) {
    hk_smooth_entry *entry = acquire_smooth_entry(n, true);
    *handle_out = entry;
    return entry != NULL ? (const double *)entry->data : NULL;
}

void hk_fft_clear_caches(void) {
    pthread_once(&smooth_atfork_once, smooth_register_atfork);
    pthread_mutex_lock(&smooth_lock);
    hk_smooth_entry *evicted = smooth_head;
    smooth_head = NULL;
    smooth_tail = NULL;
    smooth_total_bytes = 0;
    smooth_count = 0;
    pthread_mutex_unlock(&smooth_lock);

    while (evicted != NULL) {
        hk_smooth_entry *next = evicted->next;
        evicted->prev = NULL;
        evicted->next = NULL;
        smooth_release(evicted);
        evicted = next;
    }
    free_current_thread_scratch();
}

// ---- Argument and buffer helpers ------------------------------------------

static bool parse_norm_scale(PyObject *norm_obj, bool is_inverse, size_t n, double *scale_out) {
    if (norm_obj == NULL || norm_obj == Py_None) {
        *scale_out = is_inverse ? (1.0 / (double)n) : 1.0;
        return true;
    }
    if (!PyUnicode_CheckExact(norm_obj)) HK_DECLINE(false);
    if (hk_text_is(norm_obj, "backward")) {
        *scale_out = is_inverse ? (1.0 / (double)n) : 1.0;
        return true;
    }
    if (hk_text_is(norm_obj, "ortho")) {
        *scale_out = 1.0 / sqrt((double)n);
        return true;
    }
    if (hk_text_is(norm_obj, "forward")) {
        *scale_out = is_inverse ? 1.0 : (1.0 / (double)n);
        return true;
    }
    HK_DECLINE(false);
}

// Accept Python exact int or NumPy int64/int32 scalars (rejecting bool and
// overflow). NumPy's `_cook_nd_args` passes `np.int64` to 1D FFT hooks when
// called from `fftn`/`rfftn`.
static bool parse_int_arg(PyObject *obj, long long *out) {
    if (PyLong_CheckExact(obj)) {
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (overflow != 0) return false;
        *out = v;
        return true;
    }
    if (Py_IS_TYPE(obj, &PyInt64ArrType_Type)) {
        *out = (long long)PyArrayScalar_VAL(obj, Int64);
        return true;
    }
    if (Py_IS_TYPE(obj, &PyInt32ArrType_Type)) {
        *out = (long long)PyArrayScalar_VAL(obj, Int32);
        return true;
    }
    return false;
}

static bool parse_axis(PyObject *axis_obj, int ndim, int *axis_out) {
    if (axis_obj == NULL) {
        *axis_out = ndim - 1;
        return true;
    }
    long long ax = 0;
    if (!parse_int_arg(axis_obj, &ax)) HK_DECLINE(false);
    if (ax < -(long long)ndim || ax >= (long long)ndim) HK_DECLINE(false);
    *axis_out = (int)(ax < 0 ? ax + ndim : ax);
    return true;
}

static bool parse_n_target(PyObject *n_obj, npy_intp default_n, size_t *n_out) {
    if (n_obj == NULL || n_obj == Py_None) {
        if (default_n <= 0) HK_DECLINE(false);
        *n_out = (size_t)default_n;
        return true;
    }
    long long val = 0;
    if (!parse_int_arg(n_obj, &val) || val <= 0) HK_DECLINE(false);
    *n_out = (size_t)val;
    return true;
}

static PyArrayObject *prepare_output(PyObject *out_obj, PyArrayObject *in_arr,
                                     int ndim, const npy_intp *shape, int out_type,
                                     bool *allocated) {
    if (out_obj == NULL || out_obj == Py_None) {
        PyObject *created = PyArray_EMPTY(ndim, shape, out_type, 0);
        if (created == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        *allocated = true;
        return (PyArrayObject *)created;
    }
    if (!PyArray_CheckExact(out_obj)) HK_DECLINE(NULL);
    PyArrayObject *out = (PyArrayObject *)out_obj;
    if (!PyArray_ISCARRAY(out) || PyArray_TYPE(out) != out_type) HK_DECLINE(NULL);
    if (PyArray_NDIM(out) != ndim) HK_DECLINE(NULL);
    for (int d = 0; d < ndim; d++) {
        if (PyArray_DIM(out, d) != shape[d]) HK_DECLINE(NULL);
    }
    if (!hk_disjoint((const char *)PyArray_DATA(in_arr), (size_t)PyArray_NBYTES(in_arr),
                     (const char *)PyArray_DATA(out), (size_t)PyArray_NBYTES(out))) {
        HK_DECLINE(NULL);
    }
    Py_INCREF(out);
    *allocated = false;
    return out;
}

static void shape_products(const PyArrayObject *a, int axis, size_t *outer_out, size_t *inner_out) {
    const int ndim = PyArray_NDIM(a);
    size_t outer = 1;
    for (int d = 0; d < axis; d++) outer *= (size_t)PyArray_DIM(a, d);
    size_t inner = 1;
    for (int d = axis + 1; d < ndim; d++) inner *= (size_t)PyArray_DIM(a, d);
    *outer_out = outer;
    *inner_out = inner;
}

// Copy `copy_n` complex128 elements (or widen `copy_n` float64 elements) and
// zero-pad up to `target_n` complex128 elements.
static void prepare_c128_input(const void *in_ptr, bool is_real_in,
                               size_t in_rows, size_t cols, size_t target_rows,
                               double _Complex *dst) {
    const size_t copy_rows = in_rows < target_rows ? in_rows : target_rows;
    const size_t copy_elems = copy_rows * cols;
    const size_t total_elems = target_rows * cols;
    if (is_real_in) {
        const double *src = (const double *)in_ptr;
        double *out = (double *)dst;
        for (size_t i = 0; i < copy_elems; i++) {
            out[2 * i] = src[i];
            out[2 * i + 1] = 0.0;
        }
    } else {
        memcpy(dst, in_ptr, copy_elems * sizeof(double _Complex));
    }
    if (total_elems > copy_elems) {
        memset(dst + copy_elems, 0, (total_elems - copy_elems) * sizeof(double _Complex));
    }
}

static void prepare_c64_input(const void *in_ptr, bool is_real_in,
                              size_t in_n, size_t target_n, float _Complex *dst) {
    const size_t copy_n = in_n < target_n ? in_n : target_n;
    if (is_real_in) {
        const float *src = (const float *)in_ptr;
        float *out = (float *)dst;
        for (size_t i = 0; i < copy_n; i++) {
            out[2 * i] = src[i];
            out[2 * i + 1] = 0.0f;
        }
    } else {
        memcpy(dst, in_ptr, copy_n * sizeof(float _Complex));
    }
    if (target_n > copy_n) {
        memset(dst + copy_n, 0, (target_n - copy_n) * sizeof(float _Complex));
    }
}

// ---- Real/complex half-spectrum helpers (supports both even and odd half) ---

HK_TARGET_KERNEL_LEVEL
static void rfft_unpack_f64(double *outd, const double *rtw, size_t half, double scale) {
    const double z0_r = outd[0];
    const double z0_i = outd[1];
    outd[0] = (z0_r + z0_i) * scale;
    outd[1] = 0.0;
    outd[2 * half] = (z0_r - z0_i) * scale;
    outd[2 * half + 1] = 0.0;

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        outd[2 * q] = outd[2 * q] * scale;
        outd[2 * q + 1] = -outd[2 * q + 1] * scale;
    }

    const size_t pair_end = (half + 1u) >> 1;
    const double hscale = 0.5 * scale;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const double ar = outd[2 * k];
        const double ai = outd[2 * k + 1];
        const double br = outd[2 * mk];
        const double bi = outd[2 * mk + 1];

        const double er = (ar + br) * hscale;
        const double ei = (ai - bi) * hscale;
        const double or_ = (ai + bi) * hscale;
        const double oi = (br - ar) * hscale;

        const double wr = rtw[2 * k];
        const double wi = rtw[2 * k + 1];
        const double tr = or_ * wr - oi * wi;
        const double ti = or_ * wi + oi * wr;

        outd[2 * k] = er + tr;
        outd[2 * k + 1] = ei + ti;
        outd[2 * mk] = er - tr;
        outd[2 * mk + 1] = -(ei - ti);
    }
}

HK_TARGET_KERNEL_LEVEL
static void rfft_unpack_f32(float *outf, const float *rtw, size_t half, float scale) {
    const float z0_r = outf[0];
    const float z0_i = outf[1];
    outf[0] = (z0_r + z0_i) * scale;
    outf[1] = 0.0f;
    outf[2 * half] = (z0_r - z0_i) * scale;
    outf[2 * half + 1] = 0.0f;

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        outf[2 * q] = outf[2 * q] * scale;
        outf[2 * q + 1] = -outf[2 * q + 1] * scale;
    }

    const size_t pair_end = (half + 1u) >> 1;
    const float hscale = 0.5f * scale;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const float ar = outf[2 * k];
        const float ai = outf[2 * k + 1];
        const float br = outf[2 * mk];
        const float bi = outf[2 * mk + 1];

        const float er = (ar + br) * hscale;
        const float ei = (ai - bi) * hscale;
        const float or_ = (ai + bi) * hscale;
        const float oi = (br - ar) * hscale;

        const float wr = rtw[2 * k];
        const float wi = rtw[2 * k + 1];
        const float tr = or_ * wr - oi * wi;
        const float ti = or_ * wi + oi * wr;

        outf[2 * k] = er + tr;
        outf[2 * k + 1] = ei + ti;
        outf[2 * mk] = er - tr;
        outf[2 * mk + 1] = -(ei - ti);
    }
}

// Populate the upper conjugate half `out[n - k] = conj(out[k])` after an rfft
// unpack, or apply inverse conjugation for `ifft(real)`.
static void mirror_real_c2c_f64(double *outd, size_t n, size_t half, bool is_inverse) {
    if (is_inverse) {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            const double r = outd[2 * k];
            const double i = outd[2 * k + 1];
            outd[2 * k + 1] = -i;
            outd[2 * rk] = r;
            outd[2 * rk + 1] = i;
        }
    } else {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            outd[2 * rk] = outd[2 * k];
            outd[2 * rk + 1] = -outd[2 * k + 1];
        }
    }
}

static void mirror_real_c2c_f32(float *outf, size_t n, size_t half, bool is_inverse) {
    if (is_inverse) {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            const float r = outf[2 * k];
            const float i = outf[2 * k + 1];
            outf[2 * k + 1] = -i;
            outf[2 * rk] = r;
            outf[2 * rk + 1] = i;
        }
    } else {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            outf[2 * rk] = outf[2 * k];
            outf[2 * rk + 1] = -outf[2 * k + 1];
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static bool irfft_pack_f64(const double *ind, double *packd, const double *rtw, size_t half) {
    const double y0_r = ind[0];
    const double y0_i = ind[1];
    const double ym_r = ind[2 * half];
    const double ym_i = ind[2 * half + 1];
    if (hk_fft_exp_too_large_f64(y0_r) || hk_fft_exp_too_large_f64(y0_i) ||
        hk_fft_exp_too_large_f64(ym_r) || hk_fft_exp_too_large_f64(ym_i)) {
        return false;
    }
    packd[0] = 0.5 * (y0_r + ym_r);
    packd[1] = 0.5 * (y0_r - ym_r);

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        const double yq_r = ind[2 * q];
        const double yq_i = ind[2 * q + 1];
        if (hk_fft_exp_too_large_f64(yq_r) || hk_fft_exp_too_large_f64(yq_i)) return false;
        packd[2 * q] = yq_r;
        packd[2 * q + 1] = -yq_i;
    }

    const size_t pair_end = (half + 1u) >> 1;
    uint64_t max_exp = 0;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const double ar = ind[2 * k];
        const double ai = ind[2 * k + 1];
        const double br = ind[2 * mk];
        const double bi = ind[2 * mk + 1];
        uint64_t b0, b1, b2, b3;
        memcpy(&b0, &ar, sizeof(b0));
        memcpy(&b1, &ai, sizeof(b1));
        memcpy(&b2, &br, sizeof(b2));
        memcpy(&b3, &bi, sizeof(b3));
        const uint64_t e0 = b0 & 0x7FF0000000000000ULL;
        const uint64_t e1 = b1 & 0x7FF0000000000000ULL;
        const uint64_t e2 = b2 & 0x7FF0000000000000ULL;
        const uint64_t e3 = b3 & 0x7FF0000000000000ULL;
        const uint64_t m01 = e0 > e1 ? e0 : e1;
        const uint64_t m23 = e2 > e3 ? e2 : e3;
        const uint64_t m03 = m01 > m23 ? m01 : m23;
        if (m03 > max_exp) max_exp = m03;

        const double er = 0.5 * (ar + br);
        const double ei = 0.5 * (ai - bi);
        const double dr = 0.5 * (ar - br);
        const double di = 0.5 * (ai + bi);

        const double wr = rtw[2 * k];
        const double wi = rtw[2 * k + 1];
        const double or_ = dr * wi - di * wr;
        const double oi = dr * wr + di * wi;

        packd[2 * k] = er + or_;
        packd[2 * k + 1] = ei + oi;
        packd[2 * mk] = er - or_;
        packd[2 * mk + 1] = -(ei - oi);
    }
    return max_exp < 0x7000000000000000ULL;
}

HK_TARGET_KERNEL_LEVEL
static bool irfft_pack_f32(const float *inf, float *packf, const float *rtw, size_t half) {
    const float y0_r = inf[0];
    const float y0_i = inf[1];
    const float ym_r = inf[2 * half];
    const float ym_i = inf[2 * half + 1];
    if (hk_fft_exp_too_large_f32(y0_r) || hk_fft_exp_too_large_f32(y0_i) ||
        hk_fft_exp_too_large_f32(ym_r) || hk_fft_exp_too_large_f32(ym_i)) {
        return false;
    }
    packf[0] = 0.5f * (y0_r + ym_r);
    packf[1] = 0.5f * (y0_r - ym_r);

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        const float yq_r = inf[2 * q];
        const float yq_i = inf[2 * q + 1];
        if (hk_fft_exp_too_large_f32(yq_r) || hk_fft_exp_too_large_f32(yq_i)) return false;
        packf[2 * q] = yq_r;
        packf[2 * q + 1] = -yq_i;
    }

    const size_t pair_end = (half + 1u) >> 1;
    uint32_t max_exp = 0;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const float ar = inf[2 * k];
        const float ai = inf[2 * k + 1];
        const float br = inf[2 * mk];
        const float bi = inf[2 * mk + 1];
        uint32_t b0, b1, b2, b3;
        memcpy(&b0, &ar, sizeof(b0));
        memcpy(&b1, &ai, sizeof(b1));
        memcpy(&b2, &br, sizeof(b2));
        memcpy(&b3, &bi, sizeof(b3));
        const uint32_t e0 = b0 & 0x7FFFFFFFu;
        const uint32_t e1 = b1 & 0x7FFFFFFFu;
        const uint32_t e2 = b2 & 0x7FFFFFFFu;
        const uint32_t e3 = b3 & 0x7FFFFFFFu;
        const uint32_t m01 = e0 > e1 ? e0 : e1;
        const uint32_t m23 = e2 > e3 ? e2 : e3;
        const uint32_t m03 = m01 > m23 ? m01 : m23;
        if (m03 > max_exp) max_exp = m03;

        const float er = 0.5f * (ar + br);
        const float ei = 0.5f * (ai - bi);
        const float dr = 0.5f * (ar - br);
        const float di = 0.5f * (ai + bi);

        const float wr = rtw[2 * k];
        const float wi = rtw[2 * k + 1];
        const float or_ = dr * wi - di * wr;
        const float oi = dr * wr + di * wi;

        packf[2 * k] = er + or_;
        packf[2 * k + 1] = ei + oi;
        packf[2 * mk] = er - or_;
        packf[2 * mk + 1] = -(ei - oi);
    }
    return max_exp < 0x70000000u;
}

// ---- Non-last-axis rfft / irfft pack and unpack helpers -------------------

// Even/odd row pack for non-last-axis `rfft(..., axis!=last)` (all inner >= 2,
// keeping each column independent so rounding errors cannot leak across channels):
// z[r, c] = (a[2*r, c], a[2*r+1, c]) with zero padding when 2*r+i >= in_rows.
HK_TARGET_KERNEL_LEVEL
static void rfft_cols_pack_f64(const hk_any_f64 *ind, double *zd,
                               size_t in_rows, size_t n, size_t cols) {
    const size_t half = n >> 1;
    const size_t full_pairs = (in_rows < n ? in_rows : n) >> 1;
    for (size_t r = 0; r < full_pairs; r++) {
        const hk_any_f64 *r0 = ind + (2 * r) * cols;
        const hk_any_f64 *r1 = r0 + cols;
        double *dst = zd + r * (2 * cols);
        for (size_t c = 0; c < cols; c++) {
            dst[2 * c]     = r0[c];
            dst[2 * c + 1] = r1[c];
        }
    }
    size_t r = full_pairs;
    if (r < half && (2 * r) < in_rows) {
        const hk_any_f64 *r0 = ind + (2 * r) * cols;
        double *dst = zd + r * (2 * cols);
        for (size_t c = 0; c < cols; c++) {
            dst[2 * c]     = r0[c];
            dst[2 * c + 1] = 0.0;
        }
        r++;
    }
    if (r < half) {
        memset(zd + r * (2 * cols), 0, (half - r) * 2 * cols * sizeof(double));
    }
}

// In-place cross-column Sorensen unpack on out[half + 1, cols] for even `half`.
HK_TARGET_KERNEL_LEVEL
static void rfft_cols_unpack_f64(hk_any_f64 *outd, const double *rtw,
                                 size_t half, size_t cols, double scale) {
    const size_t row_d = 2 * cols;
    const double hscale = 0.5 * scale;

    hk_any_f64 *o0 = outd;
    hk_any_f64 *oh = outd + half * row_d;
    for (size_t c = 0; c < cols; c++) {
        const double z0_r = o0[2 * c];
        const double z0_i = o0[2 * c + 1];
        o0[2 * c]     = (z0_r + z0_i) * scale;
        o0[2 * c + 1] = 0.0;
        oh[2 * c]     = (z0_r - z0_i) * scale;
        oh[2 * c + 1] = 0.0;
    }

    const size_t q = half >> 1;
    hk_any_f64 *oq = outd + q * row_d;
    for (size_t c = 0; c < cols; c++) {
        oq[2 * c]     = oq[2 * c] * scale;
        oq[2 * c + 1] = -oq[2 * c + 1] * scale;
    }

    for (size_t k = 1; k < q; k++) {
        const size_t mk = half - k;
        const double wr = rtw[2 * k];
        const double wi = rtw[2 * k + 1];
        hk_any_f64 *ok = outd + k * row_d;
        hk_any_f64 *omk = outd + mk * row_d;
        for (size_t c = 0; c < cols; c++) {
            const double ar = ok[2 * c];
            const double ai = ok[2 * c + 1];
            const double br = omk[2 * c];
            const double bi = omk[2 * c + 1];

            const double er = (ar + br) * hscale;
            const double ei = (ai - bi) * hscale;
            const double or_ = (ai + bi) * hscale;
            const double oi = (br - ar) * hscale;

            const double tr = or_ * wr - oi * wi;
            const double ti = or_ * wi + oi * wr;

            ok[2 * c]      = er + tr;
            ok[2 * c + 1]  = ei + ti;
            omk[2 * c]     = er - tr;
            omk[2 * c + 1] = -(ei - ti);
        }
    }
}

// Cross-column Hermitian pack for non-last-axis `irfft(..., axis!=last)` (all
// inner >= 2, keeping each column independent). Checks all input components
// (including ignored DC/Nyquist imaginary parts) against the stricter 0x6FE
// exponent threshold before combining them.
HK_TARGET_KERNEL_LEVEL
static bool irfft_cols_pack_f64(const hk_any_f64 *ind, double *zd, const double *rtw,
                                size_t in_bins, size_t half, size_t cols) {
    const size_t row_d = 2 * cols;

    // k = 0 and k = half
    double *z0 = zd;
    const hk_any_f64 *ih = (half < in_bins) ? (ind + half * row_d) : NULL;
    for (size_t c = 0; c < cols; c++) {
        const double y0_r = ind[2 * c];
        const double y0_i = ind[2 * c + 1];
        if (hk_fft_pack_exp_too_large_f64(y0_r) || hk_fft_pack_exp_too_large_f64(y0_i)) {
            return false;
        }
        double ym_r = 0.0;
        if (ih != NULL) {
            ym_r = ih[2 * c];
            const double ym_i = ih[2 * c + 1];
            if (hk_fft_pack_exp_too_large_f64(ym_r) || hk_fft_pack_exp_too_large_f64(ym_i)) {
                return false;
            }
        }
        z0[2 * c]     = 0.5 * (y0_r + ym_r);
        z0[2 * c + 1] = 0.5 * (y0_r - ym_r);
    }

    // k = q = half / 2 (even half for pow2 n >= 4)
    const size_t q = half >> 1;
    double *zq = zd + q * row_d;
    if (q < in_bins) {
        const hk_any_f64 *iq = ind + q * row_d;
        for (size_t c = 0; c < cols; c++) {
            const double yq_r = iq[2 * c];
            const double yq_i = iq[2 * c + 1];
            if (hk_fft_pack_exp_too_large_f64(yq_r) || hk_fft_pack_exp_too_large_f64(yq_i)) {
                return false;
            }
            zq[2 * c]     = yq_r;
            zq[2 * c + 1] = -yq_i;
        }
    } else {
        memset(zq, 0, row_d * sizeof(double));
    }

    // 1 <= k < q
    for (size_t k = 1; k < q; k++) {
        const size_t mk = half - k;
        const double wr = rtw[2 * k];
        const double wi = rtw[2 * k + 1];
        const hk_any_f64 *ik = (k < in_bins) ? (ind + k * row_d) : NULL;
        const hk_any_f64 *imk = (mk < in_bins) ? (ind + mk * row_d) : NULL;
        double *zk = zd + k * row_d;
        double *zmk = zd + mk * row_d;
        for (size_t c = 0; c < cols; c++) {
            double ar = 0.0, ai = 0.0, br = 0.0, bi = 0.0;
            if (ik != NULL) {
                ar = ik[2 * c];
                ai = ik[2 * c + 1];
                if (hk_fft_pack_exp_too_large_f64(ar) || hk_fft_pack_exp_too_large_f64(ai)) {
                    return false;
                }
            }
            if (imk != NULL) {
                br = imk[2 * c];
                bi = imk[2 * c + 1];
                if (hk_fft_pack_exp_too_large_f64(br) || hk_fft_pack_exp_too_large_f64(bi)) {
                    return false;
                }
            }
            const double er = 0.5 * (ar + br);
            const double ei = 0.5 * (ai - bi);
            const double dr = 0.5 * (ar - br);
            const double di = 0.5 * (ai + bi);

            const double or_ = dr * wi - di * wr;
            const double oi = dr * wr + di * wi;

            zk[2 * c]      = er + or_;
            zk[2 * c + 1]  = ei + oi;
            zmk[2 * c]     = er - or_;
            zmk[2 * c + 1] = -(ei - oi);
        }
    }
    return true;
}

HK_TARGET_KERNEL_LEVEL
static void irfft_cols_unpack_f64(const double *tmpd, hk_any_f64 *outd,
                                  size_t half, size_t cols) {
    for (size_t r = 0; r < half; r++) {
        const double *src = tmpd + r * (2 * cols);
        hk_any_f64 *d0 = outd + (2 * r) * cols;
        hk_any_f64 *d1 = d0 + cols;
        for (size_t c = 0; c < cols; c++) {
            d0[c] = src[2 * c];
            d1[c] = src[2 * c + 1];
        }
    }
}

// ---- Direct 2D transpose helpers ------------------------------------------

// L1-resident staging block sizes: 8x8 complex128 (1 KB) and 16x16 complex64
// (2 KB) give unit-stride reads from `src` and unit-stride writes to `dst`.
HK_TARGET_KERNEL_LEVEL
static void transpose_rows_to_ld_c128(const double _Complex *src, size_t src_rows, size_t src_cols,
                                      size_t src_ld, double _Complex *dst, size_t dst_col_off,
                                      size_t dst_ld) {
    const size_t B = 8;
    double _Complex blk[8][8];
    for (size_t r0 = 0; r0 < src_rows; r0 += B) {
        const size_t nr = (r0 + B < src_rows) ? B : (src_rows - r0);
        for (size_t c0 = 0; c0 < src_cols; c0 += B) {
            const size_t nc = (c0 + B < src_cols) ? B : (src_cols - c0);
            for (size_t r = 0; r < nr; r++) {
                const double _Complex *sr = src + (r0 + r) * src_ld + c0;
                for (size_t c = 0; c < nc; c++) {
                    blk[r][c] = sr[c];
                }
            }
            for (size_t c = 0; c < nc; c++) {
                double _Complex *dr = dst + (c0 + c) * dst_ld + dst_col_off + r0;
                for (size_t r = 0; r < nr; r++) {
                    dr[r] = blk[r][c];
                }
            }
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static void transpose_tile_to_out_c128(const double _Complex *src, size_t src_cols_tile,
                                       size_t src_ld, size_t rows, hk_any_f64 *outd,
                                       size_t out_cols, size_t c_base) {
    const size_t B = 8;
    double _Complex blk[8][8];
    const size_t out_row_d = 2 * out_cols;
    for (size_t dc0 = 0; dc0 < src_cols_tile; dc0 += B) {
        const size_t nc = (dc0 + B < src_cols_tile) ? B : (src_cols_tile - dc0);
        for (size_t r0 = 0; r0 < rows; r0 += B) {
            const size_t nr = (r0 + B < rows) ? B : (rows - r0);
            for (size_t dc = 0; dc < nc; dc++) {
                const double _Complex *sr = src + (dc0 + dc) * src_ld + r0;
                for (size_t r = 0; r < nr; r++) {
                    blk[dc][r] = sr[r];
                }
            }
            for (size_t r = 0; r < nr; r++) {
                hk_any_f64 *od = outd + (r0 + r) * out_row_d + 2 * (c_base + dc0);
                for (size_t dc = 0; dc < nc; dc++) {
                    const double *sv = (const double *)&blk[dc][r];
                    od[2 * dc]     = sv[0];
                    od[2 * dc + 1] = sv[1];
                }
            }
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static void transpose_rows_to_ld_c64(const float _Complex *src, size_t src_rows, size_t src_cols,
                                     size_t src_ld, float _Complex *dst, size_t dst_col_off,
                                     size_t dst_ld) {
    const size_t B = 16;
    float _Complex blk[16][16];
    for (size_t r0 = 0; r0 < src_rows; r0 += B) {
        const size_t nr = (r0 + B < src_rows) ? B : (src_rows - r0);
        for (size_t c0 = 0; c0 < src_cols; c0 += B) {
            const size_t nc = (c0 + B < src_cols) ? B : (src_cols - c0);
            for (size_t r = 0; r < nr; r++) {
                const float _Complex *sr = src + (r0 + r) * src_ld + c0;
                for (size_t c = 0; c < nc; c++) {
                    blk[r][c] = sr[c];
                }
            }
            for (size_t c = 0; c < nc; c++) {
                float _Complex *dr = dst + (c0 + c) * dst_ld + dst_col_off + r0;
                for (size_t r = 0; r < nr; r++) {
                    dr[r] = blk[r][c];
                }
            }
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static void transpose_tile_to_out_c64(const float _Complex *src, size_t src_cols_tile,
                                      size_t src_ld, size_t rows, hk_any_f32 *outf,
                                      size_t out_cols, size_t c_base) {
    const size_t B = 16;
    float _Complex blk[16][16];
    const size_t out_row_f = 2 * out_cols;
    for (size_t dc0 = 0; dc0 < src_cols_tile; dc0 += B) {
        const size_t nc = (dc0 + B < src_cols_tile) ? B : (src_cols_tile - dc0);
        for (size_t r0 = 0; r0 < rows; r0 += B) {
            const size_t nr = (r0 + B < rows) ? B : (rows - r0);
            for (size_t dc = 0; dc < nc; dc++) {
                const float _Complex *sr = src + (dc0 + dc) * src_ld + r0;
                for (size_t r = 0; r < nr; r++) {
                    blk[dc][r] = sr[r];
                }
            }
            for (size_t r = 0; r < nr; r++) {
                hk_any_f32 *of = outf + (r0 + r) * out_row_f + 2 * (c_base + dc0);
                for (size_t dc = 0; dc < nc; dc++) {
                    const float *sv = (const float *)&blk[dc][r];
                    of[2 * dc]     = sv[0];
                    of[2 * dc + 1] = sv[1];
                }
            }
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static void gather_cols_c128(const hk_any_f64 *ind, size_t in_rows, size_t in_cols,
                             size_t c_base, size_t bc, size_t s0,
                             double _Complex *dst, size_t dst_ld) {
    const size_t copy_rows = in_rows < s0 ? in_rows : s0;
    const size_t in_row_d = 2 * in_cols;
    const size_t B = 8;
    double _Complex blk[8][8];
    for (size_t r0 = 0; r0 < copy_rows; r0 += B) {
        const size_t nr = (r0 + B < copy_rows) ? B : (copy_rows - r0);
        for (size_t dc0 = 0; dc0 < bc; dc0 += B) {
            const size_t nc = (dc0 + B < bc) ? B : (bc - dc0);
            for (size_t r = 0; r < nr; r++) {
                const hk_any_f64 *sr = ind + (r0 + r) * in_row_d + 2 * (c_base + dc0);
                for (size_t dc = 0; dc < nc; dc++) {
                    double *bv = (double *)&blk[r][dc];
                    bv[0] = sr[2 * dc];
                    bv[1] = sr[2 * dc + 1];
                }
            }
            for (size_t dc = 0; dc < nc; dc++) {
                double _Complex *dr = dst + (dc0 + dc) * dst_ld + r0;
                for (size_t r = 0; r < nr; r++) {
                    dr[r] = blk[r][dc];
                }
            }
        }
    }
    if (s0 > copy_rows) {
        for (size_t dc = 0; dc < bc; dc++) {
            memset(dst + dc * dst_ld + copy_rows, 0, (s0 - copy_rows) * sizeof(double _Complex));
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static void scatter_cols_c128(const double _Complex *src, size_t src_ld, size_t bc, size_t s0,
                              double _Complex *tmp, size_t need_cols, size_t c_base) {
    const size_t B = 8;
    double _Complex blk[8][8];
    for (size_t dc0 = 0; dc0 < bc; dc0 += B) {
        const size_t nc = (dc0 + B < bc) ? B : (bc - dc0);
        for (size_t r0 = 0; r0 < s0; r0 += B) {
            const size_t nr = (r0 + B < s0) ? B : (s0 - r0);
            for (size_t dc = 0; dc < nc; dc++) {
                const double _Complex *sr = src + (dc0 + dc) * src_ld + r0;
                for (size_t r = 0; r < nr; r++) {
                    blk[dc][r] = sr[r];
                }
            }
            for (size_t r = 0; r < nr; r++) {
                double _Complex *tr = tmp + (r0 + r) * need_cols + c_base + dc0;
                for (size_t dc = 0; dc < nc; dc++) {
                    tr[dc] = blk[dc][r];
                }
            }
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static void gather_cols_c64(const hk_any_f32 *inf, size_t in_rows, size_t in_cols,
                            size_t c_base, size_t bc, size_t s0,
                            float _Complex *dst, size_t dst_ld) {
    const size_t copy_rows = in_rows < s0 ? in_rows : s0;
    const size_t in_row_f = 2 * in_cols;
    const size_t B = 16;
    float _Complex blk[16][16];
    for (size_t r0 = 0; r0 < copy_rows; r0 += B) {
        const size_t nr = (r0 + B < copy_rows) ? B : (copy_rows - r0);
        for (size_t dc0 = 0; dc0 < bc; dc0 += B) {
            const size_t nc = (dc0 + B < bc) ? B : (bc - dc0);
            for (size_t r = 0; r < nr; r++) {
                const hk_any_f32 *sr = inf + (r0 + r) * in_row_f + 2 * (c_base + dc0);
                for (size_t dc = 0; dc < nc; dc++) {
                    float *bv = (float *)&blk[r][dc];
                    bv[0] = sr[2 * dc];
                    bv[1] = sr[2 * dc + 1];
                }
            }
            for (size_t dc = 0; dc < nc; dc++) {
                float _Complex *dr = dst + (dc0 + dc) * dst_ld + r0;
                for (size_t r = 0; r < nr; r++) {
                    dr[r] = blk[r][dc];
                }
            }
        }
    }
    if (s0 > copy_rows) {
        for (size_t dc = 0; dc < bc; dc++) {
            memset(dst + dc * dst_ld + copy_rows, 0, (s0 - copy_rows) * sizeof(float _Complex));
        }
    }
}

HK_TARGET_KERNEL_LEVEL
static void scatter_cols_c64(const float _Complex *src, size_t src_ld, size_t bc, size_t s0,
                             float _Complex *tmp, size_t need_cols, size_t c_base) {
    const size_t B = 16;
    float _Complex blk[16][16];
    for (size_t dc0 = 0; dc0 < bc; dc0 += B) {
        const size_t nc = (dc0 + B < bc) ? B : (bc - dc0);
        for (size_t r0 = 0; r0 < s0; r0 += B) {
            const size_t nr = (r0 + B < s0) ? B : (s0 - r0);
            for (size_t dc = 0; dc < nc; dc++) {
                const float _Complex *sr = src + (dc0 + dc) * src_ld + r0;
                for (size_t r = 0; r < nr; r++) {
                    blk[dc][r] = sr[r];
                }
            }
            for (size_t r = 0; r < nr; r++) {
                float _Complex *tr = tmp + (r0 + r) * need_cols + c_base + dc0;
                for (size_t dc = 0; dc < nc; dc++) {
                    tr[dc] = blk[dc][r];
                }
            }
        }
    }
}

// ---- Batched parallel FFT helpers ------------------------------------------

// Kind of per-slice batched FFT job executed across worker threads when outer >= 2.
typedef enum {
    FFT_JOB_C2C_COLS,
    FFT_JOB_C2C_F32,
    FFT_JOB_C2C_SMOOTH,
    FFT_JOB_C2C_F64,
    FFT_JOB_RFFT_COLS,
    FFT_JOB_RFFT_F32,
    FFT_JOB_RFFT_SMOOTH,
    FFT_JOB_RFFT_F64,
    FFT_JOB_IRFFT_COLS,
    FFT_JOB_IRFFT_F32,
    FFT_JOB_IRFFT_SMOOTH,
    FFT_JOB_IRFFT_F64,
} fft_batch_kind;

typedef struct {
    fft_batch_kind kind;
    const void *in_base;
    void *out_base;
    const void *tw;
    const void *rtw;
    size_t outer;
    size_t inner;
    size_t in_dim;
    size_t in_bins;
    size_t n;
    size_t half;
    size_t k_n;
    size_t k_cols;
    size_t in_slice_bytes;
    size_t out_slice_elems;
    size_t kern_scratch_elems;
    size_t extra_elems;
    size_t work_elems;
    int64_t direction;
    double scale;
    bool is_real_in;
    bool is_inverse;
    bool rfft_fast;
    bool need_copy;
    _Atomic size_t status;
} fft_batch_ctx;

static void fft_batch_par_job(int tid, int n_threads, void *opaque) {
    fft_batch_ctx *c = (fft_batch_ctx *)opaque;
    size_t o0, o1;
    hk_split_range(c->outer, 1u, tid, n_threads, &o0, &o1);
    if (o0 >= o1) return;
    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];
    size_t local_status = 0;

    switch (c->kind) {
    case FFT_JOB_C2C_COLS: {
        double _Complex *work = alloc_work_c128(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        double _Complex *scratch = work;
        double _Complex *in_buf = c->need_copy ? (work + c->kern_scratch_elems) : NULL;
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const void *slice_raw = (const char *)c->in_base + o * c->in_slice_bytes;
            const double _Complex *slice_in = (const double _Complex *)slice_raw;
            if (c->need_copy) {
                prepare_c128_input(slice_raw, c->is_real_in, c->in_dim, c->inner, c->n, in_buf);
                slice_in = in_buf;
            }
            local_status = hk_fn_fft_cols_inexact_c128(
                slice_in, (const double _Complex *)c->tw,
                (double _Complex *)c->out_base + o * c->out_slice_elems,
                scratch, c->n, c->inner, c->direction, c->scale);
        }
        break;
    }
    case FFT_JOB_C2C_F32: {
        float _Complex *work = alloc_work_c64(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        float _Complex *scratch = work;
        float _Complex *in_buf = c->need_copy ? (work + c->k_n) : NULL;
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const void *slice_raw = (const char *)c->in_base + o * c->in_slice_bytes;
            float _Complex *slice_out = (float _Complex *)c->out_base + o * c->n;
            if (c->rfft_fast) {
                local_status = hk_fn_fft_inexact_c64((const float _Complex *)slice_raw,
                                               (const float _Complex *)c->tw, slice_out,
                                               scratch, c->k_n, -1, 1.0f);
                if (local_status == 0) {
                    rfft_unpack_f32((float *)slice_out, (const float *)c->rtw, c->k_n, (float)c->scale);
                    mirror_real_c2c_f32((float *)slice_out, c->n, c->k_n, c->is_inverse);
                }
            } else {
                const float _Complex *slice_in = (const float _Complex *)slice_raw;
                if (c->need_copy) {
                    prepare_c64_input(slice_raw, c->is_real_in, c->in_dim, c->n, in_buf);
                    slice_in = in_buf;
                }
                local_status = hk_fn_fft_inexact_c64(slice_in, (const float _Complex *)c->tw, slice_out,
                                               scratch, c->n, c->direction, (float)c->scale);
            }
        }
        break;
    }
    case FFT_JOB_C2C_SMOOTH:
    case FFT_JOB_C2C_F64: {
        double _Complex *work = alloc_work_c128(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        double _Complex *scratch = work;
        double _Complex *in_buf = c->need_copy ? (work + c->k_n) : NULL;
        const bool smooth = (c->kind == FFT_JOB_C2C_SMOOTH);
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const void *slice_raw = (const char *)c->in_base + o * c->in_slice_bytes;
            double _Complex *slice_out = (double _Complex *)c->out_base + o * c->n;
            if (c->rfft_fast) {
                local_status = smooth
                    ? hk_fn_fft_smooth_inexact_c128((const double _Complex *)slice_raw,
                                              (const double _Complex *)c->tw, slice_out,
                                              scratch, c->k_n, -1, 1.0)
                    : hk_fn_fft_inexact_c128((const double _Complex *)slice_raw,
                                       (const double _Complex *)c->tw, slice_out,
                                       scratch, c->k_n, -1, 1.0);
                if (local_status == 0) {
                    rfft_unpack_f64((double *)slice_out, (const double *)c->rtw, c->k_n, c->scale);
                    mirror_real_c2c_f64((double *)slice_out, c->n, c->k_n, c->is_inverse);
                }
            } else {
                const double _Complex *slice_in = (const double _Complex *)slice_raw;
                if (c->need_copy) {
                    prepare_c128_input(slice_raw, c->is_real_in, c->in_dim, 1, c->n, in_buf);
                    slice_in = in_buf;
                }
                local_status = smooth
                    ? hk_fn_fft_smooth_inexact_c128(slice_in, (const double _Complex *)c->tw, slice_out,
                                              scratch, c->n, c->direction, c->scale)
                    : hk_fn_fft_inexact_c128(slice_in, (const double _Complex *)c->tw, slice_out,
                                       scratch, c->n, c->direction, c->scale);
            }
        }
        break;
    }
    case FFT_JOB_RFFT_COLS: {
        double _Complex *work = alloc_work_c128(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        double _Complex *scratch = work;
        double _Complex *aux_buf = work + c->kern_scratch_elems;
        const size_t in_slice_d = c->in_dim * c->inner;
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const double *slice_raw = (const double *)c->in_base + o * in_slice_d;
            double _Complex *slice_out = (double _Complex *)c->out_base + o * c->out_slice_elems;
            rfft_cols_pack_f64((const hk_any_f64 *)slice_raw, (double *)aux_buf,
                               c->in_dim, c->n, c->inner);
            local_status = hk_fn_fft_cols_inexact_c128(aux_buf, (const double _Complex *)c->tw, slice_out,
                                                       scratch, c->half, c->inner, -1, 1.0);
            if (local_status == 0) {
                rfft_cols_unpack_f64((hk_any_f64 *)slice_out, (const double *)c->rtw,
                                     c->half, c->inner, c->scale);
            }
        }
        break;
    }
    case FFT_JOB_RFFT_F32: {
        float _Complex *work = alloc_work_c64(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        float _Complex *scratch = work;
        float *pad_f32 = c->need_copy ? (float *)(work + c->half) : NULL;
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const float *slice_raw = (const float *)c->in_base + o * c->in_dim;
            const float _Complex *z_in;
            if (c->need_copy) {
                memcpy(pad_f32, slice_raw, c->in_dim * sizeof(float));
                memset(pad_f32 + c->in_dim, 0, (c->n - c->in_dim) * sizeof(float));
                z_in = (const float _Complex *)pad_f32;
            } else {
                z_in = (const float _Complex *)slice_raw;
            }
            float _Complex *z_out = (float _Complex *)c->out_base + o * c->out_slice_elems;
            local_status = hk_fn_fft_inexact_c64(z_in, (const float _Complex *)c->tw, z_out,
                                           scratch, c->half, -1, 1.0f);
            if (local_status == 0) {
                rfft_unpack_f32((float *)z_out, (const float *)c->rtw, c->half, (float)c->scale);
            }
        }
        break;
    }
    case FFT_JOB_RFFT_SMOOTH:
    case FFT_JOB_RFFT_F64: {
        double _Complex *work = alloc_work_c128(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        double _Complex *scratch = work;
        double *pad_f64 = c->need_copy ? (double *)(work + c->half) : NULL;
        const bool smooth = (c->kind == FFT_JOB_RFFT_SMOOTH);
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const double *slice_raw = (const double *)c->in_base + o * c->in_dim;
            const double _Complex *z_in;
            if (c->need_copy) {
                memcpy(pad_f64, slice_raw, c->in_dim * sizeof(double));
                memset(pad_f64 + c->in_dim, 0, (c->n - c->in_dim) * sizeof(double));
                z_in = (const double _Complex *)pad_f64;
            } else {
                z_in = (const double _Complex *)slice_raw;
            }
            double _Complex *z_out = (double _Complex *)c->out_base + o * c->out_slice_elems;
            local_status = smooth
                ? hk_fn_fft_smooth_inexact_c128(z_in, (const double _Complex *)c->tw, z_out,
                                          scratch, c->half, -1, 1.0)
                : hk_fn_fft_inexact_c128(z_in, (const double _Complex *)c->tw, z_out,
                                   scratch, c->half, -1, 1.0);
            if (local_status == 0) {
                rfft_unpack_f64((double *)z_out, (const double *)c->rtw, c->half, c->scale);
            }
        }
        break;
    }
    case FFT_JOB_IRFFT_COLS: {
        double _Complex *work = alloc_work_c128(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        double _Complex *scratch = work;
        double _Complex *pack_buf = work + c->kern_scratch_elems;
        double _Complex *tmp_buf = pack_buf + c->extra_elems;
        const size_t in_slice_elems = c->in_bins * c->inner;
        const size_t out_slice_d = c->n * c->inner;
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const double _Complex *slice_in = (const double _Complex *)c->in_base + o * in_slice_elems;
            double *slice_out = (double *)c->out_base + o * out_slice_d;
            if (!irfft_cols_pack_f64((const hk_any_f64 *)slice_in, (double *)pack_buf,
                                     (const double *)c->rtw, c->in_bins, c->half, c->inner)) {
                local_status = HK_KERNEL_DECLINED;
                break;
            }
            local_status = hk_fn_fft_cols_inexact_c128(pack_buf, (const double _Complex *)c->tw,
                                                       tmp_buf, scratch,
                                                       c->half, c->inner, 1, c->scale * 2.0);
            if (local_status == 0) {
                irfft_cols_unpack_f64((const double *)tmp_buf, (hk_any_f64 *)slice_out,
                                      c->half, c->inner);
            }
        }
        break;
    }
    case FFT_JOB_IRFFT_F32: {
        float _Complex *work = alloc_work_c64(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        float _Complex *pack_buf = work;
        float _Complex *scratch = work + c->half;
        float _Complex *pad_buf = c->need_copy ? (work + c->n) : NULL;
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const float _Complex *slice_in = (const float _Complex *)c->in_base + o * c->in_bins;
            const float *pack_src;
            if (c->need_copy) {
                memcpy(pad_buf, slice_in, c->in_bins * sizeof(float _Complex));
                memset(pad_buf + c->in_bins, 0, (c->half + 1u - c->in_bins) * sizeof(float _Complex));
                pack_src = (const float *)pad_buf;
            } else {
                pack_src = (const float *)slice_in;
            }
            if (!irfft_pack_f32(pack_src, (float *)pack_buf, (const float *)c->rtw, c->half)) {
                local_status = HK_KERNEL_DECLINED;
                break;
            }
            local_status = hk_fn_fft_inexact_c64(pack_buf, (const float _Complex *)c->tw,
                                           (float _Complex *)((float *)c->out_base + o * c->n),
                                           scratch, c->half, 1, (float)(c->scale * 2.0));
        }
        break;
    }
    case FFT_JOB_IRFFT_SMOOTH:
    case FFT_JOB_IRFFT_F64: {
        double _Complex *work = alloc_work_c128(c->work_elems, stack_buf);
        if (work == NULL) { local_status = HK_KERNEL_DECLINED; break; }
        double _Complex *pack_buf = work;
        double _Complex *scratch = work + c->half;
        double _Complex *pad_buf = c->need_copy ? (work + c->n) : NULL;
        const bool smooth = (c->kind == FFT_JOB_IRFFT_SMOOTH);
        for (size_t o = o0; o < o1 && local_status == 0; o++) {
            if (atomic_load_explicit(&c->status, memory_order_relaxed) != 0) return;
            const double _Complex *slice_in = (const double _Complex *)c->in_base + o * c->in_bins;
            const double *pack_src;
            if (c->need_copy) {
                memcpy(pad_buf, slice_in, c->in_bins * sizeof(double _Complex));
                memset(pad_buf + c->in_bins, 0, (c->half + 1u - c->in_bins) * sizeof(double _Complex));
                pack_src = (const double *)pad_buf;
            } else {
                pack_src = (const double *)slice_in;
            }
            if (!irfft_pack_f64(pack_src, (double *)pack_buf, (const double *)c->rtw, c->half)) {
                local_status = HK_KERNEL_DECLINED;
                break;
            }
            local_status = smooth
                ? hk_fn_fft_smooth_inexact_c128(pack_buf, (const double _Complex *)c->tw,
                                          (double _Complex *)((double *)c->out_base + o * c->n),
                                          scratch, c->half, 1, c->scale * 2.0)
                : hk_fn_fft_inexact_c128(pack_buf, (const double _Complex *)c->tw,
                                   (double _Complex *)((double *)c->out_base + o * c->n),
                                   scratch, c->half, 1, c->scale * 2.0);
        }
        break;
    }
    }
    if (local_status != 0) {
        atomic_store_explicit(&c->status, local_status, memory_order_relaxed);
    }
}

static size_t run_fft_batch_par(int nt, fft_batch_ctx *ctx) {
    atomic_init(&ctx->status, 0);
    hk_pool_dispatch_auto(nt, fft_batch_par_job, ctx, NULL);
    return atomic_load_explicit(&ctx->status, memory_order_relaxed);
}

// ---- Complex-to-complex: np.fft.fft and np.fft.ifft -----------------------

static PyObject *try_c2c(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, bool is_inverse) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_f64_family = (in_type == NPY_CDOUBLE || in_type == NPY_DOUBLE);
    const bool is_f32_family = (in_type == NPY_CFLOAT || in_type == NPY_FLOAT);
    if (!is_f64_family && !is_f32_family) HK_DECLINE(NULL);
    const bool is_real_in = (in_type == NPY_DOUBLE || in_type == NPY_FLOAT);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp dim_in = PyArray_DIM(a, axis);
    size_t n = 0;
    if (!parse_n_target(bound[1], dim_in, &n)) HK_DECLINE(NULL);
    if (n < 1 || n > HK_FFT_MAX_N) HK_DECLINE(NULL);

    size_t outer = 1, inner = 1;
    shape_products(a, axis, &outer, &inner);

    const bool is_pow2 = (n & (n - 1)) == 0;
    const bool use_smooth = !is_pow2 && hk_is_smooth_235(n, HK_FFT_MAX_N);
    const bool use_cols = (inner >= 2);

    // Cross-column kernel handles power-of-two c128/f64 up to HK_FFT_COLS_MAX_ROWS.
    // Along the last axis (inner == 1), multi-slice c128/f64 batches go to NumPy
    // where pocketfft's cross-batch SIMD beats per-row looping; c64 batches beat
    // NumPy cleanly on both architectures.
    if (use_cols) {
        if (!is_f64_family || !is_pow2 || n > HK_FFT_COLS_MAX_ROWS) HK_DECLINE(NULL);
    } else if (is_f32_family) {
        if (!is_pow2) HK_DECLINE(NULL);
    } else {
        if (outer != 1 || (!is_pow2 && !use_smooth)) HK_DECLINE(NULL);
    }

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], is_inverse, n, &scale)) HK_DECLINE(NULL);

    const int out_type = is_f64_family ? NPY_CDOUBLE : NPY_CFLOAT;
    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)n;

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const int64_t direction = is_inverse ? 1 : -1;
    const size_t in_dim = (size_t)dim_in;
    const size_t total_elems = outer * n * inner;
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    const int batch_nt = outer >= 2 ? hk_choose_threads(total_elems, outer, HK_PAR_MIN_FFT, HK_PAR_CHUNK_FFT) : 1;
    size_t status = 0;
    hk_kernel counter = HK_FFT_INEXACT_C128;

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (use_cols) {
        counter = is_inverse ? HK_IFFT_COLS_INEXACT_C128 : HK_FFT_COLS_INEXACT_C128;
        const double _Complex *tw = get_c128_pow2_twiddles(n);
        if (tw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const size_t cap_cols = inner < HK_FFT_COLS_SCRATCH_CAP ? inner : HK_FFT_COLS_SCRATCH_CAP;
        const size_t kern_scratch_elems = n * cap_cols;
        const bool need_copy = is_real_in || in_dim < n;
        const size_t copy_elems = need_copy ? (n * inner) : 0;
        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_slice_bytes = in_dim * inner * (size_t)PyArray_ITEMSIZE(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = n * inner;

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_C2C_COLS, .in_base = in_base, .out_base = out_base, .tw = tw,
                .outer = outer, .inner = inner, .in_dim = in_dim, .n = n,
                .in_slice_bytes = in_slice_bytes, .out_slice_elems = out_slice_elems,
                .kern_scratch_elems = kern_scratch_elems, .work_elems = kern_scratch_elems + copy_elems,
                .direction = direction, .scale = scale, .is_real_in = is_real_in, .need_copy = need_copy,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(kern_scratch_elems + copy_elems, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *scratch = work;
            double _Complex *in_buf = need_copy ? (work + kern_scratch_elems) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const void *slice_raw = in_base + o * in_slice_bytes;
                const double _Complex *slice_in;
                if (need_copy) {
                    prepare_c128_input(slice_raw, is_real_in, in_dim, inner, n, in_buf);
                    slice_in = in_buf;
                } else {
                    slice_in = (const double _Complex *)slice_raw;
                }
                status = hk_fn_fft_cols_inexact_c128(
                    slice_in, tw, out_base + o * out_slice_elems, scratch, n, inner, direction, scale);
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    } else if (is_f32_family) {
        counter = is_inverse ? HK_IFFT_INEXACT_C64 : HK_FFT_INEXACT_C64;
        const bool rfft_fast = is_real_in && in_dim >= n && hk_is_pow2_in_range(n, HK_FFT_RFFT_MIN_N, HK_FFT_MAX_N);
        const size_t k_n = rfft_fast ? (n >> 1) : n;
        const float _Complex *tw = get_c64_pow2_twiddles(k_n);
        const float *rtw = rfft_fast ? get_c64_pow2_rfft_twiddles(n) : NULL;
        if (tw == NULL || (rfft_fast && rtw == NULL)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_copy = !rfft_fast && (is_real_in || in_dim < n);
        const size_t copy_elems = need_copy ? n : 0;
        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_slice_bytes = in_dim * (size_t)PyArray_ITEMSIZE(a);
        float _Complex *out_base = (float _Complex *)PyArray_DATA(out);

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_C2C_F32, .in_base = in_base, .out_base = out_base, .tw = tw, .rtw = rtw,
                .outer = outer, .in_dim = in_dim, .n = n, .k_n = k_n,
                .in_slice_bytes = in_slice_bytes, .work_elems = k_n + copy_elems,
                .direction = direction, .scale = scale, .is_real_in = is_real_in,
                .is_inverse = is_inverse, .rfft_fast = rfft_fast, .need_copy = need_copy,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            float _Complex *work = alloc_work_c64(k_n + copy_elems, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            float _Complex *scratch = work;
            float _Complex *in_buf = need_copy ? (work + k_n) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const void *slice_raw = in_base + o * in_slice_bytes;
                float _Complex *slice_out = out_base + o * n;
                if (rfft_fast) {
                    status = hk_fn_fft_inexact_c64((const float _Complex *)slice_raw, tw, slice_out,
                                             scratch, k_n, -1, 1.0f);
                    if (status == 0) {
                        rfft_unpack_f32((float *)slice_out, rtw, k_n, (float)scale);
                        mirror_real_c2c_f32((float *)slice_out, n, k_n, is_inverse);
                    }
                } else {
                    const float _Complex *slice_in;
                    if (need_copy) {
                        prepare_c64_input(slice_raw, is_real_in, in_dim, n, in_buf);
                        slice_in = in_buf;
                    } else {
                        slice_in = (const float _Complex *)slice_raw;
                    }
                    status = hk_fn_fft_inexact_c64(slice_in, tw, slice_out, scratch, n, direction, (float)scale);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    } else if (use_smooth) {
        counter = is_inverse ? HK_IFFT_SMOOTH_INEXACT_C128 : HK_FFT_SMOOTH_INEXACT_C128;
        const bool rfft_fast = is_real_in && in_dim >= n && n >= HK_FFT_RFFT_MIN_N && (n & 1u) == 0;
        const size_t k_n = rfft_fast ? (n >> 1) : n;
        hk_smooth_entry *tw_handle = NULL, *rtw_handle = NULL;
        const double _Complex *tw = get_smooth_c2c_twiddles(k_n, &tw_handle);
        const double *rtw = rfft_fast ? get_smooth_rfft_twiddles(n, &rtw_handle) : NULL;
        if (tw == NULL || (rfft_fast && rtw == NULL)) {
            smooth_release(tw_handle);
            smooth_release(rtw_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_copy = !rfft_fast && (is_real_in || in_dim < n);
        const size_t copy_elems = need_copy ? n : 0;
        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_slice_bytes = in_dim * (size_t)PyArray_ITEMSIZE(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_C2C_SMOOTH, .in_base = in_base, .out_base = out_base, .tw = tw, .rtw = rtw,
                .outer = outer, .in_dim = in_dim, .n = n, .k_n = k_n,
                .in_slice_bytes = in_slice_bytes, .work_elems = k_n + copy_elems,
                .direction = direction, .scale = scale, .is_real_in = is_real_in,
                .is_inverse = is_inverse, .rfft_fast = rfft_fast, .need_copy = need_copy,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(k_n + copy_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw_handle);
                smooth_release(rtw_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *scratch = work;
            double _Complex *in_buf = need_copy ? (work + k_n) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const void *slice_raw = in_base + o * in_slice_bytes;
                double _Complex *slice_out = out_base + o * n;
                if (rfft_fast) {
                    status = hk_fn_fft_smooth_inexact_c128((const double _Complex *)slice_raw, tw, slice_out,
                                                     scratch, k_n, -1, 1.0);
                    if (status == 0) {
                        rfft_unpack_f64((double *)slice_out, rtw, k_n, scale);
                        mirror_real_c2c_f64((double *)slice_out, n, k_n, is_inverse);
                    }
                } else {
                    const double _Complex *slice_in;
                    if (need_copy) {
                        prepare_c128_input(slice_raw, is_real_in, in_dim, 1, n, in_buf);
                        slice_in = in_buf;
                    } else {
                        slice_in = (const double _Complex *)slice_raw;
                    }
                    status = hk_fn_fft_smooth_inexact_c128(slice_in, tw, slice_out, scratch, n, direction, scale);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
        smooth_release(tw_handle);
        smooth_release(rtw_handle);
    } else {
        counter = is_inverse ? HK_IFFT_INEXACT_C128 : HK_FFT_INEXACT_C128;
        const bool rfft_fast = is_real_in && in_dim >= n && n >= HK_FFT_RFFT_MIN_N;
        const size_t k_n = rfft_fast ? (n >> 1) : n;
        const double _Complex *tw = get_c128_pow2_twiddles(k_n);
        const double *rtw = rfft_fast ? get_c128_pow2_rfft_twiddles(n) : NULL;
        if (tw == NULL || (rfft_fast && rtw == NULL)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_copy = !rfft_fast && (is_real_in || in_dim < n);
        const size_t copy_elems = need_copy ? n : 0;
        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_slice_bytes = in_dim * (size_t)PyArray_ITEMSIZE(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_C2C_F64, .in_base = in_base, .out_base = out_base, .tw = tw, .rtw = rtw,
                .outer = outer, .in_dim = in_dim, .n = n, .k_n = k_n,
                .in_slice_bytes = in_slice_bytes, .work_elems = k_n + copy_elems,
                .direction = direction, .scale = scale, .is_real_in = is_real_in,
                .is_inverse = is_inverse, .rfft_fast = rfft_fast, .need_copy = need_copy,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(k_n + copy_elems, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *scratch = work;
            double _Complex *in_buf = need_copy ? (work + k_n) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const void *slice_raw = in_base + o * in_slice_bytes;
                double _Complex *slice_out = out_base + o * n;
                if (rfft_fast) {
                    status = hk_fn_fft_inexact_c128((const double _Complex *)slice_raw, tw, slice_out,
                                              scratch, k_n, -1, 1.0);
                    if (status == 0) {
                        rfft_unpack_f64((double *)slice_out, rtw, k_n, scale);
                        mirror_real_c2c_f64((double *)slice_out, n, k_n, is_inverse);
                    }
                } else {
                    const double _Complex *slice_in;
                    if (need_copy) {
                        prepare_c128_input(slice_raw, is_real_in, in_dim, 1, n, in_buf);
                        slice_in = in_buf;
                    } else {
                        slice_in = (const double _Complex *)slice_raw;
                    }
                    status = hk_fn_fft_inexact_c128(slice_in, tw, slice_out, scratch, n, direction, scale);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

// ---- Real-to-complex: np.fft.rfft -----------------------------------------

static PyObject *try_rfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_f64 = (in_type == NPY_DOUBLE);
    const bool is_f32 = (in_type == NPY_FLOAT);
    if (!is_f64 && !is_f32) HK_DECLINE(NULL);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp dim_in = PyArray_DIM(a, axis);
    size_t n = 0;
    if (!parse_n_target(bound[1], dim_in, &n)) HK_DECLINE(NULL);
    if (n < HK_FFT_RFFT_MIN_N || n > HK_FFT_MAX_N || (n & 1u) != 0) HK_DECLINE(NULL);

    size_t outer = 1, inner = 1;
    shape_products(a, axis, &outer, &inner);

    const size_t half = n >> 1;
    const bool is_pow2 = (n & (n - 1)) == 0;
    const bool use_cols = (inner >= 2);
    const bool use_smooth = !is_pow2 && hk_is_smooth_235(half, HK_FFT_MAX_N);

    if (use_cols) {
        if (!is_f64 || !is_pow2 || n > HK_FFT_COLS_MAX_ROWS) HK_DECLINE(NULL);
    } else if (is_f32) {
        if (!is_pow2) HK_DECLINE(NULL);
    } else {
        if (outer != 1 || (!is_pow2 && !use_smooth)) HK_DECLINE(NULL);
    }

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], false, n, &scale)) HK_DECLINE(NULL);

    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)(half + 1);

    const int out_type = is_f64 ? NPY_CDOUBLE : NPY_CFLOAT;
    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t in_dim = (size_t)dim_in;
    size_t total_elems = 0;
    if (!hk_fft_mul_ok(outer, half, &total_elems) || !hk_fft_mul_ok(total_elems, inner, &total_elems)) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    const int batch_nt = outer >= 2 ? hk_choose_threads(total_elems, outer, HK_PAR_MIN_FFT, HK_PAR_CHUNK_FFT) : 1;
    size_t status = 0;
    hk_kernel counter = HK_RFFT_INEXACT_F64;

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (use_cols) {
        counter = HK_RFFT_COLS_INEXACT_F64;
        const double _Complex *tw = get_c128_pow2_twiddles(half);
        const double *rtw = get_c128_pow2_rfft_twiddles(n);
        if (tw == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const size_t cap_cols = inner < HK_FFT_COLS_SCRATCH_CAP ? inner : HK_FFT_COLS_SCRATCH_CAP;
        size_t kern_scratch_elems = 0, extra_elems = 0, work_elems = 0;
        if (!hk_fft_mul_ok(half, cap_cols, &kern_scratch_elems) ||
            !hk_fft_mul_ok(half, inner, &extra_elems) ||
            !hk_fft_add_ok(kern_scratch_elems, extra_elems, &work_elems)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const double *in_base = (const double *)PyArray_DATA(a);
        const size_t in_slice_d = in_dim * inner;
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = (half + 1) * inner;

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_RFFT_COLS, .in_base = in_base, .out_base = out_base, .tw = tw, .rtw = rtw,
                .outer = outer, .inner = inner, .in_dim = in_dim, .n = n, .half = half,
                .k_n = half, .k_cols = inner, .out_slice_elems = out_slice_elems,
                .kern_scratch_elems = kern_scratch_elems, .extra_elems = extra_elems, .work_elems = work_elems,
                .scale = scale,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *scratch = work;
            double _Complex *aux_buf = work + kern_scratch_elems;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double *slice_raw = in_base + o * in_slice_d;
                double _Complex *slice_out = out_base + o * out_slice_elems;
                rfft_cols_pack_f64((const hk_any_f64 *)slice_raw, (double *)aux_buf,
                                   in_dim, n, inner);
                status = hk_fn_fft_cols_inexact_c128(aux_buf, tw, slice_out, scratch, half, inner, -1, 1.0);
                if (status == 0) {
                    rfft_cols_unpack_f64((hk_any_f64 *)slice_out, rtw, half, inner, scale);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    } else if (is_f32) {
        counter = HK_RFFT_INEXACT_F32;
        const float _Complex *tw_half = get_c64_pow2_twiddles(half);
        const float *rtw = get_c64_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_pad = (in_dim < n);
        const size_t pad_c64 = need_pad ? half : 0;
        const float *in_base = (const float *)PyArray_DATA(a);
        float _Complex *out_base = (float _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = half + 1;

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_RFFT_F32, .in_base = in_base, .out_base = out_base, .tw = tw_half, .rtw = rtw,
                .outer = outer, .in_dim = in_dim, .n = n, .half = half,
                .out_slice_elems = out_slice_elems, .work_elems = half + pad_c64,
                .scale = scale, .need_copy = need_pad,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            float _Complex *work = alloc_work_c64(half + pad_c64, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            float _Complex *scratch = work;
            float *pad_f32 = need_pad ? (float *)(work + half) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const float *slice_raw = in_base + o * in_dim;
                const float _Complex *z_in;
                if (need_pad) {
                    memcpy(pad_f32, slice_raw, in_dim * sizeof(float));
                    memset(pad_f32 + in_dim, 0, (n - in_dim) * sizeof(float));
                    z_in = (const float _Complex *)pad_f32;
                } else {
                    z_in = (const float _Complex *)slice_raw;
                }
                float _Complex *z_out = out_base + o * out_slice_elems;
                status = hk_fn_fft_inexact_c64(z_in, tw_half, z_out, scratch, half, -1, 1.0f);
                if (status == 0) rfft_unpack_f32((float *)z_out, rtw, half, (float)scale);
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    } else if (use_smooth) {
        counter = HK_RFFT_SMOOTH_INEXACT_F64;
        hk_smooth_entry *tw_handle = NULL, *rtw_handle = NULL;
        const double _Complex *tw_half = get_smooth_c2c_twiddles(half, &tw_handle);
        const double *rtw = get_smooth_rfft_twiddles(n, &rtw_handle);
        if (tw_half == NULL || rtw == NULL) {
            smooth_release(tw_handle);
            smooth_release(rtw_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_pad = (in_dim < n);
        const size_t pad_c128 = need_pad ? half : 0;
        const double *in_base = (const double *)PyArray_DATA(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = half + 1;

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_RFFT_SMOOTH, .in_base = in_base, .out_base = out_base, .tw = tw_half, .rtw = rtw,
                .outer = outer, .in_dim = in_dim, .n = n, .half = half,
                .out_slice_elems = out_slice_elems, .work_elems = half + pad_c128,
                .scale = scale, .need_copy = need_pad,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(half + pad_c128, stack_buf);
            if (work == NULL) {
                smooth_release(tw_handle);
                smooth_release(rtw_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *scratch = work;
            double *pad_f64 = need_pad ? (double *)(work + half) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double *slice_raw = in_base + o * in_dim;
                const double _Complex *z_in;
                if (need_pad) {
                    memcpy(pad_f64, slice_raw, in_dim * sizeof(double));
                    memset(pad_f64 + in_dim, 0, (n - in_dim) * sizeof(double));
                    z_in = (const double _Complex *)pad_f64;
                } else {
                    z_in = (const double _Complex *)slice_raw;
                }
                double _Complex *z_out = out_base + o * out_slice_elems;
                status = hk_fn_fft_smooth_inexact_c128(z_in, tw_half, z_out, scratch, half, -1, 1.0);
                if (status == 0) rfft_unpack_f64((double *)z_out, rtw, half, scale);
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
        smooth_release(tw_handle);
        smooth_release(rtw_handle);
    } else {
        counter = HK_RFFT_INEXACT_F64;
        const double _Complex *tw_half = get_c128_pow2_twiddles(half);
        const double *rtw = get_c128_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_pad = (in_dim < n);
        const size_t pad_c128 = need_pad ? half : 0;
        const double *in_base = (const double *)PyArray_DATA(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = half + 1;

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_RFFT_F64, .in_base = in_base, .out_base = out_base, .tw = tw_half, .rtw = rtw,
                .outer = outer, .in_dim = in_dim, .n = n, .half = half,
                .out_slice_elems = out_slice_elems, .work_elems = half + pad_c128,
                .scale = scale, .need_copy = need_pad,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(half + pad_c128, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *scratch = work;
            double *pad_f64 = need_pad ? (double *)(work + half) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double *slice_raw = in_base + o * in_dim;
                const double _Complex *z_in;
                if (need_pad) {
                    memcpy(pad_f64, slice_raw, in_dim * sizeof(double));
                    memset(pad_f64 + in_dim, 0, (n - in_dim) * sizeof(double));
                    z_in = (const double _Complex *)pad_f64;
                } else {
                    z_in = (const double _Complex *)slice_raw;
                }
                double _Complex *z_out = out_base + o * out_slice_elems;
                status = hk_fn_fft_inexact_c128(z_in, tw_half, z_out, scratch, half, -1, 1.0);
                if (status == 0) rfft_unpack_f64((double *)z_out, rtw, half, scale);
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

// ---- Complex-to-real: np.fft.irfft ----------------------------------------

static PyObject *try_irfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_c128 = (in_type == NPY_CDOUBLE);
    const bool is_c64 = (in_type == NPY_CFLOAT);
    if (!is_c128 && !is_c64) HK_DECLINE(NULL);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp m_in = PyArray_DIM(a, axis);
    size_t n = 0;
    if (!parse_n_target(bound[1], 2 * (m_in - 1), &n)) HK_DECLINE(NULL);
    if (n < HK_FFT_RFFT_MIN_N || n > HK_FFT_MAX_N || (n & 1u) != 0) HK_DECLINE(NULL);

    size_t outer = 1, inner = 1;
    shape_products(a, axis, &outer, &inner);

    const size_t half = n >> 1;
    const bool is_pow2 = (n & (n - 1)) == 0;
    const bool use_cols = (inner >= 2);
    const bool use_smooth = !is_pow2 && hk_is_smooth_235(half, HK_FFT_MAX_N);
    if (use_cols) {
        if (!is_c128 || !is_pow2 || n > HK_FFT_COLS_MAX_ROWS) HK_DECLINE(NULL);
    } else if (is_c64) {
        if (!is_pow2) HK_DECLINE(NULL);
    } else {
        if (outer != 1 || (!is_pow2 && !use_smooth)) HK_DECLINE(NULL);
    }

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], true, n, &scale)) HK_DECLINE(NULL);

    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)n;

    const int out_type = is_c128 ? NPY_DOUBLE : NPY_FLOAT;
    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t in_bins = (size_t)m_in;
    const bool need_pad = (in_bins < half + 1);
    const size_t pad_elems = need_pad ? (half + 1) : 0;
    size_t total_elems = 0;
    if (!hk_fft_mul_ok(outer, half, &total_elems) || !hk_fft_mul_ok(total_elems, inner, &total_elems)) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    size_t status = 0;
    hk_kernel counter = HK_IRFFT_INEXACT_C128;

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    const int batch_nt = outer >= 2 ? hk_choose_threads(total_elems, outer, HK_PAR_MIN_FFT, HK_PAR_CHUNK_FFT) : 1;
    if (use_cols) {
        counter = HK_IRFFT_COLS_INEXACT_C128;
        const double _Complex *tw = get_c128_pow2_twiddles(half);
        const double *rtw = get_c128_pow2_rfft_twiddles(n);
        if (tw == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const size_t cap_cols = inner < HK_FFT_COLS_SCRATCH_CAP ? inner : HK_FFT_COLS_SCRATCH_CAP;
        size_t kern_scratch_elems = 0, pack_elems = 0, work_elems = 0;
        if (!hk_fft_mul_ok(half, cap_cols, &kern_scratch_elems) ||
            !hk_fft_mul_ok(half, inner, &pack_elems) ||
            !hk_fft_add_ok(kern_scratch_elems, pack_elems, &work_elems) ||
            !hk_fft_add_ok(work_elems, pack_elems, &work_elems)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const double _Complex *in_base = (const double _Complex *)PyArray_DATA(a);
        const size_t in_slice_elems = in_bins * inner;
        double *out_base = (double *)PyArray_DATA(out);
        const size_t out_slice_d = n * inner;

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_IRFFT_COLS, .in_base = in_base, .out_base = out_base, .tw = tw, .rtw = rtw,
                .outer = outer, .inner = inner, .in_bins = in_bins, .n = n, .half = half,
                .k_n = half, .k_cols = inner, .kern_scratch_elems = kern_scratch_elems,
                .extra_elems = pack_elems, .work_elems = work_elems,
                .scale = scale,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *scratch = work;
            double _Complex *pack_buf = work + kern_scratch_elems;
            double _Complex *tmp_buf = pack_buf + pack_elems;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double _Complex *slice_in = in_base + o * in_slice_elems;
                double *slice_out = out_base + o * out_slice_d;
                if (!irfft_cols_pack_f64((const hk_any_f64 *)slice_in, (double *)pack_buf,
                                         rtw, in_bins, half, inner)) {
                    status = HK_KERNEL_DECLINED;
                    break;
                }
                status = hk_fn_fft_cols_inexact_c128(pack_buf, tw, tmp_buf, scratch,
                                                     half, inner, 1, scale * 2.0);
                if (status == 0) {
                    irfft_cols_unpack_f64((const double *)tmp_buf, (hk_any_f64 *)slice_out,
                                          half, inner);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    } else if (is_c64) {
        counter = HK_IRFFT_INEXACT_C64;
        const float _Complex *tw_half = get_c64_pow2_twiddles(half);
        const float *rtw = get_c64_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const float _Complex *in_base = (const float _Complex *)PyArray_DATA(a);
        float *out_base = (float *)PyArray_DATA(out);

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_IRFFT_F32, .in_base = in_base, .out_base = out_base, .tw = tw_half, .rtw = rtw,
                .outer = outer, .in_bins = in_bins, .n = n, .half = half,
                .work_elems = n + pad_elems, .scale = scale, .need_copy = need_pad,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            float _Complex *work = alloc_work_c64(n + pad_elems, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            float _Complex *pack_buf = work;
            float _Complex *scratch = work + half;
            float _Complex *pad_buf = need_pad ? (work + n) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const float _Complex *slice_in = in_base + o * in_bins;
                const float *pack_src;
                if (need_pad) {
                    memcpy(pad_buf, slice_in, in_bins * sizeof(float _Complex));
                    memset(pad_buf + in_bins, 0, (half + 1 - in_bins) * sizeof(float _Complex));
                    pack_src = (const float *)pad_buf;
                } else {
                    pack_src = (const float *)slice_in;
                }
                if (!irfft_pack_f32(pack_src, (float *)pack_buf, rtw, half)) {
                    status = HK_KERNEL_DECLINED;
                    break;
                }
                status = hk_fn_fft_inexact_c64(pack_buf, tw_half, (float _Complex *)(out_base + o * n),
                                         scratch, half, 1, (float)(scale * 2.0));
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    } else if (use_smooth) {
        counter = HK_IRFFT_SMOOTH_INEXACT_C128;
        hk_smooth_entry *tw_handle = NULL, *rtw_handle = NULL;
        const double _Complex *tw_half = get_smooth_c2c_twiddles(half, &tw_handle);
        const double *rtw = get_smooth_rfft_twiddles(n, &rtw_handle);
        if (tw_half == NULL || rtw == NULL) {
            smooth_release(tw_handle);
            smooth_release(rtw_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const double _Complex *in_base = (const double _Complex *)PyArray_DATA(a);
        double *out_base = (double *)PyArray_DATA(out);

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_IRFFT_SMOOTH, .in_base = in_base, .out_base = out_base, .tw = tw_half, .rtw = rtw,
                .outer = outer, .in_bins = in_bins, .n = n, .half = half,
                .work_elems = n + pad_elems, .scale = scale, .need_copy = need_pad,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(n + pad_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw_handle);
                smooth_release(rtw_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *pack_buf = work;
            double _Complex *scratch = work + half;
            double _Complex *pad_buf = need_pad ? (work + n) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double _Complex *slice_in = in_base + o * in_bins;
                const double *pack_src;
                if (need_pad) {
                    memcpy(pad_buf, slice_in, in_bins * sizeof(double _Complex));
                    memset(pad_buf + in_bins, 0, (half + 1 - in_bins) * sizeof(double _Complex));
                    pack_src = (const double *)pad_buf;
                } else {
                    pack_src = (const double *)slice_in;
                }
                if (!irfft_pack_f64(pack_src, (double *)pack_buf, rtw, half)) {
                    status = HK_KERNEL_DECLINED;
                    break;
                }
                status = hk_fn_fft_smooth_inexact_c128(pack_buf, tw_half,
                                                 (double _Complex *)(out_base + o * n),
                                                 scratch, half, 1, scale * 2.0);
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
        smooth_release(tw_handle);
        smooth_release(rtw_handle);
    } else {
        counter = HK_IRFFT_INEXACT_C128;
        const double _Complex *tw_half = get_c128_pow2_twiddles(half);
        const double *rtw = get_c128_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const double _Complex *in_base = (const double _Complex *)PyArray_DATA(a);
        double *out_base = (double *)PyArray_DATA(out);

        if (batch_nt > 1) {
            fft_batch_ctx ctx = {
                .kind = FFT_JOB_IRFFT_F64, .in_base = in_base, .out_base = out_base, .tw = tw_half, .rtw = rtw,
                .outer = outer, .in_bins = in_bins, .n = n, .half = half,
                .work_elems = n + pad_elems, .scale = scale, .need_copy = need_pad,
            };
            status = run_fft_batch_par(batch_nt, &ctx);
        } else {
            double _Complex *work = alloc_work_c128(n + pad_elems, stack_buf);
            if (work == NULL) {
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *pack_buf = work;
            double _Complex *scratch = work + half;
            double _Complex *pad_buf = need_pad ? (work + n) : NULL;
            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double _Complex *slice_in = in_base + o * in_bins;
                const double *pack_src;
                if (need_pad) {
                    memcpy(pad_buf, slice_in, in_bins * sizeof(double _Complex));
                    memset(pad_buf + in_bins, 0, (half + 1 - in_bins) * sizeof(double _Complex));
                    pack_src = (const double *)pad_buf;
                } else {
                    pack_src = (const double *)slice_in;
                }
                if (!irfft_pack_f64(pack_src, (double *)pack_buf, rtw, half)) {
                    status = HK_KERNEL_DECLINED;
                    break;
                }
                status = hk_fn_fft_inexact_c128(pack_buf, tw_half,
                                          (double _Complex *)(out_base + o * n),
                                          scratch, half, 1, scale * 2.0);
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

// ---- Direct 2D helpers: np.fft.fft2, ifft2, rfft2, irfft2 -----------------

static bool parse_fft2_axes_s(PyObject *s_obj, PyObject *axes_obj,
                              int ndim, npy_intp in_rows, npy_intp in_cols, bool is_irfft,
                              size_t *s0_out, size_t *s1_out) {
    if (axes_obj == NULL) {
        // Default axes=(-2, -1) matches the last two dimensions.
    } else if (axes_obj == Py_None) {
        // Keep NumPy DeprecationWarning on (s != None, axes=None) and ND axes=None.
        if ((s_obj != NULL && s_obj != Py_None) || ndim != 2) HK_DECLINE(false);
    } else {
        Py_ssize_t len = -1;
        PyObject *a0_obj = NULL, *a1_obj = NULL;
        if (PyTuple_CheckExact(axes_obj)) {
            len = PyTuple_GET_SIZE(axes_obj);
            if (len == 2) {
                a0_obj = PyTuple_GET_ITEM(axes_obj, 0);
                a1_obj = PyTuple_GET_ITEM(axes_obj, 1);
            }
        } else if (PyList_CheckExact(axes_obj)) {
            len = PyList_GET_SIZE(axes_obj);
            if (len == 2) {
                a0_obj = PyList_GET_ITEM(axes_obj, 0);
                a1_obj = PyList_GET_ITEM(axes_obj, 1);
            }
        } else {
            HK_DECLINE(false);
        }
        if (len != 2) HK_DECLINE(false);
        long long ax0 = 0, ax1 = 0;
        if (!parse_int_arg(a0_obj, &ax0) || !parse_int_arg(a1_obj, &ax1)) HK_DECLINE(false);
        if (ax0 < -(long long)ndim || ax0 >= (long long)ndim ||
            ax1 < -(long long)ndim || ax1 >= (long long)ndim) {
            HK_DECLINE(false);
        }
        if (ax0 < 0) ax0 += ndim;
        if (ax1 < 0) ax1 += ndim;
        if (ax0 != ndim - 2 || ax1 != ndim - 1) HK_DECLINE(false);
    }

    if (s_obj == NULL || s_obj == Py_None) {
        const npy_intp d1 = is_irfft ? 2 * (in_cols - 1) : in_cols;
        if (in_rows <= 0 || d1 <= 0) HK_DECLINE(false);
        *s0_out = (size_t)in_rows;
        *s1_out = (size_t)d1;
        return true;
    }

    Py_ssize_t len = -1;
    PyObject *s0_obj = NULL, *s1_obj = NULL;
    if (PyTuple_CheckExact(s_obj)) {
        len = PyTuple_GET_SIZE(s_obj);
        if (len == 2) {
            s0_obj = PyTuple_GET_ITEM(s_obj, 0);
            s1_obj = PyTuple_GET_ITEM(s_obj, 1);
        }
    } else if (PyList_CheckExact(s_obj)) {
        len = PyList_GET_SIZE(s_obj);
        if (len == 2) {
            s0_obj = PyList_GET_ITEM(s_obj, 0);
            s1_obj = PyList_GET_ITEM(s_obj, 1);
        }
    } else {
        HK_DECLINE(false);
    }
    if (len != 2) HK_DECLINE(false);
    long long v0 = 0, v1 = 0;
    if (!parse_int_arg(s0_obj, &v0) || !parse_int_arg(s1_obj, &v1)) HK_DECLINE(false);
    if (v0 <= 0 || v1 <= 0) HK_DECLINE(false);
    *s0_out = (size_t)v0;
    *s1_out = (size_t)v1;
    return true;
}

static size_t run_1d_c128_step(const double _Complex *in, const double _Complex *tw,
                               double _Complex *out, double _Complex *scratch,
                               size_t n, bool use_smooth, int64_t direction, double scale) {
    if (use_smooth) {
        return hk_fn_fft_smooth_inexact_c128(in, tw, out, scratch, n, direction, scale);
    }
    return hk_fn_fft_inexact_c128(in, tw, out, scratch, n, direction, scale);
}

static void copy_pad_2d_c128(const hk_any_f64 *ind, size_t in_rows, size_t in_cols,
                             size_t s0, size_t need_cols, double _Complex *dst) {
    const size_t copy_rows = in_rows < s0 ? in_rows : s0;
    const size_t copy_cols = in_cols < need_cols ? in_cols : need_cols;
    for (size_t r = 0; r < copy_rows; r++) {
        double _Complex *dr = dst + r * need_cols;
        memcpy(dr, ind + r * (2 * in_cols), copy_cols * sizeof(double _Complex));
        if (need_cols > copy_cols) {
            memset(dr + copy_cols, 0, (need_cols - copy_cols) * sizeof(double _Complex));
        }
    }
    if (s0 > copy_rows) {
        memset(dst + copy_rows * need_cols, 0, (s0 - copy_rows) * need_cols * sizeof(double _Complex));
    }
}

// Scan rows dropped by 2D `s[0] < in_rows` (across columns `[0, min(in_cols, s1))`)
// using integer exponent bits so non-finite or overflow-risk values decline to
// NumPy without touching FP exception flags. Matches NumPy's order of processing
// the full input along the first axis before cropping the second.
static bool cut_rows_have_large_f64(const void *in_base, bool is_real_in,
                                    size_t outer, size_t in_rows, size_t in_cols,
                                    size_t s0, size_t s1) {
    const size_t copy_cols = in_cols < s1 ? in_cols : s1;
    const size_t row_elems = is_real_in ? in_cols : (2u * in_cols);
    const size_t check_elems = is_real_in ? copy_cols : (2u * copy_cols);
    const hk_any_f64 *base = (const hk_any_f64 *)in_base;
    const size_t slice_elems = in_rows * row_elems;
    for (size_t o = 0; o < outer; o++) {
        const hk_any_f64 *slice = base + o * slice_elems;
        for (size_t r = s0; r < in_rows; r++) {
            const hk_any_f64 *row = slice + r * row_elems;
            for (size_t i = 0; i < check_elems; i++) {
                if (hk_fft_exp_too_large_f64(row[i])) return true;
            }
        }
    }
    return false;
}

static bool cut_rows_have_large_f32(const void *in_base, bool is_real_in,
                                    size_t outer, size_t in_rows, size_t in_cols,
                                    size_t s0, size_t s1) {
    const size_t copy_cols = in_cols < s1 ? in_cols : s1;
    const size_t row_elems = is_real_in ? in_cols : (2u * in_cols);
    const size_t check_elems = is_real_in ? copy_cols : (2u * copy_cols);
    const hk_any_f32 *base = (const hk_any_f32 *)in_base;
    const size_t slice_elems = in_rows * row_elems;
    for (size_t o = 0; o < outer; o++) {
        const hk_any_f32 *slice = base + o * slice_elems;
        for (size_t r = s0; r < in_rows; r++) {
            const hk_any_f32 *row = slice + r * row_elems;
            for (size_t i = 0; i < check_elems; i++) {
                if (hk_fft_exp_too_large_f32(row[i])) return true;
            }
        }
    }
    return false;
}

// Scan columns dropped by `irfft2` `s[1]` (`need_cols < in_cols`) across rows
// `[0, min(in_rows, s0))` using integer exponent bits.
static bool cut_cols_have_large_c128(const void *in_base, size_t outer,
                                     size_t in_rows, size_t in_cols,
                                     size_t s0, size_t need_cols) {
    const size_t copy_rows = in_rows < s0 ? in_rows : s0;
    const size_t row_elems = 2u * in_cols;
    const size_t start_elem = 2u * need_cols;
    const hk_any_f64 *base = (const hk_any_f64 *)in_base;
    const size_t slice_elems = in_rows * row_elems;
    for (size_t o = 0; o < outer; o++) {
        const hk_any_f64 *slice = base + o * slice_elems;
        for (size_t r = 0; r < copy_rows; r++) {
            const hk_any_f64 *row = slice + r * row_elems;
            for (size_t i = start_elem; i < row_elems; i++) {
                if (hk_fft_exp_too_large_f64(row[i])) return true;
            }
        }
    }
    return false;
}

static bool cut_cols_have_large_c64(const void *in_base, size_t outer,
                                    size_t in_rows, size_t in_cols,
                                    size_t s0, size_t need_cols) {
    const size_t copy_rows = in_rows < s0 ? in_rows : s0;
    const size_t row_elems = 2u * in_cols;
    const size_t start_elem = 2u * need_cols;
    const hk_any_f32 *base = (const hk_any_f32 *)in_base;
    const size_t slice_elems = in_rows * row_elems;
    for (size_t o = 0; o < outer; o++) {
        const hk_any_f32 *slice = base + o * slice_elems;
        for (size_t r = 0; r < copy_rows; r++) {
            const hk_any_f32 *row = slice + r * row_elems;
            for (size_t i = start_elem; i < row_elems; i++) {
                if (hk_fft_exp_too_large_f32(row[i])) return true;
            }
        }
    }
    return false;
}

static int probe_fft2_honors_out(PyObject *object, const npy_intp *in_shape, int in_type,
                                 const npy_intp *out_shape, int out_type, bool *out_honors) {
    bool honors = false;
    int status = 0;
    PyObject *arr = PyArray_ZEROS(2, in_shape, in_type, 0);
    PyObject *out = PyArray_ZEROS(2, out_shape, out_type, 0);
    PyObject *kwname = PyUnicode_FromString("out");
    PyObject *kwnames = (kwname != NULL) ? PyTuple_Pack(1, kwname) : NULL;
    if (arr != NULL && out != NULL && kwnames != NULL) {
        PyObject *args[2] = {arr, out};
        PyObject *res = PyObject_Vectorcall(object, args, 1, kwnames);
        if (res != NULL) {
            honors = (res == out);
            Py_DECREF(res);
        } else if (PyErr_Occurred() && !hk_is_decline_error()) {
            status = -1;
        }
    } else if (PyErr_Occurred() && !hk_is_decline_error()) {
        status = -1;
    }
    Py_XDECREF(kwnames);
    Py_XDECREF(kwname);
    Py_XDECREF(out);
    Py_XDECREF(arr);
    if (status == 0) {
        PyErr_Clear();
        *out_honors = honors;
    }
    return status;
}

static bool fft_ifft2_prepared = false;
static bool fft_irfft2_prepared = false;

int hk_prepare_fft_ifft2(PyObject *object) {
    if (fft_ifft2_prepared) return 0;
    const npy_intp shape[2] = {3, 3};
    bool honors = false;
    if (probe_fft2_honors_out(object, shape, NPY_CDOUBLE, shape, NPY_CDOUBLE, &honors) != 0) return -1;
    ifft2_honors_out = honors;
    fft_ifft2_prepared = true;
    return 0;
}

int hk_prepare_fft_irfft2(PyObject *object) {
    if (fft_irfft2_prepared) return 0;
    const npy_intp in_shape[2] = {3, 2};
    const npy_intp out_shape[2] = {3, 2};
    bool honors = false;
    if (probe_fft2_honors_out(object, in_shape, NPY_CDOUBLE, out_shape, NPY_DOUBLE, &honors) != 0) return -1;
    irfft2_honors_out = honors;
    fft_irfft2_prepared = true;
    return 0;
}

static PyObject *try_fft2_c2c(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, bool is_inverse) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "s", "axes", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_f64_family = (in_type == NPY_CDOUBLE || in_type == NPY_DOUBLE);
    const bool is_f32_family = (in_type == NPY_CFLOAT || in_type == NPY_FLOAT);
    if (!is_f64_family && !is_f32_family) HK_DECLINE(NULL);
    const bool is_real_in = (in_type == NPY_DOUBLE || in_type == NPY_FLOAT);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 2 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    const npy_intp dim0 = PyArray_DIM(a, ndim - 2);
    const npy_intp dim1 = PyArray_DIM(a, ndim - 1);
    size_t s0 = 0, s1 = 0;
    if (!parse_fft2_axes_s(bound[1], bound[2], ndim, dim0, dim1, false, &s0, &s1)) HK_DECLINE(NULL);
    if (s0 < 1 || s0 > HK_FFT_MAX_N || s1 < 1 || s1 > HK_FFT_MAX_N) HK_DECLINE(NULL);

    // NumPy's `_raw_fftnd` passes `out` to the first 1D pass, so `s[0] != a.shape[-2]`
    // raises ValueError when `out` is given.
    if (bound[4] != NULL && bound[4] != Py_None && s0 != (size_t)dim0) HK_DECLINE(NULL);
    // NumPy 2.3 and 2.4 ignore `out=` in `ifft2`; leave those calls to NumPy.
    if (is_inverse && !ifft2_honors_out && bound[4] != NULL && bound[4] != Py_None) HK_DECLINE(NULL);

    const bool is_pow2_0 = (s0 & (s0 - 1)) == 0;
    const bool is_pow2_1 = (s1 & (s1 - 1)) == 0;
    const bool use_smooth_0 = !is_pow2_0 && hk_is_smooth_235(s0, HK_FFT_MAX_N);
    const bool use_smooth_1 = !is_pow2_1 && hk_is_smooth_235(s1, HK_FFT_MAX_N);

    if (is_f32_family) {
        if (!is_pow2_0 || !is_pow2_1) HK_DECLINE(NULL);
    } else {
#if defined(__aarch64__)
        if (!is_pow2_0 || !is_pow2_1) HK_DECLINE(NULL);
#else
        if ((!is_pow2_0 && !use_smooth_0) || (!is_pow2_1 && !use_smooth_1)) HK_DECLINE(NULL);
#endif
    }

    double scale_row = 1.0, scale_col = 1.0;
    if (!parse_norm_scale(bound[3], is_inverse, s1, &scale_row) ||
        !parse_norm_scale(bound[3], is_inverse, s0, &scale_col)) {
        HK_DECLINE(NULL);
    }

    size_t outer = 1;
    for (int d = 0; d < ndim - 2; d++) {
        if (!hk_fft_mul_ok(outer, (size_t)PyArray_DIM(a, d), &outer)) HK_DECLINE(NULL);
    }

    const size_t in_rows = (size_t)dim0;
    const size_t in_cols = (size_t)dim1;
    if (s0 < in_rows) {
        const size_t cut_cols = in_cols < s1 ? in_cols : s1;
        const size_t cut_elems = outer * (in_rows - s0) * cut_cols;
        PyThreadState *saved = (cut_elems >= HK_FFT_GIL_MIN_ELEMENTS) ? PyEval_SaveThread() : NULL;
        const bool cut_large = is_f32_family
            ? cut_rows_have_large_f32(PyArray_DATA(a), is_real_in, outer, in_rows, in_cols, s0, s1)
            : cut_rows_have_large_f64(PyArray_DATA(a), is_real_in, outer, in_rows, in_cols, s0, s1);
        if (saved != NULL) PyEval_RestoreThread(saved);
        if (cut_large) HK_DECLINE(NULL);
    }

    const int out_type = is_f64_family ? NPY_CDOUBLE : NPY_CFLOAT;
    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[ndim - 2] = (npy_intp)s0;
    out_shape[ndim - 1] = (npy_intp)s1;

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t copy_rows = in_rows < s0 ? in_rows : s0;
    size_t total_elems = 0;
    if (!hk_fft_mul_ok(outer, s0, &total_elems) || !hk_fft_mul_ok(total_elems, s1, &total_elems)) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    const int64_t direction = is_inverse ? 1 : -1;
    size_t status = 0;
    hk_kernel counter;
    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (is_f32_family) {
        counter = is_inverse ? HK_IFFT2_INEXACT_C64 : HK_FFT2_INEXACT_C64;
        const bool rfft_fast_1 = is_real_in && in_cols >= s1 && s1 >= HK_FFT_RFFT_MIN_N;
        const size_t k_n1 = rfft_fast_1 ? (s1 >> 1) : s1;
        const float _Complex *tw0 = get_c64_pow2_twiddles(s0);
        const float _Complex *tw1 = get_c64_pow2_twiddles(k_n1);
        const float *rtw1 = rfft_fast_1 ? get_c64_pow2_rfft_twiddles(s1) : NULL;
        if (tw0 == NULL || tw1 == NULL || (rfft_fast_1 && rtw1 == NULL)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_row_copy = !rfft_fast_1 && (is_real_in || in_cols < s1);
        size_t ld = 0, row_ld = 0, tmp_elems = 0, tile_r = 0, tile_c = 0, row_work = 0, scratch_elems = 0, work_elems = 0;
        if (!hk_fft_add_ok(s0, 8u, &ld) ||
            !hk_fft_add_ok(s1, 8u, &row_ld) ||
            !hk_fft_mul_ok(s1, ld, &tmp_elems) ||
            !hk_fft_mul_ok(HK_FFT2_TILE_B, row_ld, &tile_r) ||
            !hk_fft_mul_ok(HK_FFT2_TILE_B, ld, &tile_c) ||
            !hk_fft_add_ok(k_n1, need_row_copy ? s1 : 0u, &row_work)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const size_t tile_elems = tile_r > tile_c ? tile_r : tile_c;
        scratch_elems = row_work > s0 ? row_work : s0;
        if (!hk_fft_add_ok(tmp_elems, tile_elems, &work_elems) ||
            !hk_fft_add_ok(work_elems, scratch_elems, &work_elems)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *work = alloc_work_c64(work_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *tmp = work;
        float _Complex *tile = work + tmp_elems;
        float _Complex *scratch = tile + tile_elems;
        float _Complex *row_in_buf = need_row_copy ? (scratch + k_n1) : NULL;

        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_elem_bytes = (size_t)PyArray_ITEMSIZE(a);
        const size_t in_row_bytes = in_cols * in_elem_bytes;
        const size_t in_slice_bytes = in_rows * in_row_bytes;
        float _Complex *out_base = (float _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = s0 * s1;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const char *slice_in = in_base + o * in_slice_bytes;
            float _Complex *slice_out = out_base + o * out_slice_elems;
            for (size_t r0 = 0; r0 < copy_rows && status == 0; r0 += HK_FFT2_TILE_B) {
                const size_t br = (r0 + HK_FFT2_TILE_B < copy_rows) ? HK_FFT2_TILE_B : (copy_rows - r0);
                for (size_t dr = 0; dr < br && status == 0; dr++) {
                    const void *row_raw = slice_in + (r0 + dr) * in_row_bytes;
                    float _Complex *row_dst = tile + dr * row_ld;
                    if (rfft_fast_1) {
                        status = hk_fn_fft_inexact_c64((const float _Complex *)row_raw, tw1, row_dst,
                                                 scratch, k_n1, -1, 1.0f);
                        if (status == 0) {
                            rfft_unpack_f32((float *)row_dst, rtw1, k_n1, (float)scale_row);
                            mirror_real_c2c_f32((float *)row_dst, s1, k_n1, is_inverse);
                        }
                    } else {
                        const float _Complex *rin;
                        if (need_row_copy) {
                            prepare_c64_input(row_raw, is_real_in, in_cols, s1, row_in_buf);
                            rin = row_in_buf;
                        } else {
                            rin = (const float _Complex *)row_raw;
                        }
                        status = hk_fn_fft_inexact_c64(rin, tw1, row_dst, scratch, s1, direction, (float)scale_row);
                    }
                }
                if (status == 0) {
                    transpose_rows_to_ld_c64(tile, br, s1, row_ld, tmp, r0, ld);
                }
            }
            if (status == 0 && s0 > copy_rows) {
                for (size_t c = 0; c < s1; c++) {
                    memset(tmp + c * ld + copy_rows, 0, (s0 - copy_rows) * sizeof(float _Complex));
                }
            }
            for (size_t c0 = 0; c0 < s1 && status == 0; c0 += HK_FFT2_TILE_B) {
                const size_t bc = (c0 + HK_FFT2_TILE_B < s1) ? HK_FFT2_TILE_B : (s1 - c0);
                for (size_t dc = 0; dc < bc && status == 0; dc++) {
                    status = hk_fn_fft_inexact_c64(tmp + (c0 + dc) * ld, tw0, tile + dc * ld,
                                             scratch, s0, direction, (float)scale_col);
                }
                if (status == 0) {
                    transpose_tile_to_out_c64(tile, bc, ld, s0, (hk_any_f32 *)slice_out, s1, c0);
                }
            }
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else {
        counter = is_inverse ? HK_IFFT2_INEXACT_C128 : HK_FFT2_INEXACT_C128;
        const bool use_transpose = !is_pow2_0 || s0 > HK_FFT_COLS_MAX_ROWS ||
                                   (s0 >= HK_FFT2_TRANSPOSE_MIN_ROWS && s1 >= HK_FFT2_TRANSPOSE_MIN_COLS);
        const bool rfft_fast_1 = is_real_in && in_cols >= s1 && s1 >= HK_FFT_RFFT_MIN_N && (s1 & 1u) == 0;
        const size_t k_n1 = rfft_fast_1 ? (s1 >> 1) : s1;
        hk_smooth_entry *tw0_handle = NULL, *tw1_handle = NULL, *rtw1_handle = NULL;
        const double _Complex *tw0 = is_pow2_0 ? get_c128_pow2_twiddles(s0)
                                               : get_smooth_c2c_twiddles(s0, &tw0_handle);
        const bool k_n1_pow2 = (k_n1 & (k_n1 - 1)) == 0;
        const double _Complex *tw1 = k_n1_pow2 ? get_c128_pow2_twiddles(k_n1)
                                               : get_smooth_c2c_twiddles(k_n1, &tw1_handle);
        const double *rtw1 = NULL;
        if (rfft_fast_1) {
            rtw1 = is_pow2_1 ? get_c128_pow2_rfft_twiddles(s1)
                             : get_smooth_rfft_twiddles(s1, &rtw1_handle);
        }
        if (tw0 == NULL || tw1 == NULL || (rfft_fast_1 && rtw1 == NULL)) {
            smooth_release(tw0_handle);
            smooth_release(tw1_handle);
            smooth_release(rtw1_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }

        const bool need_row_copy = !rfft_fast_1 && (is_real_in || in_cols < s1);
        size_t row_work = 0;
        if (!hk_fft_add_ok(k_n1, need_row_copy ? s1 : 0u, &row_work)) {
            smooth_release(tw0_handle);
            smooth_release(tw1_handle);
            smooth_release(rtw1_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }

        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_elem_bytes = (size_t)PyArray_ITEMSIZE(a);
        const size_t in_row_bytes = in_cols * in_elem_bytes;
        const size_t in_slice_bytes = in_rows * in_row_bytes;
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = s0 * s1;

        if (!use_transpose) {
            const size_t cap_cols = s1 < HK_FFT_COLS_SCRATCH_CAP ? s1 : HK_FFT_COLS_SCRATCH_CAP;
            size_t tmp_elems = 0, cols_scratch_elems = 0, work_elems = 0;
            if (!hk_fft_mul_ok(s0, s1, &tmp_elems) ||
                !hk_fft_mul_ok(s0, cap_cols, &cols_scratch_elems) ||
                !hk_fft_add_ok(tmp_elems, cols_scratch_elems, &work_elems) ||
                !hk_fft_add_ok(work_elems, row_work, &work_elems)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *tmp = work;
            double _Complex *cols_scratch = work + tmp_elems;
            double _Complex *row_scratch = cols_scratch + cols_scratch_elems;
            double _Complex *row_in_buf = need_row_copy ? (row_scratch + k_n1) : NULL;

            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const char *slice_in = in_base + o * in_slice_bytes;
                double _Complex *slice_out = out_base + o * out_slice_elems;
                for (size_t r = 0; r < copy_rows && status == 0; r++) {
                    const void *row_raw = slice_in + r * in_row_bytes;
                    double _Complex *row_dst = tmp + r * s1;
                    if (rfft_fast_1) {
                        status = run_1d_c128_step((const double _Complex *)row_raw, tw1, row_dst,
                                                  row_scratch, k_n1, !k_n1_pow2, -1, 1.0);
                        if (status == 0) {
                            rfft_unpack_f64((double *)row_dst, rtw1, k_n1, scale_row);
                            mirror_real_c2c_f64((double *)row_dst, s1, k_n1, is_inverse);
                        }
                    } else {
                        const double _Complex *rin;
                        if (need_row_copy) {
                            prepare_c128_input(row_raw, is_real_in, in_cols, 1, s1, row_in_buf);
                            rin = row_in_buf;
                        } else {
                            rin = (const double _Complex *)row_raw;
                        }
                        status = run_1d_c128_step(rin, tw1, row_dst, row_scratch,
                                                  s1, !k_n1_pow2, direction, scale_row);
                    }
                }
                if (status == 0 && s0 > copy_rows) {
                    memset(tmp + copy_rows * s1, 0, (s0 - copy_rows) * s1 * sizeof(double _Complex));
                }
                if (status == 0) {
                    status = hk_fn_fft_cols_inexact_c128(tmp, tw0, slice_out, cols_scratch,
                                                   s0, s1, direction, scale_col);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        } else {
            size_t ld = 0, row_ld = 0, tmp_elems = 0, tile_r = 0, tile_c = 0, scratch_elems = 0, work_elems = 0;
            if (!hk_fft_add_ok(s0, 4u, &ld) ||
                !hk_fft_add_ok(s1, 4u, &row_ld) ||
                !hk_fft_mul_ok(s1, ld, &tmp_elems) ||
                !hk_fft_mul_ok(HK_FFT2_TILE_B, row_ld, &tile_r) ||
                !hk_fft_mul_ok(HK_FFT2_TILE_B, ld, &tile_c)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            const size_t tile_elems = tile_r > tile_c ? tile_r : tile_c;
            scratch_elems = row_work > s0 ? row_work : s0;
            if (!hk_fft_add_ok(tmp_elems, tile_elems, &work_elems) ||
                !hk_fft_add_ok(work_elems, scratch_elems, &work_elems)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *tmp = work;
            double _Complex *tile = work + tmp_elems;
            double _Complex *scratch = tile + tile_elems;
            double _Complex *row_in_buf = need_row_copy ? (scratch + k_n1) : NULL;

            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const char *slice_in = in_base + o * in_slice_bytes;
                double _Complex *slice_out = out_base + o * out_slice_elems;
                for (size_t r0 = 0; r0 < copy_rows && status == 0; r0 += HK_FFT2_TILE_B) {
                    const size_t br = (r0 + HK_FFT2_TILE_B < copy_rows) ? HK_FFT2_TILE_B : (copy_rows - r0);
                    for (size_t dr = 0; dr < br && status == 0; dr++) {
                        const void *row_raw = slice_in + (r0 + dr) * in_row_bytes;
                        double _Complex *row_dst = tile + dr * row_ld;
                        if (rfft_fast_1) {
                            status = run_1d_c128_step((const double _Complex *)row_raw, tw1, row_dst,
                                                      scratch, k_n1, !k_n1_pow2, -1, 1.0);
                            if (status == 0) {
                                rfft_unpack_f64((double *)row_dst, rtw1, k_n1, scale_row);
                                mirror_real_c2c_f64((double *)row_dst, s1, k_n1, is_inverse);
                            }
                        } else {
                            const double _Complex *rin;
                            if (need_row_copy) {
                                prepare_c128_input(row_raw, is_real_in, in_cols, 1, s1, row_in_buf);
                                rin = row_in_buf;
                            } else {
                                rin = (const double _Complex *)row_raw;
                            }
                            status = run_1d_c128_step(rin, tw1, row_dst, scratch,
                                                      s1, !k_n1_pow2, direction, scale_row);
                        }
                    }
                    if (status == 0) {
                        transpose_rows_to_ld_c128(tile, br, s1, row_ld, tmp, r0, ld);
                    }
                }
                if (status == 0 && s0 > copy_rows) {
                    for (size_t c = 0; c < s1; c++) {
                        memset(tmp + c * ld + copy_rows, 0, (s0 - copy_rows) * sizeof(double _Complex));
                    }
                }
                for (size_t c0 = 0; c0 < s1 && status == 0; c0 += HK_FFT2_TILE_B) {
                    const size_t bc = (c0 + HK_FFT2_TILE_B < s1) ? HK_FFT2_TILE_B : (s1 - c0);
                    for (size_t dc = 0; dc < bc && status == 0; dc++) {
                        status = run_1d_c128_step(tmp + (c0 + dc) * ld, tw0, tile + dc * ld,
                                                  scratch, s0, !is_pow2_0, direction, scale_col);
                    }
                    if (status == 0) {
                        transpose_tile_to_out_c128(tile, bc, ld, s0, (hk_any_f64 *)slice_out, s1, c0);
                    }
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }

        smooth_release(tw0_handle);
        smooth_release(tw1_handle);
        smooth_release(rtw1_handle);
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

static PyObject *try_rfft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "s", "axes", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_f64 = (in_type == NPY_DOUBLE);
    const bool is_f32 = (in_type == NPY_FLOAT);
    if (!is_f64 && !is_f32) HK_DECLINE(NULL);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 2 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    const npy_intp dim0 = PyArray_DIM(a, ndim - 2);
    const npy_intp dim1 = PyArray_DIM(a, ndim - 1);
    size_t s0 = 0, s1 = 0;
    if (!parse_fft2_axes_s(bound[1], bound[2], ndim, dim0, dim1, false, &s0, &s1)) HK_DECLINE(NULL);
    if (s0 < 1 || s0 > HK_FFT_MAX_N || s1 < HK_FFT_RFFT_MIN_N || s1 > HK_FFT_MAX_N || (s1 & 1u) != 0) {
        HK_DECLINE(NULL);
    }
    if (bound[4] != NULL && bound[4] != Py_None && s0 != (size_t)dim0) HK_DECLINE(NULL);

    const size_t half1 = s1 >> 1;
    const size_t out_cols = half1 + 1;
    const bool is_pow2_0 = (s0 & (s0 - 1)) == 0;
    const bool is_pow2_1 = (s1 & (s1 - 1)) == 0;
    const bool use_smooth_0 = !is_pow2_0 && hk_is_smooth_235(s0, HK_FFT_MAX_N);
    const bool use_smooth_1 = !is_pow2_1 && hk_is_smooth_235(half1, HK_FFT_MAX_N);

    if (is_f32) {
        if (!is_pow2_0 || !is_pow2_1) HK_DECLINE(NULL);
    } else {
#if defined(__aarch64__)
        if (!is_pow2_0 || !is_pow2_1) HK_DECLINE(NULL);
#else
        if ((!is_pow2_0 && !use_smooth_0) || (!is_pow2_1 && !use_smooth_1)) HK_DECLINE(NULL);
#endif
    }

    double scale_row = 1.0, scale_col = 1.0;
    if (!parse_norm_scale(bound[3], false, s1, &scale_row) ||
        !parse_norm_scale(bound[3], false, s0, &scale_col)) {
        HK_DECLINE(NULL);
    }

    size_t outer = 1;
    for (int d = 0; d < ndim - 2; d++) {
        if (!hk_fft_mul_ok(outer, (size_t)PyArray_DIM(a, d), &outer)) HK_DECLINE(NULL);
    }

    const size_t in_rows = (size_t)dim0;
    const size_t in_cols = (size_t)dim1;
    if (s0 < in_rows) {
        const size_t cut_cols = in_cols < s1 ? in_cols : s1;
        const size_t cut_elems = outer * (in_rows - s0) * cut_cols;
        PyThreadState *saved = (cut_elems >= HK_FFT_GIL_MIN_ELEMENTS) ? PyEval_SaveThread() : NULL;
        const bool cut_large = is_f32
            ? cut_rows_have_large_f32(PyArray_DATA(a), true, outer, in_rows, in_cols, s0, s1)
            : cut_rows_have_large_f64(PyArray_DATA(a), true, outer, in_rows, in_cols, s0, s1);
        if (saved != NULL) PyEval_RestoreThread(saved);
        if (cut_large) HK_DECLINE(NULL);
    }

    const int out_type = is_f64 ? NPY_CDOUBLE : NPY_CFLOAT;
    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[ndim - 2] = (npy_intp)s0;
    out_shape[ndim - 1] = (npy_intp)out_cols;

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t copy_rows = in_rows < s0 ? in_rows : s0;
    const bool need_pad_1 = (in_cols < s1);
    size_t total_elems = 0;
    if (!hk_fft_mul_ok(outer, s0, &total_elems) || !hk_fft_mul_ok(total_elems, out_cols, &total_elems)) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    size_t status = 0;
    hk_kernel counter;
    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (is_f32) {
        counter = HK_RFFT2_INEXACT_F32;
        const float _Complex *tw0 = get_c64_pow2_twiddles(s0);
        const float _Complex *tw1 = get_c64_pow2_twiddles(half1);
        const float *rtw1 = get_c64_pow2_rfft_twiddles(s1);
        if (tw0 == NULL || tw1 == NULL || rtw1 == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        size_t ld = 0, row_ld = 0, tmp_elems = 0, tile_r = 0, tile_c = 0, row_work = 0, scratch_elems = 0, work_elems = 0;
        if (!hk_fft_add_ok(s0, 8u, &ld) ||
            !hk_fft_add_ok(out_cols, 8u, &row_ld) ||
            !hk_fft_mul_ok(out_cols, ld, &tmp_elems) ||
            !hk_fft_mul_ok(HK_FFT2_TILE_B, row_ld, &tile_r) ||
            !hk_fft_mul_ok(HK_FFT2_TILE_B, ld, &tile_c) ||
            !hk_fft_add_ok(half1, need_pad_1 ? half1 : 0u, &row_work)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const size_t tile_elems = tile_r > tile_c ? tile_r : tile_c;
        scratch_elems = row_work > s0 ? row_work : s0;
        if (!hk_fft_add_ok(tmp_elems, tile_elems, &work_elems) ||
            !hk_fft_add_ok(work_elems, scratch_elems, &work_elems)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *work = alloc_work_c64(work_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *tmp = work;
        float _Complex *tile = work + tmp_elems;
        float _Complex *scratch = tile + tile_elems;
        float *pad_f32 = need_pad_1 ? (float *)(scratch + half1) : NULL;

        const float *in_base = (const float *)PyArray_DATA(a);
        const size_t in_slice_f = in_rows * in_cols;
        float _Complex *out_base = (float _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = s0 * out_cols;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const float *slice_in = in_base + o * in_slice_f;
            float _Complex *slice_out = out_base + o * out_slice_elems;
            for (size_t r0 = 0; r0 < copy_rows && status == 0; r0 += HK_FFT2_TILE_B) {
                const size_t br = (r0 + HK_FFT2_TILE_B < copy_rows) ? HK_FFT2_TILE_B : (copy_rows - r0);
                for (size_t dr = 0; dr < br && status == 0; dr++) {
                    const float *row_raw = slice_in + (r0 + dr) * in_cols;
                    const float _Complex *z_in;
                    if (need_pad_1) {
                        memcpy(pad_f32, row_raw, in_cols * sizeof(float));
                        memset(pad_f32 + in_cols, 0, (s1 - in_cols) * sizeof(float));
                        z_in = (const float _Complex *)pad_f32;
                    } else {
                        z_in = (const float _Complex *)row_raw;
                    }
                    float _Complex *row_dst = tile + dr * row_ld;
                    status = hk_fn_fft_inexact_c64(z_in, tw1, row_dst, scratch, half1, -1, 1.0f);
                    if (status == 0) rfft_unpack_f32((float *)row_dst, rtw1, half1, (float)scale_row);
                }
                if (status == 0) {
                    transpose_rows_to_ld_c64(tile, br, out_cols, row_ld, tmp, r0, ld);
                }
            }
            if (status == 0 && s0 > copy_rows) {
                for (size_t c = 0; c < out_cols; c++) {
                    memset(tmp + c * ld + copy_rows, 0, (s0 - copy_rows) * sizeof(float _Complex));
                }
            }
            for (size_t c0 = 0; c0 < out_cols && status == 0; c0 += HK_FFT2_TILE_B) {
                const size_t bc = (c0 + HK_FFT2_TILE_B < out_cols) ? HK_FFT2_TILE_B : (out_cols - c0);
                for (size_t dc = 0; dc < bc && status == 0; dc++) {
                    status = hk_fn_fft_inexact_c64(tmp + (c0 + dc) * ld, tw0, tile + dc * ld,
                                             scratch, s0, -1, (float)scale_col);
                }
                if (status == 0) {
                    transpose_tile_to_out_c64(tile, bc, ld, s0, (hk_any_f32 *)slice_out, out_cols, c0);
                }
            }
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else {
        counter = HK_RFFT2_INEXACT_F64;
        const bool use_transpose = !is_pow2_0 || s0 > HK_FFT_COLS_MAX_ROWS ||
                                   (s0 >= HK_FFT2_TRANSPOSE_MIN_ROWS && out_cols >= HK_FFT2_TRANSPOSE_MIN_COLS);
        hk_smooth_entry *tw0_handle = NULL, *tw1_handle = NULL, *rtw1_handle = NULL;
        const double _Complex *tw0 = is_pow2_0 ? get_c128_pow2_twiddles(s0)
                                               : get_smooth_c2c_twiddles(s0, &tw0_handle);
        const double _Complex *tw1 = is_pow2_1 ? get_c128_pow2_twiddles(half1)
                                               : get_smooth_c2c_twiddles(half1, &tw1_handle);
        const double *rtw1 = is_pow2_1 ? get_c128_pow2_rfft_twiddles(s1)
                                       : get_smooth_rfft_twiddles(s1, &rtw1_handle);
        if (tw0 == NULL || tw1 == NULL || rtw1 == NULL) {
            smooth_release(tw0_handle);
            smooth_release(tw1_handle);
            smooth_release(rtw1_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }

        size_t row_work = 0;
        if (!hk_fft_add_ok(half1, need_pad_1 ? half1 : 0u, &row_work)) {
            smooth_release(tw0_handle);
            smooth_release(tw1_handle);
            smooth_release(rtw1_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }

        const double *in_base = (const double *)PyArray_DATA(a);
        const size_t in_slice_d = in_rows * in_cols;
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = s0 * out_cols;

        if (!use_transpose) {
            const size_t cap_cols = out_cols < HK_FFT_COLS_SCRATCH_CAP ? out_cols : HK_FFT_COLS_SCRATCH_CAP;
            size_t tmp_elems = 0, cols_scratch_elems = 0, work_elems = 0;
            if (!hk_fft_mul_ok(s0, out_cols, &tmp_elems) ||
                !hk_fft_mul_ok(s0, cap_cols, &cols_scratch_elems) ||
                !hk_fft_add_ok(tmp_elems, cols_scratch_elems, &work_elems) ||
                !hk_fft_add_ok(work_elems, row_work, &work_elems)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *tmp = work;
            double _Complex *cols_scratch = work + tmp_elems;
            double _Complex *row_scratch = cols_scratch + cols_scratch_elems;
            double *pad_f64 = need_pad_1 ? (double *)(row_scratch + half1) : NULL;

            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double *slice_in = in_base + o * in_slice_d;
                double _Complex *slice_out = out_base + o * out_slice_elems;
                for (size_t r = 0; r < copy_rows && status == 0; r++) {
                    const double *row_raw = slice_in + r * in_cols;
                    const double _Complex *z_in;
                    if (need_pad_1) {
                        memcpy(pad_f64, row_raw, in_cols * sizeof(double));
                        memset(pad_f64 + in_cols, 0, (s1 - in_cols) * sizeof(double));
                        z_in = (const double _Complex *)pad_f64;
                    } else {
                        z_in = (const double _Complex *)row_raw;
                    }
                    double _Complex *row_dst = tmp + r * out_cols;
                    status = run_1d_c128_step(z_in, tw1, row_dst, row_scratch,
                                              half1, !is_pow2_1, -1, 1.0);
                    if (status == 0) rfft_unpack_f64((double *)row_dst, rtw1, half1, scale_row);
                }
                if (status == 0 && s0 > copy_rows) {
                    memset(tmp + copy_rows * out_cols, 0,
                           (s0 - copy_rows) * out_cols * sizeof(double _Complex));
                }
                if (status == 0) {
                    status = hk_fn_fft_cols_inexact_c128(tmp, tw0, slice_out, cols_scratch,
                                                   s0, out_cols, -1, scale_col);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        } else {
            size_t ld = 0, row_ld = 0, tmp_elems = 0, tile_r = 0, tile_c = 0, scratch_elems = 0, work_elems = 0;
            if (!hk_fft_add_ok(s0, 4u, &ld) ||
                !hk_fft_add_ok(out_cols, 4u, &row_ld) ||
                !hk_fft_mul_ok(out_cols, ld, &tmp_elems) ||
                !hk_fft_mul_ok(HK_FFT2_TILE_B, row_ld, &tile_r) ||
                !hk_fft_mul_ok(HK_FFT2_TILE_B, ld, &tile_c)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            const size_t tile_elems = tile_r > tile_c ? tile_r : tile_c;
            scratch_elems = row_work > s0 ? row_work : s0;
            if (!hk_fft_add_ok(tmp_elems, tile_elems, &work_elems) ||
                !hk_fft_add_ok(work_elems, scratch_elems, &work_elems)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *tmp = work;
            double _Complex *tile = work + tmp_elems;
            double _Complex *scratch = tile + tile_elems;
            double *pad_f64 = need_pad_1 ? (double *)(scratch + half1) : NULL;

            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double *slice_in = in_base + o * in_slice_d;
                double _Complex *slice_out = out_base + o * out_slice_elems;
                for (size_t r0 = 0; r0 < copy_rows && status == 0; r0 += HK_FFT2_TILE_B) {
                    const size_t br = (r0 + HK_FFT2_TILE_B < copy_rows) ? HK_FFT2_TILE_B : (copy_rows - r0);
                    for (size_t dr = 0; dr < br && status == 0; dr++) {
                        const double *row_raw = slice_in + (r0 + dr) * in_cols;
                        const double _Complex *z_in;
                        if (need_pad_1) {
                            memcpy(pad_f64, row_raw, in_cols * sizeof(double));
                            memset(pad_f64 + in_cols, 0, (s1 - in_cols) * sizeof(double));
                            z_in = (const double _Complex *)pad_f64;
                        } else {
                            z_in = (const double _Complex *)row_raw;
                        }
                        double _Complex *row_dst = tile + dr * row_ld;
                        status = run_1d_c128_step(z_in, tw1, row_dst, scratch,
                                                  half1, !is_pow2_1, -1, 1.0);
                        if (status == 0) rfft_unpack_f64((double *)row_dst, rtw1, half1, scale_row);
                    }
                    if (status == 0) {
                        transpose_rows_to_ld_c128(tile, br, out_cols, row_ld, tmp, r0, ld);
                    }
                }
                if (status == 0 && s0 > copy_rows) {
                    for (size_t c = 0; c < out_cols; c++) {
                        memset(tmp + c * ld + copy_rows, 0, (s0 - copy_rows) * sizeof(double _Complex));
                    }
                }
                for (size_t c0 = 0; c0 < out_cols && status == 0; c0 += HK_FFT2_TILE_B) {
                    const size_t bc = (c0 + HK_FFT2_TILE_B < out_cols) ? HK_FFT2_TILE_B : (out_cols - c0);
                    for (size_t dc = 0; dc < bc && status == 0; dc++) {
                        status = run_1d_c128_step(tmp + (c0 + dc) * ld, tw0, tile + dc * ld,
                                                  scratch, s0, !is_pow2_0, -1, scale_col);
                    }
                    if (status == 0) {
                        transpose_tile_to_out_c128(tile, bc, ld, s0, (hk_any_f64 *)slice_out, out_cols, c0);
                    }
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }

        smooth_release(tw0_handle);
        smooth_release(tw1_handle);
        smooth_release(rtw1_handle);
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

static PyObject *try_irfft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "s", "axes", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_c128 = (in_type == NPY_CDOUBLE);
    const bool is_c64 = (in_type == NPY_CFLOAT);
    if (!is_c128 && !is_c64) HK_DECLINE(NULL);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 2 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    const npy_intp dim0 = PyArray_DIM(a, ndim - 2);
    const npy_intp dim1 = PyArray_DIM(a, ndim - 1);
    size_t s0 = 0, s1 = 0;
    if (!parse_fft2_axes_s(bound[1], bound[2], ndim, dim0, dim1, true, &s0, &s1)) HK_DECLINE(NULL);
    if (s0 < 1 || s0 > HK_FFT_MAX_N || s1 < HK_FFT_RFFT_MIN_N || s1 > HK_FFT_MAX_N || (s1 & 1u) != 0) {
        HK_DECLINE(NULL);
    }
    // NumPy 2.3 and 2.4 ignore `out=` in `irfft2`; leave those calls to NumPy.
    if (!irfft2_honors_out && bound[4] != NULL && bound[4] != Py_None) HK_DECLINE(NULL);

    const size_t half1 = s1 >> 1;
    const size_t need_cols = half1 + 1;
    const bool is_pow2_0 = (s0 & (s0 - 1)) == 0;
    const bool is_pow2_1 = (s1 & (s1 - 1)) == 0;
    const bool use_smooth_0 = !is_pow2_0 && hk_is_smooth_235(s0, HK_FFT_MAX_N);
    const bool use_smooth_1 = !is_pow2_1 && hk_is_smooth_235(half1, HK_FFT_MAX_N);

    if (is_c64) {
        if (!is_pow2_0 || !is_pow2_1) HK_DECLINE(NULL);
    } else {
#if defined(__aarch64__)
        if (!is_pow2_0 || !is_pow2_1) HK_DECLINE(NULL);
#else
        if ((!is_pow2_0 && !use_smooth_0) || (!is_pow2_1 && !use_smooth_1)) HK_DECLINE(NULL);
#endif
    }

    double scale_row = 1.0, scale_col = 1.0;
    if (!parse_norm_scale(bound[3], true, s1, &scale_row) ||
        !parse_norm_scale(bound[3], true, s0, &scale_col)) {
        HK_DECLINE(NULL);
    }

    size_t outer = 1;
    for (int d = 0; d < ndim - 2; d++) {
        if (!hk_fft_mul_ok(outer, (size_t)PyArray_DIM(a, d), &outer)) HK_DECLINE(NULL);
    }

    const size_t in_rows = (size_t)dim0;
    const size_t in_cols = (size_t)dim1;
    if (need_cols < in_cols) {
        const size_t cut_rows = in_rows < s0 ? in_rows : s0;
        const size_t cut_elems = outer * cut_rows * (in_cols - need_cols);
        PyThreadState *saved = (cut_elems >= HK_FFT_GIL_MIN_ELEMENTS) ? PyEval_SaveThread() : NULL;
        const bool cut_large = is_c64
            ? cut_cols_have_large_c64(PyArray_DATA(a), outer, in_rows, in_cols, s0, need_cols)
            : cut_cols_have_large_c128(PyArray_DATA(a), outer, in_rows, in_cols, s0, need_cols);
        if (saved != NULL) PyEval_RestoreThread(saved);
        if (cut_large) HK_DECLINE(NULL);
    }

    const int out_type = is_c128 ? NPY_DOUBLE : NPY_FLOAT;
    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[ndim - 2] = (npy_intp)s0;
    out_shape[ndim - 1] = (npy_intp)s1;

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t copy_cols = in_cols < need_cols ? in_cols : need_cols;
    size_t total_elems = 0;
    if (!hk_fft_mul_ok(outer, s0, &total_elems) || !hk_fft_mul_ok(total_elems, need_cols, &total_elems)) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    size_t status = 0;
    hk_kernel counter;
    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (is_c64) {
        counter = HK_IRFFT2_INEXACT_C64;
        const float _Complex *tw0 = get_c64_pow2_twiddles(s0);
        const float _Complex *tw1 = get_c64_pow2_twiddles(half1);
        const float *rtw1 = get_c64_pow2_rfft_twiddles(s1);
        if (tw0 == NULL || tw1 == NULL || rtw1 == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        size_t col_ld = 0, tmp_elems = 0, tile_elems = 0, scratch_elems = 0, work_elems = 0;
        if (!hk_fft_add_ok(s0, 8u, &col_ld) ||
            !hk_fft_mul_ok(s0, need_cols, &tmp_elems) ||
            !hk_fft_mul_ok(HK_FFT2_TILE_B, col_ld, &tile_elems)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        scratch_elems = s1 > s0 ? s1 : s0;
        if (!hk_fft_add_ok(tmp_elems, tile_elems, &work_elems) ||
            !hk_fft_add_ok(work_elems, tile_elems, &work_elems) ||
            !hk_fft_add_ok(work_elems, scratch_elems, &work_elems)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *work = alloc_work_c64(work_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *tmp = work;
        float _Complex *col_in = work + tmp_elems;
        float _Complex *col_out = col_in + tile_elems;
        float _Complex *scratch = col_out + tile_elems;

        const float _Complex *in_base = (const float _Complex *)PyArray_DATA(a);
        const size_t in_slice_elems = in_rows * in_cols;
        float *out_base = (float *)PyArray_DATA(out);
        const size_t out_slice_f = s0 * s1;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const float _Complex *slice_in = in_base + o * in_slice_elems;
            float *slice_out = out_base + o * out_slice_f;
            for (size_t c0 = 0; c0 < copy_cols && status == 0; c0 += HK_FFT2_TILE_B) {
                const size_t bc = (c0 + HK_FFT2_TILE_B < copy_cols) ? HK_FFT2_TILE_B : (copy_cols - c0);
                gather_cols_c64((const hk_any_f32 *)slice_in, in_rows, in_cols, c0, bc, s0, col_in, col_ld);
                for (size_t dc = 0; dc < bc && status == 0; dc++) {
                    status = hk_fn_fft_inexact_c64(col_in + dc * col_ld, tw0, col_out + dc * col_ld,
                                             scratch, s0, 1, (float)scale_col);
                }
                if (status == 0) {
                    scatter_cols_c64(col_out, col_ld, bc, s0, tmp, need_cols, c0);
                }
            }
            if (status == 0 && need_cols > copy_cols) {
                for (size_t r = 0; r < s0; r++) {
                    memset(tmp + r * need_cols + copy_cols, 0,
                           (need_cols - copy_cols) * sizeof(float _Complex));
                }
            }
            float _Complex *pack_buf = scratch;
            float _Complex *row_scratch = scratch + half1;
            for (size_t r = 0; r < s0 && status == 0; r++) {
                if (!irfft_pack_f32((const float *)(tmp + r * need_cols), (float *)pack_buf, rtw1, half1)) {
                    status = HK_KERNEL_DECLINED;
                    break;
                }
                status = hk_fn_fft_inexact_c64(pack_buf, tw1, (float _Complex *)(slice_out + r * s1),
                                         row_scratch, half1, 1, (float)(scale_row * 2.0));
            }
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else {
        counter = HK_IRFFT2_INEXACT_C128;
        const bool use_transpose = !is_pow2_0 || s0 > HK_FFT_COLS_MAX_ROWS ||
                                   (s0 >= HK_FFT2_TRANSPOSE_MIN_ROWS && need_cols >= HK_FFT2_TRANSPOSE_MIN_COLS);
        hk_smooth_entry *tw0_handle = NULL, *tw1_handle = NULL, *rtw1_handle = NULL;
        const double _Complex *tw0 = is_pow2_0 ? get_c128_pow2_twiddles(s0)
                                               : get_smooth_c2c_twiddles(s0, &tw0_handle);
        const double _Complex *tw1 = is_pow2_1 ? get_c128_pow2_twiddles(half1)
                                               : get_smooth_c2c_twiddles(half1, &tw1_handle);
        const double *rtw1 = is_pow2_1 ? get_c128_pow2_rfft_twiddles(s1)
                                       : get_smooth_rfft_twiddles(s1, &rtw1_handle);
        if (tw0 == NULL || tw1 == NULL || rtw1 == NULL) {
            smooth_release(tw0_handle);
            smooth_release(tw1_handle);
            smooth_release(rtw1_handle);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }

        const double _Complex *in_base = (const double _Complex *)PyArray_DATA(a);
        const size_t in_slice_elems = in_rows * in_cols;
        double *out_base = (double *)PyArray_DATA(out);
        const size_t out_slice_d = s0 * s1;

        if (!use_transpose) {
            const size_t cap_cols = need_cols < HK_FFT_COLS_SCRATCH_CAP ? need_cols : HK_FFT_COLS_SCRATCH_CAP;
            const bool need_in_buf = (in_rows < s0 || in_cols != need_cols);
            size_t tmp_elems = 0, cols_scratch_elems = 0, work_elems = 0;
            if (!hk_fft_mul_ok(s0, need_cols, &tmp_elems) ||
                !hk_fft_mul_ok(s0, cap_cols, &cols_scratch_elems) ||
                !hk_fft_add_ok(tmp_elems, cols_scratch_elems, &work_elems) ||
                !hk_fft_add_ok(work_elems, s1, &work_elems)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            if (need_in_buf) {
                if (!hk_fft_add_ok(work_elems, tmp_elems, &work_elems)) {
                    smooth_release(tw0_handle);
                    smooth_release(tw1_handle);
                    smooth_release(rtw1_handle);
                    Py_DECREF(out);
                    HK_DECLINE(NULL);
                }
            }
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *tmp = work;
            double _Complex *cols_scratch = work + tmp_elems;
            double _Complex *pack_buf = cols_scratch + cols_scratch_elems;
            double _Complex *row_scratch = pack_buf + half1;
            double _Complex *in_buf = need_in_buf ? (pack_buf + s1) : NULL;

            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double _Complex *slice_in = in_base + o * in_slice_elems;
                double *slice_out = out_base + o * out_slice_d;
                const double _Complex *pass1_in;
                if (need_in_buf) {
                    copy_pad_2d_c128((const hk_any_f64 *)slice_in, in_rows, in_cols, s0, need_cols, in_buf);
                    pass1_in = in_buf;
                } else {
                    pass1_in = slice_in;
                }
                status = hk_fn_fft_cols_inexact_c128(pass1_in, tw0, tmp, cols_scratch,
                                               s0, need_cols, 1, scale_col);
                for (size_t r = 0; r < s0 && status == 0; r++) {
                    if (!irfft_pack_f64((const double *)(tmp + r * need_cols), (double *)pack_buf, rtw1, half1)) {
                        status = HK_KERNEL_DECLINED;
                        break;
                    }
                    status = run_1d_c128_step(pack_buf, tw1, (double _Complex *)(slice_out + r * s1),
                                              row_scratch, half1, !is_pow2_1, 1, scale_row * 2.0);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        } else {
            size_t col_ld = 0, tmp_elems = 0, tile_elems = 0, scratch_elems = 0, work_elems = 0;
            if (!hk_fft_add_ok(s0, 4u, &col_ld) ||
                !hk_fft_mul_ok(s0, need_cols, &tmp_elems) ||
                !hk_fft_mul_ok(HK_FFT2_TILE_B, col_ld, &tile_elems)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            scratch_elems = s1 > s0 ? s1 : s0;
            if (!hk_fft_add_ok(tmp_elems, tile_elems, &work_elems) ||
                !hk_fft_add_ok(work_elems, tile_elems, &work_elems) ||
                !hk_fft_add_ok(work_elems, scratch_elems, &work_elems)) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *work = alloc_work_c128(work_elems, stack_buf);
            if (work == NULL) {
                smooth_release(tw0_handle);
                smooth_release(tw1_handle);
                smooth_release(rtw1_handle);
                Py_DECREF(out);
                HK_DECLINE(NULL);
            }
            double _Complex *tmp = work;
            double _Complex *col_in = work + tmp_elems;
            double _Complex *col_out = col_in + tile_elems;
            double _Complex *scratch = col_out + tile_elems;

            PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
            for (size_t o = 0; o < outer && status == 0; o++) {
                const double _Complex *slice_in = in_base + o * in_slice_elems;
                double *slice_out = out_base + o * out_slice_d;
                for (size_t c0 = 0; c0 < copy_cols && status == 0; c0 += HK_FFT2_TILE_B) {
                    const size_t bc = (c0 + HK_FFT2_TILE_B < copy_cols) ? HK_FFT2_TILE_B : (copy_cols - c0);
                    gather_cols_c128((const hk_any_f64 *)slice_in, in_rows, in_cols, c0, bc, s0, col_in, col_ld);
                    for (size_t dc = 0; dc < bc && status == 0; dc++) {
                        status = run_1d_c128_step(col_in + dc * col_ld, tw0, col_out + dc * col_ld,
                                                  scratch, s0, !is_pow2_0, 1, scale_col);
                    }
                    if (status == 0) {
                        scatter_cols_c128(col_out, col_ld, bc, s0, tmp, need_cols, c0);
                    }
                }
                if (status == 0 && need_cols > copy_cols) {
                    for (size_t r = 0; r < s0; r++) {
                        memset(tmp + r * need_cols + copy_cols, 0,
                               (need_cols - copy_cols) * sizeof(double _Complex));
                    }
                }
                double _Complex *pack_buf = scratch;
                double _Complex *row_scratch = scratch + half1;
                for (size_t r = 0; r < s0 && status == 0; r++) {
                    if (!irfft_pack_f64((const double *)(tmp + r * need_cols), (double *)pack_buf, rtw1, half1)) {
                        status = HK_KERNEL_DECLINED;
                        break;
                    }
                    status = run_1d_c128_step(pack_buf, tw1, (double _Complex *)(slice_out + r * s1),
                                              row_scratch, half1, !is_pow2_1, 1, scale_row * 2.0);
                }
            }
            if (saved != NULL) PyEval_RestoreThread(saved);
        }

        smooth_release(tw0_handle);
        smooth_release(tw1_handle);
        smooth_release(rtw1_handle);
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

// ---- Entry points called by hook_function.c -------------------------------

PyObject *hk_try_fft_fft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_c2c(args, nargs, kwnames, false);
}

PyObject *hk_try_fft_ifft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_c2c(args, nargs, kwnames, true);
}

PyObject *hk_try_fft_rfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_rfft(args, nargs, kwnames);
}

PyObject *hk_try_fft_irfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_irfft(args, nargs, kwnames);
}

PyObject *hk_try_fft_fft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_fft2_c2c(args, nargs, kwnames, false);
}

PyObject *hk_try_fft_ifft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_fft2_c2c(args, nargs, kwnames, true);
}

PyObject *hk_try_fft_rfft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_rfft2(args, nargs, kwnames);
}

PyObject *hk_try_fft_irfft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_irfft2(args, nargs, kwnames);
}
