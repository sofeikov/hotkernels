/* Shared persistent POSIX worker thread pool C API and hardware FP flag helpers.
 *
 * Exported as a PyCapsule by `hotkernels._pool` at attribute `_C_API` so both
 * `hotkernels._binding` (eager kernels) and `hotkernels._fused` (lazy/replay
 * fused kernels) share one set of idle-at-0%-CPU worker threads without duplicate
 * pools or cross-extension link dependencies.
 */
#ifndef HOTKERNELS_POOL_H
#define HOTKERNELS_POOL_H

#include <fenv.h>
#include <stdint.h>

/* Maximum number of participating threads (calling thread tid=0 plus workers). */
#define HK_POOL_MAX_THREADS 32
/* Spin iterations before a worker or the main thread parks on its condition variable. */
#define HK_POOL_SPIN_ITERS 4000
/* ABI version of hk_pool_api. */
#define HK_POOL_API_VERSION 2
/* What `try_dispatch_nogil` returns when it ran nothing. */
#define HK_POOL_BUSY 1
/* Fully qualified capsule name passed to PyCapsule_Import(). */
#define HK_POOL_CAPSULE_NAME "hotkernels._pool._C_API"

/* Worker callback executed by main thread (tid == 0) and workers (1 <= tid < n_threads). */
typedef void (*hk_pool_job_fn)(int tid, int n_threads, void *ctx);

/* C API table published by `hotkernels._pool._C_API`. */
typedef struct {
    int version;
    int max_threads;
    /* Dispatch `fn(tid, actual_threads, ctx)` across up to `n_threads` threads.
     * Caller MUST NOT hold the Python GIL. OR-reduces reported hardware FP flags
     * from all participating threads into `*out_hw` when `out_hw != NULL`.
     * Returns 0 on success or -1 if any thread called `set_error()`. */
    int (*dispatch_nogil)(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw);
    /* Record an error for the currently executing job. Safe to call from workers. */
    void (*set_error)(void);
    /* As `dispatch_nogil`, but when another caller has the pool it returns
     * HK_POOL_BUSY at once, without running `fn`, instead of waiting for it. */
    int (*try_dispatch_nogil)(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw);
} hk_pool_api;

/* Pause hint used in spin-wait loops. */
static inline void hk_pool_spin_pause(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" : : : "memory");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause" : : : "memory");
#else
    /* No arch-specific pause hint. */
#endif
}

/* Inline hardware floating-point status register helpers.
 * Reported bits match NumPy's four tracked exceptions:
 *   INVALID, DIVBYZERO, OVERFLOW, UNDERFLOW. */
#define HK_FP_REPORTED (FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW)

#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
/* ARM64 FPSR cumulative bits: IOC(0)=INVALID, DZC(1)=DIVBYZERO, OFC(2)=OVERFLOW, UFC(3)=UNDERFLOW. */
#define HK_HW_REPORTED 0x0fU

static inline void hk_hw_flags_clear(void) {
    __asm__ __volatile__("msr fpsr, %0" : : "r"((uint64_t)0) : "memory");
}

static inline unsigned int hk_hw_flags_read(void) {
    uint64_t status;
    __asm__ __volatile__("mrs %0, fpsr" : "=r"(status) : : "memory");
    return (unsigned int)(status & HK_HW_REPORTED);
}

static inline void hk_hw_flags_raise(unsigned int hw) {
    if (hw == 0) return;
    uint64_t status;
    __asm__ __volatile__("mrs %0, fpsr" : "=r"(status) : : "memory");
    uint64_t next = status | (uint64_t)(hw & HK_HW_REPORTED);
    if (next != status) {
        __asm__ __volatile__("msr fpsr, %0" : : "r"(next) : "memory");
    }
}

static inline unsigned int hk_hw_flags_mask(int fe_mask) {
    unsigned int hw = 0;
    if (fe_mask & FE_INVALID) hw |= 0x01U;
    if (fe_mask & FE_DIVBYZERO) hw |= 0x02U;
    if (fe_mask & FE_OVERFLOW) hw |= 0x04U;
    if (fe_mask & FE_UNDERFLOW) hw |= 0x08U;
    return hw;
}

static inline int hk_hw_flags_to_fe(unsigned int hw) {
    int fe = 0;
    if (hw & 0x01U) fe |= FE_INVALID;
    if (hw & 0x02U) fe |= FE_DIVBYZERO;
    if (hw & 0x04U) fe |= FE_OVERFLOW;
    if (hw & 0x08U) fe |= FE_UNDERFLOW;
    return fe;
}
#elif defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
/* x86-64 MXCSR sticky bits: IE(0)=INVALID, ZE(2)=DIVBYZERO, OE(3)=OVERFLOW, UE(4)=UNDERFLOW; all sticky=0x3f. */
#define HK_HW_REPORTED 0x1dU
#define HK_MXCSR_STICKY 0x3fU

static inline void hk_hw_flags_clear(void) {
    unsigned int mxcsr;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr));
    if (mxcsr & HK_MXCSR_STICKY) {
        mxcsr &= ~HK_MXCSR_STICKY;
        __asm__ __volatile__("ldmxcsr %0" : : "m"(mxcsr) : "memory");
    }
}

static inline unsigned int hk_hw_flags_read(void) {
    unsigned int mxcsr;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr));
    return mxcsr & HK_HW_REPORTED;
}

static inline void hk_hw_flags_raise(unsigned int hw) {
    if (hw == 0) return;
    unsigned int mxcsr;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr));
    unsigned int next = mxcsr | (hw & HK_HW_REPORTED);
    if (next != mxcsr) {
        __asm__ __volatile__("ldmxcsr %0" : : "m"(next) : "memory");
    }
}

static inline unsigned int hk_hw_flags_mask(int fe_mask) {
    unsigned int hw = 0;
    if (fe_mask & FE_INVALID) hw |= 0x01U;
    if (fe_mask & FE_DIVBYZERO) hw |= 0x04U;
    if (fe_mask & FE_OVERFLOW) hw |= 0x08U;
    if (fe_mask & FE_UNDERFLOW) hw |= 0x10U;
    return hw;
}

static inline int hk_hw_flags_to_fe(unsigned int hw) {
    int fe = 0;
    if (hw & 0x01U) fe |= FE_INVALID;
    if (hw & 0x04U) fe |= FE_DIVBYZERO;
    if (hw & 0x08U) fe |= FE_OVERFLOW;
    if (hw & 0x10U) fe |= FE_UNDERFLOW;
    return fe;
}
#else
static inline void hk_hw_flags_clear(void) {
    feclearexcept(FE_ALL_EXCEPT);
}

static inline unsigned int hk_hw_flags_read(void) {
    return (unsigned int)fetestexcept(HK_FP_REPORTED);
}

static inline void hk_hw_flags_raise(unsigned int hw) {
    int fe = (int)(hw & HK_FP_REPORTED);
    if (fe != 0) feraiseexcept(fe);
}

static inline unsigned int hk_hw_flags_mask(int fe_mask) {
    return (unsigned int)(fe_mask & HK_FP_REPORTED);
}

static inline int hk_hw_flags_to_fe(unsigned int hw) {
    return (int)(hw & HK_FP_REPORTED);
}
#endif

#endif /* HOTKERNELS_POOL_H */
