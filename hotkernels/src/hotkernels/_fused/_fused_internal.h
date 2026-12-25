/* Internal declarations shared across `_fused.c` and `_temporal.c`.
 *
 * Exposes `compiled_program`, `program_step`, `fused_kernel`, `call_kernel_step`,
 * and C helpers without including `_fused_kernels.h` (which defines the static
 * `KERNELS[]` array for `_fused.c` only).
 */
#ifndef HOTKERNELS_FUSED_INTERNAL_H
#define HOTKERNELS_FUSED_INTERNAL_H

#ifndef NPY_NO_DEPRECATED_API
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#endif

#include <Python.h>
#include <stdint.h>
#include <numpy/ndarraytypes.h>
#include "hk_pool.h"

/* The most dimensions an expression may have here. More are declined. */
#define MOST_DIMENSIONS 8
/* A kernel takes its pointers and its length in integer registers and its
 * numbers in floating-point ones. Both ARM64 and x86-64 pass eight of each
 * kind in registers or, for integers past the sixth on x86-64, on the stack
 * in order, so one call with eight of each reaches any kernel: the kernel
 * reads the ones it has and the rest are ignored. */
#define MOST_INTEGERS 8
#define MOST_NUMBERS 8
/* A program: the most steps, the most arrays and the most numbers it reads, and the most buffers it keeps. */
#define MOST_STEPS 512
#define MOST_OPERANDS 128
#define MOST_BUFFERS 64
/* Where a program's last step writes: the program's result, not a buffer. */
#define RESULT (-1)
/* Maximum element chunk length for spanned multi-row execution in `fused_exec_tile_program`. */
#define FUSED_TILE_SPAN_BLOCK 1024

typedef void (*elementwise_kernel)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                                   double, double, double, double, double, double, double, double);
typedef void (*elementwise_kernel_f32)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                                       float, float, float, float, float, float, float, float);

/* One row of the table: a kernel and how many arrays and numbers it reads. */
typedef struct {
    const char *name;
    void (*function)(void);
    int vectors;
    int scalars;
    int reduces;    /* 1 for a kernel that returns one number, 0 for one that fills `out`. */
    int is_f32;     /* 1 for float32 kernels (16-elem block, float scalars), 0 for float64 (8-elem block, double scalars). */
    int is_inexact; /* 1 for clean-room inexact math steps gated by `g_inexact_enabled`. */
} fused_kernel;

static inline void
call_kernel_step(const fused_kernel *kernel, const uintptr_t *integers, const double *values)
{
    if (kernel->is_f32) {
        ((elementwise_kernel_f32)kernel->function)(
            integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6], integers[7],
            (float)values[0], (float)values[1], (float)values[2], (float)values[3],
            (float)values[4], (float)values[5], (float)values[6], (float)values[7]);
    } else {
        ((elementwise_kernel)kernel->function)(
            integers[0], integers[1], integers[2], integers[3], integers[4], integers[5], integers[6], integers[7],
            values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]);
    }
}

/* One operand as the walk sees it: where it is now, and how far it moves per step along each dimension. */
typedef struct {
    char *data;
    npy_intp strides[MOST_DIMENSIONS];
    int is_array; /* 0 for a number, whose value is in `number`. */
    double number;
    /* 1 for an array a kernel cannot read where it lies: along the innermost dimension it steps over elements
     * (a column of a grid). A program gathers it into a block first; `elementwise` declines it. */
    int stepped;
} operand;

/* One step of a program: a kernel, where it reads and where it writes. */
typedef struct {
    const fused_kernel *kernel;
    /* Where each array the kernel reads is: an operand's place, or MOST_OPERANDS and up for a block's buffer. */
    int reads[MOST_INTEGERS];
    /* The buffer the result goes to, counted like `reads`; or RESULT for the program's own result. */
    int writes;
    /* Which of the program's numbers each number of the kernel is. */
    int numbers[MOST_NUMBERS];
} program_step;

/* Persistent scratch buffer and layout cache for a `compiled_program`. */
typedef struct {
    int valid;
    npy_intp block;
    int dimensions;
    npy_intp out_shape[MOST_DIMENSIONS];
    npy_intp out_strides[MOST_DIMENSIONS];
    int op_is_array[2 * MOST_OPERANDS + 1];
    int op_ndim[2 * MOST_OPERANDS + 1];
    npy_intp op_shape[2 * MOST_OPERANDS + 1][MOST_DIMENSIONS];
    npy_intp op_strides[2 * MOST_OPERANDS + 1][MOST_DIMENSIONS];
    int order[MOST_DIMENSIONS];
    npy_intp walk_shape[MOST_DIMENSIONS];
    int sorted;
    int orig_dimensions;
    int orig_order[MOST_DIMENSIONS];
    int squeezed;
    int kept_count;
    int kept_axes[MOST_DIMENSIONS];
    operand template_reads[2 * MOST_OPERANDS + 1];
    int outer;
    npy_intp run;
    npy_intp period[MOST_OPERANDS];
    npy_intp longest;
    int valued;
    int stepped;
} program_layout_cache;

typedef struct {
    Py_ssize_t step_count;
    int arrays;
    int numbers_given;
    int buffers;
    int is_f32;
    int has_inexact;
    program_step steps[MOST_STEPS];
    void *scratch_raw;
    double *scratch;
    size_t scratch_cap;
    program_layout_cache cache;
} compiled_program;

/* Returns whether inexact clean-room math steps are currently enabled in `_fused`. */
int fused_inexact_allowed_c(void);

/* Returns the configured thread count in `_fused` atomically. */
int fused_get_threads_c(void);

/* Executes a `compiled_program` over a 2D contiguous-row tile without pool dispatch or layout checks.
 *
 * Args:
 *   cp_ptr: Pointer to a `compiled_program`.
 *   ptrs: Base pointers for each input array operand (length `cp->arrays`).
 *   row_strides: Row byte strides for each input array operand (length `cp->arrays`).
 *   numbers: Materialized scalar values (length `cp->numbers_given`).
 *   out_ptr: Destination tile base pointer.
 *   out_row_stride: Destination tile row byte stride.
 *   n_rows: Active tile height (> 0).
 *   n_cols: Active tile width (> 0).
 *   tile_scratch: Caller-owned 64B-aligned scratch. Must be at least
 *       `cp->buffers * max(padded_cols * elem_bytes, FUSED_TILE_SPAN_BLOCK * elem_bytes)`
 *       when spanned contiguous chunking is used (or `cp->buffers * padded_cols * elem_bytes`
 *       for row-by-row execution).
 *   out_hw_flags: Optional output pointer; when non-NULL, hardware FP flags are ORed into `*out_hw_flags`.
 *
 * Returns:
 *   1 on success, or 0 if inputs are invalid or an inexact program is gated off.
 */
int fused_exec_tile_program(
    const void *cp_ptr,
    const unsigned char **ptrs,
    const npy_intp *row_strides,
    const double *numbers,
    unsigned char *out_ptr,
    npy_intp out_row_stride,
    npy_intp n_rows,
    npy_intp n_cols,
    unsigned char *tile_scratch,
    unsigned int *out_hw_flags
);

#endif /* HOTKERNELS_FUSED_INTERNAL_H */
