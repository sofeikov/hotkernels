/* Tile execution kernel for temporal blocking in `_replay`.
 *
 * Executes a pre-compiled `compiled_program` over a 2D tile using caller-owned
 * L1 scratch without thread-pool dispatch, layout validation, or Python C-API
 * calls. Compiled with `-ffp-contract=off` and `#pragma STDC FP_CONTRACT OFF`
 * to preserve exact IEEE-754 bit identity.
 */
#include "_fused_internal.h"

#include <stddef.h>

#pragma STDC FP_CONTRACT OFF

static inline void
exec_tile_step_chunk(
    const program_step *step,
    const unsigned char **ptrs,
    size_t start_bytes,
    unsigned char *out_base,
    unsigned char *scratch_base,
    size_t scratch_slot_bytes,
    const double *numbers,
    npy_intp n_elems)
{
    int vectors = step->kernel->vectors;
    int scalars = step->kernel->scalars;
    uintptr_t integers[MOST_INTEGERS] = {0};
    double values[MOST_NUMBERS] = {0};
    for (int place = 0; place < vectors; place++) {
        int from = step->reads[place];
        if (from >= MOST_OPERANDS) {
            integers[place] = (uintptr_t)(scratch_base
                + (size_t)(from - MOST_OPERANDS) * scratch_slot_bytes);
        } else {
            integers[place] = (uintptr_t)(ptrs[from] + start_bytes);
        }
    }
    integers[vectors] = (step->writes == RESULT)
        ? (uintptr_t)out_base
        : (uintptr_t)(scratch_base
            + (size_t)(step->writes - MOST_OPERANDS) * scratch_slot_bytes);
    integers[vectors + 1] = (uintptr_t)n_elems;
    for (int place = 0; place < scalars; place++) {
        values[place] = numbers[step->numbers[place]];
    }
    call_kernel_step(step->kernel, integers, values);
}

int
fused_exec_tile_program(
    const void *cp_ptr,
    const unsigned char **ptrs,
    const npy_intp *row_strides,
    const double *numbers,
    unsigned char *out_ptr,
    npy_intp out_row_stride,
    npy_intp n_rows,
    npy_intp n_cols,
    unsigned char *tile_scratch,
    unsigned int *out_hw_flags)
{
    if (cp_ptr == NULL || ptrs == NULL || row_strides == NULL || out_ptr == NULL
        || n_rows <= 0 || n_cols <= 0) {
        return 0;
    }
    const compiled_program *cp = (const compiled_program *)cp_ptr;
    if (cp->has_inexact && !fused_inexact_allowed_c()) {
        return 0;
    }
    if (cp->numbers_given > 0 && numbers == NULL) {
        return 0;
    }
    if (cp->buffers > 0 && tile_scratch == NULL) {
        return 0;
    }
    size_t elem = cp->is_f32 ? 4U : 8U;

    if (n_rows >= 4 && n_cols >= 16) {
        npy_intp pitch_bytes = n_cols * (npy_intp)elem;
        if (out_row_stride == pitch_bytes) {
            int contiguous = 1;
            for (int a = 0; a < cp->arrays; a++) {
                if (row_strides[a] != pitch_bytes) {
                    contiguous = 0;
                    break;
                }
            }
            if (contiguous) {
                /* Case A: contiguous across rows -> process in L1-hot chunks directly into `out_ptr`. */
                npy_intp total = n_rows * n_cols;
                npy_intp block = total < FUSED_TILE_SPAN_BLOCK ? total : FUSED_TILE_SPAN_BLOCK;
                size_t block_bytes = (((size_t)block * elem) + 63U) & ~(size_t)63U;
                for (npy_intp start = 0; start < total; start += block) {
                    npy_intp len = total - start < block ? total - start : block;
                    size_t start_bytes = (size_t)start * elem;
                    unsigned char *chunk_out = out_ptr + start_bytes;
                    for (Py_ssize_t each = 0; each < cp->step_count; each++) {
                        exec_tile_step_chunk(&cp->steps[each], ptrs, start_bytes, chunk_out,
                                             tile_scratch, block_bytes, numbers, len);
                    }
                }
                if (out_hw_flags != NULL) {
                    *out_hw_flags |= hk_hw_flags_read();
                }
                return 1;
            }
        }
    }

    size_t scratch_row_bytes = (((size_t)n_cols * elem) + 63U) & ~(size_t)63U;
    for (npy_intp r = 0; r < n_rows; r++) {
        for (Py_ssize_t each = 0; each < cp->step_count; each++) {
            const program_step *step = &cp->steps[each];
            int vectors = step->kernel->vectors;
            int scalars = step->kernel->scalars;
            uintptr_t integers[MOST_INTEGERS] = {0};
            double values[MOST_NUMBERS] = {0};
            for (int place = 0; place < vectors; place++) {
                int from = step->reads[place];
                if (from >= MOST_OPERANDS) {
                    integers[place] = (uintptr_t)(tile_scratch
                        + (size_t)(from - MOST_OPERANDS) * scratch_row_bytes);
                } else {
                    integers[place] = (uintptr_t)(ptrs[from] + r * row_strides[from]);
                }
            }
            integers[vectors] = (step->writes == RESULT)
                ? (uintptr_t)(out_ptr + r * out_row_stride)
                : (uintptr_t)(tile_scratch
                    + (size_t)(step->writes - MOST_OPERANDS) * scratch_row_bytes);
            integers[vectors + 1] = (uintptr_t)n_cols;
            for (int place = 0; place < scalars; place++) {
                values[place] = numbers[step->numbers[place]];
            }
            call_kernel_step(step->kernel, integers, values);
        }
    }

    if (out_hw_flags != NULL) {
        *out_hw_flags |= hk_hw_flags_read();
    }
    return 1;
}
