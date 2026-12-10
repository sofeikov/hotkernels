// A NumPy data allocator that ends every array at an inaccessible page, for
// `delivery check --guard-pages` (issue 274). It is the judge's `end`
// placement applied to the arrays of real calls: a kernel or a loop of the
// binding that reads or writes even one byte past an array's last element
// stops with SIGSEGV or SIGBUS, where without it the access would touch
// whatever memory follows and be caught only if it changed a result. It is a
// test tool, never part of the package.
//
// NumPy takes the memory of an array's elements from a handler that can be
// replaced (NEP 49: PyDataMem_SetHandler), as delivery/gradient_step/
// allocator.c does for another purpose. Each block here is a mapping of its
// own:
//
//   [ header page | data pages, the block ending at their end | guard page ]
//
// The header page, readable, holds the mapping's size for free and realloc,
// which NumPy does not always pass. The guard page is mapped with no access.
// The block starts `size` bytes before the guard, so its alignment is the
// largest power of two that divides its size: an array of n float64 is
// aligned to 8 bytes, as NumPy needs for its aligned flag, and a byte array
// of odd length starts at an odd address, as no element of it minds.
//
// What this does not cover: a read before an array's first element (the
// header page is readable), the binding's own buffers from malloc or the
// stack, and arrays made before install() or in threads started without it,
// which NumPy gives the default allocator. The sanitizer run covers the
// binding's own buffers for its C code.
//
// Every block costs at least three pages and three system calls, and none is
// reused, so a run is slower; nothing is shared between threads but the page
// size, which install() sets before NumPy can call the handler.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <numpy/arrayobject.h>

#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// What the header page holds.
typedef struct {
    // Bytes of the whole mapping: header page, data pages and guard page.
    size_t mapped;
    // Bytes of the block, as NumPy asked for them (at least 1).
    size_t size;
} guard_header;

// The system's page size, in bytes; set by install().
static size_t page;

// A new block of `size` bytes ending at a guard page, its bytes zero, as a
// fresh mapping's are. NULL when the system refuses the mapping or the size
// overflows.
static void *guard_new(size_t size) {
    // NumPy asks for at least one byte, but a block of none must still be a
    // pointer free() takes back; it gets one byte.
    if (size == 0) size = 1;
    const size_t data_pages = size / page + (size % page != 0);
    if (data_pages > SIZE_MAX / page - 2) return NULL;
    const size_t mapped = (data_pages + 2) * page;
    char *base = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) return NULL;
    char *guard = base + (1 + data_pages) * page;
    if (mprotect(guard, page, PROT_NONE) != 0) {
        munmap(base, mapped);
        return NULL;
    }
    guard_header *header = (guard_header *)base;
    header->mapped = mapped;
    header->size = size;
    return guard - size;
}

// The header of the block at `pointer`. The block starts in the first data
// page, since it is longer than all the data pages but one, and the header
// page is the one before it.
static guard_header *guard_header_of(void *pointer) {
    const uintptr_t first_page = (uintptr_t)pointer & ~(uintptr_t)(page - 1);
    return (guard_header *)(first_page - page);
}

// Give the mapping of the block at `pointer` back to the system.
static void guard_release(void *pointer) {
    guard_header *header = guard_header_of(pointer);
    munmap(header, header->mapped);
}

static void *guard_malloc(void *ctx, size_t size) {
    (void)ctx;
    return guard_new(size);
}

// A new mapping is zero already.
static void *guard_calloc(void *ctx, size_t count, size_t size) {
    (void)ctx;
    if (size != 0 && count > SIZE_MAX / size) return NULL;
    return guard_new(count * size);
}

// A new block, the old one's bytes copied as far as both reach, and the old
// one released. On failure the old block stays, as realloc leaves it.
static void *guard_realloc(void *ctx, void *pointer, size_t size) {
    (void)ctx;
    if (pointer == NULL) return guard_new(size);
    void *moved = guard_new(size);
    if (moved == NULL) return NULL;
    const size_t old = guard_header_of(pointer)->size;
    memcpy(moved, pointer, old < size ? old : size);
    guard_release(pointer);
    return moved;
}

// NumPy passes the size it last asked for; the header's is used instead.
static void guard_free(void *ctx, void *pointer, size_t size) {
    (void)ctx;
    (void)size;
    if (pointer != NULL) guard_release(pointer);
}

static PyDataMem_Handler handler = {
    "hotkernels_guard_pages",
    1,
    {NULL, guard_malloc, guard_calloc, guard_realloc, guard_free},
};

// install(): make the guard-page allocator NumPy's data allocator in the
// calling thread's context and return the previous handler capsule so the
// caller can restore it with restore(). Arrays keep the handler that made
// them, so restoring the default allocator leaves already-allocated arrays
// guarded and freed through guard_free.
static PyObject *install(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    const long size = sysconf(_SC_PAGESIZE);
    if (size <= 0) return PyErr_Format(PyExc_OSError, "the page size is unknown");
    page = (size_t)size;
    PyObject *capsule = PyCapsule_New(&handler, "mem_handler", NULL);
    if (capsule == NULL) return NULL;
    PyObject *old = PyDataMem_SetHandler(capsule);
    Py_DECREF(capsule);
    if (old == NULL) return NULL;
    return old;
}

// restore(previous): reinstall the handler capsule returned by install()
// (or None for NumPy's default allocator) in the calling thread's context.
static PyObject *restore(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *previous = NULL;
    if (!PyArg_ParseTuple(args, "O", &previous)) return NULL;
    PyObject *replaced = PyDataMem_SetHandler(previous == Py_None ? NULL : previous);
    if (replaced == NULL) return NULL;
    Py_DECREF(replaced);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"install", install, METH_NOARGS, "Make the guard-page allocator NumPy's data allocator and return the previous one."},
    {"restore", restore, METH_VARARGS, "Restore the NumPy data allocator returned by install()."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "guard_pages", NULL, -1, methods};

PyMODINIT_FUNC PyInit_guard_pages(void) {
    import_array();
    return PyModule_Create(&module);
}
