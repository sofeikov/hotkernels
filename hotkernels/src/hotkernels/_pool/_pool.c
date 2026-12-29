/* Extension module `hotkernels._pool`: shared persistent POSIX worker thread pool.
 *
 * Workers never touch Python objects or `PyMem_*`. Callers must release the GIL
 * before calling `dispatch_nogil`, so lock order is always:
 *     GIL-free -> dispatch_lock -> work_lock
 *
 * `pthread_atfork` and `Py_AtExit` are registered in `PyInit__pool`. Because
 * `hotkernels._fused` imports `hotkernels._pool` before registering its own
 * handlers, LIFO prepare/shutdown ordering drains and joins `_fused`'s async
 * thread before `_pool` acquires locks or joins workers.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(_WIN32)
#include <pthread.h>
#endif

#include "hk_pool.h"

#if !defined(_WIN32)

typedef struct {
    _Alignas(64) unsigned int hw_flags;
    int thread_id;
} hk_worker_slot;

typedef struct {
    pthread_mutex_t dispatch_lock;
    pthread_mutex_t work_lock;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    int n_workers;
    int worker_limit;
    pthread_t workers[HK_POOL_MAX_THREADS];
    hk_pool_job_fn job_fn;
    void *job_ctx;

    _Alignas(64) _Atomic uint64_t gen_and_threads;
    _Alignas(64) _Atomic int done_count;
    _Alignas(64) _Atomic int sleeping;
    _Alignas(64) _Atomic int main_waiting;
    _Alignas(64) _Atomic int shutting_down;
    _Alignas(64) _Atomic int job_error;

    hk_worker_slot slots[HK_POOL_MAX_THREADS];
} hk_thread_pool;

static hk_thread_pool g_hk_pool = {
    .dispatch_lock = PTHREAD_MUTEX_INITIALIZER,
    .work_lock = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .n_workers = 0,
    .worker_limit = -1,
};

static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;

static void pool_atfork_prepare(void) {
    pthread_mutex_lock(&g_hk_pool.dispatch_lock);
    pthread_mutex_lock(&g_hk_pool.work_lock);
}

static void pool_atfork_parent(void) {
    pthread_mutex_unlock(&g_hk_pool.work_lock);
    pthread_mutex_unlock(&g_hk_pool.dispatch_lock);
}

static void pool_atfork_child(void) {
    pthread_mutex_init(&g_hk_pool.dispatch_lock, NULL);
    pthread_mutex_init(&g_hk_pool.work_lock, NULL);
    pthread_cond_init(&g_hk_pool.work_cv, NULL);
    pthread_cond_init(&g_hk_pool.done_cv, NULL);
    g_hk_pool.n_workers = 0;
    g_hk_pool.worker_limit = -1;
    g_hk_pool.job_fn = NULL;
    g_hk_pool.job_ctx = NULL;
    atomic_store_explicit(&g_hk_pool.gen_and_threads, 0, memory_order_relaxed);
    atomic_store_explicit(&g_hk_pool.done_count, 0, memory_order_relaxed);
    atomic_store_explicit(&g_hk_pool.sleeping, 0, memory_order_relaxed);
    atomic_store_explicit(&g_hk_pool.main_waiting, 0, memory_order_relaxed);
    atomic_store_explicit(&g_hk_pool.shutting_down, 0, memory_order_relaxed);
    atomic_store_explicit(&g_hk_pool.job_error, 0, memory_order_relaxed);
    for (int i = 0; i < HK_POOL_MAX_THREADS; i++) {
        g_hk_pool.slots[i].hw_flags = 0;
        g_hk_pool.slots[i].thread_id = i;
    }
}

static void pool_register_atfork_impl(void) {
    pthread_atfork(pool_atfork_prepare, pool_atfork_parent, pool_atfork_child);
}

static void pool_register_atfork(void) {
    pthread_once(&g_atfork_once, pool_register_atfork_impl);
}

static void *pool_worker_main(void *arg) {
    hk_worker_slot *slot = (hk_worker_slot *)arg;
    const int tid = slot->thread_id;
    uint64_t seen_gen = 0;
    for (;;) {
        uint64_t packed = 0;
        int got_work = 0;
        for (int spin = 0; spin < HK_POOL_SPIN_ITERS; spin++) {
            if (atomic_load_explicit(&g_hk_pool.shutting_down, memory_order_acquire)) {
                return NULL;
            }
            packed = atomic_load_explicit(&g_hk_pool.gen_and_threads, memory_order_acquire);
            if ((packed >> 8) != seen_gen) {
                got_work = 1;
                break;
            }
            hk_pool_spin_pause();
        }
        if (!got_work) {
            pthread_mutex_lock(&g_hk_pool.work_lock);
            atomic_fetch_add_explicit(&g_hk_pool.sleeping, 1, memory_order_seq_cst);
            for (;;) {
                if (atomic_load_explicit(&g_hk_pool.shutting_down, memory_order_seq_cst)) {
                    atomic_fetch_sub_explicit(&g_hk_pool.sleeping, 1, memory_order_seq_cst);
                    pthread_mutex_unlock(&g_hk_pool.work_lock);
                    return NULL;
                }
                packed = atomic_load_explicit(&g_hk_pool.gen_and_threads, memory_order_seq_cst);
                if ((packed >> 8) != seen_gen) {
                    break;
                }
                pthread_cond_wait(&g_hk_pool.work_cv, &g_hk_pool.work_lock);
            }
            atomic_fetch_sub_explicit(&g_hk_pool.sleeping, 1, memory_order_seq_cst);
            pthread_mutex_unlock(&g_hk_pool.work_lock);
        }
        const uint64_t cur_gen = packed >> 8;
        const int active = (int)(packed & 0xffU);
        seen_gen = cur_gen;
        if (tid < active) {
            hk_hw_flags_clear();
            g_hk_pool.job_fn(tid, active, g_hk_pool.job_ctx);
            const unsigned int hw = hk_hw_flags_read();
            slot->hw_flags = hw;
            if (hw != 0) {
                hk_hw_flags_clear();
            }
            const int finished = atomic_fetch_add_explicit(&g_hk_pool.done_count, 1, memory_order_seq_cst) + 1;
            if (finished == active - 1 && atomic_load_explicit(&g_hk_pool.main_waiting, memory_order_seq_cst)) {
                pthread_mutex_lock(&g_hk_pool.work_lock);
                pthread_cond_signal(&g_hk_pool.done_cv);
                pthread_mutex_unlock(&g_hk_pool.work_lock);
            }
        }
    }
}

static void pool_ensure_workers_locked(int needed_workers) {
    pool_register_atfork();
    if (needed_workers > HK_POOL_MAX_THREADS - 1) {
        needed_workers = HK_POOL_MAX_THREADS - 1;
    }
    if (g_hk_pool.worker_limit >= 0 && needed_workers > g_hk_pool.worker_limit) {
        needed_workers = g_hk_pool.worker_limit;
    }
    while (g_hk_pool.n_workers < needed_workers) {
        const int tid = g_hk_pool.n_workers + 1;
        g_hk_pool.slots[tid].thread_id = tid;
        if (pthread_create(&g_hk_pool.workers[tid], NULL, pool_worker_main, &g_hk_pool.slots[tid]) != 0) {
            break;
        }
        g_hk_pool.n_workers++;
    }
}

static void hk_pool_shutdown(void) {
    pthread_mutex_lock(&g_hk_pool.dispatch_lock);
    if (g_hk_pool.n_workers > 0) {
        atomic_store_explicit(&g_hk_pool.shutting_down, 1, memory_order_seq_cst);
        pthread_mutex_lock(&g_hk_pool.work_lock);
        pthread_cond_broadcast(&g_hk_pool.work_cv);
        pthread_mutex_unlock(&g_hk_pool.work_lock);
        for (int i = 1; i <= g_hk_pool.n_workers; i++) {
            pthread_join(g_hk_pool.workers[i], NULL);
        }
        g_hk_pool.n_workers = 0;
        g_hk_pool.worker_limit = -1;
        atomic_store_explicit(&g_hk_pool.shutting_down, 0, memory_order_relaxed);
        atomic_store_explicit(&g_hk_pool.gen_and_threads, 0, memory_order_relaxed);
    }
    for (int i = 0; i < HK_POOL_MAX_THREADS; i++) {
        g_hk_pool.slots[i].hw_flags = 0;
    }
    pthread_mutex_unlock(&g_hk_pool.dispatch_lock);
}

static void hk_pool_set_error(void) {
    atomic_store_explicit(&g_hk_pool.job_error, 1, memory_order_relaxed);
}

/* Run one job. The caller holds `dispatch_lock`, which this releases. */
static int pool_run_and_unlock(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw) {
    int err = 0;
    unsigned int all_hw = 0;
    if (n_threads > HK_POOL_MAX_THREADS) {
        n_threads = HK_POOL_MAX_THREADS;
    }
    if (n_threads > 1) {
        pool_ensure_workers_locked(n_threads - 1);
        int avail = g_hk_pool.n_workers;
        if (g_hk_pool.worker_limit >= 0 && avail > g_hk_pool.worker_limit) {
            avail = g_hk_pool.worker_limit;
        }
        if (n_threads > avail + 1) {
            n_threads = avail + 1;
        }
    }
    if (n_threads <= 1) {
        hk_hw_flags_clear();
        atomic_store_explicit(&g_hk_pool.job_error, 0, memory_order_relaxed);
        fn(0, 1, ctx);
        all_hw = hk_hw_flags_read();
        if (all_hw != 0) {
            hk_hw_flags_clear();
        }
        err = atomic_load_explicit(&g_hk_pool.job_error, memory_order_relaxed);
        pthread_mutex_unlock(&g_hk_pool.dispatch_lock);
    } else {
        const int needed = n_threads - 1;
        const uint64_t next_gen = (atomic_load_explicit(&g_hk_pool.gen_and_threads, memory_order_relaxed) >> 8) + 1;
        g_hk_pool.job_fn = fn;
        g_hk_pool.job_ctx = ctx;
        atomic_store_explicit(&g_hk_pool.done_count, 0, memory_order_relaxed);
        atomic_store_explicit(&g_hk_pool.main_waiting, 0, memory_order_relaxed);
        atomic_store_explicit(&g_hk_pool.job_error, 0, memory_order_relaxed);
        atomic_store_explicit(&g_hk_pool.gen_and_threads, (next_gen << 8) | (uint64_t)n_threads, memory_order_seq_cst);
        if (atomic_load_explicit(&g_hk_pool.sleeping, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&g_hk_pool.work_lock);
            pthread_cond_broadcast(&g_hk_pool.work_cv);
            pthread_mutex_unlock(&g_hk_pool.work_lock);
        }
        hk_hw_flags_clear();
        fn(0, n_threads, ctx);
        const unsigned int main_hw = hk_hw_flags_read();
        g_hk_pool.slots[0].hw_flags = main_hw;
        if (main_hw != 0) {
            hk_hw_flags_clear();
        }
        int done = 0;
        for (int spin = 0; spin < HK_POOL_SPIN_ITERS; spin++) {
            if (atomic_load_explicit(&g_hk_pool.done_count, memory_order_acquire) >= needed) {
                done = 1;
                break;
            }
            hk_pool_spin_pause();
        }
        if (!done) {
            atomic_store_explicit(&g_hk_pool.main_waiting, 1, memory_order_seq_cst);
            pthread_mutex_lock(&g_hk_pool.work_lock);
            while (atomic_load_explicit(&g_hk_pool.done_count, memory_order_seq_cst) < needed) {
                pthread_cond_wait(&g_hk_pool.done_cv, &g_hk_pool.work_lock);
            }
            pthread_mutex_unlock(&g_hk_pool.work_lock);
            atomic_store_explicit(&g_hk_pool.main_waiting, 0, memory_order_relaxed);
        }
        for (int i = 0; i < n_threads; i++) {
            all_hw |= g_hk_pool.slots[i].hw_flags;
            g_hk_pool.slots[i].hw_flags = 0;
        }
        err = atomic_load_explicit(&g_hk_pool.job_error, memory_order_relaxed);
        pthread_mutex_unlock(&g_hk_pool.dispatch_lock);
    }
    if (out_hw != NULL) {
        *out_hw = all_hw;
    }
    return err ? -1 : 0;
}

static int hk_pool_dispatch_nogil(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw) {
    pthread_mutex_lock(&g_hk_pool.dispatch_lock);
    return pool_run_and_unlock(n_threads, fn, ctx, out_hw);
}

static int hk_pool_try_dispatch_nogil(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw) {
    if (pthread_mutex_trylock(&g_hk_pool.dispatch_lock) != 0) return HK_POOL_BUSY;
    return pool_run_and_unlock(n_threads, fn, ctx, out_hw);
}

static PyObject *pool_worker_count(PyObject *module, PyObject *Py_UNUSED(ignored)) {
    (void)module;
    pthread_mutex_lock(&g_hk_pool.dispatch_lock);
    const int n = g_hk_pool.n_workers;
    pthread_mutex_unlock(&g_hk_pool.dispatch_lock);
    return PyLong_FromLong(n);
}

static PyObject *pool_set_worker_limit(PyObject *module, PyObject *arg) {
    (void)module;
    if (!PyLong_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "set_worker_limit(limit) takes an int");
        return NULL;
    }
    int overflow = 0;
    const long limit = PyLong_AsLongAndOverflow(arg, &overflow);
    if (overflow != 0 || limit < -1 || limit >= HK_POOL_MAX_THREADS) {
        PyErr_Format(PyExc_ValueError, "set_worker_limit(limit): limit must be -1 or in [0, %d)",
                     HK_POOL_MAX_THREADS);
        return NULL;
    }
    pthread_mutex_lock(&g_hk_pool.dispatch_lock);
    g_hk_pool.worker_limit = (int)limit;
    pthread_mutex_unlock(&g_hk_pool.dispatch_lock);
    Py_RETURN_NONE;
}

#else /* _WIN32 */

static _Atomic int g_win_error = 0;

static void hk_pool_set_error(void) {
    atomic_store_explicit(&g_win_error, 1, memory_order_relaxed);
}

static int hk_pool_dispatch_nogil(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw) {
    (void)n_threads;
    hk_hw_flags_clear();
    atomic_store_explicit(&g_win_error, 0, memory_order_relaxed);
    fn(0, 1, ctx);
    const unsigned int hw = hk_hw_flags_read();
    if (hw != 0) hk_hw_flags_clear();
    if (out_hw != NULL) *out_hw = hw;
    return atomic_load_explicit(&g_win_error, memory_order_relaxed) ? -1 : 0;
}

/* No worker threads here, so there is no pool to be busy. */
static int hk_pool_try_dispatch_nogil(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw) {
    return hk_pool_dispatch_nogil(n_threads, fn, ctx, out_hw);
}

static PyObject *pool_worker_count(PyObject *module, PyObject *Py_UNUSED(ignored)) {
    (void)module;
    return PyLong_FromLong(0);
}

static PyObject *pool_set_worker_limit(PyObject *module, PyObject *arg) {
    (void)module;
    if (!PyLong_CheckExact(arg)) {
        PyErr_SetString(PyExc_TypeError, "set_worker_limit(limit) takes an int");
        return NULL;
    }
    int overflow = 0;
    const long limit = PyLong_AsLongAndOverflow(arg, &overflow);
    if (overflow != 0 || limit < -1 || limit >= HK_POOL_MAX_THREADS) {
        PyErr_Format(PyExc_ValueError, "set_worker_limit(limit): limit must be -1 or in [0, %d)",
                     HK_POOL_MAX_THREADS);
        return NULL;
    }
    Py_RETURN_NONE;
}

#endif /* _WIN32 */

static const hk_pool_api g_hk_pool_api = {
    .version = HK_POOL_API_VERSION,
    .max_threads = HK_POOL_MAX_THREADS,
    .dispatch_nogil = hk_pool_dispatch_nogil,
    .set_error = hk_pool_set_error,
    .try_dispatch_nogil = hk_pool_try_dispatch_nogil,
};

static PyMethodDef pool_methods[] = {
    {"worker_count", pool_worker_count, METH_NOARGS, "Return the number of spawned background worker threads."},
    {"set_worker_limit", pool_set_worker_limit, METH_O, "Cap active pool workers (-1 = no limit, 0..MAX_THREADS-1)."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef pool_module = {
    PyModuleDef_HEAD_INIT, "_pool", "Shared persistent worker thread pool for hotkernels.", -1, pool_methods,
    NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__pool(void) {
    PyObject *module = PyModule_Create(&pool_module);
    if (module == NULL) return NULL;
#if !defined(_WIN32)
    pool_register_atfork();
    if (Py_AtExit(hk_pool_shutdown) < 0) {
        Py_DECREF(module);
        return NULL;
    }
#endif
    PyObject *cap = PyCapsule_New((void *)&g_hk_pool_api, HK_POOL_CAPSULE_NAME, NULL);
    if (cap == NULL || PyModule_AddObject(module, "_C_API", cap) < 0) {
        Py_XDECREF(cap);
        Py_DECREF(module);
        return NULL;
    }
    if (PyModule_AddIntConstant(module, "MAX_THREADS", HK_POOL_MAX_THREADS) < 0) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
