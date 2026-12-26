"""Tests of calls whose arrays change, or are shared, while a kernel works on them.

NumPy survives each of these programs. A kernel must too: it writes only what
NumPy writes, and it never uses a value it has not checked, whatever another
thread or process does to the array in the meantime. A failure is mostly a
crash of the process, so each program runs in a process of its own. See
issue 674.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

# Seconds a script of its own process may take.
SCRIPT_TIMEOUT_S = 120

# Memory of two pages, the second read-only, holds an array that crosses from
# one to the other at every element of a block. The mask selects elements of
# the first page only, densely, so NumPy writes nothing on the second. A kernel
# that stores an unselected element back dies of it.
MASKED_FILL = """
    import ctypes, mmap
    import numpy as np
    import hotkernels

    hotkernels.install()
    PAGE, ELEMENTS, LEAST = mmap.PAGESIZE, 4096 // 8, 40
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    memory = mmap.mmap(-1, 2 * PAGE)
    whole = np.frombuffer(memory, dtype=np.{dtype})
    border = PAGE // whole.itemsize              # the first element of the second page
    cases = []
    for before in range(LEAST, LEAST + 17):      # selected elements, or most of them, before the border
        x = whole[border - before:border + ELEMENTS]
        for share in (0.5, 1.0):
            mask = np.zeros(len(x), dtype=bool)
            mask[:before] = np.random.default_rng(before).random(before) < share
            cases.append((x, mask, before))
    assert libc.mprotect(whole.ctypes.data + PAGE, PAGE, mmap.PROT_READ) == 0
    for x, mask, before in cases:
        x[:before] = 1
        x[mask] = 7
        assert (x[mask] == 7).all() and not (x[~mask] == 7).any()
        np.putmask(x, mask, 5)
        np.copyto(x, 3, where=mask)
        assert (x[mask] == 3).all() and not (x[~mask] == 3).any()
    taken = sum(row.calls for row in hotkernels.report().kernels if row.name.startswith("maskfill"))
    assert taken >= 3 * len(cases), taken
"""

# Another thread switches an int16 array between small codes and large ones
# while it is counted: a value checked and then read again is another value.
BINCOUNT = """
    import threading, time
    import numpy as np
    import hotkernels

    hotkernels.install()
    rng = np.random.default_rng(1)
    small, large = (rng.integers(0, top, 100_000).astype(np.int16) for top in ({bins}, 32_000))
    if {repeats}:
        small = np.repeat(small[::16], 16)[:small.size]
    shared, done = small.copy(), threading.Event()

    def refresh():
        while not done.is_set():
            np.copyto(shared, large)
            np.copyto(shared, small)
            time.sleep(0.0002)

    writer = threading.Thread(target=refresh)
    writer.start()
    end = time.monotonic() + 3
    while time.monotonic() < end:
        np.bincount(shared)
    done.set()
    writer.join()
    np.testing.assert_array_equal(np.bincount(small), np.bincount(small.astype(np.int64)))
"""

# Another thread moves the first of two sample points past some of the
# queries. The element before each table is an address NumPy never reads.
INTERP_TWO_POINTS = """
    import threading
    import numpy as np
    import hotkernels

    hotkernels.install()
    points = np.array([-1.0, 0.0, 1.0])[1:]
    values = np.array([1e200, 10.0, 11.0])[1:]
    queries = np.linspace(0, 1, 100_000)
    if {nans}:
        points = np.append(np.array([-1.0, 0.0]), np.linspace(0.5, 1.0, 30))[1:]
        values = np.append(np.array([1e200, 10.0]), np.linspace(10.5, 11.0, 30))[1:]
        queries[::7] = np.nan
    done = threading.Event()

    def move():
        while not done.is_set():
            for _ in range(200):
                points[0] = 0.4
                points[0] = 0.0

    writer = threading.Thread(target=move)
    writer.start()
    largest = max(np.nanmax(np.interp(queries, points, values)) for _ in range(60))
    done.set()
    writer.join()
    assert largest < 100.0, largest
"""

# The handler of a floating-point error changes the queries, or a table, while
# np.interp converts its float32 argument. The new array is what NumPy uses.
INTERP_HANDLER = """
    import numpy as np
    import hotkernels

    hotkernels.install()

    def call(change, dtypes):
        x = np.linspace(0, 9, 1_000_000).copy()              # of its own memory: linspace returns a view
        xp, fp = np.arange(10.0), np.arange(10.0) * 2
        arrays = dict(x=x, xp=xp, fp=fp)
        for name in dtypes:
            arrays[name] = arrays[name].astype(np.float32)
            arrays[name].view(np.uint32)[5] = 0x7F800001     # a signalling NaN
        np.seterrcall(lambda kind, flag: change(arrays))
        with np.errstate(invalid="call"):
            try:
                return np.interp(**arrays)
            except ValueError as error:
                return str(error)

    def retype(arrays):
        arrays["x"].dtype = np.int64

    changes = {{
        "shrink_x": (lambda a: a["x"].resize(16, refcheck=False), ["fp"]),
        "fold_x": (lambda a: a["x"].resize((4, 4), refcheck=False), ["fp"]),
        "shrink_xp": (lambda a: a["xp"].resize(3, refcheck=False), ["fp"]),
        "fold_xp": (lambda a: a["xp"].resize((2, 5), refcheck=False), ["fp"]),
        "retype_x": (retype, ["fp"]),
    }}
    with_kernels = call(*changes["{change}"])
    hotkernels.uninstall()
    alone = call(*changes["{change}"])
    assert type(with_kernels) is type(alone), (with_kernels, alone)
    np.testing.assert_array_equal(with_kernels, alone)
"""


def _run(script: str, **fields: object) -> None:
    """Run a script in a process of its own and fail with what it printed if it fails.

    Args:
        script: The program, indented, with `str.format` fields.
        fields: The values of its fields.
    """
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(script).format(**fields)], capture_output=True,
                          text=True, timeout=SCRIPT_TIMEOUT_S)
    assert done.returncode == 0, f"exit {done.returncode}\n{done.stderr}"


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int32"])
def test_masked_fill_writes_only_selected_elements(dtype: str) -> None:
    """`x[mask] = v`, `np.putmask` and `np.copyto` never store to an element the mask leaves out."""
    _run(MASKED_FILL, dtype=dtype)


@pytest.mark.parametrize("bins, repeats", [(1000, False), (1000, True), (5000, False)],
                         ids=["four_tables", "eight_tables", "one_table"])
def test_bincount_of_an_array_another_thread_refreshes(bins: int, repeats: bool) -> None:
    """`np.bincount` on int16 stays inside its counters while the array changes."""
    _run(BINCOUNT, bins=bins, repeats=repeats)


@pytest.mark.parametrize("nans", [False, True], ids=["two_points", "nan_queries"])
def test_interp_of_points_another_thread_moves(nans: bool) -> None:
    """`np.interp` stays inside its tables while the first sample point changes."""
    _run(INTERP_TWO_POINTS, nans=nans)


@pytest.mark.parametrize("change", ["shrink_x", "fold_x", "shrink_xp", "fold_xp", "retype_x"])
def test_interp_whose_error_handler_changes_an_argument(change: str) -> None:
    """`np.interp` uses its arguments as they are after the conversion that ran Python code, as NumPy does."""
    _run(INTERP_HANDLER, change=change)
