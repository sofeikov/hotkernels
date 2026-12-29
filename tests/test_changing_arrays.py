"""Tests of calls whose arrays change, or are shared, while a kernel works on them.

NumPy survives each of these programs. A kernel must too: it writes only what
NumPy writes, and it stays inside its buffers, whatever another thread or
process does to the array in the meantime. A failure is mostly a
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

# Memory whose second half is read-only holds arrays that cross from one to
# the other: of every length below 100 with the crossing at up to 16 places, for
# the paths of short arrays and of leftovers, and long ones. The mask selects
# elements of the first half only, so NumPy writes nothing in the second. A
# kernel that stores an unselected element back dies of it.
MASKED_FILL = """
    import ctypes, mmap
    import numpy as np
    import hotkernels

    hotkernels.install()
    HALF = 16_384                                # whole pages on both platforms
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    memory = mmap.mmap(-1, 2 * HALF)
    whole = np.frombuffer(memory, dtype=np.{dtype})
    border = HALF // whole.itemsize              # the first element of the second half
    lengths = [(before, n - before) for n in range(2, 100) for before in range(1, n, 1 + n // 16)]
    lengths += [(before, 512) for before in range(40, 57)] + [(1000, 1000), (1500, 21), (1024, 64)]
    cases = []
    for before, after in lengths:                # elements before the border, and after it
        x = whole[border - before:border + after]
        for share in (0.05, 0.5, 1.0):
            mask = np.zeros(len(x), dtype=bool)
            mask[:before] = np.random.default_rng(before).random(before) < share
            cases.append((x, mask, before))
    assert libc.mprotect(whole.ctypes.data + HALF, HALF, mmap.PROT_READ) == 0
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

# Another process waits for the one selected element to be filled, and answers by
# writing another value there. NumPy stores to an element once, so there is one
# answer per call. A kernel that stores the value again much later undoes the
# answer and gets a second in nearly every call. The element is far from the end
# of the array, which gives such a kernel the time. A few are allowed: the
# x86-64 kernel can store twice within some nanoseconds. The process is forked
# before NumPy is imported.
FILL_ONCE = """
    import mmap, os, time

    FILLED, ANSWER, STOP = 7, 8, 9
    CALLS, ALLOWED, PLACE, N = 300, 15, 100, 200_000
    memory = mmap.mmap(-1, 8 * N)                # shared with the child
    count = mmap.mmap(-1, 8)
    child = os.fork()
    if child == 0:
        element = memoryview(memory).cast("{code}")
        answers, end = 0, time.monotonic() + 60  # ends by itself if the parent fails
        while (now := element[PLACE]) != STOP:
            if now == FILLED:
                element[PLACE] = ANSWER
                answers += 1
            elif time.monotonic() > end:
                break
        count[:8] = answers.to_bytes(8, "little")
        os._exit(0)

    import numpy as np
    import hotkernels

    hotkernels.install()
    x = np.frombuffer(memory, dtype="{code}", count=N)
    mask = np.zeros(N, dtype=bool)
    mask[PLACE] = True
    for _ in range(CALLS):
        x[mask] = FILLED
        end = time.monotonic() + 10
        while x[PLACE] != ANSWER:
            assert time.monotonic() < end, "no answer"
        x[PLACE] = 0
    x[PLACE] = STOP
    os.waitpid(child, 0)
    answers = int.from_bytes(count[:8], "little")
    assert CALLS <= answers <= CALLS + ALLOWED, answers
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

    writer = threading.Thread(target=refresh, daemon=True)
    writer.start()
    end = time.monotonic() + 3
    while time.monotonic() < end:
        np.bincount(shared)
    done.set()
    writer.join()
    np.testing.assert_array_equal(np.bincount(small), np.bincount(small.astype(np.int64)))
    assert any(row.calls for row in hotkernels.report().kernels if row.name == "bincount_i16")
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

    writer = threading.Thread(target=move, daemon=True)
    writer.start()
    largest = max(np.nanmax(np.interp(queries, points, values)) for _ in range(60))
    done.set()
    writer.join()
    assert largest < 100.0, largest
    assert any(row.calls for row in hotkernels.report().kernels if row.name == "interp_f64")
"""

# The handler of a floating-point error changes an argument while np.interp
# converts another one, the first of `converted`, which holds a signalling NaN.
# NumPy converts fp, then xp, then x. A change reaches an argument that is not
# converted yet. Of one that is, NumPy uses only the memory and the number of
# elements, so a new type or shape makes no difference. It has copied a read-only one. `kernel` says whether
# the kernel takes the changed call: not when xp holds a NaN.
INTERP_HANDLER = """
    import warnings
    import numpy as np
    import hotkernels

    warnings.simplefilter("ignore")              # NumPy 2.5 deprecates setting a dtype
    hotkernels.install()

    def call(change, converted, integers=(), read_only=()):
        x = np.linspace(0, 9, 1_000_000).copy()  # of its own memory: linspace returns a view
        xp, fp = np.arange(10.0), np.arange(10.0) * 2
        arrays = dict(x=x, xp=xp, fp=fp)
        for name in converted:
            arrays[name] = arrays[name].astype(np.float32)
        for name in integers:
            arrays[name] = arrays[name].astype(np.int64)
        for name in read_only:
            arrays[name] = arrays[name].view()
            arrays[name].flags.writeable = False
        arrays[converted[0]].view(np.uint32)[5] = 0x7F800001     # a signalling NaN
        handled = []

        def handler(kind, flag):
            handled.append(kind)
            change(arrays, len(handled))
        np.seterrcall(handler)
        with np.errstate(invalid="call"):
            try:
                result = np.interp(**arrays)
            except (ValueError, KeyboardInterrupt) as error:
                result = repr(error)
        return result, len(handled)

    def retype(name, dtype):
        def change(arrays, count):
            arrays[name].dtype = dtype
        return change

    def fold(name):
        def change(arrays, count):
            arrays[name].shape = (2, 5)
        return change

    def points_with_nan(arrays, count):
        arrays["xp"].dtype = np.float64
        arrays["xp"][:] = np.arange(10.0)
        arrays["xp"][3] = np.nan

    def nan_and_add(arrays, count):
        arrays["xp"][3] = np.nan
        arrays["fp"] += 1

    def interrupt_once(arrays, count):
        if count == 1:
            raise KeyboardInterrupt

    changes = {{
        "shrink_x": (True, lambda a, count: a["x"].resize(16, refcheck=False), ["fp"]),
        "fold_x": (True, lambda a, count: a["x"].resize((4, 4), refcheck=False), ["fp"]),
        "shrink_xp": (False, lambda a, count: a["xp"].resize(3, refcheck=False), ["fp"]),
        "fold_xp": (False, fold("xp"), ["fp"]),
        "retype_x": (True, retype("x", np.int64), ["fp"]),
        "shrink_float32_x": (True, lambda a, count: a["x"].resize(16, refcheck=False), ["fp", "x"]),
        "double_float32_xp": (True, lambda a, count: np.multiply(a["xp"], 2, out=a["xp"]), ["fp", "xp"]),
        "nan_in_int64_xp": (False, points_with_nan, ["fp"], ["xp"]),
        "fold_converted_xp": (True, fold("xp"), ["x"]),
        "fold_converted_fp": (False, fold("fp"), ["xp"]),
        "retype_converted_xp": (True, retype("xp", np.int64), ["x"]),
        "retype_converted_fp": (False, retype("fp", np.int64), ["xp"]),
        "swap_converted_fp": (True, retype("fp", ">f8"), ["x"]),
        "empty_x_and_xp": (False, lambda a, count: [a[k].resize(0, refcheck=False) for k in ("x", "xp")], ["fp"]),
        "empty_all": (False, lambda a, count: [a[k].resize(0, refcheck=False) for k in a], ["x", "x"]),
        "narrow_converted_fp": (False, retype("fp", "S1"), ["x"]),
        "refill_read_only_fp": (True, lambda a, count: a["fp"].base.fill(100.0), ["x"], [], ["fp"]),
        "nan_in_xp_and_add": (False, nan_and_add, ["x"]),
        "interrupt_once": (False, interrupt_once, ["fp"]),
    }}
    kernel, *arguments = changes["{change}"]
    with_kernels, calls = call(*arguments)
    taken = sum(row.calls for row in hotkernels.report().kernels if row.name == "interp_f64")
    hotkernels.uninstall()
    alone, calls_alone = call(*arguments)
    assert type(with_kernels) is type(alone), (with_kernels, alone)
    np.testing.assert_array_equal(with_kernels, alone)
    assert calls == calls_alone, (calls, calls_alone)
    assert (taken > 0) == kernel, taken
"""

# The handler of a floating-point error gives the array another type while
# np.histogram works out its edges, here from a range so narrow that the steps
# are denormal. NumPy counts through a view it made before.
HISTOGRAM_HANDLER = """
    import warnings
    import numpy as np
    import hotkernels

    warnings.simplefilter("ignore")              # NumPy 2.5 deprecates setting a dtype
    hotkernels.install()

    def call():
        a = np.linspace(0, 1e-310, 1_000_000).copy()
        calls = []

        def retype(kind, flag):
            calls.append(kind)
            a.dtype = np.int8

        np.seterrcall(retype)
        with np.errstate(under="call"):
            counts, edges = np.histogram(a, bins=10, range=(0.0, 1e-310))
        return counts, edges, len(calls)

    with_kernels = call()
    taken = sum(row.calls for row in hotkernels.report().kernels if row.name == "histogram_f64")
    hotkernels.uninstall()
    alone = call()
    assert alone[2] > 0, "the handler never ran"
    for ours, theirs in zip(with_kernels, alone):
        np.testing.assert_array_equal(ours, theirs)
    assert taken == 1, taken
"""

# A profiler gives the array another type while np.histogram looks for its
# minimum. A signal handler or another thread can do so too. NumPy takes the
# minimum, the maximum and the counts from the view it made before.
HISTOGRAM_RANGE = """
    import sys, warnings
    import numpy as np
    import hotkernels

    warnings.simplefilter("ignore")              # NumPy 2.5 deprecates setting a dtype
    hotkernels.install()

    def call():
        a = np.random.default_rng(1).normal(size=100_000)
        seen = []

        def retype(frame, event, arg):
            # NumPy 2.6 replaced `_amin` in `_get_outer_edges` with C `np.minmax`.
            if not seen and frame.f_code.co_name in ("_amin", "_get_outer_edges"):
                seen.append(event)
                a.dtype = np.int8
        sys.setprofile(retype)
        try:
            return *np.histogram(a), len(seen)
        finally:
            sys.setprofile(None)

    with_kernels = call()
    taken = sum(row.calls for row in hotkernels.report().kernels if row.name == "histogram_f64")
    hotkernels.uninstall()
    alone = call()
    assert with_kernels[2] == alone[2] == 1, "the profiler never saw the minimum"
    for ours, theirs in zip(with_kernels, alone):
        np.testing.assert_array_equal(ours, theirs)
    assert taken == 1, taken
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


@pytest.mark.parametrize("code", ["d", "f"], ids=["float64", "float32"])
def test_masked_fill_stores_to_an_element_once(code: str) -> None:
    """`x[mask] = v` does not store to an element again after another process has written it."""
    _run(FILL_ONCE, code=code)


@pytest.mark.parametrize("bins, repeats", [(1000, False), (1000, True), (5000, False)],
                         ids=["four_tables", "eight_tables", "one_table"])
def test_bincount_of_an_array_another_thread_refreshes(bins: int, repeats: bool) -> None:
    """`np.bincount` on int16 stays inside its counters while the array changes."""
    _run(BINCOUNT, bins=bins, repeats=repeats)


@pytest.mark.parametrize("nans", [False, True], ids=["two_points", "nan_queries"])
def test_interp_of_points_another_thread_moves(nans: bool) -> None:
    """`np.interp` stays inside its tables while the first sample point changes."""
    _run(INTERP_TWO_POINTS, nans=nans)


@pytest.mark.parametrize("change", ["shrink_x", "fold_x", "shrink_xp", "fold_xp", "retype_x", "shrink_float32_x",
                                    "double_float32_xp", "nan_in_int64_xp", "fold_converted_xp", "fold_converted_fp",
                                    "retype_converted_xp", "retype_converted_fp", "swap_converted_fp",
                                    "empty_x_and_xp", "empty_all", "narrow_converted_fp", "refill_read_only_fp",
                                    "nan_in_xp_and_add", "interrupt_once"])
def test_interp_whose_error_handler_changes_an_argument(change: str) -> None:
    """`np.interp` gives NumPy's result when converting an argument runs Python code that changes another, or raises."""
    _run(INTERP_HANDLER, change=change)


@pytest.mark.parametrize("script", [HISTOGRAM_HANDLER, HISTOGRAM_RANGE], ids=["edges", "minimum"])
def test_histogram_of_an_array_given_another_type(script: str) -> None:
    """`np.histogram` counts the array it was given when its type changes while the edges or the range are found."""
    _run(script)
