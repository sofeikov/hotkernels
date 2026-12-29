"""Tests that small arrays are overwritten only when nothing else can reach them.

`install()` and the lazy layer's C core write the result of an operator into
the memory of an operand that is a temporary. An array that a weak reference
still reaches is not one, and neither is an array of a call that another
thread, or a hook of the interpreter, makes while the call sites are being
learned. See "Temporary-array elision" in `docs/ufunc-lane-design.md`.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import weakref
from typing import Any, Callable, Iterator

import numpy as np
import pytest

import hotkernels

# Elements in the arrays of these tests: far below the 16,384 up to which the
# small-array lane takes a call.
SIZE = 8
# Operations made on the result of a call, one per way the interpreter reaches
# a ufunc: an operator with the temporary on either side, a unary operator, a
# power, and the ufunc itself.
OPERATIONS: dict[str, Callable[[Callable[[], np.ndarray]], np.ndarray]] = {
    "left": lambda make: make() * 0.5,
    "right": lambda make: 0.5 * make(),
    "array": lambda make: make() + np.ones(SIZE),
    "unary": lambda make: -make(),
    "power": lambda make: make() ** 2,
    "ufunc": lambda make: np.sqrt(make()),
}
# Seconds a script of its own process may take.
SCRIPT_TIMEOUT_S = 120

# Another thread makes a call whose operands only a tuple holds, again and
# again, while hotkernels is installed. The thread runs the code through
# `exec`, as a notebook cell runs. It switches with the installing thread at
# Python's own pace: a faster one makes `install()` crawl on a small machine.
THREAD_SCRIPT = """
    import threading
    import numpy as np
    import hotkernels

    warm = (np.full(8, 3.0), np.full(8, 2.0))
    done = threading.Event()
    code = "while not done.is_set(): np.multiply(*warm)"
    thread = threading.Thread(target=exec, args=(code, {"np": np, "warm": warm, "done": done}), daemon=True)
    thread.start()
    hotkernels.install()
    done.set()
    thread.join()
    pair = (np.full(8, 3.0), np.full(8, 2.0))
    exec("for _ in range(3): np.multiply(*pair)", {"np": np, "pair": pair})
    assert float(warm[0][0]) == 3.0, warm
    assert float(pair[0][0]) == 3.0, pair
"""

# A profile function makes such a call on the very thread that installs
# hotkernels, between the calls the installation makes itself.
SAME_THREAD_SCRIPT = """
    import sys
    import numpy as np
    import hotkernels

    warm = (np.full(8, 3.0), np.full(8, 2.0))
    call = compile("np.multiply(*warm)", "<profile>", "exec")
    names = {"np": np, "warm": warm}
    sys.setprofile(lambda frame, event, arg: exec(call, names))
    hotkernels.install()
    sys.setprofile(None)
    pair = (np.full(8, 3.0), np.full(8, 2.0))
    exec("for _ in range(3): np.multiply(*pair)", {"np": np, "pair": pair})
    assert float(warm[0][0]) == 3.0, warm
    assert float(pair[0][0]) == 3.0, pair
"""

# The same on the lazy layer's strict arrays, whose C core learns its call
# sites at the first small operation.
LAZY_SAME_THREAD_SCRIPT = """
    import operator, sys
    import hotkernels

    lazy = hotkernels.get_lazy(strict=True)
    hotkernels.fuse.enable()
    warm = (lazy.ones(8), lazy.ones(8))
    call = compile("operator.mul(*warm)", "<profile>", "exec")
    names = {"operator": operator, "warm": warm}
    sys.setprofile(lambda frame, event, arg: exec(call, names))
    warm[0] + warm[1]
    sys.setprofile(None)
    pair = (lazy.ones(8) * 3.0, lazy.ones(8) * 2.0)
    exec("for _ in range(3): operator.mul(*pair)", {"operator": operator, "pair": pair})
    first, = hotkernels.gather(pair[0])
    assert float(first[0]) == 3.0, first
"""


# The lazy layer's core learns its call sites in the middle of the first small
# operation. Python code that runs meanwhile, here a profiler's and in a real
# program another thread's, shrinks an operand that the core has tested already.
LAZY_RESIZE_SCRIPT = """
    import sys
    import numpy as np
    import hotkernels

    N = 1000
    lazy = hotkernels.get_lazy(strict=True)
    hotkernels.fuse.enable()
    x, y = lazy.ones(N), np.full(N, 2.0)
    kept = []

    def shrink(frame, event, arg):
        if not kept and frame.f_code.co_filename == "<string>" and frame.f_back is not None:
            y.resize(1, refcheck=False)
            kept.extend(np.full(N, 1e300) for _ in range(20))    # takes the memory given back
    sys.setprofile(shrink)
    total = x + y
    sys.setprofile(None)
    total, = hotkernels.gather(total)
    assert kept, "nothing ran during the operation"
    assert (total == 3.0).all(), total
"""


@pytest.fixture
def installed() -> Iterator[None]:
    """Run a test with hotkernels installed, and take it out afterwards."""
    hotkernels.install()
    yield
    hotkernels.uninstall()


def _kept_weakly(operation: Callable[[Callable[[], Any]], Any], make: Callable[[], Any]) -> tuple[Any, np.ndarray]:
    """Run an operation on an array that only a weak reference holds besides the call.

    Args:
        operation: One of OPERATIONS, given the function that makes its operand.
        make: Makes the array.

    Returns:
        What the weak reference gives after the operation, or None when the
        array is gone, and the operation's result, which is kept alive so
        that a result written into the array keeps the array alive too.
    """
    references: list[weakref.ref] = []

    def cached() -> Any:
        """Make the array and note a weak reference to it."""
        array = make()
        references.append(weakref.ref(array))
        return array

    result = operation(cached)
    return references[0](), result


@pytest.mark.parametrize("name", OPERATIONS)
def test_weakly_referenced_array_is_not_reused(installed: None, name: str) -> None:
    """An array a weak reference reaches is freed after the call, as with NumPy, and never holds the result."""
    left, result = _kept_weakly(OPERATIONS[name], lambda: np.full(SIZE, 4.0))
    assert left is None
    hotkernels.uninstall()
    np.testing.assert_array_equal(result, OPERATIONS[name](lambda: np.full(SIZE, 4.0)))


def test_weak_cache_keeps_its_values(installed: None) -> None:
    """A `WeakValueDictionary` cache gives the values it was given while a result made from them is alive."""
    cache: weakref.WeakValueDictionary[int, np.ndarray] = weakref.WeakValueDictionary()

    def window(n: int) -> np.ndarray:
        """Return the cached window of `n` points, making it when the cache has none."""
        array = cache.get(n)
        if array is None:
            array = cache[n] = np.hanning(n)
        return array

    expected = np.hanning(5)
    half = window(5) * 0.5
    np.testing.assert_array_equal(window(5), expected)
    np.testing.assert_array_equal(half, expected / 2)


def test_temporary_is_still_reused(installed: None) -> None:
    """A temporary with no weak reference is overwritten, which is what makes chained operators fast.

    The operation is an array plus a number: Ubuntu's CPython calls NumPy for
    that from a place of its own, which the calibration has to learn too.
    """
    addresses: list[int] = []

    def fresh() -> np.ndarray:
        """Make an array and note where its elements are."""
        array = np.full(SIZE, 4.0)
        addresses.append(array.ctypes.data)
        return array

    result = fresh() + 1.0
    assert result.ctypes.data == addresses[0]


def test_lazy_core_does_not_reuse_weakly_referenced_array() -> None:
    """The lazy layer's own operators leave an array that a weak reference reaches alone.

    The arrays are strict: small results are then `LazyArray`s, which only the
    core reuses. Its count shows that it does reuse one nothing refers to, so
    that the test cannot pass because the core stood aside.
    """
    lazy = hotkernels.get_lazy(strict=True)
    core = pytest.importorskip("hotkernels._core")
    hotkernels.fuse.enable()
    try:
        ones = lazy.ones(SIZE)
        before = core.elide_count()
        for _ in range(3):  # the core learns its call sites at the first operation
            (ones + 1.0) * ones
        after = core.elide_count()
        assert after > before
        left, result = _kept_weakly(lambda make: make() * ones, lambda: ones + 1.0)
        assert left is None
        assert core.elide_count() == after
        values, = hotkernels.gather(result)
        np.testing.assert_array_equal(values, np.full(SIZE, 2.0))
    finally:
        hotkernels.fuse.disable()


@pytest.mark.parametrize("script", [THREAD_SCRIPT, SAME_THREAD_SCRIPT, LAZY_SAME_THREAD_SCRIPT, LAZY_RESIZE_SCRIPT],
                         ids=["other_thread", "same_thread", "lazy_same_thread", "lazy_resize"])
def test_calibration_beside_other_python_code(script: str) -> None:
    """What runs while the call sites are being learned makes no operation read or write a wrong place."""
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True,
                          timeout=SCRIPT_TIMEOUT_S)
    assert done.returncode == 0, done.stderr
