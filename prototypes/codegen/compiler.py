"""Compiling a loop with LLVM, and calling it on the package's worker pool."""
from __future__ import annotations

import ctypes
import platform
import sys
import time
from dataclasses import dataclass

import llvmlite
import llvmlite.binding as llvm
import numpy as np

from hotkernels import _pool

# The instructions generated code may use: this repository's rule for x86-64 kernels.
PROCESSOR = "x86-64-v3"
# A feature of that level that the first processors without it lack.
NEEDED_FEATURE = "avx2"
# The passes run on a module. Level 1 cleans up addresses and loops; there is nothing for a vectoriser to find.
PASSES, SELECTION = 1, 2
# The capsule with the pool's C functions, and the version of its layout read here (`_pool/hk_pool.h`).
POOL_CAPSULE, POOL_VERSION = b"hotkernels._pool._C_API", 2


class _PoolAPI(ctypes.Structure):
    """`hk_pool_api` of `_pool/hk_pool.h`, as far as it is used."""

    _fields_ = [("version", ctypes.c_int), ("max_threads", ctypes.c_int), ("dispatch", ctypes.c_void_p)]


class _Ufunc(ctypes.Structure):
    """`PyUFuncObject` of NumPy's `ufuncobject.h` after the object's own header, as far as it is used."""

    _fields_ = [("nin", ctypes.c_int), ("nout", ctypes.c_int), ("nargs", ctypes.c_int), ("identity", ctypes.c_int),
                ("functions", ctypes.POINTER(ctypes.c_void_p)), ("data", ctypes.POINTER(ctypes.c_void_p)),
                ("ntypes", ctypes.c_int), ("reserved1", ctypes.c_int), ("name", ctypes.c_char_p),
                ("types", ctypes.POINTER(ctypes.c_char))]


@dataclass
class Loop:
    """One compiled loop."""

    # The address of `job`.
    address: int
    # How long compiling took, writing the module left out, in seconds.
    seconds: float
    # What owns the machine code.
    engine: llvm.ExecutionEngine


def unsupported() -> str:
    """Say why nothing can be generated on this machine.

    Returns:
        The reason, or an empty string when generated loops can run here.
    """
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return f"generated loops are written for x86-64 Linux, and this is {platform.machine()} {sys.platform}"
    if not llvm.get_host_cpu_features().get(NEEDED_FEATURE):
        return f"the processor has no {NEEDED_FEATURE}"
    if not all(ufunc_loop(ufunc) for ufunc in (np.log, np.arctan2)):
        return "NumPy's ufuncs are not laid out as expected"
    return ""


def compile_loop(text: str) -> Loop:
    """Compile a module that has a function `job`.

    Args:
        text: The module, as LLVM's text.

    Returns:
        The loop. Its machine code lives as long as the object does.
    """
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    started = time.perf_counter()
    module = llvm.parse_assembly(text)
    module.verify()
    builder = llvm.create_pass_builder(_machine(), llvm.create_pipeline_tuning_options(speed_level=PASSES))
    builder.getModulePassManager().run(module, builder)
    engine = llvm.create_mcjit_compiler(module, _machine())
    engine.finalize_object()
    return Loop(engine.get_function_address("job"), time.perf_counter() - started, engine)


def assembly(text: str) -> str:
    """Return the assembly of a module, compiled as `compile_loop` compiles it.

    Args:
        text: The module, as LLVM's text.

    Returns:
        The assembly, for a person to read.
    """
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    module, machine = llvm.parse_assembly(text), _machine()
    builder = llvm.create_pass_builder(machine, llvm.create_pipeline_tuning_options(speed_level=PASSES))
    builder.getModulePassManager().run(module, builder)
    return machine.emit_assembly(module)


def _machine() -> llvm.TargetMachine:
    """Return a new description of the processor. An engine takes the one it is given for itself."""
    return llvm.Target.from_default_triple().create_target_machine(cpu=PROCESSOR, opt=SELECTION)


def ufunc_loop(ufunc: np.ufunc) -> tuple[int, int] | None:
    """Find the inner loop a ufunc has for float64 alone.

    It is read each time: `hotkernels.install()` may have put a kernel in its
    place, and then the loop called is the one NumPy would call.

    Args:
        ufunc: The ufunc.

    Returns:
        (the address of the loop, the data pointer it is called with), or None when the ufunc has no such loop or
        its memory does not look like a ufunc's.
    """
    inside = _Ufunc.from_address(id(ufunc) + object.__basicsize__)
    if inside.nin != ufunc.nin or inside.nargs != ufunc.nargs or inside.ntypes != ufunc.ntypes \
            or inside.name != ufunc.__name__.encode():
        return None
    wanted = "d" * ufunc.nin + "->" + "d" * ufunc.nout
    if wanted not in ufunc.types:
        return None
    index = ufunc.types.index(wanted)
    return inside.functions[index], (inside.data[index] or 0) if inside.data else 0


def _pool_dispatch() -> ctypes._CFuncPtr:
    """Return the pool's `dispatch_nogil`, which `ctypes` calls without the interpreter lock."""
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    api = _PoolAPI.from_address(get(_pool._C_API, POOL_CAPSULE))
    if api.version != POOL_VERSION:
        raise RuntimeError(f"hotkernels._pool has version {api.version} of its functions, not {POOL_VERSION}")
    return ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p,
                            ctypes.POINTER(ctypes.c_uint))(api.dispatch)


_dispatch = _pool_dispatch()


def run(loop: Loop, context: bytes, threads: int) -> int:
    """Run a loop.

    Args:
        loop: The loop.
        context: What `emit.Layout.pack` wrote.
        threads: How many threads to divide it among, the calling one included.

    Returns:
        The floating-point exceptions raised on any thread, as the processor's bits. The calling thread's own flags
        are clear afterwards.
    """
    raised = ctypes.c_uint(0)
    if _dispatch(threads, loop.address, context, ctypes.byref(raised)):
        raise RuntimeError(f"a generated loop failed (llvmlite {llvmlite.__version__})")
    return raised.value
