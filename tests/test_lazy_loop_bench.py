"""Phase 0 contract and differential harness for the loop microbenchmark suite (#541).

The harness runs each case with plain NumPy, eager `hotkernels.install()`,
`lazy+fuse`, and `lazy+fuse+replay`, and compares results, dtypes, warnings,
exceptions and mutated inputs bit for bit. It also checks the mid-loop
floating-point warning/exception rollback contract on a compiled tape.
"""
from __future__ import annotations

import struct
import warnings
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import pytest

import hotkernels
from prototypes.lazy import array, fuse, get_lazy, replay
from prototypes.lazy.programs import corpus, loop_bench, replay_time
from prototypes.lazy.programs.corpus import SMALL

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="loop replay contract tests need a CPython 3.12-3.14 GIL build",
)


@dataclass
class Outcome:
    """What one way did on one call: result, inputs after call, warnings and exception."""

    # The returned value, with lazy arrays gathered.
    result: Any
    # The inputs as the function saw them after the call, with lazy arrays gathered.
    inputs: Any
    # Captured warnings as (category, message) pairs.
    warnings: list[tuple[type[Warning], str]]
    # Exception as (type, message), or None when the call returned.
    error: tuple[type[BaseException], str] | None


def _gather_value(value: Any) -> Any:
    """Gather every lazy array in a nested result or input tuple.

    Args:
        value: An array, scalar, tuple or list.

    Returns:
        The same structure with every LazyArray replaced by its value.
    """
    if isinstance(value, array.LazyArray):
        return value.gather()
    if isinstance(value, tuple):
        return tuple(_gather_value(item) for item in value)
    if isinstance(value, list):
        return [_gather_value(item) for item in value]
    return value


def _capture(call: Any, inputs: Any) -> Outcome:
    """Run one call, capturing warnings, exceptions and gathered values.

    Args:
        call: Zero-argument callable returning the result.
        inputs: The cloned inputs the call works on, captured even if it raises.

    Returns:
        The captured outcome.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        error: tuple[type[BaseException], str] | None = None
        result: Any = None
        try:
            result = _gather_value(call())
        except Exception as exc:  # noqa: BLE001 - the contract compares the exact exception
            error = (type(exc), str(exc))
    return Outcome(
        result=result,
        inputs=_gather_value(inputs),
        warnings=[(warning.category, str(warning.message)) for warning in caught],
        error=error,
    )


def _same_value(actual: Any, expected: Any, where: str) -> None:
    """Assert two values match in type, shape, dtype and exact bytes/bits.

    Args:
        actual: Value produced by one way.
        expected: Reference value from plain NumPy.
        where: Context for an assertion message.
    """
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray), f"{where}: expected ndarray, got {type(actual)}"
        assert actual.dtype == expected.dtype, f"{where}: dtype {actual.dtype} != {expected.dtype}"
        assert actual.shape == expected.shape, f"{where}: shape {actual.shape} != {expected.shape}"
        assert actual.tobytes() == expected.tobytes(), f"{where}: bytes differ"
    elif isinstance(expected, tuple):
        assert isinstance(actual, tuple), f"{where}: expected tuple, got {type(actual)}"
        assert len(actual) == len(expected), f"{where}: tuple length differs"
        for index, (one, other) in enumerate(zip(actual, expected)):
            _same_value(one, other, f"{where}[{index}]")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{where}: expected list, got {type(actual)}"
        assert len(actual) == len(expected), f"{where}: list length differs"
        for index, (one, other) in enumerate(zip(actual, expected)):
            _same_value(one, other, f"{where}[{index}]")
    elif isinstance(expected, np.generic):
        assert type(actual) is type(expected), f"{where}: scalar type {type(actual)} != {type(expected)}"
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes(), f"{where}: scalar bytes differ"
    elif isinstance(expected, float):
        assert type(actual) is type(expected), f"{where}: float type {type(actual)} != {type(expected)}"
        assert struct.pack("=d", actual) == struct.pack("=d", expected), f"{where}: float bits differ"
    else:
        assert type(actual) is type(expected), f"{where}: type {type(actual)} != {type(expected)}"
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"


def _same_outcome(actual: Outcome, expected: Outcome, where: str) -> None:
    """Assert two outcomes match in result, mutated inputs, warnings and exception.

    Args:
        actual: Outcome from the way under test.
        expected: Outcome from plain NumPy.
        where: Context prefix for assertion messages.
    """
    if expected.error is not None or actual.error is not None:
        assert actual.error == expected.error, f"{where}: exception {actual.error} != {expected.error}"
    else:
        _same_value(actual.result, expected.result, f"{where}.result")
    _same_value(actual.inputs, expected.inputs, f"{where}.inputs")
    assert actual.warnings == expected.warnings, f"{where}: warnings {actual.warnings} != {expected.warnings}"


def _run_module(case: loop_bench.LoopCase, np_module: Any, inputs: tuple) -> Outcome:
    """Clone a case's inputs for one module and run it once.

    Args:
        case: The loop case.
        np_module: The module or stand-in the way computes with.
        inputs: Plain NumPy inputs.

    Returns:
        The captured outcome, including inputs mutated before an exception.
    """
    copied = loop_bench.clone_inputs(inputs, np_module)
    return _capture(lambda: loop_bench.run_cloned(case, np_module, copied), copied)


def _run_numpy(case: loop_bench.LoopCase, inputs: tuple) -> Outcome:
    """Run a case eagerly on plain NumPy.

    Args:
        case: The loop case.
        inputs: Its inputs.

    Returns:
        The captured outcome.
    """
    return _run_module(case, np, inputs)


def _run_installed(case: loop_bench.LoopCase, inputs: tuple) -> Outcome:
    """Run a case eagerly under `hotkernels.install()`.

    Args:
        case: The loop case.
        inputs: Its inputs.

    Returns:
        The captured outcome.
    """
    with hotkernels.enabled():
        return _run_numpy(case, inputs)


def _run_lazy(case: loop_bench.LoopCase, inputs: tuple, with_replay: bool) -> Outcome:
    """Run a case with the lazy stand-in and fusion, optionally with replay and warm-up.

    Args:
        case: The loop case.
        inputs: Its inputs.
        with_replay: Whether to enable PEP 523 replay and run two warm-up calls first.

    Returns:
        The captured outcome of the final call.
    """
    replay.disable()
    replay.clear()
    with hotkernels.enabled():
        assert fuse.enable(install=False), "the fused kernels are not built"
        lazy_np = get_lazy()
        try:
            calls = 2 if with_replay else 0
            if with_replay:
                replay.enable()
                for _ in range(calls):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            loop_bench.run_inputs(case, lazy_np, inputs)
                        except Exception:  # noqa: BLE001 - warm-up errors are expected for flag cases
                            pass
            return _run_module(case, lazy_np, inputs)
        finally:
            replay.disable()
            fuse.disable()


@pytest.fixture(autouse=True)
def _clean_replay() -> Iterator[None]:
    """Keep replay and fusion clean around every test."""
    replay.disable()
    replay.clear()
    fuse.disable()
    yield
    replay.disable()
    replay.clear()
    fuse.disable()


def test_suite_covers_contract_classes_and_has_unique_names() -> None:
    """Every case has a valid class/behavior, and the suite covers the required shapes."""
    cases = loop_bench.cases()
    names = [case.name for case in cases]
    assert len(names) == len(set(names))
    for case in cases:
        assert case.classification in loop_bench.CLASSES, case.name
        assert case.expected in loop_bench.BEHAVIORS, case.name
        assert set(case.sizes) == {corpus.SMALL, corpus.LARGE}, case.name
    assert {case.classification for case in cases} >= {
        loop_bench.INDEPENDENT, loop_bench.REDUCTION, loop_bench.RECURRENCE,
        loop_bench.STENCIL, loop_bench.UNKNOWN, loop_bench.CONTROL_FLOW,
    }
    assert {case.expected for case in cases} == set(loop_bench.BEHAVIORS)
    required = {
        "independent_elementwise", "independent_row_reduction", "scalar_recurrence",
        "array_recurrence", "stencil_1d", "stencil_2d", "stencil_3d",
        "double_buffered_step", "order_sensitive_reduction", "invariant_if",
        "data_dependent_if", "indirect_index", "overlapping_views", "mid_loop_divide",
        "rejected_while", "rejected_break", "rejected_dynamic_bound",
        "rejected_list_iteration",
    }
    assert set(names) == required


@pytest.mark.parametrize("case", loop_bench.cases(), ids=lambda case: case.name)
def test_loop_bench_differential_all_ways(case: loop_bench.LoopCase) -> None:
    """Every way matches plain NumPy in result, dtypes, warnings, exceptions and mutated inputs."""
    inputs = case.make(SMALL)
    expected = _run_numpy(case, inputs)
    for way, call in (
        ("installed", lambda: _run_installed(case, inputs)),
        ("lazy+fuse", lambda: _run_lazy(case, inputs, with_replay=False)),
        ("replay", lambda: _run_lazy(case, inputs, with_replay=True)),
    ):
        actual = call()
        _same_outcome(actual, expected, f"{case.name}/{way}")


def _run_under_errstate(case: loop_bench.LoopCase, way: str, inputs: tuple, action: str) -> Outcome:
    """Run one case under a NumPy errstate action, warm-up first if replaying.

    Args:
        case: The loop case.
        way: "numpy" or "replay".
        inputs: Inputs for the final call.
        action: The `divide` errstate action, "warn" or "raise".

    Returns:
        The captured outcome of the final call.
    """
    with np.errstate(divide=action):
        if way == "numpy":
            return _run_numpy(case, inputs)
        replay.disable()
        replay.clear()
        try:
            replay.enable()
            clean = case.make(SMALL)
            clean = (clean[0], np.ones_like(clean[1]))
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(2):
                    loop_bench.run_inputs(case, np, clean)
            return _run_module(case, np, inputs)
        finally:
            replay.disable()


def test_mid_loop_warning_and_exception_rollback() -> None:
    """A compiled tape hitting a watched divide flag warns or raises exactly like NumPy, with one mutation."""
    case = {each.name: each for each in loop_bench.cases()}["mid_loop_divide"]
    inputs = case.make(SMALL)
    for action in ("warn", "raise"):
        expected = _run_under_errstate(case, "numpy", inputs, action)
        actual = _run_under_errstate(case, "replay", inputs, action)
        _same_outcome(actual, expected, f"mid_loop_divide/{action}")
        if action == "raise":
            assert actual.error is not None and issubclass(actual.error[0], FloatingPointError)


def test_loop_bench_programs_are_in_corpus_by_name() -> None:
    """The suite is reachable through `corpus.by_name('loop_bench')` for the timing tools."""
    found = corpus.by_name(["loop_bench"])
    assert [program.name for program in found] == [case.name for case in loop_bench.cases()]


def test_replay_time_renders_tape_and_warmup_columns() -> None:
    """`replay_time`'s table reports the Phase 0 columns for a measured row."""
    row = replay_time.Row("case", "small")
    row.timings = {
        replay_time.NUMPY: 2_000_000,
        replay_time.INSTALLED: 1_500_000,
        replay_time.LAZY_FUSED: 1_400_000,
        replay_time.REPLAY: 1_000_000,
    }
    row.replay_hits = 10
    row.replay_tapes = 1
    row.tape_ops = 42
    row.warmup_ns = 500_000
    row.bit_exact = True
    text = replay_time.render([row], corpus.SMALL, 5)
    assert "tape ops" in text and "warm ms" in text and "exact" in text
    assert "42" in text and "0.50" in text and "yes" in text
