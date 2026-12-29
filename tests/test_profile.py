"""Tests of `hotkernels.profile()`: what it records of NumPy calls, and what the binding says of the calls it left.

The naming and bucketing helpers are tested everywhere. The tests that need
the binding are skipped where hotkernels does not install, and the ones that
watch calls where Python has no sys.monitoring (3.11).
Run with `uv run --group dev pytest tests`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import weakref
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

import hotkernels
from hotkernels import usage
from hotkernels.environment import unsupported_reason

# Whether the binding is installed and calls can be watched here.
INSTALLS = unsupported_reason() is None
WATCHES = usage.can_watch()
needs_binding = pytest.mark.skipif(not INSTALLS, reason="hotkernels does not install here")
needs_monitoring = pytest.mark.skipif(not WATCHES, reason="this Python has no sys.monitoring")

# The binding's sources, which the build-time table of declines is read from.
BINDING_DIR = Path(__file__).resolve().parent.parent / "hotkernels" / "src" / "hotkernels" / "_binding"
# A decline, a count left to NumPy, or a loop's hook leaving a call, as
# written in the binding's sources, outside a macro's definition.
PLACE = re.compile(r"HK_DECLINE\(|hk_pass\(|hk_pass_through\(|HK_LEAVE\(")
# Elements of the arctan2 and remainder calls below: more than the ufunc lane
# takes (LANE_MAX_ELEMENTS in hook_ufunc.c), so the lane hands them on to
# NumPy, whose loop is hooked.
LOOP_ELEMENTS = 1 << 16
# Columns of the matrix whose column is the strided operand.
LOOP_COLUMNS = 8
# np.interp's kernel takes at most this many sample points per query
# (INTERP_MAX_POINTS_PER_QUERY in hook_function.c); the test exceeds it.
INTERP_POINTS = 300


@pytest.fixture
def installed():
    """Install hotkernels for one test, and take it away again after."""
    hotkernels.install()
    yield
    hotkernels.uninstall()


def _rows(profile: hotkernels.Profile, name: str) -> list[usage.CallRecord]:
    """Return a profile's rows of one NumPy call.

    Args:
        profile: An ended profile.
        name: The call's name, as "np.cumsum".

    Returns:
        Its rows, in the profile's order.
    """
    return [call for call in profile.usage.calls if call.name == name]


# ------------------------------------------------------------ the helpers

@pytest.mark.parametrize("n, bucket", [
    (0, (0, 0)), (1, (1, 3)), (3, (1, 3)), (4, (4, 15)), (15, (4, 15)), (16, (16, 63)),
    (1024, (1024, 4095)), (4095, (1024, 4095)), (4 ** 12 - 1, (4 ** 11, 4 ** 12 - 1)),
    (4 ** 12, (4 ** 12, None)), (10 ** 9, (4 ** 12, None)),
])
def test_size_buckets_are_powers_of_four(n, bucket):
    """An element count falls in the bucket of the largest power of four not above it."""
    assert usage.size_bucket(n) == bucket


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 7, 8, 63, 64, 65, 1000, 4 ** 12 - 1, 4 ** 12, 4 ** 13 + 5])
def test_an_argument_is_put_in_the_bucket_of_its_element_count(n):
    """What the watcher keeps of an array, its bit length, gives the same bucket as the count itself."""
    argument = usage._argument(usage._describe(np.empty(n)))
    assert argument.size == usage.size_bucket(n)
    assert argument.elements == "float64"
    assert argument.type == "ndarray"


def test_arguments_are_described_by_layout_and_not_by_value():
    """A layout is read from the flags, and what is not an array is only its type."""
    matrix = np.zeros((4, 6))
    assert usage._argument(usage._describe(matrix)).layout == usage.C_ORDER
    assert usage._argument(usage._describe(matrix.T)).layout == usage.F_ORDER
    assert usage._argument(usage._describe(matrix[:, ::2])).layout == usage.STRIDED
    assert usage._argument(usage._describe(np.array(1.5))).layout == usage.ZERO_DIMENSIONAL
    assert usage._argument(usage._describe(np.float32(2))) == usage.Argument("float32", "float32")
    assert usage._argument(usage._describe([1, 2])) == usage.Argument("list")


@pytest.mark.parametrize("callable_, named", [
    (np.add, ("np.add", usage.UFUNC)),
    (np.cumsum, ("np.cumsum", usage.FUNCTION)),
    (np.linalg.norm, ("np.linalg.norm", usage.FUNCTION)),
    (np.empty, ("np.empty", usage.FUNCTION)),
    (np.ndarray.sum, ("ndarray.sum", usage.METHOD)),
    (np.zeros(3).sum, ("ndarray.sum", usage.METHOD)),
    (np.random.default_rng(0).random, ("Generator.random", usage.METHOD)),
    (np.isscalar, ("np.isscalar", usage.FUNCTION)),
    (len, None),
    (json.dumps, None),
    (np.float64, None),
    (np.dtype, None),
])
def test_callables_are_named_as_a_user_writes_them(callable_, named):
    """NumPy's functions, ufuncs and methods get the names a user writes; anything else is not NumPy's."""
    assert usage._name(callable_) == named


def test_callers_are_named_without_their_files():
    """A call is attributed to NumPy, an installed package, or the user's code, never to a path."""
    packages = (os.sep + "venv" + os.sep + "site-packages" + os.sep,)
    stdlib = os.sep + "python" + os.sep + "lib" + os.sep
    assert usage._caller(usage.NUMPY_DIR + "lib/_function_base_impl.py", packages, stdlib) is None
    assert usage._caller(packages[0] + "skimage/exposure/exposure.py", packages, stdlib) == "skimage"
    assert usage._caller(packages[0] + "six.py", packages, stdlib) == "six"
    assert usage._caller(stdlib + "statistics.py", packages, stdlib) == usage.STANDARD_LIBRARY
    assert usage._caller("<string>", packages, stdlib) == usage.YOUR_CODE
    assert usage._caller("/home/someone/analysis/run.py", packages, stdlib) == usage.YOUR_CODE


# ------------------------------------------------------------ the binding

@needs_binding
def test_every_place_the_binding_declines_is_in_the_installed_table():
    """The build-time table names a function for every decline and count in the binding's sources."""
    table = json.loads(resources.files("hotkernels").joinpath(usage.DECLINE_TABLE).read_text())
    missing = []
    for source in sorted(BINDING_DIR.glob("*.c")):
        if source.name in ("module.c", "profile.c"):
            continue
        for number, line in enumerate(source.read_text().splitlines(), start=1):
            code = line.lstrip()
            if PLACE.search(line) and not code.startswith(("//", "#", "*")) and not line.rstrip().endswith("\\"):
                entry = table.get(source.name, {}).get(str(number))
                if entry is None or not entry["function"]:
                    missing.append(f"{source.name}:{number}")
    assert not missing


@needs_binding
def test_nothing_is_recorded_while_no_profile_runs(installed):
    """With profiling off a pass is only counted: no watched call is given an outcome."""
    from hotkernels import _binding

    _binding.profile_mark()
    np.cumsum(np.arange(64.0)[::2])
    assert _binding.profile_outcome() is None


@needs_binding
def test_a_hooked_call_left_to_numpy_names_the_condition(installed):
    """np.interp over more sample points than its kernel takes per query names that test."""
    xp = np.linspace(0.0, 1.0, INTERP_POINTS)
    with hotkernels.profile() as profile:
        np.interp(np.array([0.5]), xp, xp)
    [left] = [entry for entry in profile.usage.left_to_numpy if entry.operation == "interp"]
    assert left.calls == 1
    assert any("INTERP_MAX_POINTS_PER_QUERY" in site.condition for site in left.declined_at)
    assert all(site.file == "hook_function.c" for site in left.declined_at)


@needs_binding
def test_indexing_left_to_numpy_is_recorded_though_python_does_not_see_it(installed):
    """x[mask] is no call Python reports; the binding still records why it left it."""
    values = np.arange(64.0).astype(np.complex128)
    with hotkernels.profile() as profile:
        for _ in range(3):
            values[values.real > 10]
    left = [entry for entry in profile.usage.left_to_numpy if entry.operation == "compress"]
    assert sum(entry.calls for entry in left) == 3
    assert all(entry.declined_at for entry in left)


@needs_binding
def test_a_profile_can_run_once_at_a_time(installed):
    """A second profile inside the first is refused, and the first goes on."""
    with hotkernels.profile() as profile:
        with pytest.raises(RuntimeError):
            with hotkernels.profile():
                pass
        np.cumsum(np.arange(64, dtype=np.int64))
    assert profile.usage.kernel_calls.get("cumsum_i64") == 1


@needs_binding
def test_without_monitoring_only_the_binding_records(installed, monkeypatch):
    """On a Python without sys.monitoring the profile holds the hooked calls and says it watched nothing else."""
    monkeypatch.setattr(usage, "can_watch", lambda: False)
    with hotkernels.profile() as profile:
        np.cumsum(np.arange(64.0)[::2])
        np.cumsum(np.arange(64, dtype=np.int64))
    assert profile.usage.watched == usage.WATCHED_BINDING
    assert profile.usage.calls == ()
    assert [entry.operation for entry in profile.usage.left_to_numpy] == ["cumsum"]
    assert profile.usage.kernel_calls == {"cumsum_i64": 1}
    assert "has no sys.monitoring" in str(profile)


# ------------------------------------------------------------ watching

@needs_binding
@needs_monitoring
def test_calls_are_recorded_with_what_hotkernels_did(installed):
    """A call a kernel took, one left to NumPy, and one that reaches no hook, each in its own row."""
    taken, strided = np.arange(64, dtype=np.int64), np.arange(64.0)[::2]
    with hotkernels.profile() as profile:
        for _ in range(5):
            np.cumsum(taken)
        np.cumsum(strided)
        np.concatenate((strided, strided))
    rows = _rows(profile, "np.cumsum")
    by_outcome = {row.outcome: row for row in rows}
    assert by_outcome[usage.TAKEN].calls == 5
    assert by_outcome[usage.TAKEN].served_by == "cumsum_i64"
    assert by_outcome[usage.TAKEN].argument == usage.Argument("ndarray", "int64", (64, 255), usage.C_ORDER, 1)
    assert by_outcome[usage.TAKEN].caller == usage.YOUR_CODE
    assert by_outcome[usage.LEFT].argument.layout == usage.STRIDED
    assert by_outcome[usage.LEFT].declined_at
    [concatenate] = _rows(profile, "np.concatenate")
    assert concatenate.outcome == usage.NO_HOOK
    assert concatenate.argument.type == "tuple"
    assert all(row.seconds > 0 for row in profile.usage.calls)


@needs_binding
@needs_monitoring
def test_a_call_is_given_its_own_hook_and_not_one_numpy_reached_inside_it(installed):
    """np.histogram with weights is left to NumPy by its hook, though NumPy then runs kernels inside it."""
    values = np.random.default_rng(1).random(10000)
    with hotkernels.profile() as profile:
        np.histogram(values, 20, weights=values)
    [row] = _rows(profile, "np.histogram")
    assert row.outcome == usage.LEFT
    assert row.served_by == "histogram"


@needs_binding
@needs_monitoring
def test_a_ufunc_call_the_lane_hands_on_is_given_the_outcome_of_the_loop_hook(installed):
    """np.arctan2 and np.remainder go past the ufunc lane to their loops' hooks, which decide them.

    The lane declines a large call and hands it on to NumPy, whose loop is
    hooked on Apple Silicon. A call the loop's kernel takes, contiguous or
    strided, is taken; one the loop leaves names the loop's condition, after
    the lane's.
    """
    rng = np.random.default_rng(2)
    y, x = rng.standard_normal(LOOP_ELEMENTS), rng.standard_normal(LOOP_ELEMENTS)
    matrix = rng.standard_normal((LOOP_ELEMENTS, LOOP_COLUMNS))
    with hotkernels.profile() as profile:
        np.arctan2(y, x)
        np.arctan2(matrix[:, 1], matrix[:, 2])
        np.remainder(y, 3.0)
        np.remainder(y, 0.0)
    if not {"atan2_f64", "remainder_f64"} <= set(profile.usage.kernel_calls):
        pytest.skip("np.arctan2 and np.remainder have no loop hook here")
    arctan2 = _rows(profile, "np.arctan2")
    assert {row.argument.layout for row in arctan2} == {usage.C_ORDER, usage.STRIDED}
    assert all(row.outcome == usage.TAKEN and row.served_by == "atan2_f64" for row in arctan2)
    by_outcome = {row.outcome: row for row in _rows(profile, "np.remainder")}
    assert by_outcome[usage.TAKEN].served_by == "remainder_f64"
    left = by_outcome[usage.LEFT].declined_at
    assert [site.file for site in left] == ["hook_ufunc.c", "hook_loop.c"]
    assert left[-1].function == "loop_remainder_f64" and left[-1].condition.startswith("!(")
    [entry] = profile.usage.left_to_numpy
    assert entry.calls == 1 and entry.declined_at == left


@needs_binding
def test_a_call_no_hook_counts_leaves_nothing_for_the_next(installed):
    """np.arctan2.reduce reaches the loop's hook past no other: what it notes does not join the next call's trail."""
    values = np.random.default_rng(3).standard_normal(LOOP_ELEMENTS)
    xp = np.linspace(0.0, 1.0, INTERP_POINTS)
    with hotkernels.profile() as profile:
        np.arctan2.reduce(values)
        np.interp(np.array([0.5]), xp, xp)
    [left] = profile.usage.left_to_numpy
    assert left.operation == "interp"
    assert all(site.file == "hook_function.c" for site in left.declined_at)


@needs_monitoring
def test_methods_ufuncs_and_threads_are_watched():
    """Methods, ufunc calls and calls made on another thread are recorded; NumPy's calls to itself are not."""
    values = np.arange(100.0)

    def work() -> None:
        """Make NumPy calls on another thread."""
        for _ in range(4):
            values.sum()

    with hotkernels.profile() as profile:
        np.add(values, values)
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        np.median(values)
    names = {call.name: call.calls for call in profile.usage.calls}
    assert names["np.add"] == 1
    assert names["ndarray.sum"] == 4
    assert names["np.median"] == 1
    # np.median calls np.partition and np.mean inside NumPy: not the program's calls.
    assert "np.partition" not in names and "np.mean" not in names


@needs_monitoring
def test_a_call_that_raises_is_recorded_and_watching_goes_on():
    """A NumPy call that raises ends its record, and the calls after it are recorded as before."""
    with hotkernels.profile() as profile:
        with pytest.raises(ValueError):
            np.reshape(np.arange(6), (4, 4))
        np.cumsum(np.arange(6))
    names = {call.name: call.calls for call in profile.usage.calls}
    assert names == {"np.reshape": 1, "np.arange": 2, "np.cumsum": 1}


@needs_monitoring
def test_the_saved_file_is_plain_data_without_paths(tmp_path):
    """The saved profile is JSON in the format of this release, naming no file and no directory."""
    out = tmp_path / "numpy-usage.json"
    with hotkernels.profile() as profile:
        np.sort(np.arange(10.0))
    profile.save(out)
    text = out.read_text()
    saved = json.loads(text)
    assert saved["format"] == usage.FORMAT_VERSION
    assert {call["name"] for call in saved["calls"]} == {"np.sort", "np.arange"}
    assert str(Path.home()) not in text and str(Path.cwd()) not in text and __file__ not in text


def test_a_profile_that_has_not_ended_cannot_be_saved(tmp_path):
    """Saving before the block ends is refused, rather than writing half a profile."""
    profile = hotkernels.profile()
    with pytest.raises(RuntimeError):
        profile.save(tmp_path / "early.json")
    with profile:
        with pytest.raises(RuntimeError):
            profile.save(tmp_path / "early.json")


@needs_binding
@needs_monitoring
def test_the_command_line_saves_a_profile_of_a_script(tmp_path):
    """python -m hotkernels --profile FILE runs the script installed and saves what it called."""
    script = tmp_path / "script.py"
    script.write_text("import numpy as np\nnp.cumsum(np.arange(1000, dtype=np.int64))\n")
    out = tmp_path / "usage.json"
    finished = subprocess.run([sys.executable, "-m", "hotkernels", "--profile", str(out), str(script)],
                              capture_output=True, text=True, check=True)
    saved = json.loads(out.read_text())
    assert saved["installed"] is True
    [cumsum] = [call for call in saved["calls"] if call["name"] == "np.cumsum"]
    assert cumsum["outcome"] == usage.TAKEN and cumsum["served_by"] == "cumsum_i64"
    assert "Saved to" in finished.stderr


def test_the_command_line_reads_the_profile_option():
    """--profile takes the next argument as its file, before the script."""
    from hotkernels.__main__ import UsageError, parse

    invocation = parse(["--profile", "out.json", "--report", "run.py", "--profile", "x"])
    assert invocation.profile == "out.json"
    assert invocation.report
    assert invocation.target == "run.py"
    assert invocation.args == ["--profile", "x"]
    assert parse(["run.py"]).profile is None
    with pytest.raises(UsageError):
        parse(["--profile"])


# ------------------------------------------------------------ issue #676 regressions

@needs_binding
@needs_monitoring
def test_python_numpy_functions_are_profiled_including_exceptions(installed):
    """Plain Python NumPy functions work under profile(), including raised errors and bad signatures."""
    data = np.arange(64, dtype=np.int64)
    with hotkernels.profile() as profile:
        np.ones(1000)
        np.full(10, 1.0)
        np.eye(4)
        np.isscalar(1)
        with pytest.raises(ValueError):
            np.ones(-1)
        with pytest.raises(TypeError):
            np.ones()
        np.cumsum(data)
    names = {call.name: call.calls for call in profile.usage.calls}
    assert names["np.ones"] == 2
    assert names["np.full"] == 1
    assert names["np.eye"] == 1
    assert names["np.isscalar"] == 1
    [cumsum] = _rows(profile, "np.cumsum")
    assert cumsum.calls == 1
    assert cumsum.outcome == usage.TAKEN


@needs_monitoring
def test_bound_method_calls_do_not_keep_arrays_alive():
    """Bound C methods and ephemeral frompyfunc ufuncs are not cached, so objects are freed."""
    shape = (500, 1000)
    kw = {"axis": 0}
    array_refs: list[weakref.ReferenceType] = []
    closure_refs: list[weakref.ReferenceType] = []
    with hotkernels.profile() as profile:
        for _ in range(10):
            arr = np.zeros(500_000)
            array_refs.append(weakref.ref(arr))
            arr.reshape(*shape)
            arr.sum(**kw)
            saved_sum = arr.sum
            saved_sum()
        del arr, saved_sum

        for _ in range(5):
            class _Marker:
                """Weak-referenceable marker captured by a frompyfunc closure."""

            marker = _Marker()
            closure_refs.append(weakref.ref(marker))

            def _wrapped(val, _m=marker):
                """Return `val` while holding `_m` in defaults."""
                return val

            np.frompyfunc(_wrapped, 1, 1)(np.arange(4, dtype=object))
        del marker, _wrapped

        assert sum(ref() is not None for ref in array_refs) == 0
        assert sum(ref() is not None for ref in closure_refs) == 0

    assert sum(ref() is not None for ref in array_refs) == 0
    assert sum(ref() is not None for ref in closure_refs) == 0
    del profile


def test_cli_keeps_script_and_module_main_for_atexit_and_threads(tmp_path):
    """Under python -m hotkernels, __main__ stays the script/module so atexit and threads can pickle its classes."""
    body = """\
import atexit, pickle, threading, time

class Result:
    v = 1

def check(label):
    try:
        pickle.dumps(Result())
        print(label, "ok", flush=True)
    except Exception as exc:
        print(label, type(exc).__name__, exc, flush=True)

atexit.register(check, "atexit")

def worker():
    time.sleep(0.05)
    check("thread")

threading.Thread(target=worker).start()
"""
    script = tmp_path / "pickle_script.py"
    script.write_text(body)
    mod_name = "pickle_mod_676"
    (tmp_path / f"{mod_name}.py").write_text(body)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}

    for args in ([str(script)], ["-m", mod_name]):
        done = subprocess.run(
            [sys.executable, "-m", "hotkernels", *args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = dict(line.split(" ", 1) for line in done.stdout.strip().splitlines())
        assert lines == {"atexit": "ok", "thread": "ok"}


@needs_monitoring
def test_saved_profile_hides_user_function_and_class_names(tmp_path):
    """Saved and printed profiles omit names of user functions and user classes."""
    import pandas as pd

    def kelly_fraction_v2(prob):
        """Sample user function whose name must not leak into saved profiles."""
        return 2 * prob - 1

    class SecretPortfolio:
        """Sample user class whose name must not leak into saved profiles."""

    class SecretArray(np.ndarray):
        """Sample user ndarray subclass whose name must not leak into saved profiles."""

    values = np.linspace(0, 1, 100)
    secret_arr = np.arange(10.0).view(SecretArray)
    series = pd.Series([1.0, 2.0, 3.0])

    with hotkernels.profile() as profile:
        np.vectorize(kelly_fraction_v2)(values)
        np.frompyfunc(kelly_fraction_v2, 1, 1)(values)
        np.asarray(SecretPortfolio())
        np.sum(secret_arr)
        np.asarray(series)
        np.asarray([1, 2, 3])

    out = tmp_path / "sanitized.json"
    profile.save(out)
    text = out.read_text()
    rendered = str(profile)
    for forbidden in ("kelly_fraction_v2", "SecretPortfolio", "SecretArray"):
        assert forbidden not in text
        assert forbidden not in rendered

    names = {call.name for call in profile.usage.calls}
    assert usage.VECTORIZE_NAME in names
    assert usage.FROMPYFUNC_NAME in names

    arg_types = {call.argument.type for call in profile.usage.calls}
    assert usage.USER_TYPE in arg_types
    assert usage.USER_ARRAY_TYPE in arg_types
    assert "Series" in arg_types
    assert "list" in arg_types


def test_cli_handles_symlinks_relative_file_safepath_and_profile_chdir(tmp_path):
    """python -m hotkernels matches plain python for symlinks, relative __file__, PYTHONSAFEPATH, and --profile."""
    for name in ("proj", "bin", "out", "extra"):
        (tmp_path / name).mkdir()

    (tmp_path / "proj" / "util_mod.py").write_text("def go(): return 'neighbour found'\n")
    (tmp_path / "proj" / "main_tool.py").write_text("import util_mod; print(util_mod.go())\n")
    (tmp_path / "bin" / "main_tool").symlink_to("../proj/main_tool.py")

    (tmp_path / "proj" / "data.txt").write_text("the file's text\n")
    (tmp_path / "proj" / "reads.py").write_text(
        "import os\n"
        "HERE = os.path.dirname(__file__)\n"
        "os.chdir(os.path.join('..', 'out'))\n"
        "print(open(os.path.join(HERE, 'data.txt')).read().strip())\n"
    )

    # Symlinked script can import sibling next to the real target file.
    symlink_run = subprocess.run(
        [sys.executable, "-m", "hotkernels", "bin/main_tool"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert symlink_run.stdout.strip() == "neighbour found"

    # Relative script has absolute __file__ so it survives os.chdir, and
    # relative --profile resolves against the starting working directory.
    profile_run = subprocess.run(
        [sys.executable, "-m", "hotkernels", "--profile", "rel-usage.json", "reads.py"],
        cwd=tmp_path / "proj",
        capture_output=True,
        text=True,
        check=True,
    )
    assert profile_run.stdout.strip() == "the file's text"
    assert (tmp_path / "proj" / "rel-usage.json").is_file()
    assert not (tmp_path / "out" / "rel-usage.json").exists()

    # PYTHONSAFEPATH preserves PYTHONPATH[0] instead of replacing sys.path[0].
    (tmp_path / "proj" / "show_path.py").write_text("import sys; print(sys.path[0])\n")
    safe_env = {**os.environ, "PYTHONSAFEPATH": "1", "PYTHONPATH": str(tmp_path / "extra")}
    safe_run = subprocess.run(
        [sys.executable, "-m", "hotkernels", "show_path.py"],
        cwd=tmp_path / "proj",
        env=safe_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert safe_run.stdout.strip() == str(tmp_path / "extra")

    # Directory containing __main__.py runs cleanly.
    app_dir = tmp_path / "app_dir"
    app_dir.mkdir()
    (app_dir / "__main__.py").write_text("print('dir-main', __package__, __file__)\n")
    dir_run = subprocess.run(
        [sys.executable, "-m", "hotkernels", str(app_dir)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "dir-main" in dir_run.stdout

    # Package run with -m executes package.__main__.
    pkg_dir = tmp_path / "pkg_676"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    (pkg_dir / "__main__.py").write_text("print('pkg-main', __package__)\n")
    pkg_env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    pkg_run = subprocess.run(
        [sys.executable, "-m", "hotkernels", "-m", "pkg_676"],
        cwd=tmp_path / "out",
        env=pkg_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert pkg_run.stdout.strip() == "pkg-main pkg_676"


def test_profile_works_without_dist_info(tmp_path):
    """profile() falls back to hotkernels.__version__ when no .dist-info directory exists."""
    site_packages = Path(importlib.util.find_spec("hotkernels").origin).parents[1]
    bare = tmp_path / "bare_site"
    bare.mkdir()
    for entry in site_packages.iterdir():
        if not (entry.name.startswith("hotkernels-") and entry.name.endswith(".dist-info")):
            (bare / entry.name).symlink_to(entry)

    code = (
        "import numpy as np, hotkernels\n"
        "hotkernels.install()\n"
        "with hotkernels.profile() as p:\n"
        "    np.argmax(np.arange(1000.0))\n"
        "print(hotkernels.__version__, p.usage.version)\n"
    )
    done = subprocess.run(
        [sys.executable, "-S", "-c", code],
        env={"PYTHONPATH": str(bare)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "0.0.0+uninstalled 0.0.0+uninstalled"


@needs_monitoring
def test_profile_swallows_custom_getattr_errors():
    """Callables whose __getattr__ raises or has side effects are not disrupted by profile()."""
    getattr_calls = []

    class Params(dict):
        """Callable dict whose __getattr__ raises KeyError for missing attributes."""

        __getattr__ = dict.__getitem__

        def __call__(self, val):
            """Multiply `val` by `self.scale`."""
            return val * self.scale

    class Guarded:
        """Callable whose __getattr__ must not be invoked by the profiler."""

        def __getattr__(self, name):
            """Record the unexpected attribute lookup and fail."""
            getattr_calls.append(name)
            raise RuntimeError(f"unexpected lookup of {name}")

        def __call__(self, val):
            """Return `val` unchanged."""
            return val

    params = Params(scale=2.0)
    guarded = Guarded()
    assert params(3.0) == 6.0
    with hotkernels.profile():
        assert params(3.0) == 6.0
        assert guarded(7) == 7
    assert getattr_calls == []


@needs_binding
@needs_monitoring
def test_bound_python_and_cython_methods_do_not_exhaust_watched_depth(installed):
    """Bound Python and Cython methods never leave open slots that hide later kernel outcomes."""
    masked = np.ma.masked_array(np.arange(10.0))
    poly = np.polynomial.Polynomial([1.0, 2.0, 3.0])
    rng = np.random.default_rng(0)
    data = np.arange(1000, dtype=np.int64)
    kw = {"axis": 0}
    rand_kw = {"size": 10}
    saved_deriv = poly.deriv

    with hotkernels.profile() as profile:
        for _ in range(40):
            masked.max(**kw)
            saved_deriv()
            rng.random(**rand_kw)
        for _ in range(5):
            np.cumsum(data)

    [cumsum] = _rows(profile, "np.cumsum")
    assert cumsum.calls == 5
    assert cumsum.outcome == usage.TAKEN
    [masked_max] = _rows(profile, "MaskedArray.max")
    assert masked_max.calls == 40
    assert masked_max.argument.type == "MaskedArray"
