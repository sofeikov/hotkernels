"""Tests for parallel safety and atomic output staging in `prototypes.lazy.build_fused`."""
from __future__ import annotations

import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

import pytest

from prototypes.lazy import build_fused

# Number of concurrent worker processes spawned for the simulated parallel build test.
FAKE_WORKERS = 4
# Number of concurrent worker processes spawned for the real clang build test.
REAL_WORKERS = 3
# Sentinel bytes written to a fake built module or pre-existing target.
SENTINEL_BYTES = b"fused-module-sentinel"
# Sentinel bytes representing an intact older module before a failed link.
EXISTING_BYTES = b"existing-good-module"
# Partial bytes written by a simulated failing link step.
PARTIAL_BYTES = b"partial-corrupt"
# Name of the fake output library used inside `tmp_path`.
FAKE_TARGET_NAME = "_fused_test.so"
# Name of the log file recording how many link invocations ran.
LINK_LOG_NAME = "links.log"
# Name of the temporary directory used inside `tmp_path` for build artifacts.
BUILD_DIR_NAME = "build"
# Sleep duration inside the fake linker so concurrent workers contend on the lock.
FAKE_LINK_DELAY_SECONDS = 0.2
# Per-worker subprocess timeout in seconds.
WORKER_TIMEOUT_SECONDS = 60

# Child-process script that exercises `build_fused.build()` with a slow fake compiler/linker.
FAKE_WORKER_SCRIPT = """
import subprocess
import sys
import time
from pathlib import Path

from prototypes.lazy import build_fused

build_dir = Path(sys.argv[1])
target_path = Path(sys.argv[2])
link_log = Path(sys.argv[3])
sentinel = sys.argv[4].encode("ascii")
delay = float(sys.argv[5])

build_fused.BUILD = build_dir
build_fused.target = lambda: target_path
orig_kernels = build_fused.kernels
build_fused.kernels = lambda: orig_kernels()[:1]

def fake_run(cmd, check=False, capture_output=False, text=False):
    out = Path(cmd[cmd.index("-o") + 1])
    if "-c" in cmd:
        out.write_bytes(b"obj")
    else:
        time.sleep(delay)
        with link_log.open("a") as handle:
            handle.write("link\\n")
        out.write_bytes(sentinel)
    return subprocess.CompletedProcess(cmd, 0, "", "")

subprocess.run = fake_run
build_fused.build()
"""

# Child-process script that exercises `build_fused.build()` with real clang in an isolated directory.
REAL_WORKER_SCRIPT = """
import sys
from pathlib import Path

from prototypes.lazy import build_fused

build_dir = Path(sys.argv[1])
target_path = Path(sys.argv[2])

build_fused.BUILD = build_dir
build_fused.target = lambda: target_path
orig_kernels = build_fused.kernels
build_fused.kernels = lambda: orig_kernels()[:1]
build_fused.build()
"""


def _wait_workers(processes: list[subprocess.Popen[str]]) -> None:
    """Wait for every worker process and fail with stderr if any exits non-zero.

    Args:
        processes: Running worker subprocesses opened with text stdout/stderr pipes.
    """
    failures: list[str] = []
    for index, proc in enumerate(processes):
        _, stderr = proc.communicate(timeout=WORKER_TIMEOUT_SECONDS)
        if proc.returncode != 0:
            failures.append(f"worker {index} exited {proc.returncode}: {stderr}")
    assert not failures, "\n".join(failures)


def test_parallel_build_serializes_and_builds_once(tmp_path: Path) -> None:
    """Concurrent callers serialize on the lock and only the first caller links."""
    build_dir = tmp_path / BUILD_DIR_NAME
    target_path = tmp_path / FAKE_TARGET_NAME
    link_log = tmp_path / LINK_LOG_NAME
    command = [
        sys.executable,
        "-c",
        FAKE_WORKER_SCRIPT,
        str(build_dir),
        str(target_path),
        str(link_log),
        SENTINEL_BYTES.decode("ascii"),
        str(FAKE_LINK_DELAY_SECONDS),
    ]
    processes = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(FAKE_WORKERS)
    ]
    _wait_workers(processes)

    assert link_log.read_text().splitlines() == ["link"]
    assert target_path.read_bytes() == SENTINEL_BYTES
    assert list(tmp_path.glob("*.tmp")) == []


def test_failed_link_preserves_existing_target_and_cleans_staged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing link leaves the prior module intact and removes its staged file.

    Args:
        tmp_path: Temporary directory provided by pytest.
        monkeypatch: Fixture used to redirect build paths and stub `subprocess.run`.
    """
    build_dir = tmp_path / BUILD_DIR_NAME
    target_path = tmp_path / FAKE_TARGET_NAME
    target_path.write_bytes(EXISTING_BYTES)
    orig_kernels = build_fused.kernels

    monkeypatch.setattr(build_fused, "BUILD", build_dir)
    monkeypatch.setattr(build_fused, "target", lambda: target_path)
    monkeypatch.setattr(build_fused, "kernels", lambda: orig_kernels()[:1])

    def failing_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Succeed for object compilation and fail after writing partial output on link.

        Args:
            cmd: Command argv passed to `subprocess.run`.
            **kwargs: Unused keyword arguments accepted by `subprocess.run`.

        Returns:
            A zero-exit `CompletedProcess` for compile steps.

        Raises:
            subprocess.CalledProcessError: Always raised for the link step.
        """
        out = Path(cmd[cmd.index("-o") + 1])
        if "-c" in cmd:
            out.write_bytes(b"obj")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        out.write_bytes(PARTIAL_BYTES)
        raise subprocess.CalledProcessError(1, cmd, stderr="simulated link failure")

    monkeypatch.setattr(subprocess, "run", failing_run)

    with pytest.raises(subprocess.CalledProcessError):
        build_fused.build(force=True)

    assert target_path.read_bytes() == EXISTING_BYTES
    assert list(tmp_path.glob("*.tmp")) == []


def test_parallel_real_build_in_isolated_dir(tmp_path: Path) -> None:
    """Three parallel real clang builds succeed in an isolated directory without leftovers.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    if shutil.which(build_fused.CC) is None:
        pytest.skip(f"{build_fused.CC} is not installed")
    build_dir = tmp_path / BUILD_DIR_NAME
    target_path = tmp_path / f"_fused{sysconfig.get_config_var('EXT_SUFFIX')}"
    command = [
        sys.executable,
        "-c",
        REAL_WORKER_SCRIPT,
        str(build_dir),
        str(target_path),
    ]
    processes = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(REAL_WORKERS)
    ]
    _wait_workers(processes)

    assert target_path.exists()
    assert target_path.stat().st_size > 0
    assert list(tmp_path.glob("*.tmp")) == []
