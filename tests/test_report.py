"""Tests of the tables that `print(hotkernels.report())` and `print(profile)` give.

Run with `uv run --group dev pytest tests`.
"""
from __future__ import annotations

import numpy as np
import pytest

import hotkernels
from hotkernels import usage
from hotkernels.environment import unsupported_reason
from hotkernels.hooks import KERNELS

pytestmark = pytest.mark.skipif(unsupported_reason() is not None, reason="hotkernels does not install here")

# The hooked method with the longest name.
LONGEST_METHOD = "Generator.standard_exponential"


def test_report_columns_line_up() -> None:
    """Verify every name in the first column of the report ends before the second column starts."""
    with hotkernels.enabled():
        lines = str(hotkernels.report()).splitlines()
    header = next(at for at, line in enumerate(lines) if line.startswith("NumPy call"))
    second = lines[header].index("Elements")
    rows = lines[header + 1:lines.index("", header)]
    assert len(rows) == len(KERNELS)
    for row in rows:
        assert row[second - 1] == " " and row[second] != " ", row


@pytest.mark.skipif(not usage.can_watch(), reason="this Python has no sys.monitoring")
def test_profile_columns_line_up() -> None:
    """Verify the longest hooked method name leaves room for the next column of a profile."""
    rng = np.random.default_rng(0)
    with hotkernels.enabled(), hotkernels.profile() as profile:
        rng.standard_exponential(1000)
    lines = str(profile).splitlines()
    header = next(line for line in lines if "Called from" in line)
    row = next(line for line in lines if LONGEST_METHOD in line)
    third = header.index("Called from")
    assert row[third - 1] == " " and row[third] != " ", row
