"""Tests that each adapted program of `prototypes/lazy/programs/adapted/` gives its original's results bit for bit.

The adapted programs are the corpus's, changed a little so the lazy layer
fuses more of them, on the condition that nothing they compute changes.
`adapted_time.check` holds an adapted program to its original on plain
NumPy, eagerly under `hotkernels.install()`, and fused; these tests run it
at the small size for every adapted program, as `adapted_time` does at the
size it times. They are skipped where a program's library is missing or the
fused kernels are not built.
"""
from __future__ import annotations

import warnings

import pytest

from prototypes.lazy import fuse
from prototypes.lazy.programs import corpus
from prototypes.lazy.programs.adapted import adaptations
from prototypes.lazy.programs.adapted_time import check


@pytest.mark.parametrize("name", [adaptation.original.name for adaptation in adaptations()])
def test_an_adapted_program_gives_its_originals_results(name: str):
    """The adapted program and its original agree bit for bit on NumPy, under install() and fused."""
    adaptation = adaptations([name])[0]
    if not adaptation.original.available:
        pytest.skip(f"needs {', '.join(adaptation.original.requires)}")
    if not fuse.enable(install=False):
        pytest.skip("the fused kernels are not built")
    fuse.disable()
    import hotkernels
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check(adaptation, adaptation.original.make(corpus.SMALL), hotkernels.enabled)
