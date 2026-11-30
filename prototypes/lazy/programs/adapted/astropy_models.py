"""`astropy_models`, adapted: the sky image of Astropy's models on a float64 grid.

Copied from `_run_sky` in prototypes/lazy/programs/codebases.py.
"""
from __future__ import annotations

from typing import Any

from prototypes.lazy.programs.corpus import numpy_of

PROGRAM = "astropy_models"

CHANGES = (
    "The grid is made of float64, `np.mgrid[0.0:side, 0.0:side]`, where the original's is int64: every model's first "
    "operation is `x - x_0` with a float `x_0`, which NumPy makes by converting the whole numbers to float64 first, "
    "so the values are the same, and the subtraction becomes an operation of each model's expression instead of a "
    "pass of NumPy's on whole numbers.",
)


def run(np: Any, inputs: tuple) -> Any:
    """Render sources onto an image with the formulas of Astropy's models, each evaluated over the whole image.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What `codebases._sky_data` returned: (side of the image in pixels, a list of (the model's name, the
            arguments of its `evaluate` after x and y)).

    Returns:
        The image, as the original's run returns it.
    """
    from astropy.modeling import functional_models
    side, sources = inputs
    with numpy_of(np, functional_models):
        y, x = np.mgrid[0.0:side, 0.0:side]  # adapted: float64, the values NumPy converts the int64 grid to
        image = np.zeros((side, side))
        for name, arguments in sources:
            image += getattr(functional_models, name).evaluate(x, y, *arguments)
        return image
