"""`mpl_hillshade`, adapted: the length of each normal taken from the two gradients, before the normals are stacked.

Copied from `LightSource.hillshade` and `_vector_magnitude` of matplotlib/colors.py (Matplotlib 3.11), as a method
of a subclass, with `_run_hillshade` of prototypes/lazy/programs/codebases.py. The method computes with
`matplotlib.colors`'s global `np`, which the run makes the stand-in, as the original's does; everything else it
calls is the library's own.
"""
from __future__ import annotations

from typing import Any

from prototypes.lazy.programs.codebases import HILLSHADE_COLOURS, HILLSHADE_EXAGGERATION
from prototypes.lazy.programs.corpus import numpy_of

PROGRAM = "mpl_hillshade"

CHANGES = (
    "`LightSource.hillshade` takes the length of each normal from the two gradients, "
    "`np.sqrt(0 + ex ** 2 + ey ** 2 + 1)` with `ex`, `ey` the negated gradients in float64, and writes each component already divided by it, where the "
    "original stacks the three components into an (M, N, 3) array, sums their squares one channel at a time "
    "(`_vector_magnitude`) and divides the stacked array in place: the same additions in the same order and the "
    "same divisions, but on whole contiguous arrays the layer fuses, where the original's read every third element.",
)


def _light_source() -> Any:
    """Make the subclass of `LightSource` whose `hillshade` is the adapted copy.

    Matplotlib is imported here, as the original's run imports it, so that importing this package does not.

    Returns:
        The class.
    """
    from matplotlib import colors

    class LightSource(colors.LightSource):
        """Matplotlib's light source, with `hillshade` normalising the normals before it stacks them."""

        def hillshade(self, elevation, vert_exag=1, dx=1, dy=1, fraction=1.):
            """Calculate the illumination intensity for a surface, as Matplotlib's.

            Args:
                elevation: A 2D array of heights.
                vert_exag: How much the heights are exaggerated for the illumination.
                dx: The spacing of the columns.
                dy: The spacing of the rows.
                fraction: The contrast of the hillshade.

            Returns:
                A 2D array of illumination values between 0 and 1.
            """
            np = colors.np  # adapted: the copy computes with the library's `np`, as the method it replaces does
            # Because most image and raster GIS data has the first row in the array
            # as the "top" of the image, dy is implicitly negative.  This is
            # consistent to what `imshow` assumes, as well.
            dy = -dy

            # compute the normal vectors from the partial derivatives
            e_dy, e_dx = np.gradient(vert_exag * elevation, dy, dx)

            # adapted: `_vector_magnitude(normal)` of the stacked normals is ((0 + x**2) + y**2) + 1.0**2 for each,
            # adapted: computed here from the components before they are stacked
            # adapted: the components in float64 first, as the original's float64 `normal` holds them, so a float32
            # adapted: elevation is squared and divided in float64 as well; for float64 nothing is copied
            ex, ey = (-e_dx).astype(np.float64, copy=False), (-e_dy).astype(np.float64, copy=False)
            magnitude = np.sqrt(0 + ex ** 2 + ey ** 2 + 1)

            # .view is to keep subclasses
            normal = np.empty(elevation.shape + (3,)).view(type(elevation))
            normal[..., 0] = ex / magnitude  # adapted: divided as it is written, not by `normal /= ...` after
            normal[..., 1] = ey / magnitude  # adapted: the same
            normal[..., 2] = 1 / magnitude  # adapted: the same

            return self.shade_normals(normal, fraction)

    return LightSource


def run(np: Any, inputs: tuple) -> Any:
    """Shade an elevation model with Matplotlib's `LightSource`, coloured by height, as `_run_hillshade` does.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What `codebases._terrain` returned: (heights in metres, the size of a cell in metres).

    Returns:
        The shaded image, (side, side, 4) float64.
    """
    import matplotlib
    from matplotlib import colors
    heights, cell = inputs
    with numpy_of(np, colors):
        return _light_source()(azdeg=315, altdeg=45).shade(
            np.asarray(heights), cmap=matplotlib.colormaps[HILLSHADE_COLOURS], blend_mode="overlay",
            vert_exag=HILLSHADE_EXAGGERATION, dx=cell, dy=cell)
