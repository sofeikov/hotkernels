"""`skimage_delta_e`, adapted: the two piecewise curves of RGB to CIELAB written as one selection each.

Copied from `rgb2xyz`, `xyz2lab` and `rgb2lab` of skimage/color/colorconv.py (scikit-image 0.26), with
`_run_delta_e` of prototypes/lazy/programs/codebases.py. Their helpers and constants are the library's own, and
`deltaE_ciede2000` is called as the original calls it. The copied functions compute with this module's global `np`,
which the run makes the stand-in, as it does the library's modules.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from prototypes.lazy.programs.corpus import numpy_of

PROGRAM = "skimage_delta_e"

CHANGES = (
    "The sRGB curve of `rgb2xyz` is `np.where(mask, np.power((arr + 0.055) / 1.055, 2.4), arr / 12.92)`, where the "
    "original takes the elements above the threshold out by the mask, raises them to the power, writes them back, "
    "and divides the rest in place: each element gets the same operations and the same bits, and the gather, the "
    "scatter and the copy the original writes into are gone.",
    "The cube-root curve of `xyz2lab` is `np.where(mask, np.cbrt(arr), 7.787 * arr + 16.0 / 116.0)` in place of the "
    "same two writes through the mask and its complement, for the same reason.",
)


def rgb2xyz(rgb, *, channel_axis=-1):
    """RGB to XYZ color space conversion, as scikit-image's.

    Args:
        rgb: The image in RGB format, channels last.
        channel_axis: Must be -1, as the program passes it.

    Returns:
        The image in XYZ format, of the same shape.
    """
    from skimage.color import colorconv
    # Follow the algorithm from http://www.easyrgb.com/index.php
    # except we don't multiply/divide by 100 in the conversion
    arr = colorconv._prepare_colorarray(rgb, channel_axis=-1)  # adapted: no copy, since nothing is written into it
    mask = arr > 0.04045
    arr = np.where(mask, np.power((arr + 0.055) / 1.055, 2.4), arr / 12.92)  # adapted: one selection, no writes
    return arr @ colorconv.xyz_from_rgb.T.astype(arr.dtype)


def xyz2lab(xyz, illuminant="D65", observer="2", *, channel_axis=-1):
    """XYZ to CIE-LAB color space conversion, as scikit-image's.

    Args:
        xyz: The image in XYZ format, channels last.
        illuminant: The name of the illuminant.
        observer: The aperture angle of the observer.
        channel_axis: Must be -1, as the program passes it.

    Returns:
        The image in CIE-LAB format, of the same shape.
    """
    from skimage.color import colorconv
    arr = colorconv._prepare_colorarray(xyz, channel_axis=-1)

    xyz_ref_white = colorconv.xyz_tristimulus_values(
        illuminant=illuminant, observer=observer, dtype=arr.dtype
    )

    # scale by CIE XYZ tristimulus values of the reference white point
    arr = arr / xyz_ref_white

    # Nonlinear distortion and linear transformation
    mask = arr > 0.008856
    arr = np.where(mask, np.cbrt(arr), 7.787 * arr + 16.0 / 116.0)  # adapted: one selection, no writes

    x, y, z = arr[..., 0], arr[..., 1], arr[..., 2]

    # Vector scaling
    L = (116.0 * y) - 16.0
    a = 500.0 * (x - y)
    b = 200.0 * (y - z)

    return np.concatenate([x[..., np.newaxis] for x in [L, a, b]], axis=-1)


def rgb2lab(rgb, illuminant="D65", observer="2", *, channel_axis=-1):
    """Conversion from sRGB to CIE-LAB, as scikit-image's.

    Args:
        rgb: The image in RGB format, channels last.
        illuminant: The name of the illuminant.
        observer: The aperture angle of the observer.
        channel_axis: Must be -1, as the program passes it.

    Returns:
        The image in CIE-LAB format, of the same shape.
    """
    return xyz2lab(rgb2xyz(rgb), illuminant, observer)


def run(np: Any, inputs: tuple) -> Any:
    """Convert two images to CIELAB and take the CIEDE2000 difference of each pixel, as `_run_delta_e` does.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What `codebases._delta_e_data` returned: (the image, the noisy copy), RGB float64 in [0, 1].

    Returns:
        The colour difference of each pixel.
    """
    from skimage.color import colorconv, delta_e
    first, second = inputs
    with numpy_of(np, colorconv, delta_e, sys.modules[__name__]):
        return delta_e.deltaE_ciede2000(rgb2lab(np.asarray(first)), rgb2lab(np.asarray(second)))
