"""`perlin_noise`, adapted: the grid's fractional part by a subtraction, and the dot products written out.

Copied from prototypes/lazy/programs/vendor/perlin_numpy/perlin2d.py (perlin-numpy), with `_run_perlin` of
prototypes/lazy/programs/codebases.py. The module computes with its global `np`, as the copied file does, and the
run makes that the stand-in for its length.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy
import numpy as np

from prototypes.lazy.programs.codebases import SEED
from prototypes.lazy.programs.corpus import numpy_of

PROGRAM = "perlin_noise"

CHANGES = (
    "`grid = g - np.floor(g)` in place of `grid = g % 1`, with `g` the transposed `np.mgrid`: for a divisor of 1.0 "
    "the remainder NumPy computes is `g - floor(g)` exactly, for every value, so the bits are the same. `%` is a "
    "call of the mathematics library at 7 ns an element and ends every expression; `np.floor` is one instruction an "
    "element, and the subtraction is an operation the layer fuses with what reads the grid.",
    "The gradients are kept as two arrays, `gx` and `gy`, each repeated as the original repeats the stacked pair, and "
    "each dot product is written `0.0 + x * gx + y * gy`, which is what `np.sum(..., 2)` computes along an axis of "
    "two: from 0.0, left to right, each operation rounded by itself. The original stacks the grid's two components "
    "with `np.dstack`, four times an octave, which the layer makes at once as a copy and which cuts every expression "
    "there; written out, an octave's ramps and interpolation are expressions on whole contiguous arrays, and the "
    "stacked copies are gone.",
)


def interpolant(t):
    """The quintic fade curve of the original, unchanged.

    Args:
        t: Positions inside a cell, between 0 and 1.

    Returns:
        6 t**5 - 15 t**4 + 10 t**3, written as the original writes it.
    """
    return t*t*t*(t*(t*6 - 15) + 10)


def generate_perlin_noise_2d(
        shape, res, tileable=(False, False), interpolant=interpolant
):
    """Generate a 2D numpy array of perlin noise.

    Args:
        shape: The shape of the generated array (tuple of two ints).
            This must be a multple of res.
        res: The number of periods of noise to generate along each
            axis (tuple of two ints). Note shape must be a multiple of
            res.
        tileable: If the noise should be tileable along each axis
            (tuple of two bools). Defaults to (False, False).
        interpolant: The interpolation function, defaults to
            t*t*t*(t*(t*6 - 15) + 10).

    Returns:
        A numpy array of shape shape with the generated noise.
    """
    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]]\
             .transpose(1, 2, 0)
    grid = grid - np.floor(grid)  # adapted: `% 1`, by a subtraction the layer fuses, with the same bits
    # Gradients
    angles = 2*np.pi*np.random.rand(res[0]+1, res[1]+1)
    gradients = (np.cos(angles), np.sin(angles))  # adapted: the two components as two arrays, not one stacked
    if tileable[0]:
        for each in gradients:  # adapted: each component in turn
            each[-1,:] = each[0,:]
    if tileable[1]:
        for each in gradients:  # adapted: each component in turn
            each[:,-1] = each[:,0]
    gx, gy = (each.repeat(d[0], 0).repeat(d[1], 1) for each in gradients)  # adapted: each component in turn
    # Ramps
    # adapted: each dot product written as the sum along the axis of two adds it, (0.0 + x * gx) + y * gy, on
    # adapted: contiguous components, where the original stacked the grid's two and summed the product along axis 2
    n00 = 0.0 + grid[:,:,0]    *gx[    :-d[0],    :-d[1]] + grid[:,:,1]    *gy[    :-d[0],    :-d[1]]
    n10 = 0.0 + (grid[:,:,0]-1)*gx[d[0]:     ,    :-d[1]] + grid[:,:,1]    *gy[d[0]:     ,    :-d[1]]
    n01 = 0.0 + grid[:,:,0]    *gx[    :-d[0],d[1]:     ] + (grid[:,:,1]-1)*gy[    :-d[0],d[1]:     ]
    n11 = 0.0 + (grid[:,:,0]-1)*gx[d[0]:     ,d[1]:     ] + (grid[:,:,1]-1)*gy[d[0]:     ,d[1]:     ]
    # Interpolation
    t = interpolant(grid)
    n0 = n00*(1-t[:,:,0]) + t[:,:,0]*n10
    n1 = n01*(1-t[:,:,0]) + t[:,:,0]*n11
    return np.sqrt(2)*((1-t[:,:,1])*n0 + t[:,:,1]*n1)


def generate_fractal_noise_2d(
        shape, res, octaves=1, persistence=0.5,
        lacunarity=2, tileable=(False, False),
        interpolant=interpolant
):
    """Generate a 2D numpy array of fractal noise.

    Args:
        shape: The shape of the generated array (tuple of two ints).
            This must be a multiple of lacunarity**(octaves-1)*res.
        res: The number of periods of noise to generate along each
            axis (tuple of two ints). Note shape must be a multiple of
            (lacunarity**(octaves-1)*res).
        octaves: The number of octaves in the noise. Defaults to 1.
        persistence: The scaling factor between two octaves.
        lacunarity: The frequency factor between two octaves.
        tileable: If the noise should be tileable along each axis
            (tuple of two bools). Defaults to (False, False).
        interpolant: The, interpolation function, defaults to
            t*t*t*(t*(t*6 - 15) + 10).

    Returns:
        A numpy array of fractal noise and of shape shape generated by
        combining several octaves of perlin noise.
    """
    noise = np.zeros(shape)
    frequency = 1
    amplitude = 1
    for _ in range(octaves):
        noise += amplitude * generate_perlin_noise_2d(
            shape, (frequency*res[0], frequency*res[1]), tileable, interpolant
        )
        frequency *= lacunarity
        amplitude *= persistence
    return noise


def run(np: Any, inputs: tuple) -> Any:
    """Generate fractal noise, as `codebases._run_perlin` does. The gradients are drawn from NumPy's global generator.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What `codebases.PERLIN[size]` holds: (side of the image in pixels, periods of the first octave along
            a side, octaves).

    Returns:
        The noise, (side, side) float64.
    """
    side, periods, octaves = inputs
    numpy.random.seed(SEED)
    with numpy_of(np, sys.modules[__name__]):
        return generate_fractal_noise_2d((side, side), (periods, periods), octaves)
