"""The fractal flame, adapted: points addressed by their indices, hits counted once.

`step` and `render` are copied from delivery/workloads/flame.py; the
variations, the transforms, the palette and the constants are the original
module's own. The original picks each transform's points with a boolean mask
and writes their new coordinates and colours back through it. `x[mask] = values`
with an array of values is NumPy's slowest kind of write: on the M1 Pro about
98 µs for 11,000 of 25,000 points, against 12 µs through the same points'
indices, and hotkernels serves `x[mask] = v` only for one number `v`. The
indices, `np.flatnonzero(mask)` (a call hotkernels serves), select the same
elements in the same order, so every value read and written is the original's.
The density of hits is counted once after the loop instead of being added up
step by step: the counts are whole numbers, whose float64 sum is exact, so it
is the original's density bit for bit. The points are 25,000, below the size
at which the lazy layer writes anything down, so the fused run gains as the
eager run does.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from delivery.workloads import flame
from delivery.workloads.flame import GAMMA, SEED, TRANSFORMS, VIEW, palette
from prototypes.lazy.programs import corpus

PROGRAM = "flame"
CHANGES = (
    "Each transform's points are taken as `np.flatnonzero(pick == k)`, their indices, in place of the mask "
    "`pick == k`: the same points in the same order, and the three writes back through them "
    "(`x[chosen], y[chosen] = nx, ny` and the colour) are NumPy's quick indexed write instead of its slow "
    "write of an array through a mask.",
    "The density is one `np.bincount` of every plotted step's pixels after the loop, made float64, in place of "
    "a count per plotted step added into a float64 image (25 of 196,608 pixels at the large size): the counts are "
    "whole numbers far below 2**53, so their float64 sum is exact and the same bits, with a count and a pass over "
    "the image per step fewer.",
)


def step(x: np.ndarray, y: np.ndarray, colour: np.ndarray, rng: np.random.Generator) -> None:
    """Move every point once through a transform picked by weight, in place.

    Args:
        x: x coordinate of each point, float64.
        y: y coordinate of each point, float64.
        colour: Colour index of each point, float64 in [0, 1].
        rng: The generator.
    """
    weights = np.array([t.weight for t in TRANSFORMS])
    pick = rng.choice(len(TRANSFORMS), size=x.size, p=weights / weights.sum())
    for k, transform in enumerate(TRANSFORMS):
        chosen = np.flatnonzero(pick == k)  # adapted: the points' indices, which NumPy writes through quickly
        a, b, c, d, e, f = transform.affine
        px, py = x[chosen], y[chosen]
        ax, ay = a * px + b * py + c, d * px + e * py + f
        nx = np.zeros_like(ax)
        ny = np.zeros_like(ay)
        for variation, weight in transform.variations:
            vx, vy = variation(ax, ay, rng)
            nx += weight * vx
            ny += weight * vy
        # A point sent to infinity or NaN starts again at the origin, as in flam3.
        lost = ~(np.isfinite(nx) & np.isfinite(ny))
        nx[lost] = 0.0
        ny[lost] = 0.0
        x[chosen], y[chosen] = nx, ny
        colour[chosen] = (colour[chosen] + transform.colour) / 2


def render(points: int, width: int, height: int, steps: int, fuse: int) -> np.ndarray:
    """Render the flame.

    Args:
        points: Number of points that play the chaos game together.
        width: Width of the image in pixels.
        height: Height of the image in pixels.
        steps: Chaos-game steps.
        fuse: Steps at the start that are not plotted; fewer than `steps`.

    Returns:
        The image, float64 RGB in [0, 1], of shape (height, width, 3).
    """
    rng = np.random.default_rng(SEED)
    x = rng.uniform(-1, 1, points)
    y = rng.uniform(-1, 1, points)
    colour = rng.uniform(0, 1, points)
    pixels = width * height
    plotted = []  # adapted: each plotted step's pixels, counted once after the loop
    colour_sum = np.zeros(pixels)
    xmin, xmax, ymin, ymax = VIEW

    with np.errstate(all="ignore"):
        for n in range(steps):
            step(x, y, colour, rng)
            if n < fuse:
                continue
            column = ((x - xmin) / (xmax - xmin) * width).astype(np.int64)
            row = ((y - ymin) / (ymax - ymin) * height).astype(np.int64)
            inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
            pixel = row[inside] * width + column[inside]
            plotted.append(pixel)  # adapted: kept, not counted into a float64 image each step
            colour_sum += np.bincount(pixel, weights=colour[inside], minlength=pixels)

    # adapted: one count of every plotted pixel. The original adds each step's whole counts in float64, which is
    # exact below 2**53, so this is its density bit for bit.
    density = np.bincount(np.concatenate(plotted), minlength=pixels).astype(np.float64)
    hit = density > 0
    mean_colour = np.zeros(pixels)
    mean_colour[hit] = colour_sum[hit] / density[hit]
    alpha = np.clip(np.log1p(density) / np.log1p(density.max()), 0.0, 1.0) ** (1 / GAMMA)
    image = np.clip(palette(mean_colour) * alpha[:, None], 0.0, 1.0)
    return image.reshape(height, width, 3)


def run(np: Any, inputs: tuple) -> tuple:
    """Render once, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What the workload's `make_data` returned: points, width, height, steps and fuse, all numbers.

    Returns:
        A one-element tuple: the image.
    """
    with corpus.numpy_of(np, flame, sys.modules[__name__]):
        return (render(*corpus._handed(np, inputs)),)
