"""The bootstrap particle filter, adapted: the positions moved a column at a time, and the cloud resampled by `np.take`.

The filter is copied from `run` of delivery/apps/particle_filter.py, under the
name `filter_particles`; `systematic_resample`, the constants and the inputs
are the original module's own. Two lines changed:

- **The move.** `particles[:, :2] += particles[:, 2:] * DT` is an in-place
  operator on rows of two elements: NumPy runs its loop once for each of the
  100,000 rows, about 1.3 ms a step on the M1 Pro, and the lazy layer, which
  makes it at once with a loop of its own, about 0.55 ms. Written as two
  statements, one for each column, each is one strided loop over 100,000
  elements: about 0.3 ms for both. Each element is still `x + v * DT`, one
  multiplication and one addition, rounded as before.
- **The resampling.** `particles[indices]` copies whole rows of four; NumPy's
  indexing by an array takes about 0.8 ms for 100,000 of them, and
  `np.take(particles, indices, axis=0)` about 0.4 ms for the same rows in the
  same order.

Neither change gives the layer anything more to fuse: each makes a call that
was made at once cost less, eagerly and in the fused run alike.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from delivery.apps import particle_filter
from delivery.apps.particle_filter import (BEARING_NOISE, DT, FILTER_SEED, GUESS, GUESS_SPREAD, MAX_SPEED,
                                           PROCESS_NOISE, RANGE_NOISE, RESAMPLE_BELOW, systematic_resample)
from prototypes.lazy.programs import corpus

PROGRAM = "particle_filter"
CHANGES = (
    "`particles[:, :2] += particles[:, 2:] * DT` is written as two statements, one per column "
    "(`particles[:, 0] += particles[:, 2] * DT` and the same for 1 and 3): the same multiplication and addition "
    "for each element, as two loops over 100,000 elements instead of a loop of two elements for each of "
    "100,000 rows, which neither NumPy nor the layer makes quickly.",
    "`particles[systematic_resample(weights, rng)]` is written `np.take(particles, ..., axis=0)`: the same rows "
    "in the same order, copied in half the time of indexing by an array.",
)


def filter_particles(n: int, measurements: np.ndarray) -> tuple:
    """Filter every measurement: the original's `run`, with the two changes of `CHANGES`.

    Args:
        n: Particles in the cloud.
        measurements: Range in metres and bearing in radians at each step, as a (steps × 2) float64 array.

    Returns:
        (weighted mean state at each step, covariance at each step, the most
        likely particle at each step, effective sample size at each step,
        number of times the cloud was resampled).
    """
    rng = np.random.default_rng(FILTER_SEED)
    particles = GUESS + GUESS_SPREAD * rng.standard_normal((n, 4))
    log_weights = np.zeros(n)
    means = np.empty((len(measurements), 4))
    covariances = np.empty((len(measurements), 4, 4))
    best = np.empty((len(measurements), 4))
    ess = np.empty(len(measurements))
    resampled = 0
    for step, (measured_range, measured_bearing) in enumerate(measurements):
        # Predict.
        particles[:, 0] += particles[:, 2] * DT  # adapted: a column at a time, not a loop over rows of two
        particles[:, 1] += particles[:, 3] * DT  # adapted: the second column
        particles += PROCESS_NOISE * rng.standard_normal((n, 4))
        speed = np.hypot(particles[:, 2], particles[:, 3])
        too_fast = speed > MAX_SPEED
        particles[too_fast, 2:] *= (MAX_SPEED / speed[too_fast])[:, None]

        # Weigh.
        predicted_range = np.sqrt(particles[:, 0] ** 2 + particles[:, 1] ** 2)
        predicted_bearing = np.arctan2(particles[:, 1], particles[:, 0])
        range_error = (predicted_range - measured_range) / RANGE_NOISE
        bearing_error = (predicted_bearing - measured_bearing + np.pi) % (2 * np.pi) - np.pi
        bearing_error /= BEARING_NOISE
        log_weights += -0.5 * (range_error ** 2 + bearing_error ** 2)
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights /= np.sum(weights)

        # Estimate.
        means[step] = weights @ particles
        centred = particles - means[step]
        covariances[step] = (centred * weights[:, None]).T @ centred
        best[step] = particles[np.argmax(weights)]
        ess[step] = 1.0 / np.sum(weights ** 2)

        # Resample.
        if ess[step] < RESAMPLE_BELOW * n:
            # adapted: np.take copies the same rows as indexing by the array, in half the time
            particles = np.take(particles, systematic_resample(weights, rng), axis=0)
            log_weights = np.zeros(n)
            resampled += 1
        else:
            log_weights = np.log(weights)
    return means, covariances, best, ess, resampled


def run(np: Any, inputs: tuple) -> tuple:
    """Run the adapted filter, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What the corpus's `_filter_data` returned: the number of particles and the measurements.

    Returns:
        What the original's `run` returns.
    """
    with corpus.numpy_of(np, particle_filter, sys.modules[__name__]):
        return filter_particles(*inputs)
