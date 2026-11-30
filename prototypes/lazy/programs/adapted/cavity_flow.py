"""npbench's lid-driven cavity flow, adapted: the pressure iteration written into a new array, not a copy.

Copied from prototypes/lazy/programs/vendor/npbench/cavity_flow_numpy.py. The
pressure Poisson solve is a Jacobi iteration: each of its `nit` sweeps copies
the pressure field (`pn = p.copy()`) and then writes the new interior into
`p` from that copy. Written with two names instead, the sweep reads the last
iterate where it lies and writes the next one into an array of its own, and
the field the caller passed gets the last iterate once at the end. Every
element is computed by the same operations on the same values as before, so
the bits are the original's; what goes is a copy of the field at every sweep,
200 of them in a run at the large size, which the lazy layer has to make
since the program asked for them. `build_up_b` and the velocity update are
the original's.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from prototypes.lazy.programs import corpus

PROGRAM = "cavity_flow"
CHANGES = (
    "Each sweep of the pressure iteration writes the new iterate into a new array (`np.empty_like`) and reads "
    "the last one where it is, in place of copying the field and writing into it: the same operations on the "
    "same values, without the copy of the field at every sweep (200 of them at the large size), which the layer "
    "cannot leave out since the program asks for it. The caller's `p` gets the last iterate once a time step.",
)


# Barba, Lorena A., and Forsyth, Gilbert F. (2018).
# CFD Python: the 12 steps to Navier-Stokes equations.
# Journal of Open Source Education, 1(9), 21,
# https://doi.org/10.21105/jose.00021
# TODO: License
# (c) 2017 Lorena A. Barba, Gilbert F. Forsyth.
# All content is under Creative Commons Attribution CC-BY 4.0,
# and all code is under BSD-3 clause (previously under MIT, and changed on March 8, 2018).


def build_up_b(b, rho, dt, u, v, dx, dy):
    """Write the source term of the pressure equation into the interior of `b`, as the original does.

    Args:
        b: The source term, (ny, nx) float64, written in place.
        rho: The density.
        dt: The time step.
        u: The velocity along x, (ny, nx) float64.
        v: The velocity along y, (ny, nx) float64.
        dx: The grid spacing along x.
        dy: The grid spacing along y.

    Returns:
        None; `b` is written.
    """

    b[1:-1,
      1:-1] = (rho * (1 / dt * ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx) +
                                (v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy)) -
                      ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx))**2 - 2 *
                      ((u[2:, 1:-1] - u[0:-2, 1:-1]) / (2 * dy) *
                       (v[1:-1, 2:] - v[1:-1, 0:-2]) / (2 * dx)) -
                      ((v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy))**2))


def pressure_poisson(nit, p, dx, dy, b):
    """Run `nit` Jacobi sweeps of the pressure equation, leaving the last iterate in `p`.

    Each sweep reads the previous iterate and writes the next into a new
    array: its interior, then the boundary rows and columns in the
    original's order. The boundary copies read a corner or two of the new
    array before they are written, and write over them after, so on a grid
    of at least three points each way every element ends as the original's.
    On a grid of two points along an axis the original keeps the previous
    iterate in elements this leaves unwritten; the program's grids are far
    larger.

    Args:
        nit: The number of sweeps, at least one.
        p: The pressure field, (ny, nx) float64 with nx and ny at least 3: the first iterate, and written with the last.
        dx: The grid spacing along x.
        dy: The grid spacing along y.
        b: The source term from `build_up_b`.

    Returns:
        None; `p` is written.
    """
    pn = p  # adapted: the first sweep reads `p` where it is, with no copy before the loop

    for q in range(nit):
        pq = np.empty_like(p)  # adapted: the new iterate goes into an array of its own, in place of copying the old one
        pq[1:-1, 1:-1] = (((pn[1:-1, 2:] + pn[1:-1, 0:-2]) * dy**2 +  # adapted: written into `pq`
                           (pn[2:, 1:-1] + pn[0:-2, 1:-1]) * dx**2) /
                          (2 * (dx**2 + dy**2)) - dx**2 * dy**2 /
                          (2 * (dx**2 + dy**2)) * b[1:-1, 1:-1])

        pq[:, -1] = pq[:, -2]  # dp/dx = 0 at x = 2  # adapted: `pq` for `p`
        pq[0, :] = pq[1, :]  # dp/dy = 0 at y = 0  # adapted: `pq` for `p`
        pq[:, 0] = pq[:, 1]  # dp/dx = 0 at x = 0  # adapted: `pq` for `p`
        pq[-1, :] = 0  # p = 0 at y = 2  # adapted: `pq` for `p`
        pn = pq  # adapted: the next sweep reads this one
    p[:, :] = pn  # adapted: the last iterate into the caller's field, once


def cavity_flow(nx, ny, nt, nit, u, v, dt, dx, dy, p, rho, nu):
    """Advance the lid-driven cavity `nt` time steps, writing `u`, `v` and `p` in place, as the original does.

    Args:
        nx: The number of grid points along x.
        ny: The number of grid points along y.
        nt: The number of time steps.
        nit: The number of pressure sweeps a time step.
        u: The velocity along x, (ny, nx) float64, written in place.
        v: The velocity along y, (ny, nx) float64, written in place.
        dt: The time step.
        dx: The grid spacing along x.
        dy: The grid spacing along y.
        p: The pressure, (ny, nx) float64, written in place.
        rho: The density.
        nu: The kinematic viscosity.

    Returns:
        None; `u`, `v` and `p` are written.
    """
    un = np.empty_like(u)
    vn = np.empty_like(v)
    b = np.zeros((ny, nx))

    for n in range(nt):
        un = u.copy()
        vn = v.copy()

        build_up_b(b, rho, dt, u, v, dx, dy)
        pressure_poisson(nit, p, dx, dy, b)

        u[1:-1,
          1:-1] = (un[1:-1, 1:-1] - un[1:-1, 1:-1] * dt / dx *
                   (un[1:-1, 1:-1] - un[1:-1, 0:-2]) -
                   vn[1:-1, 1:-1] * dt / dy *
                   (un[1:-1, 1:-1] - un[0:-2, 1:-1]) - dt / (2 * rho * dx) *
                   (p[1:-1, 2:] - p[1:-1, 0:-2]) + nu *
                   (dt / dx**2 *
                    (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, 0:-2]) +
                    dt / dy**2 *
                    (un[2:, 1:-1] - 2 * un[1:-1, 1:-1] + un[0:-2, 1:-1])))

        v[1:-1,
          1:-1] = (vn[1:-1, 1:-1] - un[1:-1, 1:-1] * dt / dx *
                   (vn[1:-1, 1:-1] - vn[1:-1, 0:-2]) -
                   vn[1:-1, 1:-1] * dt / dy *
                   (vn[1:-1, 1:-1] - vn[0:-2, 1:-1]) - dt / (2 * rho * dy) *
                   (p[2:, 1:-1] - p[0:-2, 1:-1]) + nu *
                   (dt / dx**2 *
                    (vn[1:-1, 2:] - 2 * vn[1:-1, 1:-1] + vn[1:-1, 0:-2]) +
                    dt / dy**2 *
                    (vn[2:, 1:-1] - 2 * vn[1:-1, 1:-1] + vn[0:-2, 1:-1])))

        u[0, :] = 0
        u[:, 0] = 0
        u[:, -1] = 0
        u[-1, :] = 1  # set velocity on cavity lid equal to 1
        v[0, :] = 0
        v[-1, :] = 0
        v[:, 0] = 0
        v[:, -1] = 0


def run(np: Any, inputs: tuple) -> Any:
    """Run the adapted cavity flow on copies of its three fields, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What the corpus's `_cavity_data` returned: (nx, ny, nt, nit, u, v, dt, dx, dy, p, rho, nu).

    Returns:
        (u, v, p) after the run, which it writes into.
    """
    nx, ny, nt, nit, u, v, dt, dx, dy, p, rho, nu = inputs
    u, v, p = np.array(u), np.array(v), np.array(p)
    with corpus.numpy_of(np, sys.modules[__name__]):
        cavity_flow(nx, ny, nt, nit, u, v, dt, dx, dy, p, rho, nu)
    return u, v, p
