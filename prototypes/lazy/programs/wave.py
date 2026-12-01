"""The two-dimensional wave equation with the edges held at zero, as a function of the module it computes with.

The scheme and its vectorised step are those of Hans Petter Langtangen and
Svein Linge, *Finite Difference Computing with PDEs* (Springer, 2017),
chapter 2, program `wave2D_u0.py`, function `advance_vectorized`: the
second differences from slices of the last step, the new step written into
the inside of its array, the four edges set to zero, and the three arrays
of time levels passed round. The source term is zero, as in the book's
demonstrations, and the wave speed is one; the first step is the book's
special one for a field that starts at rest.
"""
from __future__ import annotations

from typing import Any

# The Courant number in each direction, below the scheme's limit of 1/sqrt(2).
COURANT = 0.7


def advance_vectorized(u: Any, u_n: Any, u_nm1: Any, f_a: Any, Cx2: float, Cy2: float, dt2: float,
                       step1: bool = False) -> Any:
    """Take one step of time, the book's function with the initial velocity left out (it is zero here).

    Args:
        u: The array the new step is written into.
        u_n: The field at the last step.
        u_nm1: The field at the step before it. Not read on the first step.
        f_a: The source term at the last step.
        Cx2: The squared Courant number along the first axis.
        Cy2: The same along the second.
        dt2: The squared step of time.
        step1: Whether this is the first step, which has no step before it.

    Returns:
        `u`, written into.
    """
    if step1:
        Cx2 = 0.5*Cx2;  Cy2 = 0.5*Cy2; dt2 = 0.5*dt2
        D1 = 1;  D2 = 0
    else:
        D1 = 2;  D2 = 1
    u_xx = u_n[:-2,1:-1] - 2*u_n[1:-1,1:-1] + u_n[2:,1:-1]
    u_yy = u_n[1:-1,:-2] - 2*u_n[1:-1,1:-1] + u_n[1:-1,2:]
    u[1:-1,1:-1] = D1*u_n[1:-1,1:-1] - D2*u_nm1[1:-1,1:-1] + \
                   Cx2*u_xx + Cy2*u_yy + dt2*f_a[1:-1,1:-1]
    # Boundary condition u=0
    j = 0
    u[:,j] = 0
    j = u.shape[1]-1
    u[:,j] = 0
    i = 0
    u[i,:] = 0
    i = u.shape[0]-1
    u[i,:] = 0
    return u


def solve(np: Any, initial: Any, spacing: float, steps: int) -> Any:
    """Run the scheme from a field at rest for some steps.

    Args:
        np: The `numpy` module, or the lazy stand-in for it.
        initial: The field at time zero, its edges zero.
        spacing: The distance between two points of the grid, the same along both axes.
        steps: Steps of time to take after the first.

    Returns:
        The field after the last step.
    """
    dt = COURANT*spacing
    Cx2 = Cy2 = COURANT**2
    dt2 = dt**2
    u_n = np.array(initial)
    u = np.zeros(u_n.shape)
    u_nm1 = np.zeros(u_n.shape)
    f_a = np.zeros(u_n.shape)
    u = advance_vectorized(u, u_n, u_nm1, f_a, Cx2, Cy2, dt2, step1=True)
    u_nm1, u_n, u = u_n, u, u_nm1
    for _ in range(steps):
        u = advance_vectorized(u, u_n, u_nm1, f_a, Cx2, Cy2, dt2)
        u_nm1, u_n, u = u_n, u, u_nm1
    return u_n
