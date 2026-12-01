"""The Gray-Scott model of reaction and diffusion, written as a function of the module it computes with.

The model is John Pearson's, "Complex patterns in a simple system",
Science 261 (1993). The loop is the one Nicolas Rougier gives in *From
Python to Numpy* (2017), in the chapter on code vectorization, "Reaction
diffusion": a five-point
Laplacian of each field from slices of it, and both fields updated in
place through views of their insides. Two things differ from the book: the
two fields are two arrays, where the book holds them as the fields of one
structured array, and the steps are run in one loop and not ten to an
animation frame.
"""
from __future__ import annotations

from typing import Any

# Diffusion rates of the two chemicals, the feed rate and the kill rate: the book's values.
DU, DV, F, K = 0.16, 0.08, 0.035, 0.065


def simulate(np: Any, u_field: Any, v_field: Any, steps: int) -> tuple[Any, Any]:
    """Run the model for some steps on two fields with a border of one cell.

    Args:
        np: The `numpy` module, or the lazy stand-in for it.
        u_field: Concentration of the first chemical, (n + 2) × (n + 2), the border held at its value. Written into.
        v_field: Concentration of the second, the same shape. Written into.
        steps: Steps of time to take.

    Returns:
        (U, V), the two fields after the last step: the arrays given, updated in place.
    """
    U, V = np.asarray(u_field), np.asarray(v_field)
    u, v = U[1:-1, 1:-1], V[1:-1, 1:-1]
    for _ in range(steps):
        Lu = (                 U[0:-2, 1:-1] +
              U[1:-1, 0:-2] - 4*U[1:-1, 1:-1] + U[1:-1, 2:] +
                               U[2:  , 1:-1] )
        Lv = (                 V[0:-2, 1:-1] +
              V[1:-1, 0:-2] - 4*V[1:-1, 1:-1] + V[1:-1, 2:] +
                               V[2:  , 1:-1] )
        uvv = u*v*v
        u += (DU*Lu - uvv +  F   *(1-u))
        v += (DV*Lv + uvv - (F+K)*v    )
    return U, V
