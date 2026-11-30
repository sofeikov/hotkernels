"""The linear regression of the corpus, adapted: the mean of each column computed once.

Copied from prototypes/lazy/programs/regression.py. The original standardises
its features with `(X - X.mean(axis=0)) / X.std(axis=0)`, and `X.std` computes
the mean of each column again, inside NumPy: a second reduction down the
columns of 3.2 million elements. NumPy's `std` takes the mean as `mean=` and
then skips computing it; the mean it would have computed is the one `X.mean`
gives, by the same calls (`np.add.reduce` down the columns, then `true_divide`
by the count; `numpy/_core/_methods.py`, `_mean` and `_var`), so the
deviations are the same bits. With `mean=` the call is outside the lazy
layer's deferred set, so NumPy makes it at once, on the mean computed first;
at the start of the program that cuts nothing worth fusing. The gradient
steps are untouched.

Written out in full instead, the centred features named once and squared for
the deviation, the run was no quicker fused: the centred features are then
read twice, so the layer can no longer compute the subtraction and the
division in one pass, and their squares go to new memory where `np.std`
squares in place.
"""
from __future__ import annotations

from typing import Any

PROGRAM = "regression"
CHANGES = (
    "The mean of each column computed once and handed to `X.std(axis=0, mean=...)`, which skips its own: one "
    "reduction down the columns of 3.2 million elements fewer, and the same bits, since `np.std` computes the "
    "mean by the calls `X.mean` makes.",
)

# How far each step moves along the gradient.
LEARNING_RATE = 0.05
# Weight of the L2 penalty on the coefficients.
PENALTY = 1e-3


def fit(np: Any, features: Any, targets: Any, steps: int) -> tuple[Any, Any, list]:
    """Fit a linear model by batch gradient descent on standardised features.

    Args:
        np: The `numpy` module, or the lazy stand-in for it.
        features: One example per row.
        targets: One number per example.
        steps: Gradient steps to take.

    Returns:
        (coefficients, intercept, the loss before each step). With the lazy
        stand-in nothing in the function needs a value, so all of them come
        back pending.
    """
    X, y = np.asarray(features), np.asarray(targets)
    mean = X.mean(axis=0)  # adapted: named, so that `std` need not compute it again
    X = (X - mean) / X.std(axis=0, mean=mean)  # adapted: `std` given the mean
    count, width = X.shape
    w, b = np.zeros(width), 0.0
    losses = []
    for _ in range(steps):
        residual = X @ w + b - y
        losses.append((residual ** 2).mean() + PENALTY * (w ** 2).sum())
        gradient = 2.0 / count * (X.T @ residual) + 2.0 * PENALTY * w
        w = w - LEARNING_RATE * gradient
        b = b - LEARNING_RATE * 2.0 * residual.mean()
    return w, b, losses


def run(np: Any, inputs: tuple) -> Any:
    """Run the adapted regression, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What the corpus's `_regression_data` returned: (features, targets, gradient steps).

    Returns:
        What `fit` returns: (coefficients, intercept, the loss before each step).
    """
    features, targets, steps = inputs
    return fit(np, features, targets, steps)
