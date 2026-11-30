"""`salib_sobol`, adapted: each resample, and the spread the estimators divide by, computed once.

Copied from `_run_sobol` in prototypes/lazy/programs/codebases.py, and `analyze`, `first_order`, `total_order` and
`second_order` from SALib/analyze/sobol.py (SALib 1.6), the serial path of `analyze`, the one the program takes.
"""
from __future__ import annotations

from types import MethodType
from typing import Any

from prototypes.lazy.programs.codebases import SOBOL_RESAMPLES, SOBOL_SEED
from prototypes.lazy.programs.corpus import numpy_of

PROGRAM = "salib_sobol"

CHANGES = (
    "`analyze` takes each resample of the outputs once, `Ar = A[r]`, `Br = B[r]`, `ABr = AB[r, j]`, and hands the "
    "same arrays to every estimator, where the original writes `A[r]` and `B[r]` again at each of the twelve places "
    "it reads them and `AB[r, j]` at each of four: 8 gathers of 3.3 million elements in place of 39, of the same "
    "positions, so the estimators read the same values.",
    "The estimators are handed `np.ptp(y)` and `np.var(y, axis=0)` of `y = np.r_[A, B]`, computed once for the "
    "sample and once for the resamples, where each of SALib's estimators concatenates `A` and `B` and computes "
    "both again, 15 times for the resamples, 6.6 million elements each time, and `analyze` concatenates the "
    "resamples 3 times more for the range it tests. The same calls on the same values, so the same bits.",
)


def first_order(np: Any, A: Any, AB: Any, B: Any, y: tuple) -> Any:
    """First order estimator following Saltelli et al. 2010 CPC, normalized by sample variance.

    SALib's `first_order`, handed `y`'s range and variance where the original computes them from `A` and `B`.

    Args:
        np: The `numpy` module or the lazy stand-in.
        A, AB, B: The outputs at the sample's points A, AB and B, a row for each point.
        y: (`np.ptp(np.r_[A, B])`, `np.var(np.r_[A, B], axis=0)`), from `_spread`.

    Returns:
        The index of each column.
    """
    from SALib.analyze.sobol import CONST_RESULT_MSG, warn
    y_ptp, y_var = y  # adapted: computed once by `_spread`
    if y_ptp <= np.finfo(float).eps:
        warn(CONST_RESULT_MSG)
        return np.zeros(y_var.shape, dtype=np.float64)

    return np.divide(
        np.mean(B * (AB - A), axis=0),
        y_var,
        out=np.zeros_like(y_var, dtype=np.float64),
        where=y_var > np.finfo(float).eps,
    )


def total_order(np: Any, A: Any, AB: Any, B: Any, y: tuple) -> Any:
    """Total order estimator following Saltelli et al. 2010 CPC, normalized by sample variance.

    SALib's `total_order`, handed `y`'s range and variance where the original computes them from `A` and `B`.

    Args:
        np: The `numpy` module or the lazy stand-in.
        A, AB, B: The outputs at the sample's points A, AB and B, a row for each point.
        y: (`np.ptp(np.r_[A, B])`, `np.var(np.r_[A, B], axis=0)`), from `_spread`.

    Returns:
        The index of each column.
    """
    from SALib.analyze.sobol import CONST_RESULT_MSG, warn
    y_ptp, y_var = y  # adapted: computed once by `_spread`
    if y_ptp <= np.finfo(float).eps:
        warn(CONST_RESULT_MSG)
        return np.zeros(y_var.shape, dtype=np.float64)

    return np.divide(
        0.5 * np.mean((A - AB) ** 2, axis=0),
        y_var,
        out=np.zeros_like(y_var, dtype=np.float64),
        where=y_var > np.finfo(float).eps,
    )


def second_order(np: Any, A: Any, ABj: Any, ABk: Any, BAj: Any, B: Any, y: tuple) -> Any:
    """Second order estimator following Saltelli 2002.

    SALib's `second_order`, handed `y`'s range and variance where the original computes them from `A` and `B`.

    Args:
        np: The `numpy` module or the lazy stand-in.
        A, ABj, ABk, BAj, B: The outputs at the sample's points, a row for each point.
        y: (`np.ptp(np.r_[A, B])`, `np.var(np.r_[A, B], axis=0)`), from `_spread`.

    Returns:
        The index of each column.
    """
    from SALib.analyze.sobol import CONST_RESULT_MSG, warn
    y_ptp, y_var = y  # adapted: computed once by `_spread`
    if y_ptp <= np.finfo(float).eps:
        warn(CONST_RESULT_MSG)
        return np.zeros(y_var.shape, dtype=np.float64)

    Vjk = np.divide(
        np.mean(BAj * ABk - A * B, axis=0),
        y_var,
        out=np.zeros_like(y_var, dtype=np.float64),
        where=y_var > np.finfo(float).eps,
    )
    Sj = first_order(np, A, ABj, B, y)
    Sk = first_order(np, A, ABk, B, y)

    return Vjk - Sj - Sk


def _spread(np: Any, A: Any, B: Any) -> tuple:
    """Return the range and the variance the estimators normalize by, as each of SALib's computes them.

    Args:
        np: The `numpy` module or the lazy stand-in.
        A, B: The outputs at the sample's points A and B.

    Returns:
        (`np.ptp(y)`, `np.var(y, axis=0)`) of `y = np.r_[A, B]`.
    """
    y = np.r_[A, B]
    return np.ptp(y), np.var(y, axis=0)


def analyze(np: Any, problem: dict, Y: Any, calc_second_order: bool = True, num_resamples: int = 100,
            conf_level: float = 0.95, keep_resamples: bool = False, seed: int | None = None) -> Any:
    """Perform Sobol' analysis on model outputs: SALib's `analyze`, serially, with each resample taken once.

    Args:
        np: What `sobol` holds as `np`: the `numpy` module or the lazy stand-in.
        problem: The problem definition: the number of variables, their names and bounds.
        Y: The model's outputs, one for each point of Saltelli's sample.
        calc_second_order: True to compute the second-order indices, as the sample was drawn for.
        num_resamples: The number of resamples of the bootstrap for the confidence intervals.
        conf_level: The confidence level of the intervals, between 0 and 1.
        keep_resamples: True to keep each resample's indices in the result.
        seed: The seed of the resampling; falsy draws from NumPy's global generator.

    Returns:
        SALib's `ResultDict` of the indices and their confidence intervals.
    """
    from scipy.stats import norm
    from SALib.analyze.sobol import create_Si_dict, separate_output_values, to_df
    from SALib.util import extract_group_names

    if seed:
        # Set seed to ensure CIs are the same
        rng = np.random.default_rng(seed).integers
    else:
        rng = np.random.randint

    # Determine if groups are defined and adjusting the number
    # of rows in the cross-sampled matrix accordingly
    _, D = extract_group_names(problem)

    if calc_second_order and Y.size % (2 * D + 2) == 0:
        N = int(Y.size / (2 * D + 2))
    elif not calc_second_order and Y.size % (D + 2) == 0:
        N = int(Y.size / (D + 2))
    else:
        raise RuntimeError(
            """
        Incorrect number of samples in model output file.
        Confirm that calc_second_order matches option used during sampling."""
        )

    if not 0 < conf_level < 1:
        raise RuntimeError("Confidence level must be between 0-1.")

    # Normalize the model output.
    # Estimates of the Sobol' indices can be biased for non-centered outputs
    # so we center here by normalizing with the standard deviation.
    # Other approaches opt to subtract the mean.
    Y = (Y - Y.mean()) / Y.std()

    A, B, AB, BA = separate_output_values(Y, D, N, calc_second_order)
    r = rng(N, size=(N, num_resamples))
    Z = norm.ppf(0.5 + conf_level / 2)

    S = create_Si_dict(D, num_resamples, keep_resamples, calc_second_order)
    Ar, Br = A[r], B[r]  # adapted: each resample taken once
    ABr = [AB[r, j] for j in range(D)]  # adapted: each resample taken once
    y, yr = _spread(np, A, B), _spread(np, Ar, Br)  # adapted: what every estimator normalizes by, once

    for j in range(D):
        S["S1"][j] = first_order(np, A, AB[:, j], B, y)
        S1_conf_j = first_order(np, Ar, ABr[j], Br, yr)  # adapted: the resamples taken above

        if keep_resamples:
            S["S1_conf_all"][:, j] = S1_conf_j

        var_diff = yr[0]  # adapted: the range computed once above
        if var_diff != 0.0:
            S["S1_conf"][j] = Z * S1_conf_j.std(ddof=1)
        else:
            S["S1_conf"][j] = 0.0

        S["ST"][j] = total_order(np, A, AB[:, j], B, y)

        ST_conf_j = total_order(np, Ar, ABr[j], Br, yr)  # adapted: the resamples taken above

        if keep_resamples:
            S["ST_conf_all"][:, j] = ST_conf_j

        if var_diff != 0.0:
            S["ST_conf"][j] = Z * ST_conf_j.std(ddof=1)
        else:
            S["ST_conf"][j] = 0.0

    # Second order (+conf.)
    if calc_second_order:
        for j in range(D):
            BAr = BA[r, j]  # adapted: each resample taken once
            for k in range(j + 1, D):
                S["S2"][j, k] = second_order(np, A, AB[:, j], AB[:, k], BA[:, j], B, y)
                S["S2_conf"][j, k] = Z * second_order(
                    np, Ar, ABr[j], ABr[k], BAr, Br, yr  # adapted: the resamples and their spread taken above
                ).std(ddof=1)

    # Add problem context and override conversion method for special case
    S.problem = problem
    S.to_df = MethodType(to_df, S)

    return S


def run(np: Any, inputs: tuple) -> Any:
    """Compute Sobol' sensitivity indices and their confidence intervals with SALib.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What `codebases._sobol_data` returned: (the problem, the function's value at each point of the sample).

    Returns:
        The indices and their intervals, as the original's run returns them.
    """
    from SALib.analyze import sobol
    problem, values = inputs
    with numpy_of(np, sobol):
        # adapted: the copy of `analyze` above
        indices = analyze(np, problem, np.asarray(values), num_resamples=SOBOL_RESAMPLES, seed=SOBOL_SEED)
    return [indices[name] for name in ("S1", "S1_conf", "ST", "ST_conf", "S2", "S2_conf")]
