"""Isoneutral mixing of the Veros ocean model, adapted: its time level read once, its sums deferred.

Copied from delivery/apps/vendor/pyhpc/isoneutral_mixing/isoneutral_numpy.py
(pyhpc-benchmarks' NumPy implementation of Veros' `isoneutral_diffusion_pre`).
Two things kept the layer from fusing parts of it:

- Temperature and salinity carry three time levels as their last axis, and the
  routine reads only level `tau`: `temp[:, :, :, tau]` is every third element,
  an array that steps. The layer gives up a program on such arrays where
  copying them into a buffer would cost what it saves, so the gradients and the
  density derivatives were computed node by node by NumPy. Taken once each into
  a contiguous array, they are read where they lie.
- The three sums of the diffusivities, `sumz`, `sumx` and `sumy`, were views of
  a new array, `np.zeros_like(K_11)[1:-2, 2:-2]`, added into with `+=`. An
  in-place operator into a view of an array that has its values is made as the
  program writes it, so each of the sixteen `+=` computed everything pending
  first, and its own addition was a NumPy call of its own. Made as arrays of
  their own, and `sumz[:, :, ki:] += e` written as the assignment it is, the
  additions wait, and each is the last operation of the expression that feeds
  it.

Every value read and every operation is the original's, in the original's
order, so the bits are the same.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from prototypes.lazy.programs import corpus

PROGRAM = "veros_isoneutral"
CHANGES = (
    "Temperature and salinity at time level `tau` taken once each with `np.ascontiguousarray`, and read from "
    "there: the gradients and the density derivatives read arrays in one run, so the layer fuses the seven "
    "expressions it gave up for arrays that step over elements.",
    "`sumz`, `sumx` and `sumy` made with `np.zeros_like` of the part they cover, where the original took that "
    "part of a new array: `+=` into them waits as a write, where `+=` into a view of an array with its values was "
    "made at once, computing everything pending first.",
    "`sumz[:, :, ki:] += e` written `sumz[:, :, ki:] = sumz[:, :, ki:] + e`: the addition into part of the sum "
    "is a deferred write, which the layer fuses with the expression `e`, where the in-place operator on the part "
    "was NumPy's call of its own.",
)


def get_drhodT(salt, temp, p):
    rho0 = 1024.0
    z0 = 0.0
    theta0 = 283.0 - 273.15
    grav = 9.81
    betaT = 1.67e-4
    betaTs = 1e-5
    gammas = 1.1e-8

    zz = -p - z0
    thetas = temp - theta0
    return -(betaTs * thetas + betaT * (1 - gammas * grav * zz * rho0)) * rho0


def get_drhodS(salt, temp, p):
    betaS = 0.78e-3
    rho0 = 1024.0
    return betaS * rho0 * np.ones_like(temp)


def isoneutral_diffusion_pre(
    maskT,
    maskU,
    maskV,
    maskW,
    dxt,
    dxu,
    dyt,
    dyu,
    dzt,
    dzw,
    cost,
    cosu,
    salt,
    temp,
    zt,
    K_iso,
    K_11,
    K_22,
    K_33,
    Ai_ez,
    Ai_nz,
    Ai_bx,
    Ai_by,
):
    """
    Isopycnal diffusion for tracer
    following functional formulation by Griffies et al
    Code adopted from MOM2.1
    """
    epsln = 1e-20
    iso_slopec = 1e-3
    iso_dslope = 1e-3
    K_iso_steep = 50.0
    tau = 0

    dTdx = np.zeros_like(K_11)
    dSdx = np.zeros_like(K_11)
    dTdy = np.zeros_like(K_11)
    dSdy = np.zeros_like(K_11)
    dTdz = np.zeros_like(K_11)
    dSdz = np.zeros_like(K_11)
    salt_tau = np.ascontiguousarray(salt[:, :, :, tau])  # adapted: one copy, so what reads it reads one run
    temp_tau = np.ascontiguousarray(temp[:, :, :, tau])  # adapted: the same for temperature

    """
    drho_dt and drho_ds at centers of T cells
    """
    drdT = maskT * get_drhodT(salt_tau, temp_tau, np.abs(zt))  # adapted: the time level's own array
    drdS = maskT * get_drhodS(salt_tau, temp_tau, np.abs(zt))  # adapted: the time level's own array

    """
    gradients at top face of T cells
    """
    dTdz[:, :, :-1] = (
        maskW[:, :, :-1]
        * (temp_tau[:, :, 1:] - temp_tau[:, :, :-1])  # adapted: the time level's own array
        / dzw[np.newaxis, np.newaxis, :-1]
    )
    dSdz[:, :, :-1] = (
        maskW[:, :, :-1]
        * (salt_tau[:, :, 1:] - salt_tau[:, :, :-1])  # adapted: the time level's own array
        / dzw[np.newaxis, np.newaxis, :-1]
    )

    """
    gradients at eastern face of T cells
    """
    dTdx[:-1, :, :] = (
        maskU[:-1, :, :]
        * (temp_tau[1:, :, :] - temp_tau[:-1, :, :])  # adapted: the time level's own array
        / (dxu[:-1, np.newaxis, np.newaxis] * cost[np.newaxis, :, np.newaxis])
    )
    dSdx[:-1, :, :] = (
        maskU[:-1, :, :]
        * (salt_tau[1:, :, :] - salt_tau[:-1, :, :])  # adapted: the time level's own array
        / (dxu[:-1, np.newaxis, np.newaxis] * cost[np.newaxis, :, np.newaxis])
    )

    """
    gradients at northern face of T cells
    """
    dTdy[:, :-1, :] = (
        maskV[:, :-1, :]
        * (temp_tau[:, 1:, :] - temp_tau[:, :-1, :])  # adapted: the time level's own array
        / dyu[np.newaxis, :-1, np.newaxis]
    )
    dSdy[:, :-1, :] = (
        maskV[:, :-1, :]
        * (salt_tau[:, 1:, :] - salt_tau[:, :-1, :])  # adapted: the time level's own array
        / dyu[np.newaxis, :-1, np.newaxis]
    )

    def dm_taper(sx):
        """
        tapering function for isopycnal slopes
        """
        return 0.5 * (1.0 + np.tanh((-np.abs(sx) + iso_slopec) / iso_dslope))

    """
    Compute Ai_ez and K11 on center of east face of T cell.
    """
    diffloc = np.zeros_like(K_11)
    diffloc[1:-2, 2:-2, 1:] = 0.25 * (
        K_iso[1:-2, 2:-2, 1:]
        + K_iso[1:-2, 2:-2, :-1]
        + K_iso[2:-1, 2:-2, 1:]
        + K_iso[2:-1, 2:-2, :-1]
    )
    diffloc[1:-2, 2:-2, 0] = 0.5 * (K_iso[1:-2, 2:-2, 0] + K_iso[2:-1, 2:-2, 0])

    sumz = np.zeros_like(K_11[1:-2, 2:-2])  # adapted: an array of its own, so `+=` into it waits
    for kr in range(2):
        ki = 0 if kr == 1 else 1
        for ip in range(2):
            drodxe = (
                drdT[1 + ip : -2 + ip, 2:-2, ki:] * dTdx[1:-2, 2:-2, ki:]
                + drdS[1 + ip : -2 + ip, 2:-2, ki:] * dSdx[1:-2, 2:-2, ki:]
            )
            drodze = (
                drdT[1 + ip : -2 + ip, 2:-2, ki:]
                * dTdz[1 + ip : -2 + ip, 2:-2, : -1 + kr or None]
                + drdS[1 + ip : -2 + ip, 2:-2, ki:]
                * dSdz[1 + ip : -2 + ip, 2:-2, : -1 + kr or None]
            )
            sxe = -drodxe / (np.minimum(0.0, drodze) - epsln)
            taper = dm_taper(sxe)
            sumz[:, :, ki:] = sumz[:, :, ki:] + (  # adapted: a write the layer defers
                dzw[np.newaxis, np.newaxis, : -1 + kr or None]
                * maskU[1:-2, 2:-2, ki:]
                * np.maximum(K_iso_steep, diffloc[1:-2, 2:-2, ki:] * taper)
            )
            Ai_ez[1:-2, 2:-2, ki:, ip, kr] = taper * sxe * maskU[1:-2, 2:-2, ki:]
    K_11[1:-2, 2:-2, :] = sumz / (4.0 * dzt[np.newaxis, np.newaxis, :])

    """
    Compute Ai_nz and K_22 on center of north face of T cell.
    """
    diffloc[...] = 0
    diffloc[2:-2, 1:-2, 1:] = 0.25 * (
        K_iso[2:-2, 1:-2, 1:]
        + K_iso[2:-2, 1:-2, :-1]
        + K_iso[2:-2, 2:-1, 1:]
        + K_iso[2:-2, 2:-1, :-1]
    )
    diffloc[2:-2, 1:-2, 0] = 0.5 * (K_iso[2:-2, 1:-2, 0] + K_iso[2:-2, 2:-1, 0])

    sumz = np.zeros_like(K_11[2:-2, 1:-2])  # adapted: an array of its own, so `+=` into it waits
    for kr in range(2):
        ki = 0 if kr == 1 else 1
        for jp in range(2):
            drodyn = (
                drdT[2:-2, 1 + jp : -2 + jp, ki:] * dTdy[2:-2, 1:-2, ki:]
                + drdS[2:-2, 1 + jp : -2 + jp, ki:] * dSdy[2:-2, 1:-2, ki:]
            )
            drodzn = (
                drdT[2:-2, 1 + jp : -2 + jp, ki:]
                * dTdz[2:-2, 1 + jp : -2 + jp, : -1 + kr or None]
                + drdS[2:-2, 1 + jp : -2 + jp, ki:]
                * dSdz[2:-2, 1 + jp : -2 + jp, : -1 + kr or None]
            )
            syn = -drodyn / (np.minimum(0.0, drodzn) - epsln)
            taper = dm_taper(syn)
            sumz[:, :, ki:] = sumz[:, :, ki:] + (  # adapted: a write the layer defers
                dzw[np.newaxis, np.newaxis, : -1 + kr or None]
                * maskV[2:-2, 1:-2, ki:]
                * np.maximum(K_iso_steep, diffloc[2:-2, 1:-2, ki:] * taper)
            )
            Ai_nz[2:-2, 1:-2, ki:, jp, kr] = taper * syn * maskV[2:-2, 1:-2, ki:]
    K_22[2:-2, 1:-2, :] = sumz / (4.0 * dzt[np.newaxis, np.newaxis, :])

    """
    compute Ai_bx, Ai_by and K33 on top face of T cell.
    """
    sumx = np.zeros_like(K_11[2:-2, 2:-2, :-1])  # adapted: an array of its own, so `+=` into it waits
    sumy = np.zeros_like(K_11[2:-2, 2:-2, :-1])  # adapted: the same

    for kr in range(2):
        drodzb = (
            drdT[2:-2, 2:-2, kr : -1 + kr or None] * dTdz[2:-2, 2:-2, :-1]
            + drdS[2:-2, 2:-2, kr : -1 + kr or None] * dSdz[2:-2, 2:-2, :-1]
        )

        # eastward slopes at the top of T cells
        for ip in range(2):
            drodxb = (
                drdT[2:-2, 2:-2, kr : -1 + kr or None]
                * dTdx[1 + ip : -3 + ip, 2:-2, kr : -1 + kr or None]
                + drdS[2:-2, 2:-2, kr : -1 + kr or None]
                * dSdx[1 + ip : -3 + ip, 2:-2, kr : -1 + kr or None]
            )
            sxb = -drodxb / (np.minimum(0.0, drodzb) - epsln)
            taper = dm_taper(sxb)
            sumx += (
                dxu[1 + ip : -3 + ip, np.newaxis, np.newaxis]
                * K_iso[2:-2, 2:-2, :-1]
                * taper
                * sxb ** 2
                * maskW[2:-2, 2:-2, :-1]
            )
            Ai_bx[2:-2, 2:-2, :-1, ip, kr] = taper * sxb * maskW[2:-2, 2:-2, :-1]

        # northward slopes at the top of T cells
        for jp in range(2):
            facty = cosu[1 + jp : -3 + jp] * dyu[1 + jp : -3 + jp]
            drodyb = (
                drdT[2:-2, 2:-2, kr : -1 + kr or None]
                * dTdy[2:-2, 1 + jp : -3 + jp, kr : -1 + kr or None]
                + drdS[2:-2, 2:-2, kr : -1 + kr or None]
                * dSdy[2:-2, 1 + jp : -3 + jp, kr : -1 + kr or None]
            )
            syb = -drodyb / (np.minimum(0.0, drodzb) - epsln)
            taper = dm_taper(syb)
            sumy += (
                facty[np.newaxis, :, np.newaxis]
                * K_iso[2:-2, 2:-2, :-1]
                * taper
                * syb ** 2
                * maskW[2:-2, 2:-2, :-1]
            )
            Ai_by[2:-2, 2:-2, :-1, jp, kr] = taper * syb * maskW[2:-2, 2:-2, :-1]

    K_33[2:-2, 2:-2, :-1] = sumx / (4 * dxt[2:-2, np.newaxis, np.newaxis]) + sumy / (
        4 * dyt[np.newaxis, 2:-2, np.newaxis] * cost[np.newaxis, 2:-2, np.newaxis]
    )
    K_33[2:-2, 2:-2, -1] = 0.0


def _run(*inputs: Any) -> tuple:
    """Run the routine, as the vendored module's `run` does.

    Args:
        *inputs: The 23 arrays of `isoneutral_diffusion_pre`, in its order; the last seven are written into.

    Returns:
        The last seven inputs: K_11, K_22, K_33, Ai_ez, Ai_nz, Ai_bx and Ai_by, as the routine left them.
    """
    isoneutral_diffusion_pre(*inputs)
    return inputs[-7:]


def run(np: Any, inputs: tuple) -> Any:
    """Run the adapted routine on copies of its inputs, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in, made this module's `np` for the run.
        inputs: What pyhpc-benchmarks' `generate_inputs` returned.

    Returns:
        What the original's `run` returns: the seven arrays the routine writes into.
    """
    with corpus.numpy_of(np, sys.modules[__name__]):
        return _run(*(np.array(array) for array in inputs))
