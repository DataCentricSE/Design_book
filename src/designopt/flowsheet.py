"""Sequential-modular flowsheet calculation with splitters and mixers.

A stream is a dict with mass flow ``F`` [kg/h], mass fractions ``w`` (array),
temperature ``T`` [K] and specific heat ``cp`` [J/(kg K)]. Pressure is not
tracked. Used in Chapters 2 and 3.
"""
from __future__ import annotations

import numpy as np


def stream(F, w, T, cp):
    return {"F": float(F), "w": np.asarray(w, float), "T": float(T), "cp": float(cp)}


def splitter(s_in, fractions):
    """Split a stream; outlets have the inlet composition and state.

    Degrees of freedom: N - 1 split fractions for N outlets.
    """
    fractions = np.asarray(fractions, float)
    if not np.isclose(fractions.sum(), 1.0):
        raise ValueError("split fractions must sum to 1")
    return [stream(x * s_in["F"], s_in["w"], s_in["T"], s_in["cp"]) for x in fractions]


def mixer(*inlets):
    """Adiabatic mixer: total, component and enthalpy balances.

    The specific heat of the outlet is the mass-weighted average of the inlets
    (ideal mixture, no heat of mixing), so the energy balance
    sum F_i cp_i T_i = F cp T gives the outlet temperature.
    """
    F = sum(s["F"] for s in inlets)
    w = sum(s["F"] * s["w"] for s in inlets) / F
    cp = sum(s["F"] * s["cp"] for s in inlets) / F
    T = sum(s["F"] * s["cp"] * s["T"] for s in inlets) / (F * cp)
    return stream(F, w, T, cp)


def to_vector(s):
    """Stream as a vector [F, w..., T, cp] (used for tear-stream convergence)."""
    return np.concatenate([[s["F"]], s["w"], [s["T"], s["cp"]]])


def from_vector(v):
    return stream(v[0], v[1:-2], v[-2], v[-1])


def successive_substitution(g, x0, tol=1e-8, maxiter=500):
    """Solve x = g(x) by direct iteration; returns (x, history of ||g(x)-x||)."""
    x = np.asarray(x0, float)
    hist = []
    for _ in range(maxiter):
        gx = g(x)
        err = np.linalg.norm(gx - x, np.inf)
        hist.append(err)
        x = gx
        if err < tol:
            break
    return x, np.array(hist)


def wegstein(g, x0, tol=1e-8, maxiter=500, qmin=-5.0, qmax=0.0):
    """Wegstein acceleration of x = g(x), element by element (bounded q)."""
    x_old = np.asarray(x0, float)
    g_old = g(x_old)
    x = g_old.copy()
    hist = [np.linalg.norm(g_old - x_old, np.inf)]
    for _ in range(maxiter):
        gx = g(x)
        err = np.linalg.norm(gx - x, np.inf)
        hist.append(err)
        if err < tol:
            x = gx
            break
        dx = x - x_old
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(np.abs(dx) > 1e-14, (gx - g_old) / dx, 0.0)
            q = np.clip(np.where(np.abs(s - 1) > 1e-14, s / (s - 1), 0.0), qmin, qmax)
        x_new = q * x + (1 - q) * gx
        x_old, g_old, x = x, gx, x_new
    return x, np.array(hist)
