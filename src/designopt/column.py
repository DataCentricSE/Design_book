"""Distillation column models for Chapter 9 (BTX separation).

Two models with the same purpose as the Aspen Plus blocks used in the course:

* :func:`shortcut` - Fenske-Underwood-Gilliland-Kirkbride, like DSTWU;
* :func:`rigorous` - an equilibrium-stage model with constant relative
  volatilities and constant molar overflow, solved stage by stage. It plays
  the role of RadFrac: the feed stage matters and a specification can be
  infeasible with too few stages.

:class:`BTXProblem` wraps the models with a cost function so that the
optimisation code in the notebook does not depend on the simulator. The class
:class:`designopt.aspen.AspenColumn` offers the same ``evaluate`` method for
Aspen Plus, so the same optimisers can be run against the real simulator.

The models are deliberately simple (ideal VLE, saturated-liquid feed, total
condenser); they reproduce the qualitative behaviour of the rigorous
simulation, not its numbers.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

COMPONENTS = ["benzene", "toluene", "p-xylene"]
ALPHA = np.array([5.4, 2.3, 1.0])          # relative volatility to p-xylene, ~1 atm
MW = np.array([78.11, 92.14, 106.17])      # kg/kmol
LATENT = np.array([30.7e3, 33.2e3, 35.7e3])  # kJ/kmol at the normal boiling point


# ----------------------------------------------------------------- shortcut
def shortcut(alpha, z, F, n_light, purity=0.998, R_factor=1.2):
    """Fenske-Underwood-Gilliland-Kirkbride design of a sharp split.

    Components ``0..n_light-1`` go to the distillate. The light key is
    component ``n_light-1``, the heavy key ``n_light``. ``purity`` is the
    fraction of light (heavy) components in the distillate (bottoms).
    Returns a dict with Nmin, Rmin, R, N and the feed stage (counted from the
    top, condenser = stage 1, reboiler = stage N).
    """
    alpha, z = np.asarray(alpha, float), np.asarray(z, float)
    lk, hk = n_light - 1, n_light
    D = F * z[:n_light].sum()
    B = F - D
    # key flows from the purity specification (non-keys are sharply split)
    d_hk = (1 - purity) * D
    b_lk = (1 - purity) * B
    d_lk, b_hk = F * z[lk] - b_lk, F * z[hk] - d_hk
    a_lh = alpha[lk] / alpha[hk]
    Nmin = np.log((d_lk / d_hk) * (b_hk / b_lk)) / np.log(a_lh)
    # Underwood (saturated liquid feed, q = 1)
    theta = brentq(lambda t: np.sum(alpha * z / (alpha - t)), alpha[hk] + 1e-9, alpha[lk] - 1e-9)
    xD = np.zeros_like(z)
    xD[:n_light] = F * z[:n_light]
    xD[lk], xD[hk] = d_lk, d_hk
    xD /= xD.sum()
    Rmin = np.sum(alpha * xD / (alpha - theta)) - 1
    R = R_factor * Rmin
    X = (R - Rmin) / (R + 1)
    Y = 0.75 * (1 - X ** 0.5668)                                # Eduljee form of Gilliland
    N = (Nmin + Y) / (1 - Y)
    # Kirkbride: ratio of rectifying to stripping stages
    ratio = ((z[hk] / z[lk]) * (b_lk / B / (d_hk / D)) ** 2 * B / D) ** 0.206
    NF = N / (1 + ratio)
    return {"Nmin": Nmin, "Rmin": Rmin, "R": R, "N": N, "NF": NF + 1, "D": D}


def gilliland_R(Nstages, Nmin, Rmin):
    """Reflux ratio for a given number of stages from Gilliland's correlation."""
    Y = (Nstages - Nmin) / (Nstages + 1)
    if Y <= 0:
        return np.inf
    if Y >= 0.75 * (1 - 1e-9):                 # correlation saturates: R -> Rmin
        return Rmin
    f = lambda R: 0.75 * (1 - ((R - Rmin) / (R + 1)) ** 0.5668) - Y
    return brentq(f, Rmin * (1 + 1e-9), 1e4)


# ---------------------------------------------------------------- rigorous
def column_profile(alpha, z, F, N, NF, R, D, tol=1e-10, maxiter=20):
    """Liquid composition profile of a CMO column with constant volatilities.

    Stage 1 is the total condenser, stage N the partial reboiler, feed
    (saturated liquid) enters stage NF. Returns x with shape (N, n_comp).
    """
    alpha, z = np.asarray(alpha, float), np.asarray(z, float)
    nc = z.size
    B = F - D
    Lr, V = R * D, (R + 1) * D
    Ls = Lr + F
    L = np.where(np.arange(1, N + 1) < NF, Lr, Ls)             # liquid leaving each stage

    def profile(abar):
        K = alpha[None, :] / abar[:, None]                     # K[j, i] = alpha_i / sum_k alpha_k x_kj
        K[0, :] = 0.0                                          # total condenser: no vapour leaves
        x = np.empty((N, nc))
        for i in range(nc):
            ab = np.zeros((3, N))                              # banded matrix (upper, diag, lower)
            rhs = np.zeros(N)
            diag = -(L + V * K[:, i])
            diag[0] = -(Lr + D)
            diag[-1] = -(B + V * K[-1, i])
            ab[1] = diag
            ab[0, 1:] = V * K[1:, i]                           # vapour from the stage below
            ab[2, :-1] = L[:-1]                                # liquid from the stage above
            rhs[NF - 1] = -F * z[i]
            x[:, i] = solve_banded((1, 1), ab, rhs)
        x = np.clip(x, 1e-300, None)
        return x / x.sum(axis=1, keepdims=True)

    # 1) a few substitution sweeps on the stage volatilities abar_j = sum_i alpha_i x_ij
    abar = np.full(N, alpha @ z)
    for _ in range(30):
        abar = profile(abar) @ alpha
    x = profile(abar)

    # 2) Newton's method on the full set of stage component balances
    Lin = np.r_[0.0, L[:-1]]                                   # liquid entering from above
    Lout = L.copy(); Lout[0] = Lr + D; Lout[-1] = B             # liquid (and products) leaving
    feed = np.zeros((N, nc)); feed[NF - 1] = F * z

    def residual(xf):
        x = xf.reshape(N, nc)
        y = alpha * x / (x @ alpha)[:, None]
        y[0] = 0.0                                             # total condenser
        up = np.vstack([y[1:], np.zeros(nc)])                  # vapour entering from below
        down = np.vstack([np.zeros(nc), x[:-1]])
        return (Lin[:, None] * down + V * up + feed - Lout[:, None] * x - V * y).ravel()

    xf = x.ravel()
    for _ in range(maxiter):
        r = residual(xf)
        if np.max(np.abs(r)) < tol * F:
            break
        h = 1e-7
        J = np.empty((xf.size, xf.size))
        for k in range(xf.size):
            e = xf.copy(); e[k] += h
            J[:, k] = (residual(e) - r) / h
        try:
            step = np.linalg.solve(J, r)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, r, rcond=None)[0]
        xf = np.clip(xf - step, 1e-16, None)
    x = xf.reshape(N, nc)
    return x / x.sum(axis=1, keepdims=True)


def rigorous(alpha, z, F, N, NF, n_light, purity=0.998, R_max=60.0):
    """Minimum reflux ratio that meets the purity specification with N stages
    and feed stage NF. Returns (R, x_profile) or (inf, None) if infeasible."""
    D = F * np.sum(np.asarray(z)[:n_light])
    spec = lambda R: column_profile(alpha, z, F, N, NF, R, D)[0, :n_light].sum() - purity
    if not (2 <= NF <= N - 1) or spec(R_max) < 0:
        return np.inf, None
    if spec(0.05) >= 0:                       # specification met even at very low reflux
        return 0.05, column_profile(alpha, z, F, N, NF, 0.05, D)
    R = brentq(spec, 0.05, R_max, xtol=1e-6)
    return R, column_profile(alpha, z, F, N, NF, R, D)


# ------------------------------------------------------------------- costs
STEAM = 8.22e-6     # $/kJ, 10 barg steam (8.22 $/GJ)
WATER = 0.354e-6    # $/kJ, cooling water (0.354 $/GJ)
HOURS = 8000.0      # operating hours per year


def column_cost(N, V, Q_reb, Q_cond, efficiency=0.7, payback=3.0):
    """Total annual cost [$/yr] of a column: annualised shell, trays and heat
    exchangers plus utilities. Simplified correlations in the spirit of
    Douglas (1988); V in kmol/h, duties in kW."""
    diameter = 0.1036 * np.sqrt(V)                  # m, 1 atm, ~1 m/s vapour velocity
    height = 0.61 * N / efficiency + 4.0            # m
    shell = 17640 * diameter ** 1.066 * height ** 0.802
    trays = 229 * diameter ** 1.55 * height
    exchangers = 2 * 7300 * (Q_reb ** 0.65 + Q_cond ** 0.65) / 10    # rough area-based cost
    capital = (shell + trays + exchangers) / payback
    utilities = HOURS * 3600 * (STEAM * Q_reb + WATER * Q_cond)
    return capital + utilities, capital, utilities


class BTXProblem:
    """BTX separation: feed 10 000 kg/h, one third of each component by mass."""

    def __init__(self, feed_kg_h=10_000.0, mass_frac=(1 / 3, 1 / 3, 1 / 3), purity=0.998):
        w = np.asarray(mass_frac, float)
        n = feed_kg_h * w / MW
        self.F, self.z, self.purity = n.sum(), n / n.sum(), purity
        self.n_evals = 0

    def evaluate(self, N, NF, F, z, n_light, alpha=ALPHA):
        """Simulate one column; returns a dict with R, duties [kW] and TAC [$/yr],
        or TAC = inf if the specification cannot be met (simulator failure)."""
        self.n_evals += 1
        try:
            R, x = rigorous(alpha, z, F, int(N), int(NF), n_light, self.purity)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            R, x = np.inf, None                       # numerical failure = failed simulation
        if not np.isfinite(R):
            return {"R": np.inf, "TAC": np.inf}
        D = F * np.sum(z[:n_light])
        V = (R + 1) * D
        Q_reb = V * float(x[-1] @ LATENT) / 3600.0
        Q_cond = V * float(x[0] @ LATENT) / 3600.0
        tac, cap, util = column_cost(N, V, Q_reb, Q_cond)
        B = F - D
        zB = np.zeros_like(z)
        zD = x[0]
        zB = (F * np.asarray(z) - D * zD) / B
        if (np.any(zB < -1e-6) or np.any(zD < -1e-6)
                or abs(zD[:n_light].sum() - self.purity) > 1e-4):
            return {"R": np.inf, "TAC": np.inf}       # spurious (non-physical) solution = failure
        return {"R": R, "V": V, "Q_reb": Q_reb, "Q_cond": Q_cond, "TAC": tac,
                "capital": cap, "utilities": util, "D": D, "B": B, "xD": zD, "xB": zB}
