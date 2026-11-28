"""Isothermal batch reactor for A + B -> C -> D, with parametric sensitivities.

Used in Chapter 12 (model-based design of experiments). The kinetics are the
same as in :mod:`designopt.cstr`; here they are run in a batch reactor and the
kinetic parameters are the unknowns to be estimated.

Parameter vector (well scaled for estimation)::

    theta = [ln k1_ref, ln k2_ref, Ea1 / 1e4, Ea2 / 1e4]

with k_ref at ``T_ref`` = 340 K (k1 in L/(mol min), k2 in 1/min, Ea in J/mol).
Measured outputs are the concentrations of A and C [mol/L].
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .cstr import R_GAS

THETA_TRUE = np.array([np.log(0.10), np.log(0.02), 5.0, 9.0])
THETA_NAMES = [r"$\ln k_{1,\mathrm{ref}}$", r"$\ln k_{2,\mathrm{ref}}$",
               r"$E_{a1}/10^4$", r"$E_{a2}/10^4$"]


class BatchKinetics:
    """Isothermal batch reactor model with outputs y = [cA, cC]."""

    def __init__(self, cA0=1.0, cB0=1.2, T_ref=340.0, rtol=1e-8, atol=1e-10):
        self.cA0, self.cB0, self.T_ref = cA0, cB0, T_ref
        self.rtol, self.atol = rtol, atol

    def rate_constants(self, theta, T):
        arg = 1.0 / T - 1.0 / self.T_ref
        k1 = np.exp(theta[0] - theta[2] * 1e4 / R_GAS * arg)
        k2 = np.exp(theta[1] - theta[3] * 1e4 / R_GAS * arg)
        return k1, k2

    def simulate(self, theta, T, times):
        """Concentrations of A and C at ``times`` [min]; shape (len(times), 2)."""
        k1, k2 = self.rate_constants(theta, T)

        def rhs(_, c):
            cA, cB, cC, _cD = c
            r1, r2 = k1 * cA * cB, k2 * cC
            return [-r1, -r1, r1 - r2, r2]

        times = np.asarray(times, dtype=float)
        sol = solve_ivp(rhs, (0.0, times.max()), [self.cA0, self.cB0, 0.0, 0.0],
                        t_eval=times, method="LSODA", rtol=self.rtol, atol=self.atol)
        return sol.y[[0, 2]].T

    def sensitivities(self, theta, T, times, h=1e-5):
        """dy/dtheta by central differences; shape (len(times), 2, n_theta)."""
        theta = np.asarray(theta, dtype=float)
        S = np.empty((len(times), 2, theta.size))
        for j in range(theta.size):
            dp = np.zeros_like(theta)
            dp[j] = h
            S[:, :, j] = (self.simulate(theta + dp, T, times)
                          - self.simulate(theta - dp, T, times)) / (2 * h)
        return S

    def fim(self, theta, design, sigma=0.02):
        """Fisher information matrix of a design.

        ``design`` is a list of runs ``(T, times)``. Measurements of cA and cC
        are independent with standard deviation ``sigma`` [mol/L].
        """
        F = np.zeros((len(theta), len(theta)))
        for T, times in design:
            S = self.sensitivities(theta, T, np.sort(np.asarray(times, float)))
            Q = S.reshape(-1, len(theta))
            F += Q.T @ Q / sigma**2
        return F


def d_criterion(F):
    """log det F (to be maximised)."""
    sign, logdet = np.linalg.slogdet(F)
    return logdet if sign > 0 else -np.inf


def a_criterion(F):
    """trace(F^-1) (to be minimised)."""
    return np.trace(np.linalg.inv(F))


def e_criterion(F):
    """Smallest eigenvalue of F (to be maximised)."""
    return np.linalg.eigvalsh(F)[0]
