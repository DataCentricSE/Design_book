"""Isothermal CSTR with a consecutive reaction, used as a "virtual laboratory".

Reaction network (liquid phase, constant density)::

    A + B -> C     r1 = k1(T) * cA * cB      (desired product C)
    C     -> D     r2 = k2(T) * cC           (undesired by-product D)

Rate constants follow the Arrhenius law written around a reference
temperature ``T_ref`` to keep the parameters well conditioned::

    k_i(T) = k_i,ref * exp(-Ea_i / R * (1/T - 1/T_ref))

The steady-state balances of an ideal CSTR with residence time ``tau`` have a
closed-form solution, so a single "experiment" costs microseconds. This makes
the model convenient for teaching design of experiments, model-based DoE and
data-driven optimisation without a commercial simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

R_GAS = 8.314  # J/(mol K)


@dataclass
class CSTRModel:
    """Steady-state isothermal CSTR, A + B -> C -> D.

    Parameters
    ----------
    k1_ref : float
        Rate constant of A + B -> C at ``T_ref`` [L/(mol min)].
    k2_ref : float
        Rate constant of C -> D at ``T_ref`` [1/min].
    Ea1, Ea2 : float
        Activation energies [J/mol].
    T_ref : float
        Reference temperature [K].
    cA0 : float
        Feed concentration of A [mol/L].
    """

    k1_ref: float = 0.10
    k2_ref: float = 0.02
    Ea1: float = 50_000.0
    Ea2: float = 90_000.0
    T_ref: float = 340.0
    cA0: float = 1.0

    def rate_constants(self, T):
        """Return (k1, k2) at temperature ``T`` [K]."""
        T = np.asarray(T, dtype=float)
        arg = 1.0 / T - 1.0 / self.T_ref
        k1 = self.k1_ref * np.exp(-self.Ea1 / R_GAS * arg)
        k2 = self.k2_ref * np.exp(-self.Ea2 / R_GAS * arg)
        return k1, k2

    def steady_state(self, tau, T, ratio):
        """Outlet concentrations for residence time ``tau`` [min], temperature
        ``T`` [K] and feed ratio ``ratio = cB0/cA0`` [-].

        Inputs may be scalars or broadcastable arrays. Returns a dict with
        ``cA, cB, cC, cD`` [mol/L].
        """
        tau = np.asarray(tau, dtype=float)
        ratio = np.asarray(ratio, dtype=float)
        k1, k2 = self.rate_constants(T)
        cA0 = self.cA0
        cB0 = ratio * cA0
        # A balance with cB = cB0 - (cA0 - cA) gives a quadratic in cA:
        #   tau*k1*cA^2 + (1 + tau*k1*(cB0 - cA0))*cA - cA0 = 0
        a = tau * k1
        b = 1.0 + tau * k1 * (cB0 - cA0)
        cA = (-b + np.sqrt(b**2 + 4.0 * a * cA0)) / (2.0 * a)
        cB = cB0 - (cA0 - cA)
        r1_tau = cA0 - cA  # = tau * r1
        cC = r1_tau / (1.0 + tau * k2)
        cD = tau * k2 * cC
        return {"cA": cA, "cB": cB, "cC": cC, "cD": cD}

    def yield_C(self, tau, T, ratio):
        """Yield of C based on A fed, Y_C = cC / cA0 [-]."""
        return self.steady_state(tau, T, ratio)["cC"] / self.cA0

    def margin(self, tau, T, ratio, cost_B=0.2, cost_tau=0.005):
        """Specific economic margin of the reactor [-].

        Phi = Y_C - cost_B * (ratio - 1) - cost_tau * tau

        The value of C is the unit of money. ``cost_B`` prices the excess of B
        fed above the stoichiometric amount (it is not recovered) and
        ``cost_tau`` [1/min] stands for the capital cost of reactor volume,
        which is proportional to the residence time at fixed throughput.
        Unlike the yield, the margin has an interior optimum.
        """
        ratio = np.asarray(ratio, dtype=float)
        tau = np.asarray(tau, dtype=float)
        return (self.yield_C(tau, T, ratio)
                - cost_B * (ratio - 1.0) - cost_tau * tau)

    def selectivity_C(self, tau, T, ratio):
        """Selectivity of C over D, S = cC / (cC + cD) [-]."""
        s = self.steady_state(tau, T, ratio)
        return s["cC"] / (s["cC"] + s["cD"])


@dataclass
class VirtualLab:
    """Noisy "laboratory" wrapper around :class:`CSTRModel`.

    Each call to :meth:`run` returns a measured response with additive
    Gaussian noise, mimicking a real experiment. ``response`` selects the
    measured quantity: ``"margin"`` (default) or ``"yield"``.
    """

    model: CSTRModel = field(default_factory=CSTRModel)
    noise_sd: float = 0.01
    response: str = "margin"
    seed: int | None = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.n_runs = 0

    def run(self, tau, T, ratio):
        """Measured response for the given operating point(s)."""
        if self.response == "margin":
            y = self.model.margin(tau, T, ratio)
        elif self.response == "yield":
            y = self.model.yield_C(tau, T, ratio)
        else:
            raise ValueError(f"unknown response {self.response!r}")
        y = y + self.rng.normal(0.0, self.noise_sd, size=np.shape(y))
        self.n_runs += int(np.size(y))
        return y
