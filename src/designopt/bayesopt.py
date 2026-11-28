"""A compact Bayesian optimisation loop for teaching (maximisation).

Gaussian-process surrogate from scikit-learn (Matern 5/2 kernel with automatic
relevance determination plus a white-noise term) and the expected-improvement
acquisition function, maximised by multi-start L-BFGS-B on the unit cube.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

# hyperparameters at their bounds are common with few data; keep notebooks readable
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def make_gp(dim, seed=0):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.full(dim, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1e-1)))
    return GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3,
                                    random_state=seed)


def expected_improvement(mu, sd, y_best, xi=0.01):
    """EI for maximisation; ``xi`` >= 0 encourages exploration."""
    sd = np.maximum(sd, 1e-12)
    z = (mu - y_best - xi) / sd
    return (mu - y_best - xi) * norm.cdf(z) + sd * norm.pdf(z)


def upper_confidence_bound(mu, sd, beta=2.0):
    return mu + beta * sd


def propose(gp, y_best, dim, rng, n_starts=20, xi=0.01):
    """Maximise EI over [0, 1]^dim; returns the next point."""
    def neg_ei(u):
        mu, sd = gp.predict(u.reshape(1, -1), return_std=True)
        return -expected_improvement(mu, sd, y_best, xi)[0]

    starts = rng.random((n_starts, dim))
    best = min((minimize(neg_ei, s, bounds=[(0, 1)] * dim, method="L-BFGS-B")
                for s in starts), key=lambda r: r.fun)
    return best.x


def bayes_opt(f, bounds, n_init=8, n_iter=20, seed=0, xi=0.01):
    """Maximise noisy black box ``f(x)`` over box ``bounds`` (list of (lo, hi)).

    Returns (X, y, gp): all evaluated points in natural units, their observed
    values and the final GP (trained on unit-cube inputs).
    """
    bounds = np.asarray(bounds, float)
    dim = len(bounds)
    rng = np.random.default_rng(seed)
    to_nat = lambda U: bounds[:, 0] + U * (bounds[:, 1] - bounds[:, 0])
    U = qmc.LatinHypercube(d=dim, seed=seed).random(n_init)
    y = np.array([f(to_nat(u)) for u in U])
    gp = make_gp(dim, seed)
    for _ in range(n_iter):
        gp.fit(U, y)
        # incumbent: best posterior mean at the evaluated points (robust to noise)
        y_best = gp.predict(U).max()
        u_next = propose(gp, y_best, dim, rng, xi=xi)
        U = np.vstack([U, u_next])
        y = np.append(y, f(to_nat(u_next)))
    gp.fit(U, y)
    return to_nat(U), y, gp


def recommend(gp, X_unit, bounds):
    """Point with the best GP mean among the evaluated points (natural units)."""
    bounds = np.asarray(bounds, float)
    i = int(np.argmax(gp.predict(X_unit)))
    return bounds[:, 0] + X_unit[i] * (bounds[:, 1] - bounds[:, 0])
