"""Teaching implementations of derivative-free global optimisers.

All functions minimise ``f`` over a box ``bounds`` (sequence of (low, high)
pairs) and return a dict with the best point ``x``, its value ``f``, the
number of function evaluations ``nfev`` and the best-so-far history ``hist``
(one entry per evaluation). They are written for clarity, not speed.
"""
from __future__ import annotations

import numpy as np


def _box(bounds):
    b = np.asarray(bounds, dtype=float)
    return b[:, 0], b[:, 1]


class _Counter:
    """Wrap ``f`` to count evaluations and record the best-so-far value."""

    def __init__(self, f):
        self.f, self.hist, self.best_x, self.best_f = f, [], None, np.inf

    def __call__(self, x):
        y = float(self.f(x))
        if y < self.best_f:
            self.best_f, self.best_x = y, np.array(x, dtype=float)
        self.hist.append(self.best_f)
        return y

    def result(self):
        return {"x": self.best_x, "f": self.best_f, "nfev": len(self.hist),
                "hist": np.array(self.hist)}


def pso(f, bounds, n_particles=20, n_iter=50, w=0.7, c1=1.5, c2=1.5, seed=0):
    """Global-best particle swarm optimisation (Kennedy and Eberhart, 1995)."""
    rng = np.random.default_rng(seed)
    lo, hi = _box(bounds)
    F = _Counter(f)
    x = lo + rng.random((n_particles, lo.size)) * (hi - lo)
    v = 0.1 * (hi - lo) * rng.standard_normal(x.shape)
    p, fp = x.copy(), np.array([F(xi) for xi in x])
    for _ in range(n_iter - 1):
        g = p[np.argmin(fp)]
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = w * v + c1 * r1 * (p - x) + c2 * r2 * (g - x)   # inertia + cognitive + social
        x = np.clip(x + v, lo, hi)
        fx = np.array([F(xi) for xi in x])
        better = fx < fp
        p[better], fp[better] = x[better], fx[better]
    return F.result()


def ga(f, bounds, pop_size=20, n_gen=50, p_mut=0.2, sigma=0.1, n_elite=2, seed=0):
    """Real-coded genetic algorithm: tournament selection, blend crossover,
    Gaussian mutation and elitism."""
    rng = np.random.default_rng(seed)
    lo, hi = _box(bounds)
    F = _Counter(f)
    pop = lo + rng.random((pop_size, lo.size)) * (hi - lo)
    fit = np.array([F(x) for x in pop])
    for _ in range(n_gen - 1):
        order = np.argsort(fit)
        children = [pop[i].copy() for i in order[:n_elite]]          # elitism
        while len(children) < pop_size:
            a, b = (min(rng.integers(pop_size, size=2), key=lambda i: fit[i]) for _ in range(2))
            alpha = rng.uniform(-0.25, 1.25, lo.size)                 # BLX-type crossover
            child = alpha * pop[a] + (1 - alpha) * pop[b]
            mutate = rng.random(lo.size) < p_mut
            child[mutate] += sigma * (hi - lo)[mutate] * rng.standard_normal(mutate.sum())
            children.append(np.clip(child, lo, hi))
        pop = np.array(children)
        fit = np.r_[fit[order[:n_elite]], [F(x) for x in pop[n_elite:]]]
    return F.result()


def pattern_search(f, x0, bounds, delta0=0.25, delta_min=1e-4, max_eval=2000,
                   directions="coordinate", seed=0):
    """Coordinate (compass) pattern search on a mesh scaled to the box.

    A poll step evaluates the 2n points x +/- delta*e_i. A better point is
    accepted and the mesh is coarsened; otherwise the mesh is refined. This is
    the basic generalised pattern search (GPS). With ``directions="random"``
    every poll uses a new random orthonormal basis and its negative, a simple
    imitation of the dense poll directions of MADS/NOMAD. Infeasible points may be signalled by returning ``inf``
    (extreme barrier).
    """
    lo, hi = _box(bounds)
    scale = hi - lo
    F = _Counter(f)
    x = np.asarray(x0, dtype=float)
    fx = F(x)
    delta, path = delta0, [x.copy()]
    n = x.size
    rng = np.random.default_rng(seed)
    dirs = np.vstack([np.eye(n), -np.eye(n)])
    while delta > delta_min and len(F.hist) < max_eval:
        if directions == "random":
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            dirs = np.vstack([Q, -Q])
        improved = False
        for d in dirs:
            y = np.clip(x + delta * scale * d, lo, hi)
            fy = F(y)
            if fy < fx:
                x, fx, improved = y, fy, True
                break                                               # opportunistic poll
        delta = 2 * delta if improved else delta / 2
        delta = min(delta, 0.5)
        path.append(x.copy())
    out = F.result()
    out["path"] = np.array(path)
    return out
