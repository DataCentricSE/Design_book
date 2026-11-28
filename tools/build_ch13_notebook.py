"""Build notebooks/ch13_bayesian_optimization.ipynb from the cell list below."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Chapter 13 – Surrogate Models and Bayesian Optimisation

Companion notebook to Chapter 13 of *Design: Process Synthesis and Optimization*.

We return to the CSTR "virtual laboratory" of Chapter 11, but now treat it as a **black box**
over a wide operating region: every evaluation is an expensive, noisy experiment, and no
local polynomial is assumed. Bayesian optimisation (BO) builds a Gaussian-process (GP)
surrogate of the response and chooses each new experiment by an acquisition function that
balances exploitation (sample where the surrogate predicts good values) and exploration
(sample where the surrogate is uncertain).

**Outline**
1. Gaussian-process regression in one dimension
2. Expected improvement and the BO loop, step by step
3. Benchmark on the 3-factor CSTR: BO vs random search vs particle swarm
4. The final surrogate
""")

code(r"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import qmc

sys.path.insert(0, str(Path("..") / "src"))
from designopt import CSTRModel
from designopt.bayesopt import make_gp, expected_improvement, bayes_opt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

FIG = Path("..") / "book" / "figures" / "ch13"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

truth = CSTRModel()
NOISE = 0.01
BOUNDS = np.array([(2.0, 40.0), (310.0, 370.0), (0.8, 2.5)])   # tau [min], T [K], r [-]
res = minimize(lambda z: -truth.margin(*z), x0=[15, 340, 1.3], bounds=BOUNDS)
X_OPT, PHI_OPT = res.x, -res.fun
print("true optimum:", X_OPT.round(3), " margin:", round(PHI_OPT, 4))
""")

md(r"""
## 1. Gaussian-process regression in one dimension

A GP is a distribution over functions. Conditioned on observations it gives, at every point,
a predictive **mean** $\mu(x)$ and **standard deviation** $\sigma(x)$. We use a Matérn 5/2 kernel
plus a white-noise term. With only three or four observations the kernel hyperparameters
cannot be estimated reliably, so for this illustration they are fixed (length scale 0.3 of the
range, noise level equal to the true noise); in the full BO loop they are estimated by maximum
likelihood. We look at the margin as a function of residence time only, at $T = 340$ K and $r = 1.25$.
""")

code(r"""
rng = np.random.default_rng(3)
lo, hi = 2.0, 40.0
f1 = lambda tau: truth.margin(tau, 340.0, 1.25)
tau_grid = np.linspace(lo, hi, 400)
u_grid = ((tau_grid - lo) / (hi - lo)).reshape(-1, 1)

U = np.array([[0.05], [0.5], [0.95]])                     # three initial experiments
y = f1(lo + U.ravel() * (hi - lo)) + rng.normal(0, NOISE, len(U))

fig, axes = plt.subplots(2, 3, figsize=(10, 4.8), sharex=True,
                         gridspec_kw={"height_ratios": [2.2, 1]})
for it in range(3):
    kernel = ConstantKernel(0.01, "fixed") * Matern(0.3, "fixed", nu=2.5) + WhiteKernel(NOISE**2, "fixed")
    gp = GaussianProcessRegressor(kernel, optimizer=None).fit(U, y)
    mu, sd = gp.predict(u_grid, return_std=True)
    y_best = gp.predict(U).max()
    ei = expected_improvement(mu, sd, y_best)
    u_next = u_grid[np.argmax(ei)]
    ax, axe = axes[0, it], axes[1, it]
    ax.plot(tau_grid, f1(tau_grid), "k--", lw=1, label="true (hidden)")
    ax.plot(tau_grid, mu, color="C0", label="GP mean")
    ax.fill_between(tau_grid, mu - 2 * sd, mu + 2 * sd, color="C0", alpha=0.2, label=r"$\pm 2\sigma$")
    ax.plot(lo + U.ravel() * (hi - lo), y, "ko", ms=4, label="experiments")
    ax.axvline(lo + u_next[0] * (hi - lo), color="C3", lw=1)
    ax.set_title(f"iteration {it + 1}: {len(U)} experiments"); ax.set_ylim(-0.05, 0.35)
    axe.plot(tau_grid, ei, color="C3"); axe.axvline(lo + u_next[0] * (hi - lo), color="C3", lw=1)
    axe.set_xlabel(r"residence time $\tau$ [min]")
    U = np.vstack([U, u_next]); y = np.append(y, f1(lo + u_next[0] * (hi - lo)) + rng.normal(0, NOISE))
axes[0, 0].set_ylabel(r"margin $\Phi$"); axes[1, 0].set_ylabel("EI")
axes[0, 0].legend(fontsize=7, loc="lower center")
fig.tight_layout(); fig.savefig(FIG / "gp_ei_1d.pdf"); plt.show()
""")

md(r"""
## 2. The BO loop

`designopt.bayesopt.bayes_opt` implements the loop:

1. evaluate an initial Latin hypercube of $n_0$ points;
2. fit the GP to all data (inputs scaled to the unit cube);
3. maximise expected improvement over the box (multi-start L-BFGS-B);
4. run the experiment at the maximiser, add it to the data, go to 2.

## 3. Benchmark: BO vs random search vs particle swarm

Budget: **30 experiments** on the wide box $\tau\in[2,40]$ min, $T\in[310,370]$ K,
$r\in[0.8,2.5]$, noise $\sigma = 0.01$. Each method is repeated with 10 random seeds. After
each experiment we record the *true* margin of the point that the experimenter would
recommend, the one with the best observed value so far.
""")

code(r"""
N_BUDGET, N_INIT, N_SEEDS = 30, 8, 10
to_nat = lambda U: BOUNDS[:, 0] + U * (BOUNDS[:, 1] - BOUNDS[:, 0])

def noisy(rng):
    return lambda x: truth.margin(*x) + rng.normal(0, NOISE)

def trace(X, y):
    # true margin of the best-observed point after each experiment
    best_idx = [int(np.argmax(y[:k + 1])) for k in range(len(y))]
    return np.array([truth.margin(*X[i]) for i in best_idx])

def run_bo(seed):
    X, y, _ = bayes_opt(noisy(np.random.default_rng(100 + seed)), BOUNDS,
                        n_init=N_INIT, n_iter=N_BUDGET - N_INIT, seed=seed)
    return trace(X, y)

def run_random(seed):
    rng = np.random.default_rng(200 + seed); f = noisy(rng)
    X = to_nat(rng.random((N_BUDGET, 3)))
    return trace(X, np.array([f(x) for x in X]))

def run_pso(seed, n_particles=6, w=0.5, c1=1.5, c2=1.5):
    # particle swarm as in Chapter 8, on the unit cube: 6 particles x 5 generations
    rng = np.random.default_rng(300 + seed); f = noisy(rng)
    P = rng.random((n_particles, 3)); V = np.zeros_like(P)
    X_all, y_all = [], []
    pbest, pval = P.copy(), np.full(n_particles, -np.inf)
    for _ in range(N_BUDGET // n_particles):
        vals = np.array([f(to_nat(p)) for p in P])
        X_all += list(to_nat(P)); y_all += list(vals)
        better = vals > pval; pbest[better], pval[better] = P[better], vals[better]
        g = pbest[np.argmax(pval)]
        V = w * V + c1 * rng.random(P.shape) * (pbest - P) + c2 * rng.random(P.shape) * (g - P)
        P = np.clip(P + V, 0, 1)
    return trace(np.array(X_all), np.array(y_all))

traces = {name: np.array([fn(s) for s in range(N_SEEDS)])
          for name, fn in [("Bayesian optimisation", run_bo), ("Random search", run_random),
                           ("Particle swarm", run_pso)]}
summary = pd.DataFrame({name: {"median after 10": np.median(t[:, 9]),
                               "median after 20": np.median(t[:, 19]),
                               "median after 30": np.median(t[:, 29]),
                               "worst after 30": t[:, 29].min()}
                        for name, t in traces.items()}).T
summary["% of optimum (30)"] = 100 * summary["median after 30"] / PHI_OPT
summary.round(4)
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.2, 3.6))
n = np.arange(1, N_BUDGET + 1)
for (name, t), c in zip(traces.items(), ["C0", "C7", "C2"]):
    ax.plot(n, np.median(t, 0), color=c, label=name)
    ax.fill_between(n, np.percentile(t, 25, 0), np.percentile(t, 75, 0), color=c, alpha=0.15)
ax.axhline(PHI_OPT, color="k", ls="--", lw=1, label="true optimum")
ax.axvline(N_INIT + 0.5, color="C0", ls=":", lw=1)
ax.set_xlabel("number of experiments"); ax.set_ylabel(r"true margin of recommended point")
ax.set_ylim(0.15, 0.29); ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "convergence.pdf"); plt.show()
""")

md(r"""
## 4. The final surrogate

One more BO run, and a look at the GP it has learnt, in the $\tau$–$T$ plane at the
recommended feed ratio.
""")

code(r"""
X, y, gp = bayes_opt(noisy(np.random.default_rng(999)), BOUNDS, n_init=N_INIT,
                     n_iter=N_BUDGET - N_INIT, seed=42)
U_all = (X - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])
x_rec = X[int(np.argmax(gp.predict(U_all)))]
print("recommended:", x_rec.round(3), " true margin:", round(truth.margin(*x_rec), 4))

TA, TT = np.meshgrid(np.linspace(*BOUNDS[0], 100), np.linspace(*BOUNDS[1], 100))
G = np.column_stack([TA.ravel(), TT.ravel(), np.full(TA.size, x_rec[2])])
mu = gp.predict((G - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])).reshape(TA.shape)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
levels = np.arange(-0.2, 0.3, 0.025)
for ax, Z, title in zip(axes, [mu, truth.margin(TA, TT, x_rec[2])], ["GP mean after 30 experiments", "True (hidden) model"]):
    cs = ax.contourf(TA, TT, Z, levels=levels, cmap="viridis", extend="both")
    ax.set_title(title); ax.set_xlabel(r"residence time $\tau$ [min]")
axes[0].scatter(X[:N_INIT, 0], X[:N_INIT, 1], c="w", edgecolors="k", s=18, label="initial LHS")
axes[0].scatter(X[N_INIT:, 0], X[N_INIT:, 1], c="C3", s=14, label="BO proposals")
axes[1].plot(*X_OPT[:2], "r*", ms=12)
axes[0].set_ylabel("temperature $T$ [K]"); axes[0].legend(fontsize=7, loc="upper right")
fig.colorbar(cs, ax=axes, shrink=0.9, label=r"$\Phi$")
fig.savefig(FIG / "gp_surrogate.pdf", bbox_inches="tight"); plt.show()
""")

md(r"""
## Exercises

1. Replace EI by the upper confidence bound `mu + beta*sd` (see `upper_confidence_bound`).
   Compare $\beta = 0.5$, 2 and 5 on the benchmark.
2. Change the initial design size $n_0$ (4, 8, 16) with the total budget fixed at 30. What is the
   best split between space-filling and adaptive experiments?
3. Add the constraint that the selectivity of C, `truth.selectivity_C`, must be at least 0.85.
   Fit a second GP to the constraint and multiply EI by the probability of feasibility.
4. Optimise the yield and the reactor size $\tau$ as two objectives with Optuna's NSGA-II or
   a multi-objective BO sampler, and plot the Pareto front.
5. Compare the 30-experiment BO result with the 20-run response-surface study of Chapter 11.
   Which would you use when the region of interest is known, and which when it is not?
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
out = Path(__file__).resolve().parents[1] / "notebooks" / "ch13_bayesian_optimization.ipynb"
nbf.write(nb, out)
print("wrote", out)
