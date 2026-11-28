"""Build notebooks/ch12_model_based_doe.ipynb from the cell list below."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Chapter 12 – Model-Based Design of Experiments

Companion notebook to Chapter 12 of *Design: Process Synthesis and Optimization*.

The reaction network of Chapter 11, $A + B \rightarrow C \rightarrow D$, is now run in an
isothermal **batch** reactor. The structure of the kinetic model is known; its four parameters

$$\boldsymbol\theta = [\ln k_{1,\mathrm{ref}},\ \ln k_{2,\mathrm{ref}},\ E_{a1}/10^4,\ E_{a2}/10^4]$$

are not. Each experiment is a batch run at a chosen temperature $T$, in which $c_A$ and $c_C$ are
sampled at chosen times. The question: **which temperatures and sampling times give the most
precise parameter estimates** for a fixed budget of 3 runs × 8 samples?

**Outline**
1. The model and its parametric sensitivities
2. The Fisher information matrix and the parameter covariance
3. A conventional design and its precision
4. D-optimal design of temperatures and sampling times
5. Checking by Monte Carlo: repeated estimation
6. Sequential design: the design depends on the unknown parameters
""")

code(r"""
import sys, itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.optimize import least_squares

sys.path.insert(0, str(Path("..") / "src"))
from designopt.kinetics import (BatchKinetics, THETA_TRUE, THETA_NAMES,
                                d_criterion, a_criterion, e_criterion)

FIG = Path("..") / "book" / "figures" / "ch12"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

model = BatchKinetics()
SIGMA = 0.02          # measurement standard deviation of cA and cC [mol/L]
theta0 = THETA_TRUE   # "true" parameters (unknown to the experimenter)
""")

md(r"""
## 1. Model and sensitivities

The sensitivity $s_{ij}(t) = \partial y_i(t)/\partial\theta_j$ tells how much output $i$ changes at
time $t$ when parameter $j$ changes. An experiment is informative about $\theta_j$ where
$|s_{ij}|$ is large, and informative about $\theta_j$ *separately from* $\theta_k$ where the two
sensitivity curves have different shapes.
""")

code(r"""
t_fine = np.linspace(0.5, 120, 240)
fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True)
for col, T in enumerate([325, 340, 355]):
    y = model.simulate(theta0, T, t_fine)
    S = model.sensitivities(theta0, T, t_fine)
    axes[0, col].plot(t_fine, y[:, 0], label="$c_A$")
    axes[0, col].plot(t_fine, y[:, 1], label="$c_C$")
    axes[0, col].set_title(f"T = {T} K")
    for j in range(4):
        axes[1, col].plot(t_fine, S[:, 1, j], label=THETA_NAMES[j])
    axes[1, col].axhline(0, color="k", lw=0.5)
    axes[1, col].set_xlabel("time [min]")
axes[0, 0].set_ylabel("concentration [mol/L]"); axes[0, 0].legend()
axes[1, 0].set_ylabel(r"$\partial c_C / \partial \theta_j$"); axes[1, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "sensitivities.pdf"); plt.show()
""")

md(r"""
## 2. Fisher information matrix

For independent Gaussian measurement errors with standard deviation $\sigma$, the Fisher
information matrix of a design is

$$\mathbf F = \frac{1}{\sigma^2}\sum_{\text{runs}}\sum_{\text{samples}} \mathbf S_k^{\mathsf T}\mathbf S_k ,$$

and its inverse approximates the covariance of the least-squares estimate,
$\operatorname{cov}(\hat{\boldsymbol\theta}) \approx \mathbf F^{-1}$ (Cramér–Rao bound).
Design criteria are scalar functions of $\mathbf F$:

| Criterion | Optimise | Geometric meaning (confidence ellipsoid) |
|---|---|---|
| D | max $\log\det\mathbf F$ | smallest volume |
| A | min $\operatorname{tr}\mathbf F^{-1}$ | smallest mean variance |
| E | max $\lambda_{\min}(\mathbf F)$ | shortest longest axis |
""")

code(r"""
def summary(design, theta=theta0):
    F = model.fim(theta, design, SIGMA)
    C = np.linalg.inv(F)
    sd = np.sqrt(np.diag(C))
    corr = C / np.outer(sd, sd)
    return F, C, sd, corr

def show(name, design):
    F, C, sd, corr = summary(design)
    print(f"{name}: logdet F = {d_criterion(F):.2f}, tr F^-1 = {a_criterion(F):.4f}, "
          f"lambda_min = {e_criterion(F):.1f}")
    print("  std. errors:", dict(zip(["lnk1", "lnk2", "Ea1", "Ea2"], sd.round(4))))
    return F, C, sd, corr
""")

md(r"""
## 3. A conventional design

Three runs at 330, 340 and 350 K, each sampled every 15 minutes from 15 to 120 min. This is what
one might do without any design method.
""")

code(r"""
t_conv = np.arange(15, 121, 15.0)
conv = [(330.0, t_conv), (340.0, t_conv), (350.0, t_conv)]
F_c, C_c, sd_c, corr_c = show("conventional", conv)
pd.DataFrame(corr_c, index=["lnk1", "lnk2", "Ea1", "Ea2"], columns=["lnk1", "lnk2", "Ea1", "Ea2"]).round(2)
""")

md(r"""
## 4. D-optimal design

Decision variables: the temperature of each run, $T \in \{320, 325, \dots, 360\}$ K, and 8
sampling times per run from the grid $\{2, 4, \dots, 120\}$ min. For every combination of three
temperatures, sampling times are chosen by a greedy algorithm followed by an exchange step
(a simple Fedorov-type exchange); the best combination is kept.
""")

code(r"""
T_cand = np.arange(320.0, 361.0, 5.0)
t_grid = np.arange(2.0, 121.0, 2.0)
N_SAMPLES = 8

# information contribution of one sample (both outputs) at each (T, t)
info = {T: np.einsum("tij,tik->tjk", S, S) / SIGMA**2
        for T, S in ((T, model.sensitivities(theta0, T, t_grid)) for T in T_cand)}

def pick_times(temps, info=info, ridge=1e-6):
    # greedy + exchange choice of N_SAMPLES times per run for the given temperatures
    sel = [[] for _ in temps]
    F = ridge * np.eye(4)
    for _ in range(N_SAMPLES * len(temps)):
        best = None
        for r, T in enumerate(temps):
            if len(sel[r]) == N_SAMPLES:
                continue
            for k in range(len(t_grid)):
                if k in sel[r]:
                    continue
                v = d_criterion(F + info[T][k])
                if best is None or v > best[0]:
                    best = (v, r, k)
        _, r, k = best
        sel[r].append(k); F = F + info[temps[r]][k]
    improved = True
    while improved:                                   # exchange pass
        improved = False
        for r, T in enumerate(temps):
            for i, k_old in enumerate(list(sel[r])):
                F_minus = F - info[T][k_old]
                for k in range(len(t_grid)):
                    if k in sel[r]:
                        continue
                    if d_criterion(F_minus + info[T][k]) > d_criterion(F) + 1e-9:
                        sel[r][i] = k; F = F_minus + info[T][k]; F_minus = F - info[T][k]
                        improved = True
    return sel, F

results = []
for temps in itertools.combinations_with_replacement(T_cand, 3):
    sel, F = pick_times(temps)
    results.append((d_criterion(F), temps, sel))
results.sort(key=lambda r: -r[0])
best_logdet, best_T, best_sel = results[0]
dopt = [(T, np.sort(t_grid[s])) for T, s in zip(best_T, best_sel)]
for T, t in dopt:
    print(f"T = {T:.0f} K, samples at {t.astype(int).tolist()} min")
F_d, C_d, sd_d, corr_d = show("D-optimal", dopt)
""")

code(r"""
table = pd.DataFrame({
    "conventional": sd_c, "D-optimal": sd_d,
    "ratio": sd_c / sd_d,
}, index=["ln k1,ref", "ln k2,ref", "Ea1/1e4", "Ea2/1e4"])
table.loc["log det F"] = [d_criterion(F_c), d_criterion(F_d), np.nan]
table.round(4)
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, (T, t) in zip(axes, dopt):
    y = model.simulate(theta0, T, t_fine)
    ax.plot(t_fine, y[:, 0], label="$c_A$"); ax.plot(t_fine, y[:, 1], label="$c_C$")
    ys = model.simulate(theta0, T, t)
    ax.plot(t, ys[:, 0], "o", color="C0", mfc="white"); ax.plot(t, ys[:, 1], "o", color="C1", mfc="white")
    for tt in t: ax.axvline(tt, color="grey", lw=0.4, zorder=0)
    ax.set_title(f"Run at T = {T:.0f} K"); ax.set_xlabel("time [min]")
axes[0].set_ylabel("concentration [mol/L]"); axes[0].legend()
fig.tight_layout(); fig.savefig(FIG / "dopt_design.pdf"); plt.show()
""")

md(r"""
## 5. Monte Carlo check

The covariance $\mathbf F^{-1}$ is a linearised prediction. We check it by simulating 200
data sets for each design, re-estimating $\boldsymbol\theta$ by nonlinear least squares, and
looking at the scatter of the estimates.
""")

code(r"""
def residuals(theta, design, data):
    return np.concatenate([(model.simulate(theta, T, t) - y).ravel()
                           for (T, t), y in zip(design, data)]) / SIGMA

def monte_carlo(design, n=200, seed=0):
    rng = np.random.default_rng(seed)
    clean = [model.simulate(theta0, T, t) for T, t in design]
    est = []
    for _ in range(n):
        data = [y + rng.normal(0, SIGMA, y.shape) for y in clean]
        start = theta0 + rng.normal(0, [0.2, 0.2, 0.5, 0.5])
        est.append(least_squares(residuals, start, args=(design, data)).x)
    return np.array(est)

est_c = monte_carlo(conv, seed=1)
est_d = monte_carlo(dopt, seed=2)
print("empirical std, conventional:", est_c.std(0).round(4))
print("empirical std, D-optimal:   ", est_d.std(0).round(4))
""")

code(r"""
def ellipse(ax, C, centre, i, j, **kw):
    # 95 % confidence ellipse of parameters i, j from covariance C
    sub = C[np.ix_([i, j], [i, j])]
    vals, vecs = np.linalg.eigh(sub)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * np.sqrt(5.991 * vals[::-1])
    ax.add_patch(Ellipse(centre[[i, j]], w, h, angle=angle, fill=False, **kw))

pairs = [(0, 2), (1, 3)]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (i, j) in zip(axes, pairs):
    ax.scatter(est_c[:, i], est_c[:, j], s=6, alpha=0.5, color="C3", label="conventional")
    ax.scatter(est_d[:, i], est_d[:, j], s=6, alpha=0.5, color="C0", label="D-optimal")
    ellipse(ax, C_c, theta0, i, j, color="C3", lw=1.5)
    ellipse(ax, C_d, theta0, i, j, color="C0", lw=1.5)
    ax.plot(*theta0[[i, j]], "k+", ms=12)
    ax.set_xlabel(THETA_NAMES[i]); ax.set_ylabel(THETA_NAMES[j])
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("Estimates from 200 simulated data sets and linearised 95 % ellipses", y=1.0)
fig.tight_layout(); fig.savefig(FIG / "monte_carlo.pdf", bbox_inches="tight"); plt.show()
""")

md(r"""
## 6. Sequential design

The optimal design depends on $\boldsymbol\theta$, which is unknown. In practice MBDoE is
**sequential**: run a first experiment, estimate $\boldsymbol\theta$, design the next run with
the current estimate, and repeat. Below: a first run at 340 K with the conventional sampling,
then two runs designed with the parameters estimated from that run only.
""")

code(r"""
rng = np.random.default_rng(7)
first = [(340.0, t_conv)]
data1 = [model.simulate(theta0, 340.0, t_conv) + rng.normal(0, SIGMA, (len(t_conv), 2))]
# with one temperature the activation energies are not identifiable: fix them at a prior guess
prior = np.array([np.nan, np.nan, 6.0, 8.0])
fit1 = least_squares(lambda p: residuals(np.r_[p, prior[2:]], first, data1), [np.log(0.05), np.log(0.05)])
theta_hat1 = np.r_[fit1.x, prior[2:]]
print("estimate after run 1:", theta_hat1.round(3), " (true:", theta0.round(3), ")")

info_hat = {T: np.einsum("tij,tik->tjk", S, S) / SIGMA**2
            for T, S in ((T, model.sensitivities(theta_hat1, T, t_grid)) for T in T_cand)}
F1 = model.fim(theta_hat1, first, SIGMA)
best = None
for temps in itertools.combinations_with_replacement(T_cand, 2):
    sel, F = pick_times(temps, info=info_hat)
    v = d_criterion(F1 + F)
    if best is None or v > best[0]:
        best = (v, temps, sel)
seq = first + [(T, np.sort(t_grid[s])) for T, s in zip(best[1], best[2])]
for T, t in seq[1:]:
    print(f"designed run: T = {T:.0f} K, samples at {t.astype(int).tolist()} min")
F_s, C_s, sd_s, _ = show("sequential (evaluated at true theta)", seq)
""")

md(r"""
The sequential design, built from a poor first estimate, already recovers most of the
precision of the D-optimal design computed with the true parameters, and is far better than the
conventional design. Repeating the estimate–design cycle once more would close the gap.

## Exercises

1. Compute A- and E-optimal designs with `a_criterion` and `e_criterion`. How do the chosen
   temperatures and sampling times change?
2. Change the reference temperature of the model to $T_{\mathrm{ref}} = 300$ K and recompute the
   correlation matrix of the conventional design. Explain the result.
3. Suppose only $c_C$ can be measured. Redo the D-optimal design. Which parameter suffers most?
4. Continue the sequential procedure for one more cycle: re-estimate all four parameters from
   the three runs and design a fourth run.
5. A rival model has the side reaction $C + B \rightarrow D$. Design one run that maximises the
   difference between the two model predictions (a Hunter–Reiner type criterion).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
out = Path(__file__).resolve().parents[1] / "notebooks" / "ch12_model_based_doe.ipynb"
nbf.write(nb, out)
print("wrote", out)
