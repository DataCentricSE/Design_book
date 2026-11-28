"""Build notebooks/ch11_design_of_experiments.ipynb from the cell list below."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Chapter 11 – Design of Experiments and Response Surfaces

Companion notebook to Chapter 11 of *Design: Process Synthesis and Optimization*.

We treat a continuous stirred-tank reactor (CSTR) as a **virtual laboratory**. Every call
to `lab.run(...)` is one "experiment" that returns a noisy measurement of the reactor's
economic margin

$$\Phi = Y_C - c_B\,(r-1) - c_\tau\,\tau ,$$

where $Y_C$ is the yield of the desired product C in the reaction network
$A + B \rightarrow C \rightarrow D$, $r = c_{B0}/c_{A0}$ is the feed ratio and $\tau$ the
residence time. We pretend we do **not** know the model and want to find good operating
conditions with as few experiments as possible.

**Outline**
1. Factors, levels and coded variables
2. Two-level full factorial design with centre points
3. Effects, interactions and the curvature test
4. Fractional factorial designs and aliasing
5. Central composite design and second-order response surface
6. Canonical analysis and the estimated optimum
7. Space-filling designs (Latin hypercube) for comparison
""")

code(r"""
import sys, itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import qmc
from pyDOE3 import ff2n, fracfact, ccdesign

sys.path.insert(0, str(Path("..") / "src"))
from designopt import CSTRModel, VirtualLab

FIG = Path("..") / "book" / "figures" / "ch11"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

lab = VirtualLab(noise_sd=0.01, seed=42)   # the "laboratory"
truth = CSTRModel()                        # used only to check our answers
""")

md(r"""
## 1. Factors, levels and coded variables

| Factor | Symbol | Low (−1) | High (+1) | Unit |
|---|---|---|---|---|
| Residence time | $\tau$ | 8 | 20 | min |
| Temperature | $T$ | 330 | 350 | K |
| Feed ratio | $r$ | 1.0 | 1.5 | – |

Designs are written in **coded units** $x_i\in[-1,1]$:
$x_i = (\xi_i - \xi_{i,0})/\Delta\xi_i$, where $\xi_{i,0}$ is the centre and $\Delta\xi_i$ the half-range.
Coding makes the regression coefficients directly comparable.
""")

code(r"""
factors = pd.DataFrame(
    {"low": [8.0, 330.0, 1.0], "high": [20.0, 350.0, 1.5]},
    index=["tau", "T", "r"],
)
factors["centre"] = (factors.low + factors.high) / 2
factors["half_range"] = (factors.high - factors.low) / 2

def decode(X):
    # coded design matrix (n x 3) -> natural units DataFrame
    X = np.atleast_2d(X)
    nat = factors.centre.values + X * factors.half_range.values
    return pd.DataFrame(nat, columns=factors.index)

def run_design(X):
    # run every row of a coded design in the virtual lab
    nat = decode(X)
    y = lab.run(nat.tau.values, nat["T"].values, nat.r.values)
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
    return pd.concat([df, nat, pd.Series(y, name="y")], axis=1)

factors
""")

md(r"""
## 2. Two-level full factorial design with centre points

A $2^3$ design has 8 corner runs. We add $n_c = 4$ replicated centre points: they estimate
pure error and allow a test for curvature. Run order is randomised, as it would be in a real
laboratory, to protect against drift.
""")

code(r"""
X_fact = ff2n(3)                      # 8 x 3 in {-1, +1}
X_cent = np.zeros((4, 3))
X1 = np.vstack([X_fact, X_cent])
rng = np.random.default_rng(1)
order = rng.permutation(len(X1))
d1 = run_design(X1[order]).sort_values(["x3", "x2", "x1"]).reset_index(drop=True)
d1.round(4)
""")

md(r"""
## 3. Effects, interactions and the curvature test

Fit the first-order model with interactions
$y = \beta_0 + \sum_i \beta_i x_i + \sum_{i<j}\beta_{ij}x_ix_j + \beta_{123}x_1x_2x_3 + \varepsilon$
to the factorial runs. In coded units the **effect** of a factor is $2\beta_i$: the average
change in $y$ when the factor goes from low to high.
""")

code(r"""
corners = d1[(d1[["x1", "x2", "x3"]] != 0).any(axis=1)]
m1 = smf.ols("y ~ x1 * x2 * x3", data=corners).fit()
effects = (2 * m1.params.drop("Intercept")).rename("effect")
effects.sort_values(key=np.abs, ascending=False).round(4)
""")

code(r"""
fig, ax = plt.subplots(figsize=(5.5, 3.2))
eff = effects.sort_values(key=np.abs)
labels = [s.replace("x1", r"$\tau$").replace("x2", "$T$").replace("x3", "$r$").replace(":", r"$\times$") for s in eff.index]
ax.barh(labels, eff.values, color=["#c0392b" if v < 0 else "#2471a3" for v in eff.values])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Effect on margin $\\Phi$ [-]")
ax.set_title("Effects from the $2^3$ factorial design")
fig.tight_layout(); fig.savefig(FIG / "effects_pareto.pdf"); plt.show()
""")

md(r"""
**Curvature test.** If the true surface is planar, the mean of the centre points equals the mean
of the corner points. The difference $\bar y_F - \bar y_C$ is compared with its standard error,
estimated from the replicated centre points:

$$t = \frac{\bar y_F - \bar y_C}{s_C\sqrt{1/n_F + 1/n_C}} .$$
""")

code(r"""
from scipy import stats
yc = d1.loc[(d1[["x1", "x2", "x3"]] == 0).all(axis=1), "y"]
yf = corners.y
s_c = yc.std(ddof=1)
t = (yf.mean() - yc.mean()) / (s_c * np.sqrt(1 / len(yf) + 1 / len(yc)))
p = 2 * stats.t.sf(abs(t), df=len(yc) - 1)
print(f"mean(corners) = {yf.mean():.4f}, mean(centre) = {yc.mean():.4f}")
print(f"pure-error sd = {s_c:.4f},  t = {t:.2f},  p = {p:.2g}")
""")

md(r"""
The centre is clearly better than the average corner and the curvature is highly significant:
a first-order model cannot describe this region, and the optimum is likely **inside** it.
We therefore need a second-order design.

## 4. Fractional factorial designs and aliasing

With many factors the $2^k$ runs become expensive. A half fraction $2^{3-1}$ with generator
$C = AB$ needs only 4 runs, but then the main effect of $C$ cannot be separated from the
$AB$ interaction: they are **aliased** (defining relation $I = ABC$, resolution III).
""")

code(r"""
X_half = fracfact("a b ab")
half = pd.DataFrame(X_half, columns=["x1", "x2", "x3"]).astype(int)
half["x1*x2"] = half.x1 * half.x2
print(half)
print("x3 column identical to x1*x2:", np.array_equal(half.x3, half["x1*x2"]))
""")

md(r"""
## 5. Central composite design and second-order model

We augment the factorial with $2k = 6$ axial points at distance $\alpha$. With
$\alpha = (2^k)^{1/4} = 1.682$ the design is **rotatable**: the prediction variance depends only
on the distance from the centre. The corner and centre runs already made are reused, so only
the 6 axial runs (plus 2 extra centre points to check for drift between blocks) are new.
""")

code(r"""
alpha = (2 ** 3) ** 0.25
X_axial = np.vstack([s * alpha * np.eye(3)[i] for i in range(3) for s in (-1, 1)])
X2 = np.vstack([X_axial, np.zeros((2, 3))])
d2 = run_design(X2)
d2["block"] = 2
d1["block"] = 1
ccd = pd.concat([d1, d2], ignore_index=True)
print(f"total runs: {len(ccd)}   (alpha = {alpha:.3f})")
decode(X_axial).round(3)
""")

code(r"""
quad = "y ~ x1 + x2 + x3 + I(x1**2) + I(x2**2) + I(x3**2) + x1:x2 + x1:x3 + x2:x3"
m2 = smf.ols(quad, data=ccd).fit()
print(m2.summary().tables[1])
print(f"R2 = {m2.rsquared:.4f}, adj. R2 = {m2.rsquared_adj:.4f}, residual sd = {np.sqrt(m2.scale):.4f}")
""")

code(r"""
sm.stats.anova_lm(m2, typ=2).round(5)
""")

md(r"""
**Lack-of-fit test.** The residual sum of squares splits into pure error (from replicated
centre points) and lack of fit. A small $F$ means the quadratic model is adequate.
""")

code(r"""
cen = ccd[(ccd[["x1", "x2", "x3"]] == 0).all(axis=1)]
ss_pe = ((cen.y - cen.y.mean()) ** 2).sum(); df_pe = len(cen) - 1
ss_res = m2.ssr; df_res = m2.df_resid
ss_lof = ss_res - ss_pe; df_lof = df_res - df_pe
F = (ss_lof / df_lof) / (ss_pe / df_pe)
print(f"lack of fit: F({df_lof},{df_pe}) = {F:.2f}, p = {stats.f.sf(F, df_lof, df_pe):.3f}")
""")

md(r"""
## 6. Canonical analysis and the estimated optimum

Write the fitted model as $\hat y = b_0 + \mathbf{x}^T\mathbf{b} + \mathbf{x}^T\mathbf{B}\mathbf{x}$.
The stationary point is $\mathbf{x}_s = -\tfrac12\mathbf{B}^{-1}\mathbf{b}$. The eigenvalues of
$\mathbf{B}$ tell its nature: all negative → maximum, mixed signs → saddle, one close to zero →
ridge.
""")

code(r"""
p_ = m2.params
b = np.array([p_["x1"], p_["x2"], p_["x3"]])
B = np.array([
    [p_["I(x1 ** 2)"], p_["x1:x2"] / 2, p_["x1:x3"] / 2],
    [p_["x1:x2"] / 2, p_["I(x2 ** 2)"], p_["x2:x3"] / 2],
    [p_["x1:x3"] / 2, p_["x2:x3"] / 2, p_["I(x3 ** 2)"]],
])
xs = -0.5 * np.linalg.solve(B, b)
eig = np.linalg.eigvalsh(B)
xs_nat = decode(xs).iloc[0]
print("eigenvalues of B:", eig.round(4))
print("stationary point (coded):  ", xs.round(3))
print("stationary point (natural):", xs_nat.round(3).to_dict())
print(f"predicted margin: {m2.predict(pd.DataFrame([xs], columns=['x1','x2','x3']))[0]:.4f}")
print(f"true margin there: {truth.margin(xs_nat.tau, xs_nat['T'], xs_nat.r):.4f}")
""")

md(r"""
Two eigenvalues are close to zero compared with the first: the fitted surface is a **rising
ridge** rather than a peak. Longer residence time can be traded against lower temperature with
little change in the margin, so the stationary point is poorly determined and here lies outside
the experimental region. In practice we do not extrapolate. We maximise the fitted model
**within the region explored**, here the cube $-1 \le x_i \le 1$.
""")

code(r"""
from scipy.optimize import minimize
def yhat(x):
    return m2.predict(pd.DataFrame([x], columns=["x1", "x2", "x3"]))[0]
best = max((minimize(lambda x: -yhat(x), x0, bounds=[(-1, 1)] * 3)
            for x0 in itertools.product([-0.5, 0.5], repeat=3)), key=lambda r: -r.fun)
x_opt = best.x
x_opt_nat = decode(x_opt).iloc[0]
print("constrained optimum (coded):  ", x_opt.round(3))
print("constrained optimum (natural):", x_opt_nat.round(3).to_dict())
print(f"predicted margin: {-best.fun:.4f}   true margin there: "
      f"{truth.margin(x_opt_nat.tau, x_opt_nat['T'], x_opt_nat.r):.4f}")
""")

code(r"""
res = minimize(lambda z: -truth.margin(*z), x0=[15, 340, 1.3],
               bounds=[(2, 40), (310, 370), (0.8, 2.5)])
print("true optimum (tau, T, r):", np.round(res.x, 3), " margin:", round(-res.fun, 4))
""")

code(r"""
# contour plot at the estimated optimal feed ratio
tau_g = np.linspace(2, 28, 120); T_g = np.linspace(320, 360, 120)
TA, TT = np.meshgrid(tau_g, T_g)
xg = pd.DataFrame({
    "x1": ((TA - factors.centre.tau) / factors.half_range.tau).ravel(),
    "x2": ((TT - factors.centre["T"]) / factors.half_range["T"]).ravel(),
    "x3": np.full(TA.size, x_opt[2]),
})
Yhat = m2.predict(xg).values.reshape(TA.shape)
Ytrue = truth.margin(TA, TT, x_opt_nat.r)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, Z, title in zip(axes, [Yhat, Ytrue], ["Fitted quadratic model", "True (hidden) model"]):
    cs = ax.contour(TA, TT, Z, levels=np.arange(0.10, 0.30, 0.01), cmap="viridis")
    ax.clabel(cs, fontsize=7, fmt="%.2f")
    ax.set_xlabel(r"Residence time $\tau$ [min]"); ax.set_title(title)
pts = decode(ccd[["x1", "x2", "x3"]].values)
axes[0].scatter(pts.tau, pts["T"], c="k", s=12, label="CCD runs")
axes[0].plot(x_opt_nat.tau, x_opt_nat["T"], "r*", ms=12, label="estimated optimum")
axes[0].add_patch(plt.Rectangle((factors.low.tau, factors.low["T"]), 2 * factors.half_range.tau,
                                2 * factors.half_range["T"], fill=False, ls="--", color="grey"))
axes[1].plot(res.x[0], res.x[1], "r*", ms=12, label="true optimum")
axes[0].set_ylabel("Temperature $T$ [K]")
for ax in axes: ax.legend(loc="upper right", fontsize=7)
fig.suptitle(f"Margin $\\Phi$ at $r$ = {x_opt_nat.r:.2f}", y=1.0)
fig.tight_layout(); fig.savefig(FIG / "ccd_contours.pdf", bbox_inches="tight"); plt.show()
""")

md(r"""
With 20 experiments the response surface reproduces the shape of the true margin inside the
explored region, including the diagonal ridge caused by the $\tau$–$T$ interaction, and the
constrained optimum is close to the true optimum in margin. The quadratic model is only a local
approximation: outside the dashed region it deviates from the true surface.

## 7. Space-filling designs

Classical designs place runs on the edges of the region and assume a low-order polynomial.
**Latin hypercube sampling (LHS)** spreads $n$ runs so that each factor's range is divided into
$n$ strata with exactly one run in each. Space-filling designs are the usual starting point for
surrogate models and Bayesian optimisation (Chapter 13). Below we compare a 20-run LHS with the
20-run CCD by the prediction error of the fitted quadratic model on a test grid.
""")

code(r"""
sampler = qmc.LatinHypercube(d=3, seed=3, optimization="random-cd")
X_lhs = 2 * sampler.random(n=20) - 1
lhs = run_design(X_lhs)
m_lhs = smf.ols(quad, data=lhs).fit()

grid = np.array(list(itertools.product(np.linspace(-1, 1, 11), repeat=3)))
g_nat = decode(grid)
y_true = truth.margin(g_nat.tau, g_nat["T"], g_nat.r)
gdf = pd.DataFrame(grid, columns=["x1", "x2", "x3"])
for name, m in [("CCD", m2), ("LHS", m_lhs)]:
    rmse = np.sqrt(np.mean((m.predict(gdf) - y_true) ** 2))
    print(f"{name}: RMSE on the cube = {rmse:.4f}")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
ccd_c = ccd[["x1", "x2"]].values
axes[0].scatter(ccd_c[:, 0], ccd_c[:, 1], c="k", s=18); axes[0].set_title("CCD (projection $x_1$–$x_2$)")
axes[1].scatter(X_lhs[:, 0], X_lhs[:, 1], c="#2471a3", s=18); axes[1].set_title("Latin hypercube, $n=20$")
for ax in axes:
    ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.8, 1.8); ax.set_aspect("equal")
    ax.set_xlabel("$x_1$ (coded $\\tau$)")
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, ls="--", color="grey"))
axes[0].set_ylabel("$x_2$ (coded $T$)")
fig.tight_layout(); fig.savefig(FIG / "ccd_vs_lhs.pdf"); plt.show()
print("experiments used in this notebook:", lab.n_runs)
""")

md(r"""
## Exercises

1. Repeat Section 3 with `VirtualLab(response="yield")`. Is there still significant curvature?
   Where is the optimum of the yield, and why does it lie on the boundary?
2. Replace the rotatable CCD by a face-centred CCD ($\alpha = 1$). Compare the coefficient
   standard errors and the estimated optimum.
3. Increase the noise to `noise_sd=0.03`. How many centre-point replicates do you need to
   detect the curvature with $p < 0.01$?
4. Use the method of steepest ascent from the corner $(\tau, T, r) = (20, 350, 1.5)$ with a
   first-order design, then finish with a CCD. Count the total number of experiments.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
out = Path(__file__).resolve().parents[1] / "notebooks" / "ch11_design_of_experiments.ipynb"
nbf.write(nb, out)
print("wrote", out)
