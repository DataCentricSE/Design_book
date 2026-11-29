from nbtools import Notebook

nb = Notebook("ch09_exercises", "ch11")
nb.md(r"""
# Design of experiments – illustrations and solutions of the exercises

Companion to `ch09_design_of_experiments.ipynb`. The CSTR is again used as a virtual laboratory.
""")
nb.setup("import itertools\nimport statsmodels.formula.api as smf\nfrom scipy import stats\n"
         "from scipy.optimize import minimize\nfrom pyDOE3 import ff2n\nfrom designopt import CSTRModel, VirtualLab\n")
nb.code(r"""
truth = CSTRModel()
centre0 = np.array([14.0, 340.0, 1.25]); half = np.array([6.0, 10.0, 0.25])
def decode(X, centre=centre0):
    return centre + np.atleast_2d(X) * half
def run_design(lab, X, centre=centre0):
    nat = decode(X, centre)
    y = lab.run(nat[:, 0], nat[:, 1], nat[:, 2])
    return pd.DataFrame(np.column_stack([X, nat, y]), columns=["x1", "x2", "x3", "tau", "T", "r", "y"])
quad = "y ~ x1 + x2 + x3 + I(x1**2) + I(x2**2) + I(x3**2) + x1:x2 + x1:x3 + x2:x3"
def curvature_test(d):
    cen = (d[["x1", "x2", "x3"]] == 0).all(axis=1)
    yc, yf = d.y[cen], d.y[~cen]
    t = (yf.mean() - yc.mean()) / (yc.std(ddof=1) * np.sqrt(1 / len(yf) + 1 / len(yc)))
    return yf.mean(), yc.mean(), t, 2 * stats.t.sf(abs(t), len(yc) - 1)
""")
nb.md("## 1. Why OFAT fails: the interaction plot and an OFAT path")
nb.code(r"""
lab = VirtualLab(noise_sd=0.01, seed=42)
X1 = np.vstack([ff2n(3), np.zeros((4, 3))]); order = np.random.default_rng(1).permutation(12)
d1 = run_design(lab, X1[order])
corners = d1[(d1[["x1", "x2", "x3"]] != 0).any(axis=1)]
inter = corners.groupby(["x2", "x1"]).y.mean().unstack()
print(inter.round(4))
# OFAT on the true model at r = 1.25, starting at T = 350 K
taus = np.linspace(2, 30, 141); Ts = np.linspace(320, 360, 161)
T_a = 350.0
tau_b = taus[np.argmax(truth.margin(taus, T_a, 1.25))]
T_b = Ts[np.argmax(truth.margin(tau_b, Ts, 1.25))]
tau_c = taus[np.argmax(truth.margin(taus, T_b, 1.25))]
print(f"OFAT: best tau at 350 K = {tau_b:.1f} min, then best T = {T_b:.1f} K, then best tau = {tau_c:.1f} min,"
      f" margin {truth.margin(tau_c, T_b, 1.25):.4f}")
TA, TT = np.meshgrid(taus, Ts); Z = truth.margin(TA, TT, 1.25)
k = np.unravel_index(Z.argmax(), Z.shape)
print(f"best on the grid at r = 1.25: tau = {TA[k]:.1f}, T = {TT[k]:.1f}, margin {Z[k]:.4f}")
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5))
ax = axs[0]
for x2, col, lab_ in [(-1, "C0", "T = 330 K"), (1, "C3", "T = 350 K")]:
    ax.plot([8, 20], inter.loc[x2].values, "o-", color=col, label=lab_)
ax.set_xlabel(r"residence time $\tau$ [min]"); ax.set_ylabel(r"mean margin $\Phi$ (corners)")
ax.set_title("interaction plot from the $2^3$ design", fontsize=9); ax.legend(fontsize=8)
ax = axs[1]
cs = ax.contour(TA, TT, Z, levels=np.arange(0.12, 0.29, 0.02), cmap="viridis", linewidths=0.8); ax.clabel(cs, fontsize=6, fmt="%.2f")
ax.plot([taus[0], taus[-1]], [T_a, T_a], "k:", lw=0.8); ax.plot([tau_b, tau_b], [Ts[0], Ts[-1]], "k:", lw=0.8)
ax.annotate("", (tau_b, T_a), (2, T_a), arrowprops=dict(arrowstyle="->", color="C3", lw=1.5))
ax.annotate("", (tau_b, T_b), (tau_b, T_a), arrowprops=dict(arrowstyle="->", color="C3", lw=1.5))
ax.plot(tau_b, T_b, "C3o", label="OFAT end point"); ax.plot(TA[k], TT[k], "r*", ms=12, label="optimum")
ax.set_xlabel(r"residence time $\tau$ [min]"); ax.set_ylabel("temperature $T$ [K]")
ax.set_title("one factor at a time on the true surface, $r = 1.25$", fontsize=9); ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "ofat_interaction.pdf"); plt.show()
""")

nb.md("""
---
# Solutions of the exercises

## Exercise 1 – the yield as response
""")
nb.code(r"""
laby = VirtualLab(noise_sd=0.01, seed=42, response="yield")
dy = run_design(laby, X1[order])
cy = dy[(dy[["x1", "x2", "x3"]] != 0).any(axis=1)]
eff = 2 * smf.ols("y ~ x1 * x2 * x3", data=cy).fit().params.drop("Intercept")
print("effects on the yield:"); print(eff.sort_values(key=np.abs, ascending=False).round(4))
yf, yc, t, p = curvature_test(dy)
print(f"mean corners {yf:.4f}, mean centre {yc:.4f}, t = {t:.2f}, p = {p:.3g}")
for bnds, name in [([(8, 20), (330, 350), (1.0, 1.5)], "cube"), ([(1, 120), (300, 400), (1.0, 5.0)], "wide box")]:
    best = max((minimize(lambda z: -truth.yield_C(*z), x0, bounds=bnds) for x0 in
                [np.mean(bnds, axis=1), [b[1] for b in bnds], [b[0] + 0.3 * (b[1] - b[0]) for b in bnds]]), key=lambda r: -r.fun)
    print(f"max yield in the {name}: tau = {best.x[0]:.1f}, T = {best.x[1]:.1f}, r = {best.x[2]:.2f}, Y_C = {-best.fun:.4f}")
""")
nb.md("## Exercise 2 – face-centred versus rotatable CCD")
nb.code(r"""
alpha = 8 ** 0.25
def ccd(a, n_c=6):
    return np.vstack([ff2n(3), np.vstack([s * a * np.eye(3)[i] for i in range(3) for s in (-1, 1)]), np.zeros((n_c, 3))])
def model_matrix(X):
    x1, x2, x3 = X.T
    return np.column_stack([np.ones(len(X)), x1, x2, x3, x1 ** 2, x2 ** 2, x3 ** 2, x1 * x2, x1 * x3, x2 * x3])
names = ["b0", "b1", "b2", "b3", "b11", "b22", "b33", "b12", "b13", "b23"]
se = pd.DataFrame({f"alpha = {a:.3f}": np.sqrt(np.diag(np.linalg.inv(model_matrix(ccd(a)).T @ model_matrix(ccd(a)))))
                   for a in (alpha, 1.0)}, index=names)
print("standard errors of the coefficients in units of sigma (20 runs each):"); print(se.round(3))
rows = []
for a in (alpha, 1.0):
    recs = []
    for seed in range(20):
        lab_ = VirtualLab(noise_sd=0.01, seed=100 + seed)
        d = run_design(lab_, ccd(a))
        m = smf.ols(quad, data=d).fit()
        yhat = lambda x: m.predict(pd.DataFrame([x], columns=["x1", "x2", "x3"]))[0]
        best = max((minimize(lambda x: -yhat(x), x0, bounds=[(-1, 1)] * 3) for x0 in itertools.product([-0.5, 0.5], repeat=3)), key=lambda r: -r.fun)
        z = decode(best.x)[0]; recs.append([*z, truth.margin(*z)])
    recs = np.array(recs)
    rows.append([a, *np.median(recs, 0), recs[:, 3].min()])
print(pd.DataFrame(rows, columns=["alpha", "tau", "T", "r", "median true margin", "worst true margin"]).round(4))
""")
nb.md("## Exercise 3 – centre points needed to detect curvature with noise 0.03")
nb.code(r"""
reps = 400; ncs = range(2, 13); power = {}
for nc in ncs:
    hits = 0
    for s in range(reps):
        lab_ = VirtualLab(noise_sd=0.03, seed=10_000 * nc + s)
        d = run_design(lab_, np.vstack([ff2n(3), np.zeros((nc, 3))]))
        hits += curvature_test(d)[3] < 0.01
    power[nc] = hits / reps
power = pd.Series(power, name="P(p < 0.01)")
print(power.round(3))
Delta = np.mean(truth.margin(*decode(ff2n(3)).T)) - truth.margin(*centre0)
print(f"true difference corners - centre: {Delta:.4f}")
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(power.index, power.values, "o-"); ax.axhline(0.8, color="grey", ls=":")
ax.set_xlabel("number of centre points $n_C$"); ax.set_ylabel("probability of detecting\ncurvature at $p<0.01$")
ax.set_ylim(0, 1.02); fig.tight_layout(); fig.savefig(FIG / "curvature_power.pdf"); plt.show()
""")
nb.md("## Exercise 4 – steepest ascent from a corner, then a CCD")
nb.code(r"""
lab4 = VirtualLab(noise_sd=0.01, seed=7)
lo_nat, hi_nat = np.array([1.0, 310.0, 0.8]), np.array([40.0, 370.0, 2.5])
c = np.array([20.0, 350.0, 1.5]); path = [c.copy()]
# stage 1: 2^3 + 3 centre points around the start, first-order model
d = run_design(lab4, np.vstack([ff2n(3), np.zeros((3, 3))]), centre=c)
m1 = smf.ols("y ~ x1 + x2 + x3", data=d).fit()
g = m1.params[["x1", "x2", "x3"]].values
print("first-order coefficients:", g.round(4), " curvature test p =", round(curvature_test(d)[3], 3))
step = g / np.linalg.norm(g) * 0.5                 # 0.5 coded units per step
best_y, best_x, k, fails = d.y[(d[["x1", "x2", "x3"]] == 0).all(axis=1)].mean(), c.copy(), 0, 0
x = c.copy()
while fails < 2 and k < 20:
    k += 1
    x = np.clip(x + step * half, lo_nat, hi_nat)
    y = lab4.run(*x); path.append(x.copy())
    print(f"step {k}: tau = {x[0]:5.2f}, T = {x[1]:6.2f}, r = {x[2]:.3f}, y = {y:.4f}")
    if y > best_y: best_y, best_x, fails = y, x.copy(), 0
    else: fails += 1
print("best point on the path:", best_x.round(2), " runs so far:", lab4.n_runs)
# stage 2: CCD centred at the best point of the path
d2 = run_design(lab4, ccd(alpha, n_c=4), centre=best_x)
m2 = smf.ols(quad, data=d2).fit()
yhat = lambda x: m2.predict(pd.DataFrame([x], columns=["x1", "x2", "x3"]))[0]
best = max((minimize(lambda x: -yhat(x), x0, bounds=[(-1, 1)] * 3) for x0 in itertools.product([-0.5, 0.5], repeat=3)), key=lambda r: -r.fun)
z = decode(best.x, best_x)[0]
print(f"recommended point: tau = {z[0]:.2f}, T = {z[1]:.2f}, r = {z[2]:.3f}; predicted {-best.fun:.4f}, true {truth.margin(*z):.4f}")
print(f"true margin at the start: {truth.margin(*c):.4f};  total experiments: {lab4.n_runs}")
path = np.array(path)
taus = np.linspace(2, 30, 141); Ts = np.linspace(320, 360, 161); TA, TT = np.meshgrid(taus, Ts)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
cs = ax.contour(TA, TT, truth.margin(TA, TT, 1.25), levels=np.arange(0.0, 0.29, 0.03), cmap="viridis", linewidths=0.8); ax.clabel(cs, fontsize=6, fmt="%.2f")
ax.plot(path[:, 0], path[:, 1], "C3o-", ms=4, label="steepest-ascent path")
ax.add_patch(plt.Rectangle(c[:2] - half[:2], *(2 * half[:2]), fill=False, color="C3", ls="--"))
ax.add_patch(plt.Rectangle(best_x[:2] - half[:2], *(2 * half[:2]), fill=False, color="C2", ls="--"))
ax.plot(z[0], z[1], "C2*", ms=12, label="CCD recommendation")
ax.set_xlabel(r"residence time $\tau$ [min]"); ax.set_ylabel("temperature $T$ [K]"); ax.legend(fontsize=7, loc="upper right")
ax.set_title(r"true margin at $r = 1.25$ (path projected)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "steepest_ascent.pdf"); plt.show()
""")
nb.md("## Exercise 5 – alias structure of the $2^{4-1}$ design with $x_4 = x_1x_2x_3$")
nb.code(r"""
D = ff2n(3); X = np.column_stack([D, D.prod(axis=1)])
words = [w for r in range(1, 5) for w in itertools.combinations(range(4), r)]
cols = {"".join(f"x{i+1}" for i in w): X[:, list(w)].prod(axis=1) for w in words}
groups = {}
for name, col in cols.items():
    key = tuple(col) if col[0] >= 0 else tuple(-col)
    groups.setdefault(key, []).append(name)
for g in groups.values(): print(" = ".join(g))
""")
nb.write()
