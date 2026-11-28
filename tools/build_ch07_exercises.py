from nbtools import Notebook

nb = Notebook("ch07_exercises", "ch07")
nb.md(r"""
# Nonlinear programming – illustrations and solutions of the exercises

Companion to `ch07_nlp.ipynb`.
""")
nb.setup("from scipy.optimize import minimize, least_squares, brentq\nfrom designopt import CSTRModel\n")
nb.md("## 1. Stationary points: minimum and saddle")
nb.code(r"""
X1, X2 = np.meshgrid(np.linspace(-2.2, 2.2, 300), np.linspace(-1.6, 1.6, 300))
F = X1 ** 3 - 3 * X1 + X2 ** 2
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
ax = axs[0]
cs = ax.contour(X1, X2, F, levels=np.arange(-4, 6, 0.5), cmap="viridis", linewidths=0.8)
ax.plot(1, 0, "r*", ms=12, label="(1, 0): minimum, eigenvalues 6, 2")
ax.plot(-1, 0, "ks", ms=7, label="(-1, 0): saddle, eigenvalues -6, 2")
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.legend(fontsize=7, loc="lower left")
ax.set_title("$f = x_1^3 - 3x_1 + x_2^2$", fontsize=9)
ax = axs[1]
sv = np.linspace(-1.2, 1.2, 200)
ax.plot(sv, (-1 + sv) ** 3 - 3 * (-1 + sv), "C0", label="along $x_1$: $f(-1+s,\\,0)$")
ax.plot(sv, 2 + sv ** 2, "C1", label="along $x_2$: $f(-1,\\,s)$")
ax.plot(0, 2, "ks", ms=7)
ax.set_xlabel("distance $s$ from the saddle point (-1, 0)"); ax.set_ylabel("$f$")
ax.set_title("two cuts through the saddle point", fontsize=9); ax.legend(fontsize=7, loc="lower center")
fig.tight_layout(); fig.savefig(FIG / "stationary.pdf"); plt.show()
""")
nb.md("## 2. Golden-section search: the shrinking interval")
nb.code(r"""
m = CSTRModel()
phi = lambda tau: -m.yield_C(tau, 340.0, 1.2)
def golden(f, a, b, tol=1e-3):
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd, n, hist = f(c), f(d), 2, [(a, b, c, d)]
    while b - a > tol:
        if fc < fd:  b, d, fd = d, c, fc; c = b - gr * (b - a); fc = f(c)
        else:        a, c, fc = c, d, fd; d = a + gr * (b - a); fd = f(d)
        n += 1; hist.append((a, b, c, d))
    return (a + b) / 2, n, hist
tau_opt, nfev, hist = golden(phi, 1.0, 100.0)
taus = np.linspace(1, 100, 400)
fig, axs = plt.subplots(2, 1, figsize=(6, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
axs[0].plot(taus, [-phi(t) for t in taus], "k"); axs[0].plot(tau_opt, -phi(tau_opt), "r*", ms=10)
axs[0].set_ylabel("yield of C")
for k, (a, b, c, d) in enumerate(hist[:8]):
    axs[1].plot([a, b], [k, k], "C0", lw=3, solid_capstyle="butt")
    axs[1].plot([c, d], [k, k], "|", color="C3", ms=8)
axs[1].invert_yaxis(); axs[1].set_ylabel("iteration"); axs[1].set_xlabel(r"residence time $\tau$ [min]")
fig.tight_layout(); fig.savefig(FIG / "golden.pdf"); plt.show()
""")

nb.md("""
---
# Solutions of the exercises

## Exercise 1 – KKT example without $g_2$
""")
nb.code(r"""
f = lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2
r1 = minimize(f, [0, 0], method="SLSQP", constraints=[{"type": "ineq", "fun": lambda x: x[1] - x[0] ** 2}])
x1 = brentq(lambda t: 2 * t ** 3 - t - 2, 0, 2)           # from stationarity with x2 = x1^2
mu1 = 2 * (x1 ** 2 - 1)
print("SLSQP:", r1.x.round(4), " f* =", round(r1.fun, 4))
print(f"analytic: x1 = {x1:.4f}, x2 = {x1**2:.4f}, mu1 = {mu1:.4f}")
""")
nb.md("## Exercise 2 – predicting the effect of relaxing $g_2$ with the multiplier")
nb.code(r"""
def solve(rhs):
    cons = [{"type": "ineq", "fun": lambda x: x[1] - x[0] ** 2},
            {"type": "ineq", "fun": lambda x: rhs - x[0] - x[1]}]
    return minimize(f, [0, 0], method="SLSQP", constraints=cons, options={"ftol": 1e-12})
base = solve(2.0)
for rhs in (2.01, 2.1, 2.5):
    r = solve(rhs)
    print(f"x1+x2 <= {rhs}: x* = {r.x.round(4)}, f* = {r.fun:.4f}, change {r.fun - base.fun:+.4f}, predicted {-(2/3) * (rhs - 2):+.4f}")
""")
nb.md("## Exercise 3 – number of golden-section evaluations")
nb.code(r"""
L0 = 99.0
for eps in (1e-3, 1e-6):
    _, n, _ = golden(phi, 1.0, 100.0, tol=eps)
    k = int(np.ceil(np.log(eps / L0) / np.log(0.618034)))
    print(f"eps = {eps:g}: measured {n} evaluations, formula 2 + ceil(ln(eps/L0)/ln 0.618) = {2 + k}")
""")
nb.md("## Exercise 4 – CSTR optimisation without scaling")
nb.code(r"""
lo, hi = np.array([1.0, 320.0, 1.0]), np.array([60.0, 370.0, 3.0])
to_x = lambda u: lo + u * (hi - lo)
rng = np.random.default_rng(1)
rows = []
for k in range(8):
    u0 = rng.random(3); x0 = to_x(u0)
    rs = minimize(lambda u: -m.margin(*to_x(u)), u0, method="SLSQP", bounds=[(0, 1)] * 3)   # default tolerances
    ru = minimize(lambda x: -m.margin(*x), x0, method="SLSQP", bounds=list(zip(lo, hi)))
    rows.append([*x0.round(1), -rs.fun, rs.nfev, *ru.x.round(2), -ru.fun, ru.nfev])
tab = pd.DataFrame(rows, columns=["tau0", "T0", "r0", "scaled margin", "nfev", "tau", "T", "r", "unscaled margin", "nfev "])
print(tab.round(4).to_string())
print("unscaled runs within 1e-3 of the optimum:", int((tab["unscaled margin"] > tab["scaled margin"].max() - 1e-3).sum()), "of 8")
""")
nb.md("## Exercise 5 – extrapolating the logistic model")
nb.code(r"""
year = np.arange(1790, 2001, 10)
pop = np.array([3.9, 5.3, 7.2, 9.6, 12.9, 17.1, 23.2, 31.4, 38.6, 50.2, 62.9, 76.0,
                92.0, 105.7, 122.8, 131.7, 150.7, 179.3, 203.3, 226.5, 248.7, 281.4])
model = lambda p, t: p[0] / (1 + np.exp(-p[1] * (t - p[2])))
def fit(mask):
    r = least_squares(lambda p: model(p, year[mask]) - pop[mask], x0=[300, 0.02, 1950])
    J = r.jac; s2 = (r.fun ** 2).sum() / (mask.sum() - 3); C = s2 * np.linalg.inv(J.T @ J)
    return r.x, C
def pred_se(p, C, t, h=1e-6):
    g = np.array([(model(p + h * np.eye(3)[i] * max(1, abs(p[i])), t) - model(p, t)) / (h * max(1, abs(p[i]))) for i in range(3)])
    return model(p, t), np.sqrt(g @ C @ g)
p_all, C_all = fit(year <= 2000); p_50, C_50 = fit(year <= 1950)
for name, p, C in [("1790-2000", p_all, C_all), ("1790-1950", p_50, C_50)]:
    se = np.sqrt(np.diag(C))
    print(f"{name}: K = {p[0]:.0f} +/- {se[0]:.0f}, r = {p[1]:.4f} +/- {se[1]:.4f}, t0 = {p[2]:.0f} +/- {se[2]:.0f}")
y2000, s2000 = pred_se(p_50, C_50, 2000)
print(f"fit to 1950, prediction for 2000: {y2000:.1f} +/- {s2000:.1f} million, census 281.4, error {y2000 - 281.4:+.1f}")
t = np.linspace(1790, 2030, 300)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot(year, pop, "ko", ms=4, label="census")
ax.plot(t, model(p_all, t), "C0", label="fit 1790-2000")
ax.plot(t, model(p_50, t), "C3--", label="fit 1790-1950")
ax.axvspan(1950, 2030, color="0.92"); ax.text(1955, 20, "extrapolation\nof the 1950 fit", fontsize=8)
ax.plot(2020, 331.4, "k^", ms=6, label="census 2020")
ax.set_xlabel("year"); ax.set_ylabel("population [million]"); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "logistic_extrap.pdf"); plt.show()
""")
nb.write()
