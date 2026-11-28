from nbtools import Notebook

# ------------------------------------------------------------------ chapter 7
nb = Notebook("ch07_nlp", "ch07")
nb.md(r"""
# Chapter 7 – Nonlinear Programming

1. KKT conditions: a two-variable example solved graphically, analytically and with SLSQP
2. Stationary points and the Hessian
3. One-dimensional search: golden section on the CSTR yield
4. Steepest descent, Newton, Nelder–Mead and BFGS on the Rosenbrock function
5. Optimal operation of the CSTR with SQP, with and without a selectivity constraint
6. Nonlinear least squares: a logistic population model
""")
nb.setup("from scipy.optimize import minimize, minimize_scalar, least_squares\nfrom designopt import CSTRModel\n")
nb.md(r"""
## 1. KKT conditions

$\min f = (x_1-2)^2 + (x_2-1)^2$ s.t. $g_1 = x_1^2 - x_2 \le 0$, $g_2 = x_1 + x_2 - 2 \le 0$.
""")
nb.code(r"""
f = lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2
grad_f = lambda x: np.array([2 * (x[0] - 2), 2 * (x[1] - 1)])
g = [lambda x: x[0] ** 2 - x[1], lambda x: x[0] + x[1] - 2]
grad_g = [lambda x: np.array([2 * x[0], -1.0]), lambda x: np.array([1.0, 1.0])]
cons = [{"type": "ineq", "fun": (lambda gi: lambda x: -gi(x))(gi)} for gi in g]   # SciPy: fun(x) >= 0
res = minimize(f, x0=[0.0, 0.0], method="SLSQP", constraints=cons)
xs = res.x
print("x* =", xs.round(4), " f* =", round(res.fun, 4))
print("g(x*) =", [round(gi(xs), 6) for gi in g])
# multipliers from stationarity  grad f + mu1 grad g1 + mu2 grad g2 = 0
G = np.column_stack([gg(xs) for gg in grad_g])
mu = np.linalg.solve(G, -grad_f(xs))
print("mu =", mu.round(4), "(both > 0: both constraints active, KKT satisfied)")
""")
nb.code(r"""
X1, X2 = np.meshgrid(np.linspace(-1, 3, 300), np.linspace(-1, 3, 300))
F = (X1 - 2) ** 2 + (X2 - 1) ** 2
feas = (X1 ** 2 - X2 <= 0) & (X1 + X2 - 2 <= 0)
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.contourf(X1, X2, feas, levels=[0.5, 1], colors=["#d6eaf8"])
cs = ax.contour(X1, X2, F, levels=[0.25, 1, 2, 4, 6], colors="grey", linewidths=0.8)
ax.clabel(cs, fontsize=7)
t = np.linspace(-1, 3, 200)
ax.plot(t, t ** 2, "C0", label="$g_1=0$"); ax.plot(t, 2 - t, "C1", label="$g_2=0$")
ax.plot(*xs, "r*", ms=12); ax.plot(2, 1, "kx")
for gg, col in zip(grad_g, ["C0", "C1"]):
    d = gg(xs) / np.linalg.norm(gg(xs)) * 0.6
    ax.annotate("", xs + d, xs, arrowprops=dict(arrowstyle="->", color=col))
d = -grad_f(xs) / np.linalg.norm(grad_f(xs)) * 0.6
ax.annotate("", xs + d, xs, arrowprops=dict(arrowstyle="->", color="r"))
ax.set_xlim(-1, 3); ax.set_ylim(-1, 3); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.legend(fontsize=8, loc="lower left"); fig.tight_layout(); fig.savefig(FIG / "kkt.pdf"); plt.show()
""")
nb.md(r"""
## 2. Stationary points and the Hessian

$f(x) = x_1^3 - 3x_1 + x_2^2$ has stationary points at $(\pm1, 0)$.
""")
nb.code(r"""
hess = lambda x: np.array([[6 * x[0], 0.0], [0.0, 2.0]])
for p in [(1.0, 0.0), (-1.0, 0.0)]:
    ev = np.linalg.eigvalsh(hess(p))
    kind = "minimum" if (ev > 0).all() else "maximum" if (ev < 0).all() else "saddle point"
    print(p, "eigenvalues", ev, "->", kind)
""")
nb.md(r"""
## 3. Golden-section search

Residence time that maximises the yield of C at $T = 340$ K and $r = 1.2$.
""")
nb.code(r"""
m = CSTRModel()
phi = lambda tau: -m.yield_C(tau, 340.0, 1.2)
def golden(f, a, b, tol=1e-3):
    gr = (np.sqrt(5) - 1) / 2                      # 0.618...
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd, n, hist = f(c), f(d), 2, [(a, b)]
    while b - a > tol:
        if fc < fd:  b, d, fd = d, c, fc; c = b - gr * (b - a); fc = f(c)
        else:        a, c, fc = c, d, fd; d = a + gr * (b - a); fd = f(d)
        n += 1; hist.append((a, b))
    return (a + b) / 2, n, hist
tau_opt, nfev, hist = golden(phi, 1.0, 100.0)
print(f"golden section: tau* = {tau_opt:.3f} min, yield = {-phi(tau_opt):.4f}, {nfev} evaluations")
r = minimize_scalar(phi, bounds=(1, 100), method="bounded")
print(f"scipy (Brent): tau* = {r.x:.3f} min, {r.nfev} evaluations")
print("interval widths of the first iterations:", [round(float(b - a), 2) for a, b in hist[:6]])
""")
nb.md(r"""
## 4. Local methods on the Rosenbrock function

$f(x) = 100(x_2 - x_1^2)^2 + (1 - x_1)^2$, start at $(-1.2, 1)$.
""")
nb.code(r"""
rb = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
rb_g = lambda x: np.array([-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)])
rb_h = lambda x: np.array([[1200 * x[0] ** 2 - 400 * x[1] + 2, -400 * x[0]], [-400 * x[0], 200.0]])
x0 = np.array([-1.2, 1.0])

def steepest_descent(x, maxit=5000, tol=1e-6):
    path = [x.copy()]
    for k in range(maxit):
        d = -rb_g(x)
        if np.linalg.norm(d) < tol: break
        a = 1.0
        while rb(x + a * d) > rb(x) - 1e-4 * a * d @ d:    # Armijo backtracking
            a /= 2
        x = x + a * d; path.append(x.copy())
    return np.array(path)

def newton(x, maxit=100, tol=1e-6):
    path = [x.copy()]
    for k in range(maxit):
        gk = rb_g(x)
        if np.linalg.norm(gk) < tol: break
        d = np.linalg.solve(rb_h(x), -gk)
        a = 1.0
        while rb(x + a * d) > rb(x) + 1e-4 * a * gk @ d:    # damped Newton
            a /= 2
        x = x + a * d; path.append(x.copy())
    return np.array(path)

paths = {"steepest descent": steepest_descent(x0.copy()), "Newton": newton(x0.copy())}
for meth in ["Nelder-Mead", "BFGS"]:
    pts = [x0.copy()]
    r = minimize(rb, x0, jac=rb_g if meth == "BFGS" else None, method=meth,
                 callback=lambda xk: pts.append(np.array(xk)), options={"xatol": 1e-6, "fatol": 1e-10} if meth == "Nelder-Mead" else {})
    paths[meth] = np.array(pts)
    print(f"{meth:16s}: x = {r.x.round(4)}, iterations {r.nit}, f evaluations {r.nfev}")
for k in ["steepest descent", "Newton"]:
    print(f"{k:16s}: x = {paths[k][-1].round(4)}, iterations {len(paths[k]) - 1}")
""")
nb.code(r"""
X1, X2 = np.meshgrid(np.linspace(-1.6, 1.6, 300), np.linspace(-0.6, 1.8, 300))
fig, axs = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
for ax, (name, P) in zip(axs, paths.items()):
    ax.contour(X1, X2, np.log10(rb([X1, X2]) + 1e-3), levels=15, colors="grey", linewidths=0.5)
    ax.plot(P[:, 0], P[:, 1], ".-", ms=3, lw=0.8); ax.plot(1, 1, "r*", ms=10)
    ax.set_title(f"{name} ({len(P) - 1} it.)", fontsize=9); ax.set_xlabel("$x_1$")
axs[0].set_ylabel("$x_2$"); fig.tight_layout(); fig.savefig(FIG / "rosenbrock_paths.pdf"); plt.show()
""")
nb.md(r"""
## 5. Optimal operation of the CSTR

Maximise the margin $\Phi(\tau, T, r)$ of Chapter 11 over $1\le\tau\le60$ min,
$320\le T\le370$ K, $1\le r\le3$. Variables are scaled to $[0,1]$ for the optimiser.
""")
nb.code(r"""
lo, hi = np.array([1.0, 320.0, 1.0]), np.array([60.0, 370.0, 3.0])
to_x = lambda u: lo + u * (hi - lo)
obj = lambda u: -m.margin(*to_x(u))
rng = np.random.default_rng(1)
rows = []
for k in range(8):
    u0 = rng.random(3)
    r = minimize(obj, u0, method="SLSQP", bounds=[(0, 1)] * 3, options={"ftol": 1e-12})
    rows.append([*to_x(u0).round(1), *to_x(r.x).round(2), -r.fun, r.nfev])
starts = pd.DataFrame(rows, columns=["tau0", "T0", "r0", "tau*", "T*", "r*", "margin", "nfev"])
starts.round(4)
""")
nb.code(r"""
# selectivity constraint S_C >= 0.95: an active constraint and its multiplier
sel = lambda u: m.selectivity_C(*to_x(u)) - 0.95
best = starts.loc[starts.margin.idxmax()]
u_best = (best[["tau*", "T*", "r*"]].values.astype(float) - lo) / (hi - lo)
print("unconstrained: x* =", to_x(u_best).round(2), f" margin = {-obj(u_best):.4f}",
      f" selectivity = {m.selectivity_C(*to_x(u_best)):.3f}")
rc = minimize(obj, u_best, method="trust-constr", bounds=[(0, 1)] * 3,
              constraints=[{"type": "ineq", "fun": sel}])
print("S_C >= 0.95:   x* =", to_x(rc.x).round(2), f" margin = {-rc.fun:.4f}",
      f" selectivity = {sel(rc.x) + 0.95:.3f}")
lam = abs(rc.v[0][0])
print(f"multiplier of the selectivity constraint: {lam:.3f}")
# check: tighten the constraint by 0.01
rc2 = minimize(obj, rc.x, method="trust-constr", bounds=[(0, 1)] * 3,
               constraints=[{"type": "ineq", "fun": lambda u: sel(u) - 0.01}])
print(f"S_C >= 0.96: margin = {-rc2.fun:.4f}  (change {-rc2.fun + rc.fun:+.4f}, predicted {-0.01 * lam:+.4f})")
""")
nb.code(r"""
# the ridge: optimal tau and r for fixed T
Ts = np.linspace(320, 370, 26); ridge = []
for T in Ts:
    r = minimize(lambda v: -m.margin(v[0], T, v[1]), [10, 1.2], bounds=[(1, 60), (1, 3)], method="SLSQP")
    ridge.append([T, *r.x, -r.fun])
ridge = np.array(ridge)
fig, ax1 = plt.subplots(figsize=(5, 3.3))
ax1.plot(ridge[:, 0], ridge[:, 3], "C0"); ax1.set_xlabel("T [K]"); ax1.set_ylabel("best margin", color="C0")
ax2 = ax1.twinx(); ax2.plot(ridge[:, 0], ridge[:, 1], "C1--"); ax2.set_ylabel(r"optimal $\tau$ [min]", color="C1")
fig.tight_layout(); fig.savefig(FIG / "cstr_ridge.pdf"); plt.show()
""")
nb.md(r"""
## 6. Nonlinear least squares: logistic population growth

US census population (millions), 1790–2000, fitted with $P(t) = K / (1 + e^{-r(t - t_0)})$.
""")
nb.code(r"""
year = np.arange(1790, 2001, 10)
pop = np.array([3.9, 5.3, 7.2, 9.6, 12.9, 17.1, 23.2, 31.4, 38.6, 50.2, 62.9, 76.0,
                92.0, 105.7, 122.8, 131.7, 150.7, 179.3, 203.3, 226.5, 248.7, 281.4])
model = lambda p, t: p[0] / (1 + np.exp(-p[1] * (t - p[2])))
fit = least_squares(lambda p: model(p, year) - pop, x0=[300, 0.02, 1950])
J = fit.jac; s2 = (fit.fun ** 2).sum() / (len(pop) - 3)
se = np.sqrt(np.diag(s2 * np.linalg.inv(J.T @ J)))
for name, v, e in zip(["K [million]", "r [1/year]", "t0 [year]"], fit.x, se):
    print(f"{name:12s} = {v:10.4f} +/- {e:.4f}")
t = np.linspace(1790, 2050, 300)
fig, ax = plt.subplots(figsize=(5, 3.3))
ax.plot(year, pop, "o", ms=4, label="census"); ax.plot(t, model(fit.x, t), label="logistic fit")
ax.set_xlabel("year"); ax.set_ylabel("population [million]"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "logistic_fit.pdf"); plt.show()
print(f"prediction for 2020: {model(fit.x, 2020):.1f} million (census: 331.4)")
""")
nb.md(r"""
## Exercises
1. Solve the KKT example with $g_2$ removed. Which constraint is active and what is $\mu_1$?
2. Run the golden-section search with tolerance $10^{-6}$. How many evaluations does it need? Compare with $\log(\epsilon/L_0)/\log 0.618$.
3. Run the CSTR optimisation without scaling the variables. What changes?
4. Fit the population data from 1790 to 1950 only and predict 2000. Comment on extrapolation.
""")
nb.write()

# ------------------------------------------------------------------ chapter 8
nb = Notebook("ch08_global", "ch08")
nb.md(r"""
# Chapter 8 – Global and Derivative-Free Optimisation

1. A multimodal test function and multistart local search
2. Genetic algorithm, particle swarm and differential evolution: comparison over repeated runs
3. Pattern search with an extreme barrier on the constrained CSTR
4. Multi-objective optimisation: yield against reactor size (Pareto front)
5. Fed-batch reactor: optimal feeding policy by PSO and SLSQP
""")
nb.setup("from scipy.optimize import minimize, differential_evolution\n"
         "from scipy.integrate import solve_ivp\n"
         "from designopt import CSTRModel\n"
         "from designopt.metaheuristics import pso, ga, pattern_search\n")
nb.md(r"""
## 1. Multistart

Two-dimensional Rastrigin function on $[-5.12, 5.12]^2$: global minimum 0 at the origin and
a regular grid of local minima.
""")
nb.code(r"""
rastrigin = lambda x: 20 + sum(xi ** 2 - 10 * np.cos(2 * np.pi * xi) for xi in x)
bounds = [(-5.12, 5.12)] * 2
rng = np.random.default_rng(0)
ends = []
for k in range(100):
    r = minimize(rastrigin, rng.uniform(-5.12, 5.12, 2), method="BFGS")
    ends.append([*r.x, r.fun])
ends = np.array(ends)
print("distinct local minima found:", len(np.unique(ends[:, :2].round(1), axis=0)))
print("best value:", ends[:, 2].min().round(6), " share of starts reaching the global minimum:",
      np.mean(ends[:, 2] < 1e-6))
X1, X2 = np.meshgrid(np.linspace(-5.12, 5.12, 300), np.linspace(-5.12, 5.12, 300))
fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.contourf(X1, X2, rastrigin([X1, X2]), levels=30, cmap="viridis")
ax.plot(ends[:, 0], ends[:, 1], "w.", ms=4); ax.plot(0, 0, "r*", ms=10)
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); fig.tight_layout(); fig.savefig(FIG / "multistart.pdf"); plt.show()
""")
nb.md(r"""
## 2. Population-based methods

Each method gets 1000 function evaluations; 20 independent runs each.
""")
nb.code(r"""
def run_de(seed):
    hist = []
    def f(x):
        hist.append(min(hist[-1], rastrigin(x)) if hist else rastrigin(x)); return rastrigin(x)
    differential_evolution(f, bounds, popsize=10, maxiter=49, tol=0, polish=False, seed=seed, init="random")
    return np.array(hist[:1000])
runs = {"GA": [ga(rastrigin, bounds, pop_size=20, n_gen=50, seed=s)["hist"] for s in range(20)],
        "PSO": [pso(rastrigin, bounds, n_particles=20, n_iter=50, seed=s)["hist"] for s in range(20)],
        "DE": [run_de(s) for s in range(20)],
        "random search": [np.minimum.accumulate([rastrigin(x) for x in np.random.default_rng(s).uniform(-5.12, 5.12, (1000, 2))]) for s in range(20)]}
summary = pd.DataFrame({k: [np.median([h[-1] for h in v]), np.mean([h[-1] < 1e-2 for h in v])]
                        for k, v in runs.items()}, index=["median final f", "success rate (f < 0.01)"]).T
print(summary.round(4))
fig, ax = plt.subplots(figsize=(5, 3.3))
for k, v in runs.items():
    H = np.array([h[:1000] for h in v]); ax.semilogy(np.median(H, 0) + 1e-6, label=k)
ax.set_xlabel("function evaluations"); ax.set_ylabel("median best $f$"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "metaheuristics.pdf"); plt.show()
""")
nb.md(r"""
## 3. Pattern search with an extreme barrier

Maximise the CSTR margin subject to $S_C \ge 0.95$. Infeasible points get $+\infty$, so the
method never needs constraint gradients.
""")
nb.code(r"""
m = CSTRModel()
lo, hi = np.array([1.0, 320.0, 1.0]), np.array([60.0, 370.0, 3.0])
def blackbox(x):
    tau, T, r = x
    if m.selectivity_C(tau, T, r) < 0.95:
        return np.inf                                   # extreme barrier
    return -m.margin(tau, T, r)
for dirs in ["coordinate", "random"]:
    res = pattern_search(blackbox, x0=[5.0, 325.0, 1.2], bounds=list(zip(lo, hi)), delta0=0.125,
                         delta_min=1e-5, directions=dirs, max_eval=3000)
    print(f"{dirs:10s} poll: x* = {res['x'].round(2)}, margin = {-res['f']:.4f}, evaluations: {res['nfev']}")
print("reference (trust-constr, Chapter 7): margin = 0.2001")
""")
nb.md(r"""
## 4. Multi-objective: yield against reactor size

Maximise the yield of C and minimise the residence time (reactor volume) at a feed ratio $r=1.2$;
the temperature is free. $\varepsilon$-constraint method: maximise the yield for $\tau \le \varepsilon$;
weighted sums for comparison.
""")
nb.code(r"""
front = []
for eps in np.linspace(1, 40, 25):
    r = minimize(lambda v: -m.yield_C(v[0], v[1], 1.2), [min(eps, 5), 340],
                 bounds=[(1, eps), (320, 370)], method="SLSQP")
    front.append([r.x[0], -r.fun, r.x[1]])
front = np.array(front)
ws = []
for w in np.linspace(0.05, 0.95, 19):
    r = minimize(lambda v: -(w * m.yield_C(v[0], v[1], 1.2) - (1 - w) * v[0] / 40), [10, 340],
                 bounds=[(1, 40), (320, 370)], method="SLSQP")
    ws.append([r.x[0], m.yield_C(r.x[0], r.x[1], 1.2)])
ws = np.array(ws)
rng = np.random.default_rng(2)
cloud = np.column_stack([rng.uniform(1, 40, 400), rng.uniform(320, 370, 400)])
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.plot(cloud[:, 0], m.yield_C(cloud[:, 0], cloud[:, 1], 1.2), ".", color="lightgrey", ms=3, label="random designs")
ax.plot(front[:, 0], front[:, 1], "C0-", label=r"$\varepsilon$-constraint")
ax.plot(ws[:, 0], ws[:, 1], "C3o", ms=4, mfc="none", label="weighted sum")
ax.set_xlabel(r"residence time $\tau$ [min]"); ax.set_ylabel("yield of C"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "pareto.pdf"); plt.show()
print(pd.DataFrame(front[::4], columns=["tau", "yield", "T*"]).round(3))
""")
nb.md(r"""
## 5. Fed-batch reactor: feeding policy

$A + B \to C$ ($k_1 = 0.5$ L/(mol h)), $C + B \to D$ ($k_2 = 0.3$ L/(mol h)). The reactor initially holds 1 m³ of A
at 2 mol/L; 1 m³ of B solution (4 mol/L) is fed over 10 h in five intervals of 2 h. The feeding policy is the
fraction of B fed in each interval. Maximise the amount of C at the end.
""")
nb.code(r"""
k1, k2, cBf, tf, N, VB = 0.5, 0.3, 4.0, 10.0, 5, 1.0
def simulate(w, dense=False):
    w = np.asarray(w, float); F = w / w.sum() * VB / (tf / N)   # m3/h in each interval
    y = np.array([1.0, 2.0, 0.0, 0.0, 0.0])                       # V, cA, cB, cC, cD
    ts, ys = [], []
    for i in range(N):
        def rhs(t, y, Fi=F[i]):
            V, a, b, c, d = y; r1, r2 = k1 * a * b, k2 * c * b; D = Fi / V
            return [Fi, -r1 - D * a, -r1 - r2 + D * (cBf - b), r1 - r2 - D * c, r2 - D * d]
        s = solve_ivp(rhs, (i * tf / N, (i + 1) * tf / N), y, rtol=1e-8, atol=1e-10, dense_output=dense)
        y = s.y[:, -1]
        if dense:
            tt = np.linspace(*s.t[[0, -1]], 40); ts.append(tt); ys.append(s.sol(tt))
    return (y, np.concatenate(ts), np.hstack(ys)) if dense else y
nC = lambda w: simulate(w)[0] * simulate(w)[3]                     # kmol of C
uniform = np.ones(N)
print(f"uniform feeding: n_C = {nC(uniform):.4f} kmol")
batch = np.r_[1.0, 1e-9 * np.ones(N - 1)]
print(f"all B in the first interval: n_C = {nC(batch):.4f} kmol")
r_pso = pso(lambda w: -nC(w), [(0.01, 1.0)] * N, n_particles=15, n_iter=30, seed=0)
w_pso = r_pso["x"] / r_pso["x"].sum()
print(f"PSO ({r_pso['nfev']} simulations): n_C = {-r_pso['f']:.4f} kmol, fractions {w_pso.round(3)}")
r_sqp = minimize(lambda w: -nC(w), uniform / N, method="SLSQP", bounds=[(0.01, 1.0)] * N,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
print(f"SLSQP ({r_sqp.nfev} simulations): n_C = {-r_sqp.fun:.4f} kmol, fractions {r_sqp.x.round(3)}")
""")
nb.code(r"""
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
for lab, w in [("uniform", uniform), ("optimised (SLSQP)", r_sqp.x)]:
    _, t, Y = simulate(w, dense=True)
    axs[1].plot(t, Y[0] * Y[3], label=lab)
    axs[0].step(np.arange(N + 1) * tf / N, np.r_[w / w.sum(), w[-1] / w.sum()] * VB / (tf / N), where="post", label=lab)
axs[0].set_xlabel("t [h]"); axs[0].set_ylabel("feed rate of B [m³/h]"); axs[0].legend(fontsize=8)
axs[1].set_xlabel("t [h]"); axs[1].set_ylabel("amount of C [kmol]"); axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fedbatch.pdf"); plt.show()
""")
nb.md(r"""
## Exercises
1. Repeat the comparison of Section 2 on the Rosenbrock function. Which method wins now, and why?
2. Change the PSO parameters $w$, $c_1$, $c_2$ and study the success rate.
3. In Section 3, start the pattern search from an infeasible point. What happens?
4. In Section 5, use 10 feeding intervals. Does the optimal policy change shape?
""")
nb.write()
