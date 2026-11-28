from nbtools import Notebook

nb = Notebook("ch08_exercises", "ch08")
nb.md(r"""
# Global and derivative-free optimisation – solutions of the exercises

Companion to `ch08_global.ipynb`.
""")
nb.setup("from scipy.optimize import minimize, differential_evolution\n"
         "from scipy.integrate import solve_ivp\n"
         "from designopt import CSTRModel\n"
         "from designopt.metaheuristics import pso, ga, pattern_search\n")
nb.md("## Exercise 1 – the benchmark on the Rosenbrock function")
nb.code(r"""
rb = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
bounds = [(-2.0, 2.0)] * 2
def run_de(f, seed, budget=1000):
    hist = []
    def g(x):
        v = f(x); hist.append(min(hist[-1], v) if hist else v); return v
    differential_evolution(g, bounds, popsize=10, maxiter=49, tol=0, polish=False, seed=seed, init="random")
    return np.array(hist[:budget])
def run_local(f, seed, method, budget=1000):
    hist = []; rng = np.random.default_rng(seed)
    def g(x):
        v = f(x); hist.append(min(hist[-1], v) if hist else v); return v
    while len(hist) < budget:                       # restart until the budget is used
        minimize(g, rng.uniform(-2, 2, 2), method=method, options={"maxfev": budget, "maxiter": budget} if method == "Nelder-Mead" else {"maxiter": budget})
    return np.array(hist[:budget])
runs = {"GA": [ga(rb, bounds, pop_size=20, n_gen=50, seed=s)["hist"] for s in range(20)],
        "PSO": [pso(rb, bounds, n_particles=20, n_iter=50, seed=s)["hist"] for s in range(20)],
        "DE": [run_de(rb, s) for s in range(20)],
        "random search": [np.minimum.accumulate([rb(x) for x in np.random.default_rng(s).uniform(-2, 2, (1000, 2))]) for s in range(20)],
        "BFGS (multistart)": [run_local(rb, s, "BFGS") for s in range(20)],
        "Nelder-Mead (multistart)": [run_local(rb, s, "Nelder-Mead") for s in range(20)]}
def evals_to(h, tol=1e-4):
    k = np.argmax(h < tol); return k + 1 if h[k] < tol else np.nan
summary = pd.DataFrame({k: [np.median([h[-1] for h in v]), np.mean([h[-1] < 1e-4 for h in v]),
                            np.nanmedian([evals_to(h) for h in v]) if any(h[-1] < 1e-4 for h in v) else np.nan]
                        for k, v in runs.items()}, index=["median final f", "success (f<1e-4)", "median evals to 1e-4"]).T
print(summary.to_string(float_format=lambda v: f"{v:.3g}"))
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for k, v in runs.items():
    H = np.array([h[:1000] for h in v]); ax.semilogy(np.median(H, 0) + 1e-12, label=k)
ax.set_xlabel("function evaluations"); ax.set_ylabel("median best $f$"); ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
ax.set_title("Rosenbrock function, 20 runs per method", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "bench_rosenbrock.pdf"); plt.show()
""")
nb.md("## Exercise 2 – PSO parameters on the Rastrigin function")
nb.code(r"""
rastrigin = lambda x: 20 + sum(xi ** 2 - 10 * np.cos(2 * np.pi * xi) for xi in x)
rb_bounds = [(-5.12, 5.12)] * 2
ws = [0.4, 0.7, 0.9]; cs = [(1.5, 1.5), (2.5, 0.5), (0.5, 2.5)]
tab = pd.DataFrame(index=[f"w = {w}" for w in ws], columns=[f"c1={a}, c2={b}" for a, b in cs], dtype=float)
for w in ws:
    for a, b in cs:
        res = [pso(rastrigin, rb_bounds, n_particles=20, n_iter=50, w=w, c1=a, c2=b, seed=s)["f"] for s in range(50)]
        tab.loc[f"w = {w}", f"c1={a}, c2={b}"] = np.mean(np.array(res) < 1e-2)
print("success rate (f < 0.01) over 50 runs, 1000 evaluations each:"); print(tab.round(2))
fig, ax = plt.subplots(figsize=(5, 3.2))
im = ax.imshow(tab.values.astype(float), cmap="Greens", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{tab.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels(tab.columns, fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels(tab.index, fontsize=8)
ax.set_title("PSO success rate on Rastrigin", fontsize=9); fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout(); fig.savefig(FIG / "pso_params.pdf"); plt.show()
""")
nb.md("## Exercise 3 – pattern search from an infeasible point")
nb.code(r"""
m = CSTRModel()
lo, hi = np.array([1.0, 320.0, 1.0]), np.array([60.0, 370.0, 3.0])
def blackbox(x):
    tau, T, r = x
    if m.selectivity_C(tau, T, r) < 0.95: return np.inf
    return -m.margin(tau, T, r)
x0 = np.array([30.0, 360.0, 1.2])
print(f"start: S_C = {m.selectivity_C(*x0):.3f} (infeasible)")
r0 = pattern_search(blackbox, x0, list(zip(lo, hi)), delta0=0.125, delta_min=1e-5, max_eval=3000)
print(f"extreme barrier only: x = {r0['x']}, f = {r0['f']}, evaluations {r0['nfev']}")
# two-phase approach: phase 1 minimises the constraint violation, phase 2 optimises from the feasible point
viol = lambda x: max(0.0, 0.95 - m.selectivity_C(*x))
p1 = pattern_search(lambda x: viol(x) if viol(x) > 0 else -1.0, x0, list(zip(lo, hi)), delta0=0.125, delta_min=1e-5, max_eval=3000)
# the first feasible point gets -1, so phase 1 stops improving as soon as feasibility is reached
print(f"phase 1: feasible point {p1['x'].round(2)} with S_C = {m.selectivity_C(*p1['x']):.3f} after {p1['nfev']} evaluations")
p2 = pattern_search(blackbox, p1["x"], list(zip(lo, hi)), delta0=0.125, delta_min=1e-5, directions="random", max_eval=3000)
print(f"phase 2 (random directions): x* = {p2['x'].round(2)}, margin = {-p2['f']:.4f}, evaluations {p2['nfev']}")
""")
nb.md("## Exercise 4 – Pareto front of margin against selectivity")
nb.code(r"""
to_x = lambda u: lo + u * (hi - lo)
eps = np.r_[0.70, 0.75, 0.79, np.arange(0.80, 0.991, 0.02)]
front = []; u = np.array([0.2, 0.4, 0.1])
for e in eps:
    best = None
    for u0 in [u, np.array([0.25, 0.1, 0.05]), np.array([0.2, 0.4, 0.1])]:
        r = minimize(lambda v: -m.margin(*to_x(v)), u0, method="SLSQP", bounds=[(0, 1)] * 3,
                     constraints=[{"type": "ineq", "fun": lambda v, e=e: m.selectivity_C(*to_x(v)) - e}], options={"ftol": 1e-12})
        if r.success and (best is None or r.fun < best.fun): best = r
    u = best.x; x = to_x(u)
    front.append([e, -best.fun, *x, m.selectivity_C(*x)])
front = pd.DataFrame(front, columns=["eps", "margin", "tau", "T", "r", "S_C"])
print(front.round(4).to_string(index=False))
rng = np.random.default_rng(3); U = rng.random((600, 3)); X = to_x(U)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot([m.selectivity_C(*x) for x in X], [m.margin(*x) for x in X], ".", color="lightgrey", ms=3, label="random designs")
ax.plot(front.S_C, front.margin, "C0o-", ms=4, label=r"$\varepsilon$-constraint front")
ax.set_ylim(bottom=0); ax.set_xlabel("selectivity of C"); ax.set_ylabel("margin"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "pareto_selectivity.pdf"); plt.show()
""")
nb.md("## Exercise 5 – ten feeding intervals")
nb.code(r"""
k1, k2, cBf, tf, VB = 0.5, 0.3, 4.0, 10.0, 1.0
def simulate(w):
    w = np.asarray(w, float); N = w.size; F = w / w.sum() * VB / (tf / N)
    y = np.array([1.0, 2.0, 0.0, 0.0, 0.0])
    for i in range(N):
        def rhs(t, y, Fi=F[i]):
            V, a, b, c, d = y; r1, r2 = k1 * a * b, k2 * c * b; D = Fi / V
            return [Fi, -r1 - D * a, -r1 - r2 + D * (cBf - b), r1 - r2 - D * c, r2 - D * d]
        y = solve_ivp(rhs, (i * tf / N, (i + 1) * tf / N), y, rtol=1e-8, atol=1e-10).y[:, -1]
    return y
nC = lambda w: (lambda y: y[0] * y[3])(simulate(w))
sols = {}
for N in (5, 10, 20):
    r = minimize(lambda w: -nC(w), np.ones(N) / N, method="SLSQP", bounds=[(0.0, 1.0)] * N,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"ftol": 1e-10, "maxiter": 300})
    sols[N] = r.x
    print(f"N = {N:2d}: n_C = {-r.fun:.4f} kmol, {r.nfev} simulations, uniform {nC(np.ones(N)):.4f}")
    print("        fractions:", r.x.round(3))
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for N, w in sols.items():
    ax.step(np.arange(N + 1) * tf / N, np.r_[w, w[-1]] * VB / (tf / N), where="post", label=f"{N} intervals")
ax.set_xlabel("t [h]"); ax.set_ylabel("feed rate of B [m³/h]"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fedbatch_N.pdf"); plt.show()
""")
nb.write()
