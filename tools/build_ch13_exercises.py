from nbtools import Notebook

nb = Notebook("ch11_exercises", "ch13")
nb.md(r"""
# Bayesian optimisation – solutions of the exercises

Companion to `ch11_bayesian_optimization.ipynb`. The runs are distributed over the CPU cores
with `joblib`; one full notebook run takes a few minutes.
""")
nb.setup("from joblib import Parallel, delayed\nfrom scipy.optimize import minimize\nfrom scipy.stats import norm, qmc\n"
         "from designopt import CSTRModel\n"
         "from designopt.bayesopt import make_gp, expected_improvement, upper_confidence_bound\n"
         "from designopt.column import BTXProblem\n")
nb.code(r"""
truth = CSTRModel(); NOISE = 0.01
BOUNDS = np.array([[2.0, 40.0], [310.0, 370.0], [0.8, 2.5]])
to_nat = lambda U, B=BOUNDS: B[:, 0] + np.asarray(U) * (B[:, 1] - B[:, 0])
N_BUDGET, N_SEEDS = 30, 10
PHI_STAR = 0.2781
def trace(X, y):
    best = [int(np.argmax(y[:k + 1])) for k in range(len(y))]
    return np.array([truth.margin(*X[i]) for i in best])
def maximise(acq, dim, rng, n_starts=20):
    starts = rng.random((n_starts, dim))
    return min((minimize(lambda u: -acq(u.reshape(1, -1))[0], s, bounds=[(0, 1)] * dim, method="L-BFGS-B")
                for s in starts), key=lambda r: r.fun).x
def bo_run(seed, n_init=8, acq="EI", beta=2.0, budget=N_BUDGET):
    rng = np.random.default_rng(seed); noise_rng = np.random.default_rng(100 + seed)
    f = lambda x: truth.margin(*x) + noise_rng.normal(0, NOISE)
    U = qmc.LatinHypercube(d=3, seed=seed).random(n_init); y = np.array([f(to_nat(u)) for u in U])
    gp = make_gp(3, seed)
    while len(y) < budget:
        gp.fit(U, y); y_best = gp.predict(U).max()
        if acq == "EI":
            a = lambda u: expected_improvement(*gp.predict(u, return_std=True), y_best)
        else:
            a = lambda u: upper_confidence_bound(*gp.predict(u, return_std=True), beta)
        u = maximise(a, 3, rng); U = np.vstack([U, u]); y = np.append(y, f(to_nat(u)))
    return trace(to_nat(U), y)
def run_many(**kw):
    return np.array(Parallel(n_jobs=4)(delayed(bo_run)(s, **kw) for s in range(N_SEEDS)))
def summarise(traces):
    return pd.DataFrame({k: {"median @10": np.median(t[:, 9]), "median @20": np.median(t[:, 19]),
                             "median @30": np.median(t[:, -1]), "worst @30": t[:, -1].min(),
                             "% of optimum": 100 * np.median(t[:, -1]) / PHI_STAR} for k, t in traces.items()}).T
""")
nb.md("## Exercise 1 – UCB with different $\\beta$")
nb.code(r"""
tr1 = {"EI": run_many(acq="EI")}
for b in (0.5, 2.0, 5.0):
    tr1[f"UCB, beta = {b}"] = run_many(acq="UCB", beta=b)
print(summarise(tr1).round(4))
fig, ax = plt.subplots(figsize=(5.5, 3.4)); n = np.arange(1, N_BUDGET + 1)
for k, t in tr1.items(): ax.plot(n, np.median(t, 0), label=k)
ax.axhline(PHI_STAR, color="k", ls=":", lw=0.8); ax.axvline(8, color="grey", ls=":", lw=0.8)
ax.set_xlabel("experiments"); ax.set_ylabel("true margin of recommendation (median)"); ax.set_ylim(0.2, 0.285); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "ucb_beta.pdf"); plt.show()
""")
nb.md("## Exercise 2 – size of the initial design")
nb.code(r"""
tr2 = {f"n0 = {n0}": run_many(n_init=n0) for n0 in (4, 8, 16)}
print(summarise(tr2).round(4))
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for (k, t), n0 in zip(tr2.items(), (4, 8, 16)):
    l, = ax.plot(n, np.median(t, 0), label=k); ax.axvline(n0, color=l.get_color(), ls=":", lw=0.8)
ax.axhline(PHI_STAR, color="k", ls=":", lw=0.8)
ax.set_xlabel("experiments"); ax.set_ylabel("true margin of recommendation (median)"); ax.set_ylim(0.2, 0.285); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "n_init.pdf"); plt.show()
""")
nb.md("## Exercise 3 – constrained BO: selectivity at least 0.85")
nb.code(r"""
S_MIN = 0.85
lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
ref = max((minimize(lambda u: -truth.margin(*to_nat(u)), u0, method="SLSQP", bounds=[(0, 1)] * 3,
                    constraints=[{"type": "ineq", "fun": lambda u: truth.selectivity_C(*to_nat(u)) - S_MIN}])
           for u0 in qmc.LatinHypercube(d=3, seed=1).random(10)), key=lambda r: -r.fun)
print(f"true constrained optimum: x = {to_nat(ref.x).round(2)}, margin = {-ref.fun:.4f}")
def cbo_run(seed, budget=N_BUDGET, n_init=8):
    rng = np.random.default_rng(seed); nr = np.random.default_rng(500 + seed)
    def experiment(x):
        return truth.margin(*x) + nr.normal(0, NOISE), truth.selectivity_C(*x) + nr.normal(0, NOISE)
    U = qmc.LatinHypercube(d=3, seed=seed).random(n_init)
    obs = np.array([experiment(to_nat(u)) for u in U]); gp_f, gp_g = make_gp(3, seed), make_gp(3, seed + 1)
    while len(obs) < budget:
        gp_f.fit(U, obs[:, 0]); gp_g.fit(U, obs[:, 1])
        feas = gp_g.predict(U) >= S_MIN
        y_best = gp_f.predict(U)[feas].max() if feas.any() else obs[:, 0].min()
        def a(u):
            mu, sd = gp_f.predict(u, return_std=True); mg, sg = gp_g.predict(u, return_std=True)
            return expected_improvement(mu, sd, y_best) * norm.cdf((mg - S_MIN) / np.maximum(sg, 1e-9))
        u = maximise(a, 3, rng); U = np.vstack([U, u]); obs = np.vstack([obs, experiment(to_nat(u))])
    gp_f.fit(U, obs[:, 0]); gp_g.fit(U, obs[:, 1])
    feas = gp_g.predict(U) >= S_MIN
    i = np.flatnonzero(feas)[np.argmax(gp_f.predict(U)[feas])]
    x = to_nat(U[i])
    n_infeasible = int(np.sum([truth.selectivity_C(*to_nat(u)) < S_MIN for u in U]))
    return x, truth.margin(*x), truth.selectivity_C(*x), n_infeasible
res3 = Parallel(n_jobs=4)(delayed(cbo_run)(s) for s in range(N_SEEDS))
tab3 = pd.DataFrame([[*x.round(2), m, s, k] for x, m, s, k in res3], columns=["tau", "T", "r", "true margin", "true S_C", "infeasible runs"])
print(tab3.round(4))
print(f"median margin {tab3['true margin'].median():.4f} ({100 * tab3['true margin'].median() / -ref.fun:.1f} % of the constrained optimum), "
      f"recommendations violating S_C >= 0.85: {(tab3['true S_C'] < S_MIN).sum()} of {N_SEEDS}")
""")
nb.md("## Exercise 4 – two objectives: yield against residence time (ParEGO-type BO)")
nb.code(r"""
B2 = np.array([[1.0, 40.0], [320.0, 370.0]])
def objectives(x):   # both to be minimised: -yield, tau
    return np.array([-truth.yield_C(x[0], x[1], 1.2), x[0]])
def nondominated(Y):
    keep = np.ones(len(Y), bool)
    for i in range(len(Y)):
        keep[i] = not np.any(np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1))
    return keep
def parego(seed=0, budget=30, n_init=6):
    rng = np.random.default_rng(seed)
    U = qmc.LatinHypercube(d=2, seed=seed).random(n_init); Y = np.array([objectives(to_nat(u, B2)) for u in U])
    gp = make_gp(2, seed)
    while len(Y) < budget:
        lam = rng.random(); w = np.array([lam, 1 - lam])
        Yn = (Y - Y.min(0)) / (Y.max(0) - Y.min(0) + 1e-12)
        s = np.max(w * Yn, axis=1) + 0.05 * (Yn @ w)          # augmented Chebyshev scalarisation
        gp.fit(U, -s); best = gp.predict(U).max()
        u = maximise(lambda v: expected_improvement(*gp.predict(v, return_std=True), best), 2, rng)
        U = np.vstack([U, u]); Y = np.vstack([Y, objectives(to_nat(u, B2))])
    return to_nat(U, B2), Y
Xp, Yp = parego(0)
nd = nondominated(Yp)
print(f"{nd.sum()} non-dominated points out of {len(Yp)} evaluations")
front = []
for eps in np.linspace(1, 40, 40):
    r = minimize(lambda v: -truth.yield_C(v[0], v[1], 1.2), [min(eps, 5), 340], bounds=[(1, eps), (320, 370)], method="SLSQP")
    front.append([r.x[0], -r.fun])
front = np.array(front)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot(front[:, 0], front[:, 1], "k-", lw=1, label=r"true front ($\varepsilon$-constraint, Ch. 5)")
ax.plot(Yp[~nd, 1], -Yp[~nd, 0], "o", color="0.7", ms=4, label="BO evaluations")
o = np.argsort(Yp[nd, 1]); ax.plot(Yp[nd, 1][o], -Yp[nd, 0][o], "C3o-", ms=5, label="non-dominated BO points")
ax.set_xlabel(r"residence time $\tau$ [min]"); ax.set_ylabel("yield of C"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "parego.pdf"); plt.show()
gap = [front[:, 1][np.argmin(np.abs(front[:, 0] - t))] - y for t, y in zip(Yp[nd, 1], -Yp[nd, 0])]
print("yield shortfall of the BO front points w.r.t. the true front: max", np.round(max(gap), 4), " median", np.round(np.median(gap), 4))
""")
nb.md("## Exercise 6 – BO with integer variables: tray number and feed stage of the BTX column")
nb.code(r"""
prob = BTXProblem(); F_, z_ = prob.F, prob.z
cand = np.array([(N, NF) for N in range(20, 61) for NF in range(4, N - 3)], float)
Uc = (cand - cand.min(0)) / (cand.max(0) - cand.min(0))
cache = {}
def tac(N, NF):
    key = (int(N), int(NF))
    if key not in cache: cache[key] = prob.evaluate(int(N), int(NF), F_, z_, 1)["TAC"] / 1e3
    return cache[key]
def discrete_bo(seed, budget=30, n_init=8):
    rng = np.random.default_rng(seed)
    idx = list(rng.choice(len(cand), n_init, replace=False)); vals = [tac(*cand[i]) for i in idx]
    gp = make_gp(2, seed)
    while len(idx) < budget:
        v = np.array(vals); ok = np.isfinite(v)
        yv = -np.where(ok, v, v[ok].max() + 0.2 * (v[ok].max() - v[ok].min()))   # failures: worse than the worst feasible
        gp.fit(Uc[idx], yv); best = gp.predict(Uc[idx]).max()
        mu, sd = gp.predict(Uc, return_std=True); ei = expected_improvement(mu, sd, best); ei[idx] = -1
        i = int(np.argmax(ei)); idx.append(i); vals.append(tac(*cand[i]))
    v = np.array(vals); k = int(np.nanargmin(np.where(np.isfinite(v), v, np.nan)))
    return cand[idx[k]], v[k], int((~np.isfinite(v)).sum())
res6 = [discrete_bo(s) for s in range(5)]
for (N, NF), t, nf in res6:
    print(f"best found: N = {N:.0f}, NF = {NF:.0f}, TAC = {t:.1f} k$/yr, failed simulations: {nf}")
print(f"distinct designs simulated in total: {len(cache)}")
""")
nb.write()
