from nbtools import Notebook

nb = Notebook("ch13_simulator_optimization", "ch09")
nb.md(r"""
# Chapter 13 – Simulator-Based Optimisation: Distillation Superstructures

Separation of a benzene–toluene–p-xylene (BTX) mixture, 10 000 kg/h, one third of each by mass,
into three products of at least 99.5 % purity.

By default the notebook uses the Python column models of `designopt.column`
(a DSTWU-like shortcut and a RadFrac-like equilibrium-stage model). Set `USE_ASPEN = True`
to run the same optimisation against Aspen Plus on Windows (see Appendix B).

1. Shortcut design (Fenske–Underwood–Gilliland–Kirkbride)
2. Rigorous column: effect of the number of stages and the feed stage
3. Optimal number of stages and feed stage: enumeration, pattern search and Optuna
4. Structure selection: direct versus indirect sequence
5. Simultaneous structure and column optimisation
6. Offline data and a surrogate model
""")
nb.setup("import time, warnings\nimport optuna\n"
         "from designopt.column import BTXProblem, shortcut, gilliland_R, ALPHA, COMPONENTS\n"
         "from designopt.metaheuristics import pattern_search\n"
         "optuna.logging.set_verbosity(optuna.logging.WARNING)\n"
         "USE_ASPEN = False\n", single_thread=True)
nb.md(r"""
## 1. Shortcut design

Two possible first splits: benzene | toluene + xylene (direct) or benzene + toluene | xylene
(indirect). Specification: 99.8 mol % of the light group in the distillate and of the heavy group
in the bottoms, so that the final products exceed 99.5 %.
""")
nb.code(r"""
prob = BTXProblem()
print(f"feed: {prob.F:.2f} kmol/h, mole fractions {dict(zip(COMPONENTS, prob.z.round(4)))}")
rows = {}
for name, n_light in [("B | TX", 1), ("BT | X", 2)]:
    s = shortcut(ALPHA, prob.z, prob.F, n_light, purity=prob.purity)
    rows[name] = s
pd.DataFrame(rows).T.astype(float).round(2)
""")
nb.md(r"""
## 2. The rigorous column: number of stages and feed stage

Column B | TX. For each design the reflux ratio is adjusted (a *design spec*) until the
distillate purity is met. Too few stages make the specification infeasible.
""")
nb.code(r"""
F, z = prob.F, prob.z
sc = shortcut(ALPHA, z, F, 1, purity=prob.purity)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
for N in [20, 30, 45]:
    NFs = np.arange(4, N - 2, 2 if N > 30 else 1)
    Q = np.array([prob.evaluate(N, nf, F, z, 1).get("Q_reb", np.nan) for nf in NFs])
    l, = axs[0].plot(NFs, Q, ".-", label=f"N = {N}")
    fail = ~np.isfinite(Q)                       # specification not reached: failed simulation
    axs[0].plot(NFs[fail], np.full(fail.sum(), 150.0), "x", color=l.get_color(), ms=5)
    k = np.nanargmin(Q); axs[0].plot(NFs[k], Q[k], "*", color=l.get_color(), ms=11, mec="k", mew=0.5)
    print(f"N = {N}: best feed stage {NFs[k]}, Q_reb = {Q[k]:.0f} kW, failed feed stages: {NFs[fail].tolist()}")
axs[0].plot([], [], "kx", ms=5, label="no convergence /\nspec not met")
axs[0].plot([], [], "k*", ms=9, label="best feed stage")
axs[0].set_xlabel("feed stage"); axs[0].set_ylabel("reboiler duty [kW]"); axs[0].set_ylim(0, 4000); axs[0].legend(fontsize=7)
Ns = np.arange(12, 71, 2); R_rig = []
for N in Ns:
    best = min((prob.evaluate(N, nf, F, z, 1)["R"], nf) for nf in range(max(3, int(0.35 * N)), int(0.65 * N) + 1, max(1, N // 15)))
    R_rig.append(best[0])
axs[1].plot(Ns, R_rig, "o-", ms=3, label="rigorous (best feed stage)")
axs[1].plot(Ns, [gilliland_R(N, sc["Nmin"], sc["Rmin"]) for N in Ns], "--", label="Gilliland (shortcut)")
axs[1].axhline(sc["Rmin"], color="grey", ls=":", label="$R_{min}$ (Underwood)")
axs[1].set_xlabel("number of stages N"); axs[1].set_ylabel("reflux ratio R"); axs[1].set_ylim(0, 6); axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "stages_feed.pdf"); plt.show()
print("smallest feasible N in the scan:", Ns[np.isfinite(R_rig)][0])
""")
nb.md(r"""
## 3. Optimal number of stages and feed stage

Objective: total annual cost (TAC) = annualised capital + utilities. Infeasible designs return
$+\infty$ (extreme barrier). The cost of one evaluation is the cost of one simulation run.
""")
nb.code(r"""
def tac_direct(N, NF):
    return prob.evaluate(N, NF, F, z, 1)["TAC"] / 1e3          # k$/yr

# (a) enumeration over a coarse grid, as with a Sensitivity block or a MATLAB/Python loop
t0 = time.time(); prob.n_evals = 0
grid = []
for N in range(16, 71, 3):
    for NF in range(max(3, int(0.3 * N)), int(0.7 * N) + 1, 2):
        grid.append([N, NF, tac_direct(N, NF)])
grid = pd.DataFrame(grid, columns=["N", "NF", "TAC"])
g_best = grid.loc[grid.TAC.idxmin()]
print(f"enumeration: N = {g_best.N:.0f}, NF = {g_best.NF:.0f}, TAC = {g_best.TAC:.1f} k$/yr, "
      f"{prob.n_evals} simulations, {time.time() - t0:.0f} s")
""")
nb.code(r"""
# (b) pattern search on the integer mesh (NOMAD-like)
prob.n_evals = 0
def f_int(v):
    N, NF = int(round(v[0])), int(round(v[1]))
    return tac_direct(N, NF)
ps = pattern_search(f_int, x0=[30, 15], bounds=[(10, 80), (2, 70)], delta0=8 / 70, delta_min=0.9 / 70)
print(f"pattern search: N = {ps['x'][0]:.0f}, NF = {ps['x'][1]:.0f}, TAC = {ps['f']:.1f} k$/yr, {prob.n_evals} simulations")

# (c) Optuna (TPE sampler), integer variables; the feed stage is given as a fraction of N
prob.n_evals = 0
def objective(trial):
    N = trial.suggest_int("N", 10, 80)
    NF = trial.suggest_int("NF", 2, 70)
    if NF > N - 1:
        return float("inf")
    return tac_direct(N, NF)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    study.optimize(objective, n_trials=80)
print(f"Optuna TPE: N = {study.best_params['N']}, NF = {study.best_params['NF']}, "
      f"TAC = {study.best_value:.1f} k$/yr, {prob.n_evals} simulations")
""")
nb.code(r"""
# capital-energy trade-off: best design for each N
best_N = grid.loc[grid.groupby("N").TAC.idxmin()]
best_N = best_N[best_N.N >= 19]          # N = 16 is so close to N_min that it dwarfs the rest
parts = [prob.evaluate(int(r.N), int(r.NF), F, z, 1) for r in best_N.itertuples()]
cap = np.array([p["capital"] for p in parts]) / 1e3; util = np.array([p["utilities"] for p in parts]) / 1e3
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
axs[0].plot(best_N.N, cap, "s-", ms=3, label="capital"); axs[0].plot(best_N.N, util, "^-", ms=3, label="utilities")
axs[0].plot(best_N.N, cap + util, "o-", ms=3, label="TAC"); axs[0].set_xlabel("N"); axs[0].set_ylabel("k$/yr"); axs[0].legend(fontsize=8)
sc_ = axs[1].scatter(cap, util, c=best_N.N, cmap="viridis", s=15); plt.colorbar(sc_, ax=axs[1], label="N")
axs[1].set_xlabel("annualised capital [k$/yr]"); axs[1].set_ylabel("utilities [k$/yr]")
fig.tight_layout(); fig.savefig(FIG / "tac_tradeoff.pdf"); plt.show()
""")
nb.md(r"""
## 4. Structure selection: direct versus indirect sequence

For three products there are two sequences of simple columns. Each column is optimised
separately (enumeration over N with the best feed stage); the second column is fed with the
bottoms (direct) or distillate (indirect) of the first.
""")
nb.code(r"""
def optimise_column(Fc, zc, n_light, N_range=range(14, 81, 3)):
    best = None
    for N in N_range:
        for NF in range(max(3, int(0.25 * N)), int(0.75 * N) + 1, max(1, N // 8)):
            r = prob.evaluate(N, NF, Fc, zc, n_light)
            if best is None or r["TAC"] < best[2]["TAC"]:
                best = (N, NF, r)
    return best

def sequence(kind):
    if kind == "direct":                                       # B | TX, then T | X
        c1 = optimise_column(F, z, 1)
        r1 = c1[2]; zc = np.clip(r1["xB"], 0, None); zc /= zc.sum()
        c2 = optimise_column(r1["B"], zc, 2)                   # light group: B (traces) + T
    else:                                                      # BT | X, then B | T
        c1 = optimise_column(F, z, 2)
        r1 = c1[2]; zc = np.clip(r1["xD"], 0, None); zc /= zc.sum()
        c2 = optimise_column(r1["D"], zc, 1)
    return c1, c2

results = {}
for kind in ["direct", "indirect"]:
    prob.n_evals = 0
    c1, c2 = sequence(kind)
    results[kind] = {"N1": c1[0], "NF1": c1[1], "R1": c1[2]["R"], "Q1 [kW]": c1[2]["Q_reb"],
                     "N2": c2[0], "NF2": c2[1], "R2": c2[2]["R"], "Q2 [kW]": c2[2]["Q_reb"],
                     "TAC [k$/yr]": (c1[2]["TAC"] + c2[2]["TAC"]) / 1e3, "simulations": prob.n_evals}
seq = pd.DataFrame(results).T
seq.astype(float).round(2)
""")
nb.md(r"""
## 5. Simultaneous structure and column optimisation

One study with a categorical variable for the structure and integer variables for both columns.
""")
nb.code(r"""
prob.n_evals = 0
def objective_struct(trial):
    kind = trial.suggest_categorical("structure", ["direct", "indirect"])
    N1, N2 = trial.suggest_int("N1", 14, 80), trial.suggest_int("N2", 14, 80)
    f1, f2 = trial.suggest_float("feed1", 0.25, 0.75), trial.suggest_float("feed2", 0.25, 0.75)
    NF1, NF2 = max(2, round(f1 * N1)), max(2, round(f2 * N2))
    nl1 = 1 if kind == "direct" else 2
    r1 = prob.evaluate(N1, NF1, F, z, nl1)
    if not np.isfinite(r1["TAC"]):
        return float("inf")
    Fc, zc = (r1["B"], r1["xB"]) if kind == "direct" else (r1["D"], r1["xD"])
    zc = np.clip(zc, 0, None); zc /= zc.sum()
    r2 = prob.evaluate(N2, NF2, Fc, zc, 2 if kind == "direct" else 1)
    return (r1["TAC"] + r2["TAC"]) / 1e3
study2 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    study2.optimize(objective_struct, n_trials=150)
print("best:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in study2.best_params.items()},
      f" TAC = {study2.best_value:.1f} k$/yr, {prob.n_evals} simulations")
trials = study2.trials_dataframe()
print(trials.groupby("params_structure").value.apply(lambda v: v[np.isfinite(v)].min()).round(1))
""")
nb.md(r"""
## 6. Offline data and a surrogate model

Students without Aspen can work from a table of simulation results. Here the table is produced
by the Python model and saved as CSV; the same columns can be exported from Aspen Plus
(Sensitivity block or the Python link). A Gaussian-process surrogate (Chapter 11) fitted to
40 Latin-hypercube designs is then optimised instead of the simulator.
""")
nb.code(r"""
from pathlib import Path
from scipy.stats import qmc
from designopt.bayesopt import make_gp
DATA = Path("..") / "data"; DATA.mkdir(exist_ok=True)
sampler = qmc.LatinHypercube(d=2, seed=0)
U = sampler.random(40)
rows = []
for u in U:
    N = int(round(16 + u[0] * (70 - 16))); NF = int(round(0.3 * N + u[1] * 0.4 * N))
    r = prob.evaluate(N, NF, F, z, 1)
    rows.append({"N": N, "NF": NF, "R": r["R"], "Q_reb_kW": r.get("Q_reb", np.nan), "TAC_k$": r["TAC"] / 1e3})
offline = pd.DataFrame(rows); offline.to_csv(DATA / "ch09_btx_column1.csv", index=False)
print(f"saved {len(offline)} runs to data/ch09_btx_column1.csv; infeasible: {np.isinf(offline['TAC_k$']).sum()}")
ok = np.isfinite(offline["TAC_k$"])
X = offline.loc[ok, ["N", "NF"]].values.astype(float); y = np.log(offline.loc[ok, "TAC_k$"].values)
lo, hi = np.array([16, 4]), np.array([70, 49])
gp = make_gp(2).fit((X - lo) / (hi - lo), y)
cand = np.array([[N, NF] for N in range(16, 71) for NF in range(max(3, int(0.3 * N)), int(0.7 * N) + 1)], float)
pred = np.exp(gp.predict((cand - lo) / (hi - lo)))
Ns, NFs = cand[np.argmin(pred)].astype(int)
true = prob.evaluate(Ns, NFs, F, z, 1)["TAC"] / 1e3
print(f"surrogate optimum: N = {Ns}, NF = {NFs}, predicted TAC = {pred.min():.1f}, simulated TAC = {true:.1f} k$/yr")
""")
nb.md(r"""
## Using Aspen Plus instead of the Python model

```python
from designopt.aspen import AspenSession, AspenColumn
from designopt.column import column_cost
session = AspenSession("btx_direct.bkp", visible=False)
col1 = AspenColumn(session, block="B1", feed_stream="F", cost=column_cost)
col1.evaluate(N=35, NF=17)      # same keys as BTXProblem.evaluate
session.close()                 # always release Aspen (memory!)
```

## Exercises
1. Repeat Section 3 with a steam price twice as high. How do the optimal N and R change?
2. Change the purity to 99.9 %. Which sequence is optimal now?
3. Add a third structure for the four-component problem of the slides (ethylene, propane,
   cyclobutane, n-pentane): how many sequences of simple columns exist?
4. Run the pattern search from five different starting points. Does it always find the same design?
""")
nb.write()
