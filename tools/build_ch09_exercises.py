from nbtools import Notebook

nb = Notebook("ch13_exercises", "ch09")
nb.md(r"""
# Chapter 13 – Illustrations and solutions of the exercises

Companion to `ch13_simulator_optimization.ipynb`. It uses the Python column model of
`designopt.column`; every call of `prob.evaluate` stands for one simulator run.
Run time: about 8 minutes.

1. Composition profile of the optimal column B | TX
2. TAC landscape over the number of stages and the feed stage
3. Capital and energy cost of the two sequences
4. Solutions of the exercises
""")
nb.setup("import time, warnings\n"
         "import designopt.column as colmod\n"
         "from designopt.column import BTXProblem, shortcut, rigorous, ALPHA, COMPONENTS\n"
         "from designopt.metaheuristics import pattern_search\n"
         "from designopt.bayesopt import make_gp, expected_improvement\n", single_thread=True)

nb.md("## 1. Composition profile of the optimal column B | TX (N = 37, NF = 21)")
nb.code(r"""
prob = BTXProblem(); F, z = prob.F, prob.z
R, x = rigorous(ALPHA, z, F, 37, 21, 1, prob.purity)
print(f"R = {R:.3f}; distillate {x[0].round(4)}; bottoms {x[-1].round(4)}")
st = np.arange(1, 38)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for i, c in enumerate(COMPONENTS):
    ax.plot(x[:, i], st, "o-", ms=2.5, label=c)
ax.axhline(21, color="grey", ls="--", lw=0.8); ax.text(0.72, 23.0, "feed stage 21", fontsize=8, color="grey")
ax.invert_yaxis(); ax.set_xlabel("liquid mole fraction"); ax.set_ylabel("stage (1 = condenser)")
ax.legend(fontsize=8, loc="center right"); fig.tight_layout(); fig.savefig(FIG / "column_profile.pdf"); plt.show()
""")

nb.md("## 2. TAC landscape")
nb.code(r"""
t0 = time.time(); prob.n_evals = 0
land = []
for N in range(16, 71, 3):
    for NF in range(max(3, int(0.25 * N)), int(0.8 * N) + 1, 2):
        land.append([N, NF, prob.evaluate(N, NF, F, z, 1)["TAC"] / 1e3])
land = pd.DataFrame(land, columns=["N", "NF", "TAC"])
print(f"{prob.n_evals} simulations, {time.time() - t0:.0f} s; infeasible: {np.isinf(land.TAC).sum()}")
b = land.loc[land.TAC.idxmin()]; print("best on this grid:", b.to_dict())
from matplotlib.colors import BoundaryNorm
fig, ax = plt.subplots(figsize=(5.6, 3.8))
fe = land[np.isfinite(land.TAC)]
levels = [455, 460, 470, 480, 500, 525, 550, 600, 700, 800, 1000, 5000]
cmap = plt.get_cmap("viridis_r", len(levels) - 1)
sc = ax.scatter(fe.N, fe.NF, c=fe.TAC, cmap=cmap, norm=BoundaryNorm(levels, cmap.N), marker="s", s=22)
cb = plt.colorbar(sc, ax=ax, label="TAC [k$/yr]"); cb.set_ticks(levels[:-1])
inf_pts = land[np.isinf(land.TAC)]
ax.plot(inf_pts.N, inf_pts.NF, "x", color="0.6", ms=3, label="infeasible (simulation fails)")
ax.plot(b.N, b.NF, "r*", ms=12, label="optimum")
ax.set_xlabel("number of stages N"); ax.set_ylabel("feed stage $N_F$"); ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "tac_landscape.pdf"); plt.show()
""")

nb.md("## 3. Capital and energy cost of the two sequences (designs of the main notebook)")
nb.code(r"""
def chain(kind, d1, d2, prob=prob):
    nl1 = 1 if kind == "direct" else 2
    r1 = prob.evaluate(*d1, F, z, nl1)
    Fc, zc = (r1["B"], r1["xB"]) if kind == "direct" else (r1["D"], r1["xD"])
    zc = np.clip(zc, 0, None); zc = zc / zc.sum()
    r2 = prob.evaluate(*d2, Fc, zc, 2 if kind == "direct" else 1)
    return r1, r2
parts = {"direct": chain("direct", (38, 21), (38, 21)), "indirect": chain("indirect", (32, 20), (35, 20))}
rows = []
for kind, (r1, r2) in parts.items():
    for k, r in enumerate((r1, r2), 1):
        rows.append([kind, k, r["V"], r["Q_reb"], r["capital"] / 1e3, r["utilities"] / 1e3])
cost = pd.DataFrame(rows, columns=["sequence", "column", "V [kmol/h]", "Q_reb [kW]", "capital", "utilities"])
display(cost.round(1)); print(cost.groupby("sequence")[["capital", "utilities"]].sum().round(1))
fig, ax = plt.subplots(figsize=(5, 3.2)); xpos = 0
for kind in ["direct", "indirect"]:
    c = cost[cost.sequence == kind]; bottom = 0
    for (_, r), hatch in zip(c.iterrows(), ["", "//"]):
        ax.bar(xpos - 0.18, r.capital, 0.34, bottom=bottom, color="C0", hatch=hatch, edgecolor="k", lw=0.5)
        bottom += r.capital
    bottom = 0
    for (_, r), hatch in zip(c.iterrows(), ["", "//"]):
        ax.bar(xpos + 0.18, r.utilities, 0.34, bottom=bottom, color="C1", hatch=hatch, edgecolor="k", lw=0.5)
        bottom += r.utilities
    xpos += 1
ax.set_xticks([0, 1]); ax.set_xticklabels(["direct", "indirect"]); ax.set_ylabel("k$/yr")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="C0", label="capital"), Patch(color="C1", label="utilities"),
                   Patch(facecolor="w", edgecolor="k", label="column 1"),
                   Patch(facecolor="w", edgecolor="k", hatch="//", label="column 2")], fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "sequence_costs.pdf"); plt.show()
""")

nb.md("""
---
# Solutions of the exercises

## Exercise 1 – shortcut design of column B | TX by hand
""")
nb.code(r"""
D = F * z[0]; B = F - D
d_hk = 0.002 * D; b_lk = 0.002 * B; d_lk = F * z[0] - b_lk; b_hk = F * z[1] - d_hk
a = ALPHA[0] / ALPHA[1]
Nmin = np.log(d_lk / d_hk * b_hk / b_lk) / np.log(a)
from scipy.optimize import brentq
theta = brentq(lambda t: np.sum(ALPHA * z / (ALPHA - t)), ALPHA[1] + 1e-9, ALPHA[0] - 1e-9)
xD = np.array([d_lk, d_hk, 0.0]) / D
Rmin = np.sum(ALPHA * xD / (ALPHA - theta)) - 1
print(f"D = {D:.2f}, B = {B:.2f} kmol/h; d_LK = {d_lk:.2f}, d_HK = {d_hk:.3f}, b_LK = {b_lk:.3f}, b_HK = {b_hk:.2f}")
print(f"alpha_LK,HK = {a:.3f}, Nmin = {Nmin:.2f}, theta = {theta:.4f}, Rmin = {Rmin:.3f}")
print("library shortcut:", {k: round(float(v), 3) for k, v in shortcut(ALPHA, z, F, 1).items()})
""")

nb.md("## Exercise 2 – doubled steam price")
nb.code(r"""
def enumerate_column(prob, N_range=range(16, 111, 3)):
    best = None
    for N in N_range:
        for NF in range(max(3, int(0.3 * N)), int(0.7 * N) + 1, 2):
            r = prob.evaluate(N, NF, F, z, 1)
            if best is None or r["TAC"] < best[2]["TAC"]:
                best = (N, NF, r)
    return best
steam0 = colmod.STEAM
for factor in (1.0, 2.0):
    colmod.STEAM = steam0 * factor
    N_, NF_, r_ = enumerate_column(prob)
    print(f"steam x{factor:.0f}: N = {N_}, NF = {NF_}, R = {r_['R']:.3f}, Q_reb = {r_['Q_reb']:.0f} kW, "
          f"capital {r_['capital'] / 1e3:.1f}, utilities {r_['utilities'] / 1e3:.1f}, TAC {r_['TAC'] / 1e3:.1f} k$/yr")
colmod.STEAM = steam0
""")

nb.md("## Exercise 3 – tighter purity: which sequence?")
nb.code(r"""
def optimise_column(prob, Fc, zc, n_light, N_range=range(17, 90, 4)):
    best = None
    for N in N_range:
        for NF in range(max(3, int(0.25 * N)), int(0.75 * N) + 1, max(1, N // 8)):
            r = prob.evaluate(N, NF, Fc, zc, n_light)
            if best is None or r["TAC"] < best[2]["TAC"]:
                best = (N, NF, r)
    return best
def sequence(prob, kind):
    if kind == "direct":
        c1 = optimise_column(prob, F, z, 1); r1 = c1[2]
        zc = np.clip(r1["xB"], 0, None); zc /= zc.sum(); c2 = optimise_column(prob, r1["B"], zc, 2)
    else:
        c1 = optimise_column(prob, F, z, 2); r1 = c1[2]
        zc = np.clip(r1["xD"], 0, None); zc /= zc.sum(); c2 = optimise_column(prob, r1["D"], zc, 1)
    return c1, c2
t0 = time.time()
for purity in (0.9995,):
    p2 = BTXProblem(purity=purity)
    for kind in ("direct", "indirect"):
        c1, c2 = sequence(p2, kind)
        print(f"purity {purity}: {kind:8s} N1 = {c1[0]}, R1 = {c1[2]['R']:.2f}, N2 = {c2[0]}, R2 = {c2[2]['R']:.2f}, "
              f"TAC = {(c1[2]['TAC'] + c2[2]['TAC']) / 1e3:.1f} k$/yr")
print(f"{time.time() - t0:.0f} s")
""")

nb.md("## Exercise 5 – pattern search from five starting points")
nb.code(r"""
starts = [(20, 8), (30, 15), (50, 20), (65, 45), (45, 35)]
rows = []
for x0 in starts:
    prob.n_evals = 0
    f_int = lambda v: prob.evaluate(int(round(v[0])), int(round(v[1])), F, z, 1)["TAC"] / 1e3
    ps = pattern_search(f_int, x0=list(x0), bounds=[(10, 80), (2, 70)], delta0=8 / 70, delta_min=0.9 / 70)
    rows.append([x0, int(round(ps["x"][0])), int(round(ps["x"][1])), ps["f"], prob.n_evals])
display(pd.DataFrame(rows, columns=["start", "N", "NF", "TAC", "simulations"]).round(1))
""")

nb.md("## Exercise 6 – refining the surrogate with ten Bayesian-optimisation steps")
nb.code(r"""
from pathlib import Path
off = pd.read_csv(Path("..") / "data" / "ch09_btx_column1.csv")
off = off[np.isfinite(off["TAC_k$"])]
Xd = off[["N", "NF"]].values.astype(float); yd = np.log(off["TAC_k$"].values)
lo, hi = np.array([16, 4]), np.array([70, 49])
cand = np.array([[N, NF] for N in range(16, 71) for NF in range(max(3, int(0.3 * N)), int(0.7 * N) + 1)], float)
hist, tried = [], []                               # tried: infeasible designs, too
for it in range(10):
    gp = make_gp(2).fit((Xd - lo) / (hi - lo), yd)
    mu, sd = gp.predict((cand - lo) / (hi - lo), return_std=True)
    ei = expected_improvement(-mu, sd, -yd.min())        # EI is written for maximisation
    for xs in list(Xd) + tried:                     # do not re-propose evaluated designs
        ei[np.all(cand == xs, axis=1)] = -1
    xn = cand[np.argmax(ei)]
    tac = prob.evaluate(int(xn[0]), int(xn[1]), F, z, 1)["TAC"] / 1e3
    tried.append(xn)
    if np.isfinite(tac):
        Xd = np.vstack([Xd, xn]); yd = np.append(yd, np.log(tac))
    hist.append([it + 1, int(xn[0]), int(xn[1]), tac, np.exp(yd.min())])
display(pd.DataFrame(hist, columns=["step", "N", "NF", "TAC", "best so far"]).round(1))
gp = make_gp(2).fit((Xd - lo) / (hi - lo), yd)
pred = np.exp(gp.predict((cand - lo) / (hi - lo))); Nb, NFb = cand[np.argmin(pred)].astype(int)
print(f"refined surrogate optimum: N = {Nb}, NF = {NFb}, predicted {pred.min():.1f}, "
      f"simulated {prob.evaluate(Nb, NFb, F, z, 1)['TAC'] / 1e3:.1f} k$/yr")
""")
nb.write()
