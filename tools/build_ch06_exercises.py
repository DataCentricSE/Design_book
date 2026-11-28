from nbtools import Notebook

nb = Notebook("ch06_exercises", "ch06")
nb.md(r"""
# Mixed-integer programming – illustrations and solutions of the exercises

Companion to `ch06_milp.ipynb`.
""")
nb.setup("from scipy.optimize import linprog, milp, LinearConstraint, Bounds\n")
nb.md("## 1. Integer lattice, LP relaxation and the first branching")
nb.code(r"""
c = np.array([5.0, 8.0]); A = np.array([[1.0, 1.0], [5.0, 9.0]]); b = np.array([6.0, 45.0])
fig, ax = plt.subplots(figsize=(7.4, 3.8))
X1, X2 = np.meshgrid(np.linspace(0, 7, 400), np.linspace(0, 6, 400))
ax.contourf(X1, X2, (X1 + X2 <= 6) & (5 * X1 + 9 * X2 <= 45), levels=[0.5, 1], colors=["#d6eaf8"])
x = np.linspace(0, 7, 10)
ax.plot(x, 6 - x, "C0", lw=1); ax.plot(x, (45 - 5 * x) / 9, "C1", lw=1)
P = np.array([(i, j) for i in range(8) for j in range(7)])
feas = (P @ A.T <= b + 1e-9).all(axis=1)
ax.plot(*P[feas].T, "ko", ms=4, label="feasible integer points"); ax.plot(*P[~feas].T, "o", mfc="none", mec="0.6", ms=4)
ax.axvspan(2, 3, color="0.85", alpha=0.7, label="cut away by $x_1\\leq2$ | $x_1\\geq3$")
for z in [40, 41.25]:
    ax.plot(x, (z - 5 * x) / 8, "C3", lw=0.8, ls="-" if z == 40 else ":")
ax.plot(2.25, 3.75, "C3s", ms=8, label="LP relaxation (2.25, 3.75), 41.25")
ax.plot(0, 5, "k*", ms=14, label="integer optimum (0, 5), 40")
ax.plot(2, 4, "x", color="C3", ms=10, mew=2, label="rounded LP point (2, 4): infeasible")
ax.set_xlim(-0.3, 7); ax.set_ylim(-0.3, 6.3); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.tight_layout(); fig.savefig(FIG / "bb_lattice.pdf"); plt.show()
""")
nb.md("## 2. Power-law investment cost and its linear approximations")
nb.code(r"""
u = np.linspace(0, 20, 400)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
bp = np.array([0, 2, 8, 20.0])
for ax, (name, k, a_, b_) in zip(axs, [("R1", 5.5, 7.5, 1.4), ("R2", 4.0, 5.5, 1.0)]):
    ax.plot(u, k * u ** 0.6, "k", label="exact $Ku^{0.6}$")
    ax.plot(u[u > 0], a_ + b_ * u[u > 0], "C0", label=f"fixed + variable: {a_} e + {b_} u")
    ax.plot(0, a_, "o", mfc="white", mec="C0"); ax.plot(0, 0, "C0o")
    ax.plot(bp, k * bp ** 0.6, "C1--o", ms=4, label="3 linear segments")
    ax.set_title(name, fontsize=9); ax.set_xlabel("feed $u$ [kmol/h]")
axs[0].set_ylabel("investment cost [EUR/h]"); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "cost_linearisation.pdf"); plt.show()
""")

nb.md("""
---
# Solutions of the exercises

## Exercise 1 – branching order
""")
nb.code(r"""
def bb(order, verbose=False):
    nodes = []
    def rec(lb, ub, best, depth):
        r = linprog(-c, A_ub=A, b_ub=b, bounds=list(zip(lb, ub)), method="highs")
        if r.status != 0:
            nodes.append((depth, lb, ub, "infeasible", None)); return best
        z, xv = -r.fun, r.x
        if z <= best[0] + 1e-9:
            nodes.append((depth, lb, ub, f"pruned, bound {z:.2f}", xv)); return best
        frac = [i for i in order if abs(xv[i] - round(xv[i])) > 1e-6]
        if not frac:
            nodes.append((depth, lb, ub, f"integer, {z:.2f}", xv)); return (z, xv)
        i = frac[0]; nodes.append((depth, lb, ub, f"branch on x{i+1}, bound {z:.2f}", xv))
        ub2 = ub.copy(); ub2[i] = np.floor(xv[i]); best = rec(lb, ub2, best, depth + 1)
        lb2 = lb.copy(); lb2[i] = np.ceil(xv[i]); best = rec(lb2, ub, best, depth + 1)
        return best
    best = rec(np.zeros(2), np.full(2, np.inf), (-np.inf, None), 0)
    if verbose:
        for d, lb, ub, msg, xv in nodes:
            print("  " * d + f"x1 in [{lb[0]:.0f},{ub[0]:.0f}], x2 in [{lb[1]:.0f},{ub[1]:.0f}]: "
                  f"x = {None if xv is None else xv.round(3) + 0.0} -> {msg}")
    return best, len(nodes)

for order in ([0, 1], [1, 0]):
    print(f"--- branch first on x{order[0]+1}")
    (z, xv), n = bb(order, verbose=True)
    print(f"optimum {xv.round(3) + 0.0}, {z:.0f}, nodes solved: {n}\n")
""")
nb.md("## Exercise 2 – knapsack with item values")
nb.code(r"""
w = np.array([3.5, 2.5, 1.5, 4, 2, 4.5, 1, 2, 1.5, 2, 5, 1.5, 2])
v = np.array([8, 3, 2, 9, 2, 6, 3, 2, 1, 5, 10, 1, 4.0])     # usefulness scores (assumed)
n = len(w); idx = lambda k: k - 1; nv = n + 2; ya, yb = n, n + 1
def knapsack(values, logic=True):
    rows, lo, hi = [], [], []
    def con(coefs, l=-np.inf, u=np.inf):
        row = np.zeros(nv)
        for k, val in coefs.items(): row[k] = val
        rows.append(row); lo.append(l); hi.append(u)
    con({i: w[i] for i in range(n)}, u=19)
    con({ya: 1, idx(12): -1}, u=0); con({ya: 1, idx(8): -1}, u=0)
    con({yb: 1, idx(6): -1}, u=0); con({yb: 1, idx(7): -1}, u=0)
    if logic:
        con({idx(9): 1, ya: 1}, l=1); con({idx(2): 1, yb: 1}, l=1); con({idx(3): 1, idx(5): 1}, l=1)
    r = milp(-np.r_[values, 0, 0], constraints=LinearConstraint(np.array(rows), lo, hi),
             integrality=np.ones(nv), bounds=Bounds(0, 1))
    return [i + 1 for i in range(n) if r.x[i] > 0.5], -r.fun
for logic in (False, True):
    ch, val = knapsack(v, logic)
    print(f"logic={logic}: items {ch}, value {val:.0f}, weight {w[np.array(ch) - 1].sum()} kg")
print("value per kg:", dict(zip(range(1, 14), (v / w).round(2))))
""")
nb.md("## Exercise 3 – when are both reactors built?")
nb.code(r"""
def reactors(P, M=20.0):
    cost = np.array([6.4, 6.0, 7.5, 5.5])
    Am = np.array([[0.8, 0.67, 0, 0], [1, 0, -M, 0], [0, 1, 0, -M], [0, 0, 1, 1]])
    r = milp(cost, constraints=LinearConstraint(Am, [P, -np.inf, -np.inf, 1], [P, 0, 0, np.inf]),
             integrality=[0, 0, 1, 1], bounds=Bounds([0, 0, 0, 0], [np.inf, np.inf, 1, 1]))
    return (r.x, r.fun) if r.status == 0 else (None, np.nan)
Ps = np.linspace(0.5, 29.4, 300); res = [reactors(P) for P in Ps]
struct = np.array([-1 if x is None else int(round(x[2])) + 2 * int(round(x[3])) for x, _ in res])
costs = np.array([f for _, f in res])
labels = {1: "R1 only", 2: "R2 only", 3: "R1 + R2"}
for s in (1, 2, 3):
    m = struct == s
    if m.any(): print(f"{labels[s]:8s}: P from {Ps[m].min():.2f} to {Ps[m].max():.2f} kmol/h")
for P in (10, 16, 16.5, 20, 25):
    x, f = reactors(P); print(f"P = {P:5.1f}: u = {x[:2].round(2) + 0.0}, cost = {f:.2f} EUR/h")
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for s, col in zip((1, 2, 3), ("C0", "C1", "C2")):
    m = struct == s
    ax.plot(Ps[m], costs[m], ".", color=col, ms=3, label=labels[s])
ax.axvline(16, color="0.5", ls=":"); ax.text(16.3, 20, "capacity of R1\n(20 kmol/h A)", fontsize=7)
ax.set_xlabel("required production of B [kmol/h]"); ax.set_ylabel("total cost [EUR/h]")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "reactor_scale.pdf"); plt.show()
""")
nb.md("## Exercise 4 – three linear segments per reactor")
nb.code(r"""
bp = np.array([0, 2, 8, 20.0]); S = len(bp) - 1
def pw_reactors(P=10.0):
    # variables per reactor: w_s (flow in segment s), z_s (segment chosen); cost on each segment is its chord
    K = [5.5, 4.0]; Y = [0.8, 0.67]
    nvar = 2 * 2 * S; cost = np.zeros(nvar); rows, lo, hi = [], [], []
    def vi(r, kind, s): return r * 2 * S + (0 if kind == "w" else S) + s
    for r in range(2):
        f = K[r] * bp ** 0.6
        for s in range(S):
            slope = (f[s + 1] - f[s]) / (bp[s + 1] - bp[s]); icpt = f[s] - slope * bp[s]
            cost[vi(r, "w", s)] = slope + 5.0; cost[vi(r, "z", s)] = icpt
            row = np.zeros(nvar); row[vi(r, "w", s)] = 1; row[vi(r, "z", s)] = -bp[s + 1]; rows.append(row); lo.append(-np.inf); hi.append(0)
            row = np.zeros(nvar); row[vi(r, "w", s)] = 1; row[vi(r, "z", s)] = -bp[s]; rows.append(row); lo.append(0); hi.append(np.inf)
        row = np.zeros(nvar); row[[vi(r, "z", s) for s in range(S)]] = 1; rows.append(row); lo.append(0); hi.append(1)
    row = np.zeros(nvar)
    for r in range(2): row[[vi(r, "w", s) for s in range(S)]] = Y[r]
    rows.append(row); lo.append(P); hi.append(P)
    integ = np.array([1 if (k % (2 * S)) >= S else 0 for k in range(nvar)])
    res = milp(cost, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integ,
               bounds=Bounds(0, [20 if g == 0 else 1 for g in integ]))
    u = [sum(res.x[vi(r, "w", s)] for s in range(S)) for r in range(2)]
    return np.array(u), res.fun
exact = lambda u: sum(k * x ** 0.6 * (x > 1e-9) + 5 * x for k, x in zip([5.5, 4.0], u))
for P in (5, 10, 15):
    u_pw, f_pw = pw_reactors(P); x_lin, f_lin = reactors(P)
    print(f"P={P:2d}: piecewise u={u_pw.round(2) + 0.0} model {f_pw:6.2f} exact {exact(u_pw):6.2f} | "
          f"fixed+var u={x_lin[:2].round(2) + 0.0} model {f_lin:6.2f} exact {exact(x_lin[:2]):6.2f}")
for name, k in [("R1", 5.5), ("R2", 4.0)]:
    uu = np.linspace(0, 20, 2001); err = np.abs(k * uu ** 0.6 - np.interp(uu, bp, k * bp ** 0.6)).max()
    print(f"{name}: max error of the 3-segment approximation = {err:.2f} EUR/h")
""")
nb.md("## Exercise 5 – process network synthesis: dropping the U5 requirement, doubling the feed")
nb.code(r"""
names = ["Fo1", "Fo2", "Fo3", "Fo4", "e1", "e2", "e3", "e4", "e5", "e6", "e7"]
gain = np.array([9.00, 7.60, 8.28, 10.20]); fixed = np.array([50, 50, 50, 200, 150, 190, 210])
def pns(Fin, need_u5=True):
    rows, lo, hi = [], [], []
    def con(coefs, l=-np.inf, u=np.inf):
        row = np.zeros(len(names))
        for k, val in coefs.items(): row[names.index(k)] = val
        rows.append(row); lo.append(l); hi.append(u)
    con({"Fo1": 1, "Fo2": 1, "Fo3": 1, "Fo4": 1}, Fin, Fin)
    for f, e in zip(["Fo1", "Fo2", "Fo3", "Fo4"], ["e4", "e5", "e6", "e7"]): con({f: 1, e: -Fin}, u=0)
    con({"e4": 1, "e5": 1, "e6": 1, "e7": 1}, l=1)
    con({"e4": 1, "e5": 1, "e2": -1}, u=1); con({"e4": 1, "e5": 1, "e2": -2}, l=0)
    con({"e6": 1, "e7": 1, "e3": -1}, u=1); con({"e6": 1, "e7": 1, "e3": -2}, l=0)
    con({"e4": 1, "e5": 1, "e6": 1, "e7": 1, "e1": -1, "e2": -1, "e3": -1}, u=1)
    con({"e4": 1, "e5": 1, "e6": 1, "e7": 1, "e1": -2}, l=0)
    if need_u5: con({"Fo2": 1}, l=10)
    r = milp(-np.r_[gain, -fixed], constraints=LinearConstraint(np.array(rows), lo, hi),
             integrality=np.r_[np.zeros(4), np.ones(7)], bounds=Bounds(0, np.r_[np.full(4, np.inf), np.ones(7)]))
    units = [f"U{k+1}" for k in range(7) if r.x[4 + k] > 0.5]
    return units, r.x[:4].round(1) + 0.0, -r.fun
for Fin, need in [(100, True), (100, False), (200, True), (200, False)]:
    units, F, z = pns(Fin, need)
    print(f"feed {Fin:3d} t, F_o2>=10: {need!s:5s} -> units {units}, flows {F}, profit {z:.0f} EUR")
Fs = np.linspace(20, 250, 231); prof = []; st = []
for F in Fs:
    units, _, z = pns(F, True); prof.append(z); st.append("+".join(units))
prof = np.array(prof)
switch = Fs[np.argmax(np.array(st) != st[0])]
print("structure switches at feed =", switch, "t:", st[0], "->", st[-1])
fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot(Fs, 7.6 * Fs - 150, "C1", label="U5 alone")
ax.plot(Fs, 76 + 10.2 * (Fs - 10) - 410, "C2", label="U1 + U5 + U7 (10 t to U5)")
ax.plot(Fs, prof, "k:", lw=2, label="MILP optimum")
ax.axvline(110, color="0.5", ls=":"); ax.text(113, 200, "switch at 110 t", fontsize=8)
ax.set_xlabel("feed [t]"); ax.set_ylabel("profit [EUR]"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "pns_scale.pdf"); plt.show()
""")
nb.write()
