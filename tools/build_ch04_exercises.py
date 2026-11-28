from nbtools import Notebook

nb = Notebook("ch04_exercises", "ch04")
nb.md(r"""
# Linear programming – illustrations and solutions of the exercises

Companion to `ch04_linear_programming.ipynb`.
1. Simplex path and interior-point central path on the two-variable example
2. Solutions of the exercises
""")
nb.setup("from scipy.optimize import linprog, minimize\n")
nb.md("## 1. Simplex path versus central path")
nb.code(r"""
c = np.array([2.0, 6.0])
A = np.array([[2, 5], [20, 30], [1, 0.5]]); b = np.array([3000, 18000, 700])
# all constraints as G x <= h (including bounds x1 >= 100, 0 <= x2 <= 400)
G = np.vstack([A, [[-1, 0], [0, -1], [0, 1]]]); h = np.concatenate([b, [-100, 0, 400]])
res = linprog(-c, A_ub=G, b_ub=h, bounds=[(None, None)] * 2, method="highs")
print("x* =", res.x, " profit =", -res.fun, " slacks =", (h - G @ res.x).round(2))

def barrier(mu):
    f = lambda x: -c @ x - mu * np.sum(np.log(h - G @ x))
    return minimize(f, x0=[200.0, 100.0], method="Nelder-Mead",
                    options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000)).x
mus = np.logspace(5, -1, 30)
path = np.array([barrier(m) for m in mus])
print("central path, last point:", path[-1].round(2))

simplex_path = np.array([[100, 0], [100, 400], [300, 400]])
x1 = np.linspace(0, 800, 400)
fig, ax = plt.subplots(figsize=(5, 4))
X1, X2 = np.meshgrid(np.linspace(0, 800, 300), np.linspace(0, 600, 300))
feas = np.all([G[i, 0] * X1 + G[i, 1] * X2 <= h[i] for i in range(len(h))], axis=0)
ax.contourf(X1, X2, feas, levels=[0.5, 1], colors=["#d6eaf8"])
ax.plot(simplex_path[:, 0], simplex_path[:, 1], "o-", color="C3", lw=2, label="simplex: vertex to vertex")
ax.plot(path[:, 0], path[:, 1], ".-", color="C2", label=r"interior point: central path ($\mu\to0$)")
ax.plot(*res.x, "k*", ms=13)
ax.annotate("start", (100, 0), (150, 60), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
ax.set_xlim(0, 800); ax.set_ylim(0, 600); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.legend(fontsize=8, loc="upper right"); fig.tight_layout(); fig.savefig(FIG / "simplex_vs_ipm.pdf"); plt.show()
""")

nb.md("""
---
# Solutions of the exercises

## Exercise 1 – range of the profit of A
""")
nb.code(r"""
for cA in [2, 3, 3.9, 4.1, 5, 8, 12.1]:
    r = linprog(-np.array([cA, 6.0]), A_ub=G, b_ub=h, bounds=[(None, None)] * 2, method="highs")
    print(f"profit of A = {cA:5.1f}: x* = {r.x.round(1)}, profit = {-r.fun:.0f}")
""")
nb.md("## Exercise 2 – standard form")
nb.code(r"""
# x1' = x1 - 100 >= 0; slacks s1..s3 for the three resources, s4 for x2 <= 400
As = np.array([[2, 5, 1, 0, 0, 0], [20, 30, 0, 1, 0, 0], [1, 0.5, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1.0]])
bs = np.array([3000 - 200, 18000 - 2000, 700 - 100, 400])
cs = np.array([-2, -6, 0, 0, 0, 0.0])
r = linprog(cs, A_eq=As, b_eq=bs, bounds=[(0, None)] * 6, method="highs")
print("standard form: 6 variables, 4 equations")
print("x1' x2 s1 s2 s3 s4 =", r.x.round(2), " objective =", -r.fun + 200)
""")
nb.md("## Exercise 3 – Bland's rule")
nb.code(r"""
def simplex_max(c, A, b, rule="dantzig"):
    m, n = A.shape
    T = np.zeros((m + 1, n + m + 1)); T[:m, :n] = A; T[:m, n:n + m] = np.eye(m); T[:m, -1] = b; T[m, :n] = -c
    basis = list(range(n, n + m)); log = []
    name = lambda k: f"x{k+1}" if k < n else f"s{k-n+1}"
    while True:
        red = T[m, :-1]
        if rule == "dantzig":
            j = int(np.argmin(red))
            if red[j] >= -1e-12: break
        else:                                         # Bland: smallest index with negative reduced cost
            cand = np.where(red < -1e-12)[0]
            if cand.size == 0: break
            j = int(cand[0])
        col = T[:m, j]; ratios = np.full(m, np.inf); pos = col > 1e-12
        ratios[pos] = T[:m, -1][pos] / col[pos]
        rmin = ratios.min(); ties = np.where(np.isclose(ratios, rmin))[0]
        i = int(min(ties, key=lambda k: basis[k])) if rule == "bland" else int(np.argmin(ratios))
        log.append(f"{name(j)} enters, {name(basis[i])} leaves (Z = {T[m, -1] + (-red[j]) * rmin:.0f})")
        T[i] /= T[i, j]
        for r_ in range(m + 1):
            if r_ != i: T[r_] -= T[r_, j] * T[i]
        basis[i] = j
    x = np.zeros(n + m); x[basis] = T[:m, -1]
    return x[:n], T[m, -1], log
c5 = np.array([2, 1, 3, 1, 2.0]); A5 = np.array([[1, 2, 1, 0, 1], [0, 1, 1, 1, 1], [1, 0, 1, 1, 0.0]]); b5 = np.array([100, 80, 50.0])
for rule in ["dantzig", "bland"]:
    x, Z, log = simplex_max(c5, A5, b5, rule)
    print(rule, "->", x, Z); [print("   ", l) for l in log]
""")
nb.md("## Exercise 4 – product mix with twice as much ingredient B")
nb.code(r"""
need = pd.DataFrame(
    [[1.0, 1.0, 1.0, 0, 0, 0, 0], [1.4, 1.6, 0, 1.0, 0, 0, 0], [2.0, 3.0, 0, 0, 1.0, 0, 0],
     [0.8, 1.0, 0, 0, 0, 1.0, 0], [2.2, 2.6, 0, 0, 0, 0, 1.0]],
    index=["I", "II", "III", "IV", "V"], columns=list("ABCDEFG"))
avail = pd.Series([10, 1.5, 7.5, 5, 1, 9, 3], index=list("ABCDEFG"))
profit = pd.Series([350, 440, 500, 300, 400], index=need.index)
rows = []
for B in [1.5, 3.0, 7.5, 9.0, 12.0]:
    av = avail.copy(); av["B"] = B
    r = linprog(-profit.values, A_ub=need.T.values, b_ub=av.values, method="highs")
    binding = list(av.index[np.isclose(need.T.values @ r.x, av.values)])
    rows.append([B, *r.x.round(3), -r.fun * 1000, binding, r.ineqlin.marginals[1] * -1])
display(pd.DataFrame(rows, columns=["B avail", *need.index, "profit EUR", "binding", "price of B"]))
""")
nb.md("## Exercise 5 – gasoline blending")
nb.code(r"""
oct_ = np.array([85, 92, 100.0]); price = np.array([0.6, 0.7, 0.9])
def blend(spec):
    r = linprog(price, A_ub=[-oct_], b_ub=[-spec], A_eq=[[1, 1, 1]], b_eq=[1], bounds=[(0, None)] * 3, method="highs")
    return r
r = blend(95)
print("fractions:", r.x.round(4), " cost:", round(r.fun, 4), "EUR/l",
      " marginal cost of octane:", round(-r.ineqlin.marginals[0], 4), "EUR/l per octane number")
specs = np.linspace(85, 100, 61); costs = [blend(s).fun for s in specs]
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(specs, costs, "C0-")
for s in [85, 92, 100]:
    ax.axvline(s, color="grey", ls=":", lw=0.7)
ax.plot(95, r.fun, "r*", ms=11)
ax.annotate("95: 5/8 of 92 + 3/8 of 100\n0.775 €/l", (95, r.fun), (86, 0.82), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.6))
ax.set_xlabel("required octane number"); ax.set_ylabel("minimum cost [€/l]")
fig.tight_layout(); fig.savefig(FIG / "blending_cost.pdf"); plt.show()
""")
nb.write()
