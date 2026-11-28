from nbtools import Notebook

nb = Notebook("ch05_exercises", "ch05")
nb.md(r"""
# Duality – illustrations and solutions of the exercises

Companion to `ch05_duality.ipynb`.
""")
nb.setup("from scipy.optimize import linprog\n")
nb.md("## 1. Primal and dual of the forest problem, side by side")
nb.code(r"""
c = np.array([40.0, 70.0]); A = np.array([[1.0, 1.0], [10.0, 50.0]]); b = np.array([100.0, 4000.0])
P = linprog(-c, A_ub=A, b_ub=b, method="highs"); D = linprog(b, A_ub=-A.T, b_ub=-c, method="highs")
print("primal", P.x, -P.fun, "  dual", D.x, D.fun)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
ax = axs[0]
X1, X2 = np.meshgrid(np.linspace(0, 130, 300), np.linspace(0, 110, 300))
ax.contourf(X1, X2, (X1 + X2 <= 100) & (10 * X1 + 50 * X2 <= 4000), levels=[0.5, 1], colors=["#d6eaf8"])
x = np.linspace(0, 130, 10)
ax.plot(x, 100 - x, label="land: $x_1+x_2\\leq100$"); ax.plot(x, (4000 - 10 * x) / 50, label="capital: $10x_1+50x_2\\leq4000$")
for z in [3000, 4500, 6250]:
    ax.plot(x, (z - 40 * x) / 70, "C3", lw=0.8, ls="-" if z == 6250 else ":")
ax.plot(*P.x, "k*", ms=12); ax.annotate("$x^*=(25,75)$\nprofit 6250", P.x, (45, 88), fontsize=8)
ax.set_xlim(0, 130); ax.set_ylim(0, 110); ax.set_xlabel("$x_1$ [ha]"); ax.set_ylabel("$x_2$ [ha]")
ax.set_title("primal: maximise profit", fontsize=9); ax.legend(fontsize=7, loc="upper right")
ax = axs[1]
Y1, Y2 = np.meshgrid(np.linspace(0, 80, 300), np.linspace(0, 2.5, 300))
ax.contourf(Y1, Y2, (Y1 + 10 * Y2 >= 40) & (Y1 + 50 * Y2 >= 70), levels=[0.5, 1], colors=["#fdebd0"])
y = np.linspace(0, 80, 10)
ax.plot(y, (40 - y) / 10, label="$y_1+10y_2\\geq40$"); ax.plot(y, (70 - y) / 50, label="$y_1+50y_2\\geq70$")
for v in [6250, 8000, 10000]:
    ax.plot(y, (v - 100 * y) / 4000, "C3", lw=0.8, ls="-" if v == 6250 else ":")
ax.plot(*D.x, "k*", ms=12); ax.annotate("$y^*=(32.5,0.75)$\nbound 6250", D.x, (40, 1.6), fontsize=8)
ax.set_xlim(0, 80); ax.set_ylim(0, 2.5); ax.set_xlabel("$y_1$ [\\$/ha]"); ax.set_ylabel("$y_2$ [\\$/\\$]")
ax.set_title("dual: minimise the value of the resources", fontsize=9); ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "primal_dual.pdf"); plt.show()
""")

nb.md("""
---
# Solutions of the exercises

## Exercise 2 – equality constraints give free dual variables
""")
nb.code(r"""
# forest problem with "harvest exactly 100 ha"
Pe = linprog(-c, A_ub=A[1:], b_ub=b[1:], A_eq=A[:1], b_eq=b[:1], method="highs")
print("equality version: x =", Pe.x, " profit =", -Pe.fun,
      " y_land =", -Pe.eqlin.marginals, " y_capital =", -Pe.ineqlin.marginals)
# if both methods lose money the land price becomes negative: the equality forces harvesting
c2 = np.array([-5.0, -10.0])
Pn = linprog(-c2, A_ub=[[10, 50.0]], b_ub=[4000], A_eq=[[1, 1.0]], b_eq=[100], method="highs")
print("both methods lose money: x =", Pn.x, " profit =", -Pn.fun, " y_land =", -Pn.eqlin.marginals)
""")
nb.md("## Exercise 3 – complementary slackness and the range of the land price")
nb.code(r"""
x, yv = P.x, D.x
print("primal slacks:", (b - A @ x).round(6), " dual slacks:", (A.T @ yv - c).round(6))
print("products slack*dual:", ((b - A @ x) * yv).round(6), (x * (A.T @ yv - c)).round(6))
lands = np.linspace(0, 500, 501); prof, ylands = [], []
for L in lands:
    r = linprog(-c, A_ub=A, b_ub=[L, 4000], method="highs"); prof.append(-r.fun); ylands.append(-r.ineqlin.marginals[0])
ylands = np.array(ylands)
for val in np.unique(ylands.round(3)):
    sel = lands[np.isclose(ylands, val, atol=1e-3)]
    print(f"land price {val:6.2f} $/ha for L in [{sel.min():.0f}, {sel.max():.0f}] ha")
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(lands, prof); ax.axvline(100, color="grey", ls=":")
for L0 in [80, 400]: ax.axvline(L0, color="C3", ls="--", lw=0.8)
ax.text(85, 1000, "slope 32.5 $/ha\nbetween 80 and 400 ha", fontsize=8)
ax.set_xlabel("land [ha]"); ax.set_ylabel("optimal profit [$]")
fig.tight_layout(); fig.savefig(FIG / "parametric_land.pdf"); plt.show()
""")
nb.md("## Exercise 4 – renting 10 extra hours")
nb.code(r"""
profit_h = pd.DataFrame([[500, 600, 400, 300], [500, 400, 500, 400], [600, 700, 200, 800]],
                        index=list("ABC"), columns=["U1", "U2", "U3", "U4"])
rate = pd.DataFrame([[8, 2, 4, 9], [7, 6, 6, 3], [4, 8, 5, 2]], index=list("ABC"), columns=profit_h.columns)
orders = pd.Series([700, 500, 400], index=list("ABC")); hours = pd.Series([90, 75, 90, 85], index=profit_h.columns)
Pp, U = profit_h.shape
cvec = profit_h.values.ravel()
A_hours = np.kron(np.ones((1, Pp)), np.eye(U)); A_orders = np.kron(np.eye(Pp), np.ones((1, U))) * rate.values.ravel()
Aub = np.vstack([A_hours, A_orders])
def plan(hrs):
    r = linprog(-cvec, A_ub=Aub, b_ub=np.r_[hrs, orders], method="highs"); return -r.fun, r
z0, r0 = plan(hours.values)
duals = -r0.ineqlin.marginals[:4]
rows = []
for k, u in enumerate(hours.index):
    h = hours.values.astype(float).copy(); h[k] += 10
    z, _ = plan(h)
    rows.append([u, duals[k], 10 * duals[k], z - z0, z - z0 - 5000])
display(pd.DataFrame(rows, columns=["unit", "shadow price", "predicted gain", "re-solved gain", "net of rent"]).round(1))
""")
nb.md("## Exercise 5 – shadow price of ingredient B in the product mix")
nb.code(r"""
need = np.array([[1.0, 1.0, 1.0, 0, 0, 0, 0], [1.4, 1.6, 0, 1.0, 0, 0, 0], [2.0, 3.0, 0, 0, 1.0, 0, 0],
                 [0.8, 1.0, 0, 0, 0, 1.0, 0], [2.2, 2.6, 0, 0, 0, 0, 1.0]])
avail = np.array([10, 1.5, 7.5, 5, 1, 9, 3.0]); prof = np.array([350, 440, 500, 300, 400.0])
r = linprog(-prof, A_ub=need.T, b_ub=avail, method="highs")
y = -r.ineqlin.marginals
print("shadow prices [EUR/t]:", dict(zip("ABCDEFG", y.round(2))))
print("reduced costs of products (resource value - profit):", (need @ y - prof).round(1))
""")
nb.write()
