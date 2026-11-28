from nbtools import Notebook

# ------------------------------------------------------------------ chapter 4
nb = Notebook("ch04_linear_programming", "ch04")
nb.md(r"""
# Chapter 4 – Linear Programming

1. Graphical solution of a two-variable production problem
2. A teaching implementation of the simplex tableau, checked against SciPy/HiGHS
3. Optimal product mix of a chemical plant (5 products, 7 active ingredients)
""")
nb.setup("from scipy.optimize import linprog\n")
nb.md(r"""
## 1. Graphical solution

Products A and B (m/week). Constraints: raw material $2x_1 + 5x_2 \le 3000$, production cost
$20x_1 + 30x_2 \le 18000$, auxiliary material $x_1 + 0.5x_2 \le 700$, demand $x_1\ge100$,
capacity $x_2 \le 400$. Profit $2x_1 + 6x_2 \to \max$.
""")
nb.code(r"""
c = np.array([2.0, 6.0])
A = np.array([[2, 5], [20, 30], [1, 0.5]]); b = np.array([3000, 18000, 700])
res = linprog(-c, A_ub=A, b_ub=b, bounds=[(100, None), (0, 400)], method="highs")
print("x* =", res.x.round(2), " profit =", round(-res.fun, 2))

x1 = np.linspace(0, 1000, 400)
fig, ax = plt.subplots(figsize=(5, 4))
labels = ["raw material", "cost", "auxiliary"]
for (a1, a2), bi, lab in zip(A, b, labels):
    ax.plot(x1, (bi - a1 * x1) / a2, label=lab)
ax.axvline(100, color="grey", ls="--", label="$x_1 \\geq 100$"); ax.axhline(400, color="k", ls=":", label="$x_2 \\leq 400$")
X1, X2 = np.meshgrid(np.linspace(0, 1000, 300), np.linspace(0, 1000, 300))
feas = (A[:, :1, None] * X1 + A[:, 1:, None] * X2 <= b[:, None, None]).all(0) & (X1 >= 100) & (X2 <= 400)
ax.contourf(X1, X2, feas, levels=[0.5, 1], colors=["#d6eaf8"])
for z in [1000, 2000, -res.fun]:
    ax.plot(x1, (z - 2 * x1) / 6, color="C3", lw=0.8, ls="-" if z == -res.fun else ":")
ax.plot(*res.x, "r*", ms=12)
ax.set_xlim(0, 1000); ax.set_ylim(0, 800); ax.set_xlabel("$x_1$ [m/week]"); ax.set_ylabel("$x_2$ [m/week]")
ax.legend(fontsize=7, loc="upper right"); fig.tight_layout(); fig.savefig(FIG / "graphical_lp.pdf"); plt.show()
""")
nb.md(r"""
## 2. The simplex method (tableau form)

Maximise $Z = 2x_1 + x_2 + 3x_3 + x_4 + 2x_5$ subject to
$x_1 + 2x_2 + x_3 + x_5 \le 100$, $x_2 + x_3 + x_4 + x_5 \le 80$, $x_1 + x_3 + x_4 \le 50$,
$x\ge0$. Slack variables make the constraints equalities; the initial basis is the slacks.
""")
nb.code(r"""
def simplex_max(c, A, b, verbose=True):
    # max c^T x, A x <= b, x >= 0, b >= 0 (slack basis is feasible)
    m, n = A.shape
    T = np.zeros((m + 1, n + m + 1))
    T[:m, :n] = A; T[:m, n:n + m] = np.eye(m); T[:m, -1] = b
    T[m, :n] = -c                                  # objective row: Z - c^T x = 0
    basis = list(range(n, n + m))
    it = 0
    while True:
        j = int(np.argmin(T[m, :-1]))              # entering: most negative reduced cost
        if T[m, j] >= -1e-12:
            break                                   # optimal
        col = T[:m, j]
        ratios = np.full(m, np.inf)
        pos = col > 1e-12
        ratios[pos] = T[:m, -1][pos] / col[pos]
        i = int(np.argmin(ratios))                 # leaving: minimum ratio test
        if verbose:
            print(f"iteration {it}: x{j+1 if j < n else f's{j-n+1}'} enters, "
                  f"{'x'+str(basis[i]+1) if basis[i] < n else 's'+str(basis[i]-n+1)} leaves")
        T[i] /= T[i, j]
        for r in range(m + 1):
            if r != i:
                T[r] -= T[r, j] * T[i]
        basis[i] = j; it += 1
    x = np.zeros(n + m)
    x[basis] = T[:m, -1]
    return x[:n], T[m, -1], T

c = np.array([2, 1, 3, 1, 2.0])
A = np.array([[1, 2, 1, 0, 1], [0, 1, 1, 1, 1], [1, 0, 1, 1, 0.0]]); b = np.array([100, 80, 50.0])
x, Z, T = simplex_max(c, A, b)
print("x* =", x, " Z* =", Z)
ref = linprog(-c, A_ub=A, b_ub=b, method="highs")
print("HiGHS: x* =", ref.x, " Z* =", -ref.fun)
""")
nb.md(r"""
## 3. Optimal product mix

Five products (I–V) use seven active ingredients (A–G); availability in 1000 t, profit in €/t.
""")
nb.code(r"""
need = pd.DataFrame(
    [[1.0, 1.0, 1.0, 0, 0, 0, 0], [1.4, 1.6, 0, 1.0, 0, 0, 0], [2.0, 3.0, 0, 0, 1.0, 0, 0],
     [0.8, 1.0, 0, 0, 0, 1.0, 0], [2.2, 2.6, 0, 0, 0, 0, 1.0]],
    index=["I", "II", "III", "IV", "V"], columns=list("ABCDEFG"))
avail = pd.Series([10, 1.5, 7.5, 5, 1, 9, 3], index=list("ABCDEFG"))
profit = pd.Series([350, 440, 500, 300, 400], index=need.index)
res = linprog(-profit.values, A_ub=need.T.values, b_ub=avail.values, method="highs")
plan = pd.Series(res.x, index=need.index)
print("production [1000 t]:"); print(plan.round(3))
print(f"profit: {-res.fun * 1000:,.0f} EUR")
print("binding ingredients:", list(avail.index[np.isclose(need.T.values @ res.x, avail.values)]))
""")
nb.md(r"""
## Exercises
1. In Section 1, by how much must the profit of A rise before producing more A becomes optimal?
2. Run `simplex_max` with Bland's rule (smallest index enters) and compare the iterations.
3. In Section 3, ingredient B is scarce. Re-solve with 3 instead of 1.5 thousand tonnes.
""")
nb.write()

# ------------------------------------------------------------------ chapter 5
nb = Notebook("ch05_duality", "ch05")
nb.md(r"""
# Chapter 5 – Duality, Sensitivity and Shadow Prices

1. Primal and dual of the forest problem; shadow prices from HiGHS
2. Verifying the economic meaning of a shadow price by re-solving
3. Production planning on four units: dual values and sensitivity
""")
nb.setup("from scipy.optimize import linprog\n")
nb.md(r"""
## 1. Forest problem

100 ha of forest, 4000 \$ capital. Method 1 (clear-cut): 10 \$/ha investment, 40 \$/ha profit.
Method 2 (clear-cut and replant): 50 \$/ha, 70 \$/ha.
Primal: $\max 40x_1 + 70x_2$ s.t. $x_1 + x_2 \le 100$, $10x_1 + 50x_2 \le 4000$.
Dual: $\min 100y_1 + 4000y_2$ s.t. $y_1 + 10y_2 \ge 40$, $y_1 + 50y_2 \ge 70$, $y\ge0$.
""")
nb.code(r"""
c = np.array([40.0, 70.0]); A = np.array([[1.0, 1.0], [10.0, 50.0]]); b = np.array([100.0, 4000.0])
primal = linprog(-c, A_ub=A, b_ub=b, method="highs")
dual = linprog(b, A_ub=-A.T, b_ub=-c, method="highs")
print("primal x* =", primal.x, " profit =", -primal.fun)
print("dual   y* =", dual.x, " value  =", dual.fun)
print("HiGHS marginals of the primal (shadow prices):", -primal.ineqlin.marginals)
""")
nb.code(r"""
def solve(b):
    r = linprog(-c, A_ub=A, b_ub=b, method="highs"); return -r.fun, r.x
for label, db in [("+1 $ capital", [0, 1]), ("-1 ha land", [-1, 0])]:
    z, x = solve(b + np.array(db, float))
    print(f"{label}: profit {z:.2f} (change {z - (-primal.fun):+.2f}), x = {x.round(3)}")
""")
nb.code(r"""
# range of validity: profit as a function of the capital
caps = np.linspace(0, 8000, 161)
profits = [solve(np.array([100.0, k]))[0] for k in caps]
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(caps, profits); ax.axvline(4000, color="grey", ls=":")
ax.set_xlabel("capital [$]"); ax.set_ylabel("optimal profit [$]")
ax.set_title("Slope = shadow price of capital")
fig.tight_layout(); fig.savefig(FIG / "parametric_capital.pdf"); plt.show()
""")
nb.md(r"""
## 2. Production planning on four units

Products A, B, C on units U1–U4. Profit per hour of operation, production rate per hour,
orders (700, 500, 400 t) and available hours (90, 75, 90, 85 h). Variables: hours $h_{pu}$.
""")
nb.code(r"""
profit_h = pd.DataFrame([[500, 600, 400, 300], [500, 400, 500, 400], [600, 700, 200, 800]],
                        index=list("ABC"), columns=["U1", "U2", "U3", "U4"])
rate = pd.DataFrame([[8, 2, 4, 9], [7, 6, 6, 3], [4, 8, 5, 2]], index=list("ABC"), columns=profit_h.columns)
orders = pd.Series([700, 500, 400], index=list("ABC")); hours = pd.Series([90, 75, 90, 85], index=profit_h.columns)
P, U = profit_h.shape
cvec = profit_h.values.ravel()                          # h[p,u] in row-major order
A_hours = np.kron(np.ones((1, P)), np.eye(U))          # sum_p h[p,u] <= hours[u]
A_orders = np.kron(np.eye(P), np.ones((1, U))) * rate.values.ravel()   # sum_u rate*h <= order
res = linprog(-cvec, A_ub=np.vstack([A_hours, A_orders]), b_ub=np.r_[hours, orders], method="highs")
plan = pd.DataFrame(res.x.reshape(P, U), index=profit_h.index, columns=profit_h.columns)
print(plan.round(2)); print(f"profit: {-res.fun:,.0f} EUR")
duals = pd.Series(-res.ineqlin.marginals, index=[f"hours {u}" for u in hours.index] + [f"order {p}" for p in orders.index])
duals.round(2)
""")
nb.md(r"""
## Exercises
1. Show that the dual of the dual is the primal.
2. In the forest problem, up to what capital does the shadow price 0.75 remain valid? Read it from the plot and explain.
3. In Section 2, which unit would you buy one extra hour on, and how much would you pay for it?
""")
nb.write()

# ------------------------------------------------------------------ chapter 6
nb = Notebook("ch06_milp", "ch06")
nb.md(r"""
# Chapter 6 – Integer and Mixed-Integer Programming

1. Branch and bound by hand (with LP relaxations) and with `scipy.optimize.milp`
2. A knapsack problem with logical conditions
3. Reactor selection with existence (binary) variables
4. Process network synthesis as an MILP
""")
nb.setup("from scipy.optimize import linprog, milp, LinearConstraint, Bounds\n")
nb.md(r"""
## 1. Branch and bound

$\max 5x_1 + 8x_2$ s.t. $x_1 + x_2 \le 6$, $5x_1 + 9x_2 \le 45$, $x\in\mathbb N^2$.
""")
nb.code(r"""
c = np.array([5.0, 8.0]); A = np.array([[1.0, 1.0], [5.0, 9.0]]); b = np.array([6.0, 45.0])
log = []
def branch_and_bound(lb, ub, best=(-np.inf, None), depth=0):
    r = linprog(-c, A_ub=A, b_ub=b, bounds=list(zip(lb, ub)), method="highs")
    if r.status != 0:
        log.append((depth, lb.copy(), ub.copy(), "infeasible", None)); return best
    z, x = -r.fun, r.x
    if z <= best[0] + 1e-9:
        log.append((depth, lb.copy(), ub.copy(), f"pruned (bound {z:.2f})", x)); return best
    frac = [i for i in range(len(x)) if abs(x[i] - round(x[i])) > 1e-6]
    if not frac:
        log.append((depth, lb.copy(), ub.copy(), f"integer, Q = {z:.2f}", x)); return (z, x)
    log.append((depth, lb.copy(), ub.copy(), f"branch on x{frac[0]+1}, bound {z:.2f}", x))
    i = frac[0]
    ub2 = ub.copy(); ub2[i] = np.floor(x[i]); best = branch_and_bound(lb, ub2, best, depth + 1)
    lb2 = lb.copy(); lb2[i] = np.ceil(x[i]); best = branch_and_bound(lb2, ub, best, depth + 1)
    return best

z_opt, x_opt = branch_and_bound(np.zeros(2), np.full(2, np.inf))
for d, lb, ub, msg, x in log:
    print("  " * d + f"{[(float(l), float(u)) for l, u in zip(lb, ub)]}: x = {None if x is None else x.round(3) + 0.0} -> {msg}")
print("optimum:", x_opt.round(3) + 0.0, z_opt)
r = milp(-c, constraints=LinearConstraint(A, ub=b), integrality=np.ones(2))
print("scipy.milp:", r.x.round(3) + 0.0, -r.fun)
""")
nb.md(r"""
## 2. Knapsack with logical conditions

13 items, weights in kg, capacity 19 kg; maximise the number of items packed. At least one of:
fishing rod (9) *or* both landing net (12) and boots (8); food (2) *or* both coffee (6) and
flask (7); camera (3) *or* phone (5).
""")
nb.code(r"""
w = np.array([3.5, 2.5, 1.5, 4, 2, 4.5, 1, 2, 1.5, 2, 5, 1.5, 2])
n = len(w); idx = lambda k: k - 1                       # items are numbered from 1
# variables: x1..x13, y_a (net and boots), y_b (coffee and flask)
nv = n + 2; ya, yb = n, n + 1
rows, lo, hi = [], [], []
def con(coefs, l=-np.inf, u=np.inf):
    row = np.zeros(nv)
    for k, v in coefs.items(): row[k] = v
    rows.append(row); lo.append(l); hi.append(u)
con({i: w[i] for i in range(n)}, u=19)                                   # capacity
con({ya: 1, idx(12): -1}, u=0); con({ya: 1, idx(8): -1}, u=0)            # y_a <= x12, x8
con({yb: 1, idx(6): -1}, u=0); con({yb: 1, idx(7): -1}, u=0)             # y_b <= x6, x7
con({idx(9): 1, ya: 1}, l=1); con({idx(2): 1, yb: 1}, l=1); con({idx(3): 1, idx(5): 1}, l=1)
cost = -np.r_[np.ones(n), 0, 0]
r = milp(cost, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=np.ones(nv), bounds=Bounds(0, 1))
chosen = [i + 1 for i in range(n) if r.x[i] > 0.5]
print("items packed:", chosen, " count:", len(chosen), " weight:", w[np.array(chosen) - 1].sum())
""")
nb.md(r"""
## 3. Reactor selection

Product B at 10 kmol/h from A in reactor R1 (yield 0.8) and/or R2 (yield 0.67). Reduced
investment cost $5.5u_1^{0.6}$ and $4.0u_2^{0.6}$ €/h, raw material 5 €/kmol. The concave cost
is linearised as $C_i = a_ie_i + b_iu_i$ with existence variables $e_i\in\{0,1\}$ and
$u_i \le 20e_i$ (big-M).
""")
nb.code(r"""
u = np.linspace(0.1, 20, 200)
for (name, k), (a_, b_) in zip([("R1", 5.5), ("R2", 4.0)], [(7.5, 1.4), (5.5, 1.0)]):
    err = np.max(np.abs(k * u ** 0.6 - (a_ + b_ * u)))
    print(f"{name}: max linearisation error over 0..20 kmol/h = {err:.2f} EUR/h")
# variables [u1, u2, e1, e2]; cost: fixed + variable + raw material 5 EUR/kmol
cost = np.array([1.4 + 5.0, 1.0 + 5.0, 7.5, 5.5])
A = np.array([[0.8, 0.67, 0, 0], [1, 0, -20, 0], [0, 1, 0, -20], [0, 0, 1, 1]])
r = milp(cost, constraints=LinearConstraint(A, [10, -np.inf, -np.inf, 1], [10, 0, 0, np.inf]),
         integrality=[0, 0, 1, 1], bounds=Bounds([0, 0, 0, 0], [np.inf, np.inf, 1, 1]))
print("u =", r.x[:2].round(3) + 0.0, " e =", r.x[2:].round() + 0.0, " cost =", round(r.fun, 2), "EUR/h")
for name, u1, u2 in [("R1 only", 12.5, 0), ("R2 only", 0, 10 / 0.67)]:
    print(f"{name}: exact nonlinear cost = {5.5 * u1**0.6 * (u1 > 0) + 4.0 * u2**0.6 * (u2 > 0) + 5 * (u1 + u2):.2f} EUR/h")
""")
nb.md(r"""
## 4. Process network synthesis

100 t of feed is distributed by splitters U1–U3 to four alternative processes U4–U7 with
yields 90, 95, 92, 85 % and product values 10, 8, 9, 12 €/t, fixed costs 200, 150, 190, 210 €
and 50 € per splitter. Product of U5 must be at least 10 t (as feed: $F_{o2}\ge 10$).
""")
nb.code(r"""
names = ["Fo1", "Fo2", "Fo3", "Fo4", "e1", "e2", "e3", "e4", "e5", "e6", "e7"]
gain = np.array([9.00, 7.60, 8.28, 10.20]); fixed = np.array([50, 50, 50, 200, 150, 190, 210])
c = -np.r_[gain, -fixed]                     # milp minimises
Fin = 100.0
rows, lo, hi = [], [], []
def con(coefs, l=-np.inf, u=np.inf):
    row = np.zeros(len(names))
    for k, v in coefs.items(): row[names.index(k)] = v
    rows.append(row); lo.append(l); hi.append(u)
con({"Fo1": 1, "Fo2": 1, "Fo3": 1, "Fo4": 1}, Fin, Fin)
for f, e in zip(["Fo1", "Fo2", "Fo3", "Fo4"], ["e4", "e5", "e6", "e7"]):
    con({f: 1, e: -Fin}, u=0)                                   # flow only through existing units
con({"e4": 1, "e5": 1, "e6": 1, "e7": 1}, l=1)
con({"e4": 1, "e5": 1, "e2": -1}, u=1); con({"e4": 1, "e5": 1, "e2": -2}, l=0)   # splitter U2 iff both U4, U5
con({"e6": 1, "e7": 1, "e3": -1}, u=1); con({"e6": 1, "e7": 1, "e3": -2}, l=0)   # splitter U3 iff both U6, U7
con({"e4": 1, "e5": 1, "e6": 1, "e7": 1, "e1": -1, "e2": -1, "e3": -1}, u=1)
con({"e4": 1, "e5": 1, "e6": 1, "e7": 1, "e1": -2}, l=0)
con({"Fo2": 1}, l=10)
integ = np.r_[np.zeros(4), np.ones(7)]
r = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integ,
         bounds=Bounds(0, np.r_[np.full(4, np.inf), np.ones(7)]))
sol = pd.Series(r.x.round(3) + 0.0, index=names)
print(sol); print("profit:", round(-r.fun, 2), "EUR")
""")
nb.md(r"""
## Exercises
1. Solve the branch-and-bound example branching on $x_2$ first. How many nodes are needed?
2. Remove the constraint $F_{o2}\ge10$ in Section 4. Which structure is optimal now?
3. Use the exact concave costs in Section 3 with a piecewise-linear approximation (SOS2 or
   binary segments) and compare.
""")
nb.write()
