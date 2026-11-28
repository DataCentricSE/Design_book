from nbtools import Notebook

# ------------------------------------------------------------------ chapter 3
nb = Notebook("ch03_flowsheeting", "ch03")
nb.md(r"""
# Chapter 3 – Flowsheeting: Sequential-Modular Calculation and Tearing

The splitter–mixer network of the lecture slides is calculated four ways:
1. simple sequential calculation (no recycle), equal heat capacities;
2. the same with different heat capacities;
3. the network with recycle, solved analytically (equation-oriented);
4. the network with recycle, solved by tearing S04 and iterating (successive substitution
   and Wegstein acceleration).
""")
nb.setup("from designopt.flowsheet import stream, splitter, mixer, to_vector, from_vector, successive_substitution, wegstein\n")
nb.md("## Feeds")
nb.code(r"""
def feeds(cp=(4182, 3500, 2700)):
    return (stream(1000, [0.8, 0.2, 0.0], 350, cp[0]),
            stream(750,  [0.3, 0.5, 0.2], 400, cp[1]),
            stream(650,  [0.1, 0.3, 0.6], 325, cp[2]))

def table(streams):
    rows = {n: {"F [kg/h]": s["F"], "wA": s["w"][0], "wB": s["w"][1], "wC": s["w"][2],
                "T [K]": s["T"], "cp [J/kgK]": s["cp"]} for n, s in streams.items()}
    return pd.DataFrame(rows).round(3)

def check(inlets, outlets):
    Fin = sum(s["F"] for s in inlets); Fout = sum(s["F"] for s in outlets)
    Hin = sum(s["F"] * s["cp"] * s["T"] for s in inlets) / 3.6e6
    Hout = sum(s["F"] * s["cp"] * s["T"] for s in outlets) / 3.6e6
    print(f"mass: in {Fin:.2f}, out {Fout:.2f} kg/h;  enthalpy flow: in {Hin:.3f}, out {Hout:.3f} kW (ref. 0 K)")
""")
nb.md(r"""
## Tasks 1–2: network without recycle

U1 splits S01 into S04 (40 %) and S05 (60 %); U2 mixes S05 and S02 into S06; U4 splits S06
into S07 (40 %) and S08 (60 %); U3 mixes S04 and S07 into S09; U5 mixes S08 and S03 into S10.
The units are calculated in the order of the flow, each from its known inlets.
""")
nb.code(r"""
def no_recycle(cp):
    S01, S02, S03 = feeds(cp)
    S04, S05 = splitter(S01, [0.4, 0.6])
    S06 = mixer(S05, S02)
    S07, S08 = splitter(S06, [0.4, 0.6])
    S09 = mixer(S04, S07)
    S10 = mixer(S08, S03)
    check([S01, S02, S03], [S09, S10])
    return dict(S01=S01, S02=S02, S03=S03, S04=S04, S05=S05, S06=S06, S07=S07, S08=S08, S09=S09, S10=S10)

print("Task 1 (equal cp):"); t1 = no_recycle((4182, 4182, 4182)); display(table(t1))
print("Task 2 (different cp):"); t2 = no_recycle((4182, 3500, 2700)); display(table(t2))
""")
nb.md(r"""
## Task 3: recycle network, analytic (equation-oriented) solution

Now U1 mixes the fresh feed S01 with the recycle S04, U2 adds S02, U4 splits S06 into S07
(60 %) and S08 (40 %), U3 splits S07 into the recycle S04 (40 %) and the product S09 (60 %),
and U5 mixes S08 with S03. The total mass balance of the loop is linear:
$F_{04} = 0.4\cdot0.6\,(F_{01} + F_{02} + F_{04})$.
""")
nb.code(r"""
S01, S02, S03 = feeds()
a = 0.4 * 0.6
F04 = a * (S01["F"] + S02["F"]) / (1 - a)
# component balances are linear in the component flows; energy balance in F*cp*T
m04 = a * (S01["F"] * S01["w"] + S02["F"] * S02["w"]) / (1 - a)
C04 = a * (S01["F"] * S01["cp"] + S02["F"] * S02["cp"]) / (1 - a)          # F*cp
H04 = a * (S01["F"] * S01["cp"] * S01["T"] + S02["F"] * S02["cp"] * S02["T"]) / (1 - a)
S04_exact = stream(F04, m04 / F04, H04 / C04, C04 / F04)
print({k: (np.round(v, 4) if k == "w" else round(v, 3)) for k, v in S04_exact.items()})
""")
nb.md(r"""
## Task 4: tearing and iteration

Tear S04: guess it, calculate the loop U1→U2→U4→U3, compare the calculated S04 with the
guess. This defines the fixed-point problem $x = g(x)$ for the tear-stream vector
$x = [F, w_A, w_B, w_C, T, c_p]$.
""")
nb.code(r"""
def g(x):
    S04 = from_vector(x)
    S05 = mixer(S01, S04)
    S06 = mixer(S05, S02)
    S07, S08 = splitter(S06, [0.6, 0.4])
    S04_new, S09 = splitter(S07, [0.4, 0.6])
    return to_vector(S04_new)

x0 = to_vector(stream(1e-6, [1/3, 1/3, 1/3], 350, 3500))   # start: empty recycle
x_ss, h_ss = successive_substitution(g, x0, tol=1e-6)
x_wg, h_wg = wegstein(g, x0, tol=1e-6)
print(f"successive substitution: {len(h_ss)} iterations; Wegstein: {len(h_wg)} iterations")
print("tear stream S04:", x_wg.round(4))

fig, ax = plt.subplots(figsize=(5, 3.2))
ax.semilogy(h_ss, "o-", ms=3, label="successive substitution")
ax.semilogy(h_wg, "s-", ms=3, label="Wegstein")
ax.set_xlabel("iteration"); ax.set_ylabel(r"$\|g(x)-x\|_\infty$"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "tear_convergence.pdf"); plt.show()
""")
nb.code(r"""
S04 = from_vector(x_wg)
S05 = mixer(S01, S04); S06 = mixer(S05, S02)
S07, S08 = splitter(S06, [0.6, 0.4]); _, S09 = splitter(S07, [0.4, 0.6]); S10 = mixer(S08, S03)
check([S01, S02, S03], [S09, S10])
table(dict(S01=S01, S02=S02, S03=S03, S04=S04, S05=S05, S06=S06, S07=S07, S08=S08, S09=S09, S10=S10))
""")
nb.md(r"""
Successive substitution converges linearly with rate equal to the loop gain
$0.6 \cdot 0.4 = 0.24$ for the flow rate; Wegstein extrapolates along the secant and converges
in a few iterations because this loop is linear.

---
# Solutions of the chapter exercises

## Exercise 1 – recycle fraction and loop gain
""")
nb.code(r"""
def make_g(xi4=0.6, r=0.4, dT=0.0):
    # loop function for tear stream S04; xi4: fraction of S06 to S07, r: fraction of S07 recycled
    def g(x):
        S04 = from_vector(x)
        S06 = mixer(mixer(S01, S04), S02)
        if dT:
            S06 = stream(S06["F"], S06["w"], S06["T"] + dT, S06["cp"])
        S07, S08 = splitter(S06, [xi4, 1 - xi4])
        S04_new, S09 = splitter(S07, [r, 1 - r])
        return to_vector(S04_new)
    return g

for r in (0.4, 0.9):
    xs, hs = successive_substitution(make_g(r=r), x0, tol=1e-6)
    xw, hw = wegstein(make_g(r=r), x0, tol=1e-6)
    a = 0.6 * r
    pred = np.log(1e-6 / (a * 1750 / (1 - a))) / np.log(a)
    print(f"r = {r}: loop gain {a:.2f}, F04 = {xw[0]:.1f} kg/h, successive substitution {len(hs)} it."
          f" (estimate {pred:.0f}), Wegstein {len(hw)} it.")
""")
nb.code(r"""
gains = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98])
n_ss, n_wg = [], []
for a in gains:
    g_a = make_g(xi4=0.99, r=a / 0.99)
    n_ss.append(len(successive_substitution(g_a, x0, tol=1e-6, maxiter=5000)[1]))
    n_wg.append(len(wegstein(g_a, x0, tol=1e-6)[1]))
est = np.log(1e-6 / (gains * 1750 / (1 - gains))) / np.log(gains)
display(pd.DataFrame({"loop gain": gains, "succ. subst.": n_ss, "estimate": est.round(0), "Wegstein": n_wg}))
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.semilogy(gains, n_ss, "o-", label="successive substitution")
ax.semilogy(gains, est, "k:", label=r"estimate $\ln(\varepsilon/e_0)/\ln a$")
ax.semilogy(gains, n_wg, "s-", label="Wegstein")
ax.set_xlabel("loop gain $a$"); ax.set_ylabel("iterations to $10^{-6}$"); ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "iterations_gain.pdf"); plt.show()
""")
nb.md("## Exercise 2 – tearing S06 instead of S04")
nb.code(r"""
def g06(x):
    S06 = from_vector(x)
    S07, S08 = splitter(S06, [0.6, 0.4]); S04, S09 = splitter(S07, [0.4, 0.6])
    return to_vector(mixer(mixer(S01, S04), S02))

for name, start in [("S06 = S01 + S02 (no recycle)", to_vector(mixer(S01, S02))),
                    ("S06 empty", x0)]:
    _, hs = successive_substitution(g06, start, tol=1e-6); xw, hw = wegstein(g06, start, tol=1e-6)
    print(f"start {name}: successive substitution {len(hs)}, Wegstein {len(hw)} iterations; F06 = {xw[0]:.1f}")
""")
nb.md("## Exercise 3 – equation-oriented solution of the component balances")
nb.code(r"""
names = ["04", "05", "06", "07", "08", "09", "10"]; idx = {n: i for i, n in enumerate(names)}
m01, m02, m03 = (s["F"] * s["w"] for s in (S01, S02, S03))
A = np.zeros((7, 7)); b = np.zeros((7, 3))
def row(i, coefs, rhs):
    for n, c in coefs.items():
        A[i, idx[n]] = c
    b[i] = rhs
row(0, {"05": 1, "04": -1}, m01)    # U1: m05 = m01 + m04
row(1, {"06": 1, "05": -1}, m02)    # U2: m06 = m05 + m02
row(2, {"07": 1, "06": -0.6}, 0)    # U4: m07 = 0.6 m06
row(3, {"08": 1, "06": -0.4}, 0)    #     m08 = 0.4 m06
row(4, {"04": 1, "07": -0.4}, 0)    # U3: m04 = 0.4 m07
row(5, {"09": 1, "07": -0.6}, 0)    #     m09 = 0.6 m07
row(6, {"10": 1, "08": -1}, m03)    # U5: m10 = m08 + m03
m = np.linalg.solve(A, b)           # one solve, three right-hand sides (A, B, C)
res = pd.DataFrame(m, index=["S" + n for n in names], columns=["mA", "mB", "mC"])
res["F"] = res.sum(axis=1); res["wA"] = res.mA / res.F
display(res.round(2))
print("condition number of A:", round(np.linalg.cond(A), 1))
""")
nb.md("## Exercise 4 – heater after U2")
nb.code(r"""
def solve_net(dT=0.0):
    xw, _ = wegstein(make_g(dT=dT), x0, tol=1e-9)
    S04 = from_vector(xw)
    S06 = mixer(mixer(S01, S04), S02)
    S06h = stream(S06["F"], S06["w"], S06["T"] + dT, S06["cp"])
    S07, S08 = splitter(S06h, [0.6, 0.4]); _, S09 = splitter(S07, [0.4, 0.6]); S10 = mixer(S08, S03)
    return S04, S06, S09, S10

base = solve_net(0.0); heat = solve_net(20.0)
for lab, b0, h0 in zip(["S04", "S06 (heater inlet)", "S09", "S10"], base, heat):
    print(f"{lab:20s} T: {b0['T']:.2f} -> {h0['T']:.2f} K  (+{h0['T'] - b0['T']:.2f})")
Q = heat[1]["F"] * heat[1]["cp"] * 20 / 3.6e6
print(f"heat duty Q = {Q:.2f} kW; amplification 1/(1-0.24) = {1 / 0.76:.3f}")
""")
nb.md("## Exercise 5 – one Wegstein step by hand, and its geometry")
nb.code(r"""
g1 = lambda x: 0.24 * (1750 + x)          # total flow of S04 around the loop
x0_, x1_ = 0.0, g1(0.0)
s = (g1(x1_) - g1(x0_)) / (x1_ - x0_); q = s / (s - 1)
x2_ = q * x1_ + (1 - q) * g1(x1_)
print(f"x1 = {x1_:.1f}, g(x1) = {g1(x1_):.1f}, s = {s:.3f}, q = {q:.4f}, x2 = {x2_:.2f}")

xx = np.linspace(0, 700, 50)
fig, ax = plt.subplots(figsize=(4.6, 3.8))
ax.plot(xx, xx, "k-", lw=0.8, label="$y = x$")
ax.plot(xx, g1(xx), "C0-", label="$y = g(x)$")
x = 0.0
for _ in range(4):        # successive-substitution staircase
    ax.plot([x, x], [x if _ else 0, g1(x)], "C1-", lw=1)
    ax.plot([x, g1(x)], [g1(x), g1(x)], "C1-", lw=1)
    x = g1(x)
ax.plot([], [], "C1-", label="successive substitution")
ax.plot([x1_, x2_], [g1(x1_), x2_], "C3--", lw=1.5, label="Wegstein secant step")
ax.plot(x2_, x2_, "C3o")
ax.annotate("fixed point\n552.6 kg/h", (x2_, x2_), (560, 330), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_xlabel("guess $x = F_{04}$ [kg/h]"); ax.set_ylabel("calculated $g(x)$ [kg/h]")
ax.set_xlim(0, 700); ax.set_ylim(0, 700); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "wegstein_graph.pdf"); plt.show()
""")
nb.write()
