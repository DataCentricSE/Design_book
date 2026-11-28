from nbtools import Notebook

nb = Notebook("appA_python", "appA")
nb.md(r"""
# Appendix A – Python for Process Engineers

A quick tour of the tools used in the book: NumPy arrays, Matplotlib, algebraic equations,
ODEs and optimisation. Each section is a small process-engineering task.
""")
nb.setup("from scipy.optimize import fsolve, brentq, minimize\nfrom scipy.integrate import solve_ivp\n")
nb.md(r"""
## 1. NumPy: vectorised calculations

Antoine equation for benzene and toluene ($\log_{10} p^\circ$ [mmHg] $= A - B/(C + T)$, $T$ in °C)
and the bubble-point curve of an ideal mixture at 760 mmHg.
""")
nb.code(r"""
antoine = {"benzene": (6.90565, 1211.033, 220.790), "toluene": (6.95464, 1344.800, 219.482)}
psat = lambda comp, T: 10 ** (antoine[comp][0] - antoine[comp][1] / (antoine[comp][2] + T))
T = np.linspace(80, 111, 7)                       # one array, no loop
print(pd.DataFrame({"T [C]": T, "p_B [mmHg]": psat("benzene", T), "p_T [mmHg]": psat("toluene", T)}).round(1))
""")
nb.md("## 2. Algebraic equations: bubble-point temperature")
nb.code(r"""
def bubble_T(x_B, P=760.0):
    f = lambda T: x_B * psat("benzene", T) + (1 - x_B) * psat("toluene", T) - P
    return brentq(f, 60, 130)                     # bracketing root finder
xs = np.linspace(0, 1, 21)
Tb = np.array([bubble_T(x) for x in xs])
ys = xs * psat("benzene", Tb) / 760
print(f"bubble point of an equimolar mixture: {bubble_T(0.5):.2f} C")
# a system of equations with fsolve: flash at 95 C, 760 mmHg, z_B = 0.5
z, Tf = 0.5, 95.0
K = np.array([psat("benzene", Tf), psat("toluene", Tf)]) / 760
def rachford_rice(v):
    return [np.sum(np.array([z, 1 - z]) * (K - 1) / (1 + v[0] * (K - 1)))]
psi = fsolve(rachford_rice, [0.5])[0]
print(f"vapour fraction at 95 C: {psi:.3f}")
""")
nb.md("## 3. Plotting with Matplotlib")
nb.code(r"""
fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
axs[0].plot(xs, Tb, label="bubble point"); axs[0].plot(ys, Tb, label="dew point")
axs[0].set_xlabel("mole fraction of benzene"); axs[0].set_ylabel("T [°C]"); axs[0].legend()
axs[1].plot(xs, ys); axs[1].plot([0, 1], [0, 1], "k:", lw=0.8)
axs[1].set_xlabel("x"); axs[1].set_ylabel("y"); axs[1].set_aspect("equal")
fig.tight_layout(); fig.savefig(FIG / "txy.pdf"); plt.show()
""")
nb.md(r"""
## 4. ODEs: a batch reactor with `solve_ivp`

$A \to B \to C$, $k_1 = 0.5$ 1/h, $k_2 = 0.2$ 1/h.
""")
nb.code(r"""
def rhs(t, c, k1=0.5, k2=0.2):
    cA, cB, cC = c
    return [-k1 * cA, k1 * cA - k2 * cB, k2 * cB]
sol = solve_ivp(rhs, (0, 20), [1.0, 0.0, 0.0], dense_output=True, rtol=1e-8)
t = np.linspace(0, 20, 200); c = sol.sol(t)
t_max = np.log(0.5 / 0.2) / (0.5 - 0.2)
print(f"maximum of B at t = {t[c[1].argmax()]:.2f} h (analytic {t_max:.2f} h)")
""")
nb.md("## 5. Optimisation: the same maximum with `minimize`")
nb.code(r"""
res = minimize(lambda t: -sol.sol(t[0])[1], x0=[1.0], bounds=[(0, 20)])
print(f"t* = {res.x[0]:.3f} h, c_B,max = {-res.fun:.4f} mol/L")
""")
nb.md(r"""
## Exercises
1. Add the dew-point temperature as a function of $y$ using `brentq`.
2. Solve the batch reactor with `method="LSODA"` and compare the number of function evaluations.
3. Find the residence time that maximises $c_B$ in a CSTR for the same reactions.
""")
nb.write()
