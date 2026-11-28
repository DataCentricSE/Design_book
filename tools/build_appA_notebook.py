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
nb.md("""
---
# Solutions of the exercises

## Exercise 1 – dew point with `brentq`
""")
nb.code(r"""
P = 760.0
def T_dew(yB):
    f = lambda T: yB * P / psat("benzene", T) + (1 - yB) * P / psat("toluene", T) - 1
    return brentq(f, 60, 130)
def T_bub(xB):
    return brentq(lambda T: xB * psat("benzene", T) + (1 - xB) * psat("toluene", T) - P, 60, 130)
for y in [0.0, 0.25, 0.5, 0.75, 1.0]:
    print(f"y_B = {y:.2f}: T_dew = {T_dew(y):6.2f} °C;  x_B = {y:.2f}: T_bubble = {T_bub(y):6.2f} °C")
""")
nb.md("## Exercise 2 – LSODA versus RK45")
nb.code(r"""
for method in ["RK45", "LSODA", "BDF", "Radau"]:
    s_ = solve_ivp(rhs, (0, 20), [1.0, 0.0, 0.0], method=method, rtol=1e-8, atol=1e-10)
    print(f"{method:6s}: nfev = {s_.nfev:5d}, steps = {s_.t.size - 1:4d}, c(20) = {s_.y[:, -1].round(6)}")
# a stiff variant: k2 = 1000 1/h
for method in ["RK45", "LSODA"]:
    s_ = solve_ivp(lambda t, c: rhs(t, c, 0.5, 1000.0), (0, 20), [1.0, 0.0, 0.0], method=method, rtol=1e-8, atol=1e-10)
    print(f"stiff, {method:6s}: nfev = {s_.nfev}")
""")
nb.md("## Exercise 3 – CSTR residence time for maximum B")
nb.code(r"""
k1, k2 = 0.5, 0.2
cB_cstr = lambda tau: k1 * tau / ((1 + k1 * tau) * (1 + k2 * tau))
r = minimize(lambda v: -cB_cstr(v[0]), x0=[1.0], bounds=[(0, 50)])
print(f"CSTR: tau* = {r.x[0]:.3f} h (analytic {1 / np.sqrt(k1 * k2):.3f}), c_B,max = {-r.fun:.4f} mol/L")
print(f"batch: t* = {t_max:.3f} h, c_B,max = {(k1 / k2) ** (k2 / (k2 - k1)):.4f} mol/L")
""")
nb.md("## Exercise 4 – a MATLAB script and its Python translation (isothermal flash)")
nb.code(r"""
# MATLAB:
#   z = [0.5 0.5]; T = 95; P = 760;
#   K = psat(T) / P;
#   rr = @(v) sum(z .* (K - 1) ./ (1 + v * (K - 1)));
#   v = fzero(rr, [0 1]);
#   x = z ./ (1 + v * (K - 1)); y = K .* x;
z = np.array([0.5, 0.5]); T = 95.0
K = np.array([psat("benzene", T), psat("toluene", T)]) / P
rr = lambda v: np.sum(z * (K - 1) / (1 + v * (K - 1)))
v = brentq(rr, 0, 1)
x = z / (1 + v * (K - 1)); y = K * x
print(f"V/F = {v:.3f}, x = {x.round(4)}, y = {y.round(4)}")
""")
nb.write()
