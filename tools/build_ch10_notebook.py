from nbtools import Notebook

nb = Notebook("ch12_reactor_design", "ch10")
nb.md(r"""
# Chapter 12 – Reactor Design and Kinetic Parameter Estimation

1. Identifying the reaction order: integral and differential methods
2. Arrhenius parameters from rate constants at several temperatures
3. Simultaneous nonlinear estimation of the A + B → C → D kinetics; parameter correlation
4. CSTR or PFR? Yield of an intermediate, and the Levenspiel plot
5. Optimal number of tanks in a CSTR cascade
6. Multiple steady states of an adiabatic CSTR
""")
nb.setup("from scipy.optimize import least_squares, brentq, minimize_scalar\n"
         "from scipy.integrate import solve_ivp\n"
         "from designopt import CSTRModel, BatchKinetics\n"
         "from designopt.kinetics import THETA_TRUE\n"
         "from designopt.cstr import R_GAS\n")
nb.md(r"""
## 1. Reaction order from batch data

Synthetic batch data for $A \to$ products, $c_{A0} = 1$ mol/L, true kinetics second order with
$k = 0.05$ L/(mol min), 3 % multiplicative measurement noise.
""")
nb.code(r"""
rng = np.random.default_rng(3)
t = np.arange(0, 121, 10.0)
cA_true = 1.0 / (1.0 + 0.05 * t)
cA = cA_true * (1 + 0.03 * rng.standard_normal(t.size))
def linfit(x, y):
    p = np.polyfit(x, y, 1); r2 = 1 - np.sum((y - np.polyval(p, x)) ** 2) / np.sum((y - y.mean()) ** 2)
    return p, r2
p0, r0 = linfit(t, cA); p1, r1 = linfit(t, np.log(cA)); p2, r2 = linfit(t, 1 / cA)
print(f"zero order   (c_A vs t):    R2 = {r0:.4f}")
print(f"first order  (ln c_A vs t): R2 = {r1:.4f}, k = {-p1[0]:.4f} 1/min")
print(f"second order (1/c_A vs t):  R2 = {r2:.4f}, k = {p2[0]:.4f} L/(mol min)")
# differential method: ln(-dc/dt) = ln k + n ln c
dcdt = np.gradient(cA, t)
mask = dcdt < 0
pn = np.polyfit(np.log(cA[mask]), np.log(-dcdt[mask]), 1)
print(f"differential method: n = {pn[0]:.2f}, k = {np.exp(pn[1]):.4f}")
fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
for ax, y, lab in zip(axs, [cA, np.log(cA), 1 / cA], ["$c_A$", r"$\ln c_A$", "$1/c_A$"]):
    p, r = linfit(t, y); ax.plot(t, y, "o", ms=4); ax.plot(t, np.polyval(p, t), "-")
    ax.set_xlabel("t [min]"); ax.set_ylabel(lab); ax.set_title(f"$R^2$ = {r:.3f}", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "order_test.pdf"); plt.show()
""")
nb.md(r"""
## 2. Arrhenius plot

Rate constants of a reaction estimated at five temperatures (true $E_a = 60$ kJ/mol).
""")
nb.code(r"""
T = np.array([310.0, 320, 330, 340, 350])
k_true = 0.05 * np.exp(-60e3 / R_GAS * (1 / T - 1 / 330))
k_meas = k_true * (1 + 0.05 * rng.standard_normal(T.size))
p, r2 = linfit(1 / T, np.log(k_meas))
Ea = -p[0] * R_GAS
_, C = np.polyfit(1 / T, np.log(k_meas), 1, cov=True)
print(f"Ea = {Ea / 1e3:.1f} +/- {np.sqrt(C[0, 0]) * R_GAS / 1e3:.1f} kJ/mol,  ln k0 = {p[1]:.2f} +/- {np.sqrt(C[1, 1]):.2f}")
print(f"correlation of ln k0 and Ea estimates: {C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]):.4f}")
x = 1 / T - 1 / 330
_, Cc = np.polyfit(x, np.log(k_meas), 1, cov=True)
print(f"centred at 330 K: correlation of ln k_ref and Ea: {Cc[0, 1] / np.sqrt(Cc[0, 0] * Cc[1, 1]):.4f}")
""")
nb.md(r"""
## 3. Simultaneous estimation of the network kinetics

Batch runs at 320, 340 and 360 K, $c_A$ and $c_C$ measured every 10 min for 2 h
($\sigma = 0.02$ mol/L). Unknowns: $\theta = [\ln k_{1,\mathrm{ref}}, \ln k_{2,\mathrm{ref}}, E_{a1}/10^4, E_{a2}/10^4]$.
""")
nb.code(r"""
bk = BatchKinetics()
times = np.arange(10, 121, 10.0)
temps = [320.0, 340.0, 360.0]
sigma = 0.02
data = {T: bk.simulate(THETA_TRUE, T, times) + sigma * rng.standard_normal((times.size, 2)) for T in temps}
def residuals(theta):
    return np.concatenate([(bk.simulate(theta, T, times) - data[T]).ravel() for T in temps]) / sigma
theta0 = np.array([np.log(0.05), np.log(0.05), 3.0, 6.0])
fit = least_squares(residuals, theta0)
J = fit.jac; cov = np.linalg.inv(J.T @ J) * (2 * fit.cost / (J.shape[0] - J.shape[1]))
se = np.sqrt(np.diag(cov)); corr = cov / np.outer(se, se)
names = ["ln k1ref", "ln k2ref", "Ea1/1e4", "Ea2/1e4"]
print(pd.DataFrame({"true": THETA_TRUE, "estimate": fit.x, "std. error": se,
                    "95% CI low": fit.x - 1.96 * se, "95% CI high": fit.x + 1.96 * se}, index=names).round(4))
print(f"\nchi2/dof = {2 * fit.cost / (J.shape[0] - J.shape[1]):.2f},  function evaluations: {fit.nfev}")
print("\ncorrelation matrix:"); print(pd.DataFrame(corr, index=names, columns=names).round(3))
""")
nb.code(r"""
fig, axs = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
tt = np.linspace(1, 120, 120)
for ax, T in zip(axs, temps):
    y = bk.simulate(fit.x, T, tt)
    ax.plot(times, data[T][:, 0], "o", ms=3, color="C0"); ax.plot(tt, y[:, 0], "C0", label="$c_A$")
    ax.plot(times, data[T][:, 1], "s", ms=3, color="C1"); ax.plot(tt, y[:, 1], "C1", label="$c_C$")
    ax.set_title(f"T = {T:.0f} K", fontsize=9); ax.set_xlabel("t [min]")
axs[0].set_ylabel("c [mol/L]"); axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "kinetic_fit.pdf"); plt.show()
""")
nb.code(r"""
# the same fit with the classical (uncentred) Arrhenius form k = k0 exp(-Ea/RT)
def to_uncentred(theta):
    lnk0_1 = theta[0] + theta[2] * 1e4 / (R_GAS * bk.T_ref)
    lnk0_2 = theta[1] + theta[3] * 1e4 / (R_GAS * bk.T_ref)
    return np.array([lnk0_1, lnk0_2, theta[2], theta[3]])
eps = 1e-6
Jt = np.array([(to_uncentred(fit.x + eps * e) - to_uncentred(fit.x - eps * e)) / (2 * eps) for e in np.eye(4)]).T
cov_u = Jt @ cov @ Jt.T; se_u = np.sqrt(np.diag(cov_u))
print("uncentred parametrisation: corr(ln k0_1, Ea1) =", round(cov_u[0, 2] / (se_u[0] * se_u[2]), 5),
      " corr(ln k0_2, Ea2) =", round(cov_u[1, 3] / (se_u[1] * se_u[3]), 5))
""")
nb.md(r"""
## 4. CSTR or PFR?

Same kinetics at 340 K and $r = 1.2$: yield of the intermediate C against residence time. An ideal
PFR with residence time $\tau$ behaves like a batch reactor after time $\tau$.
""")
nb.code(r"""
m = CSTRModel()
taus = np.linspace(0.5, 120, 240)
Y_cstr = m.yield_C(taus, 340.0, 1.2)
Y_pfr = bk.simulate(THETA_TRUE, 340.0, taus)[:, 1] / bk.cA0
i, j = Y_cstr.argmax(), Y_pfr.argmax()
print(f"CSTR: max yield {Y_cstr[i]:.3f} at tau = {taus[i]:.1f} min")
print(f"PFR:  max yield {Y_pfr[j]:.3f} at tau = {taus[j]:.1f} min")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
axs[0].plot(taus, Y_cstr, label="CSTR"); axs[0].plot(taus, Y_pfr, label="PFR")
axs[0].set_xlabel(r"$\tau$ [min]"); axs[0].set_ylabel("yield of C"); axs[0].legend()
# Levenspiel plot for a single 2nd-order reaction A + B -> C with cB0 = 1.2 cA0, k = 0.1 L/(mol min)
X = np.linspace(0, 0.9, 200); k = 0.1
rate = k * (1 - X) * (1.2 - X)                       # -r_A / c_A0^2, c_A0 = 1 mol/L
inv = 1 / rate
axs[1].plot(X, inv, "k"); Xf = 0.8
axs[1].fill_between(X[X <= Xf], inv[X <= Xf], alpha=0.3, label="PFR")
axs[1].add_patch(plt.Rectangle((0, 0), Xf, 1 / (k * (1 - Xf) * (1.2 - Xf)), fill=False, hatch="//", ec="C1", label="CSTR"))
axs[1].set_xlabel("conversion $X$"); axs[1].set_ylabel(r"$c_{A0}/(-r_A)$ [min]"); axs[1].set_ylim(0, 150); axs[1].legend()
fig.tight_layout(); fig.savefig(FIG / "cstr_vs_pfr.pdf"); plt.show()
tau_cstr = Xf / (k * (1 - Xf) * (1.2 - Xf))
tau_pfr = np.trapezoid(inv[X <= Xf], X[X <= Xf]) if hasattr(np, "trapezoid") else np.trapz(inv[X <= Xf], X[X <= Xf])
print(f"X = {Xf}: tau_CSTR = {tau_cstr:.1f} min, tau_PFR = {tau_pfr:.1f} min, ratio {tau_cstr / tau_pfr:.2f}")
""")
nb.md(r"""
## 5. CSTR cascade: optimal number of tanks

First-order reaction, $k = 0.1$ 1/min, $Q = 1$ m³/min, conversion 95 %. Each tank costs
$C_0 + C_1 V^{0.6}$ with $C_0 = 40$ and $C_1 = 10$ (k€).
""")
nb.code(r"""
k, Q, X = 0.1, 1.0, 0.95
C0, C1 = 40.0, 10.0
rows = []
for N in range(1, 11):
    Vtank = Q / k * ((1 - X) ** (-1 / N) - 1)
    rows.append([N, Vtank, N * Vtank, N * (C0 + C1 * Vtank ** 0.6)])
casc = pd.DataFrame(rows, columns=["N", "V per tank [m3]", "total V [m3]", "cost [kEUR]"]).set_index("N")
print(casc.round(1))
print("PFR volume:", round(-Q / k * np.log(1 - X), 1), "m3;  optimal N =", casc["cost [kEUR]"].idxmin())
""")
nb.md(r"""
## 6. Multiple steady states of an adiabatic CSTR

Exothermic first-order reaction, $k = \exp(25 - 10^4/T)$ 1/min, $\tau = 10$ min, feed at
300 K, adiabatic temperature rise 200 K. Steady state: heat generated = heat removed,
$\Delta T_{ad}\,X(T) = T - T_0$, with $X(T) = k\tau/(1 + k\tau)$.
""")
nb.code(r"""
def X_of_T(T, tau=10.0): kt = np.exp(25 - 1e4 / T) * tau; return kt / (1 + kt)
dTad, T0 = 200.0, 300.0
Tg = np.linspace(290, 520, 2000)
G, Rm = dTad * X_of_T(Tg), Tg - T0
s = np.sign(G - Rm); roots = []
for a, b in zip(Tg[:-1][s[:-1] != s[1:]], Tg[1:][s[:-1] != s[1:]]):
    roots.append(brentq(lambda T: dTad * X_of_T(T) - (T - T0), a, b))
eps = 1e-3
for Ts in roots:
    slope_G = dTad * (X_of_T(Ts + eps) - X_of_T(Ts - eps)) / (2 * eps)
    print(f"T = {Ts:6.1f} K, X = {X_of_T(Ts):.3f}, dG/dT = {slope_G:.2f} -> {'stable' if slope_G < 1 else 'unstable'}")
fig, ax = plt.subplots(figsize=(5, 3.3))
ax.plot(Tg, G, label="heat generation $G(T)$"); ax.plot(Tg, Rm, label="heat removal $R(T)$")
for T0b in [280, 320]:
    ax.plot(Tg, Tg - T0b, "C1:", lw=0.8)
ax.plot(roots, [r - T0 for r in roots], "ko")
ax.set_xlabel("T [K]"); ax.set_ylabel("[K]"); ax.set_ylim(0, 220); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "multiple_steady_states.pdf"); plt.show()
""")
nb.code(r"""
# ignition and extinction: steady states as a function of the feed temperature
T0s = np.linspace(150, 350, 401); branches = []
for T0b in T0s:
    f = lambda T: dTad * X_of_T(T) - (T - T0b)
    Tg2 = np.linspace(T0b, T0b + dTad + 1, 3000); v = f(Tg2)
    for a, b, va, vb in zip(Tg2[:-1], Tg2[1:], v[:-1], v[1:]):
        if va * vb < 0: branches.append((T0b, brentq(f, a, b)))
br = np.array(branches)
multi = sorted(set(np.round(br[:, 0], 2)[[np.sum(np.isclose(br[:, 0], x)) == 3 for x in br[:, 0]]]))
print(f"three steady states for feed temperatures between {min(multi):.1f} and {max(multi):.1f} K")
""")
nb.code(r"""
# cascade: volume and cost as a function of the number of tanks
fig, ax = plt.subplots(figsize=(5, 3.1))
ax.bar(casc.index, casc["total V [m3]"], color="#d6eaf8", edgecolor="C0", label="total volume")
ax.axhline(-Q / k * np.log(1 - X), color="C0", ls="--", lw=1, label="PFR volume")
ax.set_xlabel("number of tanks $N$"); ax.set_ylabel("volume [m$^3$]")
ax2 = ax.twinx(); ax2.plot(casc.index, casc["cost [kEUR]"], "o-", color="C3", label="cost")
ax2.set_ylabel("cost [k€]", color="C3")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center")
fig.tight_layout(); fig.savefig(FIG / "cascade_cost.pdf"); plt.show()
""")
nb.md(r"""
## 7. Reversible exothermic reaction: equilibrium, optimal temperature, adiabatic beds

A ⇌ B, first order in both directions, $k_1 = 0.5\exp[-E_1/R\,(1/T - 1/600)]$ 1/s with
$E_1 = 60$ kJ/mol, equilibrium constant $K = 9\exp[-\Delta H/R\,(1/T-1/600)]$ with
$\Delta H = -80$ kJ/mol. Rate per unit feed concentration: $r = k_1[(1-X) - X/K]$.
""")
nb.code(r"""
E1, dH, Tr = 60e3, -80e3, 600.0
k1 = lambda T: 0.5 * np.exp(-E1 / R_GAS * (1 / T - 1 / Tr))
Keq = lambda T: 9.0 * np.exp(-dH / R_GAS * (1 / T - 1 / Tr))
rate = lambda X, T: k1(T) * ((1 - X) - X / Keq(T))
Xeq = lambda T: Keq(T) / (1 + Keq(T))
Ts = np.linspace(520, 800, 400)
Xg = np.linspace(0.01, 0.97, 60)
T_opt = [minimize_scalar(lambda T: -rate(x, T), bounds=(450, 900), method="bounded").x for x in Xg]
for x, T in zip(Xg[::10], T_opt[::10]):
    print(f"X = {x:.2f}: optimal T = {T:.0f} K, equilibrium T = {brentq(lambda T: Xeq(T) - x, 300, 2000):.0f} K")
""")
nb.md(r"""
### Two adiabatic beds with intercooling (Exercise 6)

Inlet 600 K, adiabatic temperature rise $\Delta T_{ad} = 200$ K, each bed is run to 95 % of the
equilibrium conversion at its outlet temperature, intercooling back to 600 K.
""")
nb.code(r"""
dTad, Tin = 200.0, 600.0
def bed(X_in, T_in, approach=0.95):
    # outlet of an adiabatic bed: T = T_in + dTad (X - X_in), X = approach * Xeq(T)
    f = lambda X: X - approach * Xeq(T_in + dTad * (X - X_in))
    X_out = brentq(f, X_in, 1.0 - 1e-9)
    return X_out, T_in + dTad * (X_out - X_in)
X1, T1 = bed(0.0, Tin); X2, T2 = bed(X1, Tin); X3, T3 = bed(X2, Tin)
print(f"bed 1: X = {X1:.3f}, T_out = {T1:.1f} K")
print(f"bed 2: X = {X2:.3f}, T_out = {T2:.1f} K")
print(f"bed 3: X = {X3:.3f}, T_out = {T3:.1f} K")
print(f"single bed: X = {X1:.3f};  isothermal equilibrium at 600 K: {Xeq(600):.3f}")
X_ad_eq = brentq(lambda X: X - Xeq(Tin + dTad * X), 0, 1)
print(f"single adiabatic bed at full equilibrium: X = {X_ad_eq:.3f}, T = {Tin + dTad * X_ad_eq:.1f} K")

fig, ax = plt.subplots(figsize=(5.4, 3.8))
TT, XX = np.meshgrid(np.linspace(560, 800, 200), np.linspace(0, 1, 200))
RR = rate(XX, TT); RR[RR <= 0] = np.nan
cs = ax.contour(TT, XX, np.log10(RR), levels=np.arange(-3, 1.5, 0.5), colors="0.75", linewidths=0.6)
ax.clabel(cs, fmt=lambda v: f"$10^{{{v:g}}}$", fontsize=6)
ax.plot(Ts, Xeq(Ts), "k", label="equilibrium $X_{eq}(T)$")
ax.plot(T_opt, Xg, "C2--", label="optimal temperature")
pts = [(Tin, 0, T1, X1), (T1, X1, Tin, X1), (Tin, X1, T2, X2), (T2, X2, Tin, X2), (Tin, X2, T3, X3)]
for n, (ta, xa, tb, xb) in enumerate(pts):
    ax.annotate("", (tb, xb), (ta, xa), arrowprops=dict(arrowstyle="->", color="C3" if n % 2 == 0 else "C0", lw=1.3))
ax.plot([], [], "C3", label="adiabatic bed"); ax.plot([], [], "C0", label="intercooling")
ax.set_xlim(560, 800); ax.set_ylim(0, 1); ax.set_xlabel("T [K]"); ax.set_ylabel("conversion X")
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "equilibrium_beds.pdf"); plt.show()
""")
nb.md("""
---
# Solutions of the chapter exercises

## Exercise 1 – order test with 10 % noise (Monte Carlo over 500 data sets)
""")
nb.code(r"""
rng2 = np.random.default_rng(11)
res = []
for rep in range(500):
    c = cA_true * (1 + 0.10 * rng2.standard_normal(t.size))
    c = np.clip(c, 1e-3, None)
    r = [linfit(t, c)[1], linfit(t, np.log(c))[1], linfit(t, 1 / c)[1]]
    d = np.gradient(c, t); msk = d < 0
    n_diff = np.polyfit(np.log(c[msk]), np.log(-d[msk]), 1)[0] if msk.sum() > 3 else np.nan
    res.append([np.argmax(r), r[1], r[2], n_diff])
res = np.array(res)
print("integral method chooses order 0/1/2 in", [np.mean(res[:, 0] == o).round(3) for o in (0, 1, 2)])
print(f"mean R2: first order {res[:, 1].mean():.3f}, second order {res[:, 2].mean():.3f}")
nd = res[:, 3][~np.isnan(res[:, 3])]
print(f"differential method: n = {np.mean(nd):.2f} +/- {np.std(nd):.2f} (5-95 %: {np.percentile(nd, 5):.2f} .. {np.percentile(nd, 95):.2f})")
# same with 3 % noise for comparison
res3 = []
for rep in range(500):
    c = cA_true * (1 + 0.03 * rng2.standard_normal(t.size)); d = np.gradient(c, t); msk = d < 0
    res3.append(np.polyfit(np.log(c[msk]), np.log(-d[msk]), 1)[0])
print(f"3 % noise, differential method: n = {np.mean(res3):.2f} +/- {np.std(res3):.2f}")
""")
nb.md("## Exercise 2 – estimation from a single temperature")
nb.code(r"""
def residuals_1T(theta, T=340.0):
    return (bk.simulate(theta, T, times) - data[T]).ravel() / sigma
fit1 = least_squares(residuals_1T, theta0)
J1 = fit1.jac
print("singular values of J:", np.linalg.svd(J1, compute_uv=False).round(4))
print("estimates:", fit1.x.round(3), " (true", THETA_TRUE, ")")
F1 = J1.T @ J1
print("condition number of J^T J:", f"{np.linalg.cond(F1):.2e}")
# identifiable subset: only the rate constants at 340 K
J2 = J1[:, :2]; cov2 = np.linalg.inv(J2.T @ J2) * (2 * fit1.cost / (J1.shape[0] - 2))
print("k_ref only: estimates", fit1.x[:2].round(3), "std. errors", np.sqrt(np.diag(cov2)).round(3))
""")
nb.md("## Exercise 3 – CSTR and PFR yield of an intermediate, A → C → D (first order)")
nb.code(r"""
k1_, k2_ = 0.10, 0.02
tau_c = 1 / np.sqrt(k1_ * k2_); Y_c = 1 / (1 + np.sqrt(k2_ / k1_)) ** 2
tau_p = np.log(k1_ / k2_) / (k1_ - k2_); Y_p = (k1_ / k2_) ** (k2_ / (k2_ - k1_))
print(f"CSTR: tau* = {tau_c:.1f} min, Y_max = {Y_c:.3f}, X_A = {k1_ * tau_c / (1 + k1_ * tau_c):.3f}")
print(f"PFR:  tau* = {tau_p:.1f} min, Y_max = {Y_p:.3f}, X_A = {1 - np.exp(-k1_ * tau_p):.3f}")
for ratio in [1.01, 2, 5, 10, 50]:
    kk2 = k1_ / ratio
    print(f"k1/k2 = {ratio:5}: CSTR {1 / (1 + np.sqrt(kk2 / k1_)) ** 2:.3f}, PFR {(ratio) ** (kk2 / (kk2 - k1_)):.3f}")
""")
nb.md("## Exercise 4 – fixed cost at which fewer tanks become optimal")
nb.code(r"""
Vt = lambda N: Q / k * ((1 - X) ** (-1 / N) - 1)
var = lambda N: N * C1 * Vt(N) ** 0.6            # size-dependent part of the cost
C0_12 = var(1) - var(2)                           # cost(1) = cost(2)
C0_23 = var(2) - var(3)
print(f"single tank optimal for C0 > {C0_12:.1f} kEUR;  three tanks optimal for C0 < {C0_23:.1f} kEUR")
for c0 in [10, 20, 40, 60, 80]:
    costs = {N: N * c0 + var(N) for N in range(1, 11)}
    print(f"C0 = {c0:3}: optimal N = {min(costs, key=costs.get)}")
""")
nb.md("## Exercise 5 – residence time and multiplicity")
nb.code(r"""
def n_steady(tau, T0=300.0):
    f = lambda T: dTad_ms * X_of_T(T, tau) - (T - T0)
    Tg2 = np.linspace(T0, T0 + dTad_ms + 1, 4000); v = f(Tg2)
    return [brentq(f, a, b) for a, b, va, vb in zip(Tg2[:-1], Tg2[1:], v[:-1], v[1:]) if va * vb < 0]
dTad_ms = 200.0
taus_ms = np.logspace(-2, 2, 400)
nss = np.array([len(n_steady(tt_)) for tt_ in taus_ms])
lo, hi = taus_ms[nss == 3].min(), taus_ms[nss == 3].max()
print(f"three steady states for {lo:.3f} < tau < {hi:.2f} min")
for tt_ in [0.05, 1.0, 10.0, 100.0]:
    print(f"tau = {tt_:6.2f} min: steady states at", [round(x, 1) for x in n_steady(tt_)])
""")
nb.write()
