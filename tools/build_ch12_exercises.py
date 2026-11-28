from nbtools import Notebook

nb = Notebook("ch12_exercises", "ch12")
nb.md(r"""
# Model-based design of experiments – solutions of the exercises

Companion to `ch12_model_based_doe.ipynb`.
""")
nb.setup("import itertools\nfrom matplotlib.patches import Ellipse\nfrom scipy.optimize import least_squares\n"
         "from scipy.integrate import solve_ivp\n"
         "from designopt.kinetics import BatchKinetics, THETA_TRUE, THETA_NAMES, d_criterion, a_criterion, e_criterion\n"
         "from designopt.cstr import R_GAS\n")
nb.code(r"""
model = BatchKinetics(); SIGMA = 0.02; theta0 = THETA_TRUE
T_cand = np.arange(320.0, 361.0, 5.0); t_grid = np.arange(2.0, 121.0, 2.0); N_SAMPLES = 8
t_conv = np.arange(15, 121, 15.0); conv = [(330.0, t_conv), (340.0, t_conv), (350.0, t_conv)]
def make_info(theta, outputs=(0, 1), mdl=model):
    out = {}
    for T in T_cand:
        S = mdl.sensitivities(theta, T, t_grid)[:, list(outputs), :]
        out[T] = np.einsum("tij,tik->tjk", S, S) / SIGMA ** 2
    return out
def _batch(F):
    sign, ld = np.linalg.slogdet(F)
    return np.where(sign > 0, ld, -np.inf)
def _A(F):
    ev = np.linalg.eigvalsh(F)
    with np.errstate(all="ignore"):
        out = -np.sum(1.0 / ev, axis=-1)
    return np.where(ev[..., 0] > 1e-12 * ev[..., -1], out, -np.inf)
CRIT = {"D": _batch, "A": _A, "E": lambda F: np.linalg.eigvalsh(F)[..., 0]}
def pick_times(temps, info, crit="D", min_gap=0.0, F0=None, ridge=1e-6):
    J = CRIT[crit]; p = next(iter(info.values())).shape[1]
    base = (np.zeros((p, p)) if F0 is None else F0) + ridge * np.eye(p)
    sel = [[] for _ in temps]; F = base.copy()
    def allowed(cur):
        m = np.ones(len(t_grid), bool)
        for j in cur: m &= np.abs(t_grid - t_grid[j]) >= max(min_gap, 1e-9) - 1e-9 if min_gap > 0 else (np.arange(len(t_grid)) != j)
        return m
    for _ in range(N_SAMPLES * len(temps)):
        best = None
        for r, T in enumerate(temps):
            if len(sel[r]) == N_SAMPLES: continue
            m = allowed(sel[r])
            if not m.any(): continue
            v = J(F + info[T]); v[~m] = -np.inf; k = int(np.argmax(v))
            if best is None or v[k] > best[0]: best = (v[k], r, k)
        if best is None: break
        _, r, k = best; sel[r].append(k); F = F + info[temps[r]][k]
    improved = True
    while improved:
        improved = False
        for r, T in enumerate(temps):
            for i in range(len(sel[r])):
                rest = sel[r][:i] + sel[r][i + 1:]
                Fm = F - info[T][sel[r][i]]
                v = J(Fm + info[T]); v[~allowed(rest)] = -np.inf; k = int(np.argmax(v))
                if v[k] > J(F[None])[0] + 1e-9:
                    sel[r][i] = k; F = Fm + info[T][k]; improved = True
    return sel, F - ridge * np.eye(p)
def best_design(info, crit="D", n_runs=3, min_gap=0.0, F0=None):
    best = None
    for temps in itertools.combinations_with_replacement(T_cand, n_runs):
        sel, F = pick_times(temps, info, crit, min_gap, F0)
        v = CRIT[crit](((F0 if F0 is not None else 0) + F)[None])[0]
        if best is None or v > best[0]: best = (v, temps, sel)
    return [(T, np.sort(t_grid[s])) for T, s in zip(best[1], best[2])]
def describe(name, design, theta=theta0, outputs=(0, 1)):
    F = fim(theta, design, outputs); C = np.linalg.inv(F); sd = np.sqrt(np.diag(C))
    print(f"{name}: logdet F = {d_criterion(F):.2f}, tr F^-1 = {np.trace(C):.4f}, lambda_min = {e_criterion(F):.1f}")
    for T, t in design: print(f"   T = {T:.0f} K: {t.astype(int).tolist()}")
    print("   std errors:", sd.round(4))
    return F, C, sd
def fim(theta, design, outputs=(0, 1), mdl=model):
    F = 0
    for T, t in design:
        S = mdl.sensitivities(theta, T, np.sort(t))[:, list(outputs), :]
        Q = S.reshape(-1, len(theta)); F = F + Q.T @ Q / SIGMA ** 2
    return F
info = make_info(theta0)
dopt = best_design(info, "D")
F_D, C_D, sd_D = describe("D-optimal", dopt)
""")
nb.md("## Exercise 1 – A- and E-optimal designs")
nb.code(r"""
designs = {"D": dopt}
for c in ("A", "E"):
    designs[c] = best_design(info, c)
res = {}
for c, d in designs.items():
    F, C, sd = describe(f"{c}-optimal", d)
    res[c] = (F, C, sd)
    print(f"   D-efficiency = {np.exp((d_criterion(F) - d_criterion(F_D)) / 4):.3f}")
def ellipse(ax, C, centre, i, j, **kw):
    sub = C[np.ix_([i, j], [i, j])]; vals, vecs = np.linalg.eigh(sub)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])); w, h = 2 * np.sqrt(5.991 * vals[::-1])
    ax.add_patch(Ellipse(centre[[i, j]], w, h, angle=angle, fill=False, **kw))
F_c = fim(theta0, conv); C_c = np.linalg.inv(F_c)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, (i, j) in zip(axs, [(0, 2), (1, 3)]):
    for (lab, C), col in zip([("conventional", C_c), ("D-optimal", res["D"][1]), ("A-optimal", res["A"][1]), ("E-optimal", res["E"][1])],
                             ["C3", "C0", "C2", "C1"]):
        ellipse(ax, C, theta0, i, j, color=col, lw=1.5, label=lab)
    ax.plot(*theta0[[i, j]], "k+", ms=10); ax.autoscale_view()
    s = np.sqrt(np.diag(C_c)); ax.set_xlim(theta0[i] - 2.8 * s[i], theta0[i] + 2.8 * s[i]); ax.set_ylim(theta0[j] - 2.8 * s[j], theta0[j] + 2.8 * s[j])
    ax.set_xlabel(THETA_NAMES[i]); ax.set_ylabel(THETA_NAMES[j])
axs[0].legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "criteria_ellipses.pdf"); plt.show()
""")
nb.md("## Exercise 2 – reference temperature 300 K")
nb.code(r"""
names = ["lnk1", "lnk2", "Ea1", "Ea2"]
def corr_of(mdl, theta):
    C = np.linalg.inv(fim(theta, conv, mdl=mdl)); sd = np.sqrt(np.diag(C)); return pd.DataFrame(C / np.outer(sd, sd), index=names, columns=names), sd
m300 = BatchKinetics(T_ref=300.0)
shift = (1 / 300.0 - 1 / 340.0) * 1e4 / R_GAS
theta300 = theta0 - np.array([theta0[2] * shift, theta0[3] * shift, 0, 0])   # same k(T) as before
print("check, same k at 330 K:", np.allclose(model.rate_constants(theta0, 330.0), m300.rate_constants(theta300, 330.0)))
for name, mdl, th in [("T_ref = 340 K", model, theta0), ("T_ref = 300 K", m300, theta300)]:
    corr, sd = corr_of(mdl, th)
    print(f"{name}: std errors {sd.round(4)}"); print(corr.round(3))
""")
nb.md("## Exercise 3 – only $c_C$ is measured")
nb.code(r"""
info_C = make_info(theta0, outputs=(1,))
dopt_C = best_design(info_C, "D")
F_C, C_C, sd_C = describe("D-optimal, c_C only", dopt_C, outputs=(1,))
print("ratio of std errors (c_C only / both outputs):", (sd_C / sd_D).round(2))
F_Cconv = fim(theta0, conv, outputs=(1,)); print("conventional, c_C only: std errors", np.sqrt(np.diag(np.linalg.inv(F_Cconv))).round(4))
""")
nb.md("## Exercise 4 – samples at least 8 min apart")
nb.code(r"""
dopt_gap = best_design(info, "D", min_gap=8.0)
F_g, C_g, sd_g = describe("D-optimal, gap >= 8 min", dopt_gap)
print(f"D-efficiency relative to the unconstrained design: {np.exp((d_criterion(F_g) - d_criterion(F_D)) / 4):.3f}")
""")
nb.md("## Exercise 5 – one more sequential cycle")
nb.code(r"""
def residuals(theta, design, data):
    return np.concatenate([(model.simulate(theta, T, t) - y).ravel() for (T, t), y in zip(design, data)]) / SIGMA
# the sequential design of the chapter (first run at 340 K, two designed runs)
seq = [(340.0, t_conv), (320.0, np.array([28, 30, 32, 112, 114, 116, 118, 120.0])), (360.0, np.array([2, 4, 6, 10, 12, 14, 16, 18.0]))]
rng = np.random.default_rng(7)
data = [model.simulate(theta0, T, t) + rng.normal(0, SIGMA, (len(t), 2)) for T, t in seq]
fit = least_squares(residuals, np.array([np.log(0.05), np.log(0.05), 6.0, 8.0]), args=(seq, data))
J = fit.jac; C3 = np.linalg.inv(J.T @ J)
print("estimate from 3 runs:", fit.x.round(3), " true:", theta0.round(3))
print("std errors (from the fit):", np.sqrt(np.diag(C3)).round(4))
F3_hat = fim(fit.x, seq)
info_hat = make_info(fit.x)
best4 = None
for T in T_cand:
    sel, F = pick_times((T,), info_hat, "D", F0=F3_hat)
    v = d_criterion(F3_hat + F)
    if best4 is None or v > best4[0]: best4 = (v, T, np.sort(t_grid[sel[0]]))
run4 = (best4[1], best4[2])
print(f"fourth run: T = {run4[0]:.0f} K, samples {run4[1].astype(int).tolist()}")
for name, d in [("3 runs", seq), ("4 runs", seq + [run4]), ("D-optimal 3 runs", dopt)]:
    F = fim(theta0, d); print(f"{name:16s}: logdet F = {d_criterion(F):.2f}, std errors {np.sqrt(np.diag(np.linalg.inv(F))).round(4)}")
""")
nb.md("## Exercise 6 – discriminating the rival mechanism C + B → D")
nb.code(r"""
class RivalKinetics(BatchKinetics):
    def simulate(self, theta, T, times):
        k1, k2 = self.rate_constants(theta, T)
        def rhs(_, c):
            cA, cB, cC, _ = c; r1, r2 = k1 * cA * cB, k2 * cC * cB
            return [-r1, -r1 - r2, r1 - r2, r2]
        times = np.asarray(times, float)
        sol = solve_ivp(rhs, (0, times.max()), [self.cA0, self.cB0, 0, 0], t_eval=times, method="LSODA", rtol=1e-8, atol=1e-10)
        return sol.y[[0, 2]].T
rival = RivalKinetics()
# fit the rival model to the (noise-free) predictions of the true model on the conventional design
y_conv = [model.simulate(theta0, T, t) for T, t in conv]
rf = least_squares(lambda th: np.concatenate([(rival.simulate(th, T, t) - y).ravel() for (T, t), y in zip(conv, y_conv)]) / SIGMA, theta0)
theta_r = rf.x
print("rival parameters fitted to the conventional design:", theta_r.round(3), f" RMS misfit / sigma = {np.sqrt(np.mean(rf.fun ** 2)):.2f}")
best = None; diffs = {}
for T in T_cand:
    d = ((model.simulate(theta0, T, t_grid) - rival.simulate(theta_r, T, t_grid)) ** 2).sum(axis=1) / SIGMA ** 2
    idx = np.argsort(d)[-N_SAMPLES:]; v = d[idx].sum(); diffs[T] = d
    if best is None or v > best[0]: best = (v, T, np.sort(t_grid[idx]))
print(f"best discriminating run: T = {best[1]:.0f} K, samples {best[2].astype(int).tolist()}, sum of squared differences / sigma^2 = {best[0]:.1f}")
for T in (320.0, 340.0, 360.0):
    print(f"   T = {T:.0f} K: best 8 samples give {np.sort(diffs[T])[-8:].sum():.1f}")
tf_ = np.linspace(0.5, 120, 240)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for ax, T in zip(axs, [340.0, best[1]]):
    y1 = model.simulate(theta0, T, tf_); y2 = rival.simulate(theta_r, T, tf_)
    ax.plot(tf_, y1[:, 1], "C1", label="$c_C$, C → D"); ax.plot(tf_, y2[:, 1], "C1--", label="$c_C$, C + B → D")
    ax.plot(tf_, y1[:, 0], "C0", label="$c_A$, C → D"); ax.plot(tf_, y2[:, 0], "C0--", label="$c_A$, C + B → D")
    if T == best[1]:
        for tt in best[2]: ax.axvline(tt, color="grey", lw=0.4, zorder=0)
    ax.set_title(f"T = {T:.0f} K", fontsize=9); ax.set_xlabel("time [min]")
axs[0].set_ylabel("concentration [mol/L]"); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "discrimination.pdf"); plt.show()
""")
nb.write()
