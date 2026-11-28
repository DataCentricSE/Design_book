from nbtools import Notebook

nb = Notebook("ch01_introduction", "ch01")
nb.md(r"""
# Chapter 1 – Introduction to Process Design

1. Commitment, cost and flexibility over the course of a project (qualitative curves)
2. Cost-reduction potential versus money spent
3. Life cycle of a technology
4. The spiral model of design
5. Decisions under uncertainty: pay-off table, regret, Laplace and expected value
""")
nb.setup()
nb.md(r"""
## 1. Commitment and cost over a project

The curves are qualitative, after the course slides: commitment to a solution and
system-specific knowledge rise early, freedom to change falls, the money spent rises late.
""")
nb.code(r"""
t = np.linspace(0, 1, 300)
s = lambda t, t0, w: 1 / (1 + np.exp(-(t - t0) / w))
commit = s(t, 0.18, 0.06); cost = s(t, 0.68, 0.09); know = s(t, 0.45, 0.12); flex = 1 - s(t, 0.2, 0.07)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(t, 100 * commit, lw=2, label="commitment to a solution")
ax.plot(t, 100 * cost, lw=2, label="money spent")
ax.plot(t, 100 * know, lw=2, ls="--", label="system-specific knowledge")
ax.plot(t, 100 * flex, lw=2, ls=":", label="freedom to change")
for x, lab in zip([0.0, 0.22, 0.45, 0.72], ["conceptual", "preliminary", "detailed", "construction\n& operation"]):
    ax.axvline(x, color="grey", lw=0.5); ax.text(x + 0.01, 104, lab, fontsize=7, va="bottom")
ax.set_xlim(0, 1); ax.set_ylim(0, 115); ax.set_xticks([]); ax.set_xlabel("progress of the project")
ax.set_ylabel("% of final value"); ax.legend(fontsize=7, loc="center right")
fig.tight_layout(); fig.savefig(FIG / "commitment.pdf"); plt.show()
""")
nb.md("## 2. Cost-reduction potential versus project cost")
nb.code(r"""
phases = ["concept", "design", "procurement", "construction", "start-up"]
spent = np.array([2, 8, 45, 85, 100])           # cumulative project cost, % (qualitative)
potential = np.array([100, 70, 35, 12, 3])      # remaining cost-reduction potential, % (qualitative)
x = np.arange(len(phases))
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar(x - 0.18, spent, 0.36, label="cumulative project cost", color="C0")
ax.bar(x + 0.18, potential, 0.36, label="cost-reduction potential", color="C1")
ax.set_xticks(x, phases); ax.set_ylabel("% (qualitative)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "cost_potential.pdf"); plt.show()
""")
nb.md("## 3. Life cycle of a technology")
nb.code(r"""
t = np.linspace(0, 10, 400)
maturity = 1 / (1 + np.exp(-(t - 4) / 0.8)) - 0.6 / (1 + np.exp(-(t - 8.5) / 0.5))
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(t, maturity, lw=2)
for x, lab in [(1, "concept"), (3.2, "initial\ndevelopment"), (6.2, "operation"), (9.2, "decline")]:
    ax.text(x, -0.15, lab, ha="center", fontsize=8)
ax.annotate("birth", (1.6, 0.02), (0.5, 0.35), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.set_ylim(-0.25, 1.1); ax.set_yticks([0, 1], ["undeveloped", "mature"]); ax.set_xticks([])
ax.set_xlabel("time"); ax.set_ylabel("potential")
fig.tight_layout(); fig.savefig(FIG / "technology_lifecycle.pdf"); plt.show()
""")
nb.md("## 4. The spiral model (Boehm, 1986)")
nb.code(r"""
th = np.linspace(0, 4 * 2 * np.pi, 800); r = 0.15 + th / (2 * np.pi) * 0.25
fig, ax = plt.subplots(figsize=(4.4, 4.4))
ax.plot(r * np.cos(th), r * np.sin(th), "C0", lw=1.5)
ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
q = [("determine objectives,\nalternatives, constraints", -1, 1), ("evaluate alternatives,\nidentify and resolve risks", 1, 1),
     ("develop and verify\nthe next-level product", 1, -1), ("plan the\nnext phase", -1, -1)]
for txt, sx, sy in q:
    ax.text(sx * 0.62, sy * 1.12, txt, ha="center", va="center", fontsize=7.5)
ax.annotate("", (r[-1] * np.cos(th[-1]) + 0.05, r[-1] * np.sin(th[-1]) + 0.15), (r[-1] * np.cos(th[-1]), r[-1] * np.sin(th[-1])),
            arrowprops=dict(arrowstyle="->", color="C0"))
ax.text(0.03, 0.05, "start", fontsize=7)
ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout(); fig.savefig(FIG / "spiral_model.pdf"); plt.show()
""")
nb.md(r"""
## 5. Decisions under uncertainty
""")
nb.code(r"""
V = pd.DataFrame([[4, 4, -2], [0, 3, -1], [1, 5, -3]], index=["d1", "d2", "d3"], columns=["s1", "s2", "s3"])
regret = V.max() - V
table = pd.DataFrame({"maximax": V.max(axis=1), "maximin": V.min(axis=1), "max regret": regret.max(axis=1),
                      "Laplace mean": V.mean(axis=1).round(2), "E[V], P=(0.5,0.3,0.2)": V @ [0.5, 0.3, 0.2]})
print("regret table:"); print(regret); print(); print(table)
print("\nchoices: maximax", table["maximax"].idxmax(), "| maximin", table["maximin"].idxmax(),
      "| minimax regret", table["max regret"].idxmin(), "| Laplace", table["Laplace mean"].idxmax(),
      "| expected value", table.iloc[:, -1].idxmax())
""")
nb.code(r"""
# sensitivity of the expected-value decision to the probability of the bad situation s3
p3 = np.linspace(0, 1, 201); best = []
for p in p3:
    P = np.array([0.5, 0.3, 0.0]) * (1 - p) / 0.8; P[2] = p
    best.append(V.values @ P)
best = np.array(best)
fig, ax = plt.subplots(figsize=(5, 3.1))
for i, d in enumerate(V.index):
    ax.plot(p3, best[:, i], label=d)
ax.set_xlabel("probability of situation $s_3$"); ax.set_ylabel("expected pay-off"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "expected_value.pdf"); plt.show()
switch = p3[np.argmax(best.argmax(1) != 0)]
print(f"d1 stays the expected-value choice up to P(s3) = {switch:.3f}; then", V.index[best[-1].argmax()])
""")
nb.write()
