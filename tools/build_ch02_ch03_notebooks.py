from nbtools import Notebook

# ------------------------------------------------------------------ chapter 2
nb = Notebook("ch02_representation", "ch02")
nb.md(r"""
# Chapter 2 – Representing Process Alternatives: Graphs and Matrices

A flowsheet is a directed graph: unit operations are **nodes**, streams are **edges**.
This notebook builds the structural graph of a small process (mixer M, reactor R,
separator Se with a recycle), its incidence, adjacency and cycle matrices, and finds the
cycles of a larger splitter–mixer network with `networkx`.
""")
nb.setup("import networkx as nx\n")
nb.md(r"""
## 1. Structural graph of the M–R–Se process

Streams: $s_1, s_2$ feeds to the mixer, $s_3$ mixer→reactor, $s_4$ reactor→separator,
$s_5$ recycle separator→mixer, $s_6$ product.
""")
nb.code(r"""
units = ["M", "R", "Se"]
streams = {  # name: (from, to); None = environment
    "s1": (None, "M"), "s2": (None, "M"), "s3": ("M", "R"),
    "s4": ("R", "Se"), "s5": ("Se", "M"), "s6": ("Se", None),
}

def incidence(units, streams):
    # +1: the stream enters the unit, -1: the stream leaves the unit
    A = pd.DataFrame(0, index=units, columns=list(streams))
    for s, (u_from, u_to) in streams.items():
        if u_to is not None:   A.loc[u_to, s] = +1
        if u_from is not None: A.loc[u_from, s] = -1
    return A

A = incidence(units, streams)
A
""")
nb.code(r"""
def adjacency(units, streams):
    N = pd.DataFrame(0, index=units, columns=units)
    for u_from, u_to in streams.values():
        if u_from is not None and u_to is not None:
            N.loc[u_from, u_to] = 1
    return N

N = adjacency(units, streams)
N
""")
nb.md(r"""
## 2. Cycles

A row of the **cycle matrix** marks the streams that belong to one cycle. `networkx`
finds all elementary cycles of a directed graph (Johnson's algorithm).
""")
nb.code(r"""
def to_graph(streams):
    G = nx.MultiDiGraph()
    for s, (u_from, u_to) in streams.items():
        if u_from is not None and u_to is not None:
            G.add_edge(u_from, u_to, name=s)
    return G

def cycle_matrix(streams):
    G = to_graph(streams)
    rows = []
    for cyc in nx.simple_cycles(nx.DiGraph(G)):
        edges = list(zip(cyc, cyc[1:] + cyc[:1]))
        row = {s: int((u_from, u_to) in edges) for s, (u_from, u_to) in streams.items()}
        rows.append(row)
    return pd.DataFrame(rows, index=[f"c{i+1}" for i in range(len(rows))])

cycle_matrix(streams)
""")
nb.md(r"""
## 3. The splitter–mixer network of Chapter 3

Units U1 (mixer), U2 (mixer), U4 (splitter), U3 (splitter), U5 (mixer). The recycle S04
goes from U3 back to U1.
""")
nb.code(r"""
net = {
    "S01": (None, "U1"), "S04": ("U3", "U1"), "S05": ("U1", "U2"), "S02": (None, "U2"),
    "S06": ("U2", "U4"), "S07": ("U4", "U3"), "S08": ("U4", "U5"), "S09": ("U3", None),
    "S03": (None, "U5"), "S10": ("U5", None),
}
units_net = ["U1", "U2", "U3", "U4", "U5"]
print(incidence(units_net, net))
print(cycle_matrix(net))
G = to_graph(net)
pos = {"U1": (0, 0), "U2": (1, 0), "U4": (2, 0), "U3": (2, -1), "U5": (3, 0)}
fig, ax = plt.subplots(figsize=(5.5, 2.6))
nx.draw_networkx_nodes(G, pos, node_color="#d6eaf8", node_size=900, ax=ax)
nx.draw_networkx_labels(G, pos, ax=ax)
nx.draw_networkx_edges(G, pos, ax=ax, arrowsize=15, connectionstyle="arc3,rad=0.15", node_size=900)
nx.draw_networkx_edge_labels(G, pos, edge_labels={(u, v): d["name"] for u, v, d in G.edges(data=True)},
                             font_size=8, ax=ax, connectionstyle="arc3,rad=0.15")
ax.axis("off"); fig.tight_layout(); fig.savefig(FIG / "network_graph.pdf"); plt.show()
""")
nb.md(r"""
## 4. Calculation order

Removing (tearing) one stream of every cycle makes the graph acyclic; a **topological
sort** of the acyclic graph is a valid sequential calculation order.
""")
nb.code(r"""
torn = {s: e for s, e in net.items() if s != "S04"}
order = list(nx.topological_sort(to_graph(torn)))
print("tear stream: S04   calculation order:", " -> ".join(order))
""")
nb.md(r"""
## Exercises
1. Add a purge splitter on the recycle of the M–R–Se process and update all three matrices.
2. For the benzene-from-toluene superstructure of the chapter, list the cycles and find a
   minimal set of tear streams.
""")
nb.write()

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

## Exercises
1. Change the recycle split of U3 to 0.9. How many iterations does successive substitution
   need now? Relate the result to the loop gain.
2. Tear S06 instead of S04. Does the number of iterations change?
3. Write the whole network as a linear equation system for the component flows and solve
   it with `np.linalg.solve` (equation-oriented approach).
""")
nb.write()
