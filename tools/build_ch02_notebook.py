from nbtools import Notebook

nb = Notebook("ch02_representation", "ch02")
nb.md(r"""
# Chapter 2 – Representing Process Alternatives: Graphs and Matrices

A flowsheet is a directed graph: unit operations are **nodes**, streams are **edges**.
This notebook builds the structural graph of a small process (mixer M, reactor R,
separator Se with a recycle), its incidence, adjacency and cycle matrices, analyses
larger flowsheets (cycles, partitioning, tearing, calculation order) with `networkx`,
and counts the alternatives contained in superstructures. The last sections solve the
exercises of the chapter.
""")
nb.setup("import itertools\nfrom math import factorial\nimport networkx as nx\n")

nb.md(r"""
## 1. Structural graph of the M–R–Se process

Streams: $s_1, s_2$ feeds to the mixer, $s_3$ mixer→reactor, $s_4$ reactor→separator,
$s_5$ recycle separator→mixer, $s_6$ product. `None` stands for the environment.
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

def adjacency(units, streams):
    N = pd.DataFrame(0, index=units, columns=units)
    for u_from, u_to in streams.values():
        if u_from is not None and u_to is not None:
            N.loc[u_from, u_to] = 1
    return N

A = incidence(units, streams); N = adjacency(units, streams)
display(A); display(N)
""")

nb.md(r"""
## 2. Cycles and the cycle matrix

A row of the **cycle matrix** marks the streams that belong to one cycle. `networkx`
finds all elementary cycles of a directed graph (Johnson's algorithm). A cycle is
*independent* if it contains at least one stream that belongs to no other cycle.
""")
nb.code(r"""
def to_graph(streams):
    G = nx.DiGraph()
    for s, (u_from, u_to) in streams.items():
        if u_from is not None and u_to is not None:
            G.add_edge(u_from, u_to, name=s)
    return G

def cycle_matrix(streams):
    G = to_graph(streams)
    rows = []
    for cyc in nx.simple_cycles(G):
        edges = list(zip(cyc, cyc[1:] + cyc[:1]))
        rows.append({s: int((a, b) in edges) for s, (a, b) in streams.items()})
    C = pd.DataFrame(rows, index=[f"c{i+1}" for i in range(len(rows))])
    return C

def independent(C):
    # a cycle is independent if it owns a stream that no other cycle contains
    own = (C == 1) & (C.sum(axis=0) == 1)
    return own.any(axis=1)

C = cycle_matrix(streams); display(C); print(independent(C).to_dict())
""")

nb.md(r"""
## 3. Structure analysis: partitioning, tearing, calculation order

* **Partitioning**: the strongly connected components (SCCs) of the graph are the groups
  of units that must be solved together. The condensed graph of the SCCs is acyclic.
* **Tearing**: the smallest set of streams whose removal makes a block acyclic. Brute
  force is fine for textbook-size blocks.
* **Order**: a topological sort of the torn graph.
""")
nb.code(r"""
def min_tear_sets(streams):
    # all minimum-cardinality tear sets (brute force)
    G = to_graph(streams)
    edges = [(s, a, b) for s, (a, b) in streams.items() if a and b]
    for k in range(len(edges) + 1):
        sols = []
        for sub in itertools.combinations(edges, k):
            H = G.copy(); H.remove_edges_from([(a, b) for _, a, b in sub])
            if nx.is_directed_acyclic_graph(H):
                sols.append([s for s, _, _ in sub])
        if sols:
            return sols

def calculation_order(streams, tear):
    # blocks (SCCs) in topological order; inside each block a topological sort of the torn graph
    G = to_graph({s: e for s, e in streams.items() if s not in tear})
    order = []
    for block in partition(streams):
        H = G.subgraph(block).copy(); H.add_nodes_from(block)
        order += list(nx.topological_sort(H))
    return order

def partition(streams):
    G = to_graph(streams)
    Cg = nx.condensation(G)
    return [sorted(Cg.nodes[n]["members"]) for n in nx.topological_sort(Cg)]
""")

nb.md(r"""
### The splitter–mixer network of Chapter 3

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
display(incidence(units_net, net)); display(cycle_matrix(net))
print("partition:", partition(net))
print("minimum tear sets:", min_tear_sets(net))
print("order with S04 torn:", " -> ".join(calculation_order(net, ["S04"])))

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
## 4. Counting alternatives

* Simple sharp distillation sequences for $n$ components:
  $S_n = \dfrac{[2(n-1)]!}{n!\,(n-1)!}$ (Catalan numbers), built from
  $T_n = n(n-1)(n+1)/6$ distinct separation tasks.
* A superstructure with $k$ independent binary decisions contains up to $2^k$ structures.
""")
nb.code(r"""
def sequences(comps):
    # all simple sharp-split sequences of an ordered list of components
    if len(comps) == 1:
        return [[]]
    out = []
    for i in range(1, len(comps)):
        top, bot = comps[:i], comps[i:]
        split = "".join(top) + "/" + "".join(bot)
        for s1 in sequences(top):
            for s2 in sequences(bot):
                out.append([split] + s1 + s2)
    return out

def tasks(comps):
    n = len(comps)
    return {"".join(comps[i:k]) + "/" + "".join(comps[k:j])
            for i in range(n) for j in range(i + 2, n + 1) for k in range(i + 1, j)}

S = lambda n: factorial(2 * (n - 1)) // (factorial(n) * factorial(n - 1))
tab = pd.DataFrame({"n": range(2, 11)})
tab["sequences S_n"] = [S(n) for n in tab.n]
tab["tasks T_n"] = [n * (n - 1) * (n + 1) // 6 for n in tab.n]
tab["check"] = [len(sequences(list("ABCDEFGHIJ"[:n]))) for n in tab.n]
display(tab)

fig, ax = plt.subplots(figsize=(5, 3))
ax.semilogy(tab.n, tab["sequences S_n"], "o-", label="sequences $S_n$")
ax.semilogy(tab.n, tab["tasks T_n"], "s-", label="distinct tasks $T_n$")
ax.set_xlabel("number of components $n$"); ax.set_ylabel("count"); ax.legend(fontsize=8)
ax.grid(True, which="major", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "sequence_count.pdf"); plt.show()
""")

nb.md("""
---
# Solutions of the chapter exercises

## Exercise 1 – purge splitter on the recycle
""")
nb.code(r"""
units_p = ["M", "R", "Se", "P"]
streams_p = {"s1": (None, "M"), "s2": (None, "M"), "s3": ("M", "R"), "s4": ("R", "Se"),
             "s5": ("Se", "P"), "s6": ("Se", None), "s7": ("P", "M"), "s8": ("P", None)}
Ap = incidence(units_p, streams_p); Np = adjacency(units_p, streams_p); Cp = cycle_matrix(streams_p)
display(Ap); display(Np); display(Cp)
print("column sums of A (0 = internal stream, +1 feed, -1 product):", Ap.sum().to_dict())
""")
nb.code(r"""
# mass balances A F = 0 plus the specifications: F1 = 100, F2 = 50 kg/h,
# the separator sends 80 % of s4 to s5, the purge takes 10 % of s5
names = list(streams_p)
spec = np.zeros((4, 8)); rhs = np.array([100.0, 50.0, 0.0, 0.0])
spec[0, names.index("s1")] = 1
spec[1, names.index("s2")] = 1
spec[2, names.index("s5")] = 1; spec[2, names.index("s4")] = -0.8
spec[3, names.index("s8")] = 1; spec[3, names.index("s5")] = -0.1
M = np.vstack([Ap.values, spec]); b = np.concatenate([np.zeros(4), rhs])
F = np.linalg.solve(M, b)
print(pd.Series(F, index=names).round(1).to_dict())
print(f"recycle ratio F7/(F1+F2) = {F[6] / 150:.2f}")
""")

nb.md("## Exercise 2 – powers of the adjacency matrix")
nb.code(r"""
for k in range(1, 7):
    Nk = np.linalg.matrix_power(N.values, k)
    print(f"k={k}: diag(N^k) = {np.diag(Nk)}, trace = {np.trace(Nk)}")
Np4 = np.linalg.matrix_power(Np.values, 4)
print("with purge splitter, diag(N^4) =", np.diag(Np4))
""")

nb.md("## Exercise 3 – four-component distillation sequences")
nb.code(r"""
for i, s in enumerate(sequences(list("ABCD")), 1):
    print(i, "  ".join(s))
print("distinct tasks:", sorted(tasks(list("ABCD")), key=len, reverse=True))
""")

nb.md("""
## Exercise 4 – structure analysis of a hydrodealkylation-type flowsheet

M mixer, H furnace, R reactor, F cooler + flash, P purge splitter, C recycle compressor,
S stabiliser, B benzene column, T toluene column.
""")
nb.code(r"""
hda = {"s1": (None, "M"), "s2": (None, "M"), "s3": ("M", "H"), "s4": ("H", "R"),
       "s5": ("R", "F"), "s6": ("F", "P"), "s7": ("P", None), "s8": ("P", "C"),
       "s9": ("C", "M"), "s10": ("F", "S"), "s11": ("S", None), "s12": ("S", "B"),
       "s13": ("B", None), "s14": ("B", "T"), "s15": ("T", "M"), "s16": ("T", None)}
Ch = cycle_matrix(hda)
display(Ch.loc[:, Ch.sum() > 0])
print("independent:", independent(Ch).to_dict())
print("partition:", partition(hda))
print("minimum tear sets:", min_tear_sets(hda))
print("order with s3 torn:", " -> ".join(calculation_order(hda, ["s3"])))
print("order with s9, s15 torn:", " -> ".join(calculation_order(hda, ["s9", "s15"])))
""")

nb.md("## Exercise 5 – partitioning a flowsheet with two recycle blocks")
nb.code(r"""
part = {"a1": (None, "A"), "a2": ("A", "B"), "a3": ("B", "C"), "a4": ("C", "A"),
        "a5": ("C", "D"), "a6": ("D", "E"), "a7": ("E", "F"), "a8": ("F", "D"),
        "a9": ("E", "D"), "a10": ("F", "G"), "a11": ("G", "H"), "a12": ("H", None),
        "a13": ("B", "G")}
print("cycles:", list(nx.simple_cycles(to_graph(part))))
blocks = partition(part); print("blocks in calculation order:", blocks)
print("minimum tear sets:", min_tear_sets(part))
print("order with a4, a6 torn:", " -> ".join(calculation_order(part, ["a4", "a6"])))

G = to_graph(part)
pos = {"A": (0, 0), "B": (1, 0.7), "C": (2, 0), "D": (3, 0), "E": (4, 0.7), "F": (5, 0),
       "G": (3.5, 1.9), "H": (5, 1.9)}
colors = ["#d6eaf8", "#fdebd0", "#d5f5e3", "#f5eef8"]
col = {u: colors[i] for i, b in enumerate(blocks) for u in b}
fig, ax = plt.subplots(figsize=(6, 3))
nx.draw_networkx_nodes(G, pos, node_color=[col[u] for u in G.nodes], node_size=700,
                       edgecolors="0.3", ax=ax)
nx.draw_networkx_labels(G, pos, ax=ax)
nx.draw_networkx_edges(G, pos, ax=ax, arrowsize=14, node_size=700, connectionstyle="arc3,rad=0.12")
nx.draw_networkx_edge_labels(G, pos, edge_labels={(u, v): d["name"] for u, v, d in G.edges(data=True)},
                             font_size=7, ax=ax, connectionstyle="arc3,rad=0.12")
ax.axis("off"); fig.tight_layout(); fig.savefig(FIG / "partition.pdf"); plt.show()
""")

nb.md("## Exercise 6 – size of superstructures")
nb.code(r"""
hot, cold, stages = 2, 2, 2
k_match = hot * cold * stages
k_all = k_match + hot + cold          # plus one cooler per hot and one heater per cold stream
print(f"process matches: {k_match} binaries -> {2**k_match} structures")
print(f"with utilities:  {k_all} binaries -> {2**k_all} structures")
for h, c in [(3, 3), (5, 5), (10, 10)]:
    k = h * c * max(h, c) + h + c
    print(f"{h} hot x {c} cold, {max(h, c)} stages: {k} binaries -> 2^{k} = {2.0**k:.2e}")
""")
nb.write()
