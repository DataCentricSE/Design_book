"""Re-run the notebooks with Hungarian figure text.

    python3 tools/hu_figures.py collect [nb ...]   # list the strings drawn in each saved figure
    python3 tools/hu_figures.py build   [nb ...]   # write book/figures_hu/ with translated text

Nothing in the notebooks changes: matplotlib is patched so that every Text artist is
translated through tools/hu_figure_strings.py when its text is set, numeric tick labels
get a decimal comma, and savefig writes to book/figures_hu instead of book/figures.
"""
import json, re, sys, os, runpy, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.figure as mfig

MODE = sys.argv[1]
NBS = sys.argv[2:] or sorted(p.stem for p in (ROOT / "notebooks").glob("*.ipynb"))
if MODE == "build":
    from hu_figure_strings import HU, HU_RE
else:
    HU, HU_RE = {}, []

NUM = re.compile(r"^(\$\\mathdefault\{)?[−\-]?\d+\.\d+(\}\$)?$|^[−\-]?\d*\.\d+(e[−\-+]?\d+)?$")
seen = {}          # figure path -> set of strings
current = set()
missing = set()

def tr(s):
    if not s:
        return s
    if NUM.match(s):
        return s.replace(".", "{,}") if s.startswith("$") else s.replace(".", ",")
    if MODE == "collect":
        current.add(s)
        return s
    if s in HU:
        return HU[s]
    for pat, rep in HU_RE:
        if re.match(pat, s):
            return re.sub(pat, rep, s)
    # multi-line strings: translate line by line
    if "\n" in s and all((l in HU) or not re.search("[A-Za-z]{3}", l) for l in s.split("\n")):
        return "\n".join(HU.get(l, l) for l in s.split("\n"))
    if re.search(r"[A-Za-z]{3}", re.sub(r"\$[^$]*\$", "", s)):
        missing.add(s)
    return s

# Translate when the text is set, so that legends, tight_layout and bbox_inches
# measure the Hungarian strings; tick labels are set at draw time and pass here too.
_set_text = mtext.Text.set_text
def set_text(self, s):
    return _set_text(self, tr(s) if isinstance(s, str) else s)
mtext.Text.set_text = set_text

_save = mfig.Figure.savefig
def savefig(self, fname, *a, **k):
    global current
    p = Path(fname)
    parts = list(p.parts)
    if "figures" in parts:
        parts[parts.index("figures")] = "figures_hu"
    q = Path(*parts)
    q.parent.mkdir(parents=True, exist_ok=True)
    out = _save(self, q, *a, **k)
    seen[str(q.relative_to(ROOT) if q.is_absolute() else q)] = sorted(current)
    current = set()
    return out
mfig.Figure.savefig = savefig
plt.show = lambda *a, **k: plt.close("all")

def run(nb):
    cells = json.load(open(ROOT / "notebooks" / f"{nb}.ipynb"))["cells"]
    code = []
    for c in cells:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("%", "!")))
        code.append(src)
    g = {"__name__": "__main__", "display": lambda *a, **k: None}
    os.chdir(ROOT / "notebooks")
    exec(compile("\n\n".join(code), nb, "exec"), g)
    plt.close("all")

failed = []
for nb in NBS:
    print("==", nb, flush=True)
    try:
        run(nb)
    except Exception:
        traceback.print_exc()
        failed.append(nb)

if MODE == "collect":
    out = Path(os.environ.get("HU_SEEN", "/tmp/hufig")) / ("_".join(NBS) + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(seen, open(out, "w"), indent=1, ensure_ascii=False)
else:
    for s in sorted(missing):
        print("UNTRANSLATED:", repr(s))
print("failed:", failed)
