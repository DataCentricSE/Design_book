"""Tiny helper for building companion notebooks from Python scripts."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = r'''
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path("..") / "src"))
FIG = Path("..") / "book" / "figures" / "{fig}"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({{"figure.dpi": 110, "font.size": 10}})
'''

# the column model solves many small systems; BLAS threads only add overhead
THREADS = """import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
"""


class Notebook:
    def __init__(self, name, fig):
        self.name, self.fig, self.cells = name, fig, []

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def setup(self, extra="", single_thread=False):
        s = SETUP.format(fig=self.fig) + extra
        if single_thread:
            s = THREADS + s
        self.code(s)

    def write(self):
        nb = nbf.v4.new_notebook(cells=self.cells, metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"}})
        out = ROOT / "notebooks" / f"{self.name}.ipynb"
        nbf.write(nb, out)
        print("wrote", out.name)
