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


class Notebook:
    def __init__(self, name, fig):
        self.name, self.fig, self.cells = name, fig, []

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def setup(self, extra=""):
        self.code(SETUP.format(fig=self.fig) + extra)

    def write(self):
        nb = nbf.v4.new_notebook(cells=self.cells, metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"}})
        out = ROOT / "notebooks" / f"{self.name}.ipynb"
        nbf.write(nb, out)
        print("wrote", out.name)
