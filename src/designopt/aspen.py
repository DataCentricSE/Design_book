"""Thin wrapper around the Aspen Plus COM interface (Windows only).

Requires Aspen Plus and ``pywin32``. The class mirrors
:meth:`designopt.column.BTXProblem.evaluate` closely enough that the
optimisation code of Chapter 9 can switch between the Python column model and
the real simulator. The paths in the variable tree are those of a RadFrac block
in Aspen Plus V10-V14; check them in the Variable Explorer of your version
(Customize > Variable Explorer) before use.

This module is not executed when the book is built.
"""
from __future__ import annotations

import os
import time


class AspenSession:
    """Open an Aspen Plus simulation (.bkp or .apw) and run it."""

    def __init__(self, path, visible=False, version=None):
        import win32com.client as win32           # imported here: Windows only
        progid = "Apwn.Document" + (f".{version}" if version else "")
        self.app = win32.gencache.EnsureDispatch(progid)
        self.app.InitFromArchive2(os.path.abspath(path))
        self.app.Visible = visible
        self.app.SuppressDialogs = True

    # --- navigation ---------------------------------------------------
    def node(self, path):
        """Return a node of the variable tree, e.g. r"\\Data\\Blocks\\B1\\Input\\NSTAGE"."""
        node = self.app.Tree.FindNode(path)
        if node is None:
            raise KeyError(f"no such node: {path}")
        return node

    def block(self, name):
        return self.app.Tree.Elements("Data").Elements("Blocks").Elements(name)

    def stream(self, name):
        return self.app.Tree.Elements("Data").Elements("Streams").Elements(name)

    # --- running -------------------------------------------------------
    def run(self, poll=0.5, timeout=600):
        """Run the simulation and wait until the engine has finished.
        Returns True if Aspen reports no errors."""
        self.app.Engine.Run2(True)                  # asynchronous run
        t0 = time.time()
        while self.app.Engine.IsRunning:
            if time.time() - t0 > timeout:
                self.app.Engine.Stop()
                return False
            time.sleep(poll)
        status = self.node(r"\Data\Results Summary\Run-Status\Output\PER_ERROR").Value
        return not status

    def close(self):
        """Close Aspen and release the COM object (frees the memory)."""
        self.app.Close()
        self.app.Quit()
        del self.app


class AspenColumn:
    """Evaluate a RadFrac column for a given number of stages and feed stage.

    The design specifications (product purities) must be set in the Aspen file
    with RadFrac Design Specs that vary the reflux ratio, so that every run
    returns a column that meets the specification, or fails.
    """

    def __init__(self, session, block="B1", feed_stream="F", cost=None):
        self.s, self.block, self.feed = session, block, feed_stream
        self.cost = cost          # function (N, V, Q_reb, Q_cond) -> (TAC, capital, utilities)
        self.n_evals = 0

    def evaluate(self, N, NF):
        b = rf"\Data\Blocks\{self.block}"
        self.s.node(rf"{b}\Input\NSTAGE").Value = int(N)
        self.s.node(rf"{b}\Input\FEED_STAGE\{self.feed}").Value = int(NF)
        ok = self.s.run()
        self.n_evals += 1
        if not ok:
            return {"R": float("inf"), "TAC": float("inf")}
        R = self.s.node(rf"{b}\Output\MOLE_RR").Value
        Q_reb = self.s.node(rf"{b}\Output\REB_DUTY").Value / 1e3        # W -> kW (check units!)
        Q_cond = -self.s.node(rf"{b}\Output\COND_DUTY").Value / 1e3
        V = self.s.node(rf"{b}\Output\MOLE_BU").Value      # boil-up rate: verify node name and units
        out = {"R": R, "Q_reb": Q_reb, "Q_cond": Q_cond, "V": V}
        if self.cost is not None:
            out["TAC"], out["capital"], out["utilities"] = self.cost(N, V, Q_reb, Q_cond)
        return out
