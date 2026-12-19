"""Assemble the application."""

from __future__ import annotations

from pathlib import Path

import ipywidgets as W
import matplotlib

from . import io
from .ui_common import Context
from .ui_rabbitt import RabbittTab
from .ui_static import StaticTab
from .ui_theory import TheoryTab

ROOT = Path(__file__).resolve().parents[2]


def make_app(data_dir=None, results_dir=None, csv_path=None, theory_dir=None):
    """Build the PEEM GUI. Run ``%matplotlib widget`` first for clicks and zoom.

    Paths default to ``data/``, ``results/``, ``2025_ELI_ALPS_List.csv`` and
    ``data/PAD_Data`` in the repository.
    """
    data_dir = Path(data_dir or ROOT / "data")
    ctx = Context(io.index_data(data_dir),
                  results_dir or ROOT / "results",
                  csv_path or ROOT / "2025_ELI_ALPS_List.csv")
    tabs = {"Static (energy)": StaticTab(ctx),
            "RABBITT (time)": RabbittTab(ctx),
            "Theory comparison": TheoryTab(ctx, theory_dir or data_dir / "PAD_Data")}

    top = W.Tab(children=[t.widget for t in tabs.values()])
    for i, name in enumerate(tabs):
        top.set_title(i, name)

    notes = []
    backend = matplotlib.get_backend().lower()
    if "ipympl" not in backend and backend != "widget":
        notes.append("ipympl is not active: plots are static and clicking is disabled. "
                     "Run <code>%matplotlib widget</code> before <code>make_app()</code>.")
    if not ctx.datasets:
        notes.append(f"No .nxs stacks found under <code>{data_dir}</code>.")
    app = W.VBox([W.HTML("".join(f"<div style='color:#b45309'>{n}</div>" for n in notes)),
                  top])
    app.ctx, app.tabs = ctx, tabs
    return app
