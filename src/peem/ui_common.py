"""Widget helpers shared by the tabs."""

from __future__ import annotations

import html
import traceback
from pathlib import Path

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np

CMAPS = ["viridis", "magma", "inferno", "gray", "twilight_shifted", "seismic", "RdBu_r"]


class Context:
    """State shared by all tabs."""

    def __init__(self, datasets, results_dir, csv_path):
        self.datasets = datasets
        self.results_dir = Path(results_dir)
        self.csv_path = Path(csv_path)
        self.pinned_cuts = []          # line cuts collected for comparison

    def out_dir(self, name):
        p = self.results_dir / name
        p.mkdir(parents=True, exist_ok=True)
        return p


class Status:
    """Status line, progress bar and error log of one tab."""

    def __init__(self):
        self.text = W.HTML()
        self.bar = W.FloatProgress(value=0, min=0, max=1,
                                   layout=W.Layout(width="260px", visibility="hidden"))
        self.log = W.Output(layout=W.Layout(max_height="220px", overflow="auto"))
        self.widget = W.VBox([W.HBox([self.bar, self.text]), self.log])

    def info(self, msg):
        self.text.value = msg

    def warn(self, msg):
        self.text.value = f"<span style='color:#b45309'>{msg}</span>"

    def progress(self, frac):
        if frac - self.bar.value > 0.02 or frac >= 1 or frac < self.bar.value:
            self.bar.value = frac

    def saved(self, *paths):
        self.info("<b>Saved:</b> " + ", ".join(
            f"<code>{html.escape(str(Path(p).resolve()))}</code>" for p in paths))

    def guard(self, fn, busy=None):
        """Wrap a callback: ipywidgets would otherwise swallow exceptions."""
        def wrapper(*_):
            self.log.clear_output()
            if busy:
                self.info(f"<i>{busy}</i>")
                self.bar.value = 0
                self.bar.layout.visibility = "visible"
            try:
                fn()
                if busy and self.text.value == f"<i>{busy}</i>":
                    self.info("Done.")
            except Exception as e:  # noqa: BLE001
                self.warn(html.escape(f"{type(e).__name__}: {e}"))
                with self.log:
                    print(traceback.format_exc())
            finally:
                self.bar.layout.visibility = "hidden"
        return wrapper

    def button(self, label, fn, busy=None, style="", width="auto", tooltip=""):
        b = W.Button(description=label, button_style=style, tooltip=tooltip,
                     layout=W.Layout(width=width))
        run = self.guard(fn, busy)
        b.on_click(lambda _: run())
        return b

    def watch(self, fn, *widgets):
        run = self.guard(fn)
        for w in widgets:
            w.observe(lambda _: run(), names="value")


class Figure:
    """A matplotlib figure usable inside a widget layout.

    With the ipympl backend the canvas is interactive (zoom, clicks);
    otherwise the figure is re-rendered into an Output widget.
    """

    def __init__(self, width=6.0, height=5.0, dpi=100):
        with plt.ioff():
            self.fig = plt.figure(figsize=(width, height), dpi=dpi,
                                  layout="constrained")
        canvas = self.fig.canvas
        self.interactive = isinstance(canvas, W.DOMWidget)
        if self.interactive:
            canvas.header_visible = False
            canvas.footer_visible = True
            canvas.toolbar_position = "top"
            canvas.resizable = False
            canvas.layout.flex = "0 0 auto"
            self.widget = canvas
        else:
            self.widget = W.Output()

    def draw(self):
        if self.interactive:
            self.fig.canvas.draw_idle()
        else:
            from IPython.display import display
            with self.widget:
                self.widget.clear_output(wait=True)
                display(self.fig)

    def clear(self):
        self.fig.clear()
        return self.fig

    def on_click(self, fn):
        """Call fn(ax, x, y) for left clicks while no zoom/pan tool is active."""
        def handler(event):
            toolbar = self.fig.canvas.toolbar
            if (event.inaxes is None or event.button != 1
                    or (toolbar is not None and str(toolbar.mode))):
                return
            fn(event.inaxes, event.xdata, event.ydata)
        self.fig.canvas.mpl_connect("button_press_event", handler)


def limits(img, percentiles=(1, 99.5)):
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite[:: max(finite.size // 200_000, 1)], percentiles)
    return float(lo), float(hi if hi > lo else lo + 1e-12)


def show_image(ax, img, cmap="viridis", clim=None, percentiles=(1, 99.5),
               extent=None, log=False, colorbar=True, label=""):
    from matplotlib.colors import LogNorm

    if clim is None:
        clim = limits(img, percentiles)
    kw = {}
    if log:
        positive = img[img > 0]
        vmax = max(clim[1], 1e-9)
        vmin = max(clim[0], float(positive.min()) if positive.size else 1e-9, vmax * 1e-4)
        kw["norm"] = LogNorm(vmin=vmin, vmax=max(vmax, vmin * 1.01))
    else:
        kw["vmin"], kw["vmax"] = clim
    im = ax.imshow(img, cmap=cmap, extent=extent, interpolation="nearest", **kw)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=label)
    return im


class Axes2D:
    """Conversion between pixel indices and the physical axes of a dataset."""

    def __init__(self, x, y, unit, px_unit=False):
        self.x, self.y, self.unit, self.px = np.asarray(x), np.asarray(y), unit, px_unit
        self.dx = (self.x[-1] - self.x[0]) / (len(self.x) - 1)
        self.dy = (self.y[-1] - self.y[0]) / (len(self.y) - 1)

    @property
    def extent(self):
        if self.px:
            return None
        return (self.x[0] - self.dx / 2, self.x[-1] + self.dx / 2,
                self.y[-1] + self.dy / 2, self.y[0] - self.dy / 2)

    def point(self, ix, iy):
        """Pixel -> plot coordinates."""
        if self.px:
            return ix, iy
        return self.x[0] + ix * self.dx, self.y[0] + iy * self.dy

    def pixel(self, px, py):
        """Plot -> pixel coordinates."""
        if self.px:
            ix, iy = px, py
        else:
            ix, iy = (px - self.x[0]) / self.dx, (py - self.y[0]) / self.dy
        return (int(np.clip(round(ix), 0, len(self.x) - 1)),
                int(np.clip(round(iy), 0, len(self.y) - 1)))

    def length(self, n_px):
        return n_px if self.px else n_px * abs(self.dx)

    def label(self, ax):
        if self.px:
            ax.set_xlabel("x [px]")
            ax.set_ylabel("y [px]")
        elif self.unit == "um":
            ax.set_xlabel(r"x [$\mu$m]")
            ax.set_ylabel(r"y [$\mu$m]")
        else:
            ax.set_xlabel(r"$k_x$ [$\mathrm{\AA}^{-1}$]")
            ax.set_ylabel(r"$k_y$ [$\mathrm{\AA}^{-1}$]")


def row(*children, **layout):
    return W.HBox(list(children), layout=W.Layout(flex_flow="row wrap",
                                                  align_items="center", **layout))


def section(title, *children):
    return W.VBox([W.HTML(f"<b>{title}</b>"), *children],
                  layout=W.Layout(margin="0 0 10px 0"))


def num(value, description, cls=W.FloatText, width="170px", **kw):
    return cls(value=value, description=description, layout=W.Layout(width=width),
               style={"description_width": "initial"}, **kw)


def dropdown(options, description, value=None, width="260px"):
    kw = {} if value is None else {"value": value}
    return W.Dropdown(options=options, description=description,
                      layout=W.Layout(width=width),
                      style={"description_width": "initial"}, **kw)


def check(value, description, width="auto"):
    return W.Checkbox(value=value, description=description, indent=False,
                      layout=W.Layout(width=width))


def text(value, description, width="360px", placeholder=""):
    return W.Text(value=value, description=description, placeholder=placeholder,
                  layout=W.Layout(width=width),
                  style={"description_width": "initial"})


def parse_floats(s):
    return [float(v) for v in s.replace(";", ",").split(",") if v.strip()]
