"""Tab for the time dependent RABBITT stacks."""

from __future__ import annotations

import ipywidgets as W
import numpy as np
from matplotlib.patches import Circle

from . import io, rabbitt
from .ui_common import (CMAPS, Axes2D, Figure, Status, check, dropdown, num,
                        parse_floats, row, section, show_image, text)

MCOL, KCOL, GCOL = "lime", "magenta", "orange"
OCLOCK = ["orange", "blue", "darkviolet", "deeppink", "black", "green"]
QUANTITIES = {
    "phi": (r"$\phi$ [rad]", "twilight_shifted"),
    "phi_err": (r"$\Delta\phi$ [rad]", "viridis"),
    "chi2": (r"reduced $\chi^2$", "seismic"),
    "A0": (r"$A_0$", "magma"),
    "y0": (r"$y_0$", "viridis"),
}


def _point_fields(label):
    x = num(0, f"{label} x", W.IntText, width="130px")
    y = num(0, "y", W.IntText, width="100px")
    return x, y


class RabbittTab:
    def __init__(self, ctx):
        self.ctx = ctx
        self.status = Status()
        self.ds = None
        self.row = {}
        self._reset()
        st = self.status

        options = [n for n, d in ctx.datasets.items() if d.kind == io.RABBITT]
        self.pick = dropdown(options or [("no RABBITT stacks found", None)],
                             "Dataset:", width="640px")
        self.info = W.HTML()
        self.filter_size = num(100, "kernel diameter [px]", W.IntText, width="200px")
        self.fov_r = num(500.0, "FOV radius [px]")
        self.bg_size = num(130, "bg corner [px]", W.IntText)
        self.nb_err = check(True, "FOV error as in notebook")
        self.load_btn = st.button("Load stack", self._load, "Loading stack…", "success")

        self.gamma = _point_fields("Γ")
        self.mpt = _point_fields("M (right)")
        self.kpt = _point_fields("K (top)")

        self.tabs = W.Tab(children=[self._frames_ui(), self._time_ui(),
                                    self._point_ui(), self._maps_ui(),
                                    self._analysis_ui()])
        for i, t in enumerate(["1 · Frames & points", "2 · Time axis",
                               "3 · Point fit", "4 · Phase maps",
                               "5 · M/K analysis"]):
            self.tabs.set_title(i, t)

        self.widget = W.VBox([
            row(self.pick, self.load_btn), self.info,
            row(self.filter_size, self.fov_r, self.bg_size, self.nb_err),
            self.tabs, st.widget])
        st.watch(self._select, self.pick)
        if options:
            st.guard(self._select)()

    def _reset(self):
        self.data = None
        self.t = None              # time of every frame [fs]
        self.t_label = ""
        self.tfit = None
        self.maps = None
        self.map_info = None
        self.probe = None

    # ------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------
    def _frames_ui(self):
        st = self.status
        self.view = dropdown(["raw", "sum of all frames", "background subtracted",
                              "filtered", "filtered error"], "Show:", "raw")
        self.frame = W.IntSlider(value=0, min=0, max=359, description="Frame",
                                 continuous_update=False,
                                 layout=W.Layout(width="460px"))
        self.cmap = dropdown(CMAPS, "cmap", "viridis", width="200px")
        self.pct = W.FloatRangeSlider(value=[1, 99.5], min=0, max=100, step=0.1,
                                      description="clim %", continuous_update=False)
        self.k_axes = check(False, "momentum axes")
        self.show_pts = check(True, "show points")
        self.click = W.ToggleButtons(
            options=[("probe pixel", "probe"), ("set Γ", "gamma"),
                     ("set M", "m"), ("set K", "k")], description="Click:")
        self.fig_frame = Figure(7.6, 6.8)
        self.fig_frame.on_click(self._on_frame_click)
        st.watch(self._draw_frame, self.view, self.frame, self.cmap, self.pct,
                 self.k_axes, self.show_pts, *self.gamma, *self.mpt, *self.kpt)
        return W.VBox([
            row(self.view, self.frame),
            row(self.cmap, self.pct, self.k_axes, self.show_pts),
            row(self.click),
            row(*self.gamma, *self.mpt, *self.kpt),
            self.fig_frame.widget,
            row(st.button("Save this image TIFF", self._save_frame),
                st.button("Save high-symmetry points CSV", self._save_points)),
        ])

    def _time_ui(self):
        st = self.status
        self.t_mode = dropdown([("fit polynomial c0 + c1·x + c2·x²", "polynomial"),
                                ("fit stepped delay stage (tda, tdb)", "stepped"),
                                ("delay axis stored in the file", "file"),
                                ("manual c0, c1, c2", "manual")],
                               "Time axis:", width="420px")
        self.c0 = num(0.0, "c0 = t(0) [fs]", step=0.1)
        self.c1 = num(0.036, "c1", step=0.001)
        self.c2 = num(0.0, "c2", step=1e-6)
        self.p0 = text("", "start values:", placeholder="phi, A0, y0, c1|tda, c2|tdb")
        self.lower = text("", "lower:", width="300px", placeholder="default")
        self.upper = text("", "upper:", width="300px", placeholder="default")
        self.auto = check(True, "search c1 start value (polynomial)")
        self.cf = num(1.0, "error correction factor", step=0.1, width="260px")
        self.cf_auto = check(True, "if it is 1, replace by χ² of this fit")
        self.range = W.IntRangeSlider(value=[0, 359], min=0, max=359,
                                      description="frames", continuous_update=False,
                                      layout=W.Layout(width="460px"))
        self.fig_time = Figure(12.4, 5.0)
        self.t_result = W.HTML()
        return W.VBox([
            row(self.t_mode, self.c0, self.c1, self.c2),
            row(self.p0, self.lower, self.upper, self.auto),
            row(self.cf, self.cf_auto, self.range),
            row(st.button("Fit averaged M points / set time axis", self._fit_time,
                          "Fitting…", "success"),
                st.button("Save arrays (.npy)", self._save_time)),
            self.t_result,
            self.fig_time.widget,
        ])

    def _point_ui(self):
        st = self.status
        self.preset = dropdown(
            ["probe pixel", "average M", "average K", "Γ"]
            + [f"M{i}" for i in range(1, 7)] + [f"K{i}" for i in range(1, 7)],
            "Point:", "M1")
        self.px = num(512, "x", W.IntText, width="110px")
        self.py = num(512, "y", W.IntText, width="110px")
        self.free = check(True, "also fit with free time coefficients")
        self.fig_point = Figure(12.4, 8.0)
        self.point_result = W.HTML()
        self._filling = False
        st.watch(self._preset_changed, self.preset)
        st.watch(self._typed_pixel, self.px, self.py)
        return W.VBox([
            row(self.preset, self.px, self.py, self.free,
                st.button("Fit point", self._fit_point, "Fitting…", "success"),
                st.button("Save trace CSV", self._save_point)),
            self.point_result,
            self.fig_point.widget,
        ])

    def _maps_ui(self):
        st = self.status
        self.step = dropdown([("every pixel", 1), ("every 2nd pixel", 2),
                              ("every 4th pixel (preview)", 4)], "Resolution:", 4)
        self.quantity = dropdown(list(QUANTITIES), "Show:", "phi", width="170px")
        self.chi_range = text("", "keep χ² in:", width="190px", placeholder="0.5, 2.5")
        self.clip = text("", "color range:", width="200px", placeholder="auto")
        self.blank = text("", "blank values in:", width="210px", placeholder="-2, 2")
        self.overlay = check(False, "overlay on raw data")
        self.fig_map = Figure(6.4, 5.6)
        self.fig_pick = Figure(6.4, 5.6)
        self.fig_map.on_click(self._on_map_click)
        st.watch(self._draw_map, self.quantity, self.chi_range, self.clip,
                 self.blank, self.overlay)
        return W.VBox([
            row(self.step,
                st.button("Compute maps", self._compute_maps,
                          "Filtering and fitting all pixels…", "success"),
                st.button("Load saved maps", self._load_maps),
                st.button("Save map TIFFs", self._save_maps)),
            row(self.quantity, self.chi_range, self.clip, self.blank, self.overlay),
            W.HTML("<i>Click on the map to see that pixel's delay trace and fit.</i>"),
            row(self.fig_map.widget, self.fig_pick.widget),
        ])

    def _analysis_ui(self):
        st = self.status
        self.radius = num(326.0, "circle radius [px]")
        self.n_circle = num(360, "points on circle", W.IntText, width="200px")
        self.a_chi = text("0.5, 2.5", "keep χ² in:", width="200px")
        self.l0 = _point_fields("line from")
        self.l1 = _point_fields("to")
        for f, v in zip(self.l0 + self.l1, (711, 275, 777, 275)):
            f.value = v
        self.a_quantity = dropdown(["phi", "A0", "y0", "chi2"], "Quantity:", "phi",
                                   width="180px")
        self.fig_an = Figure(12.4, 5.0)
        self.an_result = W.HTML()
        return W.VBox([
            section("Phases of the six M or K points",
                    row(st.button("M-point phases", lambda: self._point_phases("M"),
                                  "Fitting…"),
                        st.button("K-point phases", lambda: self._point_phases("K"),
                                  "Fitting…"),
                        st.button("Export M-point CSVs", self._export_m, "Writing…"))),
            section("Along a path",
                    row(self.a_quantity, self.a_chi),
                    row(self.radius, self.n_circle,
                        st.button("Around circle", self._circle, "Fitting…")),
                    row(*self.l0, *self.l1,
                        st.button("Along line", self._line, "Fitting…"),
                        st.button("Save path CSV", self._save_path))),
            self.an_result,
            self.fig_an.widget,
        ])

    # ------------------------------------------------------------------
    # dataset and loading
    # ------------------------------------------------------------------
    def _select(self):
        ds = self.ds = self.ctx.datasets[self.pick.value]
        self._reset()
        self.row = r = io.measurement_row(self.ctx.csv_path, ds)
        n = ds.n_frames
        # points: measurement list, else the positions noted in the notebook
        for fields, key, default in ((self.gamma, "gamma", (520, 516)),
                                     (self.mpt, "m", (885, 513)),
                                     (self.kpt, "k", (498, 62))):
            for f, v in zip(fields, r.get(key, default)):
                f.value = v
        self.filter_size.value = int(r.get("filter_size", 100))
        self.cf.value = r.get("correction_factor", 1.0)
        self.c0.value = r.get("t0", float(ds.delay[0]) if ds.delay is not None else 0.0)
        # start values of the measurement list, else those set in the notebook
        self.p0.value = ", ".join(f"{v:g}" for v in r.get("p0", [0, 0.2, 0.2, 0.025, 0]))
        self._p0_default = self.p0.value
        self.lower.value = self.upper.value = ""
        # without a stored delay axis the stage was stepped (2024 series)
        self.t_mode.value = "polynomial" if ds.delay is not None else "stepped"
        self._auto_cf = None
        self.frame.max = n - 1
        self.range.max = n - 1
        self.range.value = (0, n - 1)
        source = (f"measurement list row {r['date']} #{r['id']}" if r else
                  "no row in the measurement list: <b>check Γ, M, K</b>")
        axis = (f"file delay {ds.delay[0]:.2f}…{ds.delay[-1]:.2f} fs"
                if ds.delay is not None else "no delay axis in the file")
        self.info.value = (f"{n} frames at {ds.energy[0]:.1f} eV · {ds.polarisation} · "
                           f"{axis} · {source}")
        self._preset_changed()
        for f in (self.fig_frame, self.fig_time, self.fig_point, self.fig_map,
                  self.fig_pick, self.fig_an):
            f.clear()
            f.draw()
        self.t_result.value = self.point_result.value = self.an_result.value = ""
        self.status.info("Press <b>Load stack</b> to start.")

    def _load(self):
        ds = self.ds
        self._reset()
        stack = ds.load_stack(lambda f: self.status.progress(0.7 * f))
        self.data = rabbitt.RabbittData(
            stack, self.filter_size.value, self.fov_r.value, self.bg_size.value,
            self.nb_err.value, progress=lambda f: self.status.progress(0.7 + 0.3 * f))
        self._sum = stack.sum(axis=0, dtype=np.float64)
        if ds.delay is not None:
            self.t, self.t_label = ds.delay.copy(), "file delay"
        self._draw_frame()
        self.status.info(
            f"Loaded. Background {self.data.bg:.2f} ± {self.data.bg_std:.2f} counts, "
            f"kernel area {self.data.kernel_area} px. "
            "Next: set the time axis in tab 2.")

    def _need_data(self):
        if self.data is None:
            raise RuntimeError("Load the stack first.")
        d = self.data
        if (d.filter_size, d.fov_radius) != (self.filter_size.value, self.fov_r.value):
            raise RuntimeError("Kernel or FOV radius changed: press Load stack again.")
        return d

    def _need_time(self):
        self._need_data()
        if self.t is None:
            raise RuntimeError("No time axis yet: use tab 2 · Time axis.")
        return self.t

    def _frames(self):
        a, b = self.range.value
        return np.arange(a, b + 1)

    def _points(self):
        g = tuple(f.value for f in self.gamma)
        m, k = rabbitt.high_symmetry_points(g, tuple(f.value for f in self.mpt),
                                            tuple(f.value for f in self.kpt))
        return g, m, k

    def _axes(self, px=None):
        px = not self.k_axes.value if px is None else px
        return Axes2D(self.ds.x, self.ds.y, self.ds.unit, px)

    def _mark_points(self, ax, axes, labels=True):
        g, m, k = self._points()
        for pts, color, name in ((m, MCOL, "M"), (k, KCOL, "K"), ([g], GCOL, "Γ")):
            xy = np.array([axes.point(*p) for p in pts])
            ax.plot(xy[:, 0], xy[:, 1], "o", color=color, ms=5, ls="none")
            if labels:
                for i, (x, y) in enumerate(xy):
                    ax.annotate(name if len(pts) == 1 else f"{name}{i + 1}", (x, y),
                                color=color, fontsize=8, fontweight="bold",
                                xytext=(4, 4), textcoords="offset points")

    # ------------------------------------------------------------------
    # frames
    # ------------------------------------------------------------------
    def _draw_frame(self):
        d = self.data
        if d is None:
            return
        i, view = self.frame.value, self.view.value
        if view == "raw":
            img = d.stack[i].astype(float)
        elif view == "sum of all frames":
            img = self._sum
        elif view == "background subtracted":
            img = d.corrected(i)[0]
        else:
            value, error = d.filtered(i)
            img = value if view == "filtered" else error
        self.frame_image = img
        axes = self._axes()
        ax = self.fig_frame.clear().subplots()
        show_image(ax, img, self.cmap.value, percentiles=self.pct.value,
                   extent=axes.extent)
        axes.label(ax)
        ax.set_title(view if view.startswith("sum") else f"{view}, frame {i}")
        if self.show_pts.value:
            self._mark_points(ax, axes)
        if self.probe:
            ax.add_patch(Circle(axes.point(*self.probe),
                                axes.length(d.filter_size / 2), fill=False,
                                color="cyan", lw=1.5))
        self.fig_frame.draw()

    def _on_frame_click(self, ax, x, y):
        if self.data is None or ax is not self.fig_frame.fig.axes[0]:
            return
        p = self._axes().pixel(x, y)
        fields = {"gamma": self.gamma, "m": self.mpt, "k": self.kpt}.get(self.click.value)
        if fields:
            for f, v in zip(fields, p):
                f.value = v
        else:
            self.probe = p
            self.preset.value = "probe pixel"
            self.px.value, self.py.value = p
            self.status.guard(self._draw_frame)()
            self.status.info(f"Probe pixel {p}: see tab 3 · Point fit.")

    def _save_frame(self):
        self._need_data()
        tag = self.view.value.replace(" ", "_")
        p = io.save_tif(self.frame_image, self.ctx.out_dir(self.ds.name) /
                        f"{tag}_frame{self.frame.value:03d}.tif")
        self.status.saved(p)

    def _save_points(self):
        g, m, k = self._points()
        names = [f"M{i}" for i in range(1, 7)] + [f"K{i}" for i in range(1, 7)] + ["G"]
        axes = self._axes(px=False)
        path = self.ctx.out_dir(self.ds.name) / "high_symmetry_points.csv"
        with open(path, "w") as f:
            f.write("label,px_x,px_y,kx_ang,ky_ang\n")
            for name, p in zip(names, m + k + [g]):
                kx, ky = axes.point(*p)
                f.write(f"{name},{p[0]},{p[1]},{kx:.6f},{ky:.6f}\n")
        self.status.saved(path)

    # ------------------------------------------------------------------
    # time axis
    # ------------------------------------------------------------------
    def _fit_time(self):
        d = self._need_data()
        x = np.arange(d.n, dtype=float)
        fr = self._frames()
        mode = self.t_mode.value
        _, m, _ = self._points()
        value, error = d.average_trace(m)
        if self.cf_auto.value and self.cf.value == self._auto_cf:
            self.cf.value = 1.0     # set by an earlier fit: determine it anew
        cf = self.cf.value
        sigma = error * np.sqrt(cf)
        self.avg = (value, error)

        if mode in ("polynomial", "stepped"):
            p0 = parse_floats(self.p0.value) or None
            if mode == "stepped" and p0 and p0[3:] == parse_floats(self._p0_default)[3:]:
                p0 = None          # the field still holds polynomial coefficients
            if mode == "polynomial" and self.auto.value:
                c2 = p0[4] if p0 else 0.0
                p0 = rabbitt.guess_c1(x[fr], value[fr], sigma[fr], self.c0.value, c2=c2)
            fit = rabbitt.fit_time(x[fr], value[fr], sigma[fr], mode, self.c0.value, p0,
                                   parse_floats(self.lower.value) or None,
                                   parse_floats(self.upper.value) or None)
            self.tfit, self.t = fit, fit.time(x)
            self.t_label = f"fitted {mode}"
            if mode == "polynomial":
                self.c1.value, self.c2.value = float(fit.params[3]), float(fit.params[4])
            curve = rabbitt.sine(self.t, *fit.params[:3])
            lines = [f"{n} = {v:.6g} ± {e:.2g}" for n, v, e in
                     zip(fit.names, fit.params, fit.errors)]
            chi2 = fit.chi2
        else:
            if mode == "file":
                if self.ds.delay is None:
                    raise RuntimeError("This file stores no delay axis.")
                self.t, self.t_label = self.ds.delay.copy(), "file delay"
            else:
                self.t = rabbitt.time_polynomial(x, self.c0.value, self.c1.value,
                                                 self.c2.value)
                self.t_label = "manual polynomial"
            self.tfit = None
            p, e, c = rabbitt.fit_fixed_time(self.t[fr], value[fr], sigma[fr])
            curve = rabbitt.sine(self.t, *p[0])
            lines = [f"{n} = {v:.4g} ± {s:.2g}" for n, v, s in
                     zip(("phi", "A0", "y0"), p[0], e[0])]
            chi2 = float(c[0])

        if self.cf_auto.value and cf == 1.0:
            self.cf.value = self._auto_cf = chi2
        self.maps = None
        self.t_result.value = (
            f"<b>{self.t_label}</b> · " + " · ".join(lines) + f" · χ² = {chi2:.3f}"
            + (f" · correction factor now {self.cf.value:.3f}" if self.cf.value != cf else ""))

        axs = self.fig_time.clear().subplots(1, 2, gridspec_kw={"width_ratios": [2, 1]})
        axs[0].errorbar(self.t[fr], value[fr], error[fr], fmt="o", ms=3, alpha=0.5,
                        color="tab:blue", label="average of M points")
        axs[0].plot(self.t[fr], curve[fr], "r--", lw=2, label="fit")
        axs[0].set_xlabel("Time [fs]")
        axs[0].set_ylabel("Normalised intensity")
        axs[0].legend()
        axs[1].plot(x, self.t, label="t(x)")
        if self.t_label.endswith("polynomial"):
            axs[1].plot(x, self.c0.value + self.c1.value * x, "g--", label="linear part")
        if self.ds.delay is not None and mode != "file":
            axs[1].plot(x, self.ds.delay, ":", color="0.4", label="file delay")
        axs[1].set_xlabel("Delay scan number")
        axs[1].set_ylabel("Time [fs]")
        axs[1].grid(True)
        axs[1].legend()
        self.fig_time.draw()

    def _save_time(self):
        self._need_time()
        if not hasattr(self, "avg"):
            raise RuntimeError("Run the M-point fit first.")
        out = self.ctx.out_dir(self.ds.name)
        pre = f"fs{self.data.filter_size}_"
        arrays = {"xaxis_dsno": np.arange(self.data.n),
                  "xaxis_dsno2time": self.t,
                  "avg_mpoints": self.avg[0], "avg_mpoints_error": self.avg[1]}
        if self.tfit:
            arrays.update(fit_params=self.tfit.params, fit_params_error=self.tfit.errors,
                          fit_chi2=np.array(self.tfit.chi2))
        for name, a in arrays.items():
            np.save(out / f"{pre}{name}.npy", a)
        self.status.saved(*(out / f"{pre}{n}.npy" for n in arrays))

    # ------------------------------------------------------------------
    # single points
    # ------------------------------------------------------------------
    def _preset_changed(self):
        if self.ds is None:
            return
        g, m, k = self._points()
        name = self.preset.value
        if name == "Γ":
            point = g
        elif name[0] in "MK" and name[1:].isdigit():
            point = (m if name[0] == "M" else k)[int(name[1:]) - 1]
        else:
            return
        self._filling = True
        try:
            self.px.value, self.py.value = point
        finally:
            self._filling = False

    def _typed_pixel(self):
        """Editing x or y by hand leaves the named preset."""
        if not self._filling and not self.preset.value.startswith("average"):
            self.preset.value = "probe pixel"

    def _fit_pixel(self, point):
        """(trace stages, params, errors, chi2) with the current time axis."""
        t, fr = self._need_time(), self._frames()
        tr = self.data.trace(*point)
        p, e, c = rabbitt.fit_fixed_time(
            t[fr], tr["value"][fr], tr["error"][fr] * np.sqrt(self.cf.value))
        return tr, p[0], e[0], float(c[0])

    def _fit_label(self, p, e, chi2):
        return (rf"$\phi$ = {p[0]:.3f} $\pm$ {e[0]:.3f}" "\n"
                rf"$A_0$ = {p[1]:.3f} $\pm$ {e[1]:.3f}" "\n"
                rf"$y_0$ = {p[2]:.3f} $\pm$ {e[2]:.3f}" "\n"
                rf"$\chi^2$ = {chi2:.3f}")

    def _plot_fit(self, ax, value, error, p, e, chi2):
        t, fr = self.t, self._frames()
        ax.errorbar(t[fr], value[fr], error[fr], fmt="o", ms=3, alpha=0.5,
                    color="tab:cyan")
        ax.plot(t[fr], rabbitt.sine(t, *p)[fr], "r--", label=self._fit_label(p, e, chi2))
        ax.set_xlabel(f"Time [fs] ({self.t_label})")
        ax.set_ylabel("Normalised intensity")
        ax.legend(loc="upper right", fontsize=8)

    def _fit_point(self):
        d = self._need_data()
        t, fr = self._need_time(), self._frames()
        x = np.arange(d.n, dtype=float)
        self._preset_changed()          # Γ, M or K may have been moved
        name = self.preset.value
        if name.startswith("average"):
            g, m, k = self._points()
            value, error = d.average_trace(m if name.endswith("M") else k)
            p, e, c = rabbitt.fit_fixed_time(t[fr], value[fr],
                                             error[fr] * np.sqrt(self.cf.value))
            p, e, chi2, stages, title = p[0], e[0], float(c[0]), None, name
        else:
            point = (self.px.value, self.py.value)
            stages, p, e, chi2 = self._fit_pixel(point)
            value, error = stages["value"], stages["error"]
            title = f"{name} at {point}"
        self.point_data = (title, value, error, p)

        fig = self.fig_point.clear()
        if stages:
            gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.5])
            for col, (key, label) in enumerate((("filtered", "kernel mean [counts]"),
                                                ("fov_norm", "after FOV normalisation"))):
                ax = fig.add_subplot(gs[0, col])
                v, err = stages[key], stages[key + "_err"]
                ax.plot(x, v, ".-", lw=0.8)
                ax.fill_between(x, v - err, v + err, alpha=0.3)
                ax.set_title(label, fontsize=10)
                ax.set_xlabel("Delay scan number")
            ax = fig.add_subplot(gs[1, :])
        else:
            ax = fig.subplots()
        self._plot_fit(ax, value, error, p, e, chi2)
        ax.set_title(title)

        msg = ""
        if self.free.value:
            mode = self.tfit.model if self.tfit else "polynomial"
            start = ([p[0], max(p[1], 1e-3), p[2], self.c1.value, self.c2.value]
                     if mode == "polynomial" else None)
            try:
                free = rabbitt.fit_time(x[fr], value[fr],
                                        error[fr] * np.sqrt(self.cf.value),
                                        mode, self.c0.value, start)
                ax.plot(t[fr], rabbitt.sine(free.time(x), *free.params[:3])[fr], "g-",
                        alpha=0.7, label="free time coefficients\n"
                        rf"$\chi^2$ = {free.chi2:.3f}")
                ax.legend(loc="upper right", fontsize=8)
                msg = "free fit: " + ", ".join(
                    f"{n} = {v:.5g}" for n, v in zip(free.names, free.params))
            except Exception as exc:  # noqa: BLE001
                msg = f"free fit failed: {exc}"
        self.point_result.value = msg
        self.fig_point.draw()

    def _save_point(self):
        self._need_time()
        if not hasattr(self, "point_data"):
            raise RuntimeError("Fit a point first.")
        title, value, error, p = self.point_data
        tag = "".join(c if c.isalnum() else "_" for c in title).strip("_")
        path = io.save_columns(
            self.ctx.out_dir(self.ds.name) / f"trace_{tag}.csv",
            {"DSNo": np.arange(len(value)), "Time_fs": self.t, "value": value,
             "error": error, "fit": rabbitt.sine(self.t, *p)})
        self.status.saved(path)

    # ------------------------------------------------------------------
    # maps
    # ------------------------------------------------------------------
    def _maps_path(self):
        return (self.ctx.out_dir(self.ds.name)
                / f"fs{self.filter_size.value}_step{self.step.value}_maps.npz")

    def _compute_maps(self):
        d = self._need_data()
        t = self._need_time()
        self.maps = d.phase_maps(t, self._frames(), self.cf.value, self.step.value,
                                 progress=self.status.progress)
        self.map_info = {"step": self.step.value, "time": self.t_label,
                         "cf": self.cf.value}
        np.savez_compressed(self._maps_path(), **self.maps, t=t,
                            correction_factor=self.cf.value,
                            frames=self._frames(), time_label=self.t_label)
        self._draw_map()
        self.status.info(f"Maps computed ({self.t_label}) and cached in "
                         f"<code>{self._maps_path()}</code>")

    def _load_maps(self):
        self._need_data()
        path = self._maps_path()
        if not path.exists():
            raise FileNotFoundError(f"no saved maps at {path}")
        with np.load(path) as z:
            self.maps = {k: z[k] for k in
                         ("phi", "phi_err", "A0", "A0_err", "y0", "y0_err", "chi2")}
            self.t, self.t_label = z["t"], str(z["time_label"])
            self.cf.value = float(z["correction_factor"])
            frames = z["frames"]
        self.range.value = (int(frames[0]), int(frames[-1]))
        self.map_info = {"step": self.step.value, "time": self.t_label,
                         "cf": self.cf.value}
        self._draw_map()
        self.status.info(f"Loaded maps with their time axis ({self.t_label}).")

    def _shown_map(self):
        m = self.maps[self.quantity.value].copy()
        keep = parse_floats(self.chi_range.value)
        if keep:
            chi = self.maps["chi2"]
            m[~((chi >= keep[0]) & (chi <= keep[1]))] = np.nan
        blank = parse_floats(self.blank.value)
        if blank:
            m[(m >= blank[0]) & (m <= blank[1])] = np.nan
        return m

    def _map_extent(self, axes):
        s = self.map_info["step"]
        ny, nx = self.maps["phi"].shape
        left, top = axes.point(-s / 2, -s / 2)
        right, bottom = axes.point((nx - 0.5) * s, (ny - 0.5) * s)
        return (left, right, bottom, top)

    def _draw_map(self):
        if self.maps is None:
            return
        q = self.quantity.value
        label, cmap = QUANTITIES[q]
        m = self._shown_map()
        axes = self._axes()
        clim = parse_floats(self.clip.value) or None
        if clim is None and q == "phi":
            clim = (-np.pi, np.pi)
        ax = self.fig_map.clear().subplots()
        if self.overlay.value:
            base = self.data.stack[self.frame.value].astype(float)
            show_image(ax, base, "gray", percentiles=self.pct.value,
                       extent=axes.extent, colorbar=False)
        im = show_image(ax, m, cmap, clim=clim, percentiles=(1, 99),
                        extent=self._map_extent(axes), label=label)
        if self.overlay.value:
            im.set_alpha(0.55)
        axes.label(ax)
        ax.set_title(f"{label} · {self.map_info['time']}")
        self._mark_points(ax, axes)
        if self.probe:
            ax.add_patch(Circle(axes.point(*self.probe),
                                axes.length(self.data.filter_size / 2),
                                fill=False, color="cyan", lw=1.5))
        self.fig_map.draw()

    def _on_map_click(self, ax, x, y):
        if self.maps is None or ax is not self.fig_map.fig.axes[0]:
            return
        self.probe = self._axes().pixel(x, y)
        self.status.guard(self._show_pick)()

    def _show_pick(self):
        self.px.value, self.py.value = self.probe
        self.preset.value = "probe pixel"
        tr, p, e, chi2 = self._fit_pixel(self.probe)
        ax = self.fig_pick.clear().subplots()
        self._plot_fit(ax, tr["value"], tr["error"], p, e, chi2)
        ax.set_title(f"pixel {self.probe}")
        self.fig_pick.draw()
        self._draw_map()

    def _save_maps(self):
        if self.maps is None:
            raise RuntimeError("Compute or load maps first.")
        out = self.ctx.out_dir(self.ds.name)
        pre = f"fs{self.data.filter_size}_step{self.map_info['step']}"
        saved = [io.save_tif(np.nan_to_num(v), out / f"{pre}_{k}_map.tif")
                 for k, v in self.maps.items()]
        png = out / f"{pre}_{self.quantity.value}_map.png"
        self.fig_map.fig.savefig(png, dpi=600)
        self.status.saved(*saved, png)

    # ------------------------------------------------------------------
    # analysis
    # ------------------------------------------------------------------
    def _fit_points(self, points):
        params, errors, chi2, traces = [], [], [], []
        for i, pt in enumerate(points):
            try:
                tr, p, e, c = self._fit_pixel(pt)
            except ValueError:           # outside the field of view
                tr, p, e, c = None, [np.nan] * 3, [np.nan] * 3, np.nan
            params.append(p)
            errors.append(e)
            chi2.append(c)
            traces.append(tr)
            self.status.progress((i + 1) / len(points))
        return np.array(params), np.array(errors), np.array(chi2), traces

    def _point_phases(self, kind):
        self._need_time()
        _, m, k = self._points()
        p, e, chi2, _ = self._fit_points(m if kind == "M" else k)
        rel, rel_err, mean, mean_err = rabbitt.relative_phases(p[:, 0], e[:, 0])
        labels = np.arange(1, 12, 2) if kind == "M" else np.arange(1, 7)
        axs = self.fig_an.clear().subplots(1, 2)
        for ax, v, s, title in ((axs[0], p[:, 0], e[:, 0], r"$\phi$"),
                                (axs[1], rel, rel_err, r"$\phi - \langle\phi\rangle$")):
            ax.errorbar(labels, v, s, color="#EA558F", ls="--", lw=1)
            for i in range(6):
                ax.errorbar(labels[i], v[i], s[i], marker="o", color=OCLOCK[i])
            ax.set_xticks(labels)
            ax.set_xlabel(f"{kind} point" + (" (o'clock)" if kind == "M" else ""))
            ax.set_ylabel(f"{title} [rad]")
        self.fig_an.draw()
        self.an_result.value = (
            f"circular mean φ = {mean:.3f} ± {mean_err:.3f} rad<br>"
            + " · ".join(f"{kind}{i + 1}: φ={p[i, 0]:.3f}±{e[i, 0]:.3f}, χ²={chi2[i]:.2f}"
                         for i in range(6)))

    def _export_m(self):
        t, fr = self._need_time(), self._frames()
        _, m, _ = self._points()
        p, e, chi2, traces = self._fit_points(m)
        if any(tr is None for tr in traces):
            raise RuntimeError("Some M points lie outside the field of view.")
        out = self.ctx.out_dir(self.ds.name)
        pre = f"fs{self.data.filter_size}_"
        columns = {"DSNo": fr, "Time_fs": t[fr]}
        for i, tr in enumerate(traces):
            columns[f"M{i + 1}"] = tr["value"][fr]
            columns[f"M{i + 1}_err"] = tr["error"][fr]
            columns[f"M{i + 1}_fit"] = rabbitt.sine(t[fr], *p[i])
        data_csv = io.save_columns(out / f"{pre}Moclock_points_data_with_fit.csv", columns)
        nan = np.nan
        if self.tfit and self.tfit.model == "polynomial":
            c1, c1e, c2, c2e = (self.tfit.params[3], self.tfit.errors[3],
                                self.tfit.params[4], self.tfit.errors[4])
        else:
            c1 = c1e = c2 = c2e = nan
        fit_csv = io.save_columns(out / f"{pre}fit_parameters_output.csv", {
            "M": 2 * np.arange(6) + 1,
            "c1": np.full(6, c1), "c1_err": np.full(6, c1e),
            "c2": np.full(6, c2), "c2_err": np.full(6, c2e),
            "phi": p[:, 0], "phi_err": e[:, 0], "y0": p[:, 2], "y0_err": e[:, 2],
            "A0": p[:, 1], "A0_err": e[:, 1], "chi2": chi2})
        self.status.saved(data_csv, fit_csv)

    def _path(self, points, positions, xlabel, title):
        self._need_time()
        p, e, chi2, _ = self._fit_points(points)
        q = self.a_quantity.value
        col = {"phi": 0, "A0": 1, "y0": 2}.get(q)
        v = chi2 if q == "chi2" else p[:, col]
        s = np.zeros_like(v) if q == "chi2" else e[:, col]
        keep = parse_floats(self.a_chi.value)
        sel = np.isfinite(v)
        if keep:
            sel &= (chi2 >= keep[0]) & (chi2 <= keep[1])
        pts = np.array(points)
        self.path_data = {"index": positions, "x": pts[:, 0], "y": pts[:, 1],
                          "phi": p[:, 0], "phi_err": e[:, 0], "A0": p[:, 1],
                          "A0_err": e[:, 1], "y0": p[:, 2], "y0_err": e[:, 2],
                          "chi2": chi2}
        axs = self.fig_an.clear().subplots(1, 2, gridspec_kw={"width_ratios": [1, 2]})
        axes = self._axes(px=True)
        show_image(axs[0], self._sum, "viridis", colorbar=False)
        axs[0].plot(pts[:, 0], pts[:, 1], color="magenta", lw=2)
        self._mark_points(axs[0], axes, labels=False)
        axs[1].errorbar(positions[sel], v[sel], s[sel], color="magenta", marker="x",
                        ls="--", alpha=0.6)
        axs[1].set_xlabel(xlabel)
        axs[1].set_ylabel(QUANTITIES[q][0])
        axs[1].set_title(title)
        self.fig_an.draw()
        self.an_result.value = f"{int(sel.sum())} of {len(points)} points shown"

    def _circle(self):
        g, _, _ = self._points()
        pts = rabbitt.circle_points(g, self.radius.value, self.n_circle.value)
        self._path(pts, np.arange(len(pts)), "Circle segment index",
                   f"around the circle R = {self.radius.value:g} px")

    def _line(self):
        pts = rabbitt.line_points(tuple(f.value for f in self.l0),
                                  tuple(f.value for f in self.l1))
        self._path(pts, np.arange(len(pts)), "Point index", "along the line")

    def _save_path(self):
        if not hasattr(self, "path_data"):
            raise RuntimeError("Compute a circle or line first.")
        p = io.save_columns(self.ctx.out_dir(self.ds.name) / "path_fit.csv",
                            self.path_data)
        self.status.saved(p)
