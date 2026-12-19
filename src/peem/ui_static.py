"""Tab for the static (energy dependent) k-space and real-space stacks."""

from __future__ import annotations

import ipywidgets as W
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

from . import io, static
from .ui_common import (CMAPS, Axes2D, Figure, Status, check, dropdown, num,
                        row, section, show_image, text)

GM_COLOR, GK_COLOR = "red", "blue"
MARKERS = "osv^Dx"
COLORS = ["#F39345", "#9BC437", "#00ADC1", "#006699", "#9A5A9F", "#EA558F"]


class StaticTab:
    def __init__(self, ctx):
        self.ctx = ctx
        self.status = Status()
        self.ds = None
        self._stack = None             # (path, stack) for ROI spectra
        self._roi = None
        self._line = []
        self._cuts = []

        options = [(f"{d.kind}: {d.name}", n) for n, d in ctx.datasets.items()
                   if d.kind != io.RABBITT]
        self.pick = dropdown(options or [("no static stacks found", None)],
                             "Dataset:", width="760px")
        self.info = W.HTML()

        self.tabs = W.Tab(children=[self._viewer(), self._symmetry(), self._cuts_ui()])
        for i, t in enumerate(["Viewer", "Symmetrise", "Line cuts"]):
            self.tabs.set_title(i, t)
        self.widget = W.VBox([row(self.pick), self.info, self.tabs, self.status.widget])
        self.status.watch(self._select, self.pick)
        if options:
            self.status.guard(self._select)()

    # ------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------
    def _viewer(self):
        st = self.status
        self.energy = W.SelectionSlider(options=[("-", 0)], description="Energy:",
                                        continuous_update=False,
                                        layout=W.Layout(width="460px"))
        self.e_box = num(0.0, "E [eV]", step=0.05, width="150px")
        self.half = num(0.0, "average ± eV", step=0.1)
        self.bg = num(0, "bg corner [px]", W.IntText)
        self.show = W.ToggleButtons(
            options=[("raw", "raw"), ("symmetrised & corrected", "processed")],
            value="raw", description="Image:", style={"button_width": "170px"})
        self.cmap = dropdown(CMAPS, "cmap", "magma", width="200px")
        self.pct = W.FloatRangeSlider(value=[1, 99.5], min=0, max=100, step=0.1,
                                      description="clim %", continuous_update=False)
        self.log_scale = check(False, "log scale")
        self.px_axes = check(False, "pixel axes")
        self.click = W.ToggleButtons(options=[("ROI spectrum", "roi"),
                                              ("line profile", "line")],
                                     description="Click:")
        self.roi_r = num(10, "ROI radius [px]", W.IntText)
        self.width = num(5, "profile width [px]", W.IntText)
        self.fig_img = Figure(6.2, 5.4)
        self.fig_side = Figure(6.2, 5.4)
        self.fig_img.on_click(self._on_click)

        st.watch(self._draw_viewer, self.energy, self.half, self.bg, self.cmap,
                 self.pct, self.log_scale, self.px_axes, self.show)
        st.watch(self._energy_typed, self.e_box)
        self.energy.observe(lambda _: self._energy_moved(), names="value")
        st.watch(self._draw_side, self.roi_r, self.width, self.click)
        return W.VBox([
            row(self.show),
            row(self.energy, self.e_box, self.half, self.bg),
            row(self.cmap, self.pct, self.log_scale, self.px_axes),
            row(self.click, self.roi_r, self.width),
            row(self.fig_img.widget, self.fig_side.widget),
            row(st.button("Save image TIFF", self._save_image),
                st.button("Save spectrum / profile CSV", self._save_side)),
        ])

    def _symmetry(self):
        st = self.status
        self.s_bg = num(50, "bg corner [px]", W.IntText)
        self.s_angle = num(8.3, "rotate [deg]", step=0.1)
        self.s_fold = num(6, "fold (1 = off)", W.IntText)
        self.s_extra = check(False, "extra unrotated copy (notebook p-pol)")
        self.s_mask = check(True, "mask outside FOV")
        self.s_thr = num(0.2, "FOV threshold", step=0.05)
        self.s_smooth = num(10.0, "radial smoothing [px]", width="200px")
        self.s_kangle = num(330.0, "Γ-K angle [deg]")
        for w in (self.s_bg, self.s_angle, self.s_fold, self.s_extra, self.s_mask,
                  self.s_thr, self.s_smooth):
            w.observe(lambda _: self._settings_changed(), names="value")
        self.s_list = text("", "Gallery energies [eV]:", placeholder="7.6, 15, 6.7-8.1")
        self.fig_sym = Figure(12.4, 5.6)
        return W.VBox([
            row(self.s_bg, self.s_angle, self.s_fold, self.s_extra),
            row(self.s_mask, self.s_thr, self.s_smooth, self.s_kangle),
            row(st.button("Process current energy", self._draw_symmetry,
                          "Rotating…", "success"),
                self.s_list,
                st.button("Gallery", self._gallery, "Processing…"),
                st.button("Save TIFF(s)", self._save_symmetry, "Saving…",
                          tooltip="Current energy, or all gallery energies")),
            self.fig_sym.widget,
        ])

    def _cuts_ui(self):
        st = self.status
        self.c_list = text("7.6", "Energies [eV]:", placeholder="7.6, 15, 6.7-8.1")
        self.c_gm = num(1.48, "Γ-M [1/Å]", step=0.01)
        self.c_gk = num(1.71, "Γ-K [1/Å]", step=0.01)
        self.c_kpp = num(0.0044, "1/Å per px", step=0.0001)
        self.c_gx = num(512, "Γ x", W.IntText, width="120px")
        self.c_gy = num(512, "Γ y", W.IntText, width="120px")
        self.c_num = num(80, "points", W.IntText, width="130px")
        self.c_box = num(4, "box [px]", W.IntText, width="130px")
        self.c_proc = check(True, "use Symmetrise settings")
        self.c_norm = dropdown([("none", "none"), ("to max", "max"), ("to area", "area")],
                               "normalise:", "none", width="190px")
        self.c_swap = check(False, "swap row/col (as notebook full-path cells)")
        self.c_label = text("", "Label:", width="220px")
        self.fig_cut = Figure(12.4, 5.6)
        self.status.watch(self._draw_cuts, self.c_norm)
        self.pinned = W.HTML()
        return W.VBox([
            row(self.c_list, self.c_label),
            row(self.c_gm, self.c_gk, self.c_kpp, self.c_gx, self.c_gy),
            row(self.c_num, self.c_box, self.c_proc, self.c_norm, self.c_swap),
            row(st.button("Compute cuts", self._compute_cuts, "Sampling…", "success"),
                st.button("Pin for comparison", self._pin),
                st.button("Clear pins", self._unpin),
                st.button("Save cuts TXT", self._save_cuts)),
            self.pinned,
            self.fig_cut.widget,
        ])

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def _select(self):
        ds = self.ds = self.ctx.datasets[self.pick.value]
        self._roi, self._line, self._cuts, self._stack = None, [], [], None
        current = (ds.energy[len(ds.energy) // 2] if ds.is_kspace else ds.energy[-1])
        if ds.is_kspace and ds.energy.min() <= 7.6 <= ds.energy.max():
            current = 7.6
        self.energy.options = [(f"{e:.2f} eV", i) for i, e in enumerate(ds.energy)]
        self.energy.value = ds.energy_index(current)
        self.e_box.value = float(ds.energy[self.energy.value])
        self.show.value = "raw"
        self.show.layout.display = "" if ds.is_kspace else "none"
        if ds.k_per_px:
            self.c_kpp.value = ds.k_per_px
        self.c_label.value = (ds.polarisation or "He II"
                              if ds.is_kspace else "")
        self.info.value = (
            f"{ds.kind} · {ds.shape[0]} energies {ds.energy[0]:.2f}–{ds.energy[-1]:.2f} eV"
            f" · {ds.shape[2]}×{ds.shape[1]} px · {ds.polarisation or 'polarisation not set'}")
        # symmetrisation and Gamma-M/K cuts only make sense in momentum space
        for child in self.tabs.children[1:]:
            child.layout.display = "" if ds.is_kspace else "none"
        if not ds.is_kspace:
            self.tabs.selected_index = 0
        self.fig_sym.clear(), self.fig_sym.draw()
        self.fig_cut.clear(), self.fig_cut.draw()
        self._draw_viewer()
        self._draw_side()

    def _energy_typed(self):
        if self.ds is not None:
            i = self.ds.energy_index(self.e_box.value)
            if i != self.energy.value:
                self.energy.value = i

    def _energy_moved(self):
        if self.ds is not None:
            e = float(self.ds.energy[self.energy.value])
            if abs(self.e_box.value - e) > 1e-9:
                self.e_box.value = e

    def _settings_changed(self):
        if self.ds is not None and self.show.value == "processed":
            self.status.guard(self._draw_viewer)()

    def _frames_for(self, item):
        """(label, mean image) for "7.6" or an interval "6.7-8.1"."""
        parts = [float(v) for v in item.split("-") if v.strip()]
        i0 = self.ds.energy_index(parts[0])
        i1 = self.ds.energy_index(parts[-1])
        e = self.ds.energy
        label = f"{e[i0]:.2f}" if i0 == i1 else f"{e[i0]:.2f}-{e[i1]:.2f}"
        return label, self.ds.mean_frames(i0, i1)

    def _items(self, s):
        items = [v.strip() for v in s.replace(";", ",").split(",") if v.strip()]
        return [self._frames_for(v) for v in items]

    def _current(self):
        e = self.ds.energy[self.energy.value]
        if self.half.value <= 0:
            return f"{e:.2f}", self.ds.frame(self.energy.value).astype(float)
        return self._frames_for(f"{e - self.half.value}-{e + self.half.value}")

    def _axes(self):
        return Axes2D(self.ds.x, self.ds.y, self.ds.unit, self.px_axes.value)

    # ------------------------------------------------------------------
    # viewer
    # ------------------------------------------------------------------
    def _draw_viewer(self):
        if self.ds is None:
            return
        label, img = self._current()
        processed = self.show.value == "processed" and self.ds.is_kspace
        if processed:
            res = self._process(img)
            self.image = res.image
        else:
            self.image = static.subtract_background(img, self.bg.value)
        self.image_label = label
        ax = self.fig_img.clear().subplots()
        axes = self._axes()
        show_image(ax, self.image, self.cmap.value, percentiles=self.pct.value,
                   extent=axes.extent, log=self.log_scale.value, label="counts")
        axes.label(ax)
        ax.set_title(f"E = {label} eV" + (" (symmetrised & corrected)" if processed else ""))
        if self._roi:
            ax.add_patch(Circle(axes.point(*self._roi), axes.length(self.roi_r.value),
                                fill=False, color="cyan", lw=1.5))
        if self._line:
            pts = np.array([axes.point(*p) for p in self._line])
            ax.plot(pts[:, 0], pts[:, 1], "o-", color="lime", lw=1.2, ms=4)
        self.fig_img.draw()

    def _on_click(self, ax, x, y):
        if self.ds is None or ax is not self.fig_img.fig.axes[0]:
            return
        p = self._axes().pixel(x, y)
        if self.click.value == "roi":
            self._roi = p
        else:
            self._line = [p] if len(self._line) != 1 else [self._line[0], p]
        self.status.guard(self._after_click, "Reading…")()

    def _after_click(self):
        self._draw_viewer()
        self._draw_side()

    def _load_stack(self):
        if self._stack is None or self._stack[0] != self.ds.path:
            self.status.info("<i>Loading the full stack once for spectra…</i>")
            self.status.bar.layout.visibility = "visible"
            self._stack = (self.ds.path, self.ds.load_stack(self.status.progress))
            self.status.bar.layout.visibility = "hidden"
            self.status.info("Stack loaded.")
        return self._stack[1]

    def _draw_side(self):
        if self.ds is None:
            return
        ax = self.fig_side.clear().subplots()
        self.side = None
        if self.click.value == "roi" and self._roi:
            stack = self._load_stack()
            bg = (stack[:, :self.bg.value, :self.bg.value].mean(axis=(1, 2))
                  if self.bg.value > 0 else 0.0)
            spec = static.disc_spectrum(stack, self._roi, self.roi_r.value, bg)
            ax.plot(self.ds.energy, spec, "-", color=COLORS[3])
            ax.axvline(self.ds.energy[self.energy.value], color="0.6", ls="--")
            ax.set_xlabel("Kinetic energy [eV]")
            ax.set_ylabel("Mean counts in ROI")
            ax.set_title(f"ROI at pixel {self._roi}")
            self.side = ("spectrum", {"energy_eV": self.ds.energy, "intensity": spec})
        elif self.click.value == "line" and len(self._line) == 2:
            d, values = static.profile(self.image, *self._line, self.width.value)
            axes = self._axes()
            d = d * (1 if axes.px else abs(axes.dx))
            unit = "px" if axes.px else ("um" if self.ds.unit == "um" else "1/A")
            ax.plot(d, values, color=COLORS[3])
            ax.set_xlabel(f"Distance [{unit}]")
            ax.set_ylabel("Intensity")
            ax.set_title(f"Profile at {self.image_label} eV")
            self.side = ("profile", {f"distance_{unit.replace('/', 'per')}": d,
                                     "intensity": values})
        else:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "click on the image:\nonce for an ROI spectrum,\n"
                    "twice for a line profile", ha="center", va="center")
        self.fig_side.draw()

    def _save_image(self):
        out = self.ctx.out_dir(self.ds.name)
        p = io.save_tif(self.image, out / f"image_{self.image_label}eV.tif")
        self.status.saved(p)

    def _save_side(self):
        if not self.side:
            self.status.warn("Nothing to save yet: click on the image first.")
            return
        kind, columns = self.side
        tag = (f"x{self._roi[0]}y{self._roi[1]}r{self.roi_r.value}" if kind == "spectrum"
               else f"{self.image_label}eV")
        p = io.save_columns(self.ctx.out_dir(self.ds.name) / f"{kind}_{tag}.csv", columns)
        self.status.saved(p)

    # ------------------------------------------------------------------
    # symmetrisation
    # ------------------------------------------------------------------
    def _process(self, img):
        return static.process_slice(
            img, self.s_bg.value, self.s_angle.value, self.s_fold.value,
            self.s_extra.value, self.s_mask.value, self.s_thr.value,
            self.s_smooth.value)

    def _overlay(self, ax, res):
        cx, cy = res.center
        r = res.radius
        ax.add_patch(Circle((cx, cy), 12, color="#EA558F"))
        ax.add_patch(Circle((cx, cy), r, fill=False, color="red", ls="--", lw=1.2))
        a = np.radians(self.s_kangle.value)
        for end, color, name in (((cx + r, cy), GM_COLOR, r"$\Gamma-M$"),
                                 ((cx + r * np.cos(a), cy + r * np.sin(a)),
                                  GK_COLOR, r"$\Gamma-K$")):
            ax.plot([cx, end[0]], [cy, end[1]], color=color, lw=1.2)
            ax.text(*end, name, color=color, fontsize=9, ha="center", va="bottom")

    def _draw_symmetry(self):
        label, img = self._current()
        res = self._process(img)
        axs = self.fig_sym.clear().subplots(1, 2)
        show_image(axs[0], img, self.cmap.value, percentiles=self.pct.value)
        axs[0].set_title(f"Raw {label} eV")
        show_image(axs[1], res.image, self.cmap.value, percentiles=self.pct.value)
        self._overlay(axs[1], res)
        axs[1].set_title(f"Processed: centre {res.center}, R = {res.radius} px, "
                         f"mean = {res.mean_positive:.1f}", fontsize=10)
        self.fig_sym.draw()

    def _gallery(self):
        items = self._items(self.s_list.value)
        if not items:
            self.status.warn("Enter energies for the gallery, e.g. 7.6, 15, 6.7-8.1")
            return
        axs = self.fig_sym.clear().subplots(2, len(items), squeeze=False)
        for i, (label, img) in enumerate(items):
            res = self._process(img)
            show_image(axs[0, i], img, "gray", colorbar=False)
            show_image(axs[1, i], res.image, "gray", colorbar=False)
            self._overlay(axs[1, i], res)
            axs[0, i].set_title(f"{label} eV")
            axs[0, i].set_axis_off()
            axs[1, i].set_axis_off()
            self.status.progress((i + 1) / len(items))
        out = self.ctx.out_dir(self.ds.name) / "gallery.png"
        self.fig_sym.fig.savefig(out, dpi=300)
        self.fig_sym.draw()
        self.status.saved(out)

    def _save_symmetry(self):
        items = self._items(self.s_list.value) or [self._current()]
        out = self.ctx.out_dir(self.ds.name)
        saved = []
        for i, (label, img) in enumerate(items):
            res = self._process(img)
            saved.append(io.save_tif(
                res.image, out / f"symmetrized_{self.s_fold.value}fold_{label}eV.tif"))
            self.status.progress((i + 1) / len(items))
        self.status.saved(*saved)

    # ------------------------------------------------------------------
    # line cuts
    # ------------------------------------------------------------------
    def _compute_cuts(self):
        items = self._items(self.c_list.value)
        if not items:
            self.status.warn("Enter at least one energy.")
            return
        gamma = (self.c_gx.value, self.c_gy.value)
        m, k = static.gamma_m_k(gamma, self.c_kpp.value, self.c_gm.value,
                                self.c_gk.value, k_angle=self.s_kangle.value)
        self._cuts, images = [], []
        for i, (label, img) in enumerate(items):
            data = self._process(img).image if self.c_proc.value else img
            images.append(data)
            for path, end in (("GM", m), ("GK", k)):
                values = static.line_cut(data, gamma, end, self.c_num.value,
                                         self.c_box.value, self.c_swap.value)
                self._cuts.append({"label": self.c_label.value or self.ds.name,
                                   "energy": label, "path": path, "values": values,
                                   "dataset": self.ds.name})
            self.status.progress((i + 1) / len(items))
        self._cut_geometry = (images[0], items[0][0], gamma, m, k)
        self._draw_cuts()

    def _draw_cuts(self):
        fig = self.fig_cut.clear()
        axs = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.5]})
        if self._cuts:
            img, label, gamma, m, k = self._cut_geometry
            show_image(axs[0], img, "gray")
            for end, color, name in ((m, GM_COLOR, "Γ-M"), (k, GK_COLOR, "Γ-K")):
                if self.c_swap.value:      # draw what is really sampled
                    pts = [(gamma[1], gamma[0]), (end[1], end[0])]
                else:
                    pts = [gamma, end]
                axs[0].plot(*zip(*pts), color=color, label=name)
            axs[0].legend(loc="lower right", fontsize=8)
            axs[0].set_title(f"{label} eV")
        for i, c in enumerate(self.ctx.pinned_cuts + [
                c for c in self._cuts if not self._is_pinned(c)]):
            v = self._normalised(c["values"])
            n = i // 2                  # n-th energy / pinned set: lighter shade
            base = to_rgb(GM_COLOR if c["path"] == "GM" else GK_COLOR)
            shade = tuple(b + (1 - b) * min(0.25 * n, 0.7) for b in base)
            axs[1].plot(v, "-" if c["path"] == "GM" else "--", color=shade,
                        marker=MARKERS[n % len(MARKERS)], ms=3,
                        label=f"{c['label']} {c['energy']} eV {c['path']}")
        axs[1].set_xlabel("Points from Γ")
        axs[1].set_ylabel({"none": "Intensity (arb. units)", "max": "Intensity / max",
                            "area": "Intensity / area"}[self.c_norm.value])
        if axs[1].lines:
            axs[1].legend(fontsize=8)
        self.fig_cut.draw()

    def _normalised(self, values):
        """Cut scaled to unit maximum, or to unit area over the point index."""
        if self.c_norm.value == "max":
            return values / np.max(values)
        if self.c_norm.value == "area":
            return values / np.sum((values[1:] + values[:-1]) / 2)   # trapezoid
        return values

    def _is_pinned(self, cut):
        return any(cut is p for p in self.ctx.pinned_cuts)

    def _pin(self):
        self.ctx.pinned_cuts += [c for c in self._cuts if not self._is_pinned(c)]
        self._show_pins()

    def _unpin(self):
        self.ctx.pinned_cuts.clear()
        self._show_pins()
        self._draw_cuts()

    def _show_pins(self):
        n = len(self.ctx.pinned_cuts)
        self.pinned.value = f"<i>{n} cut(s) pinned</i>" if n else ""

    def _save_cuts(self):
        cuts = self.ctx.pinned_cuts + [c for c in self._cuts if not self._is_pinned(c)]
        if not cuts:
            self.status.warn("Compute cuts first.")
            return
        n = min(len(c["values"]) for c in cuts)
        columns = {"Point_Index": np.arange(n)}
        for c in cuts:
            name = f"{c['label']}_{c['energy']}eV_{c['path']}".replace(" ", "_")
            while name in columns:
                name += "_"
            columns[name] = c["values"][:n]
        p = io.save_columns(self.ctx.out_dir("line_cuts") /
                            f"line_cuts_{self.ds.name}.txt", columns, delimiter=" ")
        self.status.saved(p)
