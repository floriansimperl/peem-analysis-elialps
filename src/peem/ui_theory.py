"""Tab comparing the experiment with the calculations (band structure,
avoided-crossing coupling, matrix elements, PBE PADs)."""

from __future__ import annotations

from pathlib import Path

import ipywidgets as W
import numpy as np

from . import io, theory
from .ui_common import (Figure, Status, check, dropdown, num, parse_floats, row,
                        show_image, text)


class TheoryTab:
    def __init__(self, ctx, folder):
        self.ctx = ctx
        self.status = Status()
        self.coupling = {}
        self.root = text(str(folder), "Calculation folder:", width="700px")
        self.hint = W.HTML()
        tabs = W.Tab(children=[self._bands_ui(), self._crossing_ui(),
                               self._compare_ui(), self._matrix_ui(), self._pad_ui()])
        for i, t in enumerate(["Band structure", "Avoided crossing",
                               "Compare with cuts", "Matrix elements", "PBE PADs"]):
            tabs.set_title(i, t)
        self.widget = W.VBox([self.root, self.hint, tabs, self.status.widget])
        self.status.watch(self._check_root, self.root)
        self._check_root()

    def _check_root(self):
        ok = Path(self.root.value).is_dir()
        self.hint.value = "" if ok else (
            "<span style='color:#b45309'>This folder does not exist. Point it at the "
            "calculation data (the notebook's <code>PAD_Data</code>).</span>")

    def _dir(self, *parts):
        return Path(self.root.value).joinpath(*parts)

    def _out(self):
        return self.ctx.out_dir("theory")

    # ------------------------------------------------------------------
    def _bands_ui(self):
        st = self.status
        self.b_sets = W.SelectMultiple(options=list(theory.BAND_SETS),
                                       value=tuple(theory.BAND_SETS), rows=2,
                                       description="Sets:")
        self.fig_bands = Figure(10, 5.5)
        return W.VBox([
            row(self.b_sets,
                st.button("Plot", self._bands, "Loading…", "success"),
                st.button("Save TXT", lambda: self._bands(save=True), "Writing…")),
            self.fig_bands.widget])

    def _bands(self, save=False):
        ax = self.fig_bands.clear().subplots()
        saved = []
        for name in self.b_sets.value:
            sub, fermi, color = theory.BAND_SETS[name]
            k, bands = theory.load_bands(
                self._dir("comparison_of_PBE_and_GW_band_structure", sub), fermi)
            lines = ax.plot(k, bands.T, color=color, lw=1)
            lines[0].set_label(name)
            if len(k) > 452:
                ax.axvline(k[301], color="black", ls="--")
                ax.axvline(k[452], color="black", ls="--")
            if save:
                saved.append(self._out() / f"band_structure_{name}.txt")
                theory.write_bands(saved[-1], k, bands)
        ax.axhline(0, color="red", ls="--")
        ax.set_ylabel(r"$E - E_F$ [eV]")
        ax.legend()
        self.fig_bands.draw()
        if saved:
            self.status.saved(*saved)

    # ------------------------------------------------------------------
    def _crossing_ui(self):
        st = self.status
        self.kpath = W.ToggleButtons(options=["GM", "GK"], description="k path:")
        self.centers = text("7.6, 15.0, 22.5, 24.0", "centres [eV]:", width="300px")
        self.sigmas = text("1, 1, 5, 1", "sigma [eV]:", width="240px")
        self.windows = text("2, 2, 3, 2", "window ± [eV]:", width="260px")
        self.kidx = W.IntSlider(min=0, max=9, description="k point",
                                continuous_update=False)
        self.fig_cross = Figure(11, 6)
        self.fig_coup = Figure(11, 3.6)
        st.watch(self._draw_stabilisation, self.kidx)
        return W.VBox([
            row(self.kpath,
                st.button("Load & average", self._crossing, "Loading…", "success"),
                st.button("Save TXT", self._save_crossing, "Writing…")),
            row(self.centers, self.sigmas, self.windows),
            self.fig_coup.widget, self.kidx, self.fig_cross.widget])

    def _crossing(self):
        kpath = self.kpath.value
        entries = theory.load_avoided_crossing(self._dir("avoided_crossing"), kpath)
        c, s, w = (parse_floats(t.value) for t in
                   (self.centers, self.sigmas, self.windows))
        if not len(c) == len(s) == len(w):
            raise ValueError("centres, sigma and window need the same number of values")
        values = {ci: theory.coupling_vs_k(entries, ci, si, wi)
                  for ci, si, wi in zip(c, s, w)}
        self.coupling[kpath] = {"entries": entries, "values": values}
        self.kidx.max = len(entries) - 1
        ax = self.fig_coup.clear().subplots()
        for ci, v in values.items():
            ax.plot(v, "x--", label=f"{ci:g} eV")
        ax.set_xlabel(f"k point along {kpath}")
        ax.set_ylabel("Coupling strength")
        ax.legend()
        self.fig_coup.draw()
        self._draw_stabilisation()

    def _draw_stabilisation(self):
        data = self.coupling.get(self.kpath.value)
        if not data:
            return
        e = data["entries"][self.kidx.value]
        fig = self.fig_cross.clear()
        bars, bands = fig.subplots(1, 2, sharey=True,
                                   gridspec_kw={"width_ratios": [0.3, 0.7]})
        gaps = np.diff(np.sort(e["coupling_energy"]))
        height = float(np.clip(0.8 * gaps.min(), 0.01, 0.2)) if gaps.size else 0.1
        bars.barh(e["coupling_energy"], e["coupling"], height=height,
                  color="steelblue", alpha=0.7)
        bars.set_xlim(200, 0)
        bars.set_ylim(4, 26)
        bars.set_xlabel("Coupling strength (larger ←)")
        bars.set_ylabel("Energy [eV]")
        for col in range(e["levels"].shape[1]):
            bands.scatter(e["heights"], e["levels"][:, col], s=5, alpha=0.6)
        bands.set_xlabel("Height")
        bands.set_title(f"Stabilisation plot, k point {e['index']}")
        self.fig_cross.draw()

    def _save_crossing(self):
        kpath = self.kpath.value
        data = self.coupling.get(kpath)
        if not data:
            raise RuntimeError("Load the data first.")
        out, saved = self._out(), []
        for e in data["entries"]:
            p = out / f"stabilisation_kpoint_{e['index']}_{kpath}.txt"
            with open(p, "w") as f:
                f.write("#Height\tEnergy_Levels\n")
                for h, levels in zip(e["heights"], e["levels"]):
                    f.writelines(f"{h}\t{v}\n" for v in levels)
                    f.write("\n")
        for ci, v in data["values"].items():
            tag = f"{ci:g}".replace(".", "eV") if ci % 1 else f"{ci:g}eV"
            saved.append(io.save_columns(
                out / f"coupling_kpoint_{tag}_{kpath}_gauss_avg.txt",
                {"k_point_index": np.arange(len(v)), "Coupling_Value": v},
                delimiter="\t"))
        self.status.saved(out / f"stabilisation_kpoint_*_{kpath}.txt", *saved)

    # ------------------------------------------------------------------
    def _compare_ui(self):
        st = self.status
        self.int_gk = text("", "integrated coupling Γ-K file:", width="760px")
        self.int_gm = text("", "integrated coupling Γ-M file:", width="760px")
        self.use_gauss = check(True, "include Gaussian-averaged coupling")
        self.gauss_e = num(7.6, "at [eV]")
        self.fig_cmp = Figure(11, 5.5)
        return W.VBox([
            W.HTML("<i>Pin line cuts in Static → Line cuts; they are drawn here, "
                   "each normalised to its maximum.</i>"),
            self.int_gk, self.int_gm,
            row(self.use_gauss, self.gauss_e,
                st.button("Plot comparison", self._compare, "Plotting…", "success")),
            self.fig_cmp.widget])

    def _compare(self):
        ax = self.fig_cmp.clear().subplots()
        cuts = self.ctx.pinned_cuts
        n = len(cuts[0]["values"]) if cuts else 80
        for c in cuts:
            ax.plot(np.linspace(0, n - 1, len(c["values"])),
                    c["values"] / np.max(c["values"]), "o-", ms=3,
                    label=f"{c['label']} {c['energy']} eV {c['path']}")
        for path, field, color in (("GK", self.int_gk, "black"),
                                   ("GM", self.int_gm, "teal")):
            if field.value.strip():
                df = theory.load_integrated_coupling(field.value.strip())
                v = df["integrated_coupling_strength"].to_numpy()
                ax.plot(np.linspace(0, n - 1, len(v)), v / v.max(), "x--", color=color,
                        label=f"integrated coupling {path}")
            if self.use_gauss.value and path in self.coupling:
                vals = self.coupling[path]["values"]
                energy = min(vals, key=lambda c: abs(c - self.gauss_e.value))
                v = vals[energy]
                ax.plot(np.linspace(0, n - 1, len(v)), v / np.nanmax(v), "+:",
                        color=color, label=f"coupling {path} at {energy:g} eV")
        if not ax.lines:
            raise RuntimeError("Nothing to compare: pin cuts or load coupling data.")
        ax.set_xlabel("Points from Γ")
        ax.set_ylabel("Normalised")
        ax.legend(fontsize=8)
        self.fig_cmp.draw()

    # ------------------------------------------------------------------
    def _matrix_ui(self):
        st = self.status
        self.evec = text("E_vector_1_0_0", "E vector:", width="260px")
        self.box_half = num(5, "box half width [px]", W.IntText, width="200px")
        self.fig_mat = Figure(11, 5)
        return W.VBox([
            row(self.evec, self.box_half,
                st.button("Plot", self._matrix, "Loading…", "success"),
                st.button("Save TIFF", lambda: self._matrix(save=True), "Writing…")),
            self.fig_mat.widget])

    def _matrix(self, save=False):
        path = self._dir("transition_matrix_elements",
                         f"kpts_2d_cartesian_coords_with_weights_{self.evec.value}.txt")
        kx, ky, w, grid = theory.load_matrix_elements(path, box_half=self.box_half.value)
        axs = self.fig_mat.clear().subplots(1, 2)
        sc = axs[0].scatter(kx, ky, c=w, s=10, cmap="viridis")
        self.fig_mat.fig.colorbar(sc, ax=axs[0], label="weight")
        axs[0].set(xlim=(-1, 1), ylim=(-1, 1), xlabel="kx", ylabel="ky", aspect="equal")
        show_image(axs[1], grid, "viridis", percentiles=(0, 100))
        axs[1].set_title("1024×1024 weight map")
        self.fig_mat.draw()
        if save:
            self.status.saved(io.save_tif(
                grid, self._out() / f"kx_ky_weight_map_{self.evec.value}.tif"))

    # ------------------------------------------------------------------
    def _pad_ui(self):
        st = self.status
        self.pol = dropdown([("s-pol (DOS_sp2)", "DOS_sp2"),
                             ("p-pol (DOS_sp2_pz_mix)", "DOS_sp2_pz_mix"),
                             ("He unpolarised (DOS_equal_weights)", "DOS_equal_weights")],
                            "Polarisation:", width="380px")
        self.pad_pick = dropdown([("(list files first)", None)], "Energy:")
        self.p2k = num(0.0044, "1/Å per px", step=0.0001)
        self.fig_pad = Figure(11, 5)
        st.watch(self._pad_plot, self.pad_pick)
        return W.VBox([
            W.HTML("<i>The .npy files are Python pickles: only open files you trust.</i>"),
            row(self.pol, st.button("List files", self._pad_list, style="success"),
                self.pad_pick, self.p2k),
            row(st.button("Export this energy", lambda: self._pad_export(False),
                          "Writing…"),
                st.button("Export all energies", lambda: self._pad_export(True),
                          "Writing…")),
            self.fig_pad.widget])

    def _pad_list(self):
        files = theory.pad_files(self._dir("PAD_data_for_PBE", self.pol.value))
        if not files:
            raise FileNotFoundError("no Energy_*.npy files in that folder")
        self.pad_pick.options = [(f"{e:.2f} eV", str(p)) for e, p in files]
        self.pad_pick.index = None          # force a value update
        self.pad_pick.index = 0

    def _pad_plot(self):
        if not self.pad_pick.value:
            return
        h, extent, on_detector, _ = theory.load_pad(self.pad_pick.value, self.p2k.value)
        axs = self.fig_pad.clear().subplots(1, 2)
        im = axs[0].imshow(h, origin="lower", extent=extent, cmap="gray")
        self.fig_pad.fig.colorbar(im, ax=axs[0], label="weight sum", fraction=0.046)
        axs[0].set(title="Density of initial states", xlabel="kx", ylabel="ky")
        show_image(axs[1], on_detector, "gray", percentiles=(0, 100))
        axs[1].set_title("on the detector grid")
        self.fig_pad.draw()

    def _pad_export(self, everything):
        if not self.pad_pick.value:
            raise RuntimeError("List the files and choose an energy first.")
        paths = ([v for _, v in self.pad_pick.options] if everything
                 else [self.pad_pick.value])
        out = self._out() / "pad_pbe" / self.pol.value
        out.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(paths):
            _, _, on_detector, table = theory.load_pad(p, self.p2k.value)
            stem = Path(p).stem
            io.save_tif(on_detector, out / f"{stem}.tif")
            np.savetxt(out / f"{stem}.txt", table, delimiter=",",
                       header="#kx,ky,density", comments="")
            self.status.progress((i + 1) / len(paths))
        self.status.saved(out)
