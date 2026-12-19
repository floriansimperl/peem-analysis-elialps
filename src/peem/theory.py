"""Loaders for the calculated data used in static_data_analysis.ipynb
(band structure, avoided crossing coupling, matrix elements, PBE PADs)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

BAND_SETS = {"GW": ("gw", 6.79188, "green"), "PBE": ("pbe", 6.69039089, "red")}
GM_INDICES = [29, 28, 27, 26, 25, 24, 23, 22, 21, 20]
GK_INDICES = list(range(10))


def load_bands(folder, fermi):
    """(k, bands[n_bands, n_k]) from a wannier90_band.dat."""
    data = np.loadtxt(Path(folder) / "wannier90_band.dat")
    starts = np.where(data[:, 0] == 0)[0]
    n_bands = len(starts)
    bands = np.reshape(data[:, 1] - fermi, (n_bands, -1))
    return data[: bands.shape[1], 0], bands


def write_bands(path, k, bands):
    with open(path, "w") as f:
        f.write("#k_point\tEnergy(eV)\n")
        for i, kv in enumerate(k):
            f.writelines(f"{kv}\t{e}\n" for e in bands[:, i])
            f.write("\n")


def gaussian_weighted_average(energies, values, center, sigma=1.0, window=2.0):
    energies, values = np.asarray(energies), np.asarray(values)
    sel = (energies >= center - window) & (energies <= center + window)
    if not sel.any():
        return np.nan
    w = np.exp(-((energies[sel] - center) ** 2) / (2 * sigma**2))
    return float(np.sum(w * values[sel]) / w.sum())


def load_avoided_crossing(root, kpath):
    """List of dicts, one per k index along "GM" or "GK"."""
    folder = Path(root) / ("MG" if kpath == "GM" else "GK")
    out = []
    for ind in GM_INDICES if kpath == "GM" else GK_INDICES:
        bands = np.loadtxt(folder / f"kpath_info_for_kpoint_index_{ind}.txt")
        coup = np.loadtxt(folder / f"coupling_for_kpoint_index_{ind}.txt", skiprows=1)
        out.append({"index": ind, "heights": bands[:, 0], "levels": bands[:, 1:],
                    "coupling_energy": coup[:, 0], "coupling": coup[:, 1]})
    return out


def coupling_vs_k(entries, center, sigma=1.0, window=2.0):
    return np.array([gaussian_weighted_average(
        e["coupling_energy"], e["coupling"], center, sigma, window) for e in entries])


def load_integrated_coupling(path):
    return pd.read_csv(path, sep=r"\s+", comment="#",
                       names=["kpoint_index", "integrated_coupling_strength"])


def load_matrix_elements(path, npix=1024, box_half=5):
    """(kx, ky, weights, weight_map) with the map covering [-1, 1]^2."""
    kx, ky, w = np.loadtxt(path, skiprows=1).T[:3]
    ix = np.round((kx + 1) * (npix - 1) / 2).astype(int)
    iy = np.round((ky + 1) * (npix - 1) / 2).astype(int)
    out = np.zeros((npix, npix), np.float32)
    for x, y, v in zip(ix, iy, w):
        if 0 <= x < npix and 0 <= y < npix:
            out[max(y - box_half, 0): y + box_half + 1,
                max(x - box_half, 0): x + box_half + 1] += v
    return kx, ky, w, out


def pad_files(folder):
    """PBE PAD .npy files of one folder sorted by energy: [(energy, path)]."""
    out = []
    for p in Path(folder).glob("*.npy"):
        m = re.search(r"Energy_(-?\d*\.?\d+)", p.name)
        if m:
            out.append((float(m.group(1)), p))
    return sorted(out)


def load_pad(path, pixel_to_k=0.0044, npix=1024):
    """The stored density plus its interpolation onto the detector k grid."""
    # np.save of a dict needs pickle: only open files you trust.
    data = np.load(path, allow_pickle=True).item()
    h = data["H_plot"]
    xmin, xmax, ymin, ymax = data["extent"]
    ny, nx = h.shape
    xc = xmin + (np.arange(nx) + 0.5) * (xmax - xmin) / nx
    yc = ymin + (np.arange(ny) + 0.5) * (ymax - ymin) / ny
    k = (np.arange(npix) - npix / 2) * pixel_to_k
    interp = RegularGridInterpolator((yc, xc), h, bounds_error=False, fill_value=0.0)
    KX, KY = np.meshgrid(k, k)
    on_detector = interp(np.stack([KY, KX], axis=-1))
    X, Y = np.meshgrid(xc, yc)
    table = np.column_stack((X.ravel(), Y.ravel(), h.ravel()))
    return h, data["extent"], on_detector, table
