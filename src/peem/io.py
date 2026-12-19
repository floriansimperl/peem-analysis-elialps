"""Indexing and reading of the converted NeXus (.nxs) stacks, plus exports."""

from __future__ import annotations

import ast
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

STACK = "entry/data/data"

KSTATIC = "static k-space"
RSTATIC = "static real space"
RABBITT = "RABBITT"


@dataclass
class Dataset:
    """One stack file and its axes. Pixel data are read on demand."""

    path: Path
    kind: str
    title: str
    shape: tuple
    energy: np.ndarray
    x: np.ndarray                      # kx [1/A] or x [um], one per column
    y: np.ndarray                      # ky [1/A] or y [um], one per row
    unit: str
    k_per_px: float | None = None
    delay: np.ndarray | None = None    # fs, only if the file provides it
    polarisation: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def is_kspace(self) -> bool:
        return self.unit != "um"

    @property
    def n_frames(self) -> int:
        return self.shape[0]

    # ------------------------------------------------------------------
    def frame(self, i: int) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            return f[STACK][int(i)]

    def mean_frames(self, i0: int, i1: int) -> np.ndarray:
        """Mean of frames i0..i1 (inclusive) as float64."""
        i0, i1 = sorted((int(i0), int(i1)))
        total = np.zeros(self.shape[1:], dtype=np.float64)
        with h5py.File(self.path, "r") as f:
            for i in range(i0, i1 + 1):
                total += f[STACK][i]
        return total / (i1 - i0 + 1)

    def energy_index(self, e: float) -> int:
        return int(np.argmin(np.abs(self.energy - e)))

    def load_stack(self, progress=None) -> np.ndarray:
        return load_stack(self.path, progress=progress)


def load_stack(path, progress=None, workers: int = 8) -> np.ndarray:
    """Whole (n, h, w) stack. Gzip chunks of one frame are inflated in
    parallel; any other layout falls back to a plain h5py read."""
    with h5py.File(path, "r") as f:
        d = f[STACK]
        n = d.shape[0]
        simple = (d.chunks == (1,) + d.shape[1:] and d.compression == "gzip"
                  and not d.shuffle and not d.fletcher32)
        out = np.empty(d.shape, dtype=d.dtype)
        if not simple:
            for i in range(n):
                out[i] = d[i]
                if progress:
                    progress((i + 1) / n)
            return out

        def inflate(item):
            i, raw = item
            out[i] = np.frombuffer(zlib.decompress(raw), d.dtype).reshape(d.shape[1:])

        with ThreadPoolExecutor(workers) as pool:
            for start in range(0, n, 4 * workers):
                batch = [(i, d.id.read_direct_chunk((i, 0, 0))[1])
                         for i in range(start, min(start + 4 * workers, n))]
                list(pool.map(inflate, batch))
                if progress:
                    progress(min(start + 4 * workers, n) / n)
    return out


def _text(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def open_dataset(path) -> Dataset:
    path = Path(path)
    with h5py.File(path, "r") as f:
        entry = f["entry"]
        data = entry["data"]
        axes = [_text(a) for a in data.attrs["axes"]]
        shape = data["data"].shape
        energy = np.asarray(data["energy"][()], dtype=float)
        x = np.asarray(data[axes[2]][()], dtype=float)
        y = np.asarray(data[axes[1]][()], dtype=float)
        unit = _text(data[axes[2]].attrs.get("units", ""))
        k_per_px = float(data["k_per_pixel"][()]) if "k_per_pixel" in data else None
        delay = np.asarray(data["delay"][()], float) if "delay" in data else None
        title = _text(entry["title"][()]) if "title" in entry else path.stem
        pol = ""
        key = "instrument/beam_probe/polarization_label"
        if key in entry:
            pol = _text(entry[key][()])
        description = (_text(entry["experiment_description"][()])
                       if "experiment_description" in entry else "")

    if axes[0] in ("frame", "delay") or "RABBITT" in path.stem.upper():
        kind = RABBITT
    elif unit == "um":
        kind = RSTATIC
    else:
        kind = KSTATIC
    return Dataset(path=path, kind=kind, title=title, shape=shape, energy=energy,
                   x=x, y=y, unit=unit, k_per_px=k_per_px, delay=delay,
                   polarisation=pol, meta={"description": description})


def index_data(root) -> dict[str, Dataset]:
    """All stack files ``root/*/*.nxs`` and ``root/*.nxs`` keyed by name.

    The single-frame .nxs files one level deeper are deliberately ignored.
    """
    root = Path(root)
    out = {}
    for p in sorted(list(root.glob("*.nxs")) + list(root.glob("*/*.nxs"))):
        try:
            ds = open_dataset(p)
        except Exception as e:  # noqa: BLE001
            print(f"Skipping {p.name}: {e}")
            continue
        out[ds.name] = ds
    return out


# ----------------------------------------------------------------------
# Measurement list (2025_ELI_ALPS_List.csv)
# ----------------------------------------------------------------------

def _parse_list(s):
    s = str(s).split(":", 1)[0].strip().replace("np.pi", repr(float(np.pi)))
    return [float(v) for v in ast.literal_eval(s)]


def measurement_row(csv_path, ds: Dataset) -> dict:
    """Parameters of the CSV row matching a dataset's date and run number.

    Returns {} when there is no match. Only filled cells are returned.
    """
    csv_path = Path(csv_path)
    folder_date = re.match(r"(\d{8})", ds.path.parent.name)
    run = re.match(r"(\d+)", ds.path.stem)
    if not (csv_path.exists() and folder_date and run):
        return {}
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    hit = df[(df["Date"] == int(folder_date.group(1))) & (df["ID"] == int(run.group(1)))]
    if len(hit) == 0:
        return {}
    row = {k: v for k, v in hit.iloc[0].items() if pd.notna(v)}

    out = {"date": int(row["Date"]), "id": int(row["ID"])}
    for src, dst in (("G", "gamma"), ("M_middle_right", "m"), ("K_top_center", "k")):
        if src in row:
            out[dst] = tuple(int(v) for v in _parse_list(row[src]))
    for src, dst in (("Filter_Size", "filter_size"), ("PxToAng", "px_to_ang"),
                     ("c0", "t0"), ("error_correction_factor", "correction_factor")):
        if src in row:
            out[dst] = float(row[src])
    for src, dst in (("Initial guess (phi, A0, shift, c1, c2)", "p0"),
                     ("lower bounds", "lower"), ("upper bounds", "upper")):
        if src in row:
            out[dst] = _parse_list(row[src])
    return out


# ----------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------

def save_tif(img, path, **metadata) -> Path:
    """float32 TIFF readable by ImageJ/Fiji."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(img, np.float32), imagej=True,
                     metadata=metadata or None)
    return path


def save_columns(path, columns: dict, delimiter=",", fmt="%.8g") -> Path:
    """Write equally long 1-D arrays as a text table with a header line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack(list(columns.values())), delimiter=delimiter,
               header=delimiter.join(columns), comments="", fmt=fmt)
    return path
