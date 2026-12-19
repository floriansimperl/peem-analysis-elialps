"""RABBITT analysis, following complete_raw_analysis.ipynb.

Coordinates are (x, y) = (column, row) with the origin top left.

Pipeline for a pixel (x, y):
  background subtraction -> circular field-of-view mask -> sum over an
  elliptical kernel / kernel area -> divide by the FOV intensity of each
  frame -> divide by a weighted 2nd order polynomial -> fit
  I = y0 + A0 sin(omega t + phi).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import curve_fit

OMEGA = 3.657          # rad/fs, 2 * omega_IR
T_MANUAL = -0.267      # fs, manual delay stage step every 6th image
TINY = 1e-10


# ----------------------------------------------------------------------
# High symmetry points
# ----------------------------------------------------------------------

def high_symmetry_points(gamma, m_point, k_point):
    """The six M and six K points by 60 degree rotations about Gamma."""
    def rotate(p):
        vx, vy = p[0] - gamma[0], p[1] - gamma[1]
        out = []
        for i in range(6):
            a = np.radians(60 * i)
            out.append((int(gamma[0] + np.cos(a) * vx - np.sin(a) * vy),
                        int(gamma[1] + np.sin(a) * vx + np.cos(a) * vy)))
        return out

    m = rotate(m_point)
    return [m[-1]] + m[:-1], rotate(k_point)


# ----------------------------------------------------------------------
# Time axis
# ----------------------------------------------------------------------

def time_polynomial(x, c0, c1, c2=0.0):
    return c0 + c1 * x + c2 * x**2


def time_stepped(x, tda, tdb, c0=0.0):
    """Delay stage stepped every 6 images (2024 series)."""
    n = np.fix(x / 6)
    return (c0 + x * tda + (x - 1) * x / 2 * tdb
            + n * 20 / 11 * tdb * (x - 2 - 3 * n) + n * (20 / 11 * tda + T_MANUAL))


# ----------------------------------------------------------------------
# Elementary corrections
# ----------------------------------------------------------------------

def second_order_poly(x, c0, c1, c2):
    return c0 + c1 * x + c2 * x**2


def fov_normalise(y, y_err, fov, fov_err):
    """y / fov with propagated error. Works on (..., n_frames)."""
    norm = y / fov
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(y == 0, 0.0, (y_err / np.where(y == 0, 1, y)) ** 2)
    return norm, np.sqrt(rel + (fov_err / fov) ** 2) * norm


def straighten(x, y, y_err):
    """Divide by a weighted 2nd order polynomial (drift correction).

    ``y`` and ``y_err`` are (n_series, n_frames) or (n_frames,). Gives the same
    numbers as scipy.curve_fit(second_order_poly, ..., sigma=y_err) applied
    series by series, including the notebook's polynomial error.
    """
    y2, e2 = np.atleast_2d(y), np.atleast_2d(y_err)
    s = x / max(float(np.max(np.abs(x))), 1.0)           # conditioning
    scale = max(float(np.max(np.abs(x))), 1.0)
    V = np.stack([np.ones_like(s), s, s**2])             # (3, n)
    w = 1.0 / e2**2
    A = np.einsum("in,mn,jn->mij", V, w, V, optimize=True)
    b = np.einsum("in,mn->mi", V, w * y2, optimize=True)
    Ainv = np.linalg.inv(A)
    coef = np.einsum("mij,mj->mi", Ainv, b)
    poly = np.einsum("mi,in->mn", coef, V)
    chi2 = np.sum(w * (y2 - poly) ** 2, axis=1) / (len(x) - 3)
    var = np.einsum("mii->mi", Ainv) * chi2[:, None]
    para_err = np.sqrt(var) / np.array([1.0, scale, scale**2])
    poly_err = np.sqrt(para_err[:, [0]] ** 2 + para_err[:, [1]] ** 2 * x**2
                       + para_err[:, [2]] ** 2 * x**4)
    corr, corr_err = fov_normalise(y2, e2, poly, poly_err)
    if np.ndim(y) == 1:
        return corr[0], corr_err[0]
    return corr, corr_err


# ----------------------------------------------------------------------
# Sinusoidal fits
# ----------------------------------------------------------------------

def sine(t, phi, a0, y0, omega=OMEGA):
    return a0 * np.sin(omega * t + phi) + y0


def fit_fixed_time(t, y, y_err, omega=OMEGA):
    """Weighted least squares for (phi, A0, y0) at a known time axis.

    The model is linear in (y0, A0 cos phi, A0 sin phi), so every series is
    solved directly; this is the minimum scipy.curve_fit iterates towards with
    absolute_sigma=True (as long as no bound is active).

    Returns params (m, 3), errors (m, 3), reduced chi square (m,).
    """
    y2, e2 = np.atleast_2d(y), np.atleast_2d(y_err)
    V = np.stack([np.ones_like(t), np.sin(omega * t), np.cos(omega * t)])
    w = 1.0 / e2**2
    A = np.einsum("in,mn,jn->mij", V, w, V, optimize=True)
    b = np.einsum("in,mn->mi", V, w * y2, optimize=True)
    cov = np.linalg.inv(A)
    c = np.einsum("mij,mj->mi", cov, b)                  # y0, a, b
    y0, a, q = c.T
    amp = np.hypot(a, q)
    phi = np.arctan2(q, a)

    safe = np.where(amp == 0, np.nan, amp)
    J = np.zeros((len(y0), 3, 3))                        # d(phi,A0,y0)/d(y0,a,b)
    J[:, 0, 1] = -q / safe**2
    J[:, 0, 2] = a / safe**2
    J[:, 1, 1] = a / safe
    J[:, 1, 2] = q / safe
    J[:, 2, 0] = 1.0
    err = np.sqrt(np.einsum("mij,mjk,mik->mi", J, cov, J, optimize=True))
    chi2 = np.sum(w * (y2 - np.einsum("mi,in->mn", c, V)) ** 2, axis=1) / (len(t) - 3)
    return np.stack([phi, amp, y0], axis=1), err, chi2


@dataclass
class TimeFit:
    """Fit of the sine with a free time axis (usually the averaged M points)."""

    model: str                 # "polynomial" or "stepped"
    c0: float
    names: tuple               # ("phi", "A0", "y0", two time coefficients)
    params: np.ndarray
    errors: np.ndarray
    chi2: float

    def time(self, x):
        p = self.params
        if self.model == "polynomial":
            return time_polynomial(x, self.c0, p[3], p[4])
        return time_stepped(x, p[3], p[4], self.c0)


def guess_c1(x, y, y_err, c0, omega=OMEGA, c2=0.0, grid=None):
    """Grid search over the linear time coefficient for a starting point."""
    grid = np.linspace(0.005, 0.12, 600) if grid is None else grid
    best = None
    for c1 in grid:
        p, _, chi2 = fit_fixed_time(time_polynomial(x, c0, c1, c2), y, y_err, omega)
        if best is None or chi2[0] < best[0]:
            best = (chi2[0], [p[0, 0], p[0, 1], p[0, 2], c1, c2])
    return best[1]


def fit_time(x, y, y_err, model="polynomial", c0=0.0, p0=None, lower=None,
             upper=None, omega=OMEGA) -> TimeFit:
    """Fit phi, A0, y0 and the two time coefficients simultaneously."""
    x = np.asarray(x, float)
    if model == "polynomial":
        names = ("phi", "A0", "y0", "c1", "c2")
        p0 = p0 or [0.0, 0.2, 0.2, 0.025, 0.0]
        lower = lower or [-np.pi, 0.0, 0.0, -1.0, -1.0]
        upper = upper or [np.pi, 2.0, 2.0, 2.0, 2.0]

        def func(x, phi, a0, y0, c1, c2):
            return sine(time_polynomial(x, c0, c1, c2), phi, a0, y0, omega)
    else:
        names = ("phi", "A0", "y0", "tda", "tdb")
        p0 = p0 or [1.32, 0.2, 1.0, 0.0753, 1.09e-4]
        lower = lower or [-np.pi, 0.0, 0.0, -1.0, -1.0]
        upper = upper or [np.pi, 5.0, 2.0, 1.0, 1.0]

        def func(x, phi, a0, y0, tda, tdb):
            return sine(time_stepped(x, tda, tdb, c0), phi, a0, y0, omega)

    p0 = np.clip(p0, lower, upper)
    popt, pcov = curve_fit(func, x, y, p0=p0, sigma=y_err, absolute_sigma=True,
                           bounds=(lower, upper), x_scale="jac")
    chi2 = np.sum(((y - func(x, *popt)) / y_err) ** 2) / (len(x) - len(popt))
    return TimeFit(model, c0, names, popt, np.sqrt(np.diag(pcov)), float(chi2))


# ----------------------------------------------------------------------
# The stack
# ----------------------------------------------------------------------

class RabbittData:
    """Raw stack plus the pre-processing parameters of the notebook."""

    def __init__(self, stack, filter_size=100, fov_radius=500, bg_size=130,
                 notebook_fov_error=True, progress=None):
        self.stack = stack
        self.n, self.h, self.w = stack.shape
        self.filter_size = int(filter_size)
        self.fov_radius = float(fov_radius)

        dark = stack[0][:bg_size, :bg_size]
        self.bg = float(np.mean(dark))
        self.bg_std = float(np.std(dark))

        yy, xx = np.ogrid[: self.h, : self.w]
        self.mask = (xx - self.w / 2) ** 2 + (yy - self.h / 2) ** 2 <= fov_radius**2
        self.mask_area = int(self.mask.sum())

        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.filter_size,) * 2).astype(np.float32)
        self.kernel_area = int(np.count_nonzero(self.kernel))
        # same alignment as torch conv2d(padding="same")
        self.anchor = (self.filter_size - 1) // 2

        total = np.zeros(self.n)
        var = np.zeros(self.n)
        for i in range(self.n):
            img, v = self.corrected(i)
            total[i] = img.sum(dtype=np.float64)
            # The notebook squares the error stack in place before total_fov
            # squares it again; notebook_fov_error reproduces that.
            var[i] = np.sum((v.astype(np.float64) ** 2) if notebook_fov_error else v,
                            dtype=np.float64)
            if progress:
                progress((i + 1) / self.n)
        self.fov = total / self.mask_area
        self.fov_err = np.sqrt(var) / self.mask_area

    # -- single frames --------------------------------------------------
    def corrected(self, i, window=None):
        """(background subtracted frame, its variance), zero outside the FOV."""
        sl = window or (slice(None), slice(None))
        raw = self.stack[(i,) + sl].astype(np.float32)
        mask = self.mask[sl]
        var = np.where(mask, raw + np.float32(self.bg_std**2), 0).astype(np.float32)
        img = np.where(mask, raw - np.float32(self.bg), 0).astype(np.float32)
        img[img <= 0] = TINY
        return img, var

    def convolve(self, img):
        a = self.anchor
        # cv2.filter2D computes a correlation, like torch conv2d
        return cv2.filter2D(img, cv2.CV_32F, self.kernel, anchor=(a, a),
                            borderType=cv2.BORDER_CONSTANT)

    def filtered(self, i):
        """Convolved frame and convolved error (not area normalised)."""
        img, var = self.corrected(i)
        return self.convolve(img), np.sqrt(np.clip(self.convolve(var), 0, None))

    # -- single pixels --------------------------------------------------
    def trace(self, x, y):
        """All processing stages of one pixel's delay trace."""
        a, f = self.anchor, self.filter_size
        y0, x0 = int(y) - a, int(x) - a
        ys = slice(max(y0, 0), max(min(y0 + f, self.h), 0))
        xs = slice(max(x0, 0), max(min(x0 + f, self.w), 0))
        k = self.kernel[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0] > 0
        raw = self.stack[:, ys, xs].astype(np.float32)
        mask = self.mask[ys, xs]
        if not np.any(mask & k):
            raise ValueError(f"({x}, {y}) lies outside the field of view")
        img = np.where(mask, raw - np.float32(self.bg), 0).astype(np.float32)
        img[img <= 0] = TINY
        var = np.where(mask, raw + np.float32(self.bg_std**2), 0)

        counts = (img * k).sum(axis=(1, 2), dtype=np.float64) / self.kernel_area
        err = np.sqrt((var * k).sum(axis=(1, 2), dtype=np.float64)) / self.kernel_area
        norm, norm_err = fov_normalise(counts, err, self.fov, self.fov_err)
        x_axis = np.arange(self.n, dtype=float)
        flat, flat_err = straighten(x_axis, norm, norm_err)
        return {"filtered": counts, "filtered_err": err,
                "fov_norm": norm, "fov_norm_err": norm_err,
                "value": flat, "error": flat_err}

    def average_trace(self, points):
        """Mean of several pixels' processed traces with propagated error."""
        traces = [self.trace(*p) for p in points]
        value = np.mean([t["value"] for t in traces], axis=0)
        error = np.sqrt(np.sum([t["error"] ** 2 for t in traces], axis=0)) / len(traces)
        return value, error

    # -- full maps ------------------------------------------------------
    def phase_maps(self, t, frames, correction_factor=1.0, step=1, omega=OMEGA,
                   progress=None, workers=None):
        """Fit every pixel (every ``step``-th in x and y) inside the FOV.

        ``t`` is the time axis of all frames, ``frames`` the indices used for
        the sine fit. Returns a dict of (h//step, w//step) float32 maps with
        NaN outside the field of view.
        """
        workers = workers or min(8, os.cpu_count() or 4)
        ys = np.arange(0, self.h, step)
        xs = np.arange(0, self.w, step)
        value = np.empty((self.n, len(ys), len(xs)), np.float32)
        error = np.empty_like(value)

        def one(i):
            v, e = self.filtered(i)
            value[i] = v[np.ix_(ys, xs)] / self.kernel_area
            error[i] = e[np.ix_(ys, xs)] / self.kernel_area

        with ThreadPoolExecutor(workers) as pool:
            for j, _ in enumerate(pool.map(one, range(self.n))):
                if progress:
                    progress(0.5 * (j + 1) / self.n)

        coverage = self.convolve(self.mask.astype(np.float32))
        valid = coverage[np.ix_(ys, xs)] > 0.5

        names = ("phi", "phi_err", "A0", "A0_err", "y0", "y0_err", "chi2")
        maps = {k: np.full((len(ys), len(xs)), np.nan, np.float32) for k in names}
        x_axis = np.arange(self.n, dtype=float)
        rows, cols = np.nonzero(valid)
        chunk = 8192
        scale = np.sqrt(correction_factor)
        for start in range(0, len(rows), chunk):
            r, c = rows[start:start + chunk], cols[start:start + chunk]
            v = value[:, r, c].T.astype(np.float64)
            e = error[:, r, c].T.astype(np.float64)
            ok = np.all((e > 0) & np.isfinite(v), axis=1)
            r, c, v, e = r[ok], c[ok], v[ok], e[ok]
            if len(r):
                v, e = fov_normalise(v, e, self.fov, self.fov_err)
                v, e = straighten(x_axis, v, e)
                p, s, chi2 = fit_fixed_time(t[frames], v[:, frames],
                                            e[:, frames] * scale, omega)
                for key, data in zip(names, (p[:, 0], s[:, 0], p[:, 1], s[:, 1],
                                             p[:, 2], s[:, 2], chi2)):
                    maps[key][r, c] = data
            if progress:
                progress(0.5 + 0.5 * min(start + chunk, len(rows)) / len(rows))
        return maps


# ----------------------------------------------------------------------
# Analysis of fit results
# ----------------------------------------------------------------------

def circular_mean(phi, phi_err):
    """Circular mean of phases with the notebook's error propagation."""
    phi, phi_err = np.asarray(phi, float), np.asarray(phi_err, float)
    s, c = np.sin(phi).sum(), np.cos(phi).sum()
    mean = np.arctan2(s, c)
    err = np.sqrt(np.sum(phi_err**2 * np.cos(phi - mean) ** 2) / (s**2 + c**2))
    return float(mean), float(err)


def relative_phases(phi, phi_err):
    """Phases relative to their circular mean, wrapped to (-pi, pi]."""
    mean, err = circular_mean(phi, phi_err)
    rel = np.angle(np.exp(1j * (np.asarray(phi) - mean)))
    return rel, np.sqrt(np.asarray(phi_err) ** 2 + err**2), mean, err


def circle_points(gamma, radius, n=360):
    a = 2 * np.pi * np.arange(n) / n
    return [(int(gamma[0] + radius * np.cos(v)), int(gamma[1] + radius * np.sin(v)))
            for v in a]


def line_points(p0, p1):
    n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))) + 1
    return [(int(x), int(y)) for x, y in zip(np.linspace(p0[0], p1[0], n),
                                            np.linspace(p0[1], p1[1], n))]
