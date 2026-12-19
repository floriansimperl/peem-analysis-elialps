"""Static (energy dependent) analysis, following static_data_analysis.ipynb.

Pixel coordinates are (x, y) = (column, row).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


def subtract_background(img, size=50):
    """Subtract the mean of the top left size x size corner."""
    img = np.asarray(img, float)
    return img - img[:size, :size].mean() if size > 0 else img


def optical_center(img):
    """Intensity weighted centre (x, y) of the positive signal."""
    w = np.clip(img, 0, None)
    total = w.sum()
    yy, xx = np.indices(img.shape)
    return int((xx * w).sum() / total), int((yy * w).sum() / total)


def fov_radius(img, threshold=0.2, smooth=10):
    """(radius, distance map, centre) of the illuminated field of view: the
    outermost radius where the smoothed radial mean exceeds ``threshold`` of
    its maximum."""
    xc, yc = optical_center(img)
    yy, xx = np.indices(img.shape)
    dist = np.hypot(xx - xc, yy - yc)
    idx = dist.astype(int).ravel()
    n = np.bincount(idx)
    radial = np.bincount(idx, weights=np.asarray(img, float).ravel()) / np.maximum(n, 1)
    radial = ndi.gaussian_filter1d(radial, smooth)
    above = np.nonzero(radial / radial.max() > threshold)[0]
    return int(above[-1]) + 1, dist, (xc, yc)


def symmetrise(img, fold=6, extra_unrotated=False):
    """Average of ``fold`` rotated copies about the image centre.

    ``extra_unrotated`` adds the unrotated image once more while still dividing
    by ``fold``, which is what the notebook does for the p-pol slices.
    """
    total = img.astype(float).copy() if extra_unrotated else np.zeros(img.shape)
    for j in range(fold):
        total += ndi.rotate(img, 360 / fold * j, reshape=False) if j else img
    return total / fold


@dataclass
class Processed:
    image: np.ndarray
    center: tuple
    radius: int
    mean_positive: float


def process_slice(img, bg_size=50, angle=8.3, fold=6, extra_unrotated=False,
                  apply_fov=True, threshold=0.2, smooth=10) -> Processed:
    """Background -> alignment rotation -> n-fold average -> FOV mask."""
    out = subtract_background(img, bg_size)
    if angle:
        out = ndi.rotate(out, angle, reshape=False)
    if fold > 1:
        out = symmetrise(out, fold, extra_unrotated)
    radius, dist, center = fov_radius(out, threshold, smooth)
    if apply_fov:
        out = out * (dist <= radius)
    positive = out[out > 0]
    return Processed(out, center, radius,
                     float(positive.mean()) if positive.size else 0.0)


# ----------------------------------------------------------------------
# Line cuts
# ----------------------------------------------------------------------

def box_average(img, row, col, box_size=4):
    half = box_size // 2
    return float(np.mean(img[max(row - half, 0): min(row + half + 1, img.shape[0]),
                             max(col - half, 0): min(col + half + 1, img.shape[1])]))


def segment(start, end, num):
    return [(int(start[0] + f * (end[0] - start[0])),
             int(start[1] + f * (end[1] - start[1])))
            for f in np.linspace(0, 1, num)]


def gamma_m_k(gamma, k_per_px, gm=1.48, gk=1.71, m_angle=0.0, k_angle=330.0):
    """Pixel positions of M and K given the lengths in 1/A.

    Angles are in degrees on screen coordinates (x right, y down), so 330
    points up and to the right.
    """
    def at(length, angle):
        r, a = length / k_per_px, np.radians(angle)
        return (int(gamma[0] + r * np.cos(a)), int(gamma[1] + r * np.sin(a)))

    return at(gm, m_angle), at(gk, k_angle)


def line_cut(img, start, end, num=80, box_size=4, swap_xy=False):
    """Box averaged intensities at ``num`` points from start to end (x, y).

    ``swap_xy`` reproduces the notebook's full-path cells, which pass (x, y)
    to box_average as (row, column) and therefore sample the transposed line.
    """
    pts = segment(start, end, num)
    return np.array([box_average(img, *((x, y) if swap_xy else (y, x)), box_size)
                     for x, y in pts])


def disc_spectrum(stack, center, radius, bg=0.0):
    """Mean intensity inside a disc for every frame of the stack."""
    x, y = center
    r = max(int(radius), 1)
    ys = slice(max(y - r, 0), min(y + r + 1, stack.shape[1]))
    xs = slice(max(x - r, 0), min(x + r + 1, stack.shape[2]))
    yy, xx = np.ogrid[ys, xs]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    if not mask.any():
        raise ValueError("region lies outside the image")
    return stack[:, ys, xs][:, mask].mean(axis=1) - bg


def profile(img, p0, p1, width=1):
    """Intensity along p0 -> p1 averaged over ``width`` px across the line."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = np.hypot(*d)
    n = int(length) + 1
    if n < 2:
        raise ValueError("the two points coincide")
    normal = np.array([-d[1], d[0]]) / length
    t = np.linspace(0, 1, n)
    offsets = np.arange(width) - (width - 1) / 2
    xs = p0[0] + t[None, :] * d[0] + offsets[:, None] * normal[0]
    ys = p0[1] + t[None, :] * d[1] + offsets[:, None] * normal[1]
    values = ndi.map_coordinates(np.asarray(img, float), [ys, xs], order=1)
    return t * length, values.mean(axis=0)
