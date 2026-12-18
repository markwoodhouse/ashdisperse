"""Plain labels for the messages printed to the screen: grain classes by
their diameter, grids, lengths and loads."""
from __future__ import annotations

import numpy as np


def diameter_label(d: float) -> str:
    """A grain diameter (m) as people write it: "74 µm", "9.3 µm", "1 mm"."""
    if d >= 1e-3:
        v = d * 1e3
        return f"{v:.2g} mm" if v < 10 else f"{v:.0f} mm"
    v = d * 1e6
    return f"{v:.2g} µm" if v < 10 else f"{v:.0f} µm"


def class_labels(diameters) -> list[str]:
    """A label for each grain class: its diameter, with its number (from 0)
    added where two classes would read the same."""
    labels = [diameter_label(float(d)) for d in diameters]
    return [f"{s} (class {j})" if labels.count(s) > 1 else s for j, s in enumerate(labels)]


def classes_label(labels: list[str], diameters, indx) -> str:
    """Some classes (indices which) in a few words: "74 µm", or "3 classes,
    9.3 to 37 µm" (by diameter)."""
    indx = list(indx)
    if len(indx) == 1:
        return labels[indx[0]]
    d = np.asarray(diameters, dtype=float)[indx]
    lo, hi = indx[int(np.argmin(d))], indx[int(np.argmax(d))]
    if len(indx) == 2:
        return f"{labels[lo]} and {labels[hi]}"
    return f"{len(indx)} classes, {labels[lo]} to {labels[hi]}"


def diameter_range(d_min: float, d_max: float) -> str:
    """Two diameters (m) as a range, the unit once where they share it:
    "8.2 to 39 µm", "39 µm to 1.2 mm"."""
    lo, hi = diameter_label(d_min), diameter_label(d_max)
    if lo.split()[1] == hi.split()[1]:
        return f"{lo.split()[0]} to {hi}"
    return f"{lo} to {hi}"


def grid_label(n_log2: int, dom_log2: int = 0) -> str:
    """A grain class's grid, "256 × 256", and its domain if doubled."""
    n = 2 ** int(n_log2)
    return f"{n} × {n}" + (f" (domain ×{2 ** int(dom_log2)})" if dom_log2 > 0 else "")


def _two_figures(v: float) -> str:
    """v to two significant figures, without an exponent: "0.39", "27", "1,400"."""
    if v == 0 or abs(v) < 10:
        return f"{v:.2g}"
    return f"{float(f'{v:.2g}'):,.0f}"


def km(x: float) -> str:
    """A length (m) to two significant figures, in m below 1 km: "27 m",
    "390 m", "88 km", "1,400 km"."""
    if not np.isfinite(x):
        return "∞ km"
    if abs(x) < 1e3:
        return f"{_two_figures(x)} m"
    return f"{_two_figures(x / 1e3)} km"


def percent(v: float) -> str:
    """A percentage, never in exponent form and never rounded to 0% or 100%
    unless it is: "0.4%", "34%", "99.6%", "100%"."""
    if v <= 0.0:
        return "0%"
    if v >= 100.0:
        return "100%"
    if v < 0.01:
        return "less than 0.01%"
    if v < 10.0:
        return f"{v:.2g}%"
    if v < 99.5:
        return f"{v:.0f}%"
    return f"{min(v, 99.9):.1f}%"


def load(x: float) -> str:
    """A load (kg/m²) to two significant figures."""
    return f"{x:.2g} kg/m²"
