"""Physical fields of a result, evaluated from its Fourier coefficients.

Each grain class's ground concentration (and concentration at each output
height) is a Fourier series in x and y on the class's own periodic domain,
[-W, W) with W = xScale Lx (and yScale Ly in y), metres from the vent.  The
series is evaluated exactly at any point: on a regular grid this is two
matrix products per class, at a list of points one sum per point.  Outside a
class's domain its field is zero (the periodic images are not repeated).
Classes are summed on a common grid, so the total needs no regridding or
spline interpolation.

On the class's own grid the series equals the inverse FFT that gives
result.C0, result.Cz and result.SettlingFlux.  Between the grid points the
Nyquist modes (kx = Nx/2, ky = -Ny/2), which the grid cannot tell from
their opposites, are taken as cosines, the real-valued choice.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
from typing import TYPE_CHECKING, Sequence

import numpy as np
import xarray as xa
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .results import AshDisperseResult


@dataclass(frozen=True)
class Quantity:
    name: str
    long_name: str
    units: str
    spectral: str        # "C0" (ground) or "Cz" (at an output height)


QUANTITIES = {
    "ash_load": Quantity("ash_load", "ash load", "kg/m²", "C0"),
    "settling_flux": Quantity("settling_flux", "settling flux", "kg/m²/s", "C0"),
    "ground_conc": Quantity("ground_conc", "ground-level concentration", "kg/m³", "C0"),
    "conc": Quantity("conc", "concentration", "kg/m³", "Cz"),
}

#: a grid chosen by default has the finest spacing of the classes' own
#: grids, refined to at least MIN_POINTS and coarsened to at most MAX_POINTS
#: across the larger side of its extent (the series is smooth between the
#: classes' grid points, so a finer grid draws smooth contours)
MIN_POINTS = 512
MAX_POINTS = 2048


def quantity(name: str) -> Quantity:
    try:
        return QUANTITIES[name]
    except KeyError:
        raise ValueError(f"quantity must be one of {sorted(QUANTITIES)}, not {name!r}") from None


def grains(result: AshDisperseResult, grain: int | Sequence[int] | None) -> list[int]:
    """The grain classes selected: all for None, else the index or indices."""
    Ng = result.grain_classes
    if grain is None:
        return list(range(Ng))
    sel = [int(g) for g in np.atleast_1d(grain)]
    for g in sel:
        if not 0 <= g < Ng:
            raise IndexError(f"grain class {g} not in this result (0 .. {Ng - 1})")
    return sel


NO_HEIGHTS = ("the result has no output heights, only the ground: give start, stop and step, in "
              "the [output] section or to update_parameters, and solve again")


def z_index(result: AshDisperseResult, q: Quantity, z: float | None) -> int | None:
    """Index of the output height z (m) for the quantity "conc"."""
    if q.spectral != "Cz":
        if z is not None:
            raise ValueError(f"{q.name} is a ground-level quantity; z applies to 'conc' only")
        return None
    alt = np.asarray(result.params.output.altitudes)
    if alt.size == 0:
        raise ValueError(NO_HEIGHTS)
    if z is None:
        raise ValueError(f"'conc' needs z, one of the output heights (m): {alt.tolist()}")
    k = int(np.argmin(np.abs(alt - z)))
    if abs(alt[k] - z) > 0.5:
        raise ValueError(f"z = {z} m is not an output height; they are (m): {alt.tolist()}")
    return k


def factor(result: AshDisperseResult, q: Quantity, g: int) -> float:
    """Physical value per unit dimensionless concentration, class g."""
    p = result.params
    f = p.model.cScale[g]
    if q.name in ("ash_load", "settling_flux"):
        f *= p.met.Ws_scale[g]
    if q.name == "ash_load":
        f *= p.source.duration
    return float(f)


def half_widths(result: AshDisperseResult, g: int) -> tuple[float, float]:
    """Half-widths (m) of class g's periodic domain in x and y."""
    m = result.params.model
    return float(m.xScale[g] * m.Lx[g]), float(m.yScale[g] * m.Ly[g])


def coefficients(result: AshDisperseResult, q: Quantity, g: int, k: int | None) -> NDArray[np.complex128]:
    return result.C0_FT[:, :, g] if k is None else result.Cz_FT[:, :, k, g]


def native(result: AshDisperseResult, q: Quantity, g: int, k: int | None) -> NDArray[np.float64]:
    """The field of class g on its own grid (result.x[:, g], result.y[:, g])."""
    base = result.C0 if k is None else result.Cz[:, :, k]
    return base[:, :, g] * (factor(result, q, g) / float(result.params.model.cScale[g]))


def _modes(C: NDArray[np.complex128]):
    """The non-zero rows and columns of the rfft half plane, with their
    wavenumbers and the weights of the real-valued sum."""
    Ny, Nh = C.shape
    Nx = 2 * (Nh - 1)
    rows = np.flatnonzero(np.any(C != 0, axis=1))
    cols = np.flatnonzero(np.any(C != 0, axis=0))
    ky = np.where(rows < Ny // 2, rows, rows - Ny).astype(np.float64)
    kx = cols.astype(np.float64)
    w = np.where((cols == 0) | (cols == Nx // 2), 1.0, 2.0)
    return C[np.ix_(rows, cols)] * w[None, :], kx, ky, rows == Ny // 2, cols == Nx // 2


def _phase(k: NDArray[np.float64], theta: NDArray[np.float64], nyquist: NDArray[np.bool_]) -> NDArray[np.complex128]:
    E = np.exp(1j * np.outer(theta, k))
    if nyquist.any():
        E[:, nyquist] = np.cos(np.outer(theta, k[nyquist]))
    return E


def _theta(s: NDArray[np.float64], W: float) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    # phase variable of the grid, 0 at the domain's lower edge
    t = np.pi * np.asarray(s, dtype=np.float64) / W
    return t + np.pi, np.abs(t) <= np.pi * (1.0 + 1e-12)     # the grid's first point is on the edge


def evaluate_grid(result, q, g, k, xs, ys) -> NDArray[np.float64]:
    """Field of class g at the points (xs[i], ys[j]) (m from the vent),
    returned as [j, i]."""
    C, kx, ky, ny_row, ny_col = _modes(coefficients(result, q, g, k))
    out = np.zeros((len(ys), len(xs)))
    if C.size == 0:
        return out
    Wx, Wy = half_widths(result, g)
    tx, inx = _theta(xs, Wx)
    ty, iny = _theta(ys, Wy)
    if not inx.any() or not iny.any():
        return out
    Ey = _phase(ky, ty[iny], ny_row)
    Ex = _phase(kx, tx[inx], ny_col)
    vals = np.real((Ey @ C) @ Ex.T) * (factor(result, q, g) / (4.0 * np.pi**2))
    out[np.ix_(iny, inx)] = vals
    return out


def evaluate_points(result, q, g, k, xs, ys) -> NDArray[np.float64]:
    """Field of class g at the points (xs[i], ys[i]) (m from the vent)."""
    C, kx, ky, ny_row, ny_col = _modes(coefficients(result, q, g, k))
    out = np.zeros(len(xs))
    if C.size == 0:
        return out
    Wx, Wy = half_widths(result, g)
    tx, inx = _theta(xs, Wx)
    ty, iny = _theta(ys, Wy)
    inside = inx & iny
    if not inside.any():
        return out
    Ey = _phase(ky, ty[inside], ny_row)
    Ex = _phase(kx, tx[inside], ny_col)
    out[inside] = np.real(np.sum((Ey @ C) * Ex, axis=1)) * (factor(result, q, g) / (4.0 * np.pi**2))
    return out


def _spacing(result, g) -> float:
    x = result.x[:, g]
    y = result.y[:, g]
    return float(min(x[1] - x[0], y[1] - y[0]))


def peak(result, q: Quantity, sel: list[int], ks: list[int | None]) -> float:
    """Sum over the classes of their largest value on their own grids (an
    upper bound of the total)."""
    return float(sum(max(native(result, q, g, k).max() for k in ks) for g in sel))


def interest_box(result) -> tuple[float, float, float, float] | None:
    """The box of the area of interest (m from the vent: xmin, ymin, xmax,
    ymax), or None without one.  Outside it the ash is not all modelled, and
    the classes' periodic domains can put there ash that is not."""
    s = result.params.solver
    if s.interest_extent.size == 4:
        xmin, xmax, ymin, ymax = (float(v) for v in s.interest_extent)
        return xmin, ymin, xmax, ymax
    R = float(s.interest_radius)
    return (-R, -R, R, R) if R > 0 else None


def to_box(extent) -> tuple[float, float, float, float]:
    """The box (xmin, ymin, xmax, ymax) of an extent (xmin, xmax, ymin,
    ymax), both m from the vent, after checking it."""
    e = [float(v) for v in np.ravel(extent)]
    if len(e) != 4 or not (e[0] < e[1] and e[2] < e[3]):
        raise ValueError(f"extent must be (xmin, xmax, ymin, ymax), m from the vent, with xmin < xmax and "
                         f"ymin < ymax; received {tuple(extent)}.  (Before 0.10.0, field, plot and the GIS "
                         "outputs took (xmin, ymin, xmax, ymax).)")
    return e[0], e[2], e[1], e[3]


def to_extent(box) -> tuple[float, float, float, float]:
    """The extent (xmin, xmax, ymin, ymax) of a box (xmin, ymin, xmax,
    ymax)."""
    return box[0], box[2], box[1], box[3]


def default_box(result, q: Quantity, sel: list[int], ks: list[int | None],
                threshold: float) -> tuple[float, float, float, float] | None:
    """Bounding box (m from the vent: xmin, ymin, xmax, ymax) of the points
    where some class is at least threshold / (number of classes), on its own
    grid, padded by one grid cell: the total is below threshold outside it.
    Only the area of interest is looked at, if there is one.  None if no
    class reaches that."""
    t = threshold / len(sel)
    area = interest_box(result)
    box = None
    for g in sel:
        x = result.x[:, g]
        y = result.y[:, g]
        mask = np.zeros((y.size, x.size), dtype=bool)
        for k in ks:
            mask |= native(result, q, g, k) >= t
        if area is not None:                # and the cells across its edges
            dx, dy = x[1] - x[0], y[1] - y[0]
            mask &= ((x > area[0] - dx) & (x < area[2] + dx))[None, :]
            mask &= ((y > area[1] - dy) & (y < area[3] + dy))[:, None]
        if not mask.any():
            continue
        cols = np.flatnonzero(mask.any(axis=0))
        rows = np.flatnonzero(mask.any(axis=1))
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        b = (x[cols[0]] - dx, y[rows[0]] - dy, x[cols[-1]] + dx, y[rows[-1]] + dy)
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    if box is not None and area is not None:
        box = (max(box[0], area[0]), max(box[1], area[1]), min(box[2], area[2]), min(box[3], area[3]))
    return box


def resolved_level(result, q: Quantity) -> float | None:
    """The smallest value of q that the result was resolved for: that of
    result.resolved_load, or None if it is not known."""
    if result.resolved_load is None or q.name not in ("ash_load", "settling_flux"):
        return None
    return result.resolved_load / (1.0 if q.name == "ash_load" else float(result.params.source.duration))


def grid_axes(box, resolution) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Grid lines at multiples of resolution covering box (xmin, ymin,
    xmax, ymax)."""
    xmin, ymin, xmax, ymax = box
    xs = resolution * np.arange(floor(xmin / resolution), ceil(xmax / resolution) + 1)
    ys = resolution * np.arange(floor(ymin / resolution), ceil(ymax / resolution) + 1)
    return xs, ys


def field(
    result: AshDisperseResult,
    quantity_name: str = "ash_load",
    grain: int | Sequence[int] | None = None,
    z: float | None = None,
    resolution: float | None = None,
    extent: tuple[float, float, float, float] | None = None,
    threshold: float | None = None,
) -> xa.DataArray:
    """See AshDisperseResult.field."""
    q = quantity(quantity_name)
    sel = grains(result, grain)
    k = z_index(result, q, z)
    if extent is None:
        top = peak(result, q, sel, [k])
        if top <= 0.0:
            raise ValueError(f"{q.long_name} is zero everywhere for grain class(es) {sel}")
        t = 1e-4 * top if threshold is None else threshold
        box = default_box(result, q, sel, [k], t)
        if box is None:
            raise ValueError(
                f"{q.long_name} nowhere reaches threshold = {t:g} {q.units} "
                f"(largest {top:.3g} {q.units}) for grain class(es) {sel}")
    else:
        box = to_box(extent)
    if resolution is None:
        side = max(box[2] - box[0], box[3] - box[1])
        resolution = min(min(_spacing(result, g) for g in sel), side / (MIN_POINTS - 1))
        resolution = max(resolution, side / (MAX_POINTS - 1))
    xs, ys = grid_axes(box, resolution)
    total = np.zeros((ys.size, xs.size))
    for g in sel:
        total += evaluate_grid(result, q, g, k, xs, ys)

    x0, y0 = result.vent_xy
    da = xa.DataArray(
        total,
        dims=("y", "x"),
        coords=dict(x=xs + x0, y=ys + y0),
        name=q.name,
        attrs=dict(
            long_name=q.long_name + ("" if len(sel) > 1 or grain is None else f", grain class {sel[0]}"),
            units=q.units,
            grain_classes=sel,
            resolution=float(resolution),
            vent_easting=x0,
            vent_northing=y0,
            **({} if resolved_level(result, q) is None else dict(resolved_load=resolved_level(result, q))),
            **({} if k is None else dict(altitude=float(result.params.output.altitudes[k]))),
        ),
    )
    da.x.attrs.update(units="m", long_name="easting")
    da.y.attrs.update(units="m", long_name="northing")
    return da.rio.write_crs(result.crs)


def values_at(
    result: AshDisperseResult,
    latlon,
    quantity_name: str = "ash_load",
    grain: int | Sequence[int] | None = None,
    z: float | None = None,
    by_grain: bool = False,
):
    """See AshDisperseResult.values_at."""
    from pyproj import Transformer

    q = quantity(quantity_name)
    sel = grains(result, grain)
    k = z_index(result, q, z)
    pts = np.asarray(latlon, dtype=np.float64)
    single = pts.ndim == 1
    pts = np.atleast_2d(pts)
    if pts.shape[1] != 2:
        raise ValueError("latlon must be (latitude, longitude) or a list of them")
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{result.crs}", always_xy=True)
    # lists, not arrays: pyproj tries its single-point path first, and a
    # one-element array there is a NumPy deprecation (an error in future)
    e, n = tr.transform(pts[:, 1].tolist(), pts[:, 0].tolist())
    x0, y0 = result.vent_xy
    xs = np.asarray(e) - x0
    ys = np.asarray(n) - y0
    vals = np.stack([evaluate_points(result, q, g, k, xs, ys) for g in sel], axis=1)
    out = vals if by_grain else vals.sum(axis=1)
    return out[0] if single else out
