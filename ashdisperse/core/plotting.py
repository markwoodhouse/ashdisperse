"""Plots of a result (matplotlib).

Maps are drawn in the result's UTM zone (result.crs), so distances are true
metres; the axes are labelled in km from the vent.  Filled contours use the
same levels and norm as their colourbar.  What is under and over the field
(the coast, map layers, places) is drawn by ashdisperse.maps.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.colors import LogNorm, Normalize

from .. import maps
from ..utilities import log_levels, nice_round_up
from . import fields

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colorbar import Colorbar
    from matplotlib.figure import Figure

    from .results import AshDisperseResult


def _range(data_max: float, vmin, vmax, logscale: bool, resolved: float | None = None) -> tuple[float, float]:
    if vmax is None:
        vmax = nice_round_up(data_max) if data_max > 0 else 1.0
    if vmin is None:
        vmin = vmax * (1e-3 if logscale else 0.05)
        if resolved is not None and resolved < data_max:
            vmin = max(vmin, resolved)
    if vmin <= 0 and logscale:
        raise ValueError("vmin must be > 0 with logscale")
    if vmin >= vmax:
        raise ValueError(f"vmin ({vmin:g}) must be below vmax ({vmax:g})")
    return float(vmin), float(vmax)


def _levels(vmin, vmax, levels, logscale) -> np.ndarray:
    if levels is not None:
        return np.asarray(sorted(levels), dtype=np.float64)
    if logscale:
        lv = log_levels(vmin, vmax)
        if lv.size == 0 or lv[0] > vmin:
            lv = np.concatenate(([vmin], lv))
        return lv
    return np.linspace(vmin, vmax, 11)


def _norm(levels, logscale):
    return LogNorm(levels[0], levels[-1]) if logscale else Normalize(levels[0], levels[-1])


def _finish(fig, show, save, dpi):
    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()


def _title(result, q, sel, z, all_classes):
    if all_classes:
        what = "all grain classes" if len(sel) > 1 else "grain class 0"
    elif len(sel) == 1:
        d = result.params.grains.diameter[sel[0]]
        what = f"grain class {sel[0]} ({d * 1e6:.4g} µm)"
    else:
        what = "grain classes " + ", ".join(str(g) for g in sel)
    at = "" if z is None else f" at {z:g} m"
    return f"{q.long_name.capitalize()}{at}, {what}"


def plot_map(
    result: AshDisperseResult,
    quantity: str = "ash_load",
    grain: int | Sequence[int] | None = None,
    z: float | None = None,
    levels: Sequence[float] | Mapping[str, float] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    logscale: bool = True,
    cmap=None,
    alpha: float | None = None,
    background="land",
    land=None,
    overlays=None,
    places=None,
    bounds=None,
    axes: str | None = "km",
    basemap: bool = False,
    scalebar: bool | None = None,
    north_arrow: bool | None = None,
    resolution: float | None = None,
    extent: tuple[float, float, float, float] | None = None,
    ax: Axes | None = None,
    colorbar: bool = True,
    title: str | None = None,
    show: bool = True,
    save: str | None = None,
    dpi: int = 200,
) -> tuple[Figure, Axes, Colorbar | None]:
    """See AshDisperseResult.plot."""
    q = fields.quantity(quantity)
    sel = fields.grains(result, grain)
    k = fields.z_index(result, q, z)
    if basemap:
        background = "topo"
    tiles = background not in (None, "land")
    if title is None:
        title = _title(result, q, sel, z, grain is None)
    scalebar = tiles if scalebar is None else scalebar
    north_arrow = tiles if north_arrow is None else north_arrow
    if isinstance(levels, Mapping):
        da = fields.field(result, quantity, grain, z, resolution=resolution, extent=extent,
                          threshold=min(levels.values()))
        fig, ax = maps.plot_map(da, levels, cmap=cmap, background=background, land=land, overlays=overlays,
                                places=places, bounds=bounds, axes=axes, scalebar=scalebar, north_arrow=north_arrow,
                                alpha=alpha, title=title, label=f"{q.long_name.capitalize()} ({q.units})", ax=ax,
                                show=False)
        _finish(fig, show, save, dpi)
        return fig, ax, None

    top = fields.peak(result, q, sel, [k])
    lo = vmin if vmin is not None else (levels[0] if levels is not None else None)
    vmin, vmax = _range(top, lo, vmax, logscale, fields.resolved_level(result, q))
    lv = _levels(vmin, vmax, levels, logscale)
    maps.warn_unresolved(lv[0], fields.resolved_level(result, q), q.units)
    da = fields.field(result, quantity, grain, z, resolution=resolution, extent=extent, threshold=lv[0])

    vent = result.vent_xy
    view = maps.view_of([da], lv[0], vent) if bounds is None else maps._bounds_view(bounds, f"EPSG:{result.crs}", vent[0])
    if ax is None:
        w = min(6.5, 7.0 * (view[1] - view[0]) / (view[3] - view[2]))
        fig, ax = plt.subplots(figsize=(w + 1.6, w * (view[3] - view[2]) / (view[1] - view[0]) + 0.9),
                               layout="constrained")
    else:
        fig = ax.figure
    data = np.ma.masked_less_equal(da.values, 0.0) if logscale else da.values
    if alpha is None:
        alpha = 0.7 if tiles else 1.0
    cs = ax.contourf(da.x.values, da.y.values, data, levels=lv, norm=_norm(lv, logscale),
                     cmap=cmap or "viridis_r", alpha=alpha, extend="max", zorder=2, antialiased=True)
    if alpha == 1.0:
        cs.set(edgecolor="face", linewidth=0.1)          # no hairlines between the classes
    ax.set_title(title, fontsize=11)
    cbar = None
    if colorbar:
        cbar = fig.colorbar(cs, ax=ax, label=f"{q.long_name} ({q.units})", shrink=0.85)
        if logscale:
            decades = 10.0 ** np.arange(np.floor(np.log10(lv[0])), np.ceil(np.log10(lv[-1])) + 1)
            cbar.set_ticks(decades[(decades >= lv[0]) & (decades <= lv[-1])])
            cbar.formatter = ticker.LogFormatterSciNotation()
            cbar.update_ticks()
    maps.decorate(ax, f"EPSG:{result.crs}", view, vent, background, land, maps._overlays(overlays),
                  maps._places(places), axes, scalebar=scalebar, north_arrow=north_arrow, nbins=6)
    _finish(fig, show, save, dpi)
    return fig, ax, cbar


def plot_heights(
    result: AshDisperseResult,
    grain: int | Sequence[int] | None = None,
    heights: Sequence[float] | None = None,
    levels: Sequence[float] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    logscale: bool = True,
    cmap="viridis_r",
    resolution: float | None = None,
    ncols: int | None = None,
    show: bool = True,
    save: str | None = None,
    dpi: int = 200,
) -> tuple[Figure, np.ndarray, Colorbar]:
    """See AshDisperseResult.plot_heights."""
    q = fields.quantity("conc")
    sel = fields.grains(result, grain)
    alt = np.asarray(result.params.output.altitudes)
    if alt.size == 0:
        raise ValueError(fields.NO_HEIGHTS)
    zs = alt[::-1] if heights is None else np.asarray(heights, dtype=np.float64)
    ks = [fields.z_index(result, q, z) for z in zs]
    top = fields.peak(result, q, sel, ks)
    lo = vmin if vmin is not None else (levels[0] if levels is not None else None)
    vmin, vmax = _range(top, lo, vmax, logscale)
    lv = _levels(vmin, vmax, levels, logscale)
    box = fields.default_box(result, q, sel, ks, lv[0])
    if box is None:
        raise ValueError(f"the concentration nowhere reaches {lv[0]:g} {q.units}")
    norm = _norm(lv, logscale)

    n = len(zs)
    ncols = ncols or int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols + 1, 3.0 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    x0, y0 = result.vent_xy
    cs = None
    shown = []
    for ax, z in zip(axes.flat, zs):
        da = fields.field(result, "conc", grain, float(z), resolution=resolution,
                          extent=fields.to_extent(box))
        data = np.ma.masked_less_equal(da.values, 0.0) if logscale else da.values
        if (da.values >= lv[0]).any():
            cs = ax.contourf(da.x.values, da.y.values, data, levels=lv, norm=norm, cmap=cmap, extend="max")
            shown.append(da)
        ax.plot(x0, y0, "k^", ms=4)
        ax.set_title(f"z = {z:g} m", fontsize=9)
    if shown:
        view = maps.view_of(shown, lv[0], (x0, y0))
        axes.flat[0].set_xlim(*view[:2])
        axes.flat[0].set_ylim(*view[2:])
    for ax in list(axes.flat)[:n]:
        ax.set_aspect("equal")
        maps.km_axes(ax, x0, y0, nbins=4)
        ax.label_outer()
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if cs is None:
        raise ValueError(f"the concentration nowhere reaches {lv[0]:g} {q.units} at these heights")
    cbar = fig.colorbar(cs, ax=axes, label=f"{q.long_name} ({q.units})", shrink=0.9)
    if logscale:
        decades = 10.0 ** np.arange(np.floor(np.log10(lv[0])), np.ceil(np.log10(lv[-1])) + 1)
        cbar.set_ticks(decades[(decades >= lv[0]) & (decades <= lv[-1])])
        cbar.formatter = ticker.LogFormatterSciNotation()
        cbar.update_ticks()
    fig.suptitle(_title(result, q, sel, None, grain is None))
    _finish(fig, show, save, dpi)
    return fig, axes, cbar


def plot_isosurface(
    result: AshDisperseResult,
    grain: int,
    conc: float,
    cmap="Spectral",
    show: bool = True,
    save: str | None = None,
    dpi: int = 200,
):
    """See AshDisperseResult.plot_isosurface."""
    from skimage.measure import marching_cubes

    sel = fields.grains(result, grain)
    if len(sel) != 1:
        raise ValueError("plot_isosurface takes one grain class")
    g = sel[0]
    alt = np.asarray(result.params.output.altitudes)
    if alt.size < 2:
        raise ValueError("an iso-surface needs at least two output heights")
    C = result.Cz[:, :, :, g]               # [y, x, z]
    if C.max() < conc:
        raise ValueError(f"the concentration of grain class {g} nowhere reaches {conc:g} kg/m³ "
                         f"(largest {C.max():.3g})")
    verts, faces, _, _ = marching_cubes(C, level=conc)
    y = result.y[:, g]
    x = result.x[:, g]
    yv = np.interp(verts[:, 0], np.arange(y.size), y) / 1e3
    xv = np.interp(verts[:, 1], np.arange(x.size), x) / 1e3
    zv = np.interp(verts[:, 2], np.arange(alt.size), alt)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(xv, yv, faces, zv, cmap=cmap, lw=0.2)
    ax.set_xlabel("km east of the vent")
    ax.set_ylabel("km north of the vent")
    ax.set_zlabel("altitude (m)")
    d = result.params.grains.diameter[g]
    ax.set_title(f"{conc:g} kg/m³ iso-surface, grain class {g} ({d * 1e6:.4g} µm)", fontsize=11)
    _finish(fig, show, save, dpi)
    return fig, ax


def plot_spectrum(
    result: AshDisperseResult,
    grain: int,
    vmin: float | None = 1e-12,
    cmap="magma",
    show: bool = True,
    save: str | None = None,
    dpi: int = 200,
):
    """See AshDisperseResult.plot_spectrum."""
    sel = fields.grains(result, grain)
    if len(sel) != 1:
        raise ValueError("plot_spectrum takes one grain class")
    g = sel[0]
    C = np.abs(result.C0_FT[:, :, g])
    peak = C[0, 0]
    rel = np.fft.fftshift(C / peak if peak > 0 else C, axes=0)
    Ny, Nh = rel.shape
    data = np.ma.masked_less_equal(rel, 0.0 if vmin is None else vmin)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap,
                   norm=LogNorm(vmin=vmin, vmax=1.0),
                   extent=(-0.5, Nh - 0.5, -Ny // 2 - 0.5, Ny // 2 - 0.5))
    ax.set_xlabel("kx (mode)")
    ax.set_ylabel("ky (mode)")
    cbar = fig.colorbar(im, ax=ax, label="|C0(kx, ky)| / |C0(0, 0)|")
    ax.set_title(f"Ground-concentration spectrum, grain class {g}", fontsize=11)
    _finish(fig, show, save, dpi)
    return fig, ax, cbar
