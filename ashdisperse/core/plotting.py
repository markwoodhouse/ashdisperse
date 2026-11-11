"""Plots of a result (matplotlib).

Maps are drawn in the result's UTM zone (result.crs), so distances are true
metres; the axes are labelled in km from the vent.  Filled contours use the
same levels and norm as their colourbar.  A basemap (OpenTopoMap tiles, via
contextily) is optional and needs a network connection: when it cannot be
fetched the plot is drawn without it, with a warning.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.colors import LogNorm, Normalize

from ..utilities import log_levels, nice_round_up
from . import fields

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colorbar import Colorbar
    from matplotlib.figure import Figure

    from .results import AshDisperseResult


def _range(data_max: float, vmin, vmax, logscale: bool) -> tuple[float, float]:
    if vmax is None:
        vmax = nice_round_up(data_max) if data_max > 0 else 1.0
    if vmin is None:
        vmin = vmax * (1e-3 if logscale else 0.05)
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


def _km_axes(ax: Axes, x0: float, y0: float, nbins: int = 6) -> None:
    """Equal axes in metres with ticks at round distances from the vent
    (x0, y0), labelled in km; call after the limits are set."""
    ax.set_aspect("equal")
    loc = ticker.MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10])
    for axis, lim, c in ((ax.xaxis, ax.get_xlim(), x0), (ax.yaxis, ax.get_ylim(), y0)):
        t = loc.tick_values(lim[0] - c, lim[1] - c)
        t = t[(t >= lim[0] - c) & (t <= lim[1] - c)]
        axis.set_major_locator(ticker.FixedLocator(t + c))
        axis.set_major_formatter(ticker.FuncFormatter(lambda v, _, c=c: f"{round((v - c) / 1e3, 6):g}"))
    ax.set_xlabel("km east of the vent")
    ax.set_ylabel("km north of the vent")


def _view(da, lowest: float, x0: float, y0: float, pad: float = 0.1):
    """Limits that hold the field above its lowest level and the vent."""
    v = np.asarray(da.values)
    mask = v >= lowest
    x = da.x.values
    y = da.y.values
    if mask.any():
        cols = np.flatnonzero(mask.any(axis=0))
        rows = np.flatnonzero(mask.any(axis=1))
        xmin, xmax = min(x[cols[0]], x0), max(x[cols[-1]], x0)
        ymin, ymax = min(y[rows[0]], y0), max(y[rows[-1]], y0)
    else:
        xmin, xmax, ymin, ymax = x[0], x[-1], y[0], y[-1]
    w = max(xmax - xmin, ymax - ymin, 1e3)
    return (xmin - pad * w, xmax + pad * w), (ymin - pad * w, ymax + pad * w)


def add_basemap(ax: Axes, crs: int, zorder: int = 0) -> bool:
    """OpenTopoMap tiles under the axes (in EPSG crs); False, with a
    warning, if they cannot be fetched."""
    try:
        import contextily as ctx

        ctx.add_basemap(ax, crs=f"EPSG:{crs}", source=ctx.providers.OpenTopoMap,
                        zorder=zorder, attribution_size=6)
        return True
    except Exception as exc:     # network, tile server, missing package
        warnings.warn(f"basemap not added: {exc}", stacklevel=3)
        return False


def add_scale_bar(ax: Axes, loc: str = "lower right") -> None:
    """A scale bar of a round length about a quarter of the axes' width
    (axes in metres)."""
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    x0, x1 = ax.get_xlim()
    target = 0.25 * (x1 - x0)
    mag = 10 ** np.floor(np.log10(target))
    length = max(m for m in (1, 2, 5, 10) if m * mag <= target) * mag
    label = f"{length / 1e3:g} km" if length >= 1e3 else f"{length:g} m"
    ax.add_artist(AnchoredSizeBar(ax.transData, length, label, loc, pad=0.5, sep=4,
                                  frameon=True, size_vertical=0.01 * (ax.get_ylim()[1] - ax.get_ylim()[0])))


def add_north_arrow(ax: Axes, crs: int, lat: float, lon: float) -> None:
    """An arrow to true north (which differs from grid north in UTM by the
    meridian convergence)."""
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{crs}", always_xy=True)
    e0, n0 = tr.transform(lon, lat)
    e1, n1 = tr.transform(lon, lat + 0.01)
    ang = np.arctan2(e1 - e0, n1 - n0)
    dx, dy = 0.07 * np.sin(ang), 0.07 * np.cos(ang)
    ax.annotate("N", xy=(0.93 + dx / 2, 0.84 + dy / 2), xytext=(0.93 - dx / 2, 0.84 - dy / 2),
                xycoords="axes fraction", textcoords="axes fraction", ha="center", va="top",
                fontsize=12, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))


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
    levels: Sequence[float] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    logscale: bool = True,
    cmap="viridis",
    alpha: float = 0.7,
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
    top = fields.peak(result, q, sel, [k])
    lo = vmin if vmin is not None else (levels[0] if levels is not None else None)
    vmin, vmax = _range(top, lo, vmax, logscale)
    lv = _levels(vmin, vmax, levels, logscale)
    da = fields.field(result, quantity, grain, z, resolution=resolution, extent=extent, threshold=lv[0])

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure
    x0, y0 = result.vent_xy
    data = np.ma.masked_less(da.values, lv[0])
    cs = ax.contourf(da.x.values, da.y.values, data, levels=lv, norm=_norm(lv, logscale),
                     cmap=cmap, alpha=alpha, extend="max", zorder=2, antialiased=True)
    ax.plot(x0, y0, "k^", ms=7, zorder=3)
    xl, yl = _view(da, lv[0], x0, y0)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    _km_axes(ax, x0, y0)
    if basemap:
        add_basemap(ax, result.crs)
    if scalebar if scalebar is not None else basemap:
        add_scale_bar(ax)
    if north_arrow if north_arrow is not None else basemap:
        add_north_arrow(ax, result.crs, result.params.source.latitude, result.params.source.longitude)
    cbar = None
    if colorbar:
        cbar = fig.colorbar(cs, ax=ax, label=f"{q.long_name} ({q.units})", shrink=0.85)
        if logscale:
            decades = 10.0 ** np.arange(np.floor(np.log10(lv[0])), np.ceil(np.log10(lv[-1])) + 1)
            cbar.set_ticks(decades[(decades >= lv[0]) & (decades <= lv[-1])])
            cbar.formatter = ticker.LogFormatterSciNotation()
            cbar.update_ticks()
    ax.set_title(title if title is not None else _title(result, q, sel, z, grain is None), fontsize=11)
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
    cmap="viridis",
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
    zs = alt[::-1] if heights is None else np.asarray(heights, dtype=np.float64)
    ks = [fields.z_index(result, q, z) for z in zs]
    top = fields.peak(result, q, sel, ks)
    lo = vmin if vmin is not None else (levels[0] if levels is not None else None)
    vmin, vmax = _range(top, lo, vmax, logscale)
    lv = _levels(vmin, vmax, levels, logscale)
    extent = fields.default_extent(result, q, sel, ks, lv[0])
    if extent is None:
        raise ValueError(f"the concentration nowhere reaches {lv[0]:g} {q.units}")
    norm = _norm(lv, logscale)

    n = len(zs)
    ncols = ncols or int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols + 1, 3.0 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    x0, y0 = result.vent_xy
    cs = None
    view = None
    for ax, z in zip(axes.flat, zs):
        da = fields.field(result, "conc", grain, float(z), resolution=resolution, extent=extent)
        data = np.ma.masked_less(da.values, lv[0])
        if data.count():
            cs = ax.contourf(da.x.values, da.y.values, data, levels=lv, norm=norm, cmap=cmap, extend="max")
            xl, yl = _view(da, lv[0], x0, y0, pad=0.05)
            view = (xl, yl) if view is None else ((min(view[0][0], xl[0]), max(view[0][1], xl[1])),
                                                  (min(view[1][0], yl[0]), max(view[1][1], yl[1])))
        ax.plot(x0, y0, "k^", ms=4)
        ax.set_title(f"z = {z:g} m", fontsize=9)
    if view is not None:
        axes.flat[0].set_xlim(*view[0])
        axes.flat[0].set_ylim(*view[1])
    for ax in list(axes.flat)[:n]:
        _km_axes(ax, x0, y0, nbins=4)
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
