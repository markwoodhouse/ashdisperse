"""Maps of gridded results, for publication and for QGIS.

``plot_map`` draws a field on a grid (a result's load, a member of a raster,
an exceedance probability at several levels, or a GeoTIFF) over the coast,
with other map layers and named places.  ``write_geotiff`` and
``write_geopackage`` write the same field for a GIS, with a QGIS style that
gives it the same classes and colours.  For example::

    import ashdisperse as ad
    levels = {"Disturbing": 1.4, "Disruptive": 14, "Damaging": 140}
    ras = ad.load_raster("loads.nc")
    P = ad.exceedance(ras, levels)
    ad.plot_map(P, overlays=["zones.gpkg"], places={"Jakarta": (-6.2, 106.8)},
                save="hazard.pdf")
    ad.write_geotiff("hazard.tif", P)           # opens in QGIS in the same colours
    ad.write_geopackage("hazard.gpkg", P)       # as polygons

The land is Natural Earth's 1:10m land (version 5, public domain,
naturalearthdata.com), in data/land_10m.npz: good to about a kilometre.
"""
from __future__ import annotations

import os
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import xarray as xa
from matplotlib import ticker
from matplotlib.colors import BoundaryNorm, to_hex
from matplotlib.transforms import ScaledTranslation

from .reproject import field_to_crs, layer_to_crs, lonlat_boxes, period, raster_to_crs, rejoin, transform
from .utilities import log_levels, nice_round_up
from .warn import AshDisperseWarning, warn

if TYPE_CHECKING:
    import geopandas as gpd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: the classes of a probability map, by default
PROBABILITIES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)

PROBABILITY = "exceedance_probability"      # the name of ad.exceedance's result
_LAND = "#e9e6df"
_SEA = "#f7fafc"
_COAST = "#6b6b6b"
_TOPO = "OpenTopoMap"

#: text sizes and line widths of a printed figure; text stays text in a PDF
STYLE = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7.5, "figure.titlesize": 10, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none",
}


# ----------------------------------------------------------------------
# the field

def as_map(data, probability: bool | None = None, vent=None) -> xa.DataArray:
    """data as a field on a map: dims (y, x), or (panel, y, x); x and y in
    its coordinate reference system (``.rio.crs``) and increasing; missing
    values NaN.  data is a DataArray that rioxarray knows the crs of (as
    ``result.field`` gives), one from a raster (``ad.raster``,
    ``ad.load_raster``, ``ad.exceedance``), or the name of a GeoTIFF, whose
    bands are the panels.  probability (whether the values are
    probabilities) and vent (latitude, longitude) are for data that do not
    say."""
    import rioxarray

    if isinstance(data, (str, os.PathLike)):
        with rioxarray.open_rasterio(data, masked=True) as f:
            da = f.load()
        names = da.attrs.get("long_name")
        if names is not None and not isinstance(names, str):
            da = da.assign_coords(level_name=("band", list(names)))
        levels = da.attrs.get("levels")
        if levels is not None:
            da = da.assign_coords(level=("band", [float(v) for v in str(levels).split()]))
        da.name = da.attrs.get("quantity", da.name)
        if da.sizes["band"] == 1:
            da = da.isel(band=0)
    elif isinstance(data, xa.DataArray):
        da = data
    else:
        raise TypeError("a map is drawn from a DataArray or a GeoTIFF's name, not "
                        f"{type(data).__name__}")
    if not {"x", "y"} <= set(da.dims) or da.ndim not in (2, 3):
        raise ValueError(f"a map needs dimensions y and x, and at most one more for its panels, not {da.dims}")
    crs = da.rio.crs
    if "easting" in da.coords and "northing" in da.coords:       # x and y are from the vent
        crs = da.attrs.get("crs", crs)
        da = da.assign_coords(x=("x", da.easting.values), y=("y", da.northing.values)).drop_vars(
            ["easting", "northing"])
    if crs is None:
        raise ValueError("the data have no coordinate reference system: set it with "
                         "data.rio.write_crs(epsg), or use ad.raster or ad.load_raster")
    da = da.transpose(..., "y", "x").sortby(["y", "x"])
    da = da.copy()
    da.attrs = {k: v for k, v in da.attrs.items() if k not in ("crs", "_FillValue")}
    da.encoding = {}                         # how a file stored it, its missing value too
    if probability is not None:
        da.name = PROBABILITY if probability else (None if _is_probability(da) else da.name)
    if vent is not None:
        da.attrs = {k: v for k, v in da.attrs.items() if k not in ("vent_easting", "vent_northing")}
        da.attrs.update(latitude=float(vent[0]), longitude=float(vent[1]))
    return rejoin(da.rio.write_crs(crs))


def _panel_name(p: xa.DataArray) -> str | None:
    """What a map's coordinates say it is: its level, or its probability."""
    if "level" in p.coords:
        at = f"≥ {p.level.item():g} kg/m²"
        return f"{p.level_name.item()} ({at})" if "level_name" in p.coords else f"Load {at}"
    if "level_name" in p.coords:
        return str(p.level_name.item())
    if "probability" in p.coords:
        return f"Reached with {_percent(p.probability.item())} probability"
    return None


def _panels(da: xa.DataArray) -> list[tuple[xa.DataArray, str | None]]:
    """The panels of da, and their names (None if a single map has none)."""
    if da.ndim == 2:
        return [(da, _panel_name(da))]
    dim = da.dims[0]
    panels = [da.isel({dim: i}) for i in range(da.sizes[dim])]
    return [(p, _panel_name(p) or f"{dim} {p[dim].item() if dim in p.coords else i}") for i, p in enumerate(panels)]


def vent_xy(da: xa.DataArray) -> tuple[float, float] | None:
    """The vent in da's coordinates, if its attributes say where it is."""
    a = da.attrs
    if "vent_easting" in a and "vent_northing" in a:
        return float(a["vent_easting"]), float(a["vent_northing"])
    if "latitude" in a and "longitude" in a:
        x, y = transform(4326, da.rio.crs, float(a["longitude"]), float(a["latitude"]), near=float(da.x.mean()))
        return float(x), float(y)
    return None


# ----------------------------------------------------------------------
# classes and colours

def _percent(p: float) -> str:
    return f"{100.0 * p:.3g}%"


class Classes:
    """The classes [levels[i], levels[i + 1]) of a map, the last without an
    upper end, with their colours and labels.  levels: a list, or a dict of
    names; or None for PROBABILITIES, or for the decades below the data's
    largest value (``top``), from ``resolved`` if that is known."""

    def __init__(self, levels, cmap, top: float, units: str = "", probability: bool = False,
                 resolved: float | None = None):
        names = None
        if isinstance(levels, Mapping):
            pairs = sorted(levels.items(), key=lambda kv: kv[1])
            names, levels = [str(k) for k, _ in pairs], [v for _, v in pairs]
        elif levels is None and probability:
            levels = PROBABILITIES
        elif levels is None:
            vmax = nice_round_up(top) if top > 0 else 1.0
            hi = np.floor(np.log10(vmax) + 1e-9)
            levels = 10.0 ** np.arange(hi - 3, hi + 1)
            if resolved is not None and levels[0] < resolved <= top:
                levels = np.concatenate(([resolved], levels[levels > resolved * (1.0 + 1e-9)]))
        lv = np.unique(np.asarray(levels, dtype=np.float64))
        if lv.size == 0 or lv.size != len(levels):
            raise ValueError("levels must be one or more different values")
        self.levels, self.names, self.units, self.probability = lv, names, units, probability
        if cmap is None:
            cmap = "YlOrRd" if probability else "viridis_r"
        n = lv.size
        c = plt.get_cmap(cmap)
        self.colours = [to_hex(c(v)) for v in (np.linspace(0.0, 1.0, n) if n > 1 else [0.5])]

    def number(self, v: float) -> str:
        return _percent(v) if self.probability else f"{v:g}"

    @property
    def bands(self) -> list[tuple[float, float]]:
        return list(zip(self.levels, [*self.levels[1:], np.inf]))

    @property
    def labels(self) -> list[str]:
        u = "" if self.probability or not self.units else f" {self.units}"
        out = [f"{self.number(lo)} – {self.number(hi)}{u}" if np.isfinite(hi) else f"≥ {self.number(lo)}{u}"
               for lo, hi in self.bands]
        if self.names is not None:
            out = [f"{n} ({o})" for n, o in zip(self.names, out)]
        return out


def contour_ends(levels) -> np.ndarray:
    """The lower ends for contouring: the numbers just below levels.  A value
    equal to a level is in its class, but matplotlib and contourpy put it in
    the one below; a probability is often equal to one."""
    return np.nextafter(np.asarray(levels, dtype=np.float64), -np.inf)


def _is_probability(da: xa.DataArray) -> bool:
    return da.name == PROBABILITY


def _units(da: xa.DataArray) -> str:
    u = da.attrs.get("units", "")
    return u.replace("**2", "²").replace("^2", "²").replace("**3", "³").replace("^3", "³")


def _classes(da, levels, cmap) -> Classes:
    if not isinstance(levels, Classes):
        top = float(np.nanmax(da.values)) if np.isfinite(da.values).any() else 0.0
        resolved = da.attrs.get("resolved_load")                  # (text, in a GeoTIFF)
        resolved = None if resolved is None or _is_probability(da) else float(resolved)
        levels = Classes(levels, cmap, top, _units(da), _is_probability(da), resolved)
        warn_unresolved(levels.levels[0], resolved, levels.units)
    return levels


class UnresolvedLevelWarning(AshDisperseWarning):
    """A map or a file shows loads below the one that the result was resolved
    for (``resolve_load``'s min_load)."""


def warn_unresolved(lowest: float, resolved: float | None, units: str, what: str = "the lowest level") -> None:
    """Warn if lowest is below the load (resolved, if known) that
    resolve_load resolved."""
    if resolved is not None and lowest < resolved * (1.0 - 1e-9):
        warn(f"{what}, {lowest:g} {units}, is below {resolved:g} {units}, which the result was resolved for "
             "(resolve_load's min_load): contours below that may be wrong, and can be of ash that wraps around "
             "a grain class's domain.  To map them, solve with a smaller min_load.", UnresolvedLevelWarning)


# ----------------------------------------------------------------------
# what is drawn under and over the field

@lru_cache(maxsize=1)
def _land():
    """Natural Earth's land polygons, in degrees, and their bounds."""
    import shapely

    with resources.files("ashdisperse").joinpath("data/land_10m.npz").open("rb") as f, np.load(f) as d:
        xy = np.cumsum(d["steps"], axis=0) * 1e-4
        p = shapely.from_ragged_array(shapely.GeometryType.POLYGON, xy, (d["rings"], d["polygons"]))
    return p, shapely.bounds(p)


def land(crs, view, file=None) -> gpd.GeoSeries:
    """The land in view = (xmin, xmax, ymin, ymax) of crs, in crs: Natural
    Earth's, or the polygons of file."""
    import geopandas as gpd
    import shapely

    boxes = lonlat_boxes(crs, view)
    parts = []
    for k, (w, s, e, n) in boxes:
        if file is None:
            polys, b = _land()
            g = polys[(b[:, 0] <= e) & (b[:, 2] >= w) & (b[:, 1] <= n) & (b[:, 3] >= s)]
        else:
            g = _read_layer(file, bbox=(w, s, e, n)).to_crs(4326).geometry.values
        g = shapely.clip_by_rect(g, w, s, e, n)
        g = gpd.GeoSeries(g[~shapely.is_empty(g)], crs=4326).to_crs(crs)
        parts.append(g.translate(xoff=k * period(crs)).values if k else g.values)
    g = np.concatenate(parts)
    if len(boxes) > 1 and g.size:        # no coast along 180, where the polygons are cut
        tiny = 1e-5 if crs_is_degrees(crs) else 1.0
        g = shapely.get_parts(shapely.union_all(shapely.make_valid(g), grid_size=tiny))
        g = g[shapely.get_dimensions(g) == 2]
    return gpd.GeoSeries(g, crs=crs)


def _read_layer(layer, bbox=None) -> gpd.GeoDataFrame:
    """A GeoDataFrame, or the file of one (the part in bbox, degrees)."""
    import geopandas as gpd
    from shapely.geometry import box

    if isinstance(layer, gpd.GeoSeries):
        layer = layer.to_frame("geometry")
    if not isinstance(layer, gpd.GeoDataFrame):
        mask = None if bbox is None else gpd.GeoSeries([box(*bbox)], crs=4326)
        layer = gpd.read_file(layer, bbox=mask)
    if layer.crs is None:
        raise ValueError("a map layer has no coordinate reference system")
    return layer


def add_tiles(ax: Axes, crs, source=_TOPO) -> bool:
    """Map tiles under the axes: source is a contextily provider or its name
    ("OpenTopoMap", "CartoDB.Positron", "Esri.WorldShadedRelief").  False,
    with a warning, if they cannot be fetched."""
    try:
        import contextily as ctx

        if isinstance(source, str) and "://" not in source:
            source = ctx.providers.query_name(source)
        view = (*ax.get_xlim(), *ax.get_ylim())
        boxes = lonlat_boxes(crs, view)
        wide = sum(e - w for _, (w, _, e, _) in boxes)
        tall = boxes[0][1][3] - boxes[0][1][1]
        zoom = int(np.ceil(np.log2(720.0 / max(wide, tall))))
        zoom = min(zoom, source.get("max_zoom", zoom) if hasattr(source, "get") else zoom)
        for k, box in boxes:                  # either side of 180 by itself
            image, extent = ctx.bounds2img(*box, zoom=zoom, source=source, ll=True)
            image, extent = ctx.warp_tiles(image, extent, t_crs=crs)
            dx = k * period(crs) if k else 0.0
            ax.imshow(image, extent=(extent[0] + dx, extent[1] + dx, *extent[2:]), zorder=0, aspect=ax.get_aspect(),
                      interpolation="bilinear")
        ax.set_xlim(*view[:2])
        ax.set_ylim(*view[2:])
        credit = source.get("attribution", "") if hasattr(source, "get") else ""
        # up the side of the map, clear of the scale bar
        ax.text(1.004, 0.0, credit, transform=ax.transAxes, rotation=90, ha="left", va="bottom", fontsize=4,
                color="0.35")
        return True
    except Exception as exc:     # network, tile server, missing package
        warn(f"the map tiles were not added: {exc}")
        return False


_OVERLAY = dict(facecolor="none", edgecolor="0.2", linewidth=0.7)


def _overlays(overlays) -> list[tuple[gpd.GeoDataFrame, dict, str | None]]:
    """(layer, style, column of its labels) of each of overlays."""
    if overlays is None:
        return []
    if not isinstance(overlays, (list, tuple)) or (isinstance(overlays, tuple) and isinstance(overlays[-1], dict)):
        overlays = [overlays]
    out = []
    for item in overlays:
        layer, style = item if isinstance(item, tuple) else (item, {})
        style = dict(style)
        labels = style.pop("labels", None)
        g = _read_layer(layer)
        if labels is not None and labels not in g.columns:
            raise ValueError(f"an overlay has no column {labels!r} to label it by; it has "
                             f"{[c for c in g.columns if c != g.geometry.name]}")
        out.append((g, style, labels))
    return out


def _draw_layer(ax, g, style):
    kind = set(g.geom_type)
    if kind <= {"Point", "MultiPoint"}:
        style = {"color": "0.1", "markersize": 8, **style}
    elif kind <= {"LineString", "MultiLineString", "LinearRing"}:
        style = {"color": _OVERLAY["edgecolor"], "linewidth": _OVERLAY["linewidth"], **style}
    else:
        style = {**_OVERLAY, **style}
    g.plot(ax=ax, aspect=None, **{"zorder": 4, **style})


def _places(places) -> list[tuple[str, float, float]]:
    """(name, latitude, longitude) of each place: places is a dict
    {name: (latitude, longitude)}, or a layer of points with a column
    "name"."""
    if places is None:
        return []
    if isinstance(places, Mapping):
        return [(str(k), float(lat), float(lon)) for k, (lat, lon) in places.items()]
    g = _read_layer(places)
    col = next((c for c in g.columns if str(c).lower() == "name"), None)
    if col is None:
        raise ValueError('places needs a column "name"')
    g = g.to_crs(4326)
    return [(str(n), p.y, p.x) for n, p in zip(g[col], g.geometry)]


def _halo():
    from matplotlib.patheffects import withStroke

    return [withStroke(linewidth=1.8, foreground="white", alpha=0.85)]


def _label_points(ax, points, taken) -> None:
    """A dot and a name at each of points [(name, x, y)] in the axes, on the
    side of the dot where it overlaps least with what is there already."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    points = [p for p in points if x0 <= p[1] <= x1 and y0 <= p[2] <= y1]
    if not points:
        return
    r = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(r)
    ax.plot([p[1] for p in points], [p[2] for p in points], "o", ms=2.6, mfc="k", mec="w", mew=0.4, zorder=6)
    dots = [ax.transData.transform((x, y)) for _, x, y in points]
    sides = [(4, 0, "left", "center"), (-4, 0, "right", "center"), (0, 4, "center", "bottom"),
             (0, -4, "center", "top"), (3, 3, "left", "bottom"), (-3, 3, "right", "bottom"),
             (3, -3, "left", "top"), (-3, -3, "right", "top")]
    for i, (name, x, y) in enumerate(points):
        best = None
        for dx, dy, ha, va in sides:
            t = ax.annotate(name, (x, y), (dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=6.5,
                            zorder=7, path_effects=_halo(), annotation_clip=True)
            b = t.get_window_extent(r)
            cost = sum(_overlap(b, o) for o in taken) + b.width * b.height - _overlap(b, frame)
            cost += 20.0 * sum(b.x0 - 2 <= u <= b.x1 + 2 and b.y0 - 2 <= v <= b.y1 + 2
                               for j, (u, v) in enumerate(dots) if j != i)
            if best is None or cost < best[0] - 1e-9:
                if best is not None:
                    best[1].remove()
                best = (cost, t, b)
            else:
                t.remove()
            if best[0] <= 0.0:
                break
        taken.append(best[2])


def _overlap(a, b) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


# ----------------------------------------------------------------------
# axes

def _metres_per_unit(crs, view) -> float:
    """Metres on the ground per unit of x in the middle of view."""
    from pyproj import Geod

    xm, ym = 0.5 * (view[0] + view[1]), 0.5 * (view[2] + view[3])
    d = 0.05 * (view[1] - view[0])
    lon, lat = transform(crs, 4326, [xm - d, xm + d], [ym, ym])
    return Geod(ellps="WGS84").inv(lon[0], lat[0], lon[1], lat[1])[2] / (2.0 * d)


def km_axes(ax: Axes, x0: float, y0: float, nbins: int = 6) -> None:
    """Axes in metres with ticks at round distances from the vent (x0, y0),
    labelled in km; call after the limits are set."""
    loc = ticker.MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10])
    for axis, lim, c in ((ax.xaxis, ax.get_xlim(), x0), (ax.yaxis, ax.get_ylim(), y0)):
        t = loc.tick_values(lim[0] - c, lim[1] - c)
        t = t[(t >= lim[0] - c) & (t <= lim[1] - c)]
        axis.set_major_locator(ticker.FixedLocator(t + c))
        axis.set_major_formatter(ticker.FuncFormatter(lambda v, _, c=c: f"{round((v - c) / 1e3, 6):g}"))
    ax.set_xlabel("km east of the vent")
    ax.set_ylabel("km north of the vent")


def _degrees(v: float, plus: str, minus: str) -> str:
    v = round(v, 6)
    return f"{abs(v):g}°{'' if v in (0.0, -180.0, 180.0) else plus if v > 0 else minus}"


def lonlat_axes(ax: Axes, crs, nbins: int = 5) -> None:
    """Ticks at round longitudes along the bottom of the axes and latitudes
    up the left side; call after the limits are set."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    s = np.linspace(0.0, 1.0, 201)
    lon, _ = transform(crs, 4326, x0 + s * (x1 - x0), np.full(s.size, y0))
    _, lat = transform(crs, 4326, np.full(s.size, x0), y0 + s * (y1 - y0))
    lon = np.unwrap(np.asarray(lon), period=360.0)
    loc = ticker.MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10])
    for axis, deg, lo, hi, ends in ((ax.xaxis, lon, x0, x1, "EW"), (ax.yaxis, np.asarray(lat), y0, y1, "NS")):
        t = loc.tick_values(deg[0], deg[-1])
        t = t[(t >= deg[0]) & (t <= deg[-1])]
        axis.set_major_locator(ticker.FixedLocator(np.interp(t, deg, lo + s * (hi - lo))))
        axis.set_major_formatter(ticker.FixedFormatter(
            [_degrees((v + 180.0) % 360.0 - 180.0 if ends == "EW" else v, *ends) for v in t]))
    ax.set_xlabel("")
    ax.set_ylabel("")


def add_scale_bar(ax: Axes, crs, loc: str = "lower right"):
    """A scale bar of a round length, at most a quarter of the axes' width."""
    from matplotlib.font_manager import FontProperties
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    scale = _metres_per_unit(crs, (x0, x1, y0, y1))
    target = 0.25 * (x1 - x0) * scale
    mag = 10 ** np.floor(np.log10(target))
    length = max(m for m in (1, 2, 5, 10) if m * mag <= target) * mag
    label = f"{length / 1e3:g} km" if length >= 1e3 else f"{length:g} m"
    bar = AnchoredSizeBar(ax.transData, length / scale, label, loc, pad=0.4, borderpad=0.5, sep=2, frameon=True,
                          size_vertical=0.006 * (y1 - y0), fill_bar=True, fontproperties=FontProperties(size=7))
    bar.patch.set(alpha=0.8, linewidth=0)
    bar.set_zorder(8)
    ax.add_artist(bar)
    return bar


def add_north_arrow(ax: Axes, crs) -> None:
    """An arrow to true north at the middle of the map (in UTM it differs
    from grid north)."""
    xm, ym = np.mean(ax.get_xlim()), np.mean(ax.get_ylim())
    lon, lat = transform(crs, 4326, xm, ym)
    x, y = transform(4326, crs, lon, lat + 0.01, near=xm)
    ang = np.arctan2((x - xm) * np.cos(np.radians(lat)) if crs_is_degrees(crs) else x - xm, y - ym)
    d = np.array([np.sin(ang), np.cos(ang)])

    def at(points):                      # points from the top right corner
        return ax.transAxes + ScaledTranslation(points[0] / 72, points[1] / 72, ax.figure.dpi_scale_trans)

    mid = np.array([-13.0, -15.0])
    ax.annotate("", xy=(1, 1), xycoords=at(mid + 10 * d), xytext=(1, 1), textcoords=at(mid - 10 * d),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.0, shrinkA=0, shrinkB=0), zorder=8)
    ax.text(1, 1, "N", transform=at(mid - 15 * d), ha="center", va="center", fontsize=8, zorder=8,
            path_effects=_halo())


def crs_is_degrees(crs) -> bool:
    from pyproj import CRS

    return CRS.from_user_input(crs).is_geographic


# ----------------------------------------------------------------------
# the map

def view_of(fields, lowest: float, vent=None, pad: float = 0.06, narrowest: float = 0.6):
    """(xmin, xmax, ymin, ymax) that holds every one of fields where it is at
    least lowest, and the vent, with a margin; its sides are at least
    narrowest times each other.  Where the data end before the field does,
    so does the view."""
    xs, ys = [], []
    ends = [-np.inf, np.inf, -np.inf, np.inf]
    for da in fields:
        mask = da.values >= lowest
        if mask.any():
            x, y = da.x.values[mask.any(axis=0)], da.y.values[mask.any(axis=1)]
            xs += [x[0], x[-1]]
            ys += [y[0], y[-1]]
            for i, (cut, v) in enumerate(((mask[:, 0], da.x.values[0]), (mask[:, -1], da.x.values[-1]),
                                          (mask[0], da.y.values[0]), (mask[-1], da.y.values[-1]))):
                if cut.any():
                    ends[i] = float(v)
    if not xs:
        da = fields[0]
        xs, ys = [da.x.values[0], da.x.values[-1]], [da.y.values[0], da.y.values[-1]]
    if vent is not None:
        xs.append(vent[0])
        ys.append(vent[1])
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    big = max(w, h)
    xm, ym = 0.5 * (max(xs) + min(xs)), 0.5 * (max(ys) + min(ys))
    w, h = (max(v, narrowest * big) + 2 * pad * big for v in (w, h))
    return max(xm - w / 2, ends[0]), min(xm + w / 2, ends[1]), max(ym - h / 2, ends[2]), min(ym + h / 2, ends[3])


def _bounds_view(bounds, crs, near: float):
    """The view of crs that holds bounds: (west, south, east, north) in
    degrees, or a map layer; around near, where x jumps."""
    from pyproj import Transformer

    if not (isinstance(bounds, (tuple, list, np.ndarray)) and len(bounds) == 4):
        g = _read_layer(bounds)
        w, s, e, n = field_to_crs(g, crs, near).total_bounds
        return w, e, s, n
    p = period(crs)
    if p is None:
        w, s, e, n = Transformer.from_crs(4326, crs, always_xy=True).transform_bounds(*bounds, densify_pts=41)
        return w, e, s, n
    w, s, e, n = bounds
    across = (e - w) % 360.0 or 360.0
    (w, _), (s, n) = transform(4326, crs, [w, w], [s, n])
    w = float(w + p * np.round((near - w - 0.5 * across * p / 360.0) / p))       # its middle nearest to near
    return w, w + across * p / 360.0, s, n


def decorate(ax: Axes, crs, view, vent=None, background="land", land_file=None, overlays=(), places=(),
             axes: str = "lonlat", scalebar: bool = True, north_arrow: bool = False, nbins: int = 5) -> None:
    """Everything of a map but the field: the view, what lies under and over
    it, and the axes."""
    from matplotlib.transforms import Bbox

    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    degrees = crs_is_degrees(crs)
    ax.set_aspect(1.0 / np.cos(np.radians(0.5 * (view[2] + view[3]))) if degrees else "equal")
    if background == "land":
        g = land(crs, view, land_file)
        ax.set_facecolor(_SEA)
        if len(g):
            g.plot(ax=ax, aspect=None, facecolor=_LAND, edgecolor="none", zorder=0.5)
            g.boundary.plot(ax=ax, aspect=None, color=_COAST, linewidth=0.4, zorder=3)
    elif background is not None:
        add_tiles(ax, crs, _TOPO if background == "topo" else background)
    for g, style, labels in overlays:
        g = layer_to_crs(g, crs, view)
        _draw_layer(ax, g, style)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])

    if axes == "km":
        if vent is None or degrees:
            raise ValueError('axes="km" needs data in metres (UTM) with a known vent')
        km_axes(ax, *vent, nbins=nbins)
    elif axes == "lonlat":
        lonlat_axes(ax, crs, nbins=nbins)
    elif axes is None:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
    else:
        raise ValueError(f'axes must be "lonlat", "km" or None, not {axes!r}')
    if vent is not None:
        ax.plot(*vent, "^", ms=5.5, mfc="k", mec="w", mew=0.5, zorder=6)
    bar = add_scale_bar(ax, crs) if scalebar else None
    if north_arrow:
        add_north_arrow(ax, crs)

    labels = [(layer_to_crs(g, crs, view), c) for g, _, c in overlays if c is not None]
    if not labels and not places:
        return
    # the labels go round what is there already, so it has to be in its final place
    ax.figure.draw_without_rendering()
    r = ax.figure.canvas.get_renderer()
    taken = [] if bar is None else [bar.get_window_extent(r)]
    if vent is not None:
        x, y = ax.transData.transform(vent)
        k = ax.figure.dpi / 72
        taken.append(Bbox([[x - 4 * k, y - 4 * k], [x + 4 * k, y + 4 * k]]))
    if places:
        x, y = transform(4326, crs, [p[2] for p in places], [p[1] for p in places], near=0.5 * (view[0] + view[1]))
        _label_points(ax, [(p[0], a, b) for p, a, b in zip(places, x, y)], taken)
    for g, column in labels:
        g = g.clip((view[0], view[2], view[1], view[3]))
        g = g[~g.index.duplicated()]             # once, for a layer that crosses 180
        frame = ax.get_window_extent(r).padded(-3.0)
        for name, p in zip(g[column], g.representative_point()):
            t = ax.text(p.x, p.y, str(name), ha="center", va="center", fontsize=6, style="italic", color="0.2",
                        zorder=5, path_effects=_halo(), clip_on=True)
            b = t.get_window_extent(r)           # moved, if need be, to be inside the map
            x, y = ax.transData.transform((p.x, p.y))
            x += max(frame.x0 - b.x0, 0.0) + min(frame.x1 - b.x1, 0.0)
            y += max(frame.y0 - b.y0, 0.0) + min(frame.y1 - b.y1, 0.0)
            t.set_position(ax.transData.inverted().transform((x, y)))


def _key(fig, axs, classes: Classes, label: str | None):
    """The key to the classes: a legend if they have names, or there are one
    or two; otherwise a colour bar."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    lv, colours = classes.levels, classes.colours
    if classes.names is not None or lv.size < 3:
        handles = [Patch(facecolor=c, edgecolor="0.3", linewidth=0.4) for c in colours]
        last = np.asarray(axs).flat[np.asarray(axs).shape[-1] - 1]
        return last.legend(handles[::-1], classes.labels[::-1], title=label, loc="upper left",
                           bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=False, alignment="left")
    if classes.probability and lv[-1] < 1.0:
        edges, cm, extend = [*lv, 1.0], ListedColormap(colours), "neither"
    else:
        edges, cm, extend = lv, ListedColormap(colours[:-1]), "max"
        cm.set_over(colours[-1])
    cbar = fig.colorbar(ScalarMappable(BoundaryNorm(edges, len(edges) - 1), cm), ax=axs, extend=extend,
                        spacing="uniform", shrink=0.8 if np.size(axs) == 1 else 0.6, aspect=22, pad=0.02,
                        label=label)
    cbar.set_ticks(edges, labels=[classes.number(v) for v in edges])
    cbar.ax.tick_params(length=0)
    return cbar


def plot_map(data, levels=None, *, cmap=None, background="land", land=None, overlays=None, places=None,
             bounds=None, vent=None, probability: bool | None = None, axes: str | None = "lonlat",
             scalebar: bool = True, north_arrow: bool | None = None,
             letters: bool = True, label: str | None = None, title: str | None = None,
             panel_titles: Sequence[str] | None = None, alpha: float | None = None, width: float = 7.0,
             ncols: int | None = None, ax: Axes | None = None, show: bool = True, save: str | None = None,
             dpi: int = 300) -> tuple[Figure, Axes | np.ndarray]:
    """A map of a field in classes, over the coast: one map, or a panel for
    each level of an exceedance probability.

    Args:
        data: a field on a grid: ``result.field()``, ``ras.ash_load[k]`` of a
            raster, ``ad.exceedance(...)``, ``ad.load_at_probability(...)``,
            or the name of a GeoTIFF, whose bands are the panels.
        levels: the lower ends of the classes: a list, or a dict of names
            ({"Disturbing": 1.4, ...}), which the key then shows. Default:
            for a probability, PROBABILITIES; otherwise the decades below
            the largest value.
        cmap: the matplotlib colour map that the classes' colours are from;
            default "YlOrRd" for a probability, and otherwise "viridis_r".
        background: "land" (the coast; needs no network), "topo"
            (OpenTopoMap), another contextily provider's name (such as
            "CartoDB.Positron"), or None.
        land: a file of land polygons to use for "land", for a finer coast
            than Natural Earth's 1:10m (GSHHG, say).
        overlays: map layers drawn over the field, in any coordinate system:
            a file or a GeoDataFrame, or a list of them. For a style, give
            (layer, dict) with geopandas' plot keywords, and ``labels``, the
            column of names to write on it.
        places: names to mark: a dict {name: (latitude, longitude)}, or a
            layer of points with a column "name".
        bounds: what the map shows: (west, south, east, north) in degrees, or
            a map layer. Default: where the field reaches the lowest level,
            and the vent.
        vent, probability: the vent (latitude, longitude), and whether the
            values are probabilities, for data that do not say, such as
            GeoTIFFs that AshDisperse did not write.
        axes: "lonlat", "km" (from the vent; data in UTM), or None.
        scalebar, north_arrow: whether to draw them (default for the arrow:
            only if north is more than 2 degrees from the top).
        letters: put (a), (b), ... on the panels.
        label, title, panel_titles: the key's title, the figure's, and the
            panels'.
        alpha: the field's opacity; default 1, or 0.7 over map tiles.
        width: the figure's width (inches); its height follows from the map.
        ncols: the panels in a row.
        ax: draw into these axes (a single map).
        show: call plt.show.
        save: the file to write (.pdf and .svg are vector graphics), at dpi.

    Returns:
        the figure and its axes (an array [row, column] if there are panels)
    """
    da = as_map(data, probability, vent)
    panels = _panels(da)
    if ax is not None and len(panels) > 1:
        raise ValueError("ax takes a single map, and the data have several panels")
    if panel_titles is not None and len(panel_titles) != len(panels):
        raise ValueError(f"panel_titles must have {len(panels)} titles")
    classes = _classes(da, levels, cmap)
    crs, at = da.rio.crs, vent_xy(da)
    fields = [p for p, _ in panels]
    view = view_of(fields, classes.levels[0], at) if bounds is None else _bounds_view(bounds, crs, float(da.x.mean()))
    if alpha is None:
        alpha = 1.0 if background in (None, "land") else 0.7
    if label is None:
        label = "Probability" if classes.probability else da.attrs.get("long_name", da.name)
        label = None if not isinstance(label, str) else label[:1].upper() + label[1:]
        if label and classes.units and classes.names is None:
            label += f" ({classes.units})"
    if north_arrow is None:
        north_arrow = abs(_convergence(crs, view)) > 2.0
    over, names = _overlays(overlays), _places(places)

    n = len(panels)
    ncols = min(ncols or int(np.ceil(np.sqrt(n))), n)
    nrows = int(np.ceil(n / ncols))
    with plt.rc_context(STYLE):
        if ax is None:
            tall = (view[3] - view[2]) / (view[1] - view[0])
            if crs_is_degrees(crs):
                tall /= np.cos(np.radians(0.5 * (view[2] + view[3])))
            # inches: the key and the labels on the left; a panel's title and ticks
            side, row = 2.4 if classes.names is not None else 1.4, 0.35
            w = (width - side) / ncols
            w = min(w, (9.5 - row * nrows) / (nrows * tall))
            fig, axs = plt.subplots(nrows, ncols, squeeze=False, layout="compressed", sharex=True, sharey=True,
                                    figsize=(w * ncols + side, w * tall * nrows + row * nrows))
        else:
            fig, axs = ax.figure, np.array([[ax]])
        used = list(axs.flat)[:n]
        for a in list(axs.flat)[n:]:
            a.axis("off")
        for a, (p, name) in zip(used, panels):
            v = np.ma.masked_invalid(p.values)
            if (v >= classes.levels[0]).any():
                cs = a.contourf(p.x.values, p.y.values, v, levels=[*contour_ends(classes.levels), np.finfo(np.float64).max],
                                colors=classes.colours, alpha=alpha, zorder=2)
                if alpha == 1.0:
                    cs.set(edgecolor="face", linewidth=0.1)      # no white hairlines in a PDF
            else:
                unit = "" if classes.probability or not classes.units else f" {classes.units}"
                a.text(0.5, 0.97, f"below {classes.number(classes.levels[0])}{unit} everywhere", transform=a.transAxes,
                       ha="center", va="top", fontsize=7, color="0.35", style="italic", zorder=7, path_effects=_halo())
        for j, (a, (_, name)) in enumerate(zip(used, panels)):
            if panel_titles is not None:
                name = panel_titles[j]
            if name is not None and (n > 1 or title is None):
                a.set_title(f"({chr(97 + j)}) {name}" if letters and n > 1 else name, loc="left" if n > 1 else "center")
        if title is not None:
            fig.suptitle(title) if n > 1 else used[0].set_title(title)
        _key(fig, axs, classes, label)
        for j, a in enumerate(used):
            # a layer's own labels are on the first panel only
            layers = over if j == 0 else [(g, style, None) for g, style, _ in over]
            decorate(a, crs, view, at, background, land, layers, names, axes, scalebar=scalebar and j == 0,
                     north_arrow=north_arrow and j == 0, nbins=5 if ncols < 3 else 3)
            if j + ncols < n:
                a.tick_params(labelbottom=False)
                a.set_xlabel("")
            else:
                a.tick_params(labelbottom=True)
            if j % ncols:
                a.tick_params(labelleft=False)
                a.set_ylabel("")
        if n > 1:
            _fit_titles(fig, used)
        if save:
            fig.savefig(save, dpi=dpi)
    if show:
        plt.show()
    return fig, (axs if da.ndim == 3 else used[0])


def _fit_titles(fig, axs) -> None:
    """Smaller panel titles, if they are wider than the panels."""
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    titles = [a.title if a.get_title() else a._left_title for a in axs]
    over = max(t.get_window_extent(r).width / a.get_window_extent(r).width for t, a in zip(titles, axs))
    if over > 0.98:
        for t in titles:
            t.set_fontsize(max(t.get_fontsize() * 0.98 / over, 5.0))


def _convergence(crs, view) -> float:
    """Degrees from the top of the map to true north, in its middle."""
    xm, ym = 0.5 * (view[0] + view[1]), 0.5 * (view[2] + view[3])
    lon, lat = transform(crs, 4326, xm, ym)
    x, y = transform(4326, crs, lon, lat + 0.01, near=xm)
    return float(np.degrees(np.arctan2(x - xm, y - ym)))


# ----------------------------------------------------------------------
# GIS files

def polygons(da: xa.DataArray, levels) -> gpd.GeoDataFrame:
    """The classes of a single map as (multi)polygons: a row for each that
    occurs, with lower and upper (inf for the last)."""
    import geopandas as gpd
    from contourpy import FillType, contour_generator
    from shapely.geometry import MultiPolygon, Polygon

    lv = np.asarray(sorted(levels), dtype=np.float64)
    gen = contour_generator(da.x.values, da.y.values, np.ma.masked_invalid(da.values), fill_type=FillType.OuterOffset)
    rows = []
    ends = [*contour_ends(lv), np.finfo(np.float64).max]
    for i, (lo, hi) in enumerate(zip(lv, [*lv[1:], np.inf])):
        points, offsets = gen.filled(ends[i], ends[i + 1])
        polys = []
        for pts, off in zip(points, offsets):
            rings = [pts[a:b] for a, b in zip(off[:-1], off[1:])]
            if len(rings[0]) >= 4:
                polys.append(Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4]))
        if polys:
            rows.append(dict(lower=float(lo), upper=float(hi), geometry=MultiPolygon(polys)))
    return gpd.GeoDataFrame(rows, columns=["lower", "upper", "geometry"], geometry="geometry", crs=da.rio.crs)


def _replaces(filename) -> None:
    if os.path.isfile(filename):
        warn(f"{filename} exists and is replaced")


def write_geotiff(filename, data, levels=None, *, cmap=None, crs=None, vent=None, probability: bool | None = None,
                  style: bool = True, compress: str = "LZW") -> str:
    """Write a field to a GeoTIFF (north up): a band for each panel that
    ``plot_map`` would draw.

    With ``style``, the classes and colours that ``plot_map`` gives it with
    the same levels and cmap are written next to it, to a .qml file of the
    same name, and QGIS uses them when it opens the GeoTIFF. The values in
    the GeoTIFF are the field's own.

    Args:
        filename: the file, ending in .tif
        data, levels, cmap, vent, probability: as for ``plot_map``
        crs: reproject (bilinearly) to this coordinate reference system, such
            as "EPSG:4326"; default the data's own
        compress: GDAL's compression

    Returns:
        filename
    """
    da = as_map(data, probability, vent)
    at = vent_xy(da)
    classes = _classes(da, levels, cmap)
    panels = _panels(da)
    tags = {k: v for k, v in da.attrs.items() if k in ("units", "latitude", "longitude", "source_name", "members",
                                                  "resolved_load")}
    tags["quantity"] = str(da.name)
    if at is not None:
        lon, lat = transform(da.rio.crs, 4326, *at)
        tags.update(latitude=float(lat), longitude=float((lon + 180.0) % 360.0 - 180.0))
    names = [n for _, n in panels]
    if da.ndim == 3:
        dim = da.dims[0]
        if "level" in da.coords:
            tags["levels"] = " ".join(repr(float(v)) for v in np.atleast_1d(da.level.values))
        if "level_name" in da.coords:
            names = [str(v) for v in da.level_name.values]
        da = da.drop_vars([c for c in da.coords if c not in ("x", "y", "spatial_ref")]).rename({dim: "band"})
        tags["long_name"] = tuple(names)
    else:
        tags["long_name"] = da.attrs.get("long_name", str(da.name))
        da = da.drop_vars([c for c in da.coords if c not in ("x", "y", "spatial_ref")])
    da = da.sortby("y", ascending=False)
    if crs is not None:
        da = raster_to_crs(da, crs, vent=at)
    da.attrs = tags
    da = da.rio.write_nodata(np.nan)
    _replaces(filename)
    da.rio.to_raster(filename, compress=compress)
    if style:
        write_raster_style(filename, classes)
    return os.fspath(filename)


def write_raster_style(filename, classes: Classes) -> None:
    """The QGIS style of a GeoTIFF, in the .qml file of the same name."""
    from . import qgis

    with open(os.path.splitext(os.fspath(filename))[0] + ".qml", "w", encoding="utf-8") as f:
        f.write(qgis.raster_style(classes))


def write_geopackage(filename, data, levels=None, *, cmap=None, crs=None, vent=None,
                     probability: bool | None = None) -> str:
    """Write the classes of a field to a GeoPackage, as polygons: a layer for
    each panel that ``plot_map`` would draw, and a layer "vent".

    Each polygon has the columns ``lower``, ``upper`` (empty for the last
    class) and ``label``. The file holds the QGIS style of each layer, so
    they open in the colours of ``plot_map``.

    Args:
        filename: the file, ending in .gpkg; replaced if it exists
        data, levels, cmap, vent, probability: as for ``plot_map``
        crs: the coordinate reference system; default the data's own

    Returns:
        filename
    """
    import geopandas as gpd
    from shapely.geometry import Point

    from . import qgis

    da = as_map(data, probability, vent)
    classes = _classes(da, levels, cmap)
    label_of = dict(zip(classes.levels, classes.labels))
    at = vent_xy(da)
    if crs is not None:
        near = transform(da.rio.crs, crs, *(at or (float(da.x.mean()), float(da.y.mean()))))[0]
    layers = {}
    for p, name in _panels(da):
        if "level_name" in p.coords:
            name = str(p.level_name.item())
        name = name or str(da.name or "map")
        g = polygons(p, classes.levels)
        if g.empty:
            warn(f"{filename}: {name} nowhere reaches the lowest level, and has no layer")
            continue
        g.insert(2, "label", [label_of[v] for v in g.lower])
        g["upper"] = g["upper"].where(np.isfinite(g["upper"]))
        layers[name] = g if crs is None else field_to_crs(g, crs, near)
    if not layers:
        raise ValueError(f"the field nowhere reaches the lowest level, {classes.levels[0]:g}")
    _replaces(filename)
    if os.path.isfile(filename):
        os.remove(filename)
    for name, g in layers.items():
        g.to_file(filename, layer=name, driver="GPKG")
    if at is not None:
        point = Point(*(at if crs is None else transform(da.rio.crs, crs, *at)))
        v = gpd.GeoDataFrame({"name": [str(da.attrs.get("source_name", "") or "vent")]}, geometry=[point],
                             crs=da.rio.crs if crs is None else crs)
        v.to_file(filename, layer="vent", driver="GPKG")
    styles = {name: qgis.polygon_style(classes) for name in layers}
    if at is not None:
        styles["vent"] = qgis.vent_style()
    qgis.add_styles(filename, styles)
    return os.fspath(filename)
