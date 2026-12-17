"""GIS output of a result: filled-contour polygons, GeoTIFF rasters and a
folium web map, all built on the exact fields of ashdisperse.core.fields."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np

from .. import maps
from ..reproject import field_to_crs, raster_to_crs, transform
from ..warn import warn
from . import fields

if TYPE_CHECKING:
    import folium
    import geopandas as gpd

    from .results import AshDisperseResult


def contours(
    result: AshDisperseResult,
    levels: Sequence[float],
    quantity: str = "ash_load",
    grain: int | Sequence[int] | None = None,
    z: float | None = None,
    resolution: float | None = None,
    extent=None,
    crs=None,
) -> gpd.GeoDataFrame:
    """See AshDisperseResult.contours."""
    if len(levels) == 0:
        raise ValueError("levels is empty")
    if isinstance(levels, Mapping):
        levels = list(levels.values())
    q = fields.quantity(quantity)
    da = fields.field(result, quantity, grain, z, resolution=resolution, extent=extent, threshold=min(levels))
    maps.warn_unresolved(min(levels), fields.resolved_level(result, q), q.units)
    g = maps.polygons(da, levels)
    g.attrs.update(quantity=q.name, units=q.units, grain_classes=da.attrs["grain_classes"])
    if crs is None:
        return g
    g_attrs = g.attrs
    g = field_to_crs(g, crs, transform(result.crs, crs, *result.vent_xy)[0])
    g.attrs.update(g_attrs)
    return g


def to_geotiff(
    result: AshDisperseResult,
    filename: str,
    quantity: str = "ash_load",
    grain: int | Sequence[int] | None = None,
    z: float | None = None,
    resolution: float | None = None,
    extent=None,
    threshold: float | None = None,
    nodata: float = np.nan,
    crs=None,
    compress: str = "LZW",
    levels: Sequence[float] | Mapping[str, float] | None = None,
    cmap=None,
) -> str:
    """See AshDisperseResult.to_geotiff."""
    da = fields.field(result, quantity, grain, z, resolution=resolution, extent=extent, threshold=threshold)
    q = fields.quantity(quantity)
    resolved = fields.resolved_level(result, q)
    if levels is not None:
        classes = maps.Classes(levels, cmap, 0.0, q.units)
        maps.warn_unresolved(classes.levels[0], resolved, q.units)
    elif threshold is not None:
        maps.warn_unresolved(threshold, resolved, q.units, "threshold")
    if threshold is not None:
        da = da.where(da >= threshold, nodata)
    da = da.rio.write_nodata(nodata).sortby("y", ascending=False)    # north-up
    if crs is not None:
        da = raster_to_crs(da, crs, nodata, result.vent_xy)
    if os.path.isfile(filename):
        warn(f"{filename} exists and is replaced")
    da.rio.to_raster(filename, compress=compress)
    if levels is not None:
        maps.write_raster_style(filename, classes)
    return filename


def to_geopackage(
    result: AshDisperseResult,
    filename: str,
    levels: Sequence[float] | Mapping[str, float] | None = None,
    quantity: str = "ash_load",
    grain: int | Sequence[int] | None = None,
    z: float | None = None,
    resolution: float | None = None,
    extent=None,
    crs=None,
    cmap=None,
) -> str:
    """See AshDisperseResult.to_geopackage."""
    q = fields.quantity(quantity)
    sel = fields.grains(result, grain)
    top = fields.peak(result, q, sel, [fields.z_index(result, q, z)])
    resolved = fields.resolved_level(result, q)
    classes = maps.Classes(levels, cmap, top, q.units, resolved=resolved)
    maps.warn_unresolved(classes.levels[0], resolved, q.units)
    da = fields.field(result, quantity, grain, z, resolution=resolution, extent=extent, threshold=classes.levels[0])
    da.attrs["source_name"] = result.params.source.name
    return maps.write_geopackage(filename, da, classes, crs=crs)


def webmap(
    result: AshDisperseResult,
    filename: str | None = None,
    quantity: str = "ash_load",
    grain: int | Sequence[int] | str | None = None,
    levels: Sequence[float] | None = None,
    cmap: str = "viridis",
    opacity: float = 0.6,
    resolution: float | None = None,
) -> folium.Map:
    """See AshDisperseResult.webmap."""
    import branca.colormap as bcm
    import folium
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    from ..mapping import BindColormap
    from .plotting import _levels, _range

    q = fields.quantity(quantity)
    if isinstance(grain, str):
        if grain != "each":
            raise ValueError("grain must be None, a class index, a list of them or 'each'")
        layers = [[g] for g in range(result.grain_classes)]
    else:
        layers = [fields.grains(result, grain)]

    p = result.params.source
    m = folium.Map(location=[p.latitude, p.longitude], zoom_start=8, control_scale=True,
                   tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
                   attr="Map data: © OpenStreetMap contributors, SRTM | style: © OpenTopoMap (CC-BY-SA)")
    folium.Marker([p.latitude, p.longitude], tooltip=p.name or "vent").add_to(m)
    mpl_cmap = colormaps[cmap]
    for sel in layers:
        top = fields.peak(result, q, sel, [None])
        if top <= 0:
            continue
        lv = _levels(*_range(top, None, None, True, fields.resolved_level(result, q)), None, True) if levels is None else np.asarray(
            sorted(levels.values() if isinstance(levels, Mapping) else levels))
        lv = lv[lv <= top] if (lv <= top).any() else lv[:1]
        try:
            g = contours(result, lv, quantity, sel, resolution=resolution, crs="EPSG:4326")
        except ValueError:
            continue
        if g.empty:
            continue
        colours = [to_hex(mpl_cmap(i / max(len(lv) - 1, 1))) for i in range(len(lv))]
        top_edge = max(float(lv[-1]) * 10, top)
        step = bcm.StepColormap(colours, index=list(lv) + [top_edge], vmin=float(lv[0]), vmax=top_edge)
        name = ("all grain classes" if len(sel) == result.grain_classes and len(layers) == 1 else
                ", ".join(f"{result.params.grains.diameter[j] * 1e6:.4g} µm" for j in sel))
        step.caption = f"{q.long_name} ({q.units}), {name}"
        g = g.assign(band=[f"{lo:.3g} – {hi:.3g}" if np.isfinite(hi) else f"≥ {lo:.3g}"
                           for lo, hi in zip(g.lower, g.upper)])
        colour_of = {lo: c for lo, c in zip(lv, colours)}
        layer = folium.GeoJson(
            g[["band", "lower", "geometry"]].to_json(),
            name=name,
            style_function=lambda f, cmap_=colour_of: dict(
                fillColor=cmap_.get(f["properties"]["lower"], "#000000"),
                color="black", weight=0.2, fillOpacity=opacity),
            tooltip=folium.GeoJsonTooltip(fields=["band"], aliases=[f"{q.long_name} ({q.units})"]),
        )
        m.add_child(layer)
        m.add_child(step)
        if len(layers) > 1:
            m.add_child(BindColormap(layer, step))
    folium.LayerControl().add_to(m)
    if filename is not None:
        m.save(filename)
    return m
