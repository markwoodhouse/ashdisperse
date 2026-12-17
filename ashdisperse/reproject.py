"""Changing coordinate reference system, for maps and files that may cross the
180 degree meridian.

In UTM nothing happens there.  Longitude, and x in web Mercator, jump from one
end of the world to the other: a deposit from Ruapehu (175.6 E) that reaches
170 W would be in two pieces at either end of a raster around the whole world.
Here they go on past 180 instead (170 W is 190), so that a field stays in one
piece next to its vent.  GIS programs, and web maps, take such coordinates.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xa

if TYPE_CHECKING:
    import geopandas as gpd


def transform(src, dst, x, y, near=None):
    """The points (x, y) of src in dst (always x, or longitude, first).  With
    near, an x of dst, they are within half way round the world of it."""
    from pyproj import Transformer

    x, y = Transformer.from_crs(src, dst, always_xy=True).transform(x, y)
    return (x, y) if near is None else (unwrap(x, near, period(dst)), y)


def period(crs) -> float | None:
    """What once around the world is in x of crs: 360 for longitudes, and
    40075 km in web Mercator.  None if x does not jump at a meridian (UTM)."""
    from pyproj import CRS

    crs = CRS.from_user_input(crs)
    if crs.is_geographic:
        return 360.0
    op = crs.coordinate_operation
    if op is None or "Mercator" not in op.method_name or any(
            w in op.method_name for w in ("Transverse", "Oblique")):
        return None
    x, _ = transform(4326, crs, [0.0, 1.0], [0.0, 0.0])
    return 360.0 * (x[1] - x[0])


def unwrap(x, near: float, around: float | None):
    """x moved by whole times around the world to be nearest to near."""
    return x if around is None else x + around * np.round((near - np.asarray(x)) / around)


def field_to_crs(g: gpd.GeoDataFrame, crs, near: float) -> gpd.GeoDataFrame:
    """The polygons of a field in crs, in one piece around near."""
    import shapely

    g, p = g.to_crs(crs), period(crs)
    if p is None:
        return g
    return g.set_geometry(shapely.transform(
        g.geometry.values, lambda xy: np.column_stack((unwrap(xy[:, 0], near, p), xy[:, 1]))), crs=g.crs)


def lonlat_boxes(crs, view) -> list[tuple[int, tuple[float, float, float, float]]]:
    """The boxes in degrees, within -180 .. 180, that hold view = (xmin, xmax,
    ymin, ymax) of crs (two if it crosses 180), and how many times around the
    world each is moved in crs."""
    from pyproj import Transformer

    xmin, xmax, ymin, ymax = view
    p = period(crs)
    if p is None:
        w, s, e, n = Transformer.from_crs(crs, 4326, always_xy=True).transform_bounds(
            xmin, ymin, xmax, ymax, densify_pts=41)
        e += 360.0 if e < w else 0.0
    else:
        xm = 0.5 * (xmin + xmax)
        (lon, _), (s, n) = transform(crs, 4326, [xm, xm], [ymin, ymax])
        lon += 360.0 * np.round((xm - transform(4326, crs, lon, 0.0)[0]) / p)
        w, e = (lon + 360.0 * (x - xm) / p for x in (xmin, xmax))
    w, e, s, n = w - 0.1, e + 0.1, max(s - 0.1, -90.0), min(n + 0.1, 90.0)
    out = []
    for k in (-1, 0, 1):
        lo, hi = max(w - 360.0 * k, -180.0), min(e - 360.0 * k, 180.0)
        if lo < hi:
            out.append((k if p is not None else 0, (lo, s, hi, n)))
    return out


def layer_to_crs(g: gpd.GeoDataFrame, crs, view) -> gpd.GeoDataFrame:
    """A map layer in crs, where view = (xmin, xmax, ymin, ymax) sees it: on
    either side of 180, if view does."""
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import box

    p = period(crs)
    if p is None:
        around = period(g.crs)
        if around is not None and len(g) and np.ptp(g.total_bounds[[0, 2]]) > 0.1 * around:
            # UTM does not hold the world: the part of the layer around the view
            g = g.clip(gpd.GeoDataFrame(geometry=[box(*b) for _, b in lonlat_boxes(crs, view)], crs=4326).to_crs(g.crs))
        return g.to_crs(crs)
    if period(g.crs) is None:                       # x of its own does not jump, so it is in one piece
        return field_to_crs(g, crs, 0.5 * (view[0] + view[1]))
    g = g.to_crs(crs).reset_index(drop=True)        # both copies of a row keep its number
    b = g.bounds
    parts = []
    for k in range(-1, 2):
        seen = (b.minx + k * p <= view[1]) & (b.maxx + k * p >= view[0])
        if seen.any():
            part = g[seen.values]
            parts.append(part.set_geometry(part.geometry.translate(xoff=k * p), crs=g.crs))
    return g.iloc[:0] if not parts else pd.concat(parts) if len(parts) > 1 else parts[0]


def raster_to_crs(da: xa.DataArray, crs, nodata: float = np.nan, vent=None) -> xa.DataArray:
    """The grid da (bilinearly) in crs, in one piece around the vent, (x, y)
    of da."""
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin

    kw = dict(resampling=Resampling.bilinear, nodata=nodata)
    if period(crs) is None:
        return da.rio.reproject(crs, **kw)
    w, s, e, n = da.rio.bounds()
    u = np.linspace(0.0, 1.0, 101)
    xs = np.concatenate((w + u * (e - w), np.full(101, e), w + u * (e - w), np.full(101, w)))
    ys = np.concatenate((np.full(101, s), s + u * (n - s), np.full(101, n), s + u * (n - s)))
    near = transform(da.rio.crs, crs, *(vent or (0.5 * (w + e), 0.5 * (s + n))))[0]
    x, y = transform(da.rio.crs, crs, xs, ys)
    on = unwrap(x, near, period(crs))
    if np.allclose(on, x, rtol=0, atol=1e-9 * period(crs)):
        return da.rio.reproject(crs, **kw)
    width, height = np.ptp(on), np.ptp(y)           # as many square cells along the diagonal, as GDAL does
    d = np.hypot(width, height) / np.hypot(da.rio.width, da.rio.height)
    return da.rio.reproject(crs, transform=from_origin(on.min(), y.max(), d, d),
                            shape=(int(np.ceil(height / d)), int(np.ceil(width / d))), **kw)


def rejoin(da: xa.DataArray) -> xa.DataArray:
    """The grid da (x increasing) in one piece, if it goes around the world
    with values only at its two ends: what a reprojection across 180 degrees
    gives.  The western end is moved, to the nearest column, to follow the
    eastern."""
    p = period(da.rio.crs)
    x = da.x.values
    if p is None or x.size < 3 or x[-1] - x[0] < 0.9 * p:
        return da
    has = np.flatnonzero(np.isfinite(da.values).any(axis=tuple(range(da.ndim - 1))))
    if has.size < 2:
        return da
    i = int(np.argmax(np.diff(has)))
    west, east = has[i], has[i + 1]
    if x[east] - x[west] < 0.5 * p:
        return da
    dx = (x[-1] - x[0]) / (x.size - 1)
    skip = max(int(np.rint((x[has[0]] + p - x[has[-1]]) / dx)), 1)    # columns from the last to the first
    cols = np.concatenate((np.arange(east, has[-1] + 1), np.arange(has[0], west + 1)))
    k = np.concatenate((np.arange(east, has[-1] + 1), has[-1] + skip + np.arange(west - has[0] + 1)))
    out = da.isel(x=cols).assign_coords(x=x[0] + dx * k)
    return out if skip == 1 else out.reindex(x=x[0] + dx * np.arange(k[0], k[-1] + 1), method="nearest",
                                             tolerance=0.1 * dx)
