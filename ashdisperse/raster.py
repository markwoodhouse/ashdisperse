"""The total ash load of one run, or of each member of an ensemble, on one
shared grid (a "raster"), as the Fortran code writes it ([run]
raster_output, --raster).

Each member's load is its grain classes' Fourier series evaluated exactly at
the raster's nodes (ashdisperse.core.fields), whatever the classes' own
grids, so members resolved on different grids (resolve_load) share one
raster at any resolution.  The axes are the multiples of the resolution
that cover the extent, so the vent is a node.

The file (NetCDF4) holds::

    x(x), y(y)                 m east / north of the vent
    member(member)             1 .. M
    diameter(grains)           m
    MER(member), duration(member)
    cut_fraction(member, grains)   the fraction of each class's emitted
                               mass that is not modelled (its ash lands
                               outside the area of interest; 0 when none:
                               interest.cut_fraction; Fortran files have
                               emission_cut instead, the top of the
                               modelled emission)
    ash_load(member, y, x)     kg/m^2

and the global attributes description, version, source_name, latitude,
longitude, utmcode, PlumeHeight, interest_radius, interest_extent (when set)
and resolution.  For example::

    import ashdisperse as ad
    ras = ad.raster([result], resolution=500.0)       # or a list of members
    ad.write_raster("loads.nc", ras)
    ras = ad.load_raster("loads.nc")                  # Python or Fortran file
    p = ad.exceedance(ras, [0.1, 1.0, 10.0])          # P(load >= level)
    ras = ad.combine_rasters(["run1.nc", "run2.nc"])  # runs made separately
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import xarray as xa

from .core import fields as _fields
from .interest import cut_fraction
from .version import __version__

#: the box of the min_load contours is padded by this fraction of its
#: larger side (as the Fortran raster_box)
BOX_PAD = 0.1


def raster_load(result, xs, ys) -> np.ndarray:
    """The total ash load (kg/m^2) of result at the nodes (xs[i], ys[j]) (m
    from the vent), as [j, i]: each class's series evaluated exactly there,
    summed (zero outside a class's periodic domain).  As the Fortran
    raster_load."""
    q = _fields.quantity("ash_load")
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    out = np.zeros((ys.size, xs.size))
    for g in range(result.grain_classes):
        out += _fields.evaluate_grid(result, q, g, None, xs, ys)
    return out


def raster_axes(box, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    """Raster axes over box = [xmin, xmax, ymin, ymax] (m from the vent) at
    spacing resolution (m): the multiples of it that cover the box.  As the
    Fortran raster_axes."""
    if not resolution > 0:
        raise ValueError("raster: the resolution must be > 0")
    xmin, xmax, ymin, ymax = (float(v) for v in box)
    if not (xmax > xmin and ymax > ymin):
        raise ValueError("raster: the extent must have xmin < xmax, ymin < ymax")
    return _fields.grid_axes((xmin, ymin, xmax, ymax), resolution)


def raster_box(results: Sequence, min_load: float | None = None) -> list[float] | None:
    """The default raster extent [xmin, xmax, ymin, ymax] (m from the vent):
    the area of interest's box ([solver] interest_extent), or the box of
    its disc ([solver] interest_radius), when set; otherwise the box where
    any member's load of any class, on its own
    grid, is at least min_load / bins, padded by BOX_PAD of its larger side.
    None when there is neither.  As the Fortran raster_box."""
    e = results[0].params.solver.interest_extent
    if e.size == 4:
        return [float(v) for v in e]
    R = float(results[0].params.solver.interest_radius)
    if R > 0:
        return [-R, R, -R, R]
    if min_load is None or not min_load > 0:
        return None
    q = _fields.quantity("ash_load")
    box = None
    for r in results:
        Ng = r.grain_classes
        t = min_load / Ng
        for g in range(Ng):
            m = _fields.native(r, q, g, None) >= t
            if not m.any():
                continue
            cols = np.flatnonzero(m.any(axis=0))
            rows = np.flatnonzero(m.any(axis=1))
            b = [r.x[cols[0], g], r.x[cols[-1], g], r.y[rows[0], g], r.y[rows[-1], g]]
            box = b if box is None else [min(box[0], b[0]), max(box[1], b[1]),
                                         min(box[2], b[2]), max(box[3], b[3])]
    if box is None:
        return None
    pad = BOX_PAD * max(box[1] - box[0], box[3] - box[2])
    return [float(box[0] - pad), float(box[1] + pad), float(box[2] - pad), float(box[3] + pad)]


def _cut_fractions(result) -> np.ndarray:
    p = result.params
    return np.array([cut_fraction(p, j) for j in range(p.grains.bins)])


def raster(results, resolution: float = 1000.0, extent=None, min_load: float | None = None) -> xa.Dataset:
    """The total ash load of each result (an ensemble's members, or one run)
    on one grid, as the Dataset write_raster writes.

    Args:
        results: an AshDisperseResult or a sequence of them (same source and
            grain classes; grids may differ).
        resolution: the raster spacing (m), default 1000.
        extent: [xmin, xmax, ymin, ymax] (m from the vent); default
            raster_box(results, min_load).
        min_load: the contour (kg/m^2) whose box is the default extent when
            there is no area of interest.
    """
    if not isinstance(results, (list, tuple)):
        results = [results]
    if len(results) == 0:
        raise ValueError("raster: no results")
    Ng = results[0].grain_classes
    if any(r.grain_classes != Ng for r in results):
        raise ValueError("raster: the results have different numbers of grain classes")
    if extent is None:
        extent = raster_box(results, min_load)
        if extent is None:
            raise ValueError("raster: give extent = [xmin, xmax, ymin, ymax] (m from the vent), "
                             "or set [solver] interest_extent, interest_radius or min_load")
    elif len(extent) != 4:
        raise ValueError("raster: extent must be [xmin, xmax, ymin, ymax] (m)")
    xs, ys = raster_axes(extent, resolution)
    load = np.stack([raster_load(r, xs, ys) for r in results])
    p = results[0].params
    M = len(results)
    ds = xa.Dataset(
        dict(
            diameter=("grains", np.asarray(p.grains.diameter, dtype=np.float64), dict(units="m")),
            MER=("member", np.array([float(r.params.source.MER) for r in results]), dict(units="kg/s")),
            duration=("member", np.array([float(r.params.source.duration) for r in results]), dict(units="s")),
            cut_fraction=(("member", "grains"), np.stack([_cut_fractions(r) for r in results]), dict(
                units="1", long_name="fraction of each grain class's emitted mass not modelled "
                                     "(its ash lands outside the area of interest)")),
            ash_load=(("member", "y", "x"), load, dict(units="kg/m**2", long_name="total ash load (exact series)")),
        ),
        coords=dict(
            x=("x", xs, dict(units="m", long_name="easting relative to the source")),
            y=("y", ys, dict(units="m", long_name="northing relative to the source")),
            member=("member", np.arange(1, M + 1, dtype=np.int32)),
        ),
        attrs=dict(
            description="AshDisperse ash load raster",
            version=__version__,
            source_name=str(p.source.name),
            latitude=float(p.source.latitude),
            longitude=float(p.source.longitude),
            utmcode=int(p.source.utmcode),
            PlumeHeight=float(p.source.PlumeHeight),
            interest_radius=float(p.solver.interest_radius),
        ),
    )
    if p.solver.interest_extent.size == 4:
        ds.attrs["interest_extent"] = [float(e) for e in p.solver.interest_extent]
    if xs.size > 1:
        ds.attrs["resolution"] = float(xs[1] - xs[0])
    return ds


def write_raster(filename, ds: xa.Dataset, complevel: int = 5) -> str:
    """Write a raster Dataset (raster(), load_raster()) to NetCDF4 in the
    format of the Fortran write_raster_netcdf."""
    ds = ds.drop_vars([v for v in ("easting", "northing") if v in ds.variables])
    enc = {"ash_load": dict(zlib=complevel > 0, complevel=complevel)} if complevel > 0 else {}
    ds.to_netcdf(str(filename), format="NETCDF4", engine="netcdf4", encoding=enc)
    return str(filename)


def load_raster(filename) -> xa.Dataset:
    """Read a raster file (written by write_raster or the Fortran
    raster_output): the Dataset of raster(), with the coordinates easting
    and northing (m, in the UTM zone of utmcode, or of the vent if unset)
    added, for maps and GIS."""
    from pyproj import Transformer

    from .mapping import latlon_to_utm_epsg

    with xa.open_dataset(str(filename)) as f:
        ds = f.load()
    if "ash_load" not in ds or ds["ash_load"].dims != ("member", "y", "x"):
        raise ValueError(f"{filename}: not an AshDisperse raster (ash_load(member, y, x))")
    code = int(ds.attrs.get("utmcode", 0))
    if code <= 0:
        code = latlon_to_utm_epsg(float(ds.attrs["latitude"]), float(ds.attrs["longitude"]))
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{code}", always_xy=True)
    e, n = tr.transform(float(ds.attrs["longitude"]), float(ds.attrs["latitude"]))
    ds = ds.assign_coords(easting=("x", ds.x.values + float(e)), northing=("y", ds.y.values + float(n)))
    ds.easting.attrs.update(units="m", long_name="easting")
    ds.northing.attrs.update(units="m", long_name="northing")
    ds.attrs["crs"] = f"EPSG:{code}"
    return ds


def combine_rasters(rasters) -> xa.Dataset:
    """The members of several rasters (Datasets, or file names for
    load_raster) as one raster, renumbered 1 .. M in order: for runs made
    separately (one file per run, as the Fortran code writes on a cluster)
    that exceedance is to combine.  The rasters must share their axes, the
    source and the grain classes.  Per-member variables that not all of
    them have are left out."""
    sets = [load_raster(r) if isinstance(r, (str, bytes)) or hasattr(r, "__fspath__") else r
            for r in rasters]
    if not sets:
        raise ValueError("combine_rasters: no rasters")
    ref = sets[0]
    for k, ds in enumerate(sets[1:], start=2):
        if not (np.array_equal(ds.x, ref.x) and np.array_equal(ds.y, ref.y)):
            raise ValueError(f"combine_rasters: raster {k} has other axes than the first")
        if not np.array_equal(ds.diameter, ref.diameter):
            raise ValueError(f"combine_rasters: raster {k} has other grain classes than the first")
        for a in ("source_name", "latitude", "longitude"):
            if ds.attrs.get(a) != ref.attrs.get(a):
                raise ValueError(f"combine_rasters: raster {k} has another {a} than the first")
    per_member = [v for v in ref.data_vars if "member" in ref[v].dims and all(v in ds for ds in sets)]
    out = xa.concat([ds[per_member] for ds in sets], dim="member", coords="minimal",
                    compat="override", combine_attrs="override")
    out = out.assign_coords(member=np.arange(1, out.sizes["member"] + 1, dtype=np.int32))
    for v in ref.data_vars:
        if "member" not in ref[v].dims:
            out[v] = ref[v]
    return out


def exceedance(ds: xa.Dataset, levels, weights=None) -> xa.DataArray:
    """The probability, over the members, that the ash load is at least each
    of levels (kg/m^2): P(level, y, x).  weights: one per member (default
    equal)."""
    lev = np.atleast_1d(np.asarray(levels, dtype=np.float64))
    L = ds["ash_load"].values
    w = np.ones(L.shape[0]) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (L.shape[0],) or np.any(w < 0) or not w.sum() > 0:
        raise ValueError("exceedance: weights must be one non-negative value per member, not all zero")
    w = w / w.sum()
    P = np.stack([np.tensordot(w, L >= v, axes=1) for v in lev])
    coords = dict(level=("level", lev, dict(units="kg/m**2")), x=ds.x, y=ds.y)
    for c in ("easting", "northing"):
        if c in ds.coords:
            coords[c] = ds[c]
    return xa.DataArray(P, dims=("level", "y", "x"), coords=coords, name="exceedance_probability",
                        attrs=dict(long_name="probability that the ash load is at least level"))
