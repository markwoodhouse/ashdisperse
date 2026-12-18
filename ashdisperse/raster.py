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
    resolved_load(member)      kg/m^2, the min_load of resolve_load (if used)
    cut_fraction(member, grains)   the fraction of each class's emitted
                               mass that is not modelled (its ash lands
                               outside the area of interest; 0 when none:
                               interest.cut_fraction; older files have
                               emission_cut, the top of the modelled
                               emission, instead)
    ash_load(member, y, x)     kg/m^2

and the global attributes description, version, source_name, latitude,
longitude, utmcode, PlumeHeight, interest_radius, interest_extent (when set)
and resolution.  For example::

    import ashdisperse as ad
    ras = ad.raster([result], resolution=500.0)       # or a list of members
    ad.write_raster("loads.nc", ras)
    ras = ad.load_raster("loads.nc")                  # Python or Fortran file
    p = ad.exceedance(ras, [0.1, 1.0, 10.0])          # P(load >= level)
    p = ad.exceedance(files, levels, scale=mass / mass_ref)   # thousands of files
    L = ad.load_at_probability(ras, [0.5, 0.1])       # and the other way round
    ad.plot_map(p)                                    # ashdisperse.maps
    ras = ad.combine_rasters(["run1.nc", "run2.nc"])  # runs made separately
"""
from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from typing import Mapping, Sequence

import numpy as np
import xarray as xa

from .core import fields as _fields
from .interest import cut_fraction
from .maps import warn_unresolved
from .version import __version__

#: the attributes that place a field on a map (ashdisperse.maps)
_WHERE = ("crs", "latitude", "longitude", "source_name")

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
    if any(r.resolved_load is not None for r in results):
        ds["resolved_load"] = ("member", np.array([np.nan if r.resolved_load is None else r.resolved_load for r in results]),
                               dict(units="kg/m**2", long_name="the load contour that the member's grids resolve"))
    if p.solver.interest_extent.size == 4:
        ds.attrs["interest_extent"] = [float(e) for e in p.solver.interest_extent]
    if xs.size > 1:
        ds.attrs["resolution"] = float(xs[1] - xs[0])
    return _georeferenced(ds)


def _georeferenced(ds: xa.Dataset) -> xa.Dataset:
    """ds with the coordinates easting and northing (m, in the UTM zone of
    utmcode, or of the vent if unset) and the attribute crs."""
    from pyproj import Transformer

    from .utilities.geo import latlon_point_to_utm_code

    code = int(ds.attrs.get("utmcode", 0))
    if code <= 0:
        code = latlon_point_to_utm_code(float(ds.attrs["latitude"]), float(ds.attrs["longitude"]))
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{code}", always_xy=True)
    e, n = tr.transform(float(ds.attrs["longitude"]), float(ds.attrs["latitude"]))
    ds = ds.assign_coords(easting=("x", ds.x.values + float(e)), northing=("y", ds.y.values + float(n)))
    ds.easting.attrs.update(units="m", long_name="easting")
    ds.northing.attrs.update(units="m", long_name="northing")
    ds.attrs["crs"] = f"EPSG:{code}"
    for v in ds.data_vars.values():
        if "x" in v.dims:
            v.attrs.update({k: ds.attrs[k] for k in _WHERE if k in ds.attrs})
            if _resolved(ds) is not None:
                v.attrs["resolved_load"] = _resolved(ds)
    return ds


def _resolved(ds: xa.Dataset) -> float | None:
    """The largest load that a member was resolved for (None: not known)."""
    v = ds["resolved_load"].values if "resolved_load" in ds else np.array([np.nan])
    return float(np.nanmax(v)) if np.isfinite(v).any() else None


def write_raster(filename, ds: xa.Dataset, complevel: int = 5) -> str:
    """Write a raster Dataset (raster(), load_raster()) to NetCDF4 in the
    format of the Fortran write_raster_netcdf."""
    ds = ds.drop_vars([v for v in ("easting", "northing") if v in ds.variables])
    ds = ds.assign_attrs()          # a copy: the attributes that _georeferenced added are not written
    ds.attrs.pop("crs", None)
    ds["ash_load"] = ds["ash_load"].copy(deep=False)
    for k in (*_WHERE, "resolved_load"):
        ds["ash_load"].attrs.pop(k, None)
    enc = {"ash_load": dict(zlib=complevel > 0, complevel=complevel)} if complevel > 0 else {}
    ds.to_netcdf(str(filename), format="NETCDF4", engine="netcdf4", encoding=enc)
    return str(filename)


def load_raster(filename) -> xa.Dataset:
    """Read a raster file (written by write_raster or the Fortran
    raster_output): the Dataset of raster(), with the coordinates easting
    and northing (m, in the UTM zone of utmcode, or of the vent if unset)
    added, for maps and GIS."""
    with xa.open_dataset(str(filename)) as f:
        ds = f.load()
    if "ash_load" not in ds or ds["ash_load"].dims != ("member", "y", "x"):
        raise ValueError(f"{filename}: not an AshDisperse raster (ash_load(member, y, x))")
    return _georeferenced(ds)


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
    out["ash_load"].attrs.pop("resolved_load", None)
    if _resolved(out) is not None:
        out["ash_load"].attrs["resolved_load"] = _resolved(out)
    return out


def _member_weights(M: int, weights) -> np.ndarray:
    w = np.ones(M) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (M,) or np.any(w < 0) or not w.sum() > 0:
        raise ValueError("weights must be one non-negative value per member, not all zero")
    return w / w.sum()


def _on_the_raster(ds: xa.Dataset, values, dim, coord, name, members: int | None = None,
                   **attrs) -> xa.DataArray:
    """values(dim, y, x) with what is needed to map them (ashdisperse.maps);
    members: of all the rasters (default ds's)."""
    coords = {dim: coord, "x": ds.x, "y": ds.y}
    for c in ("easting", "northing"):
        if c in ds.coords:
            coords[c] = ds[c]
    attrs.update({k: ds.attrs[k] for k in _WHERE if k in ds.attrs})
    return xa.DataArray(values, dims=(dim, "y", "x"), coords=coords, name=name,
                        attrs=dict(attrs, members=int(ds.sizes["member"] if members is None else members)))


def exceedance(rasters, levels, weights=None, scale=None, workers: int = 1) -> xa.DataArray:
    """The probability, over the members, that the ash load is at least each
    of levels (kg/m^2): P(level, y, x).

    Args:
        rasters: a raster (raster(), load_raster(), combine_rasters()), or a
            sequence of rasters or of raster file names, all on the same axes.
            Files are read one at a time, so thousands of runs need the
            memory of one raster and the result only. The members are
            numbered in order across them.
        levels: the load levels (kg/m^2). A dict of names, such as
            {"Disturbing": 1.4, "Disruptive": 14}, gives the coordinate
            level_name, and the titles of the panels of ``ad.plot_map``.
        weights: one per member (default equal).
        scale: multiplies each member's load, which is proportional to the
            erupted mass (MER x duration): one value per member, or for each
            member a list of values, draws that share its weight equally, so
            that one solve serves several source masses.
        workers: files read at once (a network share is much faster read in
            parallel).

    Warns if a level is below the load that the members were resolved for
    (scaled).
    """
    names = None
    if isinstance(levels, Mapping):
        names, levels = [str(k) for k in levels], list(levels.values())
    lev = np.atleast_1d(np.asarray(levels, dtype=np.float64))
    single = isinstance(rasters, xa.Dataset)
    items = [rasters] if single else list(rasters)
    if not items:
        raise ValueError("exceedance: no rasters")
    ref = items[0] if isinstance(items[0], xa.Dataset) else load_raster(items[0])

    P = np.zeros((lev.size, ref.y.size, ref.x.size))
    total = 0.0                  # of the weights
    resolved = []                # each member's resolved load, scaled
    m = 0                        # members so far
    for name, x, y, L, res in _member_loads(items, ref, workers):
        if not (np.array_equal(x, ref.x.values) and np.array_equal(y, ref.y.values)):
            raise ValueError(f"exceedance: {name} has other axes than the first raster")
        for k in range(L.shape[0]):
            w = _nth(weights, m, "weights")
            draws = np.atleast_1d(np.asarray(1.0 if scale is None else _nth(scale, m, "scale"),
                                             dtype=np.float64))
            if w < 0 or draws.size == 0 or np.any(draws < 0):
                raise ValueError(f"exceedance: member {m + 1} has a negative weight or scale, or no scale")
            for s in draws:
                Ls = L[k] if s == 1.0 else L[k] * s
                for j, v in enumerate(lev):
                    P[j] += (w / draws.size) * (Ls >= v)
            if res is not None and np.isfinite(res[k]):
                resolved.append(float(res[k]) * float(draws.max()))
            total += w
            m += 1
    for given, what in ((weights, "weights"), (scale, "scale")):
        if given is not None and len(given) != m:
            raise ValueError(f"exceedance: {what} must have one entry per member ({m}), not {len(given)}")
    if not total > 0:
        raise ValueError("weights must be one non-negative value per member, not all zero")
    warn_unresolved(float(lev.min()), max(resolved) if resolved else None, "kg/m²")
    out = _on_the_raster(ref, P / total, "level", ("level", lev, dict(units="kg/m**2")),
                         "exceedance_probability", members=m,
                         long_name="probability that the ash load is at least level")
    return out if names is None else out.assign_coords(level_name=("level", names))


def _nth(values, m: int, what: str):
    """values[m] (1 if values is None), with a clear message past its end."""
    if values is None:
        return 1.0
    if m >= len(values):
        raise ValueError(f"exceedance: {what} has {len(values)} entries, and there are more members")
    return values[m]


def _member_loads(items, ref: xa.Dataset, workers: int):
    """(name, x, y, ash_load(member, y, x), resolved_load(member) or None) of
    each raster of items (Datasets or file names; ref is the first, loaded).
    Files are read workers at a time, a few ahead, and parsed one by one."""
    import netCDF4

    def read(f):
        with open(f, "rb") as fh:
            return fh.read()

    def from_dataset(name, ds):
        res = ds["resolved_load"].values if "resolved_load" in ds else None
        return name, ds.x.values, ds.y.values, ds["ash_load"].values, res

    def from_bytes(name, buf):
        with netCDF4.Dataset(str(name), memory=buf) as f:
            f.set_auto_mask(False)
            if "ash_load" not in f.variables or f["ash_load"].dimensions != ("member", "y", "x"):
                raise ValueError(f"{name}: not an AshDisperse raster (ash_load(member, y, x))")
            res = f["resolved_load"][:] if "resolved_load" in f.variables else None
            return name, f["x"][:], f["y"][:], np.asarray(f["ash_load"][:], dtype=np.float64), res

    files = [i for i, r in enumerate(items) if not isinstance(r, xa.Dataset)]
    pending = {}
    with ThreadPoolExecutor(max(1, workers)) as ex:
        ahead = iter(files[1:] if not isinstance(items[0], xa.Dataset) else files)
        for i in itertools.islice(ahead, 4 * max(1, workers)):
            pending[i] = ex.submit(read, items[i])
        for i, r in enumerate(items):
            if i == 0:
                yield from_dataset(r if not isinstance(r, xa.Dataset) else "raster 1", ref)
            elif isinstance(r, xa.Dataset):
                yield from_dataset(f"raster {i + 1}", r)
            else:
                buf = pending.pop(i).result()
                nxt = next(ahead, None)
                if nxt is not None:
                    pending[nxt] = ex.submit(read, items[nxt])
                yield from_bytes(r, buf)


def load_at_probability(ds: xa.Dataset, probabilities, weights=None) -> xa.DataArray:
    """The ash load (kg/m^2) that is reached with each of probabilities, over
    the members: the largest L for which the probability of a load of at
    least L is at least that (0.1: the load of the worst tenth of the
    members).  L(probability, y, x).  weights: one per member (default
    equal)."""
    p = np.atleast_1d(np.asarray(probabilities, dtype=np.float64))
    if np.any(p <= 0) or np.any(p > 1):
        raise ValueError("probabilities must be above 0 and at most 1")
    L = ds["ash_load"].values
    w = _member_weights(L.shape[0], weights)
    order = np.argsort(-L, axis=0, kind="stable")                # the largest first
    total = np.cumsum(w[order], axis=0)                          # P(load >= that one)
    out = np.stack([np.take_along_axis(L, np.take_along_axis(
        order, np.argmax(total >= v * (1.0 - 1e-12), axis=0)[None], axis=0), axis=0)[0] for v in p])
    return _on_the_raster(ds, out, "probability", ("probability", p, dict(units="1")), "ash_load",
                          units="kg/m**2", long_name="ash load",
                          **({} if _resolved(ds) is None else dict(resolved_load=_resolved(ds))))
