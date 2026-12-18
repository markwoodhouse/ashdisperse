"""One run, or an ensemble of source scenarios, from one parameter file: its
[met] section gives the met data and its [run] section the outputs, as for
the Fortran code (app/main.f90 there)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .ashdisperse import solve
from .config import set_num_threads
from .core import AshDisperseResult
from .interface import set_met
from .interface.interface import MET_SOURCES, report_cuts_once
from .load_resolution import resolve_load
from .met import MetData, read_profile
from .met.diffusivity import surface_layer_from_netcdf
from .params import Parameters, copy_parameters, update_parameters
from .params.params import parameters_from_file, per_class, read_parameter_file
from .raster import raster, write_raster
from .utilities import string_to_datetime
from .warn import warn

#: [run] keys that only the Fortran code acts on, which do not change the
#: solution
_FORTRAN_RUN_KEYS = ("physical_output", "levels", "met_profile_output", "gpu")


def run(file, quiet: bool = False) -> AshDisperseResult | list[AshDisperseResult]:
    """Run a parameter file as the Fortran code does: read the met data that
    its [met] section names, solve, and write the files that its [run]
    section names.

    [met]: ``source`` ("netcdf" or "local", a NetCDF file; "profile", a text
    file that met.read_profile reads; or a download, as in set_met), ``file``,
    ``datetime``, and optionally ``latitude`` and ``longitude`` (default: the
    vent's) and ``surface_file`` (an ERA5 single-level file that gives the
    [physical] blh, u_star and heat_flux that are not set there).

    [run]: with ``min_load`` the run is a resolve_load, with ``load_error``,
    ``contour_tol``, ``contour_tol_rel``, ``max_N_log2`` and
    ``max_memory_GB``; without it, a solve.  ``threads``; ``output``, the
    result's file (load_result reads it); ``raster_output``, the raster's
    (load_raster reads it), with ``raster_resolution`` and ``raster_extent``.
    Files are written only if they are named here (the Fortran code always
    writes a result).  ``physical_output``, ``levels``,
    ``met_profile_output`` and ``gpu`` are for the Fortran code only.

    [[ensemble]]: one member for each table, the parameters above with its
    keys replaced (MER, duration, proportion, lower, upper, profile,
    Suzuki_k).  Each is solved by itself (the Fortran code solves them
    together).  Results are written to
    name_m001.nc, name_m002.nc, ..., and the raster holds every member.

    Args:
        file: the parameter file.  The files named in it are relative to the
            current directory, not to this file (as for the Fortran code).
        quiet: do not print what is read, chosen and written.

    Returns:
        The AshDisperseResult, or the list of the members' with [[ensemble]].
    """
    results, ensemble = run_sections(read_parameter_file(file), file, quiet)
    return results if ensemble else results[0]


def run_sections(paramset: dict, file, quiet: bool = False, timer: bool = False,
                 prompts: bool = False) -> tuple[list[AshDisperseResult], bool]:
    """run on the sections of a parameter file (read_parameter_file), which
    the command line changes first.  file names it in messages.  With
    prompts, the met data are asked for when [met] is missing or its source
    is "interface".  Returns the results (one, or the members') and whether
    there was an [[ensemble]]."""
    met_set = paramset.get("met", {})
    opts = dict(paramset.get("run", {}))
    if prompts and not met_set:
        met_set = {"source": "interface"}
    if not met_set:
        raise ValueError(f"{file}: run needs a [met] section: source, file and datetime "
                         "(or use load_parameters, set_met and solve)")
    for key in ("xScale", "yScale"):
        if len(opts.get(key, [])) > 0:
            raise ValueError(f"{file}: [run] {key} is for the Fortran code only")
    unused = [k for k in _FORTRAN_RUN_KEYS if opts.get(k)]
    if unused:
        warn(f"{file}: [run] {', '.join(unused)}: for the Fortran code only, ignored")

    if met_set.get("surface_file"):
        _fill_surface_layer(paramset, file)
    params = parameters_from_file(paramset, file)
    members = _members(params, paramset["ensemble"], file) if "ensemble" in paramset else None
    min_load = float(opts.get("min_load", 0.0))
    extent = opts.get("raster_extent") or None
    if opts.get("raster_output") and extent is None and min_load <= 0 \
            and not params.solver.has_interest_area():
        # (said before the solve, not after it)
        raise ValueError(f"{file}: raster_output: give [run] raster_extent = [xmin, xmax, ymin, ymax] "
                         "(m from the vent), or set [solver] interest_extent, interest_radius or "
                         "[run] min_load")

    detail = bool(opts.get("detail", False)) and not quiet
    met = _met(params, met_set, file, quiet, prompts)
    if opts.get("threads", 0) > 0:
        set_num_threads(int(opts["threads"]))

    def one(p):
        if min_load <= 0:
            return solve(p, met, timer=True) if timer else solve(p, met)
        tol = float(opts.get("contour_tol", 0.0))
        options = {k: conv(opts[k]) for k, conv in
                   (("contour_tol_rel", float), ("max_N_log2", int), ("max_memory_GB", float))
                   if k in opts}
        return resolve_load(p, met, min_load, error=float(opts.get("load_error", 0.5 * min_load)),
                            contour_tol=tol if tol > 0 else None,
                            verbose="detail" if detail else not quiet, **options)[0]

    with report_cuts_once(quiet, detail):  # each message once, not at every solve
        results = [one(p) for p in (members or [params])]

    written = []
    if opts.get("output"):
        for q, r in enumerate(results, start=1):
            name = _made(opts["output"])
            written.append(name if members is None else name.with_name(f"{name.stem}_m{q:03d}{name.suffix}"))
            r.to_netcdf(str(written[-1]))
    if opts.get("raster_output"):
        ras = raster(results, resolution=float(opts.get("raster_resolution", 1000.0)), extent=extent,
                     min_load=min_load if min_load > 0 else None)
        written.append(write_raster(_made(opts["raster_output"]), ras))
    if not quiet:
        for f in written:
            print(f"  wrote {f}")
    return results, members is not None


def _made(name) -> Path:
    """The path of an output, its folder made if need be."""
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _time(met_set: dict, file):
    if "datetime" not in met_set:
        raise ValueError(f"{file}: [met] datetime is required")
    t = met_set["datetime"]
    return string_to_datetime(t) if isinstance(t, str) else t


def _position(met_set: dict, source: dict) -> tuple[float, float]:
    """Latitude and longitude of the met data: [met]'s, else the vent's."""
    return (float(met_set.get("latitude", source["latitude"])),
            float(met_set.get("longitude", source["longitude"])))


def _fill_surface_layer(paramset: dict, file) -> None:
    """[met] surface_file: [physical] blh, u_star and heat_flux where they
    are not given."""
    met_set = paramset["met"]
    for key in ("latitude", "longitude"):
        if key not in paramset.get("source", {}):
            raise ValueError(f"[source] {key} is required")
    layer = surface_layer_from_netcdf(met_set["surface_file"], *_position(met_set, paramset["source"]),
                                      _time(met_set, file))
    paramset["physical"] = {**layer, **paramset.get("physical", {})}


def _met(params: Parameters, met_set: dict, file, quiet: bool, prompts: bool = False) -> MetData:
    source = met_set.get("source")
    if prompts and source == "interface":
        return set_met(params, source="interface")
    if source == "netcdf":
        source = "local"          # the Fortran code's name
    sources = ("netcdf", "profile", *(s for s in MET_SOURCES if s != "interface"))
    if source not in sources:
        raise ValueError(f"{file}: [met] source must be one of {', '.join(map(repr, sources))}, "
                         f"not {met_set.get('source')!r}")
    name = met_set.get("file")
    if name is None and source in ("local", "profile"):
        raise ValueError(f"{file}: [met] file is required")
    if source == "profile":
        return read_profile(name)
    where = copy_parameters(params)
    where.source.latitude, where.source.longitude = _position(
        met_set, dict(latitude=params.source.latitude, longitude=params.source.longitude))
    return set_met(where, source=source, datetime=_time(met_set, file), met_filename=name,
                   quiet=True if quiet else None)


def _members(params: Parameters, tables: list[dict], file) -> list[Parameters]:
    """The base parameters with the keys of each [[ensemble]] table."""
    if not isinstance(tables, list) or not tables:
        raise ValueError(f"{file}: [[ensemble]] must be one or more tables")
    Ng = params.grains.bins
    members = []
    for q, t in enumerate(tables, start=1):
        p = update_parameters(copy_parameters(params), MER=t.get("MER"), duration=t.get("duration"))
        # proportion: one value per class; the emission keys: a number for
        # every class, or one value per class
        for key in ("proportion", "lower", "upper", "profile", "Suzuki_k"):
            if key not in t:
                continue
            values = per_class(t[key], Ng, f"{file}: ensemble[{q}] {key}", number=key != "proportion")
            setattr(p.grains if key == "proportion" else p.emission, key,
                    np.array(values, dtype=np.int64 if key == "profile" else np.float64))
        members.append(p)
    return members
