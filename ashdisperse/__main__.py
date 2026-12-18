"""Command line: run AshDisperse from a parameters file (or prompts) and met
data, and write maps, GeoTIFFs and the result.  As for the Fortran code, the
file's [met] and [run] sections are used (ad.run), and the options override
them.

    ashdisperse hekla.toml                     # its [met] and [run]
    ashdisperse -p hekla.toml -m local -f era5.nc -d "2024-05-01 12:00" -o out
    python -m ashdisperse --help
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from datetime import datetime, timezone

# interface.MET_SOURCES, and the Fortran code's netcdf (= local) and profile
MET_SOURCES = ("interface", "local", "netcdf", "profile", "gfs", "gfs-archive", "ecmwf")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ashdisperse",
        description="Run AshDisperse: the ash load (and other fields) of a steady eruption.",
        epilog="The parameter file's [met] and [run] sections are used, as by ad.run and the "
               "Fortran code, and the options override them. Without a parameter file the "
               "parameters are asked for; without [met] or --met-source the met data are.")
    p.add_argument("file", nargs="?", type=pathlib.Path, metavar="FILE",
                   help="parameters file (TOML), as -p")
    p.add_argument("-p", "--parameters", type=pathlib.Path, metavar="FILE",
                   help="parameters file (TOML)")
    m = p.add_argument_group("met data")
    m.add_argument("-m", "--met-source", "--met_source", dest="met_source", choices=MET_SOURCES,
                   metavar="SOURCE",
                   help="where the met data come from (default: the file's [met] source, else "
                        "interface): interface (prompts), local or netcdf (a NetCDF file), "
                        "profile (a text file, met.read_profile), or a download: gfs (GFS "
                        "forecast, about the last two weeks), gfs-archive (GFS on AWS, 2021 "
                        "onwards) or ecmwf (ERA5, needs a ~/.cdsapirc)")
    m.add_argument("-d", "--met-datetime", "--met_datetime", dest="met_datetime",
                   metavar="'YYYY-MM-DD HH:MM'", help="time of the met data (all but interface)")
    m.add_argument("-f", "--met-file", dest="met_file", type=pathlib.Path, metavar="FILE",
                   help="met file (local, netcdf, profile: required; a download: where it is "
                        "written, default ./MetData/<source>_download.nc)")
    s = p.add_argument_group("solver")
    s.add_argument("--min-load", type=float, metavar="KG_M2",
                   help="refine each grain class's grid until this contour of the total load "
                        "is resolved (resolve_load) instead of solving once")
    s.add_argument("--contour-tol", type=float, metavar="M",
                   help="allowed shift of the contour with --min-load (default 0.5%% of the "
                        "contour's size, the square root of its area)")
    s.add_argument("--load-error", type=float, metavar="KG_M2",
                   help="bound on the load error anywhere with --min-load (default min-load/2)")
    a = s.add_mutually_exclusive_group()
    a.add_argument("--interest-extent", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                   help="the area of interest as a box (m from the vent), such as the extent of "
                        "the rasters to be made: ash that lands outside it, padded by half the "
                        "distance of its furthest corner, is not modelled, so fine grains need far "
                        "smaller domains (replaces the parameter file's [solver] interest_extent "
                        "or interest_radius)")
    a.add_argument("--interest-radius", type=float, metavar="M",
                   help="the area of interest as a disc of this radius (m) around the vent: ash "
                        "that lands beyond 1.5 times it is not modelled (replaces the parameter "
                        "file's [solver] interest_extent or interest_radius)")
    s.add_argument("--threads", type=int, metavar="N", help="number of threads (default: all CPUs)")
    s.add_argument("--threading-layer", choices=("tbb", "omp", "workqueue"),
                   help="numba threading layer (default: NUMBA_THREADING_LAYER if set, else tbb "
                        "where numba can load it, as not on Apple silicon Macs, else omp if it "
                        "loads, else workqueue)")
    o = p.add_argument_group("output")
    o.add_argument("-o", "--out", type=pathlib.Path, default=pathlib.Path("."), metavar="DIR",
                   help="output directory (default: the current one)")
    o.add_argument("--name", help="file name stem (default AshDisperse_<source name>_..._<run time>)")
    o.add_argument("--plots", choices=("none", "total", "each", "all"), default="all",
                   help="ash-load maps: of the total, of each grain class, or both (default all)")
    o.add_argument("--basemap", action="store_true", help="draw the maps on OpenTopoMap tiles")
    o.add_argument("--vmin", type=float, metavar="KG_M2", help="lowest contour of the maps")
    o.add_argument("--geotiff", action="store_true", help="write the total ash load as a GeoTIFF")
    o.add_argument("--threshold", type=float, metavar="KG_M2",
                   help="GeoTIFF: leave out (nodata) loads below this")
    o.add_argument("--raster", metavar="FILE",
                   help="also write the total ash load on one grid, exactly from the series "
                        "(ashdisperse.load_raster reads it); its extent: the area of interest, "
                        "else the --min-load contour. A bare file name is written in the --out "
                        "directory, a path as given")
    o.add_argument("--raster-resolution", type=float, metavar="M",
                   help="spacing of that grid (default: [run] raster_resolution, else 1000 m)")
    o.add_argument("--save-result", action="store_true",
                   help="write the result as NetCDF (reload with ashdisperse.load_result)")
    o.add_argument("--no-timer", dest="timer", action="store_false", help="do not print solve times")
    o.add_argument("--detail", action="store_true",
                   help="also print resolve_load's estimates and self-checks, and each class's emission "
                        "that the area of interest leaves out (default: [run] detail)")
    return p


def _check(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.file is not None:
        if args.parameters is not None:
            parser.error("give the parameters file once: FILE or -p FILE")
        args.parameters = args.file
    if args.parameters is not None and not args.parameters.is_file():
        parser.error(f"parameters file {args.parameters} does not exist")
    if args.met_file is not None and args.met_source in ("local", "netcdf", "profile") \
            and not args.met_file.is_file():
        parser.error(f"met file {args.met_file} does not exist")
    if args.parameters is None:
        # (with a file, its [met] and [run] may give them)
        if args.met_source not in (None, "interface", "profile") and args.met_datetime is None:
            parser.error(f"--met-datetime is required with --met-source {args.met_source}")
        if args.met_source in ("local", "netcdf", "profile") and args.met_file is None:
            parser.error(f"--met-file is required with --met-source {args.met_source}")
        for name in ("load_error", "contour_tol"):
            if getattr(args, name) is not None and args.min_load is None:
                parser.error(f"--{name.replace('_', '-')} needs --min-load")
    if args.met_datetime is not None:
        from ashdisperse.utilities import string_to_datetime
        try:
            string_to_datetime(args.met_datetime)
        except ValueError as e:
            parser.error(str(e))
    for name in ("min_load", "load_error", "contour_tol", "interest_radius", "vmin", "threshold",
                 "raster_resolution"):
        v = getattr(args, name)
        if v is not None and v <= 0:
            parser.error(f"--{name.replace('_', '-')} must be > 0")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.interest_extent is not None:
        x0, x1, y0, y1 = args.interest_extent
        if not (x0 < x1 and y0 < y1):
            parser.error("--interest-extent must be XMIN XMAX YMIN YMAX with XMIN < XMAX, YMIN < YMAX")


def _set_interest_area(solver: dict, args) -> None:
    """The area of interest from the command line, replacing the parameter
    file's [solver] (solver; a box there would otherwise take precedence
    over a radius)."""
    if args.interest_extent is not None:
        if solver.get("interest_radius", 0.0) > 0:
            print("  --interest-extent replaces the parameter file's interest_radius")
        solver.update(interest_extent=[float(v) for v in args.interest_extent], interest_radius=0.0)
    elif args.interest_radius is not None:
        if len(solver.get("interest_extent", [])) == 4:
            print("  --interest-radius replaces the parameter file's interest_extent")
        solver.update(interest_radius=float(args.interest_radius), interest_extent=[])


def _sections(args: argparse.Namespace) -> tuple[dict, str]:
    """The sections of the parameter file (or of the parameters asked for),
    with the options in them, and the name of the file for messages."""
    import ashdisperse as ad
    from ashdisperse.params.params import _parameter_dict, read_parameter_file
    if args.parameters is not None:
        paramset, file = read_parameter_file(args.parameters), str(args.parameters)
    else:
        paramset, file = _parameter_dict(ad.set_parameters()), "the parameters"
    met_set = dict(paramset.get("met", {}))
    for key, v in (("source", args.met_source), ("file", args.met_file), ("datetime", args.met_datetime)):
        if v is not None:
            met_set[key] = str(v)
    if met_set:
        paramset["met"] = met_set
    run_set = dict(paramset.get("run", {}))
    for key in ("min_load", "load_error", "contour_tol", "threads", "raster_resolution"):
        if getattr(args, key) is not None:
            run_set[key] = getattr(args, key)
    for key in ("load_error", "contour_tol"):
        if getattr(args, key) is not None and not run_set.get("min_load"):
            raise ValueError(f"--{key.replace('_', '-')} needs --min-load or [run] min_load")
    if args.detail:
        run_set["detail"] = True
    if args.raster is not None:
        raster = pathlib.Path(args.raster)
        run_set["raster_output"] = str(args.out / raster if raster.name == args.raster else raster)
    paramset["run"] = run_set
    _set_interest_area(paramset.setdefault("solver", {}), args)
    return paramset, file


def _met_stem(met_set: dict) -> str:
    """_<source>_<YYYYmmddHHMM> of the met data, for file names ('' when
    they were asked for)."""
    from ashdisperse.utilities import string_to_datetime
    source = met_set.get("source", "interface")
    if source == "interface" or "datetime" not in met_set:
        return ""
    t = met_set["datetime"]
    t = string_to_datetime(t) if isinstance(t, str) else t
    return f"_{source}_{t:%Y%m%d%H%M}"


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _check(parser, args)

    from ashdisperse.warn import plain_warnings
    with plain_warnings():          # "AshDisperse warning: ...", without the source line
        try:
            return _run(args)
        except ValueError as e:     # a setting that does not work (as the Fortran code: 2)
            print(f"AshDisperse error: {e}", file=sys.stderr)
            return 2


def _run(args: argparse.Namespace) -> int:
    import matplotlib
    matplotlib.use("Agg")           # files only: never block on a window

    from ashdisperse import config
    from ashdisperse.runfile import run_sections

    print("Running AshDisperse")
    run_start = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")

    if args.threading_layer is not None:
        config.set_threading_layer(args.threading_layer)
    if args.threads is not None:
        config.set_num_threads(args.threads)
    else:
        config.set_default_threads()

    paramset, file = _sections(args)
    results, ensemble = run_sections(paramset, file, timer=args.timer, prompts=True)

    name = str(results[0].params.source.name)
    stem = args.name if args.name is not None else \
        f"AshDisperse_{name}{_met_stem(paramset.get('met', {}))}_{run_start}"
    args.out.mkdir(parents=True, exist_ok=True)

    written = []
    for q, result in enumerate(results, start=1):
        tag = f"_m{q:03d}" if ensemble else ""
        out = lambda suffix: str(args.out / f"{stem}{tag}{suffix}")   # noqa: E731
        written += _python_outputs(result, args, out)
    for f in written:
        print(f"  wrote {f}")
    return 0


def _python_outputs(result, args: argparse.Namespace, out) -> list[str]:
    """The outputs that only the Python command line writes: the result
    (--save-result), the GeoTIFF and the maps.  out(suffix): a file name."""
    import matplotlib.pyplot as plt
    written = []
    if args.save_result:
        written.append(out(".nc"))
        result.to_netcdf(written[-1])
    if args.geotiff:
        written.append(result.to_geotiff(out("_load.tif"), threshold=args.threshold))
    kw = dict(vmin=args.vmin, basemap=args.basemap, show=False)
    if args.plots in ("total", "all"):
        written.append(out("_load.png"))
        result.plot(save=written[-1], **kw)
        plt.close("all")
    if args.plots in ("each", "all"):
        for g in range(result.grain_classes):
            written.append(out(f"_load_grain{g}.png"))
            result.plot(grain=g, save=written[-1], **kw)
            plt.close("all")
    return written


if __name__ == "__main__":
    sys.exit(main())
