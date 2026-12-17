"""Command line: run AshDisperse from a parameters file (or prompts) and met
data, and write maps, GeoTIFFs and the result.

    ashdisperse -p hekla.toml -m local -f era5.nc -d "2024-05-01 12:00" -o out
    python -m ashdisperse --help
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from datetime import datetime, timezone

MET_SOURCES = ("interface", "local", "gfs", "gfs-archive", "ecmwf")   # as interface.MET_SOURCES


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ashdisperse",
        description="Run AshDisperse: the ash load (and other fields) of a steady eruption.",
        epilog="Without --parameters the parameters are asked for; without --met-source "
               "the met data are.")
    p.add_argument("-p", "--parameters", type=pathlib.Path, metavar="FILE",
                   help="parameters file (TOML)")
    m = p.add_argument_group("met data")
    m.add_argument("-m", "--met-source", "--met_source", dest="met_source", choices=MET_SOURCES,
                   default="interface", metavar="SOURCE",
                   help="where the met data come from: interface (prompts; the default), "
                        "local (a NetCDF file), or a download: gfs (GFS forecast, about the "
                        "last two weeks), gfs-archive (GFS on AWS, 2021 onwards) or ecmwf "
                        "(ERA5, needs a ~/.cdsapirc)")
    m.add_argument("-d", "--met-datetime", "--met_datetime", dest="met_datetime",
                   metavar="'YYYY-MM-DD HH:MM'", help="time of the met data (all but interface)")
    m.add_argument("-f", "--met-file", dest="met_file", type=pathlib.Path, metavar="FILE",
                   help="NetCDF met file (local: required; a download: where it is written, "
                        "default ./MetData/<source>_download.nc)")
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
    o.add_argument("--raster-resolution", type=float, default=1000.0, metavar="M",
                   help="spacing of that grid (default 1000 m)")
    o.add_argument("--save-result", action="store_true",
                   help="write the result as NetCDF (reload with ashdisperse.load_result)")
    o.add_argument("--no-timer", dest="timer", action="store_false", help="do not print solve times")
    return p


def _check(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.parameters is not None and not args.parameters.is_file():
        parser.error(f"parameters file {args.parameters} does not exist")
    if args.met_source != "interface" and args.met_datetime is None:
        parser.error(f"--met-datetime is required with --met-source {args.met_source}")
    if args.met_source == "local" and args.met_file is None:
        parser.error("--met-file is required with --met-source local")
    if args.met_source == "local" and not args.met_file.is_file():
        parser.error(f"met file {args.met_file} does not exist")
    if args.met_datetime is not None:
        from ashdisperse.utilities import string_to_datetime
        try:
            string_to_datetime(args.met_datetime)
        except ValueError as e:
            parser.error(str(e))
    for name in ("load_error", "contour_tol"):
        if getattr(args, name) is not None and args.min_load is None:
            parser.error(f"--{name.replace('_', '-')} needs --min-load")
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


def _set_interest_area(params, args) -> None:
    """The area of interest from the command line, replacing the parameter
    file's (a box there would otherwise take precedence over a radius)."""
    from ashdisperse.params import update_parameters
    if args.interest_extent is not None:
        if params.solver.interest_radius > 0:
            print("  --interest-extent replaces the parameter file's interest_radius")
        update_parameters(params, interest_extent=args.interest_extent, interest_radius=0.0)
    elif args.interest_radius is not None:
        if params.solver.interest_extent.size == 4:
            print("  --interest-radius replaces the parameter file's interest_extent")
        update_parameters(params, interest_radius=args.interest_radius, interest_extent=[])


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _check(parser, args)

    from ashdisperse.warn import plain_warnings
    with plain_warnings():          # "AshDisperse warning: ...", without the source line
        return _run(args)


def _run(args: argparse.Namespace) -> int:
    import matplotlib
    matplotlib.use("Agg")           # files only: never block on a window
    import matplotlib.pyplot as plt

    import ashdisperse as ad
    from ashdisperse import config

    print("Running AshDisperse")
    run_start = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")

    if args.threading_layer is not None:
        config.set_threading_layer(args.threading_layer)
    if args.threads is not None:
        config.set_num_threads(args.threads)
    else:
        config.set_default_threads()

    params = ad.load_parameters(args.parameters) if args.parameters is not None else ad.set_parameters()
    met = ad.set_met(params, source=args.met_source, datetime=args.met_datetime,
                     met_filename=None if args.met_file is None else str(args.met_file))
    _set_interest_area(params, args)

    if args.name is not None:
        stem = args.name
    elif args.met_source == "interface":
        stem = f"AshDisperse_{params.source.name}_{run_start}"
    else:
        met_date = args.met_datetime.replace("-", "").replace(":", "").replace(" ", "")
        stem = f"AshDisperse_{params.source.name}_{args.met_source}_{met_date}_{run_start}"
    args.out.mkdir(parents=True, exist_ok=True)
    out = lambda suffix: str(args.out / f"{stem}{suffix}")   # noqa: E731

    if args.min_load is not None:
        result, _ = ad.resolve_load(params, met, args.min_load, error=args.load_error,
                                    contour_tol=args.contour_tol)
    else:
        result = ad.solve(params, met, timer=args.timer)

    written = []
    if args.save_result:
        written.append(out(".nc"))
        result.to_netcdf(written[-1])
    if args.raster is not None:
        ras = ad.raster([result], resolution=args.raster_resolution, min_load=args.min_load)
        file = pathlib.Path(args.raster)
        if file.name == args.raster:
            file = args.out / file
        file.parent.mkdir(parents=True, exist_ok=True)
        written.append(ad.write_raster(str(file), ras))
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

    for f in written:
        print(f"  wrote {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
