"""A single AshDisperse run: Hekla on 3 May 2024 at 12:00 UTC.

    cd examples
    python single_case.py            # writes out/hekla_*.png, .tif, .nc

The parameters are read from hekla.toml and the met data from the ERA5 file
in data/ (downloaded with ashdisperse.met.ERA5).  To download met data
instead, use set_met(params, source="ecmwf" | "gfs" | "gfs-archive",
datetime=...).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")          # write files; remove to show the figures

import ashdisperse as ad       # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# --- parameters and met data
params = ad.load_parameters(HERE / "hekla.toml")
met = ad.set_met(params, source="local", met_filename=str(HERE / "data" / "hekla_era5_202405.nc"),
                 datetime="2024-05-03 12:00")
ad.wind_plot(met, z=list(range(0, 12001, 500)), show=False, savename=str(OUT / "hekla_wind.png"))

# --- solve, refining each grain class's grid until the 0.1 kg/m^2 contour of
#     the total load is resolved (to 0.5% of its size, by default).  The
#     first solve compiles the numba code, which takes a minute or so.
result, resolution = ad.resolve_load(params, met, min_load=0.1)   # prints what it chose

# --- or solve once, on the grids of hekla.toml (Nx_log2, Ny_log2): a warning
#     names any grain class whose grid is too coarse
# result = ad.solve(params, met, timer=True)

# --- outputs
result.plot(save=str(OUT / "hekla_load.png"), show=False)               # total ash load, from 0.1 kg/m^2
result.plot(grain=2, save=str(OUT / "hekla_load_173um.png"), show=False)         # one class
result.plot_heights(grain=2, save=str(OUT / "hekla_conc_173um.png"), show=False) # concentrations
result.to_geotiff(str(OUT / "hekla_load.tif"), threshold=0.1)                   # GIS
result.to_netcdf(str(OUT / "hekla_result.nc"))                                  # ad.load_result reads it

# the total load on a 1 km grid over the area of interest (as the Fortran
# raster_output, and as the ensemble example uses)
ras = ad.raster(result, resolution=1000.0)
ad.write_raster(str(OUT / "hekla_load_raster.nc"), ras)

# the load at places (latitude, longitude): Akureyri and Reykjavik
for name, latlon in (("Akureyri", (65.68, -18.09)), ("Reykjavik", (64.146, -21.942))):
    print(f"ash load at {name}: {result.values_at(latlon):.3g} kg/m^2")
