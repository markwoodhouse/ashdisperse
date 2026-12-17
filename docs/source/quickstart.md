# A single run

This page follows `examples/single_case.py`: Hekla (Iceland) on 3 May 2024
at 12:00 UTC, with a 10 km plume and five grain classes from 1 mm to 30 µm.
The repository's `examples/` folder holds the script, its parameter file
`hekla.toml` and the ERA5 met data.

## Parameters

A run is described by a TOML file. Its sections are:
- `[source]` specifying the eruption source parameters, including the location of the volcano
- `[grains]` the properties of the erupted grains
- `[emission]` to set the emission profile with height
- `[solver]` settings for the numerical method
- `[physical]` values of physical parameters, including diffusivities
- `[output]` the heights at which to keep concentrations (optional: the ground is always kept).

See {doc}`parameters` for every key.

```{literalinclude} ../../examples/hekla.toml
:language: toml
:start-at: "[source]"
:end-before: "[met]"
```

```python
import ashdisperse as ad

params = ad.load_parameters("hekla.toml")
```

Parameters can be given interactively using
`ad.set_parameters()`.

An existing parameters object `params` can be altered using
`params = ad.update_parameters(params, MER=2e6, Kappa_h=200.0, ...)`.
This changes `params` itself, rather than a copy.

## Met data

Meteorological data for the wind, temperature, pressure and density profiles above the vent are set using the `set_met` function.

A netCDF file, stored locally, can be loaded using:

```python
met = ad.set_met(params, source="local", met_filename="data/hekla_era5_202405.nc",
                 datetime="2024-05-03 12:00")
```

Other sources download the data first: `"ecmwf"` (ERA5), `"gfs"` (GFS
forecast) and `"gfs-archive"` (GFS since 2021). See {doc}`meteorology`.

## Solve

```python
result, resolution = ad.resolve_load(params, met, min_load=0.1)
```

`resolve_load` refines each grain class's horizontal grid until the
0.1 kg/m² contour of the total load is resolved. By default the contour
must be within 0.5% of its size of the exact contour. It prints the grid it
chose for each class.

`ad.solve(params, met)` solves once, on the grid set by `[solver] Nx_log2`
and `Ny_log2`, and warns about any grain class that grid does not resolve.
See {doc}`method`.

## Results

```python
result.plot()                                 # the total load (kg/m²)
result.plot(grain=2)                          # one grain class
result.plot_heights(grain=2)                  # concentrations at the output heights
result.plot(places={"Akureyri": (65.68, -18.09)}, save="hekla_load.pdf")
result.to_geotiff("hekla_load.tif", threshold=0.1)
result.to_geopackage("hekla_load.gpkg", [0.1, 1, 10])   # contours, for QGIS
result.to_netcdf("hekla_result.nc")           # ad.load_result reads it again
result.values_at((65.68, -18.09))             # the load at Akureyri: 0.70 kg/m²
ras = ad.raster(result, resolution=1000.0)    # the total load on a 1 km grid
ad.write_raster("hekla_load_raster.nc", ras)
```

```{image} _static/hekla_load.png
:width: 360px
:alt: The total ash load of the Hekla example
```

The whole script:

```{literalinclude} ../../examples/single_case.py
:language: python
```

## The run from one file

`hekla.toml` also has `[met]` and `[run]` sections, which give the met data
and the output files. With them, one call does the whole run:

```python
result = ad.run("hekla.toml")
```

This solves once, on the grid of the file. To resolve a contour instead, set
`min_load` in `[run]`. See {doc}`parameters`.

The Fortran code runs the same file:

```console
$ ashdisperse hekla.toml --min-load 0.1
```

It chooses the same grids as `resolve_load`. Its raster of the total load matches Python's
to 2e-15 of the peak (see {doc}`fortran`).
