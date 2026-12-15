# Command line

`ashdisperse` (or `python -m ashdisperse`) runs the model from a parameters
file and met data. It writes maps and, optionally, a GeoTIFF, a raster and
the result:

```console
$ ashdisperse -p hekla.toml -m local -f data/hekla_era5_202405.nc -d "2024-05-03 12:00" \
              --min-load 0.1 -o out --geotiff --threshold 1e-3 --save-result
$ ashdisperse -p hekla.toml -m gfs-archive -d "2024-05-03 12:00" -o out
```

Without `-p` it asks for the parameters, and without `-m` for the met data.
Problems are reported on standard error as `AshDisperse warning: ...`, for
example a grain class that its grid does not resolve.

```{argparse}
:module: ashdisperse.__main__
:func: _parser
:prog: ashdisperse
```

## The Fortran command line

The Fortran executable takes the same options wherever they apply, so a
Python parameter file and command line run unchanged:

- `-p`, `-m local|netcdf|profile`, `-f`, `-d`, `--min-load`,
  `--contour-tol`, `--load-error`, `--interest-extent`, `--interest-radius`,
  `--threads`, `-o`, `--name`, `--raster`, `--raster-resolution` and
  `--no-timer`.

It also has its own options:

- `--physical` and `--levels` write the physical fields;
- `--gpu` solves on the GPU;
- `--no-spectral` skips the spectral result, when only a raster or the
  physical fields are wanted.

The Python-only options are refused with a message:

- the plotting and GeoTIFF options;
- the download sources (`gfs`, `gfs-archive`, `ecmwf`, `interface`).

Download in Python and pass the file with `-m local -f`. See {doc}`fortran`.
