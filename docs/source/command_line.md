# Command line

`ashdisperse` (or `python -m ashdisperse`) runs the model from a parameters
file and met data. It writes maps and, optionally, a GeoTIFF, a raster and
the result:

```console
$ ashdisperse hekla.toml
$ ashdisperse -p hekla.toml -m local -f data/hekla_era5_202405.nc -d "2024-05-03 12:00" \
              --min-load 0.1 -o out --geotiff --threshold 0.1 --save-result
$ ashdisperse -p hekla.toml -m gfs-archive -d "2024-05-03 12:00" -o out
```

As in `ad.run` and the Fortran code, the file's `[met]` and `[run]` sections
are used ({doc}`parameters`), and the options override them: `-m`, `-f` and
`-d` its `[met]` keys, and `--min-load`, `--load-error`, `--contour-tol`,
`--threads`, `--raster`, `--raster-resolution` and `--detail` its `[run]` keys. With
`[[ensemble]]` every member is solved, and the files of each end in `_m001`,
`_m002` and so on. Without a parameter file it asks for the parameters, and
without `[met]` or `-m` for the met data. A setting that does not work is
reported as `AshDisperse error: ...`, with exit status 2.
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

- `FILE` or `-p`, `-m local|netcdf|profile`, `-f`, `-d`, `--min-load`,
  `--contour-tol`, `--load-error`, `--interest-extent`, `--interest-radius`,
  `--threads`, `-o`, `--name`, `--raster`, `--raster-resolution`,
  `--no-timer` and `--detail`.

It also has its own options:

- `--physical` and `--levels` write the physical fields;
- `--gpu` solves on the GPU;
- `--no-spectral` skips the spectral result, when only a raster or the
  physical fields are wanted.

The Python-only options are refused with a message:

- the plotting and GeoTIFF options;
- the download sources (`gfs`, `gfs-archive`, `ecmwf`, `interface`).

Download in Python and pass the file with `-m local -f`. See {doc}`fortran`.
