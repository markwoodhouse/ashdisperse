# Installation

AshDisperse needs Python 3.11 or later. Install it into a virtual
environment, for example a conda environment.

With conda, install the compiled dependencies from conda-forge first:

```console
$ conda create -n ash -c conda-forge python=3.12 numpy numba tbb netcdf4 rasterio geopandas cfgrib
$ conda activate ash
```

On an Apple silicon Mac, install `llvm-openmp` instead of `tbb`:

```console
$ conda create -n ash -c conda-forge python=3.12 numpy numba llvm-openmp netcdf4 rasterio geopandas cfgrib
```

`tbb` and `llvm-openmp` provide numba's threading layers, which run the
solver in parallel. AshDisperse uses tbb where numba has it, and otherwise
numba's default: OpenMP if `llvm-openmp` is installed, or else numba's own
`workqueue` layer. numba has no tbb layer on Apple silicon Macs; there,
OpenMP solves the Hekla example about 10% faster than `workqueue`.

Then install AshDisperse from PyPI:

```console
(ash) $ pip install ashdisperse
```

Or, for the current version, install from a clone of the repository (`-e`
makes the installation follow the clone):

```console
(ash) $ git clone https://github.com/markwoodhouse/ashdisperse.git
(ash) $ pip install -e "ashdisperse[test,docs]"
```

If you will commit to the clone, set up once the filter that strips the
notebooks' outputs (`.gitattributes`), so that running a notebook does not
count as a change:

```console
(ash) $ pip install nbstripout
(ash) $ cd ashdisperse && nbstripout --install
```

## First run

AshDisperse uses [Numba](https://numba.pydata.org/) to compile its solver to
machine code. The first solve in a new environment compiles it, which takes
a minute or two. The compiled code is stored, so later sessions start in a
few seconds. `ashdisperse.initialize()` runs a small case to compile ahead of
time.

The compiled code is stored in the user's cache folder
(`~/.cache/ashdisperse` on Linux, `~/Library/Caches/ashdisperse` on macOS,
`%LOCALAPPDATA%\ashdisperse` on Windows), or in `$NUMBA_CACHE_DIR` if it is
set. There is one folder, of about 25 MB, for each version of AshDisperse's
compiled source, of Python and of numba, so after an update the code is
compiled again by itself. The four last used are kept. `ashdisperse_clean`
removes them all, with the files that earlier versions (0.10.0 and before)
stored next to the package's modules.

The number of threads is set with `ashdisperse.config.set_num_threads(n)`,
or with `--threads` on the command line. By default every CPU is used.

## Met data downloads

- **ERA5** is downloaded from the
  [Copernicus Climate Data Store](https://cds.climate.copernicus.eu). You need
  an account, with your API key in `~/.cdsapirc` (see the CDS instructions).
- **GFS** forecasts (UCAR THREDDS server) and the GFS archive (NOAA on AWS)
  need no account.

## Tests

```console
(ash) $ pytest                                   # about 5 minutes
(ash) $ ASHDISPERSE_NETWORK_TESTS=1 pytest tests/test_met.py -k download   # live downloads
```

## Fortran code

The Fortran code is a separate repository. It needs gfortran with OpenMP,
OpenBLAS, NetCDF-Fortran and FFTW3. See {doc}`fortran`.
