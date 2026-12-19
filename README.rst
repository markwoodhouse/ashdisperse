AshDisperse
===========

**AshDisperse** solves the *steady-state* advection-diffusion-sedimentation
equation for volcanic ash, for a model eruption emission profile in a real
wind field.  It gives the ash load on the ground and the concentration in
the atmosphere for several grain classes.  The solver is designed to be fast
while solving the equation accurately (Fourier modes in the horizontal,
Chebyshev spectral elements in the vertical), so that it can run hazard
ensembles of thousands of members.

A Fortran port of the solver, with an optional GPU solver, reads the same
parameter files and met data and writes results this package reads.  From
0.10.0 the two codes share their MAJOR.MINOR version: both are raised when the
parameter files, the result files or the results change, so a Python 0.10.x
reads and writes the same files, and gives the same results, as a Fortran
0.10.x.  The PATCH number of each is its own.

The documentation is in ``docs/`` (build it with ``make -C docs html``;
``.readthedocs.yaml`` configures Read the Docs), and examples are in
``examples/``.

Installation
------------

Install AshDisperse in a virtual environment.  With conda, install the
compiled dependencies from conda-forge first::

    conda install -c conda-forge numpy numba tbb netcdf4 rasterio geopandas cfgrib
    pip install ashdisperse

On an Apple silicon Mac, install ``llvm-openmp`` instead of ``tbb`` (numba
has no tbb threading layer there).

A single run
------------

.. code-block:: python

    import ashdisperse as ad

    params = ad.load_parameters("examples/hekla.toml")
    met = ad.set_met(params, source="local", met_filename="examples/data/hekla_era5_202405.nc",
                     datetime="2024-05-03 12:00")
    result, resolution = ad.resolve_load(params, met, min_load=0.1)
    result.plot()
    result.to_geotiff("hekla_load.tif", threshold=0.1)

Met data can also be downloaded: ``source="ecmwf"`` (ERA5, needs a CDS
account), ``"gfs"`` (GFS forecast) or ``"gfs-archive"`` (GFS, 2021 onwards).

Command line
------------

``ashdisperse`` (or ``python -m ashdisperse``) runs the model from a
parameters file and met data and writes ash-load maps, and optionally a
GeoTIFF, a raster and the result (NetCDF)::

    ashdisperse -p hekla.toml -m local -f era5.nc -d "2024-05-01 12:00" \
                -o out --geotiff --threshold 0.1 --save-result

Without ``-p`` the parameters, and without ``-m`` the met data, are asked
for.  ``ashdisperse --help`` lists the options.

Ensembles
---------

``ad.raster`` puts the total load of many runs on one grid, and
``ad.exceedance`` gives the probability of reaching each load level.
``ad.combine_rasters`` combines runs made separately, such as Fortran runs on
a cluster.  See ``examples/ensemble.py`` and ``examples/fortran_ensemble.sh``.

Jupyter notebook example
------------------------

Installing AshDisperse also installs an example Jupyter notebook and a
command, ``ashdisperse_nb``, that opens it.
