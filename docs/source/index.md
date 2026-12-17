# AshDisperse

**AshDisperse** solves the steady advection–diffusion–sedimentation equation
for volcanic ash. Given an eruption source and a wind profile, it gives the
ash concentration in the atmosphere and the ash load on the ground for
several grain classes. It is built for proximal to medial deposits:

- hazard maps from ensembles of thousands of runs;
- quick assessments for a single eruption.

The equation is solved with Fourier modes in the horizontal and spectral
(Chebyshev) elements in the vertical. Each grain class is solved on its own
grid, which is refined until the load contour of interest is resolved.

There are two implementations of the same solver:

- **the Python package** (`ashdisperse`): set-up, met data downloads,
  solving, maps, GeoTIFFs, rasters and exceedance probabilities.
- **the Fortran code** (`ashdisperse_fortran`), with an optional GPU solver.
  It reads the same parameter files and met data, and writes results that
  the Python package reads. Use it for large ensembles on a cluster.

The two codes agree to rounding. On the Hekla example, the total load
rasters are 1e-14 of the peak apart.

```{toctree}
:maxdepth: 2
:caption: Using AshDisperse

installation
quickstart
ensembles
maps
parameters
meteorology
command_line
```

```{toctree}
:maxdepth: 2
:caption: More

fortran
method
api
changelog
```
