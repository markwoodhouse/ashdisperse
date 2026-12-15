# Fortran and GPU solver

`ashdisperse_fortran` is a port of the solver to Fortran 2008 with OpenMP.
It has an optional GPU (CUDA) solver for the vertical solves. It has no
plotting or interactive input: it reads the same parameter files and met
data as the Python package, and writes NetCDF files that the Python package
reads. Use it for large ensembles.

## Build

It needs gfortran (with OpenMP), OpenBLAS, NetCDF-Fortran and FFTW3. On
Debian or Ubuntu these are `libopenblas-dev`, `libnetcdff-dev` and
`libfftw3-dev`.

With [fpm](https://fpm.fortran-lang.org):

```console
$ make build      # the executable is ./ashdisperse
$ make test
```

With CMake 3.21 or later (for example on a cluster):

```console
$ cmake -B build-cmake -DCMAKE_BUILD_TYPE=Release
$ cmake --build build-cmake -j
$ ctest --test-dir build-cmake
```

For the GPU solver, add `-DASHDISPERSE_GPU=ON` (and `-DCUDA_ROOT=...` if
CUDA is not found). No CUDA compiler is needed: the kernels are compiled at
start-up by NVRTC. The GPU node needs only the NVIDIA driver. Use
double-precision data-centre cards (V100, A100, H100).

## Run

```console
$ ashdisperse hekla.toml
$ ashdisperse -p hekla.toml -m local -f era5.nc -d "2024-05-03 12:00" --min-load 0.1 -o out --name run
$ ashdisperse hekla.toml --gpu
```

The command-line options override the file's `[met]` and `[run]` sections:

```toml
[met]
source = "netcdf"               # a pressure-level NetCDF file, or "profile" (a text profile)
file = "era5.nc"
datetime = "2024-05-03 12:00"   # the nearest time step (UTC)

[run]
threads = 8                     # default: every OpenMP thread
output = "result.nc"            # the spectral result: ashdisperse.load_result
physical_output = "ashload.nc"  # optional: each class's fields on its own grid
levels = false                  #   with the concentration at the output heights
min_load = 0.1                  # optional: resolve_load to this contour (kg/m²)
raster_output = "load.nc"       # optional: total load on one grid (ashdisperse.load_raster)
raster_resolution = 1000.0      #   its spacing (m)
gpu = false                     # the vertical solves on the GPU
```

The `netcdf` source reads every layout the Python package downloads (ERA5,
the GFS forecast and the GFS archive; see {doc}`meteorology`).

## Outputs in Python

```python
import ashdisperse as ad

result = ad.load_result("result.nc")     # an AshDisperseResult: plot, to_geotiff, values_at ...
ras = ad.load_raster("load.nc")          # ash_load(member, y, x)
```

## Agreement with Python

Both codes:

- read the same met profile (to 1e-16) from ERA5, older ERA5, GFS forecast
  and GFS archive files;
- integrate the same settling trajectories for the domain sizes and the
  area of interest's emission cuts and gaps;
- truncate the Fourier series the same way;
- choose the same grids in `resolve_load`.

They solve the vertical elements differently. Python uses collocation, and
so does the GPU solver. On the CPU the Fortran code uses a faster banded
method by default (`[solver] banded`, see {doc}`parameters`), and the two
then agree to about `epsilon`. At ε = 1e-8 and 128², the Fortran code's two
methods differ by up to 3e-9 of each class's peak on Hekla. They differ by up
to 7e-8 for coarse grains in 45–50 km plumes, where the error is
collocation's; at ε = 1e-10 the difference there is 2e-11.

For agreement to rounding, set `banded = false` in the parameter file. The
figures below are for collocation in both codes.

On the Hekla example (128², ε = 1e-8, each code with its own met reading),
the Fourier coefficients agree to 6e-15 (1 mm) to 3e-13 (30 µm) of each
class's peak. With `resolve_load`, the rasters of the total load agree to
1e-14 of the peak. On a Merapi member with emission gaps (wind turning
with height), the loads agree to 2e-11.

## Performance

The Hekla example at 128² takes about 1 s to solve in Fortran (11 s with
`banded = false`) and 14 s in Python. These times are on a 4-core/8-thread
Xeon W-2125, with Python timed after the first, compiling call, and the
Fortran code built for the machine
(`make build EXTRA_FLAGS="-march=native -mprefer-vector-width=512"`; about
2 s with the default flags).

For ensembles:

- **Source scenarios** (`[[ensemble]]`) share the vertical factorisations.
  On Hekla at 128², 4 scenarios take 2.2 s and 16 take 6.7 s, against 17 s
  for 16 separate runs.
- **On the GPU** (by collocation, against collocation on the CPU), a V100
  solves the slowest member of the Sunda study
  (Krakatau VEI 5, Kappa_v = 1 m²/s) in 123 s. The same member takes 408 s
  on 16 threads of a Xeon Gold 6126 node, and 694 s on 8 threads of the
  Xeon W-2125.

The Fortran repository's `README.md` has the details: build options, the
library interface, the GPU's environment variables, and the benchmark
records.
