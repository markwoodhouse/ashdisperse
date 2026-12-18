# Parameters

A run's parameters are a TOML file in six sections. The Python package
(`ad.load_parameters`, `ad.save_parameters`) and the Fortran code read the
same keys, with the same defaults.

Only these keys are required:

- `[source] latitude` and `longitude`;
- the `[grains]` lists `diameter`, `density` and `proportion`;
- the `[emission]` keys `lower`, `upper` and `Suzuki_k`.

Lists have one entry per grain class. Units are SI: m, s, kg.

A file can also have `[met]`, `[run]` and `[[ensemble]]` sections, for the met
data, the outputs and several source scenarios. `ad.run` and the Fortran code
use them ([below](#met-and-run-a-whole-run-in-one-file)). `ad.load_parameters`
does not, but it warns about any other section or key that it doesn't read, such as a misspelt key, which would otherwise take its default.

## `[source]`: the eruption source parameters

| key | default | meaning |
|---|---|---|
| `name` | `""` | a label, used in file names and titles |
| `latitude`, `longitude` | — | the vent (decimal degrees, WGS84) |
| `utmcode` | from the vent latitude and longitude | EPSG code of the UTM zone*. Always the vent's: `ad.load_parameters` warns if a file gives another. |
| `radius` | 10000 | radius of the Gaussian source in the horizontal (m) |
| `PlumeHeight` | 10000 | height of the plume top above the vent, H (m) |
| `MER` | 1e6 | mass eruption rate (kg/s) |
| `duration` | 18000 | duration of the eruption (s); the load is the settling flux × duration |

\* The model assumes a flat Earth.  For mapping this corresponds to a single UTM zone.

## `[grains]`: the grain classes

| key | default | meaning |
|---|---|---|
| `diameter`       | —                 | each class's diameter (m) |
| `density`        | —                 | each class's density (kg/m³) |
| `proportion`     | —                 | each class's share of the mass; the proportions sum to ≤ 1 |
| `settling_speed` | White's drag law* | optional: given settling speeds (m/s), constant in height |

\* Settling speeds come from White's drag law in the air of the met profile, unless a value is given.

### A continuous grain size distribution

`ad.set_grain_distribution` replaces the classes by bins of equal width in φ = −log₂(d) where d is the diameter (in mm), each with its share of the distribution's mass:

```python
# lognormal: mean 2 φ, standard deviation 1.5 φ, from 2 mm (-1 φ) to 8 µm (7 φ)
ad.set_grain_distribution(params, (2.0, 1.5), phi_min=-1, phi_max=7, spacing=0.25)
```

The distribution can also be any function of φ, and so can the `density`.
Every class takes the emission profile of `params`.

The solve time is proportional to the number of classes. If the bins are too
wide, each class leaves a separate lobe in the deposit.

The default, `spacing=0.25` (i.e. 1/4 φ) suits most cases.

Narrower sources need narrower bins.

Fine classes travel far, and a grid of one size for every class rarely
resolves them all: `solve` then warns that some classes are not resolved.
Solve with `ad.resolve_load(params, met, min_load)` (or `[run] min_load`)
instead. It refines each class's grid only as far as the load contour
`min_load` and the load above it need, so that the coarse classes stay on
small grids; see {doc}`method`.

## `[emission]`: the source profile of each class

| key | default | meaning |
|---|---|---|
| `lower`, `upper` | — | the heights between which the class is released (m, 0 ≤ lower < upper ≤ H) |
| `profile` | 0 | 0: Suzuki, 1: uniform |
| `Suzuki_k` | — | Suzuki's k: large k concentrates the release near the top |

Each key is a number, the same for every class, or a list of one value per
class, and the two can be mixed:

```toml
[emission]            # one profile for every class
lower = 0.0
upper = 10000.0
Suzuki_k = 10.0

[emission]            # the same bottom and shape, a top for each class
lower = 0.0
upper = [10000.0, 10000.0, 8000.0, 6000.0, 6000.0]
Suzuki_k = 10.0
```

A list of one value, for several classes, is refused: it is more likely a
list with classes missing. `save_parameters` writes one value per class.

`ashdisperse.params.Suzuki_k_from_peak` and `Suzuki_peak_from_k` convert between k and
the height of the profile's peak.

## `[physical]`: physical parameters

| key | default | meaning |
|---|---|---|
| `Kappa_h` | 100 | horizontal diffusivity (m²/s) |
| `Kappa_v` | 10 | vertical diffusivity (m²/s): a number, or a list of values at the heights `Kappa_v_z` |
| `Kappa_v_z` | — | heights (m) of a `Kappa_v` profile, strictly increasing; linear between them and constant beyond |
| `Kappa_v_model` | `"none"` | add a turbulent part from the met data*: `"boundary-layer"`, `"local"` or `"boundary-layer+local"` |
| `blh`, `u_star`, `heat_flux` | — | boundary-layer height (m), friction velocity (m/s) and upward surface sensible heat flux (W/m²), for `Kappa_v_model = "boundary-layer"` |
| `mixing_length` | — | asymptotic mixing length (m) for `Kappa_v_model = "local"` |
| `g` | 9.81 | gravity (m/s²) |
| `mu` | 1.85e-5 | air viscosity (Pa s) |

\* When `Kappa_v_model` is not `none`, the vertical diffusivity is `Kappa_v` (the
background) plus the model's K(z), which the solver evaluates directly.

See {doc}`meteorology`.

## `[solver]`: settings for the numerical solver

The defaults suit most cases. The settings that matter most are the horizontal resolution (`Nx_log2`, `Ny_log2`, or `resolve_load`) and the area of interest (`interest_radius`).

| key | default | meaning |
|---|---|---|
| `domX`, `domY` | 1.5 | half-widths of each class's periodic domain, in units of its dispersal distance |
| `Nx_log2`, `Ny_log2` | 8 | Fourier modes in x and y: 2^N (`resolve_load` starts here) |
| `grain_N_log2` | `[]` | optional per-class resolution (log2), instead of `Nx_log2`, `Ny_log2` |
| `grain_dom_log2` | `[]` | optional per-class domain doublings: a class's domain is 2^n times the one `domX`, `domY` give (`resolve_load` sets it) |
| `banded` | true* | use banded ultraspherical method (if true) or dense Chebyshev collocation (if false) which is ~20–30 times slower |
| `minN_log2`, `maxN_log2` | 4, 9 | the vertical Chebyshev ladder: 2^min to 2^max coefficients per element. `maxN_log2` is 8 by default with `banded = false` |
| `epsilon` | 1e-8 | tolerance of the vertical series (relative) |
| `fft_tol` | 1e-10 | Fourier truncation: a class stops after `fft_window` shells of modes below `fft_tol` of its largest |
| `fft_window` | 4 | see `fft_tol` |
| `interest_radius` | 0 | radius of the area of interest (m; 0: none). Ash landing beyond 1.5 times it is not modelled, which makes fine classes far cheaper |
| `interest_extent` | `[]` | the area of interest as a box, `[xmin, xmax, ymin, ymax]` (m from the vent), such as the rasters' extent; replaces `interest_radius`. Ash landing outside the box padded by half the distance of its furthest corner is not modelled, and `resolve_load` resolves the contour inside the box |
| `met_fit_tol` | 0 | largest error of the met profiles (and a `Kappa_v` profile) fitted on each piece of the column; 0: automatic (100 `epsilon`, at least 1e-4 for a profile with more than 64 levels below the plume top) |
| `met_partition` | `"auto"` | how the pieces of the met profiles are chosen: `"cost"` (the least banded solve time) or `"bisect"`; `"auto"` is `"cost"` with `banded`, else `"bisect"` |
| `met_cheb_N` | 33 | largest interpolation size of the met profiles on an element |
| `z_top` | 50000 | height (m) above which the met profiles are held constant; the elements above the plume top end there at the latest (at least 1.5 times the plume height) |
| `element_factor` | 30 | thickness of the element layers at the ground and the plume top, as a multiple of the settling-diffusion length** κ_v/W_s (dimensionless); at most a third of the plume height |
| `element_split` | 5000 | longest element below the plume top, as a multiple of the settling-diffusion length κ_v/W_s (dimensionless; 0: no limit). Longer elements are split into equal parts. Matters only for coarse grains at small `Kappa_v` |
| `element_min_N_log2` | 0 | first rung of the elements' ladder (0: 32 points if `epsilon` ≤ 1e-10, else 64) |

\* the Fortran code's GPU solver always has `banded = false`

\*\* The settling-diffusion length κ_v/W_s (m) is the ratio of the vertical diffusivity to the settling speed, both at the plume top, for each grain class.

A file that sets `maxN_log2` keeps its value, as every file that `ad.save_parameters` writes does. With `banded` and `maxN_log2 = 8`, coarse grains in tall plumes (45–50 km) can be reported as unconverged at `epsilon` = 1e-10, although their results are accurate: set `maxN_log2 = 9` for them.

### Deprecated settings, read so that older files load:
| deprecated key | default | meaning |
|---|---|---|
| `upper_map_factor` | 10 | the domain above the plume top is elements with a decay condition at their top. A warning is issued if it isn't 10; no longer written |

See {doc}`method` for what these do.

## `[output]`: settings for the model output

| key | default | meaning |
|---|---|---|
| `start`, `stop`, `step` | none | heights (m) at which concentrations are kept: `start`, `start` + `step`, ... and then `stop`, whether or not it is a whole number of steps away. `stop` = `start` keeps that height alone |

This section is optional. Without it, only the ground is kept: the ash load,
the settling flux and the ground concentration. They are the same either way.
Heights are needed only for `plot_heights`, `plot_isosurface` and
`field("conc", z=...)`, and they take most of the memory and of the result's
file. For a run with 33 heights, leaving them out cut the file from 133 MB to
9 MB. If only some of the three keys are given, the others are 0, 40000 and
1000.

(met-and-run-a-whole-run-in-one-file)=
## `[met]` and `[run]`: a whole run in one file

```python
result = ad.run("hekla.toml")
```

`ad.run` does what the Fortran code does with the same file. It reads the met
data named in `[met]`, solves, writes the files named in `[run]` and returns
the result. Files named in the parameter file are relative to the current
directory.

| `[met]` key | meaning |
|---|---|
| `source` | `"netcdf"`: an ERA5 or GFS file; `"profile"`: a text profile (see {doc}`meteorology`). In Python also the downloads `"ecmwf"`, `"gfs"` and `"gfs-archive"` |
| `file` | the met file (for a download, where it is written) |
| `datetime` | `"YYYY-MM-DD HH:MM"` (UTC) |
| `latitude`, `longitude` | where the profile is taken (default: the vent) |
| `surface_file` | an ERA5 single-level file that gives `blh`, `u_star` and `heat_flux` for `Kappa_v_model`, unless `[physical]` does |

| `[run]` key | default | meaning |
|---|---|---|
| `output` | | the result (`ad.load_result` reads it) |
| `raster_output` | | the total load on one grid (`ad.load_raster` reads it) |
| `raster_resolution` | 1000 | its spacing (m) |
| `raster_extent` | the area of interest, else the box of the `min_load` contour | `[xmin, xmax, ymin, ymax]`, m from the vent |
| `min_load` | | resolve this contour (kg/m²) of the total load with `resolve_load`, instead of solving once |
| `load_error`, `contour_tol`, `contour_tol_rel`, `max_N_log2`, `max_memory_GB` | as `resolve_load`'s | its other settings |
| `threads` | all | the number of threads |
| `detail` | false | also print `resolve_load`'s estimates and self-checks, and each class's emission that the area of interest leaves out (`verbose="detail"`) |

Each `[[ensemble]]` table is one member: the parameters above with any of
`MER`, `duration`, `proportion`, `lower`, `upper`, `profile` and `Suzuki_k`
replaced. As in `[emission]`, `lower`, `upper`, `profile` and `Suzuki_k` are
each a number for every class or a list of one value per class. `ad.run` then returns a list of results. The output files are
`name_m001.nc`, `name_m002.nc` and so on, and the raster holds every member.

The Fortran code differs in three ways:

- it writes a result (`ashdisperse_result.nc`) even without `output`;
- it solves the members together, sharing the vertical factorisations
  ({doc}`ensembles`);
- it has some `[run]` keys of its own: `physical_output`, `levels`,
  `met_profile_output` and `gpu`, which `ad.run` ignores with a warning, and
  `xScale` and `yScale`, which it refuses.

## In Python

```python
import ashdisperse as ad

params = ad.load_parameters("hekla.toml")
ad.update_parameters(params, MER=2e6, Kappa_h=200.0, Nx_log2=9, interest_radius=3e5)
ad.save_parameters(params, "hekla_2.toml")
```

`update_parameters` takes any key of the `[source]`, `[emission]`, `[solver]`,
`[physical]` and `[output]` sections (but `utmcode`, which follows from the
vent), and
changes `params` itself. It reads them as a parameter file is read, and checks
the whole set: a change that leaves it inconsistent is refused, and `params`
stays as it was. `help(ad.update_parameters)` lists the keys.

Changing `PlumeHeight` also moves the top of any emission profile that reaches
the plume top; the other profiles stay where they are.

The emission profiles can be given as `emissions`: a dict, one profile for
every class, or a list of dicts, one for each class:

```python
ad.update_parameters(params, emissions={"lower": 0.0, "upper": 9e3, "Suzuki_peak": 8e3})
ad.update_parameters(params, Suzuki_k=8)      # every class; the rest as they were
```

`ad.set_parameters()` asks for the parameters interactively.
`ad.copy_parameters(params)` makes an independent copy, for ensembles.
