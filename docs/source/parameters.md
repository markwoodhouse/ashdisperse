# Parameters

A run's parameters are a TOML file in six sections. The Python package
(`ad.load_parameters`, `ad.save_parameters`) and the Fortran code read the
same keys, with the same defaults.

Only these keys are required:

- `[source] latitude` and `longitude`;
- the `[grains]` lists `diameter`, `density` and `proportion`;
- the `[emission]` lists `lower`, `upper` and `Suzuki_k`.

Lists have one entry per grain class. Units are SI: m, s, kg.

The Fortran code also reads `[met]`, `[run]` and `[[ensemble]]` sections,
and the `[solver]` keys `banded` and `met_partition` (below). Python ignores
them; see {doc}`fortran`. `ad.load_parameters` warns about any other section
or key that it doesn't read, such as a misspelt key, which would otherwise
take its default.

## `[source]`: the eruption

| key | default | meaning |
|---|---|---|
| `name` | `""` | a label, used in file names and titles |
| `latitude`, `longitude` | — | the vent (degrees, WGS84) |
| `utmcode` | from the vent | EPSG code of the UTM zone for maps |
| `radius` | 10000 | radius of the Gaussian source in the horizontal (m) |
| `PlumeHeight` | 10000 | height of the plume top above the vent, H (m) |
| `MER` | 1e6 | mass eruption rate (kg/s) |
| `duration` | 18000 | duration of the eruption (s); the load is the settling flux × duration |

## `[grains]`: the grain classes

| key | default | meaning |
|---|---|---|
| `diameter` | — | each class's diameter (m) |
| `density` | — | each class's density (kg/m³) |
| `proportion` | — | each class's share of the mass; the proportions sum to 1 |
| `settling_speed` | from the drag law | optional: given settling speeds (m/s), constant in height |

Settling speeds come from White's drag law in the air of the met profile,
unless given.

## `[emission]`: the source profile of each class

| key | default | meaning |
|---|---|---|
| `lower`, `upper` | — | the heights between which the class is released (m, 0 ≤ lower < upper ≤ H) |
| `profile` | 0 | 0: Suzuki, 1: uniform |
| `Suzuki_k` | — | Suzuki's k: large k concentrates the release near the top |

`ashdisperse.params.Suzuki_k_from_peak` and `Suzuki_peak_from_k` convert between k and
the height of the profile's peak.

## `[physical]`

| key | default | meaning |
|---|---|---|
| `Kappa_h` | 100 | horizontal diffusivity (m²/s) |
| `Kappa_v` | 10 | vertical diffusivity (m²/s): a number, or a list of values at the heights `Kappa_v_z` |
| `Kappa_v_z` | — | heights (m) of a `Kappa_v` profile, strictly increasing; linear between them and constant beyond |
| `Kappa_v_model` | `"none"` | add a turbulent part from the met data: `"boundary-layer"`, `"local"` or `"boundary-layer+local"` |
| `blh`, `u_star`, `heat_flux` | — | boundary-layer height (m), friction velocity (m/s) and upward surface sensible heat flux (W/m²), for `"boundary-layer"` |
| `mixing_length` | — | asymptotic mixing length (m) for `"local"` |
| `g` | 9.81 | gravity (m/s²) |
| `mu` | 1.85e-5 | air viscosity (Pa s) |

With `Kappa_v_model`, the vertical diffusivity is `Kappa_v` (the
background) plus the model's K(z), which the solver evaluates directly.
See {doc}`meteorology`.

## `[solver]`

The defaults suit most cases. The settings that matter most are the
horizontal resolution (`Nx_log2`, `Ny_log2`, or `resolve_load`) and the
area of interest (`interest_radius`).

| key | default | meaning |
|---|---|---|
| `domX`, `domY` | 1.5 | half-widths of each class's periodic domain, in units of its dispersal distance |
| `Nx_log2`, `Ny_log2` | 8 | Fourier modes in x and y: 2^N (`resolve_load` starts here) |
| `grain_N_log2` | `[]` | optional per-class resolution (log2), instead of `Nx_log2`, `Ny_log2` |
| `grain_dom_log2` | `[]` | optional per-class domain doublings: a class's domain is 2^n times the one `domX`, `domY` give (`resolve_load` sets it) |
| `minN_log2`, `maxN_log2` | 4, 8 | the vertical Chebyshev ladder: 2^min to 2^max points per element |
| `epsilon` | 1e-8 | tolerance of the vertical series (relative) |
| `fft_tol` | 1e-10 | Fourier truncation: a class stops after `fft_window` shells of modes below `fft_tol` of its largest |
| `fft_window` | 4 | see `fft_tol` |
| `interest_radius` | 0 | radius of the area of interest (m; 0: none). Ash landing beyond 1.5 times it is not modelled, which makes fine classes far cheaper |
| `interest_extent` | `[]` | the area of interest as a box, `[xmin, xmax, ymin, ymax]` (m from the vent), such as the rasters' extent; replaces `interest_radius`. Ash landing outside the box padded by half the distance of its furthest corner is not modelled, and `resolve_load` resolves the contour inside the box |
| `met_fit_tol` | 0 | largest error of the met profiles (and a `Kappa_v` profile) fitted on each piece of the column; 0: automatic (100 `epsilon`, at least 1e-4 for a profile with more than 64 levels below the plume top) |
| `met_cheb_N` | 33 | largest interpolation size of the met profiles on an element |
| `z_top` | 50000 | height (m) above which the met profiles are held constant; the elements above the plume top end there at the latest (at least 1.5 times the plume height) |
| `element_factor` | 30 | thickness of the layers at the ground and the plume top, in settling-diffusion lengths |
| `element_split` | 5000 | longest lower element, in settling-diffusion lengths (0: no split) |
| `element_min_N_log2` | 0 | first rung of the elements' ladder (0: 32 points if `epsilon` ≤ 1e-10, else 64) |
| `upper_map_factor` | 10 | no longer used (the domain above the plume top is elements with a decay condition at their top). Read so that older files load, with a warning if it isn't 10; no longer written |

The Fortran code also reads two `[solver]` keys that Python ignores, since
it always solves by collocation on the bisection partition:

| key | default | meaning |
|---|---|---|
| `banded` | true | Fortran: solve the elements as banded ultraspherical systems, 8–14 times faster than by collocation; false: by collocation, as Python (the GPU solver always does) |
| `met_partition` | `"auto"` | Fortran: how the met partition is chosen, `"bisect"` or `"cost"` (the least banded solve time); `"auto"` is `"cost"` with `banded`, else `"bisect"` |

With `banded`, the Fortran code's default for `maxN_log2` is 9, not 8. A
file that sets it keeps its value, as every file that `ad.save_parameters`
writes does. With 8, coarse grains in tall plumes (45–50 km) can be reported
as unconverged at `epsilon` = 1e-10, although their results are accurate:
set 9 for them.

See {doc}`method` for what these do.

## `[output]`

| key | default | meaning |
|---|---|---|
| `start`, `stop`, `step` | 0, 40000, 1000 | heights (m) at which concentrations are kept |

## In Python

```python
import ashdisperse as ad

params = ad.load_parameters("hekla.toml")
ad.update_parameters(params, MER=2e6, Kappa_h=200.0, Nx_log2=9, interest_radius=3e5)
ad.save_parameters(params, "hekla_2.toml")
```

`ad.set_parameters()` asks for the parameters interactively.
`ad.copy_parameters(params)` makes an independent copy, for ensembles.
