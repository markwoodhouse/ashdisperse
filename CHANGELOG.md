<!-- Types of changes

    Added for new features.
    Changed for changes in existing functionality.
    Deprecated for soon-to-be removed features.
    Removed for now removed features.
    Fixed for any bug fixes.
    Security in case of vulnerabilities. -->


# Changelog
All notable changes to this project will be documented in this file.

## [Unreleased]

A banded solver of the vertical equations, the Fortran code's, makes solves
19 to 30 times faster. Sessions start in seconds: the compiled code is now
found again.

### Added
- **`exceedance` reads raster files one at a time, and scales members.** It
  takes a raster, or a list of rasters or raster file names, read in turn
  (`workers` at once) so that thousands of runs need the memory of one
  raster: all 3,650 Krakatau rasters at once would need about 33 GB. `scale`
  multiplies each member's load (the load is linear in the erupted mass), one
  value per member or a list of draws that share its weight. Sunda's own
  exceedance loop does both.
- `ad.run("hekla.toml")` does a whole run from one parameter file, as the
  Fortran code does: it takes the met data from its `[met]` section, solves
  (or resolves the contour `min_load`), and writes the files that `[run]`
  names. `[[ensemble]]` members are solved one by one. Misspelt keys of these
  sections are now reported, as those of the others are.
- `met.read_profile` reads a met profile from a text file, in the Fortran
  code's format.
- **The banded solver** (`[solver] banded`, default true;
  `ashdisperse.core.banded`). It solves the same equations on the same
  elements as the collocation solver, by the ultraspherical method of Olver
  and Townsend: an element's system has 2m + 7 diagonals, m the degree of
  its met profiles, instead of being dense. Eight modes are solved at once,
  with explicit vector instructions (`ashdisperse.spectral.simd`).
  - Same method and defaults as the Fortran code. On seven cases (Hekla, and
    Krakatau and Galunggung plumes of 4 to 50 km) at `epsilon` = 1e-8 and
    1e-10, the ground coefficients of the two agree to 3e-12 of each class's
    peak.
  - Solve times at 128², 8 threads (Xeon W-2125), after the first, compiling
    call:

    | case | ε = 1e-8: collocation | banded | ε = 1e-10: collocation | banded |
    |---|---|---|---|---|
    | Hekla, 2024-05-03 | 15.3 s | 0.58 s | 20.7 s | 0.81 s |
    | Hekla, 2026-01-01 | 16.2 s | 0.59 s | 21.5 s | 0.73 s |
    | Hekla, `Kappa_v_model` | 17.8 s | 0.77 s | 17.2 s | 0.89 s |
    | Krakatau VEI 2, 4 km | 13.6 s | 0.46 s | 12.8 s | 0.56 s |
    | Krakatau VEI 4, 15 km | 26.5 s | 1.07 s | 41.3 s | 1.49 s |
    | Galunggung VEI 5, 45 km | 69.7 s | 3.11 s | 130 s | 4.79 s |
    | Krakatau VEI 5, 50 km | 63.7 s | 2.70 s | 116 s | 4.33 s |

  - `banded = false` solves by collocation, as before.
- `ad.set_grain_distribution` sets the grain classes of a continuous grain
  size distribution, in bins of equal width in phi (by default 1/4).
- `MetRepo.times` lists the time steps in a met repository, and
  `MetRepo.sample` draws from them without reading the profiles. `retrieve`
  and `sample` take a `seed`, and `replacement=False` to draw no time twice.
- **Maps for publication, and for QGIS** (`ashdisperse.maps`):
  - `ad.plot_map` draws a run's load, a member of a raster, exceedance
    probabilities (a panel for each level) or a GeoTIFF, over the coast, with
    other map layers, named places, and named classes;
  - `ad.write_geotiff`, `ad.write_geopackage` and `result.to_geopackage` write
    them for a GIS, with styles that give them the same classes and colours in
    QGIS; `result.to_geotiff` has `levels` for this;
  - `ad.load_at_probability` gives the load that is reached with a given
    probability;
  - `ad.exceedance` takes a dict of named levels;
  - the coast is Natural Earth's at 1:10m (public domain), and comes with the
    package (1.8 MB).
- `UnresolvedLevelWarning`: a map, a GIS file or `ad.exceedance` has a level
  below the load that `resolve_load` resolved (its `min_load`). That load is
  `result.resolved_load`, saved in result and raster files.
- `[solver] met_partition` (`"auto"`, `"bisect"` or `"cost"`), as in the
  Fortran code: how the met profiles' partition is chosen. `"cost"`, the
  default with `banded`, takes the pieces that the banded solver solves in
  the least time.

### Changed
- **`resolve_load` says what it does in plain words.** A headline (the
  contour and the accuracy asked for), one line per solve (the grid of the
  class just refined, and how close the contour and load are), and a verdict
  with the grids, instead of lists of 2^N grids, every class's load errors
  and octave ratios. Classes are named by diameter ("72 µm"), and distances
  under 1 km are in m. `verbose="detail"` keeps the estimates, self-checks
  and per-class table; `info.summary()` gives the verdict.
  - The area of interest is one line, with the share of the erupted mass
    that is not modelled (each class's with `"detail"`). The far-travel note
    is one line, printed once: "6 classes (8.2 to 39 µm) travel more than
    1,000 km (up to about 1,100 km)" (it gave one line per class, with the
    diameter to 17 digits); the method docs say why it matters. It leaves
    out the classes an area of interest drops entirely, which are not
    modelled however far they would travel.
  - Percentages are never in exponent form: 99.6% printed as "1e+02%".
  - A step line is printed once per solve: when a class's estimate could
    not be checked (at `max_N_log2`), the same line was printed again.
  - The Fortran port prints the same lines (its `detail` flag is
    `verbose="detail"`).
  - `--detail` on both command lines, or `[run] detail = true` in the
    parameter file (`ad.run` and the Fortran code), prints the detailed
    output.
  - The resolution-limit and wrap-around warnings say what is wrong and what
    to raise in plain words; the wrap-around warning lists the five classes
    with most load at the edge.
- **The command line reads `[met]` and `[run]`, as `ad.run` and the Fortran
  code do**, and its options override them: `ashdisperse hekla.toml` runs the
  file. The file may be given as `FILE` or `-p FILE`, `-m` also takes
  `netcdf` and `profile`, and an `[[ensemble]]` gives each member its files.
  Settings that do not work are reported as `AshDisperse error: ...` with
  exit status 2. A file without `[met]`, and no `-m`, asks for the met data
  as before.
- `solve` no longer samples the source on the grid only to discard it
  (`solver.source_fourier` gives the Fourier coefficients alone): for 32
  classes at 1024², the peak while building the source falls from 856 MB to
  570 MB. The coefficients are unchanged, bit for bit.
- **A smaller top level.** `raster_axes`, `raster_box` and `raster_load`
  (now in `ashdisperse.raster`), `emission_bands`, `cut_fraction`,
  `estimate_dispersal_distance` and `advected_settling_trajectories`
  (`ashdisperse.interest`), `Kappa_v_model_table` and
  `surface_layer_from_netcdf` (`ashdisperse.met.diffusivity`),
  `legacy_normalisation_factors` (`ashdisperse.core.results`), `setup`
  (`ashdisperse.ashdisperse`), and `save_inputs` and `load_inputs`
  (`ashdisperse.interface`) are no longer in `ad.`: the old names still work,
  with a `DeprecationWarning`, until 1.0. `ad.utm_epsg(lat, lon)` gives the
  EPSG code of the UTM zone the package works in.
- **One emission profile for every grain class.** Each key of `[emission]`
  (`lower`, `upper`, `profile`, `Suzuki_k`) is now a number, the same for
  every class, or a list of one value per class, and the two can be mixed;
  so are those of an `[[ensemble]]` member. A list of one value for several
  classes is refused. The Fortran code reads the same.
  - `update_parameters` takes these keys too (`Suzuki_k=8` changes every
    class), and `emissions` can be one dict, a profile for every class.
    New grains need their emission in the same call; a key not given keeps
    its value if it is the same for every class.
- **`extent` is `(xmin, xmax, ymin, ymax)` everywhere.** `result.field`,
  `result.plot`, `contours`, `to_geotiff` and `to_geopackage` took
  `(xmin, ymin, xmax, ymax)`, unlike `[solver] interest_extent`, `raster`,
  `resolve_load` and `[run] raster_extent`; they now take the same order.
  Change any calls that give `extent` to these: an extent in the old order
  is refused when it is not a box in the new order, but not otherwise.
  (`bounds`, in degrees, stays `(west, south, east, north)`, as in
  GeoPandas.)
- **The messages about the emission that the area of interest cuts out are
  printed once.** `resolve_load` and `ad.run` printed them at every solve and
  refinement; now each one is printed once, and `ad.run(quiet=True)` and
  `resolve_load(verbose=False)` leave them out (the warning about ash lost
  in thin bands is still shown once). A plain `solve` prints them as before.
- **`update_parameters` takes every key of the `[source]`, `[solver]`,
  `[physical]` and `[output]` sections**, with `element_min_N_log2`,
  `element_split` and `grain_dom_log2` added, and has a docstring.
  - It reads the changes as a parameter file is read, with the same
    conversions and checks, so a key added to the parameter file needs no
    change here. The docstring lists the keys.
  - The whole set is checked: a change that leaves it inconsistent, such as
    an emission top above a lowered plume top, fails at the call rather
    than at the solve, and leaves the parameters as they were. Some error
    messages now come from the parameter classes ("In SourceParameters,
    MER must be positive").
  - A misspelt key is refused with a suggestion (`MRE`: "did you mean
    'MER'?").
  - `blh`, `u_star`, `heat_flux` and `mixing_length` are kept while
    `Kappa_v_model` is "none", for a model set later.
- **Output heights are optional, and there are none by default.** A parameter
  file without an `[output]` section, and `OutputParameters()`, used to keep
  concentrations at 41 heights up to 40 km; now only the ground is kept. Its
  values are the same, with much smaller results: 9 MB instead of 133 MB for
  a run with 33 heights. Give `[output]` to keep heights, for `plot_heights`,
  `plot_isosurface` and `field("conc", z)`. `refine` takes the heights it
  needs from the previous result, and solves every mode again if it has not
  all of them. `ad.set_parameters` asks whether to keep any. The Fortran code has the same change.
- **Sessions start quickly.** In a new process with the code already
  compiled, importing the package and solving the Hekla example takes 3.5 s
  instead of 81 s, and nothing is compiled. The first time of all takes 80 s
  instead of 105 s (Xeon W-2125, numba 0.62). Results are the same, bit for
  bit.
  - The parameter classes, `MetData`, `ChebContainer` and
    `VelocityContainer` are ordinary Python classes
    (`ashdisperse.records`), no longer numba `jitclass`es. numba names a
    `jitclass` by its address in memory, so it never found the code compiled
    for one again, and compiled it in every process.
  - Their lists (grain diameters, emission altitudes, ...) are Python lists,
    not numba typed lists, and they can be copied and pickled.
- **The compiled code has its own folder, of limited size**
  (`ashdisperse.numba_cache`): `~/.cache/ashdisperse` on Linux,
  `~/Library/Caches/ashdisperse` on macOS, `%LOCALAPPDATA%\ashdisperse` on
  Windows, or `$NUMBA_CACHE_DIR` if it is set.
  - Each version of the compiled source, Python and numba has a folder of
    about 25 MB, and the four last used are kept. Before, every process added
    files next to the package's modules that were never removed.
  - A change to any module with compiled functions compiles the code again.
    Before, numba looked only at the file of the function called, and could
    run old versions of the functions it uses from other files.
  - `ashdisperse_clean` removes these folders too. Run it once after updating
    to remove the files that earlier versions left next to the modules.
- The volcano list is read when it is first needed, not on import, and in
  0.02 s instead of 8 s.
- numba stores the compiled standard-atmosphere, interpolation and UTM zone
  functions, which took 4 s to compile on every import.
- `maxN_log2` is 9 by default with `banded`, and 8 without. Its convergence
  test is at a tenth of `epsilon`, and coarse grains in plumes of 45-50 km
  need N = 512 at `epsilon` = 1e-10. A file that sets `maxN_log2` keeps its
  value, as every file that `save_parameters` writes does.
- Ground results at the default `epsilon` (1e-8) differ from those of
  earlier versions by less than `epsilon`, or by up to 7 `epsilon` for
  coarse grains in plumes of 45-50 km, where the collocation results were
  that far off.
- Result files record `banded` and `met_partition`. Files without them are
  read as `banded = false`, as they were solved by collocation.
- `config.set_chunk_size` applies to the collocation solver only.
- `upper_map_factor`, unused since 0.10.0:
  - `load_parameters` and `update_parameters` warn if it is set to
    anything but 10;
  - `save_parameters` and result files no longer write it (the Fortran
    code reads files without it).
- The interactive solver summary (`set_parameters`, the command line
  without `-p`) shows the vertical solver, `met_fit_tol` (automatic: 100
  `epsilon`) and `z_top`.
- `MetRepo` samples the time steps that are in the files:
  - with no `hours` set it uses all the hours in the files, not only 00 UTC;
  - files whose grid does not hold the point are left out, with a warning;
  - the profiles are given with the altitude increasing, and with the `file`
    and `time` of each;
  - the `filetype` argument, whose "grib" could not be read, and the
    `dataframe` property, which was never set, are removed.
- `result.plot` draws the coast under the field (`background=None` for none),
  in solid colours, from yellow to dark (`cmap="viridis_r"`), and takes the
  layers, places, bounds and axes of `ad.plot_map`.
- `plot_heights` has the same colours as `result.plot`.
- `ad.raster` and `ad.exceedance` give the `easting`, `northing` and `crs` that
  `ad.load_raster` does.
- After `resolve_load`, the default classes of a map start at its `min_load`.
- With an area of interest, `result.plot`, `plot_heights`, `field`, `contours`,
  `to_geotiff`, `to_geopackage` and `webmap` stop at its box by default; give
  `extent` for more. Outside it the ash is not all modelled, and some of what
  they showed was from the next period of the domain.
- Functions that nothing called are removed, and the dependencies on `seaborn`
  and `utm`. Those without a leading underscore were
  `NetcdfMet.get_point` (use `extract`), `print_model_parameters`,
  `print_source_parameters`, `get_gvp_primary_list`, `netCDF_to_Met` (use
  `MetProfile_to_Met`), `compat_warning`, `ChebMat`, `cheb_val_p1`,
  `source_xy_dimless_flat`, and in `ashdisperse.utilities` `log_steps`,
  `lin_levels`, `plot_rowscols`, `pad_window`, `webmerc` and `wgs84`.
- The helpers of `ashdisperse.mapping` that nothing used (basemaps, scale bar,
  north arrow, OpenStreetMap roads and buildings, places) are removed, and
  with them the dependency on `osmnx`: `ad.plot_map` has what they were for.
  `latlon_to_utm_epsg` and `BindColormap` are kept.
- `windrose` is an optional dependency, for `plot_windroses`:
  `pip install "ashdisperse[windrose]"`.
- The type stubs of the parameter classes (`params/*.pyi`) are removed. Editors
  read the classes themselves, now that they are ordinary Python classes.
- Docs: how the elements are solved, the agreement with the Fortran code and
  the solve times of both.

### Removed
- The old forms `update_parameters(params, met, ...)` and
  `refine(result, parameters, met_data)`, deprecated in 0.9.0: every
  setting of `update_parameters` is by keyword, and `refine` takes
  `(parameters, met_data, previous)`. The old `refine` order is refused
  with a message saying so.

### Fixed
- Loading met data no longer warns, hundreds of times in a session, that
  units are stripped (`UnitStrippedWarning`): the heights derived from
  geopotential are kept as plain values in m, and the profiles are taken
  with their units directly. The profiles are the same, bit for bit.
- A `Kappa_v_model` with a zero `mixing_length` or `blh` is refused before
  the model is evaluated with it (a division by zero first).
- **The winds are turned from true north to the grid north of the vent's UTM
  zone.** Before, the deposit was turned about the vent by the angle between
  them: 0.9° for Ruapehu, 1.2° for Hekla, at most 3°. Its shape does not
  change, but the load at a place near the edge of a narrow deposit can: at
  Akureyri, in the Hekla example, from 0.47 to 0.70 kg/m². Results keep the
  angle (`result.grid_north`), and `refine` solves all the modes of an older
  result again. The Fortran code has the same change.
- Collocation solves (`banded = false`) took minutes instead of seconds if
  something had loaded scipy's linear algebra before `ashdisperse` was
  imported: OpenBLAS or MKL then used all the CPUs in each of the solver's
  threads. A solve now gives them one thread, and restores their number
  after it. This needs `threadpoolctl`, a new dependency.
- Proportions that sum to one but for rounding, such as twenty of 0.05, are
  no longer rejected.
- `update_parameters`:
  - `emissions=[{..., "profile": 1}]` gives a uniform profile; `profile` was
    ignored, and every profile was a Suzuki one;
  - `PlumeHeight` also moves the top of the emission profiles that reach the
    plume top. They kept the old height: a higher plume had no emission at
    its top, without a word, and a lower one could not be solved.
- `[output]`:
  - the heights end at `stop`. When it was not a whole number of steps from
    `start` they went past it: 0 to 10,500 m every 1,000 m ended at 11,000 m,
    and now ends at 10,000 and 10,500 m;
  - `start` = `stop` keeps that height; it kept the ground;
  - `step` = 0 with `stop` > `start` gives a clear error, not a
    `ZeroDivisionError`.

  The Fortran code has the same heights. Result files written before keep
  the heights that they were solved at.
- `load_parameters` warns if `[source] utmcode` is not the vent's UTM zone. It
  was replaced by the vent's zone without a word, as in the Fortran code.
- `config.set_num_threads` with more threads than there are uses all of them,
  not all but one, and respects `NUMBA_NUM_THREADS`.
- The standard atmosphere of the met prompts asks for a uniform wind; it had
  none, and could not be solved. Met data without a wind give a clear error.
- `MetRepo.retrieve` works again; it failed for every file since the met
  reader was rewritten. Also:
  - it could draw a month that has no file, and never 29 February; a list of
    `days` lost its last ones in the shorter months;
  - `method="sequential"` gives the first times; it failed.
- `plot_windroses` works without a `col`, its default, and shows its `title`.
  Between met levels it interpolates the wind's components, not its direction,
  which was wrong across north.
- GIS files in degrees or web Mercator of a deposit that crosses 180°
  longitude: they are in one piece, past 180. They went around the world, with
  the deposit at either end. Map tiles are drawn across 180° too.
- `result.contours`: a value equal to a level is in the band that starts there,
  not in the one below.
- `load_met_from_repodf` takes the profile with the given index label; it
  took the one at that position.
- `initialize` raises an error if a step fails. It printed a message and then
  reported success.
- `--raster` with a path, such as `rasters/load.nc`, writes there. The folder
  was dropped. A bare file name is written in the `--out` directory, as
  before.

## [0.10.0] - 2026-12-15

The met profiles follow the data, and a `Kappa_v_model` the model, to the
solver's accuracy by default, as in the Fortran code. The solution above
the plume top is accurate to `epsilon`.

### Changed
- **Elements above the plume top, with a decay condition at the top of the
  column**, replace the mapped upper domain (as in the Fortran code):
  - each grain class has elements above the plume top to where its mean
    mode has decayed by exp(-(log(1/`epsilon`) + 2)), or to `z_top` (at
    least 1.5 times the plume height);
  - they break where it has decayed by exp(-5), and at the met levels
    above the plume top (a partition of its own, as below it);
  - above the column the profiles are held at their values at its top,
    where each mode has an exact exponential solution: the top condition is
    C' = lambda C, the no-flux condition for the mean mode. The output
    altitudes above the column take that solution.

  The mapped domain fitted the profiles above the plume top with one
  33-point series over all heights, and missed the met levels. On Hekla
  (64², 8 threads, `epsilon` 1e-8) the finest class was 1.2e-6 from the
  Fortran code's result in the ground loads (3.8e-6 aloft); it is now
  within 4.5e-12, in the same time (4.25 s, against 4.16 s). On the Sunda
  cases (Krakatau VEI 6 and others, Fortran code) the old domain was up to
  6.6e-7 from a column ending at exp(-40) in the ground loads; the new one
  is within 4.8e-13.
  - The elements above the plume top use a chop test relative to the
    mode's largest value below the plume top, and start one ladder level
    lower (`core.UPPER_LEVEL_DROP`).
  - `[solver] upper_map_factor` is no longer used, but is still read.
    `met_cheb_N` is the largest fit size above the plume top, as below
    it.
  - `VelocityContainer`:
    - new: `nup`, `top_U`, `top_V`, `top_W`, `top_K`, `part_up`, `M_pu`,
      `cU_pu`, `cV_pu`, `cW_pu`, `cK_pu`, `fit_tol_up`, `fit_tol_up0`;
    - `bps` and `el_*` hold the elements above the plume top after those
      below it;
    - removed: `z`, `U`, `V`, `Ws`, `dWs`, `Kf`, `dKf`, `ell`,
      `Cheb_upper`;
    - an optional `margin` argument (default `UPPER_MARGIN`, 2).
  - New: `velocities.decay_heights`, `upper_partition`,
    `choose_upper_partition`, `MAX_UP` (96), `UPPER_MARGIN`,
    `UPPER_LAYER`; `core.top_decay`. Removed: `core.UpperODE_from`,
    `velocities.upper_map_scales`.
  - `ade_mode_solve_grain_from` ignores `k_upper` and returns the lower
    level twice.
- **`[solver] met_fit_tol` is automatic by default** (0):
  - 100 `epsilon`, so 1e-6 at the default `epsilon`;
  - at least 1e-4 for a dense profile, which has more than 64 met levels
    below the plume top (radiosondes, model levels; pressure-level data
    have at most 42 in all);
  - loosened tenfold, up to 1e-3, with a warning, if the profiles would
    need more than 128 pieces.

  A set value is used as it is, and a negative one is an error. The
  result records the tolerance used (`result.params.solver.met_fit_tol`,
  also in the output file); the caller's parameters keep 0.
- **The met partition breaks at every met level below the plume top**
  unless the profile is dense, so the winds, linear between levels, are
  exact. The lowest level is not a boundary: below it the profiles
  continue the first interval's line.
- **A piece's fit must also be unbiased**: the mean of its errors over the
  piece, with their signs, within a tenth of `met_fit_tol`.

  `met_fit_tol` bounds the fits, not the solution, and the solution's
  error follows the fits' bias. The fits of least degree are the most
  biased: the chord of the convex settling speed lies above it everywhere,
  and a low-degree fit across a level smooths its kink. At the old
  default, 1e-4, the Hekla ground loads were up to 2.5e-5 from those of
  the data themselves; at the new default they are within `epsilon`.
  The Hekla solve (64², 8 threads) takes 9% longer: 4.17 s against
  3.82 s.
- The partition is the Fortran code's (`met_partition = "bisect"`, and on
  pressure-level data its default with banded elements too). Over 414
  pressure-level profiles (ERA5, GFS; plumes of 5–40 km) both partitions
  break at every level, and the profiles are fitted on at most 9 points a
  piece.
- **The `Kappa_v_model` is evaluated directly**, not through its 64-point
  table, which is linear between its points and lies below the curved
  K-profile, up to 14% next to the ground. On Hekla (unstable, 10 km
  plume) the table moved the ground loads by 2.7e-5 from the model's;
  they are now within `epsilon` of them, in the same time (Fortran code,
  banded). In other regimes:

  | regime | table | model |
  |---|---|---|
  | unstable, K-profile only | 6.3e-5 | 1.5e-9 |
  | free convection (u* = 0) | 3.1e-5 | 1.6e-9 |
  | neutral | 7.2e-6 | 1.8e-9 |
  | stable | 1.6e-8 | 1.9e-9 |

  - The model's parts are kept in the parameters
    (`Kappa_v_model_B`, `Kappa_v_local_z`, `Kappa_v_local_values`).
  - The table is still recorded in the result and its files.
  - The partition can also break at the model's points
    (`Kappa_v_model_points`, `ashdisperse.met.diffusivity.Kappa_v_model_points`):
    - its kinks (0.1 `blh`, `blh`, and z = L when stable);
    - where the K-profile and the local closure cross;
    - points towards the ground, at 0.1 `blh`/4^k.
- **The `Kappa_v` fits have the met fit tolerance and must be unbiased**,
  in place of a fixed 1e-3 (`KF_FIT_TOL`, removed).
- `VelocityContainer` records the tolerance in `fit_tol`.
  `profile_partition` takes the tolerance and returns whether the profiles
  fitted in `MAX_ELEMENTS` pieces; `choose_partition` loosens it.

## [0.9.8] - 2026-12-16

Local met files with longitudes 0 to 360 work in the interactive set-up.

### Fixed
- The interactive met set-up (`set_met(params)`, the command line without
  `-m`) no longer says that a source west of Greenwich is outside a local
  file with longitudes 0 to 360, as downloaded files have. Answering yes to
  the question that followed took the met data at the middle of the file's
  longitudes instead of at the source.
- The tests check array bounds in compiled code again. A warning filter in
  `pyproject.toml` (since 0.9.3) made pytest import numba before
  `tests/conftest.py` turned the checks on.

## [0.9.7] - 2026-12-15

Parameter files: misspelt keys are reported. Tidier warnings.

### Changed
- `load_parameters` warns about a section or key of a parameter file that
  neither this package nor the Fortran code reads. A misspelt key, such
  as `met_fit_tolerance`, took its default without a word. Ignored
  without a warning:
  - the Fortran code's own sections (`[met]`, `[run]`, `[[ensemble]]`);
  - the removed `[solver]` options (`plateau_factor`, `upper_map`,
    `emission_breakpoints`, `met_elements`, `h_refine`,
    `h_refine_N_log2`).
- The command line's `--threading-layer` help gives the real default: tbb
  where numba can load it (not on Apple silicon Macs), else omp, else
  workqueue.
- Warnings are tidier:
  - the command line shows them as `AshDisperse warning: ...`, without
    the file, line and source line;
  - in scripts and notebooks they name the caller's line (`result =
    ad.solve(...)`), not the package's internals (`return _solve(...)`);
  - `GrainResolutionWarning` reads as a sentence for one grain class, and
    lists several as "0, 1 and 2".
- `AshDisperseWarning`, a `UserWarning`, is the base class of every
  warning of the package (`GrainResolutionWarning`,
  `SolverConvergenceWarning`, `ResolutionLimitWarning`,
  `WrapAroundWarning` and the rest), so one filter covers them all.

## [0.9.6] - 2026-12-15

Installing from a clone.

### Fixed
- `pip install` from a clone failed ("Multiple top-level packages
  discovered in a flat-layout") when the clone held another folder, such
  as one of met data. Only `ashdisperse` is now packaged.

## [0.9.5] - 2026-12-13

GFS forecast downloads.

### Fixed
- `set_met(source="gfs")` (`met.GFSForecast`) failed now and then with
  "No variable named 'time'": THREDDS names a subset's time axes `time`,
  `time1`, `time2`, ... as its collection has them, and the fields can be
  on different axes while a new GFS run is being added.  Each field's time
  axis is now found from its coordinates, and fields on different axes are
  joined on the times they all have.

## [0.9.4] - 2026-12-13

The tests run on every clone.

### Fixed
- The tests of local met files and of the command line's run read the
  repository's example ERA5 file (`examples/data/hekla_era5_202405.nc`)
  instead of a file at a path on one machine, so they run on every clone
  instead of being skipped.

## [0.9.3] - 2026-12-13

Numba and NumPy deprecations.

### Fixed
- `update_parameters(grains=..., emissions=...)` passed Python lists to the
  compiled `from_lists` methods, which numba warns it will stop accepting
  ("reflected list"); they now get arrays, as `load_parameters` does.
- `values_at` at a single point hit a NumPy deprecation inside pyproj (a
  one-element array converted to a scalar), which will become an error.
- The tests fail on either deprecation (`[tool.pytest.ini_options]`).

## [0.9.2] - 2026-12-13

Installation on Apple silicon Macs.

### Changed
- Installation (docs and README): on Apple silicon Macs, install
  `llvm-openmp` instead of `tbb`, for numba's OpenMP threading layer (about
  10% faster than `workqueue` on the Hekla example).

## [0.9.1] - 2026-12-13

Fixes for Apple silicon Macs and for new installations, and the notebooks
committed without outputs.

### Changed
- The notebooks are committed without outputs: `.gitattributes` runs them
  through `nbstripout` (set up once per clone: `pip install nbstripout`,
  `nbstripout --install`), so running one does not change the clone.
- `ashdisperse_dev.ipynb` is no longer tracked (`.gitignore`): it is a
  working notebook.  A clone's copy is deleted by the pull that brings this
  change, unless it has been edited; keep a copy first.

### Fixed
- Where numba has no tbb threading layer (its macOS arm64 builds, which
  `tbb` is not installed for), the first solve, or `config.get_num_threads`
  or `set_num_threads`, failed with "No threading layer could be loaded":
  the import chose tbb regardless.  tbb is now the default only where numba
  can load it; elsewhere numba's own default is kept (tbb, omp or
  workqueue, the first that loads).
- Dependencies: `h5netcdf[h5py]` instead of `h5netcdf`.  h5netcdf 1.8 made
  its `h5py` backend optional, so a new installation could not save results
  (`AshDisperseResult.save`: "No module named 'h5py'").

## [0.9.0] - 2026-12-12

A redesign of the solver, the result and the command line, the area of
interest as a box with emission bands, ensembles and rasters, and the
Fortran/GPU port's file formats.  The API changes from 0.8.0 (below).

### Added
- `[solver] interest_extent = [xmin, xmax, ymin, ymax]` (m from the vent): the
  area of interest as a box, such as the extent of the rasters made from the
  result, instead of a disc (`interest_radius`).  The emission is cut where
  the ash lands outside the box padded by half the distance of its furthest
  corner; `resolve_load` resolves the contour inside the box only (and takes
  an explicit `extent=` too); rasters default to the box.  The Fortran code
  does the same.
- Emission bands for the area of interest: ash released above the cut that
  lands back inside (the wind turning with height) is kept.  Each class's
  release heights landing outside are cut out as gaps
  (`ModelParameters.emission_gaps`, (bins, ng, 2); emission at
  bottom < z <= top dropped) below the top of its highest release landing
  inside (`emission_cut`).  A band landing back inside is kept if it holds
  at least `EMISSION_BAND_MIN` (0.1%) of its class's mass, with at most
  `MAX_EMISSION_GAPS` (8) gaps; a warning gives the mass dropped so.
  `emission_bands(params, met)` gives (cuts, gaps, lost) and
  `cut_fraction(params, j)` the fraction of class j's mass not modelled.
  Results files keep the gaps.  On a Merapi VEI 4 member (Met3160) the area
  above 1.4 kg/m² grew from 39,300 km² (single cut) to 68,000 km².
  Without returning ash the result is unchanged.  It replaces
  `emission_cuts`.  The Fortran code does the same.
- `ad.emission_bands` and `ad.cut_fraction` at the top level, and the area
  of interest's code in its own module, `ashdisperse.interest`
  (`emission_bands`, `cut_fraction`, `distal_fraction`, `interest_region`,
  `interest_half_widths`, `estimate_dispersal_distance`,
  `advected_settling_trajectories` and the constants); they are no longer
  exported by `ashdisperse.interface`.
- Command line: `--interest-extent XMIN XMAX YMIN YMAX` (m from the vent).
  It and `--interest-radius` replace the parameter file's area of interest,
  box or disc; before, `--interest-radius` was silently ignored when the
  file had `interest_extent`.
- `resolve_load` doubles the domain of a grain class whose deposit reaches
  the edge of its periodic domain (the load there above the class's
  estimated load error, the edge loads summing to more than `error`), with
  its grid, so that its resolution is kept.  The solved modes are reused: a
  mode depends only on its physical wavenumber, so mode (i, j) becomes
  (2i, 2j), its coefficient times (-1)^(i+j)/4.  With an area of interest a
  domain is not doubled once it holds everywhere the modelled ash is sent
  (the padded `interest_extent` box, or 1.5 `interest_radius`).
  Before, such a deposit was cut at the domain edge and wrapped around (on
  the Sunda ensembles, 15-30% of the VEI 4-5 members).  New
  `[solver] grain_dom_log2` (per class), `LoadResolution.grain_dom_log2`.
  The Fortran code does the same; its source ensembles (shared domains) do
  not double.
- `met.GFSArchive` and `set_met(source="gfs-archive")` (`-m gfs-archive` on
  the command line, choice 4 of the prompts): GFS forecasts from NOAA's
  archive on AWS (`noaa-gfs-bdp-pds`, 2021 onwards).  Only the isobaric
  height, temperature, humidity and wind records are fetched (by byte
  range), and written cut to the area as NetCDF.  It replaces
  `met.GFSarchive`, which could not run (its download methods had been
  removed).
- Live tests of every download (`ASHDISPERSE_NETWORK_TESTS=1 pytest
  tests/test_met.py -k download`).
- `quiet` option for met data: `set_met(..., quiet=True)`,
  `NetcdfMet.load(file, quiet=True)`, `ERA5(file, quiet=True)` and so on,
  or `ashdisperse.met.set_quiet()` for every call.  Loading now prints one
  line ("Met data: file (layout)") instead of four emoji lines; problems
  (no layout matched, no heights) are warnings, so they show when quiet.
  Quiet downloads also silence the CDS client's log and progress bar.
  MetPy's "Saturation mixing ratio is undefined" warning (expected high
  up, where the mixing ratio is taken as 0) is no longer shown.
- `combine_rasters`: the members of rasters made separately (files or
  Datasets; e.g. one Fortran run per cluster job) as one raster for
  `exceedance`.
- Documentation for Read the Docs (`.readthedocs.yaml`, `docs/source`, in
  Markdown): installation, a single run, ensembles and hazard maps,
  parameters (every key), meteorology, the command line, the Fortran and
  GPU solver, the numerical method, the API.
- `examples/`: a single run and an ensemble in Python, the same parameter
  file run by the Fortran code, a Fortran source ensemble and a Fortran
  met-time ensemble combined in Python, with an ERA5 file for Hekla
  (1-7 May 2024).

### Changed
- Rasters: `cut_fraction(member, grains)`, the fraction of each class's
  emitted mass not modelled (the area of interest's cut and gaps), replaces
  `emission_cut(member, grains)`, which with emission bands no longer
  showed what was dropped (a member with gaps recorded the plume top).
  `combine_rasters` leaves out per-member variables that not all the
  rasters have.
- `set_met(source="gfs")` downloads with `met.GFSForecast` to a file
  (`met_filename`, default `./MetData/gfs_download.nc`), as ERA5 does, and
  extracts the profile as for any NetCDF file (with the humidity in the
  density).  The downloaded file can be used again with `source="local"`.
  The profiles are labelled by source ("ERA5", "GFS forecast",
  "GFS archive").
- Removed `met.GFSforecast`, `met.GFSarchive` (module `met_gfs`),
  `met.gfs_to_Met` and `met.gfs_archive_to_Met`.
- Dependencies: `tbb` (numba's threading layer) instead of `ttb`, an
  unrelated package; removed `importlib` (a Python 2 backport) and
  `datetime` (Zope's DateTime).  Optional extras `docs` and `test`.

### Fixed
- `nice_round_up` and `nice_round_down` (and so a map's automatic `vmax`)
  rounded values below 1 by a whole decade (0.032 up to 0.1, and down to
  0); they keep one significant figure at every magnitude.  The other
  fixes of the `bug-fix` branch (plots, contours, web map, GeoTIFF export,
  UTM zone, `set_met`, command line) are covered by the code that replaced
  it.
- A GFS forecast file saved by `GFSForecast` could not be loaded
  (`NetcdfMet.load`, `set_met(source="local")`): its type was matched
  against "Forcast", so `MetDataset.from_file` returned None.
- ERA5 files in the CDS's older netCDF layout (`level`, `time`, no
  humidity, as `ashdisperse/data/era5.nc`) could not be used: the ERA5
  adapter was not detected, and the humidity was required.  Without
  humidity the density is that of dry air (with a warning).
- `metpy.calc.units` (which does not exist) in two fallbacks of
  `met_netcdf`.
- Met files are interpolated in double precision: GFS files hold float32
  latitudes and longitudes, which made the interpolation weights single
  precision (profiles 1e-8 out).  The profiles now agree with the Fortran
  reader's to 1e-16 for ERA5 and both GFS layouts.
- `wind_plot` accepts a list of heights (a numba typing error).
- The Wyoming radiosonde readers raised FileExistsError for a missing file
  (now FileNotFoundError); both readers are now tested.
- `mapping`: removed `add_basemap` (used an undefined `style`) and
  `add_stamen_basemap` (Stamen's tile server has closed);
  `add_esri_basemap` read undefined axis limits.
- ERA5 files with longitudes in -180..180 (as the CDS now delivers them)
  were refused ("outside dataset range"): the requested longitude was
  always taken to 0..360.  It is now put in the file's convention
  (`met_netcdf.dataset_lon`), as `surface_layer_from_netcdf` already did;
  the Fortran reader likewise.  Both conventions give identical profiles.
- Progress and warning messages (prompt_toolkit) wrote to the stdout of
  their first use: once that was closed (the command line's tests under
  pytest), later solves failed with "I/O operation on closed file".  They
  now write to the current `sys.stdout`.
- Settling speeds: the particle Reynolds number (White's drag law) was
  found by Brent's method in Re in [1e-6, 1e4], stopping at |dRe| < 1e-8.
  Settling speeds were up to 6e-6 out on the Hekla grain sizes (30 um to
  1 mm), and far off outside that range (grains of about 1 um, or clasts
  of 1 cm and more, by 20-600%, with no warning).  The result also jumped
  by up to 3e-6 for density changes at rounding, which put Python and
  Fortran results 1e-7 apart.  It is now solved by Newton's method on the
  equivalent quintic in sqrt(Re), which converges monotonically from a
  bound given by the drag law: to rounding for any Re, smooth in the air
  density, in 4-9 iterations.  The Fortran code does the same, and the two
  now agree to 1e-13 on the ERA5 Hekla case (results change by up to 1e-7
  there).
- Python and Fortran results on ERA5 met were up to 6e-6 apart (Hekla
  128^2, relative to the peak ground concentration), now 2e-7.  Two causes:
  the dispersal distance that sets each grain's domain scale was integrated
  with `solve_ivp` (RK45) in Python and fixed-step RK4 in Fortran; the
  winds are piecewise linear between met levels, so neither converges
  beyond about 1e-7 and the two disagreed by that much.  Python now uses
  the Fortran scheme (RK4, steps of at most 10 m, jitted:
  `advected_settling_trajectories` returns the same dicts).  And ERA5
  geopotential (float32 in the files) was converted to height in single
  precision (heights up to 3 mm out); it is now converted in double.
- Met data read from radiosondes (`read_wyoming_radiosonde`,
  `read_wyoming_legacy_radiosonde`) or the met repository
  (`load_met_from_repodf`) kept the source "standardAtmos", so their
  temperature, pressure and density were ignored for the standard
  atmosphere's (air density 1.21 kg/m^3 at the ground for a profile of
  0.5), and with them the settling speeds.  `MetData` now uses the
  profiles whenever they are set (`has_profiles()`), whatever the source,
  and the standard atmosphere otherwise; an unrecognised source gave an
  air density of 0.  Every reader sorts its profile by height and drops
  incomplete levels.
- GFS met: `gfs_to_Met` (forecasts) and `gfs_archive_to_Met` failed with
  a NameError (undefined `z`, `u`, `v`, `temp`, `pres`, `Ra`).
  `gfs_to_Met(met, data, latitude, longitude)` now interpolates the
  queried box bilinearly to the source and converts geopotential heights
  to heights; densities are p / (R T) for dry air (R = 287.047 J/kg/K).
- `save_met` / `load_met`: standard-atmosphere files could not be read
  (`load_met` looked for `Z`, `U`, `V`; `save_met` wrote `z_data`, ...),
  and "GFS Archive" met was not saved at all.  Every source is now saved
  whole; older files still load.
- UTM zone (`SourceParameters.utm_from_latlon`,
  `latlon_point_to_utm_code`, `mapping.latlon_to_utm_epsg`, and the
  Fortran code): `round((183 + lon)/6)` rounds halves to even, so on some
  zone boundaries (e.g. 168 W) it gave the zone to the west, and the
  equator was south.  Now zone 1 + floor((lon + 180)/6) (mod 60), north
  for latitude >= 0.
- `load_result` set `warnings.formatwarning` for the rest of the session,
  and warned of incompatibility for every Fortran result file (whose
  format is that of this version).
- `solve` and `refine` changed the parameters they were given (the met and
  model scales and the Kappa_v profile were written into them); they now
  work on a copy, and `result.params` holds what the solve set.
- Importing ashdisperse started numba's threads (`set_default_threads` on
  import, and the eager compilation of the parallel solver), which fixes
  the threading layer: `config.set_threading_layer` after the import, as
  the example notebook does, had no effect.  The threads now start at the
  first solve (or `set_num_threads`); the solver compiles then, so the
  import is 10 s shorter and the first solve that much longer.  The
  OpenMP/BLAS thread variables and the tbb layer are defaults only: values
  set in the environment (`NUMBA_THREADING_LAYER`, ...) are kept.
- `set_met` with an unknown `source` failed with an UnboundLocalError.
- Results (`AshDisperseResult`), found while rewriting it (see Changed):
  the total ash load (`get_total_ashload`, `get_ashload`, `plot_ashload`)
  summed cubic splines of each class evaluated outside the class's data
  window and dropped its last row and column: up to 1.9 kg/m^2 out (peak
  20.5) on Hekla at 64^2, and 228 points above 0.01 kg/m^2 left out.
  `plot_conc_for_grain_class` overwrote `result.C0` and `result.Cz`, and
  `write_settling_flux_for_grain_class` overwrote `result.SettlingFlux`.
  The maps were drawn in web-Mercator metres but labelled km from the vent
  (2.3x too large at Hekla's 64 N); their filled contours overlapped
  with alpha so the colours did not match the colourbar, and open or
  holed contours filled wrongly.  `contour_ashload_for_grain_class` and
  `folium_ashloads` failed (`_raster_contour` was commented out).  The
  iso-surface swapped x and y.  GeoTIFFs were offset by half a cell.
  `linear_interp` changed the series at the old grid's Nyquist modes.
- `update_parameters(params, Met, ...)`, the old form the example notebook
  uses, passed the met data as the run name and failed in numba ("Cannot
  cast ... MetData to unicode_type").  It now warns (DeprecationWarning)
  and ignores the met data; any other name that is not a str raises a
  TypeError.
- Horizontal scaling: the vertical ODE of each Fourier mode is scaled with
  the horizontal length U_scale H / W_s (= Velocity_ratio H), but its
  wavenumbers were taken on the grid of the physical domain, which is
  scaled by xScale and yScale (the dispersal distances).  The deposit's
  distance from the source was scaled by xScale / (Velocity_ratio H) along x
  and yScale / (Velocity_ratio H) along y, and the plume's spread to match:
  with a constant wind (8, 3) m/s the mean deposit position was 1-4% short
  downwind and 60% short crosswind; ERA5 Hekla results changed by 0.9-1.7
  of their peak Fourier coefficient.  The ODE now uses the domain's extent
  in its own length unit (`ashdisperse.core.core.ode_extent`).  Mass balance
  was unaffected (the mean mode does not depend on the scaling), which is
  why the mass tests did not see it; a new test checks the deposit's mean
  position against the exact value u (H / (2 w) + Kappa_v / w^2).
  The met_fit_tol and fft_tol figures below were measured again after this
  fix; comparisons with removed code (the single met fit, the old Fourier
  truncation, the single lower domain) were measured before it.  After the
  fix the fine classes of the Hekla case are not resolved by 128² or 256²
  grids (the ground spectrum at the grid edge is 2-8% of its peak for
  72 and 30 um at 128², 3e-4 to 6e-4 at 256²); `GrainResolutionWarning`
  now reports this.
- `import ashdisperse` set numba to one thread, so library use (scripts,
  notebooks) ran on a single core unless `set_default_threads()` was called
  again.  The import now uses every logical CPU available to the process
  (capped by NUMBA_NUM_THREADS), as the command line already did.
- Result files keep the whole `[solver]` section (attribute `solver`, JSON).
  Only the domain, resolution and epsilon were saved, and `load_result`
  reported defaults for fft_tol, met_fit_tol, element_factor,
  emission_breakpoints, grain_N_log2 and the rest.  Older files still load,
  with a warning that those settings are unknown.
- The emission source profile is normalised per unit z/H.  Profiles with
  lower > 0 or upper < PlumeHeight (Suzuki) were short by (upper - lower)/H of
  the emitted mass, and uniform profiles by a factor 1/H (H in metres).
  Result files now carry `source_normalisation = "per unit z/H"`; loading a
  file without it warns, and `legacy_normalisation_factors` gives the factor
  that corrects each grain class.  Suzuki profiles over the whole plume are
  unchanged.
- The Chebyshev convergence test no longer accepts a flat coefficient tail
  above epsilon.  Chebfun's standardChop takes tails up to ~epsilon^(2/3)
  for noise; here they were unresolved structure, and solves reported
  convergence while missing epsilon: 1 mm grains with a single lower domain
  deposited 2.2e-6 too little at epsilon = 1e-8, and
  Kappa_v model profiles were 4e-7 out.  Such solves now refine N, or
  report the modes as unconverged.
- Kappa_v profiles: the lower-domain elements are split at the profile's
  points until the shape fitted on each element (met_cheb_N points) is
  positive and within 1e-3, and each element uses its own fit.  The single
  fit on [0, H] used before went negative just above the boundary layer of
  a Kappa_v_model profile (negative diffusivity there) and was 3% out for
  a simple two-step profile.  Model profiles converge at N <= 256 again.
  Above the plume, a fit that is not positive is refused.

### Added
- `[solver] element_split` (default 5000, 0: off): lower elements longer
  than `element_split` settling-diffusion lengths are split into equal parts
  (the cap loosened by 1.25 until at most 128 elements).  Coarse grains at
  small Kappa_v (1 mm at Kappa_v = 1 m^2/s: a/Ws(H) ~ 1.6e-6 H) have
  boundary layers in every element, and in the long elements between sparse
  ERA5 levels (up to 0.13 H) were not resolved at N = 256 (they needed
  1024); their unconverged axis modes also started every interior mode at
  N = 256.  Krakatau VEI5 at VEI6's mass, Kappa_v 1: 1563 s -> 1254 s
  (8 threads), the load within 8e-7 of its peak.  Only classes with
  a/Ws(H) < 2e-4 are affected.  Fortran likewise (same layout).
- Ensemble rasters (`ashdisperse.raster`): the total ash load of one run,
  or of each member of an ensemble, on one shared grid, evaluated exactly
  from each member's series (so members on different grids share it, at
  any resolution): `raster(results, resolution=1000, extent=None,
  min_load=None)`, `write_raster`, `load_raster` (also reads the Fortran
  `raster_output` files; adds UTM easting, northing) and
  `exceedance(ds, levels, weights=None)`, the probability over the members
  that the load is at least each level.  `raster_load`, `raster_axes` and
  `raster_box` are those of the Fortran code (the same default extent: the
  area of interest, else the box of the `min_load` contours padded by a
  tenth); Python and Fortran rasters of a result agree to 2e-14 kg/m^2.
  Command line: `--raster FILE`, `--raster-resolution M`.
- `[solver] interest_radius` (m; default 0, none): the radius of the area
  of interest around the vent.  The model (horizontally uniform, steady
  winds on a flat earth) is for proximal to medial deposits, but each
  grain class's periodic domain was sized to hold all of its ash, so fine
  classes, most of whose mass travels hundreds to thousands of km, needed
  domains of up to 5600 x 11600 km (Hekla, 30 um) and grids of 2048^2 to
  resolve a 10 km source on them.  With interest_radius > 0, each class's
  emission is cut at the height above which its ash lands beyond 1.5 x the
  radius (`INTEREST_MARGIN`; its advected settling trajectory: ash released
  at z is carried by the winds below z), the profile truncated, not
  rescaled (`ModelParameters.emission_cut`; the dropped
  fraction, `distal_fraction`, is printed), and the class's domain is sized
  from the cut.  `resolve_load` then resolves the min_load contour within
  the radius only.  On ERA5 Hekla and Etna (contour 0.1 kg/m², from 64²,
  8 cores): Hekla's 30 um class keeps 1-2% of its mass at 300-500 km, its
  domain 450-880 km instead of 5600 km; at contour_tol 250 m resolve_load
  takes 42 s (300 km) and 72 s (500 km) instead of 630 s, with the contour
  inside the radius within 49 and 55 m of the full solution (the load
  within 0.003 kg/m²).  At the default tolerance: Hekla 31 s and 57 s
  (56 s without), Etna 19 s and 27 s (68 s without), contours within
  72-201 m inside the radius.  Command line `--interest-radius M`.
- `resolve_load(parameters, met_data, min_load, error=None, max_N_log2=11,
  max_memory_GB=8.0, verbose=True, contour_tol=None, contour_tol_rel=0.005)`
  (`ashdisperse/load_resolution.py`; command line `--min-load`,
  `--contour-tol`, `--load-error`): chooses each grain class's resolution
  (`grain_N_log2`) so that the min_load contour of the total ground load
  moves by at most `contour_tol` (m; default 0.5% of the contour's size,
  the square root of the area inside it) from that of the exact solution,
  with the load nowhere in error by more than `error` (default
  min_load / 2, so that no spurious contour appears).  Each Fourier
  coefficient is exact for its mode, so the error of a grid is the sum of
  the modes it leaves out; a load error dL at the contour moves it by
  dL / |grad L|, evaluated exactly from the series on a common grid over the
  contour.  A class's contribution is predicted from its outermost octave
  of modes at the contour, times its estimated tail (extrapolated from the
  outer shells) over that octave; the class with the largest predicted
  shift is refined, reusing the solved modes (`refine`).  Each refinement
  measures how far the class's new modes move the contour, and when that
  is more than predicted (spectra with two scales, e.g. a narrow near-vent
  deposit under a broad one) its estimates are scaled up; before stopping,
  each class whose predicted shift is at least 10% of the tolerance is
  refined once if it has not been, so that its estimate has been checked
  (without this, Etna at 1 km stopped with the 30 um class unrefined and
  the contour 1.4x further off than predicted), unless its decay is
  established: the contour shifts of its last three octaves of modes each
  fall by at least half (`DECAY_RATIO`, `LoadResolution.octave_ratio`).
  A class's share of the load at the contour does not tell: the 30 um
  class carries 0-3% of it on average but its ringing dominates the
  error.  Warns when the
  deposit wraps around the periodic domain or a class would need more
  than 2^max_N_log2 or max_memory_GB; returns a `LoadResolution` with what
  was chosen and estimated.  On ERA5 Hekla and Etna (contour 0.1 kg/m², 128
  and 85 km across, from 64²) the default tolerance gives contours within
  0.27 and 0.02 km of reference solves on finer grids, in 56 s and 68 s
  on 8 cores (Fortran 42 s and 51 s, against 88 s and 52 s for a uniform
  512² solve, which these grids would otherwise need); 1 km takes 37 s on
  Etna (within 0.19 km, predicted 0.76 km).  A
  criterion on the load error alone (tried first: the sum of the
  classes' tail estimates within min_load / 10) was too strict where it
  matters and unreliable where it does not: the contour moved by at most
  0.6 km even at an error of min_load / 2, while the finest class (30 um,
  peaking at an eighth of the contour's load) needed 2048² for its ringing
  far from the contour, and its tail estimate was 3.6x too low at 128².
- `[solver] met_fit_tol` (default 1e-4): the lower domain is partitioned at met levels (and Kappa_v profile points)
  until the winds, every grain's settling speed and the Kappa_v shape,
  interpolated on each piece with the fewest of 2, 3, 5, 9, ... met_cheb_N
  points that suffice, are within met_fit_tol of the data; the elements are
  built on the partition and evaluate its fits, so the coefficients do not
  depend on the element layout.  The one met_cheb_N-point fit over [0, H]
  used before was 0.1-0.9% out on ERA5 levels (Hekla) and converges to the
  data only as met_cheb_N^-2.  Against the data themselves
  (met_fit_tol = 1e-9, every level), Hekla at 128², the default is 8e-7 to
  2.5e-5 out and 1e-3 is 6e-5 to 4e-4 out, at 0.90x and 0.69x the time
  (epsilon 1e-8); measured before the scaling fix, the default took 2.5x
  (epsilon 1e-8) to 2.8x (1e-10) the time of the single fit.  MAX_ELEMENTS
  is now 128.
- The lower domain is split into spectral elements, with layers of
  `[solver] element_factor` (default 30) settling-diffusion lengths at the
  ground and below the plume top, and element boundaries at the ends of the
  emission profile inside the plume, as in the Fortran code.  Profiles that
  end inside the plume now converge (they were unconverged at N = 256 and
  ~7x slower).
- The upper domain is mapped by z/H = 1 - ell log((1 - x)/2), with ell
  `[solver] upper_map_factor` (default 10) settling-diffusion lengths.  The
  upper solves converge at smaller N.
- `GrainResolutionWarning`: a grain class whose grid (the full grid, or the
  one `grain_N_log2` sets) cuts its Fourier spectrum off above fft_tol of its
  peak is reported: it is not resolved, and its result is accurate to about
  that fraction.  `ashdisperse.grain_cutoff(result)` gives the largest |C0|
  on the edge of each class's grid relative to its peak.  On the Hekla case
  at 128² every class but 1 mm is reported (4e-7 for 416 um to 8e-2 for
  72 um).
- `[physical] Kappa_v` may be a list of values (m^2/s) at the heights
  `[physical] Kappa_v_z` (m): a height profile of the vertical diffusivity
  (linear in z, constant beyond the ends, smoothed like the met profiles).
  A number is a constant as before, and gives results unchanged bit for bit.
  `update_parameters(..., Kappa_v=[...], Kappa_v_z=[...])`,
  `set_Kappa_v(physical, Kappa_v, Kappa_v_z)`,
  `PhysicalParameters.set_Kappa_v_profile(z, values)`.  With a profile,
  `PhysicalParameters.Kappa_v` is its first value, used only as the scale of
  the equations.
- `[physical] Kappa_v_model`: add a turbulent part built from the met data at
  solve time (`ashdisperse.met.diffusivity`) to the given Kappa_v (constant
  or profile): `"boundary-layer"` (K-profile from `blh`, `u_star`,
  `heat_flux`; Troen & Mahrt 1986, Holtslag & Boville 1993), `"local"`
  (Richardson-number closure on the met levels, `mixing_length`,
  Louis (1979) function when stable), or
  `"boundary-layer+local"`.  The resulting profile is
  `PhysicalParameters.Kappa_v_model_z`, `Kappa_v_model_values` and is written
  to result files; the given Kappa_v is kept.  `surface_layer_from_netcdf`
  reads `blh`, `zust` and the surface sensible heat flux from an ERA5
  single-level file (`download_era5_surface_layer` fetches one from the CDS).
  The default `"none"` is unchanged.
- `[grains] settling_speed`: settling speeds (m/s), one per grain class,
  constant in height, in place of the drag law (for idealised tests).
  `GrainParameters.set_settling_speed(ws)`, or `settling_speed` in the grain
  dicts of `update_parameters`.  Written to and read from result files.
- Mass-balance tests: every emission profile, solver option and derived
  result deposits the emitted mass.  The tests run with NUMBA_BOUNDSCHECK=1.

### Changed
- `refine` (and so `resolve_load`) copies every interior mode the coarser
  solution solved and kept (C0 != 0), not only those with |C0| >= fft_tol
  |C0(0, 0)|: a mode's vertical solve depends only on (kx, ky), so the
  copies equal fresh solves.  The smaller modes were re-solved on every
  refinement (46% of the solve time of a slow Krakatau member).  Fortran
  likewise (also its ensemble refine), and its interface system of the
  lower elements, which is tridiagonal, is solved as such (zgtsv).  With
  `element_split`, the slow Krakatau member (Fortran, 8 threads) takes 694 s
  against 1563 s.
- The lower elements start their Chebyshev ladder at N = 32 when
  `epsilon` <= 1e-10, and at N = 64 otherwise (as before).  At 1e-10 the two
  agree to within epsilon (2e-13 on the Hekla ERA5 case) and N = 32 is
  15-30% faster (Hekla 256^2-1024^2, Fortran CPU and GPU); at 1e-8 the chop
  test can stop at N = 32 with errors of about 2 epsilon, against epsilon/3
  from N = 64.  `[solver] element_min_N_log2` (default 0 = by epsilon; >= 4
  to set it) overrides it, also in the Fortran code, and is saved with the
  result.
- `refine(parameters, met_data, previous, full=False, timer=False)`, in the
  order of `solve`; `refine(result, parameters, met_data)` still works,
  with a DeprecationWarning.
- `update_parameters(params, ...)` takes its settings by keyword only
  (`update_parameters(params, Met, ...)` still warns and ignores `Met`).
- `set_met(params, source, datetime=None, met_filename=None, gui=False)`:
  explicit arguments in place of `**kwargs`; `datetime` may be a datetime
  or "yyyy-mm-dd hh:mm".  A missing argument raises ValueError (was
  RuntimeError), as does an unknown source.
- The command line is rewritten (`ashdisperse/__main__.py`, now also the
  `ashdisperse` command): `main(argv)`, options `--met-file` (so
  `-m local` works), `--out`, `--name`, `--plots none|total|each|all`
  (the total load was not drawn), `--basemap`, `--vmin`, `--geotiff`,
  `--threshold`, `--save-result`, `--min-load`/`--contour-tol`/
  `--load-error` (`resolve_load`), `--threads`, `--threading-layer` and `--no-timer`;
  dashed option names (the underscore forms still work).  Figures are
  saved, not shown, so a run no longer stops at each one; argument errors
  are reported by argparse, and `--help` no longer starts a run.
- `AshDisperseResult` is rewritten (`ashdisperse/core/results.py`,
  `fields.py`, `plotting.py`, `gis.py`; 2860 lines to 1600), and its
  API is new.  Every field is evaluated exactly from each grain class's
  Fourier series (two matrix products per class on a grid, outside its
  domain zero), so totals over classes need no splines or regridding.
  Quantities: `"ash_load"`, `"settling_flux"`, `"ground_conc"` and
  `"conc"` (at an output height `z`); `grain` is `None` (the sum of all
  classes), an index or a list.

  | old | new |
  |---|---|
  | `get_ashload`, `get_total_ashload`, `raster_total_ashload`, `get_*_for_grain_class`, `raster_*_for_grain_class`, `max_ashload_for_grain_class` | `field(quantity, grain, z, resolution, extent, threshold)`: an `xarray.DataArray` in UTM (`result.crs`) |
  | `POI_ashload`, `POI_groundconc`, `POI_settlingflux` and their `_for_grain_class` forms | `values_at(latlon, quantity, grain, z, by_grain)` |
  | `plot_ashload`, `plot_ashload_for_grain_class`, `plot_settling_flux_for_grain_class` | `plot(quantity, grain, z, levels, vmin, vmax, basemap, ax, show, save, ...)` |
  | `plot_conc_for_grain_class` | `plot_heights(grain, heights, ...)` |
  | `plot_iso_conc_for_grain_class` | `plot_isosurface(grain, conc)` |
  | `plot_spectrum_for_grainsize` | `plot_spectrum(grain)` |
  | `contour_settling_flux`, `contour_ashload_for_grain_class` | `contours(levels, quantity, grain, ...)`: a GeoDataFrame of bands with holes |
  | `write_gtiff`, `write_ashload_for_grain_class`, `write_settling_flux_for_grain_class` | `to_geotiff(filename, quantity, grain, ...)` |
  | `folium_ashloads` | `webmap(filename, quantity, grain=None or "each")` |
  | `linear_interp` | `resample(Nx_log2, Ny_log2)` (finer grids only) |
  | `utm`, `utmepsg`, `source_marker`, `x_dimless`, `C0_dimless`, `kx`, ... | `crs`, `vent_xy`, `altitudes` |

  `x`, `y`, `C0`, `Cz` and `SettlingFlux` (each class on its own grid)
  are kept, computed when first used and read-only.  Maps are drawn in
  the UTM zone with ticks in km from the vent, filled contours on the
  colourbar's levels, and an optional OpenTopoMap basemap (`basemap=True`;
  a scale bar and an arrow to true north come with it).  The tutorial
  notebook (`ashdisperse/notebooks/`) and the dev notebook use the new
  names.
- Parameter files need only `[source] latitude`, `longitude` and the
  `[grains]` and `[emission]` lists; every other key, and the `[solver]`,
  `[physical]` and `[output]` sections, may be left out and take the
  defaults of the parameter classes, which are now the Fortran code's.
  `SourceParameters()` defaults to radius and PlumeHeight 10 km, MER 1e6 kg/s
  and duration 18000 s (the values of the interactive setup) instead of NaN.
- Fourier truncation: the interior modes are solved shell by shell,
  max(i, j) = s, until `[solver] fft_window` (default 4) consecutive shells are
  below `fft_tol`.  The previous rule stopped at the first axis mode below
  `fft_tol` and dropped spectra lying off the axes (a plume at an angle to the
  grid): up to 70% error in fine classes at fft_tol = 1e-6, 9e-8 at the
  default 1e-10, and solves at the default tolerance took ~13% (128²) to
  ~33% (256²) longer, all of it in modes the old rule wrongly dropped
  (measured before the scaling fix).
- `fft_tol` is relative to each grain class's mean mode |C0(0, 0)| (its
  largest coefficient) instead of absolute on |C0|.  The classes' peaks run
  from 0.13 (1 mm) to 6e-5 (30 um) on the Hekla case, so an absolute 1e-6
  was 1.6% of the 30 um peak and left that class 1e-2 out at 256²; it is
  now within 3e-7 (8e-8 to 3e-7 for every class, against an untruncated
  solve), and the default 1e-10 within 2e-11.  More modes are solved: 100%
  instead of 97% at 128² and 76% instead of 74% at 256² at the default,
  68% instead of 36% at 1e-6 and 256².  The refined-mode reuse in `refine`
  uses the same relative threshold.
- Emission profiles must have upper > lower and upper <= PlumeHeight, and a
  profile of 0 or 1; these were not checked (upper > H silently lost mass,
  lower = upper divided by zero).

### Removed
- `clear_cache.sh`: `ashdisperse_clean` (or `python -m
  ashdisperse.scripts.clean`) now does what it did.  It removes the
  package's `__pycache__` folders, in a source checkout those of `tests/`
  and the tests' numba cache, and numba's cache files in `$NUMBA_CACHE_DIR`
  (only those).  It reports what it could not remove.
- `REVIEW_LOG.md`, the log of the review: its changes are in this file and
  the documentation.
- The copy of the tutorial notebook at the top of the repository
  (`ashdisperse.ipynb`): the packaged one (`ashdisperse/notebooks/`,
  `ashdisperse_nb`) is the tutorial, now with the root copy's emission
  parameters section.
- `interface.dispersal_distance_vs_grain_sizes` (it could not run) and
  the unused `met._near_lat_lon`, `met._interp_latlon`.
- `ashdisperse.solver.ade_ft_system`: `solve` and `refine` share one path,
  `ade_ft_refine` (with no old solution, or `full=True`, every mode is
  solved).
- `[solver] plateau_factor` (unused; ignored in parameter files),
  `ashdisperse.spectral.truncateCoeffs` (use `standard_chop`) and
  `OutputParameters.ChebMats`, `Cheb_lower`, `Cheb_upper` (used only by
  the single lower domain).
- Unused code: the getters in `ashdisperse.core.getters` other than
  `Source_z_dimless`, `cheb_tail_test` and `linear_fit_coeffs` in
  `ashdisperse.spectral.cheb`, the `LowerODE`, `UpperODE` and
  `ade_mode_solve_grain` wrappers, and the commented-out Runge-Kutta solver.

## [0.7.1] - 2025-08-29
### Fixed
- issue with speed bins in windroses


## [0.7.3] - 2025-09-04

### Removed
- removed depreciated pkg_resources dependency

### Added
- importlib_resources dependency

## [0.7.4] - 2025-09-25

### Changed
- replaced importlib_resources with importlib.resources

### Added
- added tools to read radiosonde met data downloaded files from Wyoming Weather Web

## [0.8.0] - 2025-12-12

Major fix of issues in the core solver, leading to more rapid convergence and faster execution.

### Notes
While moving towards release, this is still in development.
The API is incomplete and there are known bugs.

### Fixed
- more efficient implementation of boundary condition in Chebyshev pseudospectral solver

### Changed
- advanced requires-python to 3.11+
- new utilities to handle netcdf met
