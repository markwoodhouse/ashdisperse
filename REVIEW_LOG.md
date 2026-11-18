# Review and tidy-up log (branch `review-tidy`, started 2026-11-18)

An unsupervised review of the Python package, with the Fortran and GPU code
(`ashdisperse_fortran`, branch `review-tidy`) checked for consistency.  Each
entry says what was found, what was changed, and how it was tested.  The
commits on the branch follow these entries.

Goals (from the request):
- a clean, clear and consistent code base across Python, Fortran and GPU;
- documentation that can go on Read the Docs;
- examples of a single case and of an ensemble;
- every met download tested (GFS especially).

## Starting point

- Python: branch `review-tidy` from `proximal-domain` at `5603e98`.
- Fortran: branch `review-tidy` from `proximal-domain` at `03cca3b`.

## Met downloads

Tested live on 2026-11-18 (Hekla, 64.0 N, 19.6 W):

| source | entry point | result before |
|---|---|---|
| GFS forecast (THREDDS, `set_met(source="gfs")`) | `interface._get_gfs_met` | works |
| GFS forecast (THREDDS, class) | `met.GFSForecast.download` | works |
| saved GFS forecast file, reloaded | `NetcdfMet.load`, `set_met(source="local")` | **fails**: `MetDataset.from_file` returned None |
| GFS archive (AWS S3) | `met.GFSarchive` | **fails**: its helper methods were deleted in `1fb9555` |
| ERA5 (CDS) | `met.ERA5.download` | works (5 s queue) |
| older ERA5 file (`level`, no humidity) | `NetcdfMet.load` | **fails**: no adapter, `KeyError: 'wind_u'` |

### Changes (commit "Met downloads: a working GFS archive; ...")

- **GFS archive rewritten** as `met.GFSArchive`, a `NetcdfMet` like `ERA5`
  and `GFSForecast`.
  - It reads the GRIB index (`.idx`) of the cycle's file on AWS and fetches
    only the HGT, TMP, RH, UGRD and VGRD records on whole-hPa levels, in
    parallel byte ranges.
  - Older files (2021) have the winds and humidity on 31 levels and the
    heights on 33: only the levels every field has are taken, or cfgrib
    cannot merge them.
  - Files before 2021-03-22 are not in an `atmos/` folder: both are tried.
  - Records of one time: about 140 MB at 0.25 degrees (23 s here), 12 MB
    at 1 degree.  Written cut to the area: about 60 kB.
  - A new adapter (`GFS_Archive_Adapter`) reads cfgrib's names.
- **One path for every download** in `interface.set_met`: download to a file
  (`DEFAULT_MET_FILES`), then extract as any NetCDF file.  `source="gfs"`
  used its own NCSS query and `met.gfs_to_Met` (dry-air density); it now
  uses `GFSForecast`.  New source `"gfs-archive"`; the prompts' choices 3
  and 4 use the same functions.
- **Fixes**: `from_file`'s "Forcast"; the ERA5 adapter's detection (`z`, and
  `level` as well as `pressure_level`); humidity optional;
  `metpy.calc.units`.
- **Removed** `met_gfs.py` (could not run: `TDSCatalog`, `ceil` and its
  download methods were missing), `gfs_to_Met`, `gfs_archive_to_Met`.

Tests:
- New offline tests: GFS files in both layouts load and interpolate a 2 x 2
  box (as the old `gfs_to_Met` test did); byte-range selection; cycle and
  URL; the older ERA5 layout.
- New live tests (`ASHDISPERSE_NETWORK_TESTS=1`): gfs (yesterday),
  gfs-archive (2 days ago, and 2021-01-15 03:00), ecmwf (2024-05-01 12:00);
  each also reloaded with `source="local"`.  All 4 pass.
- The GFS archive and THREDDS profiles for 2026-11-17 06:00 agree to
  2e-6 m/s and 2e-6 K (the same model run).
- `tests/test_met.py`, `tests/test_cli.py`: 28 passed, 4 skipped.

## Python and Fortran met readers agree (commits "Met: double precision ..." and Fortran 27f58f3)

- The Fortran `met_from_netcdf` read only ERA5.  It now reads the GFS
  forecast (THREDDS) and GFS archive files the Python package writes, and
  older ERA5 files (no humidity: dry air), leaving out levels with missing
  values as Python does.  New Fortran test `test_met_layouts`: the four
  layouts, with the values of the Python tests.  Fortran: 35 passed,
  4 skipped (GPU).
- Python interpolated GFS files with float32 weights (the coordinates are
  float32): profiles were 1e-8 from Fortran's.  `MetDataset` now promotes
  float32 to float64.  New test `test_float32_files_interpolate_in_double`.
- Measured with real files (scratch script; ERA5 2024-05-01 12:00, GFS
  forecast 2026-11-18 12:00, GFS archive 2026-11-17 06:00, the packaged
  older ERA5 file): Python and Fortran profiles agree to 4e-16 in z, u, v,
  T, P, rho in every layout.
- Whole Hekla run (Fortran `example/hekla.toml` at 128², eps 1e-8, each code
  with its own met reading and scales): C0 agrees to 6e-15 (1 mm) to 3e-13
  (30 um) of each class's peak.  The Fortran README said 1e-7 to 4e-7
  (from before the RK4 trajectories and double-precision heights in Python):
  corrected.  Times: Fortran 11.0 s solve, Python 14.3 s.

## Lint (ruff F, E9, B) and dead code

- `mapping.py`: `add_basemap` used an undefined `style`; `add_stamen_basemap`
  used Stamen's closed tile server; `add_esri_basemap` used undefined axis
  limits.  The first two removed (unused), the third fixed.
- Unused imports (59) and variables removed outside `__init__.py` files
  (none was re-exported: checked by searching every import of each name).
- `wind_plot` failed with a list of heights (numba typing): converts now.
- Radiosonde readers: FileNotFoundError; new tests of both Wyoming formats.
- Remaining ruff findings: unused imports in `__init__.py` files (the
  package's re-exports), `zip()` without `strict=`, loop variables in
  immediately-applied lambdas, mutable defaults in `mapping` and
  `queryreport` that are never mutated.  Left as they are.
- Full suite: 124 passed, 4 skipped.

## Packaging

- `pyproject.toml` depended on **`ttb`**, an unrelated PyPI package (a
  Russian-language utility library), surely meant as `tbb`, numba's
  threading layer, which `config` selects by default.  Also `importlib`
  (a Python 2 backport) and `datetime` (Zope's DateTime), neither used.
  Replaced by `tbb` (x86-64 only, where wheels exist); the other two
  removed.  Extras `docs` and `test` added.  **Worth checking** whether
  `ttb` was installed in other environments (`pip show ttb`); it is in
  `ash_dev`.
- `MANIFEST.in` listed a docs PDF that does not exist: removed.
- No `Documentation` URL added to `pyproject.toml`: add it once the project
  is registered on Read the Docs.

## Documentation (Read the Docs)

- `.readthedocs.yaml` (already there: Ubuntu 24.04, Python 3.12) installed
  `docs/requirements.txt` and the package with a `docs` extra that
  `pyproject.toml` did not define.  It now installs the package with the
  new `docs` extra only; `docs/requirements.txt` and `.in` (pins for the
  old extensions, sphinx-click and so on) are removed.  Whether the project
  is registered on readthedocs.org is not known here: if it is, the next
  push of the default branch builds these docs.
- `docs/source` rewritten in Markdown (myst-parser):
  - `index`, `installation`, `quickstart` (the single-case example),
    `ensembles`, `parameters` (every TOML key with its default, checked
    against the code), `meteorology` (sources, layouts, GFS archive,
    soundings, MetRepo, Kappa_v models), `command_line` (generated from
    the argparse parser by sphinx-argparse, plus the Fortran differences),
    `fortran` (build, run, outputs, agreement, performance), `method`
    (the equation, Fourier truncation, elements, met partition,
    resolve_load, area of interest, rasters), `api` (curated autodoc),
    `changelog` (includes CHANGELOG.md).
  - Removed the old sphinx-apidoc pages (every internal module) and the
    pages that were "under construction" or described removed functions
    (`setup` prompts, `parameters.source.peak_from_k`).
- `conf.py`: version from package metadata (was `distutils`, gone in Python
  3.12); a hook escapes `|x|` in the plain-text docstrings; napoleon for
  Google and NumPy styles.  Four docstrings fixed for RST.
- Builds with **no warnings** (Sphinx 9.1, scratch venv).

## Examples (`examples/`)

| file | checked |
|---|---|
| `hekla.toml` | read by both codes |
| `single_case.py` | runs: 1 min 50 s, `resolve_load` 2 refinements, load at Akureyri 0.47 kg/m² |
| `ensemble.py` | runs: 8 members, 9 min 41 s (sharing the CPU with a Fortran run) |
| `hekla_source_ensemble.toml` | runs: 6 members, 7 min 13 s (sharing the CPU) |
| `fortran_ensemble.sh` | runs: 14 members, 7 min 27 s; P(load >= 1 kg/m²) >= 0.5 over 415 km² |
| `data/hekla_era5_202405.nc` | ERA5, 1.1 MB, 28 times, downloaded with `met.ERA5` |

- The single case in Python and Fortran (`ashdisperse hekla.toml
  --min-load 0.1`): the same grids and estimates, rasters 1.3e-14 of the
  peak apart.
- `.gitignore`: the examples' NetCDF data are kept (an exception to
  `*.nc`); `examples/out/` is ignored.

## Fortran repository (`ashdisperse_fortran`, branch `review-tidy`)

| commit | change |
|---|---|
| `27f58f3` | `met_from_netcdf` reads GFS forecast, GFS archive and older ERA5 files; test `test_met_layouts`; README's agreement section corrected |
| `3445099` | help text (ERA5 or GFS), `-m gfs-archive` refused with a pointer to the Python download, stale README notes (GPU "work in progress", `solver-efficiency`) |

- ERA5 reading is unchanged bit for bit (the scale factors are exactly
  1 and 100 as before), so the BluePebble runs are unaffected; they need
  no rebuild for this branch.
- Tests: 35 passed, 4 skipped (the GPU tests; no GPU here).  Build: no
  warnings.
- `example/hekla.toml` was left alone (as asked); `examples/hekla.toml` in
  the Python repository is the portable equivalent (relative met path).
- No remote: merge with `git checkout proximal-domain && git merge
  --ff-only review-tidy`.

## Pull request: not opened

`proximal-domain` (this branch's base) is 52 commits ahead of `origin/main`
and has never been pushed; `origin` is public.  A pull request needs these
commits on GitHub, which would publish all of that unreleased work, and
that cannot be undone.  Rather than do that unasked, the branch is left
local.  To open the PR (diff: just this review):

```
git push -u origin proximal-domain review-tidy
gh pr create --base proximal-domain --head review-tidy --draft \
  --title "Review and tidy-up: met downloads, docs, examples" --body-file REVIEW_LOG.md
```

(`git push` over SSH did not answer here — `git ls-remote` hung — so run it
from a shell where your SSH key is loaded.)

## Not changed, suggested

- (Done after the review, on request: the `quiet` option below.)
- Remaining ruff findings (re-exports in `__init__.py`, `zip` without
  `strict`, never-mutated mutable defaults): harmless.
- `ashdisperse_dev.ipynb` (modified, not committed) was left alone.

## Final test runs

- Python: 125 passed, 4 skipped, 87 warnings in 235.64s (0:03:55)
- Fortran: 35 passed, 4 skipped.
- Docs: no warnings.
- Examples: all five run (above).

## Quiet met loading (2026-11-18, on request)

- `set_met(..., quiet=True)`, `NetcdfMet(file, quiet=...)`,
  `NetcdfMet.load(file, quiet=...)`, `MetDataset(..., quiet=...)`,
  `download(..., quiet=...)`; `ashdisperse.met.set_quiet()` / `is_quiet()`
  set the default for calls that do not say (a call's own value wins).
- Loading prints one line, `Met data: <file> (<layout>)`, instead of the
  adapters' four emoji lines.  "No layout matched" and height-derivation
  failures are now `UserWarning`s (shown even when quiet).
- Quiet ERA5 downloads pass `quiet=True, progress=False` to the CDS client.
- MetPy's "Saturation mixing ratio is undefined" (expected above about
  50 km; the code sets the mixing ratio to 0 there) is filtered.
- `examples/ensemble.py` loads quietly.
- Tests: new `test_quiet_met_loading` (per call, global, a call's
  `quiet=False` overriding the global, through `set_met`); met and CLI
  tests 32 passed, 4 skipped; full suite 126 passed, 4 skipped.  Live: quiet ecmwf, gfs and gfs-archive
  downloads printed nothing.
