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
