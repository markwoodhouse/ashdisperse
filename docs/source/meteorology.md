# Meteorology

The solver uses one vertical profile above the vent of:

- the wind (u east, v north);
- temperature, pressure and air density, for the settling speeds.

These come from the met data at the vent's latitude and longitude:
bilinear in latitude and longitude, at the nearest time step. Heights are
geometric, computed from the geopotential in double precision. The air
density allows for humidity when the data have it.

## Sources

`ad.set_met(params, source=..., datetime=..., met_filename=...)`, or
`-m SOURCE` on the command line:

| source | data | needs | file written |
|---|---|---|---|
| `"local"` | a NetCDF file you have: any layout below | the file | — |
| `"ecmwf"` | ERA5 reanalysis, 37 pressure levels, from the Copernicus CDS | a CDS account (`~/.cdsapirc`) | `./MetData/era5_download.nc` |
| `"gfs"` | GFS forecast, 0.25°, from the UCAR THREDDS server (about the last two weeks, and the coming 16 days) | nothing | `./MetData/gfs_download.nc` |
| `"gfs-archive"` | GFS, 0.25°, from NOAA's archive on AWS (2021 onwards) | nothing | `./MetData/gfs_archive_download.nc` |
| `"interface"` | asks: a file, a download, or the standard atmosphere with a uniform wind | — | — |

`met_filename` sets where a download is written.

Loading prints one line saying what was read, and downloads print their
progress. `quiet=True` silences both, for one call:

```python
met = ad.set_met(params, source="local", met_filename="era5.nc", datetime=when, quiet=True)
```

For every later call, use `ashdisperse.met.set_quiet()`; `set_quiet(False)`
restores the messages. The classes (`NetcdfMet.load(file, quiet=...)`,
`ERA5(file, quiet=...)`, `download(..., quiet=...)`) take the same option.
Problems, such as a file without humidity, are still reported as warnings.

A downloaded file can be used again with `source="local"`, or given to the
Fortran code (`-m local -f FILE`). The two codes read the same profile from
it, to 1e-16.

### GFS archive

The archive's files are global GRIB2 files with several hundred fields.
`GFSArchive` reads the file's index and fetches only the isobaric height,
temperature, humidity and wind records, in parallel byte ranges. That is
about 140 MB per time at 0.25°, or 12 MB at 1°
(`download(..., resolution="1p00")`). The records are cut to the area and
written as NetCDF (about 60 kB).

Each time is taken from the latest 6-hourly cycle at or before it, at
forecast hour 0 to 5. `cycle=` picks another cycle.

### Several times or a larger area

The classes in `ashdisperse.met` download ranges of times and areas
directly:

```python
from datetime import datetime
from ashdisperse.met import ERA5, GFSArchive

era5 = ERA5("hekla_202405.nc")
era5.download(extent=[-21.0, -18.0, 63.0, 65.0],          # west, east, south, north
              datetime_start=datetime(2024, 5, 1), datetime_end=datetime(2024, 5, 7, 18),
              timestep_hours=6)
profile = era5.extract(63.983, -19.666, datetime(2024, 5, 3, 12))
```

`examples/data/hekla_era5_202405.nc` was made this way.

## File layouts

Both codes read pressure-level NetCDF files in these layouts:

| layout | variables | levels |
|---|---|---|
| ERA5 (CDS) | `z` (geopotential), `t`, `u`, `v`, `r` | `pressure_level` (hPa); `level` in older files, which may lack `r` |
| GFS forecast (THREDDS) | `Geopotential_height_isobaric`, `Temperature_isobaric`, `u-component_of_wind_isobaric`, `v-component_of_wind_isobaric`, `Relative_humidity_isobaric` | `isobaric` (Pa) |
| GFS archive (cfgrib) | `gh` (geopotential height), `t`, `u`, `v`, `r` | `isobaricInhPa` (hPa) |

The time coordinate is `valid_time` or `time`. Longitudes may run 0–360 or
-180–180. Files without humidity are read as dry air, with a warning.
Levels with missing values are left out.

## Profiles and soundings

- `ashdisperse.met.read_wyoming_radiosonde(file)` and
  `read_wyoming_legacy_radiosonde(file)` read soundings from the University
  of Wyoming archive (CSV and text list formats).
- `MetData()` with no data is the standard atmosphere. Give it a wind before
  solving, with `met.set_zuv_data(z, u, v)` (arrays, in m and m/s).
- `ad.save_met(met, file)` and `ad.load_met(file)` store a profile.
- `ashdisperse.met.read_profile(file)` reads a text profile, as `ad.run` and
  the Fortran code do with `[met] source = "profile"`. It has columns `altitude u v`, or `altitude u v temperature pressure
  density`, in SI units with the altitude increasing.

`ad.wind_plot(met, z=heights)` draws the wind hodograph.

## Met climatologies

`ashdisperse.met.MetRepo` samples the met data at a point from a folder of
monthly files (`YYYYMM.nc`, such as ERA5 downloads), for an ensemble:

```python
repo = ad.met.MetRepo("era5", lat=-6.10, lon=105.42)
repo.hours = [0, 12]                                # UTC; also years, months, days
repo.seasons = [{"name": "NW monsoon", "months": [12, 1, 2]},
                {"name": "SE monsoon", "months": [6, 7, 8]}]

df = repo.retrieve(100, seed=1)                     # 100 times, with their profiles
for k in df.index:
    met = ad.met.load_met_from_repodf(df, k)
    result = ad.solve(params, met)
```

- Each time is drawn at random from all the time steps in the files, so a time
  can be drawn more than once; with `replacement=False` none is. With the same
  `seed` the sample is the same each time, and a larger sample adds to a
  smaller one.
- `years`, `months`, `days` and `hours` restrict the times. All are used if
  they are not set.
- `seasons` label the times, in the `season` column. To sample one season
  only, set `months`.
- `repo.sample(100, seed=1)` gives the same times without their profiles: the
  `file` and `time` of each. This is enough for `ad.set_met`, or for the
  `[met]` section of a parameter file.
- `repo.times()` lists all the times. It opens every file once, which can take
  some minutes for a long record on a network drive.
- `retrieve(..., processes=4)` reads the files in four processes.

`ashdisperse.met.repository.plot_windroses(df, [5000, 10000], col="season")`
plots wind roses at the given altitudes (m). It needs the `windrose` package:
`pip install "ashdisperse[windrose]"`.

## Vertical diffusivity from the met data

`[physical] Kappa_v` may be a constant, or a profile with heights
`Kappa_v_z`. A turbulent part can be added from the met data
(`Kappa_v_model`). It can be a boundary-layer K-profile (Troen & Mahrt
1986; Holtslag & Boville 1993), a local shear and stability closure
(Louis 1979), or both. Its surface inputs (`blh`, `u_star`, `heat_flux`)
are given, or are read from an ERA5 single-level file with
`ashdisperse.met.diffusivity.surface_layer_from_netcdf`. See
{doc}`parameters`.

The solver evaluates the model itself, fitted on the pieces of the lower
domain like the met profiles ({doc}`method`). The result also records it
as a table: 64 points across the boundary layer, and the met levels
(`Kappa_v_model_z`, `Kappa_v_model_values`). The table is linear between
its points and lies below the curved K-profile, up to 14% next to the
ground. Solving with the table instead moved the Hekla ground loads by
up to 3e-5.
