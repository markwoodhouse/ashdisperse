# AshDisperse examples

All the examples model Hekla (Iceland), with a 10 km plume and five grain
classes from 1 mm to 30 µm. They use the ERA5 winds in
`data/hekla_era5_202405.nc`: 1–7 May 2024 every 6 hours, 63–65° N,
21–18° W, downloaded with `ashdisperse.met.ERA5`. Run them from this
directory. Outputs go to `out/`.

| example | code | what it shows |
|---|---|---|
| `single_case.py` | Python | one run: parameters from `hekla.toml`, met from the file, `resolve_load`, maps, GeoTIFF, result and raster files, loads at places |
| `ensemble.py` | Python | an ensemble over met times and diffusivities, combined into exceedance probabilities (`raster`, `exceedance`) |
| `hekla.toml` | both | the parameters, met data and outputs of one run: `ad.run("hekla.toml")` in Python, `ashdisperse hekla.toml` in Fortran |
| `hekla_source_ensemble.toml` | both | six source scenarios (emission profile × eruption rate) (`[[ensemble]]`; the Fortran code solves them together), one raster with every member over the area of interest, a box around Iceland (`interest_extent`) |
| `fortran_ensemble.sh` | Fortran + Python | an ensemble over met times run member by member (as array jobs on a cluster), combined in Python (`combine_rasters`, `exceedance`) |

## Python

```
python single_case.py
python ensemble.py --members 8
```

Run on a 4-core Xeon W-2125, `single_case.py` takes about 2 minutes, half of
it compiling the numba code on the first solve. `ensemble.py` takes about a
minute per member.

## Fortran

Build the Fortran code (see its README), then:

```
/path/to/ashdisperse hekla.toml --min-load 0.1      # the single case: about 1 minute
/path/to/ashdisperse hekla_source_ensemble.toml     # six scenarios: about 4 minutes
ASHDISPERSE=/path/to/ashdisperse ./fortran_ensemble.sh   # 14 members: about 7 minutes
```

The Fortran results open in Python:

```python
import ashdisperse as ad
result = ad.load_result("out/hekla_run.nc")      # maps, GeoTIFF, values_at ...
ras = ad.load_raster("out/source_ensemble_load.nc")  # ash_load(member, y, x)
P = ad.exceedance(ras, [0.1, 1.0, 10.0])
```

The single case solved in Python and in Fortran gives the same raster to
1e-14 of its peak.

## Other met data

To use other times or places, download the met data in Python and give the
file to either code:

```python
import ashdisperse as ad
params = ad.load_parameters("hekla.toml")
met = ad.set_met(params, source="ecmwf", datetime="2024-05-03 12:00",
                 met_filename="data/era5.nc")       # ERA5 (needs a ~/.cdsapirc)
met = ad.set_met(params, source="gfs-archive", datetime="2024-05-03 12:00",
                 met_filename="data/gfs.nc")        # GFS archive, 2021 onwards
met = ad.set_met(params, source="gfs", datetime="2026-11-18 12:00",
                 met_filename="data/gfs_fc.nc")     # GFS forecast, about the last two weeks
```

Each downloaded file can be used again with `source="local"`, and by the
Fortran code (`-m local -f data/gfs.nc -d "2024-05-03 12:00"`).
