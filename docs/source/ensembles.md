# Ensembles and hazard maps

A probabilistic hazard map combines many runs (members), for example:

- over met times sampled from a climatology;
- over uncertain source parameters (eruption rate, column height, emission
  profile, duration);
- over the diffusivities.

The probability that the load at a place reaches a level is the weighted
fraction of members whose load there reaches it.

AshDisperse builds such maps in three steps:

1. **Solve each member.** Use `resolve_load`, so that each member is resolved
   at the contour of interest. Members may end on different grids.
2. **Put every member's total load on one shared grid.** `ad.raster`
   evaluates each grain class's Fourier series exactly at the grid nodes. Any
   resolution can be chosen, whatever the members' own grids.
3. **Combine.** `ad.exceedance(raster, levels, weights=None, scale=None)`
   gives the probability that the load is at least each level, on that grid.

## The area of interest

A hazard map covers a fixed region, so set it as the area of interest,
`[solver] interest_extent = [xmin, xmax, ymin, ymax]` (m from the vent):

- each member's emission is cut to the release heights whose ash lands in
  the box padded by half the distance of its furthest corner, so that fine
  grains, which mostly travel far beyond it, need far smaller domains and
  grids;
- `resolve_load` resolves the contour inside the box only, and domains are
  doubled only until they hold the padded box;
- `ad.raster` (and the Fortran `raster_output`) default to the box, so every
  member shares one grid.

Each raster records the fraction of each class's mass that is not modelled,
`cut_fraction(member, grains)`. When the wind turns with height, ash
released above the cut can land back inside; that emission is kept. To
check how much ash the area of interest misses in a case, solve it again
without one (see {doc}`method`). A disc, `interest_radius`, does the same around the vent.
`examples/hekla_source_ensemble.toml` uses a box around Iceland.

## Python

`examples/ensemble.py` draws the met time (from the example file) and the
diffusivities (log-uniform) for each member:

```{literalinclude} ../../examples/ensemble.py
:language: python
:start-after: rng = np.random.default_rng(args.seed)
:end-before: ad.write_geotiff
```

```{image} _static/ensemble_exceedance.png
:alt: Exceedance probabilities of 0.1, 1 and 10 kg/m² for the Hekla ensemble
```

### Scaling by mass

The load is linear in the erupted mass (eruption rate × duration).
`result.change_MER(...)` and `result.change_duration(...)` rescale a result
without solving again. `exceedance` scales each member's load by its `scale`:
one value per member, or a list of values, draws that share the member's
weight equally. A study can therefore draw several source masses per met
sample at no solving cost:

```python
# each member solved at the mass ras.MER * ras.duration; three draws each
mass = ras.MER.values * ras.duration.values
P = ad.exceedance(ras, levels, scale=[draws / m for draws, m in zip(drawn_masses, mass)])
```

## Fortran

For thousands of members, run the Fortran code. There are two patterns.

**One job per member.** Run each member as its own job, for example a
cluster array job, writing only its raster (`--raster FILE --no-spectral`).
Then combine the files in Python:

```python
ras = ad.combine_rasters(sorted(glob.glob("members/*.nc")))   # ash_load(member, y, x)
P = ad.exceedance(ras, [0.1, 1.0, 10.0])
```

`combine_rasters` holds every member in memory. For thousands of files, give
`exceedance` the file names instead: it reads them one at a time (`workers`
at once, which helps on a network share), so it needs the memory of one
raster only:

```python
P = ad.exceedance(sorted(glob.glob("members/*.nc")), [0.1, 1.0, 10.0], workers=16)
```

`examples/fortran_ensemble.sh` does this for 14 met times.

**Source scenarios in one run.** Members that differ only in the source
can be listed as `[[ensemble]]` tables in one run file. The source here is
any of `MER`, `duration`, `proportion`, `lower`, `upper`, `profile` and
`Suzuki_k`. The Fortran code then solves them together, sharing every
vertical factorisation. With `min_load` set, each member still resolves its
own contour. The raster file holds every member. `ad.run` reads the same file
in Python, and solves each member by itself.

```{literalinclude} ../../examples/hekla_source_ensemble.toml
:language: toml
:start-after: "[run]"
```

## Maps

`ad.plot_map(P)` draws a panel for each level. `ad.write_geotiff("P.tif", P)`
and `ad.write_geopackage("P.gpkg", P)` write them for QGIS, in the same
colours. `ad.load_at_probability(ras, [0.5, 0.1])` is the other way round: the
load that is reached with each probability. See {doc}`maps`.
