# Maps and GIS files

`ad.plot_map` draws maps for publication. `ad.write_geotiff` and
`ad.write_geopackage` write the same map for QGIS, in the same classes and
colours.

```python
import ashdisperse as ad

levels = {"Disturbing": 1.4, "Disruptive": 14, "Damaging": 140}     # kg/m²
ras = ad.load_raster("loads.nc")               # an ensemble's loads
P = ad.exceedance(ras, levels)

ad.plot_map(P, save="hazard.pdf")              # a panel for each level
ad.write_geotiff("hazard.tif", P)              # a band for each level
ad.write_geopackage("hazard.gpkg", P)          # a layer of polygons for each level
```

The raster is made by `ad.raster` or by the Fortran code; see
{doc}`ensembles`.

## What can be mapped

| Data | Map |
|---|---|
| `result.plot(...)`, or `ad.plot_map(result.field(...))` | a run's load, settling flux or concentration |
| `ad.plot_map(ras.ash_load[k])` | the load of one member of a raster |
| `ad.plot_map(ad.exceedance(ras, levels))` | the probability that the load reaches each level |
| `ad.plot_map(ad.load_at_probability(ras, [0.5, 0.1]))` | the load that is reached with each probability |
| `ad.plot_map("file.tif")` | the bands of a GeoTIFF |

A GeoTIFF that AshDisperse did not write does not say what it holds. Say if
it holds probabilities, and where the vent is:

```python
ad.plot_map("Exceedance_Krakatau_VEI5.tif", probability=True, vent=(-6.101, 105.423))
```

## Classes

`levels` are the lower ends of the classes. A value equal to a level is in
its class. The last class has no upper end.

- A list, such as `[0.1, 1, 10]`, gives a colour bar.
- A dict of names gives a legend of the names.
- By default, probabilities are in classes from 5, 10, 25, 50, 75 and 90%,
  and loads in decades.

In `ad.exceedance`, a dict of levels names the panels, and the classes of
`plot_map` are then of the probability.

### Levels below the resolved load

`resolve_load` makes sure of one contour, `min_load`, and of the loads above
it. Contours below that can be wrong, and can show ash that has wrapped around
a grain class's domain. So after `resolve_load`:

- the default classes start at `min_load`;
- a map, a file or `ad.exceedance` with a lower level gives an
  `UnresolvedLevelWarning`. To map that level, solve again with a smaller
  `min_load`.

`result.resolved_load` is this load. It is saved with the result and with
rasters. It is for the total load: a class whose own load is all below it,
often the finest, is not resolved.

## What is under and over the field

```python
ad.plot_map(P,
            bounds=(101, -10.6, 110.8, -1.4),          # west, south, east, north
            overlays=[("zones.gpkg", dict(linestyle="--", labels="name"))],
            places={"Jakarta": (-6.2, 106.82), "Serang": (-6.12, 106.15)},
            width=7.0, save="hazard.pdf")
```

- **Background.** The default, `"land"`, is the coast of Natural Earth at
  1:10m, which comes with AshDisperse and needs no network. It is good to
  about a kilometre. For a finer coast, give a file of land polygons, such as
  GSHHG's: `land="GSHHS_f_L1.shp"`. `background="topo"` is OpenTopoMap, and
  the name of any other
  [contextily](https://contextily.readthedocs.io) provider works, such as
  `"CartoDB.Positron"`. These are downloaded.
- **`overlays`** are files that geopandas reads, or GeoDataFrames, in any
  coordinate system. Each can have a style: geopandas' plot keywords, and
  `labels`, the column of names to write.
- **`places`** are names to mark, at (latitude, longitude). They are written
  so that they do not overlap, as far as there is room.
- **`bounds`** can also be a map layer, such as the file of a target area.
- **`axes`** are `"lonlat"`, `"km"` (from the vent), or `None`.

Save to `.pdf` or `.svg` for vector graphics with text that can be edited, or
to `.png` at `dpi`. `width` is the figure's width in inches: set the width
that it is printed at, and the text has the right size.

`result.plot` takes the same options. It shows finer classes by default, and
axes in km.

With an area of interest (`[solver] interest_extent` or `interest_radius`),
the maps and files of a result stop at its box, as the ash outside it is not
all modelled. `extent=(xmin, ymin, xmax, ymax)`, in m from the vent, gives
more or less.

## QGIS

- `ad.write_geotiff` writes the field's values, and their classes and colours
  to a `.qml` file of the same name. QGIS uses it when it opens the GeoTIFF.
  Keep the two files together.
- `ad.write_geopackage` writes the classes as polygons, with the columns
  `lower`, `upper` and `label`, and the vent. The styles are in the file.

Both take the `levels` and `cmap` of `plot_map`, and `crs`, such as
`crs="EPSG:4326"`. The default is the vent's UTM zone.

For one run there are `result.to_geopackage("load.gpkg", levels)` and
`result.to_geotiff("load.tif", levels=levels)`.

### Near 180° longitude

Maps and files can cross 180°, for example from New Zealand, Fiji or Tonga.

- In UTM, the default, nothing special happens.
- In degrees and in web Mercator, coordinates carry on past 180° (170° W is
  190) so that the deposit stays in one piece next to its vent.
- QGIS cuts a *raster* in degrees at 180° when the project has another
  coordinate system. Use the default UTM, or a national grid such as
  `crs="EPSG:2193"` for New Zealand. The polygons of a GeoPackage are not cut.
- `ad.plot_map` puts back together a GeoTIFF that another program has spread
  around the world.
