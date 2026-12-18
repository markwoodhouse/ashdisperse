"""Maps of fields (ashdisperse.maps) and their GIS files."""
import sqlite3
import xml.etree.ElementTree as ET

import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import rioxarray
from shapely.geometry import Point, box

import ashdisperse as ad
from ashdisperse import maps

LEVELS = {"Disruptive": 14.0, "Disturbing": 1.4}          # in any order
VENT = (-6.1009, 105.4233)                                 # Krakatau


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


def _raster(M=8, lat=VENT[0], lon=VENT[1], half=60e3, step=2e3):
    """An ensemble raster: a round deposit of peak 2^(m + 1) kg/m² in member m."""
    from ashdisperse.raster import _georeferenced

    x = np.arange(-half, half + 1, step)
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    load = np.stack([2.0 ** (m + 1) * np.exp(-r2 / (2 * 20e3**2)) for m in range(M)])
    return _georeferenced(xr.Dataset(
        dict(ash_load=(("member", "y", "x"), load, dict(units="kg/m**2", long_name="total ash load"))),
        coords=dict(x=x, y=x, member=np.arange(1, M + 1)),
        attrs=dict(latitude=lat, longitude=lon, source_name="Krakatau", utmcode=0)))


def test_exceedance_carries_its_names_and_place():
    ras = _raster()
    P = ad.exceedance(ras, LEVELS)
    assert list(P.level_name.values) == ["Disruptive", "Disturbing"] and list(P.level.values) == [14.0, 1.4]
    assert np.array_equal(P.values, ad.exceedance(ras, [14.0, 1.4]).values)
    da = maps.as_map(P)
    assert da.rio.crs.to_epsg() == 32748
    k = int(np.argmin(np.abs(ras.x.values)))
    assert maps.vent_xy(da) == pytest.approx((da.x.values[k], da.y.values[k]), abs=1e-6)
    assert [n for _, n in maps._panels(da)] == ["Disruptive (≥ 14 kg/m²)", "Disturbing (≥ 1.4 kg/m²)"]


def test_load_at_probability_inverts_exceedance():
    ras = _raster()
    L = ad.load_at_probability(ras, [0.25, 0.5, 1.0])
    k = ras.sizes["x"] // 2
    assert L.values[:, k, k].tolist() == [2.0**7, 2.0**5, 2.0]     # 2, 4 and 8 of the 8 members
    w = np.array([1.0, 0, 0, 2, 0, 0, 0, 1])
    Lw = ad.load_at_probability(ras, [0.25, 0.75, 0.76], weights=w)
    assert Lw.values[:, k, k].tolist() == [2.0**8, 2.0**4, 2.0]
    # P(load >= v) >= p exactly where the load of probability p is at least v
    rng = np.random.default_rng(1)
    ras["ash_load"] = ras.ash_load.copy(data=rng.lognormal(size=ras.ash_load.shape))
    for p in (0.1, 0.3, 0.5, 0.875):
        for v in (0.5, 1.0, 3.0):
            assert np.array_equal(ad.exceedance(ras, [v], w + 0.3).values[0] >= p * (1 - 1e-12),
                                  ad.load_at_probability(ras, p, w + 0.3).values[0] >= v)
    for bad in (0.0, 1.1):
        with pytest.raises(ValueError, match="probabilities"):
            ad.load_at_probability(ras, bad)


def test_classes():
    c = maps.Classes(LEVELS, None, 100.0, "kg/m²")
    assert list(c.levels) == [1.4, 14.0] and c.names == ["Disturbing", "Disruptive"]
    assert c.labels == ["Disturbing (1.4 – 14 kg/m²)", "Disruptive (≥ 14 kg/m²)"]
    assert list(maps.Classes(None, None, 35.0).levels) == [0.01, 0.1, 1.0, 10.0]
    p = maps.Classes(None, None, 1.0, probability=True)
    assert tuple(p.levels) == maps.PROBABILITIES and p.labels[0] == "5% – 10%"
    assert len(set(p.colours)) == len(p.levels)
    with pytest.raises(ValueError, match="different"):
        maps.Classes([1.0, 1.0], None, 1.0)


def _colour_at(fig, ax, x, y):
    fig.canvas.draw()
    px, py = ax.transData.transform((x, y))
    buf = np.asarray(fig.canvas.buffer_rgba())
    return matplotlib.colors.to_hex(buf[buf.shape[0] - 1 - int(round(py)), int(round(px)), :3] / 255.0)


def test_plot_map_draws_each_class_in_its_colour(tmp_path):
    P = ad.exceedance(_raster(), LEVELS)
    f = tmp_path / "m.pdf"
    fig, axs = ad.plot_map(P, show=False, save=str(f), scalebar=False)
    assert axs.shape == (1, 2) and f.stat().st_size > 0
    da, c = maps.as_map(P), maps.Classes(None, None, 1.0, probability=True)
    for panel, ax in zip(da, axs.flat):
        k = np.searchsorted(c.levels, panel.values, side="right") - 1
        seen = set()
        for j, i in np.argwhere(k >= 0):
            here = k[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2]
            x, y = da.x[i], da.y[j]
            inside = ax.get_xlim()[0] < x < ax.get_xlim()[1] and ax.get_ylim()[0] < y < ax.get_ylim()[1]
            if k[j, i] not in seen and here.size == 9 and np.all(here == k[j, i]) and inside:
                seen.add(k[j, i])                  # within a class, not on its edge
                assert _colour_at(fig, ax, x, y) == c.colours[k[j, i]]
        assert len(seen) >= 3
    assert [a.get_title(loc="left")[:3] for a in axs.flat] == ["(a)", "(b)"]
    # a class that is nowhere reached; one map, in given axes
    fig, axs = ad.plot_map(ad.exceedance(_raster(), [1.0, 1e6]), show=False)
    assert "below 5% everywhere" in [t.get_text() for t in axs[0, 1].texts]
    fig, ax = plt.subplots()
    f2, a2 = ad.plot_map(P.sel(level=1.4), ax=ax, show=False, axes="km", background=None)
    assert f2 is fig and a2 is ax and "km east" in ax.get_xlabel()
    with pytest.raises(ValueError, match="single map"):
        ad.plot_map(P, ax=ax, show=False)


def test_land():
    # Java at Jakarta, the Java Sea, and Rakata
    g = maps.land("EPSG:4326", (105.0, 107.5, -7.0, -5.0)).union_all()
    assert g.contains(Point(106.85, -6.3)) and not g.contains(Point(106.5, -5.5))
    assert g.contains(Point(105.44, -6.153))
    # across the date line (Taveuni, Fiji, is on it), in UTM zone 1
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 32701, always_xy=True)
    x, y = tr.transform([179.9, -179.95], [-16.95, -16.75])
    e, n = tr.transform(180.0, -16.9)
    g = maps.land("EPSG:32701", (e - 2e5, e + 2e5, n - 2e5, n + 2e5))
    b = g.total_bounds
    assert b[0] < e - 1e5 and b[2] - b[0] < 5e5 and g.union_all().distance(Point(x[0], y[0])) < 5e3


def test_layers_places_and_bounds(tmp_path):
    P = ad.exceedance(_raster(), [1.0])
    zones = gpd.GeoDataFrame({"zone": ["north", "south"]}, geometry=[box(105, -6, 106, -5.5), box(105, -6.8, 106, -6)],
                             crs=4326)
    file = tmp_path / "zones.gpkg"
    zones.to_file(file)
    towns = {"Serang": (-6.12, 106.15), "Cilegon": (-6.0, 106.05), "London": (51.5, -0.1)}
    fig, axs = ad.plot_map(P, overlays=[(str(file), dict(labels="zone", edgecolor="r"))], places=towns, show=False,
                           bounds=(105.0, -6.8, 106.4, -5.5))
    ax = axs[0, 0]
    texts = {t.get_text(): t for t in ax.texts}
    assert {"north", "south", "Serang", "Cilegon"} <= set(texts) and "London" not in texts
    r = fig.canvas.get_renderer()
    a, b = (texts[k].get_window_extent(r) for k in ("Serang", "Cilegon"))
    assert maps._overlap(a, b) == 0.0
    lon, lat = maps.transform(32748, 4326, np.mean(ax.get_xlim()), np.mean(ax.get_ylim()))
    assert (lon, lat) == pytest.approx((105.7, -6.15), abs=0.02)
    with pytest.raises(ValueError, match="no column 'nme'"):
        ad.plot_map(P, overlays=(zones, dict(labels="nme")), show=False)
    pts = gpd.GeoDataFrame({"Name": ["Serang"]}, geometry=[Point(106.15, -6.12)], crs=4326)
    assert maps._places(pts) == [("Serang", -6.12, 106.15)]


def test_view():
    da = maps.as_map(_raster().ash_load[7])                    # 256 kg/m² at the vent, e-folding in 28 km
    x, y = da.x.values, da.y.values
    wide = maps.view_of([da], 100.0)
    assert x[0] < wide[0] < wide[1] < x[-1] and y[0] < wide[2] < wide[3] < y[-1]
    # the deposit goes on past the data: the map does not
    assert maps.view_of([da], 1.0) == (x[0], x[-1], y[0], y[-1])


def test_lonlat_ticks_are_at_their_degrees():
    da = maps.as_map(ad.exceedance(_raster(lat=64.0, lon=-19.7), [1.0]))
    fig, axs = ad.plot_map(da, show=False)
    ax = axs[0, 0]
    y0 = ax.get_ylim()[0]
    ticks = [(t, s.get_text()) for t, s in zip(ax.get_xticks(), ax.get_xticklabels())]
    assert len(ticks) >= 2
    for x, s in ticks:
        assert s.endswith("°W")
        assert maps.transform(da.rio.crs, 4326, x, y0)[0] == pytest.approx(-float(s[:-2]), abs=1e-3)


@pytest.mark.parametrize("crs", [None, "EPSG:4326"])
def test_geotiff_and_its_style(tmp_path, crs):
    P = ad.exceedance(_raster(), LEVELS)
    f = str(tmp_path / "p.tif")
    assert ad.write_geotiff(f, P, crs=crs) == f
    with rioxarray.open_rasterio(f) as t:
        assert t.rio.crs.to_epsg() == (32748 if crs is None else 4326)
        assert t.attrs["long_name"] == ("Disruptive", "Disturbing") and t.y.values[0] > t.y.values[-1]
        if crs is None:
            assert np.array_equal(t.values[:, ::-1], P.values)
    # it reads back as the same map
    back = maps.as_map(f)
    assert back.name == P.name and list(back.level.values) == [14.0, 1.4]
    assert maps.vent_xy(back) == pytest.approx(maps.vent_xy(maps.as_map(P)) if crs is None else VENT[::-1])
    # QGIS takes the first item that the value does not exceed
    items = ET.parse(tmp_path / "p.qml").getroot().iter("item")
    items = [(float(i.get("value")), i.get("color"), i.get("alpha")) for i in items]
    c = maps.Classes(None, None, 1.0, probability=True)
    for v, want in ((0.0499, None), (0.05, 0), (0.0999, 0), (0.1, 1), (0.5, 3), (0.9, 5), (1.0, 5)):
        _, colour, alpha = next(i for i in items if v <= i[0])
        assert (alpha == "0") if want is None else (colour, alpha) == (c.colours[want], "255")


def test_geopackage_and_its_styles(tmp_path):
    P = ad.exceedance(_raster(), {**LEVELS, "Never": 1e6})
    f = str(tmp_path / "p.gpkg")
    with pytest.warns(ad.AshDisperseWarning, match="Never nowhere reaches"):
        ad.write_geopackage(f, P)
    g = gpd.read_file(f, layer="Disturbing")
    c = maps.Classes(None, None, 1.0, probability=True)
    assert list(g.label) == c.labels[-len(g):] and np.isnan(g.upper.iloc[-1])
    cells = np.count_nonzero(P.sel(level=1.4) >= 0.5) * 2e3**2
    assert g[g.lower >= 0.5].area.sum() == pytest.approx(cells, rel=0.1)
    assert gpd.read_file(f, layer="vent").name[0] == "Krakatau"
    with sqlite3.connect(f) as db:
        styles = dict(db.execute("SELECT f_table_name, styleQML FROM layer_styles WHERE useAsDefault = 1"))
    assert set(styles) == {"Disturbing", "Disruptive", "vent"}
    cats = ET.fromstring(styles["Disturbing"].split("\n", 1)[1]).iter("category")
    assert [x.get("value") for x in cats] == c.labels
    # replaced, not added to
    with pytest.warns(ad.AshDisperseWarning, match="is replaced"):
        ad.write_geopackage(f, P.sel(level=1.4), crs="EPSG:4326")
    assert set(gpd.list_layers(f).name) == {"Disturbing", "vent", "layer_styles"}
    with pytest.raises(ValueError, match="nowhere reaches"), \
            pytest.warns(ad.AshDisperseWarning, match="has no layer"):
        ad.write_geopackage(f, P.sel(level=1e6))


def test_geotiffs_of_other_programs(tmp_path):
    f = str(tmp_path / "other.tif")
    maps.as_map(ad.exceedance(_raster(), [1.0])).isel(level=0, drop=True).drop_attrs(deep=False).rio.write_nodata(
        -1.0).rio.to_raster(f)
    da = maps.as_map(f)
    assert maps.vent_xy(da) is None and da.name != maps.PROBABILITY
    fig, ax = ad.plot_map(f, probability=True, vent=VENT, show=False)
    assert "Probability" in [a.get_ylabel() for a in fig.axes]
    for crs in (None, "EPSG:4326"):
        again = maps.as_map(ad.write_geotiff(str(tmp_path / f"{crs}.tif".replace(":", "")), f, probability=True, vent=VENT,
                                             crs=crs))
        assert again.name == maps.PROBABILITY and maps.vent_xy(again) is not None
    assert np.array_equal(maps.as_map(ad.write_geotiff(str(tmp_path / "again.tif"), f)).values, da.values)
    with pytest.raises(ValueError, match="no coordinate reference system"):
        maps.as_map(xr.DataArray(np.zeros((3, 3)), dims=("y", "x"), coords=dict(x=[0, 1, 2], y=[0, 1, 2])))
    with pytest.raises(TypeError, match="GeoTIFF"):
        maps.as_map(np.zeros((3, 3)))


def test_write_raster_leaves_the_raster_alone(tmp_path):
    ras = _raster()
    before = dict(ras.attrs), dict(ras.ash_load.attrs)
    f = ad.write_raster(tmp_path / "r.nc", ras)
    assert (dict(ras.attrs), dict(ras.ash_load.attrs)) == before and "easting" in ras.coords
    with xr.open_dataset(f) as ds:                             # the Fortran code's format
        assert "crs" not in ds.attrs and set(ds.ash_load.attrs) == {"units", "long_name"}
    back = ad.load_raster(f)
    assert maps.as_map(back.ash_load[2]).rio.crs.to_epsg() == 32748


# ----------------------------------------------------------------------
# across 180 degrees

def _across(lat=-39.28, lon=175.57, epsg=32760, east=500e3):
    """A load in UTM from a vent near 180 degrees, highest `east` m from it."""
    x0, y0 = maps.transform(4326, epsg, lon, lat)
    x, y = np.arange(-100e3, 900e3, 5e3) * np.sign(east), np.arange(-200e3, 200e3, 5e3)
    x.sort()
    X, Y = np.meshgrid(x, y)
    v = 20.0 * np.exp(-((X - east) / 2e5) ** 2 - (Y / 6e4) ** 2)
    da = xr.DataArray(v, dims=("y", "x"), coords=dict(x=x + x0, y=y + y0), name="ash_load",
                      attrs=dict(units="kg/m²", latitude=lat, longitude=lon))
    return da.rio.write_crs(epsg)


@pytest.mark.parametrize("vent, epsg, east", [((-39.28, 175.57), 32760, 500e3), ((-20.55, -175.4), 32701, -600e3)])
@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:3857"])
def test_files_stay_in_one_piece_across_180(tmp_path, vent, epsg, east, crs):
    import geopandas as gpd
    import rioxarray

    f = _across(*vent, epsg, east)
    around = maps.period(crs)
    levels = [0.1, 1.0, 10.0]
    with rioxarray.open_rasterio(ad.write_geotiff(str(tmp_path / "a.tif"), f, levels, crs=crs), masked=True) as t:
        t = t.load()[0]
    x0, y0 = maps.transform(4326, crs, vent[1], vent[0])
    west, _, e, _ = t.rio.bounds()
    assert west < x0 < e < west + 0.1 * around
    assert max(abs(west), abs(e)) > 0.5 * around                          # it goes on past 180
    # the highest load is where it was
    j, i = np.unravel_index(np.nanargmax(t.values), t.shape)
    vx, vy = maps.transform(4326, epsg, vent[1], vent[0])
    x, y = maps.transform(crs, epsg, float(t.x[i]), float(t.y[j]))
    assert np.hypot(x - vx - east, y - vy) < 10e3
    assert float(np.nanmax(t)) == pytest.approx(20.0, rel=0.01)
    # and so are the polygons, around the same vent
    name = ad.write_geopackage(str(tmp_path / "a.gpkg"), f, levels, crs=crs)
    b = gpd.read_file(name, layer="ash_load").total_bounds
    assert west <= b[0] < b[2] <= e
    at = gpd.read_file(name, layer="vent").geometry[0]
    assert (at.x, at.y) == pytest.approx((x0, y0))
    # a map of the file, and its labels
    fig, ax = ad.plot_map(str(tmp_path / "a.tif"), levels, places={"Chatham Islands": (-43.95, -176.55)}, show=False)
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert any(t.endswith("E") for t in ticks) and any(t.endswith("W") for t in ticks)
    assert not {"180°E", "180°W"} & set(ticks)


def test_a_geotiff_around_the_world_is_put_together(tmp_path):
    f = _across()
    wide = f.where(f > 0.1).rio.reproject("EPSG:3857", nodata=np.nan)     # what GDAL does with it
    assert float(wide.x[-1] - wide.x[0]) > 0.9 * maps.period(3857)
    wide.rio.to_raster(tmp_path / "wide.tif")
    da = maps.as_map(str(tmp_path / "wide.tif"), vent=(-39.28, 175.57))
    x = da.x.values
    assert x[-1] - x[0] < 0.05 * maps.period(3857) and np.allclose(np.diff(x), x[1] - x[0])
    assert np.isfinite(da.values).sum() == pytest.approx(np.isfinite(wide.values).sum(), rel=0.02)
    i = int(np.argmax(np.nan_to_num(da.values, nan=-np.inf).max(axis=0)))     # (columns of NaN: -inf)
    lon = maps.transform(3857, 4326, x[i], -4.7e6)[0] % 360.0
    at = maps.transform(4326, 32760, 175.57, -39.28)
    assert lon == pytest.approx(maps.transform(32760, 4326, at[0] + 500e3, at[1])[0] % 360.0, abs=0.3)


@pytest.mark.parametrize("crs", ["EPSG:32760", "EPSG:4326", "EPSG:3857"])
def test_land_and_layers_on_both_sides_of_180(crs):
    import geopandas as gpd
    from shapely.geometry import Point, box

    near = maps.transform(4326, crs, 179.0, -40.0)[0]
    for e in (185.0, -175.0):
        view = maps._bounds_view((172.0, -45.0, e, -34.0), crs, near)
        assert view[0] < near < view[1] < view[0] + 2e6 * (1e-5 if crs == "EPSG:4326" else 1.0)
    g = maps.land(crs, view)
    for lat, lon, dry in ((-38.69, 176.5, True), (-44.03, -176.40, True), (-40.0, 180.0, False), (-40.0, -178.0, False)):
        x, y = maps.transform(4326, crs, lon, lat, near=near)
        assert g.contains(Point(x, y)).any() == dry
    # a zone in two halves, as files have it, and one far away
    zones = gpd.GeoDataFrame(dict(name=["across", "far"]), crs=4326, geometry=[
        box(178, -42, 180, -38).union(box(-180, -42, -178, -38)), box(-10, 40, 10, 50)])
    seen = maps.layer_to_crs(zones, crs, view)
    for lon in (179.0, -179.0):
        x, y = maps.transform(4326, crs, lon, -40.0, near=near)
        assert seen[seen.name == "across"].contains(Point(x, y)).any()


def test_a_layer_of_the_world_on_a_utm_map():
    import geopandas as gpd
    from shapely.geometry import box

    world = gpd.GeoDataFrame(geometry=[box(-180, -90, 180, 90)], crs=4326)
    view = (2e5, 8e5, 5.4e6, 6.0e6)
    g = maps.layer_to_crs(world, "EPSG:32760", view)
    assert np.isfinite(g.total_bounds).all()
    assert g.contains(box(view[0], view[2], view[1], view[3])).all()


def test_labels_are_inside_the_figure(tmp_path):
    f = ad.write_geotiff(str(tmp_path / "a.tif"), _across(), [0.1], crs="EPSG:4326")
    for kw in ({}, dict(bounds=(172, -45, -175, -34))):
        fig, _ = ad.plot_map(f, [0.1, 1, 10], show=False, **kw)
        fig.draw_without_rendering()
        b = fig.get_tightbbox(fig.canvas.get_renderer())
        w, h = fig.get_size_inches()
        assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= w and b.y1 <= h


def test_warns_below_the_resolved_load(tmp_path):
    import warnings

    f = _across().assign_attrs(resolved_load=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ad.UnresolvedLevelWarning)
        fig, ax = ad.plot_map(f, show=False)                   # the default classes start there
        ad.plot_map(f, [0.5, 1, 10], show=False)
        assert maps._classes(f, None, None).levels.tolist() == [0.5, 1.0, 10.0]
        name = ad.write_geotiff(str(tmp_path / "a.tif"), f)
    with pytest.warns(ad.UnresolvedLevelWarning, match="0.1 kg/m², is below 0.5 kg/m²"):
        ad.plot_map(f, [0.1, 1], show=False)
    with pytest.warns(ad.UnresolvedLevelWarning):
        ad.plot_map(name, [0.1, 1], show=False)                # the file says so too
