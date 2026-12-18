"""Tests of the result fields, plots and GIS output (ashdisperse.core)."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ashdisperse as ad
from ashdisperse.config import set_num_threads
from ashdisperse.core import fields as F
from test_solver import _params, met  # noqa: F401  (met is a fixture)

QUANTITIES = ("ash_load", "settling_flux", "ground_conc")


@pytest.fixture(scope="module")
def result(met):
    set_num_threads(2)
    return ad.solve(_params(Nx_log2=5, Ny_log2=5), met)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_series_equals_own_grid(result):
    # the Fourier series evaluated at a class's own grid points is its
    # inverse FFT (result.C0, .Cz, .SettlingFlux), Nyquist modes included
    r = result
    D = r.params.source.duration
    native = {"ash_load": r.SettlingFlux * D, "settling_flux": r.SettlingFlux, "ground_conc": r.C0}
    for name in QUANTITIES:
        for g in range(r.grain_classes):
            ev = F.evaluate_grid(r, F.quantity(name), g, None, r.x[:, g], r.y[:, g])
            ref = native[name][:, :, g]
            assert np.abs(ev - ref).max() <= 1e-12 * np.abs(ref).max()
    for k in (0, 4):
        for g in range(r.grain_classes):
            ev = F.evaluate_grid(r, F.quantity("conc"), g, k, r.x[:, g], r.y[:, g])
            ref = r.Cz[:, :, k, g]
            assert np.abs(ev - ref).max() <= 1e-12 * np.abs(ref).max()


def test_field_total_is_sum_of_classes_and_matches_points(result):
    r = result
    ext = (-1e5, 1e5, -1e5, 1e5)
    tot = r.field(extent=ext, resolution=4000.0)
    parts = [r.field(grain=g, extent=ext, resolution=4000.0) for g in range(r.grain_classes)]
    assert np.allclose(tot.values, sum(p.values for p in parts), rtol=0, atol=1e-12 * float(tot.max()))
    assert tot.rio.crs.to_epsg() == r.crs
    assert tot.attrs["units"] == "kg/m²" and tot.attrs["grain_classes"] == [0, 1]
    # values_at at grid nodes equals the grid
    from pyproj import Transformer
    tr = Transformer.from_crs(f"EPSG:{r.crs}", "EPSG:4326", always_xy=True)
    j, i = np.unravel_index(int(np.argmax(tot.values)), tot.shape)
    pts = [(j, i), (j + 3, i - 2), (2, 5)]
    lonlat = [tr.transform(float(tot.x[b]), float(tot.y[a])) for a, b in pts]
    vals = r.values_at([(lat, lon) for lon, lat in lonlat])
    assert np.allclose(vals, [float(tot.values[a, b]) for a, b in pts], rtol=1e-9, atol=1e-12)
    one = r.values_at((lonlat[0][1], lonlat[0][0]))
    assert isinstance(one, float) and np.isclose(one, vals[0])
    bg = r.values_at([(lat, lon) for lon, lat in lonlat], by_grain=True)
    assert bg.shape == (3, 2) and np.allclose(bg.sum(axis=1), vals)
    # far outside every class's domain
    assert r.values_at((10.0, 100.0)) == 0.0


def test_field_default_grid_holds_the_deposit(result):
    # mass on the default grid: the extent holds what is above 1e-4 of the peak
    r = result
    da = r.field()
    res = da.attrs["resolution"]
    mass = float(da.sum()) * res**2
    emitted = r.params.source.MER * r.params.source.duration
    assert abs(mass / emitted - 1.0) < 1e-2
    side = max(da.shape)
    assert F.MIN_POINTS <= side <= F.MAX_POINTS + 1


def test_resample_keeps_the_series(result):
    r = result
    up = r.resample(6, 6)
    pts = [(r.params.source.latitude - 0.2, r.params.source.longitude + 0.3), (63.0, -18.5)]
    assert np.allclose(up.values_at(pts), r.values_at(pts), rtol=1e-12, atol=1e-15)
    # the coefficients off the old Nyquist row and column are copied
    assert np.array_equal(up.C0_FT[:16, :16], r.C0_FT[:16, :16])
    assert np.array_equal(up.C0_FT[64 - 15:, :16], r.C0_FT[17:, :16])
    with pytest.raises(ValueError, match="refines only"):
        up.resample(5, 6)


def test_arrays_are_read_only_and_outputs_leave_them_unchanged(result, tmp_path):
    r = result
    for a in (r.x, r.y, r.C0, r.Cz, r.SettlingFlux):
        with pytest.raises(ValueError):
            a.flat[0] = 1.0
    before = [a.copy() for a in (r.C0_FT, r.Cz_FT, r.C0, r.Cz, r.SettlingFlux)]
    r.plot(show=False)
    r.plot("settling_flux", grain=1, logscale=False, show=False)
    r.plot_heights(grain=0, show=False)
    r.plot_isosurface(1, 1e-6, show=False)
    r.plot_spectrum(0, show=False)
    r.to_geotiff(str(tmp_path / "a.tif"), threshold=1e-3)
    r.contours([0.1, 1.0])
    r.webmap(str(tmp_path / "m.html"), grain="each")
    after = (r.C0_FT, r.Cz_FT, r.C0, r.Cz, r.SettlingFlux)
    assert all(np.array_equal(b, a) for b, a in zip(before, after))


def test_plot_levels_norm_and_colourbar_agree(result):
    r = result
    fig, ax, cbar = r.plot(levels=[0.01, 0.1, 1.0, 10.0], show=False)
    cs = cbar.mappable
    assert np.allclose(cs.levels, [0.01, 0.1, 1.0, 10.0])
    assert np.isclose(cs.norm.vmin, 0.01) and np.isclose(cs.norm.vmax, 10.0)
    fig, ax, cbar = r.plot(vmin=0.05, vmax=20.0, show=False)
    assert np.isclose(cbar.mappable.levels[0], 0.05) and cbar.mappable.levels[-1] <= 20.0
    # ticks at round distances from the vent, labelled in km
    x0, _ = r.vent_xy
    t = ax.get_xticks() - x0
    assert np.allclose(t / 1e3, np.round(t / 1e3, 6))
    # into existing axes
    fig2, ax2 = plt.subplots()
    f, a, _ = r.plot(grain=0, ax=ax2, colorbar=False, show=False)
    assert a is ax2 and f is fig2


def test_contour_areas_match_the_grid(result):
    r = result
    levels = [0.1, 1.0]
    g = r.contours(levels, resolution=1000.0)
    assert list(g.lower) == levels and np.isinf(g.upper.iloc[-1])
    da = r.field(resolution=1000.0, threshold=levels[0])
    cell = 1000.0**2
    for L in levels:
        area = g[g.lower >= L].geometry.area.sum()
        count = np.count_nonzero(da.values >= L) * cell
        assert abs(area / count - 1.0) < 0.05
    assert g.to_crs("EPSG:4326").crs.to_epsg() == 4326


def test_geotiff_georeferencing(result, tmp_path):
    import rioxarray

    r = result
    da = r.field(resolution=2000.0)
    fn = r.to_geotiff(str(tmp_path / "load.tif"), resolution=2000.0)
    t = rioxarray.open_rasterio(fn).squeeze()
    assert t.rio.crs.to_epsg() == r.crs
    # north-up, cell centres at the field's points
    assert t.y.values[0] > t.y.values[-1]
    assert np.allclose(np.sort(t.x.values), da.x.values) and np.allclose(np.sort(t.y.values), da.y.values)
    assert np.allclose(t.values[::-1], da.values)
    tr = t.rio.transform()
    assert np.isclose(tr.c, da.x.values[0] - 1000.0) and np.isclose(tr.f, da.y.values[-1] + 1000.0)


def test_webmap_layers(result, tmp_path):
    import folium

    m = result.webmap(str(tmp_path / "w.html"), grain="each")
    assert isinstance(m, folium.Map)
    layers = [c for c in m._children.values() if isinstance(c, folium.GeoJson)]
    assert len(layers) == result.grain_classes
    assert (tmp_path / "w.html").stat().st_size > 0


def test_maps_and_files_stop_at_the_area_of_interest(result, tmp_path):
    from copy import copy
    import rioxarray

    r = copy(result)
    r.params = ad.copy_parameters(result.params)
    box = np.array([-30e3, 50e3, -20e3, 40e3])                # xmin, xmax, ymin, ymax
    x0, y0 = r.vent_xy
    top = float(result.field().max())
    whole = result.field(threshold=1e-4 * top)
    assert whole.x.values[-1] - x0 > 60e3                     # the load goes on past it
    for settings in (dict(interest_extent=box), dict(interest_radius=40e3)):
        ad.update_parameters(r.params, **{"interest_extent": [], "interest_radius": 0.0, **settings})
        e = box if "interest_extent" in settings else np.array([-40e3, 40e3, -40e3, 40e3])
        da = r.field(resolution=1000.0, threshold=1e-4 * top)
        got = [da.x.values[0] - x0, da.x.values[-1] - x0, da.y.values[0] - y0, da.y.values[-1] - y0]
        assert got[1] == pytest.approx(e[1]) and got[0] >= e[0] - 1 and got[2] >= e[2] - 1 and got[3] <= e[3] + 1
        # the same values as without it, and more on request
        same = result.field(resolution=1000.0, extent=tuple(got))
        assert np.allclose(da.values, same.values, rtol=0, atol=1e-12 * top)
        assert r.field(extent=(-9e4, 9e4, -9e4, 9e4)).x.values[-1] - x0 >= 9e4
        _, ax, _ = r.plot(vmin=1e-3 * top, show=False)
        assert ax.get_xlim()[1] - x0 <= e[1] + 1000.0
        assert r.contours([1e-3 * top]).total_bounds[2] - x0 <= e[1] + 1000.0
        with rioxarray.open_rasterio(r.to_geotiff(str(tmp_path / f"{e[1]}.tif"), resolution=1000.0)) as t:
            assert float(t.x.max()) - x0 <= e[1] + 1.0


def test_resolved_load(met, tmp_path):
    import warnings

    r, _ = ad.resolve_load(_params(Nx_log2=5, Ny_log2=5), met, min_load=0.01, verbose=False)
    assert r.resolved_load == 0.01
    D = r.params.source.duration
    assert r.change_MER(2 * r.params.source.MER).resolved_load == pytest.approx(0.02)
    assert r.change_duration(D / 2).resolved_load == pytest.approx(0.005)
    assert r.change_grain_proportions([0.5, 0.5]).resolved_load is None
    r.to_netcdf(str(tmp_path / "r.nc"))
    r = ad.load_result(str(tmp_path / "r.nc"))
    assert r.resolved_load == 0.01
    ras = ad.raster([r, r], resolution=5000.0, min_load=0.01)
    ad.write_raster(str(tmp_path / "ras.nc"), ras)
    ras = ad.combine_rasters([str(tmp_path / "ras.nc"), ras])
    assert ras.resolved_load.values.tolist() == [0.01] * 4
    plain = ras.drop_vars("resolved_load")
    assert "resolved_load" not in ad.combine_rasters([ras, plain])
    f = str(tmp_path / "a")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ad.UnresolvedLevelWarning)
        r.plot(show=False)
        r.plot("settling_flux", levels=[0.01 / D, 0.1 / D], show=False)
        r.plot("ground_conc", show=False)                      # not known for it
        r.contours([0.01])
        r.to_geotiff(f + ".tif")                               # the values alone
        r.to_geopackage(f + ".gpkg")
        ad.exceedance(ras, [0.01, 0.1])
        ad.exceedance(plain, [0.001])
    for draw in (lambda: r.plot(vmin=1e-3, show=False), lambda: r.plot(levels=[1e-3, 1.0], show=False),
                 lambda: r.plot(levels={"trace": 1e-3, "more": 1.0}, show=False),
                 lambda: r.plot("settling_flux", levels=[1e-3 / D, 1.0 / D], show=False),
                 lambda: r.contours([1e-3]), lambda: r.to_geotiff(f + "1.tif", threshold=1e-3),
                 lambda: r.to_geotiff(f + "2.tif", levels=[1e-3]), lambda: r.to_geopackage(f + "1.gpkg", [1e-3]),
                 lambda: ad.exceedance(ras, [1e-3, 0.1])):
        with pytest.warns(ad.UnresolvedLevelWarning) as w:
            draw()
        assert sum(issubclass(v.category, ad.UnresolvedLevelWarning) for v in w) == 1


def test_argument_errors(result):
    r = result
    with pytest.raises(ValueError, match="quantity must be one of"):
        r.field("load")
    with pytest.raises(ValueError, match="needs z"):
        r.field("conc")
    with pytest.raises(ValueError, match="not an output height"):
        r.field("conc", z=123.0)
    with pytest.raises(ValueError, match="z applies to 'conc' only"):
        r.field("ash_load", z=0.0)
    with pytest.raises(IndexError):
        r.field(grain=5)
    with pytest.raises(ValueError, match="nowhere reaches"):
        r.field(threshold=1e9)
    assert r.field("conc", z=1100.0).attrs["altitude"] == 1100.0


def test_one_output_height(result, met, tmp_path):
    # start = stop kept the ground, whatever start was
    k, z = 4, float(result.altitudes[4])
    p = ad.copy_parameters(_params(Nx_log2=5, Ny_log2=5))
    ad.update_parameters(p, start=z, stop=z)
    r = ad.solve(p, met)
    assert list(r.altitudes) == [z] and z > 0
    assert np.abs(r.Cz_FT[:, :, 0] - result.Cz_FT[:, :, k]).max() <= 1e-12 * np.abs(result.Cz_FT[:, :, k]).max()
    f = tmp_path / "r.nc"
    r.to_netcdf(str(f))
    assert list(ad.load_result(str(f)).altitudes) == [z]
    # older files have the ground there
    import xarray as xr
    xr.load_dataset(f).assign_coords(z=[0.0]).to_netcdf(str(tmp_path / "old.nc"), engine="h5netcdf")
    old = ad.load_result(str(tmp_path / "old.nc"))
    assert list(old.altitudes) == [0.0] and list(ad.copy_parameters(old.params).output.altitudes) == [0.0]
    # and can have heights past stop
    r = result
    ds = r.params.output
    f = tmp_path / "past.nc"
    r.to_netcdf(str(f))
    xr.load_dataset(f).assign_attrs(stop=ds.stop - 0.5 * ds.step).to_netcdf(str(f), engine="h5netcdf")
    assert np.array_equal(ad.load_result(str(f)).altitudes, r.altitudes)


def test_field_extent_order(result):
    # (xmin, xmax, ymin, ymax) as everywhere else; the old order is refused
    da = result.field(extent=(-5e4, 1e5, -2e4, 3e4), resolution=5000.0)
    x0, y0 = result.vent_xy
    assert da.x.values[0] - x0 <= -5e4 and da.x.values[-1] - x0 >= 1e5
    assert da.y.values[0] - y0 <= -2e4 and da.y.values[-1] - y0 >= 3e4
    with pytest.raises(ValueError, match="xmin, xmax, ymin, ymax"):
        result.field(extent=(-5e4, -2e4, 1e5, -3e4))
