"""Tests of the ensemble raster (ashdisperse.raster), the format of the
Fortran raster_output."""
import numpy as np
import pytest

import ashdisperse as ad
from ashdisperse.config import set_num_threads
from ashdisperse.core import fields as F
from ashdisperse.interest import cut_fraction
from ashdisperse.params import copy_parameters
from ashdisperse.raster import raster_axes, raster_box, raster_load
from test_solver import _params, met  # noqa: F401  (met is a fixture)


@pytest.fixture(scope="module")
def result(met):
    set_num_threads(2)
    return ad.solve(_params(Nx_log2=5, Ny_log2=5), met)


@pytest.fixture(scope="module")
def doubled(result):
    # a member with twice the MER: twice the load
    p = copy_parameters(result.params)
    p.source.MER = 2.0 * p.source.MER
    return ad.AshDisperseResult(p, 2.0 * result.C0_FT, 2.0 * result.Cz_FT, result.unconverged)


def test_raster_load_is_the_exact_total(result):
    r = result
    xs, ys = raster_axes([-6e4, 6e4, -4e4, 8e4], 3000.0)
    L = raster_load(r, xs, ys)
    q = F.quantity("ash_load")
    ref = sum(F.evaluate_grid(r, q, g, None, xs, ys) for g in range(r.grain_classes))
    assert L.shape == (ys.size, xs.size)
    assert np.array_equal(L, ref)
    # at a class's own nodes, with the other classes left out, the inverse FFT
    for g in range(r.grain_classes):
        own = F.evaluate_grid(r, q, g, None, r.x[:, g], r.y[:, g])
        ref = r.SettlingFlux[:, :, g] * r.params.source.duration
        assert np.abs(own - ref).max() <= 1e-12 * ref.max()


def test_raster_axes_are_multiples_of_the_resolution():
    xs, ys = raster_axes([-2500.0, 4100.0, 0.0, 1000.0], 1000.0)
    assert np.array_equal(xs, 1000.0 * np.arange(-3, 6))
    assert np.array_equal(ys, [0.0, 1000.0])
    with pytest.raises(ValueError):
        raster_axes([1.0, 0.0, 0.0, 1.0], 1.0)
    with pytest.raises(ValueError):
        raster_axes([0.0, 1.0, 0.0, 1.0], 0.0)


def test_raster_box(result):
    r = result
    t = 1e-2 * float(r.SettlingFlux.max() * r.params.source.duration)
    box = raster_box([r], t)
    pad = 0.1 * max(box[1] - box[0], box[3] - box[2]) / 1.2     # 10% of the unpadded box
    inner = [box[0] + pad, box[1] - pad, box[2] + pad, box[3] - pad]
    load = r.SettlingFlux * r.params.source.duration
    for g in range(r.grain_classes):
        above = load[:, :, g] >= t / r.grain_classes
        Y, X = np.meshgrid(r.y[:, g], r.x[:, g], indexing="ij")
        assert np.all((X[above] >= inner[0] - 1e-6) & (X[above] <= inner[1] + 1e-6))
        assert np.all((Y[above] >= inner[2] - 1e-6) & (Y[above] <= inner[3] + 1e-6))
    assert raster_box([r], 1e9) is None
    assert raster_box([r]) is None
    p = copy_parameters(r.params)
    p.solver.interest_radius = 5e4
    rr = ad.AshDisperseResult(p, r.C0_FT, r.Cz_FT, r.unconverged)
    assert raster_box([rr], t) == [-5e4, 5e4, -5e4, 5e4]


def test_members_on_different_grids_share_the_raster(result):
    # the same series on a finer grid (zero-padded) gives the same raster
    r = result
    up = r.resample(6, 6)
    ds = ad.raster([r, up], resolution=2500.0, extent=[-5e4, 5e4, -5e4, 5e4])
    L = ds.ash_load.values
    assert np.abs(L[0] - L[1]).max() <= 1e-12 * L.max()


def test_write_and_load_raster(result, doubled, tmp_path):
    ds = ad.raster([result, doubled], resolution=2500.0, extent=[-5e4, 5e4, -3e4, 6e4])
    assert ds.ash_load.dims == ("member", "y", "x")
    assert ds.member.values.tolist() == [1, 2]
    assert np.allclose(ds.ash_load.values[1], 2.0 * ds.ash_load.values[0], rtol=1e-13, atol=0)
    assert ds.MER.values[1] == 2.0 * ds.MER.values[0]
    Ng = result.grain_classes
    assert ds.cut_fraction.shape == (2, Ng)
    assert np.all(ds.cut_fraction.values == 0.0)
    assert ds.attrs["resolution"] == 2500.0
    f = ad.write_raster(tmp_path / "ras.nc", ds)
    back = ad.load_raster(f)
    assert np.array_equal(back.ash_load.values, ds.ash_load.values)
    assert np.array_equal(back.x.values, ds.x.values) and np.array_equal(back.y.values, ds.y.values)
    for k in ("source_name", "latitude", "longitude", "utmcode", "PlumeHeight", "interest_radius", "resolution"):
        assert back.attrs[k] == ds.attrs[k]
    x0, y0 = result.vent_xy
    assert np.allclose(back.easting.values, ds.x.values + x0)
    assert np.allclose(back.northing.values, ds.y.values + y0)
    assert back.attrs["crs"] == f"EPSG:{result.crs}"
    # a loaded raster can be written again
    again = ad.load_raster(ad.write_raster(tmp_path / "again.nc", back))
    assert np.array_equal(again.ash_load.values, ds.ash_load.values)


def test_exceedance(result, doubled):
    ds = ad.raster([result, doubled], resolution=2500.0, extent=[-5e4, 5e4, -3e4, 6e4])
    L = ds.ash_load.values
    lev = 0.5 * float(L[0].max())
    P = ad.exceedance(ds, [lev])
    assert P.dims == ("level", "y", "x")
    exp = 0.5 * (L[0] >= lev) + 0.5 * (L[1] >= lev)
    assert np.array_equal(P.values[0], exp)
    Pw = ad.exceedance(ds, lev, weights=[3.0, 1.0])
    assert np.allclose(Pw.values[0], 0.75 * (L[0] >= lev) + 0.25 * (L[1] >= lev))
    with pytest.raises(ValueError):
        ad.exceedance(ds, lev, weights=[1.0])


def test_exceedance_from_files_with_scales(result, doubled, tmp_path):
    # files, read one at a time (and ahead), give the Dataset's probabilities;
    # scale multiplies each member's load, and a list of draws shares its weight
    ext = dict(resolution=2500.0, extent=[-5e4, 5e4, -3e4, 6e4])
    ds = ad.raster([result, doubled], **ext)
    L = ds.ash_load.values
    lev = [0.25 * float(L[0].max()), 0.5 * float(L[0].max())]
    files = [ad.write_raster(tmp_path / f"r{k}.nc", ad.raster(r, **ext)) for k, r in enumerate((result, doubled))]
    for workers in (1, 3):
        assert np.array_equal(ad.exceedance(files * 3, lev, workers=workers).values,
                              ad.exceedance(ds, lev).values)
    mixed = ad.exceedance([files[0], ad.raster(doubled, **ext)], lev, weights=[3.0, 1.0])
    assert np.allclose(mixed.values, ad.exceedance(ds, lev, weights=[3.0, 1.0]).values, rtol=0, atol=1e-15)
    assert mixed.attrs["members"] == 2
    # a scale of 2 is a level of half
    assert np.array_equal(ad.exceedance(files, lev, scale=[2.0, 2.0]).values,
                          ad.exceedance(ds, [v / 2 for v in lev]).values)
    P = ad.exceedance(files, lev[1], scale=[[1.0, 2.0], 0.5]).values[0]
    exp = 0.5 * (0.5 * (L[0] >= lev[1]) + 0.5 * (2 * L[0] >= lev[1])) + 0.5 * (0.5 * L[1] >= lev[1])
    assert np.allclose(P, exp, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="scale must have one entry per member"):
        ad.exceedance(files, lev, scale=[1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="weights has 1 entries"):
        ad.exceedance(files, lev, weights=[1.0])
    other = ad.write_raster(tmp_path / "other.nc", ad.raster(result, resolution=5000.0, extent=ext["extent"]))
    with pytest.raises(ValueError, match="other.nc has other axes"):
        ad.exceedance([files[0], other], lev)


def test_combine_rasters(result, doubled, tmp_path):
    # runs rastered separately (files, or Datasets) combine to the raster of
    # the two together
    ext = dict(resolution=2500.0, extent=[-5e4, 5e4, -3e4, 6e4])
    both = ad.raster([result, doubled], **ext)
    f1 = ad.write_raster(tmp_path / "r1.nc", ad.raster(result, **ext))
    comb = ad.combine_rasters([f1, ad.raster(doubled, **ext)])
    assert comb.member.values.tolist() == [1, 2]
    for v in ("ash_load", "MER", "duration", "cut_fraction", "diameter"):
        assert np.array_equal(comb[v].values, both[v].values), v
    # a raster without cut_fraction (a Fortran one with emission_cut): left out
    old = ad.raster(doubled, **ext).rename(cut_fraction="emission_cut")
    mixed = ad.combine_rasters([f1, old])
    assert "cut_fraction" not in mixed and "emission_cut" not in mixed
    assert np.array_equal(mixed.ash_load.values, both.ash_load.values)
    assert comb.attrs["source_name"] == both.attrs["source_name"]
    assert np.array_equal(ad.exceedance(comb, [1e-3]).values, ad.exceedance(both, [1e-3]).values)
    again = ad.load_raster(ad.write_raster(tmp_path / "comb.nc", comb))
    assert np.array_equal(again.ash_load.values, both.ash_load.values)
    with pytest.raises(ValueError, match="other axes"):
        ad.combine_rasters([both, ad.raster(result, resolution=5000.0, extent=ext["extent"])])


def test_raster_cut_fraction(result):
    # the fraction of each class's mass the emission cut and gaps drop
    p = copy_parameters(result.params)
    H = float(p.source.PlumeHeight)
    p.model.set_emission_cut(np.array([H, 0.6 * H]))
    p.model.set_emission_gaps(np.array([[[0.0, 0.0]], [[0.2 * H, 0.3 * H]]]))
    cut = ad.AshDisperseResult(p, result.C0_FT, result.Cz_FT, result.unconverged)
    ds = ad.raster([result, cut], resolution=5000.0, extent=[-5e4, 5e4, -5e4, 5e4])
    f = [cut_fraction(p, j) for j in range(2)]
    assert f[0] == 0.0 and 0.0 < f[1] < 1.0
    assert np.array_equal(ds.cut_fraction.values, [[0.0, 0.0], f])


def test_raster_needs_an_extent(result):
    with pytest.raises(ValueError, match="extent"):
        ad.raster(result)


def test_dataset_lon():
    from ashdisperse.met.met_netcdf import dataset_lon
    east = np.array([340.25, 340.5])
    west = np.array([-19.75, -19.5])
    assert dataset_lon(east, -19.666) == pytest.approx(340.334)
    assert dataset_lon(east, 340.334) == pytest.approx(340.334)
    assert dataset_lon(west, -19.666) == pytest.approx(-19.666)
    assert dataset_lon(west, 340.334) == pytest.approx(-19.666)
