import os

import pytest

from ashdisperse.interface import set_met
from ashdisperse.params.params import parameters_from_dict

ERA5_HEKLA = "/home/mw9428/Documents/AshModel/MetData/Example.nc"


def _hekla(lat=63.983, lon=-19.666):
    d = {
        "source": dict(name="Hekla", latitude=lat, longitude=lon, utmcode=32627,
                       radius=10000.0, PlumeHeight=10000.0, MER=1e6, duration=18000.0),
        "grains": dict(bins=1, diameter=[1e-4], density=[2000.0], proportion=[1.0]),
        "emission": dict(lower=[0.0], upper=[10000.0], profile=[0], Suzuki_k=[10.0]),
        "solver": dict(domX=1.5, domY=1.5, minN_log2=4, maxN_log2=8, Nx_log2=5,
                       Ny_log2=5, epsilon=1e-8, fft_tol=1e-10),
        "physical": dict(Kappa_h=100.0, Kappa_v=10.0, g=9.81, mu=1.85e-5),
        "output": dict(start=0.0, stop=11000.0, step=1100.0),
    }
    return parameters_from_dict(d)


@pytest.mark.skipif(not os.path.isfile(ERA5_HEKLA), reason="local ERA5 file not available")
def test_set_met_local_netcdf():
    met = set_met(_hekla(), source="local", met_filename=ERA5_HEKLA, datetime="2026-01-01 12:00")
    assert met.source == "netCDF"
    assert met.z_data.size == 37
    assert met.z_data.max() > 40e3


@pytest.mark.skipif(not os.path.isfile(ERA5_HEKLA), reason="local ERA5 file not available")
def test_set_met_local_rejects_point_outside_file():
    with pytest.raises(ValueError):
        set_met(_hekla(lat=61.3, lon=-152.3), source="local",
                met_filename=ERA5_HEKLA, datetime="2026-01-01 12:00")
    with pytest.raises(ValueError):
        set_met(_hekla(), source="local", met_filename=ERA5_HEKLA, datetime="2024-01-01 12:00")


def test_set_met_argument_errors():
    with pytest.raises(ValueError, match="datetime must be given"):
        set_met(_hekla(), source="local", met_filename=ERA5_HEKLA)
    with pytest.raises(ValueError, match="met_filename must be given"):
        set_met(_hekla(), source="local", datetime="2026-01-01 12:00")
    with pytest.raises(ValueError, match="source must be one of"):
        set_met(_hekla(), source="era5", datetime="2026-01-01 12:00")
    with pytest.raises(TypeError, match="datetime must be"):
        set_met(_hekla(), source="gfs", datetime=20260101)


# ---- met data: profiles, sources, save/load

import numpy as np
import pandas as pd
import xarray as xr

from ashdisperse.met import met as M

_Z = np.linspace(0.0, 30e3, 31)


def _profile_met(source="netCDF"):
    m = M.MetData(source=source)
    T = 288.0 - 6.5e-3 * np.minimum(_Z, 11e3)
    p = 101325.0 * np.exp(-_Z / 8000.0)
    return M._set_profiles(m, source, _Z, 5.0 + _Z / 1e3, -2.0 + 0 * _Z, T, p)


def test_profiles_are_used_whatever_the_source():
    # measured temperature, pressure and density are used for any source
    # label (radiosonde and repository data were read as a standard atmosphere)
    rep = pd.DataFrame([dict(altitude=_Z, wind_u=5 + 0 * _Z, wind_v=0 * _Z,
                             temperature=np.full_like(_Z, 250.0), pressure=np.full_like(_Z, 5e4),
                             density=np.full_like(_Z, 0.5))])
    r = M.load_met_from_repodf(rep, 0)
    assert r.source == "repository" and r.has_profiles()
    assert r.density_value(0.0) == 0.5 and r.temperature_value(1000.0) == 250.0
    assert np.all(r.pressure_array(np.array([0.0, 5e3])) == 5e4)
    # without profiles: the standard atmosphere, for any label (was 0.0)
    u = M.MetData(source="something else")
    u.set_zuv_data(_Z, 5 + 0 * _Z, 0 * _Z)
    sa = M.MetData()
    assert not u.has_profiles()
    assert u.density_value(0.0) == sa.density_value(0.0) > 1.0


def test_set_profiles_sorts_and_drops_missing_levels():
    z = _Z[::-1].copy()
    T = np.linspace(220.0, 288.0, z.size)
    T[3] = np.nan
    m = M._set_profiles(M.MetData(), "GFS", z, 0 * z + 1, 0 * z, T, 1e5 * np.exp(-z / 8e3))
    assert np.all(np.diff(m.z_data) > 0) and m.z_data.size == z.size - 1
    assert np.allclose(m.density_data, m.pressure_data / (M.R_DRY_AIR * m.temperature_data))
    with pytest.raises(ValueError, match="fewer than two"):
        M._set_profiles(M.MetData(), "x", [0.0], [1.0], [0.0], [280.0], [1e5])


def test_gfs_archive_to_met():
    df = pd.DataFrame(dict(altitude=_Z[::-1], temperature=np.linspace(220, 288, _Z.size),
                           wind_U=5 + 0 * _Z, wind_V=0 * _Z, pressure=1e5 * np.exp(-_Z[::-1] / 8e3)))
    m = M.gfs_archive_to_Met(M.MetData(), df)        # was a NameError (Ra)
    assert m.source == "GFS Archive" and np.all(np.diff(m.z_data) > 0)
    assert np.isclose(m.density_value(0.0), 1e5 / (M.R_DRY_AIR * 288.0))


def test_gfs_to_met_interpolates_the_box():
    # a 2 x 2 box of an NCSS isobaric subset, pressure decreasing upward
    lev = np.array([100000.0, 85000.0, 50000.0, 25000.0, 10000.0])     # Pa
    lat = np.array([64.0, 63.75])
    lon = np.array([340.25, 340.5])                                     # 0-360
    shape = (1, lev.size, lat.size, lon.size)
    Zg = np.broadcast_to(np.array([100.0, 1500.0, 5600.0, 10400.0, 16200.0])[None, :, None, None], shape)
    T = np.broadcast_to(np.array([280.0, 270.0, 250.0, 225.0, 215.0])[None, :, None, None], shape).copy()
    T[..., 0, 0] += 4.0                                                 # bilinear: +1 at the centre
    u = np.full(shape, 10.0)
    v = np.full(shape, -3.0)
    coords = dict(time=[0], isobaric=("isobaric", lev, {"units": "Pa"}), latitude=lat, longitude=lon)
    dims = ("time", "isobaric", "latitude", "longitude")
    ds = xr.Dataset({"Temperature_isobaric": (dims, T),
                     "Geopotential_height_isobaric": (dims, Zg, {"units": "m"}),
                     "u-component_of_wind_isobaric": (dims, u),
                     "v-component_of_wind_isobaric": (dims, v)}, coords=coords)
    m = M.gfs_to_Met(M.MetData(), ds, 63.875, -19.625)                 # was a NameError
    assert m.source == "GFS" and np.all(np.diff(m.z_data) > 0)
    assert np.allclose(m.temperature_data, [281.0, 271.0, 251.0, 226.0, 216.0])
    assert np.allclose(m.pressure_data, lev)
    # geometric heights a little above the geopotential ones
    assert np.all(m.z_data >= Zg[0, :, 0, 0]) and np.allclose(m.z_data, Zg[0, :, 0, 0], rtol=3e-3)
    assert np.allclose(m.wind_U_data, 10.0) and np.allclose(m.wind_V_data, -3.0)


@pytest.mark.parametrize("make", [lambda: _sa_met(), lambda: _profile_met("GFS Archive"),
                                  lambda: _profile_met("radiosonde")])
def test_save_met_load_met_round_trip(make, tmp_path):
    m = make()
    f = str(tmp_path / "m.npz")
    M.save_met(m, f)
    b = M.load_met(f)
    assert b.source == m.source and b.has_profiles() == m.has_profiles()
    for k in M._SA_KEYS + M._PROFILE_KEYS:
        assert np.array_equal(getattr(b, k), getattr(m, k)), k
    zz = np.array([0.0, 7e3, 25e3])
    assert np.array_equal(b.density_array(zz), m.density_array(zz))


def _sa_met():
    m = M.MetData(surface_temperature=280.0)
    m.set_zuv_data(_Z.copy(), 5 + 0 * _Z, 0 * _Z)
    return m


def test_load_met_older_files(tmp_path):
    # standard-atmosphere files with Z, U, V; the packaged netCDF example
    f = str(tmp_path / "old.npz")
    np.savez(f, source="standardAtmos", surface_temperature=280.0, surface_pressure=101325.0,
             lapse_tropos=6.5e-3, lapse_stratos=2e-3, height_tropos=11e3, height_stratos=20e3,
             Ra=285.0, g=9.81, Z=_Z, U=5 + 0 * _Z, V=0 * _Z)
    m = M.load_met(f)
    assert np.array_equal(m.z_data, _Z) and m.surface_temperature == 280.0 and not m.has_profiles()
    from importlib import resources
    with resources.as_file(resources.files("ashdisperse").joinpath("data/metdata.npz")) as fn:
        pkg = M.load_met(str(fn))
    assert pkg.has_profiles() and pkg.z_data.size > 10


def test_utm_zone():
    from ashdisperse.mapping import latlon_to_utm_epsg
    from ashdisperse.params import SourceParameters
    from ashdisperse.utilities import latlon_point_to_utm_code
    cases = {(63.98, -19.67): 32627, (10.0, -168.0): 32603, (10.0, -168.01): 32602,
             (0.0, 10.0): 32632, (-0.1, 10.0): 32732, (-37.5, 174.9): 32760,
             (1.0, -180.0): 32601, (1.0, 180.0): 32601, (1.0, 179.99): 32660}
    for (lat, lon), code in cases.items():
        assert latlon_point_to_utm_code(lat, lon) == code, (lat, lon)
        assert latlon_to_utm_epsg(lat, lon) == code
        s = SourceParameters(lat, lon, 0, 1e4, 1e4, 1e6, 1.8e4)
        s.utm_from_latlon()
        assert s.utmcode == code, (lat, lon)


def test_settling_reynolds_number_to_rounding():
    # White's drag law Cd Re^2 = K solved to rounding for any grain size
    # (Newton on the quintic in sqrt(Re)), smooth in the air density: the
    # old Brent solve stopped at |dRe| < 1e-8 within Re in [1e-6, 1e4]
    # (errors up to 6e-6 on the Hekla sizes, far off outside that range).
    from ashdisperse.met.met import MetData
    g, mu = 9.81, 1.85e-5
    for d in np.logspace(-6.5, -1.5, 21):
        for rho_p in (1000.0, 2500.0):
            for rho_a in (0.05, 0.6, 1.3):
                Re, n = MetData._solve_settling_function(d, g, rho_p, rho_a, mu)
                K = 4.0 / 3.0 * (rho_p - rho_a) * g / rho_a * d**3 * (rho_a / mu) ** 2
                Cd = 0.25 + 24.0 / Re + 6.0 / (1.0 + np.sqrt(Re))
                assert abs(Cd * Re * Re - K) < 1e-13 * K and n <= 12, (d, rho_p, rho_a)
                Re2, _ = MetData._solve_settling_function(d, g, rho_p, rho_a * (1 + 1e-15), mu)
                assert abs(Re2 - Re) < 1e-14 * Re
    assert MetData._solve_settling_function(1e-4, g, 1.0, 1.2, mu)[0] == 0.0   # lighter than air
