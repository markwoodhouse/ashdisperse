import datetime
import os

import pytest

from ashdisperse.interface import set_met
from ashdisperse.params.params import parameters_from_dict

# ERA5 around Hekla, 1-7 May 2024 (6-hourly), the repository's example data
ERA5_HEKLA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "examples", "data", "hekla_era5_202405.nc")
ERA5_TIME = "2024-05-03 12:00"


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
    met = set_met(_hekla(), source="local", met_filename=ERA5_HEKLA, datetime=ERA5_TIME)
    assert met.source == "netCDF"
    assert met.z_data.size == 37
    assert met.z_data.max() > 40e3


@pytest.mark.skipif(not os.path.isfile(ERA5_HEKLA), reason="local ERA5 file not available")
def test_set_met_local_rejects_point_outside_file():
    with pytest.raises(ValueError):
        set_met(_hekla(lat=61.3, lon=-152.3), source="local",
                met_filename=ERA5_HEKLA, datetime=ERA5_TIME)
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
    # the row is the one with the index label, not the one at that position
    two = pd.concat([rep, rep], ignore_index=True)
    two.at[1, "wind_u"] = 9 + 0 * _Z
    assert M.load_met_from_repodf(two.iloc[::-1], 1).wind_U_value(0.0) == 9.0
    with pytest.raises(ValueError, match="index"):
        M.load_met_from_repodf(two.iloc[1:], 0)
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


# a 2 x 2 box of a GFS isobaric subset, pressure decreasing upward
_GFS_LEV = np.array([1000.0, 850.0, 500.0, 250.0, 100.0])                  # hPa
_GFS_LAT = np.array([64.0, 63.75])
_GFS_LON = np.array([340.25, 340.5])                                      # 0-360
_GFS_GH = np.array([100.0, 1500.0, 5600.0, 10400.0, 16200.0])             # gpm
_GFS_T = np.array([280.0, 270.0, 250.0, 225.0, 215.0])


def _gfs_box(layout):
    """The box as a THREDDS subset ("thredds", as GFSForecast saves it) or
    as GFSArchive writes it ("archive", cfgrib names)."""
    shape = (1, _GFS_LEV.size, _GFS_LAT.size, _GFS_LON.size)
    T = np.broadcast_to(_GFS_T[None, :, None, None], shape).copy()
    T[..., 0, 0] += 4.0                                     # bilinear: +1 at the centre
    gh = np.broadcast_to(_GFS_GH[None, :, None, None], shape)
    fields = {"T": T, "gh": gh, "u": np.full(shape, 10.0), "v": np.full(shape, -3.0),
              "r": np.full(shape, 50.0)}
    time = [np.datetime64("2026-01-01T12:00")]
    if layout == "thredds":
        names = {"T": "Temperature_isobaric", "gh": "Geopotential_height_isobaric",
                 "u": "u-component_of_wind_isobaric", "v": "v-component_of_wind_isobaric",
                 "r": "Relative_humidity_isobaric"}
        units = {"T": "K", "gh": "m", "u": "m/s", "v": "m/s", "r": "percent"}
        dims = ("time", "isobaric", "latitude", "longitude")
        coords = dict(time=time, isobaric=("isobaric", _GFS_LEV * 100.0, {"units": "Pa"}),
                      latitude=_GFS_LAT, longitude=_GFS_LON)
        attrs = {"Originating_or_generating_Center":
                 "US National Weather Service, National Centres for Environmental Prediction (NCEP)",
                 "Type_of_generating_process": "Forecast"}
    else:
        names = {"T": "t", "gh": "gh", "u": "u", "v": "v", "r": "r"}
        units = {"T": "K", "gh": "gpm", "u": "m s**-1", "v": "m s**-1", "r": "%"}
        dims = ("valid_time", "isobaricInhPa", "latitude", "longitude")
        coords = dict(valid_time=time, isobaricInhPa=("isobaricInhPa", _GFS_LEV, {"units": "hPa"}),
                      latitude=_GFS_LAT, longitude=_GFS_LON)
        attrs = {"GRIB_centre": "kwbc"}
    return xr.Dataset({names[k]: (dims, v, {"units": units[k]}) for k, v in fields.items()},
                      coords=coords, attrs=attrs)


@pytest.mark.parametrize("layout, kind", [("thredds", "GFSForecast"), ("archive", "GFSArchive")])
def test_gfs_files_load_and_interpolate_the_box(layout, kind, tmp_path):
    # a saved GFS file is recognised (a THREDDS file was not: "Forcast")
    from ashdisperse.met import NetcdfMet
    f = tmp_path / "gfs.nc"
    _gfs_box(layout).to_netcdf(f)
    nc = NetcdfMet.load(str(f))
    assert nc._dataset.type == kind
    profile = nc.extract(lat=63.875, lon=-19.625, time=datetime.datetime(2026, 1, 1, 12))
    m = M.MetProfile_to_Met(M.MetData(), profile, source="GFS")
    assert m.source == "GFS" and np.all(np.diff(m.z_data) > 0)
    assert np.allclose(m.temperature_data, _GFS_T + 1.0)
    assert np.allclose(m.pressure_data, _GFS_LEV * 100.0)
    # geometric heights a little above the geopotential ones
    assert np.all(m.z_data >= _GFS_GH) and np.allclose(m.z_data, _GFS_GH, rtol=3e-3)
    assert np.allclose(m.wind_U_data, 10.0) and np.allclose(m.wind_V_data, -3.0)


@pytest.mark.parametrize("axes", ["time1", "split"])
def test_gfs_forecast_time_axis_names(axes, tmp_path):
    # THREDDS names a subset's time axes time, time1, time2, ... ("No
    # variable named 'time'"), and its fields can be on different axes
    from ashdisperse.met import NetcdfMet
    box = _gfs_box("thredds")
    if axes == "time1":
        box = box.rename({"time": "time1"})
        box = box.assign_coords(reftime1=("time1", box["time1"].values))
    else:
        # wind and humidity on time2, which has one more forecast time
        late = box.assign_coords(time=[np.datetime64("2026-01-01T15:00")])
        wind = xr.concat([box, late], "time").rename({"time": "time2"})
        split = ["u-component_of_wind_isobaric", "v-component_of_wind_isobaric",
                 "Relative_humidity_isobaric"]
        box = xr.merge([box.drop_vars(split), wind[split]], combine_attrs="override")
        assert box.sizes["time"] == 1 and box.sizes["time2"] == 2
    f = tmp_path / "gfs.nc"
    box.to_netcdf(f)
    nc = NetcdfMet.load(str(f))
    assert nc._dataset.type == "GFSForecast"
    profile = nc.extract(lat=63.875, lon=-19.625, time=datetime.datetime(2026, 1, 1, 12))
    m = M.MetProfile_to_Met(M.MetData(), profile, source="GFS")
    assert np.allclose(m.temperature_data, _GFS_T + 1.0)
    assert np.allclose(m.wind_U_data, 10.0) and np.allclose(m.wind_V_data, -3.0)


def test_gfs_archive_byte_ranges_and_cycles():
    from ashdisperse.met import GFSArchive
    idx = "\n".join([
        "1:0:d=2026111700:PRMSL:mean sea level:6 hour fcst:",
        "2:100:d=2026111700:HGT:0.4 mb:6 hour fcst:",          # under 1 hPa: left out
        "3:200:d=2026111700:HGT:10 mb:6 hour fcst:",
        "4:300:d=2026111700:TMP:10 mb:6 hour fcst:",
        "5:400:d=2026111700:RH:10 mb:6 hour fcst:",
        "6:500:d=2026111700:ABSV:10 mb:6 hour fcst:",
        "7:600:d=2026111700:UGRD:10 mb:6 hour fcst:",
        "8:700:d=2026111700:HGT:20 mb:6 hour fcst:",           # not every field: left out
        "9:800:d=2026111700:TMP:20 mb:6 hour fcst:",
        "10:900:d=2026111700:VGRD:10 mb:6 hour fcst:"])        # the last: to the end
    assert GFSArchive.byte_ranges(idx) == [(200, 499), (600, 699), (900, None)]
    c, fh = GFSArchive.cycle_for(datetime.datetime(2026, 11, 17, 11, 30))
    assert c == datetime.datetime(2026, 11, 17, 6) and fh == 5
    assert GFSArchive.url(c, fh, "1p00").endswith("gfs.20261117/06/atmos/gfs.t06z.pgrb2.1p00.f005")
    assert "/06/gfs.t06z" in GFSArchive.url(c, fh, atmos=False)


# ---- live downloads (ASHDISPERSE_NETWORK_TESTS=1; ecmwf also needs a ~/.cdsapirc)

_network = pytest.mark.skipif(os.environ.get("ASHDISPERSE_NETWORK_TESTS") != "1",
                              reason="network tests: set ASHDISPERSE_NETWORK_TESTS=1")


def _recent(days):
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    t = now - datetime.timedelta(days=days)
    return t.replace(hour=(t.hour // 6) * 6, minute=0, second=0, microsecond=0)


@_network
@pytest.mark.parametrize("source, when", [
    ("gfs", lambda: _recent(1)),
    ("gfs-archive", lambda: _recent(2)),
    ("gfs-archive", lambda: datetime.datetime(2021, 1, 15, 3)),     # before the atmos/ folders
    pytest.param("ecmwf", lambda: datetime.datetime(2024, 5, 1, 12),
                 marks=pytest.mark.skipif(not os.path.isfile(os.path.expanduser("~/.cdsapirc")),
                                          reason="no ~/.cdsapirc")),
])
def test_download_sources(source, when, tmp_path):
    f = tmp_path / f"{source}.nc"
    t = when()
    m = set_met(_hekla(), source=source, datetime=t, met_filename=str(f))
    assert m.has_profiles() and m.z_data.size >= 25 and m.z_data.max() > 30e3
    assert 180.0 < m.temperature_value(10e3) < 250.0
    again = set_met(_hekla(), source="local", datetime=t, met_filename=str(f))
    assert np.array_equal(again.z_data, m.z_data) and np.array_equal(again.wind_U_data, m.wind_U_data)


@pytest.mark.parametrize("make", [lambda: _sa_met(), lambda: _profile_met("GFS archive"),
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
    from ashdisperse.met.met import _settling_reynolds
    g, mu = 9.81, 1.85e-5
    for d in np.logspace(-6.5, -1.5, 21):
        for rho_p in (1000.0, 2500.0):
            for rho_a in (0.05, 0.6, 1.3):
                Re, n = _settling_reynolds(d, g, rho_p, rho_a, mu)
                K = 4.0 / 3.0 * (rho_p - rho_a) * g / rho_a * d**3 * (rho_a / mu) ** 2
                Cd = 0.25 + 24.0 / Re + 6.0 / (1.0 + np.sqrt(Re))
                assert abs(Cd * Re * Re - K) < 1e-13 * K and n <= 12, (d, rho_p, rho_a)
                Re2, _ = _settling_reynolds(d, g, rho_p, rho_a * (1 + 1e-15), mu)
                assert abs(Re2 - Re) < 1e-14 * Re
    assert _settling_reynolds(1e-4, g, 1.0, 1.2, mu)[0] == 0.0   # lighter than air


@pytest.mark.parametrize("file_360", [False, True])
@pytest.mark.parametrize("source_360", [False, True])
def test_interactive_local_file_longitudes(tmp_path, monkeypatch, file_360, source_360):
    # The prompts took a source west of Greenwich to be outside a file with
    # longitudes 0..360, as the downloads have, and offered the file's middle.
    from ashdisperse.interface import interface
    f = tmp_path / "era5.nc"
    with xr.open_dataset(ERA5_HEKLA) as ds:
        ds = ds.sel(valid_time=[np.datetime64(ERA5_TIME.replace(" ", "T"))])
        if file_360:
            ds = ds.assign_coords(longitude=ds.longitude % 360.0)
        ds.to_netcdf(f)
    asked = []
    monkeypatch.setattr(interface, "query_choices", lambda *args, **kwargs: "0")
    monkeypatch.setattr(interface, "query_met_file", lambda: str(f))
    monkeypatch.setattr(interface, "query_yes_no", lambda q: asked.append(q))    # "no"

    p = _hekla()
    if source_360:
        p.source.longitude = p.source.longitude % 360.0
    m = set_met(p)
    assert asked == []
    local = set_met(_hekla(), source="local", met_filename=ERA5_HEKLA, datetime=ERA5_TIME)
    z = np.linspace(0.0, 20e3, 41)
    for name in ("wind_U_array", "wind_V_array", "temperature_array"):
        assert np.allclose(getattr(m, name)(z), getattr(local, name)(z), rtol=1e-12, atol=1e-12)

    p.source.longitude = 14.993      # Etna: not in the file
    assert set_met(p) is None and len(asked) == 1 and "longitudes" in asked[0]


def test_interactive_standard_atmosphere_has_a_wind(monkeypatch):
    # (it had none, and could not be solved)
    from ashdisperse.interface import interface
    answers = iter([0.0, 10.0, 90.0])       # a speed of 0 is asked for again; towards the east
    monkeypatch.setattr(interface, "query_choices", lambda *args, **kwargs: "2")
    monkeypatch.setattr(interface, "query_set_value", lambda *args, **kwargs: next(answers))
    m = set_met(_hekla())
    z = np.linspace(0.0, 60e3, 7)
    assert np.allclose(m.wind_U_array(z), 10.0) and np.allclose(m.wind_V_array(z), 0.0, atol=1e-12)
    assert not m.has_profiles() and m.density_value(0.0) > 1.0

    import ashdisperse as ad
    with pytest.raises(ValueError, match="no wind"):
        ad.solve(_hekla(), M.MetData())


def test_older_era5_files_load(tmp_path):
    # the CDS's older netCDF: "level" and "time", no humidity (was a KeyError)
    from ashdisperse.met import NetcdfMet
    lev = np.array([1000, 850, 500, 250, 100], dtype=np.int32)
    shape = (1, lev.size, 2, 2)
    z = np.broadcast_to((_GFS_GH * 9.80665)[None, :, None, None], shape)
    T = np.broadcast_to(_GFS_T[None, :, None, None], shape)
    dims = ("time", "level", "latitude", "longitude")
    ds = xr.Dataset({"z": (dims, z, {"units": "m**2 s**-2"}), "t": (dims, T, {"units": "K"}),
                     "u": (dims, np.full(shape, 4.0), {"units": "m s**-1"}),
                     "v": (dims, np.full(shape, 1.0), {"units": "m s**-1"})},
                    coords=dict(time=[np.datetime64("2021-04-10T12:00")],
                                level=("level", lev, {"units": "millibars"}),
                                latitude=[64.5, 63.5], longitude=[-20.0, -19.0]))
    f = tmp_path / "era5_old.nc"
    ds.to_netcdf(f)
    nc = NetcdfMet.load(str(f))
    with pytest.warns(UserWarning, match="dry air"):
        p = nc.extract(lat=64.0, lon=-19.6, time=datetime.datetime(2021, 4, 10, 12))
    m = M.MetProfile_to_Met(M.MetData(), p)
    assert np.allclose(m.wind_U_data, 4.0) and np.allclose(m.temperature_data, _GFS_T)
    assert np.allclose(m.density_data, m.pressure_data / (M.R_DRY_AIR * m.temperature_data), rtol=1e-3)


_WYOMING_LEGACY = """-----------------------------------------------------------------------------
   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT   THTA   THTE   THTV
    hPa     m      C      C      %    g/kg    deg   knot     K      K      K 
-----------------------------------------------------------------------------
 1000.0     38   10.2    5.2     71   5.57    270     10  283.2  298.9  284.2
  850.0   1457    1.0   -4.0     69   3.35    280     20  288.0  297.9  288.6
  500.0   5520  -25.1  -35.1     38   0.39    290     40  314.2  315.6  314.3
  250.0  10300  -52.3  -62.3     29   0.03    300     60  336.9  337.0  336.9
"""

_WYOMING_CSV = """time,latitude,longitude,pressure_hPa,geopotential height_m,temperature_C,mixing ratio_g/kg,wind direction_degree,wind speed_m/s
2024-05-01 12:00:00,64.0,-22.6,1000.0,38,10.2,5.57,270,5.0
2024-05-01 12:00:00,64.0,-22.6,850.0,1457,1.0,3.35,280,10.0
2024-05-01 12:00:00,64.0,-22.6,500.0,5520,-25.1,0.39,290,20.0
2024-05-01 12:00:00,64.0,-22.6,250.0,10300,-52.3,0.03,300,30.0
"""


@pytest.mark.parametrize("reader, text", [("read_wyoming_legacy_radiosonde", _WYOMING_LEGACY),
                                          ("read_wyoming_radiosonde", _WYOMING_CSV)])
def test_wyoming_radiosondes(reader, text, tmp_path):
    f = tmp_path / "sounding.txt"
    f.write_text(text)
    m = getattr(M, reader)(str(f))
    assert m.source == "radiosonde" and m.z_data.size == 4 and np.all(np.diff(m.z_data) > 0)
    assert np.allclose(m.temperature_data, [283.35, 274.15, 248.05, 220.85])
    assert np.allclose(m.pressure_data, [1e5, 8.5e4, 5e4, 2.5e4])
    # westerly winds (from 270-300 degrees) blow towards the east
    assert np.all(m.wind_U_data > 0)
    assert 1.1 < m.density_data[0] < 1.3
    with pytest.raises(FileNotFoundError):
        getattr(M, reader)(str(tmp_path / "missing.txt"))


def test_float32_files_interpolate_in_double(tmp_path):
    # GFS files hold float32 values and coordinates: the interpolation is in
    # double precision, as the Fortran reader (was 1e-8 out)
    from ashdisperse.met import NetcdfMet
    ds = _gfs_box("archive")
    ds = ds.assign_coords(latitude=ds.latitude.astype("float32"), longitude=ds.longitude.astype("float32"))
    ds = ds.assign({v: ds[v].astype("float32") for v in ds.data_vars})
    f = tmp_path / "gfs32.nc"
    ds.to_netcdf(f)
    lat, lon = 63.83, -19.61
    p = NetcdfMet.load(str(f)).extract(lat=lat, lon=lon, time=datetime.datetime(2026, 1, 1, 12))
    la, lo = np.float64(np.float32(64.0)), np.float64(np.float32(63.75))
    wb = (lat - la) / (lo - la)                       # weight of latitude 63.75
    wa = ((lon % 360.0) - 340.25) / 0.25              # weight of longitude 340.5
    corner = (1.0 - wa) * (1.0 - wb)                  # (64.0, 340.25) holds T + 4
    assert np.allclose(p.temperature, _GFS_T + 4.0 * corner, rtol=0.0, atol=1e-11)


def test_quiet_met_loading(tmp_path, capsys):
    # one line says what was read; quiet (per call, or set_quiet for all)
    # prints nothing, and set_met passes quiet on
    from ashdisperse.met import NetcdfMet, is_quiet, set_quiet
    f = tmp_path / "gfs.nc"
    _gfs_box("archive").to_netcdf(f)
    t = datetime.datetime(2026, 1, 1, 12)
    capsys.readouterr()
    NetcdfMet.load(str(f)).extract(lat=63.875, lon=-19.625, time=t)
    out = capsys.readouterr().out
    assert out.strip().splitlines() == [f"Met data: {f} (GFSArchive)"]
    NetcdfMet.load(str(f), quiet=True).extract(lat=63.875, lon=-19.625, time=t)
    assert capsys.readouterr().out == ""
    p = _hekla(lat=63.875, lon=-19.625)
    set_met(p, source="local", met_filename=str(f), datetime=t, quiet=True)
    assert capsys.readouterr().out == ""
    assert not is_quiet()
    set_quiet()
    try:
        assert is_quiet()
        set_met(p, source="local", met_filename=str(f), datetime=t)
        assert capsys.readouterr().out == ""
        # a call's own quiet=False wins
        NetcdfMet.load(str(f), quiet=False).extract(lat=63.875, lon=-19.625, time=t)
        assert "Met data:" in capsys.readouterr().out
    finally:
        set_quiet(False)
