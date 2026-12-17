"""MetRepo: samples of a folder of monthly met files."""
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import ashdisperse as ad
from ashdisperse.met import MetRepo, NetcdfMet, load_met_from_repodf

# ERA5 around Hekla, 1-7 May 2024 (6-hourly), the repository's example data
ERA5_HEKLA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "examples", "data", "hekla_era5_202405.nc")
HEKLA = (63.983, -19.666)
PROFILES = ["altitude", "pressure", "temperature", "relative_humidity", "density",
            "wind_u", "wind_v", "wind_speed", "wind_direction"]


def _month(folder, name, times, lat=(64.5, 63.5), lon=(-20.5, -19.0)):
    """A file laid out as ERA5's; its eastward wind at the lowest level is the
    day of the month, and the levels are listed from the top down."""
    lev = np.array([100.0, 500.0, 1000.0])
    shape = (len(times), lev.size, 2, 2)
    up = np.array([16e3, 5.5e3, 100.0])[None, :, None, None]
    day = pd.DatetimeIndex(times).day.to_numpy()[:, None, None, None]
    fields = {"z": (9.80665 * up, "m**2 s**-2"), "t": (288.0 - 4e-3 * up, "K"),
              "u": (day + (up - 100.0) / 1e3, "m s**-1"), "v": (-2.0, "m s**-1"),
              "r": (50.0, "%")}
    ds = xr.Dataset(
        {k: (("valid_time", "pressure_level", "latitude", "longitude"),
             np.broadcast_to(v, shape).astype("float32"), {"units": u})
         for k, (v, u) in fields.items()},
        coords={"valid_time": pd.DatetimeIndex(times),
                "pressure_level": ("pressure_level", lev, {"units": "hPa"}),
                "latitude": ("latitude", np.array(lat), {"units": "degrees_north"}),
                "longitude": ("longitude", np.array(lon), {"units": "degrees_east"})},
        attrs={"GRIB_centre": "ecmf"})
    ds.to_netcdf(folder / name)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """December 2023 (two days), and all of January and February 2024 (a leap
    year), 12-hourly; and files that are not monthly ones."""
    d = tmp_path_factory.mktemp("era5")
    _month(d, "202312.nc", pd.date_range("2023-12-30", periods=4, freq="12h"))
    _month(d, "202401.nc", pd.date_range("2024-01-01", periods=62, freq="12h"))
    _month(d, "202402.nc", pd.date_range("2024-02-01", periods=58, freq="12h"))
    (d / "notes.nc").write_text("not a met file")
    (d / "202401.grib.idx").write_text("")
    return d


def test_times_are_those_in_the_files(folder):
    repo = MetRepo(folder, *HEKLA)
    assert repo.years_available == {2023, 2024} and repo.months_available == {1, 2, 12}
    t = repo.times()
    assert len(t) == 4 + 62 + 58 and t["time"].is_monotonic_increasing
    assert set(t["hour"]) == {0, 12} and "season" not in t
    assert ((t["month"] == 2) & (t["day"] == 29)).sum() == 2
    assert os.path.basename(t["file"].iloc[-1]) == "202402.nc"

    # lists of days apply to short months too (the last ones were dropped)
    repo.days, repo.hours = [1, 30, 31], [12]
    assert [str(x) for x in repo.times()["time"].dt.date] == [
        "2023-12-30", "2023-12-31", "2024-01-01", "2024-01-30", "2024-01-31", "2024-02-01"]
    repo.years, repo.months = [2023, 2024], [1]
    assert len(repo.times()) == 3
    repo.hours = [6]
    with pytest.raises(ValueError, match="no time step"):
        repo.times()


def test_sample_is_random_and_repeatable(folder):
    repo = MetRepo(folder, *HEKLA)
    n = len(repo.times())
    # independent draws: more than there are times, so some are repeated
    many = repo.sample(20 * n, seed=1)
    assert list(many.index) == list(range(20 * n))
    assert set(many["time"]) == set(repo.times()["time"])
    assert not many["time"].is_monotonic_increasing
    # the same seed gives the same sample, and a larger one adds to it
    pd.testing.assert_frame_equal(repo.sample(10, seed=1), many.iloc[:10])
    assert not repo.sample(10, seed=2).equals(many.iloc[:10])
    pd.testing.assert_frame_equal(repo.sample(5, method="sequential"), repo.times().iloc[:5])
    # without replacement: each at most once
    once = repo.sample(n, seed=1, replacement=False)
    assert once["time"].is_unique and not once["time"].is_monotonic_increasing
    pd.testing.assert_frame_equal(repo.sample(10, seed=1, replacement=False), once.iloc[:10])
    assert repo.retrieve(n, replacement=False)["time"].is_unique
    with pytest.raises(ValueError, match=f"only {n} time steps"):
        repo.sample(n + 1, replacement=False)
    with pytest.raises(ValueError, match="at least 1"):
        repo.sample(0)
    with pytest.raises(ValueError, match=f"only {n} time steps"):
        repo.sample(n + 1, method="sequential")
    with pytest.raises(ValueError, match="method"):
        repo.sample(3, method="random")


def test_seasons(folder):
    repo = MetRepo(folder, *HEKLA)
    repo.seasons = [{"name": "winter", "months": [12, 1]}]
    repo.add_season("new year", [1])
    assert repo.season_names == ["winter", "new year"]
    t = repo.times()
    assert t.groupby("month")["season"].unique().map(list).to_dict() == {
        1: ["winter & new year"], 2: ["other"], 12: ["winter"]}


def test_retrieve_gives_the_profile_of_each_time(folder):
    repo = MetRepo(folder, *HEKLA)
    df = repo.retrieve(20, seed=3)
    pd.testing.assert_frame_equal(df[repo.times().columns], repo.sample(20, seed=3))
    assert df["file"].nunique() > 1 and df["time"].duplicated().any()
    for k, row in df.iterrows():
        assert np.all(np.diff(row["altitude"]) > 0)          # the files' levels go down
        assert row["wind_u"][0] == pytest.approx(row["day"], abs=1e-3)
        met = load_met_from_repodf(df, k)
        assert met.wind_U_value(met.z_data[0]) == pytest.approx(row["day"], abs=1e-3)
    # read in other processes: the same
    other = repo.retrieve(20, seed=3, processes=2)
    for c in PROFILES:
        assert all(np.array_equal(a, b) for a, b in zip(df[c], other[c]))


def test_files_that_cannot_be_used(folder, tmp_path):
    with pytest.raises(RuntimeError, match="nowhere"):
        MetRepo(str(tmp_path / "nowhere"), *HEKLA)
    with pytest.raises(ValueError, match="no time step"):
        MetRepo(tmp_path, *HEKLA).times()

    repo = MetRepo(folder, *HEKLA)
    repo.years = [2022, 2023]
    with pytest.warns(ad.AshDisperseWarning, match=r"no files for the years \[2022\]"):
        assert len(repo.times()) == 4

    # a file of another region is left out; longitudes may be 0 to 360
    _month(tmp_path, "202401.nc", pd.date_range("2024-01-01", periods=2), lon=(339.5, 341.0))
    _month(tmp_path, "202402.nc", pd.date_range("2024-02-01", periods=2), lon=(100.0, 101.0))
    with pytest.warns(ad.AshDisperseWarning, match="1 of 2 files.*202402.nc"):
        assert set(MetRepo(tmp_path, *HEKLA).times()["month"]) == {1}


@pytest.mark.skipif(not os.path.isfile(ERA5_HEKLA), reason="local ERA5 file not available")
def test_retrieve_from_an_era5_download(tmp_path):
    shutil.copy(ERA5_HEKLA, tmp_path / "202405.nc")
    repo = MetRepo(tmp_path, *HEKLA)
    repo.days, repo.hours = [3], [12]
    df = repo.retrieve(1)
    row = df.iloc[0]
    assert row["time"] == pd.Timestamp("2024-05-03 12:00")
    p = NetcdfMet.load(ERA5_HEKLA, quiet=True).extract(*HEKLA, row["time"].to_pydatetime())
    for name, values in zip(PROFILES, (p.altitude, p.pressure, p.temperature, p.relhum,
                                       p.density, p.wind_U, p.wind_V, p.wind_speed, p.wind_dir)):
        assert np.array_equal(row[name], values[np.argsort(p.altitude)]), name


def test_windroses(folder, monkeypatch):
    from ashdisperse.met.repository import plot_windroses

    repo = MetRepo(folder, *HEKLA)
    repo.seasons = [{"name": "winter", "months": [12, 1]}]
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "windrose", None)             # not installed
        with pytest.raises(ImportError, match=r"ashdisperse\[windrose\]"):
            plot_windroses(repo, [1000.0], N=5)

    pytest.importorskip("windrose")
    plt = pytest.importorskip("matplotlib.pyplot")
    df = repo.retrieve(40, seed=1)
    assert plot_windroses(repo, [1000.0, 5000.0], N=10, seed=1)[1].shape == (2, 1)
    assert plot_windroses(df, [1000.0, 5000.0], col="season")[1].shape == (2, 3)
    assert plot_windroses(df, [1000.0], row=None, col="season", include_all=False,
                          legend_share="col", freq_share="none")[1].shape == (1, 2)

    # between 350 and 10 degrees the wind is to the north, not the south
    a = np.radians(10.0)
    north = pd.DataFrame([dict(altitude=np.array([0.0, 1000.0]),
                               wind_u=5 * np.array([-np.sin(a), np.sin(a)]),
                               wind_v=5 * np.array([np.cos(a), np.cos(a)]))])
    ax = plot_windroses(north, [500.0])[1][0, 0]
    table = ax._info["table"].sum(axis=0)
    assert table[0] == 100.0 and table[1:].sum() == 0.0
    plt.close("all")
