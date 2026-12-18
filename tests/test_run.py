"""ashdisperse.run: a parameter file with its [met] and [run] sections."""
from pathlib import Path

import numpy as np
import pytest

import ashdisperse as ad
from ashdisperse.config import set_num_threads

DATA = Path(__file__).resolve().parents[1] / "examples" / "data" / "hekla_era5_202405.nc"

BASE = """
[source]
name = "Hekla"
latitude = 63.983
longitude = -19.666
[grains]
diameter = [1.0e-3, 5.0e-4]
density = [1400.0, 1700.0]
proportion = [0.5, 0.5]
[emission]
lower = [0.0, 0.0]
upper = [10000.0, 10000.0]
Suzuki_k = [10.0, 10.0]
[solver]
Nx_log2 = 4
Ny_log2 = 4
"""
MET = f'[met]\nsource = "netcdf"\nfile = "{DATA.as_posix()}"\ndatetime = "2024-05-03 12:00"\n'


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    set_num_threads(2)
    monkeypatch.chdir(tmp_path)     # (the files named in a file are relative to here)


def _file(text):
    Path("run.toml").write_text(text)
    return "run.toml"


def _solve(**kw):
    p = ad.load_parameters(_file(BASE))
    ad.update_parameters(p, **kw)
    met = ad.set_met(p, source="local", met_filename=str(DATA), datetime="2024-05-03 12:00", quiet=True)
    return p, met, ad.solve(p, met)


def test_run_solves_and_writes_what_the_file_names(capsys):
    _, _, ref = _solve()
    r = ad.run(_file(BASE + MET), quiet=True)
    assert np.array_equal(r.C0_FT, ref.C0_FT)
    assert [f.name for f in Path().iterdir()] == ["run.toml"]      # no outputs named: none written
    r = ad.run(_file(BASE + MET + '[run]\noutput = "out/r.nc"\nraster_output = "out/load.nc"\n'
                     "raster_resolution = 5000.0\nraster_extent = [-50e3, 50e3, -20e3, 80e3]\n"))
    assert "wrote out/r.nc" in capsys.readouterr().out.replace("\\", "/")
    assert np.array_equal(ad.load_result("out/r.nc").C0_FT, ref.C0_FT)
    ras = ad.load_raster("out/load.nc")
    assert ras.ash_load.shape == (1, 21, 21)
    assert np.array_equal(ras.ash_load.values,
                          ad.raster(ref, resolution=5000.0, extent=[-50e3, 50e3, -20e3, 80e3]).ash_load.values)


def test_run_resolves_min_load():
    p, met, _ = _solve()
    ref, _ = ad.resolve_load(p, met, 1.0, error=0.4, contour_tol=2000.0, max_N_log2=6, verbose=False)
    r = ad.run(_file(BASE + MET + "[run]\nmin_load = 1.0\nload_error = 0.4\ncontour_tol = 2000.0\n"
                     "max_N_log2 = 6\n"), quiet=True)
    assert r.resolved_load == 1.0
    assert list(r.params.solver.grain_N_log2) == list(ref.params.solver.grain_N_log2)
    assert np.array_equal(r.C0_FT, ref.C0_FT)


def test_run_ensemble():
    members = ("[[ensemble]]\nMER = 2e6\nduration = 3600.0\n"
               "[[ensemble]]\nproportion = [0.2, 0.8]\nprofile = [1, 1]\nupper = [8000.0, 9000.0]\n")
    rs = ad.run(_file(BASE + MET + '[run]\noutput = "e.nc"\nraster_output = "load.nc"\n'
                      "raster_resolution = 10e3\nraster_extent = [-50e3, 50e3, -50e3, 50e3]\n" + members),
                quiet=True)
    assert len(rs) == 2
    _, _, a = _solve(MER=2e6, duration=3600.0)
    assert np.array_equal(rs[0].C0_FT, a.C0_FT) and rs[0].params.source.duration == 3600.0
    b = rs[1].params
    assert b.source.MER == 1e6 and list(b.grains.proportion) == [0.2, 0.8]
    assert list(b.emission.profile) == [1, 1] and list(b.emission.upper) == [8e3, 9e3]
    for q in (1, 2):
        assert np.array_equal(ad.load_result(f"e_m00{q}.nc").C0_FT, rs[q - 1].C0_FT)
    ras = ad.load_raster("load.nc")
    assert ras.ash_load.shape[0] == 2 and list(ras.MER.values) == [2e6, 1e6]
    with pytest.raises(ValueError, match=r"ensemble\[1\] upper has 1 values for 2 grain classes"):
        ad.run(_file(BASE + MET + "[[ensemble]]\nupper = [8000.0]\n"), quiet=True)


def test_ensemble_members_share_an_emission_profile():
    from ashdisperse.runfile import _members
    p = ad.load_parameters(_file(BASE))
    a, b = _members(p, [{"upper": 8000.0, "Suzuki_k": 6}, {"upper": [8000.0, 7000.0]}], "f")
    assert list(a.emission.upper) == [8e3, 8e3] and list(a.emission.Suzuki_k) == [6.0, 6.0]
    assert list(b.emission.upper) == [8e3, 7e3]
    with pytest.raises(ValueError, match=r"ensemble\[1\] proportion needs one value per grain class"):
        _members(p, [{"proportion": 0.5}], "f")


def test_run_profile_file_and_position():
    z = np.array([0.0, 5e3, 20e3])
    Path("met.txt").write_text("# z u v\n" + "\n".join(f"{a}, 10.0  {b}  # wind" for a, b in zip(z, (0.0, 5.0, 5.0))))
    r = ad.run(_file(BASE + '[met]\nsource = "profile"\nfile = "met.txt"\n'), quiet=True)
    m = ad.met.MetData()
    m.set_zuv_data(z, np.full(3, 10.0), np.array([0.0, 5.0, 5.0]))
    assert np.array_equal(r.C0_FT, ad.solve(r.params, m).C0_FT)
    # six columns: the air too
    Path("six.txt").write_text("0 10 0 290 1e5 1.2\n2e4 10 0 220 6e3 0.09\n")
    m = ad.met.read_profile("six.txt")
    assert m.has_profiles() and list(m.temperature_data) == [290.0, 220.0]
    for text, message in (("0 1\n1 2\n", "3 or 6 columns"), ("0 1 1\n", "two levels"),
                          ("0 1 1\n0 2 2\n", "strictly increasing")):
        Path("bad.txt").write_text(text)
        with pytest.raises(ValueError, match=message):
            ad.met.read_profile("bad.txt")
    # the met data of another place, not the vent moved there
    r = ad.run(_file(BASE + MET + "latitude = 64.5\nlongitude = -18.5\n"), quiet=True)
    assert r.params.source.latitude == 63.983
    p = ad.load_parameters(_file(BASE))
    q = ad.update_parameters(ad.copy_parameters(p), latitude=64.5, longitude=-18.5)
    met = ad.set_met(q, source="local", met_filename=str(DATA), datetime="2024-05-03 12:00", quiet=True)
    assert np.array_equal(r.C0_FT, ad.solve(p, met).C0_FT)


def test_run_surface_file(monkeypatch):
    import xarray as xr
    import ashdisperse.runfile as runfile
    ds = xr.Dataset({k: (("valid_time", "latitude", "longitude"), np.full((1, 2, 2), v))
                     for k, v in dict(blh=900.0, zust=0.3, ishf=-50.0).items()},
                    coords=dict(valid_time=[np.datetime64("2024-05-03T12:00", "ns")],
                                latitude=[65.0, 63.0], longitude=[-21.0, -18.0]))
    ds.to_netcdf("sl.nc")
    seen = []
    monkeypatch.setattr(runfile, "solve", lambda p, met: seen.append(p))
    ad.run(_file(BASE + '[physical]\nKappa_v_model = "boundary-layer"\nu_star = 0.5\n' + MET
                 + 'surface_file = "sl.nc"\n'), quiet=True)
    ph = seen[0].physical
    assert (ph.blh, ph.u_star, ph.heat_flux) == (900.0, 0.5, 50.0)


def test_run_says_what_is_missing_before_it_solves(monkeypatch):
    import ashdisperse.runfile as runfile
    monkeypatch.setattr(runfile, "solve", lambda *a: pytest.fail("solved"))
    for text, message in (
            ("", r"needs a \[met\] section"),
            (MET.replace("netcdf", "interface"), "source must be one of"),
            ('[met]\nsource = "netcdf"\ndatetime = "2024-05-03 12:00"\n', r"\[met\] file is required"),
            (MET.split("datetime")[0], r"\[met\] datetime is required"),
            (MET + '[run]\nraster_output = "x.nc"\n', "raster_extent"),
            (MET + "[run]\nxScale = [1e5, 1e5]\n", "xScale is for the Fortran code only")):
        with pytest.raises(ValueError, match=message):
            ad.run(_file(BASE + text), quiet=True)


def test_run_warns_about_keys_it_does_not_use(monkeypatch):
    import ashdisperse.runfile as runfile
    monkeypatch.setattr(runfile, "solve", lambda p, met: p)
    with pytest.warns(ad.AshDisperseWarning, match="physical_output, gpu: for the Fortran code only"):
        ad.run(_file(BASE + MET + '[run]\nphysical_output = "f.nc"\ngpu = true\nlevels = false\n'), quiet=True)
    # misspelt ones are named, as in the parameter sections
    with pytest.warns(ad.AshDisperseWarning, match=r"\[run\] raster_ouput: not a parameter"):
        ad.load_parameters(_file(BASE + '[run]\nraster_ouput = "f.nc"\n'))
    with pytest.warns(ad.AshDisperseWarning, match=r"\[ensemble\[2\]\] MRE: not a parameter"):
        ad.load_parameters(_file(BASE + "[[ensemble]]\nMER = 1e6\n[[ensemble]]\nMRE = 1e6\n"))


def test_update_parameters_takes_every_file_key():
    from ashdisperse.params.params import _FILE_KEYS
    for section in ("source", "emission", "solver", "physical", "output"):
        for key in _FILE_KEYS[section] - {"utmcode"}:
            assert f" {key}," in ad.update_parameters.__doc__ or f" {key}\n" in ad.update_parameters.__doc__, key
    p = ad.load_parameters(str(DATA.parents[1] / "hekla.toml"))
    ad.update_parameters(p, element_split=3000.0, element_min_N_log2=5, grain_dom_log2=[0, 1, 0, 0, 2])
    assert p.solver.element_split == 3000.0 and p.solver.element_min_N_log2 == 5
    assert p.solver.grain_dom_log2.tolist() == [0, 1, 0, 0, 2]
    with pytest.raises(TypeError, match="did you mean 'MER'"):
        ad.update_parameters(p, MRE=2e6)
    with pytest.raises(TypeError, match="utmcode follows from latitude and longitude"):
        ad.update_parameters(p, utmcode=32627)


def test_update_parameters_checks_the_whole_set():
    p = ad.load_parameters(str(DATA.parents[1] / "hekla.toml"))
    before = ad.params.params._parameter_dict(p)
    source, solver = p.source, p.solver
    # an emission top above the new plume top: refused here, and p is unchanged
    p.emission.upper[1] = 0.5 * p.source.PlumeHeight
    before["emission"]["upper"][1] = p.emission.upper[1]
    with pytest.raises(ValueError, match="upper must not exceed the plume height"):
        ad.update_parameters(p, MER=5e6, PlumeHeight=0.4 * p.source.PlumeHeight)
    with pytest.raises(ValueError, match="MER must be positive"):
        ad.update_parameters(p, MER=-1.0, Nx_log2=6)
    assert ad.params.params._parameter_dict(p) == before
    # None leaves a key as it is; only the sections changed are replaced
    ad.update_parameters(p, MER=None, Kappa_h=150.0)
    assert p.source is source and p.solver is solver and p.physical.Kappa_h == 150.0
    # the Kappa_v_model settings are kept while the model is "none"
    ad.update_parameters(p, blh=750.0)
    ad.update_parameters(p, Kappa_v_model="boundary-layer")
    assert p.physical.blh == 750.0 and p.physical.Kappa_v_model == "boundary-layer"
    # the UTM zone follows the vent
    ad.update_parameters(p, longitude=175.57, latitude=-39.28)
    assert p.source.utmcode == 32760


def test_cut_messages_once(capsys):
    from ashdisperse.interface.interface import _report_cut, report_cuts_once
    for _ in range(2):
        _report_cut("cut A")
    assert capsys.readouterr().out.count("cut A") == 2        # outside: every time, as before
    with report_cuts_once():
        for _ in range(3):
            _report_cut("cut A")
            _report_cut("cut B")
    out = capsys.readouterr().out
    assert out.count("cut A") == 1 and out.count("cut B") == 1
    with report_cuts_once(quiet=True):
        _report_cut("cut A")
        _report_cut("lost C", warning=True)
        _report_cut("lost C", warning=True)
    out = capsys.readouterr().out
    assert "cut A" not in out and out.count("lost C") == 1
