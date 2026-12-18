"""Tests of the command line (python -m ashdisperse, ashdisperse)."""
import os

import pytest

import ashdisperse as ad
from ashdisperse.__main__ import main
from test_met import ERA5_HEKLA, ERA5_TIME, _hekla


@pytest.mark.parametrize("argv, message", [
    (["-p", "missing.toml"], "does not exist"),
    (["-m", "gfs"], "--met-datetime is required"),
    (["-m", "local", "-d", "2026-01-01 12:00"], "--met-file is required"),
    (["-m", "gfs", "-d", "1 Jan 2026"], "not a valid datetime"),
    (["--load-error", "0.1"], "--load-error needs --min-load"),
    (["--contour-tol", "500"], "--contour-tol needs --min-load"),
    (["--min-load", "0.1", "--contour-tol", "0"], "--contour-tol must be > 0"),
    (["--min-load", "0"], "--min-load must be > 0"),
    (["--interest-radius", "-1"], "--interest-radius must be > 0"),
    (["--threads", "0"], "--threads must be >= 1"),
    (["--interest-extent", "1", "-1", "-1", "1"], "--interest-extent must be XMIN XMAX YMIN YMAX"),
    (["--interest-extent", "-1", "1", "-1"], "expected 4 arguments"),
    (["--interest-extent", "-1", "1", "-1", "1", "--interest-radius", "5"], "not allowed with"),
    (["-m", "era5"], "invalid choice"),
])
def test_argument_errors(argv, message, capsys):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    assert message in capsys.readouterr().err


def test_interest_area_replaces_the_files(capsys):
    # the command line's area of interest replaces the parameter file's,
    # whether a box or a disc (a box would otherwise take precedence)
    from ashdisperse.__main__ import _parser, _set_interest_area
    solver = dict(interest_extent=[-1e5, 1e5, -2e5, 2e5])
    _set_interest_area(solver, _parser().parse_args(["--interest-radius", "3e5"]))
    assert solver == dict(interest_radius=3e5, interest_extent=[])
    assert "replaces the parameter file's interest_extent" in capsys.readouterr().out
    _set_interest_area(solver, _parser().parse_args(["--interest-extent", "-1e5", "1e5", "-5e4", "2e5"]))
    assert solver == dict(interest_radius=0.0, interest_extent=[-1e5, 1e5, -5e4, 2e5])
    assert "replaces the parameter file's interest_radius" in capsys.readouterr().out
    _set_interest_area(solver, _parser().parse_args([]))
    assert solver == dict(interest_radius=0.0, interest_extent=[-1e5, 1e5, -5e4, 2e5])


@pytest.mark.skipif(not os.path.isfile(ERA5_HEKLA), reason="local ERA5 file not available")
def test_file_met_and_run_sections(tmp_path, monkeypatch, capsys):
    # as the Fortran code: the file's [met] and [run] are used, the options
    # override them, and errors in them exit with 2
    from test_run import BASE
    monkeypatch.chdir(tmp_path)
    met = f'[met]\nsource = "netcdf"\nfile = "{ERA5_HEKLA}"\ndatetime = "{ERA5_TIME}"\n'
    (tmp_path / "f.toml").write_text(BASE + met + '[run]\noutput = "file.nc"\nmin_load = 1e9\n'
                                     "raster_resolution = 5000.0\n")
    rc = main(["f.toml", "--plots", "none", "--min-load", "0.5", "--load-error", "0.4",
               "--raster", "r.nc", "--interest-radius", "1e5", "--no-timer"])
    assert rc == 0
    r = ad.load_result("file.nc")
    assert r.resolved_load == 0.5 and r.params.solver.interest_radius == 1e5
    ras = ad.load_raster("r.nc")
    assert float(ras.x[1] - ras.x[0]) == 5000.0
    ref = ad.run(str(tmp_path / "f.toml"), quiet=True)       # without the options
    assert ref.resolved_load == 1e9
    # the file's [[ensemble]]: one set of outputs per member
    (tmp_path / "e.toml").write_text(BASE + met + "[[ensemble]]\nMER = 2e6\n[[ensemble]]\nSuzuki_k = 4\n")
    assert main(["-p", "e.toml", "--plots", "none", "--save-result", "--name", "e", "--no-timer"]) == 0
    assert sorted(f.name for f in tmp_path.glob("e_m*.nc")) == ["e_m001.nc", "e_m002.nc"]
    assert list(ad.load_result("e_m002.nc").params.emission.Suzuki_k) == [4.0, 4.0]
    capsys.readouterr()
    (tmp_path / "g.toml").write_text(BASE + '[met]\nsource = "netcdf"\n')
    assert main(["g.toml", "--plots", "none"]) == 2
    assert "AshDisperse error" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["f.toml", "-p", "f.toml"])


def test_detail_from_the_command_line_or_the_file(tmp_path, monkeypatch):
    # --detail sets [run] detail, which asks resolve_load for verbose="detail"
    # (quiet wins); the file's key alone does the same, without a warning
    import warnings
    import ashdisperse.runfile as rf
    from ashdisperse.__main__ import _parser, _sections
    from test_run import BASE
    met = '[met]\nsource = "netcdf"\nfile = "x.nc"\ndatetime = "2024-05-03 12:00"\n'
    (tmp_path / "f.toml").write_text(BASE + met + "[run]\nmin_load = 0.1\n")
    (tmp_path / "g.toml").write_text(BASE + met + "[run]\nmin_load = 0.1\ndetail = true\n")
    seen = {}
    monkeypatch.setattr(rf, "_met", lambda *a, **k: None)
    monkeypatch.setattr(rf, "resolve_load", lambda p, met, min_load, **k: (seen.update(k), [None])[1])
    for argv in ([str(tmp_path / "f.toml"), "--detail"], [str(tmp_path / "g.toml")]):
        args = _parser().parse_args(argv)
        args.parameters = args.file
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            paramset, _ = _sections(args)
            assert paramset["run"]["detail"] is True
            rf.run_sections(paramset, argv[0])
        assert seen["verbose"] == "detail"
        rf.run_sections(paramset, argv[0], quiet=True)
        assert seen["verbose"] is False
    args = _parser().parse_args([str(tmp_path / "f.toml")])
    args.parameters = args.file
    rf.run_sections(_sections(args)[0], "f.toml")
    assert seen["verbose"] is True


def test_help_prints_only_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: ashdisperse") and "Running AshDisperse" not in out


@pytest.mark.skipif(not os.path.isfile(ERA5_HEKLA), reason="local ERA5 file not available")
def test_run_writes_the_outputs(tmp_path, capsys):
    pfile = tmp_path / "hekla.toml"
    ad.save_parameters(_hekla(), str(pfile))
    out = tmp_path / "out"
    rc = main(["-p", str(pfile), "-m", "local", "-f", ERA5_HEKLA, "-d", ERA5_TIME,
               "-o", str(out), "--name", "run", "--geotiff", "--threshold", "1e-3",
               "--save-result", "--threads", "2", "--no-timer", "--interest-radius", "300000",
               "--raster", str(tmp_path / "rasters" / "load.nc"), "--raster-resolution", "20000"])
    assert rc == 0
    # a path is kept (its folder was dropped)
    assert ad.load_raster(tmp_path / "rasters" / "load.nc").ash_load.max() > 0
    names = sorted(f.name for f in out.iterdir())
    assert names == ["run.nc", "run_load.png", "run_load.tif", "run_load_grain0.png"]
    back = ad.load_result(str(out / "run.nc"))
    assert back.params.source.name == "Hekla"
    assert back.params.solver.interest_radius == 300000.0 and back.params.model.emission_cut.size == 1
    assert "wrote" in capsys.readouterr().out
