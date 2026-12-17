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
    import numpy as np
    from ashdisperse.__main__ import _parser, _set_interest_area
    p = _hekla()
    ad.update_parameters(p, interest_extent=[-1e5, 1e5, -2e5, 2e5])
    _set_interest_area(p, _parser().parse_args(["--interest-radius", "3e5"]))
    assert p.solver.interest_radius == 3e5 and p.solver.interest_extent.size == 0
    assert "replaces the parameter file's interest_extent" in capsys.readouterr().out
    _set_interest_area(p, _parser().parse_args(["--interest-extent", "-1e5", "1e5", "-5e4", "2e5"]))
    assert p.solver.interest_radius == 0 and np.array_equal(p.solver.interest_extent, [-1e5, 1e5, -5e4, 2e5])
    assert "replaces the parameter file's interest_radius" in capsys.readouterr().out
    _set_interest_area(p, _parser().parse_args([]))
    assert np.array_equal(p.solver.interest_extent, [-1e5, 1e5, -5e4, 2e5])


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
