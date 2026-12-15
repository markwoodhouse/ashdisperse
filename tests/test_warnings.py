"""How AshDisperse's warnings are issued and shown (ashdisperse.warn)."""
import os
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

import ashdisperse as ad
import ashdisperse.ashdisperse as ad_solve
import ashdisperse.warn as ad_warn

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "hekla.toml")


@pytest.mark.parametrize("skip_file_prefixes", [True, False])
def test_warning_names_the_callers_line(tmp_path, monkeypatch, skip_file_prefixes):
    # a warning issued deep in the package is attributed to the line that
    # called it, here, not to the package's internals; on Python 3.11 by
    # walking the frames (_outside_stacklevel)
    if skip_file_prefixes and sys.version_info < (3, 12):
        pytest.skip("warnings.warn has skip_file_prefixes from Python 3.12")
    monkeypatch.setattr(ad_warn, "_SKIP_FILE_PREFIXES", skip_file_prefixes)
    f = tmp_path / "typo.toml"
    f.write_text(open(EXAMPLE).read() + "\n[solvr]\nepsilon = 1e-10\n")
    with pytest.warns(ad.AshDisperseWarning, match=r"\[solvr\] is not a section") as rec:
        ad.load_parameters(str(f))
    assert [w.filename for w in rec] == [__file__]


def _grain_warning(monkeypatch, edge):
    """The GrainResolutionWarning's message for these grain_cutoff values."""
    solver = types.SimpleNamespace(fft_tol=1e-10, grain_Nx=lambda k: 512, grain_Ny=lambda k: 256)
    result = types.SimpleNamespace(params=types.SimpleNamespace(solver=solver))
    monkeypatch.setattr(ad_solve, "grain_cutoff", lambda r: np.asarray(edge))
    with pytest.warns(ad.GrainResolutionWarning) as rec:
        ad_solve._check_grain_resolution(result)
    assert len(rec) == 1
    return str(rec[0].message)


def test_grain_resolution_message(monkeypatch):
    one = _grain_warning(monkeypatch, [0.0, 2.3e-4, 1e-11])
    assert one == ("Grain class 1 is not resolved: on the edge of its grid (512 x 256) its Fourier "
                   "spectrum is still 0.00023 of its peak, above fft_tol = 1e-10, and its result is "
                   "accurate to about that fraction.  Raise Nx_log2 and Ny_log2 (or grain_N_log2) "
                   "for it.")
    some = _grain_warning(monkeypatch, [0.5, 0.0, 2.3e-4])
    assert some.startswith("Grain classes 0 and 2 are not resolved:")
    assert "\n  grain class 0: grid 512 x 256, 0.5 of its peak\n" in some
    assert "\n  grain class 2: grid 512 x 256, 0.00023 of its peak\n" in some
    assert some.endswith("Their results are accurate to about those fractions.  Raise Nx_log2 "
                         "and Ny_log2 (or grain_N_log2) for them.")
    assert _grain_warning(monkeypatch, [0.1, 0.2, 0.3]).startswith("Grain classes 0, 1 and 2 ")


def test_plain_warnings():
    # the command line shows AshDisperse's warnings as one plain line, other
    # warnings as usual; the formatting is restored on leaving
    fmt = warnings.formatwarning
    with ad_warn.plain_warnings():
        assert (warnings.formatwarning("x", ad.GrainResolutionWarning, "f.py", 3)
                == "AshDisperse warning: x\n")
        assert warnings.formatwarning("y", UserWarning, "f.py", 3) == fmt("y", UserWarning, "f.py", 3)
    assert warnings.formatwarning is fmt
    # as shown on stderr (pytest records warnings instead of showing them)
    code = ("from ashdisperse.warn import plain_warnings, warn\n"
            "with plain_warnings():\n"
            "    warn('first line\\nsecond line')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stderr == "AshDisperse warning: first line\nsecond line\n"


def test_warning_classes():
    # one base class filters every AshDisperse warning; each is a UserWarning
    for w in (ad.GrainResolutionWarning, ad.SolverConvergenceWarning,
              ad.ResolutionLimitWarning, ad.WrapAroundWarning):
        assert issubclass(w, ad.AshDisperseWarning)
    assert issubclass(ad.AshDisperseWarning, UserWarning)
