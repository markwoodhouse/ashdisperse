"""Test configuration.

Numba does not check array bounds in compiled code, so an out-of-range
write silently corrupts memory (this hid a bug in the element layout).
The tests therefore run with NUMBA_BOUNDSCHECK=1 (about 15% slower), with
their own numba cache so that these builds never mix with the cached
production builds.  Set NUMBA_BOUNDSCHECK=0 to run without the checks.
"""
import os

os.environ.setdefault("NUMBA_BOUNDSCHECK", "1")
if os.environ["NUMBA_BOUNDSCHECK"] == "1":
    _base = os.environ.get(
        "NUMBA_CACHE_DIR",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".pytest_cache", "numba"),
    )
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(_base, "boundscheck")


def pytest_configure(config):
    # Not in pyproject.toml: pytest would import numba for it before the
    # settings above are made, and numba reads them when it is imported.
    config.addinivalue_line("filterwarnings", "error::numba.core.errors.NumbaPendingDeprecationWarning")
    # Many tests solve on coarse grids on purpose, and would each warn that
    # classes are not resolved; the tests of the warning catch it with
    # pytest.warns, which this does not affect.
    config.addinivalue_line("filterwarnings", "ignore::ashdisperse.GrainResolutionWarning")
