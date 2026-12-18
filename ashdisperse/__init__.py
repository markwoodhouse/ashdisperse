import os as _os

# One BLAS/OpenMP thread inside the numba-parallel solver (it parallelises
# over the Fourier modes).  Values the user has set are kept.  A BLAS library
# reads these only when it is loaded, so they do nothing for one loaded
# before this package: solve also sets one thread (config.one_blas_thread).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")
_os.environ.setdefault("OMP_SCHEDULE", "dynamic")

from importlib import resources as _resources

from ashdisperse import numba_cache as _numba_cache

# before any module with compiled functions is imported
_numba_cache.install()

from ashdisperse.ashdisperse import (GrainResolutionWarning,
                                     SolverConvergenceWarning, grain_cutoff,
                                     load_result, refine, solve)
from ashdisperse.core import AshDisperseResult
from ashdisperse.interface import set_met, set_parameters
from ashdisperse.load_resolution import (LoadResolution,
                                         ResolutionLimitWarning,
                                         WrapAroundWarning, resolve_load)
from ashdisperse.maps import (UnresolvedLevelWarning, plot_map,
                              write_geopackage, write_geotiff)
from ashdisperse.mapping import latlon_to_utm_epsg as utm_epsg
from ashdisperse.met import load_met, save_met, wind_plot
from ashdisperse.params import EmissionParameters as _EmissionParameters
from ashdisperse.params import GrainParameters as _GrainParameters
from ashdisperse.params import OutputParameters as _OutputParameters
from ashdisperse.params import Parameters as _Parameters
from ashdisperse.params import PhysicalParameters as _PhysicalParameters
from ashdisperse.params import SolverParameters as _SolverParameters
from ashdisperse.params import SourceParameters as _SourceParameters
from ashdisperse.params import (copy_parameters, load_parameters,
                                save_parameters, set_grain_distribution,
                                update_parameters)
from ashdisperse.raster import (combine_rasters, exceedance,
                                load_at_probability, load_raster, raster,
                                write_raster)
from ashdisperse.runfile import run
from ashdisperse.version import __version__
from ashdisperse.warn import AshDisperseWarning

__author__ = "Mark J. Woodhouse"

# Names that were at the top level until 0.10.0, and where they are now: they
# still work from here, with a DeprecationWarning, until 1.0.
_MOVED = {
    "raster_axes": "ashdisperse.raster",
    "raster_box": "ashdisperse.raster",
    "raster_load": "ashdisperse.raster",
    "emission_bands": "ashdisperse.interest",
    "cut_fraction": "ashdisperse.interest",
    "estimate_dispersal_distance": "ashdisperse.interest",
    "advected_settling_trajectories": "ashdisperse.interest",
    "Kappa_v_model_table": "ashdisperse.met.diffusivity",
    "surface_layer_from_netcdf": "ashdisperse.met.diffusivity",
    "legacy_normalisation_factors": "ashdisperse.core.results",
    "setup": "ashdisperse.ashdisperse",
    "save_inputs": "ashdisperse.interface",
    "load_inputs": "ashdisperse.interface",
}


def __getattr__(name):
    if name in _MOVED:
        import importlib
        import warnings
        module = _MOVED[name]
        warnings.warn(f"ashdisperse.{name} has moved to {module}.{name}; the old name "
                      "will be removed in 1.0", DeprecationWarning, stacklevel=2)
        return getattr(importlib.import_module(module), name)
    raise AttributeError(f"module 'ashdisperse' has no attribute {name!r}")

def initialize(verbose: bool=False) -> None:
    """
    Perform an initialization of AshDisperse.

    This creates and solves a small test problem, checking that parameters and meteorological data can be loaded
    and that the main `solve` command works.

    Running initialize also ensures that jit-compilation is completed on a small problem,
    reducing the jit-compilation overhead that would be encountered on a larger problem.

    :param verbose: flag to print messages during the initialization steps, defaults to False
    :type verbose: bool, optional
    :raises RuntimeError: if a step fails; the error that stopped it is its cause
    """

    step = "set the parameters"
    if verbose:
        print("Initializing...")

    try:
        params = _Parameters()
        params.source = _SourceParameters(
            51.456255,
            -2.604762,
            32630,
            10000,
            10000,
            1e6,
            18000,
            name='initialize',
        )
        params.grains = _GrainParameters()
        params.grains.add_grain(1e-3, 1200, 1)
        params.emission = _EmissionParameters()
        params.emission.add_profile(0, 10000, 0, 10)
        params.solver = _SolverParameters(
            domX=1.5,
            domY=1.5,
            epsilon=1e-8,
            Nx_log2=5,
            Ny_log2=5,
        )
        params.physical = _PhysicalParameters()
        params.output = _OutputParameters(0, 0, 1)
        if verbose:
            print("    Successfully set parameters")

        step = "load the meteorological data"
        ref = _resources.files(__name__).joinpath('data/metdata.npz')
        with _resources.as_file(ref) as metdata:
            met = load_met(metdata)
        if verbose:
            print("    Successfully set meteorological data")

        step = "solve"
        solve(params, met)
        if verbose:
            print("    solve successful")
    except Exception as e:
        raise RuntimeError(f"ashdisperse.initialize failed to {step}: "
                           f"{type(e).__name__}: {e}") from e

    if verbose:
        print("...Initialization Success")
