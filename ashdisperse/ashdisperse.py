# -*- coding: utf-8 -*-
"""AshDisperse -- a steady-state volcanic ash dispersion model.

AshDisperse implements an efficient and accurate numerical method for solving
the advection-diffusion-sedimentation equation for tephra classes of different
characteristics in a wind field.

Example:
    params, met = setup(gui=False)

    result = solve(params, met, timer=True)

    for grain_i in range(0, params.grains.bins):
        result.plot_settling_flux_for_grain_class(grain_i)
        result.plot_conc_for_grain_class(grain_i)
        result.plot_iso_conc_for_grain_class(grain_i, 1e-4)

    result.plot_ashload(resolution=500., vmin=1e-4, nodata=-1,
                        export_gtiff=True, export_name='AshLoad.tif')
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_SCHEDULE"] = "dynamic"

import time
import warnings

import numpy as np
from numba import parallel_chunksize
from scipy.fft import ifft2, irfft2

from .config import (get_chunk_size, get_max_threads, get_num_threads,
                     set_default_threads, set_num_threads)
from .containers import ChebContainer, VelocityContainer
from .core import AshDisperseResult
from .interface import (set_met, set_met_parameters, set_model_parameters,
                        set_parameters)
from .met.diffusivity import apply_Kappa_v_model
from .solver import ade_ft_refine, source_xy_dimless
from .spectral import grid_freq

set_default_threads()


class SolverConvergenceWarning(UserWarning):
    """Some vertical solves did not converge at the largest Chebyshev size."""


class GrainResolutionWarning(UserWarning):
    """A grain class's grain_N_log2 cuts off Fourier modes above fft_tol."""


def _check_grain_resolution(result):
    """Warn if a grain class with a reduced resolution (solver.grain_N_log2)
    has a mode above fft_tol on the edge of its grid: its spectrum is cut
    off where it has not decayed, so its result is inaccurate."""
    s = result.params.solver
    if s.grain_N_log2.size == 0:
        return
    C0 = np.abs(result.C0_FT)
    Ny = C0.shape[0]
    lines = []
    for k in range(C0.shape[2]):
        gx, gy = s.grain_Nx(k), s.grain_Ny(k)
        if gx == s.Nx and gy == s.Ny:
            continue
        cx, cy = gx // 2, gy // 2
        edge = max(C0[:cy, cx, k].max(), C0[Ny - cy:, cx, k].max(),
                   C0[cy - 1, : cx + 1, k].max(), C0[Ny - cy, : cx + 1, k].max())
        if edge > s.fft_tol:
            lines.append(f"  grain class {k}: grain_N_log2 = {s.grain_N_log2[k]}, "
                         f"largest |C0| on the edge {edge:.2g}")
    if lines:
        warnings.warn(
            f"These grain classes are cut off by grain_N_log2 where their Fourier "
            f"spectrum is still above fft_tol = {s.fft_tol:g}:\n" + "\n".join(lines)
            + "\nTheir results are inaccurate: raise grain_N_log2 for them.",
            GrainResolutionWarning,
            stacklevel=3,
        )


def _check_convergence(result):
    """Warn if any Fourier mode's vertical solve did not converge."""
    counts = result.unconverged_modes
    if counts is None or not counts.any():
        return
    p = result.params
    Nmax = 2 ** p.solver.maxN_log2
    lines = []
    for k in np.flatnonzero(counts):
        solved = int(np.count_nonzero(result.C0_FT[..., k]))
        lines.append(
            f"  grain class {k} (diameter {p.grains.diameter[k]:.3g} m): "
            f"{counts[k]} of {solved} modes"
        )
    warnings.warn(
        f"The vertical solve did not converge to epsilon = {p.solver.epsilon:g} "
        f"at the largest Chebyshev size N = {Nmax} for:\n" + "\n".join(lines)
        + "\nThese modes use the N = " + str(Nmax) + " solution.  Increase "
        "maxN_log2 (or loosen epsilon), or check the grain and met parameters.  "
        "result.converged, result.unconverged_modes and result.unconverged "
        "(a mask over the Fourier modes) give the details.",
        SolverConvergenceWarning,
        stacklevel=3,
    )


def setup(gui=False):
    """Set parameters and meteorological data for AshDisperse.

    The Parameters class object stores the parameters required for the model
    and the MetData class object stores meteorological data.
    setup() instantiates and initializes these objects.

    Args:
        gui (bool, optional): Use a tkinter gui; defaults to False.

    Returns:
        params_set (Parameters): A Parameters object containing parameters.
        met_set (MetData): A MetData object containing meteorological data.
    """
    params_set = set_parameters()
    met_set = set_met(params_set, gui=gui)
    return params_set, met_set


def solve(parameters, met_data, timer=False, square_grid=False):
    """Run the numerical solver using parameters and meteorological data.

    Args:
        parameters (Parameters): A set of parameters contained in a Parameters
                                 object.
        met_data (MetData): Meteorological data contained in a MetData object.
        timer (bool, optional): Run a timer of stages of the solver;
                                defaults to False.

    Returns:
        AshDisperseResult: An AshDisperseResult object containing the model
                           results.  result.converged is False (and a
                           SolverConvergenceWarning is issued) if any
                           vertical solve did not converge.
    """
    return _solve(parameters, met_data, None, True, timer, square_grid)


def refine(results, parameters, met_data, timer=False, full=False):
    """Solve on the (finer) Fourier grid of parameters, reusing results.

    Interior modes of results with |C0| >= fft_tol are copied, with their
    convergence flags, unless full=True; the other modes are solved.  With
    full=True the result equals solve(parameters, met_data).
    """
    return _solve(parameters, met_data, results, full, timer, False)


def _solve(parameters, met_data, old, full, timer, square_grid):
    if timer:
        timer_start = time.time()

    parameters = apply_Kappa_v_model(parameters, met_data)
    parameters = set_met_parameters(parameters, met_data)
    parameters = set_model_parameters(parameters, met_data, square=square_grid)
    parameters.update()

    cheby = ChebContainer(parameters)
    velocities = VelocityContainer(parameters, met_data, cheby.x)

    Ng = parameters.grains.bins
    Nz = parameters.output.Nz
    x, kx = grid_freq(parameters.solver.Nx)
    y, ky = grid_freq(parameters.solver.Ny)
    _, fxy_f = source_xy_dimless(x, y, parameters)

    if old is None:
        C0_old = np.zeros((0, 1, Ng), dtype=np.complex128)
        Cz_old = np.zeros((0, 1, Nz, Ng), dtype=np.complex128)
        unconv_old = np.zeros((0, 1, Ng), dtype=np.bool_)
    else:
        C0_old, Cz_old = old.C0_FT, old.Cz_FT
        # modes copied from the old result keep its flags (treated as
        # converged when the old result has none, e.g. an older file)
        unconv_old = old.unconverged
        if unconv_old is None:
            unconv_old = np.zeros(C0_old.shape, dtype=np.bool_)

    if timer:
        timer_mid = time.time()

    with parallel_chunksize(get_chunk_size()):
        conc_0_FT, conc_z_FT, unconverged = ade_ft_refine(
            C0_old, Cz_old, np.ascontiguousarray(unconv_old),
            kx, ky, fxy_f, cheby, parameters, velocities, full,
        )

    if timer:
        timer_end = time.time()
        print("Equation solve time : ", timer_end - timer_mid)
        print("Total solve time : ", timer_end - timer_start)

    result = AshDisperseResult(parameters, conc_0_FT, conc_z_FT, unconverged)
    _check_convergence(result)
    _check_grain_resolution(result)
    return result


def load_result(fname: str):
    result = AshDisperseResult.from_netcdf(fname)
    return result

if __name__ == "__main__":

    print("Running AshDisperse")

    params = set_parameters()

    Met = set_met(params)

    result = solve(params, Met, timer=True)

    for grain_i in range(0, params.grains.bins):
        result.plot_settling_flux_for_grain_class(grain_i)
        result.plot_conc_for_grain_class(grain_i)
        result.plot_iso_conc_for_grain_class(grain_i, 1e-4)

    _ = result.get_ashload(
        resolution=500.0,
        vmin=1e-4,
        nodata=-1,
        export_gtiff=True,
        export_name="AshLoad.tif",
    )

    result.plot_ashload(resolution=500, vmin=0.1)
