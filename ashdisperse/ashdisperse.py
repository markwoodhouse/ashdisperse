# -*- coding: utf-8 -*-
"""AshDisperse -- a steady-state volcanic ash dispersion model.

AshDisperse implements an efficient and accurate numerical method for solving
the advection-diffusion-sedimentation equation for tephra classes of different
characteristics in a wind field.

Example:
    params, met = setup(gui=False)

    result = solve(params, met, timer=True)

    for grain_i in range(0, params.grains.bins):
        result.plot("settling_flux", grain=grain_i)
        result.plot_heights(grain=grain_i)
        result.plot_isosurface(grain_i, 1e-4)

    result.plot(vmin=1e-4)
    result.to_geotiff("AshLoad.tif", threshold=1e-4)
"""
import time
import warnings

import numpy as np
from numba import get_num_threads, parallel_chunksize

from .config import get_chunk_size
from .config.config import ensure_threads, one_blas_thread
from .containers import ChebContainer, VelocityContainer
from .containers.velocities import MAX_ELEMENTS, MAX_UP
from .core import AshDisperseResult
from .core.banded import band_columns, build_band_ops
from .interface import (set_met, set_met_parameters, set_model_parameters,
                        set_parameters)
from .met.diffusivity import apply_Kappa_v_model
from .params import copy_parameters
from .warn import AshDisperseWarning, warn
from .solver import ade_ft_refine, ade_ft_refine_banded, source_xy_dimless
from .spectral import grid_freq
from .utilities.geo import grid_north



class SolverConvergenceWarning(AshDisperseWarning):
    """Some vertical solves did not converge at the largest Chebyshev size."""


class GrainResolutionWarning(AshDisperseWarning):
    """A grain class's grid (the full grid, or the one grain_N_log2 sets)
    cuts off its Fourier spectrum above fft_tol of its peak."""


def grain_cutoff(result):
    """Largest |C0| on the edge of each grain class's grid (the full grid, or
    the one solver.grain_N_log2 sets), relative to its mean mode |C0(0, 0)|,
    its largest coefficient.  Above fft_tol the class's spectrum is cut off
    where it has not decayed: the class is not resolved, and its result is
    accurate to about that fraction (Fortran grain_cutoff)."""
    s = result.params.solver
    C0 = np.abs(result.C0_FT)
    Ny = C0.shape[0]
    edge = np.zeros(C0.shape[2])
    for k in range(C0.shape[2]):
        if C0[0, 0, k] == 0:
            continue
        cx, cy = s.grain_Nx(k) // 2, s.grain_Ny(k) // 2
        edge[k] = max(C0[:cy, cx, k].max(), C0[Ny - cy:, cx, k].max(),
                      C0[cy - 1, : cx + 1, k].max(), C0[Ny - cy, : cx + 1, k].max()) / C0[0, 0, k]
    return edge


def _check_grain_resolution(result):
    """Warn about grain classes that their grid does not resolve
    (grain_cutoff above fft_tol)."""
    s = result.params.solver
    edge = grain_cutoff(result)
    bad = [k for k, e in enumerate(edge) if e > s.fft_tol]
    if len(bad) == 1:
        k = bad[0]
        warn(f"Grain class {k} is not resolved: on the edge of its grid "
             f"({s.grain_Nx(k)} x {s.grain_Ny(k)}) its Fourier spectrum is still "
             f"{edge[k]:.2g} of its peak, above fft_tol = {s.fft_tol:g}, and its result "
             "is accurate to about that fraction.  Raise Nx_log2 and Ny_log2 (or "
             "grain_N_log2) for it.", GrainResolutionWarning)
    elif bad:
        classes = ", ".join(str(k) for k in bad[:-1]) + f" and {bad[-1]}"
        warn(f"Grain classes {classes} are not resolved: on the edge of their grids their "
             f"Fourier spectra are still above fft_tol = {s.fft_tol:g} of their peaks:\n"
             + "\n".join(f"  grain class {k}: grid {s.grain_Nx(k)} x {s.grain_Ny(k)}, "
                         f"{edge[k]:.2g} of its peak" for k in bad)
             + "\nTheir results are accurate to about those fractions.  Raise Nx_log2 and "
             "Ny_log2 (or grain_N_log2) for them.", GrainResolutionWarning)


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
    warn(
        f"The vertical solve did not converge to epsilon = {p.solver.epsilon:g} "
        f"at the largest Chebyshev size N = {Nmax} for:\n" + "\n".join(lines)
        + "\nThese modes use the N = " + str(Nmax) + " solution.  Increase "
        "maxN_log2 (or loosen epsilon), or check the grain and met parameters.  "
        "result.converged, result.unconverged_modes and result.unconverged "
        "(a mask over the Fourier modes) give the details.",
        SolverConvergenceWarning,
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
                                 object (not changed: result.params holds
                                 the scales the solve sets).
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


def refine(parameters, met_data, previous, full=False, timer=False):
    """Solve on the (finer) Fourier grid of parameters, reusing previous.

    Interior modes of previous (an AshDisperseResult) with
    |C0| >= fft_tol |C0(0, 0)| are copied, with their convergence flags,
    unless full=True; the other modes are solved.  With full=True the
    result equals solve(parameters, met_data).  parameters are not changed.

    The old order refine(previous, parameters, met_data) still works, with
    a DeprecationWarning.
    """
    if isinstance(parameters, AshDisperseResult):
        warnings.warn("refine(result, parameters, met_data) is deprecated: "
                      "call refine(parameters, met_data, result).",
                      DeprecationWarning, stacklevel=2)
        parameters, met_data, previous = met_data, previous, parameters
    if not isinstance(previous, AshDisperseResult):
        raise TypeError(f"refine: previous must be an AshDisperseResult, not {type(previous).__name__}")
    return _solve(parameters, met_data, previous, full, timer, False)


def _dom_log2(solver, Ng):
    d = np.asarray(solver.grain_dom_log2, dtype=np.int64)
    return np.zeros(Ng, dtype=np.int64) if d.size == 0 else d


def _remap_doubled_domains(C0_old, Cz_old, unconv_old, old_solver, new_solver, Ng):
    """The old modes on the new grid (new_solver.Nx x Ny), those of classes
    whose domain has been doubled (grain_dom_log2 raised by d) moved to the
    indices they have on the larger domain.

    A mode's vertical solve depends only on its physical wavenumber, so the
    old mode (i, j) of a class is the new mode (2^d i, 2^d j).  Its Fourier
    coefficient is that of the same transform on a domain 2^d times wider in
    x and in y, so 4^-d times the old one, and times (-1)^(i + j): the
    coefficients are relative to the grid's first point, at -pi, which gives
    a mode n the phase (-1)^n, +1 for every new (even) index.  The other
    classes keep their modes (as the rows j and Ny_old - 1 - j that refine
    copies).  Old Nyquist columns are never copied, and a doubled class's
    old Nyquist row is left out too.  Returns the arrays unchanged when no
    domain changed."""
    d = _dom_log2(new_solver, Ng) - _dom_log2(old_solver, Ng)
    if not d.any():
        return C0_old, Cz_old, unconv_old
    if (d < 0).any():
        raise ValueError("refine: a grain class's domain cannot shrink (grain_dom_log2 lowered)")
    Ny_old, Nh_old = C0_old.shape[:2]
    Ny, Nh = int(new_solver.Ny), int(new_solver.Nx) // 2 + 1
    if Ny < Ny_old or Nh < Nh_old:
        raise ValueError("refine: the new grid is smaller than the old one")
    C0 = np.zeros((Ny, Nh, Ng), dtype=np.complex128)
    Cz = np.zeros((Ny, Nh) + Cz_old.shape[2:], dtype=np.complex128)
    unc = np.zeros((Ny, Nh, Ng), dtype=np.bool_)
    i = np.arange(Nh_old - 1)                       # without the old Nyquist column
    jj = np.arange(Ny_old)
    kj = np.where(jj < Ny_old // 2, jj, jj - Ny_old)
    for g in range(Ng):
        m = 2 ** int(d[g])
        keep = np.ones(Ny_old, dtype=bool) if m == 1 else (jj != Ny_old // 2)
        ki = m * i
        kk = m * kj
        okc = ki < Nh - 1 if m > 1 else np.ones(i.size, dtype=bool)
        okr = keep & (np.abs(kk) < Ny // 2 + (kk < 0))
        rows = np.mod(kk[okr], Ny)
        cols = ki[okc]
        src_r, src_c = jj[okr], i[okc]
        w = 4.0 ** (-int(d[g])) * (-1.0) ** np.add.outer(np.abs(kj[okr]), src_c) if m > 1 else 1.0
        C0[np.ix_(rows, cols, [g])] = (w * C0_old[np.ix_(src_r, src_c, [g])][:, :, 0])[:, :, None]
        nz = np.arange(Cz.shape[2])
        wz = w[:, :, None] if m > 1 else 1.0
        Cz[np.ix_(rows, cols, nz, [g])] = (wz * Cz_old[np.ix_(src_r, src_c, nz, [g])][..., 0])[..., None]
        unc[np.ix_(rows, cols, [g])] = unconv_old[np.ix_(src_r, src_c, [g])]
    return C0, Cz, unc


def _at_heights(old, altitudes):
    """The coefficients of the result old at the heights altitudes; None if
    it does not have them all."""
    have = old.altitudes
    if np.array_equal(have, altitudes):
        return old.Cz_FT
    if altitudes.size == 0:
        return old.Cz_FT[:, :, :0].copy()
    if have.size == 0:
        return None
    k = np.abs(have[:, None] - altitudes[None, :]).argmin(axis=0)
    if np.abs(have[k] - altitudes).max() > 1e-6:
        return None
    return np.ascontiguousarray(old.Cz_FT[:, :, k])


def _solve(parameters, met_data, old, full, timer, square_grid):
    if timer:
        timer_start = time.time()

    ensure_threads()
    # the caller's parameters are not changed: the result keeps its own
    parameters = apply_Kappa_v_model(copy_parameters(parameters), met_data)
    parameters = set_met_parameters(parameters, met_data)
    parameters = set_model_parameters(parameters, met_data, square=square_grid)
    parameters.update()
    src = parameters.source
    c, s = grid_north(src.latitude, src.longitude, src.utmcode)
    angle = float(np.degrees(np.arctan2(s, c)))
    if old is not None and not full and abs(old.grid_north - angle) > 1e-9:
        warn(f"the previous result's winds were turned by {old.grid_north:.3g} degrees to grid north, not "
             f"{angle:.3g} (it is of an older version, or another place): all its modes are solved again")
        full = True

    banded = parameters.solver.banded
    if banded:
        velocities = VelocityContainer(parameters, met_data, np.empty((0, 0)))
        ops = build_band_ops(parameters, velocities)
    else:
        cheby = ChebContainer(parameters)
        velocities = VelocityContainer(parameters, met_data, cheby.x)
    # the result records the met fit tolerance used (met_fit_tol = 0 is
    # automatic: choose_partition)
    if velocities.fit_tol > velocities.fit_tol0:
        warn(f"met_fit_tol: the profiles need more than {MAX_ELEMENTS} pieces at "
             f"{velocities.fit_tol0:.1e}; fitted to {velocities.fit_tol:.1e}")
    if velocities.fit_tol_up > max(velocities.fit_tol_up0, velocities.fit_tol) * (1 + 1e-9):
        warn(f"met_fit_tol: above the plume top the profiles need more than {MAX_UP} "
             f"pieces at {velocities.fit_tol_up0:.1e}; fitted to {velocities.fit_tol_up:.1e}")
    parameters.solver.met_fit_tol = velocities.fit_tol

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
        C0_old = old.C0_FT
        # modes copied from the old result keep its flags (treated as
        # converged when the old result has none, e.g. an older file)
        unconv_old = old.unconverged
        if unconv_old is None:
            unconv_old = np.zeros(C0_old.shape, dtype=np.bool_)
        Cz_old = _at_heights(old, parameters.output.altitudes)
        if Cz_old is None:
            if not full:
                warn("the previous result has not all the output heights: all its modes are solved again")
            full = True
            Cz_old = np.zeros(C0_old.shape[:2] + (Nz, Ng), dtype=np.complex128)
        C0_old, Cz_old, unconv_old = _remap_doubled_domains(
            C0_old, Cz_old, unconv_old, old.params.solver, parameters.solver, Ng)

    if timer:
        timer_mid = time.time()

    old_modes = (C0_old, Cz_old, np.ascontiguousarray(unconv_old))
    if banded:
        # the threads take one batch of modes at a time
        with one_blas_thread(), parallel_chunksize(1):
            conc_0_FT, conc_z_FT, unconverged = ade_ft_refine_banded(
                *old_modes, kx, ky, fxy_f, ops, band_columns(parameters, velocities), full,
                get_num_threads())
    else:
        with one_blas_thread(), parallel_chunksize(get_chunk_size()):
            conc_0_FT, conc_z_FT, unconverged = ade_ft_refine(
                *old_modes, kx, ky, fxy_f, cheby, parameters, velocities, full)

    if timer:
        timer_end = time.time()
        print("Equation solve time : ", timer_end - timer_mid)
        print("Total solve time : ", timer_end - timer_start)

    result = AshDisperseResult(parameters, conc_0_FT, conc_z_FT, unconverged)
    result.grid_north = angle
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
        result.plot("settling_flux", grain=grain_i)
        result.plot_heights(grain=grain_i)
        result.plot_isosurface(grain_i, 1e-4)

    result.to_geotiff("AshLoad.tif", threshold=1e-4)
    result.plot(vmin=0.1)
