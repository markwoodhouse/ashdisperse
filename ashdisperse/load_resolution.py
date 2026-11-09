"""Choose the horizontal resolution of each grain class so that the total
ground load is resolved to a given error at and above a given contour.

The ground load of grain class g is A_g sum_k C0_k exp(i k.x) (A_g: load
per unit coefficient, the class's mean load / |C0(0, 0)|), and each
Fourier coefficient C0_k is computed exactly for its mode, whatever the
grid.  The error of a grid is therefore the sum of the |C0_k| it leaves
out, times A_g: the tail of the spectrum beyond the edge of the class's
grid.  resolve_load estimates that tail from the decay of the outermost
shells (with a safety factor), doubles the resolution of the class with the
largest error until the sum over the classes is within the error, and
reuses the solved modes at each step (refine).
"""
import warnings
from dataclasses import dataclass

import numpy as np

from .ashdisperse import GrainResolutionWarning, refine, solve
from .params.params import copy_parameters

# The shell estimate of the omitted |C0| is 0.5-1.3 times the omitted sum
# on the Hekla case (ERA5, five classes 1 mm to 30 um, 32² to 128², against
# the modes of a 256² solve; low where the spectra decay more slowly further
# out), and that sum bounds the error of the load (which was 0.35-1 times
# it there).  3 keeps the estimate above the error.
TAIL_SAFETY = 3.0


class WrapAroundWarning(UserWarning):
    """The ground load at the edge of a grain class's (periodic) domain is
    above the error: the deposit wraps around and re-enters at the other
    side."""


class ResolutionLimitWarning(UserWarning):
    """A grain class needs more horizontal resolution than max_N_log2 or
    max_memory_GB allow; the load is not resolved to the error requested."""


@dataclass
class LoadResolution:
    """What resolve_load chose and estimated (one entry per grain class,
    loads in kg/m^2)."""
    min_load: float
    error: float
    grain_N_log2: np.ndarray       # resolution of each class (log2)
    load_error: np.ndarray         # estimated largest error of its load
    edge_load: np.ndarray          # largest load on the edge of its domain
    peak_load: np.ndarray          # largest load of the class
    resolved: bool                 # sum of load_error <= error
    wraps: bool                    # sum of edge_load > error
    limited: bool                  # stopped at max_N_log2 / max_memory_GB
    steps: int                     # refinements made

    def __str__(self):
        lines = [f"min_load {self.min_load:g} kg/m^2, error {self.error:g} kg/m^2: "
                 f"estimated error {self.load_error.sum():.2g} "
                 f"({'resolved' if self.resolved else 'NOT resolved'}), "
                 f"{self.steps} refinement(s)"]
        for g in range(self.grain_N_log2.size):
            lines.append(f"  grain class {g}: grid 2^{self.grain_N_log2[g]}, error {self.load_error[g]:.2g}, "
                         f"peak {self.peak_load[g]:.3g}, at the domain edge {self.edge_load[g]:.2g}")
        if self.wraps:
            lines.append("  the deposit wraps around the domain (raise domX, domY)")
        return "\n".join(lines)


def _shell_sums(C, cx, cy):
    """Sums of |C| over the shells s = max(i, |j|) of the full kx, ky plane
    (the rfft half plane counted twice off i = 0), i <= cx, |j| <= cy; a
    rectangular grid is scaled to a square shell index."""
    Ny = C.shape[0]
    c = max(cx, cy)
    i = np.arange(C.shape[1])[None, :]
    j = np.arange(Ny)[:, None]
    jp = np.minimum(j, Ny - j)
    s = np.maximum(np.rint(i * c / cx), np.rint(jp * c / cy)).astype(np.int64)
    inside = (i <= cx) & (jp <= cy)
    a = np.where(inside, np.abs(C) * np.where(i == 0, 1.0, 2.0), 0.0)
    s = np.where(inside, s, 0)
    return np.bincount(s.ravel(), a.ravel(), minlength=c + 1)[: c + 1]


def _tail(R):
    """Sum of the |C| a grid leaves out, given its shell sums R (shells
    0 .. c, c = N/2).  The last shell is the Nyquist one, of which the grid
    holds only one of each +-N/2 pair; the decay per mode (shell length
    ~ s) is fitted over the outer quarter of the complete shells 0 .. c - 1
    and extrapolated from shell c - 1, and the part of shell c the grid
    holds is subtracted."""
    c = R.size - 1
    if c < 1:
        return np.inf
    if R[c] == 0.0 and R[c - 1] == 0.0:
        return 0.0            # truncated (fft_tol) before the edge
    se = c - 1
    d = max(1, se // 4)
    if se - d <= 0 or R[se - d] == 0.0:
        return np.inf
    rho = ((R[se] / se) / (R[se - d] / (se - d))) ** (1.0 / d)
    if rho >= 1.0:
        return np.inf
    beyond = R[se] * (rho / (1.0 - rho) + rho / (se * (1.0 - rho) ** 2))
    return max(beyond - R[c], 0.5 * beyond)


def _class_estimates(result):
    """Per class: estimated load error, load on the domain edge and peak
    load (kg/m^2)."""
    p = result.params
    s = p.solver
    Ng = p.grains.bins
    err = np.zeros(Ng)
    edge = np.zeros(Ng)
    peak = np.zeros(Ng)
    for g in range(Ng):
        load = result.SettlingFlux[:, :, g] * p.source.duration
        peak[g] = load.max()
        edge[g] = max(np.abs(load[0, :]).max(), np.abs(load[-1, :]).max(),
                      np.abs(load[:, 0]).max(), np.abs(load[:, -1]).max())
        C = result.C0_FT[:, :, g]
        c00 = abs(C[0, 0])
        if c00 == 0.0:
            continue
        per_coeff = load.mean() / c00        # kg/m^2 per unit |C0_k|
        R = _shell_sums(C, s.grain_Nx(g) // 2, s.grain_Ny(g) // 2)
        err[g] = TAIL_SAFETY * per_coeff * _tail(R)
    return err, edge, peak


def _memory_GB(p, N_log2):
    """Memory of a result on a 2^N_log2 square grid (spectral and physical
    arrays at the ground and the output levels, every class)."""
    N = 2 ** N_log2
    Ng = p.grains.bins
    Nz = p.output.Nz
    spectral = 16.0 * N * (N // 2 + 1) * (Nz + 1) * Ng
    physical = 8.0 * N * N * (2 * Nz + 3) * Ng
    return (spectral + physical) / 1e9


def resolve_load(parameters, met_data, min_load, error=None, max_N_log2=11,
                 max_memory_GB=8.0, verbose=True):
    """Solve with the horizontal resolution each grain class needs for the
    total ground load to be within error (kg/m^2) of the exact solution, so
    that the min_load contour (kg/m^2) is resolved.

    Starts from the resolution of parameters (Nx_log2, Ny_log2 and any
    grain_N_log2) and doubles that of the grain class with the largest
    estimated error, reusing the solved modes, until the sum of the classes'
    errors is within error.  The error of a class is estimated from the tail
    of its Fourier spectrum beyond the edge of its grid (see the module
    docstring; it errs high).

    Warns (WrapAroundWarning) when the load on the edge of a class's
    periodic domain sums to more than error over the classes: the deposit
    re-enters at the other side, which the resolution does not cure (raise
    domX, domY).  Stops and warns (ResolutionLimitWarning) when the class
    to refine would exceed 2^max_N_log2 or the result max_memory_GB.

    Args:
        parameters: Parameters (not changed).
        met_data: MetData.
        min_load: the smallest total load (kg/m^2) whose contour must be
            resolved.
        error: acceptable error of the total load (kg/m^2); default
            min_load / 10.
        max_N_log2: largest resolution (log2) for any class.
        max_memory_GB: largest memory for the result.
        verbose: print the resolution chosen.

    Returns:
        (AshDisperseResult, LoadResolution)
    """
    if min_load <= 0:
        raise ValueError("min_load must be > 0")
    if error is None:
        error = 0.1 * min_load
    if error <= 0:
        raise ValueError("error must be > 0")

    p = copy_parameters(parameters)
    Ng = p.grains.bins
    if p.solver.grain_N_log2.size == 0:
        gN = np.full(Ng, max(p.solver.Nx_log2, p.solver.Ny_log2), dtype=np.int64)
    else:
        gN = np.minimum(p.solver.grain_N_log2, max(p.solver.Nx_log2, p.solver.Ny_log2))
    top = int(gN.max())
    p.solver.Nx_log2 = top
    p.solver.Ny_log2 = top
    p.solver.set_grain_N_log2(gN.astype(np.int64))

    steps = 0
    limited = False
    with warnings.catch_warnings():
        # the error estimate here replaces the edge test of solve
        warnings.simplefilter("ignore", GrainResolutionWarning)
        result = solve(p, met_data)
        while True:
            err, edge, peak = _class_estimates(result)
            if verbose:
                print(f"  grids 2^{gN.tolist()}: estimated load errors (kg/m^2) "
                      + ", ".join(f"{e:.2g}" for e in err))
            if err.sum() <= error:
                break
            g = int(np.argmax(err))
            new = int(gN[g]) + 1
            new_top = max(top, new)
            if new > max_N_log2 or _memory_GB(p, new_top) > max_memory_GB:
                why = (f"2^{new} > 2^{max_N_log2} (max_N_log2)" if new > max_N_log2 else
                       f"{_memory_GB(p, new_top):.1f} GB > max_memory_GB = {max_memory_GB:g}")
                warnings.warn(
                    f"grain class {g} needs more resolution than allowed ({why}); "
                    f"its estimated load error is {err[g]:.2g} kg/m^2 at 2^{gN[g]}, and the total "
                    f"{err.sum():.2g} kg/m^2 against error = {error:g} kg/m^2.  The result is "
                    f"that of the last resolution.",
                    ResolutionLimitWarning, stacklevel=2)
                limited = True
                break
            gN[g] = new
            top = new_top
            q = copy_parameters(p)
            q.solver.Nx_log2 = top
            q.solver.Ny_log2 = top
            q.solver.set_grain_N_log2(gN.astype(np.int64))
            result = refine(result, q, met_data)
            p = q
            steps += 1

    wraps = edge.sum() > error
    if wraps:
        lines = [f"  grain class {k}: {edge[k]:.2g} kg/m^2 (peak {peak[k]:.3g})"
                 for k in np.argsort(-edge, kind="stable") if edge[k] > 0.0]
        warnings.warn(
            f"The ground load on the edge of the periodic domains sums to {edge.sum():.2g} kg/m^2, "
            f"above error = {error:g} kg/m^2"
            + (f" (and above min_load = {min_load:g}: the contour itself is cut)" if edge.sum() >= min_load else "")
            + ": the deposit wraps around and re-enters at the other side.  Raise domX, domY.\n"
            + "\n".join(lines[:Ng]),
            WrapAroundWarning, stacklevel=2)

    info = LoadResolution(min_load=float(min_load), error=float(error), grain_N_log2=gN.copy(),
                          load_error=err, edge_load=edge, peak_load=peak,
                          resolved=bool(err.sum() <= error), wraps=bool(wraps), limited=limited,
                          steps=steps)
    if peak.sum() < min_load and verbose:
        print(f"Note: the total load nowhere reaches min_load = {min_load:g} kg/m^2 "
              f"(sum of the class peaks {peak.sum():.3g}).")
    if verbose:
        print(info)
    return result, info
