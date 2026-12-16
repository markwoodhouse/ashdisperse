"""Grain classes of a continuous grain size distribution: bins of equal width
in phi = -log2(d), where d is the diameter in mm."""
from math import ceil, isfinite

import numpy as np

from .emission_params import EmissionParameters
from .grain_params import GrainParameters


def set_grain_distribution(params, distribution, phi_min, phi_max, spacing=0.25, density=2000.0):
    """Replace the grain classes of params with those of a continuous grain
    size distribution, in bins of equal width in phi = -log2(d), where d is
    the diameter (in mm).

    A class has the diameter at the middle of its bin and the bin's fraction
    of the mass between phi_min and phi_max: the proportions sum to one, so
    mass outside the range is not left out but shared among the classes.
    Bins without mass are dropped.

    The solve time is proportional to the number of classes.  If the
    bins are too wide, each class leaves a separate lobe in the deposit.  The
    default spacing, 1/4, suits most cases; narrower sources need narrower
    bins.

    Args:
        params (Parameters): changed in place.  Its emission profile is
            given to every class, so its present classes must share one.  The
            solver's per-class grids and domains (grain_N_log2,
            grain_dom_log2) are cleared.
        distribution: the mass per unit phi, a function of an array of phi
            (it need not be normalised), or (mean, standard deviation) in
            phi of a lognormal distribution of diameters.
        phi_min, phi_max (float): the range, coarsest to finest.
        spacing (float): the largest width of a bin in phi.
        density: the grain density (kg/m^3), a number or a function of an
            array of phi.

    Returns:
        The phi of each class (array).
    """
    if not (isfinite(phi_min) and isfinite(phi_max) and phi_max > phi_min):
        raise ValueError("set_grain_distribution: phi_min must be less than phi_max")
    if not spacing > 0:
        raise ValueError("set_grain_distribution: spacing must be positive")
    e = params.emission
    profiles = set(zip(e.lower, e.upper, e.profile, e.Suzuki_k))
    if len(profiles) != 1:
        raise ValueError("set_grain_distribution: the parameters need one emission profile, "
                         f"shared by every grain class (found {len(profiles)})")
    if not callable(distribution):
        mean, sd = distribution
        if not sd > 0:
            raise ValueError("set_grain_distribution: the standard deviation must be positive")

        def distribution(phi):
            return np.exp(-0.5 * ((phi - mean) / sd) ** 2)

    n = ceil((phi_max - phi_min) / spacing - 1e-9)
    h = (phi_max - phi_min) / n
    phi = phi_min + h * (np.arange(n) + 0.5)
    # the mass of each bin, by Gauss-Legendre quadrature
    x, w = np.polynomial.legendre.leggauss(16)
    points = phi[:, None] + 0.5 * h * x
    f = np.broadcast_to(np.asarray(distribution(points.ravel()), dtype=np.float64),
                        (points.size,)).reshape(points.shape)
    if not np.all(np.isfinite(f)) or np.any(f < 0):
        raise ValueError("set_grain_distribution: the distribution must be finite and not negative")
    mass = f @ w
    if not mass.sum() > 0:
        raise ValueError("set_grain_distribution: the distribution has no mass between phi_min and phi_max")
    proportion = mass / mass.sum()
    keep = proportion > 0
    phi, proportion = phi[keep], proportion[keep]
    rho = np.broadcast_to(np.asarray(density(phi) if callable(density) else density,
                                     dtype=np.float64), phi.shape)
    if not np.all(rho > 0):
        raise ValueError("set_grain_distribution: the density must be positive")

    grains = GrainParameters()
    grains.from_lists(1e-3 * 2.0 ** -phi, rho, proportion)
    emission = EmissionParameters()
    emission.from_lists(*([v] * phi.size for v in profiles.pop()))
    params.grains = grains
    params.emission = emission
    none = np.zeros(0, dtype=np.int64)
    params.solver.set_grain_N_log2(none)
    params.solver.set_grain_dom_log2(none)
    return phi
