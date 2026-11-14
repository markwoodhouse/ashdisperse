"""Source profile in the vertical."""
import numpy as np
from numba import float64, int64, jit


@jit(float64[::1](float64[::1], int64, float64, float64, float64, float64, float64), nopython=True, cache=True,
     fastmath=True)
def Source_z_dimless(z, profile, Suzuki_k, lower, upper, H, top):
    """Source profile per unit z/H at dimensionless heights z (= z/H).

    Integrates to 1 over z/H for both profiles: the Suzuki profile is a
    density in xi = (z - lower)/(upper - lower), so it is scaled by
    dxi/d(z/H) = H/(upper - lower); the uniform profile is H/(upper - lower).
    Above top (m; upper, or the cut of an area of interest: interest_radius)
    it is zero: the profile is truncated there, not rescaled, so the mass
    above is dropped.
    """
    xi = (H*z-lower)/(upper-lower)
    scale = H / (upper - lower)

    if profile==0: # Suzuki profile
        k = Suzuki_k

        fz = scale * (k * k * (1 - xi) * np.exp(-k * (1 - xi)) / (1 - (1 + k) * np.exp(-k)))
    else: # Uniform profile
        fz = scale * np.ones_like(z)
    fz[xi>1] = 0
    fz[xi<0] = 0
    fz[H*z>top] = 0

    return fz
