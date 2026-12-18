import numpy as np


def source_xy_dimless(x, y, p):
    """Horizontal source distribution and its Fourier coefficients.

    The source is a Gaussian of radius R (f = 9/(2 pi) exp(-9 r^2 / (2 R^2))
    in model units).  Its Fourier coefficients (source_fourier) are
    evaluated exactly.

    Returns:
        fxy: the source sampled on the grid, shape (Ny, Nx, bins), x along
             axis 1 (for inspection; the solver uses only fxy_f)
        fxy_f: Fourier coefficients, shape (Ny, Nx, bins), [j, i] <-> (ky_j, kx_i)
    """
    xx, yy = np.meshgrid(x, y)  # xx varies along axis 1
    fxy = np.zeros((len(y), len(x), p.grains.bins), dtype=np.float64)
    for j in range(p.grains.bins):
        ax, ay = _widths(p, j)
        fxy[:, :, j] = 9.0 / (2.0 * np.pi) * np.exp(-ax * xx**2 - ay * yy**2)
    return fxy, source_fourier(len(x), len(y), p)


def _widths(p, j):
    """ax, ay of grain class j: the source is exp(-ax x^2 - ay y^2) in the
    model coordinates x, y in [-pi, pi) (physical Lx * xScale * x / pi)."""
    R2 = p.source.radius**2
    sx = p.model.Lx[j] * p.model.xScale[j] / np.pi
    sy = p.model.Ly[j] * p.model.yScale[j] / np.pi
    return 4.5 * sx**2 / R2, 4.5 * sy**2 / R2


def source_fourier(Nx: int, Ny: int, p) -> np.ndarray:
    """The Fourier coefficients of the horizontal source on an Nx x Ny grid,
    shape (Ny, Nx, bins), [j, i] <-> (ky_j, kx_i): evaluated exactly,

        F(kx, ky) = (-1)^(kx+ky) A exp(-kx^2 / (4 ax) - ky^2 / (4 ay)),

    with ax = 4.5 (Lx xScale / pi)^2 / R^2 (similarly ay), A = 9/(2 sqrt(ax ay)),
    and the factor (-1)^(kx+ky) from the grid starting at -pi.  This replaces
    the FFT of the sampled Gaussian, which was wrong whenever the source is
    narrower than a grid cell (the total mass then scaled with the cell area;
    fine ash domains span thousands of km, the source a few km), and which
    had x along axis 0 although the solver reads axis 0 as y.  Periodic
    images of the source are neglected (the source is far smaller than the
    domain).
    """
    kx = np.fft.fftfreq(Nx, 1.0 / Nx)
    ky = np.fft.fftfreq(Ny, 1.0 / Ny)
    phase = np.outer((-1.0) ** np.abs(ky), (-1.0) ** np.abs(kx))
    fxy_f = np.zeros((Ny, Nx, p.grains.bins), dtype=np.complex128)
    for j in range(p.grains.bins):
        ax, ay = _widths(p, j)
        amp = 9.0 / (2.0 * np.sqrt(ax * ay))
        fxy_f[:, :, j] = phase * amp * np.exp(
            -(kx[None, :] ** 2) / (4.0 * ax) - (ky[:, None] ** 2) / (4.0 * ay)
        )
    return fxy_f
