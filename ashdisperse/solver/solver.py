import numpy as np
from numba import (boolean, complex128, float64, int64, njit,
                   parallel_chunksize, prange, set_parallel_chunksize)
from numba.types import Tuple

import ashdisperse.core.core as core
import ashdisperse.spectral.cheb as cheb
from ashdisperse.containers import ChebContainer_type, VelocityContainer_type
from ashdisperse.met.met import MetData_type
from ashdisperse.params import Parameters_type

# @njit(
#     Tuple((complex128[::1], complex128[:, ::1]))(
#         float64, float64, complex128[::1], Parameters_type, MetData_type
#     ),
#     cache=True,
#     parallel=False,
#     fastmath=True,
# )
# def ade_mode_rk_solve(kx, ky, fxy_ij, parameters, Met):

#     z = np.zeros((parameters.output.Nz), dtype=np.float64)
#     z = parameters.output.altitudes
#     z = z / parameters.source.PlumeHeight

#     conc_0_ft = np.zeros((parameters.grains.bins), dtype=np.complex128)
#     conc_z_ft = np.zeros((z.size, parameters.grains.bins), dtype=np.complex128)

#     for grain_i in range(parameters.grains.bins):
#         C = core.rkBVP(kx, ky, fxy_ij[grain_i], grain_i, parameters, Met)

#         conc_0_ft[grain_i] = C[-1]
#         conc_z_ft[:, grain_i] = C[::-1]

#     return conc_0_ft, conc_z_ft


@njit(complex128(complex128[::1], float64), cache=True)
def _cheb_val(c, x):
    """Clenshaw evaluation of a complex Chebyshev series at x."""
    b1 = 0.0 + 0.0j
    b2 = 0.0 + 0.0j
    for k in range(c.size - 1, 0, -1):
        b0 = 2.0 * x * b1 - b2 + c[k]
        b2 = b1
        b1 = b0
    return x * b1 - b2 + c[0]


# Minimum element resolution: with fewer points the chop test can accept
# series that are not yet resolved (seen as ~1e-6 errors in testing).
_ELEMENT_MIN_N = 64


@njit(
    Tuple((complex128, complex128[::1], int64, int64))(
        int64, float64, float64, complex128,
        ChebContainer_type, Parameters_type, VelocityContainer_type,
        int64, int64,
    ),
    cache=True,
)
def _mode_solve_elements(grain_i, kx, ky, fxy_ij, cheby, parameters, vel, k_lower, k_upper):
    """Solve one Fourier mode with a spectral-element lower domain."""
    z = parameters.output.altitudes / parameters.source.PlumeHeight
    Nlow = 0
    for iz in range(z.size):
        if z[iz] <= 1:
            Nlow += 1
    conc_z_ft = np.zeros(z.size, dtype=np.complex128)

    l2_c, k_up = core.UpperODE_from(kx, ky, grain_i, cheby, parameters, vel, k_upper)
    ell = vel.ell[grain_i]
    upper_flux = (2.0 / ell) * cheb.cheb_dif_m1(l2_c)

    k0 = cheby.N.size - 1
    for k in range(cheby.N.size):
        if cheby.N[k] >= _ELEMENT_MIN_N:
            k0 = k
            break
    if k_lower > k0:
        k0 = k_lower

    comb, sizes, Vv, k_lo = core.LowerElements(
        kx, ky, fxy_ij, grain_i, cheby, parameters, vel, k0, upper_flux
    )
    E = vel.n_el[grain_i]

    conc_0_ft = cheb.cheb_val_m1(np.ascontiguousarray(comb[0, : sizes[0]]))
    for iz in range(Nlow):
        e = 0
        while e < E - 1 and z[iz] > vel.bps[grain_i, e + 1]:
            e += 1
        za = vel.bps[grain_i, e]
        zb = vel.bps[grain_i, e + 1]
        xe = 2.0 * (z[iz] - za) / (zb - za) - 1.0
        conc_z_ft[iz] = _cheb_val(np.ascontiguousarray(comb[e, : sizes[e]]), xe)
    for iz in range(z.size - Nlow):
        l2_v = 0.0 + 0.0j
        for n in range(l2_c.size):
            l2_v += vel.Cheb_upper[grain_i, iz, n] * l2_c[n]
        conc_z_ft[Nlow + iz] = Vv[E - 1] * l2_v

    return conc_0_ft, conc_z_ft, k_lo, k_up


@njit(
    Tuple((complex128, complex128[::1], int64, int64))(
        int64,
        float64,
        float64,
        complex128,
        ChebContainer_type,
        Parameters_type,
        VelocityContainer_type,
        int64,
        int64,
    ),
    cache=True,
    parallel=False,
    fastmath=False,
)
def ade_mode_solve_grain_from(grain_i, kx, ky, fxy_ij, ChebContainer, parameters, VelocityContainer, k_lower, k_upper):
    """Solve one Fourier mode, starting the Chebyshev ladders at the given
    levels.  Returns surface value, profile, and the levels used."""

    if VelocityContainer.n_el[grain_i] > 1:
        return _mode_solve_elements(
            grain_i, kx, ky, fxy_ij, ChebContainer, parameters, VelocityContainer, k_lower, k_upper
        )

    z = np.zeros((parameters.output.Nz), dtype=np.float64)
    z = parameters.output.altitudes
    z = z / parameters.source.PlumeHeight
    Nlow = z[z <= 1].size

    conc_0_ft = np.complex128(0.0)
    conc_z_ft = np.zeros((z.size), dtype=np.complex128)

    #Lower domain.
    # Solve for:
    #   inhomogeneous part (called p1) with bcs p1'(-1) = 0, p1(1) = 1
    #   homogeneous part (called r1) with bcs r1'(-1) = 1, r1(1) = 1
    #   note, other homogeneous part (called l1) with bcs l1'(-1) = 0, l1(1) = 0 has trivial solution l1==0
    #   with _c for coefficients, _v for values)
    
    p1_c, r1_c, k_lo = core.LowerODE_from(
        kx,
        ky,
        fxy_ij,
        grain_i,
        ChebContainer,
        parameters,
        VelocityContainer,
        k_lower,
    )

    # Lower domain solution:
    # Evaluate derivative of particular solution and homogeneous solutions at x=1
    # for matching to upper domain
    dp1_p1 = cheb.cheb_dif_p1(p1_c)
    dr1_p1 = cheb.cheb_dif_p1(r1_c)

    # Lower domain solution:
    # Evaluate particular solution and homogeneous solutions at x=-1
    # for surface value
    p1_m1 = cheb.cheb_val_m1(p1_c)
    r1_m1 = cheb.cheb_val_m1(r1_c)
    
    # Upper domain.
    #     Solve for:
    #       inhomogeneous part (called p2) with null boundary conditions
    #       homogeneous part (called r2) with bcs r2(1) = 1, r2(-1) = 0
    #       with _c for coefficients, _v for values)
    l2_c, k_up = core.UpperODE_from(
        kx, ky, grain_i, ChebContainer, parameters, VelocityContainer, k_upper
    )

    # Upper domain solution:
    # Evaluate derivative of homogeneous solutions at x=-1
    # for matching to lower domain
    dl2_m1 = cheb.cheb_dif_m1(l2_c)

    # Flux continuity at z = H.  d/dz = 2 d/dx below and (2/ell) d/dx above.
    ell = VelocityContainer.ell[grain_i]
    a = dp1_p1 / (dl2_m1 / ell - dr1_p1)

    # Evaluate the series at the output altitudes directly from the stored
    # Chebyshev matrices (no per-mode zero-padded copies).
    T_low = parameters.output.Cheb_lower
    for iz in range(Nlow):
        p1_v = 0.0 + 0.0j
        for n in range(p1_c.size):
            p1_v += T_low[iz, n] * p1_c[n]
        r1_v = 0.0 + 0.0j
        for n in range(r1_c.size):
            r1_v += T_low[iz, n] * r1_c[n]
        conc_z_ft[iz] = p1_v + a * r1_v

    for iz in range(z.size - Nlow):
        l2_v = 0.0 + 0.0j
        for n in range(l2_c.size):
            l2_v += VelocityContainer.Cheb_upper[grain_i, iz, n] * l2_c[n]
        conc_z_ft[Nlow + iz] = a * l2_v

    conc_0_ft = p1_m1 + a*r1_m1 # Evaluate lower solution on Z=0 <=> x=-1

    return conc_0_ft, conc_z_ft, k_lo, k_up


@njit(
    Tuple((complex128, complex128[::1]))(
        int64, float64, float64, complex128,
        ChebContainer_type, Parameters_type, VelocityContainer_type,
    ),
    cache=True,
)
def ade_mode_solve_grain(grain_i, kx, ky, fxy_ij, ChebContainer, parameters, VelocityContainer):
    """Solve one Fourier mode with the full Chebyshev ladder."""
    c0, cz, _, _ = ade_mode_solve_grain_from(
        grain_i, kx, ky, fxy_ij, ChebContainer, parameters, VelocityContainer, 0, 0
    )
    return c0, cz


@njit(int64(int64[:, :, ::1], int64, int64, int64, int64), cache=True)
def _start_level(lev, j, i, k, Ny):
    """Starting Chebyshev level for interior mode (j, i): the lowest level
    that the neighbouring axis modes (same ky on kx = 0, same kx on the
    ky = 0 / ky = -1 rows) needed.  The axis modes are solved first, so the
    choice is deterministic."""
    s = lev[j, 0, k]
    if lev[0, i, k] < s:
        s = lev[0, i, k]
    if lev[Ny - 1, i, k] < s:
        s = lev[Ny - 1, i, k]
    return s


@njit(
    Tuple((int64[::1], int64[::1]))(Parameters_type, int64),
    cache=True,
)
def _grain_caps(params, Ng):
    """Largest mode indices solved for each grain class.

    A grain with resolution Ng_x x Ng_y (params.solver.grain_Nx/grain_Ny,
    the global grid unless solver.grain_N_log2 is set) keeps kx index
    i <= Ng_x / 2 and ky pair index j <= Ng_y / 2 - 1, i.e. the rows
    0 .. Ng_y/2 - 1 and Ny - Ng_y/2 .. Ny - 1: exactly the modes of an
    Ng_x x Ng_y grid.  Each mode is an independent vertical solve with an
    exact source coefficient, so this equals solving the grain on its own
    grid and interpolating it to the global grid by zero-padding, except in
    the Nyquist column i = Ng_x / 2, which the grain's own grid solves at
    kx = -Ng_x/2 (grid_freq) and the global grid at +Ng_x/2.
    """
    capX = np.empty(Ng, dtype=np.int64)
    capY = np.empty(Ng, dtype=np.int64)
    for k in range(Ng):
        capX[k] = params.solver.grain_Nx(k) // 2
        capY[k] = params.solver.grain_Ny(k) // 2 - 1
    return capX, capY


@njit(
    Tuple((int64[::1], int64[::1], int64[::1]))(int64, int64),
    cache=True,
)
def _axis_modes(Nx, Ny):
    """Fourier modes on the kx = 0 and ky = 0 axes of the rfft layout.

    Returns (i, j, line) with line = 0 for the i = 0 column (all j) and
    line = 1 for the j = 0 and j = Ny - 1 rows (i >= 1).  These rows are the
    two members of the j = 0 pair (j, Ny - 1 - j) used in the interior loop.
    """
    half_Nx = Nx // 2
    n = Ny + 2 * half_Nx
    ii = np.empty(n, dtype=np.int64)
    jj = np.empty(n, dtype=np.int64)
    line = np.empty(n, dtype=np.int64)
    m = 0
    for j in range(Ny):
        ii[m] = 0
        jj[m] = j
        line[m] = 0
        m += 1
    for i in range(1, half_Nx + 1):
        ii[m] = i
        jj[m] = 0
        line[m] = 1
        m += 1
        ii[m] = i
        jj[m] = Ny - 1
        line[m] = 1
        m += 1
    return ii, jj, line


@njit(cache=True)
def _shell_modes(s, capX, capY, g, li, lj, lg, n):
    """Append the interior modes of shell s, max(i, j) = s, of grain class g
    to (li, lj, lg)[:n]: kx index i = 1 .. capX and pair index j = 1 .. capY
    (rows j and Ny - 1 - j).  Returns the new length."""
    if s <= capX:
        for j in range(1, min(s, capY) + 1):
            li[n] = s
            lj[n] = j
            lg[n] = g
            n += 1
    if s <= capY:
        for i in range(1, min(s - 1, capX) + 1):
            li[n] = i
            lj[n] = s
            lg[n] = g
            n += 1
    return n


@njit(cache=True)
def _shell_max(c, s, capX, capY, Ny):
    """Largest |C0| on shell s (max(i, j) = s, pair index j), axis modes
    included, of one grain class's coefficients c[j, i]."""
    m = 0.0
    if s <= capX:
        for j in range(0, min(s, capY) + 1):
            m = max(m, abs(c[j, s]), abs(c[Ny - 1 - j, s]))
    if s <= capY:
        for i in range(0, min(s - 1, capX) + 1):
            m = max(m, abs(c[s, i]), abs(c[Ny - 1 - s, i]))
    return m


@njit(cache=True)
def _shell_setup(capX, capY, Nx, Ny):
    """Largest shell per grain class and the initial stopping state."""
    Ng = capX.size
    nI = Nx // 2
    nJ = (Ny + 1) // 2 - 1
    smax = np.empty(Ng, dtype=np.int64)
    for k in range(Ng):
        smax[k] = max(min(capX[k], nI), min(capY[k], nJ))
    active = smax >= 1
    run = np.zeros(Ng, dtype=np.int64)
    return smax, active, run


@njit(cache=True)
def _shell_update(conc_0_fft, s, capX, capY, smax, active, run, fft_tol, window, Nx, Ny):
    """Fourier truncation after shell s: a grain class stops after window
    consecutive shells whose largest |C0| is below fft_tol.  Testing whole
    shells, rather than stopping at the first small axis mode, keeps spectra
    elongated off the axes (a plume at an angle to the grid) and spectra
    that oscillate (same rule as the Fortran shell_stops)."""
    nI = Nx // 2
    nJ = (Ny + 1) // 2 - 1
    for k in range(active.size):
        if not active[k]:
            continue
        if s > smax[k]:
            active[k] = False
            continue
        m = _shell_max(conc_0_fft[:, :, k], s, min(capX[k], nI), min(capY[k], nJ), Ny)
        if m < fft_tol:
            run[k] += 1
        else:
            run[k] = 0
        if run[k] >= window or s >= smax[k]:
            active[k] = False


@njit(
    Tuple((complex128[:, :, ::1], complex128[:, :, :, ::1], boolean[:, :, ::1]))(
        float64[::1],
        float64[::1],
        complex128[:, :, ::1],
        ChebContainer_type,
        Parameters_type,
        VelocityContainer_type,
    ),
    parallel=True,
    cache=True,
    fastmath=False,
)
def ade_ft_system(kx, ky, fxy_f, cheby, params, velocities):
    """Solve every retained Fourier mode for every grain class.

    Two passes make the result independent of thread scheduling:
      1. modes on the kx = 0 and ky = 0 axes (in parallel), which give the
         start levels of the interior modes;
      2. interior modes shell by shell, max(i, j) = s (each shell in
         parallel), until fft_window consecutive shells have every |C0|
         below fft_tol (per grain).

    Returns the ground and level coefficients and a mask (Ny, Nx/2+1, Ng)
    of modes whose vertical solve did not converge at the largest
    Chebyshev N.
    """
    Nx = kx.size
    Ny = ky.size

    Ng = params.grains.bins
    Nz = params.output.Nz

    fft_tol = params.solver.fft_tol

    conc_0_fft = np.zeros((Ny, Nx//2+1, Ng), dtype=np.complex128)
    conc_z_fft = np.zeros(
        (Ny, Nx//2+1, Nz, Ng), dtype=np.complex128
    )

    # Pass 1: axis modes
    # unconv[j, i, k]: the vertical solve of this mode did not converge at
    # the largest Chebyshev N (the ladder level returned is then N.size)
    nlev = cheby.N.size
    unconv = np.zeros((Ny, Nx // 2 + 1, Ng), dtype=np.bool_)
    lev_lo = np.zeros((Ny, Nx // 2 + 1, Ng), dtype=np.int64)
    lev_up = np.zeros((Ny, Nx // 2 + 1, Ng), dtype=np.int64)
    capX, capY = _grain_caps(params, Ng)
    ai, aj, _ = _axis_modes(Nx, Ny)
    NA = ai.size * Ng
    for idx in prange(NA):
        m = idx // Ng
        k = Ng - 1 - (idx % Ng)
        i = ai[m]
        j = aj[m]
        if (i > capX[k]) or (capY[k] < j < Ny - 1 - capY[k]):
            continue  # beyond this grain's resolution
        c0, cz, klo, kup = ade_mode_solve_grain_from(
            k, kx[i], ky[j], fxy_f[j, i, k], cheby, params, velocities, 0, 0
        )
        conc_0_fft[j, i, k] = c0
        conc_z_fft[j, i, :, k] = cz
        lev_lo[j, i, k] = klo
        lev_up[j, i, k] = kup
        unconv[j, i, k] = (klo >= nlev) or (kup >= nlev)

    # Pass 2: interior modes, in pairs (j, Ny - 1 - j) for j >= 1, shell by
    # shell (max(i, j) = s) until fft_window shells are below fft_tol
    half_Ny = (Ny + 1) // 2
    nI = Nx // 2
    nJ = half_Ny - 1
    window = params.solver.fft_window
    smax, active, run = _shell_setup(capX, capY, Nx, Ny)
    li = np.empty(max(1, nI * nJ * Ng), dtype=np.int64)
    lj = np.empty_like(li)
    lg = np.empty_like(li)
    s = 0
    while active.any():
        s += 1
        n = 0
        for k in range(Ng):
            if active[k] and s <= smax[k]:
                n = _shell_modes(s, min(capX[k], nI), min(capY[k], nJ), k, li, lj, lg, n)
        for idx in prange(n):
            i = li[idx]
            j = lj[idx]
            k = lg[idx]
            j_upper = Ny - j - 1

            c0, cz, klo, kup = ade_mode_solve_grain_from(
                k, kx[i], ky[j], fxy_f[j, i, k], cheby, params, velocities,
                _start_level(lev_lo, j, i, k, Ny), _start_level(lev_up, j, i, k, Ny),
            )
            conc_0_fft[j, i, k] = c0
            conc_z_fft[j, i, :, k] = cz
            unconv[j, i, k] = (klo >= nlev) or (kup >= nlev)

            if j_upper != j:
                c0, cz, klo, kup = ade_mode_solve_grain_from(
                    k, kx[i], ky[j_upper], fxy_f[j_upper, i, k], cheby, params, velocities,
                    _start_level(lev_lo, j_upper, i, k, Ny), _start_level(lev_up, j_upper, i, k, Ny),
                )
                conc_0_fft[j_upper, i, k] = c0
                conc_z_fft[j_upper, i, :, k] = cz
                unconv[j_upper, i, k] = (klo >= nlev) or (kup >= nlev)
        _shell_update(conc_0_fft, s, capX, capY, smax, active, run, fft_tol, window, Nx, Ny)

    return conc_0_fft, conc_z_fft, unconv


@njit(
    Tuple((complex128[:, :, ::1], complex128[:, :, :, ::1], boolean[:, :, ::1]))(
        complex128[:, :, ::1],
        complex128[:, :, :, ::1],
        boolean[:, :, ::1],
        float64[::1],
        float64[::1],
        complex128[:, :, ::1],
        ChebContainer_type,
        Parameters_type,
        VelocityContainer_type,
        boolean,
    ),
    parallel=True,
    cache=True,
    fastmath=False,
)
def ade_ft_refine(conc_0_fft_old, conc_z_fft_old, unconv_old, kx, ky, fxy_f, cheby, params, velocities, full=False):
    """Solve on a finer Fourier grid, reusing modes from a previous solution.

    Same two-pass structure as ade_ft_system.  Axis modes are always
    recomputed; an interior mode (and its unconverged flag, from
    unconv_old) is copied from the old solution when it
    exists there and |C0| >= fft_tol (unless full=True), otherwise solved.
    (The former moving-window predictor shared state between threads and
    has been removed.)
    """
    Ny_old = conc_0_fft_old.shape[0]
    half_Nx_old = conc_0_fft_old.shape[1] - 1
    half_Ny_old = Ny_old // 2

    Nx = kx.size
    Ny = ky.size
    half_Nx = Nx // 2
    half_Ny = (Ny + 1) // 2
    Ng = params.grains.bins
    Nz = params.output.Nz
    fft_tol = params.solver.fft_tol

    conc_0_fft = np.zeros((Ny, half_Nx+1, Ng), dtype=np.complex128)
    conc_z_fft = np.zeros((Ny, half_Nx+1, Nz, Ng), dtype=np.complex128)

    # unconv[j, i, k]: the vertical solve of this mode did not converge at
    # the largest Chebyshev N (the ladder level returned is then N.size)
    nlev = cheby.N.size
    unconv = np.zeros((Ny, Nx // 2 + 1, Ng), dtype=np.bool_)
    lev_lo = np.zeros((Ny, Nx // 2 + 1, Ng), dtype=np.int64)
    lev_up = np.zeros((Ny, Nx // 2 + 1, Ng), dtype=np.int64)
    capX, capY = _grain_caps(params, Ng)
    ai, aj, _ = _axis_modes(Nx, Ny)
    NA = ai.size * Ng
    for idx in prange(NA):
        m = idx // Ng
        k = Ng - 1 - (idx % Ng)
        i = ai[m]
        j = aj[m]
        if (i > capX[k]) or (capY[k] < j < Ny - 1 - capY[k]):
            continue  # beyond this grain's resolution
        c0, cz, klo, kup = ade_mode_solve_grain_from(
            k, kx[i], ky[j], fxy_f[j, i, k], cheby, params, velocities, 0, 0
        )
        conc_0_fft[j, i, k] = c0
        conc_z_fft[j, i, :, k] = cz
        lev_lo[j, i, k] = klo
        lev_up[j, i, k] = kup
        unconv[j, i, k] = (klo >= nlev) or (kup >= nlev)

    # interior modes shell by shell, as in ade_ft_system
    nI = half_Nx
    nJ = half_Ny - 1
    window = params.solver.fft_window
    smax, active, run = _shell_setup(capX, capY, Nx, Ny)
    li = np.empty(max(1, nI * nJ * Ng), dtype=np.int64)
    lj = np.empty_like(li)
    lg = np.empty_like(li)
    s = 0
    while active.any():
        s += 1
        n = 0
        for k in range(Ng):
            if active[k] and s <= smax[k]:
                n = _shell_modes(s, min(capX[k], nI), min(capY[k], nJ), k, li, lj, lg, n)
        for idx in prange(n):
            i = li[idx]
            j = lj[idx]
            k = lg[idx]
            j_upper = Ny - j - 1
            j_upper_old = Ny_old - j - 1

            use_old = False
            if (not full) and (i < half_Nx_old) and (j < half_Ny_old):
                if np.abs(conc_0_fft_old[j, i, k]) >= fft_tol:
                    use_old = True

            if use_old:
                conc_0_fft[j, i, k] = conc_0_fft_old[j, i, k]
                conc_z_fft[j, i, :, k] = conc_z_fft_old[j, i, :, k]
                unconv[j, i, k] = unconv_old[j, i, k]
                if j_upper != j:
                    conc_0_fft[j_upper, i, k] = conc_0_fft_old[j_upper_old, i, k]
                    conc_z_fft[j_upper, i, :, k] = conc_z_fft_old[j_upper_old, i, :, k]
                    unconv[j_upper, i, k] = unconv_old[j_upper_old, i, k]
            else:
                c0, cz, klo, kup = ade_mode_solve_grain_from(
                    k, kx[i], ky[j], fxy_f[j, i, k], cheby, params, velocities,
                    _start_level(lev_lo, j, i, k, Ny), _start_level(lev_up, j, i, k, Ny),
                )
                conc_0_fft[j, i, k] = c0
                conc_z_fft[j, i, :, k] = cz
                unconv[j, i, k] = (klo >= nlev) or (kup >= nlev)
                if j_upper != j:
                    c0, cz, klo, kup = ade_mode_solve_grain_from(
                        k, kx[i], ky[j_upper], fxy_f[j_upper, i, k], cheby, params, velocities,
                        _start_level(lev_lo, j_upper, i, k, Ny), _start_level(lev_up, j_upper, i, k, Ny),
                    )
                    conc_0_fft[j_upper, i, k] = c0
                    conc_z_fft[j_upper, i, :, k] = cz
                    unconv[j_upper, i, k] = (klo >= nlev) or (kup >= nlev)
        _shell_update(conc_0_fft, s, capX, capY, smax, active, run, fft_tol, window, Nx, Ny)

    return conc_0_fft, conc_z_fft, unconv

# @njit(
#     Tuple((complex128[:, :, ::1], complex128[:, :, :, ::1]))(
#         float64[::1],
#         float64[::1],
#         complex128[:, :, ::1],
#         Parameters_type,
#         MetData_type,
#     ),
#     parallel=True,
#     cache=True,
#     fastmath=True,
# )
# def ade_ft_system_rk(kx, ky, fxy_f, params, Met):

#     Nx = kx.size
#     Ny = ky.size

#     conc_0_fft = np.zeros((Ny, Nx, params.grains.bins), dtype=np.complex128)
#     conc_z_fft = np.zeros(
#         (Ny, Nx, params.output.Nz, params.grains.bins), dtype=np.complex128
#     )

#     # do kx = ky = 0:
#     conc_0_mode_fft, conc_z_mode_fft = ade_mode_rk_solve(
#         0.0, 0.0, fxy_f[0, 0, :], params, Met
#     )
#     conc_0_fft[0, 0, :] = conc_0_mode_fft
#     conc_z_fft[0, 0, :, :] = conc_z_mode_fft

#     # do kx = 0, ky = 1 ... Ny/2-1, -Ny/2
#     # and we get kx = 0, ky = -Ny/2+1, ... , -1 for free by conjugation
#     for j in prange(1, Ny // 2 + 1):

#         conc_0_mode_fft, conc_z_mode_fft = ade_mode_rk_solve(
#             0.0, ky[j], fxy_f[j, 0, :], params, Met
#         )

#         conc_0_fft[j, 0, :] = conc_0_mode_fft
#         conc_0_fft[Ny - j, 0, :] = np.conj(conc_0_mode_fft)

#         conc_z_fft[j, 0, :, :] = conc_z_mode_fft
#         conc_z_fft[Ny - j, 0, :, :] = np.conj(conc_z_mode_fft)

#     # do ky = 0, kx = 1 ... Nx/2-1, -Nx/2
#     # and we get ky = 0, kx = -Nx/2+1, ... , -1 for free by conjugation
#     for i in prange(1, Nx // 2 + 1):

#         conc_0_mode_fft, conc_z_mode_fft = ade_mode_rk_solve(
#             kx[i], 0.0, fxy_f[0, i, :], params, Met
#         )

#         conc_0_fft[0, i, :] = conc_0_mode_fft
#         conc_0_fft[0, Nx - i, :] = np.conj(conc_0_mode_fft)

#         conc_z_fft[0, i, :, :] = conc_z_mode_fft
#         conc_z_fft[0, Nx - i, :, :] = np.conj(conc_z_mode_fft)

#     # Do first quadrant, kx = 1 ... Nx/2-1, ky = 1 .. Ny/2-1
#     # and get the 4th quadrant for free by conjugation.
#     # Also do second quadrant, kx = -Nx/2+1 ... -1, ky = 1 .. Ny/2-1
#     # and get the third quadrant for free by conjugation.
#     for i in prange(1, Nx // 2):
#         for j in range(1, Ny // 2):

#             conc_0_mode_fft, conc_z_mode_fft = ade_mode_rk_solve(
#                 kx[i], ky[j], fxy_f[j, i, :], params, Met
#             )
#             conc_0_fft[j, i, :] = conc_0_mode_fft
#             conc_z_fft[j, i, :, :] = conc_z_mode_fft

#             conc_0_mode_fft, conc_z_mode_fft = ade_mode_rk_solve(
#                 kx[Nx - i], ky[j], fxy_f[j, Nx - i, :], params, Met
#             )
#             conc_0_fft[j, Nx - i, :] = conc_0_mode_fft
#             conc_z_fft[j, Nx - i, :, :] = conc_z_mode_fft

#             conc_0_fft[Ny - j, Nx - i, :] = np.conj(conc_0_fft[j, i, :])
#             conc_0_fft[Ny - j, i, :] = np.conj(conc_0_fft[j, Nx - i, :])

#             conc_z_fft[Ny - j, Nx - i, :, :] = np.conj(conc_z_fft[j, i, :, :])
#             conc_z_fft[Ny - j, i, :, :] = np.conj(conc_z_fft[j, Nx - i, :, :])

#     return conc_0_fft, conc_z_fft
#     return conc_0_fft, conc_z_fft
