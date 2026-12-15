import numpy as np
from numba import (complex128, float64, get_thread_id, int64, njit,
                   prange)
from numba.types import Tuple

import ashdisperse.core.core as core
import ashdisperse.spectral.cheb as cheb
from ashdisperse.containers import ChebContainer_type, VelocityContainer_type
from ashdisperse.core.banded import band_work, banded_batch
from ashdisperse.params import Parameters_type
from ashdisperse.spectral.simd import LANES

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


@njit(
    Tuple((complex128, complex128[::1], int64, int64))(
        int64, float64, float64, complex128,
        ChebContainer_type, Parameters_type, VelocityContainer_type,
        int64, int64,
    ),
    cache=True,
)
def ade_mode_solve_grain_from(grain_i, kx, ky, fxy_ij, cheby, parameters, vel, k_lower, k_upper):
    """Solve one Fourier mode for one grain class on the elements of its
    column (core.LowerElements), with the decay condition at the top of the
    column (core.top_decay), starting the Chebyshev ladder at level
    k_lower.  Returns the ground value, the profile at the output altitudes
    and the levels used (k_upper is not used, and the second level is the
    first: there is no separate upper domain)."""
    z = parameters.output.altitudes / parameters.source.PlumeHeight
    conc_z_ft = np.zeros(z.size, dtype=np.complex128)

    upper_flux = core.top_decay(kx, ky, grain_i, parameters, vel)

    # lower elements start at N = 2^element_floor_log2() (SolverParameters)
    n_floor = 2 ** parameters.solver.element_floor_log2()
    k0 = cheby.N.size - 1
    for k in range(cheby.N.size):
        if cheby.N[k] >= n_floor:
            k0 = k
            break
    if k_lower > k0:
        k0 = k_lower

    comb, sizes, Vv, k_lo = core.LowerElements(
        kx, ky, fxy_ij, grain_i, cheby, parameters, vel, k0, upper_flux
    )
    E = vel.n_el[grain_i] + vel.nup[grain_i]
    z_m = vel.bps[grain_i, E]  # the top of the column

    conc_0_ft = cheb.cheb_val_m1(np.ascontiguousarray(comb[0, : sizes[0]]))
    for iz in range(z.size):
        if z[iz] > z_m:
            # above the column: the exact solution of the frozen layer
            conc_z_ft[iz] = Vv[E - 1] * np.exp(upper_flux * (z[iz] - z_m))
            continue
        e = 0
        while e < E - 1 and z[iz] > vel.bps[grain_i, e + 1]:
            e += 1
        za = vel.bps[grain_i, e]
        zb = vel.bps[grain_i, e + 1]
        xe = 2.0 * (z[iz] - za) / (zb - za) - 1.0
        conc_z_ft[iz] = _cheb_val(np.ascontiguousarray(comb[e, : sizes[e]]), xe)

    return conc_0_ft, conc_z_ft, k_lo, k_lo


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
    consecutive shells whose largest |C0| is below fft_tol[k] (fft_tol times
    the class's mean mode |C0(0, 0)|, its largest coefficient).  Testing whole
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
        if m < fft_tol[k]:
            run[k] += 1
        else:
            run[k] = 0
        if run[k] >= window or s >= smax[k]:
            active[k] = False


# compiled at the first call, not on import: compiling a parallel function
# starts numba's threads, which fixes the threading layer
@njit(parallel=True, cache=True, fastmath=False)
def ade_ft_refine(conc_0_fft_old, conc_z_fft_old, unconv_old, kx, ky, fxy_f, cheby, params, velocities, full=False):
    """Solve every retained Fourier mode for every grain class, reusing
    modes from a previous solution on a coarser Fourier grid.

    Two passes make the result independent of thread scheduling:
      1. modes on the kx = 0 and ky = 0 axes (in parallel), which give the
         start levels of the interior modes;
      2. interior modes shell by shell, max(i, j) = s (each shell in
         parallel), until fft_window consecutive shells have every |C0|
         below fft_tol times the grain class's mean mode |C0(0, 0)| (the
         ground concentration is not negative, so this is its largest
         coefficient).

    Axis modes are always solved.  An interior mode (and its unconverged
    flag, from unconv_old) is copied from the old solution when the old
    solution solved and kept it (C0 != 0), unless full=True; otherwise it is
    solved.  A mode's vertical solve depends only on (kx, ky), which the
    finer grid keeps, so the copy is exact.

    Returns the ground and level coefficients and a mask (Ny, Nx/2+1, Ng)
    of modes whose vertical solve did not converge at the largest
    Chebyshev N.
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

    # fft_tol is relative to each class's mean mode
    tol = np.empty(Ng, dtype=np.float64)
    for k in range(Ng):
        tol[k] = fft_tol * np.abs(conc_0_fft[0, 0, k])

    # interior modes, in pairs (j, Ny - 1 - j) for j >= 1, shell by shell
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

            # each row is copied when the old solution solved and kept that
            # mode (its rows j and Ny_old - 1 - j hold the same ky as here);
            # after a domain doubling only one row of a pair may have one
            for side in range(2):
                if side == 0:
                    r, r_old = j, j
                elif j_upper != j:
                    r, r_old = j_upper, j_upper_old
                else:
                    continue
                use_old = False
                if (not full) and (i < half_Nx_old) and (j < half_Ny_old):
                    if conc_0_fft_old[r_old, i, k] != 0:
                        use_old = True
                if use_old:
                    conc_0_fft[r, i, k] = conc_0_fft_old[r_old, i, k]
                    conc_z_fft[r, i, :, k] = conc_z_fft_old[r_old, i, :, k]
                    unconv[r, i, k] = unconv_old[r_old, i, k]
                else:
                    c0, cz, klo, kup = ade_mode_solve_grain_from(
                        k, kx[i], ky[r], fxy_f[r, i, k], cheby, params, velocities,
                        _start_level(lev_lo, r, i, k, Ny), _start_level(lev_up, r, i, k, Ny),
                    )
                    conc_0_fft[r, i, k] = c0
                    conc_z_fft[r, i, :, k] = cz
                    unconv[r, i, k] = (klo >= nlev) or (kup >= nlev)
        _shell_update(conc_0_fft, s, capX, capY, smax, active, run, tol, window, Nx, Ny)

    return conc_0_fft, conc_z_fft, unconv


@njit(cache=True)
def _batches(lg, n, Ng):
    """The modes 0 .. n - 1 with grain classes lg[:n] in batches of at most
    LANES modes of one class: (order, first, count), batch b being the modes
    order[first[b] : first[b] + count[b]]."""
    order = np.empty(n, dtype=np.int64)
    first = np.empty(n // LANES + Ng, dtype=np.int64)
    count = np.empty_like(first)
    nb = 0
    at = 0
    for g in range(Ng - 1, -1, -1):
        for m in range(n):
            if lg[m] != g:
                continue
            if nb == 0 or count[nb - 1] == LANES or lg[order[at - 1]] != g:
                first[nb] = at
                count[nb] = 0
                nb += 1
            order[at] = m
            at += 1
            count[nb - 1] += 1
    return order, first[:nb], count[:nb]


@njit(parallel=True, cache=True)
def _solve_batches(li, lj, lg, start, n, kx, ky, fxy_f, ops, col, work,
                   conc_0_fft, conc_z_fft, level):
    """Solve the modes (kx[li[m]], ky[lj[m]]) of grain classes lg[m], m < n,
    from the levels start[m], in batches of one class (core.banded)."""
    order, first, count = _batches(lg, n, col.n_el.size)
    for b in prange(first.size):
        m = order[first[b] : first[b] + count[b]]
        banded_batch(lg[m[0]], li[m], lj[m], kx, ky, fxy_f, start[m], ops, col,
                     work, get_thread_id(), conc_0_fft, conc_z_fft, level)


@njit(cache=True)
def ade_ft_refine_banded(conc_0_fft_old, conc_z_fft_old, unconv_old, kx, ky, fxy_f, ops, col, full, threads):
    """ade_ft_refine with the banded solver (solver.banded; core.banded), ops
    the bands of its elements (build_band_ops), col the columns
    (band_columns) and threads the number of numba threads: the same modes in
    the same order, axes first and then shell by shell, each list solved in parallel
    in batches of one grain class.  A mode's result does not depend on its
    batch, so here too copied modes are exact."""
    Ny_old = conc_0_fft_old.shape[0]
    half_Nx_old = conc_0_fft_old.shape[1] - 1
    half_Ny_old = Ny_old // 2

    Nx = kx.size
    Ny = ky.size
    half_Nx = Nx // 2
    Ng = col.n_el.size
    nlev = ops.N.size

    conc_0_fft = np.zeros((Ny, half_Nx + 1, Ng), dtype=np.complex128)
    conc_z_fft = np.zeros((Ny, half_Nx + 1, col.z.size, Ng), dtype=np.complex128)
    # the lowest level used, nlev where the solve did not converge
    level = np.zeros((Ny, half_Nx + 1, Ng), dtype=np.int64)
    work = band_work(ops, threads)
    capX, capY = col.capX, col.capY

    ai, aj, _ = _axis_modes(Nx, Ny)
    nI = half_Nx
    nJ = (Ny + 1) // 2 - 1
    size = max(ai.size, 2 * (nI + nJ)) * Ng
    li = np.empty(size, dtype=np.int64)     # the modes to solve
    lj = np.empty_like(li)
    lg = np.empty_like(li)
    start = np.zeros_like(li)
    n = 0
    for k in range(Ng):
        for m in range(ai.size):
            if (ai[m] > capX[k]) or (capY[k] < aj[m] < Ny - 1 - capY[k]):
                continue  # beyond this grain's resolution
            li[n] = ai[m]
            lj[n] = aj[m]
            lg[n] = k
            n += 1
    _solve_batches(li, lj, lg, start, n, kx, ky, fxy_f, ops, col, work,
                   conc_0_fft, conc_z_fft, level)
    unconv = level >= nlev

    # fft_tol is relative to each class's mean mode
    tol = np.empty(Ng, dtype=np.float64)
    for k in range(Ng):
        tol[k] = col.fft_tol * np.abs(conc_0_fft[0, 0, k])

    # interior modes, in pairs (j, Ny - 1 - j) for j >= 1, shell by shell
    window = col.fft_window
    smax, active, run = _shell_setup(capX, capY, Nx, Ny)
    pi = np.empty_like(li)
    pj = np.empty_like(li)
    pg = np.empty_like(li)
    s = 0
    while active.any():
        s += 1
        pairs = 0
        for k in range(Ng):
            if active[k] and s <= smax[k]:
                pairs = _shell_modes(s, min(capX[k], nI), min(capY[k], nJ), k, pi, pj, pg, pairs)
        n = 0
        for m in range(pairs):
            i = pi[m]
            j = pj[m]
            k = pg[m]
            for side in range(2):
                r = j if side == 0 else Ny - 1 - j
                r_old = j if side == 0 else Ny_old - 1 - j
                if side == 1 and r == j:
                    continue
                # copied when the old solution solved and kept the mode
                # (ade_ft_refine)
                if (not full) and (i < half_Nx_old) and (j < half_Ny_old):
                    if conc_0_fft_old[r_old, i, k] != 0:
                        conc_0_fft[r, i, k] = conc_0_fft_old[r_old, i, k]
                        conc_z_fft[r, i, :, k] = conc_z_fft_old[r_old, i, :, k]
                        unconv[r, i, k] = unconv_old[r_old, i, k]
                        continue
                li[n] = i
                lj[n] = r
                lg[n] = k
                start[n] = _start_level(level, r, i, k, Ny)
                n += 1
        if n > 0:
            _solve_batches(li, lj, lg, start, n, kx, ky, fxy_f, ops, col, work,
                           conc_0_fft, conc_z_fft, level)
            for m in range(n):
                unconv[lj[m], li[m], lg[m]] = level[lj[m], li[m], lg[m]] >= nlev
        _shell_update(conc_0_fft, s, capX, capY, smax, active, run, tol, window, Nx, Ny)

    return conc_0_fft, conc_z_fft, unconv
