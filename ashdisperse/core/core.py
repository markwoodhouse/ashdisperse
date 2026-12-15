import numpy as np
from numba import boolean, complex128, float64, int64, jit
# from numba.pycc import CC
from numba.types import Tuple

from ..containers.cheb import ChebContainer_type
from ..containers.velocities import VelocityContainer_type
from ..params.params import Parameters_type
from ..spectral.cheb import cheb_dif_m1, cheb_dif_p1, standard_chop
from ..spectral.lapack import solve_inplace
from .getters import Source_z_dimless


# pylint: disable=C0103, E501

# cc = CC('core')
# cc.verbose = True


@jit(
    complex128[:, ::1](
        float64[::1], float64[::1], complex128[::1],
        float64[:, :], float64[:, :], float64[:, :],
    ),
    nopython=True,
    cache=True,
    fastmath=False,
)
def assemble_operator(c2, c1, c0, Tn, dTn, d2Tn):
    """Collocation matrix L[r, s] = c2[r] d2Tn[r, s] + c1[r] dTn[r, s] + c0[r] Tn[r, s].

    One pass over the N x N matrices; replaces np.repeat/reshape/multiply,
    which allocated four temporary N x N arrays per call.
    """
    N = Tn.shape[0]
    L = np.empty((N, N), dtype=np.complex128)
    for r in range(N):
        a2 = c2[r]
        a1 = c1[r]
        a0 = c0[r]
        for s in range(N):
            L[r, s] = (a2 * d2Tn[r, s] + a1 * dTn[r, s]) + a0 * Tn[r, s]
    return L


@jit(
    Tuple((float64, float64))(Parameters_type, int64),
    nopython=True,
    cache=True,
)
def ode_extent(parameters, grain_i):
    """Half-widths of the horizontal domain in the length unit of the ODE.

    The grid point x in [-pi, pi) is at Lx xScale x / pi (m), and the source
    is built on that grid.  The ODE is scaled with z by H, winds by U_scale
    and settling speeds by W_s, so its horizontal length unit is
    X = U_scale H / W_s = Velocity_ratio H, for which advection has
    coefficient 1 and horizontal diffusion 1/(Pe Velocity_ratio).  In that
    unit the domain is Lx xScale / X wide: a mode kx is kx / (Lx xScale / X)
    in the ODE.  (Using Lx there placed the deposit at xScale / X of its
    distance from the source in x, and yScale / X in y.)
    """
    X = parameters.model.Velocity_ratio[grain_i] * parameters.source.PlumeHeight
    return (parameters.model.Lx[grain_i] * parameters.model.xScale[grain_i] / X,
            parameters.model.Ly[grain_i] * parameters.model.yScale[grain_i] / X)


# The collocation solve starts the elements above the plume top this many
# levels below the others (N = 32 at the default floor of 64): their chop
# test is relative to the mode's scale (_upper_resolved), and on Hekla
# (Fortran, 128^2, epsilon = 1e-8) this takes 8-10% off the solve at the
# same accuracy; two levels is slower.
UPPER_LEVEL_DROP = 1


@jit(complex128(float64, float64, float64, float64, float64, float64, float64, float64),
     nopython=True, cache=True)
def decay_root(kxL, kyL, a_h, a_v, U, V, W, K):
    """The decaying root lam of a_v K l'' + W l' + (kk - i pi (kxL U + kyL V))
    l = 0, kk = -pi^2 a_h (kxL^2 + kyL^2) (top_decay)."""
    pi = np.pi
    q = complex(-pi * pi * a_h * (kxL * kxL + kyL * kyL), -pi * (kxL * U + kyL * V))
    d2 = a_v * K
    return -(W + np.sqrt(complex(W * W) - 4.0 * d2 * q)) / (2.0 * d2)


@jit(
    complex128(float64, float64, int64, Parameters_type, VelocityContainer_type),
    nopython=True,
    cache=True,
)
def top_decay(kx, ky, grain_i, parameters, velocities):
    """The condition C' = lam C (d/d(z/H)) at the top of the column of
    grain class grain_i for the mode (kx, ky): above it the profiles are
    frozen (velocities.top_U, top_V, top_W, top_K), and lam is the decaying
    root of a Kf l'' + Ws l' + (kk - i pi (kx/Lx U + ky/Ly V)) l = 0 (for
    the mean mode -Ws/(a Kf): no flux through the top)."""
    rPe = 1.0 / parameters.model.Peclet_number
    Vratio = parameters.model.Velocity_ratio[grain_i]
    Lx, Ly = ode_extent(parameters, grain_i)
    return decay_root(kx / Lx, ky / Ly, rPe / Vratio, rPe * Vratio / parameters.model.Diffusion_ratio,
                      velocities.top_U[grain_i], velocities.top_V[grain_i],
                      velocities.top_W[grain_i], velocities.top_K[grain_i])


@jit(boolean(complex128[::1], float64, float64), nopython=True, cache=True)
def _upper_resolved(c, eps, scale):
    """Whether the series c of an element above the plume top is resolved:
    to epsilon of the mode's scale (the largest interface value below the
    plume top), not of its own size, which decays by exp(-I) up the
    column."""
    a = np.abs(c)
    amp = np.max(a)
    if amp <= eps * scale:
        return True
    tol = eps * max(1.0, scale / amp)
    return standard_chop(a, tol) < c.size


@jit(
    Tuple((complex128[:, ::1], int64[::1], complex128[::1], int64))(
        float64,
        float64,
        complex128,
        int64,
        ChebContainer_type,
        Parameters_type,
        VelocityContainer_type,
        int64,
        complex128,
    ),
    nopython=True,
    cache=True,
    fastmath=False,
)
def LowerElements(kx, ky, fxy_ij, grain_i, cheby, parameters, velocities, k_start, upper_flux):
    """Solve of the column on spectral elements by static condensation.

    The column is split at velocities.bps[grain_i]: n_el elements below the
    plume top, nup above it (no source there).  Each element e is solved on
    its own Chebyshev grid for a particular solution p_e (source, zero
    boundary data) and homogeneous solutions with unit value at one end:
        bottom element: p + V_1 h,          h'(0) = 0, h(top) = 1
        element e >= 1: p + V_e g + V_{e+1} h,  g(bot) = 1, h(top) = 1
    The interface values V follow from flux continuity at every interface
    and, at the top of the column, C' = upper_flux C (top_decay).  This is
    algebraically the coupled spectral-element system, at the cost of one
    small LU per element.

    Convergence is tested on each element's combined coefficients (the
    individual homogeneous solutions contain settling layers that the sum
    does not; above the plume top relative to the mode's scale,
    _upper_resolved, starting UPPER_LEVEL_DROP levels lower), and only
    unresolved elements are refined.

    Returns combined coefficients (E, maxN), the number of coefficients of
    each element, the interface values (E) and the lowest level used; the
    level is cheby.N.size if an element did not converge at the largest N.
    """
    pi = np.pi
    Elow = velocities.n_el[grain_i]
    E = Elow + velocities.nup[grain_i]
    nlev = cheby.N.size
    maxN = cheby.N[nlev - 1]
    eps = parameters.solver.epsilon
    Vratio = parameters.model.Velocity_ratio[grain_i]
    Lx, Ly = ode_extent(parameters, grain_i)
    rPe = 1.0 / parameters.model.Peclet_number
    R = parameters.model.Diffusion_ratio
    a_diff = rPe * Vratio / R
    kk = -pi * pi * rPe / Vratio * ((kx / Lx) ** 2 + (ky / Ly) ** 2)

    raw = np.zeros((E, 3, maxN), dtype=np.complex128)  # (element, column, coeff)
    comb = np.zeros((E, maxN), dtype=np.complex128)
    sizes = np.zeros(E, dtype=np.int64)
    Js = np.zeros(E, dtype=np.float64)
    ks = np.zeros(E, dtype=np.int64)
    need = np.zeros(E, dtype=boolean)
    for e in range(E):
        ks[e] = min(k_start, nlev - 1)
        if e >= Elow:
            ks[e] = max(0, ks[e] - UPPER_LEVEL_DROP)
        need[e] = True
        Js[e] = 0.5 * (velocities.bps[grain_i, e + 1] - velocities.bps[grain_i, e])
    Vv = np.zeros(E, dtype=np.complex128)

    while True:
        for e in range(E):
            if not need[e]:
                continue
            k = ks[e]
            N = cheby.N[k]
            _, Tn, dTn, d2Tn = cheby.get_cheb(k)
            J = Js[e]
            zt = velocities.el_z[:N, e, k, grain_i]
            U = velocities.el_U[:N, e, k, grain_i]
            V = velocities.el_V[:N, e, k, grain_i]
            Ws = velocities.el_Ws[:N, e, k, grain_i]
            dWs = velocities.el_dWs[:N, e, k, grain_i]
            c2 = a_diff / (J * J) * velocities.el_Kf[:N, e, k, grain_i]
            c1 = (Ws + a_diff * velocities.el_dKf[:N, e, k, grain_i]) / J
            c0 = -1j * pi * (kx / Lx * U + ky / Ly * V) + dWs + kk
            L = assemble_operator(c2, np.ascontiguousarray(c1), c0, Tn, dTn, d2Tn)
            b = np.zeros((3, N), dtype=np.complex128)  # one right-hand side per row
            if e < Elow:
                fz = Source_z_dimless(np.ascontiguousarray(zt),
                                      parameters.emission.profile[grain_i],
                                      parameters.emission.Suzuki_k[grain_i],
                                      parameters.emission.lower[grain_i],
                                      parameters.emission.upper[grain_i],
                                      parameters.source.PlumeHeight,
                                      parameters.model.emission_top(grain_i, parameters.emission.upper[grain_i]))
                parameters.model.mask_gaps(grain_i, parameters.source.PlumeHeight * zt, fz)
                b[0, :] = -fxy_ij * fz
            b[0, 0] = 0.0
            b[0, N - 1] = 0.0
            if e == 0:
                L[0, :] = dTn[0, :]   # C'(ground) = 0
                b[1, N - 1] = 1.0     # h(top) = 1
            else:
                L[0, :] = Tn[0, :]
                b[1, 0] = 1.0         # g(bottom) = 1
                b[2, N - 1] = 1.0     # h(top) = 1
            L[N - 1, :] = Tn[N - 1, :]
            solve_inplace(L, b)
            for col in range(3):
                for n in range(N):
                    raw[e, col, n] = b[col, n]
                for n in range(N, maxN):
                    raw[e, col, n] = 0.0
            sizes[e] = N
            need[e] = False

        # interface system: flux continuity at bps[m + 1], m = 0..E-1
        A = np.zeros((E, E), dtype=np.complex128)
        r = np.zeros(E, dtype=np.complex128)
        for m in range(E):
            # element m, from below (x = +1)
            N = sizes[m]
            J = Js[m]
            r[m] -= cheb_dif_p1(np.ascontiguousarray(raw[m, 0, :N])) / J
            if m == 0:
                A[m, 0] += cheb_dif_p1(np.ascontiguousarray(raw[m, 1, :N])) / J
            else:
                A[m, m - 1] += cheb_dif_p1(np.ascontiguousarray(raw[m, 1, :N])) / J
                A[m, m] += cheb_dif_p1(np.ascontiguousarray(raw[m, 2, :N])) / J
            if m + 1 < E:
                # element m + 1, from above (x = -1)
                N = sizes[m + 1]
                J = Js[m + 1]
                r[m] += cheb_dif_m1(np.ascontiguousarray(raw[m + 1, 0, :N])) / J
                A[m, m] -= cheb_dif_m1(np.ascontiguousarray(raw[m + 1, 1, :N])) / J
                A[m, m + 1] -= cheb_dif_m1(np.ascontiguousarray(raw[m + 1, 2, :N])) / J
            else:
                A[m, m] -= upper_flux
        sol = np.linalg.solve(A, r)
        for m in range(E):
            Vv[m] = sol[m]

        # combine and test convergence element by element
        any_need = False
        failed = False
        scale = 0.0
        for m in range(Elow):
            scale = max(scale, abs(Vv[m]))
        for e in range(E):
            N = sizes[e]
            for n in range(N):
                if e == 0:
                    comb[e, n] = raw[e, 0, n] + Vv[0] * raw[e, 1, n]
                else:
                    comb[e, n] = raw[e, 0, n] + Vv[e - 1] * raw[e, 1, n] + Vv[e] * raw[e, 2, n]
            for n in range(N, maxN):
                comb[e, n] = 0.0
            if e < Elow:
                ok = standard_chop(np.abs(comb[e, :N]), eps) < N
            else:
                ok = _upper_resolved(np.ascontiguousarray(comb[e, :N]), eps, scale)
            if not ok:
                if ks[e] < nlev - 1:
                    ks[e] += 1
                    need[e] = True
                    any_need = True
                else:
                    failed = True
        if not any_need:
            break

    # The full series are returned: truncating at the chop cutoff saves
    # little here and, for element series, cost up to ~1e-5 in accuracy.
    k_min = ks[0]
    for e in range(E):
        if ks[e] < k_min:
            k_min = ks[e]
    if failed:
        k_min = nlev
    return comb, sizes, Vv, k_min
