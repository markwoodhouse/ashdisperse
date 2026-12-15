"""Banded ultraspherical solve of the vertical equations (solver.banded, the
default): an alternative to the collocation solve of core.LowerElements on
the same elements, with the same coefficients, interface equations,
convergence test and ladder.  Same method as the Fortran code's
ashdisperse__banded.

On element e (z/H in [za, zb], x in [-1, 1], J = (zb - za)/2) the mode's
operator is written in flux form (Olver & Townsend 2013),

    L = D12 M1[a Kf/J^2] D01 + S1 M1[Ws/J] D01
        + S1 S0 M0[dWs + kk - i pi (kx/Lx U + ky/Ly V)],

from Chebyshev-T coefficients to C^(2) (ultraspherical) coefficients: D are
the differentiation operators, S the conversions and M the multiplications
by the coefficient polynomials.  These are the fits of the element's piece of
the met partition, re-expanded on the element, so the coefficients are
exactly those of the collocation solve.  With coefficients of degree m the
operator is banded: row i holds columns i - m .. i + m + 4.  The boundary
conditions are built into the basis (Dirichlet at both ends: T_{j+2} - T_j;
on the ground element C' = 0 at the bottom and Dirichlet at the top:
T_j + alpha_j T_{j+1} - (1 + alpha_j) T_{j+2}), which leaves a square banded
system of size N - 2, lower bandwidth m + 2 and upper m + 4, instead of a
dense N x N one.  The mode enters through three scalars,

    A = base + kk KK + i (ax UU + ay VV),  ax = -pi kx/Lx,  ay = -pi ky/Ly,

so the four bands, the source and the boundary lifts are built once per
solve (build_band_ops).  The rows of the bands do not depend on N: the
system of size N is the leading part of the largest one, and only the
source, interpolated at the N first-kind Chebyshev points, has one vector
per level.

LANES modes of a grain class are solved at once, one in each lane of the
vectors of spectral.simd, without pivoting.  A mode whose pivots fall below
PIVOT_GUARD of the largest entry of their row is solved again on that
element with partial pivoting.  Each mode has its own levels, interface
equations and convergence test, so its result does not depend on the other
modes of its batch.
"""
from collections import namedtuple

import numpy as np
from numba import njit

from ..containers.velocities import piece_of
from ..spectral.cheb import cheb_deriv, cheb_eval, cheb_fit, cheb_lobatto
from ..spectral.lapack import band_solve_pivot
from ..spectral.simd import (LANES, vabs, vblend, vload, vmax, vmin, vset,
                             vsqrt, vstore)
from .core import decay_root, ode_extent
from .getters import Source_z_dimless

# Smallest |pivot| / max |entry of its row of U| accepted without pivoting.
PIVOT_GUARD = 1e-8

# The chop test runs at epsilon/EPS_FACTOR.  At the same N the banded
# solution is less accurate than the collocation one (Hekla at N = 64: 3e-12
# against 1e-15), and at epsilon the chop test accepts errors of up to 4
# epsilon.  At epsilon/10 = 1e-9 they are below epsilon = 1e-8 on every case
# tried, though not always below those of the collocation solve.
EPS_FACTOR = 10.0

# An element whose profiles have degree m starts its ladder at N >=
# DEGREE_N_FACTOR m.  The truncated products with the profiles lose their
# last m rows, and at N = 2 m the chop test can pass with errors of several
# epsilon (a Kappa_v profile fitted with 33 points: 3.8e-8 at epsilon = 1e-8;
# at N >= 4 m, 1.6e-12).  The least-cost partition
# (containers.velocities.cost_partition) avoids such elements.
DEGREE_N_FACTOR = 4

# Doubles in LANES complex numbers: the real parts, then the imaginary parts.
_C = 2 * LANES

#: The bands of every element of every grain class (build_band_ops).
#: N: the levels' sizes; k0: the lowest level used; m, J, kmin: (grain,
#: element) degree of the profiles, half-length (z/H) and lowest level of
#: the element; A[oA[g, e] :]: its bands, (maxN - 2, 2 m + 7, 4), entry
#: [i, d, t] column i - (m + 2) + d of row i of operator t (base, KK, UU,
#: VV); v: (grain, element, maxN - 2, 8) the four operators applied to the
#: boundary lifts (ground element: the top lift T_0 in 0:4, nothing in 4:8;
#: others: (T_0 - T_1)/2, value 1 at the bottom, in 0:4 and (T_0 + T_1)/2,
#: value 1 at the top, in 4:8); src: (grain, element, osrc[-1]), at
#: osrc[k] : osrc[k] + N[k] - 2 the C^(2) coefficients of the source at
#: level k; guard: PIVOT_GUARD (larger only in tests).
BandOps = namedtuple("BandOps", "N k0 m J kmin A oA v src osrc guard")

#: What the batched solve needs of the parameters and the column of each
#: grain class (band_columns), as plain arrays: numba does not reuse its
#: cached code for functions of the parameter and met classes in a new
#: process.  n_low, n_el: elements below the plume top, and in all; bps: the
#: element breakpoints (z/H); Lx, Ly: core.ode_extent; a_h, a_v: the
#: coefficients of the horizontal and vertical diffusion; top: (grain, 4) U,
#: V, Ws and Kf at the top of the column; z: the output altitudes (z/H);
#: capX, capY: the largest mode indices of each class; eps: the tolerance of
#: the convergence test; fft_tol, fft_window: solver.fft_tol, fft_window.
BandColumns = namedtuple("BandColumns", "n_low n_el bps Lx Ly a_h a_v top z capX capY eps fft_tol fft_window")


def band_columns(parameters, vel):
    """BandColumns for the parameters and the elements of vel."""
    model, solver = parameters.model, parameters.solver
    grains = range(parameters.grains.bins)
    Vratio = np.array(model.Velocity_ratio, dtype=np.float64)
    L = np.array([ode_extent(parameters, g) for g in grains])
    return BandColumns(
        np.array(vel.n_el), np.array(vel.n_el + vel.nup), np.array(vel.bps), L[:, 0].copy(), L[:, 1].copy(),
        1.0 / (model.Peclet_number * Vratio), Vratio / (model.Peclet_number * model.Diffusion_ratio),
        np.stack((vel.top_U, vel.top_V, vel.top_W, vel.top_K), axis=1).copy(),
        np.array(parameters.output.altitudes) / parameters.source.PlumeHeight,
        np.array([solver.grain_Nx(g) // 2 for g in grains]),
        np.array([solver.grain_Ny(g) // 2 - 1 for g in grains]),
        float(solver.epsilon / EPS_FACTOR), float(solver.fft_tol), int(solver.fft_window),
    )


# ------------------------------------------------------------------ set-up


@njit(cache=True)
def _reexpand(c, pa, pb, za, zb):
    """Chebyshev coefficients, in the coordinate of [za, zb], of the
    polynomial with coefficients c in the coordinate of [pa, pb] (exact:
    interpolation at c.size points), without trailing zeros."""
    if c.size > 1:
        z = za + 0.5 * (zb - za) * (cheb_lobatto(c.size) + 1.0)
        c = cheb_fit(cheb_eval(c, np.ascontiguousarray(2.0 * (z - pa) / (pb - pa) - 1.0)))
    return _trimmed(c)


@njit(cache=True)
def _trimmed(c):
    """c without its trailing zeros (at least one coefficient)."""
    n = c.size
    while n > 1 and c[n - 1] == 0.0:
        n -= 1
    return c[:n].copy()


@njit(cache=True)
def element_polys(vel, has_K, g, e):
    """The coefficient polynomials of element e of grain class g in its own
    coordinate, (U, V, Ws, dWs/d(z/H), Kf), and its half-length J."""
    za = vel.bps[g, e]
    zb = vel.bps[g, e + 1]
    J = 0.5 * (zb - za)
    if e < vel.n_el[g]:
        part, sizes = vel.part, vel.M_p
        cU_p, cV_p, cW_p, cK_p = vel.cU_p, vel.cV_p, vel.cW_p, vel.cK_p
    else:
        part, sizes = vel.part_up, vel.M_pu
        cU_p, cV_p, cW_p, cK_p = vel.cU_pu, vel.cV_pu, vel.cW_pu, vel.cK_pu
    q = piece_of(part, za, zb)
    pa = part[q]
    pb = part[q + 1]
    mq = sizes[q]
    cU = _reexpand(cU_p[q, :mq].copy(), pa, pb, za, zb)
    cV = _reexpand(cV_p[q, :mq].copy(), pa, pb, za, zb)
    cW = _reexpand(cW_p[g, q, :mq].copy(), pa, pb, za, zb)
    cdW = _trimmed(cheb_deriv(cW) / J)
    cK = _reexpand(cK_p[q, :mq].copy(), pa, pb, za, zb) if has_K else np.ones(1)
    return cU, cV, cW, cdW, cK, J


# Band storage: X[i, W + d] = X(i, i + d), d = -W .. W, i = 0 .. n - 1.


@njit(cache=True)
def _mult_band(c, kind, n, W):
    """Multiplication by sum c_j T_j: in the T basis (kind 0) or the C^(1)
    basis (kind 1)."""
    X = np.zeros((n, 2 * W + 1))
    for i in range(n):
        for d in range(max(-W, -i), min(W, n - 1 - i) + 1):
            k = i + d
            v = 0.0
            if i >= k and i - k < c.size:
                v += 0.5 * c[i - k]
            if k >= i and k - i < c.size:
                v += 0.5 * c[k - i]
            if kind == 0:
                if i > 0 and i + k < c.size:
                    v += 0.5 * c[i + k]
            elif i + k + 2 < c.size:
                v -= 0.5 * c[i + k + 2]
            X[i, W + d] = v
    return X


@njit(cache=True)
def _right_D01(X, W):
    """X D01 (d/dx from T to C^(1)): entry (i, k) is k X(i, k - 1)."""
    n = X.shape[0]
    Y = np.zeros_like(X)
    for i in range(n):
        for d in range(max(-W + 1, 1 - i), min(W, n - 1 - i) + 1):
            Y[i, W + d] = (i + d) * X[i, W + d - 1]
    return Y


@njit(cache=True)
def _left_D12(X, W):
    """D12 X (d/dx from C^(1) to C^(2)): entry (i, k) is 2 X(i + 1, k)."""
    Y = np.zeros_like(X)
    for i in range(X.shape[0] - 1):
        for d in range(-W + 1, W + 1):
            Y[i, W + d] = 2.0 * X[i + 1, W + d - 1]
    return Y


@njit(cache=True)
def _left_S(X, W, kind):
    """S0 X (T to C^(1), kind 0): entry (i, k) is X(i, k)/2 - X(i + 2, k)/2,
    with X(0, k) not halved; S1 X (C^(1) to C^(2), kind 1): entry (i, k) is
    X(i, k)/(i + 1) - X(i + 2, k)/(i + 3)."""
    n = X.shape[0]
    Y = np.zeros_like(X)
    for i in range(n):
        if kind == 0:
            a = 1.0 if i == 0 else 0.5
            b = 0.5
        else:
            a = 1.0 / (i + 1)
            b = 1.0 / (i + 3)
        for d in range(-W, W + 1):
            Y[i, W + d] = a * X[i, W + d]
            if i + 2 <= n - 1 and d - 2 >= -W:
                Y[i, W + d] -= b * X[i + 2, W + d - 2]
    return Y


@njit(cache=True)
def _basis(ground, j):
    """Coefficients of basis function j: those of T_j, T_{j+1}, T_{j+2}."""
    if ground:
        al = -4.0 * (j + 1) / ((j + 1.0) ** 2 + (j + 2.0) ** 2)
        return 1.0, al, -1.0 - al
    return -1.0, 0.0, 1.0


@njit(cache=True)
def _element_bands(ground, n, m, a, J, cU, cV, cW, cdW, cK, A, v):
    """The bands A (n, 2 m + 7, 4) and lifts v (n, 8) of one element (see
    BandOps).  They are formed with n + 2 m + 14 rows, so that the n kept
    are not touched by the truncation."""
    npad = n + 2 * m + 14
    W = m + 8
    bl = m + 2
    bu = m + 4
    one = np.ones(1)
    op = np.zeros((4, npad, 2 * W + 1))
    # base = D12 M1[a Kf/J^2] D01 + S1 M1[Ws/J] D01 + S1 S0 M0[dWs]
    op[0] = (_left_D12(_right_D01(_mult_band(a * cK / (J * J), 1, npad, W), W), W)
             + _left_S(_right_D01(_mult_band(cW / J, 1, npad, W), W), W, 1)
             + _left_S(_left_S(_mult_band(cdW, 0, npad, W), W, 0), W, 1))
    # KK = S1 S0, UU = S1 S0 M0[U], VV = S1 S0 M0[V]
    for t in range(1, 4):
        c = one if t == 1 else cU if t == 2 else cV
        op[t] = _left_S(_left_S(_mult_band(c, 0, npad, W), W, 0), W, 1)
    for i in range(n):
        for jc in range(max(0, i - bl), min(n - 1, i + bu) + 1):
            q = _basis(ground, jc)
            for t in range(4):
                s = 0.0
                for r in range(3):
                    d = jc + r - i
                    if abs(d) <= W:
                        s += q[r] * op[t, i, W + d]
                A[i, jc - i + bl, t] = s
        for t in range(4):
            o0 = op[t, i, W - i] if i <= W else 0.0          # column 0
            o1 = op[t, i, W + 1 - i] if i <= W + 1 else 0.0  # column 1
            if ground:
                v[i, t] = o0
            else:
                v[i, t] = 0.5 * (o0 - o1)
                v[i, 4 + t] = 0.5 * (o0 + o1)


@njit(cache=True)
def _source_values(parameters, g, zs):
    """The source of grain class g at the heights zs (z/H)."""
    H = parameters.source.PlumeHeight
    upper = parameters.emission.upper[g]
    fz = Source_z_dimless(zs, parameters.emission.profile[g], parameters.emission.Suzuki_k[g],
                          parameters.emission.lower[g], upper, H,
                          parameters.model.emission_top(g, upper))
    parameters.model.mask_gaps(g, H * zs, fz)
    return fz


@njit(cache=True)
def _first_kind_points(N):
    """The N first-kind Chebyshev points cos(pi (r + 1/2)/N)."""
    return np.cos(np.pi * (2 * np.arange(N) + 1) / (2.0 * N))


@njit(cache=True)
def _source_coefficients(fz):
    """The first N - 2 C^(2) coefficients of the functions with values fz[i]
    at the N first-kind Chebyshev points, one function per row."""
    N = fz.shape[1]
    # ct[i] = cos(pi i/(2 N)), so cos(pi j (r + 1/2)/N) = ct[j (2 r + 1) mod 4 N]
    ct = np.cos(np.pi * np.arange(4 * N) / (2.0 * N))
    T = np.empty((N, N))   # T[r, j]: T_j at point r, scaled so that f = fz T
    for r in range(N):
        T[r, 0] = 1.0 / N
        for j in range(1, N):
            T[r, j] = 2.0 / N * ct[(j * (2 * r + 1)) % (4 * N)]
    f = np.zeros((fz.shape[0], N + 4))
    f[:, :N] = np.dot(fz, T)
    out = np.empty((fz.shape[0], N - 2))
    s0 = np.empty(N)
    for m in range(fz.shape[0]):
        # S0, then S1
        for i in range(N):
            s0[i] = (f[m, i] if i == 0 else 0.5 * f[m, i]) - 0.5 * f[m, i + 2]
        for i in range(N - 2):
            out[m, i] = s0[i] / (i + 1) - s0[i + 2] / (i + 3)
    return out


@njit(cache=True)
def build_band_ops(parameters, vel):
    """The bands, boundary lifts and sources of every element (BandOps), for
    the levels from the starting one (solver.element_floor_log2) up."""
    bins = parameters.grains.bins
    Ns = vel.N.copy()
    nlev = Ns.size
    maxN = Ns[nlev - 1]
    n_floor = 2 ** parameters.solver.element_floor_log2()
    k0 = nlev - 1
    for k in range(nlev):
        if Ns[k] >= n_floor:
            k0 = k
            break
    osrc = np.zeros(nlev + 1, dtype=np.int64)
    for k in range(nlev):
        osrc[k + 1] = osrc[k] + (Ns[k] - 2 if k >= k0 else 0)
    Emax = np.max(vel.n_el + vel.nup)
    has_K = parameters.physical.has_Kappa_v_profile()
    m = np.zeros((bins, Emax), dtype=np.int64)
    J = np.zeros((bins, Emax))
    kmin = np.full((bins, Emax), k0)
    oA = np.zeros((bins, Emax), dtype=np.int64)
    size = 0
    polys = []
    for g in range(bins):
        for e in range(vel.n_el[g] + vel.nup[g]):
            c = element_polys(vel, has_K, g, e)
            polys.append(c)
            me = max(c[0].size, c[1].size, c[2].size, c[3].size, c[4].size) - 1
            m[g, e] = me
            J[g, e] = c[5]
            while kmin[g, e] < nlev - 1 and Ns[kmin[g, e]] < DEGREE_N_FACTOR * me:
                kmin[g, e] += 1
            oA[g, e] = size
            size += (maxN - 2) * (2 * me + 7) * 4
    A = np.zeros(size)
    v = np.zeros((bins, Emax, maxN - 2, 8))
    src = np.zeros((bins, Emax, osrc[nlev]))
    i = 0
    for g in range(bins):
        a = (parameters.model.Velocity_ratio[g]
             / (parameters.model.Peclet_number * parameters.model.Diffusion_ratio))
        for e in range(vel.n_el[g] + vel.nup[g]):
            cU, cV, cW, cdW, cK, Je = polys[i]
            i += 1
            w = 2 * m[g, e] + 7
            Ae = A[oA[g, e] : oA[g, e] + (maxN - 2) * w * 4].reshape((maxN - 2, w, 4))
            _element_bands(e == 0, maxN - 2, m[g, e], a, Je, cU, cV, cW, cdW, cK, Ae, v[g, e])
    # the source, interpolated at the N first-kind Chebyshev points (inside
    # the element: the collocation solve does not use its end values either);
    # none above the plume top
    for k in range(k0, nlev):
        N = Ns[k]
        x = _first_kind_points(N)
        fz = np.empty((np.sum(vel.n_el), N))
        i = 0
        for g in range(bins):
            for e in range(vel.n_el[g]):
                fz[i] = _source_values(parameters, g, vel.bps[g, e] + J[g, e] * (x + 1.0))
                i += 1
        c = _source_coefficients(fz)
        i = 0
        for g in range(bins):
            for e in range(vel.n_el[g]):
                src[g, e, osrc[k] : osrc[k + 1]] = c[i]
                i += 1
    return BandOps(Ns, k0, m, J, kmin, A, oA, v, src, osrc, PIVOT_GUARD)


# ------------------------------------------------------------------ solves

#: Workspace of banded_batch, a row per thread: the bands, right-hand sides
#: and inverse pivots of the element being solved, the series of every
#: element (particular and lift solutions) and their end derivatives.  Only
#: the part that a solve uses is ever touched.
BandWork = namedtuple("BandWork", "A B inv R D")


@njit(cache=True)
def band_work(ops, nt):
    """BandWork for the bands ops and nt threads."""
    maxN = ops.N[-1]
    Emax = ops.m.shape[1]
    w = 2 * np.max(ops.m) + 7
    return BandWork(
        np.empty((nt, maxN * w * _C)), np.empty((nt, maxN * 3 * _C)), np.empty((nt, maxN * _C)),
        np.empty((nt, Emax * 3 * maxN * _C)), np.empty((nt, Emax * 3 * 2 * _C)),
    )


@njit(cache=True, error_model="numpy")
def _batch_system(ops, g, e, k, nrhs, modes, A, B):
    """The modes' bands (A) and right-hand sides (B) of element e at level
    k: the particular solution's, then those of the lift solutions.  modes:
    kk, ax, ay and the real and imaginary parts of the source, in lanes."""
    n = ops.N[k] - 2
    w = 2 * ops.m[g, e] + 7
    kk = vload(modes, 0)
    ax = vload(modes, LANES)
    ay = vload(modes, 2 * LANES)
    fr = vload(modes, 3 * LANES)
    fi = vload(modes, 4 * LANES)
    o = ops.oA[g, e]
    Ae = ops.A[o : o + 4 * n * w]
    for i in range(n * w):
        vstore(A, i * _C, vset(Ae[4 * i]) + kk * vset(Ae[4 * i + 1]))
        vstore(A, i * _C + LANES, ax * vset(Ae[4 * i + 2]) + ay * vset(Ae[4 * i + 3]))
    v = ops.v[g, e]
    src = ops.src[g, e, ops.osrc[k] : ops.osrc[k] + n]
    for i in range(n):
        o = i * nrhs * _C
        s = vset(-src[i])
        vstore(B, o, fr * s)
        vstore(B, o + LANES, fi * s)
        for q in range(1, nrhs):
            t = 4 * q - 4
            vstore(B, o + q * _C, vset(-v[i, t]) - kk * vset(v[i, t + 1]))
            vstore(B, o + q * _C + LANES, ax * vset(-v[i, t + 2]) - ay * vset(v[i, t + 3]))


@njit(cache=True, error_model="numpy")
def batch_solve(n, bl, bu, nrhs, A, B, inv, worst):
    """Solve LANES banded systems of size n in place without pivoting.

    A[(i (bl + bu + 1) + d) _C :] holds entry (i, i - bl + d) of every lane's
    matrix, B[(i nrhs + q) _C :] right-hand side q; inv returns the inverse
    pivots and worst each lane's smallest |pivot| / max |entry of its row of
    U| (|re| + |im|)."""
    w = bl + bu + 1
    one = vset(1.0)
    tiny = vset(1e-300)
    low = vset(1e300)
    for k in range(n):
        cnt = min(n - 1 - k, bu)
        ak = (k * w + bl) * _C
        pr = vload(A, ak)
        pi = vload(A, ak + LANES)
        mag = vabs(pr) + vabs(pi)
        big = vmax(mag, tiny)
        for t in range(1, cnt + 1):
            big = vmax(big, vabs(vload(A, ak + t * _C)) + vabs(vload(A, ak + t * _C + LANES)))
        low = vmin(mag / big, low)
        den = one / (pr * pr + pi * pi)
        qr = pr * den
        qi = vset(0.0) - pi * den
        vstore(inv, k * _C, qr)
        vstore(inv, k * _C + LANES, qi)
        bk = k * nrhs * _C
        for r in range(k + 1, min(k + bl, n - 1) + 1):
            ar = (r * w + k - r + bl) * _C
            xr = vload(A, ar)
            xi = vload(A, ar + LANES)
            lr = xr * qr - xi * qi
            li = xr * qi + xi * qr
            for t in range(1, cnt + 1):
                ur = vload(A, ak + t * _C)
                ui = vload(A, ak + t * _C + LANES)
                o = ar + t * _C
                vstore(A, o, vload(A, o) - lr * ur + li * ui)
                vstore(A, o + LANES, vload(A, o + LANES) - lr * ui - li * ur)
            for q in range(nrhs):
                ur = vload(B, bk + q * _C)
                ui = vload(B, bk + q * _C + LANES)
                o = (r * nrhs + q) * _C
                vstore(B, o, vload(B, o) - lr * ur + li * ui)
                vstore(B, o + LANES, vload(B, o + LANES) - lr * ui - li * ur)
    vstore(worst, 0, low)
    for k in range(n - 1, -1, -1):
        cnt = min(n - 1 - k, bu)
        ak = (k * w + bl) * _C
        qr = vload(inv, k * _C)
        qi = vload(inv, k * _C + LANES)
        for q in range(nrhs):
            o = (k * nrhs + q) * _C
            sr = vload(B, o)
            si = vload(B, o + LANES)
            for t in range(1, cnt + 1):
                ur = vload(A, ak + t * _C)
                ui = vload(A, ak + t * _C + LANES)
                xr = vload(B, o + t * nrhs * _C)
                xi = vload(B, o + t * nrhs * _C + LANES)
                sr = sr - ur * xr + ui * xi
                si = si - ur * xi - ui * xr
            vstore(B, o, sr * qr - si * qi)
            vstore(B, o + LANES, sr * qi + si * qr)


@njit(cache=True)
def _pivoted_lane(ops, g, e, k, nrhs, modes, lane, B):
    """Solve lane's systems of element e at level k again, with partial
    pivoting, and put the solutions in B (as batch_solve)."""
    n = ops.N[k] - 2
    me = ops.m[g, e]
    bl = me + 2
    bu = me + 4
    w = 2 * me + 7
    kk = modes[lane]
    ax = modes[LANES + lane]
    ay = modes[2 * LANES + lane]
    f = complex(modes[3 * LANES + lane], modes[4 * LANES + lane])
    o = ops.oA[g, e]
    Ae = ops.A[o : o + 4 * n * w]
    G = np.zeros((n, 2 * bl + bu + 1), dtype=np.complex128)
    for i in range(n):
        for j in range(max(0, i - bl), min(n - 1, i + bu) + 1):
            a = 4 * (i * w + j - i + bl)
            G[j, bl + bu + i - j] = complex(Ae[a] + kk * Ae[a + 1], ax * Ae[a + 2] + ay * Ae[a + 3])
    v = ops.v[g, e]
    X = np.empty((nrhs, n), dtype=np.complex128)
    for i in range(n):
        X[0, i] = -f * ops.src[g, e, ops.osrc[k] + i]
        for q in range(1, nrhs):
            t = 4 * q - 4
            X[q, i] = -complex(v[i, t] + kk * v[i, t + 1], ax * v[i, t + 2] + ay * v[i, t + 3])
    band_solve_pivot(G, bl, bu, X)
    for i in range(n):
        for q in range(nrhs):
            o = (i * nrhs + q) * _C + lane
            B[o] = X[q, i].real
            B[o + LANES] = X[q, i].imag


@njit(cache=True, error_model="numpy")
def _recombine(ground, N, nrhs, B, mask, every, filled, R, D, stride):
    """The T coefficients R[q stride + t _C :] of the element's particular
    solution (q = 0) and lift solutions from the solutions B in the
    recombined basis, and their derivatives at x = 1 and x = -1 in D[2 q _C :],
    for the lanes of mask (every: all of them).  Series of other lanes keep
    their coefficients, the first filled; all have zeros from their own N to
    the largest, which is returned."""
    n = N - 2
    zero = vset(0.0)
    half = vset(0.5)
    on = vload(mask, 0)
    for q in range(nrhs):
        pr = zero
        pi = zero
        mr = zero
        mi = zero
        for t in range(N):
            vr = zero
            vi = zero
            for r in range(3):
                j = t - r
                if j < 0 or j >= n:
                    continue
                c = _basis(ground, j)[r]
                if c == 0.0:
                    continue
                cv = vset(c)
                o = (j * nrhs + q) * _C
                vr = vr + cv * vload(B, o)
                vi = vi + cv * vload(B, o + LANES)
            # the lifts
            if q > 0 and t <= 1:
                if ground:
                    if t == 0:
                        vr = vr + vset(1.0)
                elif q == 1 and t == 1:
                    vr = vr - half
                else:
                    vr = vr + half
            t2 = vset(float(t) * float(t))
            pr = pr + t2 * vr
            pi = pi + t2 * vi
            if t % 2 == 0:
                mr = mr - t2 * vr
                mi = mi - t2 * vi
            else:
                mr = mr + t2 * vr
                mi = mi + t2 * vi
            o = q * stride + t * _C
            if not every:
                vr = vblend(on, vr, vload(R, o) if t < filled else zero)
                vi = vblend(on, vi, vload(R, o + LANES) if t < filled else zero)
            vstore(R, o, vr)
            vstore(R, o + LANES, vi)
        o = 2 * q * _C
        if not every:
            pr = vblend(on, pr, vload(D, o))
            pi = vblend(on, pi, vload(D, o + LANES))
            mr = vblend(on, mr, vload(D, o + _C))
            mi = vblend(on, mi, vload(D, o + _C + LANES))
            for t in range(N, filled):
                o2 = q * stride + t * _C
                vstore(R, o2, vblend(on, zero, vload(R, o2)))
                vstore(R, o2 + LANES, vblend(on, zero, vload(R, o2 + LANES)))
        vstore(D, o, pr)
        vstore(D, o + LANES, pi)
        vstore(D, o + _C, mr)
        vstore(D, o + _C + LANES, mi)
    return N if every else max(N, filled)


@njit(cache=True)
def _tridiagonal_solve(dl, d, du, b):
    """Solve a tridiagonal system in place (solution in b) with partial
    pivoting (as LAPACK zgtsv)."""
    n = d.size
    for k in range(n - 1):
        if (abs(d[k].real) + abs(d[k].imag)) >= (abs(dl[k].real) + abs(dl[k].imag)):
            f = dl[k] / d[k]
            d[k + 1] -= f * du[k]
            b[k + 1] -= f * b[k]
            dl[k] = 0.0
        else:
            f = d[k] / dl[k]
            d[k] = dl[k]
            t = d[k + 1]
            d[k + 1] = du[k] - f * t
            if k < n - 2:
                dl[k] = du[k + 1]
                du[k + 1] = -f * dl[k]
            du[k] = t
            t = b[k]
            b[k] = b[k + 1]
            b[k + 1] = t - f * b[k]
    b[n - 1] /= d[n - 1]
    if n > 1:
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2]
    for k in range(n - 3, -1, -1):
        b[k] = (b[k] - du[k] * b[k + 1] - dl[k] * b[k + 2]) / d[k]


@njit(cache=True)
def _interface_values(E, Js, D, lane, decay, dl, d, du, b):
    """The interface values (in b) of the mode in lane: flux continuity at
    the top of every element but the last, and C' = decay C there (as
    core.LowerElements), from the end derivatives D of the series."""
    def end(e, q, side):
        o = ((e * 3 + q) * 2 + side) * _C + lane
        return complex(D[o], D[o + LANES]) / Js[e]

    for m in range(E):
        # element m, from below (x = 1)
        b[m] = -end(m, 0, 0)
        if m == 0:
            d[0] = end(0, 1, 0)
        else:
            dl[m - 1] = end(m, 1, 0)
            d[m] = end(m, 2, 0)
        if m + 1 < E:
            # element m + 1, from above (x = -1)
            b[m] += end(m + 1, 0, 1)
            d[m] -= end(m + 1, 1, 1)
            du[m] = -end(m + 1, 2, 1)
        else:
            d[m] -= decay
    _tridiagonal_solve(dl, d, du, b)


@njit(cache=True, error_model="numpy")
def _combined(ground, e, n, V, R, stride, out, envelope):
    """The combined series of element e, the particular solution plus the
    interface values V times the lift solutions: its n coefficients in
    out[t _C :], or with envelope max |c_s| over s >= t in out[t LANES :]."""
    oR = e * 3 * stride
    br = vload(V, e * _C)
    bi = vload(V, e * _C + LANES)
    ar = br
    ai = bi
    if not ground:
        ar = vload(V, (e - 1) * _C)
        ai = vload(V, (e - 1) * _C + LANES)
    env = vset(0.0)
    for t in range(n - 1, -1, -1):
        o = oR + t * _C
        hr = vload(R, o + stride)
        hi = vload(R, o + stride + LANES)
        cr = vload(R, o) + ar * hr - ai * hi
        ci = vload(R, o + LANES) + ar * hi + ai * hr
        if not ground:
            hr = vload(R, o + 2 * stride)
            hi = vload(R, o + 2 * stride + LANES)
            cr = cr + br * hr - bi * hi
            ci = ci + br * hi + bi * hr
        if envelope:
            env = vmax(vsqrt(cr * cr + ci * ci), env)
            vstore(out, t * LANES, env)
        else:
            vstore(out, t * _C, cr)
            vstore(out, t * _C + LANES, ci)


@njit(cache=True)
def _series_resolved(env, lane, n, tol):
    """standard_chop(|c|, tol) < n for the series of n coefficients whose
    envelope is env[lane :: LANES] (_combined), without its last step, which
    only places the cutoff."""
    if tol >= 1.0:
        return n > 1
    if n < 17:
        return False
    e0 = env[lane]
    if e0 == 0.0:
        return n > 1
    for j in range(1, n):
        j2 = int(np.floor(1.25 * (j + 1) + 5.5)) - 1
        if j2 > n - 1:
            return False
        e1 = env[j * LANES + lane] / e0
        if e1 == 0.0:
            return True
        if e1 <= tol:
            e2 = env[j2 * LANES + lane] / e0
            if e2 / e1 > 3.0 * (1.0 - np.log(e1) / np.log(tol)):
                return True
    return False


@njit(cache=True)
def _upper_tol(eps, scale, amp):
    """The tolerance of the convergence test of an element above the plume
    top: eps of the mode's scale (its largest interface value below the plume
    top), not of the element's own amplitude amp, which decays up the column
    (1, resolved, when amp is at most eps scale)."""
    if amp <= eps * scale:
        return 1.0
    return eps * max(1.0, scale / amp)


@njit(cache=True, error_model="numpy")
def _ground_values(n, c, out):
    """The values at x = -1 of the series c (n coefficients) in out."""
    sr = vset(0.0)
    si = vset(0.0)
    for t in range(n - 1, -1, -1):
        if t % 2 == 0:
            sr = sr + vload(c, t * _C)
            si = si + vload(c, t * _C + LANES)
        else:
            sr = sr - vload(c, t * _C)
            si = si - vload(c, t * _C + LANES)
    vstore(out, 0, sr)
    vstore(out, LANES, si)


@njit(cache=True, error_model="numpy")
def _values(n, c, x, out):
    """The values at x of the series c (n coefficients) in out (Clenshaw)."""
    xv = vset(x)
    x2 = vset(2.0 * x)
    r1 = vset(0.0)
    r2 = r1
    i1 = r1
    i2 = r1
    for t in range(n - 1, 0, -1):
        r0 = x2 * r1 - r2 + vload(c, t * _C)
        r2 = r1
        r1 = r0
        i0 = x2 * i1 - i2 + vload(c, t * _C + LANES)
        i2 = i1
        i1 = i0
    vstore(out, 0, xv * r1 - r2 + vload(c, 0))
    vstore(out, LANES, xv * i1 - i2 + vload(c, LANES))


@njit(cache=True, error_model="numpy")
def banded_batch(g, li, lj, kx, ky, fxy_f, start, ops, col, work, thread,
                 conc_0_fft, conc_z_fft, level):
    """Solve the at most LANES modes (kx[li], ky[lj]) of grain class g, with
    the decay condition at the top of the column (core.top_decay), starting
    their ladders at the levels start, with the bands ops and columns col.  Sets their ground values
    conc_0_fft[lj, li, g], values at the output altitudes conc_z_fft[lj, li,
    :, g] and lowest levels used level[lj, li, g] (ops.N.size if an element
    did not converge at the largest N)."""
    nl = li.size
    Elow = col.n_low[g]
    E = col.n_el[g]
    nlev = ops.N.size
    stride = ops.N[nlev - 1] * _C
    eps = col.eps
    A = work.A[thread]
    B = work.B[thread]
    inv = work.inv[thread]
    R = work.R[thread]
    D = work.D[thread]

    modes = np.empty(5 * LANES)
    decay = np.empty(LANES, dtype=np.complex128)
    for l in range(LANES):
        # unused lanes repeat the last mode
        i = li[min(l, nl - 1)]
        j = lj[min(l, nl - 1)]
        kxL = kx[i] / col.Lx[g]
        kyL = ky[j] / col.Ly[g]
        modes[l] = -np.pi * np.pi * col.a_h[g] * (kxL**2 + kyL**2)
        modes[LANES + l] = -np.pi * kxL
        modes[2 * LANES + l] = -np.pi * kyL
        modes[3 * LANES + l] = fxy_f[j, i, g].real
        modes[4 * LANES + l] = fxy_f[j, i, g].imag
        U, V_, W, K = col.top[g]
        decay[l] = decay_root(kxL, kyL, col.a_h[g], col.a_v[g], U, V_, W, K)

    ks = np.empty((E, nl), dtype=np.int64)     # levels
    need = np.ones((E, nl), dtype=np.bool_)    # to be solved at that level
    for e in range(E):
        for l in range(nl):
            ks[e, l] = max(min(start[l], nlev - 1), ops.kmin[g, e])
    filled = np.zeros(E, dtype=np.int64)       # the longest series kept
    V = np.zeros(E * _C)
    mask = np.empty(LANES)
    worst = np.empty(LANES)
    touched = np.empty(nl, dtype=np.bool_)
    failed = np.zeros(nl, dtype=np.bool_)
    scale = np.zeros(nl)
    dl = np.empty(E, dtype=np.complex128)
    d = np.empty(E, dtype=np.complex128)
    du = np.empty(E, dtype=np.complex128)
    b = np.empty(E, dtype=np.complex128)

    while True:
        touched[:] = False
        for e in range(E):
            nrhs = 2 if e == 0 else 3
            for first in range(nl):
                if not need[e, first]:
                    continue
                # the modes that need the element at the same level
                k = ks[e, first]
                every = True
                mask[:] = 0.0
                for l in range(nl):
                    if need[e, l] and ks[e, l] == k:
                        mask[l] = 1.0
                        need[e, l] = False
                        touched[l] = True
                    else:
                        every = False
                N = ops.N[k]
                me = ops.m[g, e]
                _batch_system(ops, g, e, k, nrhs, modes, A, B)
                batch_solve(N - 2, me + 2, me + 4, nrhs, A, B, inv, worst)
                for l in range(nl):
                    if mask[l] > 0.0 and not worst[l] >= ops.guard:
                        _pivoted_lane(ops, g, e, k, nrhs, modes, l, B)
                filled[e] = _recombine(e == 0, N, nrhs, B, mask, every, filled[e],
                                       R[e * 3 * stride :], D[e * 6 * _C :], stride)

        for l in range(nl):
            if not touched[l]:
                continue
            _interface_values(E, ops.J[g], D, l, decay[l], dl, d, du, b)
            failed[l] = False
            scale[l] = 0.0
            for e in range(E):
                V[e * _C + l] = b[e].real
                V[e * _C + LANES + l] = b[e].imag
                if e < Elow:
                    scale[l] = max(scale[l], abs(b[e]))

        # the convergence of the combined series, element by element
        any_need = False
        for e in range(E):
            _combined(e == 0, e, filled[e], V, R, stride, inv, True)
            for l in range(nl):
                if not touched[l]:
                    continue
                tol = eps if e < Elow else _upper_tol(eps, scale[l], inv[l])
                if not _series_resolved(inv, l, ops.N[ks[e, l]], tol):
                    if ks[e, l] < nlev - 1:
                        ks[e, l] += 1
                        need[e, l] = True
                        any_need = True
                    else:
                        failed[l] = True
        if not any_need:
            break

    # the ground value and the values at the output altitudes
    out = np.empty(_C)
    _combined(True, 0, filled[0], V, R, stride, B, False)
    _ground_values(filled[0], B, out)
    for l in range(nl):
        conc_0_fft[lj[l], li[l], g] = complex(out[l], out[LANES + l])
        level[lj[l], li[l], g] = nlev if failed[l] else np.min(ks[:, l])
    z_m = col.bps[g, E]   # the top of the column
    held = 0              # the element whose series is in B
    for iz in range(col.z.size):
        z = col.z[iz]
        if z > z_m:
            # above the column: the exact solution of the frozen layer
            for l in range(nl):
                top = complex(V[(E - 1) * _C + l], V[(E - 1) * _C + LANES + l])
                conc_z_fft[lj[l], li[l], iz, g] = top * np.exp(decay[l] * (z - z_m))
            continue
        e = 0
        while e < E - 1 and z > col.bps[g, e + 1]:
            e += 1
        if e != held:
            _combined(e == 0, e, filled[e], V, R, stride, B, False)
            held = e
        za = col.bps[g, e]
        zb = col.bps[g, e + 1]
        _values(filled[e], B, 2.0 * (z - za) / (zb - za) - 1.0, out)
        for l in range(nl):
            conc_z_fft[lj[l], li[l], iz, g] = complex(out[l], out[LANES + l])
