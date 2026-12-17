# -*- coding: utf-8 -*-
"""velocities.py

This module defines a container for velocities used in AshDisperse, which the
compiled functions can take (records.record).
"""

import numpy as np
from numba import float64, int64, njit

from ..records import record
from ..spectral.cheb import cheb_deriv, cheb_eval, cheb_fit, cheb_lobatto
from ..utilities.geo import grid_north

# pylint: disable=C0103


Vel_spec = {}
Vel_spec["N"] = int64[::1]
# Spectral elements of the column: n_el below the plume top
# (element_breakpoints), nup above it (upper_elements)
Vel_spec["n_el"] = int64[::1]  # elements below the plume top, per grain
Vel_spec["nup"] = int64[::1]  # elements above it, per grain
# (grain, max(n_el + nup) + 1) element breakpoints in z/H: row ig holds
# bps[ig, :n_el + 1] below the plume top and bps[ig, n_el:n_el + nup + 1]
# above it, to the top of the column
Vel_spec["bps"] = float64[:, ::1]
# the profiles at the top of the column, frozen above it (core.top_decay)
Vel_spec["top_U"] = float64[::1]
Vel_spec["top_V"] = float64[::1]
Vel_spec["top_W"] = float64[::1]
Vel_spec["top_K"] = float64[::1]
# coefficients at element nodes: (maxN, element, level, grain); Kf, dKf:
# the vertical-diffusivity shape Kappa_v(z)/Kappa_v and its derivative in
# z/H (1 and 0 without a profile)
Vel_spec["el_z"] = float64[:, :, :, ::1]  # z/H
Vel_spec["el_U"] = float64[:, :, :, ::1]
Vel_spec["el_V"] = float64[:, :, :, ::1]
Vel_spec["el_Ws"] = float64[:, :, :, ::1]
Vel_spec["el_dWs"] = float64[:, :, :, ::1]  # d Ws / d(z/H)
Vel_spec["el_Kf"] = float64[:, :, :, ::1]
Vel_spec["el_dKf"] = float64[:, :, :, ::1]  # d Kf / d(z/H)
_NODE_FIELDS = ("el_z", "el_U", "el_V", "el_Ws", "el_dWs", "el_Kf", "el_dKf")
# Profile partition (profile_partition) and the fits on its pieces, in the
# piece coordinate: winds, settling speeds per grain, Kappa_v
Vel_spec["part"] = float64[::1]
Vel_spec["M_p"] = int64[::1]  # interpolation size of each piece (fit_sizes)
Vel_spec["cU_p"] = float64[:, ::1]  # (piece, M)
Vel_spec["cV_p"] = float64[:, ::1]
Vel_spec["cW_p"] = float64[:, :, ::1]  # (grain, piece, M)
Vel_spec["cK_p"] = float64[:, ::1]
# met fit tolerance of the partition (choose_partition), and the one it
# started from (larger when the automatic tolerance was loosened)
Vel_spec["fit_tol"] = float64
Vel_spec["fit_tol0"] = float64
# the same above the plume top (upper_partition), to the highest column top
Vel_spec["part_up"] = float64[::1]
Vel_spec["M_pu"] = int64[::1]
Vel_spec["cU_pu"] = float64[:, ::1]  # (piece, M)
Vel_spec["cV_pu"] = float64[:, ::1]
Vel_spec["cW_pu"] = float64[:, :, ::1]  # (grain, piece, M)
Vel_spec["cK_pu"] = float64[:, ::1]
Vel_spec["fit_tol_up"] = float64
Vel_spec["fit_tol_up0"] = float64

# Largest layer-element thickness (z/H); fine grains are split into thirds.
ELEMENT_MAX_FRACTION = 1.0 / 3.0

# Most lower-domain elements of a grain class (as in the Fortran code).
MAX_ELEMENTS = 128

# Most elements above the plume top of a grain class (upper_elements).
MAX_UP = 96

# The elements above the plume top end where the grain class's mean mode
# has decayed by exp(-(log(1/epsilon) + UPPER_MARGIN)) (or at z_top), with
# a break where it has decayed by exp(-UPPER_LAYER) (decay_heights).  On
# Hekla (epsilon = 1e-8) the margin 2 puts the solution within 1e-13 of a
# column ending at exp(-40).
UPPER_MARGIN = 2.0
UPPER_LAYER = 5.0

# A fit is accepted only if the mean of its errors over the piece, with
# their signs (_met_fit_errors and _kappa_v_fit_errors bias), is at most
# MET_FIT_BIAS times the tolerance: a systematic error moves the deposit,
# and the fits of least degree are the most biased (the chord of the convex
# settling speed or K-profile, a low-degree fit across a kink).
MET_FIT_BIAS = 0.1

# A profile is dense (dense_profile) with more than MET_LEVELS_EXACT met
# levels below the plume top.  The partition breaks at every level of a
# profile that is not (fixed_levels), so the winds (linear between levels)
# are exact; a dense profile is merged into pieces.  Pressure-level data
# have at most 42 levels in all (ERA5 37, GFS 41, MERRA-2 42), so they are
# never dense.
MET_LEVELS_EXACT = MAX_ELEMENTS // 2

# The automatic met fit tolerance (solver.met_fit_tol = 0, start_fit_tol):
# MET_FIT_EPS_FACTOR epsilon, at least DENSE_FIT_TOL for a dense profile,
# loosened tenfold up to MET_FIT_TOL_MAX while the profiles need more than
# MAX_ELEMENTS pieces (choose_partition).
MET_FIT_EPS_FACTOR = 100.0
DENSE_FIT_TOL = 1e-4
MET_FIT_TOL_MAX = 1e-3

# banded_element_cost: the time of a banded element solve at N = 64 against
# the degree of its profiles, relative to degree 1.  The Fortran code's
# constants, so that both codes choose the same partition.
COST_C0, COST_C1, COST_C2 = 0.81, 0.19, 0.0059

# cost_partition's dynamic programming: pieces span at most this many
# neighbouring candidate points.
COST_DP_SPAN = 32


@njit(cache=True)
def settling_lengths(parameters, Ws_H):
    """Settling-diffusion length a / Ws(H) (in z/H) for each grain class,
    with a = kappa_v / (Ws_scale H) the dimensionless vertical diffusivity.
    Concentration changes over this length above the plume top, just below
    it, and next to the ground."""
    bins = parameters.grains.bins
    delta = np.ones(bins, dtype=np.float64)
    rPe = 1.0 / parameters.model.Peclet_number
    R = parameters.model.Diffusion_ratio
    for ig in range(bins):
        a = rPe * parameters.model.Velocity_ratio[ig] / R
        if Ws_H[ig] > 0:
            delta[ig] = a / Ws_H[ig]
    return delta


@njit(cache=True)
def element_layout(eta, zl, zu):
    """Element breakpoints 0 = b[0] < ... < b[n] = 1 (z/H) of the lower
    domain for layer thickness eta and emission profiles on [zl[m], zu[m]]
    (z/H).  Fixed points: 0, 1 and every end of a profile inside (0, 1),
    where the source has a jump or a kink.  Layer points: eta above the
    ground, eta either side of each such end, and 1 - eta when a profile
    reaches z = H; each is kept only if it is at least eta/2 from every
    point already kept.  With zl = 0 and zu = 1 this is the three-element
    split 0, eta, 1 - eta, 1.  Same layout as the Fortran element_layout.
    """
    tiny_gap = 1e-6
    cand = np.zeros(2 + 4 * zl.size, dtype=np.float64)
    pts = np.zeros(2 + 2 * zl.size + cand.size, dtype=np.float64)  # fixed + layer points
    pts[0] = 0.0
    pts[1] = 1.0
    n_p = 2
    cand[0] = eta
    n_c = 1
    for m in range(zu.size):
        if zu[m] >= 1.0 - tiny_gap:
            cand[n_c] = 1.0 - eta
            n_c += 1
            break
    for m in range(zl.size):
        for end in range(2):
            z = zu[m] if end == 0 else zl[m]
            if z <= tiny_gap or z >= 1.0 - tiny_gap:
                continue
            if np.min(np.abs(pts[:n_p] - z)) <= tiny_gap:
                continue
            pts[n_p] = z
            n_p += 1
            cand[n_c] = z - eta
            cand[n_c + 1] = z + eta
            n_c += 2
    for i in range(n_c):
        t = cand[i]
        if t <= 0.0 or t >= 1.0:
            continue
        if np.min(np.abs(pts[:n_p] - t)) < 0.5 * eta:
            continue
        pts[n_p] = t
        n_p += 1
    return np.sort(pts[:n_p])


@njit(cache=True)
def kappa_v_points(physical):
    """Heights (m) where the pieces of the profile partition may end for the
    Kappa_v profile (empty for a constant): the Kappa_v_model's points (its
    kinks, the crossings of its closures and a grading towards the ground;
    Kappa_v_model_points) if built, else the points of its table (read from
    a file) or of the given profile, where the linearly interpolated profile
    has its kinks."""
    if physical.Kappa_v_model_points.size > 0:
        return physical.Kappa_v_model_points
    if physical.Kappa_v_model_z.size > 0:
        return physical.Kappa_v_model_z
    return physical.Kappa_v_z


@njit(cache=True)
def kappa_v_fit(physical, za, zb, H, M):
    """Chebyshev coefficients, in the element coordinate, of the Kappa_v
    shape interpolated on M Lobatto points of the element [za, zb] (z/H)."""
    xm = cheb_lobatto(M)
    z = (za + 0.5 * (zb - za) * (xm + 1)) * H
    return cheb_fit(np.ascontiguousarray(physical.Kappa_v_shape(z)))


@njit(cache=True)
def _kappa_v_fit_error(physical, za, zb, H, M):
    """Largest error of kappa_v_fit on [za, zb] relative to the shape, at
    the profile points inside (kappa_v_points), the midpoints between them
    and 4 M evenly spaced points; infinite if the fit is not positive
    there."""
    return _kappa_v_fit_errors(physical, za, zb, H, M)[0]


@njit(cache=True)
def _kappa_v_fit_errors(physical, za, zb, H, M):
    """(error, bias): the error of _kappa_v_fit_error, and the mean of
    these relative errors over the piece, with their signs (trapezoidal
    rule on the points; MET_FIT_BIAS); both infinite if the fit is not
    positive."""
    c = kappa_v_fit(physical, za, zb, H, M)
    zp = kappa_v_points(physical) / H
    inside = zp[(zp > za) & (zp < zb)]
    n_even = 4 * M
    zs = np.empty(n_even + 1 + 2 * inside.size, dtype=np.float64)
    for i in range(n_even + 1):
        zs[i] = za + (zb - za) * i / n_even
    n = n_even + 1
    for i in range(inside.size):
        zs[n] = inside[i]
        lo = za if i == 0 else inside[i - 1]
        zs[n + 1] = 0.5 * (lo + inside[i])
        n += 2
    zs = zs[:n]
    exact = physical.Kappa_v_shape(zs * H)
    fit = cheb_eval(c, np.ascontiguousarray(2.0 * (zs - za) / (zb - za) - 1.0))
    if np.min(fit) <= 0.0:
        return np.inf, np.inf
    e = (fit - exact) / exact
    return np.max(np.abs(e)), _signed_mean(_mean_weights(zs), e)


@njit(cache=True)
def _mean_weights(z):
    """Weights, summing to 1, of the trapezoidal rule for the mean over
    [min(z), max(z)] of a function sampled at the points z (in any order;
    repeated points share their weight)."""
    n = z.size
    idx = np.argsort(z, kind="mergesort")
    wq = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        h = 0.5 * (z[idx[i + 1]] - z[idx[i]])
        wq[idx[i]] += h
        wq[idx[i + 1]] += h
    return wq / (z[idx[n - 1]] - z[idx[0]])


@njit(cache=True)
def _signed_mean(wq, e):
    s = 0.0
    for i in range(e.size):
        s += wq[i] * e[i]
    return abs(s)


@njit(cache=True)
def grid_winds(parameters, Met, z):
    """The winds at the heights z (m), relative to U_scale, along x and y:
    those of the met data, to true east and north, on the UTM grid."""
    U_scale = parameters.met.U_scale
    src = parameters.source
    c, s = grid_north(src.latitude, src.longitude, src.utmcode)
    U = Met.wind_U_array(z, U_scale)
    V = Met.wind_V_array(z, U_scale)
    return np.ascontiguousarray(c * U - s * V), np.ascontiguousarray(s * U + c * V)


@njit(cache=True)
def _met_fit_error(parameters, Met, za, zb, H, M):
    """Largest error of the winds (relative to U_scale) and of every grain's
    settling speed (relative to itself) interpolated on M Lobatto points of
    the piece [za, zb] (z/H), at the met levels inside, the midpoints
    between them and 4 M evenly spaced points."""
    return _met_fit_errors(parameters, Met, za, zb, H, M)[0]


@njit(cache=True)
def _met_fit_errors(parameters, Met, za, zb, H, M):
    """(error, bias): the error of _met_fit_error, and the largest mean of
    these errors over the piece, with their signs (trapezoidal rule on the
    points), of the winds and settling speeds (MET_FIT_BIAS)."""
    Ws_scale = parameters.met.Ws_scale
    xm = cheb_lobatto(M)
    zm = (za + 0.5 * (zb - za) * (xm + 1)) * H
    zp = Met.z_data / H
    inside = zp[(zp > za) & (zp < zb)]
    n_even = 4 * M
    zs = np.empty(n_even + 1 + 2 * inside.size, dtype=np.float64)
    for i in range(n_even + 1):
        zs[i] = za + (zb - za) * i / n_even
    n = n_even + 1
    for i in range(inside.size):
        zs[n] = inside[i]
        lo = za if i == 0 else inside[i - 1]
        zs[n + 1] = 0.5 * (lo + inside[i])
        n += 2
    zs = zs[:n]
    xs = np.ascontiguousarray(2.0 * (zs - za) / (zb - za) - 1.0)
    zsH = zs * H
    wq = _mean_weights(zs)
    Um, Vm = grid_winds(parameters, Met, zm)
    Us, Vs = grid_winds(parameters, Met, zsH)
    e = cheb_eval(cheb_fit(Um), xs) - Us
    err = np.max(np.abs(e))
    bias = _signed_mean(wq, e)
    e = cheb_eval(cheb_fit(Vm), xs) - Vs
    err = max(err, np.max(np.abs(e)))
    bias = max(bias, _signed_mean(wq, e))
    wm = Met.settling_speed_array(parameters, zm, Ws_scale)
    ws = Met.settling_speed_array(parameters, zsH, Ws_scale)
    for ig in range(parameters.grains.bins):
        c = cheb_fit(np.ascontiguousarray(wm[:, ig]))
        w = np.ascontiguousarray(ws[:, ig])
        e = (cheb_eval(c, xs) - w) / w
        err = max(err, np.max(np.abs(e)))
        bias = max(bias, _signed_mean(wq, e))
    return err, bias


@njit(cache=True)
def fit_sizes(M):
    """The interpolation sizes tried on a piece of the partition: 2, 3, 5,
    9, 17, ... (degree 1, 2, 4, 8, ...) up to M, and M."""
    out = np.zeros(32, dtype=np.int64)
    out[0] = 2
    n = 1
    m = 3
    while m < M:
        out[n] = m
        n += 1
        m = 2 * m - 1
    out[n] = M
    return out[: n + 1]


@njit(cache=True)
def _piece_fit_size(parameters, Met, za, zb, H, M, has_K, tol):
    """The smallest interpolation size (fit_sizes) with which the profiles on
    [za, zb] are accurate: the winds and every grain's settling speed within
    tol and their bias within MET_FIT_BIAS tol (_met_fit_errors), and with
    has_K the Kappa_v shape too (positive, _kappa_v_fit_errors); 0 if none
    is."""
    sizes = fit_sizes(M)
    for i in range(sizes.size):
        m = sizes[i]
        err, bias = _met_fit_errors(parameters, Met, za, zb, H, m)
        if err > tol or bias > MET_FIT_BIAS * tol:
            continue
        if has_K:
            err, bias = _kappa_v_fit_errors(parameters.physical, za, zb, H, m)
            if err > tol or bias > MET_FIT_BIAS * tol:
                continue
        return m
    return 0


@njit(cache=True)
def dense_profile(Met, H):
    """Whether the met profile is dense: more than MET_LEVELS_EXACT levels
    below the plume top H (m), not counting the lowest, below which the
    profiles continue the first interval's line."""
    return fixed_candidates(Met, H).size > MET_LEVELS_EXACT


@njit(cache=True)
def fixed_candidates(Met, H):
    """The met levels inside (0, 1) (z/H) but the lowest."""
    tiny_gap = 1e-6
    z = Met.z_data[1:] / H
    return z[(z > tiny_gap) & (z < 1.0 - tiny_gap)].copy()


@njit(cache=True)
def fixed_levels(Met, H):
    """The met levels (z/H, ascending) that the partition takes as
    boundaries: every level inside (0, 1) but the lowest, so the winds are
    exact; none for a dense profile (dense_profile)."""
    z = fixed_candidates(Met, H)
    if z.size > MET_LEVELS_EXACT:
        return np.zeros(0, dtype=np.float64)
    return z


@njit(cache=True)
def start_fit_tol(parameters, Met, H):
    """The met fit tolerance: solver.met_fit_tol, or when it is 0
    (automatic) MET_FIT_EPS_FACTOR epsilon, at least DENSE_FIT_TOL for a
    dense profile (dense_profile)."""
    if parameters.solver.met_fit_tol > 0.0:
        return parameters.solver.met_fit_tol
    tol = MET_FIT_EPS_FACTOR * parameters.solver.epsilon
    if dense_profile(Met, H):
        tol = max(tol, DENSE_FIT_TOL)
    return tol


@njit(cache=True)
def choose_partition(parameters, Met, H, M):
    """The profile partition (cost_partition with
    solver.partition_by_cost(), else profile_partition) at the tolerance
    start_fit_tol: (p, sizes, tol, tol0), tol the tolerance used and tol0
    the one it started from.  The automatic tolerance (solver.met_fit_tol =
    0) is loosened tenfold while the profiles would need more than
    MAX_ELEMENTS pieces, as a dense profile (a radiosonde) can, up to
    MET_FIT_TOL_MAX; a set met_fit_tol is used as it is."""
    tol0 = start_fit_tol(parameters, Met, H)
    tol = tol0
    while True:
        if parameters.solver.partition_by_cost():
            p, ms, ok = cost_partition(parameters, Met, H, M, tol)
        else:
            p, ms, ok = profile_partition(parameters, Met, H, M, tol)
        if ok:
            return p, ms, tol, tol0
        if parameters.solver.met_fit_tol > 0.0 or 10.0 * tol > MET_FIT_TOL_MAX * (1.0 + 1e-9):
            raise ValueError("too many lower-domain elements for the met profiles "
                             "(raise solver.met_fit_tol or met_cheb_N)")
        tol = 10.0 * tol


@njit(cache=True)
def profile_partition(parameters, Met, H, M, tol):
    """Partition 0 = p[0] < ... < p[n] = 1 (z/H) of the lower domain on which
    the profiles are represented, the interpolation size of each piece, and
    whether it was completed: (p, sizes, ok).  It starts from the met levels
    that must be boundaries (fixed_levels: every level below the plume top
    unless the profile is dense), so the winds are exact.  A piece takes the
    smallest size in fit_sizes(M) with which the profiles are accurate
    (_piece_fit_size: the winds and every grain's settling speed within tol
    and unbiased, with a Kappa_v profile its shape too); a piece that is
    not accurate even with M points is split at the met level or Kappa_v
    point (kappa_v_points) nearest its middle.  The data
    are linear between their points, so a piece with none inside is
    accurate with few points.  Low degrees keep the coefficients easy to
    resolve, and the partition depends only on the profiles, so every
    element layout built on it (layers, emission ends, ensembles) has the
    same coefficients.  ok is False (and the partition incomplete) where the
    profiles need more than MAX_ELEMENTS pieces.  Same partition as the
    Fortran profile_partition."""
    tiny_gap = 1e-6
    has_K = parameters.physical.has_Kappa_v_profile()
    zk = kappa_v_points(parameters.physical) if has_K else np.zeros(0, dtype=np.float64)
    zp = np.concatenate((Met.z_data, zk)) / H
    pts = np.zeros(MAX_ELEMENTS + 1, dtype=np.float64)
    ms = np.zeros(MAX_ELEMENTS, dtype=np.int64)
    zf = fixed_levels(Met, H)
    pts[1 : zf.size + 1] = zf
    pts[zf.size + 1] = 1.0
    n = zf.size + 2
    e = 0
    while e < n - 1:
        za = pts[e]
        zb = pts[e + 1]
        m = _piece_fit_size(parameters, Met, za, zb, H, M, has_K, tol)
        if m > 0:
            ms[e] = m
            e += 1
            continue
        best = -1.0
        mid = 0.5 * (za + zb)
        for i in range(zp.size):
            if zp[i] > za + tiny_gap and zp[i] < zb - tiny_gap:
                if best < 0.0 or abs(zp[i] - mid) < abs(best - mid):
                    best = zp[i]
        if best < 0.0:
            ms[e] = M
            e += 1
            continue
        if n == MAX_ELEMENTS + 1:
            return pts[:n].copy(), ms[: n - 1].copy(), False
        pts[e + 2 : n + 1] = pts[e + 1 : n].copy()
        pts[e + 1] = best
        n += 1
    return pts[:n].copy(), ms[: n - 1].copy(), True


@njit(cache=True)
def banded_element_cost(m):
    """Relative time of a banded element solve with profiles of degree m."""
    return COST_C0 + COST_C1 * m + COST_C2 * m * m


@njit(cache=True)
def _nearest_middle(zc, use, za, zb):
    """Index of the point of zc[use] inside (za, zb) nearest its middle; -1
    if there is none."""
    tiny_gap = 1e-6
    mid = 0.5 * (za + zb)
    best = -1
    for i in range(zc.size):
        if use[i] and zc[i] > za + tiny_gap and zc[i] < zb - tiny_gap:
            if best < 0 or abs(zc[i] - mid) < abs(zc[best] - mid):
                best = i
    return best


@njit
def _cost_split(parameters, Met, H, M, has_K, tol, zc, fixed, za, zb):
    """The pieces of [za, zb], (points, sizes, cost), by cost-aware
    bisection: first at the fixed candidates, then at the candidate nearest
    the middle of a piece that is not accurate, or whose halves, split the
    same way, cost less than it (a piece costing at most two of the cheapest
    is not split)."""
    best = _nearest_middle(zc, fixed, za, zb)
    mq = 0
    cost = np.inf
    if best < 0:
        mq = _piece_fit_size(parameters, Met, za, zb, H, M, has_K, tol)
        best = _nearest_middle(zc, np.ones(zc.size, dtype=np.bool_), za, zb)
        if best < 0 and mq == 0:
            mq = M
        if mq > 0:
            cost = banded_element_cost(mq - 1)
            if best < 0 or cost <= 2.0 * banded_element_cost(1):
                return np.array([za, zb]), np.array([mq]), cost
    pl, sl, cl = _cost_split(parameters, Met, H, M, has_K, tol, zc, fixed, za, zc[best])
    pr, sr, cr = _cost_split(parameters, Met, H, M, has_K, tol, zc, fixed, zc[best], zb)
    if cl + cr < cost:
        return np.concatenate((pl, pr[1:])), np.concatenate((sl, sr)), cl + cr
    return np.array([za, zb]), np.array([mq]), cost


@njit(cache=True)
def _least_cost(parameters, Met, H, M, has_K, tol, zc, fixed, bound):
    """The least-cost partition, (points, sizes, cost), with pieces of at
    most COST_DP_SPAN candidate intervals and no fixed candidate inside, by
    dynamic programming over the candidates zc; pieces that cannot lead to a
    cost below bound are not tried (cost infinite if none can)."""
    L = zc.size - 1
    best = np.full(L + 1, np.inf)
    best[0] = 0.0
    prev = np.zeros(L + 1, dtype=np.int64)
    size = np.full(L + 1, M)
    for j in range(1, L + 1):
        for i in range(j - 1, max(0, j - COST_DP_SPAN) - 1, -1):
            if best[i] + banded_element_cost(1) < bound:
                mq = _piece_fit_size(parameters, Met, zc[i], zc[j], H, M, has_K, tol)
                if mq == 0:
                    if i < j - 1:
                        break
                    mq = M
                c = best[i] + banded_element_cost(mq - 1)
                if c < best[j]:
                    best[j] = c
                    prev[j] = i
                    size[j] = mq
            if fixed[i]:
                break
    if not best[L] < bound:
        return zc[:1].copy(), size[:0].copy(), np.inf
    n = 0
    j = L
    while j > 0:
        n += 1
        j = prev[j]
    p = np.empty(n + 1, dtype=np.float64)
    ms = np.empty(n, dtype=np.int64)
    p[0] = zc[0]
    j = L
    for q in range(n - 1, -1, -1):
        p[q + 1] = zc[j]
        ms[q] = size[j]
        j = prev[j]
    return p, ms, best[L]


@njit(cache=True)
def cost_partition(parameters, Met, H, M, tol):
    """As profile_partition, but the partition whose elements the banded
    solver solves in the least time (banded_element_cost): (p, sizes, ok).

    Its points are met levels and Kappa_v points, every met level of a
    profile that is not dense among them (fixed_levels), and every piece is
    accurate (_piece_fit_size), as there.  An element's time grows with its
    bandwidth, so one piece of high degree can cost more than several of low
    degree.  The cheaper result of two searches is taken: dynamic programming
    over the candidates, for pieces spanning at most COST_DP_SPAN of their
    intervals (each piece ending at a candidate is extended downwards until
    it is no longer accurate), and a cost-aware bisection (_cost_split),
    which finds the long pieces of dense, smooth profiles that the cap
    excludes.  Same partition as the Fortran cost_partition."""
    tiny_gap = 1e-6
    has_K = parameters.physical.has_Kappa_v_profile()
    zk = kappa_v_points(parameters.physical) if has_K else np.zeros(0, dtype=np.float64)
    zp = np.sort(np.concatenate((Met.z_data, zk)) / H)
    # candidates 0 = zc[0] < ... < zc[-1] = 1, at least tiny_gap apart
    zc = np.zeros(zp.size + 2, dtype=np.float64)
    n = 1
    for z in zp:
        if z > tiny_gap and z < 1.0 - tiny_gap and z - zc[n - 1] > tiny_gap:
            zc[n] = z
            n += 1
    zc[n] = 1.0
    zc = zc[: n + 1].copy()
    # those that must be boundaries
    zf = fixed_levels(Met, H)
    fixed = np.zeros(n + 1, dtype=np.bool_)
    fixed[0] = True
    fixed[n] = True
    for i in range(1, n):
        fixed[i] = np.any(np.abs(zf - zc[i]) <= tiny_gap)
    ps, ss, cs = _cost_split(parameters, Met, H, M, has_K, tol, zc, fixed, 0.0, 1.0)
    p, ms, c = _least_cost(parameters, Met, H, M, has_K, tol, zc, fixed, cs)
    if not c < cs:
        p, ms = ps, ss
    return p, ms, ms.size <= MAX_ELEMENTS


@njit(cache=True)
def merge_breakpoints(b, part):
    """The breakpoints b with the partition points added (a point of b within
    1e-6 of a partition point gives way to it)."""
    tiny_gap = 1e-6
    out = np.empty(b.size + part.size, dtype=np.float64)
    n = 0
    for i in range(part.size):
        out[n] = part[i]
        n += 1
    for i in range(b.size):
        if np.min(np.abs(part - b[i])) > tiny_gap:
            out[n] = b[i]
            n += 1
    return np.sort(out[:n])


@njit(cache=True)
def split_long(b, hmax):
    """The breakpoints b with every element longer than hmax split into
    equal parts, hmax loosened by 1.25 until at most MAX_ELEMENTS."""
    n = b.size - 1
    hm = hmax
    while True:
        no = 0
        for e in range(n):
            no += max(1, int(np.ceil((b[e + 1] - b[e]) / hm - 1e-9)))
        if no <= MAX_ELEMENTS:
            break
        hm = hm * 1.25
    out = np.empty(no + 1, dtype=np.float64)
    out[0] = b[0]
    k = 0
    for e in range(n):
        h = b[e + 1] - b[e]
        m = max(1, int(np.ceil(h / hm - 1e-9)))
        for i in range(1, m):
            k += 1
            out[k] = b[e] + h * float(i) / float(m)
        k += 1
        out[k] = b[e + 1]
    return out


@njit(cache=True)
def piece_of(part, za, zb):
    """Index of the piece of the partition that holds the element [za, zb]."""
    mid = 0.5 * (za + zb)
    q = 0
    while q < part.size - 2 and mid >= part[q + 1]:
        q += 1
    return q


@njit(cache=True)
def element_breakpoints(parameters, delta, part):
    """Lower-domain element layout per grain: (n_el, breakpoints).

    The lower domain is split into elements with
    layers of thickness eta = min(element_factor * delta,
    ELEMENT_MAX_FRACTION) at the ground and below the plume top, and, with
    solver.emission_breakpoints, element boundaries at the ends of the
    emission profile inside the plume and of every band of it that is cut
    out (model.emission_ends; element_layout).  For coarse grains
    eta is small and the thin layers lie in their own elements; for fine
    grains the equal split still pays, because the dense solve cost grows as
    N^3.  The points of the profile partition part (profile_partition)
    are added, so that every element lies in one piece of it, and elements
    longer than element_split * delta are split (split_long).  bps has one row per
    grain and max(n_el) + 1 columns; row ig holds n_el[ig] + 1 points."""
    bins = parameters.grains.bins
    H = parameters.source.PlumeHeight
    n_el = np.ones(bins, dtype=np.int64)
    tmp = np.zeros((bins, MAX_ELEMENTS + 1), dtype=np.float64)
    c = parameters.solver.element_factor
    split = parameters.solver.element_split
    for ig in range(bins):
        eta = min(c * delta[ig], ELEMENT_MAX_FRACTION)
        if parameters.solver.emission_breakpoints:
            # the emitted bands: lower to the cut less the gaps (one band,
            # lower to upper, when the cut is below the emission: no source)
            zl, zu = parameters.model.emission_ends(ig, parameters.emission.lower[ig],
                                                    parameters.emission.upper[ig])
            zl = zl / H
            zu = zu / H
        else:
            zl = np.zeros(1, dtype=np.float64)
            zu = np.ones(1, dtype=np.float64)
        b = element_layout(eta, zl, zu)
        if b.size - 1 > MAX_ELEMENTS:
            raise ValueError("too many lower-domain elements for the emission breakpoints")
        b = merge_breakpoints(b, part)
        if b.size - 1 > MAX_ELEMENTS:
            raise ValueError("too many lower-domain elements for the emission breakpoints "
                             "and the profile partition")
        if split > 0 and split * delta[ig] < 1.0:
            b = split_long(b, split * delta[ig])
        n_el[ig] = b.size - 1
        tmp[ig, : b.size] = b
    nmax = np.max(n_el)
    bps = np.ascontiguousarray(tmp[:, : nmax + 1])
    return n_el, bps


@njit(cache=True)
def _decay_rate(parameters, Met, ig, a, zz, zcap, H, has_K):
    """Ws/(a Kf) at zz (z/H) for grain class ig, held constant above zcap."""
    zc = np.array([min(zcap, zz) * H])
    w = Met.settling_speed_array(parameters, zc, parameters.met.Ws_scale)[0, ig]
    kf = parameters.physical.Kappa_v_shape(zc)[0] if has_K else 1.0
    return w / (a * kf)


@njit(cache=True)
def decay_heights(parameters, Met, H, margin):
    """Where the mean mode of each grain class has decayed above the plume
    top: (zt, z5), in z/H.  Above z = H it decays as exp(-I(z)),
    I = int_1^z Ws/(a Kf) d(z/H) (a Kf: the dimensionless vertical
    diffusivity).  zt is where I = log(1/epsilon) + margin, or
    max(solver.z_top, 1.5 H) if that is lower (the profiles are held
    constant above it); z5 where I = UPPER_LAYER (-1 if above zt).  I by
    the trapezoidal rule in steps of 1/20 of the local e-folding length."""
    bins = parameters.grains.bins
    zcap = max(parameters.solver.z_top, 1.5 * H) / H
    decay = np.log(1.0 / parameters.solver.epsilon) + margin
    rPe = 1.0 / parameters.model.Peclet_number
    R = parameters.model.Diffusion_ratio
    has_K = parameters.physical.has_Kappa_v_profile()
    zt = np.full(bins, zcap)
    z5 = np.full(bins, -1.0)
    for ig in range(bins):
        a = rPe * parameters.model.Velocity_ratio[ig] / R
        z = 1.0
        I = 0.0
        r0 = _decay_rate(parameters, Met, ig, a, z, zcap, H, has_K)
        while z < zcap:
            hs = min(0.05 / max(r0, np.finfo(np.float64).tiny), zcap - z)
            r1 = _decay_rate(parameters, Met, ig, a, z + hs, zcap, H, has_K)
            dI = 0.5 * hs * (r0 + r1)
            if z5[ig] < 0.0 and I + dI >= UPPER_LAYER:
                z5[ig] = z + hs * (UPPER_LAYER - I) / dI
            if I + dI >= decay:
                zt[ig] = min(zcap, z + hs * (decay - I) / dI)
                break
            I += dI
            z += hs
            r0 = r1
    return zt, z5


@njit(cache=True)
def upper_partition(parameters, Met, H, M, zt, tol):
    """Partition 1 = p[0] < ... < p[n] = zt (z/H) of the column above the
    plume top on which the profiles are fitted, the interpolation size of
    each piece, and whether it was completed: (p, sizes, ok).  As
    profile_partition: from the met levels inside (all of them, unless
    there are more than MET_LEVELS_EXACT), a piece that no size in
    fit_sizes(M) fits within tol being split at the met level or Kappa_v
    point nearest its middle.  ok is False (and the partition incomplete)
    where that needs more than MAX_UP pieces.  Same partition as the
    Fortran upper_partition."""
    tiny_gap = 1e-6
    has_K = parameters.physical.has_Kappa_v_profile()
    zk = kappa_v_points(parameters.physical) if has_K else np.zeros(0, dtype=np.float64)
    zp = np.concatenate((Met.z_data, zk)) / H
    z = Met.z_data / H
    zf = z[(z > 1.0 + tiny_gap) & (z < zt - tiny_gap)].copy()
    if zf.size > MET_LEVELS_EXACT:
        zf = np.zeros(0, dtype=np.float64)
    pts = np.zeros(MAX_UP + 1, dtype=np.float64)
    ms = np.zeros(MAX_UP, dtype=np.int64)
    pts[0] = 1.0
    pts[1 : zf.size + 1] = zf
    pts[zf.size + 1] = zt
    n = zf.size + 2
    e = 0
    while e < n - 1:
        za = pts[e]
        zb = pts[e + 1]
        m = _piece_fit_size(parameters, Met, za, zb, H, M, has_K, tol)
        if m > 0:
            ms[e] = m
            e += 1
            continue
        best = -1.0
        mid = 0.5 * (za + zb)
        for i in range(zp.size):
            if zp[i] > za + tiny_gap and zp[i] < zb - tiny_gap:
                if best < 0.0 or abs(zp[i] - mid) < abs(best - mid):
                    best = zp[i]
        if best < 0.0:
            ms[e] = M
            e += 1
            continue
        if n == MAX_UP + 1:
            return pts[:n].copy(), ms[: n - 1].copy(), False
        pts[e + 2 : n + 1] = pts[e + 1 : n].copy()
        pts[e + 1] = best
        n += 1
    return pts[:n].copy(), ms[: n - 1].copy(), True


@njit(cache=True)
def choose_upper_partition(parameters, Met, H, M, zt, fit_tol):
    """The upper partition (upper_partition) to zt at the lower partition's
    tolerance fit_tol: (p, sizes, tol, tol0).  For an automatic tolerance
    (solver.met_fit_tol = 0) at least DENSE_FIT_TOL for a profile dense
    above the plume top, and loosened tenfold up to MET_FIT_TOL_MAX while it
    needs more than MAX_UP pieces, as choose_partition."""
    tiny_gap = 1e-6
    auto = parameters.solver.met_fit_tol <= 0.0
    tol = fit_tol
    z = Met.z_data / H
    if auto and np.sum((z > 1.0 + tiny_gap) & (z < zt - tiny_gap)) > MET_LEVELS_EXACT:
        tol = max(tol, DENSE_FIT_TOL)
    tol0 = tol
    while True:
        p, ms, ok = upper_partition(parameters, Met, H, M, zt, tol)
        if ok:
            return p, ms, tol, tol0
        if not auto or 10.0 * tol > MET_FIT_TOL_MAX * (1.0 + 1e-9):
            raise ValueError("too many elements above the plume top for the met profiles "
                             "(raise solver.met_fit_tol)")
        tol = 10.0 * tol


@njit(cache=True)
def _piece_fits(parameters, Met, H, M, part, sizes):
    """Chebyshev fits of the winds, every grain's settling speed and the
    Kappa_v shape (0 without a profile) on each piece of the partition part,
    in the piece coordinate, with sizes[q] points: (cU, cV, cW, cK), cW per
    grain."""
    bins = parameters.grains.bins
    Ws_scale = parameters.met.Ws_scale
    has_K = parameters.physical.has_Kappa_v_profile()
    n_p = part.size - 1
    cU = np.zeros((n_p, M), dtype=np.float64)
    cV = np.zeros((n_p, M), dtype=np.float64)
    cW = np.zeros((bins, n_p, M), dtype=np.float64)
    cK = np.zeros((n_p, M), dtype=np.float64)
    for q in range(n_p):
        pa = part[q]
        pb = part[q + 1]
        mq = sizes[q]
        zm = (pa + 0.5 * (pb - pa) * (cheb_lobatto(mq) + 1)) * H
        Um, Vm = grid_winds(parameters, Met, zm)
        cU[q, :mq] = cheb_fit(Um)
        cV[q, :mq] = cheb_fit(Vm)
        Ws_m = Met.settling_speed_array(parameters, zm, Ws_scale)
        for ig in range(bins):
            cW[ig, q, :mq] = cheb_fit(np.ascontiguousarray(Ws_m[:, ig]))
        if has_K:
            cK[q, :mq] = kappa_v_fit(parameters.physical, pa, pb, H, mq)
    return cU, cV, cW, cK


@njit(cache=True)
def _velocities(parameters, Met, margin):
    """The attributes of VelocityContainer but N and the coefficients at the
    nodes (_node_coefficients), in the order of Vel_spec."""
    bins = parameters.grains.bins
    Ws_scale = parameters.met.Ws_scale
    H = parameters.source.PlumeHeight
    tiny_gap = 1e-6

    # The met data are piecewise linear in z; used directly as ODE
    # coefficients they limit Chebyshev convergence to an algebraic
    # rate.  They are interpolated by Chebyshev polynomials instead, on
    # the pieces of the profile partitions below and above the plume
    # top.
    M = parameters.solver.met_cheb_N
    has_K = parameters.physical.has_Kappa_v_profile()
    K_H = parameters.physical.Kappa_v_shape(np.array([H]))[0] if has_K else 1.0

    # The concentration changes over the settling-diffusion length
    # kappa_v / Ws next to the ground and the plume top; the element
    # layers have that thickness (with the diffusivity at z = H).
    Ws_H = Met.settling_speed_array(parameters, np.array([H]), Ws_scale)[0, :] / K_H
    delta = settling_lengths(parameters, Ws_H)

    # Lower domain: the profile partition and the fits of the met
    # profiles and the Kappa_v shape on each piece
    part, M_p, fit_tol, fit_tol0 = choose_partition(parameters, Met, H, M)
    cU_p, cV_p, cW_p, cK_p = _piece_fits(parameters, Met, H, M, part, M_p)

    # Above the plume top: the column tops, the upper partition (to the
    # highest top) and its fits
    zt, z5 = decay_heights(parameters, Met, H, margin)
    part_up, M_pu, fit_tol_up, fit_tol_up0 = choose_upper_partition(
        parameters, Met, H, M, np.max(zt), fit_tol)
    cU_pu, cV_pu, cW_pu, cK_pu = _piece_fits(parameters, Met, H, M, part_up, M_pu)

    # The elements: below the plume top, then above it, to zt, with a
    # break at z5
    n_el, bps_low = element_breakpoints(parameters, delta, part)
    nup = np.zeros(bins, dtype=np.int64)
    top_U = np.zeros(bins, dtype=np.float64)
    top_V = np.zeros(bins, dtype=np.float64)
    top_W = np.zeros(bins, dtype=np.float64)
    top_K = np.ones(bins, dtype=np.float64)
    tmp = np.zeros((bins, MAX_ELEMENTS + MAX_UP + 1), dtype=np.float64)
    for ig in range(bins):
        inner = part_up[(part_up > 1.0 + tiny_gap) & (part_up < zt[ig] - tiny_gap)]
        extra = 0
        if z5[ig] > 1.0 + tiny_gap and z5[ig] < zt[ig] - tiny_gap:
            if np.min(np.abs(part_up - z5[ig])) > tiny_gap:
                extra = 1
        pts = np.empty(inner.size + 2 + extra, dtype=np.float64)
        pts[0] = 1.0
        pts[1 : inner.size + 1] = inner
        pts[inner.size + 1] = zt[ig]
        if extra:
            pts[inner.size + 2] = z5[ig]
        pts = np.sort(pts)
        n = pts.size - 1
        if n > MAX_UP:
            raise ValueError("too many elements above the plume top")
        nup[ig] = n
        ne = n_el[ig]
        tmp[ig, : ne + 1] = bps_low[ig, : ne + 1]
        tmp[ig, ne : ne + n + 1] = pts
        # the profiles at the top
        q = piece_of(part_up, pts[n - 1], pts[n])
        pa = part_up[q]
        pb = part_up[q + 1]
        xp = np.array([2.0 * (zt[ig] - pa) / (pb - pa) - 1.0])
        top_U[ig] = cheb_eval(np.ascontiguousarray(cU_pu[q, :]), xp)[0]
        top_V[ig] = cheb_eval(np.ascontiguousarray(cV_pu[q, :]), xp)[0]
        top_W[ig] = cheb_eval(np.ascontiguousarray(cW_pu[ig, q, :]), xp)[0]
        if has_K:
            top_K[ig] = cheb_eval(np.ascontiguousarray(cK_pu[q, :]), xp)[0]
    n_max = np.max(n_el + nup)
    bps = np.ascontiguousarray(tmp[:, : n_max + 1])
    return (n_el, nup, bps, top_U, top_V, top_W, top_K, part, M_p, cU_p, cV_p, cW_p, cK_p,
            fit_tol, fit_tol0, part_up, M_pu, cU_pu, cV_pu, cW_pu, cK_pu, fit_tol_up, fit_tol_up0)


@njit(cache=True)
def _node_coefficients(vel, x, has_K):
    """The coefficients at the nodes x[:N, k] of the levels (ChebContainer.x)
    of every element of vel: (el_z, el_U, el_V, el_Ws, el_dWs, el_Kf,
    el_dKf)."""
    chebIts = vel.N.size
    maxN = x.shape[0]
    bins = vel.n_el.size
    n_max = np.max(vel.n_el + vel.nup)
    el_z = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
    el_U = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
    el_V = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
    el_Ws = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
    el_dWs = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
    el_Kf = np.ones((maxN, n_max, chebIts, bins), dtype=np.float64)
    el_dKf = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
    for ig in range(bins):
        for e in range(vel.n_el[ig] + vel.nup[ig]):
            za = vel.bps[ig, e]
            zb = vel.bps[ig, e + 1]
            # the piece of the partition (below or above the plume top)
            # that holds the element
            if e < vel.n_el[ig]:
                part = vel.part
                q = piece_of(part, za, zb)
                cK_e = np.ascontiguousarray(vel.cK_p[q, :])
                cU_e = np.ascontiguousarray(vel.cU_p[q, :])
                cV_e = np.ascontiguousarray(vel.cV_p[q, :])
                cW_e = np.ascontiguousarray(vel.cW_p[ig, q, :])
            else:
                part = vel.part_up
                q = piece_of(part, za, zb)
                cK_e = np.ascontiguousarray(vel.cK_pu[q, :])
                cU_e = np.ascontiguousarray(vel.cU_pu[q, :])
                cV_e = np.ascontiguousarray(vel.cV_pu[q, :])
                cW_e = np.ascontiguousarray(vel.cW_pu[ig, q, :])
            pa = part[q]
            pb = part[q + 1]
            cdK_e = cheb_deriv(cK_e)
            cdW_e = cheb_deriv(cW_e)
            for k in range(chebIts):
                N = vel.N[k]
                xe = np.ascontiguousarray(x[:N, k])
                zt_e = za + 0.5 * (zb - za) * (xe + 1)
                xp = np.ascontiguousarray(2.0 * (zt_e - pa) / (pb - pa) - 1.0)  # piece coordinate
                el_z[:N, e, k, ig] = zt_e
                el_U[:N, e, k, ig] = cheb_eval(cU_e, xp)
                el_V[:N, e, k, ig] = cheb_eval(cV_e, xp)
                el_Ws[:N, e, k, ig] = cheb_eval(cW_e, xp)
                el_dWs[:N, e, k, ig] = 2.0 / (pb - pa) * cheb_eval(cdW_e, xp)
                if has_K:
                    el_Kf[:N, e, k, ig] = cheb_eval(cK_e, xp)
                    el_dKf[:N, e, k, ig] = 2.0 / (pb - pa) * cheb_eval(cdK_e, xp)
    return el_z, el_U, el_V, el_Ws, el_dWs, el_Kf, el_dKf


@record(Vel_spec)
class VelocityContainer:
    """Met coefficients of the vertical ODEs at the Chebyshev collocation
    points of every level of the ladder, on the spectral elements of each
    grain class's column: n_el below the plume top (element_breakpoints),
    whose coefficients come from the fits on the profile partition (part,
    M_p, c*_p), and nup above it, to where the mean mode has decayed by
    exp(-(log(1/epsilon) + margin)) (decay_heights), with breaks where it
    has decayed by exp(-UPPER_LAYER) and at the points of the upper
    partition (part_up, M_pu, c*_pu), whose fits they use.  Above the column
    the profiles are frozen at its top (top_U, top_V, top_W, top_K), and
    core.top_decay gives the condition there.  margin: default UPPER_MARGIN.

    x: the collocation points of the levels (ChebContainer.x); if empty, the
    coefficients at the nodes (el_*) are left out: the banded solver
    (core.banded) takes them from the fits.
    """

    def __init__(self, parameters, Met, x, margin=UPPER_MARGIN):
        solver = parameters.solver
        self.N = 2 ** np.arange(solver.minN_log2, solver.maxN_log2 + 1, dtype=np.int64)
        for name in _NODE_FIELDS:
            setattr(self, name, np.zeros((0, 0, 0, 0)))
        fields = [name for name in Vel_spec if name != "N" and name not in _NODE_FIELDS]
        for name, value in zip(fields, _velocities(parameters, Met, float(margin))):
            setattr(self, name, value)
        if x.size > 0:
            has_K = parameters.physical.has_Kappa_v_profile()
            for name, value in zip(_NODE_FIELDS, _node_coefficients(self, x, has_K)):
                setattr(self, name, value)


# pylint: disable=E1101
VelocityContainer_type = VelocityContainer._numba_type_
