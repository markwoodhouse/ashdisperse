# -*- coding: utf-8 -*-
"""velocities.py

This module defines a container for velocities used in AshDisperse,
stored as a numba jitclass.
"""

from collections import OrderedDict

import numpy as np
from numba import complex128, float64, int64, njit
from numba.experimental import jitclass

from ..spectral.cheb import (ChebMat, cheb_deriv, cheb_eval, cheb_fit,
                             cheb_lobatto)

# pylint: disable=C0103


Vel_spec = OrderedDict()
Vel_spec["N"] = int64[::1]
Vel_spec["z"] = float64[:, :, :, ::1]
Vel_spec["U"] = float64[:, :, :, ::1]
Vel_spec["V"] = float64[:, :, :, ::1]
Vel_spec["Ws"] = float64[:, :, :, ::1]
Vel_spec["dWs"] = float64[:, :, :, ::1]
# vertical-diffusivity shape Kappa_v(z)/Kappa_v and its derivative in z/H
# (1 and 0 without a profile), structured as Ws
Vel_spec["Kf"] = float64[:, :, :, ::1]
Vel_spec["dKf"] = float64[:, :, :, ::1]
Vel_spec["ell"] = float64[::1]  # upper-domain map scale for each grain class
Vel_spec["Cheb_upper"] = complex128[:, :, ::1]  # (grain, output z > H, maxN)
# Lower-domain spectral elements (see element_breakpoints)
Vel_spec["n_el"] = int64[::1]  # number of lower-domain elements per grain (1 if element_factor == 0)
Vel_spec["bps"] = float64[:, ::1]  # (grain, max(n_el) + 1) element breakpoints in z/H
# coefficients at element nodes: (maxN, element, level, grain)
Vel_spec["el_z"] = float64[:, :, :, ::1]  # z/H
Vel_spec["el_U"] = float64[:, :, :, ::1]
Vel_spec["el_V"] = float64[:, :, :, ::1]
Vel_spec["el_Ws"] = float64[:, :, :, ::1]
Vel_spec["el_dWs"] = float64[:, :, :, ::1]  # d Ws / d(z/H)
Vel_spec["el_Kf"] = float64[:, :, :, ::1]
Vel_spec["el_dKf"] = float64[:, :, :, ::1]  # d Kf / d(z/H)
# Profile partition (profile_partition) and the fits on its pieces, in the
# piece coordinate: winds (met_elements), settling speeds per grain, Kappa_v
Vel_spec["part"] = float64[::1]
Vel_spec["M_p"] = int64[::1]  # interpolation size of each piece (fit_sizes)
Vel_spec["cU_p"] = float64[:, ::1]  # (piece, M)
Vel_spec["cV_p"] = float64[:, ::1]
Vel_spec["cW_p"] = float64[:, :, ::1]  # (grain, piece, M)
Vel_spec["cK_p"] = float64[:, ::1]

# Largest layer-element thickness (z/H); fine grains are split into thirds.
ELEMENT_MAX_FRACTION = 1.0 / 3.0

# Most lower-domain elements of a grain class (as in the Fortran code).
MAX_ELEMENTS = 128

# Largest error of the Kappa_v shape fitted on an element, relative to the
# shape (kappa_v_breakpoints).
KF_FIT_TOL = 1e-3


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
    """Heights (m) of the points of the Kappa_v profile (the model's if
    built, else the given one; empty for a constant): where the linearly
    interpolated profile has its kinks."""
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
    the profile points inside, the midpoints between them and 4 M evenly
    spaced points; infinite if the fit is not positive there."""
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
        return np.inf
    return np.max(np.abs(fit - exact) / exact)


@njit(cache=True)
def kappa_v_breakpoints(physical, b, H, M):
    """Split the elements b (z/H) where the Kappa_v shape fitted on the
    element (kappa_v_fit, M points) is not positive or misses the profile by
    more than KF_FIT_TOL: at the profile point nearest the middle of the
    element, until every element passes.  An element with no profile point
    inside holds a linear piece of the profile, which the fit reproduces.
    The splits depend only on the profile, not on where it came from."""
    tiny_gap = 1e-6
    zp = kappa_v_points(physical) / H
    pts = np.zeros(MAX_ELEMENTS + 1, dtype=np.float64)
    n = b.size
    if n > MAX_ELEMENTS + 1:
        return b
    pts[:n] = b
    e = 0
    while e < n - 1:
        za = pts[e]
        zb = pts[e + 1]
        if _kappa_v_fit_error(physical, za, zb, H, M) <= KF_FIT_TOL:
            e += 1
            continue
        best = -1.0
        mid = 0.5 * (za + zb)
        for i in range(zp.size):
            if zp[i] > za + tiny_gap and zp[i] < zb - tiny_gap:
                if best < 0.0 or abs(zp[i] - mid) < abs(best - mid):
                    best = zp[i]
        if best < 0.0:
            e += 1
            continue
        if n == MAX_ELEMENTS + 1:
            raise ValueError("too many lower-domain elements for the Kappa_v profile "
                             "(raise solver.met_cheb_N)")
        pts[e + 2 : n + 1] = pts[e + 1 : n].copy()
        pts[e + 1] = best
        n += 1
    return pts[:n].copy()


@njit(cache=True)
def _met_fit_error(parameters, Met, za, zb, H, M):
    """Largest error of the winds (relative to U_scale) and of every grain's
    settling speed (relative to itself) interpolated on M Lobatto points of
    the piece [za, zb] (z/H), at the met levels inside, the midpoints
    between them and 4 M evenly spaced points."""
    U_scale = parameters.met.U_scale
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
    err = 0.0
    c = cheb_fit(np.ascontiguousarray(Met.wind_U_array(zm, U_scale)))
    err = max(err, np.max(np.abs(cheb_eval(c, xs) - Met.wind_U_array(zsH, U_scale))))
    c = cheb_fit(np.ascontiguousarray(Met.wind_V_array(zm, U_scale)))
    err = max(err, np.max(np.abs(cheb_eval(c, xs) - Met.wind_V_array(zsH, U_scale))))
    wm = Met.settling_speed_array(parameters, zm, Ws_scale)
    ws = Met.settling_speed_array(parameters, zsH, Ws_scale)
    for ig in range(parameters.grains.bins):
        c = cheb_fit(np.ascontiguousarray(wm[:, ig]))
        w = np.ascontiguousarray(ws[:, ig])
        err = max(err, np.max(np.abs(cheb_eval(c, xs) - w) / w))
    return err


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
def _piece_fit_size(parameters, Met, za, zb, H, M, met_el, has_K):
    """The smallest interpolation size (fit_sizes) with which the profiles on
    [za, zb] are accurate: with met_el the winds and every grain's settling
    speed within solver.met_fit_tol (_met_fit_error), with has_K the Kappa_v
    shape positive and within KF_FIT_TOL; 0 if none is."""
    sizes = fit_sizes(M)
    for i in range(sizes.size):
        m = sizes[i]
        if met_el and _met_fit_error(parameters, Met, za, zb, H, m) > parameters.solver.met_fit_tol:
            continue
        if has_K and _kappa_v_fit_error(parameters.physical, za, zb, H, m) > KF_FIT_TOL:
            continue
        return m
    return 0


@njit(cache=True)
def profile_partition(parameters, Met, H, M):
    """Partition 0 = p[0] < ... < p[n] = 1 (z/H) of the lower domain on which
    the profiles are represented, and the interpolation size of each piece:
    (p, sizes).  A piece takes the smallest size in fit_sizes(M) with which
    the profiles are accurate (_piece_fit_size: with solver.met_elements the
    winds and every grain's settling speed within solver.met_fit_tol, with a
    Kappa_v profile its shape positive and within KF_FIT_TOL); a piece that
    is not accurate even with M points is split at the met level or Kappa_v
    profile point nearest its middle.  The data are linear between their
    points, so a piece with none inside is accurate with few points.  Low
    degrees keep the coefficients easy to resolve, and the partition
    depends only on the profiles, so every element layout built on it
    (layers, emission ends, ensembles) has the same coefficients.  Without
    met_elements the pieces are kappa_v_breakpoints' with M points."""
    tiny_gap = 1e-6
    met_el = parameters.solver.met_elements
    has_K = parameters.physical.has_Kappa_v_profile()
    if not met_el:
        if has_K:
            p = kappa_v_breakpoints(parameters.physical, np.array([0.0, 1.0]), H, M)
        else:
            p = np.array([0.0, 1.0])
        return p, np.full(p.size - 1, M, dtype=np.int64)
    zk = kappa_v_points(parameters.physical) if has_K else np.zeros(0, dtype=np.float64)
    zp = np.concatenate((Met.z_data, zk)) / H
    pts = np.zeros(MAX_ELEMENTS + 1, dtype=np.float64)
    ms = np.zeros(MAX_ELEMENTS, dtype=np.int64)
    pts[1] = 1.0
    n = 2
    e = 0
    while e < n - 1:
        za = pts[e]
        zb = pts[e + 1]
        m = _piece_fit_size(parameters, Met, za, zb, H, M, met_el, has_K)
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
            raise ValueError("too many lower-domain elements for the met profiles "
                             "(raise solver.met_fit_tol or met_cheb_N)")
        pts[e + 2 : n + 1] = pts[e + 1 : n].copy()
        pts[e + 1] = best
        n += 1
    return pts[:n].copy(), ms[: n - 1].copy()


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

    With element_factor > 0 the lower domain is split into elements with
    layers of thickness eta = min(element_factor * delta,
    ELEMENT_MAX_FRACTION) at the ground and below the plume top, and, with
    solver.emission_breakpoints, element boundaries at the ends of the
    emission profile inside the plume (element_layout).  For coarse grains
    eta is small and the thin layers lie in their own elements; for fine
    grains the equal split still pays, because the dense solve cost grows as
    N^3.  The points of the profile partition part (profile_partition)
    are added, so that every element lies in one piece of it.
    element_factor = 0 gives a single element.  bps has one row per
    grain and max(n_el) + 1 columns; row ig holds n_el[ig] + 1 points."""
    bins = parameters.grains.bins
    H = parameters.source.PlumeHeight
    n_el = np.ones(bins, dtype=np.int64)
    tmp = np.zeros((bins, MAX_ELEMENTS + 1), dtype=np.float64)
    c = parameters.solver.element_factor
    zl = np.zeros(1, dtype=np.float64)
    zu = np.ones(1, dtype=np.float64)
    for ig in range(bins):
        if c > 0:
            eta = min(c * delta[ig], ELEMENT_MAX_FRACTION)
            if parameters.solver.emission_breakpoints:
                zl[0] = parameters.emission.lower[ig] / H
                zu[0] = parameters.emission.upper[ig] / H
            else:
                zl[0] = 0.0
                zu[0] = 1.0
            b = element_layout(eta, zl, zu)
            if b.size - 1 > MAX_ELEMENTS:
                raise ValueError("too many lower-domain elements for the emission breakpoints")
            b = merge_breakpoints(b, part)
            if b.size - 1 > MAX_ELEMENTS:
                raise ValueError("too many lower-domain elements for the emission breakpoints "
                                 "and the profile partition")
            n_el[ig] = b.size - 1
            tmp[ig, : b.size] = b
        else:
            tmp[ig, 1] = 1.0
    nmax = np.max(n_el)
    bps = np.ascontiguousarray(tmp[:, : nmax + 1])
    return n_el, bps


@njit(cache=True)
def upper_map_scales(parameters, Ws_H):
    """Scale ell of the upper-domain map, z/H = 1 - ell log((1 - x)/2)
    (exponential) or z/H = 1 + ell (1 + x) / (1 - x) (algebraic).

    The concentration above the plume decays over the dimensionless length
    a / Ws(H), with a = kappa_v / (Ws_scale H) the vertical diffusivity in
    model units.  ell is that length times solver.upper_map_factor, limited
    to [1e-4, 1].  upper_map_factor <= 0 gives ell = 1 (the original map).
    """
    bins = parameters.grains.bins
    ell = np.ones(bins, dtype=np.float64)
    factor = parameters.solver.upper_map_factor
    if factor <= 0:
        return ell
    rPe = 1.0 / parameters.model.Peclet_number
    R = parameters.model.Diffusion_ratio
    for ig in range(bins):
        a = rPe * parameters.model.Velocity_ratio[ig] / R
        if Ws_H[ig] > 0:
            ell[ig] = min(1.0, max(1e-4, factor * a / Ws_H[ig]))
    return ell


@jitclass(Vel_spec)
class VelocityContainer:
    """A container for velocities at chebyshev collocation points.

    VelocityContainer contains wind and settling velocities evaluated at
    chebyshev collocation points for different degrees of approximation.

    Attributes:
        N (int[:]): Array of the degrees of the chebyshev approximations.
        z (float[:,:,:]): Altitudes of the wind data (in physical space).
                          The altitudes are split into those from ground to the
                          top of the plume (contained in z[:N[k],0,k] for
                          approximation index k) and those above (contained in
                          z[:N[k],1,k] for approximation index k).
        U (float[:,:,:]): The easting component of the wind velocity.
                          The wind velocity is split into those from ground to
                          the top of the plume (contained in U[:N[k],0,k] for
                          approximation index k) and those above (contained in
                          U[:N[k],1,k] for approximation index k).
        V (float[:,:,:]): The northin component of the wind velocity.
                          Structured as U.
        Ws (float[:,:,:,:]): The settling speed.
                             Each grain class has it's own settling speed,
                             which also varies with altitude.
                             The settling is split into those from ground to
                             the top of the plume (contained in Ws[:N[k],0,k,j]
                             for approximation index k and grain class index j)
                             and those above (contained in Ws[:N[k],1,k,j]
                             for approximation index k and grain class index
                             j).
        dWs (float[:,:,:,:]): The first derivative of the settling speed with
                              z. Structured as Ws.
    """

    def __init__(self, parameters, Met, x):
        chebIts = parameters.solver.chebIts
        maxN = parameters.solver.maxN
        bins = parameters.grains.bins
        self.N = np.zeros((chebIts), dtype=np.int64)
        self.z = np.zeros((maxN, 2, chebIts, bins), dtype=np.float64)
        self.U = -999 * np.ones((maxN, 2, chebIts, bins), dtype=np.float64)
        self.V = -999 * np.ones((maxN, 2, chebIts, bins), dtype=np.float64)
        self.Ws = -999 * np.ones((maxN, 2, chebIts, bins), dtype=np.float64)
        self.dWs = -999 * np.ones((maxN, 2, chebIts, bins), dtype=np.float64)
        self.Kf = np.ones((maxN, 2, chebIts, bins), dtype=np.float64)
        self.dKf = np.zeros((maxN, 2, chebIts, bins), dtype=np.float64)

        minN_log2 = parameters.solver.minN_log2
        U_scale = parameters.met.U_scale
        Ws_scale = parameters.met.Ws_scale
        H = parameters.source.PlumeHeight

        # Smooth representation of the met profiles in each sub-domain.
        # The met data are piecewise linear in z; using them directly as ODE
        # coefficients limits Chebyshev convergence to an algebraic rate, so
        # the adaptive solver never resolves the solution.  Instead the
        # profiles are interpolated by a Chebyshev polynomial on met_cheb_N
        # Lobatto points of the computational coordinate x, and dWs/dz is the
        # exact derivative of that interpolant.
        M = parameters.solver.met_cheb_N
        z_top = max(parameters.solver.z_top, 1.5 * H)
        xm = cheb_lobatto(M)

        # Lower domain: z = H (x + 1) / 2
        zl = 0.5 * (xm + 1) * H
        cU_l = cheb_fit(np.ascontiguousarray(Met.wind_U_array(zl, U_scale)))
        cV_l = cheb_fit(np.ascontiguousarray(Met.wind_V_array(zl, U_scale)))
        Ws_l = Met.settling_speed_array(parameters, zl, Ws_scale)

        # Upper-domain profiles are smoothed in the fixed reference coordinate
        # xr = 1 - 2H/z (capped at z_top), independent of the grain-dependent
        # map below, so that ell changes only the discretisation, not the model.
        zu_ref = np.empty(M, dtype=np.float64)
        zu_ref[: M - 1] = 2 * H / (1 - xm[: M - 1])
        zu_ref[M - 1] = z_top
        zu_ref = np.minimum(zu_ref, z_top)
        cU_u = cheb_fit(np.ascontiguousarray(Met.wind_U_array(zu_ref, U_scale)))
        cV_u = cheb_fit(np.ascontiguousarray(Met.wind_V_array(zu_ref, U_scale)))
        Ws_u = Met.settling_speed_array(parameters, zu_ref, Ws_scale)

        # Vertical-diffusivity shape, smoothed like the met profiles (lower
        # fit in x, upper fit in xr; both interpolate at z = H, so the shape
        # is continuous there).  Without a profile it is exactly 1.
        has_K = parameters.physical.has_Kappa_v_profile()
        cK_l = cheb_fit(np.ascontiguousarray(parameters.physical.Kappa_v_shape(zl)))
        cdK_l = cheb_deriv(cK_l)
        cK_u = cheb_fit(np.ascontiguousarray(parameters.physical.Kappa_v_shape(zu_ref)))
        cdK_u = cheb_deriv(cK_u)
        K_H = parameters.physical.Kappa_v_shape(np.array([H]))[0] if has_K else 1.0
        if has_K:
            # (elements fit the shape on each element, which
            # kappa_v_breakpoints keeps positive; the single lower domain
            # and the upper domain use these fits)
            xs = np.linspace(-1.0, 1.0, 8 * M + 1)
            if parameters.solver.element_factor <= 0 and np.min(cheb_eval(cK_l, xs)) <= 0.0:
                raise ValueError("The Kappa_v profile smoothed on met_cheb_N points is not positive "
                                 "in the lower domain: use element_factor > 0 or a larger met_cheb_N")
            if np.min(cheb_eval(cK_u, xs)) <= 0.0:
                raise ValueError("The Kappa_v profile smoothed on met_cheb_N points is not positive "
                                 "above the plume: use a larger met_cheb_N")

        # Upper domain: z/H = 1 - ell log((1 - x)/2) (exponential, default)
        # or z/H = 1 + ell (1 + x) / (1 - x) (algebraic), one ell per grain.
        # Above the plume, concentration decays over the settling-diffusion
        # length kappa_v / Ws, which for coarse grains is metres.  Scaling the
        # map to that length clusters collocation points where the solution
        # varies.  Algebraic with ell = 1 is the original map z = 2H / (1 - x).
        expmap = parameters.solver.upper_map_exponential
        # (the settling-diffusion length uses the diffusivity at z = H)
        self.ell = upper_map_scales(parameters, Ws_l[M - 1, :] / K_H)

        # Lower-domain elements: met coefficients at the element nodes,
        # evaluated from the same smoothed profiles as the single domain.
        delta = settling_lengths(parameters, Ws_l[M - 1, :] / K_H)
        # The profiles on the elements: the partition, and the fits of the
        # met profiles (met_elements) and Kappa_v shape on each piece
        if parameters.solver.element_factor > 0:
            self.part, self.M_p = profile_partition(parameters, Met, H, M)
        else:
            self.part = np.array([0.0, 1.0])
            self.M_p = np.full(1, M, dtype=np.int64)
        n_p = self.part.size - 1
        met_el = parameters.solver.met_elements and parameters.solver.element_factor > 0
        self.cU_p = np.zeros((n_p, M), dtype=np.float64)
        self.cV_p = np.zeros((n_p, M), dtype=np.float64)
        self.cW_p = np.zeros((bins, n_p, M), dtype=np.float64)
        self.cK_p = np.zeros((n_p, M), dtype=np.float64)
        for q in range(n_p):
            pa = self.part[q]
            pb = self.part[q + 1]
            mq = self.M_p[q]
            zm = (pa + 0.5 * (pb - pa) * (cheb_lobatto(mq) + 1)) * H
            if met_el:
                self.cU_p[q, :mq] = cheb_fit(np.ascontiguousarray(Met.wind_U_array(zm, U_scale)))
                self.cV_p[q, :mq] = cheb_fit(np.ascontiguousarray(Met.wind_V_array(zm, U_scale)))
                Ws_m = Met.settling_speed_array(parameters, zm, Ws_scale)
                for ig in range(bins):
                    self.cW_p[ig, q, :mq] = cheb_fit(np.ascontiguousarray(Ws_m[:, ig]))
            if has_K:
                self.cK_p[q, :mq] = kappa_v_fit(parameters.physical, pa, pb, H, mq)
        self.n_el, self.bps = element_breakpoints(parameters, delta, self.part)
        n_max = np.max(self.n_el)
        self.el_z = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
        self.el_U = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
        self.el_V = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
        self.el_Ws = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
        self.el_dWs = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
        self.el_Kf = np.ones((maxN, n_max, chebIts, bins), dtype=np.float64)
        self.el_dKf = np.zeros((maxN, n_max, chebIts, bins), dtype=np.float64)
        for ig in range(bins):
            if self.n_el[ig] == 1:
                continue
            cW = cheb_fit(np.ascontiguousarray(Ws_l[:, ig]))
            cdW = cheb_deriv(cW)
            for e in range(self.n_el[ig]):
                za = self.bps[ig, e]
                zb = self.bps[ig, e + 1]
                # the piece of the partition that holds the element, whose
                # fits give the met profiles (met_elements) and Kappa_v shape
                q = piece_of(self.part, za, zb)
                pa = self.part[q]
                pb = self.part[q + 1]
                cK_e = np.ascontiguousarray(self.cK_p[q, :])
                cdK_e = cheb_deriv(cK_e)
                cU_e = np.ascontiguousarray(self.cU_p[q, :])
                cV_e = np.ascontiguousarray(self.cV_p[q, :])
                cW_e = np.ascontiguousarray(self.cW_p[ig, q, :])
                cdW_e = cheb_deriv(cW_e)
                for k in range(chebIts):
                    N = 2 ** (k + minN_log2)
                    xe = np.ascontiguousarray(x[:N, k])
                    zt = za + 0.5 * (zb - za) * (xe + 1)
                    xr = 2 * zt - 1  # reference coordinate of the smoothed profiles
                    xp = np.ascontiguousarray(2.0 * (zt - pa) / (pb - pa) - 1.0)  # piece coordinate
                    self.el_z[:N, e, k, ig] = zt
                    if met_el:
                        self.el_U[:N, e, k, ig] = cheb_eval(cU_e, xp)
                        self.el_V[:N, e, k, ig] = cheb_eval(cV_e, xp)
                        self.el_Ws[:N, e, k, ig] = cheb_eval(cW_e, xp)
                        self.el_dWs[:N, e, k, ig] = 2.0 / (pb - pa) * cheb_eval(cdW_e, xp)
                    else:
                        self.el_U[:N, e, k, ig] = cheb_eval(cU_l, xr)
                        self.el_V[:N, e, k, ig] = cheb_eval(cV_l, xr)
                        self.el_Ws[:N, e, k, ig] = cheb_eval(cW, xr)
                        self.el_dWs[:N, e, k, ig] = 2.0 * cheb_eval(cdW, xr)
                    if has_K:
                        self.el_Kf[:N, e, k, ig] = cheb_eval(cK_e, xp)
                        self.el_dKf[:N, e, k, ig] = 2.0 / (pb - pa) * cheb_eval(cdK_e, xp)

        for k in range(0, chebIts):
            N = 2 ** (k + minN_log2)
            self.N[k] = np.int64(N)
            xl = np.ascontiguousarray(x[:N, k])
            Ul = cheb_eval(cU_l, xl)
            Vl = cheb_eval(cV_l, xl)
            for ig in range(bins):
                self.z[:N, 0, k, ig] = 0.5 * (xl + 1) * H
                self.U[:N, 0, k, ig] = Ul
                self.V[:N, 0, k, ig] = Vl

        Nz = parameters.output.altitudes.size
        z_out = parameters.output.altitudes
        n_up = 0
        for iz in range(Nz):
            if z_out[iz] > H:
                n_up += 1
        z_out_up = np.empty(n_up, dtype=np.float64)
        j = 0
        for iz in range(Nz):
            if z_out[iz] > H:
                z_out_up[j] = z_out[iz] / H
                j += 1
        self.Cheb_upper = np.zeros((bins, n_up, maxN), dtype=np.complex128)

        for ig in range(bins):
            # derivative coefficients for Ws in the lower domain
            cW_l = cheb_fit(np.ascontiguousarray(Ws_l[:, ig]))
            cdW_l = cheb_deriv(cW_l)

            ell = self.ell[ig]
            cW_u = cheb_fit(np.ascontiguousarray(Ws_u[:, ig]))
            cdW_u = cheb_deriv(cW_u)

            for k in range(0, chebIts):
                N = self.N[k]
                xl = np.ascontiguousarray(x[:N, k])
                xu = np.ascontiguousarray(x[: N - 1, k])

                self.Ws[:N, 0, k, ig] = cheb_eval(cW_l, xl)
                # d/dz (dimensionless z/H) = 2 d/dx in the lower domain
                self.dWs[:N, 0, k, ig] = 2.0 * cheb_eval(cdW_l, xl)
                if has_K:
                    self.Kf[:N, 0, k, ig] = cheb_eval(cK_l, xl)
                    self.dKf[:N, 0, k, ig] = 2.0 * cheb_eval(cdK_l, xl)

                # computational x -> z/H -> reference coordinate xr
                if expmap:
                    ztu = 1 - ell * np.log(0.5 * (1 - xu))
                else:
                    ztu = 1 + ell * (1 + xu) / (1 - xu)
                xr = 1 - 2 / ztu
                self.z[: N - 1, 1, k, ig] = H * ztu
                self.U[: N - 1, 1, k, ig] = cheb_eval(cU_u, xr)
                self.V[: N - 1, 1, k, ig] = cheb_eval(cV_u, xr)
                self.Ws[: N - 1, 1, k, ig] = cheb_eval(cW_u, xr)
                # d/d(z/H) = (1 - xr)^2 / 2 d/dxr
                self.dWs[: N - 1, 1, k, ig] = 0.5 * (1 - xr) ** 2 * cheb_eval(
                    cdW_u, xr
                )
                if has_K:
                    self.Kf[: N - 1, 1, k, ig] = cheb_eval(cK_u, xr)
                    self.dKf[: N - 1, 1, k, ig] = 0.5 * (1 - xr) ** 2 * cheb_eval(cdK_u, xr)

            # Chebyshev polynomials at the output altitudes above the plume
            if expmap:
                x_out = 1 - 2 * np.exp(-(z_out_up - 1) / ell)
            else:
                x_out = (z_out_up - 1 - ell) / (z_out_up - 1 + ell)
            self.Cheb_upper[ig, :, :] = ChebMat(maxN, x_out)


# pylint: disable=E1101
VelocityContainer_type = VelocityContainer.class_type.instance_type
