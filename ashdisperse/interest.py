# -*- coding: utf-8 -*-
"""The area of interest (solver.interest_extent or interest_radius): where
each grain class's ash lands, from its advected settling trajectory, and so
which release heights are modelled (emission_bands, the cut and gaps of
model.emission_cut and emission_gaps) and how far the modelled ash travels
(estimate_dispersal_distance, which sizes the domains)."""
import numpy as np
from numba import njit

from .utilities.geo import grid_north


#: with an area of interest, each grain class's emission is cut where its
#: ash lands outside interest_region: beyond this multiple of
#: solver.interest_radius, or outside solver.interest_extent padded by
#: (this - 1) times its furthest corner (a margin for diffusion, which
#: spreads ash from just outside back inside)
INTEREST_MARGIN = 1.5

# Emission bands (emission_bands): a band of release heights landing inside
# the area of interest above the first that lands outside is modelled only
# if it holds at least EMISSION_BAND_MIN of its class's mass, and at most
# MAX_EMISSION_GAPS bands are cut out below the top (as the Fortran code).
EMISSION_BAND_MIN = 1e-3
MAX_EMISSION_GAPS = 8


@njit(cache=True)
def _settling_trajectory(params, met, grain_i, H):
    """The advected settling trajectory of grain class grain_i from height H
    (the plume top, or the top of the class's emission) to the ground,

        dx/dz = -U(z)/ws(z),  dy/dz = -V(z)/ws(z),  dt/dz = -1/ws(z),
        x(H) = y(H) = t(H) = 0,

    with x and y, and so the winds U and V, along the UTM grid (grid_north),
    by classical RK4 with ceil(H/10) equal steps (at most 10 m).  The right
    side does not depend on (x, y, t), so this is Simpson's rule.  The
    Fortran code (dispersal_distance) uses the same steps and the same
    order of operations, so the two give the same domain scales: the winds
    are piecewise linear between met levels, so any integrator is only
    accurate to about 1e-7 here, and two different ones (solve_ivp RK45 was
    used before) disagree by that much, which set the Fortran and Python
    results 1e-6 apart."""
    n = max(1, int(np.ceil(H / 10.0)))
    h = -H / n
    zs = np.empty(n + 1)
    xs = np.zeros(n + 1)
    ys = np.zeros(n + 1)
    zs[0] = H
    x = 0.0
    y = 0.0
    t = 0.0
    c, sn = grid_north(params.source.latitude, params.source.longitude, params.source.utmcode)
    for s in range(n):
        z = H + s * h
        w1 = met.settling_speed_for_grain_class_value(params, grain_i, z)
        w2 = met.settling_speed_for_grain_class_value(params, grain_i, z + 0.5 * h)
        w4 = met.settling_speed_for_grain_class_value(params, grain_i, z + h)
        U, V = met.wind_U_value(z), met.wind_V_value(z)
        u1 = -(c * U - sn * V) / w1
        v1 = -(sn * U + c * V) / w1
        U, V = met.wind_U_value(z + 0.5 * h), met.wind_V_value(z + 0.5 * h)
        u2 = -(c * U - sn * V) / w2
        v2 = -(sn * U + c * V) / w2
        U, V = met.wind_U_value(z + h), met.wind_V_value(z + h)
        u4 = -(c * U - sn * V) / w4
        v4 = -(sn * U + c * V) / w4
        x = x + h / 6.0 * (u1 + 2.0 * u2 + 2.0 * u2 + u4)
        y = y + h / 6.0 * (v1 + 2.0 * v2 + 2.0 * v2 + v4)
        t = t + h / 6.0 * (-1.0 / w1 + 2.0 * (-1.0 / w2) + 2.0 * (-1.0 / w2) + (-1.0 / w4))
        zs[s + 1] = H + (s + 1) * h
        xs[s + 1] = x
        ys[s + 1] = y
    return xs, ys, zs, t


def advected_settling_trajectories(params, met, tops=None) -> list[dict[str, np.typing.NDArray]]:
    """The advected settling trajectory of each grain class from the plume
    top (or tops[j], m) to the ground (_settling_trajectory): dicts of x, y
    (m) at the heights z (m, from the top down to 0) and the settling time T
    (s)."""
    trajectories = []
    for j in range(params.grains.bins):
        top = params.source.PlumeHeight if tops is None else float(tops[j])
        x, y, z, T = _settling_trajectory(params, met, j, top)
        trajectories.append({'x': x, 'y': y, 'z': z, 'T': T})
    return trajectories


def interest_region(solver):
    """Where the modelled ash may land, as a function of the landing points
    (x, y) (m from the vent) giving True outside it, and a description: the
    area of interest's box (solver.interest_extent) padded on every side by
    (INTEREST_MARGIN - 1) times the distance of its furthest corner from the
    vent, else the disc of INTEREST_MARGIN times solver.interest_radius."""
    if solver.interest_extent.size == 4:
        x0, x1, y0, y1 = (float(e) for e in solver.interest_extent)
        far = max(np.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
        m = (INTEREST_MARGIN - 1.0) * far
        return ((lambda x, y: (x < x0 - m) | (x > x1 + m) | (y < y0 - m) | (y > y1 + m)),
                f"outside the area of interest's box padded by {m/1e3:.0f} km")
    reach = INTEREST_MARGIN * solver.interest_radius
    return ((lambda x, y: np.hypot(x, y) > reach),
            f"beyond {reach/1e3:.0f} km ({INTEREST_MARGIN:g} x interest_radius)")


def interest_half_widths(solver):
    """The half-widths (m, in x and y) a domain centred on the vent needs to
    hold everywhere the modelled ash may land (interest_region): the padded
    box of solver.interest_extent, or INTEREST_MARGIN times
    solver.interest_radius; None without an area of interest."""
    if solver.interest_extent.size == 4:
        x0, x1, y0, y1 = (float(e) for e in solver.interest_extent)
        m = (INTEREST_MARGIN - 1.0) * max(np.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
        return max(abs(x0 - m), abs(x1 + m)), max(abs(y0 - m), abs(y1 + m))
    if solver.interest_radius > 0:
        r = INTEREST_MARGIN * float(solver.interest_radius)
        return r, r
    return None


def emission_bands(params, met):
    """Per grain class, the release heights (m) whose ash lands inside
    interest_region, as (cuts, gaps, lost): emission above cuts[j] and in
    the bands gaps[j, i] = (bottom, top) (emission at bottom < z <= top;
    unused bands have bottom = top) is cut out, the rest modelled
    (model.set_emission_cut, set_emission_gaps).  The ash released above
    the first height landing outside that lands back inside (the wind
    turning with height) is kept: in each band of
    release heights landing inside that holds at least EMISSION_BAND_MIN of
    the class's mass, at most MAX_EMISSION_GAPS gaps below the top (the
    bands with the least mass are cut out with the rest).  lost[j] is the
    fraction of class j's mass that lands inside but is cut out so.  The
    release heights are those of the trajectory's steps (10 m at most): the
    layer between two of them lands inside when the upper one does (as
    the Fortran emission_bands).  Without returning ash, the cut is the
    highest release height at and below which all of it lands inside, and
    there are no gaps.  The gaps are clipped
    to the emission (lower to upper); gaps has shape (bins, ng, 2), ng >= 0
    the most any class needs."""
    H = params.source.PlumeHeight
    outside, _ = interest_region(params.solver)
    bins = params.grains.bins
    cuts = np.full(bins, H)
    lost = np.zeros(bins)
    per = [[] for _ in range(bins)]
    for j in range(bins):
        x, y, z, _ = _settling_trajectory(params, met, j, H)
        far = outside(x[-1] - x, y[-1] - y)[::-1]       # releases from the ground up
        if not far.any():
            continue
        zr = z[::-1]
        lo, up = params.emission.lower[j], params.emission.upper[j]

        def mass(a, b):
            return distal_fraction(params, j, a) - distal_fraction(params, j, b)

        # bands of layers (zr[r-1], zr[r]] landing inside (far[r] False), from the ground up
        bands = []
        r = 1
        while r < zr.size:
            q = r
            while q + 1 < zr.size and far[q + 1] == far[r]:
                q += 1
            if not far[r]:
                bands.append([zr[r - 1], zr[q]])
            r = q + 1
        if not bands or bands[0][0] > zr[0]:
            bands.insert(0, [zr[0], zr[0]])             # the first layer lands outside
        # the bands above the first, with too little mass or the least
        upper_bands = [b for b in bands[1:] if mass(*b) >= EMISSION_BAND_MIN]
        while len(upper_bands) > MAX_EMISSION_GAPS:
            upper_bands.remove(min(upper_bands, key=lambda b: mass(*b)))
        lost[j] = sum(mass(*b) for b in bands[1:]) - sum(mass(*b) for b in upper_bands)
        kept = [bands[0]] + upper_bands
        cuts[j] = kept[-1][1]
        if cuts[j] <= lo:
            continue                                    # no source at all
        for b0, b1 in zip(kept[:-1], kept[1:]):
            a, b = max(b0[1], lo), min(b1[0], up)
            if b > a:
                per[j].append((a, b))
    ng = max(len(g) for g in per)
    gaps = np.zeros((bins, ng, 2))
    for j in range(bins):
        for i, g in enumerate(per[j]):
            gaps[j, i] = g
    return cuts, gaps, lost


def cut_fraction(params, grain_i) -> float:
    """The fraction of grain class grain_i's emitted mass the emission cut
    and gaps (model.emission_cut, emission_gaps) drop."""
    m = params.model
    if m.emission_cut.size == 0:
        return 0.0
    f = distal_fraction(params, grain_i, m.emission_cut[grain_i])
    if m.emission_gaps.shape[0] > 0:
        for a, b in m.emission_gaps[grain_i]:
            if b > a:
                f += distal_fraction(params, grain_i, a) - distal_fraction(params, grain_i, b)
    return f


def distal_fraction(params, grain_i, top) -> float:
    """The fraction of grain class grain_i's emitted mass above top (m): the
    ash an emission cut drops (exact: the Suzuki profile k^2 u exp(-k u),
    u = 1 - xi, has the cumulative 1 - (1 + k u) exp(-k u))."""
    lo, up = params.emission.lower[grain_i], params.emission.upper[grain_i]
    if top >= up:
        return 0.0
    if top <= lo:
        return 1.0
    if params.emission.profile[grain_i] != 0:
        return float((up - top) / (up - lo))
    k = params.emission.Suzuki_k[grain_i]
    u = (up - top) / (up - lo)
    return float((1.0 - (1.0 + k * u) * np.exp(-k * u)) / (1.0 - (1.0 + k) * np.exp(-k)))


def estimate_dispersal_distance(params, met, tops=None) -> np.typing.NDArray:
    """Per grain class, the (x, y) extent (m) of its advected settling
    trajectory from the plume top (or tops[j]), or the diffusion distance
    10 sqrt(Kappa_h T) if larger."""
    dispersal_distance = np.zeros((params.grains.bins,2))

    trajectories = advected_settling_trajectories(params, met, tops)

    for j in range(params.grains.bins):

        diffusion_distance = 10.0*np.sqrt(params.physical.Kappa_h*trajectories[j]['T'])

        dispersal_distance[j,0] = np.maximum(np.max(np.abs(trajectories[j]['x'])), diffusion_distance)
        dispersal_distance[j,1] = np.maximum(np.max(np.abs(trajectories[j]['y'])), diffusion_distance)
    return dispersal_distance
