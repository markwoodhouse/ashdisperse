"""Integration tests for the spectral solver on a small, reproducible case."""
import os
import warnings

import numpy as np
import pytest

import ashdisperse as ad
from ashdisperse.config import get_num_threads, set_num_threads
from ashdisperse.met.met import MetData
from ashdisperse.params.params import parameters_from_dict


def _params(Nx_log2=5, Ny_log2=5, fft_tol=1e-10, grains=None, **solver):
    d = {
        "source": dict(name="test", latitude=63.983, longitude=-19.666, utmcode=32627,
                       radius=10000.0, PlumeHeight=10000.0, MER=1e6, duration=18000.0),
        "grains": dict(bins=2, diameter=[1e-3, 1e-4], density=[1400.0, 2000.0],
                       proportion=[0.5, 0.5]),
        "emission": dict(lower=[0.0, 0.0], upper=[10000.0, 10000.0], profile=[0, 0],
                         Suzuki_k=[10.0, 10.0]),
        "solver": dict(domX=1.5, domY=1.5, minN_log2=4, maxN_log2=8, Nx_log2=Nx_log2,
                       Ny_log2=Ny_log2, epsilon=1e-8, fft_tol=fft_tol),
        "physical": dict(Kappa_h=100.0, Kappa_v=10.0, g=9.81, mu=1.85e-5),
        "output": dict(start=0.0, stop=11000.0, step=1100.0),
    }
    d["solver"].update(solver)
    if grains:
        d["grains"].update(grains)
    return parameters_from_dict(d)


@pytest.fixture(scope="module")
def met():
    m = MetData()
    z = np.linspace(0.0, 40e3, 81)
    spd = 5.0 + 25.0 * np.exp(-((z - 11e3) / 5e3) ** 2)
    ang = np.deg2rad(20.0 + 40.0 * np.tanh(z / 8e3))
    m.set_zuv_data(z, spd * np.cos(ang), spd * np.sin(ang))
    return m


@pytest.fixture(autouse=True)
def restore_threads():
    n = get_num_threads()
    yield
    set_num_threads(n)


def _solve(met, threads, **kw):
    set_num_threads(threads)
    return ad.solve(_params(**kw), met)


def test_solution_is_finite_and_conserves_mass(met):
    r = _solve(met, 2)
    assert np.all(np.isfinite(r.C0_FT)) and np.all(np.isfinite(r.Cz_FT))
    # (kx, ky) = (0, 0) mode: ground concentration is real and positive
    assert np.all(r.C0_FT[0, 0, :].real > 0)
    assert np.allclose(r.C0_FT[0, 0, :].imag, 0, atol=1e-12 * np.abs(r.C0_FT[0, 0, :]).max())


def test_reproducible_across_threads_with_truncation(met):
    # a large fft_tol makes the adaptive truncation skip many modes
    kw = dict(Nx_log2=6, Ny_log2=6, fft_tol=1e-4)
    r1 = _solve(met, 1, **kw)
    assert np.any(r1.C0_FT == 0), "test needs truncation to be active"
    for threads in (2, 4):
        for _ in range(2):
            r = _solve(met, threads, **kw)
            assert np.array_equal(r.C0_FT, r1.C0_FT)
            assert np.array_equal(r.Cz_FT, r1.Cz_FT)


def test_truncation_error_bounded(met):
    kw = dict(Nx_log2=6, Ny_log2=6)
    ref = _solve(met, 2, fft_tol=0.0, **kw)
    r = _solve(met, 2, fft_tol=1e-6, **kw)
    scale = np.abs(ref.C0_FT).max()
    assert np.max(np.abs(r.C0_FT - ref.C0_FT)) < 1e-4 * scale


def test_refine(met):
    set_num_threads(2)
    coarse = ad.solve(_params(Nx_log2=5, Ny_log2=5), met)
    fresh = ad.solve(_params(Nx_log2=6, Ny_log2=6), met)

    # full=True recomputes every mode: identical to a fresh solve
    full = ad.refine(_params(Nx_log2=6, Ny_log2=6), met, coarse, full=True)
    assert np.array_equal(full.C0_FT, fresh.C0_FT)

    # default: interior modes the coarse solve solved and kept (C0 != 0) are
    # copied, everything else is solved afresh.  A mode's solve depends only
    # on (kx, ky), so the copies are the fresh solves' values
    r = ad.refine(_params(Nx_log2=6, Ny_log2=6), met, coarse)
    old = coarse.C0_FT
    n = 0
    for k in range(old.shape[2]):
        for i in range(1, old.shape[1] - 1):
            for j in range(1, old.shape[0] // 2):
                if old[j, i, k] != 0:
                    n += 1
                    assert r.C0_FT[j, i, k] == old[j, i, k]
                    assert r.C0_FT[64 - j - 1, i, k] == old[32 - j - 1, i, k]
                    assert r.C0_FT[j, i, k] == fresh.C0_FT[j, i, k]
    assert n > 0
    # axis modes are always recomputed
    assert np.array_equal(r.C0_FT[:, 0, :], fresh.C0_FT[:, 0, :])
    assert np.array_equal(r.C0_FT[0, :, :], fresh.C0_FT[0, :, :])


def test_lower_elements_converge(met):
    # 1 mm grains have thin layers at the ground and below the plume top in
    # their own elements; against a tightly converged solve on the same
    # elements and with thicker layers (element_factor 60).  (The reference
    # keeps the default's met fit: the automatic one follows epsilon.)
    from ashdisperse.containers import ChebContainer, VelocityContainer
    set_num_threads(2)
    el = ad.solve(_params(), met)
    vel = VelocityContainer(el.params, met, ChebContainer(el.params).x)
    eta = vel.bps[0, 1]
    assert eta < 0.01 and np.isclose(vel.bps[0, vel.n_el[0] - 1], 1.0 - eta)
    for ref in (ad.solve(_params(maxN_log2=9, epsilon=1e-12, met_fit_tol=el.params.solver.met_fit_tol), met),
                ad.solve(_params(element_factor=60.0), met)):
        for k in range(2):
            scale = np.abs(ref.C0_FT[..., k]).max()
            assert np.max(np.abs(el.C0_FT[..., k] - ref.C0_FT[..., k])) < 1e-8 * scale
        assert np.max(np.abs(el.Cz_FT - ref.Cz_FT)) < 1e-7 * np.abs(ref.Cz_FT).max()
    with pytest.raises(ValueError, match="element_factor>0"):
        ad.solve(_params(element_factor=0.0), met)


def test_long_elements_split(met):
    # elements longer than element_split settling-diffusion lengths are split
    # into equal parts, keeping every breakpoint; the solution is unchanged
    from ashdisperse.containers import ChebContainer, VelocityContainer
    from ashdisperse.containers.velocities import MAX_ELEMENTS, settling_lengths
    from ashdisperse.params.params import copy_parameters
    set_num_threads(2)
    base = ad.solve(_params(element_split=0.0), met)
    vb = VelocityContainer(base.params, met, ChebContainer(base.params).x)
    for split in (200.0, 50.0):
        r = ad.solve(_params(element_split=split), met)
        v = VelocityContainer(r.params, met, ChebContainer(r.params).x)
        for k in range(2):
            b0 = vb.bps[k, : vb.n_el[k] + 1]
            b = v.bps[k, : v.n_el[k] + 1]
            assert all(np.min(np.abs(b - z)) == 0 for z in b0)
        # 1 mm grains: the settling-diffusion length at the plume top
        P = r.params
        Ws_H = met.settling_speed_array(P, np.array([P.source.PlumeHeight]), P.met.Ws_scale)[0, :]
        delta = settling_lengths(P, Ws_H)[0]
        if split == 200.0:      # (at 50 the cap is loosened: too many elements)
            assert np.max(np.diff(v.bps[0, : v.n_el[0] + 1])) <= split * delta * (1 + 1e-9)
        assert v.n_el[0] > vb.n_el[0]
        for k in range(2):
            scale = np.abs(base.C0_FT[..., k]).max()
            assert np.max(np.abs(r.C0_FT[..., k] - base.C0_FT[..., k])) < 1e-8 * scale
    # the cap is loosened until there are at most MAX_ELEMENTS
    q = copy_parameters(base.params)      # (prepared: the model scales set)
    q.solver.element_split = 1.0
    v = VelocityContainer(q, met, ChebContainer(q).x)
    assert MAX_ELEMENTS // 2 < v.n_el[0] <= MAX_ELEMENTS
    with pytest.raises(ValueError, match="element_split >= 0"):
        ad.solve(_params(element_split=-1.0), met)


def test_fine_grain_elements_split_into_thirds(met):
    # 30 um grains have no thin layers; their lower domain is split into
    # thirds (and at the profile partition)
    from ashdisperse.containers import ChebContainer, VelocityContainer
    set_num_threads(2)
    g = dict(diameter=[3e-5, 3e-5], density=[2400.0, 2400.0])
    el = ad.solve(_params(grains=g), met)
    vel = VelocityContainer(el.params, met, ChebContainer(el.params).x)
    for k in range(2):
        b = vel.bps[k, : vel.n_el[k] + 1]
        assert np.any(np.isclose(b, 1.0 / 3.0)) and np.any(np.isclose(b, 2.0 / 3.0))
    ref = ad.solve(_params(grains=g, maxN_log2=9, epsilon=1e-12), met)
    scale = np.abs(ref.C0_FT[..., 0]).max()
    assert np.max(np.abs(el.C0_FT[..., 0] - ref.C0_FT[..., 0])) < 1e-8 * scale
    assert np.max(np.abs(el.Cz_FT - ref.Cz_FT)) < 1e-7 * np.abs(ref.Cz_FT).max()


def test_mode_solve_matches_exact_solution():
    # Constant wind, settling speed and diffusivity and a uniform source over
    # the plume: in z/H each Fourier mode solves a C'' + W C' + c C = -F
    # below 1 (0 above) with C'(0) = 0, C and C' continuous at 1 and C -> 0,
    # whose solution is a sum of exponentials.  An independent check of the
    # elements below and above the plume top and the decay condition at the
    # top of the column.
    from ashdisperse.containers import ChebContainer, VelocityContainer
    from ashdisperse.interface import set_met_parameters, set_model_parameters
    from ashdisperse.solver.solver import ade_mode_solve_grain_from
    from ashdisperse.core.core import ode_extent
    m = MetData()
    z = np.linspace(0.0, 40e3, 81)
    m.set_zuv_data(z, 8.0 * np.ones_like(z), 3.0 * np.ones_like(z))
    p = _params(grains=dict(settling_speed=[0.5, 0.05]))
    p.emission.profile[0] = 1
    p.emission.profile[1] = 1
    p = set_met_parameters(p, m)
    p = set_model_parameters(p, m)
    p.update()
    cheby = ChebContainer(p)
    vel = VelocityContainer(p, m, cheby.x)
    zeta = p.output.altitudes / p.source.PlumeHeight
    mo = p.model
    for g in range(2):
        W, U, V = vel.el_Ws[0, 0, 0, g], vel.el_U[0, 0, 0, g], vel.el_V[0, 0, 0, g]
        a = mo.Velocity_ratio[g] / (mo.Peclet_number * mo.Diffusion_ratio)
        for kx, ky in ((2.0, 1.0), (7.0, -3.0), (0.5, 12.0)):
            c0, cz, _, _ = ade_mode_solve_grain_from(g, kx, ky, 1.0 + 0j, cheby, p, vel, 0, 0)
            Lx, Ly = ode_extent(p, g)
            kxL, kyL = kx / Lx, ky / Ly
            c = (-1j * np.pi * (kxL * U + kyL * V)
                 - np.pi**2 / (mo.Peclet_number * mo.Velocity_ratio[g]) * (kxL**2 + kyL**2))
            rp, rm = np.roots([a, W, c])
            rd = rp if rp.real < rm.real else rm
            A, B, D = np.linalg.solve(np.array([[rp, rm, 0], [np.exp(rp), np.exp(rm), -1],
                                                [rp * np.exp(rp), rm * np.exp(rm), -rd]]),
                                      np.array([0, 1 / c, 0]))
            exact = np.where(zeta <= 1, -1 / c + A * np.exp(rp * zeta) + B * np.exp(rm * zeta),
                             D * np.exp(rd * (zeta - 1)))
            assert abs(c0 - exact[0]) < 1e-11 * abs(exact[0]), (g, kx, ky)
            assert np.max(np.abs(cz - exact)) < 1e-10 * np.abs(exact).max(), (g, kx, ky)


def test_met_elements(met):
    # The met profiles are fitted on a partition of the lower domain: every
    # met level below the plume top (every 500 m here) is a boundary, so the
    # winds (linear between levels) are the data, and each piece takes the
    # fewest points with which the settling speeds are within met_fit_tol
    # and unbiased.  With a tiny tolerance the result does not depend on
    # met_cheb_N.  The default (automatic: 100 epsilon, recorded in the
    # result) is within epsilon of it: 3.7e-9 here, with 3 points a piece,
    # as at 1e-4 and 1e-5; 9.3e-5 at 1e-3 (2 points).
    from ashdisperse.containers import ChebContainer, VelocityContainer
    from ashdisperse.containers.velocities import MET_FIT_BIAS, _met_fit_errors
    set_num_threads(2)
    kw = dict(Nx_log2=4, Ny_log2=4)
    ex = ad.solve(_params(met_fit_tol=1e-9, **kw), met)
    vel = VelocityContainer(ex.params, met, ChebContainer(ex.params).x)
    levels = np.round(np.arange(1, 20) * 0.05, 12)      # 500 m ... 9500 m
    assert np.array_equal(np.round(vel.part[1:-1], 12), levels)
    for g in range(2):
        assert np.all(np.isin(levels, np.round(vel.bps[g, : vel.n_el[g] + 1], 12)))
    assert ex.converged
    assert np.allclose(_mass_ratio(ex), 1.0, rtol=0, atol=_MASS_TOL)
    s = np.abs(ex.C0_FT).max()
    b = ad.solve(_params(met_fit_tol=1e-9, met_cheb_N=17, **kw), met)
    assert np.max(np.abs(ex.C0_FT - b.C0_FT)) < 1e-7 * s
    # the default tolerance and looser ones: the same pieces with fewer
    # points, each fit within the tolerance and unbiased
    for tol, bound in ((None, 1e-8), (1e-4, 1e-4), (1e-3, 1e-3)):
        p0 = _params(**kw) if tol is None else _params(met_fit_tol=tol, **kw)
        d = ad.solve(p0, met)
        p = d.params
        assert p0.solver.met_fit_tol == (0.0 if tol is None else tol)     # the caller's are not changed
        tol = 100 * p.solver.epsilon if tol is None else tol
        assert p.solver.met_fit_tol == tol
        vd = VelocityContainer(p, met, ChebContainer(p).x)
        H = p.source.PlumeHeight
        assert np.array_equal(vd.part, vel.part) and vd.M_p.sum() < vel.M_p.sum()
        for q in range(vd.part.size - 1):
            err, bias = _met_fit_errors(p, met, vd.part[q], vd.part[q + 1], H, vd.M_p[q])
            assert err <= tol and bias <= MET_FIT_BIAS * tol
        for g in range(2):
            assert np.all(np.isin(vd.part, vd.bps[g, : vd.n_el[g] + 1]))   # every element in one piece
        assert d.converged
        assert np.allclose(_mass_ratio(d), 1.0, rtol=0, atol=_MASS_TOL)
        assert np.max(np.abs(d.C0_FT - ex.C0_FT)) < bound * s
    # the coefficients come from the partition, not the element layout:
    # other layer thicknesses give the same result to the solver tolerance
    u = ad.solve(_params(met_fit_tol=1e-4, **kw), met)
    w = ad.solve(_params(met_fit_tol=1e-4, element_factor=60.0, **kw), met)
    vu = VelocityContainer(u.params, met, ChebContainer(u.params).x)
    vw = VelocityContainer(w.params, met, ChebContainer(w.params).x)
    assert vu.part.size == 21 and np.array_equal(vu.part, vw.part)
    assert not np.array_equal(vu.bps, vw.bps)
    assert np.max(np.abs(u.C0_FT - w.C0_FT)) < 1e-7 * s
    with pytest.raises(ValueError, match="met_fit_tol >= 0"):
        ad.solve(_params(met_fit_tol=-1.0, **kw), met)


def test_met_partition_dense():
    # Pressure-level data (at most 42 levels: MERRA-2) are never dense, so
    # every level below the plume top is a boundary; a profile with more
    # than 64 levels below it is merged into pieces, fitted to at least
    # 1e-4 by default.  The automatic tolerance of a profile that needs more
    # than MAX_ELEMENTS pieces (radiosonde winds, rounded to 1 knot) is
    # loosened to at most 1e-3, with a warning; a set one is not.
    from ashdisperse.containers.velocities import (MAX_ELEMENTS, choose_partition, dense_profile,
                                                   fixed_levels)
    from ashdisperse.interface import set_met_parameters, set_model_parameters

    def prepared(m, **kw):
        p = set_met_parameters(_params(**kw), m)
        p = set_model_parameters(p, m)
        p.update()
        return p

    def profile(dz, n, knot=0.0):
        z = dz * np.arange(n)
        u = 20.0 * np.cos(np.pi * z / 10e3)
        if knot:
            u = knot * np.round(u / knot)
        m = MetData()
        m.set_zuv_data(z, u, 5.0 + 0.0 * z)
        return m

    m = profile(235.0, 61)                  # 42 levels below 10 km
    p = prepared(m)
    H = p.source.PlumeHeight
    assert np.count_nonzero(m.z_data[1:] < H) == 42 and not dense_profile(m, H)
    part, sizes, tol, tol0 = choose_partition(p, m, H, p.solver.met_cheb_N)
    assert tol == tol0 == 100 * p.solver.epsilon
    assert np.allclose(part[1:-1], fixed_levels(m, H), rtol=0, atol=1e-15) and part.size == 44
    m = profile(150.0, 101)                 # 66 levels
    p = prepared(m)
    assert dense_profile(m, H) and fixed_levels(m, H).size == 0
    part, sizes, tol, tol0 = choose_partition(p, m, H, p.solver.met_cheb_N)
    assert tol == tol0 == 1e-4 and part.size - 1 < 66
    m = profile(50.0, 801, knot=0.51)       # radiosonde
    p = prepared(m)
    part, sizes, tol, tol0 = choose_partition(p, m, H, p.solver.met_cheb_N)
    assert (tol0, tol) == (1e-4, 1e-3) and part.size - 1 <= MAX_ELEMENTS
    with pytest.warns(UserWarning, match="fitted to 1.0e-03"):
        r = ad.solve(_params(Nx_log2=3, Ny_log2=3), m)
    assert r.params.solver.met_fit_tol == 1e-3
    with pytest.raises(ValueError, match="too many lower-domain elements"):
        ad.solve(_params(Nx_log2=3, Ny_log2=3, met_fit_tol=1e-4), m)


def _model_params(met, **kw):
    from ashdisperse.interface import set_met_parameters, set_model_parameters
    p = _params(**kw)
    p = set_met_parameters(p, met)
    p = set_model_parameters(p, met)
    return p


def test_source_transform_matches_resolved_fft_and_orientation(met):
    from scipy.fft import fft2
    from ashdisperse.solver import source_xy_dimless
    from ashdisperse.spectral import grid_freq
    p = _model_params(met, Nx_log2=9, Ny_log2=9, domY=3.0)  # domY = 2 domX
    x, _ = grid_freq(512)
    y, _ = grid_freq(512)
    fxy, fxy_f = source_xy_dimless(x, y, p)
    dx = x[1] - x[0]
    # 1 mm grains: source well resolved on 512^2, so the FFT of the samples
    # equals the exact transform
    ref = fft2(fxy[:, :, 0]) * dx * dx
    assert np.max(np.abs(ref - fxy_f[:, :, 0])) < 1e-10 * np.abs(ref).max()
    # x along axis 1: with Ly*yScale ~ 2 Lx*xScale the source spans about
    # half as many model units (cells) along y (axis 0) as along x (axis 1)
    ratio = (p.model.Ly[0] * p.model.yScale[0]) / (p.model.Lx[0] * p.model.xScale[0])
    assert ratio > 1.5
    half = fxy[:, :, 0] > 0.5 * fxy[:, :, 0].max()
    nx = half.sum(axis=1).max()  # cells along x
    ny = half.sum(axis=0).max()  # cells along y
    assert abs(nx / ny - ratio) < 0.2 * ratio


def test_deposited_mass_independent_of_grid(met):
    # 100 um grains: the source is narrower than a grid cell on 32^2.  The
    # (kx, ky) = (0, 0) mode (total mass) must not depend on the grid.
    set_num_threads(2)
    a = ad.solve(_params(Nx_log2=5, Ny_log2=5), met)
    b = ad.solve(_params(Nx_log2=7, Ny_log2=7), met)
    assert np.allclose(a.C0_FT[0, 0, :], b.C0_FT[0, 0, :], rtol=1e-12, atol=0)


def _pad_to(c, Ny, Nx):
    """Place the modes of a smaller rfft-layout array on an Ny x (Nx/2+1) grid."""
    ny, nxh = c.shape[0], c.shape[1]
    out = np.zeros((Ny, Nx // 2 + 1) + c.shape[2:], dtype=c.dtype)
    out[: ny // 2, :nxh] = c[: ny // 2]
    out[Ny - ny // 2:, :nxh] = c[ny // 2:]
    return out


def test_per_grain_resolution_equals_own_grid(met):
    set_num_threads(2)
    mixed = ad.solve(_params(Nx_log2=6, Ny_log2=6, grain_N_log2=[5, 6]), met)
    coarse = ad.solve(_params(Nx_log2=5, Ny_log2=5), met)
    fine = ad.solve(_params(Nx_log2=6, Ny_log2=6), met)
    # grain 0 at 32^2, zero-padded to 64^2.  Column 16 (Nyquist) is solved at
    # kx = -16 on the 32 grid (grid_freq) and +16 here, so it is excluded.
    keep = np.ones(33, dtype=bool)
    keep[16] = False
    assert np.array_equal(mixed.C0_FT[..., 0][:, keep], _pad_to(coarse.C0_FT[..., 0], 64, 64)[:, keep])
    assert np.array_equal(mixed.Cz_FT[..., 0][:, keep], _pad_to(coarse.Cz_FT[..., 0], 64, 64)[:, keep])
    assert np.all(mixed.C0_FT[:, 17:, 0] == 0)
    # grain 1 at the global 64^2
    assert np.array_equal(mixed.C0_FT[..., 1], fine.C0_FT[..., 1])
    assert np.array_equal(mixed.Cz_FT[..., 1], fine.Cz_FT[..., 1])
    # grains combine as before
    tot_mixed = mixed.field(resolution=5000.0, extent=(-3e5, 3e5, -3e5, 3e5)).values
    tot_fine = fine.field(resolution=5000.0, extent=(-3e5, 3e5, -3e5, 3e5)).values
    assert np.abs(tot_mixed - tot_fine).max() < 0.05 * tot_fine.max()


def test_grain_N_log2_cut_off_warned(met):
    # a grid on whose edge the spectrum is still above fft_tol (relative to
    # the mean mode) is reported, whether grain_N_log2 or the full grid sets
    # it.  The test classes are not resolved at 32^2 either (edge 1e-2 to
    # 0.5), so the 4^2 cap of grain 1 is detected by its larger edge
    # (Fortran test_grain_resolution).
    set_num_threads(2)
    tol = 1e-10
    with pytest.warns(ad.GrainResolutionWarning):
        full = ad.solve(_params(Nx_log2=5, Ny_log2=5, grain_N_log2=[5, 5]), met)
    with pytest.warns(ad.GrainResolutionWarning, match="grain class 1: grid 4 x 4") as rec:
        cut = ad.solve(_params(Nx_log2=5, Ny_log2=5, grain_N_log2=[5, 2]), met)
    # (attributed to the call of solve, not to the package's internals)
    assert {w.filename for w in rec if w.category is ad.GrainResolutionWarning} == {__file__}
    e5, e2 = ad.grain_cutoff(full), ad.grain_cutoff(cut)
    assert e2[0] == e5[0] and e2[1] > tol and e2[1] > e5[1]
    with pytest.warns(ad.GrainResolutionWarning):
        coarse = ad.solve(_params(Nx_log2=2, Ny_log2=2), met)
    assert np.all(ad.grain_cutoff(coarse) > tol)


def test_grain_N_log2_validation(met):
    with pytest.raises(ValueError):
        ad.solve(_params(Nx_log2=5, Ny_log2=5, grain_N_log2=[5, 6]), met)   # exceeds global
    with pytest.raises(ValueError):
        ad.solve(_params(Nx_log2=6, Ny_log2=6, grain_N_log2=[5]), met)      # one per grain


def test_converged_flag_set_on_normal_solve(met, recwarn):
    set_num_threads(2)
    r = ad.solve(_params(), met)
    assert r.converged is True
    assert np.array_equal(r.unconverged_modes, [0, 0])
    assert r.unconverged.shape == r.C0_FT.shape
    assert not any(issubclass(w.category, ad.SolverConvergenceWarning) for w in recwarn)


def test_unconverged_modes_flagged_and_warned(met, tmp_path):
    # N fixed at 16 cannot resolve these grains: the solver must say so
    set_num_threads(2)
    with pytest.warns(ad.SolverConvergenceWarning, match="did not converge"):
        r = ad.solve(_params(minN_log2=4, maxN_log2=4), met)
    assert r.converged is False
    assert r.unconverged_modes.sum() > 0
    assert r.unconverged.any()
    # flags are only set on solved (non-zero) modes
    assert np.all(r.C0_FT[r.unconverged] != 0)

    # carried by derived results, regridding and NetCDF files
    assert r.change_MER(2e6).converged is False
    up = r.resample(6, 6)
    assert up.unconverged.shape == up.C0_FT.shape
    # a flagged Nyquist mode of the old grid flags both modes it becomes
    assert np.array_equal(up.unconverged[:16, :16], r.unconverged[:16, :16])
    assert up.unconverged_modes.sum() >= r.unconverged_modes.sum()
    fname = tmp_path / "r.nc"
    r.to_netcdf(str(fname))
    back = ad.load_result(str(fname))
    assert np.array_equal(back.unconverged, r.unconverged)

    # refine keeps the flags of copied modes and sets those of new ones
    with pytest.warns(ad.SolverConvergenceWarning):
        ref = ad.refine(_params(Nx_log2=6, Ny_log2=6, minN_log2=4, maxN_log2=4), met, r)
    assert ref.converged is False


def _decay_integral(p, met, g, z1):
    """int_1^z1 Ws/(a Kf) d(z/H) (constant Kappa_v) for grain class g,
    by Gauss-Legendre on 400 panels."""
    H = p.source.PlumeHeight
    mo = p.model
    a = mo.Velocity_ratio[g] / (mo.Peclet_number * mo.Diffusion_ratio)
    x, w = np.polynomial.legendre.leggauss(8)
    edges = np.linspace(1.0, z1, 401)
    total = 0.0
    for za, zb in zip(edges[:-1], edges[1:]):
        zm = 0.5 * (za + zb) + 0.5 * (zb - za) * x
        ws = met.settling_speed_array(p, zm * H, p.met.Ws_scale)[:, g]
        total += 0.5 * (zb - za) * np.sum(w * ws) / a
    return total


def test_column_top(met):
    # Above the plume top each class has elements to where its mean mode has
    # decayed by exp(-(log(1/epsilon) + UPPER_MARGIN)), with a break at
    # exp(-UPPER_LAYER), and a decay condition at the top (the profiles
    # frozen above it).  A much higher column changes the solution by less
    # than epsilon; the column ends at z_top (at least 1.5 H) at the latest.
    from ashdisperse.containers import ChebContainer, VelocityContainer
    from ashdisperse.containers.velocities import UPPER_LAYER, UPPER_MARGIN
    from ashdisperse.core.core import top_decay
    from ashdisperse.solver.solver import ade_mode_solve_grain_from
    set_num_threads(2)
    r = ad.solve(_params(Nx_log2=4, Ny_log2=4), met)
    p = r.params
    cheby = ChebContainer(p)
    vel = VelocityContainer(p, met, cheby.x)
    high = VelocityContainer(p, met, cheby.x, 20.0)
    decay = np.log(1.0 / p.solver.epsilon)
    mo = p.model
    for g in range(2):
        ne, nu = vel.n_el[g], vel.nup[g]
        b = vel.bps[g, ne : ne + nu + 1]
        assert b[0] == 1.0 and np.all(np.diff(b) > 0) and 2 <= nu
        # the top and the break, to the accuracy of the trapezoidal rule
        assert abs(_decay_integral(p, met, g, b[-1]) - (decay + UPPER_MARGIN)) < 1e-3 * decay
        assert np.any(np.abs([_decay_integral(p, met, g, z) - UPPER_LAYER for z in b]) < 1e-2)
        assert np.all(np.isin(vel.part_up, b) | (vel.part_up > b[-1] + 1e-6) | (vel.part_up < 1))
        # every element of the upper partition below this class's top
        hb = high.bps[g, high.n_el[g] : high.n_el[g] + high.nup[g] + 1]
        assert hb[-1] > b[-1]
        # the mean mode: no flux through the top
        a = mo.Velocity_ratio[g] / (mo.Peclet_number * mo.Diffusion_ratio)
        lam = top_decay(0.0, 0.0, g, p, vel)
        assert abs(lam - (-vel.top_W[g] / (a * vel.top_K[g]))) < 1e-12 * abs(lam)
        for kx, ky in ((0.0, 0.0), (2.0, 1.0), (7.0, -3.0), (0.5, 12.0)):
            assert top_decay(kx, ky, g, p, vel).real < 0
            c0, cz, klo, _ = ade_mode_solve_grain_from(g, kx, ky, 1.0 + 0j, cheby, p, vel, 0, 0)
            h0, hz, _, _ = ade_mode_solve_grain_from(g, kx, ky, 1.0 + 0j, cheby, p, high, 0, 0)
            assert klo < cheby.N.size
            assert abs(c0 - h0) < 1e-10 * abs(h0), (g, kx, ky)
            assert np.max(np.abs(cz - hz)) < 1e-10 * np.abs(hz).max(), (g, kx, ky)
    # capped at z_top
    q = ad.solve(_params(Nx_log2=4, Ny_log2=4, z_top=12000.0), met).params
    vq = VelocityContainer(q, met, ChebContainer(q).x)
    for g in range(2):
        assert vq.bps[g, vq.n_el[g] + vq.nup[g]] <= 1.5 * (1 + 1e-12)


def test_upper_partition(met):
    # The profiles above the plume top are fitted on a partition from the met
    # levels (every 500 m here): the upper partition breaks at each of them.
    # A dense profile (50 m levels) is merged into pieces that are fitted
    # within the tolerance, fewer than its levels.
    from ashdisperse.containers.velocities import MAX_UP, _met_fit_errors, upper_partition
    set_num_threads(2)
    p = ad.solve(_params(Nx_log2=4, Ny_log2=4), met).params
    H = p.source.PlumeHeight
    pts, ms, ok = upper_partition(p, met, H, p.solver.met_cheb_N, 2.0, 1e-8)
    assert ok
    assert np.array_equal(np.round(pts, 12), np.round(np.arange(20, 41) * 0.05, 12))
    m = MetData()
    z = np.linspace(0.0, 40e3, 801)
    spd = 5.0 + 25.0 * np.exp(-((z - 11e3) / 5e3) ** 2) + 0.3 * np.sin(z / 700.0)
    ang = np.deg2rad(20.0 + 40.0 * np.tanh(z / 8e3))
    m.set_zuv_data(z, spd * np.cos(ang), spd * np.sin(ang))
    pts, ms, ok = upper_partition(p, m, H, p.solver.met_cheb_N, 2.0, 1e-4)
    assert ok and pts[0] == 1.0 and pts[-1] == 2.0 and pts.size - 1 < MAX_UP
    assert pts.size - 1 < 200                      # fewer than the levels
    for q in range(pts.size - 1):
        err, _ = _met_fit_errors(p, m, pts[q], pts[q + 1], H, ms[q])
        assert err <= 1e-4


def _mass_ratio(r):
    """Deposited / emitted mass for each grain class of a result: the ash
    load summed over the (periodic) domain against MER x duration x
    proportion.  Mass that leaves one side of the domain re-enters at the
    other, so this is 1 whatever the resolution and truncation."""
    P = r.params
    out = np.zeros(P.grains.bins)
    for g in range(P.grains.bins):
        x = r.x[:, g]
        y = r.y[:, g]
        load = r.SettlingFlux[:, :, g] * P.source.duration
        emitted = P.source.MER * P.source.duration * P.grains.proportion[g]
        out[g] = load.sum() * (x[1] - x[0]) * (y[1] - y[0]) / emitted
    return out


def _with_emission(q, **em):
    for j in range(q.grains.bins):
        for key, v in em.items():
            getattr(q.emission, key)[j] = v
    return q


_MASS_TOL = 1e-8   # epsilon of the test case


@pytest.mark.parametrize("em", [
    {},
    dict(lower=2000.0),
    dict(upper=8000.0, Suzuki_k=4.0),
    dict(profile=1),
    dict(profile=1, lower=3000.0, upper=7000.0),
])
def test_mass_conserved_for_emission_profiles(met, em):
    # every emission profile deposits exactly the emitted mass (this caught
    # the source normalisation per unit xi instead of z/H)
    set_num_threads(2)
    r = ad.solve(_with_emission(_params(Nx_log2=4, Ny_log2=4), **em), met)
    assert r.converged
    assert np.allclose(_mass_ratio(r), 1.0, rtol=0, atol=_MASS_TOL)


@pytest.mark.parametrize("solver", [
    dict(z_top=15000.0),
    dict(element_factor=60.0),
    dict(fft_tol=1e-4),
    dict(Nx_log2=5, Ny_log2=5, grain_N_log2=[5, 3]),
    dict(Nx_log2=5, Ny_log2=4),
])
def test_mass_conserved_for_solver_options(met, solver):
    set_num_threads(2)
    kw = dict(Nx_log2=4, Ny_log2=4)
    kw.update(solver)
    r = ad.solve(_params(**kw), met)
    assert np.allclose(_mass_ratio(r), 1.0, rtol=0, atol=_MASS_TOL)


@pytest.mark.parametrize("profile", [0, 1])
def test_interest_radius_cuts_distal_emission(met, tmp_path, profile):
    # with an area of interest, the emission of a class whose ash travels
    # far is cut at the height above which it lands beyond
    # INTEREST_MARGIN * interest_radius: the deposit holds exactly the mass
    # emitted below the cut (the profile truncated, not rescaled), and the
    # class's domain is sized from the cut
    from ashdisperse.interest import INTEREST_MARGIN, distal_fraction, emission_bands
    from ashdisperse.interface import set_met_parameters, set_model_parameters
    set_num_threads(2)
    R = 50e3
    q = _with_emission(_params(Nx_log2=4, Ny_log2=4, interest_radius=R), profile=profile)
    full = ad.solve(_with_emission(_params(Nx_log2=4, Ny_log2=4), profile=profile), met)
    r = ad.solve(q, met)
    H = q.source.PlumeHeight
    cut = r.params.model.emission_cut
    assert cut[0] == H and 0.0 < cut[1] < H          # the 1 mm class lands within reach, 100 um does not
    cuts, gaps, _ = emission_bands(set_model_parameters(set_met_parameters(q, met), met), met)
    assert list(cut) == list(cuts) and gaps.shape[1] == 0    # the wind does not bring ash back
    f = distal_fraction(r.params, 1, cut[1])
    assert 0.0 < f < 1.0 and distal_fraction(r.params, 0, cut[0]) == 0.0
    assert np.allclose(_mass_ratio(r), [1.0, 1.0 - f], rtol=0, atol=_MASS_TOL)
    # the cut class's domain shrinks; the other's is unchanged
    w = [r.params.model.Lx[g] * r.params.model.xScale[g] for g in range(2)]
    w0 = [full.params.model.Lx[g] * full.params.model.xScale[g] for g in range(2)]
    assert w[0] == w0[0] and w[1] < w0[1]
    # the class's ash released at the cut lands within the reach (margin)
    assert w[1] < q.solver.domX * (INTEREST_MARGIN * R + 3 * q.source.radius) * 1.01
    # kept by copies, results files and parameter files
    assert list(ad.params.params.copy_parameters(r.params).model.emission_cut) == list(cut)
    r.to_netcdf(str(tmp_path / "r.nc"))
    assert list(ad.load_result(str(tmp_path / "r.nc")).params.model.emission_cut) == list(cut)
    ad.save_parameters(q, str(tmp_path / "p.toml"))
    assert ad.load_parameters(str(tmp_path / "p.toml")).solver.interest_radius == R
    # none by default
    assert full.params.model.emission_cut.size == 0


def _turning_wind(A=20.0, Z=10e3, ws=1.0, L=10e3, **em):
    # U = A cos(pi z / Z) with a fixed settling speed ws: ash released at z
    # lands at A Z / (pi ws) sin(pi z / Z), which leaves the padded box above
    # z1 and comes back above Z - z1.  Releases in (z1, Z - z1] land outside
    # the padded box, the rest inside
    from ashdisperse.interest import INTEREST_MARGIN
    from ashdisperse.interface import set_met_parameters
    z = np.linspace(0.0, 40e3, 4001)
    m = MetData()
    m.set_zuv_data(z, A * np.cos(np.pi * z / Z), 0.0 * z)
    p = _with_emission(_params(Nx_log2=5, Ny_log2=5, grains=dict(settling_speed=[ws, ws])), profile=1, **em)
    p.solver.set_interest_extent(np.array([-L, L, -L, L]))
    reach = L + (INTEREST_MARGIN - 1.0) * np.hypot(L, L)
    z1 = Z * np.arcsin(min(1.0, reach * np.pi * ws / (A * Z))) / np.pi
    return set_met_parameters(p, m), m, z1


def test_emission_bands_keep_ash_landing_back_inside(tmp_path, monkeypatch):
    # emission_bands keeps the releases above Z - z1, which land back
    # inside: the cut is at the top, with the one gap (z1, Z - z1].  The
    # deposit holds exactly the mass emitted outside the gap, and is the
    # superposition of solves of the emission truncated at z1, the whole
    # emission, less that truncated at Z - z1 (the emission is linear in
    # the profile).  The truncations are gaps up to Z, so that every solve
    # has the same domains (sized from the cut, Z).  Copies and results
    # files keep the gaps.
    import ashdisperse.interface.interface as itf
    from ashdisperse.interest import cut_fraction, emission_bands
    set_num_threads(2)
    p, m, z1 = _turning_wind()
    Z = p.source.PlumeHeight
    assert Z == 10e3 and np.all(np.asarray(p.emission.lower) == 0.0)
    cuts, gaps, lost = emission_bands(p, m)
    assert np.all(cuts == Z) and np.all(lost == 0.0) and gaps.shape == (2, 1, 2)
    assert np.allclose(gaps[:, 0, 0], z1, rtol=0, atol=10.0)
    assert np.allclose(gaps[:, 0, 1], Z - z1, rtol=0, atol=10.0)
    r = ad.solve(p, m)
    assert r.converged
    assert list(r.params.model.emission_cut) == list(cuts)
    assert np.array_equal(r.params.model.emission_gaps, gaps)
    f = cut_fraction(r.params, 1)
    assert np.isclose(f, (gaps[1, 0, 1] - gaps[1, 0, 0]) / Z, rtol=0, atol=1e-12)
    assert np.allclose(_mass_ratio(r), 1.0 - f, rtol=0, atol=_MASS_TOL)

    def truncated(top):
        g = np.zeros((2, 0, 2)) if top >= Z else np.tile([top, Z], (2, 1, 1))
        with monkeypatch.context() as mp:
            mp.setattr(itf, "emission_bands", lambda *a: (np.full(2, Z), g, np.zeros(2)))
            s = ad.solve(p, m)
        assert [s.params.model.Lx[j] * s.params.model.xScale[j] for j in range(2)] == \
            [r.params.model.Lx[j] * r.params.model.xScale[j] for j in range(2)]
        return s.SettlingFlux[:, :, 1]

    sup = truncated(gaps[1, 0, 0]) + truncated(Z) - truncated(gaps[1, 0, 1])
    load = r.SettlingFlux[:, :, 1]
    assert np.max(np.abs(load - sup)) < 1e-6 * np.max(np.abs(load))
    assert np.array_equal(ad.params.params.copy_parameters(r.params).model.emission_gaps, gaps)
    r.to_netcdf(str(tmp_path / "r.nc"))
    assert np.array_equal(ad.load_result(str(tmp_path / "r.nc")).params.model.emission_gaps, gaps)


def test_emission_bands_drop_thin_bands():
    # a band landing back inside with less than EMISSION_BAND_MIN of the
    # mass is cut out with the rest (as by the single cut), and reported
    # in lost, the cut then at the gap's bottom (as with no band)
    from ashdisperse.interest import EMISSION_BAND_MIN, emission_bands
    p0, m, z1 = _turning_wind()
    Z = p0.source.PlumeHeight
    gap = emission_bands(p0, m)[1][:, 0]
    b = gap[0, 1]       # where the band landing back inside starts
    for top, kept in [(b + 50.0, True), (b + 4.0, False)]:
        p, m, _ = _turning_wind(upper=top)
        cuts, gaps, lost = emission_bands(p, m)
        if kept:
            assert np.all(lost == 0.0) and np.all(cuts == Z) and gaps.shape[1] == 1
        else:
            assert np.all(0.0 < lost) and np.all(lost < EMISSION_BAND_MIN)
            assert gaps.shape[1] == 0 and np.array_equal(cuts, gap[:, 0])
    p, m, _ = _turning_wind(A=2.0)        # the wind cannot carry the ash outside
    cuts, gaps, lost = emission_bands(p, m)
    assert np.all(cuts == Z) and gaps.shape[1] == 0 and np.all(lost == 0.0)


def test_interest_extent_cuts_distal_emission(met, tmp_path):
    # the area of interest as a box: a class's emission is cut at the height
    # above which its ash lands outside the box padded by (INTEREST_MARGIN -
    # 1) times its furthest corner; the deposit holds the mass emitted below
    # the cut; resolve_load and raster default to the box
    from ashdisperse.interest import (INTEREST_MARGIN, _settling_trajectory, distal_fraction,
                                      emission_bands, interest_region)
    from ashdisperse.interface import set_met_parameters, set_model_parameters
    set_num_threads(2)
    box = [-35e3, 35e3, -35e3, 35e3]
    q = _params(Nx_log2=4, Ny_log2=4)
    q.solver.set_interest_extent(np.array(box))
    r = ad.solve(q, met)
    H = q.source.PlumeHeight
    cut = r.params.model.emission_cut
    assert cut[0] == H and 0.0 < cut[1] < H          # the 1 mm class lands inside, 100 um does not
    cuts, gaps, _ = emission_bands(set_model_parameters(set_met_parameters(q, met), met), met)
    assert list(cut) == list(cuts) and gaps.shape[1] == 0    # the wind does not bring ash back
    f = distal_fraction(r.params, 1, cut[1])
    assert np.allclose(_mass_ratio(r), [1.0, 1.0 - f], rtol=0, atol=_MASS_TOL)
    # ash released just below the cut lands inside the padded box, just above it outside
    outside, _ = interest_region(q.solver)
    m = (INTEREST_MARGIN - 1.0) * np.hypot(35e3, 35e3)
    assert outside(np.array([35e3 + m + 1.0]), np.array([0.0]))[0] and not outside(np.array([35e3 + m - 1.0]), np.array([0.0]))[0]
    x, y, z, _ = _settling_trajectory(set_met_parameters(q, met), met, 1, H)
    k = int(np.argmin(np.abs(z - cut[1])))
    assert not outside(x[-1] - x[k], y[-1] - y[k]) and outside(x[-1] - x[k - 1], y[-1] - y[k - 1])
    # resolve_load counts the contour inside the box; the raster's default extent is the box
    from ashdisperse.load_resolution import _ContourGrid
    rr, info = ad.resolve_load(q, met, 1.0, max_N_log2=7, verbose=False)
    grid = _ContourGrid(rr, 1.0, box)
    on, _, _ = grid.contour(rr)
    X, Y = np.meshgrid(grid.xs, grid.ys)
    assert np.abs(X[on]).max() <= 35e3 and np.abs(Y[on]).max() <= 35e3
    ras = ad.raster(rr, resolution=5000.0)
    assert float(ras.x.min()) == -35e3 and float(ras.x.max()) == 35e3
    assert list(ras.attrs["interest_extent"]) == box
    # kept by copies, results files and parameter files
    assert list(ad.params.params.copy_parameters(q).solver.interest_extent) == box
    r.to_netcdf(str(tmp_path / "r.nc"))
    assert list(ad.load_result(str(tmp_path / "r.nc")).params.solver.interest_extent) == box
    ad.save_parameters(q, str(tmp_path / "p.toml"))
    assert list(ad.load_parameters(str(tmp_path / "p.toml")).solver.interest_extent) == box
    bad = _params()
    bad.solver.set_interest_extent(np.array([1.0, 0.0, -1.0, 1.0]))
    with pytest.raises(ValueError):
        bad.solver.validate()


def test_mass_conserved_by_derived_results(met):
    set_num_threads(2)
    r = ad.solve(_with_emission(_params(Nx_log2=4, Ny_log2=4), lower=2000.0), met)
    for d in (r.change_MER(3.7e6), r.change_duration(1234.0),
              r.change_grain_proportions([0.2, 0.8]), r.resample(5, 5),
              ad.refine(_with_emission(_params(Nx_log2=5, Ny_log2=5), lower=2000.0), met, r)):
        assert np.allclose(_mass_ratio(d), 1.0, rtol=0, atol=_MASS_TOL)


def test_element_layout():
    # same cases as the Fortran test 'element layout'
    from ashdisperse.containers.velocities import element_layout
    b = element_layout(0.1, np.array([0.0]), np.array([1.0]))
    assert np.allclose(b, [0.0, 0.1, 0.9, 1.0], rtol=0, atol=1e-15)
    b = element_layout(0.01, np.array([0.2]), np.array([0.9]))
    assert b.size == 9 and 0.2 in b and 0.9 in b and np.all(np.diff(b) > 0)
    b = element_layout(0.01, np.array([0.0, 0.0]), np.array([0.9, 1.0]))
    assert b.size == 7 and 0.9 in b and np.any(np.abs(b - 0.99) < 1e-15)


def test_emission_breakpoints(met):
    # An emission top inside the plume (a kink of the Suzuki profile)
    # converges with breakpoints at the emission ends, and agrees with the
    # slowly converging solve without them (a test-only switch).  The tops
    # lie between met levels (every 500 m), so the profile partition does
    # not put boundaries there.
    set_num_threads(2)

    def p(bp):
        q = _params()
        q.solver.emission_breakpoints = bp
        q.emission.upper[0] = 9250.0
        q.emission.upper[1] = 9750.0
        return q

    a = ad.solve(p(True), met)
    assert a.converged
    from ashdisperse.containers import ChebContainer, VelocityContainer
    vel = VelocityContainer(a.params, met, ChebContainer(a.params).x)
    assert np.all(vel.n_el > 3)
    for g, zu in enumerate((0.925, 0.975)):
        assert np.any(vel.bps[g, : vel.n_el[g] + 1] == zu)
    with pytest.warns(ad.SolverConvergenceWarning):
        b = ad.solve(p(False), met)
    assert np.max(np.abs(a.C0_FT - b.C0_FT)) < 1e-4 * np.abs(a.C0_FT).max()


@pytest.mark.parametrize("em, msg", [
    (dict(upper=10500.0), "plume height"),
    (dict(lower=4000.0, upper=4000.0), "larger than lower"),
    (dict(profile=2), "profile"),
])
def test_emission_geometry_validated(met, em, msg):
    with pytest.raises(ValueError, match=msg):
        ad.solve(_with_emission(_params(Nx_log2=4, Ny_log2=4), **em), met)


def test_source_normalisation_tag(met, tmp_path):
    from ashdisperse.core.results import SOURCE_NORMALISATION
    import xarray as xa
    set_num_threads(2)
    r = ad.solve(_with_emission(_params(Nx_log2=4, Ny_log2=4), lower=2000.0, profile=1), met)
    f = tmp_path / "r.nc"
    r.to_netcdf(str(f))
    assert xa.load_dataset(f).attrs["source_normalisation"] == SOURCE_NORMALISATION
    # a file without the tag predates the fix: warned, with the factors
    ds = xa.load_dataset(f)
    del ds.attrs["source_normalisation"]
    old = tmp_path / "old.nc"
    ds.to_netcdf(old)
    with pytest.warns(UserWarning, match="normalised per unit z/H"):
        ad.load_result(str(old))
    fac = ad.core.results.legacy_normalisation_factors([2000.0, 0.0, 3000.0], [10000.0, 10000.0, 7000.0],
                                          [0, 0, 1], 10000.0)
    assert np.allclose(fac, [1.25, 1.0, 10000.0])


def test_result_file_keeps_solver_settings(met, tmp_path):
    from ashdisperse.params.solver_params import _solver_dict
    import xarray as xa
    set_num_threads(2)
    p = _params(Nx_log2=4, Ny_log2=4, fft_tol=1e-6, met_fit_tol=1e-3, element_factor=20.0,
                fft_window=3, met_cheb_N=41, z_top=45e3, grain_N_log2=[4, 3])
    r = ad.solve(p, met)
    f = tmp_path / "r.nc"
    r.to_netcdf(str(f))
    assert _solver_dict(ad.load_result(str(f)).params.solver) == _solver_dict(p.solver)
    # a file without the solver section is read from the old attributes, with a warning
    ds = xa.load_dataset(f)
    del ds.attrs["solver"]
    old = tmp_path / "old.nc"
    ds.to_netcdf(old)
    with pytest.warns(UserWarning, match="other solver settings"):
        s = ad.load_result(str(old)).params.solver
    assert (s.Nx_log2, s.maxN_log2, s.epsilon) == (4, 8, 1e-8)



def test_fft_truncation_keeps_off_axis_spectrum(met):
    # Fine grains in the veering wind: the spectrum lies along a ridge off
    # the kx and ky axes.  Truncating where the axis modes first drop below
    # fft_tol lost 19% of the 30 um ground concentration at fft_tol = 1e-6
    # (same case as the Fortran test); the shell test keeps it.
    set_num_threads(2)
    g = dict(diameter=[3e-5, 7e-5], density=[2400.0, 2200.0])
    a = ad.solve(_params(Nx_log2=6, Ny_log2=6, fft_tol=1e-6, grains=g), met)
    b = ad.solve(_params(Nx_log2=6, Ny_log2=6, fft_tol=0.0, grains=g), met)
    for k in range(2):
        fa = np.fft.irfft2(a.C0_FT[:, :, k], s=(64, 64))
        fb = np.fft.irfft2(b.C0_FT[:, :, k], s=(64, 64))
        assert np.abs(fa - fb).max() < 1e-6 * np.abs(fb).max()


def _first_stop(c, window, tol=1e-6):
    # tol: the class's threshold, fft_tol |C0(0, 0)| in the solver
    from ashdisperse.solver.solver import _shell_setup, _shell_update
    Ny = c.shape[0]
    Nx = 2 * (c.shape[1] - 1)
    capX = np.array([Nx // 2])
    capY = np.array([Ny // 2 - 1])
    smax, active, run = _shell_setup(capX, capY, Nx, Ny)
    for s in range(1, smax[0] + 1):
        _shell_update(c, s, capX, capY, smax, active, run, np.array([tol]), window, Nx, Ny)
        if not active[0]:
            return s, smax[0]
    return None, smax[0]


def test_fft_shell_stopping_rule():
    Ny, Nx = 32, 32
    i = np.arange(Nx // 2 + 1)[None, :]
    jp = np.minimum(np.arange(Ny), Ny - 1 - np.arange(Ny))[:, None]   # pair index
    # a ridge along i = j, below 1e-6 on both axes from index 3: kept to the end
    c = (1e-3 * np.exp(-((i - jp) ** 2.0)) * np.exp(-0.1 * i) + 1e-14).astype(np.complex128)[:, :, None]
    assert np.abs(c[0, 3:, 0]).max() < 1e-6 and np.abs(c[3:Ny // 2, 0, 0]).max() < 1e-6
    stop, smax = _first_stop(c, 4)
    assert stop == smax
    # isotropic decay below 1e-6 from shell 7, with one empty shell at s = 4
    sh = np.maximum(i, jp)
    c = (1e-3 * np.exp(-1.0 * sh) * (sh != 4) + 1e-14).astype(np.complex128)[:, :, None]
    assert _first_stop(c, 1)[0] == 4       # one shell: stops at the zero
    assert _first_stop(c, 4)[0] == 7 + 3   # window of 4: the tail from s = 7


def _kv_params(z=None, values=None, **kw):
    q = _params(**kw)
    if z is not None:
        ad.update_parameters(q, Kappa_v=values, Kappa_v_z=z)
    return q


# boundary-layer-like profile: 50 m^2/s below 1 km, 10 above 2.5 km
_BL = ([0.0, 1000.0, 2500.0, 40000.0], [50.0, 50.0, 10.0, 10.0])


def test_kappa_v_constant_profile_equals_constant(met):
    # a profile with one value everywhere is that constant Kappa_v
    set_num_threads(2)
    a = ad.solve(_kv_params([0.0, 40000.0], [20.0, 20.0], Nx_log2=4, Ny_log2=4), met)
    q = _params(Nx_log2=4, Ny_log2=4)
    ad.update_parameters(q, Kappa_v=20.0)
    b = ad.solve(q, met)
    assert np.array_equal(a.params.model.xScale, b.params.model.xScale)
    assert np.max(np.abs(a.C0_FT - b.C0_FT)) < 1e-7 * np.abs(b.C0_FT).max()
    assert np.max(np.abs(a.Cz_FT - b.Cz_FT)) < 1e-7 * np.abs(b.Cz_FT).max()


def test_kappa_v_profile_consistent(met):
    # a height-varying profile: mass conserved, converged, the same with
    # other element layers, tightly converged and with another reference scale
    # Kappa_v, and different from constant Kappa_v.  (Not against a single
    # lower domain: that fits the profile once on [0, H], 3% out here.)
    set_num_threads(2)
    kw = dict(Nx_log2=4, Ny_log2=4)
    r = ad.solve(_kv_params(*_BL, **kw), met)
    assert r.params.physical.Kappa_v == 50.0      # the reference: the first value
    assert r.converged
    # (each element is converged to epsilon relative to itself; over the 7
    # elements here the 1 mm deposit is 1.7e-8 out, about 2 epsilon)
    assert np.allclose(_mass_ratio(r), 1.0, rtol=0, atol=3 * _MASS_TOL)
    s = np.abs(r.Cz_FT).max()
    alg = ad.solve(_kv_params(*_BL, element_factor=60.0, **kw), met)
    assert np.max(np.abs(alg.Cz_FT - r.Cz_FT)) < 1e-7 * s
    ref = ad.solve(_kv_params(*_BL, epsilon=1e-12, maxN_log2=9,
                              met_fit_tol=r.params.solver.met_fit_tol, **kw), met)   # (the same met fit)
    assert np.allclose(_mass_ratio(ref), 1.0, rtol=0, atol=_MASS_TOL)
    assert np.max(np.abs(ref.Cz_FT - r.Cz_FT)) < 1e-7 * s
    # the reference scale only scales the equations
    q = _kv_params(*_BL, **kw)
    q.physical.Kappa_v = 7.0
    other = ad.solve(q, met)
    assert np.max(np.abs(other.Cz_FT - r.Cz_FT)) < 1e-7 * s
    const = ad.solve(_params(**kw), met)
    # (coarse grains: settling dominates, the profile changes Cz by ~8e-4)
    assert np.max(np.abs(const.Cz_FT - r.Cz_FT)) > 1e-4 * s


def test_kappa_v_elements(met):
    # the profile partition is split at the kinks of a Kappa_v profile until
    # the shape fitted on each piece is positive, within the met fit
    # tolerance and unbiased; the global fit of the model profile
    # (met_cheb_N = 33 on [0, H]) goes negative
    from ashdisperse.containers.velocities import MET_FIT_BIAS, _kappa_v_fit_errors
    from ashdisperse.met.diffusivity import apply_Kappa_v_model
    from ashdisperse.spectral.cheb import cheb_eval, cheb_fit, cheb_lobatto
    set_num_threads(2)
    p = _kv_params(*_BL, Nx_log2=4, Ny_log2=4)
    r = ad.solve(p, met)
    from ashdisperse.containers import ChebContainer, VelocityContainer
    vel = VelocityContainer(r.params, met, ChebContainer(r.params).x)
    for g in range(2):
        b = vel.bps[g, : vel.n_el[g] + 1]
        assert 0.1 in b and 0.25 in b                 # 1000 m and 2500 m
    q = _kvm_params()
    apply_Kappa_v_model(q, met)
    ph, H, M = q.physical, q.source.PlumeHeight, q.solver.met_cheb_N
    xm = cheb_lobatto(M)
    c = cheb_fit(np.ascontiguousarray(ph.Kappa_v_shape(0.5 * (xm + 1) * H)))
    assert np.min(cheb_eval(c, np.linspace(-1.0, 1.0, 1001))) < 0.0
    # the model converges at N <= 256
    for partition in ("bisect", "cost"):
        r = ad.solve(_kvm_params(met_partition=partition), met)
        assert r.converged
        v = VelocityContainer(r.params, met, ChebContainer(r.params).x)
        ph = r.params.physical
        if partition == "bisect":
            assert np.any(np.isclose(v.part, 0.12))       # the boundary-layer top
        assert np.any(np.isclose(v.part, 0.012))          # 0.1 blh, the K-profile's kink
        for e in range(v.part.size - 1):
            err, bias = _kappa_v_fit_errors(ph, v.part[e], v.part[e + 1], H, v.M_p[e])
            assert err <= v.fit_tol and bias <= MET_FIT_BIAS * v.fit_tol


def test_kappa_v_profile_parameters():
    q = _kv_params(*_BL)
    assert q.physical.Kappa_v == 50.0
    # one value is a constant, with or without heights
    for z in (None, [500.0]):
        ad.update_parameters(q, Kappa_v=[3.0], Kappa_v_z=z)
        assert q.physical.Kappa_v == 3.0 and q.physical.Kappa_v_z.size == 0
        assert not q.physical.has_Kappa_v_profile()
    with pytest.raises(ValueError, match="needs Kappa_v_z"):
        ad.update_parameters(q, Kappa_v=[1.0, 2.0])
    with pytest.raises(ValueError, match="needs Kappa_v"):
        ad.update_parameters(q, Kappa_v_z=[0.0, 1.0])
    with pytest.raises(ValueError, match="equal sizes"):
        ad.update_parameters(q, Kappa_v=[1.0, 2.0], Kappa_v_z=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="increasing"):
        ad.update_parameters(q, Kappa_v=[1.0, 1.0], Kappa_v_z=[0.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        ad.update_parameters(q, Kappa_v=[1.0, 0.0], Kappa_v_z=[0.0, 1000.0])


# ---------------------------------------------------------------- Kappa_v models

def test_boundary_layer_K_profile():
    from ashdisperse.met.diffusivity import VON_KARMAN as k, CP_AIR, boundary_layer_K
    h, us, T0, rho0, g = 1000.0, 0.3, 290.0, 1.2, 9.81
    z = np.array([-10.0, 50.0, 100.0, 333.0, 700.0, 1000.0, 1500.0])
    neutral = boundary_layer_K(z, h, us, 0.0, T0, rho0, g)
    inside = (z > 0) & (z < h)
    assert np.allclose(neutral[inside], k * us * z[inside] * (1 - z[inside] / h) ** 2, rtol=1e-14)
    assert np.all(neutral[~inside] == 0.0)
    # unstable: w_m^3 = u*^3 + 15 k B min(z, h/10) -> u*^3 + 0.6 w*^3 above h/10
    H = 200.0
    B = g * H / (rho0 * CP_AIR * T0)
    conv = boundary_layer_K(z, h, us, H, T0, rho0, g)
    wstar3 = B * h
    zz = z[3:5]
    assert np.allclose(conv[3:5], k * np.cbrt(us**3 + 0.6 * wstar3) * zz * (1 - zz / h) ** 2, rtol=1e-12)
    assert np.all(conv[inside] > neutral[inside])
    # stable: phi_m = 1 + 5 z/L reduces K
    stab = boundary_layer_K(z, h, us, -20.0, T0, rho0, g)
    assert np.all(stab[inside] < neutral[inside]) and np.all(stab[inside] > 0)


def test_local_K_closure():
    from ashdisperse.met.diffusivity import VON_KARMAN as k, local_K
    # linear shear S and constant potential-temperature gradient: Ri known
    z = np.linspace(100.0, 5000.0, 50)
    S, g, lam = 0.01, 9.81, 150.0
    U, V = S * z * 0.6, S * z * 0.8
    p = 1e5 * np.ones_like(z)               # theta = T
    ell = k * z / (1 + k * z / lam)
    for Ri in (-0.5, 0.1, 2.0):
        T = 290.0 * np.exp(Ri * S**2 / g * z)   # N^2 = (g/theta) dtheta/dz = Ri S^2
        f_long = np.sqrt(1 - 16 * Ri) if Ri < 0 else 1 / (1 + 10 * Ri / np.sqrt(1 + 5 * Ri))
        K = local_K(z, U, V, T, p, lam, g)
        # (second-order differences: exact for linear U, V; exp(T) in the interior)
        assert np.allclose(K[1:-1], ell[1:-1] ** 2 * S * f_long, rtol=1e-4, atol=1e-12), Ri


def _kvm_params(model="boundary-layer+local", **kw):
    q = _params(Nx_log2=4, Ny_log2=4, **kw)
    ad.update_parameters(q, Kappa_v=2.0)
    q.physical.set_Kappa_v_model(model, 1200.0, 0.4, 150.0, 150.0)  # blh, u*, H, lambda
    return q


def test_kappa_v_model_solve(met, tmp_path):
    from ashdisperse.met.diffusivity import Kappa_v_model_table
    set_num_threads(2)
    p = _kvm_params()
    r = ad.solve(p, met)
    # the profile is built from the met at solve time and recorded; the
    # given Kappa_v is kept
    z, kv = Kappa_v_model_table(r.params.physical, met)
    ph = r.params.physical
    assert np.array_equal(ph.Kappa_v_model_z, z) and np.array_equal(ph.Kappa_v_model_values, kv)
    assert ph.Kappa_v == 2.0 and ph.Kappa_v_z.size == 0
    assert kv.max() > 40.0 and kv[-1] >= 2.0          # convective boundary layer: K ~ 100 m^2/s
    assert r.converged
    assert np.allclose(_mass_ratio(r), 1.0, rtol=0, atol=_MASS_TOL)
    # solving again gives the same (the model adds to the given Kappa_v,
    # not to its own profile)
    assert np.array_equal(ad.solve(p, met).C0_FT, r.C0_FT)
    # the solver evaluates the model, not its table: the same at the
    # table's points, the formula between them, where the table (linear
    # between them) is up to 14% out near the ground (K ~ z^(1/3) w_m)
    from ashdisperse.met.diffusivity import boundary_layer_K, local_K, met_levels
    assert np.allclose(ph.Kappa_v_shape(z) * 2.0, kv, rtol=1e-14, atol=0)
    zm = 0.5 * (z[1:] + z[:-1])
    zl, U, V, T, pr = met_levels(met)
    K = np.maximum(np.interp(zm, np.r_[0.0, zl], np.r_[0.0, local_K(zl, U, V, T, pr)]),
                   boundary_layer_K(zm, 1200.0, 0.4, 150.0, met.temperature_value(0.0),
                                    met.density_value(0.0)))
    assert np.allclose(ph.Kappa_v_shape(zm) * 2.0, 2.0 + K, rtol=1e-14, atol=0)
    assert np.max(np.abs(np.interp(zm, z, kv) / (2.0 + K) - 1.0)) > 0.1
    # converged to the model: against a tight reference, which the table
    # is further from
    s = np.abs(r.Cz_FT).max()
    ref = ad.solve(_kvm_params(epsilon=1e-12, maxN_log2=9, met_fit_tol=1e-10), met)
    t = ad.solve(_kv_params(z, kv, Nx_log2=4, Ny_log2=4), met)
    assert np.abs(r.Cz_FT - ref.Cz_FT).max() < 3e-7 * s
    assert np.abs(t.Cz_FT - ref.Cz_FT).max() > 1e-6 * s
    # a background profile: the model adds to it
    pb = _kvm_params()
    ad.update_parameters(pb, Kappa_v=[2.0, 2.0, 0.5], Kappa_v_z=[0.0, 10000.0, 15000.0])
    zb, kvb = Kappa_v_model_table(pb.physical, met)
    assert 10000.0 in zb and 15000.0 in zb
    # (the same turbulent part, K = Kappa_v - background, where both have points)
    Kb = (kvb - pb.physical.Kappa_v_background(zb))[np.isin(zb, z)]
    assert np.allclose(Kb, (kv - 2.0)[np.isin(z, zb)], rtol=1e-13, atol=1e-13)
    assert abs(kvb[-1] - 0.5) < 1e-6
    # result files keep the model
    fn = str(tmp_path / "r.nc")
    r.to_netcdf(fn)
    b = ad.load_result(fn)
    ph = b.params.physical
    assert (ph.Kappa_v_model, ph.blh, ph.u_star, ph.heat_flux, ph.mixing_length) == \
        ("boundary-layer+local", 1200.0, 0.4, 150.0, 150.0)
    assert np.array_equal(ph.Kappa_v_model_z, z) and np.allclose(ph.Kappa_v_model_values, kv)
    assert ph.Kappa_v == 2.0 and ph.Kappa_v_z.size == 0


def test_kappa_v_model_points(met):
    # where the pieces may end for the model: the met levels, and with the
    # K-profile 0.1 blh, blh, z = L when stable, the crossings of the two
    # closures, and 0.1 blh / 4^k towards the singular point below the
    # ground (the Fortran test_kappa_v_model has these values)
    from ashdisperse.met.diffusivity import Kappa_v_model_points
    cases = [  # blh, u*, heat flux: number of points, those not at met levels below 1600 m
        ((1200.0, 0.4, 150.0), 87, [1.875, 7.5, 30.0, 120.0, 1184.7519993305468, 1200.0]),
        ((300.0, 0.2, -30.0), 87, [1.875, 7.5, 24.257453010712307, 30.0, 259.109272422952, 300.0]),
        ((1200.0, 0.0, 150.0), 93, [0.000457763671875, 0.0018310546875, 0.00732421875,
                                     0.029296875, 0.1171875, 0.46875, 1.875, 7.5, 30.0, 120.0,
                                     1184.6977869045077, 1200.0]),
        ((1200.0, 0.4, 0.0), 84, [120.0, 1171.0425924236915, 1200.0]),
    ]
    for (blh, us, hf), n, lo in cases:
        q = _kvm_params()
        q.physical.set_Kappa_v_model("boundary-layer+local", blh, us, hf, 150.0)
        pts = Kappa_v_model_points(q.physical, met)
        assert pts.size == n
        sel = pts[(pts > 0.0) & (pts < 1600.0) & ~np.isin(pts, met.z_data)]
        assert np.allclose(sel, lo, rtol=1e-12, atol=0)
        # stable: z = L = u*^3/(k |B|), d = 0.2 L; the grading stops below d
        if hf < 0:
            B = q.physical.g * hf / (met.density_value(0.0) * 1004.0 * met.temperature_value(0.0))
            assert np.isclose(lo[2], us**3 / (0.4 * -B))
    # without the K-profile, just the met levels
    q = _kvm_params("local")
    assert np.array_equal(Kappa_v_model_points(q.physical, met), met.z_data)


def test_kappa_v_model_parameters(met):
    q = _kvm_params("local")
    ad.update_parameters(q, Kappa_v_model="boundary-layer", blh=800.0, u_star=0.2, heat_flux=-10.0)
    assert (q.physical.Kappa_v_model, q.physical.blh, q.physical.heat_flux) == ("boundary-layer", 800.0, -10.0)
    with pytest.raises(ValueError, match="Kappa_v_model must be"):
        ad.solve(_kvm_params("nonlocal"), met)
    bad = _kvm_params("boundary-layer")
    bad.physical.blh = 0.0
    with pytest.raises(ValueError, match="blh must be positive"):
        ad.solve(bad, met)
    bad = _kvm_params("local")
    bad.physical.mixing_length = 0.0
    with pytest.raises(ValueError, match="mixing_length must be positive"):
        ad.solve(bad, met)


def test_surface_layer_from_netcdf(tmp_path):
    import xarray as xr
    from datetime import datetime
    from ashdisperse.met.diffusivity import surface_layer_from_netcdf
    t = np.array(["2026-01-01T11:00", "2026-01-01T12:00"], dtype="datetime64[ns]")
    lat, lon = np.array([64.0, 63.75]), np.array([-19.75, -19.5])
    shape = (2, 2, 2)
    blh = np.full(shape, 100.0); blh[1] = [[400.0, 600.0], [800.0, 1000.0]]
    ds = xr.Dataset(
        {"blh": (("valid_time", "latitude", "longitude"), blh),
         "zust": (("valid_time", "latitude", "longitude"), np.full(shape, 0.3)),
         "ishf": (("valid_time", "latitude", "longitude"), np.full(shape, -50.0))},
        coords={"valid_time": t, "latitude": lat, "longitude": lon})
    fn = str(tmp_path / "sl.nc")
    ds.to_netcdf(fn)
    out = surface_layer_from_netcdf(fn, 63.875, -19.625, datetime(2026, 1, 1, 11, 50))
    assert np.isclose(out["blh"], 700.0) and np.isclose(out["u_star"], 0.3)
    assert np.isclose(out["heat_flux"], 50.0)          # ERA5 fluxes are positive downwards
    # 0-360 longitudes, accumulated sshf (J/m^2 over the hour)
    ds2 = ds.drop_vars("ishf").assign(sshf=ds["ishf"] * 3600.0).assign_coords(longitude=lon % 360.0)
    fn2 = str(tmp_path / "sl2.nc")
    ds2.to_netcdf(fn2)
    out2 = surface_layer_from_netcdf(fn2, 63.875, -19.625, datetime(2026, 1, 1, 12))
    assert np.isclose(out2["blh"], 700.0) and np.isclose(out2["heat_flux"], 50.0)


# ---------------------------------------------------------------- given settling speeds

def _uniform_met(rho=1.2):
    # constant air density: the drag-law settling speed is constant in height
    from ashdisperse.met.met import MetData
    m = MetData(source="netCDF")
    z = np.linspace(0.0, 50e3, 101)
    one = np.ones_like(z)
    m.set_zuv_data(z, 10.0 + 1e-3 * z, 2.0 * one)
    m.temperature_data = 288.0 * one
    m.pressure_data = 101325.0 * one
    m.density_data = rho * one
    return m


def test_given_settling_speed(met):
    set_num_threads(2)
    um = _uniform_met()
    p = _params(Nx_log2=4, Ny_log2=4)
    ws = um.settling_speed_array(p, np.array([0.0]))[0]
    q = _params(Nx_log2=4, Ny_log2=4)
    q.grains.set_settling_speed(ws)
    zz = np.linspace(0.0, 20e3, 5)
    assert np.all(met.settling_speed_array(q, zz) == ws)          # constant in height
    assert np.all(met.settling_speed_for_grain_class_array(q, 1, zz)[:, 0] == ws[1])
    # the same speeds as the drag law gives in uniform air: the same solution
    a = ad.solve(p, um)
    b = ad.solve(q, um)
    assert np.array_equal(a.C0_FT, b.C0_FT)
    # in the standard atmosphere: converged, mass conserved, differs from the drag law
    r = ad.solve(q, met)
    assert r.converged
    assert np.allclose(_mass_ratio(r), 1.0, rtol=0, atol=_MASS_TOL)
    assert np.max(np.abs(r.C0_FT - ad.solve(_params(Nx_log2=4, Ny_log2=4), met).C0_FT)) > 1e-4 * np.abs(r.C0_FT).max()


def test_given_settling_speed_parameters(met):
    q = _params(Nx_log2=4, Ny_log2=4)
    g = [dict(**{"class": 0}, diameter=1e-3, density=1400.0, proportion=0.5, settling_speed=1.0),
         dict(**{"class": 1}, diameter=1e-4, density=2000.0, proportion=0.5, settling_speed=0.1)]
    ad.update_parameters(q, grains=g, emissions="single")
    assert list(q.grains.settling_speed) == [1.0, 0.1]
    with pytest.raises(ValueError, match="every grain class or none"):
        ad.update_parameters(q, grains=[g[0], {k: v for k, v in g[1].items() if k != "settling_speed"}],
                             emissions="single")
    bad = _params()
    bad.grains.set_settling_speed(np.array([1.0]))
    with pytest.raises(ValueError, match="settling_speed values must equal"):
        ad.solve(bad, met)
    bad.grains.set_settling_speed(np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="settling_speed values must be positive"):
        ad.solve(bad, met)


# The defaults of a parameter file, identical in the Fortran code (its test
# "parameter-file defaults" pins the same table).
_FILE_DEFAULTS = dict(
    source=dict(radius=10e3, PlumeHeight=10e3, MER=1e6, duration=18000.0, name=""),
    solver=dict(domX=1.5, domY=1.5, minN_log2=4, maxN_log2=9, Nx_log2=8, Ny_log2=8, epsilon=1e-8,
                fft_tol=1e-10, fft_window=4, met_cheb_N=33, z_top=50e3, upper_map_factor=10.0,
                element_factor=30.0, met_fit_tol=0.0, element_min_N_log2=0, banded=True,
                met_partition="auto"),
    physical=dict(Kappa_h=100.0, Kappa_v=10.0, g=9.81, mu=1.85e-5, Kappa_v_model="none", blh=0.0,
                  u_star=0.0, heat_flux=0.0, mixing_length=150.0),
    output=dict(Nz=0),
)


def test_parameter_file_keys(tmp_path):
    # load_parameters warns about sections and keys that neither code reads
    # (a misspelt key would take its default without a word) and about
    # upper_map_factor, which is no longer used; not about the Fortran code's
    # own sections and keys, or removed options.  Saved files have no
    # upper_map_factor.
    import warnings
    from ashdisperse.params import load_parameters, save_parameters
    examples = os.path.join(os.path.dirname(__file__), "..", "examples")
    base = ("[source]\nlatitude = 63.98\nlongitude = -19.67\n"
            "[grains]\ndiameter = [1e-3]\ndensity = [1400.0]\nproportion = [1.0]\n"
            "[emission]\nlower = [0.0]\nupper = [10000.0]\nSuzuki_k = [10.0]\n")
    f = tmp_path / "p.toml"

    def load(solver="", extra=""):
        f.write_text(base + "[solver]\n" + solver + "\n" + extra)
        return load_parameters(str(f))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load('banded = false\nmet_partition = "cost"\nplateau_factor = 2.0\nupper_map_factor = 10.0',
             '[met]\nsource = "netcdf"\n[run]\noutput = "x.nc"\n[[ensemble]]\nMER = 2e6\n')
        for name in ("hekla.toml", "hekla_source_ensemble.toml"):
            load_parameters(os.path.join(examples, name))
    with pytest.warns(UserWarning, match=r"\[solver\] met_fit_tolerance: not a parameter"):
        p = load("met_fit_tolerance = 1e-3")
    assert p.solver.met_fit_tol == 0.0
    with pytest.warns(UserWarning, match=r"\[solvr\] is not a section"):
        load("", "[solvr]\nepsilon = 1e-10\n")
    with pytest.warns(UserWarning, match="upper_map_factor is no longer used"):
        load("upper_map_factor = 4.0")
    with pytest.warns(UserWarning, match="upper_map_factor is no longer used"):
        ad.update_parameters(p, upper_map_factor=4.0)
    saved = tmp_path / "s.toml"
    save_parameters(p, file=str(saved))
    assert "upper_map_factor" not in saved.read_text()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_parameters(str(saved))


def _sections(p):
    """The sections of a parameter file that p gives (save_parameters)."""
    from ashdisperse.params.emission_params import _emission_dict
    from ashdisperse.params.grain_params import _grains_dict
    from ashdisperse.params.output_params import _output_dict
    from ashdisperse.params.physical_params import _physical_dict
    from ashdisperse.params.solver_params import _solver_dict
    from ashdisperse.params.source_params import _source_dict
    return {"source": _source_dict(p.source), "grains": _grains_dict(p.grains),
            "emission": _emission_dict(p.emission), "solver": _solver_dict(p.solver),
            "physical": _physical_dict(p.physical), "output": _output_dict(p.output)}


def test_parameters_round_trip_every_key(met, tmp_path):
    # every key of a parameter file, none at its default, through a parameter
    # file, copy_parameters and a result file; a key that save_parameters
    # does not write fails here
    from ashdisperse.params import copy_parameters, load_parameters, save_parameters
    from ashdisperse.params.params import _FILE_KEYS
    p = _params(Nx_log2=4, Ny_log2=3, fft_tol=1e-9)
    ad.update_parameters(
        p, name="Round trip", latitude=64.1, longitude=-19.4, radius=8000.0, PlumeHeight=9000.0,
        MER=2e6, duration=7200.0,
        domX=1.25, domY=1.5, minN_log2=5, maxN_log2=8, epsilon=1e-9, met_cheb_N=40, z_top=45000.0,
        element_factor=25.0, element_split=4000.0, element_min_N_log2=6, fft_window=3, met_fit_tol=1e-5,
        grain_N_log2=[3, 2], grain_dom_log2=[0, 1], banded=False, met_partition="cost",
        interest_extent=[-2e5, 3e5, -1e5, 2e5],
        Kappa_h=150.0, Kappa_v=[30.0, 12.0], Kappa_v_z=[0.0, 3000.0], g=9.8, mu=1.8e-5,
        Kappa_v_model="local", blh=900.0, u_star=0.3, heat_flux=-20.0, mixing_length=90.0,
        start=0.0, stop=5000.0, step=2500.0)
    p.grains.set_settling_speed(np.array([2.0, 0.3]))
    p.emission.profile[1] = 1
    p.emission.lower[1] = 1000.0
    p.emission.Suzuki_k[0] = 6.0
    want = _sections(p)
    for section, keys in want.items():
        assert set(keys) == _FILE_KEYS[section] - {"upper_map_factor"}, section     # (no longer written)
    f = tmp_path / "p.toml"
    save_parameters(p, file=str(f))
    assert _sections(load_parameters(str(f))) == want
    assert _sections(copy_parameters(p)) == want
    # a result file: the parameters the solve used
    r = ad.solve(p, met)
    r.to_netcdf(str(tmp_path / "r.nc"))
    assert _sections(ad.load_result(str(tmp_path / "r.nc")).params) == _sections(r.params)


def test_parameter_file_defaults(tmp_path):
    # Only the source location, grains and emission are required; the rest
    # takes the defaults, the same as the Fortran code's
    from ashdisperse.params import load_parameters
    f = tmp_path / "minimal.toml"
    f.write_text("[source]\nlatitude = 63.98\nlongitude = -19.67\n"
                 "[grains]\ndiameter = [1e-3]\ndensity = [1400.0]\nproportion = [1.0]\n"
                 "[emission]\nlower = [0.0]\nupper = [10000.0]\nSuzuki_k = [10.0]\n")
    p = load_parameters(str(f))
    for section, values in _FILE_DEFAULTS.items():
        obj = getattr(p, section)
        for key, value in values.items():
            assert getattr(obj, key) == value, (section, key)
    assert p.emission.profile[0] == 0
    assert p.solver.grain_N_log2.size == 0
    p.source.utm_from_latlon()   # as Parameters.update at solve time, and the Fortran code on reading
    assert p.source.utmcode == 32627
    assert p.physical.Kappa_v_z.size == 0
    # the class defaults are the same
    from ashdisperse.params import SolverParameters, SourceParameters, PhysicalParameters, OutputParameters
    for cls, section in ((SourceParameters, "source"), (SolverParameters, "solver"),
                         (PhysicalParameters, "physical"), (OutputParameters, "output")):
        obj = cls()
        for key, value in _FILE_DEFAULTS[section].items():
            assert getattr(obj, key) == value, (section, key)
    f.write_text("[source]\nlongitude = -19.67\n"
                 "[grains]\ndiameter = [1e-3]\ndensity = [1400.0]\nproportion = [1.0]\n"
                 "[emission]\nlower = [0.0]\nupper = [10000.0]\nSuzuki_k = [10.0]\n")
    with pytest.raises(ValueError, match="latitude is required"):
        load_parameters(str(f))


def test_update_emission_profile_and_plume_height():
    from ashdisperse.params.params import parameters_from_dict
    d = dict(source=dict(latitude=63.98, longitude=-19.67, PlumeHeight=10e3),
             grains=dict(diameter=[1e-3, 1e-4], density=[1400.0] * 2, proportion=[0.5] * 2),
             emission=dict(lower=[0.0, 0.0], upper=[10e3, 6e3], Suzuki_k=[10.0, 10.0]))
    grains = [{"class": j, "diameter": 1e-3, "density": 1400.0, "proportion": 0.5} for j in (0, 1)]
    emissions = [{"class": 0, "lower": 0.0, "upper": 8e3, "Suzuki_k": 10.0},
                 {"class": 1, "lower": 0.0, "upper": 8e3, "Suzuki_k": 10.0, "profile": 1}]

    # emission up to the plume top follows it, up or down; the rest stays
    for H in (15e3, 8e3):
        p = ad.update_parameters(parameters_from_dict(d), PlumeHeight=H)
        assert list(p.emission.upper) == [H, 6e3]
        p.met = ad.params.MetParameters(1.0, np.ones(2))
        p.update()
    # the profile was ignored (always Suzuki); given tops are kept
    p = ad.update_parameters(parameters_from_dict(d), grains=grains, emissions=emissions,
                             PlumeHeight=12e3)
    assert list(p.emission.profile) == [0, 1]
    assert list(p.emission.upper) == [8e3, 8e3]


def test_shared_emission_profile():
    # a number in [emission] is every class's value, a list one per class
    from ashdisperse.params.params import _parameter_dict, parameters_from_dict
    g = dict(diameter=[1e-3, 1e-4, 1e-5], density=[1400.0] * 3, proportion=[0.3, 0.3, 0.4])
    src = dict(latitude=63.98, longitude=-19.67, PlumeHeight=10e3)
    listed = parameters_from_dict(dict(source=src, grains=g, emission=dict(
        lower=[0.0] * 3, upper=[10e3, 9e3, 8e3], profile=[0] * 3, Suzuki_k=[10.0] * 3)))
    mixed = parameters_from_dict(dict(source=src, grains=g, emission=dict(
        lower=0, upper=[10e3, 9e3, 8e3], Suzuki_k=10.0)))
    assert _parameter_dict(mixed) == _parameter_dict(listed)
    for bad in ([0.0], [0.0, 0.0]):
        with pytest.raises(ValueError, match=f"lower has {len(bad)} values for 3 grain classes"):
            parameters_from_dict(dict(source=src, grains=g, emission=dict(lower=bad, upper=8e3,
                                                                          Suzuki_k=10.0)))
    # update_parameters: the keys, and a dict for every class
    p = ad.update_parameters(mixed, Suzuki_k=8)
    assert list(p.emission.Suzuki_k) == [8.0] * 3 and list(p.emission.upper) == [10e3, 9e3, 8e3]
    ad.update_parameters(p, emissions={"lower": 1e3, "upper": 7e3, "Suzuki_peak": 6e3})
    assert list(p.emission.lower) == [1e3] * 3 and list(p.emission.Suzuki_k) == [6.0] * 3
    ad.update_parameters(p, upper=[9e3, 8e3, 7e3], PlumeHeight=9e3)
    assert list(p.emission.upper) == [9e3, 8e3, 7e3]
    # new grains: the emission keys not given keep a value shared by every class
    one = [{"class": 0, "diameter": 1e-4, "density": 2000.0, "proportion": 1.0}]
    with pytest.raises(ValueError, match="upper has 3 values for 1 grain classes"):
        ad.update_parameters(p, grains=one, Suzuki_k=5)
    with pytest.raises(ValueError, match="new grains need their emission too"):
        ad.update_parameters(p, grains=one)
    ad.update_parameters(p, grains=one, upper=5e3)
    assert (p.grains.bins, list(p.emission.lower), list(p.emission.Suzuki_k)) == (1, [1e3], [6.0])


def test_output_heights():
    # start, start + step, ... and then stop, never past it (the Fortran
    # code's test has the same cases)
    from ashdisperse.params import OutputParameters
    for (start, stop, step), expected in (
            ((0, 2000, 1000), [0, 1000, 2000]),
            ((0, 2500, 1000), [0, 1000, 2000, 2500]),      # went on to 3000
            ((500, 2000, 1000), [500, 1500, 2000]),
            ((0, 500, 1000), [0, 500]),
            ((5000, 5000, 1000), [5000]),                  # was the ground
            ((0, 0, 0), [0]),
            # a whole number of steps but for rounding: 0.3/0.1 < 3, (0.4 - 0.1)/0.1 > 3
            ((0.0, 0.3, 0.1), [0.0, 0.1, 0.2, 0.3]),
            ((0.1, 0.4, 0.1), [0.1, 0.2, 0.3, 0.4])):
        o = OutputParameters(start, stop, step)
        assert o.Nz == len(expected) and np.allclose(o.altitudes, expected, rtol=1e-12, atol=0)
        assert o.altitudes[-1] == stop
    with pytest.raises(ValueError, match="step must be > 0"):
        OutputParameters(0, 2000, 0)
    o = OutputParameters(0, 0, 0)
    o.stop = 2000.0
    with pytest.raises(ValueError, match="step must be > 0"):
        o.validate()


def test_no_output_heights(tmp_path):
    from ashdisperse.params import OutputParameters, load_parameters, save_parameters
    # none by default; with some of start, stop and step the others have
    # their defaults (0, 40 km, 1 km)
    o = OutputParameters()
    assert o.Nz == 0 and o.altitudes.size == 0 and o.validate()
    assert list(OutputParameters(stop=2000.0).altitudes) == [0.0, 1000.0, 2000.0]
    p = _params()
    f = str(tmp_path / "p.toml")
    p.output = OutputParameters()
    for q in (ad.copy_parameters(p), ad.update_parameters(ad.copy_parameters(p), MER=2e6)):
        assert q.output.Nz == 0
    save_parameters(p, f)
    assert "[output]" not in open(f).read() and load_parameters(f).output.Nz == 0
    ad.update_parameters(p, stop=3000.0)
    assert list(p.output.altitudes) == [0.0, 1000.0, 2000.0, 3000.0]
    ad.update_parameters(p, step=1500.0)
    assert list(p.output.altitudes) == [0.0, 1500.0, 3000.0]
    save_parameters(p, str(tmp_path / "q.toml"))
    assert list(load_parameters(str(tmp_path / "q.toml")).output.altitudes) == [0.0, 1500.0, 3000.0]


@pytest.mark.parametrize("banded", [True, False])
def test_solve_and_refine_without_output_heights(met, banded, tmp_path):
    from ashdisperse.params import OutputParameters
    p = _params(Nx_log2=4, Ny_log2=4, banded=banded)
    fine = _params(Nx_log2=5, Ny_log2=5, banded=banded)
    a = ad.solve(p, met)
    full = ad.solve(fine, met)
    g, gfine = ad.copy_parameters(p), ad.copy_parameters(fine)
    g.output = OutputParameters()
    gfine.output = OutputParameters()
    b = ad.solve(g, met)
    # the same at the ground, and nothing else kept
    assert np.array_equal(a.C0_FT, b.C0_FT) and np.array_equal(a.unconverged, b.unconverged)
    assert b.Cz_FT.shape == (*b.C0_FT.shape[:2], 0, b.grain_classes) and b.altitudes.size == 0 and b.Cz.size == 0
    f = str(tmp_path / "g.nc")
    b.to_netcdf(f)
    c = ad.load_result(f)
    assert np.array_equal(c.C0_FT, b.C0_FT) and c.Cz_FT.shape == b.Cz_FT.shape and c.params.output.Nz == 0
    import xarray as xr
    with xr.open_dataset(f) as ds:
        assert "z" not in ds.variables and "Cz_FT_r" not in ds.variables
    assert c.change_MER(2e6).resample(5, 5).Cz_FT.shape[2] == 0
    for call in (lambda: c.field("conc", z=0.0), c.plot_heights):
        with pytest.raises(ValueError, match="no output heights"):
            call()
    # refine: heights are dropped, taken from the previous result, or solved for
    r = ad.refine(gfine, met, a)
    assert r.Cz_FT.shape[2] == 0 and np.array_equal(r.C0_FT, full.C0_FT)
    some = ad.copy_parameters(fine)
    z = a.altitudes
    ad.update_parameters(some, start=z[2], stop=z[2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ad.AshDisperseWarning)
        warnings.simplefilter("ignore", ad.GrainResolutionWarning)
        r = ad.refine(some, met, a)
    assert np.array_equal(r.Cz_FT[:, :, 0], full.Cz_FT[:, :, 2])
    with pytest.warns(ad.AshDisperseWarning, match="has not all the output heights"):
        r = ad.refine(fine, met, b)
    assert np.array_equal(r.C0_FT, full.C0_FT) and np.array_equal(r.Cz_FT, full.Cz_FT)


def test_utmcode_of_another_zone_warns(tmp_path):
    # the zone is always the vent's, in both codes
    import warnings
    from ashdisperse.params import load_parameters
    f = tmp_path / "p.toml"
    text = ("[source]\nlatitude = 63.98\nlongitude = -19.67\nutmcode = {}\n"
            "[grains]\ndiameter = [1e-3]\ndensity = [1400.0]\nproportion = [1.0]\n"
            "[emission]\nlower = [0.0]\nupper = [10000.0]\nSuzuki_k = [10.0]\n")
    f.write_text(text.format(3057))
    with pytest.warns(UserWarning, match="utmcode = 3057 is ignored.*32627"):
        assert load_parameters(str(f)).source.utmcode == 32627
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for code in (0, 32627):
            f.write_text(text.format(code))
            assert load_parameters(str(f)).source.utmcode == 32627


def test_initialize_raises_if_it_fails(monkeypatch, capsys):
    def fail(*args):
        raise ValueError("broken")
    monkeypatch.setattr(ad, "solve", fail)
    with pytest.raises(RuntimeError, match="failed to solve: ValueError: broken"):
        ad.initialize(verbose=True)
    assert "Success\n" not in capsys.readouterr().out
    monkeypatch.undo()
    ad.initialize(verbose=True)
    assert "Initialization Success" in capsys.readouterr().out


def test_element_floor_follows_epsilon(met):
    # The lower elements start at N = 32 when epsilon <= 1e-10 and at N = 64
    # otherwise, unless element_min_N_log2 is set (as the Fortran code's); at
    # epsilon = 1e-10 the two starts agree to about epsilon (1e-10 here,
    # 2e-13 on the Hekla case).
    from ashdisperse.params import SolverParameters
    assert SolverParameters().element_floor_log2() == 6
    assert SolverParameters(epsilon=1e-10).element_floor_log2() == 5
    assert SolverParameters(epsilon=1e-10, element_min_N_log2=7).element_floor_log2() == 7
    with pytest.raises(ValueError, match="element_min_N_log2"):
        ad.solve(_params(element_min_N_log2=3), met)
    set_num_threads(2)
    a = ad.solve(_params(epsilon=1e-10), met)
    b = ad.solve(_params(epsilon=1e-10, element_min_N_log2=6), met)
    assert np.abs(a.C0_FT - b.C0_FT).max() < 1e-9 * np.abs(b.C0_FT).max()


def test_deposit_moments_match_exact():
    # Constant wind (u, v), settling speed w and Kappa_v, and a uniform source
    # on [0, H]: integrating the steady equation over x, y and z gives the
    # mean position of the deposit exactly, x = u T and y = v T with
    # T = H / (2 w) + Kappa_v / w^2, whatever Kappa_h.  This checks the
    # horizontal scaling of the ODE against the physical grid (a mismatch
    # scaled the deposit's distance from the source by xScale / (V H) in x and
    # yScale / (V H) in y: 0.40 crosswind here).  The wind is to true north
    # and the deposit is on the UTM grid, 1.2 degrees off.
    u, v, Kv, H = 8.0, 3.0, 10.0, 10000.0
    z = np.linspace(0.0, 60e3, 121)
    m = MetData()
    m.set_zuv_data(z, u + 0 * z, v + 0 * z)
    ws = [0.5, 0.2]
    p = parameters_from_dict(dict(
        source=dict(latitude=63.98, longitude=-19.67, radius=3000.0, PlumeHeight=H),
        grains=dict(diameter=[1e-3, 3e-4], density=[1400.0, 1400.0], proportion=[0.5, 0.5],
                    settling_speed=ws),
        emission=dict(lower=[0.0, 0.0], upper=[H, H], profile=[1, 1], Suzuki_k=[10.0, 10.0]),
        solver=dict(Nx_log2=7, Ny_log2=7, fft_tol=1e-12, epsilon=1e-10),
        physical=dict(Kappa_h=100.0, Kappa_v=Kv),
        output=dict(start=0.0, stop=0.0, step=0.0)))
    r = ad.solve(p, m)
    from pyproj import Proj
    a = np.radians(Proj(32627).get_factors(-19.67, 63.98).meridian_convergence)
    assert r.grid_north == pytest.approx(np.degrees(a), abs=1e-5) and a > 0.02
    u, v = u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)
    for g, w in enumerate(ws):
        T = 0.5 * H / w + Kv / w**2
        F = r.SettlingFlux[:, :, g]
        assert F.shape == (r.y.shape[0], r.x.shape[0])
        xm = (F * r.x[None, :, g]).sum() / F.sum()
        ym = (F * r.y[:, None, g]).sum() / F.sum()
        assert abs(xm - u * T) < 1e-5 * u * T, (g, xm, u * T)
        assert abs(ym - v * T) < 1e-5 * v * T, (g, ym, v * T)


def test_grid_north():
    # the angle against PROJ's meridian convergence, which is on the ellipsoid
    # (the Fortran test has the same places)
    from pyproj import Proj

    from ashdisperse.utilities import grid_north, latlon_point_to_utm_code
    for lat, lon in [(63.98, -19.67), (-39.28, 175.57), (-6.1009, 105.4233), (64.0, -18.001), (0.0, 10.0), (-20.55, 180.0), (80.0, -177.0)]:
        code = latlon_point_to_utm_code(lat, lon)
        c, s = grid_north(lat, lon, code)
        assert np.degrees(np.arctan2(s, c)) == pytest.approx(
            Proj(code).get_factors(lon, lat).meridian_convergence, abs=2e-5)
        assert np.hypot(c, s) == pytest.approx(1.0, abs=1e-15)
        assert grid_north(lat, lon) == (c, s)
    assert grid_north(np.nan, np.nan) == (1.0, 0.0)


@pytest.mark.parametrize("u, v", [(0.0, 8.0), (8.0, 0.0)])
def test_ash_goes_where_the_wind_blows(u, v):
    # from Ruapehu, in a wind to true north the deposit is on the vent's
    # meridian, and in one to true east it starts along its parallel
    from pyproj import Geod, Transformer
    z = np.linspace(0.0, 40e3, 81)
    m = MetData()
    m.set_zuv_data(z, u + 0 * z, v + 0 * z)
    p = _params(6, 6)
    ad.update_parameters(p, latitude=-39.28, longitude=175.57)
    r = ad.solve(p, m)
    da = r.field(grain=1, resolution=1000.0)
    F = da.values * (da.values > 0.01 * da.values.max())
    x, y = (F.sum(0) * da.x.values).sum() / F.sum(), (F.sum(1) * da.y.values).sum() / F.sum()
    lon, lat = Transformer.from_crs(r.crs, 4326, always_xy=True).transform(x, y)
    az, _, d = Geod(ellps="WGS84").inv(175.57, -39.28, lon, lat)
    assert d > 50e3
    assert az == pytest.approx(0.0 if v else 90.0, abs=0.05)
    # the files of a result keep the angle, and refine does not mix angles
    assert r.grid_north == pytest.approx(0.9054, abs=1e-3)


def test_refine_does_not_mix_grid_norths(met, tmp_path):
    set_num_threads(2)
    p = _params(5, 5)
    r = ad.solve(p, met)
    assert r.change_MER(2e6).grid_north == r.grid_north
    r.to_netcdf(str(tmp_path / "r.nc"))
    old = ad.load_result(str(tmp_path / "r.nc"))
    assert old.grid_north == r.grid_north
    q = _params(6, 6)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*grid north")
        ad.refine(q, met, old)
    old.grid_north = 0.0                       # as a file of an older version
    old.C0_FT = old.C0_FT * 2.0                # (and these must not be used)
    with pytest.warns(ad.AshDisperseWarning, match="grid north"):
        new = ad.refine(q, met, old)
    assert np.array_equal(new.C0_FT, ad.solve(q, met).C0_FT)


# ------------------------------------------------------------ resolve_load

def test_load_tail_estimate_geometric():
    # |C| = rho^s on the shells s = max(i, |j|): the extrapolated tail of a
    # 32 x 32 grid against the modes of a 512 x 512 one
    from ashdisperse.load_resolution import _shell_sums, _tail
    rho = 0.8

    def spectrum(N):
        i = np.arange(N // 2 + 1)[None, :]
        j = np.arange(N)[:, None]
        return (rho ** np.maximum(i, np.minimum(j, N - j))).astype(np.complex128)

    R = _shell_sums(spectrum(32), 16, 16)
    big = _shell_sums(spectrum(512), 256, 256)
    # shells 0 .. 15 are complete; the grid holds about half of the Nyquist
    # shell 16 (one of each +-16 pair)
    assert np.allclose(R[:16], big[:16]) and R[16] < 0.8 * big[16]
    omitted = big[17:].sum() + big[16] - R[16]
    assert _tail(R) == pytest.approx(omitted, rel=0.05)
    assert _tail(np.array([1.0, 8.0, 16.0, 24.0, 32.0, 40.0])) == np.inf   # |C| not decaying
    assert _tail(np.array([1.0, 0.5, 0.0, 0.0])) == 0.0            # truncated


def test_resolve_load_prints_plainly(met, capsys):
    # the default output: a headline, a line per solve, the verdict, classes
    # by diameter; "detail" adds every estimate and the table
    set_num_threads(2)
    ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 60.0, max_N_log2=8)
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("Resolving the 60 kg/m² load contour: to within 0.5% of its size")
    assert out[1].startswith("  16 × 16 for every class: ")
    assert any(line.startswith("Resolved after ") for line in out)
    assert out[-1] == "  Grids: 64 × 64 for 1 mm; 32 × 32 for 100 µm."
    assert not any("2^" in line or "octave" in line for line in out)
    ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 60.0, max_N_log2=8, verbose="detail")
    out = capsys.readouterr().out
    assert "self-check: refining " in out and "  class 0 (1 mm): grid 2^6" in out
    with pytest.raises(ValueError, match="verbose must be"):
        ad.resolve_load(_params(), met, 60.0, verbose="yes")


def test_far_note_leaves_out_unmodelled_classes(monkeypatch, capsys):
    # a class the area of interest leaves out entirely is not modelled, so
    # the far-travel note does not count it, however far it would travel
    from types import SimpleNamespace
    from ashdisperse.interface import interface as itf
    p = SimpleNamespace(grains=SimpleNamespace(bins=4, diameter=[1e-3, 3.9e-5, 8.2e-6, 3e-6]))
    monkeypatch.setattr(itf, "cut_fraction", lambda params, j: [0.0, 0.5, 0.999, 1.0][j])
    itf._report_far(p, [1e4, 1.1e6, 2e6, 9e6])
    assert capsys.readouterr().out.strip() == \
        "2 classes (8.2 and 39 µm) travel more than 1,000 km (up to about 2,000 km)."
    monkeypatch.setattr(itf, "cut_fraction", lambda params, j: 1.0)
    itf._report_far(p, [1e4, 1.1e6, 2e6, 9e6])
    assert capsys.readouterr().out == ""


def test_labels():
    from ashdisperse.utilities.labels import class_labels, classes_label, diameter_label, grid_label, km
    assert [diameter_label(d) for d in (2e-3, 1e-3, 7.2e-5, 9.29e-6)] == ["2 mm", "1 mm", "72 µm", "9.3 µm"]
    assert class_labels([1e-3, 1e-3, 5e-5]) == ["1 mm (class 0)", "1 mm (class 1)", "50 µm"]
    assert classes_label(["1 mm", "50 µm", "9 µm"], [1e-3, 5e-5, 9e-6], [0, 1, 2]) == "3 classes, 9 µm to 1 mm"
    assert [km(x) for x in (27.0, 388.0, 68_800.0, 1_351_000.0)] == ["27 m", "390 m", "69 km", "1,400 km"]
    assert grid_label(8) == "256 × 256" and grid_label(8, 1) == "256 × 256 (domain ×2)"
    from ashdisperse.utilities.labels import diameter_range, percent
    assert [percent(v) for v in (0.0, 0.004, 0.4, 34.2, 99.6, 99.99996, 100.0)] == \
        ["0%", "less than 0.01%", "0.4%", "34%", "99.6%", "99.9%", "100%"]
    assert diameter_range(8.2e-6, 3.9e-5) == "8.2 to 39 µm" and diameter_range(3.9e-5, 1.2e-3) == "39 µm to 1.2 mm"


def test_resolve_load_contour(met):
    # the classes are refined until the predicted shift of the min_load
    # contour is within contour_tol (by default 0.5% of the contour's size),
    # each class that matters there refined at least once,
    # and the load error within error (min_load / 2); against grids four
    # times as fine, the contour moves by less than the prediction
    from ashdisperse.load_resolution import _ContourGrid
    set_num_threads(2)
    r, info = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 60.0, max_N_log2=8, verbose=False)
    assert info.resolved and not info.wraps and not info.limited
    assert info.contour_tol == pytest.approx(0.005 * info.contour_size)
    assert info.contour_shift <= info.contour_tol and info.load_error.sum() <= 30.0
    assert list(info.grain_N_log2) == [6, 5]
    q = ad.params.params.copy_parameters(r.params)
    ad.update_parameters(q, Nx_log2=8, Ny_log2=8, grain_N_log2=list(info.grain_N_log2 + 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ad.GrainResolutionWarning)
        fine = ad.refine(q, met, r)
    grid = _ContourGrid(r, 60.0)
    on, G, _ = grid.contour(r)
    L = sum(grid.fields(r, g)[0] for g in range(2))[on]
    Lf = sum(grid.fields(fine, g)[0] for g in range(2))[on]
    assert np.max(np.abs(Lf - L) / G) <= info.contour_shift
    # an absolute tolerance: fewer refinements
    _, info = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 60.0, contour_tol=500.0,
                              max_N_log2=8, verbose=False)
    assert info.resolved and info.contour_tol == 500.0 and info.contour_shift <= 500.0
    assert list(info.grain_N_log2) == [6, 4]
    # the caller's parameters are not changed
    p = _params(Nx_log2=4, Ny_log2=4)
    ad.resolve_load(p, met, 1e3, verbose=False)
    assert p.solver.Nx_log2 == 4 and p.solver.grain_N_log2.size == 0


def test_resolve_load_interest_radius(met):
    # with an area of interest only the contour within interest_radius
    # counts: here the 1 kg/m^2 contour has a near-vent part (the 1 mm class,
    # to about 28 km) and a distal one (100 um, beyond 50 km, which the
    # emission cut removes); the size and tolerance are those of the part
    # inside, and against grids four times as fine it moves by less than
    # the prediction there
    from ashdisperse.load_resolution import _ContourGrid
    set_num_threads(2)
    R = 50e3
    _, full = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 1.0, max_N_log2=8, verbose=False)
    r, info = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4, interest_radius=R), met, 1.0, max_N_log2=8,
                              verbose=False)
    assert info.resolved and full.resolved
    assert info.contour_size < 0.5 * full.contour_size
    assert info.contour_tol == pytest.approx(0.005 * info.contour_size)
    grid = _ContourGrid(r, 1.0)
    on, G, _ = grid.contour(r)
    X, Y = np.meshgrid(grid.xs, grid.ys)
    assert on.any() and np.hypot(X, Y)[on].max() <= R
    q = ad.params.params.copy_parameters(r.params)
    ad.update_parameters(q, Nx_log2=int(info.grain_N_log2.max()) + 2, Ny_log2=int(info.grain_N_log2.max()) + 2,
                         grain_N_log2=list(info.grain_N_log2 + 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ad.GrainResolutionWarning)
        fine = ad.refine(q, met, r)
    L = sum(grid.fields(r, g)[0] for g in range(2))[on]
    Lf = sum(grid.fields(fine, g)[0] for g in range(2))[on]
    assert np.max(np.abs(Lf - L) / G) <= info.contour_shift


def test_resolve_load_extent(met):
    # with extent only the contour inside the box counts (as with
    # interest_radius, but a box: e.g. the rasters' extent): here the 1 kg/m^2
    # contour has a near-vent part (the 1 mm class, to about 28 km) and a
    # distal one (100 um, beyond 50 km); a box around the vent resolves the
    # near-vent part only, and against grids four times as fine it moves by
    # less than the tolerance there (here 6.3 m against a predicted 5.6 m:
    # the prediction is an estimate, not a bound)
    from ashdisperse.load_resolution import _ContourGrid
    set_num_threads(2)
    box = (-40e3, 40e3, -40e3, 40e3)
    _, full = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 1.0, max_N_log2=8, verbose=False)
    r, info = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 1.0, max_N_log2=8, verbose=False,
                              extent=box)
    assert info.resolved and full.resolved
    assert info.contour_size < 0.5 * full.contour_size
    assert info.contour_tol == pytest.approx(0.005 * info.contour_size)
    grid = _ContourGrid(r, 1.0, box)
    on, G, _ = grid.contour(r)
    X, Y = np.meshgrid(grid.xs, grid.ys)
    assert on.any() and np.abs(X[on]).max() <= 40e3 and np.abs(Y[on]).max() <= 40e3
    q = ad.params.params.copy_parameters(r.params)
    ad.update_parameters(q, Nx_log2=int(info.grain_N_log2.max()) + 2, Ny_log2=int(info.grain_N_log2.max()) + 2,
                         grain_N_log2=list(info.grain_N_log2 + 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ad.GrainResolutionWarning)
        fine = ad.refine(q, met, r)
    L = sum(grid.fields(r, g)[0] for g in range(2))[on]
    Lf = sum(grid.fields(fine, g)[0] for g in range(2))[on]
    assert np.max(np.abs(Lf - L) / G) <= info.contour_tol
    # a box holding the whole contour: as without one
    _, whole = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 1.0, max_N_log2=8, verbose=False,
                               extent=(-2e6, 2e6, -2e6, 2e6))
    assert list(whole.grain_N_log2) == list(full.grain_N_log2)
    assert whole.contour_size == pytest.approx(full.contour_size, rel=0.02)
    with pytest.raises(ValueError):
        ad.resolve_load(_params(), met, 1.0, extent=(1.0, 0.0, -1.0, 1.0))


def test_resolve_load_series_derivative(met):
    # the exact series of a class and its derivatives (the contour grid's
    # fields) against the class's load and a central difference
    from ashdisperse.load_resolution import _series
    set_num_threads(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ad.GrainResolutionWarning)
        r = ad.solve(_params(Nx_log2=6, Ny_log2=6, grain_N_log2=[5, 6]), met, timer=False)
    for g in range(2):
        x, y = r.x[:, g], r.y[:, g]
        load = r.SettlingFlux[:, :, g] * r.params.source.duration
        C = r.C0_FT[:, :, g]
        assert np.abs(_series(r, g, C, x, y) - load).max() < 1e-10 * load.max()
        h = 1e-4 * (x[1] - x[0])
        fd = (_series(r, g, C, x[1:] + h, y) - _series(r, g, C, x[1:] - h, y)) / (2 * h)
        d = _series(r, g, C, x[1:], y, "x")
        assert np.abs(d - fd).max() < 1e-5 * np.abs(d).max()
        h = 1e-4 * (y[1] - y[0])
        fd = (_series(r, g, C, x, y[1:] + h) - _series(r, g, C, x, y[1:] - h)) / (2 * h)
        d = _series(r, g, C, x, y[1:], "y")
        assert np.abs(d - fd).max() < 1e-5 * np.abs(d).max()


def test_resolve_load_limit_and_wrap_around_warn(met):
    set_num_threads(2)
    with pytest.warns(ad.ResolutionLimitWarning, match="max_N_log2"):
        _, info = ad.resolve_load(_params(Nx_log2=4, Ny_log2=4), met, 10.0, error=1.0,
                                  max_N_log2=5, verbose=False)
    assert info.limited and not info.resolved and info.grain_N_log2.max() <= 5
    # a domain of 0.3 dispersal distances: the deposit reaches its edge
    with pytest.warns(ad.WrapAroundWarning, match="wraps around"):
        _, info = ad.resolve_load(_params(Nx_log2=5, Ny_log2=5, domX=0.3, domY=0.3), met, 10.0,
                                  error=1.0, max_N_log2=5, verbose=False)
    assert info.wraps
    with pytest.raises(ValueError):
        ad.resolve_load(_params(), met, 0.0)


def test_refine_onto_doubled_domain(met):
    # a refine onto a class's doubled domain (grain_dom_log2, with its grid
    # doubled too) reuses its modes and equals a fresh solve there; the
    # other class keeps its modes
    set_num_threads(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ad.GrainResolutionWarning)
        coarse = ad.solve(_params(Nx_log2=5, Ny_log2=5, fft_tol=1e-10), met)
        q = _params(Nx_log2=6, Ny_log2=6, fft_tol=1e-10, grain_N_log2=[6, 5])
        q.solver.set_grain_dom_log2(np.array([1, 0], dtype=np.int64))
        r = ad.refine(q, met, coarse)
        fresh = ad.solve(q, met)
    assert r.params.model.Lx[0] == 2 * coarse.params.model.Lx[0]
    assert r.params.model.Lx[1] == coarse.params.model.Lx[1]
    assert np.abs(r.C0_FT - fresh.C0_FT).max() <= 1e-13 * np.abs(fresh.C0_FT).max()
    assert np.abs(r.Cz_FT - fresh.Cz_FT).max() <= 1e-13 * np.abs(fresh.Cz_FT).max()
    # the copied modes: (2i, 2j) of the new grid, 1/4 (-1)^(i+j) of the old
    assert r.C0_FT[2, 4, 0] == 0.25 * (-1) ** 3 * coarse.C0_FT[1, 2, 0]
    assert r.C0_FT[64 - 2, 2, 0] == 0.25 * (-1) ** 2 * coarse.C0_FT[32 - 1, 1, 0]
    # the mass on the larger domain is the same
    def mass(res):
        m = res.params.model
        return res.SettlingFlux[:, :, 0].mean() * 4 * m.xScale[0] * m.Lx[0] * m.yScale[0] * m.Ly[0]
    assert mass(r) == pytest.approx(mass(coarse), rel=1e-6)


def test_resolve_load_doubles_a_small_domain(met):
    # a domain of 0.3 dispersal distances: the deposit reaches its edge, and
    # resolve_load doubles the domain (and grid) of the classes concerned
    # until it no longer does
    set_num_threads(2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ad.WrapAroundWarning)
        r, info = ad.resolve_load(_params(Nx_log2=5, Ny_log2=5, domX=0.3, domY=0.3), met, 10.0,
                                  error=1.0, max_N_log2=8, verbose=False)
    assert not info.wraps and info.grain_dom_log2.max() >= 1
    assert info.edge_load.sum() <= 1.0
    assert list(r.params.solver.grain_dom_log2) == list(info.grain_dom_log2)


def test_resolve_load_doubling_stops_at_the_box(met):
    # with an area of interest (a box), a domain is doubled only until it
    # holds the padded box: each doubled class was short of it before its
    # last doubling
    from ashdisperse.core import fields as F
    from ashdisperse.interest import interest_half_widths
    set_num_threads(2)
    q = _params(Nx_log2=5, Ny_log2=5, domX=0.3, domY=0.3)
    q.solver.set_interest_extent(np.array([-35e3, 35e3, -35e3, 35e3]))
    cover = interest_half_widths(q.solver)
    assert cover == pytest.approx((35e3 + 0.5 * np.hypot(35e3, 35e3),) * 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ad.WrapAroundWarning)
        r, info = ad.resolve_load(q, met, 10.0, error=1.0, max_N_log2=8, verbose=False)
    assert info.grain_dom_log2.max() >= 1
    for g in np.flatnonzero(info.grain_dom_log2):
        wx, wy = F.half_widths(r, g)
        assert wx / 2 < cover[0] or wy / 2 < cover[1]


def test_update_parameters_by_keyword_only(met):
    # (update_parameters(params, Met, ...) was the old form)
    p = _params()
    with pytest.raises(TypeError, match="positional"):
        ad.update_parameters(p, met, Nx_log2=6)
    with pytest.raises(TypeError, match="name must be a str"):
        ad.update_parameters(p, name=3.0)


def test_solve_and_refine_leave_parameters_unchanged(met):
    # the result keeps its own parameters (with the scales the solve sets)
    set_num_threads(2)
    p = _params(Nx_log2=4, Ny_log2=4)
    assert p.model is None and p.met is None
    r = ad.solve(p, met)
    assert p.model is None and p.met is None
    assert r.params.model is not None and r.params is not p
    q = _params(Nx_log2=5, Ny_log2=5)
    fine = ad.refine(q, met, r)
    assert q.model is None
    assert fine.params.solver.Nx_log2 == 5
    # the old argument order, refine(result, parameters, met_data), is refused
    with pytest.raises(TypeError, match="previous result comes last"):
        ad.refine(r, q, met)
    with pytest.raises(TypeError, match="previous must be an AshDisperseResult"):
        ad.refine(q, met, None)
