"""The banded solver (core.banded, solver.banded) and the pieces it is made
of, against the collocation solver and dense solves."""
import json

import numpy as np
import pytest
from test_solver import _BL, _kv_params, _kvm_params, _params, _with_emission, met  # noqa: F401

import ashdisperse as ad
from ashdisperse.config import set_num_threads


def _differences(a, b):
    """Largest difference of the ground and level coefficients of a from b,
    relative to the largest of each grain class."""
    def d(x, y):
        return max(np.max(np.abs(x[..., g] - y[..., g])) / np.max(np.abs(y[..., g])) for g in range(y.shape[-1]))
    return d(a.C0_FT, b.C0_FT), d(a.Cz_FT, b.Cz_FT)


@pytest.mark.parametrize("case", ["constant", "kappa_v", "kappa_v_model", "inside", "uniform", "uneven", "interest"])
def test_matches_collocation(met, case):  # noqa: F811
    # the same elements (bisection partition) and coefficients: converged
    # tightly, the two solvers agree
    set_num_threads(2)
    kw = dict(Nx_log2=4, Ny_log2=4, epsilon=1e-12, maxN_log2=9, met_partition="bisect", element_min_N_log2=6,
              met_fit_tol=1e-6)
    if case == "kappa_v_model":
        kw.pop("Nx_log2"), kw.pop("Ny_log2")
    if case == "uneven":
        kw.update(Nx_log2=5, grain_N_log2=[4, 3])
    if case == "interest":
        kw.update(interest_radius=30e3)

    def solve(banded):
        if case == "kappa_v":
            p = _kv_params(*_BL, banded=banded, **kw)
        elif case == "kappa_v_model":
            p = _kvm_params(banded=banded, **kw)
        else:
            p = _params(banded=banded, **kw)
        if case == "inside":
            _with_emission(p, lower=2000.0, upper=8000.0, Suzuki_k=4.0)
        if case == "uniform":
            _with_emission(p, profile=1, lower=3000.0, upper=7000.0)
        return ad.solve(p, met)

    a, b = solve(True), solve(False)
    assert a.params.solver.banded and not b.params.solver.banded
    assert a.converged and b.converged
    assert np.array_equal(a.C0_FT != 0, b.C0_FT != 0)   # the same modes
    d0, dz = _differences(a, b)
    assert d0 < 2e-11 and dz < 2e-11


def test_errors_are_below_epsilon(met):  # noqa: F811
    # against a tightly converged collocation solve with the same met fits
    set_num_threads(2)
    kw = dict(Nx_log2=4, Ny_log2=4, met_fit_tol=1e-8)
    ref = ad.solve(_params(banded=False, epsilon=1e-13, maxN_log2=9, **kw), met)
    for partition in ("bisect", "cost"):
        r = ad.solve(_params(epsilon=1e-8, met_partition=partition, **kw), met)
        assert max(_differences(r, ref)) < 1e-8


def _set_up(met, **kw):  # noqa: F811
    """The parameters, elements, bands and columns that solve() uses."""
    from ashdisperse.containers import VelocityContainer
    from ashdisperse.core.banded import band_columns, build_band_ops
    p = ad.solve(_params(Nx_log2=4, Ny_log2=4, **kw), met).params
    vel = VelocityContainer(p, met, np.empty((0, 0)))
    return p, vel, build_band_ops(p, vel), band_columns(p, vel)


def test_modes_do_not_depend_on_their_batch(met):  # noqa: F811
    # one mode alone, in another lane and beside modes that need other
    # levels: bit for bit the same
    from ashdisperse.core.banded import band_work, banded_batch
    from ashdisperse.spectral.simd import LANES
    set_num_threads(1)
    p, _, ops, col = _set_up(met, epsilon=1e-10, element_min_N_log2=5, maxN_log2=9)
    kx = np.arange(0.0, 200.0, 8.0)
    ky = np.arange(0.0, 200.0, 8.0)
    n = kx.size
    f = np.full((n, n, 2), 0.7 - 0.2j)
    work = band_work(ops, 1)

    def solve(g, li, lj):
        c0 = np.zeros((n, n, 2), dtype=complex)
        cz = np.zeros((n, n, col.z.size, 2), dtype=complex)
        lev = np.zeros((n, n, 2), dtype=np.int64)
        banded_batch(g, np.array(li), np.array(lj), kx, ky, f, np.zeros(len(li), dtype=np.int64), ops, col,
                     work, 0, c0, cz, lev)
        return c0[lj, li, g], cz[lj, li, :, g], lev[lj, li, g]

    li = [0, 24, 3, 11, 24, 0, 1, 7][:LANES]
    lj = [0, 24, 5, 2, 0, 24, 1, 19][:LANES]
    levels = set()
    for g in range(2):
        c0, cz, lev = solve(g, li, lj)
        levels |= set(lev)
        for m in range(LANES):
            one = solve(g, li[m : m + 1], lj[m : m + 1])
            assert one[0][0] == c0[m] and np.array_equal(one[1][0], cz[m]) and one[2][0] == lev[m]
        back = solve(g, li[::-1], lj[::-1])
        assert np.array_equal(back[0][::-1], c0) and np.array_equal(back[1][::-1], cz)


def test_pivoted_fallback(met):  # noqa: F811
    # every element solved again with partial pivoting (PIVOT_GUARD raised
    # above any ratio): the same solution
    from ashdisperse.solver import ade_ft_refine_banded, source_xy_dimless
    from ashdisperse.spectral import grid_freq
    set_num_threads(2)
    p, _, ops, col = _set_up(met, epsilon=1e-10)
    x, kx = grid_freq(16)
    _, f = source_xy_dimless(x, x, p)
    none = (np.zeros((0, 1, 2), complex), np.zeros((0, 1, col.z.size, 2), complex), np.zeros((0, 1, 2), bool))
    c0, cz, un = ade_ft_refine_banded(*none, kx, kx, f, ops, col, True, 2)
    d0, dz, dun = ade_ft_refine_banded(*none, kx, kx, f, ops._replace(guard=2.0), col, True, 2)
    assert not un.any() and not dun.any()
    assert not np.array_equal(c0, d0)     # the fallback was used
    assert np.max(np.abs(c0 - d0)) < 1e-12 * np.abs(c0).max()
    assert np.max(np.abs(cz - dz)) < 1e-12 * np.abs(cz).max()


@pytest.mark.parametrize("n, m", [(14, 1), (30, 2), (62, 5), (20, 16)])
def test_band_solves_match_dense(n, m):
    from ashdisperse.core.banded import batch_solve
    from ashdisperse.spectral.lapack import band_solve_pivot
    from ashdisperse.spectral.simd import LANES
    rng = np.random.default_rng(n)
    bl, bu, w = m + 2, m + 4, 2 * m + 7

    def cplx(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    A = cplx(LANES, n, w)
    A[:, :, bl] += 4.0 * w
    B = cplx(LANES, n, 3)
    dense = np.zeros((LANES, n, n), complex)
    for i in range(n):
        for j in range(max(0, i - bl), min(n, i + bu + 1)):
            dense[:, i, j] = A[:, i, j - i + bl]
    X = np.linalg.solve(dense, B)

    def lanes(Y):   # (lane, ...) to the solver's layout (..., re/im, lane)
        return np.stack((Y.real, Y.imag), axis=-1).transpose(*range(1, Y.ndim), Y.ndim, 0).ravel()
    b = lanes(B)
    worst = np.empty(LANES)
    batch_solve(n, bl, bu, 3, lanes(A), b, np.empty(2 * LANES * n), worst)
    b = b.reshape(n, 3, 2, LANES)
    got = (b[:, :, 0] + 1j * b[:, :, 1]).transpose(2, 0, 1)
    assert np.allclose(got, X, rtol=0, atol=1e-13 * np.abs(X).max())
    assert np.all(worst > 0.1) and np.all(worst <= 1.0)

    # with pivoting, a matrix that needs it
    dense[0, np.arange(n), np.arange(n)] = 0.0
    G = np.zeros((n, 2 * bl + bu + 1), complex)
    for i in range(n):
        for j in range(max(0, i - bl), min(n, i + bu + 1)):
            G[j, bl + bu + i - j] = dense[0, i, j]
    x = np.ascontiguousarray(B[0].T)
    band_solve_pivot(G, bl, bu, x)
    Y = np.linalg.solve(dense[0], B[0])
    assert np.allclose(x.T, Y, rtol=0, atol=1e-9 * np.abs(Y).max())


def test_cost_partition(met):  # noqa: F811
    # accurate pieces, the met levels that must be boundaries among their
    # ends, and no dearer than the bisection
    from ashdisperse.containers.velocities import (MET_FIT_BIAS, _met_fit_errors, banded_element_cost,
                                                   cost_partition, fixed_levels, profile_partition)
    from ashdisperse.met.met import MetData
    z = np.linspace(0.0, 40e3, 801)     # 200 levels below the plume top: dense
    spd = 5.0 + 25.0 * np.exp(-((z - 11e3) / 5e3) ** 2) + 0.3 * np.sin(z / 700.0)
    dense = MetData()
    dense.set_zuv_data(z, spd, 0.4 * spd)
    for m, n_fixed in ((met, 18), (dense, 0)):
        p = ad.solve(_params(Nx_log2=3, Ny_log2=3), m).params
        H, M = p.source.PlumeHeight, p.solver.met_cheb_N
        tol = 1e-4
        pts, sizes, ok = cost_partition(p, m, H, M, tol)
        assert ok and pts[0] == 0.0 and pts[-1] == 1.0 and np.all(np.diff(pts) > 0)
        fixed = fixed_levels(m, H)
        assert fixed.size >= n_fixed
        assert all(np.min(np.abs(pts - f)) < 1e-12 for f in fixed)
        for e in range(sizes.size):
            err, bias = _met_fit_errors(p, m, pts[e], pts[e + 1], H, sizes[e])
            assert err <= tol and bias <= MET_FIT_BIAS * tol
        _, other, _ = profile_partition(p, m, H, M, tol)
        assert (sum(banded_element_cost(s - 1) for s in sizes)
                <= sum(banded_element_cost(s - 1) for s in other) + 1e-12)


def test_parameters(tmp_path, met):  # noqa: F811
    from ashdisperse.params import SolverParameters, load_parameters, save_parameters
    s = SolverParameters()
    assert s.banded and s.met_partition == "auto" and s.maxN_log2 == 9 and s.partition_by_cost()
    s = SolverParameters(banded=False)
    assert not s.banded and s.maxN_log2 == 8 and not s.partition_by_cost()
    assert SolverParameters(banded=False, met_partition="cost").partition_by_cost()
    assert not SolverParameters(met_partition="bisect").partition_by_cost()
    with pytest.raises(ValueError, match="met_partition must be"):
        ad.solve(_params(met_partition="best"), met)

    p = _params(Nx_log2=3, Ny_log2=3)
    ad.update_parameters(p, banded=False, met_partition="cost")
    f = tmp_path / "p.toml"
    save_parameters(p, file=str(f))
    q = load_parameters(str(f))
    assert not q.solver.banded and q.solver.met_partition == "cost"

    # results record how they were solved; a file that does not say is from
    # before the banded solver
    import netCDF4
    for banded in (True, False):
        r = ad.solve(_params(Nx_log2=3, Ny_log2=3, banded=banded), met)
        f = str(tmp_path / f"r{banded}.nc")
        r.to_netcdf(f)
        assert bool(ad.load_result(f).params.solver.banded) is banded
    with netCDF4.Dataset(str(tmp_path / "rTrue.nc"), "a") as d:
        rec = json.loads(d.solver)
        del rec["banded"], rec["met_partition"]
        d.solver = json.dumps(rec)
    old = ad.load_result(str(tmp_path / "rTrue.nc")).params.solver
    assert not old.banded and old.met_partition == "auto" and not old.partition_by_cost()
