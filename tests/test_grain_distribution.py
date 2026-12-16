"""Grain classes of a continuous distribution (params.grain_distribution)."""
import numpy as np
import pytest
from test_solver import _params, met  # noqa: F401  (met is a fixture)

import ashdisperse as ad


def test_proportions_may_exceed_one_by_rounding():
    p = _params()
    p.grains.from_lists([1e-4] * 20, [2000.0] * 20, [0.05] * 20)
    assert np.sum(p.grains.proportion) > 1
    assert p.grains.validate() == 1
    p.grains.proportion[0] += 1e-6
    with pytest.raises(ValueError, match="sum of the proportions"):
        p.grains.validate()


def test_lognormal_bins():
    from math import erf

    p = _params(grain_N_log2=[4, 5], grain_dom_log2=[0, 1])
    phi = ad.set_grain_distribution(p, (2.0, 1.5), -1.0, 7.0, density=lambda q: 1500.0 + 100.0 * q)
    assert phi.size == p.grains.bins == p.emission.len() == 32
    np.testing.assert_allclose(phi, -0.875 + 0.25 * np.arange(32))
    np.testing.assert_allclose(p.grains.diameter, 1e-3 * 2.0 ** -phi)
    np.testing.assert_allclose(p.grains.density, 1500.0 + 100.0 * phi)
    cdf = np.array([erf((q - 2.0) / 1.5 / 2**0.5) for q in np.linspace(-1.0, 7.0, 33)])
    np.testing.assert_allclose(p.grains.proportion, np.diff(cdf) / (cdf[-1] - cdf[0]), rtol=1e-10)
    assert set(p.emission.Suzuki_k) == {10.0} and set(p.emission.upper) == {10000.0}
    assert p.solver.grain_N_log2.size == 0 and p.solver.grain_dom_log2.size == 0
    assert p.grains.validate() == 1 and p.emission.validate() == 1


def test_spacing_is_a_maximum_and_empty_bins_are_dropped():
    p = _params()
    assert ad.set_grain_distribution(p, lambda q: 1.0, 0.0, 1.0, spacing=0.3).size == 4
    np.testing.assert_allclose(p.grains.proportion, 0.25)
    phi = ad.set_grain_distribution(p, lambda q: np.where((q < 1) | (q > 2), 1.0, 0.0), 0.0, 3.0, spacing=0.5)
    np.testing.assert_allclose(phi, [0.25, 0.75, 2.25, 2.75])


def test_errors_leave_the_parameters_alone():
    p = _params()
    before = list(p.grains.diameter)
    for args, kw, match in (
        (((2, 1), 3, 3), {}, "phi_min"),
        (((2, 1), 0, 3), dict(spacing=0.0), "spacing"),
        (((2, 0), 0, 3), {}, "standard deviation"),
        ((lambda q: q - 1, 0, 3), {}, "not negative"),
        ((lambda q: 0 * q, 0, 3), {}, "no mass"),
        (((2, 1), 0, 3), dict(density=0.0), "density"),
    ):
        with pytest.raises(ValueError, match=match):
            ad.set_grain_distribution(p, *args, **kw)
    p.emission.Suzuki_k[1] = 4.0
    with pytest.raises(ValueError, match="one emission profile"):
        ad.set_grain_distribution(p, (2, 1), 0, 3)
    assert list(p.grains.diameter) == before


def test_solve_and_save(met, tmp_path):  # noqa: F811
    p = _params(Nx_log2=4, Ny_log2=4)
    ad.set_grain_distribution(p, (2.0, 1.0), 0.0, 4.0, spacing=0.5)
    with pytest.warns(ad.GrainResolutionWarning):
        r = ad.solve(p, met)
    assert r.converged and r.grain_classes == 8
    f = str(tmp_path / "p.toml")
    ad.save_parameters(p, f)
    q = ad.load_parameters(f)
    assert q.grains.diameter == p.grains.diameter and q.grains.proportion == p.grains.proportion
