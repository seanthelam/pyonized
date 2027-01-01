import numpy as np
import pytest

import pyonized as py
from pyonized.inference import _cholesky

EDGES = np.linspace(0, 3000, 31)


def setup(npix=1, u=None, lines=("Ha", "Hb", "SIII9531"), l=35.0):
    grid = py.Grid.directions(np.full(npix, l), 0.0, EDGES)
    density = 0.1 if u is None else (lambda p: 0.1 * np.exp(0.5 * u))
    gas = py.GasComponent("g", density, turbulence=8.0)
    return py.ForwardModel(grid, gas, py.DensityDust(1.0)).run(lines)


def draw(npix, sigma=0.5, length=300.0, seed=0):
    r = 0.5 * (EDGES[1:] + EDGES[:-1])
    chol = sigma * _cholesky(np.abs(r[:, None] - r), length)
    return np.random.default_rng(seed).normal(size=(npix, r.size)) @ chol.T


def test_constraint_count_is_bounded_by_lines():
    prior, truth = setup(), setup(u=draw(1))
    for lines in (("Ha",), ("Ha", "Hb"), ("Ha", "Hb", "SIII9531")):
        rec = py.infer_emission(prior, py.mock_observations(truth, lines, 0.01), sigma=0.5, length=300)
        assert rec.converged
        assert 0.5 < rec.n_constraints[0] <= len(lines)
        assert np.all((rec.information >= 0) & (rec.information <= 1))


def test_velocities_add_depth_information():
    prior, truth = setup(), setup(u=draw(1))
    kw = dict(sigma=0.5, length=300)
    flat = py.infer_emission(prior, py.mock_observations(truth, "Ha", 0.03), **kw)
    obs = py.mock_observations(truth, "Ha", 0.03, velocity_edges=np.arange(-30, 91, 4.0))
    resolved = py.infer_emission(prior, obs, **kw)
    assert resolved.n_constraints[0] > flat.n_constraints[0] + 1
    assert resolved.predicted[0].shape == obs[0].intensity.shape


@pytest.mark.parametrize("sigma", [0.5, 1.0])
@pytest.mark.parametrize("velocity", [False, True])
def test_posterior_is_calibrated(velocity, sigma):
    """Truths drawn from the prior must fall inside the quoted errors."""
    npix = 300
    u = draw(npix, sigma)
    prior, truth = setup(npix), setup(npix, u=u)
    edges = np.arange(-30, 91, 6.0) if velocity else None
    obs = py.mock_observations(truth, "Ha" if velocity else ("Ha", "Hb"), 0.05, velocity_edges=edges)
    rec = py.infer_emission(prior, obs, sigma=sigma, length=300)
    print(rec)
    pull = (u - rec.log_scale) / rec.log_scale_std
    print('pull', pull.mean(), pull.std())
    assert pull.std() == pytest.approx(1, abs=0.1)
    assert abs(pull.mean()) < 0.1
    assert np.mean((u - rec.log_scale) ** 2) < np.mean(u**2)


def test_sky_correlation_fills_gaps():
    grid = py.Grid.patch((35, 0), (5, 1), 1.0, EDGES)
    dust = py.DensityDust(1.0)
    prior = py.ForwardModel(grid, py.GasComponent("g", 0.1), dust).run("Ha")
    truth = py.ForwardModel(grid, py.GasComponent("g", 0.2), dust).run("Ha")
    obs = py.mock_observations(truth, "Ha", 0.02)
    obs[0].intensity[0, 2] = np.nan
    alone = py.infer_emission(prior, obs, length=1000)
    joint = py.infer_emission(prior, obs, length=1000, sky_length=10)
    np.testing.assert_allclose(alone.log_scale[2], 0, atol=1e-4)
    assert joint.log_scale[2].mean() > 0.5
    assert np.isnan(joint.predicted[0][0, 2]) and joint.n_data == 4


def test_input_errors():
    prior = setup()
    with pytest.raises(ValueError, match="not run"):
        py.infer_emission(prior, py.Observation("OIII5007", 1.0, 0.1))
    with pytest.raises(ValueError, match="positive"):
        py.infer_emission(prior, py.Observation("Ha", np.array([1.0]), 0.0))
