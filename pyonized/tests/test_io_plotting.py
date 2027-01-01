import matplotlib.pyplot as plt
import numpy as np
import pytest

import pyonized as py
from pyonized import plotting


def model(grid):
    gas = py.GasModel([py.diffuse_gas(), py.hii_region(30, 0, 500, 120, 3.0)])
    return py.ForwardModel(grid, gas, py.DensityDust(1.0)).run()


def test_survey_round_trip(tmp_path):
    grid = py.Grid.healpix(4, [0, 400, 800])
    result = model(grid)
    path = str(tmp_path / "maps.fits")
    py.to_table(result).write(path)
    survey = py.load_survey(path, "GLON", "GLAT", "HA_OBSERVED")
    value, err = py.match_to_grid(survey, grid, radius=0.5)
    np.testing.assert_allclose(value, result.intensity("Ha"))
    assert np.all(np.isnan(err))
    with pytest.raises(KeyError, match="GLON"):
        py.load_survey(path, "nope", "GLAT", "HA_OBSERVED")


def test_match_weights():
    survey = {k: np.array(v, float) for k, v in
              dict(l=[10, 10.1, 50], b=[0, 0, 0], intensity=[1, 4, 9], error=[1, 2, 1]).items()}
    value, err = py.match_to_grid(survey, py.Grid.directions([10, 200], 0, [0, 1]), 1.0)
    assert value[0] == pytest.approx((1 + 4 / 4) / 1.25) and err[0] == pytest.approx(1.25**-0.5)
    assert np.isnan(value[1])


def test_figures_draw():
    edges = np.linspace(0, 1000, 11)
    sky, patch = (model(g) for g in (py.Grid.healpix(4, edges), py.Grid.patch((30, 0), (20, 20), 4, edges)))
    fan = model(py.Grid.slice(edges, n=36))
    plotting.plot_map(sky.grid, sky.intensity("Ha"), log=True)
    plotting.plot_map(patch.grid, py.geometry_bias(patch)["oiii_hb"], center=0)
    plotting.plot_slice(fan.grid, fan.cells("Ha"), log=True)
    plotting.plot_bpt(patch)
    plotting.plot_bpt(patch, kind="sii", corrected=True)
    plotting.plot_sightline(patch)
    plotting.plot_spectrum(patch)
    rec = py.infer_emission(patch, py.mock_observations(patch, ("Ha", "Hb")))
    plotting.plot_reconstruction(rec, truth=patch.cells("Ha", False))
    plt.close("all")
