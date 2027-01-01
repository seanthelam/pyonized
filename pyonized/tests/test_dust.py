import sys

import numpy as np
import pytest

import pyonized as py
from pyonized.extinction import ZGR23_AV_PER_E


class FakeCumulative:
    """Behaves like a Bayestar query: 1 unit per kpc, unmapped at b < 0, flat past 2 kpc."""

    def __call__(self, coords, mode):
        d = coords.distance.to_value("kpc")
        out = np.minimum(d, 2.0) + 1e-3 * np.sin(1e4 * d)  # small non-monotonic noise
        return np.where(coords.b.deg < 0, np.nan, out)


def test_cumulative_map():
    grid = py.Grid.directions([10, 10], [5, -5], np.linspace(0, 4000, 41))
    dust = py.MapDust("bayestar", query=FakeCumulative())
    d_av = dust.differential(grid)
    assert np.all(d_av[0] >= 0) and np.all(np.isnan(d_av[1]))
    assert d_av[0].sum() == pytest.approx(2 * 2.742, rel=2e-3)
    limited = py.MapDust("bayestar", query=FakeCumulative(), max_distance=1000).differential(grid)
    assert np.isfinite(limited[0]).sum() == 10


def test_composite_and_coverage_warning():
    grid = py.Grid.directions([10, 10], [5, -5], np.linspace(0, 4000, 41))
    bayestar = py.MapDust("bayestar", query=FakeCumulative(), max_distance=1000)
    both = py.CompositeDust([bayestar, py.DensityDust(0.5)]).differential(grid)
    assert both[0].sum() == pytest.approx(2.742 + 1.5, rel=5e-3)
    assert both[1].sum() == pytest.approx(2.0)
    gas = py.GasComponent("g", 0.1)
    with pytest.warns(UserWarning, match="lower limit"):
        result = py.ForwardModel(grid, gas, bayestar).run("Ha")
    np.testing.assert_allclose(result.unmapped_fraction("Ha"), [0.75, 1.0])


@pytest.mark.parametrize("order", ["NESTED", "RING"])
def test_edenhofer_reader(tmp_path, order):
    """The real dustmaps class, on a small file in the published format."""
    pytest.importorskip("dustmaps")
    from astropy.io import fits

    had_healpy = "healpy" in sys.modules
    nside, bounds = 4, np.linspace(69.0, 1250.0, 60)
    centers = 0.5 * (bounds[1:] + bounds[:-1])
    rho, inner = 1e-3, 0.02
    main = fits.ImageHDU(np.full((59, 12 * nside**2), rho, "f4"), name="MEAN")
    main.header.update(NSIDE=nside, ORDERING=order)
    zero = fits.ImageHDU(np.full(12 * nside**2, inner, "f4"), name="MEAN OF INTEGRATED INNER")
    zero.header.update(NSIDE=nside, ORDERING=order, CTYPE="INNER DENSITY INTEGRATED WITHIN 69.0 PC")
    table = lambda name, x: fits.BinTableHDU.from_columns([fits.Column(name, "D", array=x)])
    path = tmp_path / "map.fits"
    fits.HDUList([fits.PrimaryHDU(), main, zero, table("radial pixel centers", centers),
                  table("radial pixel boundaries", bounds)]).writeto(path)

    dust = py.MapDust("edenhofer2023", map_fname=str(path))
    grid = py.Grid.directions([0, 123], [0, -40], np.r_[0, 69.0, np.linspace(100, 1250, 24), 1500])
    d_av = dust.differential(grid)
    assert np.all(np.isnan(d_av[:, -1]))
    np.testing.assert_allclose(d_av[:, 0], inner * ZGR23_AV_PER_E, rtol=1e-5)
    np.testing.assert_allclose(d_av[:, 1:-1].sum(1), rho * (1250 - 69) * ZGR23_AV_PER_E, rtol=1e-4)
    assert dust.law.name == "zgr23"
    assert ("healpy" in sys.modules) == had_healpy  # the stand-in does not leak


def test_extinction_laws():
    for name in ("fitzpatrick99", "ccm89", "odonnell94", "fm07", "zgr23"):
        law = py.ExtinctionLaw(name)
        assert law(5500.0) == pytest.approx(1, abs=0.03)
        assert 1.05 < law(4861.3) < 1.25 and 0.7 < law(6562.8) < 0.85
    with pytest.raises(ValueError, match="covers"):
        py.ExtinctionLaw("zgr23")(3727.0)


# -- scattering --------------------------------------------------------------
def single_scattering(g, radius, emissivity, kappa_albedo):
    """Observer at the centre of a thin uniform sphere: direct integration."""
    from pyonized.scattering import henyey_greenstein

    mu, w = np.polynomial.legendre.leggauss(64)
    x, wx = np.polynomial.legendre.leggauss(64)
    total = 0.0
    for r, wr in zip(0.5 * radius * (x + 1), 0.5 * radius * wx):
        path = -r * mu + np.sqrt(radius**2 - r**2 * (1 - mu**2))
        total += wr * 2 * np.pi * np.sum(w * path * henyey_greenstein(mu, g))
    return emissivity * kappa_albedo * total


@pytest.mark.parametrize("g", [0.0, 0.5])
def test_scattering_matches_direct_integration(g):
    grid = py.Grid.healpix(2, np.linspace(0, 1000, 21))
    gas = py.GasComponent("g", 0.1, velocity=0)
    result = py.ForwardModel(grid, gas, py.DensityDust(0.02)).run("Ha")
    got, err = py.scattered_light(result, "Ha", albedo=0.6, g=g, n_photons=2_000_000, seed=3)
    kappa = 0.4 * np.log(10) * 0.02 * result.law(6562.8) / 1000
    want = single_scattering(g, 1000.0, float(result.intensity("Ha", False)[0]) / 1000, 0.6 * kappa)
    error = np.sqrt((err**2).sum()) / got.size
    assert error / want < 0.03
    assert abs(got.mean() - want) < 4 * error + 0.01 * want


def test_scatter_angles():
    from pyonized.scattering import _scatter, henyey_greenstein

    d = np.tile([0.0, 0.6, 0.8], (200_000, 1))
    new = _scatter(np.random.default_rng(0), d, 0.5)
    assert (new * d).sum(1).mean() == pytest.approx(0.5, abs=0.005)
    mu = np.linspace(-1, 1, 20001)
    assert 2 * np.pi * np.trapezoid(henyey_greenstein(mu, 0.5), mu) == pytest.approx(1, abs=1e-6)
