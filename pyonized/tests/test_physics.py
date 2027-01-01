"""Forward model against analytic solutions and independent references."""
import numpy as np
import pytest

import pyonized as py
from pyonized.emissivity import _atom, rayleigh_per_erg
from pyonized.grid import R_SUN
from pyonized.model import PC_CM

PLAIN = dict(abundances={"N": 7.5e-5, "O": 3.2e-4, "S": 1.86e-5}, velocity=0.0)


@pytest.mark.parametrize("name", list(py.LINES))
def test_table_matches_pyneb(name):
    line = py.LINES[name]
    kw = dict(lev_i=line.levels[0], lev_j=line.levels[1]) if line.levels else dict(wave=line.wavelength)
    for T, n in [(5123.0, 0.07), (8000.0, 3.3), (12345.0, 777.0)]:
        direct = float(_atom(line.element, line.stage).getEmissivity(T, n, **kw))
        assert py.emissivity(name, T, n) == pytest.approx(direct, rel=5e-3)


def test_emission_measure_to_rayleighs():
    """Haffner et al. (2003): EM = 2.75 T4^0.9 I(R), at 10^4 K."""
    grid = py.Grid.sightline(0, 90, [0, 100])
    gas = py.GasComponent("g", density=0.1, temperature=1e4, **PLAIN)
    result = py.ForwardModel(grid, gas).run("Ha")
    assert result.emission_measure() == pytest.approx(1.0)
    assert result.intensity("Ha") == pytest.approx(1 / 2.75, rel=0.02)


def test_forbidden_line_by_hand():
    grid = py.Grid.sightline(0, 90, [0, 100])
    gas = py.GasComponent("g", 0.2, 7000.0, ionization={"H+": 0.5, "N+": 0.6}, filling_factor=0.25, **PLAIN)
    got = py.ForwardModel(grid, gas).run("NII6583").intensity("NII6583")
    clump = 0.8
    n_ion = clump / 0.5 * 7.5e-5 * 0.6
    eps = float(_atom("N", 2).getEmissivity(7000.0, clump, wave=6583))
    want = eps * clump * n_ion * 0.25 * 100 * PC_CM / (4 * np.pi) * rayleigh_per_erg(6583.5)
    assert got == pytest.approx(want, rel=5e-3)


@pytest.mark.parametrize("n_cells", [1, 7, 200])
@pytest.mark.parametrize("av", [1e-6, 1.0, 30.0])
def test_mixed_slab_is_exact_at_any_resolution(n_cells, av):
    grid = py.Grid.sightline(10, 0, np.linspace(0, 1000, n_cells + 1))
    gas = py.GasComponent("g", 1.0, **PLAIN)
    result = py.ForwardModel(grid, gas, py.DensityDust(av)).run("Hb")
    tau = 0.4 * np.log(10) * av * result.law(4861.3)
    assert result.intensity("Hb") / result.intensity("Hb", False) == pytest.approx(-np.expm1(-tau) / tau)


def test_screen_is_fully_corrected():
    """With one foreground screen the textbook correction must be perfect."""
    grid = py.Grid.sightline(10, 0, [0, 10, 500, 1000])
    gas = py.GasModel([py.GasComponent("g", lambda p: np.where(p.r > 10, 1.0, 0.0), **PLAIN)])
    result = py.ForwardModel(grid, gas, py.ScreenDust(2.0)).run()
    bias = py.geometry_bias(result)
    assert bias["a_v_inferred"] == pytest.approx(2.0)
    assert bias["ha_recovered"] == pytest.approx(1.0)
    for key in ("nii_ha", "oiii_hb", "sii_ha"):
        assert bias[key] == pytest.approx(0, abs=1e-9)
    assert abs(bias["nii_ha_raw"]) < 0.005  # reddening alone barely moves [NII]/Ha
    assert 0.02 < abs(bias["oiii_hb_raw"]) < 0.06


def test_two_zone_geometry_bias():
    """Dust between two gas phases: the correction fails, by a hand-computed amount."""
    grid = py.Grid.sightline(10, 0, [0, 100, 200, 300])
    near = py.GasComponent("near", lambda p: np.where(p.r < 100, 1.0, 0.0), 8000.0, **PLAIN,
                           ionization={"H+": 1, "N+": 0.8, "O++": 0.1})
    far = py.GasComponent("far", lambda p: np.where(p.r > 200, 1.0, 0.0), 8000.0, **PLAIN,
                          ionization={"H+": 1, "N+": 0.4, "O++": 0.5})
    dust = py.ScreenDust(3.0, distance=150.0)
    result = py.ForwardModel(grid, py.GasModel([near, far]), dust).run(("Ha", "Hb", "NII6583", "OIII5007"))
    k = {n: result.law(py.LINES[n].wavelength) for n in result.lines}
    t = {n: 10 ** (-0.4 * 3.0 * v) for n, v in k.items()}
    nii = np.log10((0.8 + 0.4 * t["NII6583"]) / (1 + t["Ha"]) / 0.6)
    oiii = np.log10((0.1 + 0.5 * t["OIII5007"]) / (1 + t["Hb"]) / 0.3)
    raw = py.geometry_bias(result)
    assert raw["nii_ha_raw"] == pytest.approx(nii, abs=1e-9)
    assert raw["oiii_hb_raw"] == pytest.approx(oiii, abs=1e-9)
    assert abs(raw["oiii_hb"]) > 0.9 * abs(oiii)  # correction does not help
    assert raw["ha_recovered"] < 0.75


def test_sphere_and_geometry():
    grid = py.Grid.sightline(30, 5, np.linspace(0, 2000, 4001))
    region = py.hii_region(30, 5, 1000, 50, 2.0)
    em = py.ForwardModel(grid, region).run("Ha").emission_measure()
    assert em == pytest.approx(4 * 100, rel=0.01)
    p = py.Grid.sightline(0, 0, [0, 2 * R_SUN]).points()
    assert p.R[0, 0] == pytest.approx(0, abs=1e-6)


def test_dispersion_measure_uses_mean_density():
    grid = py.Grid.sightline(0, 90, [0, 500, 1000])
    gas = py.GasComponent("g", 0.02, filling_factor=0.1, **PLAIN)
    result = py.ForwardModel(grid, gas).run("Ha")
    np.testing.assert_allclose(result.dispersion_measure(), [10, 20])
    assert result.emission_measure() == pytest.approx(0.02**2 / 0.1 * 1000)


def test_rotation_curve():
    rot = py.RotationCurve(theta0=229.0)
    v = lambda l, d: float(rot(py.Grid.sightline(l, 0, [0, 2 * d]).points())[0, 0])
    assert v(30, 1000) > 0 > v(330, 1000)
    assert v(120, 3000) < 0
    tangent = R_SUN * np.cos(np.radians(30))
    assert v(30, tangent) == pytest.approx(229 * (1 - 0.5), rel=1e-6)


def test_spectrum_conserves_flux_and_width():
    grid = py.Grid.sightline(30, 0, np.linspace(0, 3000, 61))
    gas = py.GasComponent("g", 0.1, turbulence=12.0, abundances={"N": 1e-4})
    result = py.ForwardModel(grid, gas, py.DensityDust(1.0)).run(("Ha", "NII6583"))
    edges = np.linspace(-200, 300, 501)
    assert (result.spectrum("Ha", edges) * np.diff(edges)).sum() == pytest.approx(result.intensity("Ha"))
    # Doppler width of hydrogen: FWHM = 21.4 sqrt(T4) km/s.
    from pyonized.kinematics import line_width

    assert 2.3548 * line_width(1e4, 1.008, 0.0) == pytest.approx(21.4, abs=0.1)


def test_ionization_interfaces():
    log_u = np.array([-4.0, -3.0, -2.0])
    table = py.TabulatedIonization(
        [log_u], {"H+": [1, 1, 1], "N+": [0.9, 0.6, 0.2]}, [lambda s: np.full(s.points.shape, -3.5)]
    )
    grid = py.Grid.sightline(0, 90, [0, 50, 100])
    kw = dict(density=0.1, **PLAIN)
    a = py.ForwardModel(grid, py.GasComponent("g", ionization=table, **kw)).run("NII6583")
    b = py.ForwardModel(grid, py.GasComponent("g", ionization={"H+": 1, "N+": 0.75}, **kw)).run("NII6583")
    c = py.ForwardModel(grid, py.GasComponent("g", ionization=lambda s: {"H+": 1, "N+": 0.75 * (s.T_e > 0)}, **kw))
    assert a.intensity("NII6583") == pytest.approx(float(b.intensity("NII6583")))
    assert c.run("NII6583").intensity("NII6583") == pytest.approx(float(b.intensity("NII6583")))


def test_custom_line():
    def eps(T, n):
        return np.full(T.shape, 1e-20)

    with pytest.raises(ValueError, match="mass"):
        py.Line("TEST", "test", 5000.0, "X", 2, emissivity=eps)
    line = py.Line("TEST", "test", 5000.0, "X", 2, emissivity=eps, mass=50.0)
    grid = py.Grid.sightline(0, 90, [0, 100])
    gas = py.GasComponent("g", 1.0, abundances={"X": 1e-4}, ionization={"X+": 0.5}, velocity=0)
    got = py.ForwardModel(grid, gas).run([line]).intensity("TEST")
    want = 1e-20 * 0.5e-4 * 100 * PC_CM / (4 * np.pi) * rayleigh_per_erg(5000.0)
    assert got == pytest.approx(want)


def test_bad_inputs():
    grid = py.Grid.sightline(0, 0, [0, 100])
    with pytest.raises(ValueError, match="filling factor"):
        py.ForwardModel(grid, py.GasComponent("g", 1.0, filling_factor=0.0)).run("Ha")
    with pytest.raises(ValueError, match="T_e"):
        py.ForwardModel(grid, py.GasComponent("g", 1.0, temperature=100.0)).run("Ha")
    with pytest.raises(ValueError, match="fraction"):
        py.ForwardModel(grid, py.GasComponent("g", 1.0, ionization={"H+": 1.2})).run("Ha")
    with pytest.raises(KeyError, match="N\\+"):
        py.ForwardModel(grid, py.GasComponent("g", 1.0, ionization={"H+": 1})).run("NII6583")
    with pytest.raises(ValueError, match="increasing"):
        py.Grid.sightline(0, 0, [0, 100, 50])
    with pytest.raises(KeyError, match="Unknown line"):
        py.ForwardModel(grid, py.GasComponent("g", 1.0)).run("Hz")


def test_clumpy_field_statistics():
    field = py.ClumpyField(sigma=0.8, length=10, seed=1)
    p = py.Grid.healpix(4, np.linspace(0, 2000, 201)).points()
    assert field(p).mean() == pytest.approx(1, abs=0.05)
    assert field.gaussian(p).std() == pytest.approx(1, abs=0.05)
    np.testing.assert_allclose(field.with_bias(-1).gaussian(p), field.gaussian(p))
