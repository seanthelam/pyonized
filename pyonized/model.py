"""The forward model: gas + dust + grid -> intrinsic and observed line emission.

For cell *i* the observed intensity is ``I_i * exp(-tau_front) * (1 -
exp(-dtau)) / dtau``. This is exact for gas and dust mixed uniformly within a
cell, so optically thick cells are handled correctly.
"""
import warnings
from dataclasses import dataclass

import numpy as np

from .dust import NoDust
from .emissivity import emissivity, rayleigh_per_erg
from .gas import GasModel
from .kinematics import line_width
from .lines import get_line

__all__ = ["ForwardModel", "Result", "cell_transmission"]

PC_CM = 3.0856775814913673e18
BPT_LINES = ("Ha", "Hb", "NII6583", "OIII5007", "SII6716", "SII6731")


def cell_transmission(dtau):
    """Mean transmission of each cell to the observer, from cell optical depths."""
    dtau = np.asarray(dtau, float)
    front = np.cumsum(dtau, axis=-1) - dtau
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = np.where(dtau > 1e-8, -np.expm1(-dtau) / dtau, 1.0 - dtau / 2)
    return np.exp(-front) * inside


class ForwardModel:
    """Predict line emission from ionized gas seen through 3D dust.

    Parameters
    ----------
    grid : Grid
    gas : GasModel or GasComponent
    dust : DustModel, optional
    law : ExtinctionLaw, optional
        Defaults to the law that goes with ``dust``.
    forward_scattering : float
        Fraction of the extinguished light treated as never removed, because it
        scatters by small angles: roughly albedo times asymmetry. 0 (default)
        removes all extinguished light. See :func:`pyonized.scattering.scattered_light`
        for light scattered *into* the beam.
    """

    def __init__(self, grid, gas, dust=None, law=None, forward_scattering=0.0):
        if not 0 <= forward_scattering < 1:
            raise ValueError("forward_scattering must be in [0, 1)")
        self.grid = grid
        self.gas = gas if isinstance(gas, GasModel) else GasModel(gas)
        self.dust = dust if dust is not None else NoDust()
        self.law = law or self.dust.law
        self.forward_scattering = forward_scattering

    def run(self, lines=BPT_LINES):
        """Compute the emission of ``lines`` and return a :class:`Result`."""
        lines = [get_line(x) for x in ([lines] if isinstance(lines, str) else lines)]
        grid, points = self.grid, self.grid.points()
        d_av = np.asarray(self.dust.differential(grid), float)
        mapped = np.isfinite(d_av)
        d_av = np.where(mapped, d_av, 0.0)
        # Beyond the first gap the foreground extinction is only a lower limit.
        mapped = np.logical_and.accumulate(mapped, axis=1)

        transmission = {}
        for line in lines:
            dtau = 0.4 * np.log(10) * self.law(line.wavelength) * d_av
            transmission[line.name] = cell_transmission(dtau * (1 - self.forward_scattering))

        emission = {line.name: [] for line in lines}
        sigma = {line.name: [] for line in lines}
        densities, fills, velocity = [], [], []
        for comp in self.gas.components:
            mean, fill, state, abund, ions = comp.evaluate(points)
            v, turb = (np.broadcast_to(np.asarray(f(points) if callable(f) else f, float), points.shape)
                       for f in (comp.velocity, comp.turbulence))
            dv = np.gradient(v, grid.centers, axis=1) * grid.widths if grid.ndist > 1 else 0.0
            # Electrons come from hydrogen and singly ionized helium.
            n_hplus = state.n_e / (1 + abund.get("He", 0.0) * ions.get("He+", 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                n_h = n_hplus / ions.get("H+", 1.0)
            for line in lines:
                if line.ion == "H+":
                    n_ion = n_hplus
                else:
                    try:
                        n_ion = n_h * abund[line.element] * ions[line.ion]
                    except KeyError as err:
                        raise KeyError(
                            f"component {comp.name!r} has no abundance or ion fraction for {err} "
                            f"(needed by {line.name})"
                        ) from None
                eps = emissivity(line, state.T_e, state.n_e)
                cgs = eps * state.n_e * n_ion * fill * grid.widths * PC_CM / (4 * np.pi)
                emission[line.name].append(
                    np.where(mean > 0, cgs, 0.0) * rayleigh_per_erg(line.wavelength)
                )
                sigma[line.name].append(
                    np.sqrt(line_width(state.T_e, line.mass, turb) ** 2 + dv**2 / 12)
                )
            densities.append(mean)
            fills.append(fill)
            velocity.append(v)

        result = Result(
            grid=grid,
            lines={line.name: line for line in lines},
            components=[c.name for c in self.gas.components],
            emission={k: np.array(v) for k, v in emission.items()},
            transmission=transmission,
            a_v=d_av,
            mapped=mapped,
            density=np.array(densities),
            filling_factor=np.array(fills),
            velocity=np.array(velocity),
            sigma={k: np.array(v) for k, v in sigma.items()},
            law=self.law,
        )
        lost = result.unmapped_fraction(lines[0].name)
        if np.nanmax(lost, initial=0.0) > 0.01:
            warnings.warn(
                f"up to {np.nanmax(lost):.0%} of the {lines[0].name} emission on some sightlines lies in "
                "or behind cells the dust map does not cover; its extinction there is a lower limit "
                "(see Result.unmapped_fraction)",
                stacklevel=2,
            )
        return result


@dataclass
class Result:
    """Output of :meth:`ForwardModel.run`. Intensities are in Rayleighs.

    Cell arrays have shape ``(npix, ndist)``; ``emission``, ``density``,
    ``filling_factor``, ``velocity`` and ``sigma`` have a leading component axis.
    Methods return arrays in the natural shape of the grid.
    """

    grid: object
    lines: dict
    components: list
    emission: dict
    transmission: dict
    a_v: np.ndarray
    mapped: np.ndarray
    density: np.ndarray
    filling_factor: np.ndarray
    velocity: np.ndarray
    sigma: dict
    law: object

    def _component(self, component):
        if component is None:
            return slice(None)
        return slice(self.components.index(component), self.components.index(component) + 1)

    def cells(self, line, observed=True, component=None):
        """Contribution of each cell to the integrated intensity, ``(npix, ndist)``."""
        total = self.emission[line][self._component(component)].sum(axis=0)
        return total * self.transmission[line] if observed else total

    def intensity(self, line, observed=True, component=None):
        """Line-of-sight integrated intensity in Rayleighs."""
        return self.grid.reshape(self.cells(line, observed, component).sum(axis=1))

    def profile(self, line, observed=True, component=None):
        """Intensity accumulated from the observer out to each far cell edge."""
        return self.grid.reshape(np.cumsum(self.cells(line, observed, component), axis=1))

    def ratio(self, numerator, denominator, observed=True, component=None):
        """Line ratio in energy units, the convention for BPT diagrams.

        Either argument may be one line or a tuple of lines to add.
        """
        def energy(names):
            names = (names,) if isinstance(names, str) else names
            return sum(
                self.intensity(n, observed, component) / rayleigh_per_erg(self.lines[n].wavelength)
                for n in names
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            return energy(numerator) / energy(denominator)

    def spectrum(self, line, velocity_edges, observed=True, component=None):
        """Mean intensity per velocity channel, R / (km/s), with a trailing channel axis."""
        edges = np.asarray(velocity_edges, float)
        weights = self.channel_weights(line, edges)
        emission = self.emission[line]
        if observed:
            emission = emission * self.transmission[line]
        sel = self._component(component)
        out = np.stack([(emission[sel] * w[sel]).sum(axis=(0, 2)) for w in weights], axis=-1)
        return self.grid.reshape(out / np.diff(edges))

    def channel_weights(self, line, velocity_edges):
        """Yield, for each channel, the fraction of each cell's line inside it."""
        from scipy.special import ndtr

        edges = np.asarray(velocity_edges, float)
        lower = ndtr((edges[0] - self.velocity) / self.sigma[line])
        for edge in edges[1:]:
            upper = ndtr((edge - self.velocity) / self.sigma[line])
            yield upper - lower
            lower = upper

    def total_a_v(self):
        """A_V through the whole grid (a lower limit where the map runs out)."""
        return self.grid.reshape(self.a_v.sum(axis=1))

    def emission_measure(self):
        """Integral of n_e^2, in pc cm^-6."""
        em = (self.density**2 / self.filling_factor).sum(axis=0) * self.grid.widths
        return self.grid.reshape(em.sum(axis=1))

    def dispersion_measure(self):
        """Integral of n_e out to each far cell edge, in pc cm^-3 (trailing distance axis)."""
        dm = self.density.sum(axis=0) * self.grid.widths
        return self.grid.reshape(np.cumsum(dm, axis=1))

    def mean_distance(self, line, observed=True):
        """Intensity-weighted distance (pc) of the emission."""
        cells = self.cells(line, observed)
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.grid.reshape(cells @ self.grid.centers / cells.sum(axis=1))

    def unmapped_fraction(self, line):
        """Fraction of the intrinsic intensity whose foreground dust is not fully mapped."""
        cells = self.cells(line, observed=False)
        total = cells.sum(axis=1)
        out = np.divide((cells * ~self.mapped).sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
        return self.grid.reshape(out)
