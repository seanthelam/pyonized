"""Ionized gas: density, temperature, abundances and ionization state."""
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .grid import R_SUN, Points
from .kinematics import RotationCurve

__all__ = [
    "GasComponent",
    "GasModel",
    "GasState",
    "AbundanceGradient",
    "TabulatedIonization",
    "exponential_disk",
    "sphere",
    "diffuse_gas",
    "hii_region",
    "DIG_IONIZATION",
    "HII_IONIZATION",
]

# Illustrative values, chosen to give line ratios typical of each environment
# (Madsen, Reynolds & Haffner 2006). They are not fits. Replace them for science.
DIG_IONIZATION = {"H+": 0.95, "He+": 0.3, "N+": 0.8, "S+": 0.4, "S++": 0.55, "O0": 0.03, "O+": 0.85, "O++": 0.1}
HII_IONIZATION = {"H+": 1.0, "He+": 0.8, "N+": 0.7, "S+": 0.15, "S++": 0.8, "O0": 0.002, "O+": 0.7, "O++": 0.3}


@dataclass(frozen=True)
class GasState:
    """Local conditions passed to user-supplied ionization and abundance models."""

    points: Points
    n_e: np.ndarray
    """Electron density inside the emitting clumps, cm^-3."""
    T_e: np.ndarray
    """Electron temperature, K."""


class AbundanceGradient:
    """Gas-phase abundances with exponential radial gradients.

    ``local`` holds X/H at the Sun's radius and ``slope`` the gradient in
    dex/kpc. Local values follow Meyer et al. (1997, 1998) for N and O and the
    S/H used by Madsen et al. (2006). The slopes are approximate.
    """

    def __init__(self, local=None, slope=None):
        self.local = {"N": 7.5e-5, "O": 3.2e-4, "S": 1.86e-5, "He": 0.1, **(local or {})}
        self.slope = {"N": -0.05, "O": -0.04, "S": -0.04, "He": 0.0, **(slope or {})}

    def __call__(self, state):
        dr = (state.points.R - R_SUN) / 1e3
        return {k: v * 10 ** (self.slope.get(k, 0.0) * dr) for k, v in self.local.items()}


class TabulatedIonization:
    """Ion fractions interpolated from a user's photoionization grid (e.g. Cloudy).

    Parameters
    ----------
    axes : sequence of 1D arrays
        Grid axes, for example ``[log_U]`` or ``[log_U, T_star]``.
    fractions : dict
        Ion name to an array with the shape of the grid.
    parameters : sequence of callables
        One ``f(state)`` per axis, giving that parameter at each position.
    """

    def __init__(self, axes, fractions, parameters):
        if len(axes) != len(parameters):
            raise ValueError("need one parameter function per axis")
        self.parameters = list(parameters)
        self._interp = {
            ion: RegularGridInterpolator(tuple(np.asarray(a, float) for a in axes), np.asarray(f, float))
            for ion, f in fractions.items()
        }

    def __call__(self, state):
        shape = state.points.shape
        x = np.stack([np.broadcast_to(p(state), shape) for p in self.parameters], axis=-1)
        return {ion: f(x) for ion, f in self._interp.items()}


def _evaluate(value, arg, shape):
    out = value(arg) if callable(value) else value
    return np.broadcast_to(np.asarray(out, float), shape)


@dataclass
class GasComponent:
    """One phase of ionized gas.

    Every physical argument may be a constant or a callable. ``density``,
    ``temperature``, ``filling_factor``, ``velocity`` and ``turbulence`` are
    called with :class:`~pyonized.grid.Points`. ``abundances`` and
    ``ionization`` are called with :class:`GasState` and return dicts.

    Parameters
    ----------
    density : float or callable
        *Volume-averaged* electron density in cm^-3.
    filling_factor : float or callable
        Fraction of the volume holding the gas. Clumps have ``density / f``, so
        the emission measure scales as ``density**2 / f``.
    ionization : dict or callable
        Ion fractions by name (``"N+"``, ``"O++"``, ``"S+"``, ``"O0"``, ``"H+"``...).
    velocity : float or callable
        LSR radial velocity in km/s. Only used for spectra.
    """

    name: str
    density: Any
    temperature: Any = 8000.0
    abundances: Any = None
    ionization: Any = None
    filling_factor: Any = 1.0
    velocity: Any = None
    turbulence: Any = 10.0

    def __post_init__(self):
        if self.abundances is None:
            self.abundances = AbundanceGradient()
        if self.ionization is None:
            self.ionization = DIG_IONIZATION
        if self.velocity is None:
            self.velocity = RotationCurve()

    def evaluate(self, points):
        """Mean density, filling factor, :class:`GasState`, abundances and ion fractions."""
        shape = points.shape
        mean = _evaluate(self.density, points, shape)
        fill = _evaluate(self.filling_factor, points, shape)
        if np.any(~np.isfinite(mean)) or np.any(mean < 0):
            raise ValueError(f"component {self.name!r}: density must be finite and non-negative")
        if np.any(~(fill > 0)) or np.any(fill > 1):
            raise ValueError(f"component {self.name!r}: filling factor must be in (0, 1]")
        state = GasState(points, mean / fill, _evaluate(self.temperature, points, shape))
        abund = self.abundances(state) if callable(self.abundances) else self.abundances
        ions = self.ionization(state) if callable(self.ionization) else self.ionization
        for ion, x in ions.items():
            if np.any(~(np.asarray(x) >= 0)) or np.any(np.asarray(x) > 1):
                raise ValueError(f"component {self.name!r}: fraction of {ion} must be in [0, 1]")
        return mean, fill, state, abund, ions


class GasModel:
    """A sum of :class:`GasComponent` objects."""

    def __init__(self, components):
        if isinstance(components, GasComponent):
            components = [components]
        self.components = list(components)
        names = [c.name for c in self.components]
        if not names or len(set(names)) != len(names):
            raise ValueError("components need unique names, and there must be at least one")

    def __add__(self, other):
        return GasModel(self.components + GasModel(getattr(other, "components", other)).components)




# -- density profiles ------------------------------------------------------
def exponential_disk(n0, scale_height, scale_length=None, modulation=None):
    """Density ``n0 exp(-|Z|/h) exp(-(R - R_sun)/L)``, optionally times ``modulation(points)``."""

    def density(p):
        n = n0 * np.exp(-np.abs(p.Z) / scale_height)
        if scale_length is not None:
            n = n * np.exp(-(p.R - R_SUN) / scale_length)
        return n if modulation is None else n * modulation(p)

    return density


def sphere(l, b, distance, radius, n):
    """Uniform sphere (an idealised HII region). Angles in degrees, lengths in pc.

    Cells are sampled at their centres, so use distance cells and pixels well
    below ``radius``.
    """
    c = Points(np.float64(l), np.float64(b), np.float64(distance))

    def density(p):
        d2 = (p.x - c.x) ** 2 + (p.y - c.y) ** 2 + (p.z - c.z) ** 2
        return np.where(d2 <= radius**2, n, 0.0)

    return density


def diffuse_gas(n0=0.014, scale_height=1830.0, filling_factor=0.1, temperature=8000.0, **kwargs):
    """Warm ionized layer; defaults follow the Gaensler et al. (2008) thick disk.

    The filling factor and temperature are typical values, not fits.
    """
    modulation = kwargs.pop("modulation", None)
    scale_length = kwargs.pop("scale_length", None)
    return GasComponent(
        kwargs.pop("name", "DIG"),
        exponential_disk(n0, scale_height, scale_length, modulation),
        temperature=temperature,
        filling_factor=filling_factor,
        **kwargs,
    )


def hii_region(l, b, distance, radius, n, temperature=7000.0, **kwargs):
    """Spherical HII region with HII-like ionization."""
    kwargs.setdefault("ionization", HII_IONIZATION)
    return GasComponent(
        kwargs.pop("name", "HII"), sphere(l, b, distance, radius, n), temperature=temperature, **kwargs
    )
