"""Line emissivities from PyNeb, tabulated so millions of voxels are cheap."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .lines import get_line

__all__ = ["emissivity", "rayleigh_per_erg", "T_RANGE", "NE_RANGE"]

T_RANGE = (3.0e3, 2.5e4)
"""Electron temperatures (K) covered by the tables."""
NE_RANGE = (1.0e-3, 1.0e4)
"""Electron densities (cm^-3) covered by the tables."""

_H, _C = 6.62607015e-27, 2.99792458e10


def rayleigh_per_erg(wavelength):
    """Rayleighs per (erg / s / cm^2 / sr) at a wavelength in Angstrom."""
    return 4 * np.pi * 1e-6 / (_H * _C / (wavelength * 1e-8))


@lru_cache(maxsize=None)
def _atom(element, stage):
    import pyneb as pn

    return pn.RecAtom("H", 1) if element == "H" else pn.Atom(element, stage)


@lru_cache(maxsize=None)
def _table(line):
    temps = np.geomspace(*T_RANGE, 48)
    dens = np.geomspace(*NE_RANGE, 36)
    atom = _atom(line.element, line.stage)
    if line.levels is not None:
        kw = dict(lev_i=line.levels[0], lev_j=line.levels[1])
    else:
        kw = dict(wave=line.wavelength)
    table = np.asarray(atom.getEmissivity(temps, dens, product=True, **kw))
    if not np.all(np.isfinite(table) & (table > 0)):
        raise RuntimeError(f"PyNeb returned invalid emissivities for {line.name}")
    return RectBivariateSpline(np.log(temps), np.log(dens), np.log(table), kx=3, ky=3)


def emissivity(line, T_e, n_e):
    """Emissivity per electron and ion, in erg cm^3 / s (integrated over 4 pi sr).

    Densities below ``NE_RANGE`` use the low-density limit. Values outside the
    tables otherwise raise, since extrapolating atomic data is rarely meaningful.
    """
    line = get_line(line)
    T_e, n_e = np.broadcast_arrays(np.asarray(T_e, float), np.asarray(n_e, float))
    if line.emissivity is not None:
        return np.asarray(line.emissivity(T_e, n_e), float)
    if T_e.size and not (T_e.min() >= T_RANGE[0] and T_e.max() <= T_RANGE[1]):
        raise ValueError(f"T_e must lie within {T_RANGE} K")
    if n_e.size and not n_e.max() <= NE_RANGE[1]:
        raise ValueError(f"n_e must not exceed {NE_RANGE[1]:g} cm^-3")
    log_n = np.log(np.maximum(n_e, NE_RANGE[0]))
    return np.exp(_table(line).ev(np.log(T_e), log_n))
