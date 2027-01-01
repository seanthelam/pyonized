"""Wavelength dependence of dust extinction."""
from importlib.resources import files

import numpy as np

__all__ = ["ExtinctionLaw", "ZGR23_AV_PER_E"]


def _zgr23():
    with (files("pyonized") / "data" / "zgr23_extinction_curve.txt").open() as f:
        nm, curve = np.loadtxt(f, skiprows=1).T
    return nm * 10.0, curve


ZGR23_AV_PER_E = float(np.interp(5500.0, *_zgr23()))
"""A(5500 A) per unit of Zhang, Green & Rix (2023) ``E``, read from their curve."""


class ExtinctionLaw:
    """``A(wavelength) / A(V)``.

    Parameters
    ----------
    name : str or callable
        ``"fitzpatrick99"``, ``"ccm89"``, ``"odonnell94"``, ``"fm07"`` (fixed
        R_V = 3.1), ``"zgr23"`` (fixed curve, for the Edenhofer map), or any
        function of wavelength in Angstrom.
    rv : float
        R_V, for the laws that use it.
    """

    def __init__(self, name="fitzpatrick99", rv=3.1):
        known = ("fitzpatrick99", "ccm89", "odonnell94", "fm07", "zgr23")
        if not callable(name) and name not in known:
            raise ValueError(f"Unknown extinction law {name!r}; choose from {known}")
        if name in ("fm07", "zgr23") and rv != 3.1:
            raise ValueError(f"{name} has a fixed shape; rv cannot be changed")
        self.name, self.rv = name, rv

    def __call__(self, wavelength):
        wave = np.atleast_1d(np.asarray(wavelength, float))
        if callable(self.name):
            out = np.asarray(self.name(wave), float)
        elif self.name == "zgr23":
            x, curve = _zgr23()
            if wave.min() < x[0] or wave.max() > x[-1]:
                raise ValueError(
                    f"the zgr23 curve covers {x[0]:.0f}-{x[-1]:.0f} A; use another law for bluer or redder lines"
                )
            out = np.interp(wave, x, curve) / ZGR23_AV_PER_E
        else:
            import extinction

            law = getattr(extinction, self.name)
            out = law(wave, 1.0) if self.name == "fm07" else law(wave, 1.0, self.rv)
        return out if np.ndim(wavelength) else float(out[0])

    def __repr__(self):
        return f"ExtinctionLaw({self.name!r}, rv={self.rv})"
