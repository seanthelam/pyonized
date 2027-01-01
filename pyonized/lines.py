"""Emission-line definitions and the registry of known lines."""
from dataclasses import dataclass
from typing import Callable, Optional

ATOMIC_MASS = {
    "H": 1.008, "He": 4.0026, "C": 12.011, "N": 14.007, "O": 15.999,
    "Ne": 20.180, "S": 32.06, "Cl": 35.45, "Ar": 39.95, "Fe": 55.845,
}

__all__ = ["Line", "LINES", "get_line", "register_line", "ion_key"]


def ion_key(element, stage):
    """Ion name from a spectroscopic stage: ``("O", 3) -> "O++"``, ``("O", 1) -> "O0"``."""
    return element + ("+" * (stage - 1) if stage > 1 else "0")


@dataclass(frozen=True)
class Line:
    """One emission line.

    Parameters
    ----------
    name : str
        Key used throughout the package, e.g. ``"NII6583"``.
    label : str
        Label for figures.
    wavelength : float
        Air wavelength in Angstrom.
    element, stage
        Emitting element and spectroscopic stage (``"N", 2`` for [N II]). For
        hydrogen, stage 1 means H I recombination, which traces H+.
    levels : tuple, optional
        Upper and lower level, for recombination lines.
    emissivity : callable, optional
        ``f(T_e, n_e)`` in erg cm^3 / s per (electron * ion), replacing PyNeb.
    mass : float, optional
        Atomic mass for thermal broadening. Only needed for unlisted elements.
    """

    name: str
    label: str
    wavelength: float
    element: str
    stage: int
    levels: Optional[tuple] = None
    emissivity: Optional[Callable] = None
    mass: Optional[float] = None

    def __post_init__(self):
        if self.mass is None:
            if self.element not in ATOMIC_MASS:
                raise ValueError(f"give a mass for element {self.element!r}")
            object.__setattr__(self, "mass", ATOMIC_MASS[self.element])

    @property
    def ion(self):
        """Ion whose density sets the emission."""
        return "H+" if self.element == "H" else ion_key(self.element, self.stage)


LINES = {}


def register_line(line, overwrite=False):
    """Make a custom :class:`Line` available by name."""
    if line.name in LINES and not overwrite:
        raise ValueError(f"Line {line.name!r} already exists; pass overwrite=True to replace it")
    LINES[line.name] = line
    return line


def get_line(line):
    """Look up a line by name. :class:`Line` objects pass straight through."""
    if isinstance(line, Line):
        return line
    try:
        return LINES[line]
    except KeyError:
        raise KeyError(f"Unknown line {line!r}. Known lines: {', '.join(LINES)}") from None


for _line in (
    Line("Ha", r"H$\alpha$", 6562.8, "H", 1, (3, 2)),
    Line("Hb", r"H$\beta$", 4861.3, "H", 1, (4, 2)),
    Line("Hg", r"H$\gamma$", 4340.5, "H", 1, (5, 2)),
    Line("OII3726", "[O II] 3726", 3726.0, "O", 2),
    Line("OII3729", "[O II] 3729", 3728.8, "O", 2),
    Line("OIII4363", "[O III] 4363", 4363.2, "O", 3),
    Line("OIII4959", "[O III] 4959", 4958.9, "O", 3),
    Line("OIII5007", "[O III] 5007", 5006.8, "O", 3),
    Line("NII5755", "[N II] 5755", 5754.6, "N", 2),
    Line("OI6300", "[O I] 6300", 6300.3, "O", 1),
    Line("NII6548", "[N II] 6548", 6548.1, "N", 2),
    Line("NII6583", "[N II] 6583", 6583.5, "N", 2),
    Line("SII6716", "[S II] 6716", 6716.4, "S", 2),
    Line("SII6731", "[S II] 6731", 6730.8, "S", 2),
    Line("SIII9069", "[S III] 9069", 9068.6, "S", 3),
    Line("SIII9531", "[S III] 9531", 9530.6, "S", 3),
):
    register_line(_line)
