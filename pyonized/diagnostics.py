"""Nebular diagnostics, and how 3D dust geometry biases them.

The BPT line pairs are close in wavelength, so reddening alone hardly moves
them. Geometry does: dust that hides one kind of gas more than another changes
the *mixture* that is observed. No correction based on a single foreground
screen can undo that. :func:`geometry_bias` measures the effect.
"""
import numpy as np

from .emissivity import rayleigh_per_erg
from .lines import get_line

__all__ = [
    "BALMER_RATIO",
    "kewley01",
    "kauffmann03",
    "kewley01_sii",
    "classify_nii",
    "bpt",
    "screen_a_v",
    "screen_correct",
    "geometry_bias",
    "metallicity_o3n2",
]

BALMER_RATIO = 2.86
"""Case B H-alpha/H-beta in energy units at 10^4 K."""


def _curve(x, a, b, c):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore"):
        return np.where(x < b, a / (x - b) + c, -np.inf)


def kewley01(x):
    """Maximum-starburst log([O III]/Hb) at log([N II]/Ha) (Kewley et al. 2001)."""
    return _curve(x, 0.61, 0.47, 1.19)


def kauffmann03(x):
    """Empirical star-forming limit at log([N II]/Ha) (Kauffmann et al. 2003)."""
    return _curve(x, 0.61, 0.05, 1.30)


def kewley01_sii(x):
    """Maximum-starburst log([O III]/Hb) at log([S II]/Ha) (Kewley et al. 2001)."""
    return _curve(x, 0.72, 0.32, 1.30)


def classify_nii(log_nii, log_oiii):
    """0 star-forming, 1 composite, 2 above the maximum-starburst line, -1 undefined."""
    log_nii, log_oiii = np.broadcast_arrays(np.asarray(log_nii, float), np.asarray(log_oiii, float))
    out = np.where(log_oiii < kauffmann03(log_nii), 0, np.where(log_oiii < kewley01(log_nii), 1, 2))
    return np.where(np.isfinite(log_nii) & np.isfinite(log_oiii), out, -1)


def _energy(intensity, name):
    return intensity / rayleigh_per_erg(get_line(name).wavelength)


def _log_ratio(maps, numerator, denominator):
    num = sum(_energy(maps[n], n) for n in numerator)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(num / _energy(maps[denominator], denominator))


def _bpt_from_maps(maps):
    sii = [n for n in ("SII6716", "SII6731") if n in maps]
    out = {
        "nii_ha": _log_ratio(maps, ["NII6583"], "Ha"),
        "oiii_hb": _log_ratio(maps, ["OIII5007"], "Hb"),
    }
    if len(sii) == 2:
        out["sii_ha"] = _log_ratio(maps, sii, "Ha")
    return out


def _maps(result, observed, component=None):
    return {n: result.intensity(n, observed, component) for n in result.lines}


def bpt(result, observed=True, component=None):
    """log10 BPT ratios: ``nii_ha``, ``oiii_hb`` and, if available, ``sii_ha``."""
    return _bpt_from_maps(_maps(result, observed, component))


def screen_a_v(ha, hb, law, intrinsic=BALMER_RATIO):
    """A_V an observer infers from the Balmer decrement with a foreground screen.

    ``ha`` and ``hb`` are in Rayleighs. Negative values are clipped to zero.
    """
    k_a, k_b = (law(get_line(n).wavelength) for n in ("Ha", "Hb"))
    with np.errstate(divide="ignore", invalid="ignore"):
        decrement = _energy(np.asarray(ha, float), "Ha") / _energy(np.asarray(hb, float), "Hb")
        return np.maximum(2.5 * np.log10(decrement / intrinsic) / (k_b - k_a), 0.0)


def screen_correct(result, intrinsic=BALMER_RATIO):
    """Apply the standard Balmer-decrement correction to the observed maps.

    ``intrinsic`` is the assumed H-alpha/H-beta ratio, or ``"true"`` to use the
    model's own, which isolates the error due to geometry from that due to
    assuming a temperature. Returns ``(maps, a_v)`` with maps in Rayleighs.
    """
    if isinstance(intrinsic, str):
        if intrinsic != "true":
            raise ValueError("intrinsic must be a number or 'true'")
        intrinsic = result.ratio("Ha", "Hb", observed=False)
    a_v = screen_a_v(result.intensity("Ha"), result.intensity("Hb"), result.law, intrinsic)
    maps = {
        name: result.intensity(name) * 10 ** (0.4 * a_v * result.law(line.wavelength))
        for name, line in result.lines.items()
    }
    return maps, a_v


def metallicity_o3n2(log_nii, log_oiii):
    """12 + log(O/H) from O3N2 (Pettini & Pagel 2004), calibrated on HII regions only."""
    return 8.73 - 0.32 * (np.asarray(log_oiii) - np.asarray(log_nii))


def geometry_bias(result, intrinsic="true"):
    """What is left of the dust's effect *after* the standard screen correction.

    Returns a dict of maps. ``nii_ha``, ``oiii_hb``, ``sii_ha`` and ``o3n2_oh``
    are corrected minus true, in dex. ``nii_ha_raw`` etc. are the same before
    correction. ``ha_recovered`` is corrected / true H-alpha, and
    ``a_v_inferred`` / ``a_v_total`` compare the Balmer A_V with the real column.
    """
    missing = {"Ha", "Hb", "NII6583", "OIII5007"} - set(result.lines)
    if missing:
        raise ValueError(f"geometry_bias needs the lines {sorted(missing)}; add them to run()")
    true, raw = bpt(result, observed=False), bpt(result, observed=True)
    maps, a_v = screen_correct(result, intrinsic)
    corrected = _bpt_from_maps(maps)
    out = {k: corrected[k] - true[k] for k in true}
    out.update({f"{k}_raw": raw[k] - true[k] for k in true})
    out["o3n2_oh"] = metallicity_o3n2(corrected["nii_ha"], corrected["oiii_hb"]) - metallicity_o3n2(
        true["nii_ha"], true["oiii_hb"]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ha_recovered"] = maps["Ha"] / result.intensity("Ha", observed=False)
    out["a_v_inferred"], out["a_v_total"] = a_v, result.total_a_v()
    return out
