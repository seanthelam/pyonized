"""Read survey tables and write model maps."""
import numpy as np
from astropy.table import Table

__all__ = ["load_survey", "match_to_grid", "to_table"]


def load_survey(path, l, b, intensity, error=None, scale=1.0, **kwargs):
    """Read integrated line intensities from any table astropy understands.

    Survey releases name their columns differently, so name them explicitly.

    Parameters
    ----------
    path : str
    l, b, intensity, error : str
        Column names. Angles in degrees.
    scale : float
        Multiplies intensity and error, to convert to Rayleighs.
    **kwargs
        Passed to ``astropy.table.Table.read`` (for instance ``hdu=1``).

    Returns
    -------
    dict with float arrays ``l``, ``b``, ``intensity`` and ``error``.
    """
    table = Table.read(path, **kwargs)

    def column(name, factor=1.0):
        if name not in table.colnames:
            raise KeyError(f"no column {name!r}; the table has {table.colnames}")
        return np.ravel(np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)) * factor

    value = column(intensity, scale)
    err = column(error, scale) if error is not None else np.full(value.shape, np.nan)
    return dict(l=column(l), b=column(b), intensity=value, error=err)


def match_to_grid(survey, grid, radius):
    """Average survey pointings within ``radius`` degrees of each grid direction.

    Uses inverse-variance weights when every error is valid, equal weights
    otherwise. Returns ``(intensity, error)``, NaN where nothing matches.
    """
    from scipy.spatial import cKDTree

    def unit(l, b):
        l, b = np.radians(l), np.radians(b)
        return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=1)

    ok = np.isfinite(survey["l"]) & np.isfinite(survey["b"]) & np.isfinite(survey["intensity"])
    value, err = survey["intensity"][ok], survey["error"][ok]
    weighted = bool(np.all(np.isfinite(err) & (err > 0)))
    tree = cKDTree(unit(survey["l"][ok], survey["b"][ok]))
    neighbours = tree.query_ball_point(unit(grid.l, grid.b), 2 * np.sin(np.radians(radius) / 2))
    out, out_err = np.full(grid.npix, np.nan), np.full(grid.npix, np.nan)
    for i, idx in enumerate(neighbours):
        if not idx:
            continue
        w = 1 / err[idx] ** 2 if weighted else np.ones(len(idx))
        out[i] = np.sum(w * value[idx]) / w.sum()
        if weighted:
            out_err[i] = w.sum() ** -0.5
    return grid.reshape(out), grid.reshape(out_err)


def to_table(result):
    """Intrinsic and observed maps as an astropy ``Table``, one row per direction.

    Save it with ``to_table(result).write("maps.fits")``. HEALPix grids carry
    the keywords other tools need.
    """
    grid = result.grid
    table = Table({"GLON": grid.l, "GLAT": grid.b})
    table["GLON"].unit = table["GLAT"].unit = "deg"
    for name in result.lines:
        for kind, observed in (("INTRINSIC", False), ("OBSERVED", True)):
            column = f"{name.upper()}_{kind}"
            table[column] = np.ravel(result.intensity(name, observed))
            table[column].unit = "R"
    table["AV"] = np.ravel(result.total_a_v())
    table["AV"].unit = "mag"
    if grid.kind == "healpix":
        table.meta.update(PIXTYPE="HEALPIX", ORDERING="RING", NSIDE=grid.nside, COORDSYS="G")
    table.meta.update(DMIN=float(grid.edges[0]), DMAX=float(grid.edges[-1]))
    return table
