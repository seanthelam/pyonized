"""3D dust: analytic models, arrays, and published maps through ``dustmaps``.

Every model returns the visual extinction A_V *of each distance cell*. Cells
where a map has no information are NaN, and the forward model tracks them.
"""
import contextlib
import sys
import types

import numpy as np

from .extinction import ZGR23_AV_PER_E, ExtinctionLaw

__all__ = ["DustModel", "NoDust", "DensityDust", "ScreenDust", "ArrayDust", "MapDust", "CompositeDust"]


class DustModel:
    """Base class. Subclasses implement :meth:`differential`."""

    law = ExtinctionLaw("fitzpatrick99")

    def differential(self, grid):
        """A_V (mag) of each cell, shape ``(npix, ndist)``; NaN where unmapped."""
        raise NotImplementedError

    def cumulative(self, grid):
        """A_V (mag) from the observer to each cell edge, shape ``(npix, ndist + 1)``."""
        total = np.cumsum(self.differential(grid), axis=1)
        return np.concatenate([np.zeros((grid.npix, 1)), total], axis=1)


class NoDust(DustModel):
    """A transparent Galaxy."""

    def differential(self, grid):
        return np.zeros((grid.npix, grid.ndist))


class DensityDust(DustModel):
    """Dust from an extinction-density function.

    Parameters
    ----------
    density : float or callable
        A_V per kpc, constant or as a function of :class:`~pyonized.grid.Points`.
    substeps : int
        Samples per cell.
    """

    def __init__(self, density, law=None, substeps=4):
        self.density, self.substeps = density, int(substeps)
        self.law = law or DustModel.law

    def differential(self, grid):
        frac = (np.arange(self.substeps) + 0.5) / self.substeps
        r = (grid.edges[:-1, None] + grid.widths[:, None] * frac).ravel()
        points = grid.points(r)
        rho = self.density(points) if callable(self.density) else self.density
        rho = np.broadcast_to(np.asarray(rho, float), points.shape)
        if np.any(rho < 0):
            raise ValueError("dust density must be non-negative")
        mean = rho.reshape(grid.npix, grid.ndist, self.substeps).mean(axis=2)
        return mean * grid.widths / 1e3


class ScreenDust(DustModel):
    """A thin foreground screen of total ``A_V`` (scalar or per pixel) at ``distance`` pc.

    Its extinction goes into the cell containing ``distance``, so put a cell
    edge there if gas and screen must not overlap.
    """

    def __init__(self, a_v, distance=0.0, law=None):
        self.a_v, self.distance = a_v, float(distance)
        self.law = law or DustModel.law

    def differential(self, grid):
        out = np.zeros((grid.npix, grid.ndist))
        k = np.searchsorted(grid.edges, self.distance, side="right") - 1
        if 0 <= k < grid.ndist:
            out[:, k] = self.a_v
        return out


class ArrayDust(DustModel):
    """A_V per cell, already on the grid in use."""

    def __init__(self, a_v, law=None):
        self.a_v = np.atleast_2d(np.asarray(a_v, float))
        self.law = law or DustModel.law

    def differential(self, grid):
        if self.a_v.shape != (grid.npix, grid.ndist):
            raise ValueError(f"expected shape {(grid.npix, grid.ndist)}, got {self.a_v.shape}")
        return self.a_v.copy()


class CompositeDust(DustModel):
    """Several maps in order of preference; each fills cells the earlier ones lack.

    For example ``CompositeDust([edenhofer, bayestar, decaps])``. Maps are
    joined in *differential* extinction, so the total stays continuous.
    """

    def __init__(self, models, law=None):
        self.models = list(models)
        self.law = law or self.models[0].law

    def differential(self, grid):
        out = self.models[0].differential(grid)
        for model in self.models[1:]:
            missing = ~np.isfinite(out)
            if not missing.any():
                break
            out[missing] = model.differential(grid)[missing]
        return out


@contextlib.contextmanager
def _healpy_available():
    """Let ``dustmaps`` import on platforms without healpy (notably Windows).

    ``astropy_healpix`` ships a healpy-compatible module. It stands in for
    healpy only inside this context, and never when healpy is installed.
    """
    try:
        import healpy  # noqa: F401
    except ImportError:
        import astropy_healpix.healpy as compat
    else:
        yield
        return
    shim = types.ModuleType("healpy")
    shim.__dict__.update({k: v for k, v in vars(compat).items() if not k.startswith("__")})
    shim.pixelfunc = shim
    names = ("healpy", "healpy.pixelfunc")
    sys.modules.update({n: shim for n in names})
    try:
        yield
    finally:
        for n in names:
            sys.modules.pop(n, None)


class MapDust(DustModel):
    """A published 3D dust map.

    Parameters
    ----------
    name : str
        - ``"bayestar"``: Green et al. (2019), dec > -30 deg.
        - ``"bayestar-web"``: the same through the authors' web service, with no
          download. Your sightlines are sent to their server.
        - ``"decaps"``: DECaPS southern plane, 239 < l < 6 deg, abs(b) < 10 deg.
        - ``"edenhofer2023"``: Edenhofer et al. (2024), 69 pc to 1.25 kpc.
    query : optional
        An existing ``dustmaps`` query object, to avoid loading the map twice.
    substeps : int
        Samples per cell, for density maps (Edenhofer).
    a_v_per_unit : float, optional
        A_V per map unit. Defaults: 2.742 for Bayestar19 (R_V = 3.1), 3.32 for
        DECaPS E(B-V), and the value of the ZGR23 curve at 5500 A for Edenhofer.
    mode : str, optional
        Passed to the ``dustmaps`` query.
    **kwargs
        Passed to the ``dustmaps`` query class, e.g. ``map_fname`` or ``flavor``.

    Notes
    -----
    Download maps first; see :meth:`fetch`. Bayestar and DECaPS return a value at
    every distance, including beyond their reliable range. Limit them with
    ``max_distance`` (pc) where that matters; farther cells become unmapped.
    """

    _DEFAULTS = {
        "bayestar": (2.742, "best", "fitzpatrick99"),
        "bayestar-web": (2.742, "best", "fitzpatrick99"),
        "decaps": (3.32, "mean", "fitzpatrick99"),
        "edenhofer2023": (ZGR23_AV_PER_E, "mean", "zgr23"),
    }

    def __init__(self, name, query=None, substeps=4, a_v_per_unit=None, mode=None,
                 law=None, max_distance=None, **kwargs):
        if name not in self._DEFAULTS:
            raise ValueError(f"Unknown map {name!r}; choose from {tuple(self._DEFAULTS)}")
        factor, default_mode, default_law = self._DEFAULTS[name]
        self.name, self.substeps = name, int(substeps)
        self.a_v_per_unit = factor if a_v_per_unit is None else float(a_v_per_unit)
        self.mode = mode or default_mode
        self.law = law or ExtinctionLaw(default_law)
        self.max_distance = np.inf if max_distance is None else float(max_distance)
        self.query = self._load(name, kwargs) if query is None else query

    @staticmethod
    def _load(name, kwargs):
        try:
            with _healpy_available():
                if name == "bayestar":
                    from dustmaps.bayestar import BayestarQuery

                    return BayestarQuery(**{"max_samples": 1, **kwargs})
                if name == "bayestar-web":
                    from dustmaps.bayestar import BayestarWebQuery

                    return BayestarWebQuery(**kwargs)
                if name == "decaps":
                    from dustmaps.decaps import DECaPSQuery

                    return DECaPSQuery(**{"mean_only": True, **kwargs})
                from dustmaps.edenhofer2023 import Edenhofer2023Query

                if kwargs.get("integrated"):
                    raise ValueError("pyonized integrates the density itself; leave integrated=False")
                return Edenhofer2023Query(**kwargs)
        except ImportError as err:
            raise ImportError("3D dust maps need `dustmaps`; see the installation docs") from err

    @staticmethod
    def fetch(name, **kwargs):
        """Download a map into the ``dustmaps`` data directory. These are gigabytes."""
        import importlib

        with _healpy_available():
            importlib.import_module(f"dustmaps.{name}").fetch(**kwargs)

    def _query(self, grid, r):
        with _healpy_available():
            values = self.query(grid.skycoord(r), mode=self.mode)
        return np.asarray(values, float).reshape(grid.npix, len(r))

    def differential(self, grid):
        if self.name == "edenhofer2023":
            out = self._from_density(grid)
        else:
            r = np.maximum(grid.edges, 1e-3)
            cumulative = self._query(grid, r)
            # Extinction cannot fall with distance; interpolation noise can make it.
            missing = ~np.isfinite(cumulative)
            cumulative = np.maximum.accumulate(np.where(missing, -np.inf, cumulative), axis=1)
            cumulative[missing] = np.nan
            out = np.diff(cumulative, axis=1)
        out = out * self.a_v_per_unit
        out[:, grid.edges[1:] > self.max_distance] = np.nan
        return out

    def _from_density(self, grid):
        """Integrate E per pc over each cell, including the map's unresolved inner sphere."""
        r_in, r_out = (float(x) for x in self.query.distance_bounds.to_value("pc")[[0, -1]])
        centers = self.query.distances.to_value("pc")
        frac = (np.arange(self.substeps) + 0.5) / self.substeps
        r = (grid.edges[:-1, None] + grid.widths[:, None] * frac).ravel()
        # The map interpolates between shell centres; hold it flat out to the shell edges.
        eps = 1e-6 * (centers[-1] - centers[0])
        density = self._query(grid, np.clip(r, centers[0] + eps, centers[-1] - eps))
        density[:, r > r_out] = np.nan
        inner = r < r_in
        if inner.any():
            density[:, inner] = self._inner(grid)[:, None] / r_in
        return density.reshape(grid.npix, grid.ndist, self.substeps).mean(axis=2) * grid.widths

    def _inner(self, grid):
        """E integrated inside the first shell (69 pc), spread evenly over that distance."""
        rec = getattr(self.query, "_rec", None)
        data0 = getattr(rec, "data0", None)
        if data0 is None:
            return np.zeros(grid.npix)
        import astropy.units as u
        from astropy_healpix import HEALPix

        hp = HEALPix(rec.nside, order="nested" if rec.nest else "ring")
        idx = hp.lonlat_to_healpix(grid.l * u.deg, grid.b * u.deg)
        data0 = np.asarray(data0)[..., idx]
        return data0.reshape(-1, grid.npix).mean(axis=0).astype(float)
