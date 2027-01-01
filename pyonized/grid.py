"""Observer-centred grids: directions on the sky times distance cells.

Every calculation uses the same layout, ``(n_pixel, n_distance)``. A 1D
sightline, a 2D slice, a sky patch and an all-sky HEALPix map differ only in
which directions they contain.
"""
from dataclasses import dataclass

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

__all__ = ["Grid", "Points", "R_SUN", "Z_SUN"]

R_SUN = 8178.0
"""Distance from the Sun to the Galactic centre in pc (GRAVITY Collab. 2019)."""
Z_SUN = 20.8
"""Height of the Sun above the midplane in pc (Bennett & Bovy 2019)."""


def to_value(x, unit):
    """Plain floats in ``unit``; bare numbers are assumed to be in it already."""
    return np.asarray(u.Quantity(x, unit).value, dtype=float)


@dataclass(frozen=True)
class Points:
    """Positions in space. Lengths in pc, angles in degrees.

    ``x, y, z`` are heliocentric Galactic coordinates (x towards the Galactic
    centre, y towards l = 90 deg). ``R`` is Galactocentric radius and ``Z`` is
    height above the midplane.
    """

    l: np.ndarray
    b: np.ndarray
    r: np.ndarray

    def __post_init__(self):
        l, b, r = np.broadcast_arrays(self.l, self.b, self.r)
        lr, br = np.radians(l), np.radians(b)
        x = r * np.cos(br) * np.cos(lr)
        y = r * np.cos(br) * np.sin(lr)
        z = r * np.sin(br)
        values = dict(l=l, b=b, r=r, x=x, y=y, z=z, R=np.hypot(R_SUN - x, y), Z=z + Z_SUN)
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def shape(self):
        return self.r.shape


class Grid:
    """Directions ``(l, b)`` and the distance-cell edges they share.

    Use one of the constructors: :meth:`sightline`, :meth:`slice`,
    :meth:`patch`, :meth:`healpix` or :meth:`directions`.
    """

    def __init__(self, l, b, distances, kind="directions", shape=None, nside=None):
        self.l, self.b = (
            np.ravel(a) for a in np.broadcast_arrays(to_value(l, u.deg), to_value(b, u.deg))
        )
        self.edges = np.atleast_1d(to_value(distances, u.pc))
        if self.edges.ndim != 1 or self.edges.size < 2:
            raise ValueError("distances must be a 1D array of at least two cell edges")
        if self.edges[0] < 0 or np.any(np.diff(self.edges) <= 0):
            raise ValueError("distance edges must be non-negative and strictly increasing")
        self.kind, self.nside = kind, nside
        self.shape = (self.l.size,) if shape is None else tuple(shape)

    # -- constructors ------------------------------------------------------
    @staticmethod
    def distance_edges(d_max, n, d_min=0.0, log=False):
        """Cell edges in pc. ``log=True`` needs ``d_min > 0`` and adds a cell from 0."""
        d_max, d_min = float(to_value(d_max, u.pc)), float(to_value(d_min, u.pc))
        if not log:
            return np.linspace(d_min, d_max, n + 1)
        if d_min <= 0:
            raise ValueError("log spacing needs d_min > 0")
        return np.concatenate([[0.0], np.geomspace(d_min, d_max, n)])

    @classmethod
    def sightline(cls, l, b, distances):
        """A single direction (1D)."""
        return cls(l, b, distances, kind="sightline", shape=())

    @classmethod
    def directions(cls, l, b, distances):
        """Any list of directions, such as survey pointings."""
        return cls(l, b, distances)

    @classmethod
    def slice(cls, distances, b=0.0, n=180, l_range=(0.0, 360.0)):
        """A fan of longitudes at fixed latitude (2D; top-down view at ``b=0``)."""
        step = (l_range[1] - l_range[0]) / n
        return cls(l_range[0] + (np.arange(n) + 0.5) * step, b, distances, kind="slice")

    @classmethod
    def patch(cls, center, size, pixel, distances):
        """A rectangular patch of sky (3D), all in degrees.

        ``center`` is ``(l, b)``, ``size`` is ``(width, height)`` in coordinate
        degrees. Maps have shape ``(n_b, n_l)``.
        """
        l0, b0 = (float(to_value(c, u.deg)) for c in center)
        w, h = (float(to_value(s, u.deg)) for s in size)
        pixel = float(to_value(pixel, u.deg))
        nl, nb = max(1, round(w / pixel)), max(1, round(h / pixel))
        l = l0 + (np.arange(nl) + 0.5) * w / nl - w / 2
        b = b0 + (np.arange(nb) + 0.5) * h / nb - h / 2
        if np.any(np.abs(b) > 90):
            raise ValueError("patch extends past a Galactic pole")
        bb, ll = np.meshgrid(b, l, indexing="ij")
        return cls(ll, bb, distances, kind="patch", shape=ll.shape)

    @classmethod
    def healpix(cls, nside, distances):
        """The whole sky (3D), in RING ordering."""
        from astropy_healpix import HEALPix

        hp = HEALPix(nside=nside, order="ring")
        lon, lat = hp.healpix_to_lonlat(np.arange(hp.npix))
        return cls(lon, lat, distances, kind="healpix", nside=nside)

    # -- geometry ----------------------------------------------------------
    @property
    def npix(self):
        return self.l.size

    @property
    def ndist(self):
        return self.edges.size - 1

    @property
    def centers(self):
        """Cell-centre distances in pc."""
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    @property
    def widths(self):
        """Cell lengths in pc."""
        return np.diff(self.edges)

    def points(self, r=None):
        """Positions at distances ``r`` (pc) along every direction; cell centres by default."""
        r = self.centers if r is None else np.asarray(r, float)
        return Points(self.l[:, None], self.b[:, None], r[None, :])

    def skycoord(self, r=None):
        """The same positions as an astropy ``SkyCoord``."""
        p = self.points(r)
        return SkyCoord(l=p.l * u.deg, b=p.b * u.deg, distance=p.r * u.pc, frame="galactic")

    def reshape(self, values):
        """Turn a per-pixel array into the natural map shape of this grid."""
        values = np.asarray(values)
        return values.reshape(self.shape + values.shape[1:])

    def __repr__(self):
        return (
            f"<Grid {self.kind}: {self.npix} directions x {self.ndist} cells, "
            f"{self.edges[0]:g}-{self.edges[-1]:g} pc>"
        )
