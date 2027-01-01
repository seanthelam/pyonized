"""Line photons scattered into the beam by dust, by Monte Carlo.

Extinction only removes light. Dust also scatters light from bright regions
towards us, which matters most at high latitude. Photon packets are launched
from every voxel of an all-sky model and followed through the 3D dust. At each
tentative collision, the expected light scattered to the observer is added to
the map ("peel-off"), whether or not the packet then scatters.
"""
import warnings

import numpy as np

__all__ = ["scattered_light", "henyey_greenstein"]


def henyey_greenstein(cos_theta, g):
    """Henyey-Greenstein phase function per steradian (integrates to one)."""
    return (1 - g**2) / (4 * np.pi * (1 + g**2 - 2 * g * cos_theta) ** 1.5)


def _isotropic(rng, n):
    mu, phi = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - mu**2)
    return np.stack([s * np.cos(phi), s * np.sin(phi), mu], axis=1)


def _scatter(rng, direction, g):
    n = len(direction)
    xi = rng.uniform(size=n)
    if abs(g) < 1e-4:
        mu = 2 * xi - 1
    else:
        mu = (1 + g**2 - ((1 - g**2) / (1 - g + 2 * g * xi)) ** 2) / (2 * g)
    mu = np.clip(mu, -1, 1)
    phi, s = rng.uniform(0, 2 * np.pi, n), np.sqrt(1 - mu**2)
    helper = np.where(np.abs(direction[:, 2:]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    e1 = np.cross(direction, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(direction, e1)
    new = (s * np.cos(phi))[:, None] * e1 + (s * np.sin(phi))[:, None] * e2 + mu[:, None] * direction
    return new / np.linalg.norm(new, axis=1, keepdims=True)


def scattered_light(result, line, albedo=0.67, g=0.5, n_photons=200_000, max_scatterings=20, seed=0):
    """Map of dust-scattered line emission.

    Parameters
    ----------
    result : Result
        From an all-sky :meth:`Grid.healpix` model run with
        ``forward_scattering=0`` (otherwise forward-scattered light counts twice).
    line : str
    albedo, g : float
        Scattering albedo and asymmetry. Defaults are approximate values near
        H-alpha for Milky Way dust.
    n_photons : int
        Number of packets; noise falls as its square root.

    Returns
    -------
    scattered, error : ndarray
        Intensity and its Monte Carlo standard error, in Rayleighs per pixel.
        Add ``scattered`` to ``result.intensity(line)`` for the total.

    Notes
    -----
    Sources and dust outside the grid are ignored, and the velocity shift
    from moving dust is neglected.
    """
    from astropy_healpix import healpy as hp

    grid = result.grid
    if grid.kind != "healpix":
        raise ValueError("scattered_light needs an all-sky grid made with Grid.healpix")
    if grid.edges[0] != 0:
        raise ValueError("scattered_light needs a grid starting at distance 0")
    if not 0 <= albedo <= 1 or not -1 < g < 1:
        raise ValueError("need 0 <= albedo <= 1 and -1 < g < 1")

    rng = np.random.default_rng(seed)
    nside, npix, edges = grid.nside, grid.npix, grid.edges
    pixel_area = 4 * np.pi / npix
    dtau = 0.4 * np.log(10) * result.law(result.lines[line].wavelength) * result.a_v
    kappa = dtau / grid.widths  # per pc
    # A larger majorant is still exact; the floor keeps thin dust well sampled.
    kappa_max = max(kappa.max(), 5.0 / edges[-1])
    image, image2 = np.zeros(npix), np.zeros(npix)
    # Emissivity times voxel volume: R/pc/sr-equivalent * pc^3.
    power = result.cells(line, observed=False) / grid.widths * pixel_area * np.diff(edges**3) / 3
    total = power.sum()
    if total == 0 or kappa.max() == 0 or albedo == 0:
        return image, image2
    tau_edge = np.concatenate([np.zeros((npix, 1)), np.cumsum(dtau, axis=1)], axis=1)

    def locate(pos):
        r = np.linalg.norm(pos, axis=1)
        pix = np.asarray(hp.vec2pix(nside, *pos.T))
        k = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, grid.ndist - 1)
        return r, pix, k

    # Launch uniformly within voxels: random sub-pixel, and uniform in r^3.
    cell = rng.choice(power.size, size=n_photons, p=(power / total).ravel())
    pix, k = np.divmod(cell, grid.ndist)
    sub = 256
    child = np.asarray(hp.ring2nest(nside, pix)) * sub**2 + rng.integers(0, sub**2, n_photons)
    unit = np.stack(hp.pix2vec(nside * sub, child, nest=True), axis=1)
    r = np.cbrt(rng.uniform(edges[k] ** 3, edges[k + 1] ** 3))
    pos, direction = unit * r[:, None], _isotropic(rng, n_photons)
    weight = np.full(n_photons, 4 * np.pi * total / n_photons)
    n_scat = np.zeros(n_photons, int)
    # Near the observer 1/s^2 diverges; use its volume average inside a small ball.
    r_ball = 0.5 * edges[1]

    for _ in range(100_000):
        if not len(pos):
            break
        # Delta tracking: step with the largest opacity, then accept with kappa/kappa_max.
        pos = pos + direction * (rng.exponential(size=len(pos)) / kappa_max)[:, None]
        r, pix, k = locate(pos)
        inside = r < edges[-1]
        if inside.any():
            p, ph, kh, rh = pos[inside], pix[inside], k[inside], r[inside]
            tau = tau_edge[ph, kh] + kappa[ph, kh] * (rh - edges[kh])
            cos = -np.einsum("ij,ij->i", p, direction[inside]) / np.maximum(rh, 1e-12)
            dilution = np.where(rh < r_ball, 3 / r_ball**2, 1 / np.maximum(rh, r_ball) ** 2)
            seen = weight[inside] * albedo * kappa[ph, kh] / kappa_max
            seen = seen * henyey_greenstein(cos, g) * np.exp(-tau) * dilution / pixel_area
            image += np.bincount(ph, seen, npix)
            image2 += np.bincount(ph, seen**2, npix)
        hit = inside & (rng.uniform(size=len(pos)) * kappa_max < kappa[pix, k])
        weight[hit] *= albedo
        n_scat[hit] += 1
        direction[hit] = _scatter(rng, direction[hit], g)
        keep = inside & (n_scat < max_scatterings)
        pos, direction, weight, n_scat = pos[keep], direction[keep], weight[keep], n_scat[keep]
    else:
        warnings.warn("some packets were still travelling when the step limit was reached", stacklevel=2)
    return image, np.sqrt(image2)
