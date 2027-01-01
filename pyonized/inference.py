"""Infer where the emitting gas is, given line maps and known 3D dust.

Each cell's emission measure is ``prior * exp(u)``, where ``u`` is a Gaussian
random field correlated in distance (and optionally on the sky). The code finds
a Gaussian approximation to the posterior of ``u`` and reports how much the
data, rather than the prior, determined it.

The plain most-probable ``u`` is biased high: a smooth curve must sit above the
typical value of a fluctuating lognormal to give the same total. The fit
therefore matches the data to the posterior *mean* emission, ``exp(u + var/2)``,
iterating because the variance depends on the solution.

**Read the diagnostics.** One integrated line gives one number per sightline,
so it cannot fix a distance profile. Depth information comes from lines at
different wavelengths (dust reddens distant gas more) and from velocities.
``Reconstruction.n_constraints`` counts the independent constraints obtained.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import minimize

__all__ = ["Observation", "Reconstruction", "infer_emission", "mock_observations"]


@dataclass
class Observation:
    """One measured map.

    Parameters
    ----------
    line : str
    intensity : array
        Rayleighs, one value per grid direction; or R/(km/s) with a trailing
        channel axis if ``velocity_edges`` is given. NaN marks missing data.
    error : array or float
        One-sigma uncertainty in the same units.
    velocity_edges : array, optional
        LSR channel edges in km/s.
    """

    line: str
    intensity: np.ndarray
    error: np.ndarray
    velocity_edges: Optional[np.ndarray] = None


@dataclass
class Reconstruction:
    """Result of :func:`infer_emission`. Cell arrays have shape ``(npix, ndist)``."""

    log_scale: np.ndarray
    """Posterior mean of ``u = ln(emission measure / prior emission measure)``."""
    log_scale_std: np.ndarray
    """Posterior standard deviation of ``u`` (each sightline alone; conservative with ``sky_length``)."""
    information: np.ndarray
    """``1 - posterior variance / prior variance``: 0 is pure prior, 1 is pure data."""
    n_constraints: np.ndarray
    """Independent constraints per sightline (degrees of freedom for signal)."""
    density: np.ndarray
    """Posterior mean of the volume-averaged n_e in cm^-3, at the prior filling factors."""
    emission: np.ndarray
    """Posterior mean intrinsic intensity per cell of the first observed line, in Rayleighs."""
    predicted: list
    """Model values for each observation, in its units."""
    chi2: float
    n_data: int
    converged: bool
    grid: object

    def __repr__(self):
        return (
            f"<Reconstruction chi2={self.chi2:.1f} for {self.n_data} data; "
            f"{np.mean(self.n_constraints):.2f} independent constraints per sightline over "
            f"{self.grid.ndist} cells; converged={self.converged}>"
        )


def _stack(prior, observations):
    """Kernel ``(npix, ndata, ndist)`` in units of sigma, with data and a mask."""
    grid = prior.grid
    kernels, data, errors = [], [], []
    for obs in observations:
        if obs.line not in prior.lines:
            raise ValueError(f"the prior model was not run for {obs.line!r}")
        emission = prior.emission[obs.line] * prior.transmission[obs.line]
        if obs.velocity_edges is None:
            kernel = emission.sum(axis=0)[:, None, :]
        else:
            edges = np.asarray(obs.velocity_edges, float)
            kernel = np.stack(
                [(emission * w).sum(axis=0) / dv
                 for w, dv in zip(prior.channel_weights(obs.line, edges), np.diff(edges))],
                axis=1,
            )
        shape = (grid.npix, kernel.shape[1])
        value = np.asarray(obs.intensity, float)
        if value.size != shape[0] * shape[1]:
            raise ValueError(f"{obs.line}: expected {shape[0] * shape[1]} values, got {value.size}")
        err = np.asarray(obs.error, float)
        err = err.reshape(shape) if err.size == value.size else np.broadcast_to(err, shape)
        kernels.append(kernel)
        data.append(value.reshape(shape))
        errors.append(err)
    kernel, data, errors = (np.concatenate(x, axis=1) for x in (kernels, data, errors))
    good = np.isfinite(data) & np.isfinite(errors)
    if np.any(errors[good] <= 0):
        raise ValueError("errors must be positive")
    weight = np.where(good, 1 / np.where(good, errors, 1.0), 0.0)
    return kernel * weight[..., None], np.where(good, data, 0.0) * weight, weight, good


def _cholesky(distance, length, smooth=False):
    x = distance / length
    cov = np.exp(-0.5 * x**2) if smooth else np.exp(-x)
    return np.linalg.cholesky(cov + 1e-8 * np.eye(len(cov)))


def infer_emission(prior, observations, sigma=1.0, length=200.0, sky_length=None, max_iter=1000,
                   n_outer=6):
    """Reconstruct the 3D distribution of emitting gas.

    Temperatures, ion fractions, velocities, filling factors and dust stay fixed
    at their prior values. Cells with no prior emission stay empty.

    Parameters
    ----------
    prior : Result
        Forward model with the starting guess, run for every observed line.
    observations : Observation or list
    sigma : float
        Prior scatter of ln(emission measure).
    length : float
        Prior correlation length along the sightline, pc.
    sky_length : float, optional
        Correlation angle between directions, degrees. ``None`` treats them
        independently. Needs memory of order ``npix**2``.
    max_iter : int
        Limit on optimizer iterations, per outer pass.
    n_outer : int
        Updates of the posterior variance. 1 gives the plain most-probable
        solution.

    Returns
    -------
    Reconstruction
    """
    if isinstance(observations, Observation):
        observations = [observations]
    grid = prior.grid
    kernel, data, weight, good = _stack(prior, observations)
    n_data = int(good.sum())
    if n_data == 0:
        raise ValueError("no valid data")

    r = grid.centers
    radial = sigma * _cholesky(np.abs(r[:, None] - r), float(length))
    sky = None
    if sky_length is not None:
        if grid.npix > 5000:
            raise ValueError("sky_length supports at most 5000 directions; use a smaller patch or sky_length=None")
        l, b = np.radians(grid.l), np.radians(grid.b)
        n = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=1)
        chord = np.linalg.norm(n[:, None] - n[None], axis=-1)
        # Exponential in chord length: positive definite on the sphere.
        sky = _cholesky(chord, np.radians(float(sky_length)))

    def field(xi):
        u = xi @ radial.T
        return u if sky is None else sky @ u

    def objective(x, half_var):
        xi = x.reshape(grid.npix, grid.ndist)
        scale = np.exp(np.clip(field(xi) + half_var, -30, 30))
        resid = np.einsum("pdk,pk->pd", kernel, scale) - data
        grad_u = np.einsum("pdk,pd->pk", kernel, resid) * scale
        if sky is not None:
            grad_u = sky.T @ grad_u
        value = 0.5 * np.sum(resid**2) + 0.5 * np.sum(xi**2)
        return value, (grad_u @ radial + xi).ravel()

    cov = radial @ radial.T
    prior_var = np.diag(cov)
    x, half_var = np.zeros(grid.npix * grid.ndist), np.zeros((grid.npix, grid.ndist))
    for outer in range(n_outer):
        fit = minimize(
            objective, x, args=(half_var,), jac=True, method="L-BFGS-B",
            options=dict(maxiter=max_iter, maxfun=2 * max_iter, maxcor=30, ftol=1e-11, gtol=1e-5),
        )
        x = fit.x
        u = field(x.reshape(grid.npix, grid.ndist))
        scale = np.exp(u + half_var)
        # Posterior covariance K - K J^T (J K J^T + 1)^-1 J K, linearised here.
        jac = kernel * scale[:, None, :]
        jk = jac @ cov
        gram = np.einsum("pdk,pek->pde", jk, jac)
        solved = np.linalg.solve(gram + np.eye(gram.shape[1]), jk)
        information = np.clip(np.einsum("pdk,pdk->pk", jk, solved) / prior_var, 0, 1)
        new = 0.5 * prior_var * (1 - information)
        change = np.abs(new - half_var).max()
        if outer == n_outer - 1 or change < 1e-3:
            break
        half_var = new
    eig = np.clip(np.linalg.eigvalsh(gram), 0, None)

    model = np.einsum("pdk,pk->pd", kernel, scale)
    chi2 = float(np.sum((model - data) ** 2))
    predicted, start = [], 0
    for obs in observations:
        n = np.size(obs.intensity) // grid.npix
        w = weight[:, start : start + n]
        value = np.divide(model[:, start : start + n], w, out=np.full(w.shape, np.nan), where=w > 0)
        predicted.append(value.reshape(np.shape(obs.intensity)))
        start += n

    return Reconstruction(
        log_scale=u,
        log_scale_std=np.sqrt(prior_var * (1 - information)),
        information=information,
        n_constraints=(eig / (1 + eig)).sum(axis=1),
        density=prior.density.sum(axis=0) * np.exp(0.5 * u + 0.25 * half_var),
        emission=prior.cells(observations[0].line, observed=False) * scale,
        predicted=predicted,
        chi2=chi2,
        n_data=n_data,
        converged=bool(fit.success),
        grid=grid,
    )


def mock_observations(result, lines, fractional_error=0.03, velocity_edges=None, seed=0):
    """Noisy synthetic data from a forward model, for testing recovery.

    With ``velocity_edges``, the error is that fraction of each sightline's peak channel.
    """
    rng = np.random.default_rng(seed)
    out = []
    for line in [lines] if isinstance(lines, str) else lines:
        if velocity_edges is None:
            truth = result.intensity(line)
            err = fractional_error * truth
        else:
            truth = result.spectrum(line, velocity_edges)
            err = np.broadcast_to(fractional_error * truth.max(axis=-1, keepdims=True), truth.shape)
        if np.any(err <= 0):
            raise ValueError(f"{line} has sightlines with no emission; cannot set a fractional error")
        out.append(Observation(line, truth + rng.normal(size=truth.shape) * err, err, velocity_edges))
    return out
