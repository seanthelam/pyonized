"""Random clumpy structure that can be evaluated at any position."""
import numpy as np

__all__ = ["ClumpyField"]


class ClumpyField:
    """Lognormal density contrast with mean one.

    The underlying Gaussian field is a sum of random Fourier modes, so it needs
    no grid, and its covariance tends to ``sigma**2 * exp(-d**2 / (2 L**2))``.
    Use the *same* field for gas and dust to correlate them, or a ``bias`` of
    -1 in one of them to anti-correlate them.

    Parameters
    ----------
    sigma : float
        Standard deviation of ln(density).
    length : float
        Correlation length L in pc.
    bias : float
        Multiplies the Gaussian field before exponentiation.
    """

    def __init__(self, sigma=1.0, length=50.0, seed=0, n_modes=256, bias=1.0):
        self.sigma, self.length, self.seed = float(sigma), float(length), seed
        self.n_modes, self.bias = int(n_modes), float(bias)
        rng = np.random.default_rng(seed)
        self._k = rng.normal(size=(self.n_modes, 3)) / self.length
        self._phase = rng.uniform(0, 2 * np.pi, self.n_modes)

    def with_bias(self, bias):
        """The same structure with a different bias."""
        return ClumpyField(self.sigma, self.length, self.seed, self.n_modes, bias)

    def gaussian(self, points):
        """The unit-variance Gaussian field."""
        xyz = np.stack([points.x.ravel(), points.y.ravel(), points.z.ravel()], axis=1)
        out = np.empty(len(xyz))
        for i in range(0, len(xyz), 20000):
            out[i : i + 20000] = np.cos(xyz[i : i + 20000] @ self._k.T + self._phase).sum(axis=1)
        return (out * np.sqrt(2.0 / self.n_modes)).reshape(points.shape)

    def __call__(self, points):
        s = self.sigma * self.bias
        return np.exp(s * self.gaussian(points) - 0.5 * s**2)
