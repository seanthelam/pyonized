"""Radial velocities and line widths."""
import numpy as np

from .grid import R_SUN

__all__ = ["RotationCurve", "line_width"]


class RotationCurve:
    """LSR radial velocity for circular Galactic rotation.

    ``theta(R) = theta0 * (R / R_SUN)**slope``, in km/s. The default is flat at
    229 km/s (Eilers et al. 2019).
    """

    def __init__(self, theta0=229.0, slope=0.0):
        self.theta0, self.slope = theta0, slope

    def __call__(self, points):
        x = np.maximum(points.R, 1.0) / R_SUN
        omega_ratio = x ** (self.slope - 1.0)
        return (
            self.theta0 * (omega_ratio - 1.0) * np.sin(np.radians(points.l)) * np.cos(np.radians(points.b))
        )


def line_width(T_e, mass, turbulence):
    """Gaussian sigma in km/s from thermal and turbulent broadening. ``mass`` in amu."""
    thermal2 = 8.314462e-3 * np.asarray(T_e, float) / mass  # (km/s)^2
    return np.sqrt(thermal2 + np.asarray(turbulence, float) ** 2)
