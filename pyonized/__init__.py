"""Forward modelling of optical line emission from ionized gas in 3D dust."""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from .diagnostics import bpt, geometry_bias, screen_correct
from .dust import ArrayDust, CompositeDust, DensityDust, DustModel, MapDust, NoDust, ScreenDust
from .emissivity import emissivity
from .extinction import ExtinctionLaw
from .fields import ClumpyField
from .gas import (
    AbundanceGradient,
    GasComponent,
    GasModel,
    GasState,
    TabulatedIonization,
    diffuse_gas,
    exponential_disk,
    hii_region,
    sphere,
)
from .grid import Grid, Points
from .inference import Observation, infer_emission, mock_observations
from .io import load_survey, match_to_grid, to_table
from .kinematics import RotationCurve
from .lines import LINES, Line, register_line
from .model import BPT_LINES, ForwardModel, Result
from .scattering import scattered_light

try:
    __version__ = _version(__name__)
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "ArrayDust", "AbundanceGradient", "BPT_LINES", "ClumpyField", "CompositeDust", "DensityDust",
    "DustModel", "ExtinctionLaw", "ForwardModel", "GasComponent", "GasModel", "GasState", "Grid",
    "LINES", "Line", "MapDust", "NoDust", "Observation", "Points", "Result", "RotationCurve",
    "ScreenDust", "TabulatedIonization", "bpt", "diffuse_gas", "emissivity", "exponential_disk",
    "geometry_bias", "hii_region", "infer_emission", "load_survey", "match_to_grid",
    "mock_observations", "register_line", "scattered_light", "screen_correct", "sphere", "to_table",
]
