"""Excitation mechanisms and rate-matrix assembly.

Each process is one class with a zero-argument constructor; the active model is
the plain list handed to the non-LTE solver::

    mechanisms = [
        SpontaneousEmission(),
        StimulatedEmission(),
        RadiativeAbsorption(),
        WaterWaterCollision(),
        WaterElectronCollision(),
        SolarPumping(),
        # PhotochemicalRates(),   # off by default
    ]
"""

from .PhotochemicalRates import PhotochemicalRates
from .RadiativeAbsorption import RadiativeAbsorption
from .RateMatrixBuilder import RateMatrixBuilder, RateSystem
from .SolarPumping import SolarPumping
from .SpontaneousEmission import SpontaneousEmission
from .StimulatedEmission import StimulatedEmission
from .TransitionMechanism import TransitionMechanism
from .WaterElectronCollision import WaterElectronCollision
from .WaterWaterCollision import WaterWaterCollision

__all__ = [
    "PhotochemicalRates",
    "RadiativeAbsorption",
    "RateMatrixBuilder",
    "RateSystem",
    "SolarPumping",
    "SpontaneousEmission",
    "StimulatedEmission",
    "TransitionMechanism",
    "WaterElectronCollision",
    "WaterWaterCollision",
]
