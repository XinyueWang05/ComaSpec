"""Unit conventions and simple conversion factors for ComaSpec.

Core calculations use SI units: metre, kilogram, second, kelvin, hertz, joule,
steradian, and number density in m^-3.
"""

from __future__ import annotations

METER = 1.0
KILOGRAM = 1.0
SECOND = 1.0
KELVIN = 1.0
HERTZ = 1.0
JOULE = 1.0
STERADIAN = 1.0

KILOMETER = 1.0e3 * METER
AU = 1.495978707e11 * METER
GHz = 1.0e9 * HERTZ

DEGREE = 3.141592653589793 / 180.0          #: [rad]
ARCSEC = DEGREE / 3600.0                    #: [rad]
JANSKY = 1.0e-26                            #: [W m^-2 Hz^-1]

NUMBER_DENSITY = METER ** -3
VELOCITY = METER / SECOND
PRODUCTION_RATE = SECOND ** -1

__all__ = [
    "METER",
    "KILOGRAM",
    "SECOND",
    "KELVIN",
    "HERTZ",
    "JOULE",
    "STERADIAN",
    "KILOMETER",
    "AU",
    "GHz",
    "DEGREE",
    "ARCSEC",
    "JANSKY",
    "NUMBER_DENSITY",
    "VELOCITY",
    "PRODUCTION_RATE",
]
