"""Physical and unit constants for ComaSpec.

This module contains ONLY physical constants and unit conversions. Array indices
and axis conventions live in :mod:`comaspec.index`, never here.

All values are in SI units (metre, kilogram, second, kelvin) unless the name makes
the unit explicit (e.g. ``AU``). Values follow CODATA / IAU recommended figures.
"""

from __future__ import annotations

# --- Fundamental constants (SI) ---------------------------------------------
c = 2.99792458e8          #: Speed of light in vacuum [m s^-1]
h = 6.62607015e-34        #: Planck constant [J s]
k = 1.380649e-23          #: Boltzmann constant [J K^-1]
hbar = 1.054571817e-34    #: Reduced Planck constant [J s]

# --- Particle masses (SI) ----------------------------------------------------
m_e = 9.1093837015e-31    #: Electron mass [kg]
u = 1.66053906660e-27     #: Atomic mass unit [kg]
m_h2o = 18.010565 * u     #: Mass of a water (H2O) molecule [kg]

# --- Unit conversions --------------------------------------------------------
AU = 1.495978707e11       #: Astronomical unit [m]
GHz = 1.0e9               #: Gigahertz in hertz [Hz]

__all__ = [
    "c",
    "h",
    "k",
    "hbar",
    "m_e",
    "u",
    "m_h2o",
    "AU",
    "GHz",
]
